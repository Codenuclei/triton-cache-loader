"""Tests for LocalBundleStore, RemoteBundleStore (file:// & HTTP + circuit breaker), and PreloadEngine."""

from __future__ import annotations

import functools
import http.server
import json
import threading
import time
from pathlib import Path

import pytest

from triton_cache_loader.config import CacheMode, LoaderConfig
from triton_cache_loader.engine import (
    BundleNotFoundError,
    CorruptBundleError,
    PreloadEngine,
)
from triton_cache_loader.engine.preloader import LOADER_MANIFEST_FILENAME
from triton_cache_loader.probe import probe_system
from triton_cache_loader.store import (
    BundleManifest,
    CircuitBreakerOpenError,
    LocalBundleStore,
    RemoteBundleStore,
    RemoteFetchError,
)


def _populate_sample_cache(cache_dir: Path) -> None:
    key_dir = cache_dir / "k_matmul_01"
    key_dir.mkdir(parents=True, exist_ok=True)
    (key_dir / "matmul.cubin").write_bytes(b"\x7fELF-cubin-payload")
    (key_dir / "matmul.json").write_text(json.dumps({"name": "matmul"}), encoding="utf-8")
    (key_dir / "matmul.autotune.json").write_text(
        json.dumps({"(128, 128)": {"best_config": {"kwargs": {"BLOCK_M": 64}, "num_warps": 4}}}),
        encoding="utf-8",
    )
    # Files/dirs that pack_from_cache_dir must skip
    (key_dir / "lock").write_text("busy", encoding="utf-8")
    (key_dir / "kernel.lock").write_text("busy", encoding="utf-8")
    (key_dir / ".tmp_partial").write_text("junk", encoding="utf-8")
    (cache_dir / LOADER_MANIFEST_FILENAME).write_text("{}", encoding="utf-8")
    pycache = key_dir / "__pycache__"
    pycache.mkdir(exist_ok=True)
    (pycache / "mod.pyc").write_bytes(b"pyc")
    tmp_dir = cache_dir / ".tmp-staging"
    tmp_dir.mkdir(exist_ok=True)
    (tmp_dir / "stale.bin").write_bytes(b"stale")


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return


def test_local_store_pack_verify_and_tamper_detection(tmp_path: Path) -> None:
    src_cache = tmp_path / "src_cache"
    _populate_sample_cache(src_cache)

    topology = probe_system()
    arch = topology.active_fingerprint
    store = LocalBundleStore(tmp_path / "store")

    manifest = store.pack_from_cache_dir(src_cache, arch, metadata={"built_by": "pytest"})
    assert manifest.arch.arch_id == arch.arch_id
    assert manifest.autotune_keys == 1
    assert len(manifest.artifacts) == 3
    rel_paths = {a.relative_path for a in manifest.artifacts}
    assert rel_paths == {
        "k_matmul_01/matmul.autotune.json",
        "k_matmul_01/matmul.cubin",
        "k_matmul_01/matmul.json",
    }

    assert store.has_bundle(arch.arch_id) is True
    listed = store.list_bundles()
    assert [m.arch.arch_id for m in listed] == [arch.arch_id]

    verified = store.verify_bundle(arch.arch_id)
    assert verified.arch.arch_id == arch.arch_id

    with pytest.raises(FileExistsError):
        store.pack_from_cache_dir(src_cache, arch, overwrite=False)

    # Tamper with an artifact (same length to exercise SHA-256 check, not just size)
    cubin_path = store.artifacts_dir(arch.arch_id) / "k_matmul_01" / "matmul.cubin"
    orig = cubin_path.read_bytes()
    cubin_path.write_bytes(b"X" + orig[1:])
    with pytest.raises(CorruptBundleError, match="SHA-256 mismatch"):
        store.verify_bundle(arch.arch_id)

    # Missing artifact also raises CorruptBundleError
    cubin_path.unlink()
    with pytest.raises(CorruptBundleError, match="Missing bundle artifact"):
        store.verify_bundle(arch.arch_id)

    with pytest.raises(BundleNotFoundError):
        store.verify_bundle("nonexistent_arch_id")


def test_remote_store_file_uri_and_tamper_rejection(tmp_path: Path) -> None:
    src_cache = tmp_path / "src_cache"
    _populate_sample_cache(src_cache)
    arch = probe_system().active_fingerprint

    remote_dir = tmp_path / "remote_mirror"
    remote_local = LocalBundleStore(remote_dir)
    remote_local.pack_from_cache_dir(src_cache, arch)

    dest_store = LocalBundleStore(tmp_path / "dest_store")
    remote = RemoteBundleStore(remote_dir.as_uri())
    fetched = remote.fetch_bundle(arch.arch_id, dest_store, verify_checksums=True)
    assert fetched.arch.arch_id == arch.arch_id
    assert dest_store.has_bundle(arch.arch_id) is True
    dest_store.verify_bundle(arch.arch_id)

    with pytest.raises(BundleNotFoundError):
        remote.fetch_bundle("missing_arch_id", dest_store)

    # Corrupt remote artifact -> fetch must fail with CorruptBundleError and not commit
    dest_store2 = LocalBundleStore(tmp_path / "dest_store_2")
    remote_cubin = remote_dir / arch.arch_id / "artifacts" / "k_matmul_01" / "matmul.cubin"
    remote_cubin.write_bytes(b"corrupted")
    with pytest.raises(CorruptBundleError):
        remote.fetch_bundle(arch.arch_id, dest_store2, verify_checksums=True)
    assert dest_store2.has_bundle(arch.arch_id) is False


def test_remote_store_http_server_and_circuit_breaker(tmp_path: Path) -> None:
    src_cache = tmp_path / "src_cache"
    _populate_sample_cache(src_cache)
    arch = probe_system().active_fingerprint

    remote_dir = tmp_path / "http_root"
    LocalBundleStore(remote_dir).pack_from_cache_dir(src_cache, arch)

    handler_cls = functools.partial(_QuietHandler, directory=str(remote_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        dest_store = LocalBundleStore(tmp_path / "http_dest")
        remote = RemoteBundleStore(f"http://127.0.0.1:{port}", timeout_s=3.0)
        manifest = remote.fetch_bundle(arch.arch_id, dest_store, verify_checksums=True)
        assert manifest.arch.arch_id == arch.arch_id
        assert dest_store.has_bundle(arch.arch_id) is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    # Circuit breaker test against an always-500 HTTP server
    fail_calls = {"count": 0}
    return_500 = {"flag": True}

    class _FlakyHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            fail_calls["count"] += 1
            if return_500["flag"]:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"server error")
                return
            rel = self.path.lstrip("/")
            target = remote_dir / rel
            if not target.is_file():
                self.send_response(404)
                self.end_headers()
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            return

    flaky_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHandler)
    flaky_port = flaky_server.server_address[1]
    flaky_thread = threading.Thread(target=flaky_server.serve_forever, daemon=True)
    flaky_thread.start()
    try:
        breaker_store = LocalBundleStore(tmp_path / "breaker_dest")
        remote_cb = RemoteBundleStore(
            f"http://127.0.0.1:{flaky_port}",
            timeout_s=2.0,
            max_retries=0,
            failure_threshold=2,
            reset_timeout_s=0.1,
        )
        with pytest.raises(RemoteFetchError):
            remote_cb.fetch_bundle(arch.arch_id, breaker_store)
        assert remote_cb.circuit_open is False

        with pytest.raises(RemoteFetchError):
            remote_cb.fetch_bundle(arch.arch_id, breaker_store)
        assert remote_cb.circuit_open is True

        calls_before_open = fail_calls["count"]
        with pytest.raises(CircuitBreakerOpenError):
            remote_cb.fetch_bundle(arch.arch_id, breaker_store)
        # Breaker must short-circuit without making a network request
        assert fail_calls["count"] == calls_before_open

        # Wait past reset_timeout_s and heal server -> half-open probe succeeds and closes breaker
        time.sleep(0.15)
        return_500["flag"] = False
        recovered = remote_cb.fetch_bundle(arch.arch_id, breaker_store)
        assert recovered.arch.arch_id == arch.arch_id
        assert remote_cb.circuit_open is False
    finally:
        flaky_server.shutdown()
        flaky_server.server_close()
        flaky_thread.join(timeout=2.0)


def test_preload_engine_atomic_hydration_marker_and_fail_on_miss(tmp_path: Path) -> None:
    src_cache = tmp_path / "src_cache"
    _populate_sample_cache(src_cache)
    topology = probe_system()
    arch = topology.active_fingerprint

    store_dir = tmp_path / "store"
    LocalBundleStore(store_dir).pack_from_cache_dir(src_cache, arch)

    target_cache = tmp_path / "hydrated_cache"
    cfg = LoaderConfig(
        store_dir=store_dir,
        triton_cache_dir=target_cache,
        cache_mode=CacheMode.STRICT_PRELOAD,
    )
    engine = PreloadEngine(cfg)
    report1 = engine.preload(topology=topology)
    assert report1.source == "local"
    assert report1.arch_id == arch.arch_id
    assert report1.hydrated_files == 3
    assert report1.autotune_files == 1
    assert report1.verified_sha256 is True

    marker = target_cache / LOADER_MANIFEST_FILENAME
    assert marker.is_file()
    loaded_marker = BundleManifest.load(marker)
    assert loaded_marker.arch.arch_id == arch.arch_id
    assert (target_cache / "k_matmul_01" / "matmul.cubin").is_file()
    assert not list(target_cache.glob(".staging-*"))

    autotune_idx = engine.load_autotune_index()
    assert "k_matmul_01/matmul.autotune.json" in autotune_idx

    # Second call uses already-hydrated fast path
    report2 = engine.preload(topology=topology)
    assert report2.hydrated_files == 0
    assert report2.autotune_files == 1

    # force=True re-hydrates files
    report3 = engine.preload(topology=topology, force=True)
    assert report3.hydrated_files == 3

    # FAIL_ON_MISS raises BundleNotFoundError when store has no matching bundle
    empty_cfg = LoaderConfig(
        store_dir=tmp_path / "empty_store",
        triton_cache_dir=tmp_path / "empty_cache",
        cache_mode=CacheMode.FAIL_ON_MISS,
    )
    with pytest.raises(BundleNotFoundError):
        PreloadEngine(empty_cfg).preload(topology=topology)
