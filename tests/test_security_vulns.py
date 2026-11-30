"""Adversarial security and concurrency edge-case tests for triton-cache-loader.

Tests are divided into:
1. Existing defense verification tests (expected to PASS).
2. Vulnerability / edge-case exposure tests (`test_vuln_*`, asserting the
   required secure invariant so they FAIL until `src/` is hardened).
"""

from __future__ import annotations

import functools
import http.server
import json
import math
import os
import sys
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest

from triton_cache_loader.config import CacheMode, LoaderConfig, SyncPolicy
from triton_cache_loader.engine import (
    EXECUTION_HEALTH_CHECK,
    METRICS,
    ArchSyncError,
    BundleNotFoundError,
    CacheMissError,
    CorruptBundleError,
    PreloadEngine,
)
from triton_cache_loader.engine.preloader import _resolve_safe_relative_path
from triton_cache_loader.hooks.autotuner_guard import (
    _build_or_match_config,
    install_autotuner_guard,
    uninstall_autotuner_guard,
)
from triton_cache_loader.hooks.triton_manager import (
    ArchSyncedCacheManager,
    _safe_child_path,
)
from triton_cache_loader.probe import probe_system
from triton_cache_loader.store import (
    ArtifactEntry,
    BundleManifest,
    LocalBundleStore,
    RemoteBundleStore,
    sha256_file,
    verify_artifacts,
)


@pytest.fixture(autouse=True)
def _reset_global_state():
    EXECUTION_HEALTH_CHECK.reset()
    METRICS.reset()
    yield
    EXECUTION_HEALTH_CHECK.reset()
    METRICS.reset()


def _make_junction(target: Path, link: Path) -> None:
    """Create a directory link without elevated privileges (NTFS junction on Windows)."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def _create_sample_bundle(
    tmp_path: Path,
    *,
    num_files: int = 3,
    payload_bytes: int = 128,
) -> Tuple[Path, Path, Any]:
    src_cache = tmp_path / "src_cache"
    kdir = src_cache / "k_sec"
    kdir.mkdir(parents=True, exist_ok=True)
    for i in range(num_files):
        (kdir / f"kernel_{i}.cubin").write_bytes(bytes([65 + (i % 26)]) * payload_bytes)
    (kdir / "vec_add_kernel.autotune.json").write_text(
        json.dumps(
            {
                "(1024, 'float32')": {
                    "best_config": {
                        "kwargs": {"BLOCK_SIZE": 256},
                        "num_warps": 4,
                        "num_stages": 2,
                    },
                    "timings": [0.05],
                }
            }
        ),
        encoding="utf-8",
    )
    topology = probe_system()
    store_dir = tmp_path / "store"
    LocalBundleStore(store_dir).pack_from_cache_dir(src_cache, topology.active_fingerprint)
    return store_dir, src_cache, topology


# =============================================================================
# PART 1: Existing Security Defenses (expected to PASS)
# =============================================================================


@pytest.mark.parametrize(
    "bad_rel",
    [
        "../escape.cubin",
        "a/../../escape.cubin",
        "..\\..\\escape.cubin",
        "/etc/passwd",
        "//server/share/evil.cubin",
        "\\\\server\\share\\evil.cubin",
        "C:\\Windows\\System32\\cmd.exe",
        "C:drive_relative.cubin",
        "",
        "   ",
    ],
)
def test_defense_manifest_rejects_path_traversal_variants(bad_rel: str) -> None:
    with pytest.raises(CorruptBundleError):
        ArtifactEntry(relative_path=bad_rel, sha256="a" * 64, size_bytes=1)


def test_defense_verify_artifacts_blocks_junction_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.bin"
    secret.write_bytes(b"TOPSECRET")

    bundle_root = tmp_path / "bundle"
    artifacts = bundle_root / "artifacts"
    artifacts.mkdir(parents=True)
    _make_junction(outside, artifacts / "escape_dir")

    arch = probe_system().active_fingerprint
    manifest = BundleManifest(
        created_at="2026-01-01T00:00:00Z",
        arch=arch,
        artifacts=[
            ArtifactEntry(
                relative_path="escape_dir/secret.bin",
                sha256=sha256_file(secret),
                size_bytes=secret.stat().st_size,
            )
        ],
    )
    manifest.save(bundle_root / "manifest.json")
    with pytest.raises(CorruptBundleError, match="escapes bundle root"):
        verify_artifacts(bundle_root, manifest)


@pytest.mark.parametrize(
    "bad_arch_id",
    ["", "   ", ".", "..", "../escape", "a/b", "a\\b", "foo..bar"],
)
def test_defense_local_store_rejects_basic_traversal_arch_ids(
    tmp_path: Path, bad_arch_id: str
) -> None:
    store = LocalBundleStore(tmp_path / "store")
    with pytest.raises(ValueError):
        store.bundle_dir(bad_arch_id)


@pytest.mark.parametrize(
    "bad_segment",
    ["../outside", "sub/../../outside", "/etc/passwd", "\\\\attacker\\share\\x"],
)
def test_defense_cache_manager_blocks_traversal_and_unc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_segment: str
) -> None:
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRITON_CACHE_LOADER_STORE", str(tmp_path / "store"))
    with pytest.raises(ValueError, match="outside cache directory"):
        ArchSyncedCacheManager(bad_segment)

    mgr = ArchSyncedCacheManager("valid_key")
    with pytest.raises(ValueError, match="outside cache directory"):
        mgr._file_path(bad_segment)


def test_defense_preloader_rejects_traversal_and_junction_escape(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _make_junction(outside, base / "junc")

    for bad in ("../evil", "/abs/path", "junc/secret.bin"):
        with pytest.raises(CorruptBundleError):
            _resolve_safe_relative_path(base, bad)


def test_defense_remote_blocks_unsupported_scheme_file_redirect_and_bad_json(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="Unsupported remote store URL scheme"):
        RemoteBundleStore("ftp://example.com/bundles")

    class _RedirectAndBadJsonHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/arch_redir/manifest.json"):
                self.send_response(302)
                self.send_header("Location", "file:///C:/Windows/win.ini")
                self.end_headers()
                return
            if self.path.endswith("/arch_badjson/manifest.json"):
                body = b"{not valid json"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectAndBadJsonHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        port = server.server_address[1]
        remote = RemoteBundleStore(f"http://127.0.0.1:{port}", timeout_s=2.0, max_retries=0)
        dest = LocalBundleStore(tmp_path / "dest")

        with pytest.raises(BundleNotFoundError):
            remote.fetch_bundle("arch_redir", dest)

        with pytest.raises(CorruptBundleError, match="Invalid manifest JSON"):
            remote.fetch_bundle("arch_badjson", dest)
    finally:
        server.shutdown()
        server.server_close()


def test_defense_healthcheck_32_threads_single_execution(tmp_path: Path) -> None:
    store_dir, _, topology = _create_sample_bundle(tmp_path)
    cache_dir = tmp_path / "cache"
    cfg = LoaderConfig(store_dir=store_dir, triton_cache_dir=cache_dir)
    PreloadEngine(cfg).preload(topology=topology)

    EXECUTION_HEALTH_CHECK.reset()
    barrier = threading.Barrier(32)

    def _worker(_: int):
        barrier.wait()
        return EXECUTION_HEALTH_CHECK.check_once(cfg, topology=topology)

    with ThreadPoolExecutor(max_workers=32) as ex:
        reports = [f.result() for f in [ex.submit(_worker, i) for i in range(32)]]

    assert sum(1 for r in reports if r.executed) == 1
    assert sum(1 for r in reports if r.from_fast_path) == 31
    assert all(r.sync_result.synchronized for r in reports)


# =============================================================================
# PART 2: Vulnerability & Edge-Case Exposures (expected to FAIL until hardened)
# =============================================================================


def test_vuln_01_local_store_arch_id_allows_windows_drive_prefix_and_colon(
    tmp_path: Path,
) -> None:
    """[VULN-01 HIGH] local_store.py:27-33 _validate_arch_id allows 'D:evil' and 'a:b'."""
    store = LocalBundleStore(tmp_path / "store")
    for evil_id in ("D:evil", "C:evil", "arch:ads"):
        with pytest.raises(ValueError, match="Invalid arch_id"):
            store.bundle_dir(evil_id)


def test_vuln_02_pack_from_cache_dir_follows_external_junction_exfiltration(
    tmp_path: Path,
) -> None:
    """[VULN-02 HIGH] local_store.py:172-184 pack_from_cache_dir traverses external junctions."""
    outside = tmp_path / "outside_secrets"
    outside.mkdir()
    (outside / "host_secret.txt").write_text("SECRET_TOKEN_123", encoding="utf-8")

    src_cache = tmp_path / "src_cache"
    src_cache.mkdir()
    _make_junction(outside, src_cache / "escape_link")

    store = LocalBundleStore(tmp_path / "store")
    arch = probe_system().active_fingerprint
    manifest = store.pack_from_cache_dir(src_cache, arch)
    packed_paths = [a.relative_path for a in manifest.artifacts]
    assert "escape_link/host_secret.txt" not in packed_paths, (
        f"Exfiltrated external file via junction into bundle: {packed_paths}"
    )


def test_vuln_03_dot_relative_path_accepted_by_validators(tmp_path: Path) -> None:
    """[VULN-03 MEDIUM] manifest.py:49-62, preloader.py:40-53, triton_manager.py:18-24 allow '.'."""
    with pytest.raises(CorruptBundleError):
        ArtifactEntry(relative_path=".", sha256="a" * 64, size_bytes=0)

    base = tmp_path / "base"
    base.mkdir()
    with pytest.raises(CorruptBundleError):
        _resolve_safe_relative_path(base, ".")

    with pytest.raises(ValueError):
        _safe_child_path(base, ".")


def test_vuln_04_cache_manager_get_group_uncaught_value_error_on_malicious_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[VULN-04 MEDIUM] triton_manager.py:161 get_group raises uncaught ValueError on traversal member key."""
    store_dir, _, topology = _create_sample_bundle(tmp_path)
    cache_dir = tmp_path / "cache"
    cfg = LoaderConfig(
        store_dir=store_dir,
        triton_cache_dir=cache_dir,
        cache_mode=CacheMode.HYBRID,
    )
    PreloadEngine(cfg).preload(topology=topology)
    kdir = cache_dir / "k_sec"
    (kdir / "__grp__bad.json").write_text(
        json.dumps({"../../escape.cubin": "/nonexistent/escape.cubin"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("TRITON_CACHE_LOADER_STORE", str(store_dir))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("TRITON_CACHE_LOADER_MODE", CacheMode.HYBRID.value)

    mgr = ArchSyncedCacheManager("k_sec")
    # Should return None or raise CacheMissError/TritonCacheLoaderError, not crash with uncaught ValueError.
    res = mgr.get_group("__grp__bad.json")
    assert res is None


@pytest.mark.skipif(sys.platform != "win32", reason="Case-insensitive filesystem bypass on Windows")
def test_vuln_05_windows_case_insensitive_autotune_overwrite_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[VULN-05 MEDIUM] triton_manager.py:103,231 case-sensitive .autotune.json check bypassed on Windows."""
    store_dir, _, topology = _create_sample_bundle(tmp_path)
    cache_dir = tmp_path / "cache"
    cfg = LoaderConfig(
        store_dir=store_dir,
        triton_cache_dir=cache_dir,
        cache_mode=CacheMode.STRICT_PRELOAD,
    )
    PreloadEngine(cfg).preload(topology=topology)

    monkeypatch.setenv("TRITON_CACHE_LOADER_STORE", str(store_dir))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("TRITON_CACHE_LOADER_MODE", CacheMode.STRICT_PRELOAD.value)

    autotune_file = cache_dir / "k_sec" / "vec_add_kernel.autotune.json"
    orig_content = autotune_file.read_text(encoding="utf-8")

    mgr = ArchSyncedCacheManager("k_sec")
    mgr.put('{"injected": true}', "vec_add_kernel.AUTOTUNE.JSON", binary=False)
    assert autotune_file.read_text(encoding="utf-8") == orig_content, (
        "Preloaded .autotune.json was overwritten via uppercase extension bypass!"
    )


def test_vuln_06_manifest_from_json_skips_arch_id_and_field_validation() -> None:
    """[VULN-06 MEDIUM] manifest.py:198-204 & fingerprint.py:48-49 accept traversal arch_id & invalid types."""
    arch_dict = probe_system().active_fingerprint.to_dict()
    arch_dict["arch_id"] = "../../evil_arch"
    arch_dict["sm_count"] = "not_an_int"
    payload = {
        "schema_version": "1.0",
        "created_at": "2026-01-01T00:00:00Z",
        "arch": arch_dict,
        "autotune_keys": 0,
        "metadata": {},
        "artifacts": [],
    }
    with pytest.raises(CorruptBundleError):
        BundleManifest.from_json(json.dumps(payload))


def test_vuln_07_load_autotune_index_fallback_follows_external_junction(
    tmp_path: Path,
) -> None:
    """[VULN-07 MEDIUM] preloader.py:225-231 load_autotune_index rglob follows external junctions."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.autotune.json").write_text('{"leaked": true}', encoding="utf-8")

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _make_junction(outside, cache_dir / "ext_junc")

    cfg = LoaderConfig(store_dir=tmp_path / "store", triton_cache_dir=cache_dir)
    index = PreloadEngine(cfg).load_autotune_index()
    assert not any("secret.autotune.json" in k for k in index), (
        f"Loaded autotune JSON from external junction: {list(index.keys())}"
    )


def test_vuln_08_remote_unbounded_manifest_read_dos(tmp_path: Path) -> None:
    """[VULN-08 HIGH] remote_store.py:150-151 unbounded resp.read() accepts multi-MB manifest DoS."""
    arch = probe_system().active_fingerprint
    huge_pad = "A" * (12 * 1024 * 1024)
    huge_manifest = json.dumps(
        {
            "schema_version": "1.0",
            "created_at": "2026-01-01T00:00:00Z",
            "arch": arch.to_dict(),
            "autotune_keys": 0,
            "metadata": {"pad": huge_pad},
            "artifacts": [],
        }
    ).encode("utf-8")

    class _HugeManifestHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(huge_manifest)))
            self.end_headers()
            self.wfile.write(huge_manifest)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HugeManifestHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        port = server.server_address[1]
        remote = RemoteBundleStore(f"http://127.0.0.1:{port}", timeout_s=5.0, max_retries=0)
        dest = LocalBundleStore(tmp_path / "dest")
        with pytest.raises((CorruptBundleError, BundleNotFoundError)):
            remote.fetch_bundle(arch.arch_id, dest)
    finally:
        server.shutdown()
        server.server_close()


def test_vuln_09_remote_artifact_exceeds_declared_size_not_aborted(tmp_path: Path) -> None:
    """[VULN-09 HIGH] remote_store.py:173-175 copyfileobj downloads 4MB even when manifest declares 16 bytes."""
    arch = probe_system().active_fingerprint
    declared_bytes = b"0123456789abcdef"
    import hashlib

    manifest_bytes = BundleManifest(
        created_at="2026-01-01T00:00:00Z",
        arch=arch,
        artifacts=[
            ArtifactEntry(
                relative_path="k/blob.cubin",
                sha256=hashlib.sha256(declared_bytes).hexdigest(),
                size_bytes=len(declared_bytes),
            )
        ],
    ).to_json().encode("utf-8")

    bytes_sent = 0
    total_stream = 4 * 1024 * 1024

    class _OversizedArtifactHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            nonlocal bytes_sent
            if self.path.endswith("/manifest.json"):
                self.send_response(200)
                self.send_header("Content-Length", str(len(manifest_bytes)))
                self.end_headers()
                self.wfile.write(manifest_bytes)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(total_stream))
            self.end_headers()
            chunk = b"X" * 65536
            for _ in range(total_stream // len(chunk)):
                try:
                    self.wfile.write(chunk)
                    bytes_sent += len(chunk)
                except OSError:
                    break

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OversizedArtifactHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        port = server.server_address[1]
        remote = RemoteBundleStore(f"http://127.0.0.1:{port}", timeout_s=5.0, max_retries=0)
        dest = LocalBundleStore(tmp_path / "dest")
        with pytest.raises(CorruptBundleError):
            remote.fetch_bundle(arch.arch_id, dest)
        assert bytes_sent < total_stream, (
            f"Client downloaded entire {bytes_sent} byte stream instead of rejecting oversized Content-Length!"
        )
    finally:
        server.shutdown()
        server.server_close()


def test_vuln_10_remote_http_redirect_ssrf_to_second_endpoint(tmp_path: Path) -> None:
    """[VULN-10 HIGH] remote_store.py:150,173 urllib follows HTTP 302 redirects to internal/arbitrary URLs (SSRF)."""
    internal_hits: List[str] = []
    arch = probe_system().active_fingerprint
    manifest_bytes = BundleManifest(
        created_at="2026-01-01T00:00:00Z",
        arch=arch,
        artifacts=[],
    ).to_json().encode("utf-8")

    class _InternalHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            internal_hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(len(manifest_bytes)))
            self.end_headers()
            self.wfile.write(manifest_bytes)

        def log_message(self, format: str, *args: object) -> None:
            return

    internal_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _InternalHandler)
    t_int = threading.Thread(target=internal_srv.serve_forever, daemon=True)
    t_int.start()
    int_port = internal_srv.server_address[1]

    class _RedirectorHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{int_port}/latest/meta-data/iam")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    ext_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectorHandler)
    t_ext = threading.Thread(target=ext_srv.serve_forever, daemon=True)
    t_ext.start()
    try:
        ext_port = ext_srv.server_address[1]
        remote = RemoteBundleStore(f"http://127.0.0.1:{ext_port}", timeout_s=2.0, max_retries=0)
        dest = LocalBundleStore(tmp_path / "dest")
        with pytest.raises((BundleNotFoundError, CorruptBundleError, urllib.error.HTTPError)):
            remote.fetch_bundle(arch.arch_id, dest)
        assert not internal_hits, f"SSRF redirect reached internal endpoint: {internal_hits}"
    finally:
        ext_srv.shutdown()
        ext_srv.server_close()
        internal_srv.shutdown()
        internal_srv.server_close()


def test_vuln_11_remote_truncated_download_accepted_when_checksums_disabled(
    tmp_path: Path,
) -> None:
    """[VULN-11 MEDIUM] remote_store.py:173-175,262 ignores Content-Length mismatch on partial download."""
    arch = probe_system().active_fingerprint
    import hashlib

    full_data = b"A" * 500
    manifest_bytes = BundleManifest(
        created_at="2026-01-01T00:00:00Z",
        arch=arch,
        artifacts=[
            ArtifactEntry(
                relative_path="k/part.cubin",
                sha256=hashlib.sha256(full_data).hexdigest(),
                size_bytes=len(full_data),
            )
        ],
    ).to_json().encode("utf-8")

    class _TruncatedHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            if self.path.endswith("/manifest.json"):
                self.send_response(200)
                self.send_header("Content-Length", str(len(manifest_bytes)))
                self.end_headers()
                self.wfile.write(manifest_bytes)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_data)))
            self.end_headers()
            self.wfile.write(b"A" * 50)
            self.wfile.flush()
            self.close_connection = True

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TruncatedHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        port = server.server_address[1]
        remote = RemoteBundleStore(f"http://127.0.0.1:{port}", timeout_s=2.0, max_retries=0)
        dest = LocalBundleStore(tmp_path / "dest")
        with pytest.raises((CorruptBundleError, BundleNotFoundError)):
            remote.fetch_bundle(arch.arch_id, dest, verify_checksums=False)
    finally:
        server.shutdown()
        server.server_close()


def test_vuln_12_preload_engine_discards_circuit_breaker_and_corrupt_not_counted(
    tmp_path: Path,
) -> None:
    """[VULN-12 MEDIUM] preloader.py:93 instantiates fresh RemoteBundleStore; corrupt bundles don't trip breaker."""
    arch = probe_system().active_fingerprint

    class _CorruptHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = b"corrupt-not-json"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CorruptHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        port = server.server_address[1]
        remote = RemoteBundleStore(
            f"http://127.0.0.1:{port}",
            timeout_s=2.0,
            max_retries=0,
            failure_threshold=2,
        )
        from triton_cache_loader.store.remote_store import CircuitBreakerOpenError

        dest = LocalBundleStore(tmp_path / "dest")
        for _ in range(2):
            with pytest.raises(CorruptBundleError):
                remote.fetch_bundle(arch.arch_id, dest)
        assert remote.circuit_open is True, (
            "Circuit breaker stayed closed after repeated CorruptBundleError responses!"
        )
        with pytest.raises(CircuitBreakerOpenError):
            remote.fetch_bundle(arch.arch_id, dest)

        # Also verify PreloadEngine preserves circuit-breaker state across instances
        cfg = LoaderConfig(
            store_dir=tmp_path / "store2",
            triton_cache_dir=tmp_path / "cache2",
            remote_url=f"http://127.0.0.1:{port}",
            request_timeout_s=2.0,
            cache_mode=CacheMode.FAIL_ON_MISS,
        )
        for _ in range(3):
            try:
                PreloadEngine(cfg).preload(topology=probe_system(), force=True)
            except (CorruptBundleError, CircuitBreakerOpenError):
                pass
        from triton_cache_loader.engine.preloader import _get_remote_store

        cached_remote = _get_remote_store(cfg.remote_url, cfg.request_timeout_s)
        assert cached_remote is not None and cached_remote.circuit_open is True
        with pytest.raises(CircuitBreakerOpenError):
            PreloadEngine(cfg).preload(topology=probe_system(), force=True)
    finally:
        server.shutdown()
        server.server_close()


def test_vuln_13_autotuner_unexpected_kwargs_and_non_dict_config_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[VULN-13 HIGH] autotuner_guard.py:119-153 builds SimpleNamespace on unexpected kwargs, bools, or strings."""
    # 1. Unexpected kwargs / non-dict kwargs
    with pytest.raises((ValueError, TypeError, CorruptBundleError)):
        res = _build_or_match_config(
            {"best_config": {"kwargs": "not_a_dict", "unexpected_kwarg": 999}},
            configs=[],
        )
        # Fails here if SimpleNamespace was returned silently
        raise AssertionError(f"Expected validation error, got {res!r}")


def test_vuln_13b_autotuner_bool_index_empty_dict_and_string_config_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[VULN-13b HIGH] autotuner_guard.py:121-153 treats bool True as index 1 and accepts string/empty configs."""
    c0 = SimpleNamespace(kwargs={"BLOCK": 32}, num_warps=2)
    c1 = SimpleNamespace(kwargs={"BLOCK": 64}, num_warps=4)

    # Boolean True passes isinstance(True, int) and selects config_list[1]!
    picked = _build_or_match_config({"best_config": True}, configs=[c0, c1])
    assert picked is not c1, "Boolean True in best_config was treated as integer index 1!"

    # String config returned directly and accepted as cache hit
    cache_dir = tmp_path / "cache"
    kdir = cache_dir / "k1"
    kdir.mkdir(parents=True)
    (kdir / "my_kernel.autotune.json").write_text(
        json.dumps({"(10,)": {"best_config": "INJECTED_STRING_NOT_A_CONFIG"}}),
        encoding="utf-8",
    )
    store_dir = tmp_path / "store"
    topo = probe_system()
    LocalBundleStore(store_dir).pack_from_cache_dir(cache_dir, topo.active_fingerprint)
    live_cache = tmp_path / "live_cache"
    cfg = LoaderConfig(store_dir=store_dir, triton_cache_dir=live_cache, cache_mode=CacheMode.HYBRID)
    PreloadEngine(cfg).preload(topology=topo)

    class _DummyAutotuner:
        def __init__(self) -> None:
            self.base_fn = SimpleNamespace(__name__="my_kernel")
            self.cache: Dict[Any, Any] = {}
            self.configs_timings: Dict[Any, Any] = {}

        def run(self, *args: Any, **kwargs: Any) -> str:
            return "ok"

    install_autotuner_guard(cfg, autotuner_cls=_DummyAutotuner)
    try:
        at = _DummyAutotuner()
        hit = at.check_disk_cache((10,), [c0, c1], lambda: None)
        assert hit is False, f"Accepted raw string as autotune config: {at.cache!r}"
    finally:
        uninstall_autotuner_guard(_DummyAutotuner)


def test_vuln_14_autotuner_accepts_nan_and_inf_timings(tmp_path: Path) -> None:
    """[VULN-14 MEDIUM] autotuner_guard.py:167,176 accepts NaN and Infinity in .autotune.json timings."""
    src_cache = tmp_path / "src_cache"
    kdir = src_cache / "k_sec"
    kdir.mkdir(parents=True)
    (kdir / "vec_add_kernel.autotune.json").write_text(
        '{"(1024, \'float32\')": {"best_config": {"kwargs": {"BLOCK_SIZE": 256}, "num_warps": 4}, "timings": [NaN, Infinity]}}',
        encoding="utf-8",
    )
    topo = probe_system()
    store_dir = tmp_path / "store"
    LocalBundleStore(store_dir).pack_from_cache_dir(src_cache, topo.active_fingerprint)

    live_cache = tmp_path / "live_cache"
    cfg = LoaderConfig(store_dir=store_dir, triton_cache_dir=live_cache, cache_mode=CacheMode.HYBRID)
    PreloadEngine(cfg).preload(topology=topo)

    class _DummyAutotuner:
        def __init__(self) -> None:
            self.base_fn = SimpleNamespace(__name__="vec_add_kernel")
            self.cache: Dict[Any, Any] = {}
            self.configs_timings: Dict[Any, Any] = {}

        def run(self, *args: Any, **kwargs: Any) -> str:
            return "ok"

    install_autotuner_guard(cfg, autotuner_cls=_DummyAutotuner)
    try:
        at = _DummyAutotuner()
        c0 = SimpleNamespace(kwargs={"BLOCK_SIZE": 256}, num_warps=4, num_stages=2)
        at.check_disk_cache((1024, "float32"), [c0], lambda: None)
        for timings in at.configs_timings.values():
            if isinstance(timings, list):
                assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in timings), (
                    f"Accepted non-finite NaN/Inf timings: {timings!r}"
                )
    finally:
        uninstall_autotuner_guard(_DummyAutotuner)


def test_vuln_15_autotuner_cross_kernel_substring_and_staging_scan(
    tmp_path: Path,
) -> None:
    """[VULN-15 MEDIUM] autotuner_guard.py:82-84,165 matches substring kernel names & scans .staging-* dirs."""
    store_dir, _, topo = _create_sample_bundle(tmp_path)
    live_cache = tmp_path / "live_cache"
    cfg = LoaderConfig(
        store_dir=store_dir,
        triton_cache_dir=live_cache,
        cache_mode=CacheMode.HYBRID,
        verify_checksums=False,
    )
    PreloadEngine(cfg).preload(topology=topo)

    # Flat .autotune.json in a .staging-temp directory for "vec_add_kernel"
    staging = live_cache / ".staging-temp"
    staging.mkdir(parents=True)
    (staging / "vec_add_kernel.autotune.json").write_text(
        json.dumps({"kwargs": {"BLOCK_SIZE": 128}, "num_warps": 8}),
        encoding="utf-8",
    )
    # Remove real file so only staging file exists, and query with unrelated kernel named "add"
    (live_cache / "k_sec" / "vec_add_kernel.autotune.json").unlink()

    class _DummyAutotuner:
        def __init__(self) -> None:
            self.base_fn = SimpleNamespace(__name__="add")
            self.cache: Dict[Any, Any] = {}
            self.configs_timings: Dict[Any, Any] = {}

        def run(self, *args: Any, **kwargs: Any) -> str:
            return "ok"

    install_autotuner_guard(cfg, autotuner_cls=_DummyAutotuner)
    try:
        at = _DummyAutotuner()
        hit = at.check_disk_cache(("unseen_key",), [], lambda: None)
        assert hit is False, (
            "Kernel 'add' matched flat file 'vec_add_kernel.autotune.json' inside .staging-temp!"
        )
    finally:
        uninstall_autotuner_guard(_DummyAutotuner)


def test_vuln_16_preload_16_threads_concurrent_race(tmp_path: Path) -> None:
    """[VULN-16 HIGH] preloader.py:132-186 16 concurrent preload() calls race on os.replace."""
    store_dir, _, topology = _create_sample_bundle(tmp_path, num_files=12, payload_bytes=4096)
    cache_dir = tmp_path / "cache"
    cfg = LoaderConfig(store_dir=store_dir, triton_cache_dir=cache_dir)

    barrier = threading.Barrier(16)

    def _run(_: int):
        barrier.wait()
        return PreloadEngine(cfg).preload(topology=topology)

    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_run, i) for i in range(16)]
        reports = [f.result() for f in futs]

    assert len(reports) == 16


def test_vuln_17_local_store_concurrent_pack_overwrite_race(tmp_path: Path) -> None:
    """[VULN-17 HIGH] local_store.py:126-140 concurrent pack_from_cache_dir(overwrite=True) races."""
    store_dir, src_cache, topology = _create_sample_bundle(tmp_path, num_files=8, payload_bytes=2048)
    store = LocalBundleStore(store_dir)

    barrier = threading.Barrier(16)

    def _run(_: int):
        barrier.wait()
        return store.pack_from_cache_dir(src_cache, topology.active_fingerprint, overwrite=True)

    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_run, i) for i in range(16)]
        manifests = [f.result() for f in futs]

    assert len(manifests) == 16


def test_vuln_18_cache_manager_concurrent_put_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[VULN-18 HIGH] triton_manager.py:27-53,98-115 16 concurrent put() calls on same file race."""
    store_dir, _, topology = _create_sample_bundle(tmp_path)
    cache_dir = tmp_path / "cache"
    cfg = LoaderConfig(
        store_dir=store_dir,
        triton_cache_dir=cache_dir,
        cache_mode=CacheMode.HYBRID,
    )
    PreloadEngine(cfg).preload(topology=topology)

    monkeypatch.setenv("TRITON_CACHE_LOADER_STORE", str(store_dir))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("TRITON_CACHE_LOADER_MODE", CacheMode.HYBRID.value)

    barrier = threading.Barrier(16)

    def _run(i: int) -> str:
        barrier.wait()
        mgr = ArchSyncedCacheManager("k_sec")
        return mgr.put(f"payload-{i}".encode("utf-8") * 50, "concurrent.cubin", binary=True)

    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_run, i) for i in range(16)]
        results = [f.result() for f in futs]

    assert len(results) == 16


def test_vuln_19_healthcheck_context_key_omits_policy_and_verification_flags(
    tmp_path: Path,
) -> None:
    """[VULN-19 HIGH] healthcheck.py:56-59,69-95 _context_key omits sync_policy & verify_checksums."""
    store_dir, _, topology = _create_sample_bundle(tmp_path)
    empty_cache = tmp_path / "unhydrated_cache"
    empty_cache.mkdir()

    cfg_warn = LoaderConfig(
        store_dir=store_dir,
        triton_cache_dir=empty_cache,
        sync_policy=SyncPolicy.WARN_FALLBACK,
    )
    cfg_strict = LoaderConfig(
        store_dir=store_dir,
        triton_cache_dir=empty_cache,
        sync_policy=SyncPolicy.STRICT,
    )

    warn_report = EXECUTION_HEALTH_CHECK.check_once(cfg_warn, topology=topology)
    assert warn_report.sync_result.synchronized is False

    # Must NOT hit fast path cached under WARN_FALLBACK and bypass STRICT enforcement!
    with pytest.raises(ArchSyncError):
        EXECUTION_HEALTH_CHECK.check_once(cfg_strict, topology=topology)


def test_vuln_20_preload_already_hydrated_skips_sha256_verification(
    tmp_path: Path,
) -> None:
    """[VULN-20 MEDIUM] preloader.py:249-268 _is_already_hydrated ignores SHA-256 when verify_checksums=True."""
    store_dir, _, topology = _create_sample_bundle(tmp_path)
    cache_dir = tmp_path / "cache"
    cfg = LoaderConfig(store_dir=store_dir, triton_cache_dir=cache_dir, verify_checksums=True)
    PreloadEngine(cfg).preload(topology=topology)

    # Same-length tampering of hydrated artifact in cache_dir
    hydrated_cubin = cache_dir / "k_sec" / "kernel_0.cubin"
    orig = hydrated_cubin.read_bytes()
    tampered = b"\x00" * len(orig)
    assert len(tampered) == len(orig) and tampered != orig
    hydrated_cubin.write_bytes(tampered)

    # Should detect SHA-256 mismatch and rehydrate (or raise), NOT silently trust size-only match!
    PreloadEngine(cfg).preload(topology=topology, force=False)
    assert hydrated_cubin.read_bytes() == orig, (
        "Tampered hydrated artifact with matching file size was NOT detected by preload(force=False)!"
    )
