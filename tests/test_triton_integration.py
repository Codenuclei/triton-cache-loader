"""Integration tests for Triton CacheManager, RemoteBackend, Autotuner guard, and .pth hook."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace

import pytest

import triton_cache_loader as tcl
from triton_cache_loader.config import CacheMode, LoaderConfig, SyncPolicy
from triton_cache_loader.engine import EXECUTION_HEALTH_CHECK, METRICS, CacheMissError
from triton_cache_loader.hooks import (
    ArchArtifactRemoteBackend,
    ArchSyncedCacheManager,
    install_autotuner_guard,
    is_autotuner_guard_installed,
    uninstall_autotuner_guard,
)
from triton_cache_loader.probe import probe_system
from triton_cache_loader.store import LocalBundleStore


@pytest.fixture(autouse=True)
def _reset_global_state():
    EXECUTION_HEALTH_CHECK.reset()
    METRICS.reset()
    yield
    EXECUTION_HEALTH_CHECK.reset()
    METRICS.reset()


def _prepare_hydrated_bundle(
    tmp_path: Path,
    *,
    key: str = "k_vec_add",
    kernel_name: str = "vec_add_kernel",
    tuning_key: tuple = (1024, "float32"),
) -> tuple[Path, Path]:
    src_cache = tmp_path / "src_cache"
    kdir = src_cache / key
    kdir.mkdir(parents=True, exist_ok=True)
    cubin_path = kdir / f"{kernel_name}.cubin"
    cubin_path.write_bytes(b"ELF-VECTOR-ADD")

    # Foreign host path inside __grp__ JSON to verify local path remapping
    grp_payload = {
        f"{kernel_name}.cubin": f"/remote/build/host/triton_cache/{key}/{kernel_name}.cubin",
    }
    (kdir / f"__grp__{kernel_name}.json").write_text(
        json.dumps(grp_payload),
        encoding="utf-8",
    )

    autotune_payload = {
        str(tuning_key): {
            "best_config": {
                "kwargs": {"BLOCK_SIZE": 256},
                "num_warps": 4,
                "num_stages": 2,
            },
            "timings": [0.042],
        }
    }
    (kdir / f"{kernel_name}.autotune.json").write_text(
        json.dumps(autotune_payload),
        encoding="utf-8",
    )

    store_dir = tmp_path / "store"
    topology = probe_system()
    LocalBundleStore(store_dir).pack_from_cache_dir(src_cache, topology.active_fingerprint)

    cache_dir = tmp_path / "live_cache"
    tcl.preload(
        LoaderConfig(
            store_dir=store_dir,
            triton_cache_dir=cache_dir,
            cache_mode=CacheMode.STRICT_PRELOAD,
        )
    )
    return store_dir, cache_dir


def test_arch_synced_cache_manager_hits_remapping_and_fail_on_miss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_dir, cache_dir = _prepare_hydrated_bundle(tmp_path)
    monkeypatch.setenv("TRITON_CACHE_LOADER_STORE", str(store_dir))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("TRITON_CACHE_LOADER_MODE", CacheMode.STRICT_PRELOAD.value)
    monkeypatch.setenv("TRITON_CACHE_LOADER_SYNC_POLICY", SyncPolicy.STRICT.value)

    mgr = ArchSyncedCacheManager("k_vec_add")
    assert mgr.has_file("vec_add_kernel.cubin") is True
    resolved_file = mgr.get_file("vec_add_kernel.cubin")
    assert resolved_file is not None
    assert Path(resolved_file).read_bytes() == b"ELF-VECTOR-ADD"

    # Foreign paths in __grp__ JSON must be remapped to local cache_dir
    grp = mgr.get_group("vec_add_kernel.json")
    assert grp is not None
    assert Path(grp["vec_add_kernel.cubin"]).resolve() == (
        cache_dir / "k_vec_add" / "vec_add_kernel.cubin"
    ).resolve()

    # Overwriting existing .autotune.json is blocked in STRICT_PRELOAD
    before_prevented = METRICS.snapshot()["autotune_prevented_total"]
    autotune_file = cache_dir / "k_vec_add" / "vec_add_kernel.autotune.json"
    orig_text = autotune_file.read_text(encoding="utf-8")
    mgr.put('{"tampered": true}', "vec_add_kernel.autotune.json", binary=False)
    assert autotune_file.read_text(encoding="utf-8") == orig_text
    assert METRICS.snapshot()["autotune_prevented_total"] - before_prevented == 1

    # Path traversal is rejected
    with pytest.raises(ValueError, match="outside cache directory"):
        mgr.get_file("../escape.cubin")

    # FAIL_ON_MISS enforces CacheMissError on missing files/groups/writes
    monkeypatch.setenv("TRITON_CACHE_LOADER_MODE", CacheMode.FAIL_ON_MISS.value)
    with pytest.raises(CacheMissError):
        mgr.get_file("missing.cubin")
    with pytest.raises(CacheMissError):
        mgr.get_group("missing_grp.json")
    with pytest.raises(CacheMissError):
        mgr.put(b"new", "unseen.cubin", binary=True)


def test_arch_artifact_remote_backend_reads_and_fail_on_miss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_dir, cache_dir = _prepare_hydrated_bundle(tmp_path)
    monkeypatch.setenv("TRITON_CACHE_LOADER_STORE", str(store_dir))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("TRITON_CACHE_LOADER_MODE", CacheMode.STRICT_PRELOAD.value)
    monkeypatch.setenv("TRITON_CACHE_LOADER_SYNC_POLICY", SyncPolicy.STRICT.value)

    backend = ArchArtifactRemoteBackend("k_vec_add")
    fetched = backend.get(["vec_add_kernel.cubin", "nonexistent.bin"])
    assert fetched == {"vec_add_kernel.cubin": b"ELF-VECTOR-ADD"}

    # Remove hydrated file locally; backend.get should still serve from LocalBundleStore
    (cache_dir / "k_vec_add" / "vec_add_kernel.cubin").unlink()
    fetched_from_store = backend.get(["vec_add_kernel.cubin"])
    assert fetched_from_store == {"vec_add_kernel.cubin": b"ELF-VECTOR-ADD"}

    monkeypatch.setenv("TRITON_CACHE_LOADER_MODE", CacheMode.FAIL_ON_MISS.value)
    with pytest.raises(CacheMissError):
        backend.put("unseen.cubin", b"bytes")


def test_install_autotuner_guard_prevents_bench_fn_and_blocks_fail_on_miss(
    tmp_path: Path,
) -> None:
    tuning_key = (1024, "float32")
    store_dir, cache_dir = _prepare_hydrated_bundle(tmp_path, tuning_key=tuning_key)

    bench_calls = {"count": 0}

    class MockAutotuner:
        def __init__(self) -> None:
            self.base_fn = SimpleNamespace(__name__="vec_add_kernel")
            self.cache = {}
            self.configs_timings = {}

        def run(self, *args, **kwargs):
            return "ran"

        def check_disk_cache(self, key, configs, bench_fn):
            bench_fn()
            return False

    def fake_bench() -> None:
        bench_calls["count"] += 1

    cfg_strict = LoaderConfig(
        store_dir=store_dir,
        triton_cache_dir=cache_dir,
        cache_mode=CacheMode.STRICT_PRELOAD,
        sync_policy=SyncPolicy.STRICT,
    )
    configs = [SimpleNamespace(kwargs={"BLOCK_SIZE": 256}, num_warps=4, num_stages=2)]

    assert install_autotuner_guard(cfg_strict, autotuner_cls=MockAutotuner) is True
    assert is_autotuner_guard_installed(autotuner_cls=MockAutotuner) is True
    try:
        tuner = MockAutotuner()
        assert tuner.run() == "ran"
        hit = tuner.check_disk_cache(tuning_key, configs, fake_bench)
        assert hit is True
        assert bench_calls["count"] == 0
        assert tuner.cache[tuning_key] is configs[0]
        assert METRICS.snapshot()["autotune_prevented_total"] == 1
        assert METRICS.snapshot()["healthcheck_runs_total"] == 1

        # Unknown key in FAIL_ON_MISS raises CacheMissError without calling bench_fn
        cfg_fom = LoaderConfig(
            store_dir=store_dir,
            triton_cache_dir=cache_dir,
            cache_mode=CacheMode.FAIL_ON_MISS,
            sync_policy=SyncPolicy.STRICT,
        )
        install_autotuner_guard(cfg_fom, autotuner_cls=MockAutotuner)
        with pytest.raises(CacheMissError):
            tuner.check_disk_cache((9999, "float16"), configs, fake_bench)
        assert bench_calls["count"] == 0
    finally:
        assert uninstall_autotuner_guard(autotuner_cls=MockAutotuner) is True
        assert is_autotuner_guard_installed(autotuner_cls=MockAutotuner) is False


def test_pth_zero_touch_auto_activation_in_isolated_subprocess(tmp_path: Path) -> None:
    """Verify .pth hook auto-activates in .venv site-packages with zero explicit imports."""
    site_packages = Path(sysconfig.get_path("purelib"))
    pth_file = site_packages / "_triton_cache_loader_hook.pth"
    assert pth_file.is_file(), (
        f"Expected .pth hook in site-packages ({pth_file}), but it was not installed there!"
    )

    tuning_key = (2048, "float16")
    store_dir, _ = _prepare_hydrated_bundle(
        tmp_path,
        key="k_zero_touch",
        kernel_name="zero_touch_kernel",
        tuning_key=tuning_key,
    )
    isolated_cache_dir = tmp_path / "fresh_runtime_cache"

    # Build a mock triton.runtime.autotuner package on PYTHONPATH
    mock_site = tmp_path / "mock_triton_site"
    runtime_dir = mock_site / "triton" / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    (mock_site / "triton" / "__init__.py").write_text(
        "class Config:\n"
        "    def __init__(self, kwargs, **meta):\n"
        "        self.kwargs = kwargs\n"
        "        for k, v in meta.items():\n"
        "            setattr(self, k, v)\n",
        encoding="utf-8",
    )
    (runtime_dir / "__init__.py").write_text("", encoding="utf-8")
    (runtime_dir / "autotuner.py").write_text(
        "class Autotuner:\n"
        "    def __init__(self, name='zero_touch_kernel'):\n"
        "        self.base_fn = type('Fn', (), {'__name__': name})()\n"
        "        self.cache = {}\n"
        "        self.configs_timings = {}\n"
        "    def run(self, *args, **kwargs):\n"
        "        return 'ok'\n"
        "    def check_disk_cache(self, tuning_key, configs, bench_fn):\n"
        "        bench_fn()\n"
        "        return False\n",
        encoding="utf-8",
    )

    script = (
        "import json, os\n"
        "import triton\n"
        "from triton.runtime.autotuner import Autotuner\n"
        "bench_calls = 0\n"
        "def bench_fn():\n"
        "    global bench_calls\n"
        "    bench_calls += 1\n"
        "tuner = Autotuner('zero_touch_kernel')\n"
        "cfgs = [triton.Config({'BLOCK_SIZE': 256}, num_warps=4, num_stages=2)]\n"
        "hit = tuner.check_disk_cache((2048, 'float16'), cfgs, bench_fn)\n"
        "tuner.run()\n"
        "from triton_cache_loader.engine import METRICS\n"
        "from triton_cache_loader.hooks import is_autotuner_guard_installed, is_lazy_hook_installed\n"
        "print(json.dumps({\n"
        "    'hit': hit,\n"
        "    'bench_calls': bench_calls,\n"
        "    'triton_cache_manager': os.environ.get('TRITON_CACHE_MANAGER'),\n"
        "    'lazy_hook': is_lazy_hook_installed(),\n"
        "    'guard': is_autotuner_guard_installed(),\n"
        "    'metrics': METRICS.snapshot(),\n"
        "}))\n"
    )

    env = os.environ.copy()
    env.pop("TRITON_CACHE_LOADER_DISABLE", None)
    env["PYTHONPATH"] = str(mock_site)
    env["TRITON_CACHE_LOADER_STORE"] = str(store_dir)
    env["TRITON_CACHE_DIR"] = str(isolated_cache_dir)

    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["hit"] is True
    assert payload["bench_calls"] == 0
    assert payload["lazy_hook"] is True
    assert payload["guard"] is True
    assert (
        payload["triton_cache_manager"]
        == "triton_cache_loader.hooks.triton_manager:ArchSyncedCacheManager"
    )
    assert payload["metrics"]["healthcheck_runs_total"] == 1
    assert payload["metrics"]["autotune_prevented_total"] == 1


def test_arch_synced_cache_manager_subclasses_triton_cache_manager(tmp_path: Path) -> None:
    """Verify Triton 3.8+ strict knobs.py CacheManager subclass check passes."""
    mock_site = tmp_path / "mock_triton_cm"
    triton_rt = mock_site / "triton" / "runtime"
    triton_rt.mkdir(parents=True)
    (mock_site / "triton" / "__init__.py").write_text("", encoding="utf-8")
    (triton_rt / "__init__.py").write_text("", encoding="utf-8")
    (triton_rt / "cache.py").write_text(
        "class CacheManager:\n    pass\nclass RemoteCacheBackend:\n    pass\n",
        encoding="utf-8",
    )

    script = (
        "import json\n"
        "from triton.runtime.cache import CacheManager, RemoteCacheBackend\n"
        "from triton_cache_loader.hooks.triton_manager import ArchSyncedCacheManager, ArchArtifactRemoteBackend\n"
        "print(json.dumps({\n"
        "    'cm': issubclass(ArchSyncedCacheManager, CacheManager),\n"
        "    'rb': issubclass(ArchArtifactRemoteBackend, RemoteCacheBackend),\n"
        "}))\n"
    )
    env = os.environ.copy()
    env["TRITON_CACHE_LOADER_DISABLE"] = "1"
    env["PYTHONPATH"] = str(mock_site) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["cm"] is True
    assert payload["rb"] is True


def test_import_hook_skips_cuinit_and_respects_no_manager_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _trigger_triton_preload sets fork-safe guard and honors NO_MANAGER=1."""
    from triton_cache_loader.hooks import import_hook
    from triton_cache_loader.probe import gpu as gpu_probe

    captured = {}

    class FakePreloadEngine:
        def __init__(self, cfg) -> None:
            self.cfg = cfg

        def preload(self) -> None:
            captured["in_hook"] = os.environ.get("TRITON_CACHE_LOADER_IN_IMPORT_HOOK")

    import triton_cache_loader.engine as eng_mod

    monkeypatch.setattr(eng_mod, "PreloadEngine", FakePreloadEngine)
    monkeypatch.delenv("TRITON_CACHE_LOADER_DISABLE", raising=False)
    monkeypatch.delenv("TRITON_CACHE_MANAGER", raising=False)
    monkeypatch.setenv("TRITON_CACHE_LOADER_NO_MANAGER", "1")
    monkeypatch.delenv("TRITON_CACHE_LOADER_IN_IMPORT_HOOK", raising=False)

    cfg = LoaderConfig(store_dir=tmp_path / "s", triton_cache_dir=tmp_path / "c", auto_preload_on_import=True)
    import_hook._trigger_triton_preload(cfg)

    assert captured["in_hook"] == "1"
    assert "TRITON_CACHE_LOADER_IN_IMPORT_HOOK" not in os.environ
    assert "TRITON_CACHE_MANAGER" not in os.environ

    # Verify cuInit path is skipped cleanly when IN_IMPORT_HOOK=1
    load_calls = []
    orig_load = gpu_probe._load_shared_lib

    def spy_load(cands):
        load_calls.append(tuple(cands))
        if any("cuda" in c.lower() for c in cands):
            raise AssertionError("libcuda must not be loaded when IN_IMPORT_HOOK=1")
        return None

    monkeypatch.setattr(gpu_probe, "_load_shared_lib", spy_load)
    monkeypatch.setenv("TRITON_CACHE_LOADER_IN_IMPORT_HOOK", "1")
    assert gpu_probe._probe_nvidia_ctypes() is None
    monkeypatch.setattr(gpu_probe, "_load_shared_lib", orig_load)
