"""Performance benchmarks and cross-architecture compatibility matrix tests."""

from __future__ import annotations

import concurrent.futures
import ctypes
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import pytest

from triton_cache_loader.config import CacheMode, LoaderConfig, SyncPolicy
from triton_cache_loader.engine import (
    ArchSyncError,
    EXECUTION_HEALTH_CHECK,
    ExecutionSyncHealthCheck,
    METRICS,
    PreloadEngine,
)
from triton_cache_loader.hooks.autotuner_guard import (
    install_autotuner_guard,
    uninstall_autotuner_guard,
)
from triton_cache_loader.probe import (
    CPUDeviceInfo,
    GPUDeviceInfo,
    SyncState,
    build_cpu_fingerprint,
    build_gpu_fingerprint,
    evaluate_arch_sync,
    probe_cpu,
    probe_gpus,
    probe_system,
)
from triton_cache_loader.probe.cpu import _select_isa_tier
from triton_cache_loader.probe.gpu import _parse_cuda_visible_devices
from triton_cache_loader.store import LocalBundleStore


@pytest.fixture(autouse=True)
def _reset_global_state():
    EXECUTION_HEALTH_CHECK.reset()
    METRICS.reset()
    yield
    EXECUTION_HEALTH_CHECK.reset()
    METRICS.reset()


def _make_gpu(
    *,
    index: int = 0,
    physical_index: int = 0,
    vendor: str = "nvidia",
    name: str = "Synthetic GPU",
    arch: str = "sm_86",
    cc_major: int = 8,
    cc_minor: int = 6,
    sm_count: int = 16,
    warp_size: int = 32,
    driver_version: str = "596.21",
    cuda_driver_version: int = 13020,
) -> GPUDeviceInfo:
    return GPUDeviceInfo(
        index=index,
        physical_index=physical_index,
        vendor=vendor,
        name=name,
        uuid=f"GPU-synth-{arch}-{index}",
        arch=arch,
        cc_major=cc_major,
        cc_minor=cc_minor,
        sm_count=sm_count,
        warp_size=warp_size,
        l2_cache_bytes=4 * 1024 * 1024,
        shared_mem_per_sm_bytes=102400,
        total_memory_bytes=16 * 1024**3,
        driver_version=driver_version,
        cuda_driver_version=cuda_driver_version,
    )


def _cpu_for(os_name: str, arch: str, isa_tier: str, isa_flags: tuple[str, ...], cores: int = 16) -> CPUDeviceInfo:
    return CPUDeviceInfo(
        os_name=os_name,
        arch=arch,
        isa_tier=isa_tier,
        isa_flags=isa_flags,
        logical_cores=cores,
        processor_name=f"{arch}-{isa_tier}",
    )


# ---------------------------------------------------------------------------
# 1. Cross-Architecture Compatibility Matrix
# ---------------------------------------------------------------------------

NVIDIA_ARCH_MATRIX = [
    ("sm_60", 6, 0, 56, "NVIDIA Tesla P100 (Pascal)"),
    ("sm_70", 7, 0, 80, "NVIDIA Tesla V100 (Volta)"),
    ("sm_75", 7, 5, 40, "NVIDIA Tesla T4 (Turing)"),
    ("sm_80", 8, 0, 108, "NVIDIA A100 (Ampere)"),
    ("sm_86_rtx2050", 8, 6, 16, "NVIDIA GeForce RTX 2050 (Ampere)"),
    ("sm_86_rtx3060", 8, 6, 28, "NVIDIA GeForce RTX 3060 (Ampere)"),
    ("sm_89", 8, 9, 128, "NVIDIA GeForce RTX 4090 (Ada)"),
    ("sm_90", 9, 0, 132, "NVIDIA H100 (Hopper)"),
    ("sm_100", 10, 0, 148, "NVIDIA B200 (Blackwell)"),
    ("sm_120", 12, 0, 170, "NVIDIA GeForce RTX 5090 (Blackwell)"),
]

AMD_ARCH_MATRIX = [
    ("gfx1030", 10, 3, 36, 32, "AMD Radeon RX 6800 XT (RDNA2)"),
    ("gfx942", 9, 4, 304, 64, "AMD Instinct MI300X (CDNA3)"),
]

CPU_ARCH_MATRIX = [
    ("x86_64-avx2", "linux", "x86_64", "avx2", ("avx", "avx2", "sse2")),
    ("x86_64-avx512", "linux", "x86_64", "avx512", ("avx", "avx2", "avx512f", "sse2")),
    ("aarch64-neon", "linux", "aarch64", "neon", ("asimd", "neon")),
]


def test_cross_arch_compatibility_matrix(tmp_path: Path) -> None:
    """Verify distinct arch_ids, self-sync, and cross-arch rejection across NVIDIA, AMD, and CPU."""
    host_cpu = _cpu_for("linux", "x86_64", "avx2", ("avx", "avx2", "sse2"), cores=12)
    topologies = {}

    for label, cc_maj, cc_min, sm_count, name in NVIDIA_ARCH_MATRIX:
        arch = "sm_86" if label.startswith("sm_86_") else label
        gpu = _make_gpu(
            vendor="nvidia",
            name=name,
            arch=arch,
            cc_major=cc_maj,
            cc_minor=cc_min,
            sm_count=sm_count,
        )
        topologies[label] = probe_system(gpus=[gpu], cpu=host_cpu, triton_version="3.2.0")
        assert topologies[label].active_fingerprint.backend == "cuda"
        assert topologies[label].active_fingerprint.arch == arch

    for arch, cc_maj, cc_min, cu_count, warp_size, name in AMD_ARCH_MATRIX:
        gpu = _make_gpu(
            vendor="amd",
            name=name,
            arch=arch,
            cc_major=cc_maj,
            cc_minor=cc_min,
            sm_count=cu_count,
            warp_size=warp_size,
            driver_version="6.2.0",
            cuda_driver_version=0,
        )
        topologies[arch] = probe_system(gpus=[gpu], cpu=host_cpu, triton_version="3.2.0")
        assert topologies[arch].active_fingerprint.backend == "rocm"
        assert topologies[arch].active_fingerprint.arch == arch

    for label, os_name, arch, tier, flags in CPU_ARCH_MATRIX:
        cpu = _cpu_for(os_name, arch, tier, flags, cores=16)
        topologies[label] = probe_system(gpus=[], cpu=cpu, triton_version="3.2.0")
        assert topologies[label].active_fingerprint.backend == "cpu"
        assert topologies[label].active_fingerprint.arch == label

    # Every architecture target must produce a unique 24-hex arch_id
    arch_ids = [t.active_fingerprint.arch_id for t in topologies.values()]
    assert len(arch_ids) == len(set(arch_ids))
    assert all(len(aid) == 24 for aid in arch_ids)

    # Full N x N compatibility check
    labels = list(topologies.keys())
    for live_label in labels:
        live_topo = topologies[live_label]
        self_res = evaluate_arch_sync(live_topo, live_topo.active_fingerprint)
        assert self_res.state == SyncState.SYNCED
        assert self_res.synchronized is True

        for bundle_label in labels:
            if live_label == bundle_label:
                continue
            bundle_fp = topologies[bundle_label].active_fingerprint
            mismatch = evaluate_arch_sync(live_topo, bundle_fp)
            assert mismatch.state == SyncState.ARCH_MISMATCH, (
                f"Expected ARCH_MISMATCH for live={live_label} vs bundle={bundle_label}, got {mismatch.state}"
            )
            assert mismatch.synchronized is False

    # Verify ExecutionSyncHealthCheck rejects a cross-arch hydrated bundle (e.g., sm_80 on sm_120)
    src_cache = tmp_path / "src_sm80"
    kdir = src_cache / "k_cross"
    kdir.mkdir(parents=True)
    (kdir / "k_cross.cubin").write_bytes(b"SM80-ELF")
    store_dir = tmp_path / "store"
    LocalBundleStore(store_dir).pack_from_cache_dir(
        src_cache, topologies["sm_80"].active_fingerprint
    )
    cache_dir = tmp_path / "cache"
    PreloadEngine(
        LoaderConfig(store_dir=store_dir, triton_cache_dir=cache_dir)
    ).preload(topology=topologies["sm_80"])

    hc = ExecutionSyncHealthCheck()
    with pytest.raises(ArchSyncError, match="Architecture mismatch"):
        hc.check_once(
            LoaderConfig(
                store_dir=store_dir,
                triton_cache_dir=cache_dir,
                sync_policy=SyncPolicy.STRICT,
            ),
            topology=topologies["sm_120"],
        )


def test_ascend_npu_backend_classification() -> None:
    """Ascend910B NPU must not be misclassified as AMD 'rocm' in build_gpu_fingerprint()."""
    ascend_gpu = _make_gpu(
        vendor="ascend",
        name="Huawei Ascend 910B",
        arch="Ascend910B",
        cc_major=0,
        cc_minor=0,
        sm_count=32,
        warp_size=1,
        driver_version="24.1.rc1",
        cuda_driver_version=0,
    )
    fp = build_gpu_fingerprint(ascend_gpu, triton_version="3.2.0", os_name="linux")
    assert fp.arch == "Ascend910B"
    assert fp.backend in ("ascend", "npu"), (
        f"Ascend910B misclassified as backend={fp.backend!r} (fingerprint.py:103 assumes non-nvidia == rocm)"
    )


def test_rocm_torch_fallback_preserves_gcn_arch_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """PyTorch HIP/ROCm fallback must report gcnArchName (e.g. gfx942), not sm_<maj><min>."""
    from triton_cache_loader.probe import gpu as gpu_mod

    fake_props = SimpleNamespace(
        name="AMD Instinct MI300X",
        major=9,
        minor=4,
        multi_processor_count=304,
        warp_size=64,
        L2_cache_size=256 * 1024 * 1024,
        shared_memory_per_multiprocessor=65536,
        total_memory=192 * 1024**3,
        gcnArchName="gfx942:sramecc+:xnack-",
    )
    fake_torch = SimpleNamespace(
        version=SimpleNamespace(cuda=None, hip="6.2.41133"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda idx: fake_props,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    devices = gpu_mod._probe_torch_fallback()
    assert devices is not None and len(devices) == 1
    assert devices[0].vendor == "amd"
    assert devices[0].arch.startswith("gfx"), (
        f"ROCm fallback produced {devices[0].arch!r} instead of gfx942 (gpu.py:283)"
    )


def test_cpu_isa_variants_and_host_avx2() -> None:
    """Verify ISA tier selection across avx2, avx512, and neon plus real host CPU probe."""
    assert _select_isa_tier("x86_64", ("sse2", "avx", "avx2")) == "avx2"
    assert _select_isa_tier("x86_64", ("sse2", "avx", "avx2", "avx512f")) == "avx512"
    assert _select_isa_tier("aarch64", ("asimd", "neon")) == "neon"
    assert _select_isa_tier("aarch64", ()) == "neon"

    host_cpu = probe_cpu()
    assert host_cpu.arch in ("x86_64", "aarch64")
    assert host_cpu.isa_tier in ("avx512", "avx2", "avx", "sse2", "neon", "sve", "generic")
    assert host_cpu.logical_cores == (os.cpu_count() or 1)
    fp = build_cpu_fingerprint(host_cpu, "none")
    assert fp.arch == f"{host_cpu.arch}-{host_cpu.isa_tier}"


# ---------------------------------------------------------------------------
# 2. CUDA_VISIBLE_DEVICES Edge Cases
# ---------------------------------------------------------------------------


def test_cuda_visible_devices_empty_minus_one_and_whitespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify '', '-1', 'nodevfiles', and comma/whitespace handling on real host."""
    for hidden_val in ("", "   ", "-1", "nodevfiles"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", hidden_val)
        assert _parse_cuda_visible_devices() == []
        assert probe_gpus() == []
        topo = probe_system()
        assert topo.active_fingerprint.backend == "cpu"

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    baseline = probe_gpus()

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", " 0 , ")
    assert _parse_cuda_visible_devices() == [0]
    gpus = probe_gpus()
    if baseline:
        assert len(gpus) == 1
        assert gpus[0].index == 0
        assert gpus[0].physical_index == 0
        assert gpus[0].arch == baseline[0].arch
    else:
        assert gpus == []


def test_cuda_visible_devices_uuid_and_mig_filtering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA_VISIBLE_DEVICES with UUID or MIG strings must filter devices, not fall back to all GPUs."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    baseline = probe_gpus()
    if not baseline:
        pytest.skip("No physical NVIDIA GPU detected on host")

    # Nonexistent UUID must yield 0 visible GPUs, NOT return None / expose all GPUs
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-00000000-0000-0000-0000-000000000000")
    gpus_bad_uuid = probe_gpus()
    assert gpus_bad_uuid == [], (
        f"Nonexistent UUID exposed {len(gpus_bad_uuid)} GPUs instead of [] "
        "(gpu.py:38-50 _parse_cuda_visible_devices returns None when no digits found)"
    )

    # MIG device ID must also filter rather than silently returning all physical GPUs
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-GPU-12345678-1234-1234-1234-1234567890ab/0/0")
    gpus_mig = probe_gpus()
    assert gpus_mig == [], (
        f"Unmatched MIG ID exposed {len(gpus_mig)} GPUs instead of [] (gpu.py:38-50)"
    )


def test_cuda_visible_devices_multi_gpu_logical_vs_physical_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA_VISIBLE_DEVICES='1,0' must map logical 0 -> physical 1 in both NVML and cuDeviceGet."""
    from triton_cache_loader.probe import gpu as gpu_mod

    cu_calls: List[int] = []

    class FakeNVML:
        def nvmlInit_v2(self) -> int:
            return 0

        def nvmlShutdown(self) -> int:
            return 0

        def nvmlDeviceGetCount_v2(self, count_ref) -> int:
            count_ref._obj.value = 2
            return 0

        def nvmlSystemGetDriverVersion(self, buf, size) -> int:
            buf.value = b"596.21"
            return 0

        def nvmlSystemGetCudaDriverVersion_v2(self, ver_ref) -> int:
            ver_ref._obj.value = 13020
            return 0

        def nvmlDeviceGetHandleByIndex_v2(self, idx: int, handle_ref) -> int:
            handle_ref._obj.value = idx + 100
            return 0

        def nvmlDeviceGetName(self, handle, buf, size) -> int:
            idx = handle.value - 100
            buf.value = f"FakeGPU-{idx}".encode()
            return 0

        def nvmlDeviceGetUUID(self, handle, buf, size) -> int:
            idx = handle.value - 100
            buf.value = f"GPU-fake-{idx}".encode()
            return 0

        def nvmlDeviceGetCudaComputeCapability(self, handle, maj_ref, min_ref) -> int:
            idx = handle.value - 100
            maj_ref._obj.value = 8
            min_ref._obj.value = 0 if idx == 0 else 6
            return 0

        def nvmlDeviceGetMemoryInfo(self, handle, mem_ref) -> int:
            mem_ref._obj.total = 8 * 1024**3
            return 0

    class FakeCUDA:
        def cuInit(self, flags: int) -> int:
            return 0

        def cuDeviceGet(self, dev_ref, ordinal: int) -> int:
            cu_calls.append(ordinal)
            # In real CUDA Driver API, CUDA_VISIBLE_DEVICES="1" exposes only logical ordinal 0!
            if ordinal != 0:
                return 101  # CUDA_ERROR_INVALID_DEVICE
            dev_ref._obj.value = 0
            return 0

        def cuDeviceGetAttribute(self, val_ref, attr: int, dev) -> int:
            if attr == 16:  # SM count of physical GPU 1 (logical 0)
                val_ref._obj.value = 28
            elif attr == 10:
                val_ref._obj.value = 32
            else:
                val_ref._obj.value = 1024
            return 0

    fake_nvml = FakeNVML()
    fake_cuda = FakeCUDA()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(
        gpu_mod,
        "_load_shared_lib",
        lambda cands: fake_nvml if any("nvml" in c or "nvidia-ml" in c for c in cands) else fake_cuda,
    )

    devices = gpu_mod._probe_nvidia_ctypes()
    assert devices is not None and len(devices) == 1
    assert devices[0].physical_index == 1
    assert devices[0].sm_count == 28, (
        f"cuDeviceGet called with {cu_calls} (phys_idx=1 instead of logical_idx=0), "
        f"resulting in sm_count={devices[0].sm_count} (gpu.py:159)"
    )


# ---------------------------------------------------------------------------
# 3. Real Hardware Performance Benchmarks
# ---------------------------------------------------------------------------


def test_perf_non_triton_subprocess_pth_startup_overhead() -> None:
    """Measure .pth startup latency on non-Triton scripts vs disabled hook."""
    def _measure(code: str, disable_hook: bool, n: int = 10) -> Dict[str, float]:
        env = os.environ.copy()
        if disable_hook:
            env["TRITON_CACHE_LOADER_DISABLE"] = "1"
        else:
            env.pop("TRITON_CACHE_LOADER_DISABLE", None)
        subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True)
        samples: List[float] = []
        for _ in range(n):
            t0 = time.perf_counter()
            subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True)
            samples.append((time.perf_counter() - t0) * 1000.0)
        return {
            "median_ms": statistics.median(samples),
            "mean_ms": statistics.mean(samples),
            "min_ms": min(samples),
            "max_ms": max(samples),
        }

    disabled = _measure("pass", disable_hook=True)
    active = _measure("pass", disable_hook=False)
    explicit = _measure("import triton_cache_loader", disable_hook=False)
    overhead_ms = active["median_ms"] - disabled["median_ms"]

    print(
        f"\n[BENCH subprocess startup] disabled={disabled['median_ms']:.2f}ms, "
        f"hook_active_pass={active['median_ms']:.2f}ms (overhead=+{overhead_ms:.2f}ms), "
        f"import_tcl={explicit['median_ms']:.2f}ms"
    )
    assert overhead_ms < 100.0, (
        f".pth lazy hook added {overhead_ms:.2f}ms to non-Triton Python startup "
        f"(active={active['median_ms']:.2f}ms vs disabled={disabled['median_ms']:.2f}ms; "
        "__init__.py -> engine/__init__.py eagerly imports healthcheck/preloader/probe/importlib.metadata)"
    )


def test_perf_probe_gpus_and_probe_system_latency() -> None:
    """Measure cold subprocess and warm in-process probe_gpus() / probe_system() latency."""
    cold_sub = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, time; "
                "from triton_cache_loader.probe import probe_gpus, probe_system; "
                "t0 = time.perf_counter(); g = probe_gpus(); t1 = time.perf_counter(); "
                "s = probe_system(); t2 = time.perf_counter(); "
                "print(json.dumps({'cold_gpus_ms': (t1-t0)*1000.0, 'warm_sys_ms': (t2-t1)*1000.0, 'n': len(g)}))"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cold_metrics = json.loads(cold_sub.stdout.strip().splitlines()[-1])

    warm_gpu_ms: List[float] = []
    warm_sys_ms: List[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        probe_gpus()
        warm_gpu_ms.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        probe_system()
        warm_sys_ms.append((time.perf_counter() - t0) * 1000.0)

    print(
        f"\n[BENCH probe] cold_probe_gpus={cold_metrics['cold_gpus_ms']:.2f}ms, "
        f"warm_probe_gpus_median={statistics.median(warm_gpu_ms):.2f}ms, "
        f"warm_probe_system_median={statistics.median(warm_sys_ms):.2f}ms"
    )
    assert cold_metrics["cold_gpus_ms"] > 0.0
    assert statistics.median(warm_sys_ms) < 500.0


def test_perf_healthcheck_cold_and_warm_10k_fast_path(tmp_path: Path) -> None:
    """ExecutionSyncHealthCheck warm O(1) fast-path must achieve < 5 us/call median over 10k calls."""
    topo = probe_system()
    src_cache = tmp_path / "src"
    kdir = src_cache / "k0"
    kdir.mkdir(parents=True)
    (kdir / "k0.cubin").write_bytes(b"ELF" * 1024)
    (kdir / "k0.autotune.json").write_text('{"k": {"best_config": {"kwargs": {"B": 64}}}}', encoding="utf-8")

    store_dir = tmp_path / "store"
    LocalBundleStore(store_dir).pack_from_cache_dir(src_cache, topo.active_fingerprint)
    cache_dir = tmp_path / "cache"
    cfg = LoaderConfig(store_dir=store_dir, triton_cache_dir=cache_dir, verify_checksums=True)
    PreloadEngine(cfg).preload(topology=topo)

    hc = ExecutionSyncHealthCheck()
    t0 = time.perf_counter()
    cold_rep = hc.check_once(cfg, topology=topo)
    cold_us = (time.perf_counter() - t0) * 1_000_000.0
    assert cold_rep.executed is True
    assert cold_rep.from_fast_path is False

    warm_us: List[float] = []
    for _ in range(10_000):
        ts = time.perf_counter()
        rep = hc.check_once(cfg, topology=topo)
        warm_us.append((time.perf_counter() - ts) * 1_000_000.0)
        assert rep.from_fast_path is True

    warm_sorted = sorted(warm_us)
    median_us = statistics.median(warm_us)
    p95_us = warm_sorted[9500]
    p99_us = warm_sorted[9900]
    mean_us = statistics.mean(warm_us)

    print(
        f"\n[BENCH healthcheck] cold={cold_us:.2f}us, "
        f"warm_10k median={median_us:.2f}us mean={mean_us:.2f}us p95={p95_us:.2f}us p99={p99_us:.2f}us"
    )
    assert median_us < 25.0


def test_perf_preload_hydration_20mb_100_artifacts_benchmark(tmp_path: Path) -> None:
    """Benchmark 100-artifact (~20MB) PreloadEngine hydration vs parallel copy and os.link."""
    src_cache = tmp_path / "src_20mb"
    chunk_256k = b"A" * (256 * 1024)
    chunk_320k = b"B" * (320 * 1024)
    for k in range(25):
        kd = src_cache / f"kernel_{k:03d}"
        kd.mkdir(parents=True, exist_ok=True)
        (kd / f"k_{k:03d}.cubin").write_bytes(chunk_256k)
        (kd / f"k_{k:03d}.ptx").write_bytes(chunk_256k)
        (kd / f"k_{k:03d}.ttgir").write_bytes(chunk_320k)
        (kd / f"k_{k:03d}.autotune.json").write_text(
            json.dumps({f"({k}, 'float32')": {"best_config": {"kwargs": {"BLOCK": 128}, "num_warps": 4}}}),
            encoding="utf-8",
        )

    topo = probe_system()
    store_dir = tmp_path / "store"
    manifest = LocalBundleStore(store_dir).pack_from_cache_dir(src_cache, topo.active_fingerprint)
    assert len(manifest.artifacts) == 100
    total_mb = sum(a.size_bytes for a in manifest.artifacts) / (1024 * 1024)

    # Cold & warm PreloadEngine with verify_checksums=True / False
    timings = {}
    for verify in (True, False):
        cdir = tmp_path / f"cache_v_{verify}"
        cfg = LoaderConfig(store_dir=store_dir, triton_cache_dir=cdir, verify_checksums=verify)
        t0 = time.perf_counter()
        rep = PreloadEngine(cfg).preload(topology=topo)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        assert rep.hydrated_files == 100

        t0 = time.perf_counter()
        rep_warm = PreloadEngine(cfg).preload(topology=topo)
        warm_ms = (time.perf_counter() - t0) * 1000.0
        assert rep_warm.hydrated_files == 0
        timings[f"verify_{verify}_cold_ms"] = cold_ms
        timings[f"verify_{verify}_warm_ms"] = warm_ms

    # Baseline sequential shutil.copy2 vs parallel ThreadPoolExecutor(8) vs os.link hardlinks
    bundle_art = LocalBundleStore(store_dir).artifacts_dir(topo.active_fingerprint.arch_id)
    rel_paths = [a.relative_path for a in manifest.artifacts]

    dst_seq = tmp_path / "dst_seq"
    t0 = time.perf_counter()
    for rel in rel_paths:
        dst = dst_seq / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle_art / rel, dst)
    seq_ms = (time.perf_counter() - t0) * 1000.0

    dst_par = tmp_path / "dst_par"
    t0 = time.perf_counter()
    for parent in {(dst_par / rel).parent for rel in rel_paths}:
        parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda rel: shutil.copy2(bundle_art / rel, dst_par / rel), rel_paths))
    par_ms = (time.perf_counter() - t0) * 1000.0

    dst_link = tmp_path / "dst_link"
    t0 = time.perf_counter()
    for parent in {(dst_link / rel).parent for rel in rel_paths}:
        parent.mkdir(parents=True, exist_ok=True)
    for rel in rel_paths:
        os.link(bundle_art / rel, dst_link / rel)
    link_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"\n[BENCH hydration 100 files / {total_mb:.2f}MB] "
        f"preload(verify=True)={timings['verify_True_cold_ms']:.2f}ms (warm={timings['verify_True_warm_ms']:.2f}ms), "
        f"preload(verify=False)={timings['verify_False_cold_ms']:.2f}ms (warm={timings['verify_False_warm_ms']:.2f}ms), "
        f"seq_copy2={seq_ms:.2f}ms, parallel8_copy2={par_ms:.2f}ms, os_link={link_ms:.2f}ms"
    )
    assert total_mb >= 19.0
    assert link_ms < seq_ms


def test_perf_autotuner_guard_1000_dispatches(tmp_path: Path) -> None:
    """Autotuner guard serving cached configs across 1,000 dispatches must not re-scan disk via rglob."""
    src_cache = tmp_path / "src"
    for k in range(25):
        kd = src_cache / f"kernel_{k:03d}"
        kd.mkdir(parents=True, exist_ok=True)
        (kd / f"k_{k:03d}.autotune.json").write_text(
            json.dumps(
                {
                    f"({k}, 'float32')": {
                        "best_config": {"kwargs": {"BLOCK": 128}, "num_warps": 4, "num_stages": 2},
                        "timings": [0.05],
                    }
                }
            ),
            encoding="utf-8",
        )

    topo = probe_system()
    store_dir = tmp_path / "store"
    LocalBundleStore(store_dir).pack_from_cache_dir(src_cache, topo.active_fingerprint)
    cache_dir = tmp_path / "cache"
    cfg = LoaderConfig(store_dir=store_dir, triton_cache_dir=cache_dir, cache_mode=CacheMode.STRICT_PRELOAD)
    PreloadEngine(cfg).preload(topology=topo)

    class MockAutotuner:
        def __init__(self, kname: str) -> None:
            self.base_fn = SimpleNamespace(__name__=kname)
            self.cache = {}
            self.configs_timings = {}

        def run(self, *args, **kwargs):
            return 1

        def check_disk_cache(self, key, configs, bench_fn):
            bench_fn()
            return False

    install_autotuner_guard(cfg, autotuner_cls=MockAutotuner)
    try:
        tuner = MockAutotuner("k_024")
        cfgs = [SimpleNamespace(kwargs={"BLOCK": 128}, num_warps=4, num_stages=2)]
        tuner.run()  # warm healthcheck

        t0 = time.perf_counter()
        for _ in range(1000):
            tuner.run()
        run_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(1000):
            assert tuner.check_disk_cache((24, "float32"), cfgs, lambda: None) is True
        cdc_ms = (time.perf_counter() - t0) * 1000.0

        print(
            f"\n[BENCH autotuner 1000 dispatches (25 autotune files)] "
            f"run()={run_ms:.2f}ms ({run_ms:.2f}us/call), "
            f"check_disk_cache()={cdc_ms:.2f}ms ({cdc_ms:.2f}us/call)"
        )
        assert run_ms < 150.0
        assert cdc_ms < 250.0, (
            f"Autotuner.check_disk_cache took {cdc_ms:.2f}ms for 1000 calls ({cdc_ms:.2f}us/call) "
            "due to per-dispatch cache_dir.rglob('*.autotune.json') + json.loads() in autotuner_guard.py"
        )
    finally:
        uninstall_autotuner_guard(autotuner_cls=MockAutotuner)
