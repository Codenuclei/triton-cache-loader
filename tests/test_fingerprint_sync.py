"""Tests for canonical architecture fingerprinting and SyncState evaluation."""

from __future__ import annotations

from dataclasses import replace

from triton_cache_loader.probe import (
    CPUDeviceInfo,
    GPUDeviceInfo,
    SyncState,
    evaluate_arch_sync,
    probe_system,
)


def _cpu() -> CPUDeviceInfo:
    return CPUDeviceInfo(
        os_name="linux",
        arch="x86_64",
        isa_tier="avx2",
        isa_flags=("sse2", "avx", "avx2"),
        logical_cores=16,
        processor_name="Test EPYC",
    )


def _gpu(
    index: int = 0,
    *,
    arch: str = "sm_86",
    cc_major: int = 8,
    cc_minor: int = 6,
    sm_count: int = 16,
    driver_version: str = "596.21",
    cuda_driver_version: int = 13020,
) -> GPUDeviceInfo:
    return GPUDeviceInfo(
        index=index,
        physical_index=index,
        vendor="nvidia",
        name=f"Test GPU {arch}",
        uuid=f"GPU-{index}",
        arch=arch,
        cc_major=cc_major,
        cc_minor=cc_minor,
        sm_count=sm_count,
        warp_size=32,
        l2_cache_bytes=1048576,
        shared_mem_per_sm_bytes=102400,
        total_memory_bytes=8 * 1024**3,
        driver_version=driver_version,
        cuda_driver_version=cuda_driver_version,
    )


def test_uninitialized_when_bundle_missing() -> None:
    topo = probe_system(gpus=[_gpu()], cpu=_cpu(), triton_version="3.2.0")
    res = evaluate_arch_sync(topo, None)
    assert res.state == SyncState.UNINITIALIZED
    assert res.synchronized is False
    assert res.bundle_arch_id is None
    assert res.live_arch_id == topo.active_fingerprint.arch_id


def test_synced_exact_match() -> None:
    topo = probe_system(gpus=[_gpu()], cpu=_cpu(), triton_version="3.2.0")
    bundle_fp = replace(topo.active_fingerprint)
    res = evaluate_arch_sync(topo, bundle_fp)
    assert res.state == SyncState.SYNCED
    assert res.synchronized is True
    assert res.live_arch_id == res.bundle_arch_id


def test_minor_drift_compatible_newer_driver_patch() -> None:
    live_topo = probe_system(
        gpus=[_gpu(driver_version="596.21", cuda_driver_version=13020)],
        cpu=_cpu(),
        triton_version="3.2.0",
    )
    bundle_topo = probe_system(
        gpus=[_gpu(driver_version="590.10", cuda_driver_version=13000)],
        cpu=_cpu(),
        triton_version="3.2.0",
    )
    res = evaluate_arch_sync(
        live_topo,
        bundle_topo.active_fingerprint,
        require_exact_driver=False,
    )
    assert res.state == SyncState.MINOR_DRIFT
    assert res.synchronized is True


def test_arch_mismatch_on_sm_arch() -> None:
    live_topo = probe_system(
        gpus=[_gpu(arch="sm_86", cc_major=8, cc_minor=6, sm_count=16)],
        cpu=_cpu(),
        triton_version="3.2.0",
    )
    bundle_topo = probe_system(
        gpus=[_gpu(arch="sm_80", cc_major=8, cc_minor=0, sm_count=16)],
        cpu=_cpu(),
        triton_version="3.2.0",
    )
    res = evaluate_arch_sync(live_topo, bundle_topo.active_fingerprint)
    assert res.state == SyncState.ARCH_MISMATCH
    assert res.synchronized is False
    assert any("Architecture mismatch" in r for r in res.reasons)


def test_arch_mismatch_on_sm_count() -> None:
    live_topo = probe_system(
        gpus=[_gpu(arch="sm_86", sm_count=16)],
        cpu=_cpu(),
        triton_version="3.2.0",
    )
    bundle_topo = probe_system(
        gpus=[_gpu(arch="sm_86", sm_count=28)],
        cpu=_cpu(),
        triton_version="3.2.0",
    )
    res = evaluate_arch_sync(live_topo, bundle_topo.active_fingerprint)
    assert res.state == SyncState.ARCH_MISMATCH
    assert res.synchronized is False
    assert any("SM count mismatch" in r for r in res.reasons)


def test_stale_driver_when_host_cuda_driver_is_older() -> None:
    live_topo = probe_system(
        gpus=[_gpu(driver_version="550.54", cuda_driver_version=12040)],
        cpu=_cpu(),
        triton_version="3.2.0",
    )
    bundle_topo = probe_system(
        gpus=[_gpu(driver_version="575.10", cuda_driver_version=12090)],
        cpu=_cpu(),
        triton_version="3.2.0",
    )
    res = evaluate_arch_sync(live_topo, bundle_topo.active_fingerprint)
    assert res.state == SyncState.STALE_DRIVER
    assert res.synchronized is False


def test_stale_driver_when_require_exact_driver_enabled() -> None:
    live_topo = probe_system(
        gpus=[_gpu(driver_version="596.21", cuda_driver_version=13020)],
        cpu=_cpu(),
        triton_version="3.2.0",
    )
    bundle_topo = probe_system(
        gpus=[_gpu(driver_version="595.00", cuda_driver_version=13020)],
        cpu=_cpu(),
        triton_version="3.2.0",
    )
    res = evaluate_arch_sync(
        live_topo,
        bundle_topo.active_fingerprint,
        require_exact_driver=True,
    )
    assert res.state == SyncState.STALE_DRIVER
    assert res.synchronized is False


def test_triton_version_mismatch() -> None:
    live_topo = probe_system(gpus=[_gpu()], cpu=_cpu(), triton_version="3.2.0")
    bundle_topo = probe_system(gpus=[_gpu()], cpu=_cpu(), triton_version="3.1.0")

    res_strict = evaluate_arch_sync(
        live_topo,
        bundle_topo.active_fingerprint,
        require_exact_triton=True,
    )
    assert res_strict.state == SyncState.TRITON_VERSION_MISMATCH
    assert res_strict.synchronized is False

    res_relaxed = evaluate_arch_sync(
        live_topo,
        bundle_topo.active_fingerprint,
        require_exact_triton=False,
    )
    assert res_relaxed.state == SyncState.SYNCED
    assert res_relaxed.synchronized is True


def test_heterogeneous_node_overrides_bundle_match() -> None:
    hetero_topo = probe_system(
        gpus=[
            _gpu(0, arch="sm_86", sm_count=16),
            _gpu(1, arch="sm_80", cc_major=8, cc_minor=0, sm_count=108),
        ],
        cpu=_cpu(),
        triton_version="3.2.0",
    )
    res = evaluate_arch_sync(hetero_topo, hetero_topo.active_fingerprint)
    assert res.state == SyncState.HETEROGENEOUS_NODE
    assert res.synchronized is False
