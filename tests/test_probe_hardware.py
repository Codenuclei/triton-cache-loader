"""Hardware probing tests for GPU, CPU, and heterogeneous topology detection."""

from __future__ import annotations

import pytest

from triton_cache_loader.probe import (
    CPUDeviceInfo,
    GPUDeviceInfo,
    probe_cpu,
    probe_gpus,
    probe_system,
)


def _make_gpu(
    index: int,
    *,
    arch: str = "sm_86",
    cc_major: int = 8,
    cc_minor: int = 6,
    sm_count: int = 16,
    vendor: str = "nvidia",
    name: str = "NVIDIA GeForce RTX 2050",
    driver_version: str = "596.21",
    cuda_driver_version: int = 13020,
) -> GPUDeviceInfo:
    return GPUDeviceInfo(
        index=index,
        physical_index=index,
        vendor=vendor,
        name=name,
        uuid=f"GPU-test-{index}",
        arch=arch,
        cc_major=cc_major,
        cc_minor=cc_minor,
        sm_count=sm_count,
        warp_size=32,
        l2_cache_bytes=1048576,
        shared_mem_per_sm_bytes=102400,
        total_memory_bytes=4 * 1024**3,
        driver_version=driver_version,
        cuda_driver_version=cuda_driver_version,
    )


def test_probe_cpu_returns_valid_info() -> None:
    cpu = probe_cpu()
    assert isinstance(cpu, CPUDeviceInfo)
    assert cpu.os_name in ("windows", "linux", "darwin") or cpu.os_name
    assert cpu.arch in ("x86_64", "aarch64") or cpu.arch
    assert cpu.logical_cores >= 1
    assert isinstance(cpu.isa_flags, tuple)
    assert cpu.isa_tier in ("avx512", "avx2", "avx", "sve", "neon", "sse2", "generic")
    as_dict = cpu.to_dict()
    assert isinstance(as_dict["isa_flags"], list)


def test_probe_gpus_and_system_on_host() -> None:
    gpus = probe_gpus()
    topology = probe_system()

    assert topology.cpu.logical_cores >= 1
    assert topology.active_fingerprint.arch_id
    assert len(topology.active_fingerprint.arch_id) == 24

    if gpus:
        first = gpus[0]
        if first.vendor == "nvidia":
            assert first.arch.startswith("sm_")
            assert first.sm_count > 0
            assert topology.active_fingerprint.backend == "cuda"
        else:
            assert topology.active_fingerprint.backend == "rocm"
        assert topology.active_fingerprint.arch == first.arch
        assert topology.active_fingerprint.sm_count == first.sm_count
    else:
        assert topology.active_fingerprint.backend == "cpu"


def test_cuda_visible_devices_minus_one_falls_back_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")

    gpus = probe_gpus()
    assert gpus == []

    topology = probe_system()
    assert topology.gpus == ()
    assert topology.is_heterogeneous is False
    assert topology.active_fingerprint.backend == "cpu"
    assert topology.active_fingerprint.arch.startswith(topology.cpu.arch)
    assert topology.active_fingerprint.sm_count == topology.cpu.logical_cores


def test_target_arch_override_cpu_forces_cpu_fingerprint() -> None:
    synthetic_gpu = _make_gpu(0)
    topology = probe_system(
        gpus=[synthetic_gpu],
        triton_version="3.2.0",
        target_arch_override="cpu",
    )
    assert len(topology.gpus) == 1
    assert topology.active_fingerprint.backend == "cpu"


def test_heterogeneous_multi_gpu_detection_different_arch() -> None:
    gpus = [
        _make_gpu(0, arch="sm_86", cc_major=8, cc_minor=6, sm_count=16, name="RTX 2050"),
        _make_gpu(1, arch="sm_80", cc_major=8, cc_minor=0, sm_count=108, name="A100"),
    ]
    topology = probe_system(gpus=gpus, triton_version="3.2.0")
    assert topology.is_heterogeneous is True
    assert topology.heterogeneity_reason is not None
    assert "sm_86" in topology.heterogeneity_reason
    assert "sm_80" in topology.heterogeneity_reason


def test_heterogeneous_multi_gpu_detection_different_sm_count() -> None:
    gpus = [
        _make_gpu(0, arch="sm_86", sm_count=16, name="RTX 2050"),
        _make_gpu(1, arch="sm_86", sm_count=28, name="RTX 3060"),
    ]
    topology = probe_system(gpus=gpus, triton_version="3.2.0")
    assert topology.is_heterogeneous is True
    assert topology.heterogeneity_reason is not None
    assert "sm=16" in topology.heterogeneity_reason
    assert "sm=28" in topology.heterogeneity_reason


def test_homogeneous_multi_gpu_is_not_heterogeneous() -> None:
    gpus = [
        _make_gpu(0, arch="sm_86", sm_count=16),
        _make_gpu(1, arch="sm_86", sm_count=16),
    ]
    topology = probe_system(gpus=gpus, triton_version="3.2.0")
    assert topology.is_heterogeneous is False
    assert topology.heterogeneity_reason is None
