"""Canonical hardware architecture fingerprinting and compatibility verification."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from triton_cache_loader.probe.cpu import CPUDeviceInfo, probe_cpu
from triton_cache_loader.probe.gpu import GPUDeviceInfo, probe_gpus

_ARCH_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_VENDOR_TO_BACKEND: Dict[str, str] = {
    "nvidia": "cuda",
    "amd": "rocm",
    "ascend": "ascend",
    "huawei": "ascend",
    "intel": "xpu",
}

_TRITON_PACKAGES: Tuple[str, ...] = (
    "triton",
    "triton-windows",
    "pytorch-triton",
    "triton-ascend",
    "pytorch-triton-xpu",
    "triton-xpu",
    "pytorch-triton-rocm",
)


class SyncState(str, Enum):
    """Result of comparing live hardware against a preloaded Triton cache manifest."""

    SYNCED = "synced"
    MINOR_DRIFT = "minor_drift"                    # e.g., newer compatible driver patch
    ARCH_MISMATCH = "arch_mismatch"                # different SM / ISA / SM count
    STALE_DRIVER = "stale_driver"                  # host CUDA driver older than compiled bundle
    TRITON_VERSION_MISMATCH = "triton_mismatch"    # Triton compiler/runtime version changed
    HETEROGENEOUS_NODE = "heterogeneous_node"      # mixed GPU architectures in same process
    CORRUPT_BUNDLE = "corrupt_bundle"              # SHA-256 verification failure
    UNINITIALIZED = "uninitialized"                # no bundle preloaded for active target


@dataclass(frozen=True)
class ArchFingerprint:
    """Canonical architecture identity used to index and verify Triton cache bundles."""

    backend: str               # "cuda", "rocm", "ascend", "xpu", "cpu"
    arch: str                  # e.g. "sm_86", "gfx942", "Ascend910B", "x86_64-avx2"
    sm_count: int              # GPU multiprocessor/CU count or CPU logical cores
    driver_version: str        # NVIDIA/ROCm/CANN driver string or OS version
    cuda_driver_version: int   # e.g. 13020
    triton_version: str        # installed Triton version or "none"
    device_name: str
    os_name: str
    arch_tag: str              # human-readable slug: cuda-sm86-sm16-drv596-triton3.2.0
    arch_id: str               # deterministic SHA-256 prefix (24 hex chars)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArchFingerprint":
        if not isinstance(data, dict):
            raise ValueError("ArchFingerprint payload must be a dictionary.")
        required_str = (
            "backend",
            "arch",
            "driver_version",
            "triton_version",
            "device_name",
            "os_name",
            "arch_tag",
            "arch_id",
        )
        for field_name in required_str:
            val = data.get(field_name)
            if not isinstance(val, str):
                raise ValueError(f"ArchFingerprint field {field_name!r} must be a string.")
            if field_name in ("backend", "arch", "triton_version", "os_name", "arch_tag", "arch_id") and not val.strip():
                raise ValueError(f"ArchFingerprint field {field_name!r} must be non-empty.")

        arch_id = data["arch_id"]
        if ".." in arch_id or not _ARCH_ID_RE.match(arch_id):
            raise ValueError(f"Invalid ArchFingerprint arch_id format: {arch_id!r}")

        for int_field in ("sm_count", "cuda_driver_version"):
            val = data.get(int_field)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"ArchFingerprint field {int_field!r} must be a non-negative integer.")

        return cls(
            backend=data["backend"],
            arch=data["arch"],
            sm_count=data["sm_count"],
            driver_version=data["driver_version"],
            cuda_driver_version=data["cuda_driver_version"],
            triton_version=data["triton_version"],
            device_name=data["device_name"],
            os_name=data["os_name"],
            arch_tag=data["arch_tag"],
            arch_id=arch_id,
        )


@dataclass(frozen=True)
class SystemTopology:
    """Complete probed hardware snapshot of the current process."""

    gpus: Tuple[GPUDeviceInfo, ...]
    cpu: CPUDeviceInfo
    triton_version: str
    active_fingerprint: ArchFingerprint
    is_heterogeneous: bool
    heterogeneity_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gpus": [g.to_dict() for g in self.gpus],
            "cpu": self.cpu.to_dict(),
            "triton_version": self.triton_version,
            "active_fingerprint": self.active_fingerprint.to_dict(),
            "is_heterogeneous": self.is_heterogeneous,
            "heterogeneity_reason": self.heterogeneity_reason,
        }


@dataclass(frozen=True)
class SyncComparisonResult:
    """Detailed outcome of checking live SystemTopology against a target ArchFingerprint."""

    state: SyncState
    synchronized: bool
    reasons: Tuple[str, ...]
    live_arch_id: str
    bundle_arch_id: Optional[str]
    live_arch_tag: str
    bundle_arch_tag: Optional[str]


def detect_triton_version() -> str:
    """Detect installed Triton package version without forcing full JIT import."""
    for pkg in _TRITON_PACKAGES:
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "none"


def get_triton_arch_support_note(backend: str, arch: str) -> str:
    """Return a concise summary of official/community Triton support for a backend/arch."""
    b = (backend or "").lower().strip()
    a = (arch or "").lower().strip()

    if "skhynix" in b or "sk_hynix" in b or "skhynix" in a or a in ("hbm", "aim", "aimx"):
        return (
            "SK hynix manufactures memory/HBM/GDDR6-AiM PIM/CXL hardware; "
            "no GPU or Triton compiler backend exists for SK hynix."
        )
    if b == "cuda":
        if a.startswith(("sm_3", "sm_5", "sm_6")):
            return (
                f"NVIDIA {arch} (Kepler/Maxwell/Pascal) is unsupported by modern OpenAI Triton "
                "(lacks FP16/BF16 Tensor Cores; CUDA 13 dropped Pascal)."
            )
        if a.startswith(("sm_70", "sm_75")):
            return (
                f"NVIDIA {arch} (Volta/Turing) is legacy/deprecated in Triton >=3.3 "
                "(MMAv1 lowering phased out; requires older Triton or community forks)."
            )
        if a.startswith(("sm_8", "sm_9")):
            return f"NVIDIA {arch} (Ampere/Ada/Hopper) is officially supported by OpenAI Triton."
        if a.startswith(("sm_10", "sm_12")):
            return (
                f"NVIDIA {arch} (Blackwell) is supported in Triton 3.x with CUDA 12.8+/13.x "
                "(note: sm_100 tcgen05 and sm_120 mma.sync/shared-memory limits diverge)."
            )
        return f"NVIDIA {arch} support depends on CUDA toolkit and Triton compiler version."
    if b == "rocm":
        if a.startswith(("gfx90a", "gfx942", "gfx950")):
            return f"AMD {arch} (CDNA) has first-class official support in triton/backends/amd."
        if a.startswith("gfx110"):
            return f"AMD {arch} (RDNA3) is supported in triton/backends/amd (WMMA)."
        if a.startswith("gfx103"):
            return (
                f"AMD {arch} (RDNA2) is not officially supported upstream; "
                "community forks or HSA_OVERRIDE_GFX_VERSION workarounds are required."
            )
        return f"AMD {arch} ROCm support depends on triton/backends/amd target lowering."
    if b == "ascend":
        return f"Huawei {arch} is supported via triton-ascend with CANN and torch_npu."
    if b == "xpu":
        return f"Intel {arch} is supported via intel-xpu-backend-for-triton (triton-xpu / pytorch-triton-xpu)."
    if b == "cpu":
        return f"CPU {arch} targets CPU/Inductor/triton-cpu execution."
    return f"No Triton support note registered for backend={backend!r}, arch={arch!r}."


def build_gpu_fingerprint(
    gpu: GPUDeviceInfo,
    triton_version: str,
    os_name: str,
) -> ArchFingerprint:
    """Build deterministic ArchFingerprint for a GPU/accelerator device."""
    vendor_key = (gpu.vendor or "").lower().strip()
    backend = _VENDOR_TO_BACKEND.get(vendor_key, vendor_key or "unknown")
    drv_major = gpu.driver_version.split(".")[0] if gpu.driver_version else "0"
    tag = (
        f"{backend}-{gpu.arch}-sm{gpu.sm_count}-"
        f"drv{drv_major}-triton{triton_version}-{os_name}"
    )
    payload = {
        "backend": backend,
        "arch": gpu.arch,
        "cc_major": gpu.cc_major,
        "cc_minor": gpu.cc_minor,
        "sm_count": gpu.sm_count,
        "warp_size": gpu.warp_size,
        "shared_mem_per_sm_bytes": gpu.shared_mem_per_sm_bytes,
        "triton_version": triton_version,
        "os_name": os_name,
    }
    arch_id = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    return ArchFingerprint(
        backend=backend,
        arch=gpu.arch,
        sm_count=gpu.sm_count,
        driver_version=gpu.driver_version,
        cuda_driver_version=gpu.cuda_driver_version,
        triton_version=triton_version,
        device_name=gpu.name,
        os_name=os_name,
        arch_tag=tag,
        arch_id=arch_id,
    )


def build_cpu_fingerprint(cpu: CPUDeviceInfo, triton_version: str) -> ArchFingerprint:
    """Build deterministic ArchFingerprint for a CPU execution environment."""
    arch = f"{cpu.arch}-{cpu.isa_tier}"
    tag = f"cpu-{arch}-c{cpu.logical_cores}-triton{triton_version}-{cpu.os_name}"
    payload = {
        "backend": "cpu",
        "arch": arch,
        "isa_flags": list(cpu.isa_flags),
        "triton_version": triton_version,
        "os_name": cpu.os_name,
    }
    arch_id = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    return ArchFingerprint(
        backend="cpu",
        arch=arch,
        sm_count=cpu.logical_cores,
        driver_version=cpu.os_name,
        cuda_driver_version=0,
        triton_version=triton_version,
        device_name=cpu.processor_name,
        os_name=cpu.os_name,
        arch_tag=tag,
        arch_id=arch_id,
    )


def probe_system(
    gpus: Optional[List[GPUDeviceInfo]] = None,
    cpu: Optional[CPUDeviceInfo] = None,
    triton_version: Optional[str] = None,
    target_arch_override: Optional[str] = None,
) -> SystemTopology:
    """Probe complete local GPU/CPU topology and compute active ArchFingerprint."""
    probed_gpus = tuple(probe_gpus() if gpus is None else gpus)
    probed_cpu = probe_cpu() if cpu is None else cpu
    t_ver = detect_triton_version() if triton_version is None else triton_version

    is_hetero = False
    hetero_reason = None
    if len(probed_gpus) > 1:
        sigs = {
            (g.vendor, g.arch, g.sm_count, g.warp_size, g.shared_mem_per_sm_bytes)
            for g in probed_gpus
        }
        if len(sigs) > 1:
            is_hetero = True
            summary = ", ".join(
                f"gpu{g.index}={g.arch}(sm={g.sm_count},warp={g.warp_size},shmem={g.shared_mem_per_sm_bytes})"
                for g in probed_gpus
            )
            hetero_reason = f"Mixed visible GPU topologies detected: {summary}"

    if target_arch_override == "cpu" or not probed_gpus:
        active_fp = build_cpu_fingerprint(probed_cpu, t_ver)
    else:
        active_fp = build_gpu_fingerprint(probed_gpus[0], t_ver, probed_cpu.os_name)

    return SystemTopology(
        gpus=probed_gpus,
        cpu=probed_cpu,
        triton_version=t_ver,
        active_fingerprint=active_fp,
        is_heterogeneous=is_hetero,
        heterogeneity_reason=hetero_reason,
    )


def evaluate_arch_sync(
    topology: SystemTopology,
    bundle_arch: Optional[ArchFingerprint],
    *,
    require_exact_driver: bool = False,
    require_exact_triton: bool = True,
) -> SyncComparisonResult:
    """Verify whether the live SystemTopology is synchronized with a loaded cache bundle."""
    live = topology.active_fingerprint
    if bundle_arch is None:
        return SyncComparisonResult(
            state=SyncState.UNINITIALIZED,
            synchronized=False,
            reasons=("No preloaded Triton cache bundle manifest found for active architecture.",),
            live_arch_id=live.arch_id,
            bundle_arch_id=None,
            live_arch_tag=live.arch_tag,
            bundle_arch_tag=None,
        )

    if topology.is_heterogeneous:
        return SyncComparisonResult(
            state=SyncState.HETEROGENEOUS_NODE,
            synchronized=False,
            reasons=(topology.heterogeneity_reason or "Heterogeneous GPU node detected.",),
            live_arch_id=live.arch_id,
            bundle_arch_id=bundle_arch.arch_id,
            live_arch_tag=live.arch_tag,
            bundle_arch_tag=bundle_arch.arch_tag,
        )

    reasons: List[str] = []
    if live.backend != bundle_arch.backend:
        reasons.append(f"Backend mismatch: live={live.backend}, bundle={bundle_arch.backend}")
    if live.arch != bundle_arch.arch:
        reasons.append(f"Architecture mismatch: live={live.arch}, bundle={bundle_arch.arch}")
    if live.backend != "cpu" and live.sm_count != bundle_arch.sm_count:
        reasons.append(
            f"SM count mismatch (autotune occupancy invalid): live={live.sm_count}, bundle={bundle_arch.sm_count}"
        )
    if reasons:
        return SyncComparisonResult(
            state=SyncState.ARCH_MISMATCH,
            synchronized=False,
            reasons=tuple(reasons),
            live_arch_id=live.arch_id,
            bundle_arch_id=bundle_arch.arch_id,
            live_arch_tag=live.arch_tag,
            bundle_arch_tag=bundle_arch.arch_tag,
        )

    if require_exact_triton and live.triton_version != bundle_arch.triton_version:
        return SyncComparisonResult(
            state=SyncState.TRITON_VERSION_MISMATCH,
            synchronized=False,
            reasons=(
                f"Triton version mismatch: live={live.triton_version}, bundle={bundle_arch.triton_version}",
            ),
            live_arch_id=live.arch_id,
            bundle_arch_id=bundle_arch.arch_id,
            live_arch_tag=live.arch_tag,
            bundle_arch_tag=bundle_arch.arch_tag,
        )

    # Check CUDA driver compatibility: host driver CUDA version must be >= bundle compiled CUDA version
    if (
        live.backend == "cuda"
        and bundle_arch.cuda_driver_version > 0
        and live.cuda_driver_version > 0
        and live.cuda_driver_version < bundle_arch.cuda_driver_version
    ):
        return SyncComparisonResult(
            state=SyncState.STALE_DRIVER,
            synchronized=False,
            reasons=(
                f"Host CUDA driver ({live.cuda_driver_version}) is older than bundle target ({bundle_arch.cuda_driver_version})",
            ),
            live_arch_id=live.arch_id,
            bundle_arch_id=bundle_arch.arch_id,
            live_arch_tag=live.arch_tag,
            bundle_arch_tag=bundle_arch.arch_tag,
        )

    if require_exact_driver and live.driver_version != bundle_arch.driver_version:
        return SyncComparisonResult(
            state=SyncState.STALE_DRIVER,
            synchronized=False,
            reasons=(
                f"Exact driver mismatch: live={live.driver_version}, bundle={bundle_arch.driver_version}",
            ),
            live_arch_id=live.arch_id,
            bundle_arch_id=bundle_arch.arch_id,
            live_arch_tag=live.arch_tag,
            bundle_arch_tag=bundle_arch.arch_tag,
        )

    if live.driver_version != bundle_arch.driver_version:
        return SyncComparisonResult(
            state=SyncState.MINOR_DRIFT,
            synchronized=True,
            reasons=(
                f"Compatible driver difference: live={live.driver_version}, bundle={bundle_arch.driver_version}",
            ),
            live_arch_id=live.arch_id,
            bundle_arch_id=bundle_arch.arch_id,
            live_arch_tag=live.arch_tag,
            bundle_arch_tag=bundle_arch.arch_tag,
        )

    return SyncComparisonResult(
        state=SyncState.SYNCED,
        synchronized=True,
        reasons=("Live hardware architecture and driver are synchronized with preloaded cache.",),
        live_arch_id=live.arch_id,
        bundle_arch_id=bundle_arch.arch_id,
        live_arch_tag=live.arch_tag,
        bundle_arch_tag=bundle_arch.arch_tag,
    )
