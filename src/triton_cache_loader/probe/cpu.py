"""Cross-platform CPU architecture and SIMD ISA probing for CPU/fallback Triton execution."""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
from dataclasses import dataclass, asdict
from typing import Tuple


@dataclass(frozen=True)
class CPUDeviceInfo:
    """Host CPU attributes governing CPU Triton / Inductor kernel & autotune compatibility."""

    os_name: str
    arch: str                  # e.g. "x86_64", "aarch64"
    isa_tier: str              # e.g. "avx512", "avx2", "neon", "generic"
    isa_flags: Tuple[str, ...]
    logical_cores: int
    processor_name: str

    def to_dict(self) -> dict:
        data = asdict(self)
        data["isa_flags"] = list(self.isa_flags)
        return data


def _normalize_arch(machine: str) -> str:
    m = machine.lower().strip()
    if m in ("amd64", "x86_64", "x64"):
        return "x86_64"
    if m in ("arm64", "aarch64"):
        return "aarch64"
    return m or "unknown"


def _probe_windows_isa(arch: str) -> Tuple[str, ...]:
    flags = []
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # Windows IsProcessorFeaturePresent feature IDs:
        # 10 = PF_XMMI64_INSTRUCTIONS_AVAILABLE (SSE2)
        # 39 = PF_AVX_INSTRUCTIONS_AVAILABLE
        # 40 = PF_AVX2_INSTRUCTIONS_AVAILABLE
        # 41 = PF_AVX512F_INSTRUCTIONS_AVAILABLE
        # 46 = PF_ARM_SVE_INSTRUCTIONS_AVAILABLE
        feature_map = (
            (10, "sse2"),
            (39, "avx"),
            (40, "avx2"),
            (41, "avx512f"),
        )
        for fid, label in feature_map:
            if kernel32.IsProcessorFeaturePresent(fid):
                flags.append(label)
        if arch == "aarch64" and kernel32.IsProcessorFeaturePresent(46):
            flags.append("sve")
    except Exception:
        pass
    if arch == "aarch64" and "neon" not in flags:
        flags.append("neon")
    return tuple(flags)


def _probe_linux_isa(arch: str) -> Tuple[str, ...]:
    interesting = {"sse2", "avx", "avx2", "fma", "avx512f", "avx512bw", "avx512vnni", "amx_tile", "neon", "asimd", "sve"}
    found = set()
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith(("flags", "Features")):
                    _, rhs = line.split(":", 1)
                    for tok in rhs.strip().split():
                        if tok in interesting:
                            found.add(tok)
                    break
    except OSError:
        pass
    if arch == "aarch64" and ("asimd" in found or not found):
        found.add("neon")
    return tuple(sorted(found))


def _probe_darwin_isa(arch: str) -> Tuple[str, ...]:
    found = set()
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).lower()
        for tok in ("sse2", "avx1.0", "avx2", "fma", "avx512f", "avx512bw", "avx512vnni", "amx_tile", "amx-tile"):
            if tok in out:
                if tok == "avx1.0":
                    found.add("avx")
                elif tok == "amx-tile":
                    found.add("amx_tile")
                else:
                    found.add(tok)
    except Exception:
        pass
    if arch == "aarch64":
        found.add("neon")
    return tuple(sorted(found))


def _select_isa_tier(arch: str, flags: Tuple[str, ...]) -> str:
    flag_set = set(flags)
    if "avx512f" in flag_set:
        return "avx512"
    if "avx2" in flag_set:
        return "avx2"
    if "avx" in flag_set:
        return "avx"
    if "sve" in flag_set:
        return "sve"
    if "neon" in flag_set or arch == "aarch64":
        return "neon"
    if "sse2" in flag_set:
        return "sse2"
    return "generic"


def probe_cpu() -> CPUDeviceInfo:
    """Probe host CPU architecture, core count, and SIMD ISA capabilities."""
    os_name = platform.system().lower() or "unknown"
    arch = _normalize_arch(platform.machine())
    if os_name == "windows":
        flags = _probe_windows_isa(arch)
    elif os_name == "linux":
        flags = _probe_linux_isa(arch)
    elif os_name == "darwin":
        flags = _probe_darwin_isa(arch)
    else:
        flags = ()
    return CPUDeviceInfo(
        os_name=os_name,
        arch=arch,
        isa_tier=_select_isa_tier(arch, flags),
        isa_flags=flags,
        logical_cores=os.cpu_count() or 1,
        processor_name=platform.processor() or arch,
    )
