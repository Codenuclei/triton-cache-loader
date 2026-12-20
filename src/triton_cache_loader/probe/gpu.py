"""Zero-dependency GPU topology probing via NVML, CUDA Driver API, ROCm, Ascend, Intel XPU, and PyTorch fallback."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class GPUDeviceInfo:
    """Hardware attributes required to determine Triton binary & autotune compatibility."""

    index: int
    physical_index: int
    vendor: str
    name: str
    uuid: str
    arch: str                      # e.g. "sm_86", "gfx942", "Ascend910B"
    cc_major: int
    cc_minor: int
    sm_count: int
    warp_size: int
    l2_cache_bytes: int
    shared_mem_per_sm_bytes: int
    total_memory_bytes: int
    driver_version: str
    cuda_driver_version: int       # e.g. 13020 for CUDA 13.2

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_visible_tokens(env_var: str) -> Optional[List[str]]:
    """Parse a comma-separated device visibility env var into raw tokens.

    Returns:
        None if the environment variable is unset.
        [] if explicitly empty, "-1", or "nodevfiles" (hide all devices).
        List[str] of non-empty device selectors in caller order otherwise.
    """
    raw = os.environ.get(env_var)
    if raw is None:
        return None
    stripped = raw.strip()
    if stripped == "" or stripped == "-1" or stripped.lower() == "nodevfiles":
        return []
    tokens: List[str] = []
    for part in stripped.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok == "-1" or tok.lower() == "nodevfiles":
            if not tokens:
                return []
            break
        tokens.append(tok)
    return tokens


def _parse_cuda_visible_tokens() -> Optional[List[str]]:
    """Parse CUDA_VISIBLE_DEVICES into raw tokens (indices, GPU-... UUIDs, MIG-... IDs)."""
    return _parse_visible_tokens("CUDA_VISIBLE_DEVICES")


def _parse_cuda_visible_devices() -> Optional[List[int]]:
    """Parse CUDA_VISIBLE_DEVICES integer ordinals.

    Returns:
        None only when CUDA_VISIBLE_DEVICES is unset.
        [] when CUDA_VISIBLE_DEVICES hides all devices or contains only non-integer selectors.
        List[int] of integer device indices when integer ordinals are present.
    """
    tokens = _parse_cuda_visible_tokens()
    if tokens is None:
        return None
    if not tokens:
        return []
    return [int(tok) for tok in tokens if tok.isdigit()]


def _load_shared_lib(candidates: Sequence[str]) -> Optional[ctypes.CDLL]:
    loader = ctypes.WinDLL if platform.system() == "Windows" else ctypes.CDLL
    for candidate in candidates:
        try:
            return loader(candidate)
        except OSError:
            continue
    return None


def _match_nvidia_uuid(token: str, uuid_map: Dict[str, int]) -> Optional[int]:
    """Match a CUDA_VISIBLE_DEVICES UUID/MIG token against known physical GPU UUIDs."""
    tok_lower = token.lower()
    for uuid_str, phys_idx in uuid_map.items():
        if uuid_str.lower() == tok_lower:
            return phys_idx
    if tok_lower.startswith("gpu-") and len(tok_lower) >= 12:
        matches = [phys_idx for uuid_str, phys_idx in uuid_map.items() if uuid_str.lower().startswith(tok_lower)]
        if len(matches) == 1:
            return matches[0]
    return None


def _probe_nvidia_cu_attrs_isolated(
    cuda_candidates: Sequence[str],
    cu_ordinals: Sequence[int],
) -> Dict[int, Tuple[int, int, int, int, int, int]]:
    """Query CUDA driver device attributes in a throwaway subprocess so the parent stays fork-safe."""
    if not cu_ordinals:
        return {}
    helper = (
        "import ctypes, json, platform\n"
        f"cands = {list(cuda_candidates)!r}\n"
        f"ords = {list(cu_ordinals)!r}\n"
        "loader = ctypes.WinDLL if platform.system() == 'Windows' else ctypes.CDLL\n"
        "cu = None\n"
        "for c in cands:\n"
        "    try:\n"
        "        cu = loader(c); break\n"
        "    except OSError:\n"
        "        pass\n"
        "out = {}\n"
        "if cu is not None and cu.cuInit(0) == 0:\n"
        "    for o in ords:\n"
        "        d = ctypes.c_int()\n"
        "        if cu.cuDeviceGet(ctypes.byref(d), o) == 0:\n"
        "            v = ctypes.c_int()\n"
        "            def g(attr):\n"
        "                return int(v.value) if cu.cuDeviceGetAttribute(ctypes.byref(v), attr, d) == 0 else 0\n"
        "            out[str(o)] = [g(16), g(10) or 32, g(38), g(81), g(75), g(76)]\n"
        "print(json.dumps(out))\n"
    )
    try:
        raw = subprocess.check_output(
            [sys.executable, "-c", helper],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        )
        data = json.loads(raw.strip().splitlines()[-1])
        return {int(k): tuple(int(x) for x in vals) for k, vals in data.items()}
    except Exception:
        return {}


def _probe_nvidia_ctypes() -> Optional[List[GPUDeviceInfo]]:
    nvml_candidates = (
        [r"C:\Windows\System32\nvml.dll", "nvml.dll"]
        if platform.system() == "Windows"
        else ["libnvidia-ml.so.1", "libnvidia-ml.so"]
    )
    cuda_candidates = (
        ["nvcuda.dll", r"C:\Windows\System32\nvcuda.dll"]
        if platform.system() == "Windows"
        else ["libcuda.so.1", "libcuda.so"]
    )

    nvml = _load_shared_lib(nvml_candidates)
    if nvml is None:
        return None

    if nvml.nvmlInit_v2() != 0:
        return None

    cu_ready = False
    use_isolated_cu = (
        os.environ.get("TRITON_CACHE_LOADER_NO_CUINIT") != "1"
        and os.environ.get("TRITON_CACHE_LOADER_IN_IMPORT_HOOK") == "1"
    )
    allow_inproc_cu = (
        os.environ.get("TRITON_CACHE_LOADER_NO_CUINIT") != "1"
        and not use_isolated_cu
    )
    cu = _load_shared_lib(cuda_candidates) if allow_inproc_cu else None
    if cu is not None:
        try:
            cu_ready = cu.cuInit(0) == 0
        except Exception:
            cu_ready = False

    try:
        total_count = ctypes.c_uint()
        if nvml.nvmlDeviceGetCount_v2(ctypes.byref(total_count)) != 0:
            return None

        tokens = _parse_cuda_visible_tokens()
        if tokens is not None and len(tokens) == 0:
            return []

        drv_buf = ctypes.create_string_buffer(80)
        driver_version = (
            drv_buf.value.decode("utf-8", errors="replace")
            if nvml.nvmlSystemGetDriverVersion(drv_buf, 80) == 0
            else "unknown"
        )
        cuda_drv_ver = ctypes.c_int(0)
        if hasattr(nvml, "nvmlSystemGetCudaDriverVersion_v2"):
            nvml.nvmlSystemGetCudaDriverVersion_v2(ctypes.byref(cuda_drv_ver))

        # Resolve physical indices (or MIG handles) in CUDA_VISIBLE_DEVICES order.
        # Entries are (phys_idx, preloaded_handle_or_None, override_uuid_or_None).
        resolved_targets: List[Tuple[int, Optional[ctypes.c_void_p], Optional[str]]] = []
        if tokens is None:
            resolved_targets = [(idx, None, None) for idx in range(total_count.value)]
        elif all(tok.isdigit() for tok in tokens):
            for tok in tokens:
                idx = int(tok)
                if 0 <= idx < total_count.value:
                    resolved_targets.append((idx, None, None))
        else:
            uuid_map: Dict[str, int] = {}
            cached_handles: Dict[int, ctypes.c_void_p] = {}
            cached_uuids: Dict[int, str] = {}
            for phys_idx in range(total_count.value):
                h = ctypes.c_void_p()
                if nvml.nvmlDeviceGetHandleByIndex_v2(phys_idx, ctypes.byref(h)) == 0:
                    cached_handles[phys_idx] = h
                    u_buf = ctypes.create_string_buffer(96)
                    if nvml.nvmlDeviceGetUUID(h, u_buf, 96) == 0:
                        u_str = u_buf.value.decode("utf-8", errors="replace")
                        cached_uuids[phys_idx] = u_str
                        uuid_map[u_str] = phys_idx

            for tok in tokens:
                if tok.isdigit():
                    idx = int(tok)
                    if 0 <= idx < total_count.value:
                        resolved_targets.append((idx, cached_handles.get(idx), cached_uuids.get(idx)))
                    continue
                matched_phys = _match_nvidia_uuid(tok, uuid_map)
                if matched_phys is not None:
                    resolved_targets.append(
                        (matched_phys, cached_handles.get(matched_phys), cached_uuids.get(matched_phys))
                    )
                    continue
                if tok.startswith("MIG-") and hasattr(nvml, "nvmlDeviceGetHandleByUUID"):
                    mig_handle = ctypes.c_void_p()
                    if nvml.nvmlDeviceGetHandleByUUID(tok.encode("utf-8"), ctypes.byref(mig_handle)) == 0:
                        mig_idx = ctypes.c_uint(0)
                        if hasattr(nvml, "nvmlDeviceGetIndex") and nvml.nvmlDeviceGetIndex(mig_handle, ctypes.byref(mig_idx)) == 0:
                            resolved_targets.append((int(mig_idx.value), mig_handle, tok))
                        else:
                            resolved_targets.append((len(resolved_targets), mig_handle, tok))

        isolated_cu_attrs: Dict[int, Tuple[int, int, int, int, int, int]] = {}
        if use_isolated_cu and resolved_targets:
            cu_ords = [
                (logical_idx if tokens is not None else phys_idx)
                for logical_idx, (phys_idx, _, _) in enumerate(resolved_targets)
            ]
            isolated_cu_attrs = _probe_nvidia_cu_attrs_isolated(cuda_candidates, cu_ords)

        devices: List[GPUDeviceInfo] = []
        for logical_idx, (phys_idx, pre_handle, pre_uuid) in enumerate(resolved_targets):
            if pre_handle is not None:
                handle = pre_handle
            else:
                handle = ctypes.c_void_p()
                if nvml.nvmlDeviceGetHandleByIndex_v2(phys_idx, ctypes.byref(handle)) != 0:
                    continue

            name_buf = ctypes.create_string_buffer(128)
            name = (
                name_buf.value.decode("utf-8", errors="replace")
                if nvml.nvmlDeviceGetName(handle, name_buf, 128) == 0
                else f"NVIDIA-GPU-{phys_idx}"
            )

            if pre_uuid is not None:
                uuid = pre_uuid
            else:
                uuid_buf = ctypes.create_string_buffer(96)
                uuid = (
                    uuid_buf.value.decode("utf-8", errors="replace")
                    if nvml.nvmlDeviceGetUUID(handle, uuid_buf, 96) == 0
                    else f"GPU-{phys_idx}"
                )

            cc_maj, cc_min = ctypes.c_int(0), ctypes.c_int(0)
            if hasattr(nvml, "nvmlDeviceGetCudaComputeCapability"):
                nvml.nvmlDeviceGetCudaComputeCapability(
                    handle, ctypes.byref(cc_maj), ctypes.byref(cc_min)
                )

            class _NvmlMemory(ctypes.Structure):
                _fields_ = [
                    ("total", ctypes.c_ulonglong),
                    ("free", ctypes.c_ulonglong),
                    ("used", ctypes.c_ulonglong),
                ]

            mem = _NvmlMemory()
            total_mem = (
                int(mem.total) if nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) == 0 else 0
            )

            sm_count = 0
            warp_size = 32
            l2_bytes = 0
            shmem_per_sm = 0
            cu_ordinal = logical_idx if tokens is not None else phys_idx
            if cu_ordinal in isolated_cu_attrs:
                sm_count, warp_size, l2_bytes, shmem_per_sm, iso_maj, iso_min = isolated_cu_attrs[cu_ordinal]
                if cc_maj.value == 0 and iso_maj > 0:
                    cc_maj.value, cc_min.value = iso_maj, iso_min
            elif cu_ready and cu is not None:
                cu_dev = ctypes.c_int()
                # When CUDA_VISIBLE_DEVICES is set, the CUDA Driver API enumerates ONLY visible
                # devices 0..N-1 by logical index, not physical index.
                if cu.cuDeviceGet(ctypes.byref(cu_dev), cu_ordinal) == 0:
                    val = ctypes.c_int()
                    # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
                    if cu.cuDeviceGetAttribute(ctypes.byref(val), 16, cu_dev) == 0:
                        sm_count = int(val.value)
                    # CU_DEVICE_ATTRIBUTE_WARP_SIZE = 10
                    if cu.cuDeviceGetAttribute(ctypes.byref(val), 10, cu_dev) == 0:
                        warp_size = int(val.value)
                    # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38
                    if cu.cuDeviceGetAttribute(ctypes.byref(val), 38, cu_dev) == 0:
                        l2_bytes = int(val.value)
                    # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81
                    if cu.cuDeviceGetAttribute(ctypes.byref(val), 81, cu_dev) == 0:
                        shmem_per_sm = int(val.value)
                    if cc_maj.value == 0:
                        if cu.cuDeviceGetAttribute(ctypes.byref(val), 75, cu_dev) == 0:
                            cc_maj.value = int(val.value)
                        if cu.cuDeviceGetAttribute(ctypes.byref(val), 76, cu_dev) == 0:
                            cc_min.value = int(val.value)

            arch = f"sm_{cc_maj.value}{cc_min.value}" if cc_maj.value > 0 else "sm_unknown"
            devices.append(
                GPUDeviceInfo(
                    index=logical_idx,
                    physical_index=phys_idx,
                    vendor="nvidia",
                    name=name,
                    uuid=uuid,
                    arch=arch,
                    cc_major=int(cc_maj.value),
                    cc_minor=int(cc_min.value),
                    sm_count=sm_count,
                    warp_size=warp_size,
                    l2_cache_bytes=l2_bytes,
                    shared_mem_per_sm_bytes=shmem_per_sm,
                    total_memory_bytes=total_mem,
                    driver_version=driver_version,
                    cuda_driver_version=int(cuda_drv_ver.value),
                )
            )
        return devices
    finally:
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass


def _probe_nvidia_smi() -> Optional[List[GPUDeviceInfo]]:
    tokens = _parse_cuda_visible_tokens()
    if tokens is not None and len(tokens) == 0:
        return []

    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=index,name,uuid,compute_cap,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        )
    except Exception:
        return None

    rows: List[Tuple[int, str, str, int, int, int, str]] = []
    by_idx: Dict[int, Tuple[int, str, str, int, int, int, str]] = {}
    uuid_map: Dict[str, int] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6 or not parts[0].isdigit():
            continue
        phys_idx = int(parts[0])
        cc_parts = parts[3].split(".")
        cc_maj = int(cc_parts[0]) if cc_parts and cc_parts[0].isdigit() else 0
        cc_min = int(cc_parts[1]) if len(cc_parts) > 1 and cc_parts[1].isdigit() else 0
        mem_mib = int(float(parts[4])) if parts[4].replace(".", "", 1).isdigit() else 0
        row = (phys_idx, parts[1], parts[2], cc_maj, cc_min, mem_mib * 1024 * 1024, parts[5])
        rows.append(row)
        by_idx[phys_idx] = row
        uuid_map[parts[2]] = phys_idx

    selected_rows: List[Tuple[int, str, str, int, int, int, str]] = []
    if tokens is None:
        selected_rows = rows
    else:
        for tok in tokens:
            if tok.isdigit():
                row = by_idx.get(int(tok))
                if row is not None:
                    selected_rows.append(row)
            else:
                matched = _match_nvidia_uuid(tok, uuid_map)
                if matched is not None and matched in by_idx:
                    selected_rows.append(by_idx[matched])

    devices: List[GPUDeviceInfo] = []
    for logical_idx, (phys_idx, name, uuid, cc_maj, cc_min, total_mem, drv_ver) in enumerate(selected_rows):
        arch = f"sm_{cc_maj}{cc_min}" if cc_maj > 0 else "sm_unknown"
        devices.append(
            GPUDeviceInfo(
                index=logical_idx,
                physical_index=phys_idx,
                vendor="nvidia",
                name=name,
                uuid=uuid,
                arch=arch,
                cc_major=cc_maj,
                cc_minor=cc_min,
                sm_count=0,
                warp_size=32,
                l2_cache_bytes=0,
                shared_mem_per_sm_bytes=0,
                total_memory_bytes=total_mem,
                driver_version=drv_ver,
                cuda_driver_version=0,
            )
        )
    return devices


def _hsa_override_to_gfx() -> Optional[Tuple[str, int, int]]:
    """Map HSA_OVERRIDE_GFX_VERSION (e.g. '10.3.0', '9.4.2') to (gfx_arch, cc_major, cc_minor)."""
    raw = os.environ.get("HSA_OVERRIDE_GFX_VERSION", "").strip()
    if not raw:
        return None
    parts = raw.split(".")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return None
    maj = int(parts[0])
    minor = int(parts[1])
    step = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
    return (f"gfx{maj}{minor:x}{step:x}", maj, minor)


def _gfx_from_target_version(target_ver: int) -> Tuple[str, int, int]:
    """Decode Linux KFD gfx_target_version integer (e.g. 90402 -> ('gfx942', 9, 4))."""
    if target_ver <= 0:
        return ("gfx_unknown", 0, 0)
    maj = target_ver // 10000
    minor = (target_ver // 100) % 100
    step = target_ver % 100
    return (f"gfx{maj}{minor:x}{step:x}", maj, minor)


def _parse_gfx_cc(gfx_arch: str) -> Tuple[int, int]:
    """Extract (cc_major, cc_minor) from a gfx architecture string like 'gfx942' or 'gfx1030'."""
    m = re.match(r"^gfx(\d+)([0-9a-fA-F])([0-9a-fA-F])$", gfx_arch.strip())
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2), 16))


def _filter_by_visible_tokens(
    devices: List[GPUDeviceInfo],
    tokens: Optional[List[str]],
) -> List[GPUDeviceInfo]:
    """Filter and reorder devices according to visible device tokens."""
    if tokens is None:
        return devices
    if not tokens:
        return []
    by_phys = {d.physical_index: d for d in devices}
    by_uuid = {d.uuid.lower(): d for d in devices if d.uuid}
    selected: List[GPUDeviceInfo] = []
    for tok in tokens:
        base_tok = tok.split(".", 1)[0]
        match: Optional[GPUDeviceInfo] = None
        if base_tok.isdigit():
            match = by_phys.get(int(base_tok))
        elif tok.lower() in by_uuid:
            match = by_uuid[tok.lower()]
        if match is not None:
            selected.append(
                GPUDeviceInfo(
                    index=len(selected),
                    physical_index=match.physical_index,
                    vendor=match.vendor,
                    name=match.name,
                    uuid=match.uuid,
                    arch=match.arch,
                    cc_major=match.cc_major,
                    cc_minor=match.cc_minor,
                    sm_count=match.sm_count,
                    warp_size=match.warp_size,
                    l2_cache_bytes=match.l2_cache_bytes,
                    shared_mem_per_sm_bytes=match.shared_mem_per_sm_bytes,
                    total_memory_bytes=match.total_memory_bytes,
                    driver_version=match.driver_version,
                    cuda_driver_version=match.cuda_driver_version,
                )
            )
    return selected


def _probe_amd_rocm() -> Optional[List[GPUDeviceInfo]]:
    """Probe AMD ROCm GPUs via visibility env vars, amd-smi, rocm-smi, or Linux KFD sysfs."""
    rocr_tokens = _parse_visible_tokens("ROCR_VISIBLE_DEVICES")
    hip_tokens = _parse_visible_tokens("HIP_VISIBLE_DEVICES")
    if (rocr_tokens is not None and len(rocr_tokens) == 0) or (
        hip_tokens is not None and len(hip_tokens) == 0
    ):
        return []

    override = _hsa_override_to_gfx()
    raw_devices: List[GPUDeviceInfo] = []

    amd_smi = shutil.which("amd-smi")
    if amd_smi:
        try:
            out = subprocess.check_output(
                [amd_smi, "list", "--json"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3.0,
            )
            payload = json.loads(out)
            entries = (
                payload
                if isinstance(payload, list)
                else payload.get("gpu_list", payload.get("devices", []))
                if isinstance(payload, dict)
                else []
            )
            for idx, item in enumerate(entries):
                if not isinstance(item, dict):
                    continue
                phys_idx = int(item.get("gpu", idx))
                asic = item.get("asic", {}) if isinstance(item.get("asic"), dict) else {}
                vram = item.get("vram", {}) if isinstance(item.get("vram"), dict) else {}
                driver = item.get("driver", {}) if isinstance(item.get("driver"), dict) else {}
                name = str(asic.get("market_name") or item.get("name") or f"AMD-GPU-{phys_idx}")
                uuid = str(asic.get("asic_serial") or item.get("uuid") or f"AMD-{phys_idx}")
                gfx_arch = str(asic.get("target_graphics_version") or item.get("gfx_version") or "gfx_unknown").split(":", 1)[0]
                if override is not None:
                    gfx_arch, cc_maj, cc_min = override
                else:
                    cc_maj, cc_min = _parse_gfx_cc(gfx_arch)
                warp_size = 32 if gfx_arch.startswith(("gfx10", "gfx11", "gfx12")) else 64
                vram_val = vram.get("size", {}).get("value", 0) if isinstance(vram.get("size"), dict) else vram.get("size", 0)
                total_mem = int(vram_val) * 1024 * 1024 if isinstance(vram_val, (int, float)) else 0
                drv_ver = str(driver.get("version") or "rocm")
                raw_devices.append(
                    GPUDeviceInfo(
                        index=len(raw_devices),
                        physical_index=phys_idx,
                        vendor="amd",
                        name=name,
                        uuid=uuid,
                        arch=gfx_arch,
                        cc_major=cc_maj,
                        cc_minor=cc_min,
                        sm_count=int(asic.get("cu_count", 0) or 0),
                        warp_size=warp_size,
                        l2_cache_bytes=0,
                        shared_mem_per_sm_bytes=65536,
                        total_memory_bytes=total_mem,
                        driver_version=drv_ver,
                        cuda_driver_version=0,
                    )
                )
        except Exception:
            raw_devices = []

    if not raw_devices:
        rocm_smi = shutil.which("rocm-smi")
        if rocm_smi:
            try:
                out = subprocess.check_output(
                    [rocm_smi, "--showproductname", "--showid", "--showdriverversion", "--json"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=3.0,
                )
                payload = json.loads(out)
                if isinstance(payload, dict):
                    sys_info = payload.get("system", {})
                    drv_ver = str(
                        sys_info.get("Driver version", "rocm")
                        if isinstance(sys_info, dict)
                        else "rocm"
                    )
                    for key, info in sorted(payload.items()):
                        if not key.startswith("card") or not isinstance(info, dict):
                            continue
                        idx_str = key[4:]
                        phys_idx = int(idx_str) if idx_str.isdigit() else len(raw_devices)
                        name = str(
                            info.get("Card Series")
                            or info.get("Card Model")
                            or f"AMD-GPU-{phys_idx}"
                        )
                        uuid = str(info.get("Unique ID") or f"AMD-{phys_idx}")
                        gfx_raw = str(info.get("GFX Version") or info.get("Device ID") or "gfx_unknown")
                        gfx_arch = gfx_raw.split(":", 1)[0] if gfx_raw.startswith("gfx") else "gfx_unknown"
                        if override is not None:
                            gfx_arch, cc_maj, cc_min = override
                        else:
                            cc_maj, cc_min = _parse_gfx_cc(gfx_arch)
                        warp_size = 32 if gfx_arch.startswith(("gfx10", "gfx11", "gfx12")) else 64
                        raw_devices.append(
                            GPUDeviceInfo(
                                index=len(raw_devices),
                                physical_index=phys_idx,
                                vendor="amd",
                                name=name,
                                uuid=uuid,
                                arch=gfx_arch,
                                cc_major=cc_maj,
                                cc_minor=cc_min,
                                sm_count=0,
                                warp_size=warp_size,
                                l2_cache_bytes=0,
                                shared_mem_per_sm_bytes=65536,
                                total_memory_bytes=0,
                                driver_version=drv_ver,
                                cuda_driver_version=0,
                            )
                        )
            except Exception:
                raw_devices = []

    if not raw_devices:
        kfd_nodes = Path("/sys/class/kfd/kfd/topology/nodes")
        if kfd_nodes.is_dir():
            amdgpu_ver_path = Path("/sys/module/amdgpu/version")
            drv_ver = "rocm"
            if amdgpu_ver_path.is_file():
                try:
                    drv_ver = amdgpu_ver_path.read_text(encoding="utf-8", errors="ignore").strip() or "rocm"
                except OSError:
                    pass
            gpu_idx = 0
            for node_dir in sorted(kfd_nodes.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 9999):
                props_file = node_dir / "properties"
                if not props_file.is_file():
                    continue
                props: Dict[str, int] = {}
                try:
                    for line in props_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                        parts = line.split()
                        if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                            props[parts[0]] = int(parts[1])
                except OSError:
                    continue
                simd_count = props.get("simd_count", 0)
                if simd_count <= 0:
                    continue  # CPU node
                simd_per_cu = max(props.get("simd_per_cu", 1), 1)
                cu_count = simd_count // simd_per_cu
                warp_size = props.get("wave_front_size", 64) or 64
                lds_kb = props.get("lds_size_in_kb", 64)
                gfx_ver = props.get("gfx_target_version", 0)
                if override is not None:
                    gfx_arch, cc_maj, cc_min = override
                else:
                    gfx_arch, cc_maj, cc_min = _gfx_from_target_version(gfx_ver)
                name_file = node_dir / "name"
                name = f"AMD-GPU-{gpu_idx}"
                if name_file.is_file():
                    try:
                        name = name_file.read_text(encoding="utf-8", errors="ignore").strip() or name
                    except OSError:
                        pass
                total_mem = 0
                mem_banks = node_dir / "mem_banks"
                if mem_banks.is_dir():
                    for bank_dir in mem_banks.iterdir():
                        b_props = bank_dir / "properties"
                        if not b_props.is_file():
                            continue
                        try:
                            for line in b_props.read_text(encoding="utf-8", errors="ignore").splitlines():
                                parts = line.split()
                                if len(parts) == 2 and parts[0] == "size_in_bytes" and parts[1].isdigit():
                                    total_mem += int(parts[1])
                        except OSError:
                            continue
                uid = props.get("unique_id", gpu_idx)
                raw_devices.append(
                    GPUDeviceInfo(
                        index=gpu_idx,
                        physical_index=gpu_idx,
                        vendor="amd",
                        name=name,
                        uuid=f"AMD-{uid}",
                        arch=gfx_arch,
                        cc_major=cc_maj,
                        cc_minor=cc_min,
                        sm_count=cu_count,
                        warp_size=warp_size,
                        l2_cache_bytes=0,
                        shared_mem_per_sm_bytes=lds_kb * 1024,
                        total_memory_bytes=total_mem,
                        driver_version=drv_ver,
                        cuda_driver_version=0,
                    )
                )
                gpu_idx += 1

    if not raw_devices:
        return None

    filtered = _filter_by_visible_tokens(raw_devices, rocr_tokens)
    filtered = _filter_by_visible_tokens(filtered, hip_tokens)
    return filtered


def _normalize_ascend_arch(chip_name: str) -> str:
    cleaned = chip_name.strip()
    if not cleaned:
        return "Ascend910B"
    if cleaned.lower().startswith("ascend"):
        return cleaned
    if cleaned.upper().startswith("910B"):
        return "Ascend910B"
    return f"Ascend{cleaned}"


def _probe_ascend_npu() -> Optional[List[GPUDeviceInfo]]:
    """Probe Huawei Ascend NPUs via ASCEND_RT_VISIBLE_DEVICES, npu-smi info, or torch_npu."""
    tokens = _parse_visible_tokens("ASCEND_RT_VISIBLE_DEVICES")
    if tokens is not None and len(tokens) == 0:
        return []

    raw_devices: List[GPUDeviceInfo] = []
    npu_smi = shutil.which("npu-smi")
    if npu_smi:
        try:
            out = subprocess.check_output(
                [npu_smi, "info"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3.0,
            )
            drv_match = re.search(r"Version:\s*([A-Za-z0-9._-]+)", out)
            drv_ver = drv_match.group(1) if drv_match else "ascend"
            # Match rows like: "| 0     910B4               | OK            | ..."
            for line in out.splitlines():
                row_m = re.match(r"^\|\s*(\d+)\s+([A-Za-z0-9_-]+)\s+\|", line)
                if not row_m:
                    continue
                phys_idx = int(row_m.group(1))
                chip = row_m.group(2)
                arch = _normalize_ascend_arch(chip)
                mem_m = re.search(r"(\d+)\s*/\s*(\d+)\s*(?:MB|MiB)?\s*\|?\s*$", line)
                total_mem = int(mem_m.group(2)) * 1024 * 1024 if mem_m else 0
                raw_devices.append(
                    GPUDeviceInfo(
                        index=len(raw_devices),
                        physical_index=phys_idx,
                        vendor="ascend",
                        name=f"Huawei {arch} ({chip})",
                        uuid=f"ASCEND-{phys_idx}",
                        arch=arch,
                        cc_major=0,
                        cc_minor=0,
                        sm_count=0,
                        warp_size=1,
                        l2_cache_bytes=0,
                        shared_mem_per_sm_bytes=0,
                        total_memory_bytes=total_mem,
                        driver_version=drv_ver,
                        cuda_driver_version=0,
                    )
                )
        except Exception:
            raw_devices = []

    if not raw_devices:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None and importlib.util.find_spec("torch_npu") is not None:
            try:
                import torch  # type: ignore
                import torch_npu  # type: ignore  # noqa: F401
                torch_mod = torch
            except Exception:
                torch_mod = None
        npu_ns = getattr(torch_mod, "npu", None) if torch_mod is not None else None
        if npu_ns is not None:
            try:
                if npu_ns.is_available():
                    count = int(npu_ns.device_count())
                    for idx in range(count):
                        dev_name = str(npu_ns.get_device_name(idx))
                        arch = _normalize_ascend_arch(dev_name)
                        props = npu_ns.get_device_properties(idx) if hasattr(npu_ns, "get_device_properties") else None
                        total_mem = int(getattr(props, "total_memory", 0)) if props is not None else 0
                        aicore_cnt = int(getattr(props, "aicore_count", getattr(props, "multi_processor_count", 0))) if props is not None else 0
                        raw_devices.append(
                            GPUDeviceInfo(
                                index=idx,
                                physical_index=idx,
                                vendor="ascend",
                                name=dev_name,
                                uuid=f"torch-npu-{idx}",
                                arch=arch,
                                cc_major=0,
                                cc_minor=0,
                                sm_count=aicore_cnt,
                                warp_size=1,
                                l2_cache_bytes=0,
                                shared_mem_per_sm_bytes=0,
                                total_memory_bytes=total_mem,
                                driver_version=str(getattr(getattr(torch_mod, "version", None), "cann", None) or "torch-npu"),
                                cuda_driver_version=0,
                            )
                        )
            except Exception:
                raw_devices = []

    if not raw_devices:
        return None
    return _filter_by_visible_tokens(raw_devices, tokens)


def _probe_intel_xpu() -> Optional[List[GPUDeviceInfo]]:
    """Probe Intel XPU devices via ZE_AFFINITY_MASK, xpu-smi discovery -j, or torch.xpu."""
    tokens = _parse_visible_tokens("ZE_AFFINITY_MASK")
    if tokens is not None and len(tokens) == 0:
        return []

    raw_devices: List[GPUDeviceInfo] = []
    xpu_smi = shutil.which("xpu-smi")
    if xpu_smi:
        try:
            out = subprocess.check_output(
                [xpu_smi, "discovery", "-j"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3.0,
            )
            payload = json.loads(out)
            entries = payload.get("device_list", []) if isinstance(payload, dict) else []
            for idx, item in enumerate(entries):
                if not isinstance(item, dict):
                    continue
                phys_idx = int(item.get("device_id", idx))
                name = str(item.get("device_name") or f"Intel-XPU-{phys_idx}")
                uuid = str(item.get("uuid") or f"XPU-{phys_idx}")
                arch = str(item.get("gfx_architecture") or item.get("architecture") or "xpu")
                total_mem = int(item.get("memory_physical_size_byte", 0) or 0)
                eu_count = int(item.get("max_hardware_contexts", 0) or item.get("number_of_eus", 0) or 0)
                drv_ver = str(item.get("driver_version") or "level-zero")
                raw_devices.append(
                    GPUDeviceInfo(
                        index=len(raw_devices),
                        physical_index=phys_idx,
                        vendor="intel",
                        name=name,
                        uuid=uuid,
                        arch=arch,
                        cc_major=0,
                        cc_minor=0,
                        sm_count=eu_count,
                        warp_size=16,
                        l2_cache_bytes=0,
                        shared_mem_per_sm_bytes=0,
                        total_memory_bytes=total_mem,
                        driver_version=drv_ver,
                        cuda_driver_version=0,
                    )
                )
        except Exception:
            raw_devices = []

    if not raw_devices:
        torch_mod = sys.modules.get("torch")
        xpu_ns = getattr(torch_mod, "xpu", None) if torch_mod is not None else None
        if xpu_ns is not None:
            try:
                if xpu_ns.is_available():
                    count = int(xpu_ns.device_count())
                    for idx in range(count):
                        props = xpu_ns.get_device_properties(idx)
                        name = str(getattr(props, "name", f"Intel-XPU-{idx}"))
                        arch = str(getattr(props, "architecture", "") or "xpu")
                        eu_count = int(getattr(props, "max_compute_units", getattr(props, "multi_processor_count", 0)))
                        total_mem = int(getattr(props, "total_memory", 0))
                        drv_ver = str(getattr(props, "driver_version", "torch-xpu"))
                        raw_devices.append(
                            GPUDeviceInfo(
                                index=idx,
                                physical_index=idx,
                                vendor="intel",
                                name=name,
                                uuid=f"torch-xpu-{idx}",
                                arch=arch,
                                cc_major=0,
                                cc_minor=0,
                                sm_count=eu_count,
                                warp_size=int(getattr(props, "sub_group_sizes", [16])[0]) if getattr(props, "sub_group_sizes", None) else 16,
                                l2_cache_bytes=0,
                                shared_mem_per_sm_bytes=0,
                                total_memory_bytes=total_mem,
                                driver_version=drv_ver,
                                cuda_driver_version=0,
                            )
                        )
            except Exception:
                raw_devices = []

    if not raw_devices:
        return None
    return _filter_by_visible_tokens(raw_devices, tokens)


def _probe_torch_fallback() -> Optional[List[GPUDeviceInfo]]:
    try:
        import torch  # type: ignore
    except Exception:
        return None

    hip_ver = getattr(getattr(torch, "version", None), "hip", None)
    cuda_tokens = _parse_cuda_visible_tokens()
    if hip_ver is None and cuda_tokens is not None and len(cuda_tokens) == 0:
        return []
    if hip_ver is not None:
        rocr_tokens = _parse_visible_tokens("ROCR_VISIBLE_DEVICES")
        hip_tokens = _parse_visible_tokens("HIP_VISIBLE_DEVICES")
        if (rocr_tokens is not None and len(rocr_tokens) == 0) or (
            hip_tokens is not None and len(hip_tokens) == 0
        ):
            return []

    cuda_ns = getattr(torch, "cuda", None)
    if cuda_ns is not None and cuda_ns.is_available():
        devices: List[GPUDeviceInfo] = []
        cuda_ver_str = getattr(torch.version, "cuda", None) or "0.0"
        parts = cuda_ver_str.split(".")
        cuda_int = (
            int(parts[0]) * 1000 + int(parts[1]) * 10
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit()
            else 0
        )
        override = _hsa_override_to_gfx() if hip_ver is not None else None
        for idx in range(cuda_ns.device_count()):
            props = cuda_ns.get_device_properties(idx)
            cc_maj = int(getattr(props, "major", 0))
            cc_min = int(getattr(props, "minor", 0))
            if hip_ver is not None:
                vendor = "amd"
                raw_gcn = str(getattr(props, "gcnArchName", "") or "")
                gcn_arch = raw_gcn.split(":", 1)[0].strip()
                if override is not None:
                    arch, cc_maj, cc_min = override
                elif gcn_arch:
                    arch = gcn_arch
                elif cc_maj > 0:
                    arch = f"gfx{cc_maj}{cc_min:x}0"
                else:
                    arch = "gfx_unknown"
                drv_ver = str(hip_ver)
                drv_cuda_int = 0
                uuid = f"torch-rocm-{idx}"
                default_warp = 32 if arch.startswith(("gfx10", "gfx11", "gfx12")) else 64
            else:
                vendor = "nvidia"
                arch = f"sm_{cc_maj}{cc_min}" if cc_maj > 0 else "sm_unknown"
                drv_ver = "torch-runtime"
                drv_cuda_int = cuda_int
                uuid = f"torch-cuda-{idx}"
                default_warp = 32

            devices.append(
                GPUDeviceInfo(
                    index=idx,
                    physical_index=idx,
                    vendor=vendor,
                    name=props.name,
                    uuid=uuid,
                    arch=arch,
                    cc_major=cc_maj,
                    cc_minor=cc_min,
                    sm_count=int(props.multi_processor_count),
                    warp_size=int(getattr(props, "warp_size", default_warp)),
                    l2_cache_bytes=int(getattr(props, "L2_cache_size", 0)),
                    shared_mem_per_sm_bytes=int(getattr(props, "shared_memory_per_multiprocessor", 0)),
                    total_memory_bytes=int(props.total_memory),
                    driver_version=drv_ver,
                    cuda_driver_version=drv_cuda_int,
                )
            )
        return devices

    # Check Intel XPU / Huawei Ascend if PyTorch was lazily imported here
    xpu_ns = getattr(torch, "xpu", None)
    if xpu_ns is not None and xpu_ns.is_available():
        xpu_res = _probe_intel_xpu()
        if xpu_res is not None:
            return xpu_res

    npu_ns = getattr(torch, "npu", None)
    if npu_ns is not None and npu_ns.is_available():
        npu_res = _probe_ascend_npu()
        if npu_res is not None:
            return npu_res

    return []


def probe_gpus() -> List[GPUDeviceInfo]:
    """Probe all visible GPUs using zero-dependency native APIs first, then fallbacks."""
    for backend_fn in (
        _probe_nvidia_ctypes,
        _probe_nvidia_smi,
        _probe_amd_rocm,
        _probe_ascend_npu,
        _probe_intel_xpu,
        _probe_torch_fallback,
    ):
        result = backend_fn()
        if result is not None:
            return result
    return []
