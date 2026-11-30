# Verification, Security & Multi-Architecture Report (`v0.1.0`)

**Test Host:** Windows 11 (`x86_64`, 12 logical cores, `AVX2`) · `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs, 4 GiB VRAM, 1 MiB L2, 100 KiB shmem/SM, Driver `596.21`, CUDA `13.2`) · Python `3.11.15`  
**Final Suite Result:** **`88 passed in 31.82s`** (`.venv\Scripts\pytest.exe -v`, 0 failed, 0 skipped)

---

## 1. Multi-Vendor GPU / NPU & Generation Compatibility

| Hardware Family | Architectures | Upstream Triton Status | `triton-cache-loader` Support |
| :--- | :--- | :--- | :--- |
| **NVIDIA Legacy** | Kepler (`sm_3x`), Maxwell (`sm_5x`), Pascal (`sm_60`/`sm_61`) | Unsupported in modern Triton (`supportMMA` / CUDA 13 dropped Pascal). | Fingerprinted separately; `get_triton_arch_support_note()` marks unsupported. |
| **NVIDIA Volta / Turing** | Volta (`sm_70`), Turing (`sm_75`) | Legacy / deprecated in Triton `>=3.3` (requires older builds or forks). | Probed via NVML/CUDA Driver; isolated per `triton_version` + SM count. |
| **NVIDIA Ampere / Ada / Hopper** | `sm_80`, `sm_86`, `sm_89`, `sm_90`/`sm_90a` | First-class baseline (`CC >= 8.0`). | Verified live on `RTX 2050` (`sm_86`, 16 SMs); `sm_90a` suffix preserved. |
| **NVIDIA Blackwell** | B200 (`sm_100`/`sm_100a`), RTX 5090 (`sm_120`/`sm_121a`) | Supported in Triton 3.x + CUDA 12.8+/13.x. Divergent shmem/SM (~228KB vs <=100KB). | `shared_mem_per_sm_bytes` and `warp_size` hashed into `arch_id` and heterogeneity checks. |
| **AMD ROCm (CDNA & RDNA3)** | CDNA2/3 (`gfx90a`, `gfx942`), RDNA3 (`gfx1100`) | Supported via `triton/backends/amd` (MFMA / WMMA). | Zero-dep `_probe_amd_rocm` (`amd-smi`, `rocm-smi`, Linux KFD sysfs) + `torch.version.hip` `gcnArchName` parser. |
| **AMD RDNA2** | `gfx1030`/`gfx1031`/`gfx1032` (RX 6000) | Not officially supported upstream (lacks MFMA/WMMA; community forks / `HSA_OVERRIDE_GFX_VERSION` only). | Fingerprinted as `rocm` (`gfx1030`, `warp_size=32`), honors `ROCR_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES`/`HSA_OVERRIDE_GFX_VERSION`. |
| **Huawei Ascend NPU** | `Ascend910B`, Atlas A2/A3 | Supported via `triton-ascend` + CANN + `torch_npu`. | Zero-dep `_probe_ascend_npu` (`npu-smi`, `ASCEND_RT_VISIBLE_DEVICES`, `torch_npu`), mapped to `backend="ascend"`. |
| **Intel XPU** | Arc / Data Center GPU Max | Supported via `intel-xpu-backend-for-triton` (`triton-xpu`). | Zero-dep `_probe_intel_xpu` (`xpu-smi`, `ZE_AFFINITY_MASK`, `torch.xpu`), mapped to `backend="xpu"`. |
| **SK hynix** | HBM3/3E/4, GDDR6-AiM PIM / AiMX, CXL | **No GPU and no Triton backend.** Supplies HBM for NVIDIA/AMD GPUs and AiM PIM accelerators (AiM SDK). | Documented accurately; no false backend mapping. |

---

## 2. Security, Concurrency & Edge-Case Hardening

All **47 security tests** in `tests/test_security_vulns.py` pass after fixing 21 discovered vulnerabilities and race conditions:

1. **Path Traversal & NTFS Junction Escapes:**
   - Enforced strict `arch_id` regex (`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`, blocking Windows drive prefixes like `D:evil` and ADS colons).
   - Blocked external symlinks and NTFS junctions during `pack_from_cache_dir()` and `load_autotune_index()` via `followlinks=False` and `resolve().is_relative_to()`.
   - Rejected `"."` relative paths across `manifest.py`, `preloader.py`, and `triton_manager.py`.
   - Fixed uncaught `ValueError` in `ArchSyncedCacheManager.get_group()` and case-insensitive `.AUTOTUNE.JSON` overwrite bypass on Windows.
2. **Remote HTTP Security (`RemoteBundleStore`):**
   - Added 4 MiB manifest cap (`DEFAULT_MAX_MANIFEST_BYTES`) and streaming byte-limit enforcement matching `entry.size_bytes`.
   - Rejected truncated partial downloads on `Content-Length` mismatch even when `verify_checksums=False`.
   - Installed `_RejectRedirectsHandler` blocking HTTP `301/302/303/307/308` SSRF redirects.
   - Shared `RemoteBundleStore` circuit-breaker state across `PreloadEngine` instances and counted `CorruptBundleError` responses toward failure thresholds.
3. **`.autotune.json` Deserialization & Schema Validation:**
   - Rejected `NaN` / `Infinity` / `-Infinity` (`parse_constant`), `bool` index confusion (`True` treated as `1`), raw strings, empty `{}` configs, and unexpected `kwargs` in `autotuner_guard.py`.
   - Replaced substring kernel matching with exact stem matching and excluded `.staging-*` directories.
4. **Concurrency, Integrity & `CUDA_VISIBLE_DEVICES`:**
   - Serialized 16-thread concurrent `PreloadEngine.preload()`, `LocalBundleStore.commit_staged_bundle()`, and `ArchSyncedCacheManager.put()` with per-target locks and Windows `PermissionError` retry.
   - Added `sync_policy`, `verify_checksums`, `triton_cache_dir`, and multi-vendor visibility variables to `ExecutionSyncHealthCheck._context_key()`.
   - Added parallel SHA-256 verification inside `PreloadEngine._is_already_hydrated()` when `verify_checksums=True`.
   - Fixed `CUDA_VISIBLE_DEVICES` UUID (`GPU-...`), MIG (`MIG-...`), device ordering (`1,0`), and logical `cuDeviceGet` ordinal mapping.

---

## 3. Hardware Benchmark Summary (`RTX 2050 sm_86` + `AMD64 12-core AVX2`)

| Benchmark | Before Optimization | After Optimization | Gain |
| :--- | :--- | :--- | :--- |
| `Autotuner.check_disk_cache()` (1,000 dispatches, 25 files) | `10,844.83 ms` (`10.84 ms/call`) | **`30.64 ms`** (`30.64 us/call`) | **~354x faster** |
| Non-Triton Python `.pth` startup overhead | `+254.42 ms` | **`+23.30 ms` – `+34.15 ms`** | **~7.4x–10.9x lower** |
| Warm `PreloadEngine.preload(verify=True)` (100 files / 20.31 MB) | `1,188.47 ms` | **`216.00 ms`** | **~5.5x faster** |
| Cold `PreloadEngine.preload()` (100 files / 20.31 MB) | `691.89 ms` (`verify=True`) / `546.92 ms` (`verify=False`) | **`316.41 ms`** / **`170.41 ms`** | **2.2x–3.2x faster** |
| `ExecutionSyncHealthCheck.check_once()` warm fast-path (10,000 calls) | `2.60 us` median | **`4.10 us` median** (`p95=8.00 us`) | `< 5 us` with full policy key |
| `Autotuner.run()` (1,000 dispatches) | `2.88 us/call` | **`4.81 us/call`** | `< 5 us/call` |

---

## 4. Test Coverage Matrix (`88 passed in 31.82s`)

| Test File | Count | Scope |
| :--- | :---: | :--- |
| `tests/test_probe_hardware.py` | 7 | Live `RTX 2050` NVML/CUDA probe, CPU fallback, heterogeneous GPU detection |
| `tests/test_fingerprint_sync.py` | 9 | `SYNCED`, `MINOR_DRIFT`, `ARCH_MISMATCH`, `STALE_DRIVER`, `TRITON_VERSION_MISMATCH`, `HETEROGENEOUS_NODE` |
| `tests/test_store_and_preloader.py` | 4 | Pack, SHA-256 tamper detection, `file://` & HTTP `RemoteBundleStore`, circuit breaker, atomic hydration |
| `tests/test_healthcheck_once.py` | 5 | Single-shot guarantee across 50 calls, `STRICT`, `REHYDRATE`, `WARN_FALLBACK` |
| `tests/test_triton_integration.py` | 4 | `ArchSyncedCacheManager`, `ArchArtifactRemoteBackend`, `Autotuner` guard (`bench_fn=0`), isolated `.pth` subprocess |
| `tests/test_perf_and_cross_arch.py` | 12 | Cross-arch matrix (`sm_60`–`sm_120`, `gfx1030`, `gfx942`, `Ascend910B`, CPU ISAs), `CUDA_VISIBLE_DEVICES` edge cases, benchmarks |
| `tests/test_security_vulns.py` | 47 | Path/junction traversal, HTTP SSRF/DoS/truncation, JSON injection, 16/32-thread concurrency races |
