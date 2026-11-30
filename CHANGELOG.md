# Changelog

All notable changes to `triton-cache-loader` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-30

### Added
- Zero-overhead `.pth` lazy `sys.meta_path` hook (`_triton_cache_loader_hook.pth` + `TritonImportFinder`) with PEP 562 lazy package initialization.
- Zero-dependency hardware topology probing:
  - NVIDIA CUDA/NVML via `ctypes` (`nvml.dll`/`libnvidia-ml.so.1`, `nvcuda.dll`/`libcuda.so.1`), `nvidia-smi`, and `torch.cuda`, supporting `CUDA_VISIBLE_DEVICES` indices, `GPU-...` UUIDs, `MIG-...` IDs, and logical ordinal mapping.
  - AMD ROCm (`amd-smi`, `rocm-smi`, Linux KFD sysfs, `torch.version.hip` `gcnArchName`, `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `HSA_OVERRIDE_GFX_VERSION`).
  - Huawei Ascend NPU (`npu-smi`, `ASCEND_RT_VISIBLE_DEVICES`, `torch_npu`).
  - Intel XPU (`xpu-smi`, `ZE_AFFINITY_MASK`, `torch.xpu`).
  - Cross-platform CPU ISA probing (`avx512f`/`avx512bw`/`avx512vnni`/`amx_tile`/`avx2`/`fma`/`neon`/`sve`).
- SHA-256 verified, architecture-indexed bundle storage (`LocalBundleStore`, `RemoteBundleStore` with `file://` and HTTP(S) circuit breaker + anti-SSRF redirect blocking + size caps).
- Parallel atomic hydration (`PreloadEngine`) and single-shot O(1) execution sync verification (`ExecutionSyncHealthCheck`).
- Triton runtime integration (`ArchSyncedCacheManager`, `ArchArtifactRemoteBackend`, and O(1)-indexed `Autotuner` guard) + `triton-cache-loader` CLI (`probe`, `pack`, `preload`, `health`, `status`, `doctor`, `metrics`).
- Production `deploy/Dockerfile`, `deploy/k8s-daemonset-prewarm.yaml`, `docs/ADR-001-arch-sync-protocol.md`, and `docs/VERIFICATION-REPORT.md`.
