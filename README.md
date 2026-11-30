# triton-cache-loader

[![CI & PyPI Release](https://github.com/Codenuclei/triton-cache-loader/actions/workflows/ci-publish.yml/badge.svg)](https://github.com/Codenuclei/triton-cache-loader/actions/workflows/ci-publish.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20runtime-brightgreen.svg)](pyproject.toml)

**Zero-dependency, architecture-synchronized Triton autotuning & kernel cache loader with automatic import-time hydration, autotune-sweep prevention, and a single-shot execution sync health check for GPU and CPU systems.**

Install the package once (`pip install triton-cache-loader`). On the first `import triton`, it automatically probes the live GPU/CPU architecture, preloads SHA-256 verified cache bundles matching that exact hardware topology into `TRITON_CACHE_DIR`, blocks redundant `@triton.autotune` sweeps, and runs a **single-shot O(1) synchronization health check** before kernel execution.

---

## Why `triton-cache-loader`?

Production [OpenAI Triton](https://github.com/triton-lang/triton) deployments fail in three predictable ways:

1. **Cold-start autotuning stalls:** Fresh pods trigger `@triton.autotune` sweeps (`bench_fn()`) across dozens of tile/warp/stage configs under live traffic, causing multi-second P99 latency spikes.
2. **Cross-architecture cubin & occupancy poisoning:** Sharing one `TRITON_CACHE_DIR` across heterogeneous nodes (e.g., `sm_80` A100 vs. `sm_90` H100, `sm_100` B200 vs. `sm_120` RTX 5090, or identical Compute Capability SKUs with different SM counts) silently breaks binary compatibility or loads suboptimal tile configurations.
3. **Silent driver, compiler & visibility drift:** Host driver downgrades, Triton upgrades, or per-process `CUDA_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` masking invalidate cached binaries unless checked against live hardware.

`triton-cache-loader` eliminates runtime cache generation while guaranteeing hardware synchronization at execution time.

---

## Architecture

```text
  Python startup (.pth)
         │
         ▼  O(1) stdlib-only MetaPathFinder (+23–34 ms; no GPU probe until `import triton`)
  import triton intercepted
         │
         ▼  Zero-dep Hardware Probe (NVML / CUDA Driver ctypes, ROCm, Ascend, XPU, CPU ISA)
  Canonical ArchFingerprint (arch_id + arch_tag)
         │
         ▼  SHA-256 Verified Bundle Store (LocalBundleStore / RemoteBundleStore + Circuit Breaker)
  Atomic Parallel Preloader ──► TRITON_CACHE_DIR + .loader_manifest.json
         │
         ▼  1st kernel / Autotuner / CacheManager lookup
  Single-Shot ExecutionSyncHealthCheck  (O(1) 4.10 us fast path on calls 2..N)
         │
         ├── SYNCED / MINOR_DRIFT ──► Autotuner Guard loads winner in 30.6 us (bench_fn = 0 calls)
         └── ARCH_MISMATCH / STALE_DRIVER / HETEROGENEOUS ──► strict (abort) | rehydrate | warn
```

### Core Guarantees

- **Zero-touch activation:** Ships `_triton_cache_loader_hook.pth` directly into `site-packages` and uses PEP 562 lazy imports so non-Triton scripts never pay GPU probe or `importlib` startup costs (`TRITON_CACHE_LOADER_DISABLE=1` disables it completely).
- **Single-shot execution health check:** Verifies live GPU/CPU topology (`arch`, `sm_count`, `warp_size`, `shared_mem_per_sm_bytes`, `driver_version`, `cuda_driver_version`, `triton_version`, heterogeneous multi-GPU skew) **once** per `(pid, visibility_env, policy, cache_dir)` context, then serves an `O(1)` cached check (`4.10 us` median).
- **Zero autotune regeneration:** Patches `triton.runtime.autotuner.Autotuner` with an `O(1)` in-memory `.autotune.json` index and implements `TRITON_CACHE_MANAGER` (`ArchSyncedCacheManager`) + `RemoteCacheBackend` (`ArchArtifactRemoteBackend`) to short-circuit `bench_fn()` on hits and block misses in `fail_on_miss` mode.
- **Hardened security:** Blocks path/NTFS-junction traversal, Windows drive/case-insensitive `.autotune.json` bypasses, HTTP SSRF redirects, oversized/truncated downloads, `NaN`/`Infinity`/malformed config injection, and 16/32-thread concurrent write races.

---

## Installation

```bash
# Install from PyPI (once v0.1.0 is published)
pip install triton-cache-loader

# Or install directly from GitHub
pip install "git+https://github.com/Codenuclei/triton-cache-loader.git"

# Development / test suite
uv pip install -e ".[dev]"
```

Requires **Python >= 3.10**. Zero third-party runtime dependencies.

---

## Quickstart

```bash
# 1. Inspect live GPU/CPU topology and canonical arch_id
triton-cache-loader probe

# 2. Pack an existing warmed Triton cache into the arch-indexed store
triton-cache-loader pack ~/.triton/cache --store /opt/triton-cache-store

# 3. Hydrate TRITON_CACHE_DIR on a target node (local store or HTTP/file:// mirror)
triton-cache-loader preload \
  --store /opt/triton-cache-store \
  --cache-dir /mnt/nvme/triton-cache \
  --remote https://artifacts.internal/triton-bundles

# 4. Run a strict pre-flight health check before serving traffic
TRITON_CACHE_DIR=/mnt/nvme/triton-cache triton-cache-loader health --policy strict

# 5. Inspect diagnostics and Prometheus metrics
triton-cache-loader doctor
triton-cache-loader metrics
```

### Programmatic API

```python
import triton_cache_loader

triton_cache_loader.activate(preload_now=True)
report = triton_cache_loader.health_check()
assert report.sync_result.synchronized
```

---

## Multi-Architecture Hardware Support

| Vendor / Stack | Supported Targets | Native Zero-Dep Probe | Notes |
| :--- | :--- | :--- | :--- |
| **NVIDIA CUDA** | Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`/`sm_90a`), Blackwell (`sm_100`/`sm_120`); legacy `sm_70`/`sm_75` | `nvml.dll`/`libnvidia-ml.so.1` + `nvcuda.dll`/`libcuda.so.1` + `nvidia-smi` | Supports `CUDA_VISIBLE_DEVICES` indices, `GPU-...` UUIDs, `MIG-...`, logical ordinal mapping, and SM/shmem differentiation (`sm_100` vs `sm_120`). Pascal (`sm_60`) is flagged unsupported in modern Triton. |
| **AMD ROCm** | CDNA2/3 (`gfx90a`, `gfx942`), RDNA3 (`gfx1100`), RDNA2 (`gfx1030` community/override) | `amd-smi`, `rocm-smi`, Linux KFD sysfs, `torch.version.hip` | Honors `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, and `HSA_OVERRIDE_GFX_VERSION`; separates wave32 (RDNA) vs. wave64 (CDNA). |
| **Huawei Ascend** | `Ascend910B`, Atlas A2/A3 (`triton-ascend`) | `npu-smi`, `ASCEND_RT_VISIBLE_DEVICES`, `torch_npu` | Classified under `backend="ascend"`. |
| **Intel XPU** | Intel Arc / Data Center GPU Max (`triton-xpu`) | `xpu-smi`, `ZE_AFFINITY_MASK`, `torch.xpu` | Classified under `backend="xpu"`. |
| **CPU** | `x86_64` (`avx512`, `avx2`, `avx`, `sse2`), `aarch64` (`sve`, `neon`) | Windows `kernel32`, Linux `/proc/cpuinfo`, macOS `sysctl` | Automatic fallback when no GPU is visible (`CUDA_VISIBLE_DEVICES=-1`) or `TRITON_CACHE_LOADER_TARGET_ARCH=cpu`. |

> **SK hynix note:** SK hynix manufactures HBM (HBM3/3E/4), GDDR6-AiM PIM/AiMX cards, and CXL memory expanders rather than standalone GPUs; no Triton compiler backend exists for SK hynix.

---

## Verified Benchmarks (`v0.1.0`)

Measured on `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs, Driver `596.21`, CUDA `13.2`) + `12-core x86_64 AVX2` (**88/88 `pytest` passing in 31.82s** — full details in [docs/VERIFICATION-REPORT.md](docs/VERIFICATION-REPORT.md)):

| Operation | Measured Latency / Throughput |
| :--- | :--- |
| `Autotuner.check_disk_cache()` (1,000 dispatches, 25 files) | **`30.64 ms`** (`30.64 us/call` O(1) index) |
| `ExecutionSyncHealthCheck.check_once()` warm fast-path (10,000 calls) | **`4.10 us` median** (`p95=8.00 us`, `p99=13.20 us`) |
| `Autotuner.run()` dispatch overhead (1,000 calls) | **`4.81 us/call`** |
| Non-Triton Python `.pth` startup overhead | **`+23.30 ms` – `+34.15 ms`** |
| Bundle hydration (100 artifacts / 20.31 MB) | **`170.41 ms`** cold (`verify=False`), **`316.41 ms`** cold (`verify=True`), **`216.00 ms`** warm parallel SHA-256 |

---

## Configuration & Policies

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TRITON_CACHE_LOADER_STORE` | `~/.triton_cache_store` | Path to local arch-indexed `LocalBundleStore`. |
| `TRITON_CACHE_LOADER_REMOTE` | Unset (`None`) | Remote bundle mirror (`file://...`, `http://...`, or `https://...`). |
| `TRITON_CACHE_LOADER_MODE` | `strict_preload` | Cache enforcement: `strict_preload`, `hybrid`, or `fail_on_miss`. |
| `TRITON_CACHE_LOADER_SYNC_POLICY` | `strict` | Action on arch drift: `strict` (raise `ArchSyncError`), `rehydrate`, or `warn`. |
| `TRITON_CACHE_LOADER_TARGET_ARCH` | Unset (`None`) | Set to `cpu` to force CPU ISA fingerprinting. |
| `TRITON_CACHE_LOADER_EXACT_DRIVER` | `0` | Set `1` to require exact `driver_version` string match instead of driver floor. |
| `TRITON_CACHE_LOADER_EXACT_TRITON` | `1` | Set `1` to require exact `triton_version` match between runtime and bundle. |
| `TRITON_CACHE_LOADER_VERIFY_SHA256` | `1` | Set `1` to enforce `size_bytes` and SHA-256 checksums on bundles and hydrated files. |
| `TRITON_CACHE_LOADER_AUTO_PRELOAD` | `1` | Set `1` to auto-run `PreloadEngine.preload()` on first `import triton`. |
| `TRITON_CACHE_LOADER_TIMEOUT_S` | `10.0` | HTTP request timeout (seconds) for `RemoteBundleStore`. |
| `TRITON_CACHE_LOADER_DISABLE` | `0` | Set `1` to disable `.pth` lazy hook registration at Python startup. |

### Sync States (`SyncState`) & Modes (`CacheMode`)

- **`CacheMode`:** `strict_preload` (serve preloaded cache, block `.autotune.json` overwrites), `hybrid` (serve preloaded cache, allow unseen kernels to compile/tune), `fail_on_miss` (latency-critical serving: raise `BundleNotFoundError`/`CacheMissError`, never compile or autotune).
- **`SyncState`:** `SYNCED`, `MINOR_DRIFT` (compatible newer CUDA driver), `ARCH_MISMATCH`, `STALE_DRIVER`, `TRITON_VERSION_MISMATCH`, `HETEROGENEOUS_NODE` (raises `HeterogeneousDeviceError`), `CORRUPT_BUNDLE`, `UNINITIALIZED`.

---

## Docs & Deployment

- **Verification & Benchmark Report:** [docs/VERIFICATION-REPORT.md](docs/VERIFICATION-REPORT.md)
- **Architecture Decision Record:** [docs/ADR-001-arch-sync-protocol.md](docs/ADR-001-arch-sync-protocol.md)
- **Container Image:** [deploy/Dockerfile](deploy/Dockerfile)
- **Kubernetes Pre-warm DaemonSet:** [deploy/k8s-daemonset-prewarm.yaml](deploy/k8s-daemonset-prewarm.yaml)
- **CI & PyPI Trusted Publishing:** [.github/workflows/ci-publish.yml](.github/workflows/ci-publish.yml)
