# ADR-001: Architecture-Synchronized Triton Cache Protocol

- **Status:** Accepted
- **Scope:** Hardware fingerprinting (`probe/fingerprint.py`), SHA-256 bundle store (`store/`), atomic hydration (`engine/preloader.py`), and single-shot execution sync checks (`engine/healthcheck.py`).

---

## Context

In production ML serving and distributed training fleets, Triton's default disk cache (`~/.triton/cache/<hash>`) is keyed purely by kernel source/constants/options hash. That model breaks down under real infrastructure conditions:

1. **Cold-start autotune tail latency:** Without pre-warmed `.autotune.json` winners, `@triton.autotune` executes synchronous GPU benchmarking sweeps (`bench_fn()`) on first request.
2. **Cross-SKU and cross-arch poisoning:** Sharing a pre-warmed cache directory across heterogeneous nodes (e.g., `sm_80` vs `sm_89` vs `sm_90`), MIG slices, or GPU SKUs with identical compute capability but different Streaming Multiprocessor (`sm_count`) counts causes invalid cubin execution, PTX JIT stalls, or sub-optimal tile/split-K occupancy.
3. **Driver and compiler skew:** Rolling container updates or host kernel/driver upgrades silently introduce ABI or PTX ISA incompatibilities when cached cubins outlive the Triton version or CUDA driver floor they were built against.
4. **Per-launch overhead constraint:** Verifying device topology via NVML/CUDA Driver API on every kernel launch is prohibitively expensive on hot inference paths.

---

## Decision Drivers

1. **Zero-dependency probing:** Must inspect NVIDIA GPUs (`nvml`/`nvcuda` over `ctypes`) and host CPU SIMD ISA (`avx512`, `avx2`, `neon`, `sve`) without requiring `torch` or `triton` to be imported first.
2. **Strict compatibility guarantees:** Reject incompatible hardware, stale host drivers, mixed-GPU visibility, and tampered/partial files before kernel execution.
3. **$O(1)$ steady-state runtime cost:** Never re-probe NVML or re-hash files on every Triton cache lookup.
4. **Crash-safe, multi-process hydration:** Support concurrent rank startup (`torchrun` / multi-worker serving) sharing node-local NVMe `TRITON_CACHE_DIR`.

---

## Decision

### 1. Canonical Hardware & Toolchain Fingerprinting (`ArchFingerprint`)

Every cache bundle is indexed by an `ArchFingerprint` whose deterministic 24-hex-character `arch_id` (`SHA-256` prefix) and human-readable `arch_tag` bind the cache to the exact execution target.

#### GPU Fingerprint Inputs
For GPU backends (`cuda`, `rocm`), `build_gpu_fingerprint()` hashes the canonical JSON payload:
- `backend`: `"cuda"` or `"rocm"`
- `arch`: Compute capability / GFX target (e.g., `"sm_86"`, `"sm_90"`, `"gfx942"`)
- `cc_major`, `cc_minor`: Numeric compute capability
- `sm_count`: Multiprocessor count (`CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`)
- `triton_version`: Installed Triton package version (`importlib.metadata` across `triton`, `triton-windows`, `pytorch-triton`, without importing Triton)
- `os_name`: Normalized OS identifier (`linux`, `windows`, `darwin`)

#### Why Each Dimension Is Mandatory
- **Compute Capability (`arch`, `cc_major`, `cc_minor`):** Cubins are ISA-specific to a target SM generation; executing an `sm_90` cubin on `sm_86` fails or triggers costly PTX fallback if PTX was even embedded.
- **SM Count (`sm_count`):** Two GPUs with the same compute capability (e.g., H100 PCIe with 114 SMs vs H100 SXM with 132 SMs, or MIG partitions) exhibit different wave quantization, L2 residency, and optimal `num_ctas` / `SPLIT_K` settings. Reusing `.autotune.json` winners across differing SM counts silently degrades throughput, so `evaluate_arch_sync()` raises `SyncState.ARCH_MISMATCH`.
- **Triton Version (`triton_version`):** Triton frequently changes cache key hashing, IR lowering, and `.autotune.json` serialization schemas across minor/patch releases. Mixing caches across Triton versions yields `SyncState.TRITON_VERSION_MISMATCH` whenever `TRITON_CACHE_LOADER_EXACT_TRITON=1` (the default).
- **CUDA Driver Compatibility Floor (`cuda_driver_version` & `driver_version`):** Rather than baking the exact patch driver version into `arch_id` (which would cause unnecessary cache misses across minor security patch rollouts), `ArchFingerprint` records `cuda_driver_version` (e.g., `13020` for CUDA 13.2) and `driver_version` inside `manifest.json`. At verification time:
  - If `live.cuda_driver_version < bundle.cuda_driver_version` (or `driver_version` differs when `TRITON_CACHE_LOADER_EXACT_DRIVER=1`), `evaluate_arch_sync()` returns `SyncState.STALE_DRIVER` (`synchronized=False`), preventing PTX/cubin load failures from a newer toolkit artifact running on an older host driver.
  - If `live.cuda_driver_version >= bundle.cuda_driver_version` and `driver_version` differs only by a compatible driver update, `evaluate_arch_sync()` returns `SyncState.MINOR_DRIFT` (`synchronized=True`), avoiding needless bundle churn while preserving observability.

#### CPU Fallback Fingerprint Inputs
When no GPUs are visible or `TRITON_CACHE_LOADER_TARGET_ARCH=cpu`, `build_cpu_fingerprint()` hashes `backend="cpu"`, `arch` (`<arch>-<isa_tier>`, e.g., `x86_64-avx512`, `aarch64-neon`), `isa_flags`, `triton_version`, and `os_name`.

---

### 2. Single-Shot Execution Sync Health Check (`ExecutionSyncHealthCheck`)

Runtime kernel launches cannot afford repeated NVML/ctypes calls or disk manifest walks. `ExecutionSyncHealthCheck` provides a **single-shot, context-keyed gate**:

1. **Context Key:**
   ```text
   context_key = (os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES", ""), config.target_arch_override or "")
   ```
2. **O(1) Fast Path:**
   - The first call from `ArchSyncedCacheManager` or the patched `Autotuner` acquires `threading.Lock`, probes the live `SystemTopology` (or accepts a caller-supplied topology), reads `<TRITON_CACHE_DIR>/.loader_manifest.json`, and executes `evaluate_arch_sync()`.
   - On success (or policy-permitted fallback), the resulting `HealthCheckReport` is stored in `_verified_contexts[context_key]`.
   - Every subsequent cache lookup or kernel autotune check in the same process/device context hits `_verified_contexts` in $O(1)$ without re-probing NVML (`from_fast_path=True`).
3. **Catching Dynamic Skew & Process Forks:**
   - Including `os.getpid()` ensures `fork()`ed child workers perform their own post-fork check rather than inheriting a stale parent pass.
   - Including `CUDA_VISIBLE_DEVICES` ensures masking or remapping visible GPUs triggers re-verification.
   - `probe_system()` inspects *all* visible GPUs; if `(vendor, arch, sm_count)` differs across visible devices, `topology.is_heterogeneous` is `True` and `evaluate_arch_sync()` returns `SyncState.HETEROGENEOUS_NODE`, which `SyncPolicy.STRICT` converts into `HeterogeneousDeviceError`.
4. **Policy Enforcement (`SyncPolicy`):**
   - `strict`: Increment `healthcheck_failures_total` and raise `HeterogeneousDeviceError` / `ArchSyncError` before any kernel runs.
   - `rehydrate`: Invoke `PreloadEngine(config).preload(topology, force=True)` to fetch/hydrate the matching bundle, increment `rehydrations_total`, and re-run `evaluate_arch_sync()`; raise `ArchSyncError` if still unsynchronized.
   - `warn`: Emit structured log warning, update `sync_state_code` and failure counters, cache the report, and allow execution to proceed.

---

### 3. Atomic Staging & `os.replace` Hydration Protocol

When multiple ranks (`RANK` / `LOCAL_RANK` workers) or DaemonSet/InitContainer jobs hydrate a shared node-local NVMe `TRITON_CACHE_DIR`, partial file copies or torn reads of `.cubin` / `.autotune.json` / `manifest.json` files would cause `SIGBUS`, corrupt ELF loads, or JSON parse failures.

Both `LocalBundleStore` (packing/fetching) and `PreloadEngine` (hydration) enforce a two-phase atomic commit protocol:

1. **Pre-commit Integrity Verification:**
   - Before hydrating `TRITON_CACHE_DIR`, `PreloadEngine` runs `verify_artifacts(bundle_dir, manifest)` (when `TRITON_CACHE_LOADER_VERIFY_SHA256=1`), checking file existence, `size_bytes`, and `SHA-256` digest for every `ArtifactEntry`.
   - `RemoteBundleStore.fetch_bundle()` downloads into an isolated temporary staging directory and completes full SHA-256 verification before committing the bundle into `LocalBundleStore`.
2. **Same-Filesystem Staging + `os.replace`:**
   - Artifacts are copied into a unique staging directory created inside `TRITON_CACHE_DIR` (guaranteeing the staging path and destination path reside on the **same filesystem/mount**, which is required for atomic POSIX/Windows rename semantics).
   - Each artifact is written to staging and atomically moved into `<TRITON_CACHE_DIR>/<relative_path>` via `os.replace(staged_file, target_file)`. Readers see either the complete prior file or the complete new file—never a truncated write.
3. **Commit Marker Ordering (`.loader_manifest.json`):**
   - Only after every artifact has been `os.replace`d into `TRITON_CACHE_DIR` is `.loader_manifest.json` staged and atomically moved into place via `os.replace`.
   - Because `ExecutionSyncHealthCheck` treats `.loader_manifest.json` as the source of truth for what bundle is hydrated on disk, no worker can observe an updated manifest before its corresponding cubins and `.autotune.json` files are present.

---

## Consequences

### Positive
- Eliminates runtime `@triton.autotune` benchmark sweeps on production hits (`autotune_prevented_total`).
- Fails fast before serving traffic on SM count skew, compute capability mismatch, stale host CUDA driver, Triton version mismatch, or corrupt bundles.
- Near-zero Python startup cost via `_triton_cache_loader_hook.pth` (`TritonImportFinder` triggers only on `import triton`) and $O(1)$ steady-state runtime cost after the single-shot check.

### Trade-offs & Mitigations
- **Bundle proliferation per `(arch, sm_count, triton_version)` tuple:** Fleets with many GPU SKUs or frequent Triton upgrades require CI/CD pre-warm pipelines per distinct `arch_id`. Mitigated by `arch_tag` human-readable metadata and `RemoteBundleStore` central distribution.
- **Process-global env changes after first check:** Mutating `CUDA_VISIBLE_DEVICES` in-process triggers a fresh context key check automatically; however, overwriting `TRITON_CACHE_DIR` files externally mid-process requires `health_check(force=True)` or `SyncPolicy.REHYDRATE`.
