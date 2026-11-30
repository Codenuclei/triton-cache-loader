"""Single-shot execution-time architecture synchronization health check."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from triton_cache_loader.config import LoaderConfig, SyncPolicy
from triton_cache_loader.engine.exceptions import (
    ArchSyncError,
    BundleNotFoundError,
    CorruptBundleError,
    HeterogeneousDeviceError,
    TritonCacheLoaderError,
)
from triton_cache_loader.engine.metrics import METRICS, sync_state_to_code
from triton_cache_loader.engine.preloader import LOADER_MANIFEST_FILENAME, PreloadEngine
from triton_cache_loader.probe.fingerprint import (
    SyncComparisonResult,
    SyncState,
    SystemTopology,
    evaluate_arch_sync,
    probe_system,
)

logger = logging.getLogger(__name__)
_ENV_GET = os.environ.get
_PID = os.getpid()


def _refresh_pid() -> None:
    global _PID
    _PID = os.getpid()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_refresh_pid)


@dataclass(frozen=True)
class HealthCheckReport:
    """Outcome of an execution-time architecture synchronization check."""

    executed: bool
    from_fast_path: bool
    sync_result: SyncComparisonResult
    duration_us: float
    policy_applied: str
    rehydrated: bool
    bundle_marker_path: Optional[str]


class ExecutionSyncHealthCheck:
    """Guarantees single-shot execution-time sync verification per process & device context."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._verified_contexts: Dict[Tuple[Any, ...], HealthCheckReport] = {}
        self._last_report: Optional[HealthCheckReport] = None

    @staticmethod
    def _context_key(config: LoaderConfig) -> Tuple[Any, ...]:
        env_get = _ENV_GET
        return (
            _PID,
            env_get("CUDA_VISIBLE_DEVICES"),
            env_get("ROCR_VISIBLE_DEVICES"),
            env_get("HIP_VISIBLE_DEVICES"),
            env_get("ASCEND_RT_VISIBLE_DEVICES"),
            env_get("ZE_AFFINITY_MASK"),
            config.target_arch_override,
            config.sync_policy,
            config.require_exact_driver,
            config.require_exact_triton_version,
            config.verify_checksums,
            str(config.triton_cache_dir),
        )

    def check_once(
        self,
        config: LoaderConfig,
        *,
        topology: Optional[SystemTopology] = None,
        force: bool = False,
    ) -> HealthCheckReport:
        """Perform single-shot sync verification, using an O(1) fast path after first check."""
        key = self._context_key(config)
        if not force:
            cached = self._verified_contexts.get(key)
            if cached is not None:
                return cached

        with self._lock:
            if not force:
                cached = self._verified_contexts.get(key)
                if cached is not None:
                    return cached

            t0 = time.perf_counter()
            METRICS.inc("healthcheck_runs_total")

            active_topology = (
                probe_system(target_arch_override=config.target_arch_override)
                if topology is None
                else topology
            )

            marker_path = config.triton_cache_dir / LOADER_MANIFEST_FILENAME
            bundle_marker_str = str(marker_path) if marker_path.is_file() else None

            sync_result = self._evaluate_marker(
                config=config,
                topology=active_topology,
                marker_path=marker_path,
            )

            rehydrated = False
            if not sync_result.synchronized and config.sync_policy == SyncPolicy.REHYDRATE:
                rehydrated, sync_result, bundle_marker_str = self._attempt_rehydrate(
                    config=config,
                    topology=active_topology,
                    marker_path=marker_path,
                    current_result=sync_result,
                    current_marker=bundle_marker_str,
                )

            duration_us = (time.perf_counter() - t0) * 1_000_000.0
            METRICS.set_gauge("last_healthcheck_duration_us", duration_us)
            METRICS.set_gauge("sync_state_code", sync_state_to_code(sync_result.state))

            if not sync_result.synchronized:
                METRICS.inc("healthcheck_failures_total")
                if config.sync_policy in (SyncPolicy.STRICT, SyncPolicy.REHYDRATE):
                    message = "; ".join(sync_result.reasons)
                    if sync_result.state == SyncState.HETEROGENEOUS_NODE:
                        raise HeterogeneousDeviceError(message)
                    raise ArchSyncError(message)

                logger.warning(
                    "Triton cache sync check failed (%s) under %s policy: %s",
                    sync_result.state.value,
                    config.sync_policy.value,
                    "; ".join(sync_result.reasons),
                )

            report = HealthCheckReport(
                executed=True,
                from_fast_path=False,
                sync_result=sync_result,
                duration_us=duration_us,
                policy_applied=config.sync_policy.value,
                rehydrated=rehydrated,
                bundle_marker_path=bundle_marker_str,
            )
            self._verified_contexts[key] = HealthCheckReport(
                executed=False,
                from_fast_path=True,
                sync_result=sync_result,
                duration_us=duration_us,
                policy_applied=config.sync_policy.value,
                rehydrated=False,
                bundle_marker_path=bundle_marker_str,
            )
            self._last_report = report
            return report

    @staticmethod
    def _evaluate_marker(
        *,
        config: LoaderConfig,
        topology: SystemTopology,
        marker_path: Path,
    ) -> SyncComparisonResult:
        live = topology.active_fingerprint
        if not marker_path.is_file():
            return evaluate_arch_sync(
                topology,
                None,
                require_exact_driver=config.require_exact_driver,
                require_exact_triton=config.require_exact_triton_version,
            )

        from triton_cache_loader.store import BundleManifest, verify_artifacts

        try:
            manifest = BundleManifest.load(marker_path)
        except (OSError, ValueError, TypeError, KeyError, CorruptBundleError) as exc:
            return SyncComparisonResult(
                state=SyncState.CORRUPT_BUNDLE,
                synchronized=False,
                reasons=(f"Failed to load hydrated manifest {marker_path}: {exc}",),
                live_arch_id=live.arch_id,
                bundle_arch_id=None,
                live_arch_tag=live.arch_tag,
                bundle_arch_tag=None,
            )

        if config.verify_checksums:
            try:
                verify_artifacts(config.triton_cache_dir, manifest)
            except CorruptBundleError as exc:
                return SyncComparisonResult(
                    state=SyncState.CORRUPT_BUNDLE,
                    synchronized=False,
                    reasons=(str(exc),),
                    live_arch_id=live.arch_id,
                    bundle_arch_id=manifest.arch.arch_id,
                    live_arch_tag=live.arch_tag,
                    bundle_arch_tag=manifest.arch.arch_tag,
                )

        return evaluate_arch_sync(
            topology,
            manifest.arch,
            require_exact_driver=config.require_exact_driver,
            require_exact_triton=config.require_exact_triton_version,
        )

    def _attempt_rehydrate(
        self,
        *,
        config: LoaderConfig,
        topology: SystemTopology,
        marker_path: Path,
        current_result: SyncComparisonResult,
        current_marker: Optional[str],
    ) -> tuple[bool, SyncComparisonResult, Optional[str]]:
        if current_result.state == SyncState.HETEROGENEOUS_NODE:
            return False, current_result, current_marker

        try:
            preload_report = PreloadEngine(config).preload(topology, force=True)
        except (BundleNotFoundError, CorruptBundleError, OSError, TritonCacheLoaderError) as exc:
            live = topology.active_fingerprint
            failed_result = SyncComparisonResult(
                state=current_result.state,
                synchronized=False,
                reasons=(*current_result.reasons, f"Rehydration failed: {exc}"),
                live_arch_id=live.arch_id,
                bundle_arch_id=current_result.bundle_arch_id,
                live_arch_tag=live.arch_tag,
                bundle_arch_tag=current_result.bundle_arch_tag,
            )
            return False, failed_result, current_marker

        if preload_report.source == "none" or preload_report.manifest is None:
            return False, current_result, current_marker

        METRICS.inc("rehydrations_total")
        new_marker = str(marker_path) if marker_path.is_file() else current_marker
        re_evaluated = evaluate_arch_sync(
            topology,
            preload_report.manifest.arch,
            require_exact_driver=config.require_exact_driver,
            require_exact_triton=config.require_exact_triton_version,
        )
        return True, re_evaluated, new_marker

    def last_report(self) -> Optional[HealthCheckReport]:
        """Return the most recent full HealthCheckReport, if any."""
        with self._lock:
            return self._last_report

    def reset(self) -> None:
        """Clear cached per-context verification state."""
        with self._lock:
            self._verified_contexts.clear()
            self._last_report = None


EXECUTION_HEALTH_CHECK = ExecutionSyncHealthCheck()
