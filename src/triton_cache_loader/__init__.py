"""Architecture-synchronized Triton autotuning & kernel cache preloader."""

from __future__ import annotations

import os
import sys

TYPE_CHECKING = False

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any, Dict, Optional, Union

    from triton_cache_loader.config import CacheMode, LoaderConfig, SyncPolicy
    from triton_cache_loader.engine import HealthCheckReport, PreloadReport
    from triton_cache_loader.engine.exceptions import (
        ArchSyncError,
        BundleNotFoundError,
        CacheMissError,
        CorruptBundleError,
        HeterogeneousDeviceError,
        TritonCacheLoaderError,
    )
    from triton_cache_loader.probe.fingerprint import SyncState
    from triton_cache_loader.store import BundleManifest

_TRITON_MANAGER_SPEC = "triton_cache_loader.hooks.triton_manager:ArchSyncedCacheManager"

_LAZY_EXPORTS = {
    "CacheMode": ("triton_cache_loader.config", "CacheMode"),
    "LoaderConfig": ("triton_cache_loader.config", "LoaderConfig"),
    "SyncPolicy": ("triton_cache_loader.config", "SyncPolicy"),
    "ArchSyncError": ("triton_cache_loader.engine.exceptions", "ArchSyncError"),
    "BundleNotFoundError": ("triton_cache_loader.engine.exceptions", "BundleNotFoundError"),
    "CacheMissError": ("triton_cache_loader.engine.exceptions", "CacheMissError"),
    "CorruptBundleError": ("triton_cache_loader.engine.exceptions", "CorruptBundleError"),
    "HeterogeneousDeviceError": ("triton_cache_loader.engine.exceptions", "HeterogeneousDeviceError"),
    "TritonCacheLoaderError": ("triton_cache_loader.engine.exceptions", "TritonCacheLoaderError"),
    "SyncState": ("triton_cache_loader.probe.fingerprint", "SyncState"),
}
_LAZY_SUBMODULES = frozenset({"config", "engine", "hooks", "probe", "store"})

__all__ = [
    "ArchSyncError",
    "BundleNotFoundError",
    "CacheMissError",
    "CacheMode",
    "CorruptBundleError",
    "HeterogeneousDeviceError",
    "LoaderConfig",
    "SyncPolicy",
    "SyncState",
    "TritonCacheLoaderError",
    "activate",
    "deactivate",
    "health_check",
    "metrics_text",
    "pack",
    "preload",
    "status",
]


def __getattr__(name: str) -> "Any":
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        mod = __import__(module_name, fromlist=[attr_name])
        value = getattr(mod, attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        mod = __import__(f"{__name__}.{name}", fromlist=[name])
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def activate(
    config: Optional["LoaderConfig"] = None,
    preload_now: bool = True,
) -> Optional["PreloadReport"]:
    """Enable arch-synced Triton cache management, preload bundles, and install runtime hooks."""
    from triton_cache_loader.config import LoaderConfig
    from triton_cache_loader.hooks.autotuner_guard import install_autotuner_guard
    from triton_cache_loader.hooks.import_hook import install_lazy_hook

    cfg = config if config is not None else LoaderConfig.from_env()
    os.environ["TRITON_CACHE_MANAGER"] = _TRITON_MANAGER_SPEC
    os.environ["TRITON_CACHE_DIR"] = str(cfg.triton_cache_dir)

    report: Optional[PreloadReport] = None
    if preload_now:
        report = preload(cfg)

    if "triton" in sys.modules or "triton.runtime.autotuner" in sys.modules:
        install_autotuner_guard(cfg)

    install_lazy_hook(cfg)
    return report


def deactivate() -> None:
    """Remove runtime hooks and clear ArchSyncedCacheManager environment wiring."""
    from triton_cache_loader.hooks.autotuner_guard import uninstall_autotuner_guard
    from triton_cache_loader.hooks.import_hook import uninstall_lazy_hook

    uninstall_lazy_hook()
    uninstall_autotuner_guard()
    if os.environ.get("TRITON_CACHE_MANAGER") == _TRITON_MANAGER_SPEC:
        os.environ.pop("TRITON_CACHE_MANAGER", None)


def preload(
    config: Optional["LoaderConfig"] = None,
    force: bool = False,
) -> "PreloadReport":
    """Preload and atomically hydrate the active architecture's Triton cache bundle."""
    from triton_cache_loader.config import LoaderConfig
    from triton_cache_loader.engine import PreloadEngine

    cfg = config if config is not None else LoaderConfig.from_env()
    report = PreloadEngine(cfg).preload(force=force)
    guard_mod = sys.modules.get("triton_cache_loader.hooks.autotuner_guard")
    if guard_mod is not None:
        invalidate = getattr(guard_mod, "invalidate_autotune_index", None)
        if invalidate is not None:
            invalidate(cfg.triton_cache_dir)
    return report


def health_check(
    config: Optional["LoaderConfig"] = None,
    force: bool = False,
) -> "HealthCheckReport":
    """Run the single-shot execution sync health check for the active topology."""
    from triton_cache_loader.config import LoaderConfig
    from triton_cache_loader.engine import EXECUTION_HEALTH_CHECK

    cfg = config if config is not None else LoaderConfig.from_env()
    return EXECUTION_HEALTH_CHECK.check_once(cfg, force=force)


def pack(
    source_cache_dir: "Union[str, Path]",
    store_dir: Optional["Union[str, Path]"] = None,
    overwrite: bool = True,
) -> "BundleManifest":
    """Pack a populated Triton cache directory into an arch-indexed, SHA-256 verified bundle."""
    from pathlib import Path

    from triton_cache_loader.config import LoaderConfig
    from triton_cache_loader.probe import probe_system
    from triton_cache_loader.store import LocalBundleStore

    cfg = LoaderConfig.from_env(store_dir=store_dir) if store_dir is not None else LoaderConfig.from_env()
    topology = probe_system(target_arch_override=cfg.target_arch_override)
    store = LocalBundleStore(cfg.store_dir)
    return store.pack_from_cache_dir(
        Path(source_cache_dir).expanduser(),
        topology.active_fingerprint,
        overwrite=overwrite,
    )


def _serialize_manifest_summary(manifest: "Any") -> "Dict[str, Any]":
    return {
        "schema_version": getattr(manifest, "schema_version", "1.0"),
        "created_at": getattr(manifest, "created_at", None),
        "arch_id": manifest.arch.arch_id,
        "arch_tag": manifest.arch.arch_tag,
        "artifact_count": len(getattr(manifest, "artifacts", [])),
        "autotune_keys": getattr(manifest, "autotune_keys", 0),
    }


def _read_hydrated_marker(triton_cache_dir: "Path") -> Optional["Dict[str, Any]"]:
    import json

    marker = triton_cache_dir / ".loader_manifest.json"
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def status(config: Optional["LoaderConfig"] = None) -> "Dict[str, Any]":
    """Return a structured status snapshot of hardware topology, store bundles, hooks, and metrics."""
    from triton_cache_loader.config import LoaderConfig
    from triton_cache_loader.engine import EXECUTION_HEALTH_CHECK, METRICS
    from triton_cache_loader.hooks.autotuner_guard import is_autotuner_guard_installed
    from triton_cache_loader.hooks.import_hook import is_lazy_hook_installed
    from triton_cache_loader.probe import probe_system
    from triton_cache_loader.store import LocalBundleStore

    cfg = config if config is not None else LoaderConfig.from_env()
    topology = probe_system(target_arch_override=cfg.target_arch_override)
    store = LocalBundleStore(cfg.store_dir)
    bundles = store.list_bundles()
    last = EXECUTION_HEALTH_CHECK.last_report()

    last_hc_dict: Optional[Dict[str, Any]] = None
    if last is not None:
        last_hc_dict = {
            "executed": last.executed,
            "from_fast_path": last.from_fast_path,
            "state": last.sync_result.state.value,
            "synchronized": last.sync_result.synchronized,
            "reasons": list(last.sync_result.reasons),
            "duration_us": last.duration_us,
            "policy_applied": last.policy_applied,
            "rehydrated": last.rehydrated,
            "bundle_marker_path": last.bundle_marker_path,
        }

    return {
        "config": {
            "store_dir": str(cfg.store_dir),
            "triton_cache_dir": str(cfg.triton_cache_dir),
            "remote_url": cfg.remote_url,
            "cache_mode": cfg.cache_mode.value,
            "sync_policy": cfg.sync_policy.value,
            "target_arch_override": cfg.target_arch_override,
            "require_exact_driver": cfg.require_exact_driver,
            "require_exact_triton_version": cfg.require_exact_triton_version,
            "verify_checksums": cfg.verify_checksums,
            "auto_preload_on_import": cfg.auto_preload_on_import,
        },
        "active_arch_id": topology.active_fingerprint.arch_id,
        "active_arch_tag": topology.active_fingerprint.arch_tag,
        "topology": topology.to_dict(),
        "has_matching_bundle": store.has_bundle(topology.active_fingerprint.arch_id),
        "local_bundles": [_serialize_manifest_summary(b) for b in bundles],
        "hydrated_marker": _read_hydrated_marker(cfg.triton_cache_dir),
        "last_health_check": last_hc_dict,
        "hooks": {
            "lazy_hook_installed": is_lazy_hook_installed(),
            "autotuner_guard_installed": is_autotuner_guard_installed(),
            "triton_cache_manager_env": os.environ.get("TRITON_CACHE_MANAGER"),
            "triton_cache_dir_env": os.environ.get("TRITON_CACHE_DIR"),
        },
        "metrics": METRICS.snapshot(),
    }


def metrics_text() -> str:
    """Return Prometheus-formatted metrics text from the global metrics registry."""
    from triton_cache_loader.engine import METRICS

    return METRICS.to_prometheus_text()
