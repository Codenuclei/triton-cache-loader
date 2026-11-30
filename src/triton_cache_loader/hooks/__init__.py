"""Triton runtime integration hooks: CacheManager, Autotuner guard, and lazy import hook."""

from __future__ import annotations

TYPE_CHECKING = False

if TYPE_CHECKING:
    from typing import Any

    from triton_cache_loader.hooks.autotuner_guard import (
        install_autotuner_guard,
        is_autotuner_guard_installed,
        uninstall_autotuner_guard,
    )
    from triton_cache_loader.hooks.import_hook import (
        TritonImportFinder,
        install_lazy_hook,
        is_lazy_hook_installed,
        uninstall_lazy_hook,
    )
    from triton_cache_loader.hooks.triton_manager import (
        ArchArtifactRemoteBackend,
        ArchSyncedCacheManager,
    )

_EXPORT_MAP = {
    "ArchArtifactRemoteBackend": ("triton_cache_loader.hooks.triton_manager", "ArchArtifactRemoteBackend"),
    "ArchSyncedCacheManager": ("triton_cache_loader.hooks.triton_manager", "ArchSyncedCacheManager"),
    "TritonImportFinder": ("triton_cache_loader.hooks.import_hook", "TritonImportFinder"),
    "install_autotuner_guard": ("triton_cache_loader.hooks.autotuner_guard", "install_autotuner_guard"),
    "install_lazy_hook": ("triton_cache_loader.hooks.import_hook", "install_lazy_hook"),
    "is_autotuner_guard_installed": ("triton_cache_loader.hooks.autotuner_guard", "is_autotuner_guard_installed"),
    "is_lazy_hook_installed": ("triton_cache_loader.hooks.import_hook", "is_lazy_hook_installed"),
    "uninstall_autotuner_guard": ("triton_cache_loader.hooks.autotuner_guard", "uninstall_autotuner_guard"),
    "uninstall_lazy_hook": ("triton_cache_loader.hooks.import_hook", "uninstall_lazy_hook"),
}

__all__ = sorted(_EXPORT_MAP)


def __getattr__(name: str) -> Any:
    if name not in _EXPORT_MAP:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORT_MAP[name]
    mod = __import__(module_name, fromlist=[attr_name])
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value
