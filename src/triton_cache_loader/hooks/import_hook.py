"""Zero-overhead lazy sys.meta_path import hook for OpenAI Triton."""

from __future__ import annotations

import os
import sys
import threading

TYPE_CHECKING = False

if TYPE_CHECKING:
    import importlib.machinery
    from typing import Any, Callable, Optional, Sequence, Set

_HOOK_LOCK = threading.RLock()


class _PostAutotunerImportLoader:
    """Loader wrapper that installs autotuner_guard right after triton.runtime.autotuner loads."""

    def __init__(self, orig_loader: Any, callback: Callable[[], None]) -> None:
        self._orig_loader = orig_loader
        self._callback = callback

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        create_fn = getattr(self._orig_loader, "create_module", None)
        if create_fn is not None:
            return create_fn(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._orig_loader.exec_module(module)
        self._callback()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig_loader, name)


def _trigger_triton_preload(config: Optional[Any] = None) -> None:
    """Configure Triton environment variables and run PreloadEngine if enabled."""
    if os.environ.get("TRITON_CACHE_LOADER_DISABLE") == "1":
        return

    from triton_cache_loader.config import LoaderConfig
    from triton_cache_loader.engine import PreloadEngine

    cfg = config if config is not None else LoaderConfig.from_env()
    os.environ.setdefault("TRITON_CACHE_DIR", str(cfg.triton_cache_dir))
    if os.environ.get("TRITON_CACHE_LOADER_NO_MANAGER") != "1":
        os.environ.setdefault(
            "TRITON_CACHE_MANAGER",
            "triton_cache_loader.hooks.triton_manager:ArchSyncedCacheManager",
        )
    if cfg.auto_preload_on_import:
        # Guard CUDA driver probing during `import triton` so parent processes stay fork-safe
        # (prevents poisoning fork()-based vLLM V1 EngineCore / PyTorch worker subprocesses).
        prev = os.environ.get("TRITON_CACHE_LOADER_IN_IMPORT_HOOK")
        os.environ["TRITON_CACHE_LOADER_IN_IMPORT_HOOK"] = "1"
        try:
            PreloadEngine(cfg).preload()
        finally:
            if prev is None:
                os.environ.pop("TRITON_CACHE_LOADER_IN_IMPORT_HOOK", None)
            else:
                os.environ["TRITON_CACHE_LOADER_IN_IMPORT_HOOK"] = prev


class TritonImportFinder:
    """MetaPathFinder that activates cache preloading and guards only when triton is imported."""

    def __init__(self, config: Optional[Any] = None) -> None:
        self._config = config
        self._lock = threading.RLock()
        self._triton_triggered = False
        self._guard_installed = False
        self._resolving: Set[str] = set()

    def invalidate_caches(self) -> None:
        """No-op to satisfy the MetaPathFinder protocol."""
        return None

    def _install_guard(self) -> None:
        with self._lock:
            if self._guard_installed:
                return
            from triton_cache_loader.config import LoaderConfig
            from triton_cache_loader.hooks.autotuner_guard import install_autotuner_guard

            cfg = self._config if self._config is not None else LoaderConfig.from_env()
            if install_autotuner_guard(cfg):
                self._guard_installed = True

    def find_spec(
        self,
        fullname: str,
        path: Optional[Sequence[str]],
        target: Optional[Any] = None,
    ) -> Optional[importlib.machinery.ModuleSpec]:
        if fullname != "triton" and fullname != "triton.runtime.autotuner":
            return None

        if fullname == "triton":
            with self._lock:
                if not self._triton_triggered:
                    self._triton_triggered = True
                    _trigger_triton_preload(self._config)
            return None

        # fullname == "triton.runtime.autotuner"
        with self._lock:
            if self._guard_installed or fullname in self._resolving:
                return None

            self._resolving.add(fullname)
            try:
                meta_path = list(sys.meta_path)
                try:
                    start_idx = meta_path.index(self) + 1
                except ValueError:
                    start_idx = 0

                spec: Optional[importlib.machinery.ModuleSpec] = None
                for finder in meta_path[start_idx:]:
                    if finder is self:
                        continue
                    find_spec_fn = getattr(finder, "find_spec", None)
                    if find_spec_fn is None:
                        continue
                    spec = find_spec_fn(fullname, path, target)
                    if spec is not None:
                        break

                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _PostAutotunerImportLoader(spec.loader, self._install_guard)
                    return spec
            finally:
                self._resolving.discard(fullname)

        return None


def install_lazy_hook(config: Optional[Any] = None) -> TritonImportFinder:
    """Idempotently install TritonImportFinder onto sys.meta_path."""
    with _HOOK_LOCK:
        for finder in sys.meta_path:
            if isinstance(finder, TritonImportFinder):
                if config is not None:
                    finder._config = config
                if "triton.runtime.autotuner" in sys.modules and not finder._guard_installed:
                    finder._install_guard()
                return finder

        finder = TritonImportFinder(config=config)
        sys.meta_path.insert(0, finder)
        if "triton.runtime.autotuner" in sys.modules:
            finder._install_guard()
        return finder


def uninstall_lazy_hook() -> bool:
    """Remove any installed TritonImportFinder instances from sys.meta_path."""
    with _HOOK_LOCK:
        before = len(sys.meta_path)
        sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, TritonImportFinder)]
        return len(sys.meta_path) != before


def is_lazy_hook_installed() -> bool:
    """Return True if a TritonImportFinder is currently registered on sys.meta_path."""
    with _HOOK_LOCK:
        return any(isinstance(f, TritonImportFinder) for f in sys.meta_path)
