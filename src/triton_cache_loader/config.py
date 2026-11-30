"""Configuration models and environment variable resolution for triton-cache-loader."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class CacheMode(str, Enum):
    """Controls how runtime autotuning and kernel cache misses are handled."""

    STRICT_PRELOAD = "strict_preload"  # Serve preloaded cache; block autotune sweeps on cache hit; raise on miss if strict
    HYBRID = "hybrid"                  # Serve preloaded cache; allow fallback compilation/tuning only for unseen keys
    FAIL_ON_MISS = "fail_on_miss"      # Enterprise serving mode: never allow runtime autotuning or JIT compilation


class SyncPolicy(str, Enum):
    """Controls action taken when the single-shot execution health check detects arch drift."""

    STRICT = "strict"          # Abort before kernel execution with ArchSyncError
    REHYDRATE = "rehydrate"    # Attempt to pull & hydrate matching bundle for the live arch, then re-verify
    WARN_FALLBACK = "warn"     # Log structured warning/metric and allow execution to proceed


def _default_triton_cache_dir() -> Path:
    explicit = os.environ.get("TRITON_CACHE_DIR")
    if explicit:
        return Path(explicit).expanduser()
    triton_home = os.environ.get("TRITON_HOME")
    base = Path(triton_home).expanduser() if triton_home else Path.home()
    return base / ".triton" / "cache"


def _default_store_dir() -> Path:
    explicit = os.environ.get("TRITON_CACHE_LOADER_STORE")
    if explicit:
        return Path(explicit).expanduser()
    return Path.home() / ".triton_cache_store"


@dataclass(frozen=True)
class LoaderConfig:
    """Immutable runtime configuration resolved from environment variables or caller overrides."""

    store_dir: Path = field(default_factory=_default_store_dir)
    triton_cache_dir: Path = field(default_factory=_default_triton_cache_dir)
    remote_url: Optional[str] = field(
        default_factory=lambda: os.environ.get("TRITON_CACHE_LOADER_REMOTE") or None
    )
    cache_mode: CacheMode = field(
        default_factory=lambda: CacheMode(
            os.environ.get("TRITON_CACHE_LOADER_MODE", CacheMode.STRICT_PRELOAD.value).lower()
        )
    )
    sync_policy: SyncPolicy = field(
        default_factory=lambda: SyncPolicy(
            os.environ.get("TRITON_CACHE_LOADER_SYNC_POLICY", SyncPolicy.STRICT.value).lower()
        )
    )
    target_arch_override: Optional[str] = field(
        default_factory=lambda: os.environ.get("TRITON_CACHE_LOADER_TARGET_ARCH") or None
    )
    require_exact_driver: bool = field(
        default_factory=lambda: os.environ.get("TRITON_CACHE_LOADER_EXACT_DRIVER", "0") == "1"
    )
    require_exact_triton_version: bool = field(
        default_factory=lambda: os.environ.get("TRITON_CACHE_LOADER_EXACT_TRITON", "1") == "1"
    )
    verify_checksums: bool = field(
        default_factory=lambda: os.environ.get("TRITON_CACHE_LOADER_VERIFY_SHA256", "1") == "1"
    )
    auto_preload_on_import: bool = field(
        default_factory=lambda: os.environ.get("TRITON_CACHE_LOADER_AUTO_PRELOAD", "1") == "1"
    )
    request_timeout_s: float = field(
        default_factory=lambda: float(os.environ.get("TRITON_CACHE_LOADER_TIMEOUT_S", "10.0"))
    )

    @classmethod
    def from_env(cls, **overrides: object) -> "LoaderConfig":
        """Build configuration from environment variables with optional keyword overrides."""
        base = cls()
        data = {
            "store_dir": base.store_dir,
            "triton_cache_dir": base.triton_cache_dir,
            "remote_url": base.remote_url,
            "cache_mode": base.cache_mode,
            "sync_policy": base.sync_policy,
            "target_arch_override": base.target_arch_override,
            "require_exact_driver": base.require_exact_driver,
            "require_exact_triton_version": base.require_exact_triton_version,
            "verify_checksums": base.verify_checksums,
            "auto_preload_on_import": base.auto_preload_on_import,
            "request_timeout_s": base.request_timeout_s,
        }
        for key, value in overrides.items():
            if value is not None:
                if key in ("store_dir", "triton_cache_dir") and not isinstance(value, Path):
                    value = Path(str(value)).expanduser()
                elif key == "cache_mode" and not isinstance(value, CacheMode):
                    value = CacheMode(str(value).lower())
                elif key == "sync_policy" and not isinstance(value, SyncPolicy):
                    value = SyncPolicy(str(value).lower())
                data[key] = value
        return cls(**data)
