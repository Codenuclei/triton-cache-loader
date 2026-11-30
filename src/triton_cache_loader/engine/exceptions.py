"""Domain-specific exceptions for triton-cache-loader."""

from __future__ import annotations


class TritonCacheLoaderError(RuntimeError):
    """Base exception for all triton-cache-loader failures."""


class ArchSyncError(TritonCacheLoaderError):
    """Raised when live GPU/CPU architecture is out of sync with the preloaded cache."""


class HeterogeneousDeviceError(ArchSyncError):
    """Raised when visible GPUs on a node have mismatched architectures or SM counts."""


class CacheMissError(TritonCacheLoaderError):
    """Raised in FAIL_ON_MISS / strict modes when an unseen kernel or autotune key is requested."""


class CorruptBundleError(TritonCacheLoaderError):
    """Raised when bundle manifest or artifact SHA-256 verification fails."""


class BundleNotFoundError(TritonCacheLoaderError):
    """Raised when no matching architecture bundle exists in local or remote stores."""
