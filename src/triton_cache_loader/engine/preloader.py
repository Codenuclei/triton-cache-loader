"""Atomic architecture-indexed Triton cache preloader."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from triton_cache_loader.config import CacheMode, LoaderConfig
from triton_cache_loader.engine.exceptions import BundleNotFoundError, CorruptBundleError
from triton_cache_loader.engine.metrics import METRICS
from triton_cache_loader.probe.fingerprint import SystemTopology, probe_system

if TYPE_CHECKING:
    from triton_cache_loader.store import BundleManifest, RemoteBundleStore

LOADER_MANIFEST_FILENAME = ".loader_manifest.json"
_MAX_HYDRATE_WORKERS = 8

_REMOTE_STORE_LOCK = threading.Lock()
_REMOTE_STORE_CACHE: Dict[Tuple[str, float], "RemoteBundleStore"] = {}

_HYDRATION_LOCKS_GUARD = threading.Lock()
_HYDRATION_LOCKS: Dict[Path, threading.Lock] = {}


def _get_remote_store(remote_url: str, timeout_s: float) -> "RemoteBundleStore":
    """Return a shared RemoteBundleStore keyed by (remote_url, timeout_s) to retain circuit state."""
    from triton_cache_loader.store import RemoteBundleStore

    key = (remote_url.rstrip("/"), float(timeout_s))
    with _REMOTE_STORE_LOCK:
        store = _REMOTE_STORE_CACHE.get(key)
        if store is None:
            store = RemoteBundleStore(remote_url, timeout_s=timeout_s)
            _REMOTE_STORE_CACHE[key] = store
        return store


def _get_hydration_lock(cache_dir: Path) -> threading.Lock:
    """Return a per-triton_cache_dir mutex to coordinate concurrent preload() calls."""
    resolved = cache_dir.expanduser().resolve(strict=False)
    with _HYDRATION_LOCKS_GUARD:
        lock = _HYDRATION_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _HYDRATION_LOCKS[resolved] = lock
        return lock


def _is_link_or_junction(path: Path) -> bool:
    """Return True if path is a symlink or Windows NTFS junction."""
    is_junction = getattr(os.path, "isjunction", None)
    try:
        if path.is_symlink() or os.path.islink(path):
            return True
        if is_junction is not None and is_junction(path):
            return True
    except OSError:
        return True
    return False


def _validate_rel_parts(relative_path: str) -> Tuple[str, ...]:
    """Validate a manifest relative path and return its POSIX path segments."""
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise CorruptBundleError(f"Unsafe empty artifact path in manifest: {relative_path!r}")
    normalized = relative_path.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise CorruptBundleError(f"Unsafe absolute artifact path in manifest: {relative_path}")
    raw_parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in raw_parts):
        raise CorruptBundleError(f"Unsafe relative artifact path in manifest: {relative_path}")
    posix = PurePosixPath(normalized)
    if posix.is_absolute() or not posix.parts or any(part in ("", ".", "..") for part in posix.parts):
        raise CorruptBundleError(f"Unsafe relative artifact path in manifest: {relative_path}")
    return posix.parts


@dataclass(frozen=True)
class PreloadReport:
    """Summary of a cache bundle preload operation."""

    arch_id: str
    arch_tag: str
    source: str  # "local" | "remote" | "none"
    hydrated_files: int
    autotune_files: int
    bytes_copied: int
    verified_sha256: bool
    manifest: Optional[BundleManifest]
    duration_ms: float


def _resolve_safe_relative_path(base_dir: Path, relative_path: str) -> Path:
    """Resolve ``relative_path`` under ``base_dir``, rejecting path traversal."""
    parts = _validate_rel_parts(relative_path)
    rel = Path(*parts)
    if rel.is_absolute():
        raise CorruptBundleError(f"Unsafe absolute artifact path in manifest: {relative_path}")
    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / rel).resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise CorruptBundleError(
            f"Unsafe artifact path escapes target directory: {relative_path}"
        ) from exc
    return resolved_target


class PreloadEngine:
    """Preloads architecture-matched Triton cache bundles into ``TRITON_CACHE_DIR``."""

    def __init__(self, config: LoaderConfig) -> None:
        self.config = config
        self._autotune_index: Dict[str, Any] = {}

    def preload(
        self,
        topology: Optional[SystemTopology] = None,
        *,
        force: bool = False,
    ) -> PreloadReport:
        """Probe hardware, locate matching bundle, verify checksums, and hydrate atomically."""
        t0 = time.perf_counter()
        active_topology = (
            probe_system(target_arch_override=self.config.target_arch_override)
            if topology is None
            else topology
        )
        arch_fp = active_topology.active_fingerprint
        arch_id = arch_fp.arch_id
        arch_tag = arch_fp.arch_tag

        local_store = self._new_local_store()
        source = "none"
        manifest: Optional[BundleManifest] = None

        if local_store.has_bundle(arch_id):
            source = "local"
            manifest = local_store.load_manifest(arch_id)
        elif self.config.remote_url:
            remote_store = _get_remote_store(
                self.config.remote_url,
                self.config.request_timeout_s,
            )
            try:
                manifest = remote_store.fetch_bundle(
                    arch_id,
                    local_store,
                    verify_checksums=self.config.verify_checksums,
                )
                source = "remote"
            except BundleNotFoundError as exc:
                from triton_cache_loader.store.remote_store import CircuitBreakerOpenError

                if isinstance(exc, CircuitBreakerOpenError) and self.config.cache_mode == CacheMode.FAIL_ON_MISS:
                    raise
                source = "none"
                manifest = None

        if manifest is None or source == "none":
            METRICS.inc("preload_misses_total")
            if self.config.cache_mode == CacheMode.FAIL_ON_MISS:
                raise BundleNotFoundError(
                    f"No Triton cache bundle found for architecture {arch_tag} ({arch_id}) "
                    f"in store {self.config.store_dir}"
                    + (f" or remote {self.config.remote_url}" if self.config.remote_url else "")
                )
            duration_ms = (time.perf_counter() - t0) * 1000.0
            return PreloadReport(
                arch_id=arch_id,
                arch_tag=arch_tag,
                source="none",
                hydrated_files=0,
                autotune_files=0,
                bytes_copied=0,
                verified_sha256=False,
                manifest=None,
                duration_ms=duration_ms,
            )

        cache_dir = self.config.triton_cache_dir
        hydration_lock = _get_hydration_lock(cache_dir)

        with hydration_lock:
            cache_dir.mkdir(parents=True, exist_ok=True)

            if not force and self._is_already_hydrated(
                cache_dir, manifest, verify_checksums=self.config.verify_checksums
            ):
                autotune_index = self._build_autotune_index_from_cache(cache_dir, manifest)
                self._autotune_index = autotune_index
                METRICS.inc("preload_hits_total")
                duration_ms = (time.perf_counter() - t0) * 1000.0
                return PreloadReport(
                    arch_id=arch_id,
                    arch_tag=arch_tag,
                    source=source,
                    hydrated_files=0,
                    autotune_files=len(autotune_index),
                    bytes_copied=0,
                    verified_sha256=self.config.verify_checksums,
                    manifest=manifest,
                    duration_ms=duration_ms,
                )

            if source == "local" and self.config.verify_checksums:
                manifest = local_store.verify_bundle(arch_id)

            bundle_artifacts_dir = local_store.bundle_dir(arch_id) / "artifacts"
            bundle_root = bundle_artifacts_dir.resolve()
            cache_root = cache_dir.resolve()

            hydrated_files = 0
            autotune_files = 0
            bytes_copied = 0
            new_autotune_index: Dict[str, Any] = {}

            staging_dir = Path(
                tempfile.mkdtemp(prefix=".staging-", dir=str(cache_root))
            )
            staging_root = staging_dir.resolve()
            try:
                work_items: List[Tuple[Any, Path, Path, Path]] = []
                parent_rel_dirs: Set[Tuple[str, ...]] = set()

                for entry in manifest.artifacts:
                    rel_parts = _validate_rel_parts(entry.relative_path)
                    src_path = bundle_root.joinpath(*rel_parts)
                    staged_path = staging_root.joinpath(*rel_parts)
                    target_path = cache_root.joinpath(*rel_parts)
                    if len(rel_parts) > 1:
                        parent_rel_dirs.add(rel_parts[:-1])
                    work_items.append((entry, src_path, staged_path, target_path))

                # Validate and pre-create unique parent directories before parallel copy
                for rel_dir_parts in sorted(parent_rel_dirs):
                    src_parent = bundle_root.joinpath(*rel_dir_parts)
                    if _is_link_or_junction(src_parent) or not src_parent.resolve().is_relative_to(bundle_root):
                        raise CorruptBundleError(
                            f"Unsafe artifact parent directory escapes bundle root: {'/'.join(rel_dir_parts)}"
                        )
                    staging_root.joinpath(*rel_dir_parts).mkdir(parents=True, exist_ok=True)
                    dst_parent = cache_root.joinpath(*rel_dir_parts)
                    dst_parent.mkdir(parents=True, exist_ok=True)
                    if _is_link_or_junction(dst_parent) or not dst_parent.resolve().is_relative_to(cache_root):
                        raise CorruptBundleError(
                            f"Unsafe target directory escapes cache root: {'/'.join(rel_dir_parts)}"
                        )

                # Validate source and target leaf paths without redundant per-file resolve when safe
                for entry, src_path, _, target_path in work_items:
                    if _is_link_or_junction(src_path) or not src_path.is_file():
                        raise CorruptBundleError(
                            f"Missing or unsafe bundle artifact '{entry.relative_path}' at {src_path}"
                        )
                    if target_path.exists() and _is_link_or_junction(target_path):
                        raise CorruptBundleError(
                            f"Unsafe symlink/junction at target artifact path: {entry.relative_path}"
                        )

                def _hydrate_one(item: Tuple[Any, Path, Path, Path]) -> Tuple[Any, int, Optional[Any]]:
                    entry, src_path, staged_path, target_path = item
                    shutil.copy2(src_path, staged_path)
                    os.replace(staged_path, target_path)
                    size = entry.size_bytes
                    payload = None
                    if entry.relative_path.endswith(".autotune.json") or entry.kind == "autotune":
                        payload = self._read_autotune_payload(target_path)
                    return entry, size, payload

                if len(work_items) <= 4:
                    results = [_hydrate_one(item) for item in work_items]
                else:
                    workers = min(_MAX_HYDRATE_WORKERS, len(work_items))
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        results = list(pool.map(_hydrate_one, work_items))

                for entry, size, payload in results:
                    hydrated_files += 1
                    bytes_copied += size
                    if entry.relative_path.endswith(".autotune.json") or entry.kind == "autotune":
                        autotune_files += 1
                        if payload is not None:
                            new_autotune_index[entry.relative_path] = payload

                staged_marker = staging_root / LOADER_MANIFEST_FILENAME
                staged_marker.write_text(manifest.to_json(), encoding="utf-8")
                os.replace(staged_marker, cache_root / LOADER_MANIFEST_FILENAME)
            finally:
                shutil.rmtree(staging_dir, ignore_errors=True)

            self._autotune_index = new_autotune_index
            METRICS.inc("preload_hits_total")
            duration_ms = (time.perf_counter() - t0) * 1000.0
            return PreloadReport(
                arch_id=arch_id,
                arch_tag=arch_tag,
                source=source,
                hydrated_files=hydrated_files,
                autotune_files=autotune_files,
                bytes_copied=bytes_copied,
                verified_sha256=self.config.verify_checksums,
                manifest=manifest,
                duration_ms=duration_ms,
            )

    def load_autotune_index(self) -> Dict[str, Any]:
        """Return cached in-memory map of preloaded ``.autotune.json`` payloads."""
        if self._autotune_index:
            return dict(self._autotune_index)

        cache_dir = self.config.triton_cache_dir
        if not cache_dir.is_dir():
            return {}

        index: Dict[str, Any] = {}
        marker_path = cache_dir / LOADER_MANIFEST_FILENAME
        if marker_path.is_file():
            try:
                from triton_cache_loader.store import BundleManifest

                manifest = BundleManifest.load(marker_path)
                index = self._build_autotune_index_from_cache(cache_dir, manifest)
                self._autotune_index = index
                return dict(index)
            except (OSError, ValueError, CorruptBundleError):
                pass

        cache_root = cache_dir.resolve()
        for root, dirnames, filenames in os.walk(cache_root, followlinks=False):
            root_path = Path(root)
            safe_dirnames: List[str] = []
            for dirname in sorted(dirnames):
                if dirname.startswith(".staging"):
                    continue
                cand_dir = root_path / dirname
                if _is_link_or_junction(cand_dir):
                    continue
                try:
                    if not cand_dir.resolve().is_relative_to(cache_root):
                        continue
                except OSError:
                    continue
                safe_dirnames.append(dirname)
            dirnames[:] = safe_dirnames

            for filename in sorted(filenames):
                if not filename.endswith(".autotune.json"):
                    continue
                cand_file = root_path / filename
                if _is_link_or_junction(cand_file):
                    continue
                try:
                    resolved_file = cand_file.resolve()
                except OSError:
                    continue
                if not resolved_file.is_relative_to(cache_root):
                    continue
                rel = resolved_file.relative_to(cache_root).as_posix()
                payload = self._read_autotune_payload(resolved_file)
                if payload is not None:
                    index[rel] = payload

        self._autotune_index = index
        return dict(index)

    def _new_local_store(self):
        from triton_cache_loader.store import LocalBundleStore

        return LocalBundleStore(self.config.store_dir)

    @staticmethod
    def _read_autotune_payload(path: Path) -> Optional[Any]:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    @staticmethod
    def _is_already_hydrated(
        cache_dir: Path,
        manifest: BundleManifest,
        *,
        verify_checksums: bool = False,
    ) -> bool:
        from triton_cache_loader.store import BundleManifest, sha256_file

        marker_path = cache_dir / LOADER_MANIFEST_FILENAME
        if not marker_path.is_file():
            return False
        try:
            current = BundleManifest.load(marker_path)
        except (OSError, ValueError, CorruptBundleError):
            return False
        if current.arch.arch_id != manifest.arch.arch_id:
            return False
        if len(current.artifacts) != len(manifest.artifacts):
            return False

        cache_root = cache_dir.resolve()
        targets_to_hash: List[Tuple[Path, str]] = []
        for entry in manifest.artifacts:
            try:
                rel_parts = _validate_rel_parts(entry.relative_path)
            except CorruptBundleError:
                return False
            target = cache_root.joinpath(*rel_parts)
            if _is_link_or_junction(target):
                return False
            try:
                resolved_target = target.resolve()
            except OSError:
                return False
            if not resolved_target.is_relative_to(cache_root):
                return False
            if not resolved_target.is_file() or resolved_target.stat().st_size != entry.size_bytes:
                return False
            if verify_checksums:
                targets_to_hash.append((resolved_target, entry.sha256))

        if verify_checksums and targets_to_hash:
            if len(targets_to_hash) <= 4:
                for resolved_target, expected_sha in targets_to_hash:
                    if sha256_file(resolved_target) != expected_sha:
                        return False
            else:
                workers = min(_MAX_HYDRATE_WORKERS, len(targets_to_hash))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    checks = pool.map(
                        lambda item: sha256_file(item[0]) == item[1],
                        targets_to_hash,
                    )
                    if not all(checks):
                        return False
        return True

    def _build_autotune_index_from_cache(
        self, cache_dir: Path, manifest: BundleManifest
    ) -> Dict[str, Any]:
        index: Dict[str, Any] = {}
        for entry in manifest.artifacts:
            if entry.relative_path.endswith(".autotune.json") or entry.kind == "autotune":
                try:
                    target = _resolve_safe_relative_path(cache_dir, entry.relative_path)
                except CorruptBundleError:
                    continue
                if target.is_file():
                    payload = self._read_autotune_payload(target)
                    if payload is not None:
                        index[entry.relative_path] = payload
        return index
