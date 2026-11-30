"""Local content-addressed bundle store backed by atomic filesystem staging."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

from triton_cache_loader.engine.exceptions import BundleNotFoundError, CorruptBundleError
from triton_cache_loader.probe.fingerprint import ArchFingerprint
from triton_cache_loader.store.manifest import (
    ArtifactEntry,
    BundleManifest,
    classify_artifact_kind,
    sha256_file,
    verify_artifacts,
)

_SKIPPED_FILES = frozenset({"lock", "lockfile", ".lock", ".loader_manifest.json"})
_SKIPPED_DIRS = frozenset({"__pycache__"})
_ARCH_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_COMMIT_LOCKS_GUARD = threading.Lock()
_COMMIT_LOCKS: Dict[Tuple[Path, str], threading.Lock] = {}


def _get_commit_lock(store_dir: Path, arch_id: str) -> threading.Lock:
    """Return a per-(store_dir, arch_id) mutex protecting atomic bundle swaps."""
    resolved_store = store_dir.resolve(strict=False)
    key = (resolved_store, arch_id)
    with _COMMIT_LOCKS_GUARD:
        lock = _COMMIT_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _COMMIT_LOCKS[key] = lock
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


def _replace_dir_with_retry(src: Path, dst: Path, *, attempts: int = 8) -> None:
    """Replace directory dst with src, retrying transient Windows lock/permission errors."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except (PermissionError, FileExistsError):
            if attempt >= attempts - 1:
                raise
            time.sleep(0.005 * (attempt + 1))


def _validate_arch_id(arch_id: str) -> str:
    """Validate an architecture bundle identifier to prevent path traversal."""
    if not isinstance(arch_id, str) or not arch_id.strip():
        raise ValueError("arch_id must be a non-empty string.")
    if ".." in arch_id or not _ARCH_ID_RE.fullmatch(arch_id):
        raise ValueError(f"Invalid arch_id: {arch_id!r}")
    return arch_id


def _should_skip_dir(name: str) -> bool:
    """Return True for transient or non-cache directories skipped during packing."""
    lower = name.lower()
    return (
        name in _SKIPPED_DIRS
        or lower.startswith(".tmp")
        or lower.startswith("tmp")
        or lower.startswith(".staging")
        or lower.startswith(".backup")
    )


def _should_skip_file(name: str) -> bool:
    """Return True for Triton lockfiles and temporary staging files."""
    lower = name.lower()
    return (
        lower in _SKIPPED_FILES
        or lower.endswith(".lock")
        or lower.endswith(".tmp")
        or lower.startswith(".tmp")
        or lower.startswith("tmp")
    )


class LocalBundleStore:
    """Manages architecture-indexed Triton cache bundles on the local filesystem."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = Path(store_dir).expanduser()

    def bundle_dir(self, arch_id: str) -> Path:
        """Return root directory for a specific architecture bundle."""
        return self.store_dir / _validate_arch_id(arch_id)

    def artifacts_dir(self, arch_id: str) -> Path:
        """Return artifacts subdirectory for a specific architecture bundle."""
        return self.bundle_dir(arch_id) / "artifacts"

    def manifest_path(self, arch_id: str) -> Path:
        """Return manifest.json path for a specific architecture bundle."""
        return self.bundle_dir(arch_id) / "manifest.json"

    def has_bundle(self, arch_id: str) -> bool:
        """Return True if a bundle manifest exists for arch_id."""
        return self.manifest_path(arch_id).is_file()

    def load_manifest(self, arch_id: str) -> Optional[BundleManifest]:
        """Load BundleManifest for arch_id, or None if not present."""
        path = self.manifest_path(arch_id)
        if not path.is_file():
            return None
        return BundleManifest.load(path)

    def list_bundles(self) -> List[BundleManifest]:
        """Return all valid BundleManifest entries stored in store_dir."""
        if not self.store_dir.is_dir():
            return []
        manifests: List[BundleManifest] = []
        for entry in sorted(self.store_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            if entry.name.startswith(".") or _should_skip_dir(entry.name):
                continue
            manifest_file = entry / "manifest.json"
            if manifest_file.is_file():
                manifests.append(BundleManifest.load(manifest_file))
        return manifests

    def commit_staged_bundle(
        self,
        arch_id: str,
        staging_dir: Path,
        *,
        overwrite: bool = True,
    ) -> BundleManifest:
        """Atomically promote a prepared staging directory into the bundle store."""
        validated_id = _validate_arch_id(arch_id)
        staged_manifest_path = staging_dir / "manifest.json"
        if not staged_manifest_path.is_file():
            raise CorruptBundleError(f"Staged bundle missing manifest.json: {staging_dir}")
        manifest = BundleManifest.load(staged_manifest_path)
        if manifest.arch.arch_id != validated_id:
            raise CorruptBundleError(
                f"Staged manifest arch_id {manifest.arch.arch_id!r} != {validated_id!r}"
            )

        self.store_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.bundle_dir(validated_id)
        commit_lock = _get_commit_lock(self.store_dir, validated_id)

        with commit_lock:
            backup_dir: Optional[Path] = None
            if target_dir.exists():
                if not overwrite:
                    raise FileExistsError(f"Bundle already exists for arch_id={validated_id}")
                backup_dir = self.store_dir / f".backup-{validated_id}-{uuid.uuid4().hex[:8]}"
                _replace_dir_with_retry(target_dir, backup_dir)

            try:
                _replace_dir_with_retry(staging_dir, target_dir)
            except Exception:
                if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
                    try:
                        _replace_dir_with_retry(backup_dir, target_dir)
                    except OSError:
                        pass
                raise
            else:
                if backup_dir is not None and backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)

        return manifest

    def pack_from_cache_dir(
        self,
        source_cache_dir: Path,
        arch: ArchFingerprint,
        *,
        overwrite: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> BundleManifest:
        """Pack a populated Triton cache directory into an immutable verified bundle."""
        source_dir = Path(source_cache_dir).expanduser()
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Source Triton cache directory does not exist: {source_dir}")
        source_root = source_dir.resolve()

        validated_id = _validate_arch_id(arch.arch_id)
        if self.has_bundle(validated_id) and not overwrite:
            raise FileExistsError(f"Bundle already exists for arch_id={validated_id}")

        self.store_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(
            tempfile.mkdtemp(prefix=f".staging-{validated_id}-", dir=self.store_dir)
        )
        staging_artifacts = staging_dir / "artifacts"
        staging_artifacts.mkdir(parents=True, exist_ok=True)

        entries: List[ArtifactEntry] = []
        autotune_count = 0

        try:
            for root, dirnames, filenames in os.walk(source_root, followlinks=False):
                root_path = Path(root)
                safe_dirnames: List[str] = []
                for dirname in sorted(dirnames):
                    if _should_skip_dir(dirname):
                        continue
                    cand_dir = root_path / dirname
                    if _is_link_or_junction(cand_dir):
                        continue
                    try:
                        resolved_dir = cand_dir.resolve()
                    except OSError:
                        continue
                    if not resolved_dir.is_relative_to(source_root):
                        continue
                    safe_dirnames.append(dirname)
                dirnames[:] = safe_dirnames

                for filename in sorted(filenames):
                    if _should_skip_file(filename):
                        continue
                    src_file = root_path / filename
                    if _is_link_or_junction(src_file):
                        continue
                    try:
                        resolved_file = src_file.resolve()
                    except OSError:
                        continue
                    if not resolved_file.is_relative_to(source_root):
                        continue
                    if not resolved_file.is_file():
                        continue
                    rel_posix = resolved_file.relative_to(source_root).as_posix()
                    dst_file = staging_artifacts.joinpath(*PurePosixPath(rel_posix).parts)
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(resolved_file, dst_file)

                    size_bytes = dst_file.stat().st_size
                    digest = sha256_file(dst_file)
                    kind = classify_artifact_kind(rel_posix)
                    if rel_posix.lower().endswith(".autotune.json"):
                        autotune_count += 1
                    entries.append(
                        ArtifactEntry(
                            relative_path=rel_posix,
                            sha256=digest,
                            size_bytes=size_bytes,
                            kind=kind,
                        )
                    )

            entries.sort(key=lambda item: item.relative_path)
            manifest = BundleManifest(
                schema_version="1.0",
                created_at=datetime.now(timezone.utc).isoformat(),
                arch=arch,
                artifacts=entries,
                autotune_keys=autotune_count,
                metadata=dict(metadata or {}),
            )
            manifest.save(staging_dir / "manifest.json")
            return self.commit_staged_bundle(validated_id, staging_dir, overwrite=overwrite)
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    def verify_bundle(self, arch_id: str) -> BundleManifest:
        """Load bundle manifest and verify all artifact sizes and SHA-256 digests."""
        validated_id = _validate_arch_id(arch_id)
        if not self.has_bundle(validated_id):
            raise BundleNotFoundError(
                f"No bundle found for architecture {validated_id!r} in {self.store_dir}"
            )
        manifest = self.load_manifest(validated_id)
        if manifest is None:
            raise BundleNotFoundError(
                f"No bundle found for architecture {validated_id!r} in {self.store_dir}"
            )
        if manifest.arch.arch_id != validated_id:
            raise CorruptBundleError(
                f"Manifest arch_id {manifest.arch.arch_id!r} does not match bundle {validated_id!r}"
            )
        verify_artifacts(self.artifacts_dir(validated_id), manifest)
        return manifest
