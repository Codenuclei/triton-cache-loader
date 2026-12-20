"""OpenAI Triton CacheManager and RemoteCacheBackend implementations with arch-sync enforcement."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterator, List, Optional, Union

from triton_cache_loader.config import CacheMode, LoaderConfig
from triton_cache_loader.engine import EXECUTION_HEALTH_CHECK, METRICS
from triton_cache_loader.engine.exceptions import CacheMissError
from triton_cache_loader.probe import probe_system
from triton_cache_loader.store import LocalBundleStore

# Triton 3.8+ enforces strict subclass checks on TRITON_CACHE_MANAGER in triton/knobs.py.
# Inherit from Triton's base classes when Triton is installed while keeping zero runtime deps.
try:
    from triton.runtime.cache import CacheManager as _TritonCacheManager  # type: ignore
except Exception:
    _TritonCacheManager = object

try:
    from triton.runtime.cache import RemoteCacheBackend as _TritonRemoteCacheBackend  # type: ignore
except Exception:
    _TritonRemoteCacheBackend = object

_WRITE_LOCKS_GUARD = threading.Lock()
_WRITE_LOCKS: Dict[str, List[Any]] = {}


def _safe_child_path(base_dir: Path, filename: str) -> Path:
    """Resolve filename safely beneath base_dir, rejecting path traversal and self-references."""
    if not filename or not filename.strip():
        raise ValueError(f"Refusing path outside cache directory: {filename!r}")
    rel_posix = filename.replace("\\", "/")
    if rel_posix.startswith("/") or (len(rel_posix) >= 2 and rel_posix[1] == ":"):
        raise ValueError(f"Refusing path outside cache directory: {filename!r}")
    raw_parts = rel_posix.split("/")
    if any(part in ("", ".", "..") for part in raw_parts):
        raise ValueError(f"Refusing path outside cache directory: {filename!r}")
    parts = PurePosixPath(rel_posix).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Refusing path outside cache directory: {filename!r}")
    base_resolved = base_dir.resolve()
    candidate = base_resolved.joinpath(*parts).resolve()
    if candidate == base_resolved or not candidate.is_relative_to(base_resolved):
        raise ValueError(f"Refusing path outside cache directory: {filename!r}")
    return candidate


@contextlib.contextmanager
def _target_write_lock(target: Path) -> Iterator[None]:
    """Serialize concurrent atomic writes targeting the same path."""
    key = os.path.normcase(os.path.abspath(os.fspath(target)))
    with _WRITE_LOCKS_GUARD:
        entry = _WRITE_LOCKS.get(key)
        if entry is None:
            entry = [threading.Lock(), 0]
            _WRITE_LOCKS[key] = entry
        entry[1] += 1
        lock = entry[0]
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
        with _WRITE_LOCKS_GUARD:
            entry[1] -= 1
            if entry[1] == 0:
                _WRITE_LOCKS.pop(key, None)


def _atomic_write(target: Path, data: Union[bytes, bytearray, str], binary: bool) -> None:
    """Atomically write bytes or text to target via a sibling temporary file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    is_bytes = binary or isinstance(data, (bytes, bytearray))
    mode = "wb" if is_bytes else "w"
    kwargs = {} if is_bytes else {"encoding": "utf-8"}

    with _target_write_lock(target):
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".tcl_tmp_{uuid.uuid4().hex[:8]}_",
            dir=str(target.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, mode, **kwargs) as handle:
                if is_bytes and isinstance(data, str):
                    handle.write(data.encode("utf-8"))
                elif not is_bytes and isinstance(data, (bytes, bytearray)):
                    handle.write(bytes(data).decode("utf-8"))
                else:
                    handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            for attempt in range(5):
                try:
                    os.replace(tmp_path, target)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.01 * (attempt + 1))
        except BaseException:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise


class ArchSyncedCacheManager(_TritonCacheManager):
    """Triton CacheManager enforcing single-shot arch-sync health checks and CacheMode policies."""

    def __init__(self, key: str, override: bool = False, dump: bool = False) -> None:
        self.key = key
        self.override = override
        self.dump = dump
        cfg = LoaderConfig.from_env()
        self.cache_dir = _safe_child_path(cfg.triton_cache_dir, key) if key else cfg.triton_cache_dir.resolve()

    def _prepare(self) -> LoaderConfig:
        """Resolve current config, update cache_dir if env changed, and run single-shot health check."""
        cfg = LoaderConfig.from_env()
        self.cache_dir = _safe_child_path(cfg.triton_cache_dir, self.key) if self.key else cfg.triton_cache_dir.resolve()
        EXECUTION_HEALTH_CHECK.check_once(cfg)
        return cfg

    def _file_path(self, filename: str) -> Path:
        return _safe_child_path(self.cache_dir, filename)

    def has_file(self, filename: str) -> bool:
        """Return True if filename exists in the arch-synced cache directory."""
        cfg = self._prepare()
        if self.override and cfg.cache_mode == CacheMode.HYBRID:
            return False
        return self._file_path(filename).is_file()

    def get_file(self, filename: str) -> Optional[str]:
        """Look up a cached artifact path, enforcing CacheMode hit/miss semantics."""
        cfg = self._prepare()
        target = self._file_path(filename)
        if not (self.override and cfg.cache_mode == CacheMode.HYBRID) and target.is_file():
            METRICS.inc("preload_hits_total")
            return str(target)

        METRICS.inc("cache_misses_total")
        if cfg.cache_mode == CacheMode.FAIL_ON_MISS:
            raise CacheMissError(
                f"Triton cache miss for key={self.key!r}, filename={filename!r} in fail_on_miss mode."
            )
        return None

    def put(self, data: Union[bytes, bytearray, str], filename: str, binary: bool = True) -> str:
        """Write an artifact into the cache directory unless blocked by CacheMode."""
        cfg = self._prepare()
        target = self._file_path(filename)

        if filename.lower().endswith(".autotune.json") and target.is_file():
            if cfg.cache_mode in (CacheMode.STRICT_PRELOAD, CacheMode.FAIL_ON_MISS):
                METRICS.inc("autotune_prevented_total")
                return str(target)

        if cfg.cache_mode == CacheMode.FAIL_ON_MISS and not target.is_file():
            METRICS.inc("cache_misses_total")
            raise CacheMissError(
                f"Blocked cache write for key={self.key!r}, filename={filename!r} in fail_on_miss mode."
            )

        _atomic_write(target, data, binary=binary)
        return str(target)

    def get_group(self, filename: str) -> Optional[Dict[str, str]]:
        """Read a Triton kernel cache group manifest and resolve member paths locally."""
        cfg = self._prepare()
        if self.override and cfg.cache_mode == CacheMode.HYBRID:
            return None

        grp_path = self._file_path(filename)
        if not grp_path.is_file() and not filename.startswith("__grp__"):
            alt_path = self._file_path(f"__grp__{filename}")
            if alt_path.is_file():
                grp_path = alt_path

        if not grp_path.is_file():
            METRICS.inc("cache_misses_total")
            if cfg.cache_mode == CacheMode.FAIL_ON_MISS:
                raise CacheMissError(
                    f"Triton group cache miss for key={self.key!r}, group={filename!r} in fail_on_miss mode."
                )
            return None

        try:
            raw_group = json.loads(grp_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            METRICS.inc("cache_misses_total")
            if cfg.cache_mode == CacheMode.FAIL_ON_MISS:
                raise CacheMissError(f"Unreadable group file {grp_path}: {exc}") from exc
            return None

        if not isinstance(raw_group, dict):
            return None

        resolved_group: Dict[str, str] = {}
        cache_dir_resolved = self.cache_dir.resolve()
        for member_name, member_path_str in raw_group.items():
            member_path = Path(str(member_path_str))
            if member_path.is_file():
                try:
                    resolved = member_path.resolve()
                    if resolved != cache_dir_resolved and resolved.is_relative_to(cache_dir_resolved):
                        resolved_group[str(member_name)] = str(resolved)
                        continue
                except OSError:
                    pass

            # Remap paths captured on another host/directory to local hydrated cache_dir.
            try:
                local_member = self._file_path(str(member_name))
                if not local_member.is_file() and member_path.name:
                    local_member = self._file_path(member_path.name)
            except ValueError:
                return None
            if not local_member.is_file():
                METRICS.inc("cache_misses_total")
                if cfg.cache_mode == CacheMode.FAIL_ON_MISS:
                    raise CacheMissError(
                        f"Missing group member {member_name!r} for key={self.key!r} in fail_on_miss mode."
                    )
                return None
            resolved_group[str(member_name)] = str(local_member)

        METRICS.inc("preload_hits_total")
        return resolved_group

    def put_group(self, filename: str, group: Dict[str, str]) -> None:
        """Persist a Triton kernel cache group manifest atomically."""
        self.put(json.dumps(group, indent=2, sort_keys=True), filename, binary=False)


class ArchArtifactRemoteBackend(_TritonRemoteCacheBackend):
    """Triton RemoteCacheBackend backed by TRITON_CACHE_DIR and LocalBundleStore."""

    def __init__(self, key: str) -> None:
        self.key = key

    def get(self, filenames: List[str]) -> Dict[str, bytes]:
        """Fetch available artifact bytes for key from hydrated cache or local bundle store."""
        cfg = LoaderConfig.from_env()
        EXECUTION_HEALTH_CHECK.check_once(cfg)

        results: Dict[str, bytes] = {}
        cache_key_dir = _safe_child_path(cfg.triton_cache_dir, self.key) if self.key else cfg.triton_cache_dir.resolve()

        bundle_artifacts_dir: Optional[Path] = None
        store = LocalBundleStore(cfg.store_dir)
        topology = probe_system(target_arch_override=cfg.target_arch_override)
        arch_id = topology.active_fingerprint.arch_id
        if store.has_bundle(arch_id):
            candidate = store.bundle_dir(arch_id) / "artifacts"
            if candidate.is_dir():
                bundle_artifacts_dir = candidate

        for fn in filenames:
            local_file = _safe_child_path(cache_key_dir, fn)
            if local_file.is_file():
                results[fn] = local_file.read_bytes()
                METRICS.inc("preload_hits_total")
                continue

            if bundle_artifacts_dir is not None:
                for base in (
                    _safe_child_path(bundle_artifacts_dir, self.key) if self.key else bundle_artifacts_dir,
                    bundle_artifacts_dir,
                ):
                    bundle_file = _safe_child_path(base, fn)
                    if bundle_file.is_file():
                        results[fn] = bundle_file.read_bytes()
                        METRICS.inc("preload_hits_total")
                        break

        return results

    def put(self, filename: str, data: bytes) -> None:
        """Store artifact bytes into the local arch-synced cache directory."""
        cfg = LoaderConfig.from_env()
        EXECUTION_HEALTH_CHECK.check_once(cfg)
        cache_key_dir = _safe_child_path(cfg.triton_cache_dir, self.key) if self.key else cfg.triton_cache_dir.resolve()
        target = _safe_child_path(cache_key_dir, filename)

        if filename.lower().endswith(".autotune.json") and target.is_file():
            if cfg.cache_mode in (CacheMode.STRICT_PRELOAD, CacheMode.FAIL_ON_MISS):
                METRICS.inc("autotune_prevented_total")
                return

        if cfg.cache_mode == CacheMode.FAIL_ON_MISS and not target.is_file():
            METRICS.inc("cache_misses_total")
            raise CacheMissError(
                f"Blocked remote backend write for key={self.key!r}, filename={filename!r} in fail_on_miss mode."
            )

        _atomic_write(target, data, binary=True)
