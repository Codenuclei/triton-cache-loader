"""Autotuner guard that enforces arch-sync health checks and prevents redundant autotuning."""

from __future__ import annotations

import json
import math
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from triton_cache_loader.config import CacheMode, LoaderConfig
from triton_cache_loader.engine import EXECUTION_HEALTH_CHECK, METRICS
from triton_cache_loader.engine.exceptions import CacheMissError, CorruptBundleError

_GUARD_LOCK = threading.Lock()
_INDEX_LOCK = threading.RLock()
_SENTINEL_ATTR = "_tcl_autotuner_guard_installed"
_ORIG_RUN_ATTR = "_tcl_orig_run"
_ORIG_CHECK_DISK_CACHE_ATTR = "_tcl_orig_check_disk_cache"
_HAS_ORIG_CHECK_DISK_CACHE_ATTR = "_tcl_has_orig_check_disk_cache"
_CONFIG_ATTR = "_tcl_guard_config"

_ALLOWED_CONFIG_KEYS = frozenset(
    {
        "kwargs",
        "num_warps",
        "num_stages",
        "num_ctas",
        "maxnreg",
        "pre_hook",
        "enable_warp_specialization",
    }
)
_ENTRY_WRAPPER_KEYS = frozenset({"timings", "configs_timings", "tuning_key", "config_index"})
_INT_META_KEYS = ("num_warps", "num_stages", "num_ctas", "maxnreg")
_LOADER_MANIFEST_FILENAME = ".loader_manifest.json"


def _reject_non_finite(constant: str) -> Any:
    raise CorruptBundleError(f"Non-finite JSON constant in autotune file: {constant!r}")


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_timings(timings: Any) -> Any:
    if isinstance(timings, list):
        if not all(_is_finite_number(v) for v in timings):
            raise CorruptBundleError("Non-finite or invalid timing value in autotune entry")
        return timings
    if isinstance(timings, dict):
        for v in timings.values():
            if isinstance(v, list):
                if not all(_is_finite_number(x) for x in v):
                    raise CorruptBundleError("Non-finite or invalid timing value in autotune entry")
            elif not _is_finite_number(v):
                raise CorruptBundleError("Non-finite or invalid timing value in autotune entry")
        return timings
    if _is_finite_number(timings):
        return timings
    raise CorruptBundleError("Invalid timings type in autotune entry")


@dataclass
class _StemBucket:
    keyed: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    flat: Optional[Dict[str, Any]] = None


@dataclass
class _CacheAutotuneIndex:
    marker_sig: Optional[Tuple[int, int]]
    by_stem: Dict[str, _StemBucket] = field(default_factory=dict)
    all_buckets: List[_StemBucket] = field(default_factory=list)


_AUTOTUNE_INDEX_CACHE: Dict[str, _CacheAutotuneIndex] = {}


def _cache_dir_key(cache_dir: Path) -> str:
    return str(cache_dir)


def _read_marker_sig(cache_dir: Path) -> Optional[Tuple[int, int]]:
    marker = cache_dir / _LOADER_MANIFEST_FILENAME
    try:
        st = marker.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def invalidate_autotune_index(cache_dir: Optional[Path] = None) -> None:
    """Clear cached in-memory autotune index for cache_dir or all cache dirs."""
    with _INDEX_LOCK:
        if cache_dir is None:
            _AUTOTUNE_INDEX_CACHE.clear()
        else:
            _AUTOTUNE_INDEX_CACHE.pop(_cache_dir_key(cache_dir), None)


def _resolve_autotuner_class(autotuner_cls: Optional[type]) -> Optional[type]:
    if autotuner_cls is not None:
        return autotuner_cls
    mod = sys.modules.get("triton.runtime.autotuner")
    if mod is None:
        try:
            import triton.runtime.autotuner as mod  # type: ignore[import-not-found]
        except Exception:
            return None
    return getattr(mod, "Autotuner", None)


def _key_candidates(tuning_key: Any) -> List[str]:
    candidates: List[str] = [str(tuning_key), repr(tuning_key)]
    if isinstance(tuning_key, (tuple, list)):
        candidates.append("_".join(str(x) for x in tuning_key))
    try:
        candidates.append(json.dumps(tuning_key))
    except (TypeError, ValueError):
        pass
    seen: Set[str] = set()
    unique: List[str] = []
    for item in candidates:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _kernel_matches_file(kernel_name: Optional[str], file_name: str) -> bool:
    if kernel_name is None:
        return True
    file_stem = file_name[:-5] if file_name.lower().endswith(".json") else file_name
    return file_stem == kernel_name or file_stem == f"{kernel_name[:150]}.autotune"


def _extract_entry_for_key(payload: Any, tuning_key: Any, kernel_name: Optional[str], file_stem: str) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return None

    key_strs = _key_candidates(tuning_key)

    for ks in key_strs:
        val = payload.get(ks)
        if isinstance(val, dict):
            return val

    for container_key in ("configs", "entries", "cache"):
        nested = payload.get(container_key)
        if isinstance(nested, dict):
            for ks in key_strs:
                val = nested.get(ks)
                if isinstance(val, dict):
                    return val

    if "tuning_key" in payload:
        if payload["tuning_key"] == tuning_key or str(payload["tuning_key"]) in key_strs:
            return payload
        return None

    if any(k in payload for k in ("kwargs", "best_config", "config", "num_warps")):
        if _kernel_matches_file(kernel_name, file_stem):
            return payload

    return None


def _config_fields(cfg_obj: Any) -> Optional[Dict[str, Any]]:
    if isinstance(cfg_obj, dict):
        return cfg_obj
    kwargs = getattr(cfg_obj, "kwargs", None)
    if kwargs is None:
        return None
    fields: Dict[str, Any] = {"kwargs": dict(kwargs)}
    for attr in ("num_warps", "num_stages", "num_ctas", "maxnreg", "enable_warp_specialization"):
        if hasattr(cfg_obj, attr):
            fields[attr] = getattr(cfg_obj, attr)
    return fields


def _configs_match(candidate: Any, target_dict: Dict[str, Any]) -> bool:
    if candidate == target_dict:
        return True
    cand_fields = _config_fields(candidate)
    if cand_fields is None:
        return str(candidate) == str(target_dict)

    target_kwargs = target_dict.get("kwargs")
    if target_kwargs is not None and cand_fields.get("kwargs") != target_kwargs:
        return False

    for attr in _INT_META_KEYS:
        if attr in target_dict and attr in cand_fields and cand_fields[attr] != target_dict[attr]:
            return False
    return target_kwargs is not None or bool(target_dict)


def _build_or_match_config(entry: Dict[str, Any], configs: Iterable[Any]) -> Any:
    if not isinstance(entry, dict):
        raise CorruptBundleError("Autotune entry must be a dict")

    if configs is None:
        config_list: Any = ()
    elif isinstance(configs, (list, tuple)):
        config_list = configs
    else:
        config_list = list(configs)
    from_entry_root = False

    if "best_config" in entry and entry["best_config"] is not None:
        raw_cfg = entry["best_config"]
    elif "config" in entry and entry["config"] is not None:
        raw_cfg = entry["config"]
    elif "config_index" in entry:
        idx = entry["config_index"]
        if isinstance(idx, bool) or not isinstance(idx, int):
            return None
        if 0 <= idx < len(config_list):
            return config_list[idx]
        return None
    elif "best_config" in entry or "config" in entry:
        return None
    else:
        raw_cfg = entry
        from_entry_root = True

    if isinstance(raw_cfg, bool):
        return None

    if isinstance(raw_cfg, int):
        if 0 <= raw_cfg < len(config_list):
            return config_list[raw_cfg]
        return None

    if not isinstance(raw_cfg, dict):
        return None

    cfg_dict = (
        {k: v for k, v in raw_cfg.items() if k not in _ENTRY_WRAPPER_KEYS}
        if from_entry_root
        else raw_cfg
    )
    if not cfg_dict:
        return None

    unexpected = set(cfg_dict.keys()) - _ALLOWED_CONFIG_KEYS
    if unexpected:
        raise CorruptBundleError(f"Unexpected keys in autotune config: {sorted(unexpected)}")

    if "kwargs" in cfg_dict and not isinstance(cfg_dict["kwargs"], dict):
        raise CorruptBundleError("Autotune config 'kwargs' must be a dict")

    for meta_key in _INT_META_KEYS:
        if meta_key in cfg_dict and cfg_dict[meta_key] is not None:
            val = cfg_dict[meta_key]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise CorruptBundleError(f"Invalid {meta_key} in autotune config: {val!r}")

    if "pre_hook" in cfg_dict and cfg_dict["pre_hook"] is not None:
        raise CorruptBundleError("Autotune config 'pre_hook' must be None if present")

    if "enable_warp_specialization" in cfg_dict and not isinstance(
        cfg_dict["enable_warp_specialization"], bool
    ):
        raise CorruptBundleError("Autotune config 'enable_warp_specialization' must be a bool")

    for cand in config_list:
        if _configs_match(cand, cfg_dict):
            return cand

    kwargs = dict(cfg_dict.get("kwargs", {}))
    meta = {
        k: cfg_dict[k]
        for k in ("num_warps", "num_stages", "num_ctas", "maxnreg", "enable_warp_specialization")
        if k in cfg_dict and cfg_dict[k] is not None
    }
    if "pre_hook" in cfg_dict:
        meta["pre_hook"] = None

    triton_mod = sys.modules.get("triton")
    triton_config_cls = getattr(triton_mod, "Config", None) if triton_mod is not None else None
    if triton_config_cls is not None:
        try:
            return triton_config_cls(kwargs, **meta)
        except Exception:
            meta_no_hook = {k: v for k, v in meta.items() if k != "pre_hook"}
            try:
                return triton_config_cls(kwargs, **meta_no_hook)
            except Exception:
                pass

    return SimpleNamespace(kwargs=kwargs, **meta)


def _index_payload(bucket: _StemBucket, payload: Dict[str, Any]) -> None:
    for k, v in payload.items():
        if k not in ("configs", "entries", "cache") and isinstance(v, dict):
            bucket.keyed.setdefault(str(k), v)

    for container_key in ("configs", "entries", "cache"):
        nested = payload.get(container_key)
        if isinstance(nested, dict):
            for k, v in nested.items():
                if isinstance(v, dict):
                    bucket.keyed.setdefault(str(k), v)

    if "tuning_key" in payload:
        for ks in _key_candidates(payload["tuning_key"]):
            bucket.keyed.setdefault(ks, payload)
    elif any(k in payload for k in ("kwargs", "best_config", "config", "num_warps")):
        if bucket.flat is None:
            bucket.flat = payload


def _build_cache_autotune_index(cache_dir: Path) -> _CacheAutotuneIndex:
    marker_sig = _read_marker_sig(cache_dir)
    if not cache_dir.is_dir():
        return _CacheAutotuneIndex(marker_sig=marker_sig)

    try:
        cache_root = cache_dir.resolve()
    except OSError:
        return _CacheAutotuneIndex(marker_sig=marker_sig)

    by_stem: Dict[str, _StemBucket] = {}
    all_buckets: List[_StemBucket] = []
    visited_dirs: Set[Path] = {cache_root}
    stack: List[Path] = [cache_root]

    while stack:
        current_dir = stack.pop()
        try:
            with os.scandir(current_dir) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            continue

        for dir_entry in entries:
            name = dir_entry.name
            if name.startswith(".staging-"):
                continue

            try:
                is_dir = dir_entry.is_dir(follow_symlinks=True)
            except OSError:
                continue

            if is_dir:
                try:
                    resolved = Path(dir_entry.path).resolve()
                except OSError:
                    continue
                if not resolved.is_relative_to(cache_root):
                    continue
                if resolved not in visited_dirs:
                    visited_dirs.add(resolved)
                    stack.append(resolved)
                continue

            if not name.lower().endswith(".autotune.json"):
                continue

            entry_path = Path(dir_entry.path)
            try:
                lstat = dir_entry.stat(follow_symlinks=False)
                is_reparse = bool(getattr(lstat, "st_file_attributes", 0) & 0x400)
                if dir_entry.is_symlink() or is_reparse:
                    target_path = entry_path.resolve()
                    if not target_path.is_relative_to(cache_root):
                        continue
                else:
                    target_path = entry_path
                if not dir_entry.is_file(follow_symlinks=True):
                    continue
                raw_text = target_path.read_text(encoding="utf-8")
                payload = json.loads(raw_text, parse_constant=_reject_non_finite)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, CorruptBundleError, ValueError):
                continue

            if not isinstance(payload, dict):
                continue

            stem = name[:-5]  # strips ".json" -> "<kernel>.autotune"
            bucket = by_stem.get(stem)
            if bucket is None:
                bucket = _StemBucket()
                by_stem[stem] = bucket
                all_buckets.append(bucket)
            _index_payload(bucket, payload)

    return _CacheAutotuneIndex(
        marker_sig=marker_sig,
        by_stem=by_stem,
        all_buckets=all_buckets,
    )


def _get_cache_index(cache_dir: Path, *, force_refresh: bool = False) -> _CacheAutotuneIndex:
    key = _cache_dir_key(cache_dir)
    if not force_refresh:
        cached = _AUTOTUNE_INDEX_CACHE.get(key)
        if cached is not None:
            return cached

    with _INDEX_LOCK:
        cached = _AUTOTUNE_INDEX_CACHE.get(key)
        if cached is not None:
            if not force_refresh:
                return cached
            current_sig = _read_marker_sig(cache_dir)
            if current_sig is not None and cached.marker_sig == current_sig:
                return cached
        built = _build_cache_autotune_index(cache_dir)
        _AUTOTUNE_INDEX_CACHE[key] = built
        return built


def _find_preloaded_autotune(
    cache_dir: Path,
    tuning_key: Any,
    configs: Iterable[Any],
    kernel_name: Optional[str],
    *,
    force_refresh: bool = False,
) -> Optional[Tuple[Any, Any]]:
    index = _get_cache_index(cache_dir, force_refresh=force_refresh)
    if not index.all_buckets:
        return None

    if kernel_name is not None:
        buckets: List[_StemBucket] = []
        primary = index.by_stem.get(f"{kernel_name[:150]}.autotune")
        if primary is not None:
            buckets.append(primary)
        exact = index.by_stem.get(kernel_name)
        if exact is not None and exact is not primary:
            buckets.append(exact)
    else:
        buckets = index.all_buckets

    if not buckets:
        return None

    direct_key = str(tuning_key)
    lazy_candidates: Optional[List[str]] = None

    for bucket in buckets:
        entry = bucket.keyed.get(direct_key)
        if entry is None and bucket.keyed:
            if lazy_candidates is None:
                lazy_candidates = _key_candidates(tuning_key)
            for ks in lazy_candidates[1:]:
                entry = bucket.keyed.get(ks)
                if entry is not None:
                    break
        if entry is None:
            entry = bucket.flat
        if entry is None:
            continue

        try:
            matched_cfg = _build_or_match_config(entry, configs)
            if matched_cfg is None:
                continue
            timings = entry.get("timings", entry.get("configs_timings", [0.0]))
            _validate_timings(timings)
            return matched_cfg, timings
        except (CorruptBundleError, ValueError, TypeError):
            continue

    return None


def _resolve_kernel_name(autotuner_self: Any) -> Optional[str]:
    for attr in ("base_fn", "fn"):
        fn_obj = getattr(autotuner_self, attr, None)
        if fn_obj is not None:
            name = getattr(fn_obj, "__name__", None)
            if name:
                return str(name)
    return None


def install_autotuner_guard(
    config: Optional[LoaderConfig] = None,
    autotuner_cls: Optional[type] = None,
) -> bool:
    """Idempotently patch Triton Autotuner (or injected class) to enforce arch-sync & preload hits."""
    target_cls = _resolve_autotuner_class(autotuner_cls)
    if target_cls is None:
        return False

    with _GUARD_LOCK:
        invalidate_autotune_index(config.triton_cache_dir if config is not None else None)
        setattr(target_cls, _CONFIG_ATTR, config)
        if getattr(target_cls, _SENTINEL_ATTR, False):
            return True

        orig_run = getattr(target_cls, "run", None)
        has_orig_cdc = hasattr(target_cls, "check_disk_cache")
        orig_cdc = getattr(target_cls, "check_disk_cache", None)

        setattr(target_cls, _ORIG_RUN_ATTR, orig_run)
        setattr(target_cls, _HAS_ORIG_CHECK_DISK_CACHE_ATTR, has_orig_cdc)
        setattr(target_cls, _ORIG_CHECK_DISK_CACHE_ATTR, orig_cdc)

        def _get_cfg() -> LoaderConfig:
            bound = getattr(target_cls, _CONFIG_ATTR, None)
            return bound if bound is not None else LoaderConfig.from_env()

        if orig_run is not None:
            def guarded_run(self: Any, *args: Any, **kwargs: Any) -> Any:
                EXECUTION_HEALTH_CHECK.check_once(_get_cfg())
                return orig_run(self, *args, **kwargs)

            guarded_run.__name__ = getattr(orig_run, "__name__", "run")
            guarded_run.__doc__ = getattr(orig_run, "__doc__", None)
            setattr(target_cls, "run", guarded_run)

        def guarded_check_disk_cache(
            self: Any,
            tuning_key: Any,
            configs: Any,
            bench_fn: Callable[[], Any],
        ) -> bool:
            cfg = _get_cfg()
            hc_report = EXECUTION_HEALTH_CHECK.check_once(cfg)

            kernel_name = _resolve_kernel_name(self)
            hit = _find_preloaded_autotune(
                cfg.triton_cache_dir,
                tuning_key,
                configs,
                kernel_name,
                force_refresh=hc_report.executed,
            )
            if hit is not None:
                best_cfg, timings = hit
                cache_dict = getattr(self, "cache", None)
                if not isinstance(cache_dict, dict):
                    cache_dict = {}
                    setattr(self, "cache", cache_dict)
                cache_dict[tuning_key] = best_cfg

                timings_dict = getattr(self, "configs_timings", None)
                if not isinstance(timings_dict, dict):
                    timings_dict = {}
                    setattr(self, "configs_timings", timings_dict)
                try:
                    timings_dict[best_cfg] = timings
                except TypeError:
                    timings_dict[str(tuning_key)] = timings

                METRICS.inc("autotune_prevented_total")
                return True

            if cfg.cache_mode == CacheMode.FAIL_ON_MISS:
                METRICS.inc("cache_misses_total")
                raise CacheMissError(
                    f"No preloaded autotune entry for tuning_key={tuning_key!r} in fail_on_miss mode."
                )

            if orig_cdc is not None:
                return bool(orig_cdc(self, tuning_key, configs, bench_fn))
            return False

        setattr(target_cls, "check_disk_cache", guarded_check_disk_cache)
        setattr(target_cls, _SENTINEL_ATTR, True)
        return True


def uninstall_autotuner_guard(autotuner_cls: Optional[type] = None) -> bool:
    """Remove the autotuner guard patch and restore original methods for clean teardown."""
    target_cls = _resolve_autotuner_class(autotuner_cls)
    if target_cls is None or not getattr(target_cls, _SENTINEL_ATTR, False):
        return False

    with _GUARD_LOCK:
        if not getattr(target_cls, _SENTINEL_ATTR, False):
            return False

        invalidate_autotune_index()
        orig_run = getattr(target_cls, _ORIG_RUN_ATTR, None)
        if orig_run is not None:
            setattr(target_cls, "run", orig_run)

        has_orig_cdc = getattr(target_cls, _HAS_ORIG_CHECK_DISK_CACHE_ATTR, False)
        orig_cdc = getattr(target_cls, _ORIG_CHECK_DISK_CACHE_ATTR, None)
        if has_orig_cdc and orig_cdc is not None:
            setattr(target_cls, "check_disk_cache", orig_cdc)
        elif hasattr(target_cls, "check_disk_cache"):
            delattr(target_cls, "check_disk_cache")

        for attr in (
            _SENTINEL_ATTR,
            _ORIG_RUN_ATTR,
            _ORIG_CHECK_DISK_CACHE_ATTR,
            _HAS_ORIG_CHECK_DISK_CACHE_ATTR,
            _CONFIG_ATTR,
        ):
            if hasattr(target_cls, attr):
                delattr(target_cls, attr)
        return True


def is_autotuner_guard_installed(autotuner_cls: Optional[type] = None) -> bool:
    """Return True if the guard is currently installed on target Autotuner class."""
    target_cls = _resolve_autotuner_class(autotuner_cls)
    return bool(target_cls is not None and getattr(target_cls, _SENTINEL_ATTR, False))
