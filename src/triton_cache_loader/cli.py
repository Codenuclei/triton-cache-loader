"""Command-line interface for triton-cache-loader."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from triton_cache_loader import (
    LoaderConfig,
    SyncPolicy,
    health_check,
    metrics_text,
    pack,
    preload,
    status,
)
from triton_cache_loader.engine.exceptions import TritonCacheLoaderError
from triton_cache_loader.hooks.autotuner_guard import is_autotuner_guard_installed
from triton_cache_loader.hooks.import_hook import is_lazy_hook_installed
from triton_cache_loader.probe import evaluate_arch_sync, probe_system
from triton_cache_loader.store import BundleManifest, LocalBundleStore


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, default=str))


def _cmd_probe(args: argparse.Namespace) -> int:
    cfg = LoaderConfig.from_env()
    topology = probe_system(target_arch_override=cfg.target_arch_override)
    data = topology.to_dict()
    if args.json:
        _print_json(data)
        return 0

    fp = topology.active_fingerprint
    print(f"Active Arch ID : {fp.arch_id}")
    print(f"Active Arch Tag: {fp.arch_tag}")
    print(f"Backend        : {fp.backend} ({fp.arch})")
    print(f"Device         : {fp.device_name} (SM/Cores: {fp.sm_count})")
    print(f"Driver         : {fp.driver_version} (CUDA API: {fp.cuda_driver_version})")
    print(f"Triton Version : {topology.triton_version}")
    print(f"GPUs Visible   : {len(topology.gpus)}")
    if topology.is_heterogeneous:
        print(f"Heterogeneous  : YES ({topology.heterogeneity_reason})")
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    source_dir = Path(args.cache_dir).expanduser()
    if not source_dir.is_dir():
        msg = f"Source Triton cache directory does not exist: {source_dir}"
        if args.json:
            _print_json({"error": msg})
        else:
            print(f"Error: {msg}", file=sys.stderr)
        return 1

    manifest = pack(
        source_cache_dir=source_dir,
        store_dir=args.store,
        overwrite=not args.no_overwrite,
    )
    payload = {
        "schema_version": manifest.schema_version,
        "created_at": manifest.created_at,
        "arch_id": manifest.arch.arch_id,
        "arch_tag": manifest.arch.arch_tag,
        "artifact_count": len(manifest.artifacts),
        "autotune_keys": manifest.autotune_keys,
        "store_dir": str(LoaderConfig.from_env(store_dir=args.store).store_dir),
    }
    if args.json:
        _print_json(payload)
        return 0

    print(f"Packed bundle  : {payload['arch_id']} ({payload['arch_tag']})")
    print(f"Artifacts      : {payload['artifact_count']} (autotune keys: {payload['autotune_keys']})")
    print(f"Store Dir      : {payload['store_dir']}")
    return 0


def _cmd_preload(args: argparse.Namespace) -> int:
    cfg = LoaderConfig.from_env(
        store_dir=args.store,
        triton_cache_dir=args.cache_dir,
        remote_url=args.remote,
    )
    report = preload(cfg, force=args.force)
    payload = {
        "arch_id": report.arch_id,
        "arch_tag": report.arch_tag,
        "source": report.source,
        "hydrated_files": report.hydrated_files,
        "autotune_files": report.autotune_files,
        "bytes_copied": report.bytes_copied,
        "verified_sha256": report.verified_sha256,
        "duration_ms": round(report.duration_ms, 3),
    }
    if args.json:
        _print_json(payload)
        return 0

    print(f"Preload Source : {report.source}")
    print(f"Arch           : {report.arch_id} ({report.arch_tag})")
    print(f"Hydrated Files : {report.hydrated_files} (autotune: {report.autotune_files}, bytes: {report.bytes_copied})")
    print(f"SHA-256 Check  : {'verified' if report.verified_sha256 else 'skipped'}")
    print(f"Duration       : {payload['duration_ms']} ms")
    return 0


def _cmd_health(args: argparse.Namespace) -> int:
    policy = SyncPolicy(args.policy.lower()) if args.policy else None
    cfg = LoaderConfig.from_env(
        store_dir=args.store,
        triton_cache_dir=args.cache_dir,
        remote_url=args.remote,
        sync_policy=policy,
    )
    report = health_check(cfg, force=args.force)
    sr = report.sync_result
    payload = {
        "synchronized": sr.synchronized,
        "state": sr.state.value,
        "reasons": list(sr.reasons),
        "live_arch_id": sr.live_arch_id,
        "bundle_arch_id": sr.bundle_arch_id,
        "live_arch_tag": sr.live_arch_tag,
        "bundle_arch_tag": sr.bundle_arch_tag,
        "policy_applied": report.policy_applied,
        "rehydrated": report.rehydrated,
        "from_fast_path": report.from_fast_path,
        "duration_us": round(report.duration_us, 2),
        "bundle_marker_path": report.bundle_marker_path,
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"Sync State     : {sr.state.value} (synchronized={sr.synchronized})")
        print(f"Policy Applied : {report.policy_applied} (rehydrated={report.rehydrated})")
        print(f"Live Arch      : {sr.live_arch_id} ({sr.live_arch_tag})")
        print(f"Bundle Arch    : {sr.bundle_arch_id or 'none'}")
        for reason in sr.reasons:
            print(f"Reason         : {reason}")
    return 0 if sr.synchronized else 1


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = LoaderConfig.from_env(store_dir=args.store, triton_cache_dir=args.cache_dir)
    info = status(cfg)
    if args.json:
        _print_json(info)
        return 0

    print(f"Active Arch    : {info['active_arch_id']} ({info['active_arch_tag']})")
    print(f"Cache Mode     : {info['config']['cache_mode']}")
    print(f"Sync Policy    : {info['config']['sync_policy']}")
    print(f"Store Dir      : {info['config']['store_dir']} (matching bundle: {info['has_matching_bundle']})")
    print(f"Cache Dir      : {info['config']['triton_cache_dir']}")
    print(f"Local Bundles  : {len(info['local_bundles'])}")
    print(
        f"Hooks          : lazy_hook={info['hooks']['lazy_hook_installed']}, "
        f"autotuner_guard={info['hooks']['autotuner_guard_installed']}"
    )
    return 0


def _check_dir_writable(path: Path) -> bool:
    target = path
    while not target.exists() and target.parent != target:
        target = target.parent
    return os.access(target, os.W_OK)


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = LoaderConfig.from_env(store_dir=args.store, triton_cache_dir=args.cache_dir)
    checks: List[Dict[str, str]] = []

    topology = probe_system(target_arch_override=cfg.target_arch_override)
    fp = topology.active_fingerprint
    if topology.is_heterogeneous:
        checks.append({
            "name": "hardware_topology",
            "status": "fail",
            "detail": topology.heterogeneity_reason or "Heterogeneous visible GPUs detected.",
        })
    elif topology.gpus:
        checks.append({
            "name": "hardware_topology",
            "status": "ok",
            "detail": f"{len(topology.gpus)}x GPU {fp.arch} (SM={fp.sm_count}), arch_id={fp.arch_id}",
        })
    else:
        checks.append({
            "name": "hardware_topology",
            "status": "warn",
            "detail": f"No GPU detected; CPU fallback active ({fp.arch}, arch_id={fp.arch_id})",
        })

    if topology.triton_version == "none":
        checks.append({
            "name": "triton_package",
            "status": "warn",
            "detail": "OpenAI Triton is not installed in the active Python environment.",
        })
    else:
        checks.append({
            "name": "triton_package",
            "status": "ok",
            "detail": f"Triton {topology.triton_version} detected.",
        })

    disabled = os.environ.get("TRITON_CACHE_LOADER_DISABLE") == "1"
    checks.append({
        "name": "runtime_hooks",
        "status": "warn" if disabled else "ok",
        "detail": (
            "TRITON_CACHE_LOADER_DISABLE=1 is set."
            if disabled
            else f"lazy_hook={is_lazy_hook_installed()}, autotuner_guard={is_autotuner_guard_installed()}"
        ),
    })

    checks.append({
        "name": "cache_dir_permissions",
        "status": "ok" if _check_dir_writable(cfg.triton_cache_dir) else "fail",
        "detail": f"triton_cache_dir={cfg.triton_cache_dir}",
    })

    store = LocalBundleStore(cfg.store_dir)
    if store.has_bundle(fp.arch_id):
        try:
            manifest = store.verify_bundle(fp.arch_id)
            checks.append({
                "name": "local_bundle",
                "status": "ok",
                "detail": f"Verified bundle {fp.arch_id} ({len(manifest.artifacts)} artifacts).",
            })
        except TritonCacheLoaderError as exc:
            checks.append({
                "name": "local_bundle",
                "status": "fail",
                "detail": f"Bundle verification failed for {fp.arch_id}: {exc}",
            })
    else:
        checks.append({
            "name": "local_bundle",
            "status": "warn",
            "detail": f"No local bundle found for {fp.arch_id} in {cfg.store_dir}.",
        })

    marker = cfg.triton_cache_dir / ".loader_manifest.json"
    if marker.is_file():
        try:
            loaded_manifest = BundleManifest.load(marker)
            sync_res = evaluate_arch_sync(
                topology,
                loaded_manifest.arch,
                require_exact_driver=cfg.require_exact_driver,
                require_exact_triton=cfg.require_exact_triton_version,
            )
            checks.append({
                "name": "hydrated_cache_sync",
                "status": "ok" if sync_res.synchronized else "fail",
                "detail": f"state={sync_res.state.value}: {'; '.join(sync_res.reasons)}",
            })
        except Exception as exc:
            checks.append({
                "name": "hydrated_cache_sync",
                "status": "fail",
                "detail": f"Invalid hydrated manifest {marker}: {exc}",
            })
    else:
        checks.append({
            "name": "hydrated_cache_sync",
            "status": "warn",
            "detail": f"No hydrated .loader_manifest.json in {cfg.triton_cache_dir}.",
        })

    has_failures = any(c["status"] == "fail" for c in checks)
    payload = {
        "healthy": not has_failures,
        "arch_id": fp.arch_id,
        "arch_tag": fp.arch_tag,
        "checks": checks,
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"Doctor Summary : {'HEALTHY' if not has_failures else 'UNHEALTHY'} ({fp.arch_id})")
        for chk in checks:
            print(f"  [{chk['status'].upper():4s}] {chk['name']}: {chk['detail']}")
    return 1 if has_failures else 0


def _cmd_metrics(args: argparse.Namespace) -> int:
    print(metrics_text(), end="")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="triton-cache-loader",
        description="Architecture-synchronized Triton autotune & kernel cache loader.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Probe local GPU/CPU topology and architecture fingerprint.")
    p_probe.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_probe.set_defaults(func=_cmd_probe)

    p_pack = sub.add_parser("pack", help="Pack a Triton cache directory into an arch-indexed bundle.")
    p_pack.add_argument("cache_dir", help="Path to existing TRITON_CACHE_DIR to package.")
    p_pack.add_argument("--store", default=None, help="Target bundle store directory.")
    p_pack.add_argument("--no-overwrite", action="store_true", help="Fail if bundle already exists.")
    p_pack.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_pack.set_defaults(func=_cmd_pack)

    p_preload = sub.add_parser("preload", help="Hydrate TRITON_CACHE_DIR from local or remote bundle store.")
    p_preload.add_argument("--store", default=None, help="Local bundle store directory.")
    p_preload.add_argument("--cache-dir", default=None, help="Target TRITON_CACHE_DIR to hydrate.")
    p_preload.add_argument("--remote", default=None, help="Remote bundle store URL or file:// mirror.")
    p_preload.add_argument("--force", action="store_true", help="Force re-hydration even if already synced.")
    p_preload.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_preload.set_defaults(func=_cmd_preload)

    p_health = sub.add_parser("health", help="Run execution-sync health check against hydrated cache.")
    p_health.add_argument(
        "--policy",
        choices=[p.value for p in SyncPolicy],
        default=None,
        help="SyncPolicy override (strict, rehydrate, warn).",
    )
    p_health.add_argument("--store", default=None, help="Local bundle store directory.")
    p_health.add_argument("--cache-dir", default=None, help="Target TRITON_CACHE_DIR.")
    p_health.add_argument("--remote", default=None, help="Remote bundle store URL.")
    p_health.add_argument("--force", action="store_true", help="Bypass single-shot fast path.")
    p_health.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_health.set_defaults(func=_cmd_health)

    p_status = sub.add_parser("status", help="Show active architecture, store bundles, hooks, and metrics.")
    p_status.add_argument("--store", default=None, help="Local bundle store directory.")
    p_status.add_argument("--cache-dir", default=None, help="Target TRITON_CACHE_DIR.")
    p_status.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_status.set_defaults(func=_cmd_status)

    p_doctor = sub.add_parser("doctor", help="Diagnose environment, permissions, bundles, and sync state.")
    p_doctor.add_argument("--store", default=None, help="Local bundle store directory.")
    p_doctor.add_argument("--cache-dir", default=None, help="Target TRITON_CACHE_DIR.")
    p_doctor.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_metrics = sub.add_parser("metrics", help="Print Prometheus-formatted runtime metrics.")
    p_metrics.set_defaults(func=_cmd_metrics)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for triton-cache-loader."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except TritonCacheLoaderError as exc:
        if getattr(args, "json", False):
            _print_json({"error": str(exc), "error_type": type(exc).__name__})
        else:
            print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
