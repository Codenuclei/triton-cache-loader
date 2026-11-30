"""Tests for single-shot ExecutionSyncHealthCheck and SyncPolicy enforcement."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import pytest

from triton_cache_loader.config import CacheMode, LoaderConfig, SyncPolicy
from triton_cache_loader.engine import (
    ArchSyncError,
    ExecutionSyncHealthCheck,
    HeterogeneousDeviceError,
    METRICS,
    PreloadEngine,
)
from triton_cache_loader.engine.preloader import LOADER_MANIFEST_FILENAME
from triton_cache_loader.probe import (
    CPUDeviceInfo,
    GPUDeviceInfo,
    SyncState,
    probe_system,
)
from triton_cache_loader.store import LocalBundleStore


def _make_sample_cache(cache_dir: Path) -> None:
    kdir = cache_dir / "kernel_a"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "kernel_a.cubin").write_bytes(b"cubin-bytes")
    (kdir / "kernel_a.autotune.json").write_text(
        '{"k1": {"best_config": {"kwargs": {"BLOCK": 32}}}}',
        encoding="utf-8",
    )


def test_healthcheck_single_shot_across_50_calls(tmp_path: Path) -> None:
    src_cache = tmp_path / "src"
    _make_sample_cache(src_cache)
    topology = probe_system()

    store_dir = tmp_path / "store"
    LocalBundleStore(store_dir).pack_from_cache_dir(src_cache, topology.active_fingerprint)

    triton_cache = tmp_path / "cache"
    cfg = LoaderConfig(
        store_dir=store_dir,
        triton_cache_dir=triton_cache,
        sync_policy=SyncPolicy.STRICT,
    )
    PreloadEngine(cfg).preload(topology=topology)

    hc = ExecutionSyncHealthCheck()
    before_runs = METRICS.snapshot()["healthcheck_runs_total"]

    first = hc.check_once(cfg, topology=topology)
    assert first.executed is True
    assert first.from_fast_path is False
    assert first.sync_result.synchronized is True
    assert first.sync_result.state == SyncState.SYNCED

    for _ in range(49):
        subsequent = hc.check_once(cfg, topology=topology)
        assert subsequent.executed is False
        assert subsequent.from_fast_path is True
        assert subsequent.sync_result.synchronized is True
        assert subsequent.sync_result.state == SyncState.SYNCED

    after_runs = METRICS.snapshot()["healthcheck_runs_total"]
    assert after_runs - before_runs == 1

    # force=True bypasses fast path
    forced = hc.check_once(cfg, topology=topology, force=True)
    assert forced.executed is True
    assert forced.from_fast_path is False
    assert METRICS.snapshot()["healthcheck_runs_total"] - before_runs == 2


def test_healthcheck_strict_policy_raises_arch_sync_error(tmp_path: Path) -> None:
    topology = probe_system()
    cfg = LoaderConfig(
        store_dir=tmp_path / "empty_store",
        triton_cache_dir=tmp_path / "uninitialized_cache",
        sync_policy=SyncPolicy.STRICT,
    )
    hc = ExecutionSyncHealthCheck()
    before_fail = METRICS.snapshot()["healthcheck_failures_total"]

    with pytest.raises(ArchSyncError):
        hc.check_once(cfg, topology=topology)

    assert METRICS.snapshot()["healthcheck_failures_total"] - before_fail == 1


def test_healthcheck_strict_policy_raises_heterogeneous_device_error(tmp_path: Path) -> None:
    cpu = CPUDeviceInfo("linux", "x86_64", "avx2", ("avx2",), 8, "TestCPU")
    gpus = [
        GPUDeviceInfo(0, 0, "nvidia", "G0", "u0", "sm_86", 8, 6, 16, 32, 0, 0, 1024, "596.21", 13020),
        GPUDeviceInfo(1, 1, "nvidia", "G1", "u1", "sm_80", 8, 0, 108, 32, 0, 0, 1024, "596.21", 13020),
    ]
    hetero_topo = probe_system(gpus=gpus, cpu=cpu, triton_version="3.2.0")

    src_cache = tmp_path / "src"
    _make_sample_cache(src_cache)
    store_dir = tmp_path / "store"
    LocalBundleStore(store_dir).pack_from_cache_dir(src_cache, hetero_topo.active_fingerprint)

    cfg = LoaderConfig(
        store_dir=store_dir,
        triton_cache_dir=tmp_path / "cache",
        sync_policy=SyncPolicy.STRICT,
    )
    PreloadEngine(cfg).preload(topology=hetero_topo)

    hc = ExecutionSyncHealthCheck()
    with pytest.raises(HeterogeneousDeviceError):
        hc.check_once(cfg, topology=hetero_topo)


def test_healthcheck_rehydrate_policy_auto_hydrates_matching_bundle(tmp_path: Path) -> None:
    src_cache = tmp_path / "src"
    _make_sample_cache(src_cache)
    topology = probe_system()

    store_dir = tmp_path / "store"
    LocalBundleStore(store_dir).pack_from_cache_dir(src_cache, topology.active_fingerprint)

    # Simulate stale/mismatched hydrated marker already present in triton_cache_dir
    wrong_fp = replace(
        topology.active_fingerprint,
        arch="sm_70",
        arch_tag="cuda-sm_70-sm80-drv550-triton3.0.0-linux",
        arch_id="000000000000000000000000",
    )
    wrong_src = tmp_path / "wrong_src"
    _make_sample_cache(wrong_src)
    wrong_store = LocalBundleStore(tmp_path / "wrong_store")
    wrong_store.pack_from_cache_dir(wrong_src, wrong_fp)

    triton_cache = tmp_path / "cache"
    PreloadEngine(
        LoaderConfig(
            store_dir=tmp_path / "wrong_store",
            triton_cache_dir=triton_cache,
            cache_mode=CacheMode.STRICT_PRELOAD,
        )
    ).preload(
        topology=replace(topology, active_fingerprint=wrong_fp)
    )

    cfg = LoaderConfig(
        store_dir=store_dir,
        triton_cache_dir=triton_cache,
        sync_policy=SyncPolicy.REHYDRATE,
    )
    hc = ExecutionSyncHealthCheck()
    before_rehydrations = METRICS.snapshot()["rehydrations_total"]

    report = hc.check_once(cfg, topology=topology)
    assert report.rehydrated is True
    assert report.sync_result.synchronized is True
    assert report.sync_result.state == SyncState.SYNCED
    assert report.policy_applied == SyncPolicy.REHYDRATE.value
    assert (triton_cache / LOADER_MANIFEST_FILENAME).is_file()
    assert METRICS.snapshot()["rehydrations_total"] - before_rehydrations == 1


def test_healthcheck_warn_fallback_allows_execution_with_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    topology = probe_system()
    cfg = LoaderConfig(
        store_dir=tmp_path / "empty_store",
        triton_cache_dir=tmp_path / "empty_cache",
        sync_policy=SyncPolicy.WARN_FALLBACK,
    )
    hc = ExecutionSyncHealthCheck()
    before_fail = METRICS.snapshot()["healthcheck_failures_total"]

    with caplog.at_level(logging.WARNING):
        report = hc.check_once(cfg, topology=topology)

    assert report.executed is True
    assert report.sync_result.synchronized is False
    assert report.sync_result.state == SyncState.UNINITIALIZED
    assert report.policy_applied == SyncPolicy.WARN_FALLBACK.value
    assert METRICS.snapshot()["healthcheck_failures_total"] - before_fail == 1
    assert any("sync check failed" in rec.message for rec in caplog.records)
