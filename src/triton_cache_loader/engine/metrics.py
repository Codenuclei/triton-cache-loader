"""Thread-safe metrics registry and Prometheus text exposition for triton-cache-loader."""

from __future__ import annotations

import threading
from typing import Any, Dict, Tuple

from triton_cache_loader.probe.fingerprint import SyncState

_DEFAULT_COUNTERS: Tuple[Tuple[str, str], ...] = (
    ("preload_hits_total", "Total number of successful Triton cache bundle preloads."),
    ("preload_misses_total", "Total number of Triton cache bundle preload misses."),
    ("autotune_prevented_total", "Total number of runtime autotune sweeps prevented by preloaded cache."),
    ("cache_misses_total", "Total number of Triton cache artifact lookup misses."),
    ("healthcheck_runs_total", "Total number of full execution sync health check runs."),
    ("healthcheck_failures_total", "Total number of execution sync health check failures."),
    ("rehydrations_total", "Total number of cache rehydrations triggered by sync policy."),
)

_DEFAULT_GAUGES: Tuple[Tuple[str, str], ...] = (
    ("last_healthcheck_duration_us", "Duration in microseconds of the most recent execution sync health check."),
    ("sync_state_code", "Current architecture sync state (0=uninitialized, 1=synced, 2=minor_drift, 3=mismatch/error)."),
)

_COUNTER_HELP: Dict[str, str] = dict(_DEFAULT_COUNTERS)
_GAUGE_HELP: Dict[str, str] = dict(_DEFAULT_GAUGES)


def sync_state_to_code(state: SyncState) -> int:
    """Map a SyncState enum value to the numeric sync_state_code gauge."""
    if state == SyncState.UNINITIALIZED:
        return 0
    if state == SyncState.SYNCED:
        return 1
    if state == SyncState.MINOR_DRIFT:
        return 2
    return 3


class MetricsRegistry:
    """Thread-safe in-memory registry for counters and gauges."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Dict[str, float] = {}
        self._gauges: Dict[str, float] = {}
        self.reset()

    def inc(self, name: str, delta: float = 1) -> None:
        """Increment a counter metric by ``delta``."""
        with self._lock:
            current = self._counters.get(name, 0)
            self._counters[name] = current + delta

    def set_gauge(self, name: str, value: float) -> None:
        """Set a gauge metric to ``value``."""
        with self._lock:
            self._gauges[name] = value

    def snapshot(self) -> Dict[str, Any]:
        """Return a thread-safe snapshot dictionary of all counters and gauges."""
        with self._lock:
            data: Dict[str, Any] = {}
            data.update(self._counters)
            data.update(self._gauges)
            return data

    def to_prometheus_text(self) -> str:
        """Format all registered metrics in Prometheus text exposition format."""
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)

        lines = []
        for name, value in counters.items():
            prom_name = f"triton_cache_loader_{name}"
            help_text = _COUNTER_HELP.get(name, f"Counter metric {name}.")
            lines.append(f"# HELP {prom_name} {help_text}")
            lines.append(f"# TYPE {prom_name} counter")
            lines.append(f"{prom_name} {value}")

        for name, value in gauges.items():
            prom_name = f"triton_cache_loader_{name}"
            help_text = _GAUGE_HELP.get(name, f"Gauge metric {name}.")
            lines.append(f"# HELP {prom_name} {help_text}")
            lines.append(f"# TYPE {prom_name} gauge")
            lines.append(f"{prom_name} {value}")

        return "\n".join(lines) + "\n"

    def reset(self) -> None:
        """Reset all default counters and gauges to zero."""
        with self._lock:
            self._counters = {name: 0 for name, _ in _DEFAULT_COUNTERS}
            self._gauges = {
                "last_healthcheck_duration_us": 0.0,
                "sync_state_code": 0,
            }


METRICS = MetricsRegistry()
