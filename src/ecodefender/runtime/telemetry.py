"""Process telemetry: decision latency, completion, CPU utilisation, RSS."""
from __future__ import annotations

import os
import resource
import time
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

_CLK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def process_cpu_seconds() -> float:
    """User+system CPU seconds of this process (includes all threads)."""
    t = os.times()
    return t.user + t.system


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0 if os.uname().sysname == "Linux" else r / (1024.0 * 1024.0)


@dataclass
class WindowTelemetry:
    """Accumulates per-flow latencies and route counts for one window."""
    latencies_ms: List[float] = field(default_factory=list)
    routes: Dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0, 2: 0})
    alarms: int = 0
    t_start: float = field(default_factory=time.time)
    cpu_start: float = field(default_factory=process_cpu_seconds)

    def add(self, lat_ms: np.ndarray, decisions: np.ndarray, routes=None):
        self.latencies_ms.extend(np.asarray(lat_ms).tolist())
        self.alarms += int(np.asarray(decisions).sum())
        if routes is not None:
            for k, v in zip(*np.unique(routes, return_counts=True)):
                self.routes[int(k)] = self.routes.get(int(k), 0) + int(v)

    def summary(self) -> Dict[str, float]:
        wall = time.time() - self.t_start
        cpu = process_cpu_seconds() - self.cpu_start
        lat = np.asarray(self.latencies_ms, float)
        n = len(lat)
        pct = (lambda q: float(np.percentile(lat, q))) if n else (lambda q: float("nan"))
        return dict(t_start=self.t_start, duration_s=wall, completed=n, rate_fps=n / wall if wall else 0.0,
                    p50_ms=pct(50), p95_ms=pct(95), p99_ms=pct(99),
                    cpu_util_pct=100.0 * cpu / (wall * (os.cpu_count() or 1)) if wall else 0.0,
                    peak_rss_mb=peak_rss_mb(), alarms=self.alarms,
                    exit_benign=self.routes.get(0, 0), escalated=self.routes.get(1, 0),
                    exit_alarm=self.routes.get(2, 0))
