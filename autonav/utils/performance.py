"""Runtime performance, latency percentile, and memory/CPU telemetry utilities."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import psutil


@dataclass(frozen=True)
class SystemTelemetry:
    """Snapshot of process CPU, RAM, and optional GPU memory usage."""

    cpu_percent: float
    rss_mb: float
    gpu_memory_mb: float | None
    timestamp: float

    def to_dict(self) -> dict[str, Any]:
        """Convert telemetry snapshot to JSON-compatible dictionary."""
        return {
            "cpu_percent": round(self.cpu_percent, 2),
            "rss_mb": round(self.rss_mb, 2),
            "gpu_memory_mb": (
                round(self.gpu_memory_mb, 2)
                if self.gpu_memory_mb is not None
                else None
            ),
            "timestamp": self.timestamp,
        }


def capture_system_telemetry() -> SystemTelemetry:
    """Measure real process CPU/RAM and optional PyTorch CUDA/MPS memory usage."""
    process = psutil.Process(os.getpid())
    cpu_pct = float(process.cpu_percent(interval=None))
    rss_mb = float(process.memory_info().rss) / (1024.0 * 1024.0)

    gpu_mem_mb: float | None = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu_mem_mb = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
        elif hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend and mps_backend.is_available():
                gpu_mem_mb = float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
    except Exception:
        gpu_mem_mb = None

    return SystemTelemetry(
        cpu_percent=cpu_pct,
        rss_mb=rss_mb,
        gpu_memory_mb=gpu_mem_mb,
        timestamp=time.time(),
    )


class LatencyTracker:
    """Thread-safe rolling window tracker for FPS and latency percentiles."""

    def __init__(self, window_size: int = 200) -> None:
        self._lock = threading.Lock()
        self._inference_ms: deque[float] = deque(maxlen=max(10, window_size))
        self._end_to_end_ms: deque[float] = deque(maxlen=max(10, window_size))
        self._frame_times: deque[float] = deque(maxlen=max(10, window_size))

    def record(
        self,
        *,
        inference_ms: float,
        end_to_end_ms: float,
        timestamp: float | None = None,
    ) -> None:
        """Record timing sample for one processed frame."""
        ts = time.monotonic() if timestamp is None else float(timestamp)
        with self._lock:
            self._inference_ms.append(float(inference_ms))
            self._end_to_end_ms.append(float(end_to_end_ms))
            self._frame_times.append(ts)

    def summary(self) -> dict[str, float | int | None]:
        """Compute rolling FPS, mean, P50, P95, and P99 latencies."""
        with self._lock:
            inf = sorted(self._inference_ms)
            e2e = sorted(self._end_to_end_ms)
            times = list(self._frame_times)

        if not inf:
            return {
                "samples": 0,
                "inference_fps": None,
                "end_to_end_fps": None,
                "mean_inference_ms": None,
                "p50_inference_ms": None,
                "p95_inference_ms": None,
                "p99_inference_ms": None,
                "mean_e2e_ms": None,
            }

        def _pct(sorted_vals: list[float], pct: float) -> float:
            idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
            return sorted_vals[idx]

        mean_inf = sum(inf) / len(inf)
        mean_e2e = sum(e2e) / len(e2e)
        inf_fps = 1000.0 / mean_inf if mean_inf > 0 else 0.0
        if len(times) >= 2 and times[-1] > times[0]:
            e2e_fps = (len(times) - 1) / (times[-1] - times[0])
        else:
            e2e_fps = 1000.0 / mean_e2e if mean_e2e > 0 else 0.0

        return {
            "samples": len(inf),
            "inference_fps": round(inf_fps, 2),
            "end_to_end_fps": round(e2e_fps, 2),
            "mean_inference_ms": round(mean_inf, 2),
            "p50_inference_ms": round(_pct(inf, 50.0), 2),
            "p95_inference_ms": round(_pct(inf, 95.0), 2),
            "p99_inference_ms": round(_pct(inf, 99.0), 2),
            "mean_e2e_ms": round(mean_e2e, 2),
        }
