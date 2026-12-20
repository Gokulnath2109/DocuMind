"""Reproducible latency and performance benchmarking for DocuMind operations."""

import asyncio
from datetime import datetime, timezone
import math
import statistics
import time
from typing import Awaitable, Callable, List, Literal, Sequence
import uuid

from app.evaluation.schemas import LatencyMetricSummary, PerformanceBenchmarkResult


def compute_percentile(sorted_values: Sequence[float], percentile: float) -> float:
    """Compute linear-interpolated percentile over a sorted non-empty sequence."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (percentile / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(sorted_values[lo])
    frac = rank - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def summarize_latencies(
    operation: str,
    samples_ms: Sequence[float],
    *,
    failures: int = 0,
    timeouts: int = 0,
    execution_mode: Literal["mocked", "real"] = "mocked",
) -> LatencyMetricSummary:
    """Aggregate raw millisecond samples into avg, median, p95, min, and max."""
    ordered = sorted(float(x) for x in samples_ms)
    if not ordered:
        return LatencyMetricSummary(
            operation=operation,
            count=0,
            avg_ms=0.0,
            median_ms=0.0,
            p95_ms=0.0,
            min_ms=0.0,
            max_ms=0.0,
            failures=failures,
            timeouts=timeouts,
            execution_mode=execution_mode,
        )
    return LatencyMetricSummary(
        operation=operation,
        count=len(ordered),
        avg_ms=round(statistics.fmean(ordered), 3),
        median_ms=round(statistics.median(ordered), 3),
        p95_ms=round(compute_percentile(ordered, 95.0), 3),
        min_ms=round(ordered[0], 3),
        max_ms=round(ordered[-1], 3),
        failures=failures,
        timeouts=timeouts,
        execution_mode=execution_mode,
    )


def measure_sync_operation(
    operation: str,
    fn: Callable[[], object],
    *,
    iterations: int = 5,
    execution_mode: Literal["mocked", "real"] = "mocked",
) -> LatencyMetricSummary:
    """Execute a synchronous callable repeatedly and record latency statistics."""
    samples: List[float] = []
    failures = 0
    timeouts = 0
    for _ in range(iterations):
        start = time.perf_counter()
        try:
            fn()
            samples.append((time.perf_counter() - start) * 1000.0)
        except TimeoutError:
            timeouts += 1
            failures += 1
        except Exception:
            failures += 1
    return summarize_latencies(
        operation,
        samples,
        failures=failures,
        timeouts=timeouts,
        execution_mode=execution_mode,
    )


async def measure_async_operation(
    operation: str,
    fn: Callable[[], Awaitable[object]],
    *,
    iterations: int = 5,
    timeout_seconds: float = 10.0,
    execution_mode: Literal["mocked", "real"] = "mocked",
) -> LatencyMetricSummary:
    """Execute an async callable repeatedly with timeout tracking."""
    samples: List[float] = []
    failures = 0
    timeouts = 0
    for _ in range(iterations):
        start = time.perf_counter()
        try:
            await asyncio.wait_for(fn(), timeout=timeout_seconds)
            samples.append((time.perf_counter() - start) * 1000.0)
        except asyncio.TimeoutError:
            timeouts += 1
            failures += 1
        except Exception:
            failures += 1
    return summarize_latencies(
        operation,
        samples,
        failures=failures,
        timeouts=timeouts,
        execution_mode=execution_mode,
    )


def build_benchmark_report(
    metrics: List[LatencyMetricSummary],
    *,
    execution_mode: Literal["mocked", "real"] = "mocked",
) -> PerformanceBenchmarkResult:
    """Wrap collected LatencyMetricSummary items into a PerformanceBenchmarkResult."""
    return PerformanceBenchmarkResult(
        benchmark_id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc),
        execution_mode=execution_mode,
        metrics=metrics,
    )
