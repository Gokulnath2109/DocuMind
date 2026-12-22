"""Reproducible latency and performance benchmarking for DocuMind operations."""

import asyncio
from datetime import datetime, timezone
import math
import statistics
import time
import tracemalloc
from typing import Awaitable, Callable, List, Literal, Optional, Sequence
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
    warmup_count: int = 0,
    total_wall_ms: Optional[float] = None,
    peak_memory_kb: Optional[float] = None,
    concurrency: int = 1,
    failures: int = 0,
    timeouts: int = 0,
    execution_mode: Literal["mocked", "real"] = "mocked",
) -> LatencyMetricSummary:
    """Aggregate raw millisecond samples into avg, median, p95, min, max, and throughput."""
    ordered = sorted(float(x) for x in samples_ms)
    if not ordered:
        return LatencyMetricSummary(
            operation=operation,
            count=0,
            warmup_count=warmup_count,
            avg_ms=0.0,
            median_ms=0.0,
            p95_ms=0.0,
            min_ms=0.0,
            max_ms=0.0,
            qps=0.0,
            peak_memory_kb=peak_memory_kb,
            concurrency=concurrency,
            failures=failures,
            timeouts=timeouts,
            execution_mode=execution_mode,
        )
    wall_s = (total_wall_ms / 1000.0) if total_wall_ms and total_wall_ms > 0 else (sum(ordered) / 1000.0)
    qps = round(len(ordered) / wall_s, 3) if wall_s > 0 else None
    return LatencyMetricSummary(
        operation=operation,
        count=len(ordered),
        warmup_count=warmup_count,
        avg_ms=round(statistics.fmean(ordered), 3),
        median_ms=round(statistics.median(ordered), 3),
        p95_ms=round(compute_percentile(ordered, 95.0), 3),
        min_ms=round(ordered[0], 3),
        max_ms=round(ordered[-1], 3),
        qps=qps,
        peak_memory_kb=peak_memory_kb,
        concurrency=concurrency,
        failures=failures,
        timeouts=timeouts,
        execution_mode=execution_mode,
    )


def measure_sync_operation(
    operation: str,
    fn: Callable[[], object],
    *,
    iterations: int = 5,
    warmup_iterations: int = 1,
    measure_memory: bool = False,
    execution_mode: Literal["mocked", "real"] = "mocked",
) -> LatencyMetricSummary:
    """Execute a synchronous callable repeatedly (with warm-up) and record latency & memory."""
    for _ in range(max(0, warmup_iterations)):
        try:
            fn()
        except Exception:
            pass

    samples: List[float] = []
    failures = 0
    timeouts = 0
    peak_kb: Optional[float] = None
    if measure_memory and not tracemalloc.is_tracing():
        tracemalloc.start()
        started_trace = True
    else:
        started_trace = False

    wall_start = time.perf_counter()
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
    total_wall_ms = (time.perf_counter() - wall_start) * 1000.0
    if started_trace:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_kb = round(peak_bytes / 1024.0, 2)

    return summarize_latencies(
        operation,
        samples,
        warmup_count=max(0, warmup_iterations),
        total_wall_ms=total_wall_ms,
        peak_memory_kb=peak_kb,
        failures=failures,
        timeouts=timeouts,
        execution_mode=execution_mode,
    )


async def measure_concurrent_async(
    operation: str,
    fn: Callable[[], Awaitable[object]],
    *,
    total_requests: int = 6,
    concurrency: int = 3,
    execution_mode: Literal["mocked", "real"] = "mocked",
) -> LatencyMetricSummary:
    """Benchmark concurrent async execution using a bounded semaphore."""
    sem = asyncio.Semaphore(max(1, concurrency))
    samples: List[float] = []
    failures = 0
    timeouts = 0

    async def _one() -> None:
        nonlocal failures, timeouts
        async with sem:
            start = time.perf_counter()
            try:
                await fn()
                samples.append((time.perf_counter() - start) * 1000.0)
            except TimeoutError:
                timeouts += 1
                failures += 1
            except Exception:
                failures += 1

    wall_start = time.perf_counter()
    await asyncio.gather(*(_one() for _ in range(total_requests)))
    total_wall_ms = (time.perf_counter() - wall_start) * 1000.0
    return summarize_latencies(
        operation,
        samples,
        total_wall_ms=total_wall_ms,
        concurrency=max(1, concurrency),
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
