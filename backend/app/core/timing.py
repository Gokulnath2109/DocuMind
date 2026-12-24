"""High-resolution monotonic stage timing and structured latency logging."""

import contextvars
import json
import logging
import time
import uuid
from contextlib import contextmanager
from typing import Dict, Iterator, Optional

_latency_logger = logging.getLogger("documind.latency")


class StageTimer:
    """Collects per-stage monotonic durations in milliseconds."""

    def __init__(self, request_id: Optional[str] = None) -> None:
        self._start = time.perf_counter()
        self._stages: Dict[str, Optional[float]] = {}
        self.request_id = request_id or str(uuid.uuid4())

    def record(self, stage: str, duration_ms: Optional[float]) -> None:
        if duration_ms is None:
            if stage not in self._stages:
                self._stages[stage] = None
            return
        prev = self._stages.get(stage)
        if isinstance(prev, (int, float)):
            self._stages[stage] = round(float(prev) + float(duration_ms), 3)
        else:
            self._stages[stage] = round(float(duration_ms), 3)

    def add(self, stage: str, duration_ms: float) -> None:
        prev = self._stages.get(stage) or 0.0
        self._stages[stage] = round(prev + float(duration_ms), 3)

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record(stage, (time.perf_counter() - t0) * 1000.0)

    def total_ms(self) -> float:
        return round((time.perf_counter() - self._start) * 1000.0, 3)

    def to_dict(self) -> Dict[str, Optional[float]]:
        result = dict(self._stages)
        result["total_backend_ms"] = self.total_ms()
        return result


_CURRENT_TIMER: contextvars.ContextVar[Optional[StageTimer]] = contextvars.ContextVar(
    "documind_stage_timer", default=None
)


def get_current_timer() -> Optional[StageTimer]:
    return _CURRENT_TIMER.get()


def set_current_timer(timer: Optional[StageTimer]) -> contextvars.Token:
    return _CURRENT_TIMER.set(timer)


def reset_current_timer(token: contextvars.Token) -> None:
    _CURRENT_TIMER.reset(token)


def log_latency_event(
    event: str,
    timer: StageTimer,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    extra: Optional[Dict[str, object]] = None,
) -> None:
    """Emit structured latency telemetry without secrets or document content."""
    payload: Dict[str, object] = {
        "event": event,
        "request_id": timer.request_id,
        "provider": provider,
        "model": model,
        "timings_ms": timer.to_dict(),
    }
    if extra:
        payload.update(extra)
    _latency_logger.info(json.dumps(payload, default=str))

