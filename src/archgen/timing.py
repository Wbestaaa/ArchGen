"""Nested wall-clock tracing for ArchGen experiments.

Totals are first-class measured spans.  In particular, ``total_online`` is
never inferred by adding or subtracting component timings: the runner must open
that span around the complete online path.  Raw start-order events are retained
alongside summary statistics so retries, cache hits and warm-up observations
remain auditable.
"""

from __future__ import annotations

import contextvars
import math
import statistics
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, Literal

COARSE_OFFLINE = "coarse_offline"
FINE_OFFLINE = "fine_offline"
TOTAL_OFFLINE = "total_offline"
TASK_VIEW = "task_view"
COARSE_RETRIEVAL = "coarse_retrieval"
INTENT_API = "intent_api"
INTENT_EMBEDDING = "intent_embedding"
MODULE_RANKING = "module_ranking"
FINE_RETRIEVAL = "fine_retrieval"
FINAL_GENERATION = "final_generation"
TOTAL_ONLINE = "total_online"

OFFLINE_SPANS = (COARSE_OFFLINE, FINE_OFFLINE, TOTAL_OFFLINE)
ONLINE_SPANS = (
    TASK_VIEW,
    COARSE_RETRIEVAL,
    INTENT_API,
    INTENT_EMBEDDING,
    MODULE_RANKING,
    FINE_RETRIEVAL,
    FINAL_GENERATION,
    TOTAL_ONLINE,
)
CANONICAL_SPANS = frozenset((*OFFLINE_SPANS, *ONLINE_SPANS))

_SENSITIVE_KEY_PARTS = ("api_key", "apikey", "authorization", "password", "secret")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _json_safe(value: Any, *, path: str = "metadata") -> Any:
    """Copy metadata into JSON-safe primitives and reject likely secrets."""

    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite float")
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            lowered = key.lower().replace("-", "_")
            if any(part in lowered for part in _SENSITIVE_KEY_PARTS):
                raise ValueError(f"sensitive timing metadata key is forbidden: {path}.{key}")
            result[key] = _json_safe(item, path=f"{path}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, path=f"{path}[]") for item in value]
    raise TypeError(f"{path} value is not JSON serializable: {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class SpanEvent:
    """One completed wall-clock span."""

    span_id: str
    sequence: int
    name: str
    parent_id: str | None
    depth: int
    start_ns: int
    end_ns: int
    duration_seconds: float
    start_wall_utc: str
    end_wall_utc: str
    cache_hit: bool = False
    warmup: bool = False
    network: bool = False
    retry_count: int = 0
    failed: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sequence < 1:
            raise ValueError("span sequence must be positive")
        if self.end_ns < self.start_ns:
            raise ValueError("span end precedes start")
        if self.duration_seconds < 0 or not math.isfinite(self.duration_seconds):
            raise ValueError("span duration must be finite and non-negative")
        if self.retry_count < 0:
            raise ValueError("retry_count cannot be negative")
        object.__setattr__(self, "metadata", MappingProxyType(dict(_json_safe(self.metadata))))

    def as_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "sequence": self.sequence,
            "name": self.name,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "duration_seconds": self.duration_seconds,
            "start_wall_utc": self.start_wall_utc,
            "end_wall_utc": self.end_wall_utc,
            "cache_hit": self.cache_hit,
            "warmup": self.warmup,
            "network": self.network,
            "retry_count": self.retry_count,
            "failed": self.failed,
            "metadata": dict(self.metadata),
        }


class _ActiveSpan:
    def __init__(
        self,
        recorder: SpanRecorder,
        name: str,
        *,
        cache_hit: bool,
        warmup: bool,
        network: bool,
        retry_count: int,
        metadata: Mapping[str, Any] | None,
    ) -> None:
        self._recorder = recorder
        self.name = name
        self.cache_hit = bool(cache_hit)
        self.warmup = bool(warmup)
        self.network = bool(network)
        if retry_count < 0:
            raise ValueError("retry_count cannot be negative")
        self.retry_count = int(retry_count)
        self.metadata: dict[str, Any] = dict(_json_safe(metadata or {}))
        self.span_id = ""
        self.parent_id: str | None = None
        self.depth = 0
        self.start_ns = 0
        self.start_wall = ""
        self._stack_token: contextvars.Token[tuple[str, ...]] | None = None

    def annotate(self, **metadata: Any) -> None:
        """Attach non-secret metadata before the span closes."""

        self.metadata.update(_json_safe(metadata))

    def mark_cache_hit(self, value: bool = True) -> None:
        self.cache_hit = bool(value)

    def add_retry(self, count: int = 1) -> None:
        if count < 0:
            raise ValueError("retry increment cannot be negative")
        self.retry_count += count

    def __enter__(self) -> _ActiveSpan:
        stack = self._recorder._stack.get()
        sequence = self._recorder._next_sequence()
        self.span_id = f"span-{sequence:08d}"
        self.parent_id = stack[-1] if stack else None
        self.depth = len(stack)
        self._sequence = sequence
        self.start_wall = self._recorder._wall_clock().astimezone(UTC).isoformat()
        self.start_ns = int(self._recorder._clock_ns())
        self._stack_token = self._recorder._stack.set((*stack, self.span_id))
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> Literal[False]:
        end_ns = int(self._recorder._clock_ns())
        end_wall = self._recorder._wall_clock().astimezone(UTC).isoformat()
        if self._stack_token is not None:
            self._recorder._stack.reset(self._stack_token)
        if end_ns < self.start_ns:
            raise RuntimeError("monotonic clock moved backwards")
        event_metadata = dict(self.metadata)
        if exc_type is not None:
            event_metadata["error_type"] = getattr(exc_type, "__name__", str(exc_type))
        event = SpanEvent(
            span_id=self.span_id,
            sequence=self._sequence,
            name=self.name,
            parent_id=self.parent_id,
            depth=self.depth,
            start_ns=self.start_ns,
            end_ns=end_ns,
            duration_seconds=(end_ns - self.start_ns) / 1_000_000_000,
            start_wall_utc=self.start_wall,
            end_wall_utc=end_wall,
            cache_hit=self.cache_hit,
            warmup=self.warmup,
            network=self.network,
            retry_count=self.retry_count,
            failed=exc_type is not None,
            metadata=event_metadata,
        )
        self._recorder._append(event)
        return False


class SpanRecorder:
    """Thread-safe recorder with context-local nesting state."""

    def __init__(
        self,
        *,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
        wall_clock: Callable[[], datetime] = _utc_now,
        strict_names: bool = False,
    ) -> None:
        self._clock_ns = clock_ns
        self._wall_clock = wall_clock
        self._strict_names = strict_names
        self._events: list[SpanEvent] = []
        self._sequence = 0
        self._lock = threading.Lock()
        self._stack: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
            f"archgen_span_stack_{id(self)}", default=()
        )

    def _next_sequence(self) -> int:
        with self._lock:
            self._sequence += 1
            return self._sequence

    def _append(self, event: SpanEvent) -> None:
        with self._lock:
            self._events.append(event)

    def span(
        self,
        name: str,
        *,
        cache_hit: bool = False,
        warmup: bool = False,
        network: bool = False,
        retry_count: int = 0,
        metadata: Mapping[str, Any] | None = None,
    ) -> _ActiveSpan:
        """Create a measured span context manager.

        Set ``strict_names=True`` on the recorder to reject non-protocol span
        names in final experiment runs while still permitting detailed custom
        diagnostic spans in tests and development.
        """

        normalized = str(name).strip()
        if not normalized:
            raise ValueError("span name cannot be empty")
        if self._strict_names and normalized not in CANONICAL_SPANS:
            raise ValueError(f"non-canonical timing span: {normalized!r}")
        return _ActiveSpan(
            self,
            normalized,
            cache_hit=cache_hit,
            warmup=warmup,
            network=network,
            retry_count=retry_count,
            metadata=metadata,
        )

    @property
    def events(self) -> tuple[SpanEvent, ...]:
        with self._lock:
            return tuple(sorted(self._events, key=lambda event: event.sequence))

    def clear(self) -> None:
        if self._stack.get():
            raise RuntimeError("cannot clear timing events while a span is active")
        with self._lock:
            self._events.clear()
            self._sequence = 0

    def validate_measured_totals(
        self,
        *,
        require_online: bool = True,
        require_offline: bool = False,
    ) -> None:
        """Fail closed when a requested total was not independently measured."""

        names = {event.name for event in self.events}
        missing = []
        if require_online and TOTAL_ONLINE not in names:
            missing.append(TOTAL_ONLINE)
        if require_offline and TOTAL_OFFLINE not in names:
            missing.append(TOTAL_OFFLINE)
        if missing:
            raise ValueError("missing independently measured total span(s): " + ", ".join(missing))

    def as_dict(self) -> dict[str, Any]:
        events = self.events
        return {
            "schema_version": "archgen.timing.v1",
            "clock": "time.perf_counter_ns",
            "events": [event.as_dict() for event in events],
            "summary": summarize_samples(events),
        }


def _percentile(values: list[float], fraction: float) -> float:
    """Linear percentile (Hyndman-Fan type 7; NumPy's default)."""

    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def _event_value(event: SpanEvent | Mapping[str, Any], key: str, default: Any) -> Any:
    if isinstance(event, SpanEvent):
        return getattr(event, key)
    return event.get(key, default)


def summarize_samples(
    events: Iterable[SpanEvent | Mapping[str, Any]],
) -> dict[str, dict[str, float | int]]:
    """Aggregate raw span observations by name.

    ``sample_std`` is Bessel-corrected and therefore zero for a single sample.
    IQR is Q3-Q1 using a deterministic linear percentile.  Cache/network/retry
    fields are aggregated from the same raw sequence, not reconstructed later.
    """

    grouped: dict[str, list[SpanEvent | Mapping[str, Any]]] = defaultdict(list)
    for event in events:
        name = str(_event_value(event, "name", "")).strip()
        if not name:
            raise ValueError("timing event is missing a name")
        duration = float(_event_value(event, "duration_seconds", -1.0))
        if duration < 0 or not math.isfinite(duration):
            raise ValueError(f"invalid duration for span {name!r}: {duration}")
        grouped[name].append(event)

    result: dict[str, dict[str, float | int]] = {}
    for name in sorted(grouped):
        observations = grouped[name]
        measured = [event for event in observations if not bool(_event_value(event, "warmup", False))]
        durations = sorted(float(_event_value(event, "duration_seconds", 0.0)) for event in measured)
        if not durations:
            # A warm-up-only configuration is rejected by RuntimeConfig, but
            # retaining an explicit zero row keeps diagnostic traces readable.
            durations = [0.0]
        q1 = _percentile(durations, 0.25)
        q3 = _percentile(durations, 0.75)
        count = len(durations)
        result[name] = {
            "count": count,
            "total_observations": len(observations),
            "mean": statistics.fmean(durations),
            "sample_std": statistics.stdev(durations) if count >= 2 else 0.0,
            "median": statistics.median(durations),
            "q1": q1,
            "q3": q3,
            "iqr": q3 - q1,
            "cache_hits": sum(bool(_event_value(event, "cache_hit", False)) for event in measured),
            "warmups": sum(bool(_event_value(event, "warmup", False)) for event in observations),
            "network_calls": sum(bool(_event_value(event, "network", False)) for event in measured),
            "retries": sum(int(_event_value(event, "retry_count", 0)) for event in measured),
            "failures": sum(bool(_event_value(event, "failed", False)) for event in measured),
        }
    return result


def raw_event_sequence(events: Iterable[SpanEvent | Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return a JSON-ready start-order sequence for request/run ledgers."""

    serialized = []
    for event in events:
        if isinstance(event, SpanEvent):
            serialized.append(event.as_dict())
        else:
            serialized.append(dict(event))
    return sorted(serialized, key=lambda event: int(event.get("sequence", 0)))


__all__ = [
    "CANONICAL_SPANS",
    "COARSE_OFFLINE",
    "COARSE_RETRIEVAL",
    "FINAL_GENERATION",
    "FINE_OFFLINE",
    "FINE_RETRIEVAL",
    "INTENT_API",
    "INTENT_EMBEDDING",
    "MODULE_RANKING",
    "OFFLINE_SPANS",
    "ONLINE_SPANS",
    "SpanEvent",
    "SpanRecorder",
    "TASK_VIEW",
    "TOTAL_OFFLINE",
    "TOTAL_ONLINE",
    "raw_event_sequence",
    "summarize_samples",
]
