"""Owned generation leases and content-free request state for the relay.

There is no admission quota. The registry owns active requests, the latest
completion and a short, content-free observation history for the console.
Adapters, iterators, request bodies and exceptions never belong to summaries.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import math
from threading import Event, Lock, RLock
import time
from typing import Any
from uuid import uuid4

from runtime_llama.relay.config import RelayConfigSnapshot
from runtime_llama.relay.telemetry import INFERENCE_KINDS, OUTCOMES, model_activity


_SUMMARY_FIELDS = frozenset(
    {
        "status",
        "backend",
        "endpoint",
        "selected_model",
        "terminal_reason",
        "error_code",
        "integrity",
        "corrections_used",
        "max_corrections",
        "integrity_recovery",
        "history_normalization",
        "reasons",
        "tool_recovery_attempts",
        "usage",
        "observed_usage",
        "total_usage",
        "usage_complete",
        "unknown_usage_fields",
        "coordinator_elapsed_ms",
        "server_timings",
        "phase",
        "discovery_ms",
        "discovery_http_requests",
        "first_text_ms",
        "embedding_inputs",
        "embedding_outputs",
    }
)
_PRIVATE_FIELDS = frozenset(
    {
        "messages",
        "prompt",
        "content",
        "arguments",
        "thinking",
        "thinking_diagnostic",
        "last_proposal",
        "raw",
        "api_key",
        "auth_key",
        "proxy_url",
    }
)


class RelayGenerationClosed(RuntimeError):
    def __init__(self) -> None:
        super().__init__("relay_generation_closed")


class RelayGenerationLease:
    """One caller's ownership; release is idempotent and drops the reference."""

    def __init__(self, generation: RelayGeneration) -> None:
        self._generation: RelayGeneration | None = generation
        self._lock = RLock()

    @property
    def snapshot(self) -> RelayConfigSnapshot:
        with self._lock:
            if self._generation is None:
                raise RelayGenerationClosed()
            return self._generation.snapshot

    def resource(self, key: Any, factory: Callable[[], Any]) -> Any:
        """Create/reuse an owned resource while this lease is alive.

        Factories should only construct resources, not perform discovery or
        inference while the generation construction lock is held.
        """
        with self._lock:
            if self._generation is None:
                raise RelayGenerationClosed()
            return self._generation._resource(key, factory)

    def release(self) -> None:
        with self._lock:
            generation, self._generation = self._generation, None
        if generation is not None:
            generation._release()

    close = release

    def __enter__(self) -> RelayGenerationLease:
        with self._lock:
            if self._generation is None:
                raise RelayGenerationClosed()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.release()


class RelayGeneration:
    """A frozen configuration and resources retained until actual lease drain."""

    def __init__(
        self,
        snapshot: RelayConfigSnapshot,
        *,
        on_drained: Callable[[RelayGeneration], None] | None = None,
    ) -> None:
        self.snapshot = snapshot
        self._lock = RLock()
        self._leases = 0
        self._retired = False
        self._closing = False
        self._resources: dict[Any, Any] = {}
        self._drained = Event()
        self._on_drained = on_drained
        self._close_errors: tuple[str, ...] = ()

    def acquire(self) -> RelayGenerationLease:
        with self._lock:
            if self._retired or self._closing:
                raise RelayGenerationClosed()
            self._leases += 1
        return RelayGenerationLease(self)

    def _resource(self, key: Any, factory: Callable[[], Any]) -> Any:
        with self._lock:
            if self._closing or self._leases == 0:
                raise RelayGenerationClosed()
            if key not in self._resources:
                self._resources[key] = factory()
            return self._resources[key]

    def _release(self) -> None:
        with self._lock:
            if self._leases <= 0:
                raise RuntimeError("relay_generation_lease_underflow")
            self._leases -= 1
        self._close_if_drained()

    def retire(self) -> None:
        """Stop new acquisitions; existing work keeps its resources unchanged."""
        with self._lock:
            self._retired = True
        self._close_if_drained()

    def _close_if_drained(self) -> None:
        with self._lock:
            if (
                not self._retired
                or self._leases
                or self._closing
                or self._drained.is_set()
            ):
                return
            self._closing = True
            resources = {id(value): value for value in self._resources.values()}
        pending = set(resources)
        errors = []
        on_drained = None
        try:
            for identity, resource in resources.items():
                try:
                    close = getattr(resource, "close", None)
                    if callable(close):
                        close()
                except BaseException as error:
                    # Retain ownership, but no exception, traceback or provider
                    # strings. A later explicit retirement may retry this close.
                    errors.append(type(error).__name__)
                    if not isinstance(error, Exception):
                        raise
                else:
                    pending.remove(identity)
        finally:
            with self._lock:
                self._resources = {
                    key: value
                    for key, value in self._resources.items()
                    if id(value) in pending
                }
                self._close_errors = tuple(errors)
                self._closing = False
                if not pending:
                    on_drained, self._on_drained = self._on_drained, None
                    self._drained.set()
            if on_drained is not None:
                on_drained(self)

    def wait_drained(self, timeout: float | None = None) -> bool:
        return self._drained.wait(timeout)

    def diagnostics(self) -> dict:
        with self._lock:
            return {
                "revision": self.snapshot.revision,
                "leases": self._leases,
                "retired": self._retired,
                "drained": self._drained.is_set(),
                "resources": len(self._resources),
                "close_error_types": list(self._close_errors),
            }


class RelayGenerationManager:
    """Own current/retired generations; configuration changes do not cancel work."""

    def __init__(self, snapshot: RelayConfigSnapshot) -> None:
        self._lock = RLock()
        self._closed = False
        self._generations: set[RelayGeneration] = set()
        self._current: RelayGeneration | None = self._new(snapshot)

    def _new(self, snapshot: RelayConfigSnapshot) -> RelayGeneration:
        generation = RelayGeneration(snapshot, on_drained=self._forget)
        self._generations.add(generation)
        return generation

    def _forget(self, generation: RelayGeneration) -> None:
        with self._lock:
            self._generations.discard(generation)

    def acquire(self) -> RelayGenerationLease:
        with self._lock:
            if self._closed or self._current is None:
                raise RelayGenerationClosed()
            return self._current.acquire()

    def replace(self, snapshot: RelayConfigSnapshot) -> None:
        with self._lock:
            if self._closed or self._current is None:
                raise RelayGenerationClosed()
            if snapshot.revision <= self._current.snapshot.revision:
                raise ValueError("relay_generation_revision_must_increase")
            old = self._current
            self._current = self._new(snapshot)
        old.retire()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._current = None
            generations = tuple(self._generations)
        for generation in generations:
            generation.retire()

    def wait_drained(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                generations = tuple(self._generations)
            if not generations:
                return True
            for generation in generations:
                remaining = (
                    None if deadline is None else max(0.0, deadline - time.monotonic())
                )
                if not generation.wait_drained(remaining):
                    return False

    def diagnostics(self) -> dict:
        with self._lock:
            return {
                "closed": self._closed,
                "current_revision": self._current.snapshot.revision
                if self._current
                else None,
                "generations": [item.diagnostics() for item in self._generations],
            }


def _safe_updates(fields: Mapping) -> dict:
    if set(fields) - _SUMMARY_FIELDS:
        raise ValueError("relay_request_summary_fields_invalid")

    def check(value: Any) -> None:
        if isinstance(value, Mapping):
            if any(not isinstance(key, str) or key in _PRIVATE_FIELDS for key in value):
                raise ValueError("relay_request_summary_private_field")
            for item in value.values():
                check(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                check(item)
        elif value is not None and type(value) not in {str, bool, int, float}:
            raise ValueError("relay_request_summary_must_be_json")

    check(fields)
    try:
        return json.loads(json.dumps(dict(fields), allow_nan=False))
    except (ValueError, TypeError, OverflowError):
        raise ValueError("relay_request_summary_must_be_finite_json") from None


class RelayRequest:
    """An invocation ID and its independent cooperative cancellation event."""

    __slots__ = ("request_id", "cancel_event", "__weakref__")

    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self.cancel_event = Event()

    def cancelled(self) -> bool:
        return self.cancel_event.is_set()


DEFAULT_RETAINED_OBSERVATIONS = 128


def _validate_retention(retained_observations, retained_max_age_sec) -> None:
    if type(retained_observations) is not int or retained_observations < 1:
        raise ValueError("relay_retention_limit_invalid")
    if retained_max_age_sec is not None and (
        isinstance(retained_max_age_sec, bool)
        or not isinstance(retained_max_age_sec, (int, float))
        or not math.isfinite(retained_max_age_sec)
        or retained_max_age_sec <= 0
    ):
        raise ValueError("relay_retention_max_age_invalid")


class RelayRequestRegistry:
    """Active state, a compatibility summary and recent inference observations."""

    def __init__(
        self,
        retained_observations: int = DEFAULT_RETAINED_OBSERVATIONS,
        retained_max_age_sec: float | None = None,
    ) -> None:
        _validate_retention(retained_observations, retained_max_age_sec)
        self._lock = Lock()
        self._active: dict[str, tuple[RelayRequest, dict, float]] = {}
        self._last_completed: dict | None = None
        self._started_at = datetime.now(timezone.utc).isoformat()
        self._retained_observations = retained_observations
        self._retained_max_age_sec = retained_max_age_sec
        self._recent: deque[dict] = deque()
        self._outcomes = dict.fromkeys(OUTCOMES, 0)
        self._closed = False

    def start(
        self,
        kind: str,
        model: str,
        generation: int,
        *,
        request_id: str | None = None,
    ) -> RelayRequest:
        if not isinstance(kind, str) or not kind or not isinstance(model, str):
            raise ValueError("relay_request_identity_invalid")
        if type(generation) is not int or generation < 0:
            raise ValueError("relay_request_generation_invalid")
        request_id = request_id if request_id is not None else uuid4().hex
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("relay_request_identity_invalid")
        request = RelayRequest(request_id)
        summary = {
            "request_id": request_id,
            "kind": kind,
            "model": model,
            "generation": generation,
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            if self._closed:
                raise RuntimeError("relay_request_registry_closed")
            if request_id in self._active:
                raise ValueError("relay_request_id_duplicate")
            self._active[request_id] = (request, summary, time.monotonic())
        return request

    def update(self, request_id: str, **fields: Any) -> bool:
        fields = _safe_updates(fields)
        with self._lock:
            record = self._active.get(request_id)
            if record is None:
                return False
            record[1].update(fields)
            return True

    def finish(
        self, request_id: str, *, status: str = "completed", **fields: Any
    ) -> dict | None:
        fields = _safe_updates({"status": status, **fields})
        with self._lock:
            record = self._active.pop(request_id, None)
            if record is None:
                return None
            request, summary, started = record
            if status == "completed" and request.cancelled():
                status = "cancelled"
                fields.update(
                    status=status,
                    error_code="relay_request_cancelled",
                    terminal_reason="cancelled",
                )
            summary.update(fields)
            summary.update(
                finished_at=datetime.now(timezone.utc).isoformat(),
                elapsed_ms=max(0.0, (time.monotonic() - started) * 1000.0),
            )
            self._last_completed = summary
            if summary["kind"] in INFERENCE_KINDS and status in self._outcomes:
                self._outcomes[status] += 1
                self._recent.append(summary)
                self._prune_recent_locked()
            return deepcopy(summary)

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            record = self._active.get(request_id)
            if record is None:
                return False
            record[0].cancel_event.set()
            record[1]["status"] = "cancelling"
            return True

    def cancel_all(self) -> int:
        with self._lock:
            for request, summary, _started in self._active.values():
                request.cancel_event.set()
                summary["status"] = "cancelling"
            return len(self._active)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self.cancel_all()

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "active": [deepcopy(item[1]) for item in self._active.values()],
                "last_completed": deepcopy(self._last_completed),
            }

    def telemetry_snapshot(self) -> dict:
        with self._lock:
            observed_at = datetime.now(timezone.utc).isoformat()
            self._prune_recent_locked()
            active = [
                deepcopy(summary)
                for _, summary, _ in self._active.values()
                if summary["kind"] in INFERENCE_KINDS
            ]
            recent = deepcopy(list(reversed(self._recent)))
            outcomes = dict(self._outcomes)
        return {
            "started_at": self._started_at,
            "observed_at": observed_at,
            "active": {
                "total": len(active),
                "chat": sum(row["kind"] == "chat" for row in active),
                "embedding": sum(row["kind"] == "embedding" for row in active),
                "requests": active,
            },
            "counters": outcomes,
            "models": model_activity(active, recent),
            "recent": recent,
        }

    def clear_last_completed(self) -> None:
        with self._lock:
            self._last_completed = None

    def apply_retention(
        self, retained_observations: int, retained_max_age_sec: float | None
    ) -> None:
        _validate_retention(retained_observations, retained_max_age_sec)
        with self._lock:
            self._retained_observations = retained_observations
            self._retained_max_age_sec = retained_max_age_sec
            self._prune_recent_locked()

    def clear_recent(self) -> None:
        with self._lock:
            self._recent.clear()

    def _prune_recent_locked(self) -> None:
        max_age = self._retained_max_age_sec
        if max_age is not None:
            horizon = datetime.now(timezone.utc) - timedelta(seconds=max_age)
            while self._recent:
                stamp = self._recent[0].get("finished_at") or self._recent[0].get(
                    "started_at"
                )
                try:
                    observed = datetime.fromisoformat(stamp)
                    if observed.tzinfo is None:
                        observed = observed.replace(tzinfo=timezone.utc)
                except (TypeError, ValueError):
                    observed = None
                if observed is not None and observed < horizon:
                    self._recent.popleft()
                else:
                    break
        while len(self._recent) > self._retained_observations:
            self._recent.popleft()
