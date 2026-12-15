"""Opt-in structural analysis of the history a caller is about to send.

The module is intentionally pure: it performs no I/O, keeps no state and holds no
reference to an adapter. A caller that explicitly asks for it receives a report
about the history it already owns. Nothing here returns a modified history, and
no code path in this module can produce one.

Two limits govern every decision here, and both are deliberate.

*   Only structural evidence is used: which channels of a stored turn carry data,
    how many characters each carries, how many tool proposals are present and
    whether the caller stored the provider's terminal. Model text is never an
    input to a decision, so no equality, substring or regular-expression test on
    generated content appears anywhere in this path.
*   A stored history turn is not a generation attempt. The completion taxonomy of
    :mod:`runtime_llama.generation_integrity` decides a class from the terminal
    plus the channel shape, and a client that keeps only ``role`` and ``content``
    kept neither. Such a turn is therefore reported with
    :attr:`GenerationIntegrity.UNKNOWN` as its class, together with the channel
    shape the taxonomy uses after a normal terminal. ``unknown`` here records
    missing evidence; it must never be read as a usable turn, and it must never
    be read as an anomalous turn either.

The exclusion policies that would act on this analysis are declared and refused
rather than implemented. On the evidence collected on 2026-12-14 (see
``FIND-000014``) four reasoning-only terminations appeared in roughly 17,900
assistant messages, and in three of those four cases the preceding forty turns
contained no reasoning-only turn at all, so the assumed predictor is not
confirmed and a destructive exclusion would delete legitimate turns. The refusal
is an engineering conclusion about the current evidence, not a permanent rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from runtime_llama.generation_integrity import (
    GenerationAttemptObservation,
    GenerationIntegrity,
    classify_generation_integrity,
)

__all__ = [
    "HISTORY_ANALYSIS_POLICY",
    "WITHHELD_POLICIES",
    "HISTORY_POLICY_REFUSAL",
    "MAX_HISTORY_DETAIL_TURNS",
    "DEFAULT_HISTORY_DETAIL_TURNS",
    "SERIALIZED_MESSAGE_FIELDS",
    "SERIALIZABLE_MESSAGE_ROLES",
    "MESSAGE_ROLE_ALIASES",
    "HistoryNormalizationError",
    "HistoryNormalizationRequest",
    "HistoryTurnFacts",
    "HistoryNormalizationReport",
    "analyze_chat_history",
]

#: The only policy admitted on the current evidence: describe, do not transform.
HISTORY_ANALYSIS_POLICY = "structural_report"

#: Policies this library names so a caller can ask for them and receive a
#: refusal. They are not implemented anywhere in this package.
WITHHELD_POLICIES: frozenset[str] = frozenset(
    {"exclude_reasoning_only", "compact_older_turns"}
)

#: The closed reason a withheld policy is refused. It names the evidence gate.
HISTORY_POLICY_REFUSAL = "history_policy_not_admitted"

#: The report describes turns; it never carries model or caller text, so the
#: bound is about how many turns are described, not about payload size.
MAX_HISTORY_DETAIL_TURNS = 1024
DEFAULT_HISTORY_DETAIL_TURNS = 64

#: The attributes an object message keeps when this library serializes a chat
#: history. This is the allow-list the llama adapter uses, published here so the
#: analysis can name what will not reach the runtime instead of guessing.
SERIALIZED_MESSAGE_FIELDS: tuple[str, ...] = (
    "name",
    "tool_calls",
    "tool_call_id",
    "function_call",
    "reasoning_content",
)

#: Roles this library's chat serialization accepts.
SERIALIZABLE_MESSAGE_ROLES: frozenset[str] = frozenset(
    {"system", "developer", "user", "assistant", "tool"}
)

#: Common framework aliases, applied before the role is checked.
MESSAGE_ROLE_ALIASES: Mapping[str, str] = {"human": "user", "ai": "assistant"}

_REQUEST_FIELDS = ("policy", "detail_limit")


class HistoryNormalizationError(ValueError):
    """The caller's history-analysis request is not admissible.

    The message is always one closed reason code, never caller or model text, so
    the exception is safe in automatic logging. ``details`` carries only closed
    identifiers such as the requested policy name.
    """

    def __init__(self, code: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.details: dict[str, Any] = dict(details or {})


@dataclass(frozen=True)
class HistoryNormalizationRequest:
    """An explicit, finite request to analyze the outgoing chat history.

    A bare :data:`True` is refused: it declares no policy and no scope, so it
    cannot say which analysis was authorized. This mirrors
    :class:`runtime_llama.integrity_recovery.IntegrityRecoveryRequest`, which
    refuses a bare boolean for the same reason.
    """

    policy: str = HISTORY_ANALYSIS_POLICY
    detail_limit: int = DEFAULT_HISTORY_DETAIL_TURNS

    def __post_init__(self) -> None:
        if not isinstance(self.policy, str) or self.policy not in {
            HISTORY_ANALYSIS_POLICY,
            *WITHHELD_POLICIES,
        }:
            raise HistoryNormalizationError(
                "history_policy_unknown",
                details={"policy": _safe_token(self.policy)},
            )
        if self.policy in WITHHELD_POLICIES:
            raise HistoryNormalizationError(
                HISTORY_POLICY_REFUSAL,
                details={
                    "policy": self.policy,
                    "reason": "evidence_does_not_separate_anomalous_turns",
                },
            )
        if isinstance(self.detail_limit, bool) or not isinstance(
            self.detail_limit, int
        ):
            raise HistoryNormalizationError("history_detail_limit_must_be_an_integer")
        if not 1 <= self.detail_limit <= MAX_HISTORY_DETAIL_TURNS:
            raise HistoryNormalizationError(
                "history_detail_limit_out_of_range",
                details={"maximum": MAX_HISTORY_DETAIL_TURNS},
            )

    @classmethod
    def from_option(cls, option: Any) -> "HistoryNormalizationRequest | None":
        """Read the public option shape, refusing anything that is not explicit.

        ``None`` means the caller asked for nothing, which is the default and
        leaves the request path exactly as it was.
        """
        if option is None:
            return None
        if isinstance(option, cls):
            return option
        if isinstance(option, Mapping):
            unknown = sorted(set(option) - set(_REQUEST_FIELDS))
            if unknown:
                raise HistoryNormalizationError(
                    "history_normalization_unknown_field",
                    details={"fields": [str(name) for name in unknown]},
                )
            payload = dict(option)
            if "policy" not in payload:
                raise HistoryNormalizationError("history_normalization_policy_required")
            return cls(**payload)
        # A bare boolean, a bare policy name and any other object declare no
        # finite scope, so they are refused instead of being guessed at.
        raise HistoryNormalizationError(
            "history_normalization_must_be_explicit",
            details={"received": type(option).__name__},
        )

    def to_dict(self) -> dict[str, Any]:
        return {"policy": self.policy, "detail_limit": self.detail_limit}


@dataclass(frozen=True)
class HistoryTurnFacts:
    """Structural facts about one assistant turn, with no text from anyone.

    ``classification`` is the completion taxonomy value the stored evidence
    supports, and is :attr:`GenerationIntegrity.UNKNOWN` whenever the caller did
    not store a terminal. ``shape`` is the channel shape the taxonomy uses after
    a normal terminal, so a caller can see *why* the class is unknown: a turn
    whose shape is ``reasoning_only`` has a reasoning channel and no visible
    content, whatever ended it.
    """

    index: int
    role: str
    shape: str
    classification: str
    provenance: str
    content_characters: int
    reasoning_characters: int
    tool_proposal_count: int
    valid_tool_proposal_count: int
    terminal_observed: bool
    dropped_fields: tuple[str, ...]
    anomalous_candidate: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "role": self.role,
            "shape": self.shape,
            "classification": self.classification,
            "provenance": self.provenance,
            "content_characters": self.content_characters,
            "reasoning_characters": self.reasoning_characters,
            "tool_proposal_count": self.tool_proposal_count,
            "valid_tool_proposal_count": self.valid_tool_proposal_count,
            "terminal_observed": self.terminal_observed,
            "dropped_fields": list(self.dropped_fields),
            "anomalous_candidate": self.anomalous_candidate,
        }


@dataclass(frozen=True)
class HistoryNormalizationReport:
    """What the outgoing history structurally contains, and what is withheld.

    Every field is a count, an index, a role name, a closed class name or a field
    name. There is no field that can hold model output or caller text.
    """

    policy: str
    outcome: str
    reason: str
    message_count: int
    role_counts: Mapping[str, int]
    assistant_turn_count: int
    shape_counts: Mapping[str, int]
    anomalous_candidate_count: int
    anomalous_candidate_indices: tuple[int, ...]
    turns: tuple[HistoryTurnFacts, ...]
    dropped_field_names: tuple[str, ...]
    details_truncated: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "role_counts", dict(self.role_counts))
        object.__setattr__(self, "shape_counts", dict(self.shape_counts))
        object.__setattr__(
            self, "anomalous_candidate_indices", tuple(self.anomalous_candidate_indices)
        )
        object.__setattr__(self, "turns", tuple(self.turns))
        object.__setattr__(self, "dropped_field_names", tuple(self.dropped_field_names))

    @property
    def analyzed(self) -> bool:
        return self.outcome == "observed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "outcome": self.outcome,
            "reason": self.reason,
            "message_count": self.message_count,
            "role_counts": dict(self.role_counts),
            "assistant_turn_count": self.assistant_turn_count,
            "shape_counts": dict(self.shape_counts),
            "anomalous_candidate_count": self.anomalous_candidate_count,
            "anomalous_candidate_indices": list(self.anomalous_candidate_indices),
            "turns": [turn.to_dict() for turn in self.turns],
            "dropped_field_names": list(self.dropped_field_names),
            "details_truncated": self.details_truncated,
        }


def analyze_chat_history(
    messages: Any,
    request: HistoryNormalizationRequest | None = None,
) -> HistoryNormalizationReport:
    """Describe the history a caller is about to send, without changing it.

    The analysis never raises for a history it cannot read: an unreadable history
    produces :attr:`HistoryNormalizationReport.outcome` ``"unknown"`` with a
    closed reason, and the generation proceeds to its own normal validation. That
    keeps an opt-in observation from breaking a call that would otherwise have
    worked.
    """
    policy = request.policy if request is not None else HISTORY_ANALYSIS_POLICY
    limit = (
        request.detail_limit if request is not None else DEFAULT_HISTORY_DETAIL_TURNS
    )
    if isinstance(messages, str):
        # The serialization of a plain string is one user message; the analysis
        # describes that same projection.
        sequence: Sequence[Any] = [{"role": "user", "content": messages}]
    elif isinstance(messages, (bytes, bytearray)):
        return _unreadable(policy, "history_history_not_a_sequence")
    elif isinstance(messages, Sequence):
        sequence = messages  # type: ignore[assignment]
    else:
        return _unreadable(policy, "history_history_not_a_sequence")

    try:
        facts = [_turn_facts(index, message) for index, message in enumerate(sequence)]
    except Exception:  # noqa: BLE001 - an analysis must never break the call
        return _unreadable(policy, "history_turns_not_analyzable")

    role_counts: dict[str, int] = {}
    shape_counts: dict[str, int] = {}
    dropped: set[str] = set()
    candidates: list[int] = []
    assistant_turns = 0
    for fact in facts:
        role_counts[fact.role] = role_counts.get(fact.role, 0) + 1
        if fact.role == "assistant":
            assistant_turns += 1
            shape_counts[fact.shape] = shape_counts.get(fact.shape, 0) + 1
        dropped.update(fact.dropped_fields)
        if fact.anomalous_candidate:
            candidates.append(fact.index)

    detailed = facts[: max(0, limit)]
    return HistoryNormalizationReport(
        policy=policy,
        outcome="observed",
        reason="",
        message_count=len(facts),
        role_counts=role_counts,
        assistant_turn_count=assistant_turns,
        shape_counts=shape_counts,
        anomalous_candidate_count=len(candidates),
        anomalous_candidate_indices=tuple(candidates),
        turns=tuple(detailed),
        dropped_field_names=tuple(sorted(dropped)),
        details_truncated=len(facts) > len(detailed),
    )


def _unreadable(policy: str, reason: str) -> HistoryNormalizationReport:
    """An explicit "nothing was observed", never an exception and never a guess."""
    return HistoryNormalizationReport(
        policy=policy,
        outcome="unknown",
        reason=reason,
        message_count=0,
        role_counts={},
        assistant_turn_count=0,
        shape_counts={},
        anomalous_candidate_count=0,
        anomalous_candidate_indices=(),
        turns=(),
        dropped_field_names=(),
        details_truncated=False,
    )


def _turn_facts(index: int, message: Any) -> HistoryTurnFacts:
    role = _role_of(message)
    content = _channel_value(message, "content")
    reasoning = _channel_value(message, "reasoning_content")
    characters, content_events = _channel_measure(content)
    reasoning_characters, reasoning_events = _channel_measure(reasoning)
    proposals, valid_proposals = _tool_proposals(message)
    terminal = _terminal_of(message)
    dropped = _dropped_fields(message)

    observation = GenerationAttemptObservation(
        content_characters=characters,
        reasoning_characters=reasoning_characters,
        content_event_count=content_events,
        reasoning_event_count=reasoning_events,
        tool_proposal_count=proposals,
        valid_tool_proposal_count=valid_proposals,
        native_finish_reason=terminal,
        terminal_event_seen=terminal is not None,
    )
    judgement = classify_generation_integrity(observation)
    shape = _shape_of(observation)
    # Only an assistant turn the taxonomy cannot classify, whose channels carry
    # nothing usable, is a candidate for a future policy: the policy under
    # discussion excludes assistant turns, and a provider terminal that reports a
    # filtered or truncated answer already names its own cause.
    candidate = role == "assistant" and (
        judgement.classification is GenerationIntegrity.UNKNOWN
        and shape
        in {
            GenerationIntegrity.REASONING_ONLY.value,
            GenerationIntegrity.EMPTY_COMPLETION.value,
        }
    )
    return HistoryTurnFacts(
        index=index,
        role=role,
        shape=shape,
        classification=judgement.classification.value,
        provenance=judgement.provenance.value,
        content_characters=characters,
        reasoning_characters=reasoning_characters,
        tool_proposal_count=proposals,
        valid_tool_proposal_count=valid_proposals,
        terminal_observed=terminal is not None,
        dropped_fields=dropped,
        anomalous_candidate=candidate,
    )


def _shape_of(observation: GenerationAttemptObservation) -> str:
    """The channel shape, using the taxonomy's own names for the same shapes.

    This is the decision the classifier reaches once a normal terminal is known,
    applied to the channels a stored turn actually carries. It is deliberately
    not a completion class: a stored turn without a terminal keeps
    ``classification`` unknown.
    """
    if observation.produced_tool_proposals:
        if observation.valid_tool_proposal_count == 0:
            return GenerationIntegrity.INVALID_TOOL_PROPOSAL.value
        return GenerationIntegrity.VALID_TOOL_CALL.value
    if observation.published_content:
        return GenerationIntegrity.FINAL_CONTENT.value
    if observation.produced_reasoning:
        return GenerationIntegrity.REASONING_ONLY.value
    return GenerationIntegrity.EMPTY_COMPLETION.value


def _role_of(message: Any) -> str:
    if isinstance(message, Mapping):
        raw = message.get("role")
    else:
        raw = getattr(message, "role", None) or getattr(message, "type", None)
    role = str(raw or "").strip().lower()
    return MESSAGE_ROLE_ALIASES.get(role, role) or "unknown"


def _channel_value(message: Any, field: str) -> Any:
    if isinstance(message, Mapping):
        return message.get(field)
    value = getattr(message, field, None)
    if value is not None:
        return value
    additional = getattr(message, "additional_kwargs", None)
    if isinstance(additional, Mapping):
        return additional.get(field)
    return None


def _channel_measure(value: Any) -> tuple[int, int]:
    """Count characters, or count one structural event for a non-text channel.

    A list of content parts is not text this library may measure, so it is
    reported as one event with zero characters: enough to know the channel
    carried data, without turning its content into an input.
    """
    if value is None:
        return 0, 0
    if isinstance(value, str):
        return len(value), 1 if value else 0
    if isinstance(value, (bytes, bytearray)):
        return len(value), 1 if value else 0
    if isinstance(value, (Mapping, Sequence)):
        return 0, 1 if len(value) else 0
    return 0, 1


def _tool_proposals(message: Any) -> tuple[int, int]:
    calls = _channel_value(message, "tool_calls")
    total = 0
    valid = 0
    if isinstance(calls, (str, bytes, bytearray)):
        total = 1
        valid = 0
    elif isinstance(calls, (Mapping, Sequence)):
        entries = [calls] if isinstance(calls, Mapping) else list(calls)
        total = len(entries)
        valid = sum(1 for entry in entries if _tool_call_is_complete(entry))
    legacy = _channel_value(message, "function_call")
    if legacy is not None:
        total += 1
        if isinstance(legacy, Mapping) and _text(legacy.get("name")):
            valid += 1
    return total, valid


def _tool_call_is_complete(entry: Any) -> bool:
    if not isinstance(entry, Mapping):
        return False
    if not _text(entry.get("id")):
        return False
    function = entry.get("function")
    return isinstance(function, Mapping) and _text(function.get("name"))


def _terminal_of(message: Any) -> str | None:
    value = _channel_value(message, "finish_reason")
    if isinstance(value, str) and value:
        return value
    return None


def _dropped_fields(message: Any) -> tuple[str, ...]:
    """Which attributes this library's chat serialization will not send.

    A mapping keeps every key it carries. An object keeps only the published
    allow-list, so its remaining public attributes are named here: the caller
    learns what the runtime will never see, instead of discovering it silently.
    """
    if isinstance(message, Mapping):
        return ()
    known = set(SERIALIZED_MESSAGE_FIELDS) | {
        "role",
        "content",
        "type",
        "additional_kwargs",
        "finish_reason",
    }
    dropped: set[str] = set()
    for name in dir(message):
        if name.startswith("_") or name in known:
            continue
        try:
            present = getattr(message, name)
        except Exception:  # noqa: BLE001 - a descriptor that refuses to answer is not a field
            continue
        if callable(present):
            continue
        dropped.add(name)
    return tuple(sorted(dropped))


def _text(value: Any) -> str:
    return value if isinstance(value, str) and value else ""


def _safe_token(value: Any) -> str:
    """Keep a refused policy name as a bounded token, never as free text."""
    if isinstance(value, str):
        return value[:64]
    return type(value).__name__
