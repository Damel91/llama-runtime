"""Authorized corrective recovery for one anomalous chat completion.

This module is pure: it performs no I/O, sends no request, reads no text produced
by a model and holds no cross-invocation state. A caller that has already
observed one generation attempt structurally asks one question here: may this
same invocation re-issue the same request, safely, under its one finite
correction budget?

Three rules govern every decision here.

*   Recovery is never automatic. A correction is considered only when the caller
    handed this invocation an explicit :class:`IntegrityRecoveryRequest`. Without
    one, the library behaves exactly as it did before this module existed: one
    native call, no extra attempt and nothing new to observe.
*   The budget is one, finite and shared. :class:`IntegrityCorrectionBudget` is
    the only counter an invocation owns. Corrective re-issue of an anomalous
    completion and correction of an invalid tool proposal consume the same unit,
    so adding this policy cannot double the number of generations one external
    call may produce.
*   Safety preconditions are structural and typed. The decision reads the
    observed completion class plus four facts about the attempt: whether visible
    text already reached the caller, whether the runtime reported activity on the
    tools (so effects may already exist), whether the caller cancelled, and how
    much shared budget remains.

A decision can never rewrite the request. :class:`IntegrityRecoveryDecision`
carries a class, a reason code from a closed vocabulary and two counters, so no
field of it can carry a tool choice, an inference parameter, a history entry or
anything the caller declared. Re-issue means the identical body on the same
runtime, model and tools; refusing to invent feedback is what keeps this an
inference reliability layer rather than an agent orchestrator.

This is the chat path only. Embedding paths keep their own recovery contract and
never appear in this vocabulary, and an invalid tool proposal stays the business
of ``ToolRecoveryPolicy``, which feeds the same shared budget.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

from runtime_llama.generation_integrity import GenerationIntegrity

__all__ = [
    "MAX_INTEGRITY_CORRECTIONS",
    "CORRECTABLE_CLASSES",
    "INTEGRITY_DENIAL_REASONS",
    "IntegrityRecoveryRequest",
    "IntegrityCorrectionBudget",
    "IntegrityRecoveryDecision",
    "evaluate_integrity_recovery",
]


#: The one ceiling an invocation may spend on corrections, whichever policy asks.
#: It is the existing tool-recovery ceiling, not a new budget placed beside it.
MAX_INTEGRITY_CORRECTIONS = 3

#: Classes that the same unchanged request can still repair on the same runtime.
#: Every one of them is an anomalous shape that carries no provider obligation to
#: stop: the request itself is what is re-issued, so nothing here changes an
#: inference parameter to make room for a different answer.
CORRECTABLE_CLASSES: frozenset[str] = frozenset(
    {
        GenerationIntegrity.EMPTY_COMPLETION.value,
        GenerationIntegrity.REASONING_ONLY.value,
        GenerationIntegrity.TRANSPORT_INTERRUPTED.value,
        GenerationIntegrity.TIMEOUT.value,
        GenerationIntegrity.RUNAWAY_REPETITION.value,
    }
)

#: Classes a correction must never touch. An exhausted output budget or a
#: provider filter could only be "repaired" by changing the budget or bypassing
#: the filter, and a cancellation is the caller's own decision.
_NEVER_CORRECTABLE_CLASSES: frozenset[str] = frozenset(
    {
        GenerationIntegrity.OUTPUT_BUDGET_EXHAUSTED.value,
        GenerationIntegrity.CONTENT_FILTER.value,
        GenerationIntegrity.CANCELLED.value,
    }
)

#: Owned by the declared-tool classifier, which spends the same shared budget.
_TOOL_POLICY_CLASSES: frozenset[str] = frozenset(
    {GenerationIntegrity.INVALID_TOOL_PROPOSAL.value}
)

#: Classes that already describe something the caller can use.
_USABLE_CLASSES: frozenset[str] = frozenset(
    {
        GenerationIntegrity.FINAL_CONTENT.value,
        GenerationIntegrity.VALID_TOOL_CALL.value,
    }
)

_AUTHORIZED_REASON = "correction_authorized"

#: The complete refusal vocabulary. A reason outside it is a programming error,
#: which is why :meth:`IntegrityRecoveryDecision.__post_init__` rejects it.
INTEGRITY_DENIAL_REASONS: frozenset[str] = frozenset(
    {
        "recovery_not_requested",
        "caller_cancelled",
        "content_already_published",
        "server_tool_activity_possible",
        "usable_completion_observed",
        "class_owned_by_tool_proposal_policy",
        "class_not_correctable",
        "class_not_observable",
        "shared_correction_budget_exhausted",
        "classification_out_of_vocabulary",
    }
)


@dataclass(frozen=True)
class IntegrityRecoveryRequest:
    """The caller's explicit request, with its own finite correction budget.

    Absence of this object is the default and means "do not correct anything".
    ``max_corrections`` is bounded by :data:`MAX_INTEGRITY_CORRECTIONS` so an
    opted-in caller can only narrow the shared ceiling, never raise it.
    """

    max_corrections: int = MAX_INTEGRITY_CORRECTIONS

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_corrections, bool)
            or not isinstance(self.max_corrections, int)
            or not 1 <= self.max_corrections <= MAX_INTEGRITY_CORRECTIONS
        ):
            raise ValueError(
                "integrity_recovery_max_corrections_must_be_between_1_and_"
                f"{MAX_INTEGRITY_CORRECTIONS}"
            )

    @classmethod
    def from_option(cls, option: Any) -> Optional["IntegrityRecoveryRequest"]:
        """Read one caller-supplied option without inventing a request.

        A bare boolean is refused on purpose: an opt-in that cannot state its
        budget makes the finite ceiling implicit instead of declared.
        """
        if option is None:
            return None
        if isinstance(option, IntegrityRecoveryRequest):
            return option
        if isinstance(option, bool):
            raise ValueError("integrity_recovery_requires_explicit_request")
        if isinstance(option, Mapping):
            unknown = sorted(set(option) - {"max_corrections"})
            if unknown:
                raise ValueError("integrity_recovery_request_field_unsupported")
            return cls(**dict(option))
        raise ValueError("integrity_recovery_request_type_invalid")

    def to_dict(self) -> dict[str, int]:
        return {"max_corrections": self.max_corrections}


class IntegrityCorrectionBudget:
    """The one mutable correction counter an invocation owns.

    Both the declared-tool classifier and this policy consume it, so the number
    of generations one external call may produce stays at the initial attempt
    plus :data:`MAX_INTEGRITY_CORRECTIONS` corrections. It belongs to one
    invocation and is never stored on an adapter or a session, so a failed
    recovery cannot shrink a later call's budget.
    """

    __slots__ = ("_max_corrections", "_consumed")

    def __init__(self, max_corrections: int = MAX_INTEGRITY_CORRECTIONS) -> None:
        if (
            isinstance(max_corrections, bool)
            or not isinstance(max_corrections, int)
            or not 0 <= max_corrections <= MAX_INTEGRITY_CORRECTIONS
        ):
            raise ValueError(
                "integrity_correction_budget_must_be_between_0_and_"
                f"{MAX_INTEGRITY_CORRECTIONS}"
            )
        self._max_corrections = max_corrections
        self._consumed = 0

    @property
    def max_corrections(self) -> int:
        return self._max_corrections

    @property
    def consumed(self) -> int:
        return self._consumed

    @property
    def remaining(self) -> int:
        return self._max_corrections - self._consumed

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0

    def try_consume(self) -> bool:
        """Take one unit, or refuse without side effects when none is left."""
        if self.remaining <= 0:
            return False
        self._consumed += 1
        return True

    def __repr__(self) -> str:
        return (
            f"IntegrityCorrectionBudget(consumed={self._consumed},"
            f" max_corrections={self._max_corrections})"
        )


@dataclass(frozen=True)
class IntegrityRecoveryDecision:
    """A class, a reason code and two counters. Nothing else.

    The field set is the contract: no field can hold a tool choice, an inference
    parameter, a message or any other part of a request, so a decision cannot
    smuggle a rewrite of what the caller declared.
    """

    allowed: bool
    classification: str
    reason: str
    corrections_remaining: int = 0
    corrections_max: int = MAX_INTEGRITY_CORRECTIONS

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "classification", GenerationIntegrity(self.classification).value
        )
        if type(self.allowed) is not bool:
            raise ValueError("integrity_recovery_allowed_must_be_boolean")
        known = INTEGRITY_DENIAL_REASONS | {_AUTHORIZED_REASON}
        if self.reason not in known:
            raise ValueError("integrity_recovery_reason_not_in_vocabulary")
        if self.allowed != (self.reason == _AUTHORIZED_REASON):
            raise ValueError("integrity_recovery_reason_does_not_match_outcome")
        for name in ("corrections_remaining", "corrections_max"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name}_must_be_a_non_negative_integer")
        if self.corrections_remaining > self.corrections_max:
            raise ValueError("integrity_recovery_remaining_exceeds_maximum")

    @property
    def denied(self) -> bool:
        return not self.allowed

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "classification": self.classification,
            "reason": self.reason,
            "corrections_remaining": self.corrections_remaining,
            "corrections_max": self.corrections_max,
        }


def _refusal(
    classification: str,
    reason: str,
    remaining: int,
    maximum: int,
) -> IntegrityRecoveryDecision:
    return IntegrityRecoveryDecision(
        allowed=False,
        classification=classification,
        reason=reason,
        corrections_remaining=remaining,
        corrections_max=maximum,
    )


def evaluate_integrity_recovery(
    classification: str,
    *,
    requested: Optional[IntegrityRecoveryRequest] = None,
    published_content: bool = False,
    server_tool_activity: bool = False,
    cancelled: bool = False,
    budget_remaining: int = 0,
) -> IntegrityRecoveryDecision:
    """Decide whether the same unchanged request may be re-issued once more.

    The order below is the decision, from the caller's own outcome to the shape
    of the observed completion:

    1.  A caller cancellation is the caller's decision and outranks everything.
    2.  Visible text already delivered cannot be taken back, so an attempt that
        published anything is never corrected: a re-issue would repeat or
        contradict text the caller already has.
    3.  Runtime activity on the tools means effects may already exist. This is
        the same fatal precondition the declared-tool classifier uses.
    4.  A usable completion needs no correction, and an invalid tool proposal
        belongs to the declared-tool classifier that shares this budget.
    5.  A class outside :data:`CORRECTABLE_CLASSES` is refused by name, so an
        exhausted output budget, a provider filter or an unobservable shape is
        never quietly retried.
    6.  Only then does the shared budget decide, and it can only say no.
    """
    if (
        isinstance(budget_remaining, bool)
        or not isinstance(budget_remaining, int)
        or budget_remaining < 0
    ):
        raise ValueError("integrity_recovery_budget_remaining_must_be_non_negative")
    preconditions = (
        published_content,
        server_tool_activity,
        cancelled,
    )
    if not all(isinstance(value, bool) for value in preconditions):
        raise ValueError("integrity_recovery_preconditions_must_be_boolean")
    try:
        classification = GenerationIntegrity(classification).value
    except ValueError:
        return _refusal(
            GenerationIntegrity.UNKNOWN.value,
            "classification_out_of_vocabulary",
            budget_remaining,
            MAX_INTEGRITY_CORRECTIONS,
        )
    maximum = (
        requested.max_corrections
        if requested is not None
        else MAX_INTEGRITY_CORRECTIONS
    )
    if cancelled:
        return _refusal(classification, "caller_cancelled", budget_remaining, maximum)
    if published_content:
        return _refusal(
            classification, "content_already_published", budget_remaining, maximum
        )
    if server_tool_activity:
        return _refusal(
            classification,
            "server_tool_activity_possible",
            budget_remaining,
            maximum,
        )
    if requested is None:
        return _refusal(
            classification, "recovery_not_requested", budget_remaining, maximum
        )
    if classification in _USABLE_CLASSES:
        return _refusal(
            classification, "usable_completion_observed", budget_remaining, maximum
        )
    if classification in _TOOL_POLICY_CLASSES:
        return _refusal(
            classification,
            "class_owned_by_tool_proposal_policy",
            budget_remaining,
            maximum,
        )
    if classification in _NEVER_CORRECTABLE_CLASSES:
        return _refusal(
            classification, "class_not_correctable", budget_remaining, maximum
        )
    if classification not in CORRECTABLE_CLASSES:
        # ``unknown`` is the only class left: no terminal and no structural
        # signal. Absence of evidence is never promoted to a retry.
        return _refusal(
            classification, "class_not_observable", budget_remaining, maximum
        )
    if budget_remaining <= 0:
        return _refusal(
            classification,
            "shared_correction_budget_exhausted",
            budget_remaining,
            maximum,
        )
    return IntegrityRecoveryDecision(
        allowed=True,
        classification=classification,
        reason=_AUTHORIZED_REASON,
        corrections_remaining=budget_remaining,
        corrections_max=maximum,
    )
