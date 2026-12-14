"""Structural completion-integrity taxonomy for chat generations.

The module is intentionally pure: it imports nothing from this project, performs
no I/O and keeps no state. A caller observes one generation attempt structurally
and asks this module which completion class that shape represents.

Two rules govern every decision here.

*   Only structural evidence is used: which channels carried data, how much
    visible text was already delivered, how many tool proposals were completed
    and validated, which terminal the provider reported, and whether the caller
    cancelled or timed out. Model text is never an input to the decision, so no
    equality, substring or regular-expression test on generated content appears
    anywhere in this path.
*   A success-shaped terminal is never sufficient on its own. A provider that
    reports a normal stop while delivering nothing usable is not reporting a
    usable completion, and an observation that carries neither a terminal nor a
    structural signal stays :attr:`GenerationIntegrity.UNKNOWN` instead of being
    promoted to success.

The taxonomy covers chat generations only. Embedding paths have their own
recovery contract and are deliberately outside this vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Optional

__all__ = [
    "GenerationIntegrity",
    "ObservationProvenance",
    "GenerationAttemptObservation",
    "GenerationIntegrityJudgement",
    "classify_generation_integrity",
    "OBSERVABLE_CLASSES",
]


class GenerationIntegrity(StrEnum):
    """One typed outcome for one chat generation attempt.

    The eleven observable classes are the ones a caller can act on.
    :attr:`UNKNOWN` is not a twelfth outcome: it records that the observation
    cannot support a decision, and it must never be read as success.
    """

    FINAL_CONTENT = "final_content"
    VALID_TOOL_CALL = "valid_tool_call"
    REASONING_ONLY = "reasoning_only"
    EMPTY_COMPLETION = "empty_completion"
    OUTPUT_BUDGET_EXHAUSTED = "output_budget_exhausted"
    INVALID_TOOL_PROPOSAL = "invalid_tool_proposal"
    TRANSPORT_INTERRUPTED = "transport_interrupted"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    RUNAWAY_REPETITION = "runaway_repetition"
    CONTENT_FILTER = "content_filter"
    UNKNOWN = "unknown"


#: The classes a caller can act on. ``unknown`` is deliberately absent.
OBSERVABLE_CLASSES: frozenset[str] = frozenset(
    value.value
    for value in GenerationIntegrity
    if value is not GenerationIntegrity.UNKNOWN
)


class ObservationProvenance(StrEnum):
    """Which evidence produced a classification.

    ``native``
        The provider's own terminal alone determines the class.
    ``library``
        This library derived the class from the structural shape of the attempt.
    ``unknown``
        Neither the terminal nor the channel shape supports a decision.
    """

    NATIVE = "native"
    LIBRARY = "library"
    UNKNOWN = "unknown"


#: Provider terminals that end a generation normally. They carry no information
#: about whether anything usable was produced, so the channel shape decides.
_NORMAL_TERMINALS = frozenset({"stop", "tool_calls"})

#: Provider terminals that report the output budget was consumed.
_LENGTH_TERMINALS = frozenset({"length", "max_tokens"})

#: Provider terminals that report the provider withheld the content.
_FILTER_TERMINALS = frozenset({"content_filter"})


@dataclass(frozen=True)
class GenerationAttemptObservation:
    """Structural facts about one generation attempt, with no model content.

    Every field is a count, a flag or a terminal identifier. Text produced by
    the model is not representable here, which is what keeps the classification
    path free of lexical evidence.
    """

    content_characters: int = 0
    reasoning_characters: int = 0
    content_event_count: int = 0
    reasoning_event_count: int = 0
    tool_proposal_count: int = 0
    valid_tool_proposal_count: int = 0
    native_finish_reason: Optional[str] = None
    transport_terminal_reason: Optional[str] = None
    terminal_event_seen: bool = False
    cancelled: bool = False
    timed_out: bool = False
    transport_interrupted: bool = False
    runaway_detected: bool = False

    def __post_init__(self) -> None:
        for name in (
            "content_characters",
            "reasoning_characters",
            "content_event_count",
            "reasoning_event_count",
            "tool_proposal_count",
            "valid_tool_proposal_count",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name}_must_be_a_non_negative_integer")
        if self.valid_tool_proposal_count > self.tool_proposal_count:
            raise ValueError("valid_tool_proposal_count_exceeds_tool_proposal_count")
        for name in (
            "terminal_event_seen",
            "cancelled",
            "timed_out",
            "transport_interrupted",
            "runaway_detected",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name}_must_be_a_boolean")
        for name in ("native_finish_reason", "transport_terminal_reason"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{name}_must_be_a_string_or_none")

    @property
    def published_content(self) -> bool:
        """Whether visible text already reached the caller.

        Once visible text is delivered, the attempt can no longer be described
        as analysis without an answer, whatever the reasoning channel contains.
        """
        return self.content_characters > 0 or self.content_event_count > 0

    @property
    def produced_reasoning(self) -> bool:
        return self.reasoning_characters > 0 or self.reasoning_event_count > 0

    @property
    def produced_tool_proposals(self) -> bool:
        return self.tool_proposal_count > 0


@dataclass(frozen=True)
class GenerationIntegrityJudgement:
    """A completion class plus the evidence that produced it."""

    classification: GenerationIntegrity
    provenance: ObservationProvenance

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "classification", GenerationIntegrity(self.classification)
        )
        object.__setattr__(self, "provenance", ObservationProvenance(self.provenance))

    @property
    def usable(self) -> bool:
        """Whether this judgement describes a usable completion."""
        return self.classification in {
            GenerationIntegrity.FINAL_CONTENT,
            GenerationIntegrity.VALID_TOOL_CALL,
        }

    def to_dict(self) -> dict[str, str]:
        return {
            "classification": self.classification.value,
            "provenance": self.provenance.value,
        }


def classify_generation_integrity(
    observation: GenerationAttemptObservation,
) -> GenerationIntegrityJudgement:
    """Classify one attempt from its structural observation alone.

    The order below is the decision, from the caller's own outcome to the shape
    of the delivered channels:

    1.  A caller-visible cancellation or timeout is the caller's outcome and
        outranks anything the provider reported.
    2.  A provider terminal that reports filtering or an exhausted output budget
        is native evidence and decides the class by itself.
    3.  The repetition detector reports a non-converging answer whether or not
        the provider reached a terminal, because its evidence is the delivered
        channel shape rather than the terminal.
    4.  Without a terminal, an interrupted transport is reported and any other
        observation stays unknown.
    5.  Otherwise the validated tool proposals and the visible channel shape
        decide.
    """
    if observation.cancelled:
        return _library(GenerationIntegrity.CANCELLED)
    if observation.timed_out:
        return _library(GenerationIntegrity.TIMEOUT)

    finish = observation.native_finish_reason or ""
    if observation.terminal_event_seen and finish in _FILTER_TERMINALS:
        return GenerationIntegrityJudgement(
            GenerationIntegrity.CONTENT_FILTER, ObservationProvenance.NATIVE
        )
    if observation.terminal_event_seen and finish in _LENGTH_TERMINALS:
        return GenerationIntegrityJudgement(
            GenerationIntegrity.OUTPUT_BUDGET_EXHAUSTED, ObservationProvenance.NATIVE
        )
    if observation.runaway_detected:
        return _library(GenerationIntegrity.RUNAWAY_REPETITION)
    if not observation.terminal_event_seen:
        if observation.transport_interrupted:
            return _library(GenerationIntegrity.TRANSPORT_INTERRUPTED)
        return GenerationIntegrityJudgement(
            GenerationIntegrity.UNKNOWN, ObservationProvenance.UNKNOWN
        )
    if finish not in _NORMAL_TERMINALS:
        # An unrecognised terminal is a typed transport failure elsewhere. It
        # never becomes a completion class here.
        return GenerationIntegrityJudgement(
            GenerationIntegrity.UNKNOWN, ObservationProvenance.UNKNOWN
        )

    if observation.produced_tool_proposals:
        if observation.valid_tool_proposal_count == 0:
            return _library(GenerationIntegrity.INVALID_TOOL_PROPOSAL)
        return _library(GenerationIntegrity.VALID_TOOL_CALL)
    if observation.published_content:
        return _library(GenerationIntegrity.FINAL_CONTENT)
    if observation.produced_reasoning:
        return _library(GenerationIntegrity.REASONING_ONLY)
    return _library(GenerationIntegrity.EMPTY_COMPLETION)


def _library(classification: GenerationIntegrity) -> GenerationIntegrityJudgement:
    return GenerationIntegrityJudgement(classification, ObservationProvenance.LIBRARY)
