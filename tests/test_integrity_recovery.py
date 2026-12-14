"""Authorized corrective recovery of anomalous chat completions.

Every case here runs against a local scripted transport with synthetic content.
No request reaches a real runtime, no model is loaded and no operator archive is
read. The live qualification of this path is a separate, opt-in probe
(``probes/qualify_integrity_recovery.py``) and stays separate from these
deterministic facts.
"""

from __future__ import annotations

import ast
from collections import deque
from copy import deepcopy
import importlib.util
import inspect
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
from threading import Lock, Thread
from types import SimpleNamespace

import pytest

import runtime_llama.adapters.embedding as embedding_adapter
import runtime_llama.embedding_recovery as embedding_recovery
from runtime_llama.adapters.llama import LlamaCppAdapter
from runtime_llama.contracts import BaseLLMAdapter
from runtime_llama.errors import (
    LLMBackendError,
    LLMCancelledError,
    LLMIntegrityRecoveryError,
    LLMTimeoutError,
    LLMToolRecoveryError,
)
from runtime_llama.integrity_recovery import (
    MAX_INTEGRITY_CORRECTIONS,
    CORRECTABLE_CLASSES,
    INTEGRITY_DENIAL_REASONS,
    IntegrityCorrectionBudget,
    IntegrityRecoveryDecision,
    IntegrityRecoveryRequest,
    evaluate_integrity_recovery,
)
from runtime_llama.usage import LLMToolRecoveryReport
from test_generation import _chunk  # existing scripted-transport harness

PRIVATE_REASONING = "SYNTHETIC-PRIVATE-REASONING-NEVER-PUBLISHED"
PRIVATE_PARTIAL = "SYNTHETIC-PARTIAL-NEVER-REPUBLISHED"
ANSWER = "SYNTHETIC-USABLE-ANSWER"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "synthetic_echo",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        },
    }
]

EMPTY_COMPLETION = [_chunk(finish="stop")]
REASONING_ONLY = [_chunk(reasoning=PRIVATE_REASONING), _chunk(finish="stop")]
FINAL_CONTENT = [_chunk(content=ANSWER), _chunk(finish="stop")]
OUTPUT_BUDGET = [_chunk(content=PRIVATE_PARTIAL), _chunk(finish="length")]


class SequenceClient:
    """Scripted native responses, one list per generation attempt."""

    def __init__(self, attempts):
        self.attempts = deque(attempts)
        self.calls = []
        self.lock = Lock()
        self.streams_closed = 0
        self.client_closed = False

    def chat_completion(
        self, messages, model=None, stream=False, cancel=None, *, timeout=None, **kwargs
    ):
        with self.lock:
            payloads = self.attempts.popleft()
            self.calls.append(
                {
                    "messages": deepcopy(messages),
                    "model": model,
                    "kwargs": deepcopy(kwargs),
                }
            )

        def events():
            try:
                for payload in payloads:
                    if isinstance(payload, BaseException):
                        raise payload
                    if payload is not None:
                        yield deepcopy(payload)
            finally:
                with self.lock:
                    self.streams_closed += 1

        return events()

    def close(self):
        self.client_closed = True


def rejected_proposal():
    """A native rejection of a proposal: the declared-tool policy owns this one."""
    return [
        _chunk(content="<tool_call><function=synthetic_echo></tool_call>"),
        _chunk(finish="stop"),
        {
            "choices": [],
            "strata_rejected_tool_calls": [
                {"name": "synthetic_echo", "reason": "undeclared"}
            ],
        },
    ]


def run_stream(adapter, messages, **kwargs):
    """Collect a stream up to the first failure so escapes are visible."""

    events = []
    error = None
    try:
        for event in adapter.stream_with_metadata(messages, **kwargs):
            events.append(event)
    except BaseException as failure:  # recorded, then asserted by the caller
        error = failure
    return events, error


# --------------------------------------------------------------------------
# The policy itself: classes, preconditions and the one shared budget.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "classification",
    ["output_budget_exhausted", "content_filter", "cancelled"],
)
def test_never_correctable_classes_are_refused_by_name(classification):
    """An exhausted bound, a filter and a cancellation are never retried.

    Correcting the first would mean raising the caller's own output budget, the
    second would mean bypassing the provider's filter, and the third is the
    caller's decision. Each refusal is a typed reason from the closed vocabulary
    rather than a silent retry.
    """
    decision = evaluate_integrity_recovery(
        classification,
        requested=IntegrityRecoveryRequest(),
        published_content=False,
        server_tool_activity=False,
        cancelled=False,
        budget_remaining=MAX_INTEGRITY_CORRECTIONS,
    )
    assert decision.allowed is False
    assert decision.classification == classification
    assert decision.reason == "class_not_correctable"
    assert decision.reason in INTEGRITY_DENIAL_REASONS


@pytest.mark.parametrize(
    "classification",
    sorted(CORRECTABLE_CLASSES),
)
def test_runtime_tool_activity_always_refuses_correction(classification):
    """Reported activity on the tools means effects may already exist."""
    decision = evaluate_integrity_recovery(
        classification,
        requested=IntegrityRecoveryRequest(),
        published_content=False,
        server_tool_activity=True,
        cancelled=False,
        budget_remaining=MAX_INTEGRITY_CORRECTIONS,
    )
    assert decision.allowed is False
    assert decision.reason == "server_tool_activity_possible"


def test_decision_cannot_carry_any_request_mutation():
    """A decision is a class, a reason code and two counters. Nothing else.

    A corrective re-issue means the identical body goes out again, so no field of
    a decision may be able to hold a tool choice, an inference parameter or a
    history entry. The field set and the exported keys are asserted directly, and
    no field may be a container that could smuggle a request through.
    """
    decision = evaluate_integrity_recovery(
        "empty_completion",
        requested=IntegrityRecoveryRequest(),
        published_content=False,
        server_tool_activity=False,
        cancelled=False,
        budget_remaining=2,
    )
    assert set(IntegrityRecoveryDecision.__dataclass_fields__) == {
        "allowed",
        "classification",
        "reason",
        "corrections_remaining",
        "corrections_max",
    }
    assert decision.to_dict() == {
        "allowed": True,
        "classification": "empty_completion",
        "reason": "correction_authorized",
        "corrections_remaining": 2,
        "corrections_max": MAX_INTEGRITY_CORRECTIONS,
    }
    for name, field in IntegrityRecoveryDecision.__dataclass_fields__.items():
        assert field.type in {"bool", "str", "int"}, name
    assert "tool_choice" not in json.dumps(decision.to_dict())

    with pytest.raises(ValueError, match="reason_not_in_vocabulary"):
        IntegrityRecoveryDecision(
            allowed=True,
            classification="empty_completion",
            reason="try_a_higher_temperature",
        )


def test_policy_reads_no_lexical_evidence_and_no_request():
    """The policy is pure: structural classes in, one decision out.

    It imports neither regular expressions nor HTTP nor this project's transport,
    so it cannot read model prose or send a request, and no second model is asked
    to judge an answer.
    """
    tree = ast.parse(inspect.getsource(inspect.getmodule(evaluate_integrity_recovery)))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    project = {name for name in imported if name.startswith("runtime_llama")}
    assert project == {"runtime_llama.generation_integrity"}, sorted(project)
    assert imported <= {
        "__future__",
        "collections.abc",
        "dataclasses",
        "typing",
        "runtime_llama.generation_integrity",
    }, sorted(imported)
    for forbidden in ("re", "json", "http", "requests", "urllib", "openai"):
        assert forbidden not in imported

    parameters = inspect.signature(evaluate_integrity_recovery).parameters
    assert list(parameters) == [
        "classification",
        "requested",
        "published_content",
        "server_tool_activity",
        "cancelled",
        "budget_remaining",
    ]
    assert all(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY
        for name, parameter in parameters.items()
        if name != "classification"
    )


@pytest.mark.parametrize("budget", [0, 4, -1, True, "2", 1.0, None])
def test_requested_budget_is_explicit_and_finite(budget):
    """A request that cannot state a finite budget inside the ceiling is refused."""
    with pytest.raises(ValueError, match="between_1_and_3"):
        IntegrityRecoveryRequest(max_corrections=budget)


@pytest.mark.parametrize("budget", [1, 2, 3])
def test_requested_budget_inside_the_ceiling_is_kept(budget):
    assert IntegrityRecoveryRequest(max_corrections=budget).max_corrections == budget
    assert IntegrityRecoveryRequest().max_corrections == MAX_INTEGRITY_CORRECTIONS


def test_opt_in_must_be_a_request_and_not_a_bare_boolean():
    assert IntegrityRecoveryRequest.from_option(None) is None
    request = IntegrityRecoveryRequest(max_corrections=1)
    assert IntegrityRecoveryRequest.from_option(request) is request
    assert IntegrityRecoveryRequest.from_option({"max_corrections": 2}) == (
        IntegrityRecoveryRequest(max_corrections=2)
    )
    with pytest.raises(ValueError, match="requires_explicit_request"):
        IntegrityRecoveryRequest.from_option(True)
    with pytest.raises(ValueError, match="request_field_unsupported"):
        IntegrityRecoveryRequest.from_option({"temperature": 0})
    with pytest.raises(ValueError, match="request_type_invalid"):
        IntegrityRecoveryRequest.from_option("yes")


def test_budget_counter_is_single_finite_and_side_effect_free_when_empty():
    budget = IntegrityCorrectionBudget(2)
    assert (budget.consumed, budget.remaining, budget.exhausted) == (0, 2, False)
    assert budget.try_consume() is True
    assert budget.try_consume() is True
    assert budget.try_consume() is False
    assert (budget.consumed, budget.remaining, budget.exhausted) == (2, 0, True)
    assert "empty_completion" not in repr(budget)
    for invalid in (-1, 4, True, "2"):
        with pytest.raises(ValueError, match="correction_budget"):
            IntegrityCorrectionBudget(invalid)


@pytest.mark.parametrize(
    ("classification", "reason"),
    [
        ("unknown", "class_not_observable"),
        ("not_a_class_at_all", "classification_out_of_vocabulary"),
    ],
)
def test_absence_of_evidence_is_never_promoted_to_a_correction(classification, reason):
    decision = evaluate_integrity_recovery(
        classification,
        requested=IntegrityRecoveryRequest(),
        budget_remaining=MAX_INTEGRITY_CORRECTIONS,
    )
    assert decision.allowed is False
    assert decision.reason == reason


def test_invalid_tool_proposal_stays_with_the_declared_tool_policy():
    """The tool classifier owns this class and spends the same budget."""
    decision = evaluate_integrity_recovery(
        "invalid_tool_proposal",
        requested=IntegrityRecoveryRequest(),
        budget_remaining=MAX_INTEGRITY_CORRECTIONS,
    )
    assert decision.allowed is False
    assert decision.reason == "class_owned_by_tool_proposal_policy"


def test_unrequested_invocation_is_never_corrected():
    decision = evaluate_integrity_recovery(
        "empty_completion", budget_remaining=MAX_INTEGRITY_CORRECTIONS
    )
    assert decision.allowed is False
    assert decision.reason == "recovery_not_requested"


# --------------------------------------------------------------------------
# The shared attempt coordinator in the chat path.
# --------------------------------------------------------------------------


def test_no_opt_in_stays_one_call_with_nothing_new_to_observe():
    """A caller who does not ask for recovery sees exactly today's library."""
    client = SequenceClient([FINAL_CONTENT])
    adapter = LlamaCppAdapter(model="shared", client=client)
    result = adapter.generate_with_metadata("fixture")
    assert len(client.calls) == 1
    assert result.text == ANSWER
    assert result.tool_recovery is None

    client = SequenceClient([FINAL_CONTENT])
    adapter = LlamaCppAdapter(model="shared", client=client)
    events, error = run_stream(adapter, "fixture")
    assert error is None and len(client.calls) == 1
    assert all(event.tool_recovery is None for event in events)


def test_empty_completion_is_reissued_byte_identically_when_authorized():
    client = SequenceClient([EMPTY_COMPLETION, FINAL_CONTENT])
    adapter = LlamaCppAdapter(model="shared", client=client)
    result = adapter.generate_with_metadata(
        "fixture", integrity_recovery=IntegrityRecoveryRequest()
    )
    assert result.text == ANSWER
    assert len(client.calls) == client.streams_closed == 2
    assert client.calls[0] == client.calls[1]
    attempts = result.tool_recovery.attempts
    assert [(item.index, item.outcome) for item in attempts] == [
        (0, "integrity_anomalous"),
        (1, "accepted"),
    ]
    assert result.tool_recovery.corrections_used == 1
    assert result.integrity.classification == "final_content"


def test_reasoning_only_attempt_is_discarded_whole_before_correction():
    client = SequenceClient([REASONING_ONLY, FINAL_CONTENT])
    adapter = LlamaCppAdapter(model="shared", client=client)
    events, error = run_stream(
        adapter,
        "fixture",
        integrity_recovery=IntegrityRecoveryRequest(),
    )
    assert error is None
    assert len(client.calls) == 2
    assert "".join(event.text for event in events if event.kind == "content") == ANSWER
    assert [event.kind for event in events].count("tool_recovery") == 1
    assert events[0].data == {"next_attempt": 1}
    # The discarded attempt is recorded, the correction itself is still in
    # flight, so the ledger reports no completed correction yet.
    assert events[0].tool_recovery.corrections_used == 0
    assert events[0].tool_recovery.attempts[0].outcome == "integrity_anomalous"
    assert "reasoning" not in [event.kind for event in events]
    joined = json.dumps(
        [
            [event.kind, event.text, event.terminal_reason]
            for event in events
            if event.kind != "terminal"
        ]
    )
    assert PRIVATE_REASONING not in joined


def test_interrupted_transport_and_timeout_are_corrected_once_each():
    interrupted = [_chunk(content=PRIVATE_PARTIAL)]
    client = SequenceClient([interrupted, FINAL_CONTENT])
    adapter = LlamaCppAdapter(model="shared", client=client)
    result = adapter.generate_with_metadata(
        "fixture", integrity_recovery=IntegrityRecoveryRequest()
    )
    assert result.text == ANSWER
    assert len(client.calls) == 2
    assert PRIVATE_PARTIAL not in result.text

    client = SequenceClient([[LLMTimeoutError("idle_timeout")], FINAL_CONTENT])
    adapter = LlamaCppAdapter(model="shared", client=client)
    result = adapter.generate_with_metadata(
        "fixture", integrity_recovery=IntegrityRecoveryRequest()
    )
    assert result.text == ANSWER
    assert len(client.calls) == 2
    outcomes = [item.outcome for item in result.tool_recovery.attempts]
    assert outcomes[0] == "idle_timeout"
    assert outcomes[-1] == "accepted"


def test_runaway_repetition_is_corrected_and_its_text_never_escapes():
    """The repetition detector is the producer of this class.

    Its evidence is the delivered channel shape, so a non-converging answer is
    corrected like the other structural anomalies, and none of the repeated
    fragments may reach the caller.
    """
    looping = _chunk(content="abababababababababababab")
    client = SequenceClient([[looping, _chunk(finish="stop")], FINAL_CONTENT])
    adapter = LlamaCppAdapter(model="shared", client=client)
    adapter._role_profile = SimpleNamespace(
        runaway_min_chars=4,
        runaway_window_chars=16,
        runaway_block_chars=2,
        runaway_repeat_threshold=2,
        runaway_ngram_chars=2,
    )
    result = adapter.generate_with_metadata(
        "fixture", integrity_recovery=IntegrityRecoveryRequest()
    )
    assert result.text == ANSWER
    assert len(client.calls) == 2
    assert [item.outcome for item in result.tool_recovery.attempts] == [
        "runaway",
        "accepted",
    ]
    assert "ababab" not in result.text + result.reasoning_text


def test_exhaustion_is_an_explicit_error_with_class_and_ledger():
    """No simulated success and no success terminal before validation."""
    client = SequenceClient([EMPTY_COMPLETION, EMPTY_COMPLETION])
    adapter = LlamaCppAdapter(model="shared", client=client)
    events, error = run_stream(
        adapter,
        "fixture",
        integrity_recovery=IntegrityRecoveryRequest(max_corrections=1),
    )
    assert len(client.calls) == 2
    assert isinstance(error, LLMIntegrityRecoveryError)
    assert str(error) == "integrity_recovery_exhausted"
    assert error.classification == "empty_completion"
    assert error.recovery_reason == "shared_correction_budget_exhausted"
    assert error.tool_recovery.exhausted is True
    assert error.tool_recovery.max_corrections == 1
    assert [(item.index, item.outcome) for item in error.tool_recovery.attempts] == [
        (0, "integrity_anomalous"),
        (1, "integrity_unusable"),
    ]
    # A success-shaped terminal is never published for an unvalidated answer.
    assert [event.kind for event in events] == ["tool_recovery"]
    assert error.to_dict()["recovery_reason"] == "shared_correction_budget_exhausted"


@pytest.mark.parametrize(
    ("classification", "payload"),
    [
        ("output_budget_exhausted", OUTPUT_BUDGET),
        ("content_filter", [_chunk(finish="content_filter")]),
    ],
)
def test_classes_that_cannot_be_safely_corrected_report_the_reason(
    classification, payload
):
    client = SequenceClient([payload])
    adapter = LlamaCppAdapter(model="shared", client=client)
    with pytest.raises(LLMIntegrityRecoveryError) as caught:
        adapter.generate_with_metadata(
            "fixture", integrity_recovery=IntegrityRecoveryRequest()
        )
    assert len(client.calls) == 1
    assert caught.value.classification == classification
    assert caught.value.recovery_reason == "class_not_correctable"
    assert caught.value.tool_recovery.exhausted is False


def test_default_partial_answer_path_is_unchanged_without_opt_in():
    """The existing withheld partial text is untouched for a plain caller."""
    client = SequenceClient([OUTPUT_BUDGET])
    adapter = LlamaCppAdapter(model="shared", client=client)
    result = adapter.generate_with_metadata("fixture")
    assert result.text == PRIVATE_PARTIAL
    assert result.terminal_reason == "length_cap"
    assert result.integrity.classification == "output_budget_exhausted"
    assert result.tool_recovery is None
    assert len(client.calls) == 1


def test_published_text_is_never_republished_by_a_correction():
    client = SequenceClient([OUTPUT_BUDGET, FINAL_CONTENT])
    adapter = LlamaCppAdapter(model="shared", client=client)
    events, error = run_stream(
        adapter,
        "fixture",
        _progressive_tool_text=True,
        integrity_recovery=IntegrityRecoveryRequest(),
    )
    assert isinstance(error, LLMIntegrityRecoveryError)
    assert error.content_already_streamed is True
    assert error.recovery_reason == "content_already_published"
    assert "".join(event.text for event in events if event.kind == "content") == (
        PRIVATE_PARTIAL
    )
    assert len(client.calls) == 1


def test_cancellation_stays_the_callers_own_outcome():
    client = SequenceClient([[LLMCancelledError("cancelled")]])
    adapter = LlamaCppAdapter(model="shared", client=client)
    with pytest.raises(LLMCancelledError):
        adapter.generate_with_metadata(
            "fixture", integrity_recovery=IntegrityRecoveryRequest()
        )
    assert len(client.calls) == 1


def test_policy_refusal_re_raises_the_original_typed_failure():
    """A protocol failure is not relabelled as an interrupted completion.

    The malformed chunk yields no class at all, so the policy has no structural
    basis for a correction and refuses. The caller then sees exactly the typed
    protocol failure it sees today, with no extra generation spent.
    """
    client = SequenceClient([["not-a-native-chunk"]])
    adapter = LlamaCppAdapter(model="shared", client=client)
    with pytest.raises(LLMBackendError, match="llama_malformed_chat_chunk"):
        adapter.generate_with_metadata(
            "fixture", integrity_recovery=IntegrityRecoveryRequest(max_corrections=1)
        )
    assert len(client.calls) == 1


def test_legacy_transport_declines_the_opt_in_instead_of_ignoring_it():
    class _Legacy(BaseLLMAdapter):
        def _iter_stream_events_with_ctx(self, messages, **kwargs):
            del messages, kwargs
            return iter(())

        def health_status(self):
            return {"status": "ok"}

        def is_ready(self):
            return True

        def close(self):
            return None

    adapter = _Legacy()
    with pytest.raises(
        ValueError, match="integrity_recovery_requires_coordinated_chat_transport"
    ):
        list(
            adapter.invoke_with_ctx(
                "fixture", integrity_recovery=IntegrityRecoveryRequest()
            )
        )


# --------------------------------------------------------------------------
# One budget, shared with the declared-tool classifier.
# --------------------------------------------------------------------------


def test_both_policies_spend_the_same_counter_in_one_invocation():
    client = SequenceClient([rejected_proposal(), EMPTY_COMPLETION, FINAL_CONTENT])
    adapter = LlamaCppAdapter(model="shared", client=client)
    result = adapter.generate_with_metadata(
        "fixture",
        tools=TOOLS,
        tool_choice="auto",
        integrity_recovery=IntegrityRecoveryRequest(),
    )
    assert result.text == ANSWER
    assert len(client.calls) == 3
    report = result.tool_recovery
    assert [(item.index, item.outcome) for item in report.attempts] == [
        (0, "rejected"),
        (1, "integrity_anomalous"),
        (2, "accepted"),
    ]
    assert report.corrections_used == 2
    assert report.max_corrections == MAX_INTEGRITY_CORRECTIONS


def test_three_corrections_total_end_the_invocation_for_both_policies():
    """The ceiling is one per invocation, not one per policy.

    Three tool-proposal corrections spend it, so an anomalous completion in the
    fourth attempt can only be reported: a parallel counter would have produced
    a fifth generation here.
    """
    client = SequenceClient(
        [
            rejected_proposal(),
            rejected_proposal(),
            rejected_proposal(),
            EMPTY_COMPLETION,
        ]
    )
    adapter = LlamaCppAdapter(model="shared", client=client)
    with pytest.raises(LLMIntegrityRecoveryError) as caught:
        adapter.generate_with_metadata(
            "fixture",
            tools=TOOLS,
            tool_choice="auto",
            integrity_recovery=IntegrityRecoveryRequest(),
        )
    assert len(client.calls) == MAX_INTEGRITY_CORRECTIONS + 1
    error = caught.value
    assert error.recovery_reason == "shared_correction_budget_exhausted"
    assert error.tool_recovery.exhausted is True
    assert [item.outcome for item in error.tool_recovery.attempts] == [
        "rejected",
        "rejected",
        "rejected",
        "integrity_unusable",
    ]


def test_narrowed_budget_applies_to_both_policies_and_reports_itself():
    client = SequenceClient([rejected_proposal(), rejected_proposal()])
    adapter = LlamaCppAdapter(model="shared", client=client)
    with pytest.raises(LLMToolRecoveryError) as caught:
        adapter.generate_with_metadata(
            "fixture",
            tools=TOOLS,
            tool_choice="auto",
            integrity_recovery=IntegrityRecoveryRequest(max_corrections=1),
        )
    assert len(client.calls) == 2
    report = caught.value.tool_recovery
    assert report.exhausted is True
    assert report.max_corrections == 1
    assert report.corrections_used == 1
    assert caught.value.terminal_reason == "tool_recovery_exhausted"


def test_existing_tool_recovery_budget_and_names_are_unchanged():
    """The public ``LLMToolRecovery`` vocabulary is intact without an opt-in."""
    client = SequenceClient([rejected_proposal()] * 4)
    adapter = LlamaCppAdapter(model="shared", client=client)
    with pytest.raises(LLMToolRecoveryError) as caught:
        adapter.generate_with_metadata("fixture", tools=TOOLS, tool_choice="auto")
    error = caught.value
    assert error.terminal_reason == "tool_recovery_exhausted"
    assert error.tool_recovery.exhausted is True
    assert error.tool_recovery.max_corrections == MAX_INTEGRITY_CORRECTIONS
    assert [item.index for item in error.tool_recovery.attempts] == [0, 1, 2, 3]
    assert [item.outcome for item in error.tool_recovery.attempts] == ["rejected"] * 4
    assert len(client.calls) == 4
    # A later external call starts from a fresh budget.
    client.attempts.append(rejected_proposal())
    client.attempts.append(FINAL_CONTENT)
    result = adapter.generate_with_metadata("next call", tools=TOOLS)
    assert result.tool_recovery.corrections_used == 1


def test_report_ceiling_is_validated_and_defaults_to_the_library_ceiling():
    assert LLMToolRecoveryReport().max_corrections == MAX_INTEGRITY_CORRECTIONS
    with pytest.raises(ValueError, match="max_corrections_must_be_between_0_and_3"):
        LLMToolRecoveryReport((), False, 0.0, 4)


# --------------------------------------------------------------------------
# The live probe is qualified here against a synthetic native server. It is the
# deterministic evidence that the probe asks for confirmation, distinguishes the
# real outcomes and abstains instead of pretending.
# --------------------------------------------------------------------------


PROBE_PATH = (
    Path(__file__).resolve().parents[1] / "probes/qualify_integrity_recovery.py"
)
_probe_spec = importlib.util.spec_from_file_location(
    "integrity_recovery_probe", PROBE_PATH
)
probe = importlib.util.module_from_spec(_probe_spec)
_probe_spec.loader.exec_module(probe)


def sse(*chunks):
    return (
        "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        + "data: [DONE]\n\n"
    )


USABLE_WIRE = sse(
    {"choices": [{"index": 0, "delta": {"content": ANSWER}, "finish_reason": None}]},
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
)
BUDGET_WIRE = sse(
    {
        "choices": [
            {"index": 0, "delta": {"content": "synthetic"}, "finish_reason": None}
        ]
    },
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
)


class NativeServer:
    """One synthetic runtime: catalog GETs and a chat shape per request."""

    def __init__(self, *, consume_budget, mutate_catalog=False):
        self.consume_budget = consume_budget
        self.mutate_catalog = mutate_catalog
        self.state = {"posts": [], "paths": [], "unknown": []}
        self.lock = Lock()

    def __enter__(self):
        native = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _send(self, payload, content_type, status=200):
                body = (
                    payload
                    if isinstance(payload, bytes)
                    else json.dumps(payload).encode()
                )
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                self.close_connection = True

            def do_GET(self):  # noqa: N802 - required by BaseHTTPRequestHandler
                with native.lock:
                    native.state["paths"].append(self.path)
                if self.path == "/health":
                    self._send({"status": "ok"}, "application/json")
                elif self.path == "/props":
                    self._send(
                        {
                            "build_info": "llama.cpp",
                            "role": "model",
                            "default_generation_settings": {"n_ctx": 4096},
                        },
                        "application/json",
                    )
                elif self.path == "/v1/models":
                    with native.lock:
                        rows = [
                            {
                                "id": "synthetic-model",
                                "object": "model",
                                "status": {"value": "loaded"},
                            }
                        ]
                        if native.mutate_catalog and len(native.state["posts"]) >= 6:
                            # After every case has finished, the catalog is no
                            # longer what it was: the probe must notice.
                            rows.append(
                                {
                                    "id": "synthetic-second-model",
                                    "object": "model",
                                    "status": {"value": "loaded"},
                                }
                            )
                    self._send({"data": rows}, "application/json")
                else:
                    with native.lock:
                        native.state["unknown"].append(self.path)
                    self._send({"error": "not_found"}, "application/json", 404)

            def do_POST(self):  # noqa: N802 - required by BaseHTTPRequestHandler
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with native.lock:
                    native.state["posts"].append(deepcopy(body))
                    native.state["paths"].append(self.path)
                if self.path != "/v1/chat/completions":
                    with native.lock:
                        native.state["unknown"].append(self.path)
                    self._send({"error": "not_found"}, "application/json", 404)
                    return
                short = int(body.get("max_tokens") or 0) <= 8
                wire = (
                    BUDGET_WIRE if (short and native.consume_budget) else USABLE_WIRE
                ).encode()
                self._send(wire, "text/event-stream")

            def log_message(self, *_args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.worker = Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.01), daemon=True
        )
        self.worker.start()
        return self

    def __exit__(self, *_args):
        self.server.shutdown()
        self.server.server_close()
        self.worker.join(2)

    @property
    def origin(self):
        return f"http://127.0.0.1:{self.server.server_port}"


def probe_args(tmp_path, origin, *extra):
    return probe.parse_args(
        [
            "--allow-live",
            "--base-url",
            origin,
            "--model",
            "synthetic-model",
            "--output",
            str(tmp_path / "report.json"),
            "--timeout",
            "10",
            *extra,
        ]
    )


def test_probe_requires_explicit_confirmation_and_writes_nothing(tmp_path):
    """No confirmation, no import of the runtime, no file, no request."""
    help_run = subprocess.run(
        [sys.executable, "-I", str(PROBE_PATH), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert help_run.returncode == 0
    assert "--allow-live" in help_run.stdout
    assert not list(tmp_path.iterdir())

    unconfirmed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(PROBE_PATH),
            "--base-url",
            "http://fixture.invalid",
            "--model",
            "synthetic-model",
            "--output",
            str(tmp_path / "report.json"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert unconfirmed.returncode == 2
    assert "explicit --allow-live" in unconfirmed.stderr
    assert "ModuleNotFoundError" not in unconfirmed.stderr
    assert not list(tmp_path.iterdir())


def test_probe_distinguishes_correction_refusal_and_exhaustion(tmp_path):
    with NativeServer(consume_budget=True) as native:
        status, result = probe.run(probe_args(tmp_path, native.origin))
    assert status == 0
    assert result["result"] == "passed", result
    assert result["case_results"] == ["passed"] * 4
    cases = {case["case"]: case for case in result["cases"]}
    assert cases["unrequested_baseline"]["recovery"] is None
    assert cases["unrequested_baseline"]["sdk_posts"] == 1
    assert cases["authorized_correction"]["outcomes"] == [
        "integrity_anomalous",
        "accepted",
    ]
    assert cases["authorized_correction"]["bodies_identical"] is True
    assert cases["authorized_correction"]["injected_shapes"] == 1
    assert (
        cases["refusal_not_correctable"]["recovery_reason"] == "class_not_correctable"
    )
    assert cases["refusal_not_correctable"]["sdk_posts"] == 1
    assert cases["budget_exhaustion"]["exhausted"] is True
    assert cases["budget_exhaustion"]["recovery_reason"] == (
        "shared_correction_budget_exhausted"
    )
    assert result["native_state_unchanged"] is True
    # One declared model, and nothing but inference and catalog reads happened.
    assert set(native.state["paths"]) <= {
        "/health",
        "/props",
        "/v1/models",
        "/v1/chat/completions",
    }
    assert native.state["unknown"] == []
    assert json.loads((tmp_path / "report.json").read_text())["result"] == "passed"


def test_probe_abstains_rather_than_simulating_a_refusal(tmp_path):
    """An endpoint that always answers usable text cannot show the refusal."""
    with NativeServer(consume_budget=False) as native:
        status, result = probe.run(probe_args(tmp_path, native.origin))
    assert status == 1
    assert result["result"] == "partial", result
    cases = {case["case"]: case for case in result["cases"]}
    assert cases["refusal_not_correctable"]["result"] == "not_observed"
    assert cases["refusal_not_correctable"]["not_observed_reason"] == (
        "provider_reported_no_exhausted_budget"
    )
    assert cases["authorized_correction"]["result"] == "passed"
    assert result["native_state_unchanged"] is True
    assert native.state["unknown"] == []


def test_probe_reports_a_changed_native_state_as_a_failure(tmp_path):
    """Native identity is compared before and after, never assumed unchanged."""
    with NativeServer(consume_budget=True, mutate_catalog=True) as native:
        status, result = probe.run(probe_args(tmp_path, native.origin))
    assert status == 1
    assert result["result"] == "failed"
    assert result["native_state_unchanged"] is False
    assert result["snapshot_error_type"] == "ValueError"
    assert result["case_results"] == ["passed"] * 4
    assert native.state["unknown"] == []


# --------------------------------------------------------------------------
# Embedding paths stay separate.
# --------------------------------------------------------------------------


def test_embedding_paths_never_learn_about_integrity_recovery():
    """No embedding module names this policy or accepts the opt-in.

    The operator's boundary is that embedding requests keep their own recovery
    contract, so the guarantee here is structural: neither the embedding adapter
    nor the embedding recovery module mentions this vocabulary, and no function
    or method declared in them can receive an ``integrity_recovery`` argument.
    """
    for module in (embedding_adapter, embedding_recovery):
        source = inspect.getsource(module)
        assert "integrity_recovery" not in source
        assert "IntegrityRecovery" not in source
        declared = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.arguments):
                declared.update(
                    arg.arg for arg in (*node.posonlyargs, *node.args, *node.kwonlyargs)
                )
        assert "integrity_recovery" not in declared

    for name, member in vars(BaseLLMAdapter).items():
        if not callable(member):
            continue
        try:
            parameters = inspect.signature(member).parameters
        except (TypeError, ValueError):
            continue
        if "integrity_recovery" not in parameters:
            continue
        # Only the chat seams accept it, and each one hands it to a coordinator.
        assert name in {"invoke_with_ctx", "stream_with_ctx", "_iter_invocation_events"}
