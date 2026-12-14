"""The completion-integrity taxonomy classifies each fixture shape, additively.

Every case here is synthetic. Provenance is carried through the test ids so a
reader can see which structural shape was actually observed on a real local
runtime and which one exists only to keep the taxonomy exhaustive.
"""

from __future__ import annotations

import ast
import inspect
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread

import pytest

from fixtures.generation_integrity import (
    CASES_BY_NAME,
    TOOL_SCHEMA,
    reasoning_frame,
    role_frame,
    sse_body,
    text_frame,
    terminal,
    usage_frame,
)
from runtime_llama import generation_integrity as integrity_module
from runtime_llama import (
    GenerationAttemptObservation,
    GenerationIntegrity,
    GenerationIntegrityJudgement,
    LLMCallResult,
    LLMGenerationIntegrity,
    LLMStreamEvent,
    ObservationProvenance,
    classify_generation_integrity,
)
from runtime_llama.adapters.llama import LlamaCppAdapter
from runtime_llama.errors import (
    LLMBackendError,
    LLMCancelledError,
    LLMRunawayError,
    LLMTimeoutError,
    LLMToolRecoveryError,
)

OBSERVED = "observed"
CONSTRUCTED = "constructed"

#: Cases whose wire shape reaches a normal or provider-terminal end, so the
#: public result carries the class.
RESULT_CASE_NAMES = (
    "final_content",
    "reasoning_then_valid_tool_call",
    "reasoning_only",
    "published_text_then_reasoning_only",
    "empty_completion",
    "output_budget_exhausted",
    "content_filter",
    "invalid_tool_proposal",
)

RESULT_CASES = [CASES_BY_NAME[name] for name in RESULT_CASE_NAMES]
CASE_IDS = [f"{case['name']}/{case['provenance']}" for case in RESULT_CASES]


def _cases(names):
    return [CASES_BY_NAME[name] for name in names]


@pytest.fixture
def integrity_server():
    """Serve one frozen SSE body per adapter, counting the posts it receives."""
    servers = []

    def start(body):
        state = {"posts": []}
        lock = Lock()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                payload = self.rfile.read(int(self.headers["Content-Length"]))
                with lock:
                    state["posts"].append(json.loads(payload))
                wire = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(wire)))
                self.end_headers()
                try:
                    self.wfile.write(wire)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                self.close_connection = True

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        worker = Thread(
            target=lambda: server.serve_forever(poll_interval=0.01), daemon=True
        )
        worker.start()
        servers.append((server, worker))
        return f"http://127.0.0.1:{server.server_port}", state

    yield start

    for server, worker in servers:
        server.shutdown()
        server.server_close()
        worker.join(1)


class _CallingPathClient:
    """Transport stub for outcomes the calling path produces, not the provider.

    Cancellation and timeout have no wire shape: the fixture corpus says so
    explicitly. This stub delivers frames and then raises the client-side error,
    which is where those two classes originate.
    """

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = 0
        self.closed = 0

    def chat_completion(
        self, messages, model=None, stream=False, cancel=None, *, timeout=None, **kwargs
    ):
        self.calls += 1

        def events():
            for payload in self.payloads:
                if isinstance(payload, BaseException):
                    raise payload
                yield payload

        return events()

    def health(self):
        return {"status": "ok"}

    def props(self, model=None):
        return {"default_generation_settings": {"n_ctx": 4096}}

    def close(self):
        self.closed += 1


def _adapter(endpoint):
    return LlamaCppAdapter(model="synthetic-model", base_url=endpoint)


@pytest.mark.parametrize("case", RESULT_CASES, ids=CASE_IDS)
def test_fixture_shape_classifies_to_its_declared_class(integrity_server, case):
    endpoint, state = integrity_server(sse_body(case))
    adapter = _adapter(endpoint)
    try:
        result = adapter.generate_with_metadata("synthesize one completion")
    finally:
        adapter.close()

    integrity = result.integrity
    assert integrity is not None, case["name"]
    assert integrity.classification == case["expected_class"]
    assert GenerationIntegrity(integrity.classification) is GenerationIntegrity(
        case["expected_class"]
    )
    # One shape, one generation: the class never triggers another attempt.
    assert len(state["posts"]) == 1


@pytest.mark.parametrize(
    "case", _cases(["final_content"]), ids=["final_content/observed"]
)
def test_classification_carries_the_observation_counters(integrity_server, case):
    endpoint, _ = integrity_server(sse_body(case))
    adapter = _adapter(endpoint)
    try:
        result = adapter.generate_with_metadata("synthesize one completion")
    finally:
        adapter.close()

    integrity = result.integrity
    assert integrity.provenance == ObservationProvenance.LIBRARY.value
    assert integrity.content_characters == len("alpha result")
    assert integrity.reasoning_characters == len("planning ")
    assert integrity.tool_proposal_count == 0
    assert integrity.native_finish_reason == "stop"
    assert integrity.terminal_event_seen is True
    assert integrity.usable is True


@pytest.mark.parametrize(
    "case",
    _cases(["output_budget_exhausted", "content_filter"]),
    ids=["output_budget_exhausted/observed", "content_filter/constructed"],
)
def test_provider_terminal_classes_report_native_provenance(integrity_server, case):
    endpoint, _ = integrity_server(sse_body(case))
    adapter = _adapter(endpoint)
    try:
        result = adapter.generate_with_metadata("synthesize one completion")
    finally:
        adapter.close()

    assert result.integrity.provenance == ObservationProvenance.NATIVE.value
    assert result.integrity.usable is False


def test_interrupted_transport_reports_its_class_on_the_failure(integrity_server):
    case = CASES_BY_NAME["transport_interrupted"]
    endpoint, state = integrity_server(sse_body(case))
    adapter = _adapter(endpoint)
    try:
        with pytest.raises(LLMBackendError) as caught:
            adapter.generate_with_metadata("synthesize one completion")
    finally:
        adapter.close()

    assert str(caught.value) == "llama_stream_ended_before_finish_reason"
    assert (
        caught.value.integrity.classification
        == GenerationIntegrity.TRANSPORT_INTERRUPTED
    )
    assert caught.value.integrity.terminal_event_seen is False
    assert len(state["posts"]) == 1


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (LLMCancelledError(), GenerationIntegrity.CANCELLED),
        (LLMTimeoutError("idle"), GenerationIntegrity.TIMEOUT),
    ],
    ids=["cancelled/constructed", "timeout/constructed"],
)
def test_calling_path_outcomes_report_their_class(error, expected):
    client = _CallingPathClient(
        [role_frame(), reasoning_frame("planning "), error, usage_frame()]
    )
    adapter = LlamaCppAdapter(model="synthetic-model", client=client)

    with pytest.raises(type(error)) as caught:
        adapter.generate_with_metadata("synthesize one completion")

    assert caught.value.integrity.classification == expected
    assert caught.value.integrity.terminal_event_seen is False
    assert client.calls == 1


def test_runaway_class_arrives_on_the_repetition_failure(integrity_server):
    """The runtime ends a runaway stream normally, so the detector decides.

    The provider reports a plain stop here, which is exactly why the terminal
    alone cannot classify this shape. ``RunawayDetector`` is the producer of the
    signal, and its path ends in ``LLMRunawayError`` rather than in a result, so
    the class travels on that failure the same way cancellation does.
    """
    frames = [role_frame()]
    frames += [text_frame(" alpha alpha alpha") for _ in range(40)]
    frames += [terminal("stop"), usage_frame()]
    body = "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)
    endpoint, state = integrity_server(body)
    adapter = _adapter(endpoint)
    try:
        with pytest.raises(LLMRunawayError) as caught:
            adapter.generate_with_metadata("synthesize one completion")
    finally:
        adapter.close()

    assert (
        caught.value.integrity.classification == GenerationIntegrity.RUNAWAY_REPETITION
    )
    assert caught.value.integrity.content_characters > 0
    assert caught.value.integrity.usable is False
    assert caught.value.integrity.terminal_event_seen is False
    assert len(state["posts"]) == 1


def test_runaway_class_is_decided_by_the_detector_not_by_text():
    repeated = GenerationAttemptObservation(
        native_finish_reason="stop",
        terminal_event_seen=True,
        content_characters=456,
        content_event_count=24,
        runaway_detected=True,
    )
    quiet = GenerationAttemptObservation(
        native_finish_reason="stop",
        terminal_event_seen=True,
        content_characters=456,
        content_event_count=24,
    )
    budgeted = GenerationAttemptObservation(
        native_finish_reason="length",
        terminal_event_seen=True,
        content_characters=456,
        runaway_detected=True,
    )

    assert classify_generation_integrity(repeated).classification is (
        GenerationIntegrity.RUNAWAY_REPETITION
    )
    assert classify_generation_integrity(quiet).classification is (
        GenerationIntegrity.FINAL_CONTENT
    )
    # Native budget evidence still outranks the detector: the provider said the
    # output ran out, and that is the stronger statement about the attempt.
    assert classify_generation_integrity(budgeted).classification is (
        GenerationIntegrity.OUTPUT_BUDGET_EXHAUSTED
    )


def test_native_success_terminal_alone_is_not_a_usable_class():
    """A normal stop with nothing delivered is not a usable completion."""
    judgement = classify_generation_integrity(
        GenerationAttemptObservation(
            native_finish_reason="stop", terminal_event_seen=True
        )
    )

    assert judgement.classification is GenerationIntegrity.EMPTY_COMPLETION
    assert judgement.provenance is ObservationProvenance.LIBRARY
    assert judgement.usable is False
    assert (
        LLMGenerationIntegrity.from_observation(
            GenerationAttemptObservation(
                native_finish_reason="stop", terminal_event_seen=True
            )
        ).usable
        is False
    )


def test_missing_terminal_and_signal_stays_unknown():
    judgement = classify_generation_integrity(GenerationAttemptObservation())

    assert judgement.classification is GenerationIntegrity.UNKNOWN
    assert judgement.provenance is ObservationProvenance.UNKNOWN
    assert judgement.usable is False
    assert LLMGenerationIntegrity().classification == GenerationIntegrity.UNKNOWN.value
    assert LLMGenerationIntegrity().usable is False


def test_unrecognised_terminal_is_never_promoted_to_a_completion():
    judgement = classify_generation_integrity(
        GenerationAttemptObservation(
            native_finish_reason="refusal",
            terminal_event_seen=True,
            content_characters=40,
        )
    )

    assert judgement.classification is GenerationIntegrity.UNKNOWN
    assert judgement.usable is False


@pytest.mark.parametrize(
    "case",
    _cases(["published_text_then_reasoning_only", "final_content"]),
    ids=[
        "published_text_then_reasoning_only/constructed",
        "published_text_then_reasoning_only_via_final_content/constructed",
    ],
)
def test_published_content_is_never_classified_reasoning_only(integrity_server, case):
    endpoint, _ = integrity_server(sse_body(case))
    adapter = _adapter(endpoint)
    try:
        result = adapter.generate_with_metadata("synthesize one completion")
    finally:
        adapter.close()

    assert result.integrity.classification != GenerationIntegrity.REASONING_ONLY
    assert result.integrity.classification == case["expected_class"]


def test_reasoning_after_published_content_cannot_reclassify_it():
    """Order of channels does not matter: once text is delivered, it is final."""
    first = GenerationAttemptObservation(
        native_finish_reason="stop",
        terminal_event_seen=True,
        content_characters=12,
        reasoning_characters=0,
    )
    then = GenerationAttemptObservation(
        native_finish_reason="stop",
        terminal_event_seen=True,
        content_characters=12,
        reasoning_characters=400,
    )
    reasoning_only = GenerationAttemptObservation(
        native_finish_reason="stop",
        terminal_event_seen=True,
        reasoning_characters=400,
    )

    assert classify_generation_integrity(first).classification is (
        GenerationIntegrity.FINAL_CONTENT
    )
    assert classify_generation_integrity(then).classification is (
        GenerationIntegrity.FINAL_CONTENT
    )
    assert classify_generation_integrity(reasoning_only).classification is (
        GenerationIntegrity.REASONING_ONLY
    )


def test_classifier_reads_no_lexical_evidence():
    """No text can reach the decision, and the module stays independent.

    The observation type carries only counts, flags and terminal identifiers, so
    there is no field able to hold generated prose. The module imports nothing
    from this project and no regular-expression library, which is what keeps the
    classification path structural.
    """
    tree = ast.parse(inspect.getsource(integrity_module))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "dataclasses", "enum", "typing"}, sorted(imported)

    fields = GenerationAttemptObservation.__dataclass_fields__
    assert set(fields) == {
        "content_characters",
        "reasoning_characters",
        "content_event_count",
        "reasoning_event_count",
        "tool_proposal_count",
        "valid_tool_proposal_count",
        "native_finish_reason",
        "transport_terminal_reason",
        "terminal_event_seen",
        "cancelled",
        "timed_out",
        "transport_interrupted",
        "runaway_detected",
    }
    for name, field in fields.items():
        assert field.type in {"int", "bool", "Optional[str]"}, (name, field.type)

    # The class is invariant under the amount of text delivered.
    short = GenerationAttemptObservation(
        native_finish_reason="stop", terminal_event_seen=True, content_characters=1
    )
    long_ = GenerationAttemptObservation(
        native_finish_reason="stop", terminal_event_seen=True, content_characters=99_999
    )
    assert classify_generation_integrity(short) == classify_generation_integrity(long_)


def test_observation_rejects_values_it_cannot_describe():
    with pytest.raises(ValueError, match="content_characters"):
        GenerationAttemptObservation(content_characters=-1)
    with pytest.raises(ValueError, match="valid_tool_proposal_count"):
        GenerationAttemptObservation(tool_proposal_count=1, valid_tool_proposal_count=2)
    with pytest.raises(ValueError, match="terminal_event_seen"):
        GenerationAttemptObservation(terminal_event_seen="yes")
    with pytest.raises(ValueError, match="native_finish_reason"):
        GenerationAttemptObservation(native_finish_reason=7)


def test_integrity_export_carries_no_model_content(integrity_server):
    case = CASES_BY_NAME["final_content"]
    endpoint, _ = integrity_server(sse_body(case))
    adapter = _adapter(endpoint)
    try:
        result = adapter.generate_with_metadata("synthesize one completion")
    finally:
        adapter.close()

    exported = json.dumps(result.integrity.to_dict())
    assert "alpha result" not in exported
    assert "planning" not in exported
    assert "synthesize" not in exported
    assert set(json.loads(exported)) == {
        "classification",
        "provenance",
        "content_characters",
        "reasoning_characters",
        "tool_proposal_count",
        "valid_tool_proposal_count",
        "native_finish_reason",
        "transport_terminal_reason",
        "terminal_event_seen",
    }


def test_integrity_arrives_additively_on_the_stream_path(integrity_server):
    case = CASES_BY_NAME["final_content"]
    endpoint, state = integrity_server(sse_body(case))
    adapter = _adapter(endpoint)
    try:
        events = list(adapter.stream_with_metadata("synthesize one completion"))
    finally:
        adapter.close()

    # A caller that ignores the new field sees the same delivery it always saw.
    assert [event.kind for event in events] == [
        "reasoning",
        "content",
        "usage",
        "timings",
        "terminal",
    ]
    assert "".join(event.text for event in events if event.kind == "content") == (
        "alpha result"
    )
    carrying = [event for event in events if event.integrity is not None]
    assert [event.kind for event in carrying] == ["terminal"]
    assert (
        carrying[0].integrity.classification == GenerationIntegrity.FINAL_CONTENT.value
    )
    assert len(state["posts"]) == 1


def test_integrity_arrives_additively_on_the_blocking_path(integrity_server):
    case = CASES_BY_NAME["reasoning_then_valid_tool_call"]
    endpoint, state = integrity_server(sse_body(case))
    adapter = _adapter(endpoint)
    try:
        result = adapter.generate_with_metadata("synthesize one completion")
    finally:
        adapter.close()

    assert result.text == ""
    assert result.terminal_reason == "tool_calls"
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["function"]["name"] == "sample_tool"
    assert result.integrity.classification == GenerationIntegrity.VALID_TOOL_CALL.value
    assert result.integrity.valid_tool_proposal_count == 1
    assert len(state["posts"]) == 1


def test_truncated_proposal_is_classified_when_no_policy_is_engaged(integrity_server):
    """Without a declared tool policy the class is the only report, and it is honest."""
    case = CASES_BY_NAME["invalid_tool_proposal"]
    endpoint, state = integrity_server(sse_body(case))
    adapter = _adapter(endpoint)
    try:
        result = adapter.generate_with_metadata("synthesize one completion")
    finally:
        adapter.close()

    assert result.integrity.classification == GenerationIntegrity.INVALID_TOOL_PROPOSAL
    assert result.integrity.tool_proposal_count == 1
    assert result.integrity.valid_tool_proposal_count == 0
    assert result.integrity.usable is False
    assert len(state["posts"]) == 1


def test_declared_tool_policy_recovery_behavior_is_unchanged(integrity_server):
    """The inherited recovery contract still owns a truncated proposal.

    This is the no-behavior-change evidence: declaring tools keeps producing the
    existing typed recovery failure with the same budget and reasons. The class
    of the attempt that produced it is attached next to that failure without
    reinterpreting it as a completion.
    """
    case = CASES_BY_NAME["invalid_tool_proposal"]
    endpoint, state = integrity_server(sse_body(case))
    adapter = _adapter(endpoint)
    try:
        with pytest.raises(LLMToolRecoveryError) as caught:
            adapter.generate_with_metadata(
                "synthesize one completion", tools=[TOOL_SCHEMA], tool_choice="auto"
            )
    finally:
        adapter.close()

    report = caught.value.tool_recovery
    assert report.attempts[0].outcome == "rejected"
    assert "invalid_tool_arguments_json" in report.attempts[0].reasons
    assert report.max_corrections == 3
    assert caught.value.integrity.classification == (
        GenerationIntegrity.INVALID_TOOL_PROPOSAL
    )
    # The existing budget still runs to exhaustion: initial attempt plus the
    # three corrections the shared ceiling allows.
    assert len(state["posts"]) == report.max_corrections + 1


def test_existing_construction_sites_stay_valid_without_the_new_field():
    assert LLMCallResult(text="already written").integrity is None
    assert LLMStreamEvent(kind="content", text="chunk").integrity is None


def test_judgement_is_usable_only_for_actionable_classes():
    actionable = {
        GenerationIntegrity.FINAL_CONTENT,
        GenerationIntegrity.VALID_TOOL_CALL,
    }
    for classification in GenerationIntegrity:
        judgement = GenerationIntegrityJudgement(
            classification, ObservationProvenance.LIBRARY
        )
        assert judgement.usable is (classification in actionable), classification


def test_every_taxonomy_class_is_reachable():
    """Each of the eleven classes has an observation that produces it."""
    normal = {"native_finish_reason": "stop", "terminal_event_seen": True}
    probes = {
        GenerationIntegrity.FINAL_CONTENT: GenerationAttemptObservation(
            **normal, content_characters=4
        ),
        GenerationIntegrity.VALID_TOOL_CALL: GenerationAttemptObservation(
            native_finish_reason="tool_calls",
            terminal_event_seen=True,
            tool_proposal_count=1,
            valid_tool_proposal_count=1,
        ),
        GenerationIntegrity.REASONING_ONLY: GenerationAttemptObservation(
            **normal, reasoning_characters=9
        ),
        GenerationIntegrity.EMPTY_COMPLETION: GenerationAttemptObservation(**normal),
        GenerationIntegrity.OUTPUT_BUDGET_EXHAUSTED: GenerationAttemptObservation(
            native_finish_reason="length", terminal_event_seen=True
        ),
        GenerationIntegrity.INVALID_TOOL_PROPOSAL: GenerationAttemptObservation(
            native_finish_reason="tool_calls",
            terminal_event_seen=True,
            tool_proposal_count=2,
            valid_tool_proposal_count=0,
        ),
        GenerationIntegrity.TRANSPORT_INTERRUPTED: GenerationAttemptObservation(
            transport_interrupted=True
        ),
        GenerationIntegrity.CANCELLED: GenerationAttemptObservation(cancelled=True),
        GenerationIntegrity.TIMEOUT: GenerationAttemptObservation(timed_out=True),
        GenerationIntegrity.RUNAWAY_REPETITION: GenerationAttemptObservation(
            **normal, runaway_detected=True
        ),
        GenerationIntegrity.CONTENT_FILTER: GenerationAttemptObservation(
            native_finish_reason="content_filter", terminal_event_seen=True
        ),
    }

    assert set(probes) == set(GenerationIntegrity) - {GenerationIntegrity.UNKNOWN}
    for classification, observation in probes.items():
        assert classify_generation_integrity(observation).classification is (
            classification
        )


def test_taxonomy_matches_the_fixture_corpus():
    assert integrity_module.OBSERVABLE_CLASSES == {
        case["expected_class"] for case in CASES_BY_NAME.values()
    } | {"final_content"}
    assert len(integrity_module.OBSERVABLE_CLASSES) == 11


def test_terminal_frames_are_used_exactly_as_the_corpus_defines_them():
    """Guard the local frame helpers against an accidental corpus drift."""
    assert role_frame()["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert reasoning_frame("x")["choices"][0]["delta"]["reasoning_content"] == "x"
    assert text_frame("y")["choices"][0]["delta"] == {"content": "y"}
    assert terminal("stop")["choices"][0]["finish_reason"] == "stop"
    assert usage_frame()["choices"] == []
    assert CASES_BY_NAME["cancelled"]["frames"] is None
    assert CASES_BY_NAME["timeout"]["frames"] is None
