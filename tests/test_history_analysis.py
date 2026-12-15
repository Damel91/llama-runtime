"""Deterministic coverage for the opt-in description of an outgoing history.

Every case runs against a scripted local transport with synthetic content. No
request reaches a runtime, no model is loaded and no caller archive is read. The
analysis itself performs no I/O, so unlike completion-integrity recovery there is
nothing here that needs a live endpoint: a future relay activation carries its own
live obligation, in its own packet.
"""

from __future__ import annotations

import ast
from copy import deepcopy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, get_type_hints

import pytest

import runtime_llama
import runtime_llama.adapters.embedding as embedding_adapter
import runtime_llama.embedding_recovery as embedding_recovery
import runtime_llama.history_analysis as history_module
from runtime_llama import (
    HistoryNormalizationError,
    HistoryNormalizationReport,
    HistoryNormalizationRequest,
    analyze_chat_history,
)
from runtime_llama.adapters.llama import LlamaCppAdapter
from runtime_llama.contracts import BaseLLMAdapter
from runtime_llama.history_analysis import (
    HISTORY_ANALYSIS_POLICY,
    MAX_HISTORY_DETAIL_TURNS,
    SERIALIZED_MESSAGE_FIELDS,
    WITHHELD_POLICIES,
)
from runtime_llama.usage import LLMCallResult, LLMStreamEvent
from test_generation import _chunk  # existing scripted-transport harness

_ROOT = Path(__file__).resolve().parents[1]

_MARKER = "SYNTHETIC-CALLER-MARKER-NEVER-REPORTED"
_ANSWER = "SYNTHETIC-USABLE-ANSWER"


class _Recorder:
    """Scripted native responses; records exactly what the transport received."""

    def __init__(self, attempts: int = 1):
        self.remaining = attempts
        self.calls: List[Dict[str, Any]] = []
        self.client_closed = False

    def chat_completion(
        self, messages, model=None, stream=False, cancel=None, *, timeout=None, **kwargs
    ):
        self.calls.append({"messages": deepcopy(messages), "kwargs": deepcopy(kwargs)})
        self.remaining -= 1

        def events():
            yield from (_chunk(content=_ANSWER), _chunk(finish="stop"))

        return events()

    def close(self) -> None:
        self.client_closed = True


def _adapter(client: _Recorder) -> LlamaCppAdapter:
    return LlamaCppAdapter(model="synthetic-model", client=client)  # type: ignore[arg-type]


def _history() -> List[Any]:
    """A small conversation with every channel shape and one dropped attribute."""
    return [
        {"role": "system", "content": f"{_MARKER} instructions"},
        {"role": "user", "content": f"{_MARKER} question"},
        {"role": "assistant", "content": _ANSWER},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": f"{_MARKER} thinking",
        },
        {"role": "assistant", "content": ""},
        SimpleNamespace(
            role="assistant",
            content="",
            tool_calls=[{"id": "call-1", "function": {"name": "synthetic_echo"}}],
            client_trace_tag=_MARKER,
        ),
    ]


def _strings(value: Any, found: List[str]) -> List[str]:
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            found.append(str(key))
            _strings(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _strings(item, found)
    return found


def test_analysis_leaves_the_body_and_the_native_call_identical():
    plain = _Recorder()
    analyzed = _Recorder()

    plain_result = _adapter(plain).generate_with_metadata(_history())
    analyzed_result = _adapter(analyzed).generate_with_metadata(
        _history(), history_normalization=HistoryNormalizationRequest()
    )

    assert plain.calls and analyzed.calls
    assert plain.calls == analyzed.calls
    assert len(plain.calls) == len(analyzed.calls) == 1
    assert plain_result.text == analyzed_result.text == _ANSWER
    assert plain_result.history_normalization is None
    assert analyzed_result.history_normalization.analyzed

    plain_stream = _Recorder()
    analyzed_stream = _Recorder()
    list(_adapter(plain_stream).stream_with_metadata(_history()))
    list(
        _adapter(analyzed_stream).stream_with_metadata(
            _history(), history_normalization={"policy": HISTORY_ANALYSIS_POLICY}
        )
    )
    assert plain_stream.calls == analyzed_stream.calls
    assert len(plain_stream.calls) == len(analyzed_stream.calls) == 1


def test_every_implicit_or_unknown_opt_in_is_refused_before_any_request():
    refusals = [
        (True, "history_normalization_must_be_explicit"),
        (False, "history_normalization_must_be_explicit"),
        (1, "history_normalization_must_be_explicit"),
        (HISTORY_ANALYSIS_POLICY, "history_normalization_must_be_explicit"),
        ({"policyx": HISTORY_ANALYSIS_POLICY}, "history_normalization_unknown_field"),
        ({"detail_limit": 4}, "history_normalization_policy_required"),
        (
            {"policy": HISTORY_ANALYSIS_POLICY, "detail_limit": 0},
            "history_detail_limit_out_of_range",
        ),
        (
            {
                "policy": HISTORY_ANALYSIS_POLICY,
                "detail_limit": MAX_HISTORY_DETAIL_TURNS + 1,
            },
            "history_detail_limit_out_of_range",
        ),
        (
            {"policy": HISTORY_ANALYSIS_POLICY, "detail_limit": True},
            "history_detail_limit_must_be_an_integer",
        ),
        ({"policy": "reasoning_compression"}, "history_policy_unknown"),
    ]
    for option, code in refusals:
        client = _Recorder()
        with pytest.raises(HistoryNormalizationError) as refused:
            _adapter(client).generate_with_metadata(
                _history(), history_normalization=option
            )
        assert refused.value.code == code, option
        # The message is one closed code, so the exception is safe in logs.
        assert str(refused.value) == code
        assert client.calls == []

        stream_client = _Recorder()
        with pytest.raises(HistoryNormalizationError) as stream_refused:
            list(
                _adapter(stream_client).stream_with_metadata(
                    _history(), history_normalization=option
                )
            )
        assert stream_refused.value.code == code, option
        assert stream_client.calls == []


def test_withheld_policies_are_named_and_refused_without_spending_a_generation():
    for policy in sorted(WITHHELD_POLICIES):
        client = _Recorder()
        with pytest.raises(HistoryNormalizationError) as refused:
            _adapter(client).generate_with_metadata(
                _history(), history_normalization={"policy": policy}
            )
        assert refused.value.code == "history_policy_not_admitted"
        assert refused.value.details == {
            "policy": policy,
            "reason": "evidence_does_not_separate_anomalous_turns",
        }
        assert client.calls == []


def test_report_describes_structure_and_carries_no_text_from_anyone():
    report = analyze_chat_history(_history(), HistoryNormalizationRequest())
    payload = report.to_dict()
    text = json.dumps(payload)

    assert report.analyzed
    assert payload["policy"] == HISTORY_ANALYSIS_POLICY
    assert payload["outcome"] == "observed"
    assert payload["message_count"] == 6
    assert payload["role_counts"] == {"system": 1, "user": 1, "assistant": 4}
    assert payload["assistant_turn_count"] == 4
    # The object message's own attribute is named as what the runtime will not see.
    assert "client_trace_tag" in payload["dropped_field_names"]
    assert _MARKER not in text
    assert _ANSWER not in text
    assert _MARKER not in _strings(payload, [])
    assert _ANSWER not in _strings(payload, [])
    # Nothing in the report is a modified history.
    assert "messages" not in payload


def test_shapes_and_candidates_follow_only_the_stored_evidence():
    cases = [
        (
            {"role": "assistant", "content": _ANSWER},
            "final_content",
            "unknown",
            False,
        ),
        (
            {"role": "assistant", "content": "", "reasoning_content": "thinking"},
            "reasoning_only",
            "unknown",
            True,
        ),
        ({"role": "assistant", "content": ""}, "empty_completion", "unknown", True),
        ({"role": "assistant"}, "empty_completion", "unknown", True),
        (
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call-1", "function": {"name": "synthetic"}}],
            },
            "valid_tool_call",
            "unknown",
            False,
        ),
        (
            {"role": "assistant", "content": "", "tool_calls": [{"function": {}}]},
            "invalid_tool_proposal",
            "unknown",
            False,
        ),
        (
            {"role": "assistant", "content": "partial", "finish_reason": "length"},
            "final_content",
            "output_budget_exhausted",
            False,
        ),
        (
            {"role": "assistant", "content": "", "finish_reason": "content_filter"},
            "empty_completion",
            "content_filter",
            False,
        ),
    ]
    for index, (message, shape, classification, candidate) in enumerate(cases):
        report = analyze_chat_history([message], HistoryNormalizationRequest())
        turn = report.turns[0]
        assert turn.shape == shape, index
        assert turn.classification == classification, index
        assert turn.anomalous_candidate is candidate, index
        assert turn.index == 0
        assert report.anomalous_candidate_count == (1 if candidate else 0), index

    # A non-assistant turn with no content is never an anomaly candidate: the
    # withheld policies speak about assistant turns.
    assert (
        analyze_chat_history(
            [{"role": "user", "content": ""}]
        ).anomalous_candidate_count
        == 0
    )


def test_report_is_exposed_on_result_terminal_event_and_getter():
    client = _Recorder()
    adapter = _adapter(client)
    result = adapter.generate_with_metadata(
        _history(), history_normalization=HistoryNormalizationRequest()
    )
    assert isinstance(result.history_normalization, HistoryNormalizationReport)
    assert result.history_normalization.details_truncated is False
    assert adapter.get_last_history_normalization() is result.history_normalization

    stream_client = _Recorder()
    stream_adapter = _adapter(stream_client)
    events = list(
        stream_adapter.stream_with_metadata(
            _history(), history_normalization=HistoryNormalizationRequest()
        )
    )
    terminal = [event for event in events if event.kind == "terminal"]
    assert len(terminal) == 1
    assert isinstance(terminal[0].history_normalization, HistoryNormalizationReport)
    assert terminal[0].history_normalization.message_count == 6
    assert (
        stream_adapter.get_last_history_normalization()
        is terminal[0].history_normalization
    )

    untouched = _adapter(_Recorder()).generate_with_metadata(_history())
    assert untouched.history_normalization is None


def test_an_unreadable_history_is_reported_and_the_generation_proceeds():
    report = analyze_chat_history(None, HistoryNormalizationRequest())
    assert report.outcome == "unknown"
    assert report.reason == "history_history_not_a_sequence"
    assert report.turns == ()
    assert not report.analyzed

    # The analysis does not decide the caller's error: the adapter still reports
    # its own validation of the same input, after describing what it could not read.
    adapter = _adapter(_Recorder())
    with pytest.raises(ValueError) as history_error:
        adapter.generate_with_metadata(
            42, history_normalization={"policy": HISTORY_ANALYSIS_POLICY}
        )
    assert "llama_messages_must_be_text_or_sequence" in str(history_error.value)
    described = adapter.get_last_history_normalization()
    assert described is not None and described.outcome == "unknown"


def test_analysis_never_mutates_or_replaces_the_caller_history():
    messages = _history()
    before = deepcopy(messages)
    first = messages[0]

    analyze_chat_history(messages, HistoryNormalizationRequest())

    assert messages == before
    assert messages[0] is first
    assert isinstance(messages[0], dict)


def test_no_route_in_the_module_can_produce_a_modified_history():
    source = inspect.getsource(history_module)
    tree = ast.parse(source)

    # Nothing in the module can delete a turn, reorder the sequence the caller
    # passed, or write back into it. This is a structural claim, so it is checked
    # on the syntax tree rather than on text.
    assert not any(isinstance(node, ast.Delete) for node in ast.walk(tree))
    mutators = {
        "append",
        "extend",
        "insert",
        "remove",
        "pop",
        "clear",
        "sort",
        "reverse",
    }
    mutated_history: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            receiver = node.func.value
            if (
                node.func.attr in mutators
                and isinstance(receiver, ast.Name)
                and receiver.id in {"messages", "sequence"}
            ):
                mutated_history.append(f"{receiver.id}.{node.func.attr}")
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and isinstance(
                    target.value, ast.Name
                ):
                    assert target.value.id not in {"messages", "sequence"}
    assert mutated_history == []

    # Model and caller text is never an input to a decision: no equality test, no
    # substring test and no regular expression appears in this path.
    assert "re.sub(" not in source
    assert "import re" not in source
    assert ".lower() in" not in source

    transforms = [
        name
        for name in vars(history_module)
        if name.startswith(("exclude", "compact", "drop", "trim", "rewrite", "prune"))
    ]
    assert transforms == []

    functions = {
        name: member
        for name, member in vars(history_module).items()
        if inspect.isfunction(member) and member.__module__ == history_module.__name__
    }
    assert "analyze_chat_history" in functions
    assert "HistoryNormalizationReport" in str(
        inspect.signature(functions["analyze_chat_history"]).return_annotation
    )
    # No public function of the module returns a sequence: nothing hands back a
    # history, modified or otherwise.
    assert set(functions) == {
        "analyze_chat_history",
        "_unreadable",
        "_turn_facts",
        "_shape_of",
        "_role_of",
        "_channel_value",
        "_channel_measure",
        "_tool_proposals",
        "_tool_call_is_complete",
        "_terminal_of",
        "_dropped_fields",
        "_text",
        "_safe_token",
    }


def test_embedding_paths_never_learn_about_history_normalization():
    for module in (embedding_adapter, embedding_recovery):
        source = inspect.getsource(module)
        assert "history_normalization" not in source
        assert "HistoryNormalization" not in source
        declared = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.arguments):
                declared.update(
                    arg.arg for arg in (*node.posonlyargs, *node.args, *node.kwonlyargs)
                )
        assert "history_normalization" not in declared

    seams = set()
    for owner in (BaseLLMAdapter, LlamaCppAdapter):
        for name, member in vars(owner).items():
            if not callable(member):
                continue
            try:
                parameters = inspect.signature(member).parameters
            except (TypeError, ValueError):
                continue
            if "history_normalization" in parameters:
                seams.add(f"{owner.__name__}.{name}")
    assert seams == {
        "BaseLLMAdapter.invoke_with_ctx",
        "BaseLLMAdapter.stream_with_ctx",
        "BaseLLMAdapter._describe_history",
        "LlamaCppAdapter.stream_with_metadata",
    }
    # Only the three generation seams accept it from a caller; the private member
    # reads the option and never starts a generation.
    public_seams = {name for name in seams if not name.split(".", 1)[1].startswith("_")}
    assert public_seams == {
        "BaseLLMAdapter.invoke_with_ctx",
        "BaseLLMAdapter.stream_with_ctx",
        "LlamaCppAdapter.stream_with_metadata",
    }
    assert "analyze_chat_history" not in str(
        inspect.getsource(BaseLLMAdapter.invoke_with_ctx)
    )


def test_detail_limit_bounds_the_described_turns_only():
    messages = [{"role": "assistant", "content": ""} for _ in range(40)]
    messages.append({"role": "assistant", "content": _ANSWER})

    report = analyze_chat_history(messages, HistoryNormalizationRequest(detail_limit=5))

    assert report.message_count == 41
    assert report.anomalous_candidate_count == 40
    assert len(report.anomalous_candidate_indices) == 40
    assert len(report.turns) == 5
    assert report.details_truncated is True
    assert [turn.index for turn in report.turns] == [0, 1, 2, 3, 4]


def test_public_surface_is_exported_and_additive():
    exported = set(runtime_llama.__all__)
    for name in (
        "HistoryNormalizationRequest",
        "HistoryNormalizationReport",
        "HistoryTurnFacts",
        "HistoryNormalizationError",
        "analyze_chat_history",
        "HISTORY_ANALYSIS_POLICY",
        "WITHHELD_POLICIES",
    ):
        assert name in exported, name
        assert hasattr(runtime_llama, name), name

    assert "history_normalization" in get_type_hints(LLMCallResult)
    assert "history_normalization" in get_type_hints(LLMStreamEvent)
    # The allow-list the analysis reports and the serialization uses are one fact.
    assert SERIALIZED_MESSAGE_FIELDS == (
        "name",
        "tool_calls",
        "tool_call_id",
        "function_call",
        "reasoning_content",
    )


def test_documentation_records_the_negative_conclusion_and_the_sdk_opt_in():
    history_doc = (_ROOT / "docs" / "HISTORY-NORMALIZATION.md").read_text(
        encoding="utf-8"
    )
    tool_doc = (_ROOT / "docs" / "TOOL-RECOVERY.md").read_text(encoding="utf-8")
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")

    assert "history_policy_not_admitted" in history_doc
    assert "17,900" in history_doc
    assert "unchanged" in history_doc
    # The negative conclusion names the evidence that would reopen the question.
    assert "anomalous_candidate_count" in history_doc
    for promise in ("enabled by default", "automatically drops"):
        assert promise not in history_doc

    # The SDK completion-integrity option used to be documented only for the relay.
    assert "IntegrityRecoveryRequest" in tool_doc
    assert "integrity_recovery" in tool_doc
    assert "shared" in tool_doc
    assert "docs/HISTORY-NORMALIZATION.md" in readme
