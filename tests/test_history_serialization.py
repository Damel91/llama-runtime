"""Characterization of the history a caller hands to a chat generation.

These tests pin what the runtime is told about an existing conversation today,
before any opt-in normalization exists. They assert structure only: roles, keys,
object identity and the codes that are raised. Nothing here compares generated
text, and no request reaches a runtime.

Two serializations are pinned separately because they are two implementations
with different consequences.

*   :meth:`LlamaCppAdapter._chat_messages` deep-copies each mapping message,
    keeps every mapping key, keeps only a declared allow-list of attributes for
    object messages, and refuses roles outside its role vocabulary.
*   :meth:`BaseLLMAdapter._chat_messages` projects role and content only, shares
    the caller's content object instead of copying it, and folds every
    unrecognized role into ``user`` without raising.

A change to any assertion below changes what the runtime sees about the
conversation, so it has to be a deliberate decision and not a side effect of
touching the request path.
"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List

import pytest

from runtime_llama import BaseLLMAdapter
from runtime_llama.adapters.llama import LlamaCppAdapter

# The attributes an object message is allowed to keep. Anything else an object
# carries is dropped before the request is built.
ALLOWED_FIELDS = (
    "name",
    "tool_calls",
    "tool_call_id",
    "function_call",
    "reasoning_content",
)


class _NoTransport:
    """Enough of a client to build a request body; never contacted by these tests."""

    def close(self) -> None:  # pragma: no cover - defensive
        raise AssertionError("these characterization tests must not contact a runtime")


def _adapter() -> LlamaCppAdapter:
    return LlamaCppAdapter(model="synthetic-model", client=_NoTransport())  # type: ignore[arg-type]


class _BaseContractAdapter(BaseLLMAdapter):
    """A third-party adapter that does not override the contract serialization."""

    @property
    def role_id(self) -> str:
        return "synthetic-role"

    @property
    def model_name(self) -> str:
        return "synthetic-model"

    def invoke(self, messages: List) -> str:  # pragma: no cover - not exercised here
        return ""

    def stream(self, messages: List) -> Iterator[str]:  # pragma: no cover
        yield ""

    def is_ready(self) -> bool:  # pragma: no cover
        return True

    def health_status(self) -> Dict[str, Any]:  # pragma: no cover
        return {"healthy": True}


def test_llama_mapping_roles_are_normalized_with_aliases():
    adapter = _adapter()

    projected = adapter._chat_messages(
        [
            {"role": "HUMAN", "content": "first"},
            {"role": "AI", "content": "second"},
            {"role": "Tool", "content": "third", "tool_call_id": "call-1"},
            {"role": "developer", "content": "fourth"},
            {"role": "system"},
        ]
    )

    assert [item["role"] for item in projected] == [
        "user",
        "assistant",
        "tool",
        "developer",
        "system",
    ]
    # A missing content is an empty string, never a missing key or None.
    assert projected[-1]["content"] == ""
    # A mapping keeps every key it carries, including ones this library does not
    # model; only role is rewritten and content is defaulted.
    assert projected[2]["tool_call_id"] == "call-1"
    assert set(projected[0]) == {"role", "content"}


def test_llama_string_history_becomes_one_user_message():
    assert _adapter()._chat_messages("single question") == [
        {"role": "user", "content": "single question"}
    ]


def test_llama_refuses_unknown_roles_and_an_empty_history():
    adapter = _adapter()

    with pytest.raises(ValueError) as role_error:
        adapter._chat_messages([{"role": "moderator", "content": "synthetic"}])
    assert "llama_unsupported_message_role" in str(role_error.value)

    with pytest.raises(ValueError) as empty_error:
        adapter._chat_messages([])
    assert "llama_messages_required" in str(empty_error.value)

    with pytest.raises(ValueError) as shape_error:
        adapter._chat_messages(42)
    assert "llama_messages_must_be_text_or_sequence" in str(shape_error.value)


def test_llama_object_messages_keep_the_declared_allow_list():
    adapter = _adapter()
    tool_calls = [
        {"id": "call-1", "type": "function", "function": {"name": "synthetic"}}
    ]
    message = SimpleNamespace(
        role="assistant",
        content="visible",
        name="synthetic-assistant",
        tool_calls=tool_calls,
        function_call={"name": "synthetic"},
        reasoning_content="synthetic-reasoning",
        tool_call_id="call-1",
        trace_tag="synthetic-caller-trace",
        client_metadata={"turn": 3},
    )

    projected = adapter._chat_messages([message])

    assert projected[0]["role"] == "assistant"
    assert projected[0]["content"] == "visible"
    for field in ALLOWED_FIELDS:
        assert field in projected[0], field
    assert projected[0]["tool_calls"] == tool_calls
    # Anything outside the allow-list never reaches the runtime.
    assert "trace_tag" not in projected[0]
    assert "client_metadata" not in projected[0]
    assert set(projected[0]) == {"role", "content", *ALLOWED_FIELDS}


def test_llama_object_messages_read_the_allow_list_from_additional_kwargs():
    adapter = _adapter()
    message = SimpleNamespace(
        role="assistant",
        content="",
        additional_kwargs={
            "tool_calls": [{"id": "call-2"}],
            "reasoning_content": "synthetic-reasoning",
            "unexpected": "synthetic-value",
        },
    )

    projected = adapter._chat_messages([message])

    assert projected[0]["tool_calls"] == [{"id": "call-2"}]
    assert projected[0]["reasoning_content"] == "synthetic-reasoning"
    assert "unexpected" not in projected[0]


def test_llama_serialization_never_mutates_the_caller_history():
    adapter = _adapter()
    nested = {"synthetic": ["value"]}
    messages = [{"role": "user", "content": nested, "extra": {"turn": 1}}]
    before = deepcopy(messages)

    body = adapter._body(messages)

    # The caller's history is untouched and the prepared body is decoupled from
    # it, so later caller edits cannot change an in-flight request.
    assert messages == before
    assert body["messages"][0]["content"] is not nested
    assert body["messages"][0]["extra"] is not messages[0]["extra"]

    nested["synthetic"].append("late-edit")
    messages[0]["extra"]["turn"] = 2

    assert body["messages"][0]["content"] == {"synthetic": ["value"]}
    assert body["messages"][0]["extra"] == {"turn": 1}


def test_base_contract_projects_role_and_content_only():
    adapter = _BaseContractAdapter()
    content = ["synthetic", "content", "object"]
    message = {
        "role": "assistant",
        "content": content,
        "tool_calls": [{"id": "call-1"}],
        "tool_call_id": "call-1",
        "reasoning_content": "synthetic-reasoning",
        "name": "synthetic-assistant",
    }

    projected = adapter._chat_messages([message])

    # Neither a tool proposal nor reasoning survives this serialization, so an
    # adapter that does not override it cannot replay a tool conversation.
    assert projected == [{"role": "assistant", "content": content}]
    assert set(projected[0]) == {"role", "content"}
    # This path shares the caller's object instead of copying it.
    assert projected[0]["content"] is content


def test_base_contract_folds_unknown_roles_into_user_without_an_error():
    adapter = _BaseContractAdapter()

    projected = adapter._chat_messages(
        [
            {"role": "human", "content": "a"},
            {"role": "ai", "content": "b"},
            {"role": "system", "content": "c"},
            {"role": "tool", "content": "d"},
            {"role": "developer", "content": "e"},
            {"role": "moderator", "content": "f"},
        ]
    )

    assert [item["role"] for item in projected] == [
        "user",
        "assistant",
        "system",
        "tool",
        "user",
        "user",
    ]


def test_base_contract_accepts_an_empty_history_and_a_plain_string():
    adapter = _BaseContractAdapter()

    assert adapter._chat_messages([]) == []
    assert adapter._chat_messages(None) == []
    assert adapter._chat_messages("single question") == [
        {"role": "user", "content": "single question"}
    ]
