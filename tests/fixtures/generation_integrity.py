"""Synthetic SSE shapes for generation-integrity classification.

Every payload here is synthetic: identifiers, model names, timings and text are
invented for tests. The corpus records the *structural shape* of completations
that matter to the completion-integrity taxonomy, not any captured conversation,
endpoint or credential.

Provenance is declared per case and is deliberately coarse:

``observed``
    The structural shape (which channels carry data, which are empty, which
    terminal the stream reached) was seen from a real local runtime. The text
    inside is still synthetic.
``constructed``
    No instance of this shape was seen locally. The case exists so the taxonomy
    stays exhaustive and must never be reported as a reproduction.

Two taxonomy classes have no wire shape at all: cancellation and timeout are
produced by the calling path, so they carry ``frames=None`` and are exercised
through their own client-side checks instead.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

MODEL = "synthetic-model"
TOOL_NAME = "sample_tool"
TOOL_SCHEMA: Mapping[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Store one short value.",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
            "additionalProperties": False,
        },
    },
}

USAGE = {
    "prompt_tokens": 11,
    "completion_tokens": 7,
    "total_tokens": 18,
    "completion_tokens_details": {"reasoning_tokens": 3},
}
TIMINGS = {"predicted_ms": 42.5}


def frame(
    delta: Any = None, *, finish: str | None = None, **extra: Any
) -> dict[str, Any]:
    """One SSE chunk: a choice with its delta and optional finish reason."""
    payload: dict[str, Any] = {
        "id": "chatcmpl-synthetic",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "delta": {} if delta is None else deepcopy(delta),
                "finish_reason": finish,
            }
        ],
    }
    payload.update(deepcopy(extra))
    return payload


def role_frame() -> dict[str, Any]:
    return frame({"role": "assistant", "content": ""})


def reasoning_frame(text: str) -> dict[str, Any]:
    return frame({"reasoning_content": text, "reasoning": text})


def text_frame(text: str) -> dict[str, Any]:
    return frame({"content": text})


def tool_name_frame(name: str, *, call_id: str = "call-synthetic-1") -> dict[str, Any]:
    return frame(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name},
                }
            ]
        }
    )


def tool_arguments_frame(fragment: str) -> dict[str, Any]:
    return frame({"tool_calls": [{"index": 0, "function": {"arguments": fragment}}]})


def usage_frame() -> dict[str, Any]:
    return {"choices": [], "usage": deepcopy(USAGE), "timings": deepcopy(TIMINGS)}


def terminal(finish: str) -> dict[str, Any]:
    return frame(finish=finish)


def _sequence(*chunks: dict[str, Any]) -> list[dict[str, Any]]:
    return [role_frame(), *chunks, usage_frame()]


CASES: tuple[Mapping[str, Any], ...] = (
    {
        "name": "final_content",
        "expected_class": "final_content",
        "provenance": "observed",
        "frames": _sequence(
            reasoning_frame("planning "), text_frame("alpha result"), terminal("stop")
        ),
    },
    {
        "name": "reasoning_then_valid_tool_call",
        "expected_class": "valid_tool_call",
        "provenance": "observed",
        "frames": _sequence(
            reasoning_frame("planning "),
            tool_name_frame(TOOL_NAME),
            tool_arguments_frame('{"value": '),
            tool_arguments_frame('"alpha"}'),
            terminal("tool_calls"),
        ),
    },
    {
        "name": "reasoning_only",
        "expected_class": "reasoning_only",
        "provenance": "observed",
        "frames": _sequence(
            reasoning_frame("nothing further to add"), terminal("stop")
        ),
    },
    {
        "name": "empty_completion",
        "expected_class": "empty_completion",
        "provenance": "constructed",
        "frames": _sequence(terminal("stop")),
    },
    {
        "name": "output_budget_exhausted",
        "expected_class": "output_budget_exhausted",
        "provenance": "observed",
        "frames": _sequence(reasoning_frame("planning "), terminal("length")),
    },
    {
        "name": "invalid_tool_proposal",
        "expected_class": "invalid_tool_proposal",
        "provenance": "observed",
        "frames": _sequence(
            reasoning_frame("planning "),
            tool_name_frame(TOOL_NAME),
            tool_arguments_frame('{"value": "untrunc'),
            terminal("tool_calls"),
        ),
    },
    {
        "name": "transport_interrupted",
        "expected_class": "transport_interrupted",
        "provenance": "observed",
        "frames": [role_frame(), reasoning_frame("planning ")],
        "truncated": True,
    },
    {
        "name": "runaway_repetition",
        "expected_class": "runaway_repetition",
        "provenance": "constructed",
        # The runtime ends this stream normally; the repetition is detected on the
        # client side, so the terminal alone must not decide the class.
        "frames": _sequence(
            *[text_frame(" alpha alpha alpha") for _ in range(24)], terminal("stop")
        ),
    },
    {
        "name": "content_filter",
        "expected_class": "content_filter",
        "provenance": "constructed",
        "frames": _sequence(reasoning_frame("planning "), terminal("content_filter")),
    },
    {
        "name": "cancelled",
        "expected_class": "cancelled",
        "provenance": "constructed",
        "frames": None,
    },
    {
        "name": "timeout",
        "expected_class": "timeout",
        "provenance": "constructed",
        "frames": None,
    },
    {
        "name": "published_text_then_reasoning_only",
        "expected_class": "final_content",
        "provenance": "constructed",
        "frames": _sequence(
            text_frame("alpha result"),
            reasoning_frame("nothing further to add"),
            terminal("stop"),
        ),
    },
)

CASES_BY_NAME: dict[str, Mapping[str, Any]] = {case["name"]: case for case in CASES}

TAXONOMY_CLASSES: frozenset[str] = frozenset(
    {
        "final_content",
        "valid_tool_call",
        "reasoning_only",
        "empty_completion",
        "output_budget_exhausted",
        "invalid_tool_proposal",
        "transport_interrupted",
        "cancelled",
        "timeout",
        "runaway_repetition",
        "content_filter",
    }
)


def sse_body(case: Mapping[str, Any]) -> str:
    """Serialize one case as the exact SSE body a runtime would send.

    A case marked ``truncated`` stops without a terminal chunk and without the
    ``[DONE]`` sentinel, which is what an interrupted transport looks like.
    """
    frames = case.get("frames")
    if frames is None:
        raise ValueError("this case has no wire shape")
    body = "".join("data: " + _dump(frame) + "\n\n" for frame in frames)
    if not case.get("truncated"):
        body += "data: [DONE]\n\n"
    return body


def _dump(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
