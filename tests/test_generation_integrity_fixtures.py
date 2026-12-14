"""The synthetic integrity corpus stays complete, well formed and content-free."""

from __future__ import annotations

import json
import re

import pytest

from fixtures.generation_integrity import (
    CASES,
    TAXONOMY_CLASSES,
    TOOL_NAME,
    TOOL_SCHEMA,
    sse_body,
)

FORBIDDEN_PATTERNS = (
    ("url", r"https?://"),
    ("client session id", r"\bses_[0-9a-zA-Z]"),
    ("client message id", r"\bmsg_[0-9a-zA-Z]"),
    ("api key", r"\bsk-[A-Za-z0-9]"),
    ("credential word", r"\b(api[_-]?key|authorization|bearer|password|token)\b"),
    ("long opaque identifier", r"[0-9a-f]{16,}"),
    ("tailnet host", r"\.ts\.net\b"),
    ("loopback host", r"\b(127\.0\.0\.1|localhost|0\.0\.0\.0)\b"),
    ("private network host", r"\b192\.168\.\d+\.\d+\b"),
)


def _deltas(case):
    for chunk in case["frames"] or ():
        for choice in chunk.get("choices") or ():
            yield choice.get("delta") or {}


def _visible_text(case):
    return "".join(str(delta.get("content") or "") for delta in _deltas(case))


def _reasoning(case):
    return "".join(str(delta.get("reasoning_content") or "") for delta in _deltas(case))


def _tool_names(case):
    names = []
    for delta in _deltas(case):
        for call in delta.get("tool_calls") or ():
            name = (call.get("function") or {}).get("name")
            if name:
                names.append(name)
    return names


def test_every_taxonomy_class_has_at_least_one_case():
    covered = {case["expected_class"] for case in CASES}
    assert covered == set(TAXONOMY_CLASSES), sorted(set(TAXONOMY_CLASSES) ^ covered)


def test_case_names_are_unique_and_provenance_is_declared():
    names = [case["name"] for case in CASES]
    assert len(names) == len(set(names))
    for case in CASES:
        assert case["provenance"] in {"observed", "constructed"}, case["name"]


def test_wire_shapes_are_well_formed():
    for case in CASES:
        if case["frames"] is None:
            with pytest.raises(ValueError, match="no wire shape"):
                sse_body(case)
            continue
        body = sse_body(case)
        assert body.startswith("data: "), case["name"]
        for line in body.splitlines():
            if not line:
                continue
            assert line.startswith("data: "), case["name"]
            payload = line[len("data: ") :]
            if payload != "[DONE]":
                json.loads(payload)
        if case.get("truncated"):
            assert "[DONE]" not in body, case["name"]
            continue
        assert body.endswith("data: [DONE]\n\n"), case["name"]
        finishes = [
            choice.get("finish_reason")
            for chunk in case["frames"]
            for choice in chunk.get("choices") or ()
        ]
        assert any(finish for finish in finishes), case["name"]


def test_reasoning_only_case_carries_no_visible_channel():
    case = next(case for case in CASES if case["expected_class"] == "reasoning_only")
    assert _reasoning(case)
    assert _visible_text(case) == ""
    assert _tool_names(case) == []


def test_empty_completion_case_carries_no_channel_at_all():
    case = next(case for case in CASES if case["expected_class"] == "empty_completion")
    assert (
        _reasoning(case) == "" and _visible_text(case) == "" and _tool_names(case) == []
    )


def test_published_text_case_keeps_visible_content_before_the_anomalous_tail():
    case = next(
        case for case in CASES if case["name"] == "published_text_then_reasoning_only"
    )
    assert _visible_text(case) and _reasoning(case)


def test_tool_cases_only_ever_propose_the_declared_tool():
    declared = {TOOL_SCHEMA["function"]["name"]}
    assert TOOL_NAME in declared
    for case in CASES:
        for name in _tool_names(case):
            assert name in declared, (case["name"], name)


def test_corpus_carries_no_real_world_reference():
    corpus = json.dumps([dict(case) for case in CASES], ensure_ascii=False) + "".join(
        sse_body(case) for case in CASES if case["frames"] is not None
    )
    for label, pattern in FORBIDDEN_PATTERNS:
        assert not re.search(pattern, corpus, re.IGNORECASE), label


def test_synthetic_text_stays_short():
    for case in CASES:
        if case["frames"] is None:
            continue
        for chunk in case["frames"]:
            for choice in chunk.get("choices") or ():
                for key in ("content", "reasoning_content", "reasoning"):
                    value = (choice.get("delta") or {}).get(key)
                    if isinstance(value, str):
                        assert len(value) <= 80, (case["name"], key)
