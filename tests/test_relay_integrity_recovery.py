"""Deterministic evidence for the relay-side recovery knob.

Every case runs against local synthetic native servers and a temporary audit
file. No request reaches a real runtime, no model is loaded, and no operator
audit archive is read. The live check on the restarted relay is a separate
obligation and is never represented here as having happened.
"""

from __future__ import annotations

import pytest

import runtime_llama.relay.service as relay_service
from runtime_llama.errors import (
    LLMCancelledError,
    LLMIntegrityRecoveryError,
    LLMToolRecoveryError,
)
from runtime_llama.integrity_recovery import IntegrityRecoveryRequest
from runtime_llama.relay.config import (
    RelayConfigError,
    RelayConfigStore,
    default_config,
)
from runtime_llama.relay.protocol import map_error
from runtime_llama.usage import LLMToolRecoveryAttempt, LLMToolRecoveryReport
from test_relay_api import (  # noqa: F401  (the aliased name is a reused fixture)
    _chunk,
    client,
    config_for,
    native_servers,
    token,
)

__all__ = ["native_servers"]


CHAT = {"model": "chat-model", "messages": [{"role": "user", "content": "ask"}]}
ANSWER = "SYNTHETIC-RELAY-ANSWER"
EMPTY_COMPLETION = [_chunk(finish="stop")]
FINAL_CONTENT = [_chunk(content=ANSWER), _chunk(finish="stop")]
OUTPUT_BUDGET = [_chunk(content="SYNTHETIC-PARTIAL"), _chunk(finish="length")]


def _recovery_config(
    *, enabled=True, max_corrections=1, endpoints=(("http://127.0.0.1:1", {}),)
):
    config = config_for(*endpoints)
    config["chat_recovery"] = {
        "enabled": enabled,
        "max_corrections": max_corrections,
    }
    return config


def _start(native_servers, tmp_path, *, responses=None, config=None):
    """One relay over one synthetic native server, plus its request state."""
    if config is None:
        upstream, state = native_servers(responses=responses)
        config = config_for((upstream, {}))
    else:
        state = {"posts": []}
    config_path = tmp_path / "relay.json"
    return RelayConfigStore(config_path, config), config_path, state


def _service(store):
    return relay_service.RelayService(store)


def _summaries(api):
    return api.get("/api/admin/telemetry", headers=token(api)).json()["recent"]


def _generations(api):
    events = api.get("/api/admin/audit", headers=token(api)).json()["events"]
    return list(reversed([row for row in events if row["phase"] == "generation"]))


def _dropped(api):
    """Rows the store refused to keep.

    A reason outside the audit vocabulary is dropped rather than stored, so a new
    error code must be checked here and not only counted.
    """
    return api.get("/api/admin/audit", headers=token(api)).json()["dropped_events"]


def _record_requests(monkeypatch):
    """Watch the one decision the relay makes, keeping the real request type.

    The wrapper returns the library's own request object, so the governed path is
    exercised for real; only the construction is observed.
    """
    seen = []

    def build(**kwargs):
        seen.append(dict(kwargs))
        return IntegrityRecoveryRequest(**kwargs)

    monkeypatch.setattr(relay_service, "IntegrityRecoveryRequest", build)
    return seen


# --------------------------------------------------------------------------
# Configuration: one explicit knob, off unless it says otherwise.
# --------------------------------------------------------------------------


def test_absent_section_is_exactly_todays_relay(native_servers, tmp_path, monkeypatch):
    """No section, no opt-in: one native call and nothing new to observe."""
    seen = _record_requests(monkeypatch)
    store, _path, state = _start(
        native_servers, tmp_path, responses=lambda *_: FINAL_CONTENT
    )
    service = _service(store)
    with client(service=service) as (api, _app):
        response = api.post("/v1/chat/completions", json=CHAT)
        assert response.is_success, response.text
        summary = _summaries(api)[0]
        assert api.post(
            "/v1/chat/completions", json={**CHAT, "stream": True}
        ).is_success
    service.close()

    assert seen == []
    assert len(state["posts"]) == 2
    assert "integrity_recovery" not in summary
    assert summary["integrity"]["classification"] == "final_content"
    # The existing summary contract gained nothing: no ledger exists for a
    # generation that was never asked to correct anything.
    assert "corrections_used" not in summary
    assert "max_corrections" not in summary


@pytest.mark.parametrize("enabled", [True, False])
def test_enabled_and_disabled_sections_are_both_accepted(tmp_path, enabled):
    store = RelayConfigStore(
        tmp_path / "relay.json",
        _recovery_config(enabled=enabled, max_corrections=3),
    )
    assert store.snapshot().chat_recovery() == {
        "enabled": enabled,
        "max_corrections": 3,
    }


@pytest.mark.parametrize(
    ("section", "code"),
    [
        (True, "relay_chat_recovery_must_be_object"),
        ("yes", "relay_chat_recovery_must_be_object"),
        ({"enabled": True}, "relay_chat_recovery_fields_incomplete"),
        ({"max_corrections": 1}, "relay_chat_recovery_fields_incomplete"),
        (
            {"enabled": "true", "max_corrections": 1},
            "relay_chat_recovery_enabled_invalid",
        ),
        ({"enabled": 1, "max_corrections": 1}, "relay_chat_recovery_enabled_invalid"),
        (
            {"enabled": True, "max_corrections": 0},
            "relay_chat_recovery_max_corrections_invalid",
        ),
        (
            {"enabled": True, "max_corrections": 4},
            "relay_chat_recovery_max_corrections_invalid",
        ),
        (
            {"enabled": True, "max_corrections": True},
            "relay_chat_recovery_max_corrections_invalid",
        ),
        (
            {"enabled": True, "max_corrections": 1.0},
            "relay_chat_recovery_max_corrections_invalid",
        ),
        (
            {"enabled": True, "max_corrections": "1"},
            "relay_chat_recovery_max_corrections_invalid",
        ),
        (
            {"enabled": True, "max_corrections": 1, "temperature": 0},
            "relay_chat_recovery_fields_invalid",
        ),
    ],
)
def test_invalid_recovery_sections_are_refused_without_a_new_revision(
    tmp_path, section, code
):
    """A rejected section leaves the revision in force, unmodified.

    The budget is never inferred: a naked boolean states no finite ceiling, so it
    is refused rather than read as the default, exactly as in the SDK.
    """
    valid = _recovery_config()
    store = RelayConfigStore(tmp_path / "relay.json", valid)
    before = store.snapshot()

    broken = _recovery_config()
    broken["chat_recovery"] = section
    with pytest.raises(RelayConfigError) as caught:
        store.replace(before.revision, broken)
    assert str(caught.value) == code

    after = store.snapshot()
    assert after.revision == before.revision
    assert after.config == before.config
    assert after.chat_recovery() == {"enabled": True, "max_corrections": 1}

    with pytest.raises(RelayConfigError) as created:
        RelayConfigStore(tmp_path / "other.json", broken)
    assert str(created.value) == code


def test_default_config_stays_off_and_an_existing_file_gains_the_default(tmp_path):
    """An operator file written before this section behaves as today."""
    assert default_config()["chat_recovery"] == {"enabled": False, "max_corrections": 1}
    legacy = config_for(("http://127.0.0.1:8099", {}))
    legacy.pop("chat_recovery", None)
    store = RelayConfigStore(tmp_path / "relay.json", legacy)
    assert store.snapshot().chat_recovery() == {"enabled": False, "max_corrections": 1}
    assert store.snapshot().public()["config"]["chat_recovery"] == {
        "enabled": False,
        "max_corrections": 1,
    }


# --------------------------------------------------------------------------
# The one decision, on both generation paths.
# --------------------------------------------------------------------------


def test_enabled_section_reaches_both_generation_paths(
    native_servers, tmp_path, monkeypatch
):
    seen = _record_requests(monkeypatch)
    upstream, state = native_servers(responses=lambda *_: FINAL_CONTENT)
    store = RelayConfigStore(
        tmp_path / "relay.json", _recovery_config(endpoints=((upstream, {}),))
    )
    service = _service(store)
    with client(service=service) as (api, _app):
        assert api.post("/v1/chat/completions", json=CHAT).is_success
        streamed = api.post("/v1/chat/completions", json={**CHAT, "stream": True})
        assert streamed.is_success, streamed.text
        summary = _summaries(api)[0]
    service.close()

    assert seen == [{"max_corrections": 1}, {"max_corrections": 1}]
    assert len(state["posts"]) == 2
    # Nothing was anomalous, so the ledger says so instead of implying a retry.
    assert summary["integrity_recovery"] == {
        "requested": True,
        "max_corrections": 1,
        "corrections_used": 0,
        "exhausted": False,
        "classification": "final_content",
    }


def test_embedding_requests_never_receive_the_chat_knob(
    native_servers, tmp_path, monkeypatch
):
    seen = _record_requests(monkeypatch)
    chat, chat_state = native_servers(responses=lambda *_: FINAL_CONTENT)
    other, other_state = native_servers(kind="embedding")
    store = RelayConfigStore(
        tmp_path / "relay.json",
        _recovery_config(endpoints=((chat, {}), (other, {}))),
    )
    service = _service(store)
    with client(service=service) as (api, _app):
        assert api.post("/v1/chat/completions", json=CHAT).is_success
        embedded = api.post(
            "/v1/embeddings", json={"model": "embedding-model", "input": ["synthetic"]}
        )
        assert embedded.is_success, embedded.text
    service.close()

    assert seen == [{"max_corrections": 1}]
    assert [path for path, _body, _auth in chat_state["posts"]] == [
        "/v1/chat/completions"
    ]
    assert [path for path, _body, _auth in other_state["posts"]] == ["/v1/embeddings"]


# --------------------------------------------------------------------------
# The typed outcomes, in closed relay codes.
# --------------------------------------------------------------------------


def _report(*, corrections_used=0, exhausted=False, max_corrections=1):
    """A ledger the library itself would accept for this invocation.

    Exhaustion is a fact about the ledger, not a label: the last attempt has to
    be the correction at the declared ceiling and it must not have been accepted.
    """
    count = max_corrections + 1 if exhausted else corrections_used + 1
    attempts = tuple(
        LLMToolRecoveryAttempt(
            index=index,
            outcome="accepted"
            if not exhausted and index == count - 1
            else "integrity_unusable",
        )
        for index in range(count)
    )
    return LLMToolRecoveryReport(attempts, exhausted, 1.0, max_corrections)


@pytest.mark.parametrize(
    ("reason", "message", "status", "code"),
    [
        (
            "shared_correction_budget_exhausted",
            "integrity_recovery_exhausted",
            502,
            "relay_integrity_recovery_exhausted",
        ),
        (
            "class_not_correctable",
            "integrity_recovery_denied",
            502,
            "relay_integrity_recovery_refused",
        ),
        (
            "server_tool_activity_possible",
            "integrity_recovery_denied",
            502,
            "relay_integrity_recovery_refused",
        ),
        (
            "content_already_published",
            "integrity_recovery_denied",
            422,
            "relay_integrity_content_already_published",
        ),
    ],
)
def test_recovery_failures_keep_closed_relay_codes(reason, message, status, code):
    error = LLMIntegrityRecoveryError(
        message,
        classification="empty_completion",
        reason=reason,
        tool_recovery=_report(),
        content_already_streamed=reason == "content_already_published",
    )
    mapped = map_error(error)
    assert (mapped.status, mapped.code) == (status, code)
    assert mapped.details == {
        "classification": "empty_completion",
        "recovery_reason": reason,
    }


def test_other_typed_failures_are_not_relabelled():
    """The new codes do not swallow the outcomes that already had names."""
    assert (
        map_error(LLMCancelledError()).status,
        map_error(LLMCancelledError()).code,
    ) == (
        499,
        "relay_request_cancelled",
    )
    tool_failure = LLMToolRecoveryError(
        "tool_recovery_exhausted",
        tool_recovery=_report(exhausted=True, max_corrections=3),
    )
    assert map_error(tool_failure).code == "tool_recovery_exhausted"


def test_exhaustion_spends_only_the_declared_budget_on_one_endpoint(
    native_servers, tmp_path
):
    """No compensatory fallback: the other endpoint is never asked."""
    chat, chat_state = native_servers(responses=lambda *_: EMPTY_COMPLETION)
    other, other_state = native_servers(kind="embedding")
    store = RelayConfigStore(
        tmp_path / "relay.json", _recovery_config(endpoints=((chat, {}), (other, {})))
    )
    service = _service(store)
    with client(service=service) as (api, _app):
        response = api.post("/v1/chat/completions", json=CHAT)
        assert response.status_code == 502
        payload = response.json()["error"]
        summary = _summaries(api)[0]
    service.close()

    assert payload["code"] == "relay_integrity_recovery_exhausted"
    assert payload["message"] == "relay_integrity_recovery_exhausted"
    # One original attempt plus the one authorized correction, then the refusal.
    assert len(chat_state["posts"]) == 2
    assert other_state["posts"] == []
    recovery = summary["integrity_recovery"]
    assert recovery["reason"] == "shared_correction_budget_exhausted"
    assert recovery["classification"] == "empty_completion"
    assert recovery["max_corrections"] == 1
    assert recovery["exhausted"] is True


def test_refusal_and_exhaustion_produce_one_audit_row(native_servers, tmp_path):
    chat, _state = native_servers(responses=lambda *_: EMPTY_COMPLETION)
    store = RelayConfigStore(
        tmp_path / "relay.json", _recovery_config(endpoints=((chat, {}),))
    )
    service = _service(store)
    with client(service=service) as (api, _app):
        assert api.post("/v1/chat/completions", json=CHAT).status_code == 502
        rows = _generations(api)
        dropped = _dropped(api)
    service.close()

    assert dropped == 0
    assert [(row["outcome"], row["reason"]) for row in rows] == [
        ("failed", "relay_integrity_recovery_exhausted")
    ]
    assert all(row["source"] == "relay_inference" for row in rows)


def test_accepted_correction_is_visible_with_one_row_per_generation(
    native_servers, tmp_path
):
    """The corrected answer is reported, and only published once."""

    def frames(index, _request):
        return EMPTY_COMPLETION if index == 0 else FINAL_CONTENT

    chat, state = native_servers(responses=frames)
    store = RelayConfigStore(
        tmp_path / "relay.json", _recovery_config(endpoints=((chat, {}),))
    )
    service = _service(store)
    with client(service=service) as (api, _app):
        response = api.post("/v1/chat/completions", json=CHAT)
        assert response.is_success, response.text
        published = response.json()["choices"][0]["message"]["content"]
        summary = _summaries(api)[0]
        rows = _generations(api)
        dropped = _dropped(api)
    service.close()

    assert dropped == 0

    assert published == ANSWER
    assert published.count(ANSWER) == 1
    assert len(state["posts"]) == 2
    assert summary["corrections_used"] == 1
    assert summary["max_corrections"] == 1
    assert summary["integrity_recovery"] == {
        "requested": True,
        "max_corrections": 1,
        "corrections_used": 1,
        "exhausted": False,
        "classification": "final_content",
    }
    assert [(row["outcome"], row["reason"]) for row in rows] == [
        ("completed", "final_content")
    ]


def test_never_correctable_class_reports_the_typed_refusal(native_servers, tmp_path):
    """The disclosed deviation, made visible instead of hidden.

    Without the opt-in this generation ends in the withheld partial text with a
    length terminal. With it, the caller asked for a complete answer, so the relay
    reports the typed refusal instead of a truncated success.
    """
    chat, state = native_servers(responses=lambda *_: OUTPUT_BUDGET)
    store = RelayConfigStore(
        tmp_path / "relay.json", _recovery_config(endpoints=((chat, {}),))
    )
    service = _service(store)
    with client(service=service) as (api, _app):
        response = api.post("/v1/chat/completions", json=CHAT)
        payload = response.json()["error"]
        rows = _generations(api)
        dropped = _dropped(api)
    service.close()

    assert dropped == 0
    assert response.status_code == 502
    assert payload["code"] == "relay_integrity_recovery_refused"
    assert payload["details"] == {
        "classification": "output_budget_exhausted",
        "recovery_reason": "class_not_correctable",
    }
    assert len(state["posts"]) == 1
    assert [(row["outcome"], row["reason"]) for row in rows] == [
        ("failed", "relay_integrity_recovery_refused")
    ]


def test_a_new_revision_changes_the_next_invocation_only(
    native_servers, tmp_path, monkeypatch
):
    """The knob takes effect through configuration, with no process change here.

    The live check on the restarted relay is a separate obligation: this only
    shows that a new revision is what flips the decision, and that it does not
    touch the invocation already in flight.
    """
    seen = _record_requests(monkeypatch)
    upstream, state = native_servers(responses=lambda *_: FINAL_CONTENT)
    store = RelayConfigStore(tmp_path / "relay.json", config_for((upstream, {})))
    service = _service(store)
    with client(service=service) as (api, _app):
        assert api.post("/v1/chat/completions", json=CHAT).is_success
        assert seen == []

        config = store.snapshot().config
        config["chat_recovery"] = {"enabled": True, "max_corrections": 2}
        # The service's own replacement path is what advances the configuration
        # generation the next invocation is routed through.
        service.replace_config(store.snapshot().revision, config)

        assert api.post("/v1/chat/completions", json=CHAT).is_success
        assert seen == [{"max_corrections": 2}]
        assert _summaries(api)[0]["integrity_recovery"]["max_corrections"] == 2
    service.close()

    assert len(state["posts"]) == 2
