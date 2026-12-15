"""Deterministic relay observations: completion class, provenance and session.

Every case runs against a local native HTTP server and a temporary audit file.
No test touches the operator's own audit archive, and no case needs a live
runtime. The synthetic labels here carry no model content by construction.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from runtime_llama.errors import (
    LLMBackendError,
    LLMCancelledError,
    LLMIntegrityRecoveryError,
    LLMRunawayError,
    LLMTimeoutError,
    LLMToolRecoveryError,
)
from runtime_llama.generation_integrity import GenerationIntegrity
from runtime_llama.relay.audit_store import AuditStore
from runtime_llama.relay.config import RelayConfigStore, default_config
from runtime_llama.relay.protocol import RelayError, map_error
from runtime_llama.relay.service import RelayService
from runtime_llama.usage import LLMToolRecoveryAttempt, LLMToolRecoveryReport
from test_relay_api import (  # noqa: F401  (the aliased name is a reused fixture)
    TOOLS,
    _chunk,
    client,
    config_for,
    inspect_delta,
    native_servers,
    token,
)

# The audit cases take the native-server fixture by name, so importing it here is
# a deliberate re-export rather than an unused binding.
__all__ = ["native_servers"]


CHAT = {"model": "chat-model", "messages": [{"role": "user", "content": "ask"}]}

# The retained schema is asserted literally on purpose: a new column would make
# the operator's existing archive fail to open, which is what this packet avoids.
SCHEMA_COLUMNS = (
    "id",
    "timestamp",
    "request_id",
    "correlation_id",
    "session_id",
    "session_source",
    "tool_call_id",
    "model",
    "runtime",
    "source",
    "tool_name",
    "phase",
    "outcome",
    "reason",
    "policy_version",
    "verified_scope",
    "attempt_index",
    "proposal_index",
    "destination_host",
    "destination_port",
    "destination_class",
    "connector_id",
)


def _start(native_servers, tmp_path, *, responses=None, config=None):
    if config is None:
        upstream, state = native_servers(responses=responses)
        config = config_for((upstream, {}))
    else:
        state = {"posts": []}
    config_path = tmp_path / "relay.json"
    service = RelayService(RelayConfigStore(config_path, config))
    return service, config_path, state


def _summaries(api):
    return api.get("/api/admin/telemetry", headers=token(api)).json()["recent"]


def _rows(observed):
    return list(reversed(observed["events"]))


def _audit(api, **filters):
    return api.get("/api/admin/audit", headers=token(api), params=filters).json()


def test_integrity_arrives_on_the_admin_summary(native_servers, tmp_path):
    service, _config, state = _start(native_servers, tmp_path)
    with client(service=service) as (api, _app):
        response = api.post("/v1/chat/completions", json=CHAT)
        assert response.is_success, response.text
        summary = _summaries(api)[0]
    service.close()

    assert len(state["posts"]) == 1
    integrity = summary["integrity"]
    assert integrity["classification"] == "final_content"
    assert integrity["provenance"] == "library"
    assert integrity["native_finish_reason"] == "stop"
    assert integrity["terminal_event_seen"] is True
    assert integrity["content_characters"] > 0
    # The existing summary contract is untouched by the new field.
    assert summary["status"] == "completed"
    assert summary["terminal_reason"]


def test_integrity_is_absent_when_no_attempt_reached_a_runtime(tmp_path):
    # A configuration with no runtime endpoint never starts an attempt, so no
    # completion class exists and none is invented.
    service, _config, _state = _start(None, tmp_path, config=default_config())
    with client(service=service) as (api, _app):
        response = api.post("/v1/chat/completions", json=CHAT)
        summary = _summaries(api)[0]
        rows = _rows(_audit(api))
    service.close()

    assert not response.is_success
    assert summary["status"] == "failed"
    assert "integrity" not in summary
    generation = [row for row in rows if row["phase"] == "generation"]
    assert [(row["outcome"], row["reason"]) for row in generation] == [
        ("failed", "relay_model_unavailable")
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_an_interrupted_transport_reports_its_class_without_a_terminal(
    native_servers, tmp_path, stream
):
    service, _config, _state = _start(
        native_servers,
        tmp_path,
        responses=lambda index, request: [_chunk(content="partial answer")],
    )
    with client(service=service) as (api, _app):
        response = api.post("/v1/chat/completions", json={**CHAT, "stream": stream})
        summary = _summaries(api)[0]
        rows = _rows(_audit(api))
    service.close()

    if not stream:
        # A streaming response has already begun, so an interruption there is
        # visible in the delivered stream and the observation, not in the status.
        assert not response.is_success
    assert summary["status"] == "failed"
    integrity = summary["integrity"]
    assert integrity["classification"] == "transport_interrupted"
    assert integrity["terminal_event_seen"] is False
    assert integrity["native_finish_reason"] is None
    assert integrity["transport_terminal_reason"] == "early_eof"
    # The durable row carries why the request failed, not a completion class.
    generation = [row for row in rows if row["phase"] == "generation"]
    assert [row["outcome"] for row in generation] == ["failed"]
    assert generation[0]["reason"] == summary["error_code"]


def test_reasoning_only_is_visible_as_a_completion_class(native_servers, tmp_path):
    service, _config, _state = _start(
        native_servers,
        tmp_path,
        responses=lambda index, request: [
            _chunk(reasoning="planning silently"),
            _chunk(finish="stop"),
        ],
    )
    with client(service=service) as (api, _app):
        response = api.post("/v1/chat/completions", json=CHAT)
        summary = _summaries(api)[0]
        rows = _rows(_audit(api))
    service.close()

    assert response.is_success
    assert summary["integrity"]["classification"] == "reasoning_only"
    generation = [row for row in rows if row["phase"] == "generation"]
    assert [(row["outcome"], row["reason"]) for row in generation] == [
        ("completed", "reasoning_only")
    ]


def test_declared_session_sources_are_distinguished(native_servers, tmp_path):
    service, _config, _state = _start(native_servers, tmp_path)
    with client(service=service) as (api, _app):
        api.post(
            "/v1/chat/completions",
            headers={"X-Relay-Audit-Session": "header-session"},
            json=CHAT,
        )
        api.post("/v1/chat/completions", json={**CHAT, "user": "body-session"})
        api.post(
            "/v1/chat/completions",
            headers={"X-Relay-Audit-Session": "header-wins"},
            json={**CHAT, "user": "body-loses"},
        )
        rows = _rows(_audit(api))
    service.close()

    declared = {
        (row["session_id"], row["session_source"])
        for row in rows
        if row["session_id"] is not None
    }
    assert declared == {
        ("header-session", "client_declared"),
        ("body-session", "client_declared_user"),
        ("header-wins", "client_declared"),
    }
    # Every row names at most one source, from the admitted vocabulary.
    assert {row["session_source"] for row in rows} <= {
        "client_declared",
        "client_declared_user",
    }


def test_rejected_and_undeclared_session_values_stay_absent(native_servers, tmp_path):
    service, _config, _state = _start(native_servers, tmp_path)
    with client(service=service) as (api, _app):
        api.post("/v1/chat/completions", json=CHAT)
        api.post("/v1/chat/completions", json={**CHAT, "user": "sk-secretvalue"})
        api.post("/v1/chat/completions", json={**CHAT, "user": "x" * 400})
        api.post("/v1/chat/completions", json={**CHAT, "user": 42})
        observed = _audit(api)
    service.close()

    rows = _rows(observed)
    assert rows
    # Nothing was derived: no declared value means no session on any row, and a
    # value the label validator rejects is omitted rather than transformed.
    assert all(row["session_id"] is None for row in rows)
    assert all(row["session_source"] is None for row in rows)
    assert observed["dropped_events"] == 0


def test_one_generation_row_per_chat_and_schema_unchanged(native_servers, tmp_path):
    service, config_path, _state = _start(native_servers, tmp_path)
    with client(service=service) as (api, _app):
        api.post("/v1/chat/completions", json=CHAT)
        api.post("/v1/chat/completions", json=CHAT)
        rows = _rows(_audit(api))
    service.close()

    generations = [row for row in rows if row["phase"] == "generation"]
    assert [(row["outcome"], row["reason"]) for row in generations] == [
        ("completed", "final_content"),
        ("completed", "final_content"),
    ]
    assert all(row["source"] == "relay_inference" for row in generations)
    # The row reused existing columns: same schema version and same columns, so
    # an archive written before this change still opens.
    archive = config_path.with_name(config_path.name + ".audit.sqlite3")
    with sqlite3.connect(archive) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert (
            tuple(
                item[1] for item in connection.execute("PRAGMA table_info(relay_audit)")
            )
            == SCHEMA_COLUMNS
        )


def test_generation_rows_survive_reopen(native_servers, tmp_path):
    service, config_path, _state = _start(
        native_servers,
        tmp_path,
        responses=lambda index, request: [_chunk(finish="stop")],
    )
    with client(service=service) as (api, _app):
        api.post(
            "/v1/chat/completions",
            headers={"X-Relay-Audit-Session": "restart-session"},
            json=CHAT,
        )
        observed = _audit(api)
    service.close()

    before = _rows(observed)
    reopened = RelayService(RelayConfigStore(config_path))
    with client(service=reopened) as (api, _app):
        after = _rows(_audit(api))
    reopened.close()

    generations = [row for row in after if row["phase"] == "generation"]
    assert [
        (row["outcome"], row["reason"], row["session_id"]) for row in generations
    ] == [("completed", "empty_completion", "restart-session")]
    # Reopening read the same rows, not a rewritten copy.
    assert before == [row for row in after if row["id"] <= max(r["id"] for r in before)]


def test_preexisting_rows_stay_readable_and_unwritten(native_servers, tmp_path):
    service, config_path, _state = _start(native_servers, tmp_path)
    archive = config_path.with_name(config_path.name + ".audit.sqlite3")
    with client(service=service) as (api, _app):
        api.post(
            "/v1/chat/completions",
            headers={"X-Relay-Audit-Session": "first-session"},
            json=CHAT,
        )
    service.close()

    def read_rows():
        store = AuditStore(archive)
        try:
            rows, _cursor = store.query({}, limit=100)
        finally:
            store.close()
        return sorted(rows, key=lambda row: row["id"])

    earlier = read_rows()
    assert earlier and all(row["session_id"] == "first-session" for row in earlier)

    # A second service opens the same archive and writes into it.
    later_service = RelayService(RelayConfigStore(config_path))
    with client(service=later_service) as (api, _app):
        api.post("/v1/chat/completions", json=CHAT)
    later_service.close()

    after = read_rows()
    retained = [row for row in after if row["request_id"] == earlier[0]["request_id"]]
    assert retained == earlier
    assert [
        row["id"] for row in after if row["id"] <= max(r["id"] for r in earlier)
    ] == [row["id"] for row in earlier]
    assert len(after) > len(earlier)


def test_recovery_exhaustion_keeps_its_reason_and_counters(native_servers, tmp_path):
    def broken(index, request):
        return [
            _chunk(tools=[inspect_delta(f"call-{index}", '{"wrong": ')]),
            _chunk(finish="tool_calls", usage={"completion_tokens": 7 + index}),
        ]

    service, _config, state = _start(native_servers, tmp_path, responses=broken)
    with client(service=service) as (api, _app):
        response = api.post("/v1/chat/completions", json={**CHAT, "tools": TOOLS})
        summary = _summaries(api)[0]
        rows = _rows(_audit(api))
    service.close()

    assert response.status_code == 502
    assert summary["error_code"] == "tool_recovery_exhausted"
    assert summary["corrections_used"] == 3
    assert summary["coordinator_elapsed_ms"] > 0
    # The tokens the discarded attempts consumed stay observable and separate
    # from any accepted usage.
    assert summary["observed_usage"] is not None
    assert summary["observed_usage"]["completion_tokens"] > 0
    assert summary["integrity"]["classification"] == "invalid_tool_proposal"
    assert summary["reasons"] == ["invalid_tool_arguments_json"] * 4
    # The existing budget still runs to exhaustion: no extra attempt appeared.
    assert len(state["posts"]) == 4
    generation = [row for row in rows if row["phase"] == "generation"]
    assert [(row["outcome"], row["reason"]) for row in generation] == [
        ("failed", "tool_recovery_exhausted")
    ]


def test_unsafe_stop_is_distinguishable_from_exhaustion():
    """The two recovery stops must not collapse into one diagnostic.

    No deterministic wire shape in this suite reaches a non-recoverable decision
    end to end: those decisions come from a native completed-call shape the local
    fixture does not emit. What is checked here is the real projection the relay
    applies to each stop, built from the real report and error types.
    """
    unsafe_report = LLMToolRecoveryReport(
        attempts=(
            LLMToolRecoveryAttempt(
                index=0, outcome="unsafe", reasons=("incomplete_tool_response",)
            ),
        )
    )
    exhausted_report = LLMToolRecoveryReport(
        attempts=tuple(
            LLMToolRecoveryAttempt(
                index=index,
                outcome="rejected",
                reasons=("invalid_tool_arguments_json",),
            )
            for index in range(4)
        ),
        exhausted=True,
    )

    unsafe = LLMToolRecoveryError("tool_recovery_unsafe", tool_recovery=unsafe_report)
    exhausted = LLMToolRecoveryError(
        "tool_recovery_exhausted", tool_recovery=exhausted_report
    )

    assert map_error(unsafe).code == "tool_protocol_error"
    assert map_error(exhausted).code == "tool_recovery_exhausted"
    assert [
        row["outcome"]
        for row in RelayService._tool_recovery_updates(unsafe_report)[
            "tool_recovery_attempts"
        ]
    ] == ["unsafe"]
    assert RelayService._tool_recovery_updates(unsafe_report)["corrections_used"] == 0
    assert (
        RelayService._tool_recovery_updates(exhausted_report)["corrections_used"] == 3
    )
    assert RelayService._tool_recovery_updates(exhausted_report)[
        "tool_recovery_attempts"
    ][-1]["reasons"] == ["invalid_tool_arguments_json"]


def test_audit_filters_and_export_read_the_generation_rows(native_servers, tmp_path):
    service, _config, _state = _start(native_servers, tmp_path)
    with client(service=service) as (api, _app):
        api.post(
            "/v1/chat/completions",
            headers={"X-Relay-Audit-Session": "filter-session"},
            json=CHAT,
        )
        filtered = _audit(api, session_id="filter-session", phase="generation")
        headers = token(api)
        exported = api.get(
            "/api/admin/audit/export",
            headers=headers,
            params={"session_id": "filter-session", "phase": "generation"},
        )
        observed = _audit(api)
    service.close()

    assert [(row["outcome"], row["reason"]) for row in filtered["events"]] == [
        ("completed", "final_content")
    ]
    assert [json.loads(line) for line in exported.text.splitlines()] == filtered[
        "events"
    ]
    assert observed["coverage"]["generation"] == "relay_inference"
    assert observed["dropped_events"] == 0


def test_the_console_can_name_the_new_observation():
    """The operator must be able to read the new facts in the shipped console."""
    with client() as (api, _app):
        page = api.get("/").text
        audit_js = api.get("/static/audit.js").text
        activity_js = api.get("/static/activity.js").text

    assert '<option value="generation">Generation</option>' in page
    assert 'generation: "Generation"' in audit_js
    assert 'relay_inference: "Relay inference"' in audit_js
    assert "client_declared_user" in audit_js
    for label in ("Completion class", "Class provenance", "Native finish reason"):
        assert label in activity_js


def test_the_console_names_the_authorized_correction():
    """A correction the operator paid for must be readable where they look.

    The console labels are checked in the shipped file rather than in a copy, so
    the assertion fails if the recovery facts stop being rendered from the summary
    the relay already produces.
    """
    with client() as (api, _app):
        activity_js = api.get("/static/activity.js").text

    for label in (
        "Completion class",
        "Recovery requested",
        "Recovery ceiling",
        "Recovery reason",
        "Corrections used",
    ):
        assert label in activity_js
    # Both request surfaces name the decision: the request card and the summary
    # grid that the recent-observation list uses.
    assert activity_js.count("integrity_recovery") >= 2


def test_every_reason_a_generation_row_can_carry_is_admitted(tmp_path):
    """A reason outside the store's vocabulary drops the row, so the vocabulary
    must cover every class and every error code this path can produce.

    The check writes through the real store rather than reading its constants, so
    it fails on the exact value a live generation would have lost.
    """
    report = LLMToolRecoveryReport(
        attempts=tuple(
            LLMToolRecoveryAttempt(
                index=index,
                outcome="rejected",
                reasons=("invalid_tool_arguments_json",),
            )
            for index in range(4)
        ),
        exhausted=True,
    )
    reachable = [
        LLMCancelledError("cancelled"),
        LLMTimeoutError("idle_timeout"),
        LLMRunawayError(diagnostics={"marker": "repeated"}),
        LLMToolRecoveryError("tool_recovery_exhausted", tool_recovery=report),
        LLMToolRecoveryError(
            "tool_recovery_exhausted",
            tool_recovery=report,
            content_already_streamed=True,
        ),
        # Every outcome an authorized integrity correction can end with: each one
        # becomes the generation row's reason, so an unlisted code drops the row.
        LLMIntegrityRecoveryError(
            "integrity_recovery_exhausted",
            classification="empty_completion",
            reason="shared_correction_budget_exhausted",
            tool_recovery=report,
        ),
        LLMIntegrityRecoveryError(
            "integrity_recovery_denied",
            classification="output_budget_exhausted",
            reason="class_not_correctable",
            tool_recovery=report,
        ),
        LLMIntegrityRecoveryError(
            "integrity_recovery_denied",
            classification="reasoning_only",
            reason="content_already_published",
            tool_recovery=report,
            content_already_streamed=True,
        ),
        LLMBackendError("model_unavailable"),
        LLMBackendError("model selection is ambiguous"),
        LLMBackendError("upstream rejected the request"),
        ValueError("bad request"),
        TypeError("bad type"),
        RuntimeError("unexpected"),
        RelayError(503, "relay_service_closed"),
        RelayError(503, "relay_resource_close_failed"),
        RelayError(404, "relay_model_unavailable"),
        RelayError(409, "relay_model_ambiguous"),
        RelayError(400, "relay_invalid_request"),
        RelayError(503, "relay_catalog_has_no_available_chat_models"),
        RelayError(503, "relay_access_environment_unavailable"),
        RelayError(502, "relay_event_after_terminal"),
        RelayError(502, "relay_stream_ended_without_terminal"),
    ]
    codes = {map_error(error).code for error in reachable}
    assert "relay_runaway_generation" in codes

    reasons = sorted(codes | {member.value for member in GenerationIntegrity})
    store = AuditStore(tmp_path / "reasons.sqlite3")
    try:
        for index, reason in enumerate(reasons):
            store.append(
                request_id=f"reason-{index}",
                correlation_id=f"reason-{index}",
                phase="generation",
                outcome="completed",
                source="relay_inference",
                reason=reason,
            )
        page, _ = store.query({}, limit=len(reasons))
    finally:
        store.close()
    assert {row["reason"] for row in page} == set(reasons)
