"""Deterministic evidence for the relay-side history-observation knob.

Every case runs against local synthetic native servers and a temporary audit
file. No request reaches a real runtime, no model is loaded and no operator audit
archive is read. The live check on the restarted relay is a separate obligation
recorded by ``probes/qualify_relay_history.py`` and is never represented here as
having happened.
"""

from __future__ import annotations

import inspect
import json
import pathlib
import sqlite3
from types import SimpleNamespace

import pytest

import runtime_llama.relay.service as relay_service
from runtime_llama.history_analysis import (
    MAX_HISTORY_DETAIL_TURNS,
    HistoryNormalizationError,
    HistoryNormalizationRequest,
)
from runtime_llama.relay.config import (
    RelayConfigError,
    RelayConfigStore,
    default_config,
)
from runtime_llama.relay.protocol import map_error, parse_chat
from runtime_llama.relay.state import _SUMMARY_FIELDS
from test_relay_api import (  # noqa: F401  (the aliased names are reused fixtures)
    _chunk,
    client,
    config_for,
    native_servers,
    token,
)

__all__ = ["native_servers"]

MARKER = "SYNTHETIC-RELAY-MARKER-NEVER-REPORTED"
ANSWER = "SYNTHETIC-RELAY-ANSWER"
CHAT = {
    "model": "chat-model",
    "messages": [
        {"role": "system", "content": "SYNTHETIC-RELAY-INSTRUCTION"},
        {"role": "user", "content": f"SYNTHETIC-RELAY-QUESTION {MARKER}"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "SYNTHETIC-RELAY-FOLLOW-UP"},
    ],
}
FINAL_CONTENT = [_chunk(content=ANSWER), _chunk(finish="stop")]

# The retained archive is asserted literally on purpose: a new column would make
# the operator's existing file fail to open, and the audit obligation here is that
# a history description never becomes a stored column.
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

# A stored row is comparable across runs once its per-run identity is set aside.
VOLATILE_ROW_FIELDS = frozenset({"id", "timestamp", "request_id", "correlation_id"})


def _row_projection(rows):
    return tuple(
        tuple(sorted((k, v) for k, v in row.items() if k not in VOLATILE_ROW_FIELDS))
        for row in rows
    )


def _config(*, enabled=True, detail_limit=8):
    """A valid config with the knob in a chosen state, for store-only cases."""
    config = config_for(("http://127.0.0.1:1", {}))
    config["chat_history"] = {"enabled": enabled, "detail_limit": detail_limit}
    return config


def _service(store):
    return relay_service.RelayService(store)


def _summaries(api):
    return api.get("/api/admin/telemetry", headers=token(api)).json()["recent"]


def _audit(api):
    return api.get("/api/admin/audit", headers=token(api)).json()


def _generations(events):
    return list(reversed([row for row in events if row["phase"] == "generation"]))


def _record_requests(monkeypatch):
    """Watch the one decision the relay makes, keeping the library's real request.

    The wrapper returns the real request object, so the governed path is exercised
    for real and only its construction is observed.
    """
    seen = []

    def build(**kwargs):
        seen.append(dict(kwargs))
        return HistoryNormalizationRequest(**kwargs)

    monkeypatch.setattr(relay_service, "HistoryNormalizationRequest", build)
    return seen


def _ask_twice(api):
    assert api.post("/v1/chat/completions", json=CHAT).is_success
    assert api.post("/v1/chat/completions", json={**CHAT, "stream": True}).is_success


# --------------------------------------------------------------------------
# The default state and body identity.
# --------------------------------------------------------------------------


def test_absent_section_is_exactly_todays_relay(native_servers, tmp_path, monkeypatch):
    seen = _record_requests(monkeypatch)
    upstream, state = native_servers(responses=lambda *_: FINAL_CONTENT)
    store = RelayConfigStore(tmp_path / "relay.json", config_for((upstream, {})))
    service = _service(store)
    with client(service=service) as (api, _app):
        _ask_twice(api)
        summary = _summaries(api)[0]
    service.close()

    assert seen == []
    assert len(state["posts"]) == 2
    # Absent means absent: not false, not an empty object.
    assert "history_normalization" not in summary
    assert summary["integrity"]["classification"] == "final_content"


def test_disabled_section_is_the_same_request(native_servers, tmp_path, monkeypatch):
    seen = _record_requests(monkeypatch)
    upstream, state = native_servers(responses=lambda *_: FINAL_CONTENT)
    config = config_for((upstream, {}))
    config["chat_history"] = {"enabled": False, "detail_limit": 8}
    store = RelayConfigStore(tmp_path / "relay.json", config)
    service = _service(store)
    with client(service=service) as (api, _app):
        _ask_twice(api)
        summary = _summaries(api)[0]
    service.close()

    assert seen == []
    assert len(state["posts"]) == 2
    assert "history_normalization" not in summary


def test_enabled_section_describes_without_changing_anything(
    native_servers, tmp_path, monkeypatch
):
    """The same conversation with the knob on: same body, two native calls, counts."""
    seen = _record_requests(monkeypatch)
    upstream, state = native_servers(responses=lambda *_: FINAL_CONTENT)
    config = config_for((upstream, {}))
    config["chat_history"] = {"enabled": True, "detail_limit": 8}
    store = RelayConfigStore(tmp_path / "relay.json", config)
    service = _service(store)
    with client(service=service) as (api, _app):
        _ask_twice(api)
        summary = _summaries(api)[0]
        audit = _audit(api)
    service.close()

    # Blocking and streaming each made exactly one native call, and the body the
    # runtime saw is the conversation the client asked for, unchanged.
    bodies = [post[1] for post in state["posts"]]
    assert len(bodies) == 2
    assert bodies[0] == bodies[1]
    assert bodies[0]["messages"] == CHAT["messages"]
    assert seen == [{"detail_limit": 8}, {"detail_limit": 8}]

    history = summary["history_normalization"]
    assert history["outcome"] == "observed"
    assert history["reason"] == ""
    assert history["message_count"] == 4
    assert history["assistant_turn_count"] == 1
    # The empty assistant turn with no stored terminal is the one candidate here.
    assert history["anomalous_candidate_count"] == 1
    assert history["dropped_field_count"] == 0
    assert history["details_truncated"] is False
    # No per-turn list and no role breakdown: a caller cannot see the history in
    # counts and infer its shape.
    for key in (
        "turns",
        "role_counts",
        "shape_counts",
        "anomalous_candidate_indices",
        "dropped_field_names",
    ):
        assert key not in history
    # Nothing in the telemetry is content from the conversation.
    assert MARKER not in json.dumps(summary)
    assert ANSWER not in json.dumps(summary)

    # One content-free generation row per request, and nothing dropped.
    assert audit["dropped_events"] == 0
    assert len(_generations(audit["events"])) == 2


# --------------------------------------------------------------------------
# Configuration vocabulary and the per-model override.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "code"),
    [
        (True, "relay_chat_history_must_be_object"),
        ("yes", "relay_chat_history_must_be_object"),
        (None, "relay_chat_history_must_be_object"),
        ({"enabled": True}, "relay_chat_history_fields_incomplete"),
        ({"detail_limit": 8}, "relay_chat_history_fields_incomplete"),
        ({"enabled": "yes", "detail_limit": 8}, "relay_chat_history_enabled_invalid"),
        ({"enabled": 1, "detail_limit": 8}, "relay_chat_history_enabled_invalid"),
        (
            {"enabled": True, "detail_limit": "8"},
            "relay_chat_history_detail_limit_invalid",
        ),
        (
            {"enabled": True, "detail_limit": True},
            "relay_chat_history_detail_limit_invalid",
        ),
        (
            {"enabled": True, "detail_limit": 1.5},
            "relay_chat_history_detail_limit_invalid",
        ),
        (
            {"enabled": True, "detail_limit": 0},
            "relay_chat_history_detail_limit_out_of_range",
        ),
        (
            {"enabled": True, "detail_limit": MAX_HISTORY_DETAIL_TURNS + 1},
            "relay_chat_history_detail_limit_out_of_range",
        ),
        (
            {"enabled": True, "detail_limit": 8, "policy": "exclude_reasoning_only"},
            "relay_chat_history_fields_invalid",
        ),
        (
            {"enabled": True, "detail_limit": 8, "compact_older_turns": True},
            "relay_chat_history_fields_invalid",
        ),
    ],
)
def test_refused_sections_are_named(tmp_path, section, code):
    config = _config()
    config["chat_history"] = section
    with pytest.raises(RelayConfigError) as refused:
        RelayConfigStore(tmp_path / "relay.json", config)
    assert str(refused.value) == code


def test_refused_revision_leaves_the_running_section_in_force(tmp_path):
    store = RelayConfigStore(
        tmp_path / "relay.json", _config(detail_limit=12, enabled=True)
    )
    before = store.snapshot().revision
    broken = store.snapshot().config
    broken["chat_history"] = {"enabled": True, "detail_limit": 0}
    with pytest.raises(RelayConfigError) as refused:
        store.replace(before, broken)
    assert str(refused.value) == "relay_chat_history_detail_limit_out_of_range"
    assert store.snapshot().revision == before
    assert store.snapshot().chat_history("chat-model") == {
        "enabled": True,
        "detail_limit": 12,
    }


def test_absent_section_defaults_to_off(tmp_path):
    config = _config()
    config.pop("chat_history")
    store = RelayConfigStore(tmp_path / "relay.json", config)
    assert default_config()["chat_history"] == {"enabled": False, "detail_limit": 64}
    assert store.snapshot().chat_history("chat-model") == {
        "enabled": False,
        "detail_limit": 64,
    }
    # The public config projection shows the section, so the console sees the
    # operator's decision instead of an unexplained omission.
    assert store.snapshot().public()["config"]["chat_history"] == {
        "enabled": False,
        "detail_limit": 64,
    }


def test_override_applies_to_one_model_route_only(tmp_path):
    config = _config(enabled=False)
    config["model_overrides"] = {
        "other-model": {"chat_history": {"enabled": True, "detail_limit": 3}}
    }
    snapshot = RelayConfigStore(tmp_path / "relay.json", config).snapshot()
    assert snapshot.chat_history("other-model") == {"enabled": True, "detail_limit": 3}
    # The route this relay serves keeps the global decision: nothing leaks.
    assert snapshot.chat_history("chat-model") == {"enabled": False, "detail_limit": 8}
    assert snapshot.chat_history() == {"enabled": False, "detail_limit": 8}


def test_override_is_validated_against_the_global_section(tmp_path):
    config = _config()
    config["model_overrides"] = {"chat-model": {"chat_history": {"detail_limit": 0}}}
    with pytest.raises(RelayConfigError) as refused:
        RelayConfigStore(tmp_path / "relay.json", config)
    assert str(refused.value) == "relay_chat_history_detail_limit_out_of_range"


def test_override_with_an_unadmitted_policy_is_refused(tmp_path):
    config = _config()
    config["model_overrides"] = {
        "chat-model": {
            "chat_history": {"enabled": True, "detail_limit": 8, "policy": "compact"}
        }
    }
    with pytest.raises(RelayConfigError) as refused:
        RelayConfigStore(tmp_path / "relay.json", config)
    assert str(refused.value) == "relay_chat_history_fields_invalid"


# --------------------------------------------------------------------------
# What the relay must never let happen.
# --------------------------------------------------------------------------


def test_audit_rows_do_not_carry_the_description(native_servers, tmp_path):
    """The same conversation, knob off then on: same columns, same row content."""
    upstream, _state = native_servers(responses=lambda *_: FINAL_CONTENT)
    off_path = tmp_path / "off.json"
    off = _service(RelayConfigStore(off_path, config_for((upstream, {}))))
    with client(service=off) as (api, _app):
        _ask_twice(api)
        before = _audit(api)
    off.close()

    on_path = tmp_path / "on.json"
    on_config = config_for((upstream, {}))
    on_config["chat_history"] = {"enabled": True, "detail_limit": 8}
    on = _service(RelayConfigStore(on_path, on_config))
    with client(service=on) as (api, _app):
        _ask_twice(api)
        after = _audit(api)
    on.close()

    off_rows = _generations(before["events"])
    on_rows = _generations(after["events"])
    assert len(on_rows) == len(off_rows) == 2
    # A description changes nothing a stored row says, including in the run that
    # found an anomalous candidate it could have said something about.
    assert _row_projection(on_rows) == _row_projection(off_rows)
    assert all("history_normalization" not in row for row in on_rows)
    assert before["dropped_events"] == after["dropped_events"] == 0

    # The operator's existing archive still opens: same schema version and the
    # literal column list this project pins, so no migration was needed.
    archive = on_path.with_name(on_path.name + ".audit.sqlite3")
    with sqlite3.connect(archive) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert (
            tuple(
                item[1] for item in connection.execute("PRAGMA table_info(relay_audit)")
            )
            == SCHEMA_COLUMNS
        )


def test_wire_body_cannot_ask_for_the_analysis():
    with pytest.raises(Exception) as refused:
        parse_chat({**CHAT, "history_normalization": True})
    assert "relay_unsupported_chat_parameter" in str(refused.value)


def test_the_analysis_option_is_a_relay_decision_not_a_wire_field():
    """Nothing a client sends can name the library's history option."""
    source = inspect.getsource(relay_service)
    built = source.count("HistoryNormalizationRequest(")
    assert built == 1
    # The relay never names a policy of its own, admitted or not, so no path from
    # a client field to a destructive policy exists.
    for policy in (
        "structural_report",
        "exclude_reasoning_only",
        "compact_older_turns",
    ):
        assert policy not in source


def test_analysis_refusal_is_a_relay_defect_not_a_client_mistake():
    mapped = map_error(HistoryNormalizationError("history_policy_not_admitted"))
    assert (mapped.status, mapped.code) == (500, "relay_history_observation_refused")
    assert mapped.details == {"reason": "history_policy_not_admitted"}
    # A generic ValueError still means the client sent something invalid.
    assert map_error(ValueError("anything")).code == "relay_invalid_request"


def test_refusal_keeps_its_audit_row(native_servers, tmp_path, monkeypatch):
    """The new code is in the audit vocabulary, so the row is not silently lost."""

    def refuse(**_kwargs):
        raise HistoryNormalizationError("history_policy_not_admitted")

    monkeypatch.setattr(relay_service, "HistoryNormalizationRequest", refuse)
    upstream, state = native_servers(responses=lambda *_: FINAL_CONTENT)
    config = config_for((upstream, {}))
    config["chat_history"] = {"enabled": True, "detail_limit": 8}
    service = _service(RelayConfigStore(tmp_path / "relay.json", config))
    with client(service=service) as (api, _app):
        response = api.post("/v1/chat/completions", json=CHAT)
        assert response.status_code == 500
        assert response.json()["error"]["code"] == "relay_history_observation_refused"
        audit = _audit(api)
        summary = _summaries(api)[0]
    service.close()

    assert summary["status"] == "failed"
    assert summary["error_code"] == "relay_history_observation_refused"
    assert "history_normalization" not in summary

    # No native call happened. One generation row records the refusal, with no
    # content, and nothing was dropped for an unknown reason.
    assert state["posts"] == []
    assert audit["dropped_events"] == 0
    rows = _generations(audit["events"])
    assert [(row["outcome"], row["reason"]) for row in rows] == [
        ("failed", "relay_history_observation_refused")
    ]
    assert all(row["source"] == "relay_inference" for row in rows)
    assert all("history_normalization" not in row for row in rows)


# --------------------------------------------------------------------------
# The embedding path stays separate.
# --------------------------------------------------------------------------


def test_embedding_surface_never_learns_the_history_vocabulary():
    import runtime_llama.relay.protocol as relay_protocol
    import runtime_llama.relay.service as service_module

    for name in (
        "parse_embedding",
        "embedding_payload",
        "chat_payload",
        "parse_chat",
    ):
        params = inspect.signature(getattr(relay_protocol, name)).parameters
        assert "history_normalization" not in params
    assert "history_normalization" not in inspect.getsource(
        relay_protocol.parse_embedding
    )
    assert "history_normalization" not in inspect.getsource(
        relay_protocol.EmbeddingRequest
    )

    # The embedding path of the relay service never reads the section, so the
    # knob cannot reach a vector request by accident.
    source = inspect.getsource(service_module.RelayService.embed)
    assert "chat_history" not in source and "history_normalization" not in source

    import runtime_llama.client as client_module

    assert (
        "history_normalization"
        not in inspect.signature(client_module.LlamaCppClient.embeddings).parameters
    )
    assert "history_normalization" not in inspect.getsource(
        client_module.LlamaCppClient.embeddings
    )


def test_summary_contract_publishes_the_bounded_projection():
    assert "history_normalization" in _SUMMARY_FIELDS
    # Only the bounded projection is published, never the library's report object,
    # so the console cannot receive a turn or any text even by accident.
    assert set(relay_service.RelayService._history_projection(_sample_report())) == {
        "outcome",
        "reason",
        "message_count",
        "assistant_turn_count",
        "anomalous_candidate_count",
        "dropped_field_count",
        "details_truncated",
    }


def _sample_report():
    from runtime_llama.contracts import BaseLLMAdapter
    from runtime_llama.history_analysis import analyze_chat_history

    # A minimal concrete adapter: _chat_messages reads no instance state, so this
    # is the same projection a real adapter builds for the caller's messages.
    adapter = type(
        "Projection",
        (BaseLLMAdapter,),
        {"is_ready": lambda self: True, "health_status": lambda self: {}},
    )()
    return analyze_chat_history(adapter._chat_messages(CHAT["messages"]))


# --------------------------------------------------------------------------
# The documentation says what the knob does and does not promise.
# --------------------------------------------------------------------------


def _doc(name: str) -> str:
    path = pathlib.Path(__file__).resolve().parent.parent / "docs" / name
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("name", "needle"),
    [
        ("RELAY.md", "chat_history"),
        ("RELAY.md", "model_overrides"),
        ("RELAY.md", "anomalous"),
        ("HISTORY-NORMALIZATION.md", "chat_history"),
        ("TOOL-RECOVERY.md", "chat_history"),
    ],
)
def test_the_knob_is_documented(name, needle):
    assert needle in _doc(name)


def test_no_document_promises_a_destroyed_turn():
    """Docs must not promise something the library refuses to do."""
    for name in ("RELAY.md", "HISTORY-NORMALIZATION.md", "TOOL-RECOVERY.md"):
        text = _doc(name)
        assert "removes no turns" in text or "does not remove" in text
        assert "never removed" in text or "not admissible" in text


# --------------------------------------------------------------------------
# The live probe: its own guards, and its check logic against a stand-in relay.
# --------------------------------------------------------------------------


def _probe():
    import importlib.util

    path = (
        pathlib.Path(__file__).resolve().parents[1] / "probes/qualify_relay_history.py"
    )
    spec = importlib.util.spec_from_file_location("qualify_relay_history", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _probe_args(tmp_path, **overrides):
    values = {
        "allow_live": True,
        "relay": "http://127.0.0.1:8088",
        "model": "chat-model",
        "output": tmp_path / "report.json",
        "api_key_env": None,
        "timeout": 30.0,
        "max_tokens": 24,
        "detail_limit": 8,
        "no_toggle": False,
        "leave_enabled": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class _StandInRelay:
    """A relay that answers as the operator's would, with no socket at all.

    This pins the probe's own reasoning: what it calls a pass, what it refuses to
    claim, and that it puts the configuration back. It proves nothing about a real
    endpoint, which is why the probe still requires the operator's opt-in.
    """

    def __init__(self, args):
        self.args = args
        self.token = None
        self.chat_requests = 0
        self.revision = 7
        self.enabled = False
        self.rows = 0
        self.writes = []

    def session(self):
        self.token = "stand-in"

    def config(self):
        return {
            "revision": self.revision,
            "config": _config(enabled=False),
            "secret_fields": list(getattr(self, "secrets", [])),
        }

    def replace(self, revision, config):
        self.writes.append((revision, config))
        self.revision += 1
        self.enabled = config["chat_history"]["enabled"]
        return {"revision": self.revision, "config": config}

    def telemetry(self):
        summary = {"status": "completed", "usage": {"prompt_tokens": 120}}
        if self.enabled:
            summary["history_normalization"] = {
                "outcome": "observed",
                "reason": "",
                "message_count": len(CHAT["messages"]),
                "assistant_turn_count": 1,
                "anomalous_candidate_count": 1,
                "dropped_field_count": 0,
                "details_truncated": False,
            }
        return {"recent": [summary], "dropped_events": 0}

    def audit(self):
        return {
            "events": [
                {"phase": "generation", "outcome": "completed", "id": index}
                for index in range(self.rows)
            ],
            "dropped_events": 0,
        }

    def chat(self):
        self.chat_requests += 1
        self.rows += 1
        return {"id": "stand-in"}


def test_the_probe_needs_an_explicit_opt_in_and_a_loopback_relay(tmp_path):
    probe = _probe()
    base = [
        "--relay",
        "http://127.0.0.1:8088",
        "--model",
        "chat-model",
        "--output",
        str(tmp_path / "report.json"),
    ]
    with pytest.raises(SystemExit):
        probe.parse_args(base)
    with pytest.raises(SystemExit):
        probe.parse_args(
            [
                "--allow-live",
                "--relay",
                "https://inference.example.invalid",
                "--model",
                "chat-model",
                "--output",
                str(tmp_path / "report.json"),
            ]
        )
    with pytest.raises(SystemExit):
        probe.parse_args(
            [
                "--allow-live",
                "--relay",
                "http://127.0.0.1:8088",
                "--model",
                "chat-model",
                "--detail-limit",
                "0",
                "--output",
                str(tmp_path / "report.json"),
            ]
        )


def test_the_probe_reports_the_live_checks_and_restores_configuration(
    tmp_path, monkeypatch
):
    probe = _probe()
    created = {}

    def factory(args):
        created["relay"] = _StandInRelay(args)
        return created["relay"]

    monkeypatch.setattr(probe, "Relay", factory)
    report = probe.run(_probe_args(tmp_path))

    assert report["outcome"] == "passed"
    assert report["failed"] == []
    assert report["unobserved"] == []
    assert report["checks"]["section_absent_means_no_field"] == "passed"
    assert report["checks"]["projection_present_when_enabled"] == "passed"
    assert report["checks"]["projection_carries_no_text"] == "passed"
    assert report["checks"]["projection_is_counts_only"] == "passed"
    assert report["checks"]["message_count_matches_request"] == "passed"
    assert report["checks"]["audit_row_content_free"] == "passed"
    assert report["checks"]["one_generation_row_per_request"] == "passed"
    assert report["checks"]["audit_schema_unchanged_by_the_option"] == "passed"
    assert report["checks"]["body_unchanged_corroboration"] == "passed"
    assert report["checks"]["configuration_restored"] == "passed"
    # Off, then on, then back to the operator's own value: two generations, and the
    # document that comes back is the one that went in.
    relay = created["relay"]
    assert [write[1]["chat_history"]["enabled"] for write in relay.writes] == [
        False,
        True,
        False,
    ]
    assert relay.chat_requests == 2
    assert report["runs"][0]["summary_has_history"] is False
    assert report["runs"][1]["summary_has_history"] is True
    assert report["runs"][1]["new_generation_rows"] == 1


def test_the_probe_refuses_to_toggle_when_secrets_would_be_redacted(
    tmp_path, monkeypatch
):
    probe = _probe()

    class SecretRelay(_StandInRelay):
        def __init__(self, args):
            super().__init__(args)
            self.secrets = ["/runtime_endpoints/0/api_key"]

    monkeypatch.setattr(probe, "Relay", SecretRelay)
    report = probe.run(_probe_args(tmp_path))

    assert report["checks"]["toggle"] == "skipped_secret_fields_redacted"
    assert report["checks"]["configuration_restored"] == "not_needed"
    assert report["checks"]["body_unchanged_corroboration"] == "not_observed_single_run"
    assert report["checks"]["audit_schema_unchanged_by_the_option"] == (
        "not_observed_single_run"
    )
    assert report["checks"]["projection_present_when_enabled"] == (
        "not_observed_section_not_enabled"
    )
    # The off run alone still shows no field, but nothing about the enabled path is
    # claimed as proven, and the run is never reported as a full pass.
    assert report["checks"]["section_absent_means_no_field"] == "passed"
    assert report["outcome"] == "passed_with_unobserved"
    assert "projection_present_when_enabled" in report["unobserved"]


def test_the_probe_bootstraps_the_admin_session_without_a_token(tmp_path, monkeypatch):
    """The session route is where the token comes from, so it cannot require it.

    A stand-in relay cannot show this, which is why the live run is the check that
    the probe's own transport is usable at all.
    """
    probe = _probe()
    seen = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read(self, _limit):
            return json.dumps({"admin_token": "t-42", "api_version": "v3"}).encode()

    def fake_urlopen(request, timeout=None):
        seen.append((request.full_url, dict(request.headers), timeout))
        return Reply()

    monkeypatch.setattr(probe.urllib.request, "urlopen", fake_urlopen)
    relay = probe.Relay(_probe_args(tmp_path))
    relay.session()

    assert relay.token == "t-42"
    assert seen == [("http://127.0.0.1:8088/api/admin/session", {}, 30.0)]

    # A later administration call carries the token it just obtained.
    config = {"revision": 1, "config": _config(), "secret_fields": []}

    def fake_config(request, timeout=None):
        seen.append((request.full_url, dict(request.headers), timeout))
        return _JsonReply(config)

    monkeypatch.setattr(probe.urllib.request, "urlopen", fake_config)
    assert relay.config()["revision"] == 1
    assert seen[1][1] == {"X-relay-admin-token": "t-42"}


class _JsonReply:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self, _limit):
        return self._payload
