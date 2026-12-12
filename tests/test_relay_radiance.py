"""Radiance through the relay, built on frames recorded from the runtime.

The relay runs on a real TCP listener with the real SDK adapters against a
synthetic endpoint that answers with the shapes recorded from Radiance 2.9.0.
These are client and relay contracts: they prove no behavior of the operator's
real model, template, GPU or server configuration.
"""

from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Lock, Thread
import time
from urllib.parse import urlsplit

import pytest

from runtime_llama.model_discovery import ModelCatalog
from runtime_llama.runtime_discovery import RuntimeObservation
from runtime_llama.relay.config import RelayConfigStore, default_config
from runtime_llama.relay.service import RelayService
from test_relay_qualification import admin_headers, native_server, tcp_relay
from test_relay_service import observe

MODEL = "radiance-fixture"
ANSWER_HEAD = '{"answer": "'
ANSWER_BODY = "yes"
ANSWER_TAIL = '"}'
SECOND_MODEL = "radiance-second"
RADIANCE_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}
TIMINGS = {
    "prompt_n": 20,
    "prompt_ms": 128.5,
    "prompt_per_second": 155.64,
    "predicted_n": 5,
    "predicted_ms": 120.7,
    "predicted_per_second": 41.4,
    "cache_n": 0,
    "ttft_ms": 63.1,
    "total_ms": 190.2,
    "preempted_ms": 0,
    "draft_n": 0,
}
USAGE = {
    "prompt_tokens": 20,
    "completion_tokens": 5,
    "total_tokens": 25,
    "completion_tokens_details": {"reasoning_tokens": 3},
    "prompt_tokens_details": {"cached_tokens": 0},
}


def _frame(*, delta=None, finish=None, usage=None, timings=None):
    payload = {
        "id": "chatcmpl-fixture",
        "object": "chat.completion.chunk",
        "created": 1797061831,
        "model": MODEL,
        "system_fingerprint": "radiance-2.9.0",
        "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
    }
    if usage is not None:
        payload["usage"] = usage
    if timings is not None:
        payload["timings"] = timings
    return payload


def radiance_frames(mode, *, include_usage):
    """Frames in the order and shapes observed on the runtime, nothing added."""
    frames = [_frame(delta={"role": "assistant", "content": ""})]
    if mode == "chat":
        # One delta carries both reasoning keys with identical text.
        frames.append(
            _frame(
                delta={
                    "reasoning_content": "Hearts are red. ",
                    "reasoning": "Hearts are red. ",
                }
            )
        )
        frames.append(_frame(delta={"content": ANSWER_HEAD}))
        frames.append(_frame(delta={"content": ANSWER_BODY}))
        frames.append(_frame(delta={"content": ANSWER_TAIL}))
        frames.append(_frame(finish="stop", timings=deepcopy(TIMINGS)))
    elif mode == "tools":
        frames.append(
            _frame(
                delta={
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_fixture_1",
                            "type": "function",
                            "function": {"name": "card_color", "arguments": ""},
                        }
                    ]
                }
            )
        )
        for fragment in ('{"col', 'or":"red"}'):
            frames.append(
                _frame(
                    delta={
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": fragment}}
                        ]
                    }
                )
            )
        frames.append(_frame(finish="tool_calls", timings=deepcopy(TIMINGS)))
    elif mode == "prose":
        frames.append(_frame(delta={"content": "The heart suit is red."}))
        frames.append(_frame(finish="stop", timings=deepcopy(TIMINGS)))
    elif mode == "abort":
        frames.append(_frame(delta={"content": "partial"}))
        frames.append(_frame(finish="abort"))
    elif mode == "error":
        frames.append(_frame(finish="error"))
    elif mode == "empty":
        frames.append(_frame(delta={"content": "partial"}))
        frames.append(_frame(finish=""))
    else:
        raise AssertionError("unknown fixture mode")
    if include_usage:
        frames.append(_frame(usage=deepcopy(USAGE)))
    return frames


def buffered_answer(mode):
    call = {
        "id": "call_fixture_1",
        "type": "function",
        "function": {"name": "card_color", "arguments": '{"color":"red"}'},
    }
    message = {"role": "assistant", "content": ANSWER_HEAD + ANSWER_BODY + ANSWER_TAIL}
    if mode == "prose":
        message = {"role": "assistant", "content": "The heart suit is red."}
    if mode == "tools":
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
    return {
        "id": "chatcmpl-fixture",
        "object": "chat.completion",
        "created": 1797061831,
        "model": MODEL,
        "system_fingerprint": "radiance-2.9.0",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if mode == "tools" else "stop",
            }
        ],
        "usage": deepcopy(USAGE),
        "timings": deepcopy(TIMINGS),
    }


@contextmanager
def radiance_server(
    *,
    mode="chat",
    refusal=None,
    refusal_status=400,
    loaded=True,
    two_models=False,
    declare_capabilities=True,
    hold=None,
):
    """A synthetic endpoint answering with the recorded Radiance shapes."""
    state = {"posts": [], "gets": []}
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def reply(self, value, *, status=200):
            wire = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(wire)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(wire)
            self.close_connection = True

        def stream_frames(self, frames):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            for frame in list(frames) + [{"done": True}]:
                if "done" in frame:
                    event = b"data: [DONE]\n\n"
                else:
                    event = b"data: " + json.dumps(frame).encode() + b"\n\n"
                self.wfile.write(f"{len(event):x}\r\n".encode() + event + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.close_connection = True

        def do_GET(self):
            path = urlsplit(self.path).path
            with lock:
                state["gets"].append(path)
            if path == "/health":
                # The aggregated form: no service name and no loaded flag.
                body = {
                    "status": "ok",
                    "models": {MODEL: "resident" if loaded else "parked"},
                }
            elif path == "/props":
                body = {
                    "version": "2.9.0",
                    "build_info": "radiance 2.9.0",
                    "role": "model",
                    "model_alias": MODEL,
                    "total_slots": 4,
                    "is_sleeping": not loaded,
                    "default_generation_settings": {"n_ctx": 8192},
                }
            elif path == "/v1/models":
                row = {
                    "id": MODEL,
                    "object": "model",
                    "owned_by": "radiance",
                    "max_model_len": 8192,
                    "state": "resident" if loaded else "parked",
                }
                if declare_capabilities:
                    row["capabilities"] = {
                        "chat": True,
                        "tools": True,
                        "reasoning": True,
                        "grammar": True,
                        "embedding": False,
                    }
                rows = [row]
                if two_models:
                    rows.append(
                        {
                            "id": SECOND_MODEL,
                            "object": "model",
                            "owned_by": "radiance",
                            "max_model_len": 8192,
                            "state": "resident",
                            "capabilities": {"chat": True, "embedding": False},
                        }
                    )
                body = {"data": rows}
            else:
                self.reply({"error": "unexpected fixture route"}, status=404)
                return
            self.reply(body)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                state["posts"].append((self.path, deepcopy(body)))
            if self.path != "/v1/chat/completions":
                self.reply({"error": "unexpected fixture route"}, status=404)
                return
            if refusal is not None:
                self.reply(refusal, status=refusal_status)
                return
            if hold is not None:
                # Keeps the request in flight so the relay's own active state can
                # be read while the runtime is still answering.
                assert hold.wait(10)
            if body.get("stream"):
                self.stream_frames(
                    radiance_frames(
                        mode,
                        include_usage=bool(
                            (body.get("stream_options") or {}).get("include_usage")
                        ),
                    )
                )
            else:
                self.reply(buffered_answer(mode))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = False
    thread = Thread(
        target=lambda: server.serve_forever(poll_interval=0.01), name="radiance-fixture"
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
        assert not thread.is_alive()


def relay_config(
    radiance_url, *, native_url=None, endpoint_backend="radiance", access=None, **llm
):
    config = default_config()
    endpoints = []
    if native_url is not None:
        endpoints.append({"name": "native", "base_url": native_url})
    endpoints.append(
        {"name": "radiance", "base_url": radiance_url, "backend": endpoint_backend}
    )
    config["runtime_endpoints"] = endpoints
    config["llm_defaults"] = {
        **default_config()["llm_defaults"],
        "stream_idle_timeout_sec": None,
        **llm,
    }
    if access is not None:
        config["access"] = {**default_config()["access"], **access}
    return config


def refresh(api, headers):
    response = api.post("/api/admin/catalog/refresh", headers=headers)
    assert response.status_code == 200
    return response.json()


def rows_by_name(catalog):
    return {row["name"]: row for row in catalog["runtimes"]}


def sse_events(text):
    events = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block.startswith("data:"):
            continue
        payload = block[len("data:") :].strip()
        events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def test_radiance_catalog_row_beside_an_unchanged_llama_cpp_row():
    with native_server("llamacpp") as (native_url, native_model, _native_state):
        with radiance_server() as (radiance_url, state):
            with tcp_relay(relay_config(radiance_url, native_url=native_url)) as (
                api,
                _app,
                service,
            ):
                headers = admin_headers(api)
                catalog = refresh(api, headers)
                assert [row["backend"] for row in catalog["runtimes"]] == [
                    "llamacpp",
                    "radiance",
                ]
                radiance = rows_by_name(catalog)["radiance"]
                assert radiance["available"] is True
                assert radiance["diagnostics"] == []
                model = radiance["models"][0]
                assert model["id"] == MODEL
                assert model["state"] == "loaded" and model["loaded"] is True
                # This runtime declares no failure flag: unknown stays unknown.
                assert model["failed"] is None
                assert model["capabilities"] == {"chat": True, "embeddings": False}
                assert model["context"] == 8192
                assert model["training_context"] == 8192
                assert model["opencode_chat"] is True
                # llama.cpp keeps its own row: the fixture declares no chat
                # capability, so its export eligibility stays unchanged.
                native = rows_by_name(catalog)["native"]
                assert native["backend"] == "llamacpp"
                assert native["models"][0]["id"] == native_model
                assert native["models"][0]["opencode_chat"] is False
                # Discovery stays on the three metadata reads.
                assert state["gets"] == ["/health", "/props", "/v1/models"]
                assert not state["posts"]
                assert service.registry.snapshot()["active"] == []


def test_the_strata_only_chat_identity_rule_does_not_reach_radiance():
    # A Radiance endpoint can report several resident model rows. The rule that
    # limits Strata to its one chat identity must not narrow Radiance, and the
    # Strata rows must keep the meaning they had before this backend existed.
    def discovery(endpoints, *, timeout, cancellation_probe):
        by_name = {endpoint.name: endpoint for endpoint in endpoints}
        strata = ModelCatalog(
            (observe("strata-main"), observe("strata-extra")), (), 3, 0.001
        )
        radiance = ModelCatalog((observe(MODEL), observe(SECOND_MODEL)), (), 3, 0.001)
        return type(
            "Catalog",
            (),
            {
                "runtimes": (
                    RuntimeObservation(
                        by_name["strata-node"],
                        "strata",
                        strata,
                        (),
                        3,
                        0.001,
                        True,
                        "strata-main",
                    ),
                    RuntimeObservation(
                        by_name["radiance-node"],
                        "radiance",
                        radiance,
                        (),
                        3,
                        0.001,
                        True,
                        MODEL,
                    ),
                ),
                "http_requests": 6,
                "elapsed_seconds": 0.002,
            },
        )()

    config = default_config()
    config["runtime_endpoints"] = [
        {"name": "strata-node", "base_url": "http://strata.fixture.invalid"},
        {
            "name": "radiance-node",
            "base_url": "http://radiance.fixture.invalid",
            "backend": "radiance",
        },
    ]
    service = RelayService(RelayConfigStore(initial_config=config), discovery=discovery)
    try:
        catalog = service.refresh_catalog()
        rows = rows_by_name(catalog)
        assert [
            (model["id"], model["opencode_chat"])
            for model in rows["strata-node"]["models"]
        ] == [("strata-main", True), ("strata-extra", False)]
        assert [
            (model["id"], model["opencode_chat"])
            for model in rows["radiance-node"]["models"]
        ] == [(MODEL, True), (SECOND_MODEL, True)]
    finally:
        service.close()


def test_chat_reaches_radiance_with_the_radiance_request_shape_and_backend():
    with native_server("llamacpp") as (native_url, _native_model, native_state):
        with radiance_server(mode="chat") as (radiance_url, state):
            with tcp_relay(
                relay_config(
                    radiance_url,
                    native_url=native_url,
                    output_mode="json",
                    json_schema=deepcopy(RADIANCE_SCHEMA),
                    reasoning="high",
                )
            ) as (api, _app, service):
                response = api.post(
                    "/v1/chat/completions",
                    json={
                        "model": MODEL,
                        "messages": [{"role": "user", "content": "go"}],
                    },
                )
                assert response.status_code == 200
                assert response.json()["choices"][0]["message"]["content"] == (
                    ANSWER_HEAD + ANSWER_BODY + ANSWER_TAIL
                )
                assert not native_state["chat_requests"]
                assert len(state["posts"]) == 1
                _path, body = state["posts"][0]
                assert body["model"] == MODEL
                # The Radiance child adapter is in use: the spelling the runtime
                # applies, and no field that runtime never reads.
                assert body["response_format"] == {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "runtime_llama_response",
                        "schema": deepcopy(RADIANCE_SCHEMA),
                    },
                }
                assert "strict" not in json.dumps(body["response_format"])
                # The effort word the served chat template accepts.
                assert body["reasoning_effort"] == "xhigh"
                summary = service.registry.snapshot()["last_completed"]
                assert summary["backend"] == "radiance"
                assert summary["endpoint"] == "radiance"
                assert summary["selected_model"] == MODEL
                telemetry = api.get(
                    "/api/admin/telemetry", headers=admin_headers(api)
                ).json()
                assert any(row["backend"] == "radiance" for row in telemetry["models"])
                assert service.registry.snapshot()["active"] == []


def test_streamed_radiance_frames_are_projected_once_with_terminal_and_timings():
    with radiance_server(mode="chat") as (radiance_url, state):
        with tcp_relay(relay_config(radiance_url)) as (api, _app, service):
            with api.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "go"}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            ) as response:
                assert response.status_code == 200
                wire = b"".join(response.iter_bytes()).decode()
            events = sse_events(wire)
            assert events[-1] == "[DONE]"
            reasoning = [
                chunk["choices"][0]["delta"].get("reasoning_content")
                for chunk in events
                if chunk != "[DONE]"
                and chunk.get("choices")
                and chunk["choices"][0]["delta"].get("reasoning_content")
            ]
            # The runtime repeats the same text under two keys: the relay
            # delivers the reasoning once, not twice.
            assert reasoning == ["Hearts are red. "]
            content = "".join(
                chunk["choices"][0]["delta"].get("content") or ""
                for chunk in events
                if chunk != "[DONE]" and chunk.get("choices")
            )
            assert content == ANSWER_HEAD + ANSWER_BODY + ANSWER_TAIL
            terminal = [
                chunk
                for chunk in events
                if chunk != "[DONE]"
                and chunk.get("choices")
                and chunk["choices"][0].get("finish_reason")
            ]
            assert [chunk["choices"][0]["finish_reason"] for chunk in terminal] == [
                "stop"
            ]
            usage = [
                chunk["usage"]
                for chunk in events
                if chunk != "[DONE]" and chunk.get("usage")
            ]
            assert usage and usage[0]["completion_tokens"] == 5
            summary = service.registry.snapshot()["last_completed"]
            assert summary["backend"] == "radiance"
            assert summary["terminal_reason"] == "completed"
            # Provider timings stay in the relay's own observation: the shared
            # timing model keeps the fields the two runtimes have in common.
            assert summary["server_timings"]["predicted_n"] == 5
            assert "ttft_ms" not in summary["server_timings"]
            assert len(state["posts"]) == 1
            assert state["posts"][0][1]["stream"] is True


def test_streamed_tool_calls_are_assembled_with_a_null_content_terminal():
    with radiance_server(mode="tools") as (radiance_url, state):
        with tcp_relay(relay_config(radiance_url)) as (api, _app, service):
            response = api.post(
                "/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "call the tool"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "card_color",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"color": {"type": "string"}},
                                },
                            },
                        }
                    ],
                    "tool_choice": "required",
                },
            )
            assert response.status_code == 200
            choice = response.json()["choices"][0]
            assert choice["finish_reason"] == "tool_calls"
            assert choice["message"]["content"] is None
            assert choice["message"]["tool_calls"] == [
                {
                    "id": "call_fixture_1",
                    "type": "function",
                    "function": {
                        "name": "card_color",
                        "arguments": '{"color":"red"}',
                    },
                }
            ]
            assert len(state["posts"]) == 1
            assert state["posts"][0][1]["tool_choice"] == "required"
            summary = service.registry.snapshot()["last_completed"]
            assert summary["backend"] == "radiance"
            assert summary["terminal_reason"] == "tool_calls"


def test_provider_refusal_stays_a_typed_relay_error_without_a_second_attempt():
    refusal = {
        "error": {
            "type": "invalid_request_error",
            "code": "unsupported_value",
            "message": "reasoning_effort high is not supported by this model",
            "param": "reasoning_effort",
            "supported": ["none", "minimal", "low", "medium", "xhigh"],
        }
    }
    with radiance_server(refusal=refusal) as (radiance_url, state):
        with tcp_relay(relay_config(radiance_url)) as (api, _app, service):
            response = api.post(
                "/v1/chat/completions",
                json={"model": MODEL, "messages": [{"role": "user", "content": "go"}]},
            )
            # The provider refusal stays a failure on the existing relay
            # vocabulary: no new code, no implicit retry and no provider text.
            assert response.status_code == 502
            assert response.json()["error"]["code"] == "relay_upstream_error"
            assert "not supported by this model" not in response.text
            assert "unsupported_value" not in response.text
            assert len(state["posts"]) == 1
            assert service.registry.snapshot()["active"] == []


@pytest.mark.parametrize("mode", ["abort", "error", "empty"])
def test_non_success_provider_terminals_are_never_completions(mode):
    with radiance_server(mode=mode) as (radiance_url, state):
        with tcp_relay(relay_config(radiance_url)) as (api, _app, service):
            response = api.post(
                "/v1/chat/completions",
                json={"model": MODEL, "messages": [{"role": "user", "content": "go"}]},
            )
            assert response.status_code in (499, 502, 500)
            assert response.json()["error"]["code"].startswith("relay_")
            assert "partial" not in response.text
            assert len(state["posts"]) == 1
            assert service.registry.snapshot()["active"] == []


def test_a_client_response_format_is_forwarded_without_rewrite():
    client_format = {"type": "json_object"}
    with radiance_server(mode="chat") as (radiance_url, state):
        with tcp_relay(relay_config(radiance_url)) as (api, _app, service):
            response = api.post(
                "/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "go"}],
                    "response_format": client_format,
                },
            )
            assert response.status_code == 200
            assert response.json()["choices"][0]["message"]["content"] == (
                ANSWER_HEAD + ANSWER_BODY + ANSWER_TAIL
            )
            assert len(state["posts"]) == 1
            assert state["posts"][0][1]["response_format"] == client_format
            summary = service.registry.snapshot()["last_completed"]
            assert summary["terminal_reason"] == "completed"


def test_the_declared_client_format_is_the_one_the_shared_validator_applies():
    # The relay forwards the client's declared format unchanged. The SDK's
    # existing structured-output check then applies that same declared format,
    # for every backend, so an answer that does not satisfy it is a typed
    # failure with a single request: the relay neither rewrites the request nor
    # turns the mismatch into a success. This is the behaviour the relay already
    # had for llama.cpp and Strata, and it is narrower than "never validated".
    client_format = {"type": "json_object"}
    with radiance_server(mode="prose") as (radiance_url, state):
        with tcp_relay(relay_config(radiance_url)) as (api, _app, service):
            response = api.post(
                "/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "go"}],
                    "response_format": client_format,
                },
            )
            assert response.status_code == 502
            # The existing relay error vocabulary is unchanged: an SDK backend
            # failure stays relay_upstream_error, whatever raised it.
            assert response.json()["error"]["code"] == "relay_upstream_error"
            assert len(state["posts"]) == 1
            assert state["posts"][0][1]["response_format"] == client_format
            assert service.registry.snapshot()["active"] == []


def test_opencode_export_uses_the_observed_radiance_context(
    isolated_opencode_config_dir,
):
    with radiance_server() as (radiance_url, state):
        with tcp_relay(
            relay_config(radiance_url, access={"api_key_env": "RELAY_FIXTURE_KEY"})
        ) as (api, _app, _service):
            headers = admin_headers(api)
            catalog = refresh(api, headers)
            revision = catalog["revision"]
            automatic = api.get(
                "/api/admin/opencode", params={"version": "v2"}, headers=headers
            )
            assert automatic.status_code == 200
            assert MODEL in json.dumps(automatic.json())
            # The relay's own key reference travels; the key itself never does.
            assert "{env:RELAY_FIXTURE_KEY}" in json.dumps(automatic.json())
            payload = {
                "version": "v2",
                "catalog_revision": revision,
                "default_model": MODEL,
                "models": {
                    MODEL: {
                        "observed_context": 8192,
                        "context": 8192,
                        "output": 512,
                    }
                },
            }
            exported = api.post("/api/admin/opencode", json=payload, headers=headers)
            assert exported.status_code == 200
            assert json.dumps(exported.json()).count("8192") >= 1
            assert exported.json()["config"]["providers"]["llama-relay"]["models"][
                MODEL
            ]["limit"] == {"context": 8192, "output": 512}
            assert (
                exported.json()["config"]["providers"]["llama-relay"]["settings"][
                    "apiKey"
                ]
                == "{env:RELAY_FIXTURE_KEY}"
            )
            # The v1 spelling carries the same observed context and limit: only
            # the OpenCode document shape differs.
            v1_payload = {**payload, "version": "v1"}
            v1 = api.post("/api/admin/opencode", json=v1_payload, headers=headers)
            assert v1.status_code == 200
            v1_body = v1.json()
            assert v1_body["version"] == "v1"
            assert v1_body["filename"] == "opencode-relay-v1.json"
            provider = v1_body["config"]["provider"]["llama-relay"]
            assert provider["models"][MODEL]["limit"] == {
                "context": 8192,
                "output": 512,
            }
            assert v1_body["config"]["model"] == "llama-relay/" + MODEL
            applied = api.post(
                "/api/admin/opencode/apply", json=payload, headers=headers
            )
            assert applied.status_code == 200
            # The applied document lands in this run's isolated OpenCode directory:
            # the suite must never write the OpenCode configuration of its machine.
            applied_document = json.loads(
                (isolated_opencode_config_dir / applied.json()["filename"]).read_text(
                    encoding="utf-8"
                )
            )
            assert MODEL in applied_document["providers"]["llama-relay"]["models"]
            assert applied_document["model"] == f"llama-relay/{MODEL}"
            v1_apply = api.post(
                "/api/admin/opencode/apply", json=v1_payload, headers=headers
            )
            assert v1_apply.status_code == 400
            assert (
                v1_apply.json()["error"]["code"] == "relay_opencode_apply_v2_required"
            )
            inconsistent = api.post(
                "/api/admin/opencode",
                json={
                    **payload,
                    "models": {
                        MODEL: {
                            "observed_context": 4096,
                            "context": 8192,
                            "output": 512,
                        }
                    },
                },
                headers=headers,
            )
            assert inconsistent.status_code == 400
            assert (
                inconsistent.json()["error"]["code"] == "relay_opencode_context_invalid"
            )
            changed = api.post(
                "/api/admin/opencode",
                json={
                    **payload,
                    "models": {
                        MODEL: {
                            "observed_context": 4096,
                            "context": 4096,
                            "output": 512,
                        }
                    },
                },
                headers=headers,
            )
            assert changed.status_code == 409
            assert changed.json()["error"]["code"] == "relay_opencode_context_changed"
            assert all(path[0] != "/v1/chat/completions" for path in state["posts"])


def test_two_resident_rows_keep_an_unproven_context_and_stay_exportable():
    # Radiance proves the loaded context from root props only for a single
    # reported model. With two resident rows the context stays unknown instead
    # of choosing a value, and the export keeps its explicit-context rule.
    with radiance_server(two_models=True) as (radiance_url, _state):
        with tcp_relay(relay_config(radiance_url)) as (api, _app, _service):
            headers = admin_headers(api)
            catalog = refresh(api, headers)
            models = rows_by_name(catalog)["radiance"]["models"]
            assert [model["id"] for model in models] == [MODEL, SECOND_MODEL]
            assert all(model["loaded"] is True for model in models)
            assert all(model["context"] is None for model in models)
            assert all(model["training_context"] == 8192 for model in models)
            assert all(model["opencode_chat"] is True for model in models)
            exported = api.post(
                "/api/admin/opencode",
                json={
                    "version": "v2",
                    "catalog_revision": catalog["revision"],
                    "default_model": MODEL,
                    "models": {
                        MODEL: {
                            "observed_context": None,
                            "context": 8192,
                            "output": 512,
                        }
                    },
                },
                headers=headers,
            )
            assert exported.status_code == 200
            assert json.dumps(exported.json()).count("8192") >= 1


def test_live_probe_requires_opt_in_and_keeps_the_endpoint_out_of_the_report(
    tmp_path,
):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "report.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(root / "probes" / "qualify_radiance.py"),
            "--base-url",
            "http://secret-host.invalid:59999",
            "--model",
            "secret-model",
            "--output",
            str(output),
        ],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode != 0
    assert "--allow-live" in completed.stderr
    assert not output.exists()

    spec = importlib.util.spec_from_file_location(
        "qualify_radiance", root / "probes" / "qualify_radiance.py"
    )
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    report = probe.report_shell("http://secret-host.invalid:59999", "secret-model")
    wire = json.dumps(report)
    assert "secret-host" not in wire and "invalid" not in wire
    assert report["origin"]["port"] == 59999
    assert report["sdk_steps"] == {} and report["relay_steps"] == {}
    # The operator supplied this selector on the command line; the report keeps
    # it and still keeps the endpoint itself out.
    assert report["model_selector"] == "secret-model"
    assert report["model_text_retained"] is False
    assert report["credentials_retained"] is False


def test_undecleared_radiance_capabilities_stay_unknown():
    # A row that declares no capabilities yields unknown capabilities: the
    # catalog does not turn an absent field into an inferred one, and the
    # export keeps the model out of the automatic chat selection only when the
    # runtime says chat is false.
    with radiance_server(declare_capabilities=False) as (radiance_url, _state):
        with tcp_relay(relay_config(radiance_url)) as (api, _app, _service):
            catalog = refresh(api, admin_headers(api))
            model = rows_by_name(catalog)["radiance"]["models"][0]
            assert model["capabilities"] == {"chat": None, "embeddings": None}
            assert model["context"] == 8192
            assert model["opencode_chat"] is True


def test_an_explicit_false_chat_capability_is_not_promoted_to_exportable():
    # The observed runtime declares chat, so the shape under test is the same
    # fixture with that one declaration flipped: an explicit false must reach
    # the export rule instead of being read as unknown.
    def discovery(endpoints, *, timeout, cancellation_probe):
        catalog = ModelCatalog((observe(MODEL, chat=False),), (), 3, 0.001)
        return type(
            "Catalog",
            (),
            {
                "runtimes": (
                    RuntimeObservation(
                        endpoints[0],
                        "radiance",
                        catalog,
                        (),
                        3,
                        0.001,
                        True,
                        MODEL,
                    ),
                ),
                "http_requests": 3,
                "elapsed_seconds": 0.002,
            },
        )()

    config = default_config()
    config["runtime_endpoints"] = [
        {
            "name": "radiance-node",
            "base_url": "http://radiance.fixture.invalid",
            "backend": "radiance",
        }
    ]
    service = RelayService(RelayConfigStore(initial_config=config), discovery=discovery)
    try:
        catalog = service.refresh_catalog()
        model = rows_by_name(catalog)["radiance-node"]["models"][0]
        assert model["capabilities"] == {"chat": False, "embeddings": False}
        assert model["opencode_chat"] is False
    finally:
        service.close()


def test_the_active_request_state_reports_the_radiance_backend_and_endpoint():
    release = Event()
    with radiance_server(mode="chat", hold=release) as (radiance_url, state):
        with tcp_relay(relay_config(radiance_url)) as (api, _app, service):
            caller = Thread(
                target=lambda: api.post(
                    "/v1/chat/completions",
                    json={
                        "model": MODEL,
                        "messages": [{"role": "user", "content": "go"}],
                    },
                ),
                name="radiance-in-flight",
            )
            caller.start()
            try:
                deadline = time.monotonic() + 10
                active = []
                while time.monotonic() < deadline:
                    active = service.registry.snapshot()["active"]
                    if active:
                        break
                    time.sleep(0.01)
                assert len(active) == 1
                assert active[0]["backend"] == "radiance"
                assert active[0]["endpoint"] == "radiance"
                assert active[0]["selected_model"] == MODEL
                assert active[0]["kind"] == "chat"
            finally:
                release.set()
                caller.join(10)
            assert not caller.is_alive()
            assert len(state["posts"]) == 1
            assert service.registry.snapshot()["active"] == []
