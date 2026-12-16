"""Real ASGI/native HTTP boundaries; fixtures never execute proposed tools."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Event, Lock, Thread

import httpx
import pytest
from starlette.testclient import TestClient

from runtime_llama.relay.app import STATIC_ASSETS, create_app
from runtime_llama.relay.config import RelayConfigStore, default_config
from runtime_llama.relay.service import RelayService
from runtime_llama.usage import LLMCallResult, LLMStreamEvent
from test_generation import _chunk


ORIGIN = "http://127.0.0.1:8088"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inspect",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
                "additionalProperties": False,
            },
        },
    }
]


@pytest.fixture
def native_servers():
    owned = []

    def start(kind="strata", *, responses=None, key=None):
        state = {"gets": [], "posts": [], "active": 0}
        lock = Lock()
        model = "chat-model" if kind == "strata" else "embedding-model"

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def reply(self, value, status=200, *, sse=False):
                wire = value if isinstance(value, bytes) else json.dumps(value).encode()
                self.send_response(status)
                self.send_header(
                    "Content-Type", "text/event-stream" if sse else "application/json"
                )
                self.send_header("Content-Length", str(len(wire)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(wire)
                self.close_connection = True

            def authorized(self):
                if key and self.headers.get("Authorization") != "Bearer " + key:
                    self.reply({"error": "fixture unauthorized"}, 401)
                    return False
                return True

            def do_GET(self):
                with lock:
                    state["gets"].append((self.path, self.headers.get("Authorization")))
                if not self.authorized():
                    return
                if self.path == "/health":
                    value = {"status": "ok"}
                    if kind == "strata":
                        value.update(service="strata", loaded=True, model=model)
                elif self.path == "/props":
                    value = {
                        "build_info": "Strata 0.1.52"
                        if kind == "strata"
                        else "b12345-aabbcc",
                        "model_alias": model,
                        "is_sleeping": False,
                        "total_slots": 4,
                        "default_generation_settings": {"n_ctx": 2048},
                    }
                elif self.path == "/v1/models":
                    value = {
                        "data": [
                            {
                                "id": model,
                                "status": {"value": "loaded"},
                                "capabilities": {
                                    "chat": kind == "strata",
                                    "embeddings": kind != "strata",
                                },
                            }
                        ]
                    }
                else:
                    self.reply({"error": "unexpected endpoint"}, 404)
                    return
                self.reply(value)

            def do_POST(self):
                request = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                with lock:
                    index = len(state["posts"])
                    state["posts"].append(
                        (self.path, request, self.headers.get("Authorization"))
                    )
                    state["active"] += 1
                try:
                    if not self.authorized():
                        return
                    if self.path == "/v1/embeddings":
                        self.reply(
                            {
                                "data": [
                                    {
                                        "index": i,
                                        "embedding": [float(len(text)), float(i + 1)],
                                    }
                                    for i, text in reversed(
                                        list(enumerate(request["input"]))
                                    )
                                ]
                            }
                        )
                    elif self.path == "/v1/chat/completions":
                        frames = (
                            responses(index, request)
                            if responses
                            else [
                                _chunk(content="native-answer"),
                                _chunk(finish="stop"),
                            ]
                        )
                        if isinstance(frames, int):
                            self.reply({"error": "private native failure"}, frames)
                        elif isinstance(frames, bytes):
                            self.reply(frames, sse=True)
                        else:
                            wire = (
                                b"".join(
                                    b"data: " + json.dumps(frame).encode() + b"\n\n"
                                    for frame in frames
                                )
                                + b"data: [DONE]\n\n"
                            )
                            self.reply(wire, sse=True)
                    else:
                        self.reply({"error": "forbidden extra endpoint"}, 500)
                finally:
                    with lock:
                        state["active"] -= 1

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = False
        thread = Thread(target=lambda: server.serve_forever(poll_interval=0.01))
        thread.start()
        owned.append((server, thread, state))
        return f"http://127.0.0.1:{server.server_port}", state

    yield start
    for server, thread, state in owned:
        server.shutdown()
        server.server_close()
        thread.join(2)
        assert not thread.is_alive() and state["active"] == 0


@contextmanager
def client(config=None, service=None, **client_options):
    app = (
        create_app(initial_config=config)
        if service is None
        else create_app(service=service)
    )
    with TestClient(
        app, base_url=ORIGIN, raise_server_exceptions=False, **client_options
    ) as api:
        yield api, app
    assert app.state.relay_bridges == {}


def config_for(*endpoints):
    config = default_config()
    config["runtime_endpoints"] = [
        {"name": f"native-{i}", "base_url": url, **settings}
        for i, (url, settings) in enumerate(endpoints)
    ]
    return config


def token(api):
    response = api.get("/api/admin/session", headers={"Origin": ORIGIN})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    return {"X-Relay-Admin-Token": response.json()["admin_token"], "Origin": ORIGIN}


def test_opencode_apply_only_changes_the_local_provider_and_default(
    native_servers, tmp_path, monkeypatch
):
    url, upstream = native_servers(key="upstream-secret")
    config = config_for((url, {"api_key": "upstream-secret"}))
    config["access"]["api_key"] = "private-relay-key"
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(tmp_path))
    target = tmp_path / "opencode.jsonc"
    original = '{\n  // Keep these settings\n  "providers": {"other": {"settings": {"apiKey": "other-private-key"}},},\n  "model": "other/default",\n  "permissions": [],\n}\n'
    target.write_text(original, encoding="utf-8")
    with client(config, client=("127.0.0.1", 40001)) as (api, _app):
        headers = token(api)
        catalog = api.post("/api/admin/catalog/refresh", headers=headers).json()
        model = catalog["runtimes"][0]["models"][0]["id"]
        payload = {
            "version": "v2",
            "catalog_revision": catalog["revision"],
            "default_model": model,
            "models": {
                model: {"observed_context": 2048, "context": 2048, "output": 512}
            },
        }
        preview = api.post("/api/admin/opencode", headers=headers, json=payload)
        assert preview.status_code == 200 and target.read_text() == original
        response = api.post("/api/admin/opencode/apply", headers=headers, json=payload)
        assert response.status_code == 200
        value = response.json()
        assert value["changed"] and value["model"] == "llama-relay/" + model
        assert value["filename"] == target.name
        assert (tmp_path / value["backup"]).read_text() == original
        assert not any(
            key in response.text
            for key in ("other-private-key", "private-relay-key", "upstream-secret")
        )
        written = target.read_text()
        assert all(
            segment in written
            for segment in (
                "// Keep these settings",
                "other-private-key",
                '"permissions": []',
                '"apiKey": "{env:LLAMA_RELAY_API_KEY}"',
                '"output": 512',
                '"baseURL": "' + ORIGIN + '/v1"',
            )
        )
        repeated = api.post("/api/admin/opencode/apply", headers=headers, json=payload)
        assert repeated.status_code == 200 and repeated.json()["changed"] is False
        assert target.read_text() == written

        payload["models"][model] = {
            "observed_context": 4096,
            "context": 4096,
            "output": 512,
        }
        stale = api.post("/api/admin/opencode/apply", headers=headers, json=payload)
        assert stale.status_code == 409
        assert stale.json()["error"]["code"] == "relay_opencode_context_changed"
        assert target.read_text() == written and not upstream["posts"]


@pytest.mark.parametrize(
    "listener,peer,status,code",
    [
        ("127.0.0.1", "192.0.2.12", 403, "relay_opencode_apply_local_only"),
        ("0.0.0.0", "127.0.0.1", 403, "relay_opencode_apply_local_only"),
        ("127.0.0.1", "127.0.0.1", 400, "relay_opencode_apply_v2_required"),
    ],
)
def test_opencode_apply_requires_loopback_and_v2(
    listener, peer, status, code, tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(tmp_path))
    config = default_config()
    config["listener"]["host"] = listener
    with client(config, client=(peer, 40001)) as (api, _app):
        path = "/api/admin/opencode/apply"
        payload = {
            "version": "v1",
            "catalog_revision": 0,
            "default_model": "chat",
            "models": {},
        }
        assert api.post(path, json=payload).status_code == 401
        response = api.post(path, json=payload, headers=token(api))
        assert response.status_code == status
        assert response.json()["error"]["code"] == code
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "version,provider_key,options_key",
    [
        ("v1", "provider", "options"),
        ("v2", "providers", "settings"),
    ],
)
def test_configured_opencode_reads_remote_context_and_exports_through_relay(
    native_servers, version, provider_key, options_key
):
    url, upstream = native_servers(key="upstream-secret")
    config = config_for((url, {"api_key": "upstream-secret"}))
    config["access"]["api_key"] = "local-secret"
    with client(config) as (api, _app):
        headers = token(api)
        catalog = api.post("/api/admin/catalog/refresh", headers=headers).json()
        model = catalog["runtimes"][0]["models"][0]
        assert model["opencode_chat"] and model["loaded_context"] == 2048
        payload = {
            "version": version,
            "catalog_revision": catalog["revision"],
            "default_model": model["id"],
            "models": {
                model["id"]: {"observed_context": 2048, "context": 2048, "output": 512}
            },
        }
        assert api.post("/api/admin/opencode", json=payload).status_code == 401
        response = api.post("/api/admin/opencode", headers=headers, json=payload)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert (
            "upstream-secret" not in response.text
            and "local-secret" not in response.text
        )
        exported = response.json()["config"]
        assert exported["model"] == "llama-relay/" + model["id"]
        provider = exported[provider_key]["llama-relay"]
        assert provider[options_key] == {
            "baseURL": ORIGIN + "/v1",
            "apiKey": "{env:LLAMA_RELAY_API_KEY}",
        }
        assert provider["models"][model["id"]]["limit"] == {
            "context": 2048,
            "output": 512,
        }
        assert [path for path, _key in upstream["gets"]] == [
            "/health",
            "/props",
            "/v1/models",
        ] * 2
        assert not upstream["posts"]


def test_static_assets_and_inert_admin_reads_are_served_without_native_probe():
    with client() as (api, app):
        page = api.get("/")
        assert page.status_code == 200 and "/static/app.js" in page.text
        assert 'type="module"' in page.text
        assert 'id="plot-metric"' in page.text and 'id="plot-canvas"' in page.text
        for retention_id in (
            "clear-telemetry",
            "telemetry-retention",
            "tab-telemetry",
            "settings-telemetry",
            "telemetry-fields",
        ):
            assert f'id="{retention_id}"' in page.text
        for key in (
            "prompt_tokens",
            "output_tokens",
            "total_tokens",
            "prefill_rate",
            "decode_rate",
            "relay_latency",
            "first_text",
        ):
            assert page.text.count(f'value="{key}"') == 1
        for path in STATIC_ASSETS:
            response = api.get(path)
            assert response.status_code == 200
            assert (
                "frame-ancestors 'none'" in response.headers["content-security-policy"]
            )
            assert response.headers["x-content-type-options"] == "nosniff"
        for path in ("/static/unknown.js", "/static/../app.py", "/static"):
            assert api.get(path).status_code == 404
        headers = token(api)
        assert (
            api.get("/api/admin/catalog", headers=headers).json()["observed_at"] is None
        )
        assert api.get("/api/admin/status", headers=headers).status_code == 200
        assert app.state.relay_service.registry.snapshot()["active"] == []


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "foreign.example"},
        {"Origin": "https://foreign.example"},
        {"Origin": ORIGIN + ".foreign.example"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
        {"Host": "user@localhost:8088"},
        {"Host": "[broken"},
    ],
)
def test_foreign_sites_cannot_bootstrap_admin_session(headers):
    with client() as (api, _):
        response = api.get("/api/admin/session", headers=headers)
        if headers.get("Host") == "[broken":
            # A malformed Host is refused either while the ASGI layer parses it or
            # by the relay's own origin check, and that boundary moves with the
            # resolved Starlette version. Both refusals deny the admin session.
            assert response.status_code in {400, 403}
        else:
            assert response.status_code == 403
        assert "admin_token" not in response.text
        assert (
            api.options(
                "/api/admin/config",
                headers={
                    "Origin": "https://foreign.example",
                    "Access-Control-Request-Method": "PUT",
                },
            ).headers.get("access-control-allow-origin")
            is None
        )


def test_admin_token_revision_conflict_and_secret_preservation(tmp_path):
    url = "http://127.0.0.1:8080"
    config = config_for((url, {"api_key": "backend-private"}))
    store = RelayConfigStore(tmp_path / "relay.json", initial_config=config)
    service = RelayService(store)
    with client(service=service) as (api, _):
        assert api.get("/api/admin/config").status_code == 401
        headers = token(api)
        initial = api.get("/api/admin/config", headers=headers).json()
        assert "backend-private" not in json.dumps(initial)
        assert "/runtime_endpoints/0/api_key" in initial["secret_fields"]
        initial["config"]["llm_defaults"]["temperature"] = 0
        payload = {
            "expected_revision": initial["revision"],
            "config": initial["config"],
        }
        saved = api.put("/api/admin/config", headers=headers, json=payload)
        assert saved.status_code == 200
        assert (
            service.config_store.snapshot().config["runtime_endpoints"][0]["api_key"]
            == "backend-private"
        )
        assert service.config_store.snapshot().settings("m", "llm")["temperature"] == 0
        assert (
            api.put("/api/admin/config", headers=headers, json=payload).status_code
            == 409
        )
        assert api.post("/api/admin/tailnet/start", headers=headers).status_code == 400
        assert (
            api.post(
                "/api/admin/requests/not-active/cancel", headers=headers
            ).status_code
            == 404
        )


def test_relay_key_is_separate_from_native_key_and_export(native_servers):
    url, state = native_servers(key="native-private")
    config = config_for((url, {"api_key": "native-private"}))
    config["access"] = {"api_key": "relay-private"}
    with client(config) as (api, _):
        assert api.get("/v1/models").status_code == 401
        assert (
            api.get(
                "/v1/models", headers={"Authorization": "Bearer native-private"}
            ).status_code
            == 401
        )
        assert state["gets"] == []
        assert (
            api.get(
                "/v1/models", headers={"Authorization": "Bearer relay-private"}
            ).json()["data"][0]["id"]
            == "chat-model"
        )
        assert {key for _, key in state["gets"]} == {"Bearer native-private"}
        headers = token(api)
        exported = api.get("/api/admin/opencode?version=v2", headers=headers)
        assert exported.status_code == 200
        assert (
            "relay-private" not in exported.text
            and "native-private" not in exported.text
        )
        assert "LLAMA_RELAY_API_KEY" in exported.text


def test_listener_edit_keeps_active_custom_origin_until_explicit_restart():
    config = default_config()
    config["listener"].update(host="127.0.0.2", allowed_hosts=["localhost"])
    service = RelayService(RelayConfigStore(initial_config=config))
    app = create_app(service=service)
    origin = "http://127.0.0.2:8088"
    with TestClient(app, base_url=origin) as api:
        session = api.get("/api/admin/session", headers={"Origin": origin})
        assert session.status_code == 200
        headers = {
            "Origin": origin,
            "X-Relay-Admin-Token": session.json()["admin_token"],
        }
        current = api.get("/api/admin/config", headers=headers).json()
        current["config"]["listener"]["host"] = "127.0.0.3"
        saved = api.put(
            "/api/admin/config",
            headers=headers,
            json={
                "expected_revision": current["revision"],
                "config": current["config"],
            },
        )
        assert saved.status_code == 200 and saved.json()["restart_required"] is True
        assert service.listener["host"] == "127.0.0.2"
        assert api.get("/api/admin/status", headers=headers).status_code == 200
        assert api.get("/", headers={"Origin": origin}).status_code == 200
        assert (
            api.get(
                "/api/admin/session", headers={"Host": "127.0.0.3:8088"}
            ).status_code
            == 403
        )


@pytest.mark.parametrize(
    "payload,status",
    [
        ({"model": "x", "messages": [], "stream": False}, 400),
        ({"model": "x", "messages": [{"role": "user", "content": "x"}], "n": 2}, 400),
        (
            {
                "model": "x",
                "messages": [{"role": "user", "content": "x"}],
                "runtime_endpoints": [],
            },
            400,
        ),
    ],
)
def test_unsupported_chat_is_rejected_before_native_work(payload, status):
    with client() as (api, _):
        response = api.post("/v1/chat/completions", json=payload)
        assert response.status_code == status and response.json()["error"]["code"]


def test_bad_wire_shapes_and_unavailable_native_are_explicit():
    with client() as (api, _):
        assert (
            api.post(
                "/v1/chat/completions",
                content="{}",
                headers={"Content-Type": "text/plain"},
            ).status_code
            == 415
        )
        assert (
            api.post(
                "/v1/chat/completions",
                content="{",
                headers={"Content-Type": "application/json"},
            ).status_code
            == 400
        )
        assert (
            api.post(
                "/v1/embeddings", json={"model": "x", "input": [[1, 2]]}
            ).status_code
            == 400
        )
        assert (
            api.post(
                "/v1/embeddings", json={"model": "x", "input": "x", "dimensions": 2}
            ).status_code
            == 400
        )
        response = api.post(
            "/v1/chat/completions",
            json={"model": "missing", "messages": [{"role": "user", "content": "x"}]},
        )
        assert response.status_code == 404


def test_unexpected_provider_error_is_mapped_without_reraising_private_message():
    class FailingService(RelayService):
        def model_list(self, cancel_event=None):
            raise RuntimeError("PRIVATE-PROVIDER-CONTENT")

    service = FailingService()
    app = create_app(service=service)
    with TestClient(app, base_url=ORIGIN, raise_server_exceptions=True) as api:
        response = api.get("/v1/models")
        assert response.status_code == 500
        assert response.json()["error"]["code"] == "relay_internal_error"
        assert "PRIVATE" not in response.text
    assert app.state.relay_bridges == {}


def test_chat_json_native_sdk_preserves_structured_history_and_options(native_servers):
    url, state = native_servers()
    messages = [
        {"role": "system", "content": "system fixture"},
        {"role": "user", "content": "first"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "prior",
                    "type": "function",
                    "function": {"name": "inspect", "arguments": '{"key":"x"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "prior", "content": "fixture result"},
        {"role": "user", "content": "continue"},
    ]
    with client(config_for((url, {}))) as (api, app):
        response = api.post(
            "/v1/chat/completions",
            json={
                "model": "chat-model",
                "messages": messages,
                "temperature": 0,
                "max_tokens": 32,
                "stop": ["END"],
            },
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["choices"][0]["message"]["content"] == "native-answer"
        assert result["choices"][0]["finish_reason"] == "stop"
        assert "usage" not in result
        request = state["posts"][0][1]
        assert request["messages"] == messages
        assert (
            request["temperature"] == 0
            and request["max_tokens"] == 32
            and request["stop"] == ["END"]
        )
        assert len(state["posts"]) == 1
        assert app.state.relay_service.registry.snapshot()["active"] == []


def test_sse_recovery_stages_rejected_reasoning_and_budget_resets(native_servers):
    def responses(index, _request):
        if index == 0:
            return [
                _chunk(content=" \t"),
                _chunk(reasoning="NEVER-PUBLISH"),
                {
                    "choices": [],
                    "strata_rejected_tool_calls": [
                        {"name": "wrong", "reason": "undeclared"}
                    ],
                },
                _chunk(content="AFTER-NATIVE-REJECTION"),
                _chunk(finish="stop"),
            ]
        return [
            _chunk(reasoning="accepted-reasoning"),
            _chunk(
                tools=[
                    {
                        "index": 0,
                        "id": "accepted-call",
                        "type": "function",
                        "function": {"name": "inspect", "arguments": '{"key":"ok"}'},
                    }
                ]
            ),
            _chunk(finish="tool_calls"),
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "total_tokens": 10,
                },
            },
        ]

    url, state = native_servers(responses=responses)
    payload = {
        "model": "chat-model",
        "messages": [{"role": "user", "content": "fixture"}],
        "tools": TOOLS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with client(config_for((url, {}))) as (api, app):
        response = api.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200
        assert "NEVER-PUBLISH" not in response.text
        assert "AFTER-NATIVE-REJECTION" not in response.text
        assert "tool_recovery" not in response.text
        frames = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert all(frame.get("usage", "missing") is None for frame in frames[:-1])
        assert not any(
            "content" in choice["delta"]
            for frame in frames
            for choice in frame["choices"]
        )
        assert len({(f["id"], f["created"], f["model"]) for f in frames}) == 1
        assert any(
            f["choices"]
            and f["choices"][0]["delta"].get("tool_calls", [{}])[0].get("id")
            == "accepted-call"
            for f in frames
        )
        assert (
            next(
                f["choices"][0]["finish_reason"]
                for f in frames
                if f["choices"] and f["choices"][0]["finish_reason"]
            )
            == "tool_calls"
        )
        assert frames[-1]["choices"] == [] and frames[-1]["usage"]["total_tokens"] == 10
        assert response.text.endswith("data: [DONE]\n\n")
        assert len(state["posts"]) == 2
        assert state["posts"][1][1]["messages"] != payload["messages"]
        summary = app.state.relay_service.registry.snapshot()["last_completed"]
        assert summary["corrections_used"] == 1
        assert "NEVER-PUBLISH" not in json.dumps(summary)
        # New incoming HTTP invocation has independent correction accounting.
        assert api.post("/v1/chat/completions", json=payload).status_code == 200
        assert len(state["posts"]) == 3
        assert (
            app.state.relay_service.registry.snapshot()["last_completed"][
                "corrections_used"
            ]
            == 0
        )


def inspect_delta(identifier, arguments, *, index=0):
    return {
        "index": index,
        "id": identifier,
        "type": "function",
        "function": {"name": "inspect", "arguments": arguments},
    }


@pytest.mark.parametrize(
    "mode", ["json", "structured-sse", "text-sse", "text-sse-none"]
)
def test_tool_recovery_after_prose_depends_on_output_mode(native_servers, mode):
    structured = mode == "structured-sse"
    progressive = mode.startswith("text-sse")
    choice = "none" if mode == "text-sse-none" else "auto"
    committed = '{"answer":"unvalidated"}' if structured else "committed answer"
    corrected = '{"answer":"corrected"}' if structured else "corrected answer"
    accepted = inspect_delta("accepted-call", '{"key":"ok"}')

    def responses(index, _request):
        if index:
            if not progressive:
                return [_chunk(content=corrected), _chunk(finish="stop")]
            return [
                _chunk(content=corrected),
                _chunk(reasoning="PRIVATE-CORRECTION-REASONING"),
                *([_chunk(tools=[accepted])] if choice == "auto" else []),
                _chunk(finish="tool_calls" if choice == "auto" else "stop"),
            ]
        text = (
            [_chunk(content="committed "), _chunk(content="answer")]
            if progressive
            else [_chunk(content=committed)]
        )
        return [
            *text,
            _chunk(reasoning="PRIVATE-REJECTED-REASONING"),
            _chunk(
                tools=[
                    inspect_delta("private-rejected-call", '{"wrong_key":"x"}'),
                    inspect_delta("private-mixed-call", '{"key":"y"}', index=1),
                ]
            ),
            _chunk(finish="tool_calls"),
        ]

    url, state = native_servers(responses=responses)
    payload = {
        "model": "chat-model",
        "messages": [{"role": "user", "content": "fixture"}],
        "tools": TOOLS,
        "tool_choice": choice,
        "stream": mode != "json",
    }
    if structured:
        payload["response_format"] = {"type": "json_object"}
    with client(config_for((url, {}))) as (api, app):
        response = api.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200, response.text
        assert "PRIVATE-REJECTED-REASONING" not in response.text
        assert "private-rejected-call" not in response.text
        assert "private-mixed-call" not in response.text
        snapshot = app.state.relay_service.registry.snapshot()
        assert snapshot["active"] == []
        summary = snapshot["last_completed"]
        assert summary["status"] == "completed"
        assert summary["corrections_used"] == 1
        assert "tool_arguments_schema_mismatch" in summary["reasons"]
        assert len(state["posts"]) == 2
        if not progressive:
            if structured:
                frames = [
                    json.loads(line[6:])
                    for line in response.text.splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"
                ]
                assert [frame["choices"][0]["delta"] for frame in frames] == [
                    {"role": "assistant"},
                    {"content": corrected},
                    {},
                ]
                assert response.text.endswith("data: [DONE]\n\n")
                assert all(
                    body["response_format"] == payload["response_format"]
                    for _, body, _ in state["posts"]
                )
            else:
                assert response.json()["choices"][0]["message"]["content"] == corrected
                assert committed not in response.text
            return

        assert "PRIVATE-CORRECTION-REASONING" not in response.text
        assert corrected not in response.text
        assert response.text.endswith("data: [DONE]\n\n")
        frames = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert (
            len({(frame["id"], frame["created"], frame["model"]) for frame in frames})
            == 1
        )
        chunks = [frame["choices"][0] for frame in frames]
        assert [chunk["delta"] for chunk in chunks] == [
            {"role": "assistant"},
            {"content": "committed "},
            {"content": "answer"},
            *([{"tool_calls": [accepted]}] if choice == "auto" else []),
            {},
        ]
        assert all(chunk["finish_reason"] is None for chunk in chunks[:-1])
        assert chunks[-1]["finish_reason"] == (
            "tool_calls" if choice == "auto" else "stop"
        )
        original, retry = [body for _, body, _ in state["posts"]]
        assert original["messages"] == payload["messages"]
        assert retry["messages"][: len(original["messages"])] == original["messages"]
        assert retry["messages"].count({"role": "assistant", "content": committed}) == 1
        assert all("tool_calls" not in message for message in retry["messages"])
        assert {key: value for key, value in retry.items() if key != "messages"} == {
            key: value for key, value in original.items() if key != "messages"
        }


def incomplete_native_sse(*frames):
    return b"".join(
        b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames
    )


@pytest.mark.parametrize("interruption", ["unconfirmed-stop", "private-eof"])
def test_strata_resumes_unpublished_tool_batch_in_same_sse(
    native_servers, interruption
):
    committed = "committed answer"
    eof = interruption == "private-eof"
    accepted = inspect_delta("accepted-call", '{"key":"replacement"}')

    def responses(index, _request):
        if index == 0:
            return [
                _chunk(content=committed),
                _chunk(
                    tools=[
                        inspect_delta(
                            "unconfirmed-call",
                            '{"wrong_key":"x"}' if eof else '{"key":"valid-json"}',
                        ),
                        inspect_delta("unconfirmed-sibling", '{"key":"y"}', index=1),
                    ]
                ),
                _chunk(finish="tool_calls" if eof else "stop"),
            ]
        if eof and index == 1:
            return incomplete_native_sse(
                _chunk(content="PRIVATE-INTERRUPTED-CORRECTION"),
                _chunk(tools=[inspect_delta("interrupted-call", '{"key":"partial"}')]),
            )
        return [
            _chunk(content="PRIVATE-ACCEPTED-CORRECTION"),
            _chunk(tools=[accepted]),
            _chunk(finish="tool_calls"),
        ]

    url, state = native_servers(responses=responses)
    payload = {
        "model": "chat-model",
        "messages": [{"role": "user", "content": "fixture"}],
        "tools": TOOLS,
        "stream": True,
    }
    with client(config_for((url, {}))) as (api, app):
        response = api.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200
        assert response.text.count("data: [DONE]\n\n") == 1
        assert response.text.endswith("data: [DONE]\n\n")
        frames = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert len({frame["id"] for frame in frames}) == 1
        choices = [frame["choices"][0] for frame in frames]
        assert [choice["delta"] for choice in choices] == [
            {"role": "assistant"},
            {"content": committed},
            {"tool_calls": [accepted]},
            {},
        ]
        assert [choice["finish_reason"] for choice in choices] == [
            None,
            None,
            None,
            "tool_calls",
        ]
        assert len(state["posts"]) == (3 if eof else 2)
        original = state["posts"][0][1]
        for _, retry, _ in state["posts"][1:]:
            assert (
                retry["messages"][: len(original["messages"])] == original["messages"]
            )
            assert (
                retry["messages"].count({"role": "assistant", "content": committed})
                == 1
            )
            assert all("tool_calls" not in message for message in retry["messages"])
        if eof:
            assert state["posts"][1][1] == state["posts"][2][1]
        snapshot = app.state.relay_service.registry.snapshot()
        assert snapshot["active"] == []
        summary = snapshot["last_completed"]
        assert summary["status"] == "completed"
        assert summary["corrections_used"] == (2 if eof else 1)
        attempts = summary["tool_recovery_attempts"]
        assert attempts[0]["native_finish_reason"] == ("tool_calls" if eof else "stop")
        initial_reason = (
            "tool_arguments_schema_mismatch" if eof else "strata_tool_call_incomplete"
        )
        assert initial_reason in attempts[0]["reasons"]
        if eof:
            assert attempts[1]["terminal_reason"] == "early_eof"
        assert attempts[-1]["native_finish_reason"] == "tool_calls"
        assert attempts[-1]["outcome"] == "accepted"


@pytest.mark.parametrize(
    ("arguments", "expected_hint"),
    [
        ('{"ignored_key":"REJECTED-VALUE"}', 'Missing required fields ["key"]'),
        ('{"key":["REJECTED-VALUE"]}', 'Field "key" must have JSON type "string"'),
    ],
    ids=["missing-required", "wrong-type"],
)
def test_late_tool_recovery_uses_private_schema_feedback(
    native_servers, arguments, expected_hint
):
    committed = "Visible status."
    accepted = inspect_delta("accepted-call", '{"key":"valid"}')

    def responses(attempt, body):
        corrected = attempt > 0 and expected_hint in body["messages"][-1]["content"]
        if corrected:
            return [_chunk(tools=[accepted]), _chunk(finish="tool_calls")]
        initial_delta = inspect_delta("rejected-call", arguments[:8])
        rest = {"index": 0, "function": {"arguments": arguments[8:]}}
        return [
            _chunk(content=committed if attempt == 0 else "private correction text"),
            _chunk(tools=[initial_delta]),
            _chunk(tools=[rest]),
            _chunk(finish="tool_calls"),
        ]

    url, state = native_servers(responses=responses)
    payload = {
        "model": "chat-model",
        "messages": [{"role": "user", "content": "fixture"}],
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0.3,
        "stream": True,
    }
    with client(config_for((url, {}))) as (api, app):
        response = api.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200
        assert response.text.count("data: [DONE]\n\n") == 1
        assert expected_hint not in response.text
        frames = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert len({frame["id"] for frame in frames}) == 1
        choices = [frame["choices"][0] for frame in frames]
        assert [choice["delta"] for choice in choices] == [
            {"role": "assistant"},
            {"content": committed},
            {"tool_calls": [accepted]},
            {},
        ]
        assert choices[-1]["finish_reason"] == "tool_calls"
        summary = app.state.relay_service.registry.snapshot()["last_completed"]
        assert summary["corrections_used"] == 1
        assert (
            "tool_arguments_schema_mismatch"
            in summary["tool_recovery_attempts"][0]["reasons"]
        )
        assert expected_hint not in json.dumps(summary)

    original, correction = [body for _, body, _ in state["posts"]]
    assert original["messages"] == payload["messages"]
    assert original["tools"] == TOOLS
    assert correction["messages"][:-1] == [
        *original["messages"],
        {"role": "assistant", "content": committed},
    ]
    assert correction["messages"][-1]["role"] == "user"
    assert correction["messages"][-1]["content"].count(expected_hint) == 1
    assert "REJECTED-VALUE" not in correction["messages"][-1]["content"]
    assert "ignored_key" not in correction["messages"][-1]["content"]
    assert {key: value for key, value in correction.items() if key != "messages"} == {
        key: value for key, value in original.items() if key != "messages"
    }


def test_private_schema_feedback_omits_overlong_notes_and_legacy_subschemas(
    native_servers,
):
    long_name = "long_" + "x" * 300
    schemas = {
        "many": {"required": [f"declared_{i}" for i in range(50)]},
        long_name: {"required": ["key"]},
        "legacy": {
            "$schema": "http://json-schema.org/draft-03/schema#",
            "properties": {
                "key": {
                    "type": [
                        "string",
                        {"type": "integer", "description": "PRIVATE-SCHEMA-TEXT"},
                    ]
                }
            },
        },
        "union": {"properties": {"key": {"type": ["string", "integer"]}}},
        **{f"tool{i}": {"required": [f"field{i}"]} for i in range(6)},
    }
    tools, deltas = [], []
    for index, (name, schema) in enumerate(schemas.items()):
        tools.append(
            {"type": "function", "function": {"name": name, "parameters": schema}}
        )
        args = '{"key":false}' if name in {"legacy", "union"} else "{}"
        delta = inspect_delta(f"rejected-{index}", args, index=index)
        delta["function"]["name"] = name
        deltas.append(delta)

    accepted = inspect_delta("accepted-call", '{"key":"valid"}')
    accepted["function"]["name"] = "union"

    def responses(attempt, _body):
        if attempt:
            return [_chunk(tools=[accepted]), _chunk(finish="tool_calls")]
        return [
            _chunk(content="Visible status."),
            _chunk(tools=deltas),
            _chunk(finish="tool_calls"),
        ]

    url, state = native_servers(responses=responses)
    with client(config_for((url, {}))) as (api, _app):
        response = api.post(
            "/v1/chat/completions",
            json={
                "model": "chat-model",
                "messages": [{"role": "user", "content": "fixture"}],
                "tools": tools,
                "stream": True,
            },
        )
        assert response.status_code == 200
        assert response.text.count('"id":"accepted-call"') == 1
        assert response.text.count("data: [DONE]\n\n") == 1

    assert len(state["posts"]) == 2
    feedback = state["posts"][1][1]["messages"][-1]["content"]
    assert "tool_arguments_schema_mismatch" in feedback
    assert "PRIVATE-SCHEMA-TEXT" not in feedback
    assert "declared_0" not in feedback
    assert f'Tool "{long_name}":' not in feedback
    assert feedback.count("must have JSON type") == 1
    assert '["string", "integer"]' in feedback
    assert feedback.count("Missing required fields") == 3
    assert "field2" in feedback and "field3" not in feedback


@pytest.mark.parametrize(
    ("failure", "posts"),
    [
        ("no-tool", 4),
        ("schema-mismatch", 4),
        ("server-mcp", 1),
        ("repair-server-mcp", 2),
        ("incomplete", 2),
        ("early-eof", 4),
        ("early-eof-with-mcp", 2),
        ("native-server-error", 2),
    ],
)
def test_late_tool_recovery_failure_keeps_committed_prose(
    native_servers, failure, posts, caplog
):
    committed = "committed answer"

    def responses(index, _request):
        if index:
            if failure in {"early-eof", "early-eof-with-mcp"}:
                return incomplete_native_sse(
                    _chunk(content="PRIVATE-REPLACEMENT"),
                    *(
                        [{"choices": [], "strata_mcp": {"event": "call"}}]
                        if failure == "early-eof-with-mcp"
                        else []
                    ),
                )
            if failure == "native-server-error":
                return [
                    _chunk(content="PRIVATE-REPLACEMENT"),
                    {
                        "error": {
                            "type": "server_error",
                            "message": "PRIVATE-NATIVE-ERROR",
                        }
                    },
                ]
            if failure == "repair-server-mcp":
                return [
                    _chunk(tools=[inspect_delta("private-repair", '{"key":"ok"}')]),
                    {"choices": [], "strata_mcp": {"event": "call"}},
                    _chunk(finish="tool_calls"),
                ]
            if failure == "schema-mismatch":
                return [
                    _chunk(content="PRIVATE-REPLACEMENT"),
                    _chunk(
                        tools=[inspect_delta("private-repair", '{"wrong_key":"x"}')]
                    ),
                    _chunk(finish="tool_calls"),
                ]
            return [
                _chunk(content="PRIVATE-REPLACEMENT"),
                _chunk(finish="length" if failure == "incomplete" else "stop"),
            ]
        return [
            _chunk(content=committed),
            _chunk(tools=[inspect_delta("private-rejected-call", '{"wrong_key":"x"}')]),
            *(
                [{"choices": [], "strata_mcp": {"event": "call"}}]
                if failure == "server-mcp"
                else []
            ),
            _chunk(finish="tool_calls"),
        ]

    url, state = native_servers(responses=responses)
    payload = {
        "model": "chat-model",
        "messages": [{"role": "user", "content": "fixture"}],
        "tools": TOOLS,
        "stream": True,
    }
    with client(config_for((url, {}))) as (api, app):
        response = api.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200
        assert "[DONE]" not in response.text
        assert "PRIVATE-REPLACEMENT" not in response.text
        assert "PRIVATE-NATIVE-ERROR" not in response.text
        assert "private-rejected-call" not in response.text
        frames = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert len(frames) == 3
        assert frames[-1]["error"]["type"] == "invalid_request_error"
        assert frames[-1]["error"]["code"] == "tool_protocol_error"
        chunks = [frame["choices"][0] for frame in frames[:-1]]
        assert [chunk["delta"] for chunk in chunks] == [
            {"role": "assistant"},
            {"content": committed},
        ]
        assert all(chunk["finish_reason"] is None for chunk in chunks)
        assert len(state["posts"]) == posts
        for _, body, _ in state["posts"][1:]:
            assert (
                body["messages"].count({"role": "assistant", "content": committed}) == 1
            )
        snapshot = app.state.relay_service.registry.snapshot()
        assert snapshot["active"] == []
        summary = snapshot["last_completed"]
        assert summary["status"] == "failed"
        assert summary["error_code"] == "tool_protocol_error"
        assert summary["corrections_used"] == posts - 1
        attempts = summary["tool_recovery_attempts"]
        assert len(attempts) == posts
        assert attempts[0]["native_finish_reason"] == "tool_calls"
        assert "tool_arguments_schema_mismatch" in attempts[0]["reasons"]
        assert attempts[-1]["outcome"] != "accepted"
        assert attempts[-1]["reasons"]
        assert "PRIVATE-NATIVE-ERROR" not in json.dumps(summary)
        assert "PRIVATE-REPLACEMENT" not in json.dumps(summary)
        assert summary["request_id"] in caplog.text
        assert f"corrections={posts - 1}" in caplog.text
        assert "PRIVATE-NATIVE-ERROR" not in caplog.text
        assert "PRIVATE-REPLACEMENT" not in caplog.text
        if failure == "incomplete":
            assert attempts[-1]["native_finish_reason"] == "length"
            assert attempts[-1]["terminal_reason"] == "length_cap"
        if failure in {"early-eof", "early-eof-with-mcp"}:
            assert attempts[-1]["terminal_reason"] == "early_eof"
        if failure == "native-server-error":
            assert attempts[-1]["terminal_reason"] == "upstream_server_error"
        if failure == "schema-mismatch":
            assert all(
                attempt["reasons"] == ["tool_arguments_schema_mismatch"]
                and attempt["native_finish_reason"] == "tool_calls"
                for attempt in attempts
            )
            assert (
                len(
                    {
                        body["messages"][-1]["content"]
                        for _, body, _ in state["posts"][1:]
                    }
                )
                == 1
            )
            assert "Missing required fields" not in caplog.text


@pytest.mark.parametrize("rejected", [False, True], ids=["partial", "rejected"])
def test_tool_sse_visible_cap_withholds_unconfirmed_calls(native_servers, rejected):
    native_frames = [
        _chunk(
            tools=[
                {
                    "index": 0,
                    "id": "unconfirmed-call",
                    "type": "function",
                    "function": {"name": "inspect", "arguments": '{"key":"x"}'},
                }
            ]
        ),
        _chunk(content="abcdefgh"),
        _chunk(finish="tool_calls"),
    ]
    if rejected:
        native_frames.insert(
            0,
            {
                "choices": [],
                "strata_rejected_tool_calls": [
                    {"name": "wrong", "reason": "undeclared"}
                ],
            },
        )
    url, state = native_servers(responses=lambda _index, _request: native_frames)
    config = config_for((url, {}))
    config["llm_defaults"]["runtime_char_token_ratio_seed"] = 1
    with client(config) as (api, app):
        response = api.post(
            "/v1/chat/completions",
            json={
                "model": "chat-model",
                "messages": [{"role": "user", "content": "fixture"}],
                "tools": TOOLS,
                "stream": True,
                "max_tokens": 3,
            },
        )
        assert response.status_code == 200
        assert len(state["posts"]) == 1
        assert not app.state.relay_service.registry.snapshot()["active"]
        if rejected:
            assert "[DONE]" not in response.text
            frames = [
                json.loads(line[6:])
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            assert len(frames) == 1
            assert frames[0]["error"]["code"] == "tool_protocol_error"
            return
        assert response.text.endswith("data: [DONE]\n\n")
        choices = [
            json.loads(line[6:])["choices"][0]
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert [choice["delta"] for choice in choices] == [
            {"role": "assistant"},
            {"content": "abc"},
            {},
        ]
        assert [choice["finish_reason"] for choice in choices] == [None, None, "length"]


def test_tool_sse_preserves_accepted_literal_tool_markup(native_servers):
    prefix, suffix = "<tool_", "call>literal example</tool_call>"
    url, state = native_servers(
        responses=lambda _index, _request: [
            _chunk(content=prefix),
            _chunk(content=suffix),
            _chunk(finish="stop"),
        ]
    )
    with client(config_for((url, {}))) as (api, _app):
        response = api.post(
            "/v1/chat/completions",
            json={
                "model": "chat-model",
                "messages": [{"role": "user", "content": "fixture"}],
                "tools": TOOLS,
                "stream": True,
            },
        )
    assert response.status_code == 200
    choices = [
        json.loads(line[6:])["choices"][0]
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert (
        "".join(choice["delta"].get("content", "") for choice in choices)
        == prefix + suffix
    )
    assert choices[-1]["finish_reason"] == "stop" and len(state["posts"]) == 1


@pytest.mark.parametrize("stream", [False, True])
def test_native_error_is_not_success_or_retried(native_servers, stream):
    url, state = native_servers(responses=lambda _i, _r: 500)
    with client(config_for((url, {}))) as (api, _):
        response = api.post(
            "/v1/chat/completions",
            json={
                "model": "chat-model",
                "messages": [{"role": "user", "content": "x"}],
                "stream": stream,
            },
        )
        assert response.status_code == (200 if stream else 502)
        assert (
            "error" in response.text and "private native failure" not in response.text
        )
        assert (
            "[DONE]" not in response.text
            and '"finish_reason":"stop"' not in response.text
        )
        assert len(state["posts"]) == 1


def test_embedding_direct_http_order_prefix_and_no_tokenizer(native_servers):
    url, state = native_servers("llamacpp")
    config = config_for((url, {}))
    config["embedding_defaults"].update(
        normalize=False,
        batch_size=256,
        embedding_prefixes={"query": "query: ", "document": "document: "},
    )
    with client(config) as (api, _):
        response = api.post(
            "/v1/embeddings",
            json={
                "model": "embedding-model",
                "input": ["same", "日本語", "same"],
                "input_type": "query",
            },
        )
        assert response.status_code == 200, response.text
        rows = response.json()["data"]
        assert [row["index"] for row in rows] == [0, 1, 2]
        assert [row["embedding"][0] for row in rows] == [
            len("query: " + text) for text in ["same", "日本語", "same"]
        ]
        assert "usage" not in response.json()
        assert {p[0] for p in state["posts"]} == {"/v1/embeddings"}
        assert [
            text for _, request, _ in state["posts"] for text in request["input"]
        ] == ["query: same", "query: 日本語", "query: same"]


def test_telemetry_shows_local_observations_without_probing_or_leaking_content(
    native_servers,
):
    chat_url, chat_upstream = native_servers(key="private-chat-key")
    embed_url, embed_upstream = native_servers("llamacpp", key="private-embed-key")
    settings = config_for(
        (chat_url, {"api_key": "private-chat-key"}),
        (embed_url, {"api_key": "private-embed-key"}),
    )
    with client(settings) as (api, _):
        headers = token(api)
        path = "/api/admin/telemetry"
        assert api.get(path).status_code == 401
        empty = api.get(path, headers=headers)
        assert empty.headers["cache-control"] == "no-store"
        assert empty.json()["recent"] == []
        assert empty.json()["catalog_observed_at"] is None
        assert not chat_upstream["gets"] and not embed_upstream["gets"]

        chat = api.post(
            "/v1/chat/completions",
            json={
                "model": "chat-model",
                "messages": [{"role": "user", "content": "private-input"}],
                "stream": True,
            },
        )
        assert chat.status_code == 200 and "native-answer" in chat.text
        response = api.post(
            "/v1/embeddings",
            json={"model": "embedding-model", "input": ["private-embedding", "second"]},
        )
        assert response.status_code == 200, response.text
        assert api.get("/v1/models").is_success
        state_before = [
            (len(upstream["gets"]), len(upstream["posts"]))
            for upstream in (chat_upstream, embed_upstream)
        ]

        response = api.get(path, headers=headers)
        observed = response.json()
        assert response.is_success and observed["catalog_observed_at"]
        assert observed["counters"] == {"completed": 2, "failed": 0, "cancelled": 0}
        embed, chat = observed["recent"]
        assert embed["kind"] == "embedding"
        assert embed["embedding_inputs"] == embed["embedding_outputs"] == 2
        assert chat["kind"] == "chat" and chat["first_text_ms"] >= 0
        assert chat["discovery_http_requests"] == 6
        upstream_posts = len(embed_upstream["posts"])
        http = observed["embedding_http"]
        assert http["by_kind"]["embedding"]["count"] == upstream_posts
        assert http["by_kind"]["tokenize"]["count"] == 0
        assert http["replicas"][0]["model"] == "embedding-model"
        assert http["replicas"][0]["count"] == upstream_posts
        assert http["peak_active_replicas"] == 1
        for private in ("private-", "native-answer", "Authorization", "api_key"):
            assert private not in response.text
        assert state_before == [
            (len(upstream["gets"]), len(upstream["posts"]))
            for upstream in (chat_upstream, embed_upstream)
        ]


def test_clear_observations_route_and_configured_limit_touch_only_recent(
    native_servers,
):
    chat_url, _ = native_servers(key="private-chat-key")
    settings = config_for((chat_url, {"api_key": "private-chat-key"}))
    with client(settings) as (api, _):
        headers = token(api)
        path = "/api/admin/telemetry/observations"
        assert api.get(path, headers=headers).status_code == 405
        assert api.delete(path).status_code == 401

        def chat():
            response = api.post(
                "/v1/chat/completions",
                json={
                    "model": "chat-model",
                    "messages": [{"role": "user", "content": "input"}],
                    "stream": False,
                },
            )
            assert response.status_code == 200, response.text

        chat()
        before = api.get("/api/admin/telemetry", headers=headers).json()
        assert len(before["recent"]) == 1 and before["counters"]["completed"] == 1
        audit_before = api.get("/api/admin/audit", headers=headers).json()["events"]

        cleared = api.delete(path, headers=headers)
        assert cleared.status_code == 200, cleared.text
        assert cleared.json()["recent"] == []
        assert cleared.json()["counters"] == before["counters"]
        after = api.get("/api/admin/telemetry", headers=headers).json()
        assert after["recent"] == []
        assert after["counters"] == before["counters"]
        assert api.get("/api/admin/requests", headers=headers).json()["last_completed"]
        assert (
            api.get("/api/admin/audit", headers=headers).json()["events"]
            == audit_before
        )

        config = api.get("/api/admin/config", headers=headers).json()
        assert config["config"]["telemetry"] == {
            "retained_observations": 128,
            "retained_max_age_sec": None,
        }
        config["config"]["telemetry"]["retained_observations"] = 1
        saved = api.put(
            "/api/admin/config",
            headers=headers,
            json={"expected_revision": config["revision"], "config": config["config"]},
        )
        assert saved.status_code == 200, saved.text
        chat()
        chat()
        bounded = api.get("/api/admin/telemetry", headers=headers).json()
        assert len(bounded["recent"]) == 1
        assert bounded["counters"]["completed"] == before["counters"]["completed"] + 2


@pytest.mark.parametrize("stream", [False, True])
def test_security_audit_distinguishes_policy_and_forwarding_across_restart(
    native_servers, tmp_path, stream
):
    def responses(index, _request):
        if index == 0:
            delta = inspect_delta("blocked-call", '{"wrong":"PRIVATE-ARGUMENT"}')
        else:
            delta = inspect_delta("accepted-call", '{"key":"PRIVATE-ARGUMENT"}')
        return [
            _chunk(reasoning="PRIVATE-REASONING"),
            _chunk(tools=[delta]),
            _chunk(finish="tool_calls"),
        ]

    upstream, state = native_servers(responses=responses, key="PRIVATE-KEY")
    config_path = tmp_path / "relay.json"
    initial = config_for((upstream, {"api_key": "PRIVATE-KEY"}))
    service = RelayService(RelayConfigStore(config_path, initial))
    path, export_path = "/api/admin/audit", "/api/admin/audit/export"
    with client(service=service) as (api, _):
        headers = token(api)
        assert api.get(path).status_code == 401
        assert api.get(export_path).status_code == 401
        response = api.post(
            "/v1/chat/completions",
            headers={
                "X-Relay-Audit-Session": "session-fixture",
                "X-Relay-Audit-Correlation": "correlation-fixture",
                "X-Unrelated": "PRIVATE-HEADER",
            },
            json={
                "model": "chat-model",
                "messages": [{"role": "user", "content": "PRIVATE-MESSAGE"}],
                "tools": TOOLS,
                "stream": stream,
            },
        )
        assert response.is_success, response.text
        assert "accepted-call" in response.text and len(state["posts"]) == 2
        count_before = (len(state["gets"]), len(state["posts"]))
        observed = api.get(path, headers=headers).json()
        assert observed["storage"] == "persistent"
        assert observed["dropped_events"] == 0
        rows = list(reversed(observed["events"]))
        assert [
            (row["phase"], row["outcome"], row["tool_call_id"]) for row in rows
        ] == [
            ("model_proposal", "proposed", "blocked-call"),
            ("relay_decision", "blocked", "blocked-call"),
            ("model_proposal", "proposed", "accepted-call"),
            ("relay_decision", "approved", "accepted-call"),
            ("generation", "completed", None),
            ("relay_decision", "forwarded", "accepted-call"),
        ]
        assert rows[1]["reason"] == "tool_arguments_schema_mismatch"
        assert rows[3]["verified_scope"] == "declared_tool_schema"
        # The generation row carries the completion class and the declared
        # session, so a later reader can reconstruct what was delivered.
        assert rows[4]["reason"] == "valid_tool_call"
        assert rows[4]["session_id"] == "session-fixture"
        assert rows[4]["session_source"] == "client_declared"
        assert rows[5]["source"] == "relay_transport"
        assert len({row["request_id"] for row in rows}) == 1
        assert {row["correlation_id"] for row in rows} == {"correlation-fixture"}
        assert {row["session_source"] for row in rows} == {"client_declared"}
        assert {row["runtime"] for row in rows} == {"strata"}
        assert observed["coverage"]["executor_dispatch"] is None
        assert observed["coverage"]["network_connection"] is None
        assert all(row["destination_host"] is None for row in rows)
        for body in (json.dumps(observed), api.get(export_path, headers=headers).text):
            assert "PRIVATE-" not in body and "arguments" not in body.replace(
                "tool_arguments_schema_mismatch", ""
            )
        assert count_before == (len(state["gets"]), len(state["posts"]))

    reopened = RelayService(RelayConfigStore(config_path))
    with client(service=reopened) as (api, _):
        headers = token(api)
        filters = {"session_id": "session-fixture", "outcome": "blocked"}
        found = api.get(path, headers=headers, params=filters).json()["events"]
        assert [row["tool_call_id"] for row in found] == ["blocked-call"]
        export = api.get(export_path, headers=headers, params=filters)
        assert export.headers["content-type"].startswith("application/x-ndjson")
        assert export.headers["content-disposition"].startswith("attachment")
        assert [json.loads(line) for line in export.text.splitlines()] == found
        assert (
            api.get(path, headers=headers, params={"from": "invalid"}).status_code
            == 400
        )


def test_security_audit_returns_only_attested_executor_and_network_events():
    with client() as (api, app):
        store = app.state.relay_audit.store
        identity = {"request_id": "request-a", "correlation_id": "sequence-a"}
        store.append(
            **identity,
            source="executor",
            phase="executor_dispatch",
            outcome="dispatched",
            tool_name="inspect",
            connector_id="fixture-executor",
        )
        store.append(
            **identity,
            source="network_monitor",
            phase="network_connection",
            outcome="observed",
            destination_host="127.0.0.1",
            destination_port=8080,
            connector_id="fixture-monitor",
        )
        headers = token(api)
        path = "/api/admin/audit"
        result = api.get(path, headers=headers).json()
        assert [row["source"] for row in result["events"]] == [
            "network_monitor",
            "executor",
        ]
        assert result["coverage"]["executor_outcome"] is None
        network = api.get(
            path, headers=headers, params={"destination": "127.0.0.1:8080"}
        ).json()["events"]
        assert len(network) == 1
        assert network[0]["destination_class"] == "loopback"
        assert network[0]["connector_id"] == "fixture-monitor"
        assert not api.get(
            path, headers=headers, params={"phase": "executor_outcome"}
        ).json()["events"]
        assert not api.post(path, headers=headers, json=network[0]).is_success


def test_unavailable_audit_does_not_break_relay(tmp_path):
    config_path = tmp_path / "relay.json"
    database = tmp_path / "relay.json.audit.sqlite3"
    database.write_bytes(b"not an audit database")
    database.chmod(0o600)
    with client(service=RelayService(RelayConfigStore(config_path))) as (api, _):
        headers = token(api)
        assert api.get("/health").is_success
        assert (
            api.get("/api/admin/audit", headers=headers).json()["storage"]
            == "unavailable"
        )
        assert api.get("/api/admin/audit/export", headers=headers).status_code == 503
    assert database.read_bytes() == b"not an audit database"


class ControlledService(RelayService):
    """Owned SDK-work stand-in for ASGI disconnect/backpressure tests only."""

    def __init__(self, *, first_event=False, first_event_gate=None):
        super().__init__()
        self.started, self.release, self.stopped = Event(), Event(), Event()
        self.first_event = first_event
        self.first_event_gate = first_event_gate

    def chat(self, request, *, emit=None, cancel_event=None, request_id=None):
        with self._operation(
            "chat", request.model, cancel_event, request_id
        ) as operation:
            self.started.set()
            try:
                if emit and self.first_event:
                    if self.first_event_gate is not None:
                        while not self.first_event_gate.wait(0.002):
                            operation.check()
                    for _ in range(3):
                        emit(LLMStreamEvent("content", "fixture"))
                while not self.release.wait(0.002):
                    operation.check()
                operation.check()
                if emit:
                    emit(LLMStreamEvent("terminal", terminal_reason="completed"))
                else:
                    return LLMCallResult("fixture")
            finally:
                self.stopped.set()


async def until(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.002)


async def invoke(app, *, stream, messages, sent, send_block=None):
    payload = json.dumps(
        {
            "model": "fixture",
            "messages": [{"role": "user", "content": "fixture"}],
            "stream": stream,
        }
    ).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [
            (b"host", b"127.0.0.1:8088"),
            (b"content-type", b"application/json"),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8088),
    }
    await messages.put({"type": "http.request", "body": payload, "more_body": False})

    async def send(message):
        sent.append(message)
        if (
            send_block is not None
            and message["type"] == "http.response.body"
            and message.get("body", b"").startswith(b"data: ")
        ):
            await send_block.wait()

    await app(scope, messages.get, send)


def test_sse_opens_and_keeps_idle_without_cancelling_or_buffering_data(monkeypatch):
    monkeypatch.setattr("runtime_llama.relay.app._SSE_KEEPALIVE_SECONDS", 0.01)

    async def scenario():
        first_event_gate = Event()
        service = ControlledService(first_event=True, first_event_gate=first_event_gate)
        app = create_app(service=service)
        messages, sent = asyncio.Queue(), []
        task = asyncio.create_task(
            invoke(app, stream=True, messages=messages, sent=sent)
        )

        def bodies():
            return [message["body"] for message in sent if "body" in message]

        try:
            await until(lambda: bodies().count(b": keep-alive\n\n") >= 2)
            assert sent[0]["type"] == "http.response.start"
            assert dict(sent[0]["headers"])[b"content-type"].startswith(
                b"text/event-stream"
            )
            assert bodies()[0] == b": relay connected\n\n"
            assert all(body.startswith(b":") for body in bodies())
            assert not service.stopped.is_set()

            first_event_gate.set()
            await until(
                lambda: any(b'"content":"fixture"' in body for body in bodies())
            )
            assert not service.stopped.is_set()
            assert b"data: [DONE]\n\n" not in bodies()

            service.release.set()
            await asyncio.wait_for(task, 3)
            assert bodies()[-2:] == [b"data: [DONE]\n\n", b""]
            assert service.stopped.is_set()
            assert app.state.relay_bridges == {}
        finally:
            first_event_gate.set()
            service.release.set()
            await asyncio.gather(task, return_exceptions=True)
            service.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("stream", [False, True])
def test_quiet_prefill_disconnect_and_asgi_task_cancel_drain(stream):
    async def scenario(task_cancel):
        service = ControlledService()
        app = create_app(service=service)
        messages, sent = asyncio.Queue(), []
        task = asyncio.create_task(
            invoke(app, stream=stream, messages=messages, sent=sent)
        )
        try:
            await until(service.started.is_set)
            if task_cancel:
                task.cancel()
            else:
                await messages.put({"type": "http.disconnect"})
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 3)
            assert service.stopped.is_set()
            assert service.registry.snapshot()["active"] == []
            assert app.state.relay_bridges == {}
        finally:
            service.release.set()
            await asyncio.gather(task, return_exceptions=True)
            service.close()

    asyncio.run(scenario(False))
    asyncio.run(scenario(True))


def test_stop_interrupts_backpressured_send_and_does_not_cancel_sibling():
    async def scenario():
        service = ControlledService(first_event=True)
        app = create_app(service=service)
        queues, sent = [asyncio.Queue(), asyncio.Queue()], [[], []]
        blocked = asyncio.Event()
        tasks = [
            asyncio.create_task(
                invoke(app, stream=True, messages=q, sent=out, send_block=blocked)
            )
            for q, out in zip(queues, sent)
        ]
        try:
            await until(lambda: len(service.registry.snapshot()["active"]) == 2)
            await until(
                lambda: all(
                    any(
                        message.get("body", b"").startswith(b"data: ")
                        for message in out
                    )
                    for out in sent
                )
            )
            identifier = service.registry.snapshot()["active"][0]["request_id"]
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url=ORIGIN
            ) as api:
                session = (await api.get("/api/admin/session")).json()
                response = await api.post(
                    f"/api/admin/requests/{identifier}/cancel",
                    headers={"X-Relay-Admin-Token": session["admin_token"]},
                )
                assert response.status_code == 200
            await until(lambda: len(service.registry.snapshot()["active"]) == 1)
            await until(lambda: sum(task.done() for task in tasks) == 1)
            assert sum(task.done() for task in tasks) == 1
            await queues[1 if tasks[0].done() else 0].put({"type": "http.disconnect"})
            await asyncio.wait_for(asyncio.gather(*tasks), 3)
            assert (
                service.registry.snapshot()["active"] == []
                and app.state.relay_bridges == {}
            )
        finally:
            blocked.set()
            service.release.set()
            for q in queues:
                await q.put({"type": "http.disconnect"})
            await asyncio.gather(*tasks, return_exceptions=True)
            service.close()

    asyncio.run(scenario())


def test_server_shutdown_hook_stops_quiet_calls_before_lifespan_wait():
    async def scenario():
        service = ControlledService()
        app = create_app(service=service)
        messages, sent = asyncio.Queue(), []
        task = asyncio.create_task(
            invoke(app, stream=True, messages=messages, sent=sent)
        )
        try:
            await until(service.started.is_set)
            app.state.relay_cancel_all()
            app.state.relay_cancel_all()
            await asyncio.wait_for(task, 3)
            assert service.stopped.is_set()
            assert (
                app.state.relay_bridges == {}
                and service.registry.snapshot()["active"] == []
            )
        finally:
            service.release.set()
            await asyncio.gather(task, return_exceptions=True)
            service.close()

    asyncio.run(scenario())


def test_console_offers_radiance_without_a_second_backend_list():
    with client() as (api, _app):
        page = api.get("/")
        assert '<option value="radiance">Radiance</option>' in page.text
        assert page.text.count('<option value="llamacpp">llama.cpp</option>') == 1
        assert page.text.count('<option value="strata">Strata</option>') == 1
        assert "Add a llama.cpp, Strata or Radiance endpoint." in page.text
        # The rows and the draft keep rendering the observed backend: no second
        # whitelist of runtime names exists in the console code.
        for asset in (
            "/static/connections.js",
            "/static/catalog.js",
            "/static/config.js",
        ):
            assert "radiance" not in api.get(asset).text
