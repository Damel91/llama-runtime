"""Radiance adapter behavior on fixtures built from the observed frames.

Every payload shape below reproduces a response recorded from the operator's own
Radiance endpoint on 2026-12-12, as written down in ``docs/RADIANCE.md``: the
duplicated reasoning keys in one delta, the tool-call announcement followed by
per-index argument deltas, the terminal chunk that carries ``timings``, the
usage chunk that only follows ``stream_options.include_usage``, the SSE comment
frames the front may add, and the provider terminals ``abort``/``error``/``""``.
No test here reaches the network.
"""

from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

import pytest

from runtime_llama import RadianceAdapter, build_adapter, build_embedding_adapter
from runtime_llama.adapters.llama import LlamaCppAdapter
from runtime_llama.adapters.strata import StrataAdapter
from runtime_llama.client import ClientHTTPError
from runtime_llama.errors import LLMBackendError, LLMCancelledError

MODEL = "flashnext"

# The native timing extension observed on the response and on chunks.
TIMINGS = {
    "cache_n": 0,
    "prompt_n": 20,
    "prompt_ms": 41.2,
    "prompt_per_token_ms": 2.06,
    "prompt_per_second": 485.4,
    "predicted_n": 5,
    "predicted_ms": 120.7,
    "preempted_ms": 0.0,
    "predicted_per_token_ms": 24.1,
    "predicted_per_second": 41.4,
    "ttft_ms": 63.1,
    "total_ms": 161.9,
}

USAGE = {
    "prompt_tokens": 20,
    "completion_tokens": 5,
    "total_tokens": 25,
    "prompt_tokens_details": {"cached_tokens": 0},
    "completion_tokens_details": {"reasoning_tokens": 3},
}


def frame(delta=None, *, finish=None, **extra):
    """One observed SSE chunk: a choice with a delta and its finish reason."""
    payload = {
        "id": "chatcmpl-observed",
        "object": "chat.completion.chunk",
        "created": 1797061831,
        "model": MODEL,
        "system_fingerprint": "radiance-2.9.0",
        "choices": [
            {
                "index": 0,
                "delta": {} if delta is None else delta,
                "finish_reason": finish,
            }
        ],
        **extra,
    }
    return payload


def role_frame():
    return frame({"role": "assistant", "content": ""})


def reasoning_frame(text):
    # Observed: one delta carries the same incremental text under both keys.
    return frame({"reasoning_content": text, "reasoning": text})


def usage_frame():
    return {"choices": [], "usage": deepcopy(USAGE), "timings": deepcopy(TIMINGS)}


class Client:
    """Fake transport returning the shapes recorded from the runtime."""

    def __init__(self, payloads=None):
        self.payloads = (
            payloads
            if payloads is not None
            else [
                role_frame(),
                frame({"content": "done"}),
                frame(finish="stop", timings=deepcopy(TIMINGS)),
                usage_frame(),
            ]
        )
        self.calls = []
        self.closed_streams = 0
        self.closed = False
        self.gets = []
        self.health_payload = {"status": "ok", "models": {MODEL: "resident"}}
        self.catalog = {
            "object": "list",
            "data": [
                {
                    "id": MODEL,
                    "object": "model",
                    "created": 1797061831,
                    "owned_by": "radiance",
                    "max_model_len": 262144,
                    "capabilities": {
                        "chat": True,
                        "tools": True,
                        "reasoning": True,
                        "grammar": True,
                        "embedding": False,
                        "logprobs": True,
                        "reasoning_efforts": [
                            "none",
                            "minimal",
                            "low",
                            "medium",
                            "xhigh",
                        ],
                    },
                    "state": "resident",
                    "tp": 2,
                    "loads": 1,
                    "unloads": 0,
                }
            ],
        }
        self.properties = {
            "version": "2.9.0",
            "build_info": "radiance 2.9.0",
            "role": "model",
            "model_alias": MODEL,
            "total_slots": 4,
            "is_sleeping": False,
            "default_generation_settings": {"n_ctx": 262144},
        }

    def chat_completion(self, messages, **options):
        self.calls.append({"messages": deepcopy(messages), **deepcopy(options)})

        def stream():
            try:
                for payload in self.payloads:
                    if isinstance(payload, BaseException):
                        raise payload
                    yield deepcopy(payload)
            finally:
                self.closed_streams += 1

        return stream()

    def health(self):
        self.gets.append(("health", None))
        return deepcopy(self.health_payload)

    def models(self):
        self.gets.append(("models", None))
        return deepcopy(self.catalog)

    def props(self, model=None):
        self.gets.append(("props", model))
        return deepcopy(self.properties)

    def close(self):
        self.closed = True


SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
    "additionalProperties": False,
}


def adapter(client=None, **options):
    return RadianceAdapter(model=MODEL, client=client or Client(), **options)


def test_backend_value_builds_the_radiance_adapter_and_never_falls_through():
    built = build_adapter(
        {"model": MODEL, "base_url": "http://127.0.0.1:9", "backend": "radiance"}
    )
    try:
        assert type(built) is RadianceAdapter
        assert issubclass(RadianceAdapter, LlamaCppAdapter)
    finally:
        built.close()
    for backend, expected in (
        ("llamacpp", LlamaCppAdapter),
        ("strata", StrataAdapter),
    ):
        other = build_adapter(
            {"model": MODEL, "base_url": "http://127.0.0.1:9", "backend": backend}
        )
        try:
            assert type(other) is expected
        finally:
            other.close()
    with pytest.raises(ValueError, match="unsupported runtime backend"):
        build_adapter(
            {
                "model": MODEL,
                "base_url": "http://127.0.0.1:9",
                "backend": "radiance.cpp",
            }
        )
    runtime_llama = __import__("runtime_llama")
    assert "RadianceAdapter" in runtime_llama.__all__
    assert runtime_llama.RadianceAdapter is RadianceAdapter


def test_embeddings_stay_on_the_backend_with_observed_embedding_evidence():
    with pytest.raises(ValueError, match="LLM-only"):
        build_embedding_adapter(
            {
                "model": MODEL,
                "base_url": "http://127.0.0.1:9",
                "backend": "radiance",
                "role_id": "embedding",
                "adapter_type": "embedding",
            }
        )


@pytest.mark.parametrize(
    "reasoning,effort",
    [("off", "none"), ("low", "low"), ("medium", "medium"), ("high", "xhigh")],
)
def test_reasoning_uses_the_effort_words_the_template_accepts(reasoning, effort):
    client = Client()
    assert adapter(client, reasoning=reasoning).generate("go") == "done"
    call = client.calls[0]
    assert call["reasoning_effort"] == effort
    assert call["chat_template_kwargs"] == {"enable_thinking": reasoning != "off"}


def test_automatic_reasoning_sends_no_effort_word():
    client = Client()
    assert adapter(client, reasoning="auto").generate("go") == "done"
    assert "reasoning_effort" not in client.calls[0]


def test_structured_output_uses_the_spelling_the_runtime_enforces():
    client = Client([frame({"content": '{"value":42}'}), frame(finish="stop")])
    built = adapter(client, output_mode="json", json_schema=SCHEMA)
    assert built.generate("go") == '{"value":42}'
    assert client.calls[0]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "runtime_llama_response", "schema": SCHEMA},
    }
    assert "strict" not in client.calls[0]["response_format"]["json_schema"]


def test_structured_violation_is_a_local_failure_without_success_terminal():
    client = Client([frame({"content": '{"value":"wrong"}'}), frame(finish="stop")])
    built = adapter(client, output_mode="json", json_schema=SCHEMA)
    events = []
    with pytest.raises(LLMBackendError, match="strata_json_schema_mismatch") as caught:
        for event in built.stream_with_metadata("go"):
            events.append(event)
    assert all(event.kind != "terminal" for event in events)
    assert '{"value":"wrong"}' not in str(caught.value)
    assert client.closed_streams == 1


def test_one_reasoning_delta_with_both_keys_is_read_once():
    client = Client(
        [
            role_frame(),
            reasoning_frame("thinking "),
            reasoning_frame("hard"),
            frame({"content": "done"}),
            frame(finish="stop"),
        ]
    )
    result = adapter(client).generate_with_metadata("go")
    assert result.text == "done"
    assert result.reasoning_text == "thinking hard"


def test_tool_calls_announce_then_stream_arguments_by_index():
    client = Client(
        [
            role_frame(),
            frame(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_observed",
                            "type": "function",
                            "function": {"name": "add", "arguments": ""},
                        }
                    ]
                }
            ),
            frame({"tool_calls": [{"index": 0, "function": {"arguments": '{"a":'}}]}),
            frame({"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}),
            frame(finish="tool_calls", timings=deepcopy(TIMINGS)),
        ]
    )
    result = adapter(client).generate_with_metadata(
        "go",
        tools=[{"type": "function", "function": {"name": "add"}}],
        tool_choice="required",
    )
    assert [call["id"] for call in result.tool_calls] == ["call_observed"]
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {"a": 1}
    assert result.terminal_reason == "tool_calls"
    assert client.calls[0]["tool_choice"] == "required"
    assert client.calls[0]["tools"][0]["function"]["name"] == "add"
    assert client.closed_streams == 1


def test_usage_chunk_after_terminal_carries_usage_and_native_timings():
    client = Client()
    result = adapter(client).generate_with_metadata("go")
    assert result.usage.total_tokens == 25
    assert result.usage.reasoning_tokens == 3
    assert result.server_timings.prompt_n == 20
    assert result.server_timings.predicted_n == 5
    # The request asks for the usage chunk; without it the runtime sends none.
    assert client.calls[0]["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize(
    "finish,expected,kind",
    [
        ("abort", "radiance_generation_aborted", LLMCancelledError),
        ("error", "llama_server_error", LLMBackendError),
        ("", "llama_stream_ended_before_finish_reason", LLMBackendError),
    ],
)
def test_non_success_provider_terminals_are_failures(finish, expected, kind):
    client = Client(
        [role_frame(), frame({"content": "partial "}), frame(finish=finish)]
    )
    events = []
    with pytest.raises(kind, match=expected) as caught:
        for event in adapter(client).stream_with_metadata("go"):
            events.append(event)
    assert all(event.kind != "terminal" for event in events)
    assert client.closed_streams == 1
    assert getattr(caught.value, "native_finish_reason", None) == finish


def test_an_unrecognised_terminal_is_never_a_completed_generation():
    client = Client([frame({"content": "text"}), frame(finish="function_call")])
    with pytest.raises(LLMBackendError, match="llama_unsupported_finish_reason"):
        adapter(client).generate("go")
    assert client.closed_streams == 1


def test_health_reads_state_context_and_slots_from_the_observed_fields():
    client = Client()
    status = adapter(client).health_status()
    assert status["backend"] == "radiance"
    assert status["healthy"] is True and status["backend_ready"] is True
    assert status["model_available"] is True and status["model_ready"] is True
    assert status["model_state"] == "loaded" and status["reason"] == "ready"
    assert status["loaded_context_length"] == 262144
    assert status["observed_slots"] == 4
    assert status["process_lifecycle"] == "external"
    assert client.gets == [("health", None), ("props", None), ("models", None)]


def test_health_does_not_report_readiness_for_another_runtime():
    client = Client()
    client.properties["build_info"] = "b11548-781dbc5ac"
    status = adapter(client).health_status()
    assert status["healthy"] is False and status["model_ready"] is False
    assert status["reason"] == "runtime_identity_unverified"
    assert status["loaded_context_length"] is None
    assert client.gets == [("health", None), ("props", None)]


def test_health_keeps_an_unobserved_state_word_unknown():
    client = Client()
    # The qualification observed only "resident". Any other word stays unknown:
    # it is never read as loaded and never read as absent.
    client.catalog["data"][0]["state"] = "parked"
    status = adapter(client).health_status()
    assert status["model_ready"] is False and status["reason"] == "model_not_loaded"
    assert status["model_state"] == "parked"
    assert status["loaded_context_length"] is None


def test_health_does_not_pick_a_side_when_the_context_fields_disagree():
    client = Client()
    client.catalog["data"][0]["max_model_len"] = 131072
    status = adapter(client).health_status()
    assert status["model_ready"] is True
    assert status["loaded_context_length"] is None


def sse(handler, lines):
    payload = "".join(lines).encode()
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)


class RefusingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    status = 404
    body = {"error": {"message": "The model does not exist", "type": "not_found_error"}}
    posts = []

    def log_message(self, *_args):
        pass

    def do_POST(self):
        self.posts.append(
            json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        )
        wire = json.dumps(self.body).encode()
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(wire)))
        self.end_headers()
        self.wfile.write(wire)


def serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


@pytest.mark.parametrize(
    "status,body,code",
    [
        (404, {"error": {"message": "nope", "type": "not_found_error"}}, None),
        (
            400,
            {
                "error": {
                    "message": "too long",
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                }
            },
            "context_length_exceeded",
        ),
        (
            400,
            {
                "error": {
                    "message": "no such effort",
                    "type": "invalid_request_error",
                    "code": "unsupported_value",
                    "supported": ["none", "minimal", "low", "medium", "xhigh"],
                }
            },
            "unsupported_value",
        ),
    ],
)
def test_provider_refusals_stay_typed_failures_without_a_second_attempt(
    status, body, code
):
    class Handler(RefusingHandler):
        pass

    Handler.status = status
    Handler.body = body
    Handler.posts = []
    server, thread = serve(Handler)
    built = RadianceAdapter(
        model=MODEL, base_url=f"http://127.0.0.1:{server.server_port}"
    )
    try:
        with pytest.raises(ClientHTTPError) as caught:
            built.generate("go", timeout=2)
    finally:
        built.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert caught.value.status_code == status
    assert caught.value.error_code == code
    assert "nope" not in str(caught.value) and "too long" not in str(caught.value)
    assert len(Handler.posts) == 1


def test_real_stream_ignores_comment_frames_and_reads_both_reasoning_keys():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        requests = []

        def log_message(self, *_args):
            pass

        def do_POST(self):
            Handler.requests.append(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            sse(
                self,
                [
                    # The model server sends no comments; a front in front of it
                    # may, and a reader must ignore them.
                    ": waiting\n\n",
                    ": loading model flashnext\n\n",
                    *(
                        "data: " + json.dumps(item) + "\n\n"
                        for item in [
                            role_frame(),
                            reasoning_frame("because "),
                            frame({"content": "done"}),
                            frame(finish="stop", timings=deepcopy(TIMINGS)),
                            usage_frame(),
                        ]
                    ),
                    "data: [DONE]\n\n",
                ],
            )

    server, thread = serve(Handler)
    built = RadianceAdapter(
        model=MODEL, base_url=f"http://127.0.0.1:{server.server_port}"
    )
    try:
        result = built.generate_with_metadata("go", timeout=2)
    finally:
        built.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert result.text == "done" and result.reasoning_text == "because "
    assert result.usage.total_tokens == 25
    assert result.usage.reasoning_tokens == 3
    assert result.server_timings.predicted_ms == 120.7
    request = Handler.requests[0]
    assert request["model"] == MODEL and request["stream"] is True
    assert request["stream_options"] == {"include_usage": True}
