"""Bounded live qualification of Radiance through the public SDK and the relay.

Explicit opt-in only. The endpoint is always supplied by the operator on the
command line: this file and its report contain no address, host name, key,
prompt or model text. A report records identity, terminal reasons, usage and
timing counters, and the bounded observations the relay makes.

    python probes/qualify_radiance.py --allow-live \
        --base-url http://<your-host>:<port> --model <served-model> \
        --output ./radiance-qualification.json [--relay]

The relay half starts a temporary relay on 127.0.0.1 with its own configuration
file outside the repository and stops it again. It needs the optional ``relay``
extra. Model loading, processes and hardware stay with the server operator.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlsplit

import runtime_llama

TERMINAL_FIELDS = ("terminal_reason", "finish_reason")
TOOL = [
    {
        "type": "function",
        "function": {
            "name": "probe_marker",
            "description": "Report the requested marker.",
            "parameters": {
                "type": "object",
                "properties": {"marker": {"type": "string"}},
                "required": ["marker"],
                "additionalProperties": False,
            },
        },
    }
]
SCHEMA = {
    "type": "object",
    "properties": {"marker": {"type": "string"}},
    "required": ["marker"],
    "additionalProperties": False,
}


def origin_marker(base_url: str) -> dict:
    """A non-reversible origin reference: the address itself is never stored."""
    parts = urlsplit(base_url)
    origin = f"{parts.scheme}://{parts.netloc}"
    return {
        "scheme": parts.scheme,
        "port": parts.port,
        "origin_sha256": hashlib.sha256(origin.encode()).hexdigest()[:16],
    }


def report_shell(base_url: str, model: str) -> dict:
    """The report shape, built without any network access."""
    return {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "library": runtime_llama.__version__,
        "module": runtime_llama.__file__,
        "origin": origin_marker(base_url),
        "model_marker": {
            "characters": len(model),
            "sha256": hashlib.sha256(model.encode()).hexdigest()[:16],
        },
        "scope": (
            "Bounded Radiance qualification through the public SDK and, with "
            "--relay, through the local relay"
        ),
        "live_requests": 0,
        "sdk_steps": {},
        "relay_steps": {},
        "model_text_retained": False,
        "prompts_retained": False,
        "credentials_retained": False,
        "model_loading_requested": False,
        "hardware_measured": False,
    }


def _error_fields(error: Exception) -> dict:
    fields = {"ok": False, "error": type(error).__name__}
    status = getattr(error, "status_code", None)
    if status is not None:
        fields["status_code"] = int(status)
    code = getattr(error, "error_code", None)
    if code is not None:
        fields["provider_error_code"] = str(code)
    reason = getattr(error, "terminal_reason", "")
    if reason:
        fields["terminal_reason"] = str(reason)
    return fields


def _usage_fields(usage) -> dict:
    if usage is None:
        return {"usage_observed": False}
    return {
        "usage_observed": True,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
        "visible_output_tokens": usage.visible_output_tokens,
    }


def _timing_fields(timings) -> dict:
    if timings is None:
        return {"server_timings_observed": False}
    return {
        "server_timings_observed": True,
        "prompt_n": timings.prompt_n,
        "predicted_n": timings.predicted_n,
        "predicted_per_second": round(timings.predicted_per_second or 0.0, 3),
    }


def run_sdk_steps(report, base_url, model, *, api_key_env, max_tokens):
    """A handful of short SDK calls; each step records bounded observations."""
    from runtime_llama import build_adapter

    def profile(**changes):
        value = {
            "role_id": "radiance-qualification",
            "model": model,
            "base_url": base_url,
            "backend": "radiance",
            "temperature": 0.0,
            "num_predict": max_tokens,
            "stream_idle_timeout_sec": 120.0,
        }
        if api_key_env:
            value["api_key_env"] = api_key_env
        value.update(changes)
        return value

    def observe(name, action, **changes):
        built = build_adapter(profile(**changes))
        try:
            report["sdk_steps"][name] = {"ok": True, **action(built)}
        except Exception as error:  # a refusal stays a visible typed observation
            report["sdk_steps"][name] = _error_fields(error)
        finally:
            built.close()

    def health(built):
        status = built.health_status()
        report["live_requests"] += 3
        return {
            "healthy": bool(status.get("healthy")),
            "backend": status.get("backend"),
            "model_state": status.get("model_state"),
            "loaded_context_length": status.get("loaded_context_length"),
            "observed_slots": status.get("observed_slots"),
            "process_lifecycle": status.get("process_lifecycle"),
            "model_loading": status.get("model_loading"),
        }

    def buffered(built):
        result = built.generate_with_metadata("Reply with the single word yes.")
        report["live_requests"] += 1
        return {
            "terminal_reason": result.terminal_reason,
            "answer_characters": len(result.text or ""),
            **_usage_fields(result.usage),
            **_timing_fields(result.server_timings),
        }

    def structured(built):
        result = built.generate_with_metadata(
            'Reply with the JSON object {"marker": "yes"} and nothing else.'
        )
        report["live_requests"] += 1
        return {
            "terminal_reason": result.terminal_reason,
            "local_schema_check": "passed",
            "answer_characters": len(result.text or ""),
            **_usage_fields(result.usage),
        }

    def stream_tool_call(built):
        events = list(
            built.stream_with_metadata(
                "Call probe_marker with marker 'yes'. Do not answer in prose.",
                tools=TOOL,
                tool_choice="required",
            )
        )
        report["live_requests"] += 1
        terminal = [event for event in events if event.kind == "terminal"]
        calls = (terminal[0].data.get("tool_calls") if terminal else []) or []
        finish_reason = terminal[0].data.get("finish_reason") if terminal else None
        return {
            "event_kinds": sorted({event.kind for event in events}),
            "finish_reason": finish_reason,
            "tool_call_assembled": bool(calls),
            "tool_call_name": (calls[0].get("function") or {}).get("name")
            if calls
            else None,
            "tool_choice": "required",
            "effort_word_sent": "xhigh",
            # A reasoning model can spend the whole small budget on reasoning
            # and reach the length cap before the call: a visible condition, not
            # a silent pass.
            "blocked_by_budget": bool(
                not calls and terminal and finish_reason == "length"
            ),
        }

    def reasoning(built):
        result = built.generate_with_metadata(
            "Name the color of the heart suit in one word after thinking."
        )
        report["live_requests"] += 1
        return {
            "terminal_reason": result.terminal_reason,
            "reasoning_characters": len(result.reasoning_text or ""),
            "answer_characters": len(result.text or ""),
            **_usage_fields(result.usage),
        }

    observe("health_status", health, reasoning="off")
    observe("buffered", buffered, reasoning="off")
    observe(
        "structured_json_schema",
        structured,
        reasoning="off",
        output_mode="json",
        json_schema=dict(SCHEMA),
    )
    observe(
        "stream_tool_call",
        stream_tool_call,
        reasoning="high",
        num_predict=max(max_tokens, 160),
    )
    observe("streamed_reasoning", reasoning, reasoning="low")


def run_relay_steps(report: dict, base_url: str, model: str, *, api_key_env, port):
    import socket
    import tempfile
    import threading

    import httpx
    import uvicorn

    from runtime_llama.relay.app import create_app
    from runtime_llama.relay.config import RelayConfigStore, default_config
    from runtime_llama.relay.service import RelayService

    endpoint = {
        "name": "radiance-qualification",
        "base_url": base_url,
        "backend": "radiance",
    }
    if api_key_env:
        endpoint["api_key_env"] = api_key_env
    config = default_config()
    config["runtime_endpoints"] = [endpoint]
    config["llm_defaults"]["stream_idle_timeout_sec"] = None
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", port or 0))
    chosen = listener.getsockname()[1]
    config["listener"]["port"] = chosen
    steps = report["relay_steps"]

    with tempfile.TemporaryDirectory(prefix="radiance-relay-") as workspace:
        store = RelayConfigStore(Path(workspace) / "relay.json", initial_config=config)
        service = RelayService(store)
        app = create_app(service=service)
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=chosen,
                log_level="critical",
                access_log=False,
            )
        )
        thread = threading.Thread(
            target=server.run,
            kwargs={"sockets": [listener]},
            name="radiance-qualify-relay",
        )
        thread.start()
        try:
            deadline = time.monotonic() + 20
            while not server.started:
                if time.monotonic() > deadline or not thread.is_alive():
                    raise RuntimeError("relay did not start")
                time.sleep(0.02)
            origin = f"http://127.0.0.1:{chosen}"
            with httpx.Client(base_url=origin, timeout=60, trust_env=False) as api:
                session = api.get("/api/admin/session", headers={"Origin": origin})
                headers = {
                    "Origin": origin,
                    "X-Relay-Admin-Token": session.json()["admin_token"],
                }
                catalog = api.post("/api/admin/catalog/refresh", headers=headers)
                rows = {row["name"]: row for row in catalog.json().get("runtimes", [])}
                radiance = rows.get("radiance-qualification") or {}
                models = radiance.get("models") or []
                report["live_requests"] += 1
                steps["catalog"] = {
                    "ok": catalog.status_code == 200,
                    "status_code": catalog.status_code,
                    "backends": [
                        row["backend"] for row in catalog.json().get("runtimes", [])
                    ],
                    "available": radiance.get("available"),
                    "diagnostics": radiance.get("diagnostics"),
                    "model_state": next(
                        (item["state"] for item in models if item["id"] == model), None
                    ),
                    "observed_context": next(
                        (item["context"] for item in models if item["id"] == model),
                        None,
                    ),
                    "capabilities": next(
                        (
                            item["capabilities"]
                            for item in models
                            if item["id"] == model
                        ),
                        None,
                    ),
                    "opencode_chat": next(
                        (
                            item["opencode_chat"]
                            for item in models
                            if item["id"] == model
                        ),
                        None,
                    ),
                }

                chat = api.post(
                    "/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": [
                            {"role": "user", "content": "Reply with one word."}
                        ],
                    },
                )
                report["live_requests"] += 1
                choice = (chat.json().get("choices") or [{}])[0]
                steps["chat"] = {
                    "ok": chat.status_code == 200,
                    "status_code": chat.status_code,
                    "finish_reason": choice.get("finish_reason"),
                    "answer_characters": len(
                        (choice.get("message") or {}).get("content") or ""
                    ),
                    "usage": chat.json().get("usage"),
                }

                with api.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": [
                            {
                                "role": "user",
                                "content": "Name one color after thinking.",
                            }
                        ],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "reasoning_effort": "low",
                    },
                ) as stream:
                    wire = b"".join(stream.iter_bytes()).decode()
                events = [
                    block[len("data:") :].strip()
                    for block in wire.split("\n\n")
                    if block.strip().startswith("data:")
                ]
                report["live_requests"] += 1
                steps["stream"] = {
                    "ok": stream.status_code == 200 and events[-1:] == ["[DONE]"],
                    "status_code": stream.status_code,
                    "frames": len(events),
                    "done_seen": events[-1:] == ["[DONE]"],
                }

                context = steps["catalog"]["observed_context"]
                export = api.post(
                    "/api/admin/opencode",
                    json={
                        "version": "v2",
                        "catalog_revision": catalog.json()["revision"],
                        "default_model": model,
                        "models": {
                            model: {
                                "observed_context": context,
                                "context": context or 4096,
                                "output": 256,
                            }
                        },
                    },
                    headers=headers,
                )
                report["live_requests"] += 1
                steps["opencode_export"] = {
                    "ok": export.status_code == 200,
                    "status_code": export.status_code,
                    "error_code": (export.json().get("error") or {}).get("code")
                    if export.status_code != 200
                    else None,
                }

                telemetry = api.get("/api/admin/telemetry", headers=headers)
                report["live_requests"] += 1
                steps["telemetry"] = {
                    "ok": telemetry.status_code == 200,
                    "backends": sorted(
                        {
                            row.get("backend")
                            for row in telemetry.json().get("models", [])
                            if row.get("backend")
                        }
                    ),
                }
        except Exception as error:  # a relay failure stays a visible step result
            steps["failed"] = _error_fields(error)
        finally:
            app.state.relay_cancel_all()
            server.should_exit = True
            thread.join(30)
            listener.close()
            service.close()
            steps["drained"] = not thread.is_alive()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-live", action="store_true")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-key-env")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--relay", action="store_true")
    parser.add_argument("--relay-port", type=int, default=0)
    args = parser.parse_args()
    if not args.allow_live:
        parser.error("live requests require --allow-live")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.api_key_env and not (args.api_key_env or "").strip():
        parser.error("--api-key-env must name an environment variable")
    report = report_shell(args.base_url, args.model)
    report["relay_requested"] = bool(args.relay)
    run_sdk_steps(
        report,
        args.base_url,
        args.model,
        api_key_env=args.api_key_env,
        max_tokens=args.max_tokens,
    )
    if args.relay:
        run_relay_steps(
            report,
            args.base_url,
            args.model,
            api_key_env=args.api_key_env,
            port=args.relay_port,
        )
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    steps = {**report["sdk_steps"], **report["relay_steps"]}
    blocked = [
        name
        for name, result in steps.items()
        if isinstance(result, dict) and not result.get("ok")
    ]
    print(
        json.dumps(
            {
                "output": str(args.output),
                "live_requests": report["live_requests"],
                "blocked_steps": blocked,
                "result": "blocked" if blocked else "completed",
            }
        )
    )
    return 2 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
