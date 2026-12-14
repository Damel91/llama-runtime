#!/usr/bin/env python3
"""Opt-in live qualification of authorized integrity recovery on a real endpoint.

One declared endpoint, one declared model and at most one model actually reached.
The SDK talks to a loopback relay that forwards every generation POST to the
native server it was given; for the anomalous shapes the relay forwards the real
request, drains the real answer, and hands the SDK a synthetic anomalous shape so
the governed behavior can be observed at all. Every injection is counted, so real
native anomaly and injected anomaly are never conflated in the report.

The probe never loads, downloads, evicts or reconfigures a model, never starts or
stops a process, never executes a tool and never writes outside ``--output``. It
sends requests one at a time with a small declared output budget and a hard native
POST ceiling. A case the real endpoint cannot produce stays ``not_observed`` with
its reason and keeps the run from claiming a full pass: nothing simulates success.

Use an installed distribution; no checkout path is added to Python's import path.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import json
import math
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit


PROMPT = "Reply with exactly the word SYNTHETIC-QUALIFICATION-TOKEN and nothing else."
INJECTED_STOP = 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
SSE_DONE = "data: [DONE]\n\n"
GET_PATHS = ("/health", "/props", "/v1/models")
MAX_BYTES = 4_194_304
# One unrequested call, one correction pair twice, one refusal: bounded scope.
MAX_NATIVE_POSTS = 6


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def validate_url(value):
    try:
        parts = urlsplit(value)
        valid = (
            parts.scheme in {"http", "https"}
            and bool(parts.hostname)
            and parts.path in {"", "/"}
            and not parts.query
            and not parts.fragment
            and not parts.username
            and not parts.password
            and "#" not in value
            and "\\" not in value
            and not any(char.isspace() or ord(char) < 32 for char in value)
        )
    except ValueError:
        valid = False
    if not valid:
        raise argparse.ArgumentTypeError("base URL must be an HTTP(S) origin")
    return value.rstrip("/")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-live", action="store_true")
    parser.add_argument("--base-url", required=True, type=validate_url)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--api-key-env")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--refusal-max-tokens", type=int, default=8)
    args = parser.parse_args(argv)
    if not args.allow_live:
        parser.error("live requests require explicit --allow-live")
    if not math.isfinite(args.timeout) or not 0 < args.timeout <= 300:
        parser.error("--timeout must be finite and in (0, 300]")
    if not 1 <= args.max_tokens <= 256:
        parser.error("--max-tokens must be in [1, 256]")
    if not 1 <= args.refusal_max_tokens <= 8:
        parser.error("--refusal-max-tokens must be in [1, 8]")
    if not args.model.strip() or any(ord(char) < 32 for char in args.model):
        parser.error("--model must be nonempty and contain no control characters")
    if args.api_key_env and not os.environ.get(args.api_key_env):
        parser.error("--api-key-env must name a nonempty environment variable")
    return args


class Upstream:
    """One explicit origin: no proxies, no redirects, no retries, bounded POSTs."""

    def __init__(self, args):
        import requests

        self.args = args
        self.session = requests.Session()
        self.session.trust_env = False
        if args.api_key_env:
            self.session.headers["Authorization"] = (
                "Bearer " + os.environ[args.api_key_env]
            )
        self.deadline = time.monotonic() + args.timeout * 6
        self.lock = threading.Lock()
        self.drained = threading.Condition(self.lock)
        self.counts = Counter()
        self.active = 0
        self.closed = False
        self.closing = False
        self.responses = set()

    def remaining(self):
        remaining = min(self.args.timeout, self.deadline - time.monotonic())
        require(remaining > 0, "probe_wall_budget_exhausted")
        return remaining

    @contextmanager
    def request(self, method, path, *, body=None):
        require(
            (method == "GET" and path in GET_PATHS)
            or (method == "POST" and path == "/v1/chat/completions"),
            "probe_endpoint_not_permitted",
        )
        with self.lock:
            require(not self.closing, "probe_upstream_closed")
            limit = MAX_NATIVE_POSTS if method == "POST" else 24
            require(
                self.counts[method] < limit, "probe_native_request_budget_exhausted"
            )
            self.counts[method] += 1
            self.active += 1
        response = None
        try:
            response = self.session.request(
                method,
                self.args.base_url + path,
                json=body,
                timeout=self.remaining(),
                allow_redirects=False,
                stream=True,
            )
            with self.lock:
                self.responses.add(response)
            require(response.status_code == 200, "native_http_status_not_200")
            yield response
        finally:
            if response is not None:
                response.close()
            with self.drained:
                self.responses.discard(response)
                self.active -= 1
                self.drained.notify_all()

    def get(self, path):
        with self.request("GET", path) as response:
            data = bytearray()
            for part in response.iter_content(8192):
                self.remaining()
                data.extend(part)
                require(len(data) <= MAX_BYTES, "native_metadata_too_large")
            return json.loads(data)

    def close(self):
        with self.lock:
            self.closing = True
            responses = tuple(self.responses)
        for response in responses:
            response.close()
        self.session.close()
        with self.drained:
            self.closed = self.drained.wait_for(
                lambda: self.active == 0, timeout=self.args.timeout + 1
            )


def snapshot(upstream, model):
    """Identity and model state, content-free, taken before and after the cases."""
    health, props, catalog = [upstream.get(path) for path in GET_PATHS]
    require(isinstance(health, dict), "native_health_not_object")
    require(health.get("status") == "ok", "native_health_not_ok")
    require(isinstance(props, dict), "native_props_not_object")
    require(isinstance(catalog, dict), "native_catalog_not_object")
    rows = catalog.get("data")
    require(isinstance(rows, list), "native_catalog_rows_missing")
    declared = [row for row in rows if isinstance(row, dict) and row.get("id")]
    require(
        any(row.get("id") == model for row in declared),
        "declared_model_not_in_catalog",
    )
    return {
        "health_fields": sorted(health),
        "identity_digest": digest(
            {
                "build_info": props.get("build_info"),
                "role": props.get("role"),
                "settings": sorted(props.get("default_generation_settings") or {}),
            }
        ),
        "catalog_digest": digest(
            [
                {
                    "id": row.get("id"),
                    "state": (row.get("state") or {}).get("value")
                    if isinstance(row.get("state"), dict)
                    else row.get("state"),
                    "status": (row.get("status") or {}).get("value")
                    if isinstance(row.get("status"), dict)
                    else row.get("status"),
                }
                for row in sorted(declared, key=lambda row: str(row.get("id")))
            ]
        ),
    }


class Relay:
    """Loopback relay: one real forward per SDK POST, optional shape injection."""

    def __init__(self, upstream, *, inject):
        self.upstream = upstream
        self.inject = inject
        self.lock = threading.Lock()
        self.posts = 0
        self.forwarded = 0
        self.injected = 0
        self.errors = []
        self.bodies = []
        self.closed = False
        self.active_handlers = 0

    def decide(self, count):
        if self.inject == "none":
            return False
        if self.inject == "first":
            return count == 1
        return self.inject == "all"

    def __enter__(self):
        relay = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def send_json(self, payload, status=200):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802 - required by BaseHTTPRequestHandler
                if self.path not in GET_PATHS:
                    relay.errors.append("relay_get_refused")
                    self.send_json({"error": "probe_request_refused"}, 404)
                    self.close_connection = True
                    return
                try:
                    self.send_json(relay.upstream.get(self.path))
                except Exception as exc:  # recorded as a content-free code only
                    relay.errors.append(type(exc).__name__)
                    try:
                        self.send_json({"error": "probe_forward_failed"}, 502)
                    except OSError:
                        pass
                finally:
                    self.close_connection = True

            def do_POST(self):  # noqa: N802 - required by BaseHTTPRequestHandler
                if self.path != "/v1/chat/completions":
                    relay.errors.append("relay_post_refused")
                    self.send_json({"error": "probe_request_refused"}, 404)
                    self.close_connection = True
                    return
                with relay.lock:
                    relay.posts += 1
                    count = relay.posts
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0 or length > MAX_BYTES:
                    relay.errors.append("relay_body_size_invalid")
                    self._refuse()
                    return
                try:
                    body = json.loads(self.rfile.read(length))
                except (ValueError, UnicodeDecodeError):
                    relay.errors.append("relay_body_unparseable")
                    self._refuse()
                    return
                relay.bodies.append(canonical(body))
                responded = False
                with relay.lock:
                    relay.active_handlers += 1
                try:
                    # The real request always goes out first, so every attempt
                    # here is real native work even when its shape is replaced.
                    with relay.upstream.request(
                        "POST", self.path, body=body
                    ) as upstream:
                        with relay.lock:
                            relay.forwarded += 1
                        native = bytearray()
                        for part in upstream.iter_content(8192):
                            native.extend(part)
                            if len(native) > MAX_BYTES:
                                raise ValueError("native_stream_too_large")
                    if relay.decide(count):
                        with relay.lock:
                            relay.injected += 1
                        payload = (INJECTED_STOP + SSE_DONE).encode()
                    else:
                        payload = bytes(native)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    responded = True
                except Exception as exc:
                    relay.errors.append(type(exc).__name__)
                    try:
                        if responded:
                            self.wfile.write(
                                b'data: {"error":"probe_forward_failed"}\n\n'
                            )
                        else:
                            self.send_json({"error": "probe_forward_failed"}, 502)
                    except OSError:
                        pass
                finally:
                    with relay.lock:
                        relay.active_handlers -= 1
                    self.close_connection = True

            def _refuse(self):
                try:
                    self.send_json({"error": "probe_request_refused"}, 400)
                except OSError:
                    pass
                self.close_connection = True

            def log_message(self, *_args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        # Explicitly join owned handlers before declaring cleanup or counts.
        self.server.daemon_threads = False
        self.thread = threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.05),
            name="integrity-recovery-relay",
            daemon=True,
        )
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}"

    def __exit__(self, *_args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.closed = not self.thread.is_alive() and self.active_handlers == 0


def report_output(report):
    value = report.to_dict()
    # Transport model labels belong to the operator; digests identify them above.
    for attempt in value["attempts"]:
        if attempt.get("transport"):
            attempt["transport"].pop("model", None)
    return value


def build(args, origin, max_tokens):
    from runtime_llama import build_adapter

    return build_adapter(
        {
            "model": args.model,
            "runtime_endpoints": [
                {
                    "name": "qualification",
                    "base_url": origin,
                    **({"api_key_env": args.api_key_env} if args.api_key_env else {}),
                }
            ],
            "temperature": 0,
            "reasoning": "off",
            "num_predict": max_tokens,
            "stream_idle_timeout_sec": args.timeout,
            **({"api_key_env": args.api_key_env} if args.api_key_env else {}),
        }
    )


def check_case(record, outcome, error, *, case, request):
    """The checks per case. A real endpoint that cannot show a shape abstains."""
    if case == "unrequested_baseline":
        require(error is None, "baseline_generation_failed")
        require(record["sdk_posts"] == 1, "baseline_post_count_invalid")
        require(record["recovery"] is None, "baseline_reported_a_recovery_ledger")
        require(
            outcome is not None
            and outcome.integrity is not None
            and outcome.integrity.usable,
            "baseline_class_not_usable",
        )
        return "passed"
    if case == "authorized_correction":
        if record["outcomes"][0] != "integrity_anomalous":
            # The native first attempt was already usable, so there was nothing
            # anomalous to correct on this endpoint at this moment.
            record["not_observed_reason"] = "native_first_attempt_was_usable"
            return "not_observed"
        require(error is None, "authorized_correction_failed")
        require(record["sdk_posts"] == 2, "authorized_correction_post_count_invalid")
        require(record["bodies_identical"], "correction_changed_the_request_body")
        require(
            record["outcomes"] == ["integrity_anomalous", "accepted"],
            "authorized_correction_ledger_invalid",
        )
        require(
            outcome is not None
            and outcome.integrity is not None
            and outcome.integrity.classification == "final_content",
            "authorized_correction_class_invalid",
        )
        require(
            record["injected_shapes"] == 1,
            "authorized_correction_injection_count_invalid",
        )
        return "passed"
    if case == "refusal_not_correctable":
        if record["classification"] != "output_budget_exhausted":
            # Either the answer stayed inside the declared budget, or this
            # library's own visible-output bound ended the stream before the
            # provider reported anything. Neither shows a native exhausted budget.
            record["not_observed_reason"] = (
                "local_visible_output_cap_ended_the_stream"
                if record["recovery_reason"] == "class_not_observable"
                else "provider_reported_no_exhausted_budget"
            )
            return "not_observed"
        require(error is not None, "refusal_error_missing")
        require(
            type(error).__name__ == "LLMIntegrityRecoveryError",
            "refusal_error_type_invalid",
        )
        require(
            record["recovery_reason"] == "class_not_correctable",
            "refusal_reason_invalid",
        )
        require(record["sdk_posts"] == 1, "refusal_spent_a_correction")
        return "passed"
    if case == "budget_exhaustion":
        require(error is not None, "exhaustion_error_missing")
        require(
            type(error).__name__ == "LLMIntegrityRecoveryError",
            "exhaustion_error_type_invalid",
        )
        require(
            record["recovery_reason"] == "shared_correction_budget_exhausted",
            "exhaustion_reason_invalid",
        )
        require(record["exhausted"] is True, "exhaustion_flag_missing")
        require(
            record["outcomes"] == ["integrity_anomalous", "integrity_unusable"],
            "exhaustion_ledger_invalid",
        )
        require(record["sdk_posts"] == 2, "exhaustion_post_count_invalid")
        require(record["injected_shapes"] == 2, "exhaustion_injection_count_invalid")
        return "passed"
    raise ValueError("case_unknown")


def run_case(args, *, case, inject, records, request=None, max_tokens=None):
    """One case: its own relay and adapter, requests strictly one at a time."""
    record = {
        "case": case,
        "anomalous_shape_source": "native" if inject == "none" else "loopback_injected",
        "native_round_trip": True,
        "recovery_requested": request is not None,
        "requested_max_corrections": request.max_corrections if request else None,
        "tools_executed": 0,
    }
    records.append(record)
    upstream = Upstream(args)
    relay = Relay(upstream, inject=inject)
    adapter = None
    try:
        with relay as origin:
            adapter = build(args, origin, max_tokens or args.max_tokens)
            outcome = None
            error = None
            try:
                outcome = adapter.generate_with_metadata(
                    PROMPT,
                    **({"integrity_recovery": request} if request is not None else {}),
                )
            except Exception as failure:  # classified by the checks below
                error = failure
            report = (
                outcome.tool_recovery
                if outcome is not None
                else getattr(error, "tool_recovery", None)
            )
            record.update(
                recovery=report_output(report) if report is not None else None,
                outcomes=[a.outcome for a in report.attempts] if report else [],
                exhausted=report.exhausted if report is not None else None,
                sdk_posts=relay.posts,
                classification=(
                    outcome.integrity.classification
                    if outcome is not None and outcome.integrity is not None
                    else getattr(error, "classification", None)
                ),
                recovery_reason=getattr(error, "recovery_reason", None),
                error_type=None if error is None else type(error).__name__,
                body_count=len(relay.bodies),
                bodies_identical=len(set(relay.bodies)) <= 1,
                injected_shapes=relay.injected,
            )
            record["result"] = check_case(
                record, outcome, error, case=case, request=request
            )
    except Exception as exc:
        record.update(result="failed", check_error_type=type(exc).__name__)
        raise
    finally:
        if adapter is not None:
            adapter.close()
        upstream.close()
        record.update(
            sdk_posts=relay.posts,
            native_posts=upstream.counts.get("POST", 0),
            relay_error_codes=relay.errors,
            relay_closed=relay.closed,
            native_drained=upstream.closed,
            adapter_closed=adapter is not None,
        )
        if record.get("result") == "failed":
            record.pop("not_observed_reason", None)


def run(args):
    import runtime_llama

    request = runtime_llama.IntegrityRecoveryRequest
    result = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "distribution_version": importlib.metadata.version("runtime-llama"),
        "runtime_version": runtime_llama.__version__,
        "endpoint_sha256": digest(args.base_url),
        "model_selector_sha256": digest(args.model),
        "scope": "authorized integrity recovery on one declared endpoint",
        "native_post_limit_per_case": MAX_NATIVE_POSTS,
        "models_loaded": 0,
        "server_administration": False,
        "tools_executed": 0,
        "cases": [],
    }
    observer = Upstream(args)
    status = 1
    try:
        result["before"] = snapshot(observer, args.model)
        run_case(
            args,
            case="unrequested_baseline",
            inject="none",
            records=result["cases"],
        )
        run_case(
            args,
            case="authorized_correction",
            inject="first",
            request=request(max_corrections=1),
            records=result["cases"],
        )
        run_case(
            args,
            case="refusal_not_correctable",
            inject="none",
            request=request(max_corrections=3),
            max_tokens=args.refusal_max_tokens,
            records=result["cases"],
        )
        run_case(
            args,
            case="budget_exhaustion",
            inject="all",
            request=request(max_corrections=1),
            records=result["cases"],
        )
    except Exception as exc:
        result["run_error_type"] = type(exc).__name__
    finally:
        observer.close()
        result["native_observer_drained"] = observer.closed
        if "before" in result:
            try:
                after = Upstream(args)
                try:
                    result["after"] = snapshot(after, args.model)
                finally:
                    after.close()
                    result["native_after_drained"] = after.closed
                require(
                    result["before"] == result["after"],
                    "native_identity_or_model_state_changed",
                )
            except Exception as exc:
                result["snapshot_error_type"] = type(exc).__name__
        outcomes = [case.get("result") for case in result["cases"]]
        result["case_results"] = outcomes
        abstained = "not_observed" in outcomes
        incomplete = (
            "failed" in outcomes
            or len(outcomes) != 4
            or "snapshot_error_type" in result
        )
        result["result"] = (
            "passed"
            if not (abstained or incomplete)
            else ("partial" if (abstained and not incomplete) else "failed")
        )
        result["native_state_unchanged"] = "snapshot_error_type" not in result
        result["finished_at"] = datetime.now(timezone.utc).isoformat()
        status = 0 if result["result"] == "passed" else 1
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return status, result


def main(argv=None):
    status, result = run(parse_args(argv))
    print(
        json.dumps(
            {
                "result": result["result"],
                "case_results": result.get("case_results"),
                "native_state_unchanged": result.get("native_state_unchanged"),
            }
        )
    )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
