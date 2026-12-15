#!/usr/bin/env python3
"""Opt-in live qualification of relay-side history observation on a real endpoint.

The subject is a relay the operator already runs on loopback. The probe sends one
request at a time through ``/v1/chat/completions``, reads what the relay projected
in ``/api/admin/telemetry`` and what it stored in ``/api/admin/audit``, and writes a
report to ``--output``. Nothing is loaded, downloaded, started or stopped here, and
no tool is executed.

Two honesty rules shape the run. First, the probe never writes configuration it
cannot restore exactly: the administration read endpoint redacts secrets, so
toggling the section is refused whenever ``secret_fields`` is nonempty, and the
affected checks stay ``not_observed`` rather than running against a config the probe
could not put back. Second, the probe cannot see the body the relay forwards to the
runtime; body identity is therefore proven by the deterministic tests, and here it is
only corroborated by equal prompt usage across the on and off runs. A case the live
endpoint cannot show keeps its reason and never counts as a pass.

Use an installed distribution; no checkout path is added to Python's import path.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

MARKER = "SYNTHETIC-QUALIFY-HISTORY-MARKER-9F4C"
# A synthetic conversation with no relation to anyone's real traffic: four turns,
# one of them an empty assistant turn, which is the shape the report describes.
MESSAGES = [
    {"role": "system", "content": "Answer with one short sentence."},
    {"role": "user", "content": f"Remember the token {MARKER}."},
    {"role": "assistant", "content": ""},
    {"role": "user", "content": "Reply with exactly: SYNTHETIC-QUALIFY-TOKEN"},
]
ADMIN_TOKEN_HEADER = "X-Relay-Admin-Token"
MAX_BYTES = 4_194_304
# One baseline generation, one with the section on. A third is the restore check.
MAX_CHAT_REQUESTS = 3


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest()


def validate_origin(value):
    """Only a loopback relay: this probe never points an operator at a remote host."""
    try:
        parts = urllib.parse.urlsplit(value)
        host = (parts.hostname or "").lower()
        loopback = host in {"127.0.0.1", "localhost", "::1"} or host.startswith("127.")
        valid = (
            parts.scheme == "http"
            and loopback
            and parts.path in {"", "/"}
            and not parts.query
            and not parts.fragment
            and not parts.username
            and not parts.password
        )
    except ValueError:
        valid = False
    if not valid:
        raise argparse.ArgumentTypeError("relay origin must be loopback HTTP")
    return value.rstrip("/")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-live", action="store_true")
    parser.add_argument("--relay", required=True, type=validate_origin)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--api-key-env", help="name of the relay inference key, if any")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--detail-limit", type=int, default=64)
    parser.add_argument(
        "--no-toggle",
        action="store_true",
        help="observe the section as it already is; never write configuration",
    )
    parser.add_argument(
        "--leave-enabled",
        action="store_true",
        help="leave the section enabled after the run instead of restoring it",
    )
    args = parser.parse_args(argv)
    if not args.allow_live:
        parser.error("live requests require explicit --allow-live")
    if not math.isfinite(args.timeout) or not 0 < args.timeout <= 300:
        parser.error("--timeout must be finite and in (0, 300]")
    if not 1 <= args.max_tokens <= 256:
        parser.error("--max-tokens must be in [1, 256]")
    if not 1 <= args.detail_limit <= 1024:
        parser.error("--detail-limit must be in [1, 1024]")
    if not args.model.strip() or any(ord(char) < 32 for char in args.model):
        parser.error("--model must be nonempty and contain no control characters")
    if args.api_key_env and not os.environ.get(args.api_key_env):
        parser.error("--api-key-env must name a nonempty environment variable")
    if args.leave_enabled and args.no_toggle:
        parser.error("--leave-enabled requires a run that can write configuration")
    return args


class Relay:
    """The operator's loopback relay, one request in flight, no retries."""

    def __init__(self, args):
        self.args = args
        self.token = None
        self.chat_requests = 0

    def call(self, path, *, method="GET", body=None, admin=False, bootstrap=False):
        if not admin and method == "POST":
            self.chat_requests += 1
            require(
                self.chat_requests <= MAX_CHAT_REQUESTS,
                "native_chat_request_ceiling_exceeded",
            )
        request = urllib.request.Request(
            self.args.relay + path,
            method=method,
            data=None if body is None else json.dumps(body).encode(),
        )
        headers = {}
        if admin:
            # The session route is how the token is obtained, so it cannot require it.
            require(bootstrap or self.token, "admin_session_not_established")
            if not bootstrap:
                headers[ADMIN_TOKEN_HEADER] = self.token
        elif self.args.api_key_env:
            headers["Authorization"] = "Bearer " + os.environ[self.args.api_key_env]
        if body is not None:
            headers["Content-Type"] = "application/json"
        for key, value in headers.items():
            request.add_header(key, value)
        try:
            with urllib.request.urlopen(request, timeout=self.args.timeout) as reply:
                payload = reply.read(MAX_BYTES + 1)
                require(len(payload) <= MAX_BYTES, "relay_response_too_large")
                return json.loads(payload)
        except urllib.error.HTTPError as error:
            payload = error.read(MAX_BYTES + 1)
            try:
                detail = json.loads(payload)
            except ValueError:
                detail = {"code": "relay_response_not_json"}
            raise RuntimeError(
                f"relay_rejected_{method}_{path}_{error.code}_"
                f"{detail.get('error', {}).get('code', 'unknown')}"
            ) from None
        except urllib.error.URLError as error:
            raise RuntimeError(f"relay_unreachable_{path}") from error

    def session(self):
        self.token = self.call("/api/admin/session", admin=True, bootstrap=True)[
            "admin_token"
        ]

    def config(self):
        return self.call("/api/admin/config", admin=True)

    def replace(self, revision, config):
        return self.call(
            "/api/admin/config",
            method="PUT",
            body={"expected_revision": revision, "config": config},
            admin=True,
        )

    def telemetry(self):
        return self.call("/api/admin/telemetry", admin=True)

    def audit(self):
        return self.call("/api/admin/audit", admin=True)

    def chat(self):
        return self.call(
            "/v1/chat/completions",
            method="POST",
            body={
                "model": self.args.model,
                "messages": MESSAGES,
                "max_tokens": self.args.max_tokens,
                "temperature": 0,
            },
        )


def _summary(probe):
    recent = probe.telemetry().get("recent") or []
    require(recent, "relay_projected_no_observation")
    return recent[0]


def _generation_rows(audit):
    return [
        row for row in audit.get("events") or [] if row.get("phase") == "generation"
    ]


def _leaks_text(value):
    """No turn, and no text from the caller or the model, may come back."""
    blob = json.dumps(value, ensure_ascii=True, sort_keys=True)
    return (
        MARKER in blob or "Remember the token" in blob or "one short sentence" in blob
    )


def run(args):
    probe = Relay(args)
    checks = {}
    observed = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "relay": args.relay,
        "model": args.model,
        "detail_limit": args.detail_limit,
        "request_body_digest": digest(
            {
                "model": args.model,
                "messages": MESSAGES,
                "max_tokens": args.max_tokens,
                "temperature": 0,
            }
        ),
        "runs": [],
    }

    probe.session()
    before = probe.config()
    original = before["config"]
    section = original.get("chat_history") or {}
    observed["config_revision_before"] = before["revision"]
    observed["chat_history_before"] = dict(section)
    observed["secret_fields"] = list(before.get("secret_fields") or [])

    toggling = not args.no_toggle and not observed["secret_fields"]
    if not args.no_toggle and observed["secret_fields"]:
        # Writing the redacted document back would destroy the operator's keys.
        checks["toggle"] = "skipped_secret_fields_redacted"
    else:
        checks["toggle"] = "performed" if toggling else "not_requested"

    states = [False, True] if toggling else [bool(section.get("enabled"))]
    revision = before["revision"]
    for enabled in states:
        if toggling:
            candidate = json.loads(json.dumps(original))
            candidate["chat_history"] = {
                "enabled": enabled,
                "detail_limit": args.detail_limit,
            }
            replacement = probe.replace(revision, candidate)
            revision = replacement["revision"]
            observed.setdefault("revisions", []).append(
                {"desired_enabled": enabled, "revision": revision}
            )

        audit_before = probe.audit()
        probe.chat()
        audit_after = probe.audit()
        summary = _summary(probe)
        generations = _generation_rows(audit_after)
        new_rows = len(generations) - len(_generation_rows(audit_before))
        entry = {
            "enabled": enabled,
            "config_revision": revision,
            "history_projection": summary.get("history_normalization"),
            "summary_has_history": "history_normalization" in summary,
            "summary": {
                key: summary.get(key)
                for key in ("status", "error_code", "terminal_reason", "usage")
            },
            "new_generation_rows": new_rows,
            "dropped_events": audit_after.get("dropped_events"),
            "generation_row_keys": sorted(
                {key for row in generations[-max(1, new_rows) :] for key in row}
            ),
            "projection_leaks_text": _leaks_text(summary.get("history_normalization")),
            "audit_leaks_text": _leaks_text(generations[-max(1, new_rows) :]),
        }
        observed["runs"].append(entry)

    runs = {row["enabled"]: row for row in observed["runs"]}
    on = runs.get(True)
    off = runs.get(False)

    checks["section_absent_means_no_field"] = (
        "passed"
        if off is not None and not off["summary_has_history"]
        else "not_observed_no_off_run"
    )
    if on is None:
        checks["projection_present_when_enabled"] = "not_observed_section_not_enabled"
    else:
        projection = on["history_projection"] or {}
        required = {
            "outcome",
            "reason",
            "message_count",
            "assistant_turn_count",
            "anomalous_candidate_count",
        }
        checks["projection_present_when_enabled"] = (
            "passed"
            if on["summary_has_history"] and required <= set(projection)
            else "failed_projection_shape"
        )
        checks["projection_is_counts_only"] = (
            "passed"
            if set(projection)
            <= {
                "outcome",
                "reason",
                "message_count",
                "assistant_turn_count",
                "anomalous_candidate_count",
                "dropped_field_count",
                "details_truncated",
            }
            else "failed_projection_fields"
        )
        checks["projection_carries_no_text"] = (
            "passed" if not on["projection_leaks_text"] else "failed_projection_text"
        )
        checks["message_count_matches_request"] = (
            "passed" if projection.get("message_count") == len(MESSAGES) else "failed"
        )
        checks["audit_row_content_free"] = (
            "passed" if not on["audit_leaks_text"] else "failed_audit_text"
        )
        checks["one_generation_row_per_request"] = (
            "passed" if on["new_generation_rows"] == 1 else "failed_row_count"
        )
        checks["nothing_dropped"] = (
            "passed" if not on["dropped_events"] else "failed_dropped_events"
        )
    if on is not None and off is not None:
        checks["audit_schema_unchanged_by_the_option"] = (
            "passed"
            if on["generation_row_keys"] == off["generation_row_keys"]
            and "history_normalization" not in on["generation_row_keys"]
            else "failed_audit_columns"
        )
        # Corroboration only: the probe cannot see the forwarded body. Equal prompt
        # usage across the two runs is what an unchanged body looks like from here.
        on_usage = (on["summary"].get("usage") or {}).get("prompt_tokens")
        off_usage = (off["summary"].get("usage") or {}).get("prompt_tokens")
        if on_usage is None or off_usage is None:
            checks["body_unchanged_corroboration"] = "not_observed_no_prompt_usage"
        else:
            checks["body_unchanged_corroboration"] = (
                "passed" if on_usage == off_usage else "failed_prompt_usage_changed"
            )
    else:
        checks["audit_schema_unchanged_by_the_option"] = "not_observed_single_run"
        checks["body_unchanged_corroboration"] = "not_observed_single_run"

    if toggling and not args.leave_enabled:
        restore = json.loads(json.dumps(original))
        restore["chat_history"] = dict(section) or {
            "enabled": False,
            "detail_limit": 64,
        }
        restored = probe.replace(revision, restore)
        observed["restored_revision"] = restored["revision"]
        checks["configuration_restored"] = (
            "passed"
            if (restored["config"].get("chat_history") or {}).get("enabled")
            is section.get("enabled", False)
            else "failed_restore"
        )
    else:
        checks["configuration_restored"] = (
            "not_requested_leave_enabled" if args.leave_enabled else "not_needed"
        )

    observed["checks"] = checks
    observed["finished_at"] = datetime.now(timezone.utc).isoformat()
    observed["failed"] = sorted(
        name for name, state in checks.items() if state == "failed"
    )
    observed["unobserved"] = sorted(
        name for name, state in checks.items() if state.startswith("not_observed")
    )
    # A check that could not run is never folded into a pass: the operator sees the
    # gap in the outcome itself, not only in a list below it.
    if observed["failed"]:
        observed["outcome"] = "failed"
    elif observed["unobserved"]:
        observed["outcome"] = "passed_with_unobserved"
    else:
        observed["outcome"] = "passed"
    return observed


def main(argv=None):
    args = parse_args(argv)
    try:
        report = run(args)
    except (RuntimeError, ValueError) as error:
        report = {
            "outcome": "aborted",
            "reason": str(error),
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({"outcome": report["outcome"], "checks": report.get("checks", {})})
    )
    return 0 if report["outcome"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
