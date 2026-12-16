# Local inference relay

The relay gives HTTP clients access to the existing `runtime_llama` SDK. It
discovers models on configured servers, selects a runtime from the requested
model, and applies the same chat validation, tool recovery and embedding
scheduler used by Python callers. The server operator controls loaded models,
runtime builds and hardware.

## Install and connect

The base distribution keeps the existing `runtime_llama` imports. To install
the optional relay, download the wheel from the [latest GitHub release](https://github.com/Damel91/llama-runtime/releases/latest)
and install it with the `relay` extra. You can also install from a source checkout.

```bash
python -m pip install './runtime_llama-0.24.0-py3-none-any.whl[relay]'
# From a source checkout:
python -m pip install '.[relay]'
```

Choose a configuration path in a private directory. With a new path the relay
starts with an empty connection list and saves the configuration when you
apply changes in the console.

```bash
llama-runtime-relay --config ./relay.json
# Equivalent module entry point:
python -m runtime_llama.relay --config ./relay.json
```

The process runs headlessly. Open `http://127.0.0.1:8088` yourself. Point
inference clients at `http://127.0.0.1:8088/v1`.
Omitting `--config` uses a per-user configuration path. Explicit `--host` and
`--port` apply to the current process and stay outside the saved configuration.
The console shows when the configured listener differs from the running address.

1. In **Connections**, add each runtime origin without `/v1`. For example,
   use `http://localhost:8080` for llama.cpp, `http://localhost:8082` for
   Strata and `http://localhost:8000` for Radiance. Leave runtime selection
   automatic to detect the provider. Endpoint
   authentication, TLS verification and optional private network routing are
   configured per connection.
2. Save changes. In **Models**, refresh the catalog and pick an exact model ID.
   Discovery reads server metadata. Unknown capabilities and context are
   displayed as unknown.
3. In **Settings**, adjust generation and embedding defaults, per-model
   overrides, retained-observation retention, listener and inference access.
   Empty optional settings inherit
   the SDK default. Explicit zero and the separate **No idle limit** choice
   retain their meanings. A successful save applies to new requests. Active
   requests keep their configuration, and listener changes require a restart.
4. In **Requests**, inspect active requests or the last completed summary.
   **Stop request** cancels the selected relay invocation. The summary
   separates accepted usage from observed attempts and records missing
   counters as unknown.

Use **Theme** in the header to switch between **Light** and **Dark**. The
browser remembers your choice for this relay.

## Radiance endpoints

Radiance is a third LLM backend beside llama.cpp and Strata. Choose **Radiance**
in the connection's **Runtime** field, or leave **Detect automatically**: the
identity marker is a root `/props` `build_info` that begins with `radiance`. The
relay selects a runtime per request through the same SDK path that Python callers
use, so a Radiance request runs on `RadianceAdapter`: the same structured-output
spelling, the same reasoning-effort words and the same typed failures. The relay
still manages no model, process or hardware.

What that runtime was observed to do, and what was not, is recorded in
[Radiance runtime contracts](RADIANCE.md), and the discovery and routing rules
that read those fields are in [automatic runtimes](AUTOMATIC-RUNTIMES.md). The
limits that reach relay behavior:

- Structured output travels as `response_format.type="json_schema"` without
  `strict`, because the runtime ignores `json_object` beside a sibling schema and
  never reads `strict`. A `response_format` supplied by an HTTP client is
  forwarded unchanged and the relay adds no check of its own; the SDK's existing
  structured-output check still applies that same declared format, as it already
  did for llama.cpp and Strata, so an answer that does not satisfy it is a typed
  failure with a single request.
- The reasoning effort is sent in the words the served chat template accepts, so
  this project's `high` leaves as that runtime's highest accepted word.
- The provider terminals `abort`, `error` and the empty string stay failures:
  cancellation, upstream error and a missing terminal. The live endpoint never
  produced them, so the deterministic tests reproduce them from recorded frames.
- A provider refusal (unsupported field or value, context overflow, a model not
  served here) stays a typed relay failure on the existing status vocabulary,
  with no implicit retry and no provider text in the response.
- Embeddings are not offered for a Radiance model: the observed runtime declares
  `embedding: false`, and embedding routes need observed embedding evidence.
- The additional native timing counters that runtime reports (`ttft_ms`,
  `total_ms`, `preempted_ms`, `draft_n`) are not part of the shared timing model,
  so they appear in neither the request summary nor the client stream.

Catalog rows show the state read from the runtime's `state` field, the context
confirmed from the observed fields, and only the declared capabilities. A state
word outside the observed set stays unknown, and an unproven loaded context stays
unknown; the OpenCode export then requires an explicit context, as it does for any
model whose remote context is unavailable.

`python probes/qualify_radiance.py --allow-live --base-url … --model … --output …
[--relay]` is the separate opt-in qualification. It exercises the public SDK and,
with `--relay`, a temporary local relay against your own endpoint, and writes a
report outside the repository. Live qualification is not part of
`python -m pytest`, and no behavior of a real model, template or GPU is inferred
from the deterministic fixtures.

## Telemetry

Open **Telemetry** to see active chat and embedding requests, recent outcomes,
and the time of the last catalog observation. Filter active and recent requests
by runtime, model and operation. Process totals count admitted inference since
the relay started. Per-model summaries use the active requests and retained
completions. The relay keeps the latest inference completions in memory, bounded
by the **Telemetry** settings: `telemetry.retained_observations` (a whole count,
default 128) and the optional `telemetry.retained_max_age_sec` age limit that
drops older entries. The status line next to **Recent requests** states the
active limit. **Clear list** empties only that retained list: cumulative
counters, active requests, the last-completed summary and the persistent
security audit are unchanged, and nothing is ever archived to disk.

For chat, **First text at relay** is measured from admission to the first
nonempty visible-text event of a stream. Native prefill, decode and generation
speed appear when reported by the server. The relay's own elapsed time includes
discovery and cleanup. Token counts for the accepted response and recovery
attempts may have different coverage.

For embedding, the request summary counts input texts and produced vectors.
The embedding HTTP panel counts adapter attempts by operation and shows current
and peak overlap by replica. Several relay requests can share a native POST.
These HTTP counters are relay-wide and reflect observed transport work.

The console reads `GET /api/admin/telemetry` with its existing admin session.
Reading a snapshot uses only local observations. Recent summaries contain
operational metadata such as model ID and outcome codes. Request content and
credentials stay outside the telemetry records.

### Security audit

Open **Security audit** within **Telemetry** to trace native tool proposals,
relay validation decisions and tool handoffs. The timeline also identifies
literal tool markup when the relay distinguishes it as text. A handoff records
that the relay sent the tool proposal through its HTTP response. Dispatch and
results require evidence from the executor. Connections by tools or child
processes require a trusted network observation. The console shows **Not
observed** where these sources are unavailable.

The relay keeps a local SQLite database next to the configuration file, named
`<config-name>.audit.sqlite3`. It retains up to 20,000 events from the last 30
days, with pruning on open, read and write. A relay embedded without a file-backed
configuration has a temporary in-memory audit. The console reports storage
availability and dropped events. The database holds typed metadata, including
UTC timestamps, request and correlation IDs and eligible tool identifiers. An
optional `X-Relay-Audit-Session` or `X-Relay-Audit-Correlation` value supplies an
opaque client-declared label. It carries no authority. The default correlation
ID is the relay request ID. Only an observed trusted network event supplies a
destination host, port and known address class.

Use the audit filters to narrow the time range, session, model, tool, phase,
outcome or destination. `GET /api/admin/audit` reads the timeline and returns
the `next_before` cursor for older matching events. `GET /api/admin/audit/export`
downloads the same filtered retained records in JSONL. Both use the existing
admin session. There is currently no public ingestion interface for executor or
network observations.

## Authorized integrity recovery

A chat completion that ends structurally anomalous — no visible content, only
reasoning, an interrupted transport, a timeout, or runaway repetition — normally
reaches the caller as its own typed outcome. The optional `chat_recovery` section
authorizes **one** corrective re-issue of the identical request inside the same
invocation:

```json
{
  "config": {
    "chat_recovery": { "enabled": true, "max_corrections": 1 }
  },
  "revision": 4
}
```

The section is absent or `enabled: false` by default, which is exactly the
behavior without it: one native call per invocation and no new option. When
enabled, `max_corrections` is a whole count from 1 to 3 and is shared by every
correction in that invocation, including tool-proposal correction. A bare boolean
is refused: a decision that names no finite ceiling is not a budget. Only these
classes are eligible; a length cap, a content filter, a cancellation and an
invalid tool proposal are never corrected by this path.

Because the caller asked for a complete answer, a generation the library withholds
becomes a typed error rather than the partial terminal: the console and
`GET /api/admin/audit` then carry
`relay_integrity_recovery_exhausted`,
`relay_integrity_recovery_refused` or
`relay_integrity_content_already_published` with the observed class. Switching the
section off restores the previous outcome for the same shape with no code change.
The correction re-issues the same body to the same selected route: it never
contacts a second endpoint, never re-executes a tool, never republishes text that
was already sent, and never reports success when the budget runs out. Chat only:
embedding requests never carry this option. A new configuration revision changes
the next invocation, and the live behavior on the operator's own runtime is
qualified separately from the deterministic tests.

## Opt-in history observation

A caller that keeps its own conversation can ask the relay, per request, to say
what the history it is about to send looks like structurally. The optional
`chat_history` section makes that request on the operator's behalf:

```json
{
  "config": {
    "chat_history": { "enabled": true, "detail_limit": 64 },
    "model_overrides": {
      "some-model": { "chat_history": { "enabled": false, "detail_limit": 64 } }
    }
  },
  "revision": 5
}
```

The section defaults to `{"enabled": false, "detail_limit": 64}`, and an absent
section is exactly the behavior without it: no option reaches the runtime, the
request body and the number of native calls are unchanged, and the operation
summary carries no history field at all. Both fields are required when the section
is present; `detail_limit` is a whole count from 1 to 1024, the ceiling the library
itself publishes, and a bare boolean is refused because it names no bound. A model
override states the complete decision for that one route and never reaches another
model; without an override the global section applies.

What comes back is the library's own description: an outcome, a reason and counts
— messages, assistant turns, anomalous candidates, withheld field names, and
whether the per-turn detail list was truncated. The console shows those counts
beside the recovery ones. No turn, no role breakdown and no text from the caller or
the model is ever projected, so the relay's telemetry cannot become a second copy
of the request. Nothing is added to the audit archive: the description is telemetry
that leaves no stored row, the schema keeps its existing columns and retention, and
a description never changes what a stored row says.

This section observes and removes no turns. The destructive policies — dropping
reasoning-only turns, compacting older turns — are not admissible here and are
refused by the library, because the population evidence for separating anomalous
turns from legitimate ones does not exist yet. Enabling this section is how that
evidence would be gathered. Chat only: the embedding path never sees the option,
and a client cannot request the analysis through the OpenAI-compatible body, whose
unknown fields are refused. A refusal of an already-valid configuration is reported
as `relay_history_observation_refused`, a relay defect rather than a client
mistake. See [history normalization](HISTORY-NORMALIZATION.md).

## Console access

The console uses its own local administration session. A relay inference key
protects `/v1` and is separate from upstream server keys. Prefer environment
references where available. Literal secrets belong in the private configuration
and are redacted from configuration readback and exports. For private network
connections, supply the [separate tsnet helper](TAILNET.md), save its settings
and start it explicitly in the console.

The local administration session protects against cross-site browser requests.
It is not a remote user account: a client that reaches the console with an
allowed host can obtain a session. Keep the administration listener on a
trusted network when overriding the loopback default.

## HTTP contract

| Route | Behavior |
| --- | --- |
| `GET /v1/models` | Lists observed model IDs. The console shows availability and readiness separately. |
| `POST /v1/chat/completions` | Accepts structured messages and one choice. Supports JSON and SSE with tool calls and reasoning where the runtime provides them. |
| `POST /v1/embeddings` | Accepts a string or a list of strings and returns indexed vectors in input order. Supports float or base64 output. |

For example, replace the model IDs with values from your catalog. Add a Bearer
header if you configured an inference key.

```bash
curl http://127.0.0.1:8088/v1/models
curl --no-buffer http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat-model","messages":[{"role":"user","content":"Explain this change."}],"stream":true}'
curl http://127.0.0.1:8088/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"embedding-model","input":["first text","second text"],"input_type":"document"}'
```

For chat, set `stream: true` to receive `text/event-stream`. The relay sends
an opening SSE comment and a keepalive comment about every 15 seconds while
it waits for events. SSE clients ignore comments. For plain-text chat, visible
text streams as it is generated, including when the request declares tools.
The relay stages reasoning and tool fragments until it validates the proposal.
Text starting with the native `<tool_call>` marker waits for validation as
well. An accepted literal example is returned as text.
A recoverable rejection can trigger up to three corrections on the same route.
After visible text, the relay keeps that text and repairs the pending tool
proposal in the same SSE response. The client receives validated tool calls
and keeps its original text. Corrective prose and reasoning stay private. If
repair cannot complete safely or the budget is exhausted, the stream ends with
a tool protocol error and the client retains the visible text.

The client executes validated tools, retains tool call IDs and submits results
in subsequent messages. JSON responses and structured output with declared
tools use the [default atomic SDK behavior](TOOL-RECOVERY.md).

Set `stream_options.include_usage` to request stream usage. Available counters
describe the accepted generation. Missing counters remain unknown. Client
elapsed time includes transport and coordination, and native timings are
reported separately when available.

Errors use a structured `error` object with a stable code. Invalid or unsupported
parameters receive a request error. Unavailable models, ambiguous selection,
timeouts and recovery exhaustion are separate failure cases. An embedding
split error identifies the rejected inputs and any completed indexed vectors.
For SSE, an error can arrive after the HTTP status has been sent. Stop or
a downstream disconnect can terminate the transport. A successful finish
or `[DONE]` is emitted only on successful completion. Client
transport closure alone cannot verify when native inference stopped.

Embeddings use llama.cpp. `input_type` selects `document`, `query` or `raw`.
When omitted, the configured task applies. Model-specific prefixes can be set
in the console and are applied once. Raw input bypasses task prefixes. The
relay sends direct texts through the existing scheduler without invoking
calibration. The optional total batch target is distributed across usable
replicas and the server can require more HTTP requests. The target does not
cap the submitted text count, and the relay adds no implicit text, model or
memory quotas. Optional capacity policies remain explicit.

## OpenCode export

In **Models**, refresh the catalog and select the chat models to export. If
none are checked, the dialog offers all eligible loaded chat models.
Open **Export OpenCode settings**, choose the OpenCode major version and
default model, and enter the maximum output tokens per generation for each
model. Model loading settings stay on the remote server. The dialog uses
the observed loaded context where available and asks for the effective
context for one conversation when the runtime omits it. It checks that the
output is positive and below that context.

**Generate settings** checks the models and observed context against the
current remote catalog before creating the JSON. If a model or context
has changed, refresh the catalog and reopen the export. Copy or download
the result if you want to apply it on another computer or to a project file.

From the loopback console, select V2 and choose **Apply to OpenCode V2** to
apply those choices directly on the relay host. It runs the same checks
before updating `providers.llama-relay` and `model` in OpenCode's global
configuration. Other settings stay in place. The relay keeps a private
backup of the previous file when it changes an existing configuration.
The target is the OpenCode config directory selected by `OPENCODE_CONFIG_DIR`
or the user config directory, normally `~/.config/opencode`. If both files
exist, the action edits `opencode.jsonc`, which OpenCode loads last.
Project and managed settings can override the global default. If an open
OpenCode session still shows older settings, run `opencode reload`.

| OpenCode | Provider shape |
| --- | --- |
| V1 | `provider.llama-relay` with `npm: "@ai-sdk/openai-compatible"` and `options.baseURL` / `options.apiKey`. |
| V2 | `providers.llama-relay` with `package: "@opencode/ai/providers/openai-compatible"` and `settings.baseURL` / `settings.apiKey`. |

Both exports use the [OpenCode configuration schema](https://opencode.ai/config.json)
and the relay's `/v1` URL. When relay inference authentication is enabled, the
export carries an environment reference such as `{env:LLAMA_RELAY_API_KEY}`.
Set that variable in OpenCode's environment. An unauthenticated local relay
exports the placeholder `relay-local`. Each exported model includes
`limit.context` and `limit.output`. Review OpenCode's defaults for
capabilities the runtime did not report. OpenCode's compaction settings
control when it summarizes the conversation independently of the output
budget.

Client retries and timeouts are independent of the relay's SDK recovery.
Every client retry starts a new invocation with a fresh correction budget.
An outer timeout can expire during prefill or staged tool validation. The
relay can allow unlimited stream idle time while keeping its connection,
JSON, discovery and embedding deadlines finite.

See the [0.18.0 verification record](verification/PUBLIC-RELEASE-0.18.0.md)
for the OpenCode parser and native qualification boundaries.
