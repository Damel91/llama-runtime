# Automatic runtime discovery, Strata and Radiance

Version 0.16.0 adds a Strata LLM backend and model-based automatic routing.
Radiance is added beside them as a third LLM backend, qualified only from the
contracts that runtime was observed to serve.
The deployment declares reachable endpoints. The inference caller supplies a
model and ordinary generation options; the library chooses the supported
runtime that currently reports that model loaded. The distribution remains
`runtime-llama`, imported as `runtime_llama`, with Python 3.11 or later.

## Deployment configuration

```python
from runtime_llama import build_adapter

llm = build_adapter({
    "role_id": "coder",
    "model": "chat-model",
    "runtime_endpoints": [
        {"name": "local-native", "base_url": "http://localhost:8080"},
        {"name": "local-other", "base_url": "http://localhost:8082"},
    ],
    "runtime_discovery_timeout": 5.0,
    "temperature": 0.2,
    "stream_idle_timeout_sec": None,
})
try:
    catalog = llm.discover_models()
    for runtime in catalog.runtimes:
        print(runtime.endpoint.name, runtime.backend, runtime.available)
        print([model.id for model in runtime.loaded_models])
        print(runtime.diagnostics)

    result = llm.generate_with_metadata("Explain this change.")
    print(result.text)
    print(result.runtime_selection.backend)
    print(result.runtime_selection.runtime.endpoint.name)
    print(result.runtime_selection.model.id)
finally:
    llm.close()
```

The endpoint list implies automatic routing; it contains no required backend
choice. A single endpoint can use `backend="auto"` and `base_url` instead.
Construction is HTTP-free. Different processes sharing one IP need different
listening ports, or an operator-managed reverse proxy with distinct routes.
Discovery does not guess ports or scan a LAN.

Each endpoint accepts `name`, `base_url`, optional `api_key` **or**
`api_key_env`, `verify_ssl`, `proxy_url` and `http_connection_policy`.
TLS verification defaults to true. Authentication and proxy configuration
remain attached to that endpoint, including after the selected runtime changes.
Top-level generation credentials are not copied to a configured endpoint list.
Automatic clients ignore ambient proxy and netrc authentication settings.
Never embed credentials in a URL or commit deployment configuration.

## Public interfaces

```text
RuntimeEndpoint(name, base_url, backend="auto", api_key=None, api_key_env=None,
                verify_ssl=True, proxy_url=None, http_connection_policy="close")
RuntimeEndpoint.from_value(endpoint_or_mapping) -> RuntimeEndpoint

discover_runtimes(endpoints, *, timeout=5.0, cancellation_probe=None)
    -> RuntimeCatalog
RuntimeCatalog.runtimes -> tuple[RuntimeObservation, ...]
RuntimeCatalog.http_requests -> int
RuntimeCatalog.select(model, *, purpose="llm") -> RuntimeModelSelection
RuntimeObservation.loaded_models -> tuple[ModelObservation, ...]

AutoRuntimeAdapter(profile)
adapter.discover_models(*, timeout=None, cancellation_probe=None) -> RuntimeCatalog
adapter.current_catalog -> RuntimeCatalog | None
adapter.selected_runtime -> RuntimeModelSelection | None
adapter.close() -> None
```

`build_adapter()` constructs the automatic adapter for a profile using automatic
routing. An injected borrowed client is rejected for that mode because each
endpoint needs its own access configuration and ownership. Existing direct
llama.cpp construction and `backend="llamacpp"` remain available; the public
`StrataAdapter` or `backend="strata"` provides an explicit provider path, and
the public `RadianceAdapter` or `backend="radiance"` provides the Radiance path.
A backend is never assigned by falling through: an unrecognised backend value is
an explicit error rather than llama.cpp.

Generation methods and their request arguments match `LlamaCppAdapter`:
`generate()`, `generate_with_metadata()`, `invoke_with_ctx()`, `stream()`,
`stream_with_metadata()`, tool definitions and correlated tool messages.
Blocking `LLMCallResult` and normalized `LLMStreamEvent` gain an optional
`runtime_selection`. Existing direct adapters leave that field `None`.
Per-event/per-result selection is authoritative for that call; snapshot
properties describe the latest observation and are not a shared active route.

## Probe and selection policy

Every configured endpoint is probed concurrently under one finite deadline.
There are at most three GET attempts per endpoint: `/health`, root `/props`
and `/v1/models`. The catalog is acquired once and root properties are reused.
No inference, tokenization, model-specific props request, load or administration
call is part of discovery. Unavailable and unsupported endpoints stay in the
returned catalog with sanitized diagnostic codes.

Supported automatic runtime identities are **llama.cpp**, **Strata** and
**Radiance**. Health service and build markers must be coherent. An OpenAI-shaped
catalog alone does not establish any of the three identities. Radiance is
identified positively by a root `/props` `build_info` that begins with
`radiance`; that marker is deliberately not readable as a llama.cpp build
marker. Older deployments lacking identity markers may deliberately configure
the endpoint's backend; contradictory observed markers still fail. This is an
operator compatibility override.

Catalog membership alone is not proof of loading. Unknown capabilities and
states remain unknown; explicit unsupported chat capability is excluded from
LLM routing. Strata's health model, loaded catalog entry and root properties
must agree. Its explicit alias rows are collapsed only through their verified
`alias_of` relation. Other catalog entries can remain visible without becoming
eligible for that Strata LLM route.

Radiance spells its load state `state`, its served context `max_model_len` and
embedding support as the singular `embedding`, so those three fields are
projected onto the catalog fields this library reads. Only the observed loaded
marker becomes a loaded model; a state word outside the observed set stays
unknown with a fixed diagnostic and is never read as loaded or as absent. The
loaded context is reported only when the model row and root properties agree. A
model row that declares no capabilities yields unknown capabilities, never
inferred ones. A Radiance model is never eligible for an embedding route: that
runtime declares `embedding: false`, and embeddings remain restricted to the
backend with observed embedding evidence.

An exact canonical ID takes precedence over an alias, including a known ID
that is currently unloaded. Alias matches referring to different canonical
models fail with `runtime_model_ambiguous`. The same canonical ID on several
available endpoints uses stable endpoint configuration order; conflicting
observed content/semantic hashes fail with `runtime_model_ambiguous_identity`.
Missing hashes remain missing and names never prove equal weights.

Each generation refreshes discovery and fixes one selected backend, canonical
model and client for the whole request. There is no global route mutation
that can redirect an in-flight stream, no fallback to a different model after
a lookup failure and no transport replay of a submitted POST. In 0.17.0,
[tool recovery](TOOL-RECOVERY.md) can start a separate corrective generation
inside that same pinned operation after a safely rejected proposal. Moving a model
between servers takes effect on the next request. An observation cannot reserve
the remote model or prevent an operator from changing it after the probe.

## Cancellation and resource ownership

Discovery keeps a finite timeout even with `stream_idle_timeout_sec=None`.
Connection and JSON waits remain finite. A cancellation probe stops only its
operation; close stops all adapter-owned probes and active HTTP clients.
Clients and probe workers drain before their library-owned work is released.
Closing an adapter also closes active sockets when a caller has paused a
stream iterator; callers should still close abandoned iterators themselves.

There are no new implicit text, endpoint, model or memory quotas. Library state
retains only current observation snapshots and active operations; completed
request clients are released. Results retained by a consumer naturally retain
their own immutable selection metadata. Discovery wall time and request counts
include HTTP, parsing, scheduling and cleanup, not pure GPU execution time.

## Strata structured output

The adapter shares the HTTP/SSE transport, message projection, tool assembly,
usage, timing, reasoning, cancellation and guards with llama.cpp. Strata's
schema wire format is provider-specific:

```python
from runtime_llama import build_adapter

llm = build_adapter({
    "model": "chat-model",
    "runtime_endpoints": [{"base_url": "http://localhost:8082"}],
    "output_mode": "json",
    "json_schema": {
        "type": "object",
        "properties": {"ok": {"const": True}},
        "required": ["ok"],
        "additionalProperties": False,
    },
})
try:
    result = llm.generate_with_metadata('Return {"ok": true}.')
    print(result.text)
finally:
    llm.close()
```

Strata receives `response_format.type="json_schema"` with nested
`json_schema.name`, `schema` and `strict`. The completed response is checked
locally with `jsonschema`; invalid JSON or mismatched schemas raise typed
backend errors before a successful terminal/result. JSON object mode also
checks that the completed value is an object. Schemas are application-owned
configuration; external reference retrieval is disabled and malformed or
unsupported dialects fail before HTTP.

Streamed text is provisional until completion. Tool responses, native length
caps, local visible-output caps, cancellation and abandoned partial streams
do not promise a complete schema-valid object. Local validation detects a
failure; it is not constrained decoding and does not silently repair or retry
model output. Native llama.cpp retains its existing schema-forwarding behavior.

Strata qualification is LLM-only. Embeddings continue using the existing
llama.cpp engine, replica identity checks, scheduling and 80%/90% calibration
margins. Ollama, OpenAI and LM Studio providers and a Rust port are outside this
release. A native Strata build, the loaded model/template, tool instruction
adherence and application acceptance are separate from client compatibility.

## Radiance request and observation contracts

`RadianceAdapter` shares the HTTP/SSE transport, stream parser, message
projection, tool assembly, usage, cancellation and guards with llama.cpp. Two
request shapes differ, because they are the only shapes the runtime was observed
to apply:

```python
from runtime_llama import build_adapter

llm = build_adapter({
    "model": "served-model",
    "base_url": "http://localhost:8000",
    "backend": "radiance",
    "reasoning": "high",
    "output_mode": "json",
    "json_schema": {
        "type": "object",
        "properties": {"ok": {"const": True}},
        "required": ["ok"],
        "additionalProperties": False,
    },
})
try:
    result = llm.generate_with_metadata('Return {"ok": true}.')
    print(result.text)
finally:
    llm.close()
```

Structured output is sent as `response_format.type="json_schema"` with
`json_schema.name` and `schema`. The `json_object` spelling was observed to
ignore a sibling schema, and `strict` is never read, so it is not sent and is not
claimed as a guarantee: the completed answer is still checked locally with
`jsonschema` before a successful terminal, using the same helper as Strata.
The reasoning effort is sent in the words the served model's chat template
accepts: this project's `high` becomes the runtime's highest accepted word and
`off` becomes `none`; a word the template refuses is never sent.

The runtime's own non-success terminals stay failures instead of becoming a
completed generation: `abort` raises the cancellation outcome, `error` raises a
backend error, and an empty terminal raises the missing-terminal error. An
unrecognised value is still `llama_unsupported_finish_reason`. Server refusals
(context overflow, an unsupported field, an unsupported value with the accepted
set, an absent model) propagate as the existing typed HTTP failures with no
second attempt.

The native timing extension is read through the shared timing model, which keeps
the fields llama.cpp and this runtime have in common. The additional Radiance
counters recorded in [the observed contracts](RADIANCE.md), such as
`ttft_ms`, `total_ms`, `preempted_ms` and `draft_n`, are not surfaced by
`LLMServerTimings` and are not exposed through another channel in this client.

Everything the runtime was observed to do, the exact fields each statement was
read from, and the explicit list of what remains unverified live in
[Radiance runtime contracts](RADIANCE.md). The fixtures in
`tests/test_radiance_adapter.py` are built from those recorded frames; they prove
client behavior only. Live qualification against the operator's endpoint, the
loaded model and template, tool instruction adherence and application acceptance
remain separate. This backend manages no process, model, port or server
configuration, and it does not use the operator-only routes that a non-local
client cannot reach.
