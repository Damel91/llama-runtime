# Radiance runtime contracts

Radiance is an external inference runtime. This document records only what was
observed on the operator's own Radiance endpoint on 2026-12-12: **Radiance
2.9.0** (`abi_version` 50) serving one resident model, `flashnext`. It is the
boundary for what this project may claim about that runtime. The canonical
qualification record lives in the project's lifecycle ledger as live
verification evidence (`probe:radiance-20261212:*`); this document is the
repository view of the same observations.

Nothing here is inferred from the fact that Radiance speaks an
OpenAI-compatible shape. A capability is listed only with the field or request
that showed it, and everything not observed is listed under
[not verified](#what-was-not-verified).

## Identity

| Field | Observed value |
| --- | --- |
| `GET /version` | `{"version":"2.9.0","engine":"radiance","abi_version":50}` |
| `GET /props` → `build_info` | `"radiance 2.9.0"` |
| `GET /props` → `role` | `"model"` |
| `GET /props` → `model_alias` | served model identifier |
| `GET /props` → `total_slots`, `is_sleeping` | `4`, `false` |
| `GET /props` → `default_generation_settings.n_ctx` | `262144` |
| Buffered and streamed `system_fingerprint` | `"radiance-2.9.0"` |
| `GET /v1/models` → `data[].owned_by` | `"radiance"` |

`build_info` starting with `radiance` is the marker that distinguishes this
runtime from a llama.cpp server. Two other llama.cpp shapes are deliberately
absent and answer `404` with `not_found_error`: `GET /slots` and
`GET /lora-adapters`.

## Model catalog, state and context

`GET /v1/models` and `GET /v1/models/{id}` return, per model: `id`,
`object: "model"`, `created`, `owned_by`, `max_model_len` and a `capabilities`
object, plus deployment fields (`state`, `priority`, `pinned`, `tp`, `cards`,
`vram_bytes_per_card`, `parks`, `restores`, `loads`, `unloads`,
`load_seconds`).

The load state is the field `state`, not llama.cpp's `status`: the observed
value for a loaded model was `"resident"`. Context was confirmed by four
independent fields, all `262144`:

- `GET /v1/models` → `data[].max_model_len`
- `GET /props` → `default_generation_settings.n_ctx`
- `GET /server_info` → `server.max_model_len`
- `GET /get_tokenizer_info` → `model_max_length`

Availability and capacity: `GET /health` without a model answers the aggregate
`{"status":"ok","models":{"<id>":"resident"}}`; `GET /health?model=<id>` answers
`{"status":"ok","model":"<id>","in_flight":0,"queue_cap":32}`; `GET /load`
answers `{"server_load":0,"queue_cap":32,"running":0,"waiting":0}`.
`GET /stats` reports scheduler and KV-cache counters (`max_num_seqs`, `running`,
`waiting`, `kv_util`, `kv_tokens_used`, `kv_tokens_total`, `prefix_hit_rate`,
`preemptions`, `total_requests`) and a live per-request table.

## Declared capabilities

Read from `GET /v1/models` → `data[].capabilities` (identical in
`GET /server_info` → `capabilities`):

| True | False |
| --- | --- |
| `chat`, `tools`, `reasoning`, `grammar`, `logprobs`, `image` | `embedding`, `audio`, `loras`, `image_generation`, `image_edit`, `image_edit_mask`, `audio_generation`, `video_generation`, `shape_generation`, `image_upscale` |

`reasoning_efforts` was `["none", "minimal", "low", "medium", "xhigh"]`; the
accepted set comes from the model's chat template, so it is per-model, not a
runtime constant. `video` was `true` while `video_generation` was `false`.

`GET /get_tokenizer_info` also reports `supports_tools: true` and
`supports_reasoning: true`.

## Buffered chat response

`POST /v1/chat/completions` returned the envelope `id`,
`object: "chat.completion"`, `created`, `model`, `system_fingerprint`,
`choices[]` (`index`, `message`, `logprobs`, `finish_reason`), `usage` and
`timings`.

- With thinking disabled (`chat_template_kwargs.enable_thinking: false`) the
  message carried `role` and `content` only: **no `reasoning_content` key at
  all**.
- With reasoning enabled the message carried `content`, `reasoning_content`
  **and** `reasoning`, where `reasoning` is the same text as
  `reasoning_content` (one text, two spellings).
- With tools the terminal message had `content: null` (not `""`) and
  `tool_calls[]` with a server-minted `id` (`call_…`), `type: "function"`,
  `function.name` and `function.arguments` as a JSON string.
- `usage` includes `prompt_tokens`, `completion_tokens`, `total_tokens`,
  `prompt_tokens_details.cached_tokens` and
  `completion_tokens_details.reasoning_tokens`.
- `timings` is a native extension on the response and on chunks: `cache_n`,
  `prompt_n`, `prompt_ms`, `prompt_per_token_ms`, `prompt_per_second`,
  `predicted_n`, `predicted_ms`, `preempted_ms`, `predicted_per_token_ms`,
  `predicted_per_second`, `ttft_ms`, `total_ms`, and `draft_n` /
  `draft_n_accepted` when speculative decoding is active.

Structured output depends on the spelling. With
`response_format: {"type":"json_schema","json_schema":{"name":…,"schema":…}}`
the schema was applied: an intentionally unsatisfiable schema (requiring a
property `zqx` with `const: "yes"`) still produced exactly `{"zqx": "yes"}` with
`finish_reason: "stop"`, so the constraint is enforced by grammar. With
`response_format: {"type":"json_object", "schema": …}` — the shape a llama.cpp
server accepts — **the schema was silently ignored**: the same impossible schema
produced `{"Hello": "Hello"}` with `finish_reason: "stop"`. A `strict` field is
not read at all, so it cannot be claimed as a guarantee. `json_object` without a
schema produces valid JSON that is otherwise unconstrained.
`tool_choice: "required"` without `tools` is refused before inference.

Unknown top-level request keys are ignored with a `200`, so llama.cpp-specific
fields are not refused. Fields that would change the answer are refused by name
with `unsupported_parameter` rather than silently ignored.

## Reasoning effort

The accepted effort words come from the model's chat template, and this template
does not take OpenAI's `high`:

| Request | Result |
| --- | --- |
| `reasoning_effort: "none"` with `chat_template_kwargs.enable_thinking: false` | `200`, message keys `role` and `content` only, no `reasoning_content`, `finish_reason: "stop"` |
| `reasoning_effort: "low"` | `reasoning_content` plus `content`, `finish_reason: "stop"` |
| `reasoning_effort: "xhigh"` with `max_tokens: 20` | reasoning deltas only, empty `content`, `finish_reason: "length"`, `completion_tokens_details.reasoning_tokens` equal to the whole budget |
| `reasoning_effort: "high"` | `400` `unsupported_value`, `supported: ["none","minimal","low","medium","xhigh"]`, message names `low`, `medium` and `xhigh` |

The effort-word list of this project (`off`, `low`, `medium`, `high`) therefore
has no direct match for `high` on this runtime: `high` is mapped to the
runtime's highest accepted word, `xhigh`, and `off` to `none`, which was observed
to suppress reasoning entirely.

## Streaming

`content-type: text/event-stream; charset=utf-8`. Every observed stream ended
with the terminator `data: [DONE]`. No `event:` names are used, and the model
server emits no SSE comment frames.

Observed frame sequence:

1. Opening chunk with `choices[0].delta = {"role":"assistant","content":""}`
   and `finish_reason: null`.
2. Content deltas as `{"content": …}`.
3. Reasoning deltas that carry **both** `reasoning_content` and `reasoning` in
   the same delta, each holding the same incremental text. A reader must take
   one of the two, never both.
4. Tool calls announced with
   `{"tool_calls":[{"index":0,"id":"call_…","type":"function","function":{"name":…,"arguments":""}}]}`
   before the arguments flow, then per-index argument deltas
   `{"tool_calls":[{"index":0,"function":{"arguments": …}}]}`.
5. A terminal chunk with an empty `delta`, the `finish_reason`, and `timings`
   attached at **chunk** level (not inside `choices[]`).
6. When, and only when, the request sent `stream_options.include_usage`, one
   usage chunk with `choices: []` carrying `usage` and `timings`, positioned
   after the terminal chunk and before `data: [DONE]`.

## Termination vocabulary

Observed live: `"stop"`, `"length"`, `"tool_calls"`.

The runtime can additionally produce `"abort"` (its cancellation spelling),
`"error"`, and an empty string; `"function_call"` appears only for the legacy
`functions` request form. None of those three non-OpenAI values were produced
during this qualification. They are recorded because the terminal mapping must
not turn an unknown value into a completed generation.

When the reasoning budget consumes the allowance, the observed result was
`content: ""` with a non-empty `reasoning_content` and
`finish_reason: "length"` — both buffered and streamed. `stop` was **not**
observed with an empty answer.

## Errors observed

| HTTP | `error.type` | `error.code` | Additional fields | Trigger |
| --- | --- | --- | --- | --- |
| 404 | `not_found_error` | – | – | model not served here |
| 400 | `invalid_request_error` | `unsupported_parameter` | `param` | a guarded field at a non-neutral value (`mirostat: 2`) |
| 400 | `invalid_request_error` | `unsupported_value` | `param`, `supported[]` | `reasoning_effort: "high"`, which the template does not take |
| 400 | `invalid_request_error` | `context_length_exceeded` | `param`, `n_prompt_tokens`, `n_ctx` | prompt larger than the context |
| 400 | `invalid_request_error` | – | `param` | `tool_choice: "required"` with no `tools` |
| 403 | `permission_error` | – | – | `/diagnostics` and `/history` from a non-local client |

`429` answers carry `Retry-After` (documented behavior, not observed). Error
responses never arrive as a `200` with an empty answer.

## Client disconnect

After the client stopped reading a stream after three frames, `GET /load`
reported `server_load: 0`, `running: 0` and `waiting: 0` at the next poll and
remained there. The runtime releases the work when the peer goes away; this
project starts no replacement request.

## What was not verified

- **Embeddings.** The served model declares `capabilities.embedding: false`.
  This project keeps embeddings restricted to runtimes with observed embedding
  evidence, so no Radiance embedding capability is claimed.
- `"abort"`, `"error"` and the empty `finish_reason` were not produced during
  these probes; they are runtime vocabulary, not observed behavior here.
- `429` with `Retry-After` and any overload response were not observed.
- `/diagnostics` and `/history` answer `403` for a non-local client, so nothing
  in this project may depend on them.
- The `minimal` effort was not exercised, and `medium` was not exercised in a
  generation of its own: both appear in `capabilities.reasoning_efforts`, and the
  server's own refusal names `low`, `medium` and `xhigh` as what the template
  takes. `none`, `low`, `xhigh` and the refusal of `high` were exercised.
- Whether a grammar-constrained `json_schema` answer that is cut by an output cap
  can leave partial text behind was not measured.

- Rerank, classify, audio, video and image routes are outside this project's
  scope and were not exercised.
- **No evidence connects this runtime to an anomalous termination that reports
  only reasoning with `finish_reason: "stop"`.** The reproduction attempt
  produced `finish_reason: "length"` with empty content. Whether Radiance can
  produce the `stop` variant is unmeasured, not excluded.
