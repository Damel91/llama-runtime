# History normalization is opt-in, and observation is all it does

A chat request sends the conversation the caller already owns. This library does
not rewrite that history. It can describe it, on request, and it refuses the
policies that would remove turns from it. The canonical engineering authority is
the `llama-runtime` architecture revision 22 (`chat-history-normalization`,
`history-normalization-request`, `history-normalization-report`,
`integrity-history-analysis-without-transform`); this document explains it.

## Default: the history is unchanged, line by line

Without an explicit request, `messages` is serialized exactly as before: the
outgoing body is byte-identical, one native request per invocation, and no field
appears anywhere. `tests/test_history_serialization.py` pins that serialization
so a future change has to be a decision rather than a side effect:

- In `LlamaCppAdapter`, a mapping message keeps every key it carries; `role` is
  lower-cased with the `human` and `ai` aliases mapped to `user` and
  `assistant`; a missing `content` becomes `""`; a role outside `system`,
  `developer`, `user`, `assistant`, `tool` raises
  `llama_unsupported_message_role`; an empty history raises
  `llama_messages_required`; a plain string becomes one `user` message.
- In the same adapter, an **object** message keeps only `role`, `content` and the
  published allow-list `name`, `tool_calls`, `tool_call_id`, `function_call`,
  `reasoning_content` (read from attributes or from `additional_kwargs`).
  Anything else the object carries never reaches the runtime.
- Both paths deep-copy, so mutating the caller's objects afterwards cannot change
  a request that is already prepared.
- `BaseLLMAdapter`, which third-party adapters inherit when they do not override
  it, projects **only** `role` and `content`, shares the caller's content object
  instead of copying it, and folds every unrecognized role into `user` without an
  error. A tool proposal or a reasoning channel therefore does not survive that
  path. That difference is documented behavior, not a defect to discover late.

## Asking what you are about to send

```python
from runtime_llama import HistoryNormalizationRequest

result = adapter.generate_with_metadata(
    messages,
    history_normalization=HistoryNormalizationRequest(),  # or the mapping form
)
report = result.history_normalization
```

The option is accepted on `BaseLLMAdapter.invoke_with_ctx`,
`BaseLLMAdapter.stream_with_ctx` and `LlamaCppAdapter.stream_with_metadata`, and
reaches them through `generate_with_metadata` and `generate` as a keyword.
`{"policy": "structural_report", "detail_limit": 20}` is accepted; a bare `True`
is refused, because it declares neither a policy nor a scope.

The report is observable in three places: `LLMCallResult.history_normalization`,
`history_normalization` on the terminal `LLMStreamEvent` of
`stream_with_metadata`, and `adapter.get_last_history_normalization()`. The
option is refused before the request is built, so a refusal spends nothing:
`0` native requests.

## What the report contains, and what it cannot contain

Every field is a number, an index, a role name, a class name or a field name.
There is no field that can hold model output or caller text, and the analysis
never reads a stored `additional_kwargs` value for anything but presence and
size. `tests/test_history_analysis.py` proves this with a unique marker string in
the fixture history and asserts that the marker never appears in the serialized
report.

| Field | Meaning |
| --- | --- |
| `policy`, `outcome`, `reason` | `structural_report`; `observed`, or `unknown` with a closed reason when the history could not be read. |
| `message_count`, `role_counts` | Size of the outgoing history and how many messages carry each role. |
| `assistant_turn_count`, `shape_counts` | Assistant turns, counted by channel shape. |
| `anomalous_candidate_count`, `anomalous_candidate_indices` | Assistant turns whose stored channels carry no usable content and that no provider terminal explains. |
| `turns` | Per-turn structural facts, up to `detail_limit`; `details_truncated` says whether the list is complete. |
| `dropped_fields` | Attributes the serialization will not send, so a caller learns what the runtime never sees. |

Each described turn carries `shape` and `classification`, and they are not the
same claim:

- `classification` uses the completion taxonomy in
  [Completion integrity](#completion-integrity-and-authorized-correction) and is
  reported only when the stored turn actually carries the provider terminal. A
  client that stored `role` and `content` only has no terminal, so the class is
  `unknown`, never a guess.
- `shape` is the channel shape the same taxonomy uses once a normal terminal is
  known: `valid_tool_call`, `invalid_tool_proposal`, `final_content`,
  `reasoning_only` or `empty_completion`. It says what the turn's channels
  contain, which is what a caller needs to decide anything about history.

A turn is an anomalous candidate only when the class is `unknown` **and** the
shape is `reasoning_only` or `empty_completion`. A turn the provider reported as
`length` or `content_filter` already explains itself and is not a candidate.
`unknown` means missing evidence; it is never success and never an anomaly by
itself.

## Policies that would remove turns are refused

`exclude_reasoning_only` and `compact_older_turns` are named so that a caller can
ask, and are refused with `HistoryNormalizationError` carrying
`history_policy_not_admitted` and the reason
`evidence_does_not_separate_anomalous_turns`. No code path in this package
returns a modified history; the analysis module exposes no function that could
produce one.

The refusal is an engineering conclusion about current evidence, not a permanent
rule. On the local evidence collected 2026-12-14 (`FIND-000014`): roughly 17,900
assistant messages contained four reasoning-only terminations, and in three of
those four cases the preceding forty turns contained no reasoning-only turn at
all, so the assumed predictor does not hold and a destructive exclusion would
have deleted legitimate turns with no measurable effect.

What would reopen the question is not another reading of a random sample. It is
population evidence from a caller's own traffic with the analysis enabled:
`assistant_turn_count` against `anomalous_candidate_count` over many real
invocations, whether a candidate turn actually changes the next answer, and
whether the provider terminal is retained well enough to separate an anomalous
turn from a legitimate short answer. Until that evidence exists, the admitted
normalization is description.

## Scope

Chat only. Embedding requests keep their own preparation and their own recovery
contract and never learn about this option.

The relay now offers the same opt-in as its own `chat_history` configuration
section, globally and per model route, off by default, so an operator can observe
real conversations without every application passing the option itself. That
activation adds no destructive policy and no audit column: the report is projected
as telemetry counts only, and the archive keeps its existing schema and retention.
See [the relay guide](RELAY.md).

Nothing here removes a turn: this section removes no turns. The policies that
would are not admissible and are refused until the population evidence exists to
separate an anomalous reasoning-only turn from a deliberate one, and the relay
section is precisely how that evidence would be gathered: it reports how often the
anomalous shape appears in real histories without changing any of them.
