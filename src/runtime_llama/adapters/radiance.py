"""LLM requests to an externally managed Radiance HTTP server.

The transport, stream parser, tools, cancellation and drain ownership are shared
with the llama.cpp adapter. Radiance-specific request and observation contracts
live here, and they stay inside what the runtime was observed to do: no
inference process, model or server configuration is managed by this client, and
no capability is claimed from OpenAI-shape compatibility.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional

from runtime_llama.adapters.llama import LlamaCppAdapter
from runtime_llama.errors import LLMBackendError, LLMCancelledError, LLMTimeoutError
from runtime_llama.runtime_discovery import _normalize_radiance_entries, _runtime_marker
from runtime_llama.structured_output import (
    json_schema_response_format,
    structured_response_validator,
)

# The project's reasoning words mapped onto the words this runtime's chat
# template was observed to accept. The template refuses "high" and answers with
# the accepted set, whose highest word is used for the project's "high".
_RADIANCE_EFFORTS = {
    "off": "none",
    "low": "low",
    "medium": "medium",
    "high": "xhigh",
}

# The provider terminals beyond the shared set that this runtime can report.
# None of them describes a completed generation.
_RADIANCE_FAILURE_TERMINALS = frozenset({"abort", "error", ""})


class RadianceAdapter(LlamaCppAdapter):
    """The common LLM adapter API specialized for the Radiance chat endpoint.

    Constructor and public generation signatures are inherited unchanged.
    Structured output is sent in the ``json_schema`` spelling, because the
    runtime was observed to ignore a schema attached to ``json_object``, and the
    completed answer is still checked locally before the success terminal. A
    provider terminal that is not a success stays a typed failure.
    """

    def _json_response_format(self, schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        return json_schema_response_format(schema, include_strict=False)

    def _response_validator(
        self, body: Mapping[str, Any]
    ) -> Optional[Callable[[str], None]]:
        return structured_response_validator(body)

    def _reasoning_effort_word(self, reasoning: str) -> Optional[str]:
        return _RADIANCE_EFFORTS.get(reasoning)

    def _accepts_finish_reason(self, value: str) -> bool:
        return value in _RADIANCE_FAILURE_TERMINALS or super()._accepts_finish_reason(
            value
        )

    def _terminal_reason(self, finish_reason: str) -> str:
        if finish_reason == "abort":
            # The runtime's own cancellation spelling: the generation stopped
            # without a completed answer and without a local cancellation.
            raise LLMCancelledError("radiance_generation_aborted")
        if finish_reason == "error":
            raise LLMBackendError("llama_server_error")
        if finish_reason == "":
            raise LLMBackendError("llama_stream_ended_before_finish_reason")
        return super()._terminal_reason(finish_reason)

    def health_status(self) -> Dict[str, Any]:
        """Observe Radiance using root GETs only, without loading a model.

        Identity comes from ``/props`` build info, the model and its state from
        the catalog row, and the loaded context from the value the server reports
        for the resident model. A disagreement between the two context fields
        leaves the context unobserved instead of choosing one.
        """
        self._observed_context_length = None
        healthy = False
        ready = False
        available = False
        model_state = None
        slots = None
        reason = "unreachable"
        try:
            health = self._client.health()
            healthy = (
                isinstance(health, Mapping)
                and health.get("status") == "ok"
                and isinstance(health.get("models"), Mapping)
            )
            if not healthy:
                reason = "runtime_identity_unverified"
            else:
                props = self._client.props()
                identity = (
                    _runtime_marker(props.get("build_info"))
                    if isinstance(props, Mapping)
                    else None
                )
                if identity != "radiance" or props.get("role") != "model":
                    healthy = False
                    reason = "runtime_identity_unverified"
                else:
                    reason = "model_readiness_unverified"
                    catalog = self._client.models()
                    entries = (
                        catalog.get("data") if isinstance(catalog, Mapping) else None
                    )
                    if not isinstance(entries, list):
                        reason = "catalog_unavailable"
                    else:
                        rows = _normalize_radiance_entries(entries)
                        matches = [
                            row
                            for row in rows
                            if isinstance(row, Mapping)
                            and row.get("id") == self.model_name
                        ]
                        selected = matches[0] if len(matches) == 1 else None
                        available = selected is not None
                        if len(matches) > 1:
                            reason = "model_id_ambiguous"
                        elif not available:
                            reason = "model_not_found"
                        else:
                            state = selected.get("status")
                            model_state = state if isinstance(state, str) else "unknown"
                            ready = state == "loaded"
                            reason = "ready" if ready else "model_not_loaded"
                            if ready:
                                settings = props.get("default_generation_settings")
                                context = (
                                    settings.get("n_ctx")
                                    if isinstance(settings, Mapping)
                                    else None
                                )
                                declared = selected.get("max_model_len")
                                if (
                                    type(context) is int
                                    and context > 0
                                    and (declared is None or declared == context)
                                ):
                                    self._observed_context_length = context
                                observed = props.get("total_slots")
                                if type(observed) is int and observed > 0:
                                    slots = observed
        except (LLMBackendError, LLMTimeoutError):
            ready = False
            reason = "metadata_unavailable" if healthy else "unreachable"
        return {
            "backend": "radiance",
            "role_id": self.role_id,
            "model": self.model_name,
            "healthy": healthy,
            "server_healthy": healthy,
            "backend_ready": ready,
            "model_available": available,
            "model_ready": ready,
            "model_state": model_state,
            "reason": reason,
            "loaded_context_length": self._observed_context_length,
            "configured_context_length": self._model_config.context_length,
            "observed_slots": slots,
            "requested_context_ceiling": self._requested_context_ceiling
            or self._num_ctx,
            "num_predict": self._num_predict,
            "reasoning_requested": self._role_config.reasoning,
            "reasoning_capability_verified": False,
            "runtime_identity": self._model_config.runtime_identity,
            "process_lifecycle": "external",
            "model_loading": "server_owned",
        }
