"""Functional contracts for externally managed inference runtimes.

Chat generations report a typed completion-integrity outcome in addition to
their text and usage: :class:`GenerationIntegrity` names the eleven observable
completion classes, :class:`GenerationAttemptObservation` carries the structural
evidence for one attempt, :func:`classify_generation_integrity` derives a
:class:`GenerationIntegrityJudgement` from it, and
:class:`LLMGenerationIntegrity` is the additive field carried by
:class:`LLMCallResult` and the terminal :class:`LLMStreamEvent`.
:class:`ObservationProvenance` records whether a native terminal or this
library's structural classification produced the class. The taxonomy covers chat
only; embedding paths keep their own recovery contract.

An anomalous class stays observed unless the caller asks for more. Passing
:class:`IntegrityRecoveryRequest` to a chat generation opts that one invocation
into a corrective re-issue of the identical request, governed by
:func:`evaluate_integrity_recovery` and spent from the one shared finite budget
:class:`IntegrityCorrectionBudget` counts for the invocation. A refusal or an
exhausted budget is the typed :class:`LLMIntegrityRecoveryError`, never a
simulated success.

A caller may also ask what it is about to send. Passing
:class:`HistoryNormalizationRequest` describes the outgoing history with
:class:`HistoryNormalizationReport`: counts, roles, per-turn channel shapes from
the same taxonomy, and the attributes the serialization will not send. The
history itself stays unchanged line by line, with or without the analysis, and
the policies that would exclude or compact turns are named and refused rather
than implemented, because the collected evidence does not separate an anomalous
assistant turn from a legitimate one.
"""

from runtime_llama.contracts import (
    BaseLLMAdapter,
    CancellationProbe,
    EmbeddingAdapter,
    LLMAdapter,
)
from runtime_llama.configuration import (
    AdapterProfile,
    LlamaServerConfig,
    LlamaGenerationConfig,
    LlamaRoleConfig,
    ModelRoleProfile,
    EmbeddingPrefixes,
    EmbeddingReplicaConfig,
)
from runtime_llama.embedding_preparation import (
    EmbeddingInputType,
    PreparedEmbeddingInput,
)
from runtime_llama.embedding_stream import EmbeddingWindowStream
from runtime_llama.automatic_embedding import (
    AutomaticEmbeddingConfig,
    AutomaticEmbeddingService,
    AutomaticEmbeddingStatus,
)
from runtime_llama.embedding_calibration import (
    CALIBRATION_CATEGORIES,
    CalibrationProfile,
    CalibrationStats,
)
from runtime_llama.embedding_recovery import (
    EmbeddingBudgetSnapshot,
    EmbeddingVerifiedSpan,
    EmbeddingOverflowInput,
    EmbeddingInputOverflowError,
)
from runtime_llama.embedding_halving import (
    EmbeddingSourceSpan,
    EmbeddingHalvingInput,
    EmbeddingCompletedInput,
    EmbeddingChunkSplitRequiredError,
)
from runtime_llama.diagnostics import ThinkingDiagnostic, ThinkingDiagnosticsConfig
from runtime_llama.errors import (
    LLMBackendError,
    LLMCancelledError,
    LLMIntegrityRecoveryError,
    LLMRunawayError,
    LLMTimeoutError,
    LLMToolRecoveryError,
)
from runtime_llama.integrity_recovery import (
    MAX_INTEGRITY_CORRECTIONS,
    IntegrityCorrectionBudget,
    IntegrityRecoveryDecision,
    IntegrityRecoveryRequest,
    evaluate_integrity_recovery,
)
from runtime_llama.history_analysis import (
    HISTORY_ANALYSIS_POLICY,
    WITHHELD_POLICIES,
    HistoryNormalizationError,
    HistoryNormalizationReport,
    HistoryNormalizationRequest,
    HistoryTurnFacts,
    analyze_chat_history,
)
from runtime_llama.usage import (
    LLMCallResult,
    LLMStreamEvent,
    LLMTransportAttempt,
    LLMUsageStats,
    LLMServerTimings,
    RuntimeSelection,
    LLMGenerationIntegrity,
    LLMToolRecoveryAttempt,
    LLMToolRecoveryReport,
    LLMToolRecoveryRejection,
)
from runtime_llama.generation_integrity import (
    GenerationAttemptObservation,
    GenerationIntegrity,
    GenerationIntegrityJudgement,
    ObservationProvenance,
    classify_generation_integrity,
)
from runtime_llama.mcp import (
    MCPCallResult,
    MCPEphemeralIntegration,
    MCPIntegration,
    MCPInvalidToolCall,
    MCPInvocationOptions,
    MCPPluginIntegration,
    MCPProviderInfo,
    MCPStreamEvent,
    MCPToolCall,
)
from runtime_llama.client import ClientHTTPError, LlamaCppClient
from runtime_llama.model_discovery import (
    ModelCapabilities,
    ModelCatalog,
    ModelIdentity,
    ModelObservation,
    ModelState,
    ObservationSource,
    ObservedInt,
    discover_models,
)
from runtime_llama.adapters.llama import LlamaCppAdapter
from runtime_llama.adapters.radiance import RadianceAdapter
from runtime_llama.adapters.strata import StrataAdapter
from runtime_llama.adapters.automatic import AutoRuntimeAdapter
from runtime_llama.runtime_discovery import (
    RuntimeBackend,
    RuntimeEndpoint,
    RuntimeObservation,
    RuntimeCatalog,
    RuntimeModelSelection,
    discover_runtimes,
)
from runtime_llama.adapters.embedding import LlamaCppEmbeddingAdapter
from runtime_llama.factory import build_adapter, build_embedding_adapter
from runtime_llama.tailnet import TailnetConfig, TailnetError, TailnetHelper

from runtime_llama.embedding_records import EmbeddingRecordResult, EmbeddingRecordStream

__version__ = "0.23.0"

__all__ = [
    "StrataAdapter",
    "AutoRuntimeAdapter",
    "RadianceAdapter",
    "RuntimeBackend",
    "RuntimeSelection",
    "RuntimeEndpoint",
    "RuntimeObservation",
    "RuntimeCatalog",
    "RuntimeModelSelection",
    "discover_runtimes",
    "EmbeddingRecordResult",
    "EmbeddingRecordStream",
    "EmbeddingSourceSpan",
    "EmbeddingHalvingInput",
    "EmbeddingCompletedInput",
    "EmbeddingChunkSplitRequiredError",
    "EmbeddingBudgetSnapshot",
    "EmbeddingVerifiedSpan",
    "EmbeddingOverflowInput",
    "EmbeddingInputOverflowError",
    "AutomaticEmbeddingConfig",
    "AutomaticEmbeddingService",
    "AutomaticEmbeddingStatus",
    "CALIBRATION_CATEGORIES",
    "CalibrationProfile",
    "CalibrationStats",
    "TailnetConfig",
    "TailnetError",
    "TailnetHelper",
    "BaseLLMAdapter",
    "CancellationProbe",
    "EmbeddingAdapter",
    "LLMAdapter",
    "AdapterProfile",
    "LlamaServerConfig",
    "LlamaGenerationConfig",
    "LlamaRoleConfig",
    "ModelRoleProfile",
    "EmbeddingPrefixes",
    "EmbeddingInputType",
    "PreparedEmbeddingInput",
    "EmbeddingWindowStream",
    "EmbeddingReplicaConfig",
    "ThinkingDiagnostic",
    "ThinkingDiagnosticsConfig",
    "LLMBackendError",
    "LLMCancelledError",
    "LLMRunawayError",
    "LLMTimeoutError",
    "LLMToolRecoveryError",
    "LLMIntegrityRecoveryError",
    "IntegrityRecoveryRequest",
    "IntegrityRecoveryDecision",
    "IntegrityCorrectionBudget",
    "evaluate_integrity_recovery",
    "HISTORY_ANALYSIS_POLICY",
    "WITHHELD_POLICIES",
    "HistoryNormalizationRequest",
    "HistoryNormalizationReport",
    "HistoryTurnFacts",
    "HistoryNormalizationError",
    "analyze_chat_history",
    "MAX_INTEGRITY_CORRECTIONS",
    "LLMToolRecoveryAttempt",
    "LLMToolRecoveryReport",
    "LLMToolRecoveryRejection",
    "LLMGenerationIntegrity",
    "GenerationIntegrity",
    "GenerationAttemptObservation",
    "GenerationIntegrityJudgement",
    "ObservationProvenance",
    "classify_generation_integrity",
    "LLMCallResult",
    "LLMStreamEvent",
    "LLMTransportAttempt",
    "LLMUsageStats",
    "LLMServerTimings",
    "MCPCallResult",
    "MCPEphemeralIntegration",
    "MCPIntegration",
    "MCPInvalidToolCall",
    "MCPInvocationOptions",
    "MCPPluginIntegration",
    "MCPProviderInfo",
    "MCPStreamEvent",
    "MCPToolCall",
    "ClientHTTPError",
    "LlamaCppClient",
    "ModelCapabilities",
    "ModelCatalog",
    "ModelIdentity",
    "ModelObservation",
    "ModelState",
    "ObservationSource",
    "ObservedInt",
    "discover_models",
    "LlamaCppAdapter",
    "LlamaCppEmbeddingAdapter",
    "build_adapter",
    "build_embedding_adapter",
]
