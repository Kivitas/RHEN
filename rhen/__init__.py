"""
RHEN: Non-Autoregressive JEV-Type Decision Engine for Agentic AI.

RHEN replaces brittle, slow autoregressive text generation and error-prone JSON
parsing with a single forward-pass probabilistic decision evaluation over
structured state.

Core Primitives:
- Noul: Binary semantic truth / proposition evaluation
- Choice: Categorical 1-of-K selection with type-safe confidence
- Score: Ordered continuous spectrum (ordinal levels)
- MultiChoice: Independent subset selection
- Range: Bounded continuous interval regression (fitted Beta)
- Extract: Non-autoregressive span pointer extraction
- Cascade: Staged & conditional decision sequences
"""

__version__ = "1.0.0"

# 1. Primitives & Results & High-Level APIs
from .rhen import (
    ABSTAIN,
    ANSWER,
    NEED_CLARIFICATION,
    SCHEMA_MUTATION_TYPES,
    AbstentionVerdict,
    AdvancedRhenEngine,
    Cascade,
    CascadeResult,
    Choice,
    ChoiceResult,
    Extract,
    ExtractResult,
    GeometricAbstentionGate,
    JointChoice,
    JointChoiceResult,
    LatentRolloutResult,
    LatentSearchEngine,
    LatentSearchResult,
    MultiChoice,
    MultiChoiceResult,
    Noul,
    NoulResult,
    Range,
    RangeResult,
    RhenAbstentionError,
    RhenEngine,
    SchemaMutation,
    Score,
    ScoreResult,
    decide,
    evaluate,
    get_default_engine,
    reset_default_engine,
)

# 2. Sequence Packing & Masks
from .rhen_packer import (
    PackedRhenSequence,
    RhenPacker,
    compute_structural_depth_ids,
    get_rhen_packer,
    sanitize_delimiter_text,
)

RhenSequencePacker = RhenPacker

# 3. Model & Architecture
from .adapter import HuggingFaceEncoderAdapter, MockEncoder, RhenEncoderAdapter

# 5. Agent Tools & Cryptographic Action Cards
from .agent_tools import (
    ActionCard,
    ActionStagingEngine,
    BFTConsensusEngine,
    ExecutedIdStore,
    InMemoryExecutedIdStore,
    MerkleActionLedger,
    build_decision_certificate,
    canonical_payload_json,
)
from .config import EOSConfig, RhenConfig, RhenEngineConfig

# 4. Context Building
from .context_builder import ContextBuilder
from .decision_pipeline import (
    DecisionPolicy,
    FeedbackLedger,
    ForecastAwareDecider,
)

# 13. Predictive Layer & Forecast-Aware Decisions
from .forecasting import (
    Forecast,
    NaiveQuantileForecaster,
    TimesFMForecaster,
)

# 6. Conformal Calibration & Meta-Cognition
from .meta_cognitive_monitor import (
    AdaptiveConformalEngine,
    ConformalPredictionEngine,
    EnergyOODDetector,
    MetaCognitiveMonitor,
    RhenCalibrator,
)
from .model import (
    ContinuousLatentAdapter,
    EOSLoopedLLM,
    EOSModel,
    LatentTransitionOperator,
    ModernHopfieldEpisodicBank,
    MultiHeadRhenPointerHead,
    ProspectiveValueHead,
    RhenLatentDecisionEngine,
    RhenModel,
    SchemaMutationHead,
)

# 10. Chunking & Long Context
from .rhen_chunker import (
    ChunkedRhenState,
    ChunkedSpanPointer,
    SalienceGatedChunkRouter,
    SemanticBoundaryChunker,
    evidential_logsumexp_fuse,
)

# 9. Cognition Extensions
from .rhen_cognition import (
    DurationThresholdingHead,
    EvidenceVerificationLattice,
    HierarchicalChoiceRouter,
    MultilingualDecisionRouter,
    OODRegressionGuard,
    RLCDOptimizer,
)

# 11. Credit Assignment
from .rhen_credit import (
    CascadeSearch,
    SchemaContrastiveAdvantage,
    SegmentAdvantage,
    TrajectoryGraph,
    search_vs_rl,
)

# 8. Pillars & Orchestration
from .rhen_pillars import PillarStack, RhenPillarConfig

# 7. Verification & Out-of-Band Audit
from .rhen_verify import (
    CheapVerifier,
    GeometrySelectiveClassifier,
    OutOfBandAuditLedger,
    SocketAuditSink,
    serve_audit_socket,
    verify_sealed_records,
)

# 12. Tokenizer
from .tokenizer import (
    RHEN_SPECIAL_TOKENS,
    EOSTokenizer,
    RhenTokenizer,
    get_rhen_tokenizer,
    get_tokenizer,
)
from .unified_orchestrator import RhenOrchestrator, UnifiedAIOrchestrator

__all__ = [
    "JointChoice", "JointChoiceResult",
    "Noul", "NoulResult",
    "Choice", "ChoiceResult",
    "Score", "ScoreResult",
    "MultiChoice", "MultiChoiceResult",
    "Range", "RangeResult",
    "Extract", "ExtractResult",
    "Cascade", "CascadeResult",
    "AbstentionVerdict",
    "LatentSearchResult",
    "LatentRolloutResult",
    "SchemaMutation",
    "SCHEMA_MUTATION_TYPES",
    "RhenEngine",
    "AdvancedRhenEngine",
    "LatentSearchEngine",
    "GeometricAbstentionGate",
    "ANSWER", "ABSTAIN", "NEED_CLARIFICATION",
    "RhenAbstentionError",
    "decide", "evaluate", "get_default_engine", "reset_default_engine",
    "PackedRhenSequence",
    "RhenPacker",
    "RhenSequencePacker",
    "get_rhen_packer",
    "sanitize_delimiter_text",
    "compute_structural_depth_ids",
    "RhenConfig", "EOSConfig", "RhenEngineConfig",
    "RhenModel", "EOSModel", "EOSLoopedLLM",
    "MultiHeadRhenPointerHead",
    "RhenLatentDecisionEngine",
    "ContinuousLatentAdapter",
    "LatentTransitionOperator",
    "ProspectiveValueHead",
    "ModernHopfieldEpisodicBank",
    "SchemaMutationHead",
    "HuggingFaceEncoderAdapter",
    "RhenEncoderAdapter",
    "MockEncoder",
    "ContextBuilder",
    "ActionCard",
    "ActionStagingEngine",
    "MerkleActionLedger",
    "BFTConsensusEngine",
    "canonical_payload_json",
    "ExecutedIdStore",
    "InMemoryExecutedIdStore",
    "build_decision_certificate",
    "ConformalPredictionEngine",
    "AdaptiveConformalEngine",
    "EnergyOODDetector",
    "MetaCognitiveMonitor",
    "RhenCalibrator",
    "OutOfBandAuditLedger",
    "SocketAuditSink",
    "serve_audit_socket",
    "verify_sealed_records",
    "GeometrySelectiveClassifier",
    "CheapVerifier",
    "RhenPillarConfig",
    "PillarStack",
    "UnifiedAIOrchestrator",
    "RhenOrchestrator",
    "RLCDOptimizer",
    "DurationThresholdingHead",
    "HierarchicalChoiceRouter",
    "OODRegressionGuard",
    "EvidenceVerificationLattice",
    "MultilingualDecisionRouter",
    "SemanticBoundaryChunker",
    "SalienceGatedChunkRouter",
    "ChunkedSpanPointer",
    "ChunkedRhenState",
    "evidential_logsumexp_fuse",
    "TrajectoryGraph",
    "SegmentAdvantage",
    "SchemaContrastiveAdvantage",
    "CascadeSearch",
    "search_vs_rl",
    "EOSTokenizer",
    "RhenTokenizer",
    "get_tokenizer",
    "get_rhen_tokenizer",
    "RHEN_SPECIAL_TOKENS",
    "Forecast",
    "NaiveQuantileForecaster",
    "TimesFMForecaster",
    "ForecastAwareDecider",
    "DecisionPolicy",
    "FeedbackLedger",
]
