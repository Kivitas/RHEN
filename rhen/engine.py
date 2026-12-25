"""
RHEN Engine Facade.

Clean facade exporting core Rhen decision engines, gates, verdicts, and primitives.
"""

from .rhen import (
    ABSTAIN,
    # Abstention Constants & Verdict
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
    # Decision Primitives & Results
    Noul,
    NoulResult,
    Range,
    RangeResult,
    RhenAbstentionError,
    # Core Engines & Gates
    RhenEngine,
    # Schema & Latent structures
    SchemaMutation,
    Score,
    ScoreResult,
    # High-level ergonomic APIs
    decide,
    evaluate,
    get_default_engine,
    reset_default_engine,
)

__all__ = [
    "JointChoice", "JointChoiceResult",
    "RhenEngine",
    "AdvancedRhenEngine",
    "LatentSearchEngine",
    "GeometricAbstentionGate",
    "ANSWER",
    "ABSTAIN",
    "NEED_CLARIFICATION",
    "AbstentionVerdict",
    "RhenAbstentionError",
    "decide",
    "evaluate",
    "get_default_engine",
    "reset_default_engine",
    "Noul",
    "NoulResult",
    "Choice",
    "ChoiceResult",
    "Score",
    "ScoreResult",
    "MultiChoice",
    "MultiChoiceResult",
    "Range",
    "RangeResult",
    "Extract",
    "ExtractResult",
    "Cascade",
    "CascadeResult",
    "SchemaMutation",
    "SCHEMA_MUTATION_TYPES",
    "LatentSearchResult",
    "LatentRolloutResult",
]
