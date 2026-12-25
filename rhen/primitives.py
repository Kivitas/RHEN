"""Decision primitives (Noul, Choice, ...), their typed results and schema mutations.

Split out of :mod:`rhen.rhen`, which still re-exports every name defined here.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .abstention import (
    AbstentionVerdict,
    GeometricAbstentionGate,
    _restore_nonfinite_fields,
    _strict_json_dumps,
)


def _robust_serialize_value(val: Any) -> Any:
    """Robust serializer handling torch.Tensor, numpy types, sets, dataclasses, dicts, lists."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, torch.Tensor):
        if val.numel() == 1:
            return val.item()
        return val.detach().cpu().tolist()
    try:
        import numpy as np
        if isinstance(val, np.floating):
            return float(val)
        if isinstance(val, np.integer):
            return int(val)
        if isinstance(val, np.ndarray):
            return val.tolist()
    except ImportError:
        pass
    if isinstance(val, (set, frozenset)):
        try:
            return sorted(list(val))
        except TypeError:
            return list(val)
    if hasattr(val, "to_dict") and callable(val.to_dict):
        return val.to_dict()
    if isinstance(val, dict):
        return {str(k): _robust_serialize_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_robust_serialize_value(v) for v in val]
    return str(val)


class ResultBase:
    """Base class providing serialization, deserialization, and abstention helpers for Rhen results."""

    @property
    def should_abstain(self) -> bool:
        """Whether the engine abstained or requested clarification on this result."""
        verdict = getattr(self, "abstention_verdict", None)
        if verdict is not None:
            return verdict.should_abstain
        probs = (
            getattr(self, "probabilities", None)
            or getattr(self, "raw_probabilities", None)
            or getattr(self, "level_probabilities", None)
        )
        gate = GeometricAbstentionGate()
        v = gate.evaluate(
            probabilities=probs,
            free_energy=getattr(self, "free_energy", None),
            conformal_set=getattr(self, "conformal_set", None),
        )
        return v.should_abstain

    @property
    def should_answer(self) -> bool:
        """Whether a decision may be returned to the caller."""
        return not self.should_abstain

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to serializable dictionary."""
        d = {}
        for f in fields(self):
            val = getattr(self, f.name)
            d[f.name] = _robust_serialize_value(val)
        return d

    def to_json(self, indent: Optional[int] = None) -> str:
        """Serialize result to strict JSON (non-finite floats become ``"Infinity"``/``"NaN"`` strings)."""
        return _strict_json_dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Any:
        """Reconstruct result from dictionary."""
        kwargs = _restore_nonfinite_fields(cls, data)
        if "schema_mutation" in kwargs and isinstance(kwargs["schema_mutation"], dict):
            kwargs["schema_mutation"] = SchemaMutation.from_dict(kwargs["schema_mutation"])
        if "abstention_verdict" in kwargs and isinstance(kwargs["abstention_verdict"], dict):
            kwargs["abstention_verdict"] = AbstentionVerdict.from_dict(kwargs["abstention_verdict"])
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in kwargs.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_json(cls, data_str: str) -> Any:
        """Reconstruct result from JSON string."""
        return cls.from_dict(json.loads(data_str))

#: Schema mutation types, in the order of the schema head's logits.
SCHEMA_MUTATION_TYPES = (
    "spawn_child",
    "switch_primitive",
    "terminate",
    "route_tool",
    "refine",
    "verify",
    "escalate",
    "noop",
)


def _stable_seed(*parts: Any) -> int:
    """Process-independent 31-bit seed.

    ``hash()`` is salted per process (PYTHONHASHSEED), so seeding latents with it
    makes the same state produce different vectors in different runs.
    """
    payload = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31 - 1)


@dataclass
class SchemaMutation:
    parent_question: str
    mutation_type: str  # one of SCHEMA_MUTATION_TYPES
    mutation_logits: List[float]
    confidence: float
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "parent_question": self.parent_question,
            "mutation_type": self.mutation_type,
            "mutation_logits": _robust_serialize_value(self.mutation_logits),
            "confidence": float(self.confidence),
            "metadata": _robust_serialize_value(self.metadata) if self.metadata else None,
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        return _strict_json_dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SchemaMutation":
        data = _restore_nonfinite_fields(cls, data)
        return cls(
            parent_question=data["parent_question"],
            mutation_type=data["mutation_type"],
            mutation_logits=list(data.get("mutation_logits", [])),
            confidence=float(data.get("confidence", 0.0)),
            metadata=data.get("metadata"),
        )

    @classmethod
    def from_json(cls, data_str: str) -> "SchemaMutation":
        return cls.from_dict(json.loads(data_str))


@dataclass
class LatentRolloutResult:
    state_summary: str
    candidate_options: List[str]
    horizon: int
    prospective_values: Dict[str, float]
    best_option: str
    best_value: float
    anticipated_trajectories: Optional[Dict[str, Any]] = None
    # How the values were produced. Only the calibrated-choice projection exists today.
    source: str = "calibrated_choice_projection"


@dataclass
class LatentSearchResult:
    """Result of a multi-step System Two latent beam search.

    ``fallbacks`` counts user-callback failures that were replaced by the explicit
    heuristic (each one is also logged). ``source`` is ``"heuristic"`` when no
    user callable produced a value, ``"callable"`` when every user-callable call
    succeeded, and ``"mixed"`` when some calls fell back and some succeeded.

    ``conformal_bound`` is a one-sided Gaussian lower bound on the prospective
    value, ``V - z_{1-alpha} * sqrt(Var)`` with ``z`` the standard normal
    quantile. Despite the name it is not a conformal (distribution-free) bound.
    """
    best_trajectory: List[Any]
    best_action_sequence: List[Union[str, int]]
    prospective_value: float
    step_rewards: List[float]
    search_tree: Dict[str, Any]
    conformal_bound: Optional[float] = None
    epistemic_variance: Optional[float] = None
    fallbacks: int = 0
    source: str = "heuristic"


def _require_unique_options(kind: str, options: Sequence[Any]) -> None:
    """Duplicate labels would collapse in the label -> probability dict, so reject them."""
    seen = set()
    dupes = []
    for opt in options:
        key = str(opt)
        if key in seen and key not in dupes:
            dupes.append(key)
        seen.add(key)
    if dupes:
        raise ValueError(f"{kind} options must be unique; duplicated: {dupes}")


@dataclass
class Noul:
    """Binary semantic proposition (Yes/No)."""
    proposition: str

    def to_tuple(self) -> Tuple[str, List[str]]:
        return (self.proposition, ["Yes", "No"])


@dataclass
class NoulResult(ResultBase):
    """Result of a Noul binary evaluation."""
    proposition: str
    p_true: float
    decision: bool
    confidence: float
    temperature: float
    meta_reasoning_context: Optional[Dict] = None
    reasoning_confidence: Optional[float] = None
    alternative_hypotheses: List[Dict] = field(default_factory=list)
    risk_assessment: Optional[str] = None
    quality_score: Optional[float] = None
    conformal_set: Optional[Dict[str, Any]] = None
    free_energy: Optional[float] = None
    schema_mutation: Optional[SchemaMutation] = None
    abstention_verdict: Optional["AbstentionVerdict"] = None

    def __bool__(self) -> bool:
        return self.decision


@dataclass
class Choice:
    """Categorical 1-of-K selection."""
    question: str
    options: List[str]

    def __post_init__(self):
        if not self.options or len(self.options) == 0:
            raise ValueError("Choice requires at least one option")
        _require_unique_options("Choice", self.options)

    def to_tuple(self) -> Tuple[str, List[str]]:
        return (self.question, self.options)


@dataclass
class ChoiceResult(ResultBase):
    """Result of a categorical Choice evaluation."""
    question: str
    choice_index: int
    choice_label: str
    probabilities: Dict[str, float]
    raw_probabilities: List[float]
    confidence: float
    temperature: float
    meta_reasoning_context: Optional[Dict] = None
    reasoning_confidence: Optional[float] = None
    alternative_hypotheses: List[Dict] = field(default_factory=list)
    risk_assessment: Optional[str] = None
    quality_score: Optional[float] = None
    conformal_set: Optional[Dict[str, Any]] = None
    free_energy: Optional[float] = None
    schema_mutation: Optional[SchemaMutation] = None
    abstention_verdict: Optional["AbstentionVerdict"] = None


@dataclass
class JointChoice:
    """Compare candidate orderings and optionally require named source support.

    ``requirements`` maps option labels to source IDs and propositions. The text
    for each source comes from ``state["sources"]``. When requirements are given,
    an option needs its own supporting checks to receive an Answer verdict.
    """

    question: str
    options: List[str]
    requirements: Dict[str, Dict[str, str]] = field(default_factory=dict)
    min_margin: float = 0.10
    max_order_tv: float = 0.20
    min_support: float = 0.65
    order_strategy: str = "reverse"
    min_panel_margin: float = 0.0
    min_panel_probability: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("JointChoice requires a question")
        if not isinstance(self.options, (list, tuple)) or len(self.options) < 2 or any(
            not isinstance(option, str) or not option.strip() for option in self.options
        ):
            raise ValueError("JointChoice requires at least two non-empty string options")
        if len(set(self.options)) != len(self.options):
            raise ValueError("JointChoice options must be unique")
        if not isinstance(self.requirements, Mapping) or not self.requirements.keys() <= set(self.options):
            raise ValueError("JointChoice requirements must be keyed by known options")
        for checks in self.requirements.values():
            if not isinstance(checks, Mapping) or any(
                not isinstance(value, str) or not value.strip()
                for check in checks.items() for value in check
            ):
                raise ValueError("JointChoice checks must map non-empty source IDs to propositions")
        if self.order_strategy not in ("reverse", "balanced"):
            raise ValueError("order_strategy must be 'reverse' or 'balanced'")
        for name, minimum in (
            ("min_margin", 0.0), ("max_order_tv", 0.0), ("min_support", 0.5),
            ("min_panel_margin", 0.0), ("min_panel_probability", 0.0),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not minimum <= value <= 1.0:
                raise ValueError(f"{name} must be in [{minimum}, 1]")
        if self.min_support == 0.5:
            raise ValueError("min_support must exceed 0.5")


@dataclass
class JointChoiceResult(ResultBase):
    """A ranked proposal, its diagnostics, and its disposition."""

    question: str
    choice_label: str
    choice_index: int
    probabilities: Dict[str, float]
    confidence: float
    margin: float
    order_tv: float
    decision_perplexity: float
    order_probabilities: List[Dict[str, float]]
    source_checks: Dict[str, List[Dict[str, Any]]]
    abstention_verdict: "AbstentionVerdict"
    worst_panel_margin: Optional[float] = None
    worst_panel_probability: Optional[float] = None
    option_orders: List[List[str]] = field(default_factory=list)


@dataclass
class MultiChoice:
    """Multi-label selection above calibrated threshold."""
    question: str
    options: List[str]
    threshold: float = 0.5

    def __post_init__(self):
        if not self.options or len(self.options) == 0:
            raise ValueError("Choice requires at least one option")
        _require_unique_options("MultiChoice", self.options)

    def to_tuple(self):
        return (self.question, self.options, "multichoice", {"threshold": self.threshold})


@dataclass
class MultiChoiceResult(ResultBase):
    """Result of a MultiChoice evaluation."""
    question: str
    selected_indices: List[int]
    selected_options: List[str]
    probabilities: Dict[str, float]
    raw_probabilities: List[float]
    confidence: float
    temperature: float
    threshold: float = 0.5
    meta_reasoning_context: Optional[Dict] = None
    reasoning_confidence: Optional[float] = None
    alternative_hypotheses: List[Dict] = field(default_factory=list)
    risk_assessment: Optional[str] = None
    quality_score: Optional[float] = None
    conformal_set: Optional[Dict[str, Any]] = None
    free_energy: Optional[float] = None
    schema_mutation: Optional[SchemaMutation] = None
    abstention_verdict: Optional["AbstentionVerdict"] = None


@dataclass
class Range:
    """Continuous expected value and interval estimation."""
    question: str
    min_val: float = 0.0
    max_val: float = 100.0

    def to_tuple(self):
        return (self.question, [str(self.min_val), str(self.max_val)], "range", {"min_val": self.min_val, "max_val": self.max_val})


@dataclass
class RangeResult(ResultBase):
    """Result of a Range evaluation."""
    question: str
    expected_value: float
    interval_low: float
    interval_high: float
    confidence_interval: float  # e.g. 0.95
    min_val: float
    max_val: float
    confidence: float
    temperature: float
    meta_reasoning_context: Optional[Dict] = None
    reasoning_confidence: Optional[float] = None
    alternative_hypotheses: List[Dict] = field(default_factory=list)
    risk_assessment: Optional[str] = None
    quality_score: Optional[float] = None
    conformal_set: Optional[Dict[str, Any]] = None
    free_energy: Optional[float] = None
    schema_mutation: Optional[SchemaMutation] = None
    abstention_verdict: Optional["AbstentionVerdict"] = None


@dataclass
class Extract:
    """Latent slot/span value extraction from state."""
    slot_name: str
    query: str = ""

    def to_tuple(self):
        return (self.query or self.slot_name, [], "extract", {"slot_name": self.slot_name})


@dataclass
class ExtractResult(ResultBase):
    """Result of an Extract evaluation."""
    slot_name: str
    extracted_value: str
    start_idx: int
    end_idx: int
    confidence: float
    temperature: float
    meta_reasoning_context: Optional[Dict] = None
    reasoning_confidence: Optional[float] = None
    alternative_hypotheses: List[Dict] = field(default_factory=list)
    risk_assessment: Optional[str] = None
    quality_score: Optional[float] = None
    conformal_set: Optional[Dict[str, Any]] = None
    free_energy: Optional[float] = None
    schema_mutation: Optional[SchemaMutation] = None
    abstention_verdict: Optional["AbstentionVerdict"] = None


@dataclass
class Score:
    """Continuous expected value over an ordered discrete level spectrum."""
    question: str
    levels: List[str] = field(default_factory=lambda: ["Level 0", "Level 1", "Level 2", "Level 3", "Level 4"])
    min_score: float = 0.0
    max_score: float = 10.0

    def to_tuple(self) -> Tuple[str, List[str]]:
        return (self.question, self.levels)


@dataclass
class ScoreResult(ResultBase):
    """Result of a Score evaluation."""
    question: str
    score: float
    min_score: float
    max_score: float
    level_probabilities: List[float]
    confidence: float
    temperature: float
    meta_reasoning_context: Optional[Dict] = None
    reasoning_confidence: Optional[float] = None
    alternative_hypotheses: List[Dict] = field(default_factory=list)
    risk_assessment: Optional[str] = None
    quality_score: Optional[float] = None
    conformal_set: Optional[Dict[str, Any]] = None
    free_energy: Optional[float] = None
    schema_mutation: Optional[SchemaMutation] = None
    abstention_verdict: Optional["AbstentionVerdict"] = None


@dataclass
class Cascade:
    """Chained multi-stage conditional decision graph."""
    stages: List[Union[Noul, Choice, Score, MultiChoice, Range, Extract]]
    id: Optional[str] = None

    def to_tuple(self) -> Tuple[str, List[str]]:
        return (f"Cascade: {self.id or 'multi-stage'}", [f"Stage {i}" for i in range(len(self.stages))])


@dataclass
class CascadeResult(ResultBase):
    """Result of a multi-stage conditional decision cascade."""
    id: Optional[str]
    stages: List[Union[NoulResult, ChoiceResult, ScoreResult, MultiChoiceResult, RangeResult, ExtractResult]]
    decisions: Dict[str, Any]
    confidence: float
    temperature: float
    meta_reasoning_context: Optional[Dict] = None
    reasoning_confidence: Optional[float] = None
    alternative_hypotheses: List[Dict] = field(default_factory=list)
    risk_assessment: Optional[str] = None
    quality_score: Optional[float] = None
    conformal_set: Optional[Dict[str, Any]] = None
    free_energy: Optional[float] = None
    schema_mutation: Optional[SchemaMutation] = None
    abstention_verdict: Optional["AbstentionVerdict"] = None

    def __getitem__(self, key: str) -> Any:
        return self.decisions[key]

    def __len__(self) -> int:
        return len(self.stages)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CascadeResult":
        kwargs = _restore_nonfinite_fields(cls, data)
        if "stages" in kwargs and isinstance(kwargs["stages"], list):
            reconstructed_stages = []
            for s in kwargs["stages"]:
                if isinstance(s, dict):
                    if "proposition" in s:
                        reconstructed_stages.append(NoulResult.from_dict(s))
                    elif "choice_index" in s or "choice_label" in s:
                        reconstructed_stages.append(ChoiceResult.from_dict(s))
                    elif "selected_indices" in s or "selected_options" in s:
                        reconstructed_stages.append(MultiChoiceResult.from_dict(s))
                    elif "level_probabilities" in s:
                        reconstructed_stages.append(ScoreResult.from_dict(s))
                    elif "expected_value" in s or "interval_low" in s:
                        reconstructed_stages.append(RangeResult.from_dict(s))
                    elif "slot_name" in s:
                        reconstructed_stages.append(ExtractResult.from_dict(s))
                    elif "stages" in s:
                        reconstructed_stages.append(CascadeResult.from_dict(s))
                    else:
                        reconstructed_stages.append(s)
                else:
                    reconstructed_stages.append(s)
            kwargs["stages"] = reconstructed_stages

        if "schema_mutation" in kwargs and isinstance(kwargs["schema_mutation"], dict):
            kwargs["schema_mutation"] = SchemaMutation.from_dict(kwargs["schema_mutation"])
        if "abstention_verdict" in kwargs and isinstance(kwargs["abstention_verdict"], dict):
            kwargs["abstention_verdict"] = AbstentionVerdict.from_dict(kwargs["abstention_verdict"])

        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in kwargs.items() if k in valid_fields}
        return cls(**filtered)
