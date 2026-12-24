"""
Rhen Latent Decision Engine - Pythonic Typed SDK.

High-level interface for non-autoregressive parallel decisions over structured state:
- Noul: Binary semantic truth proposition evaluation (P in [0, 1])
- Choice: Categorical 1-of-K option selection with calibrated probability simplex
- Score: Continuous expected value estimation over ordered discrete spectrum
- MultiChoice: Multi-label selection above calibrated threshold
- Range: Continuous expected value and interval estimation
- Extract: Latent slot/span value extraction from state
- Cascade: Chained multi-stage conditional decision graphs
- RhenEngine: Main orchestration engine for O(1) state forward passes
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import hashlib
import inspect
import json
import logging
import math
import numbers
import statistics
import threading
import weakref
from contextlib import contextmanager

import torch

try:
    from rhen.meta_cognitive_monitor import ConformalPredictionEngine, EnergyOODDetector
    from rhen.rhen_packer import PackedRhenSequence, get_rhen_packer
except ImportError:
    from meta_cognitive_monitor import ConformalPredictionEngine, EnergyOODDetector
    from rhen_packer import PackedRhenSequence, get_rhen_packer

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Per-model inference lock
# --------------------------------------------------------------------------------------

# The model keeps per-request state on its modules (primed Rhen slots, trajectory
# buffer, train/eval mode), so two forwards on one model must not overlap. The lock
# is keyed to the model object, not the engine, so engines that share a model share
# the lock. It lives in a weak map rather than on the module so that pickling or
# deep-copying the model keeps working (an RLock cannot be pickled).
_MODEL_LOCKS_GUARD = threading.Lock()
_MODEL_LOCKS: "weakref.WeakKeyDictionary[Any, threading.RLock]" = weakref.WeakKeyDictionary()
_UNKEYABLE_MODEL_LOCK = threading.RLock()


def _model_inference_lock(model: Any) -> "threading.RLock":
    """Return the re-entrant inference lock of ``model``, creating it once."""
    try:
        lock = _MODEL_LOCKS.get(model)
    except TypeError:
        return _UNKEYABLE_MODEL_LOCK
    if lock is not None:
        return lock
    with _MODEL_LOCKS_GUARD:
        try:
            return _MODEL_LOCKS.setdefault(model, threading.RLock())
        except TypeError:
            # Not weak-referenceable (for example None): one shared fallback lock.
            return _UNKEYABLE_MODEL_LOCK


_ALL_GATE_KEYWORDS = frozenset({"margin_mode", "threshold", "free_energy_threshold"})


def _gate_keywords(gate: Any) -> "frozenset":
    """Which of the newer ``evaluate`` keywords ``gate`` accepts.

    Duck-typed gates, and subclasses that override ``evaluate`` with the older
    signature, must keep working, so keywords are passed only when accepted.
    """
    try:
        params = inspect.signature(gate.evaluate).parameters
    except (TypeError, ValueError, AttributeError):
        return frozenset()
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return _ALL_GATE_KEYWORDS
    return frozenset(k for k in _ALL_GATE_KEYWORDS if k in params)


#: String stand-ins for non-finite floats in strict JSON output.
_NONFINITE_TO_JSON = {math.inf: "Infinity", -math.inf: "-Infinity"}
_JSON_TO_NONFINITE = {"Infinity": math.inf, "-Infinity": -math.inf, "NaN": math.nan}


def _json_safe(val: Any) -> Any:
    """Replace non-finite floats with strings so ``json.dumps(allow_nan=False)`` succeeds."""
    if isinstance(val, float) and not math.isfinite(val):
        return "NaN" if math.isnan(val) else _NONFINITE_TO_JSON[val]
    if isinstance(val, dict):
        return {k: _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_safe(v) for v in val]
    return val


def _strict_json_dumps(data: Any, indent: Optional[int] = None) -> str:
    return json.dumps(_json_safe(data), indent=indent, allow_nan=False)


def _leaf_value_types(tp: Any) -> List[Any]:
    """Leaf types a value of annotation ``tp`` can hold (dict keys excluded)."""
    origin = getattr(tp, "__origin__", None)
    args = getattr(tp, "__args__", None) or ()
    if origin in (dict, Dict) and len(args) == 2:
        return _leaf_value_types(args[1])
    if origin is not None and args:
        out: List[Any] = []
        for a in args:
            out.extend(_leaf_value_types(a))
        return out
    return [tp]


def _is_numeric_field(f: Any) -> bool:
    """Whether a dataclass field holds only numbers (so a sentinel string must be a float)."""
    leaves = _leaf_value_types(f.type)
    return float in leaves and all(t in (float, int, bool, type(None)) for t in leaves)


def _restore_nonfinite(val: Any) -> Any:
    if isinstance(val, str) and val in _JSON_TO_NONFINITE:
        return _JSON_TO_NONFINITE[val]
    if isinstance(val, list):
        return [_restore_nonfinite(v) for v in val]
    if isinstance(val, dict):
        return {k: _restore_nonfinite(v) for k, v in val.items()}
    return val


def _restore_nonfinite_fields(cls: Any, data: Dict[str, Any]) -> Dict[str, Any]:
    """Undo :func:`_json_safe` for the numeric fields of dataclass ``cls``.

    Only fields annotated as numbers are restored, so text such as an extracted
    value of ``"NaN"`` stays text.
    """
    out = dict(data)
    for f in fields(cls):
        if f.name in out and _is_numeric_field(f):
            out[f.name] = _restore_nonfinite(out[f.name])
    return out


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


# --------------------------------------------------------------------------------------
# Unified Geometry-Based Selective Abstention
# --------------------------------------------------------------------------------------

#: Decision labels emitted by the abstention gate.
ANSWER = "Answer"
ABSTAIN = "Abstain"
NEED_CLARIFICATION = "NeedClarification"


@dataclass
class AbstentionVerdict:
    """Outcome of the unified geometry-based selective abstention gate.

    Attributes:
        decision: One of ``"Answer"``, ``"Abstain"`` or ``"NeedClarification"``.
        reasons: Human-readable names of every detector that fired.
        free_energy: Helmholtz free energy, when available.
        conformal_size: ``|C(S)|``, when a conformal set was supplied.
        hull_distance: Distance from the query latent to the candidate convex hull.
        max_probability: Largest calibrated option probability.
    """

    decision: str
    reasons: List[str] = field(default_factory=list)
    free_energy: Optional[float] = None
    conformal_size: Optional[int] = None
    hull_distance: Optional[float] = None
    max_probability: Optional[float] = None

    @property
    def should_answer(self) -> bool:
        """Whether a decision may be returned to the caller."""
        return self.decision == ANSWER

    @property
    def should_abstain(self) -> bool:
        """Whether the engine must refuse rather than guess."""
        return self.decision in (ABSTAIN, NEED_CLARIFICATION)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
            "free_energy": self.free_energy,
            "conformal_size": self.conformal_size,
            "hull_distance": self.hull_distance,
            "max_probability": self.max_probability,
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        return _strict_json_dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AbstentionVerdict":
        valid_fields = {f.name for f in fields(cls)}
        data = _restore_nonfinite_fields(cls, data)
        return cls(**{k: v for k, v in data.items() if k in valid_fields})

    @classmethod
    def from_json(cls, data_str: str) -> "AbstentionVerdict":
        return cls.from_dict(json.loads(data_str))


def _affine_min_norm_weights(points: torch.Tensor) -> torch.Tensor:
    """Weights ``alpha`` with ``sum(alpha) = 1`` minimising ``||points^T alpha||``.

    ``points`` is ``[m, D]``. The solution of the KKT system is unique for an
    affinely independent set; a singular system falls back to least squares.
    """
    m = points.shape[0]
    kkt = torch.zeros(m + 1, m + 1, dtype=points.dtype)
    kkt[:m, :m] = points @ points.transpose(0, 1)
    kkt[:m, m] = 1.0
    kkt[m, :m] = 1.0
    rhs = torch.zeros(m + 1, dtype=points.dtype)
    rhs[m] = 1.0
    try:
        sol = torch.linalg.solve(kkt, rhs)
    except RuntimeError:
        sol = torch.linalg.pinv(kkt) @ rhs
    return sol[:m]


def _min_norm_point(points: torch.Tensor, max_iter_scale: int = 20) -> torch.Tensor:
    """Exact minimum-norm point of ``conv(rows of points)`` (Wolfe, 1976).

    The minimum-norm point is the Euclidean projection of the origin onto the
    hull, so its norm is the distance from the origin to the hull. Wolfe's
    active-set method reaches it in finitely many steps, which makes it exact
    where projected gradient descent is only sublinear: a query inside the hull
    is recognised as inside (distance ~ 0) regardless of conditioning.
    """
    pts = points.to(torch.float64)
    norms = (pts * pts).sum(dim=1)
    tol = 1e-12 * max(1.0, float(norms.max()))
    start = int(torch.argmin(norms))
    corral = [start]
    lam = torch.ones(1, dtype=torch.float64)
    x = pts[start].clone()
    budget = max_iter_scale * (pts.shape[0] ** 2) + 100
    for _ in range(budget):
        # Optimality: <x, p_j> >= ||x||^2 for every point. Otherwise add the worst one.
        j = int(torch.argmin(pts @ x))
        if float(x @ x) - float(x @ pts[j]) <= tol or j in corral:
            break
        corral.append(j)
        lam = torch.cat([lam, lam.new_zeros(1)])
        # Minor cycle: move the corral's affine minimiser back into the simplex.
        for _inner in range(budget):
            alpha = _affine_min_norm_weights(pts[corral])
            if bool((alpha >= -1e-12).all()):
                lam = alpha.clamp(min=0.0)
                lam = lam / lam.sum()
                break
            neg = alpha < 0
            theta = float((lam[neg] / (lam[neg] - alpha[neg])).min())
            lam = lam + theta * (alpha - lam)
            keep = lam > 1e-12
            corral = [corral[i] for i in range(len(corral)) if bool(keep[i])]
            lam = lam[keep]
            lam = lam / lam.sum()
        x = (lam.unsqueeze(1) * pts[corral]).sum(dim=0)
    return x


class GeometricAbstentionGate:
    """Combines free energy, conformal sets and latent convex-hull geometry.

    A decision engine that always emits an answer is a hallucination engine. This
    gate is the refusal path, and it fires on the union of three *independent*
    failure detectors -- each covering a case the others structurally cannot see:

    ==================  =======================================================
    Detector            Catches
    ==================  =======================================================
    Free energy         A state far off-manifold: every answer is a guess.
    Conformal set       No candidate carries enough mass to commit to
                       (``|C(S)| = 0``).
    Convex hull         The query lies outside the hull of the candidate
                       latents -- the state supports *no* candidate, even when
                       the probabilities look confident.
    ==================  =======================================================

    The convex-hull detector is the one that matters most in practice: a softmax
    can be confidently wrong, because it always produces a distribution. Checking
    whether the query is actually *inside* the region the options span catches
    that specific failure.

    Args:
        free_energy_threshold: ``E`` above which the state is off-manifold.
        max_conformal_set_size: At or below this, the conformal set is treated as
            uninformative.
        hull_distance_threshold: Distance outside the hull that counts as
            unsupported.
        min_margin: Below this probability margin the top two options are
            treated as indistinguishable, which warrants clarification rather
            than abstention.

    The energy threshold has a single source. A gate built without an explicit
    ``free_energy_threshold`` uses :data:`DEFAULT_FREE_ENERGY_THRESHOLD` when it
    is used on its own, and the engine's ``ood_detector.ood_threshold`` when a
    :class:`RhenEngine` evaluates through it. An explicit value (constructor or
    attribute assignment) always wins.

    The gate fails closed: non-finite probabilities, a non-finite hull distance
    and a failing hull solver all abstain. Mismatched latent shapes are a caller
    error and raise ``ValueError``.

    Margin modes (keyword ``margin_mode`` of :meth:`evaluate`):

    * ``"top2"``: the two most probable options must differ by ``min_margin``
      (mutually exclusive options: Noul, Choice, Score).
    * ``"threshold"``: every label must lie at least ``min_margin / 2`` from the
      selection ``threshold`` (independent labels: MultiChoice). For a binary
      Noul this is the same rule as ``"top2"``.
    * ``"confidence"``: ``probabilities`` is ``[c]``, a single confidence that the
      answer is right (Extract); the gate abstains unless ``c - (1 - c) >=
      min_margin``.
    """

    #: Energy cut-off of a gate used on its own (no engine, no explicit value).
    DEFAULT_FREE_ENERGY_THRESHOLD = 4.5

    _MARGIN_MODES = ("top2", "threshold", "confidence")

    def __init__(
        self,
        free_energy_threshold: Optional[float] = None,
        max_conformal_set_size: int = 0,
        hull_distance_threshold: float = 1e-3,
        min_margin: float = 0.10,
    ) -> None:
        self.free_energy_threshold = free_energy_threshold
        self.max_conformal_set_size = int(max_conformal_set_size)
        self.hull_distance_threshold = float(hull_distance_threshold)
        self.min_margin = float(min_margin)

    @property
    def free_energy_threshold(self) -> float:
        """Energy above which a state is off-manifold (see the class docstring)."""
        explicit = getattr(self, "_free_energy_threshold", None)
        return self.DEFAULT_FREE_ENERGY_THRESHOLD if explicit is None else explicit

    @free_energy_threshold.setter
    def free_energy_threshold(self, value: Optional[float]) -> None:
        self._free_energy_threshold = None if value is None else float(value)

    @property
    def has_explicit_free_energy_threshold(self) -> bool:
        """Whether the energy threshold was set explicitly rather than defaulted."""
        return getattr(self, "_free_energy_threshold", None) is not None

    @staticmethod
    def _as_matrix(latents: Sequence[Sequence[float]]) -> torch.Tensor:
        return torch.as_tensor(latents, dtype=torch.float64)

    def convex_hull_distance(
        self,
        option_latents: Sequence[Sequence[float]],
        query_latent: Sequence[float],
    ) -> float:
        """Signed distance from ``query_latent`` to the candidates' convex hull.

        Returns ``<= 0`` when the query is inside the hull, and the (positive)
        distance to the closest point on the hull when it is outside.

        The distance from ``q`` to ``conv(z_1..z_K)`` equals the norm of the
        minimum-norm point of ``conv(z_i - q)``, which is computed exactly by
        Wolfe's active-set method. ``K`` is small (typically 2-8), so no Qhull
        construction is needed, and the result does not depend on grid resolution
        or on iteration counts: a query that is a convex combination of the
        candidates is always reported inside.

        Args:
            option_latents: ``[K, D]`` candidate option latents.
            query_latent: ``[D]`` query / state latent.

        Returns:
            Negative inside the hull, positive outside, ``nan`` when either input
            is not finite.

        Raises:
            ValueError: ``option_latents`` is not a non-empty ``[K, D]`` matrix, or
                the query's dimension differs from ``D``.
        """
        opts = self._as_matrix(option_latents)
        if opts.ndim != 2 or opts.shape[0] == 0 or opts.shape[1] == 0:
            raise ValueError(
                f"option_latents must be a non-empty [K, D] matrix, got shape {tuple(opts.shape)}"
            )

        q = torch.as_tensor(query_latent, dtype=torch.float64).reshape(-1)
        if q.numel() != opts.shape[1]:
            raise ValueError(
                f"query_latent has dimension {q.numel()} but option latents have dimension {opts.shape[1]}"
            )
        if not (bool(torch.isfinite(opts).all()) and bool(torch.isfinite(q).all())):
            return float("nan")

        best = float(torch.linalg.vector_norm(_min_norm_point(opts - q)))

        # Inside test: a distance of ~0 means q is a convex combination of the
        # candidates, so report it as inside (negative).
        return -best if best <= self.hull_distance_threshold else best

    def evaluate(
        self,
        probabilities: Union[Dict[str, float], List[float], None] = None,
        free_energy: Optional[float] = None,
        conformal_set: Optional[Dict[str, Any]] = None,
        option_latents: Optional[Sequence[Sequence[float]]] = None,
        query_latent: Optional[Sequence[float]] = None,
        *,
        margin_mode: str = "top2",
        threshold: float = 0.5,
        free_energy_threshold: Optional[float] = None,
    ) -> AbstentionVerdict:
        """Run all applicable detectors and return the combined verdict.

        Args:
            probabilities: Option probabilities, as a dict or a list.
            free_energy: Helmholtz free energy for the branch.
            conformal_set: A conformal prediction set, as returned by
                :class:`ConformalPredictionEngine`.
            option_latents: ``[K, D]`` candidate option latents.
            query_latent: ``[D]`` query / state latent.
            margin_mode: ``"top2"``, ``"threshold"`` or ``"confidence"`` (see the
                class docstring).
            threshold: Selection threshold for ``margin_mode="threshold"``.
            free_energy_threshold: Energy cut-off for this call. Used only when the
                gate has no explicit threshold of its own; the engine passes its
                OOD detector's threshold here.

        Returns:
            An :class:`AbstentionVerdict`.

        Raises:
            ValueError: unknown ``margin_mode``, or mismatched latent shapes.
        """
        if margin_mode not in self._MARGIN_MODES:
            raise ValueError(f"margin_mode must be one of {self._MARGIN_MODES}, got {margin_mode!r}")
        reasons: List[str] = []

        # Normalize probabilities to a list.
        if probabilities is None:
            probs: List[float] = []
        elif isinstance(probabilities, dict):
            probs = [float(p) for p in probabilities.values()]
        else:
            probs = [float(p) for p in probabilities]

        # A non-finite probability is a model failure, not a confident answer.
        probs_fired = any(not math.isfinite(p) for p in probs)
        if probs_fired:
            reasons.append("non-finite probabilities")
            max_prob = None
        else:
            max_prob = max(probs) if probs else None

        if self.has_explicit_free_energy_threshold or free_energy_threshold is None:
            energy_threshold = self.free_energy_threshold
        else:
            energy_threshold = float(free_energy_threshold)

        # Detector 1: free energy (off-manifold state).
        energy_fired = False
        energy_value: Optional[float] = None
        if free_energy is not None:
            try:
                f = float(free_energy)
                energy_value = f
                # NaN energy is a detector failure, not a low-energy state.
                energy_fired = math.isnan(f) or f > energy_threshold
                if energy_fired:
                    reasons.append(f"free_energy {f:.3f} > {energy_threshold}")
            except (TypeError, ValueError):
                energy_fired = False

        # Detector 2: conformal set emptiness.
        conformal_size: Optional[int] = None
        conformal_fired = False
        if isinstance(conformal_set, dict) and conformal_set.get("calibrated") is False:
            # An uncalibrated set carries no coverage guarantee, so its size is not
            # evidence either way. Record why this detector is silent; do not fire.
            reasons.append("conformal uncalibrated")
        elif conformal_set is not None:
            if isinstance(conformal_set, dict):
                for key in ("set", "prediction_set", "options", "candidates"):
                    if key in conformal_set:
                        conformal_size = len(conformal_set[key])
                        break
            elif isinstance(conformal_set, (list, tuple, set)):
                conformal_size = len(conformal_set)
            if conformal_size is not None:
                conformal_fired = conformal_size <= self.max_conformal_set_size
                if conformal_fired:
                    reasons.append(f"empty conformal set |C(S)|={conformal_size}")

        # Detector 3: latent convex hull geometry. Shape errors propagate; a
        # non-finite distance or a solver failure abstains.
        hull_distance: Optional[float] = None
        hull_fired = False
        if option_latents is not None and query_latent is not None:
            try:
                hull_distance = self.convex_hull_distance(option_latents, query_latent)
            except (RuntimeError, IndexError) as exc:
                hull_fired = True
                reasons.append(f"hull detector failed ({type(exc).__name__})")
            else:
                if not math.isfinite(hull_distance):
                    hull_fired = True
                    reasons.append("non-finite hull distance")
                    hull_distance = None
                else:
                    hull_fired = hull_distance > self.hull_distance_threshold
                    if hull_fired:
                        reasons.append(f"query outside option convex hull (d={hull_distance:.4f})")

        # Margin / confidence test for the answer itself.
        clarify = False
        low_confidence = False
        if not probs_fired and probs:
            if margin_mode == "top2" and len(probs) >= 2:
                ordered = sorted(probs, reverse=True)
                margin = ordered[0] - ordered[1]
                if margin < self.min_margin:
                    clarify = True
                    reasons.append(f"top-2 margin {margin:.4f} < {self.min_margin}")
            elif margin_mode == "threshold":
                t = float(threshold)
                labels = list(probabilities.keys()) if isinstance(probabilities, dict) else list(range(len(probs)))
                distances = [abs(p - t) for p in probs]
                i_min = min(range(len(probs)), key=lambda i: distances[i])
                if distances[i_min] < self.min_margin / 2.0:
                    clarify = True
                    reasons.append(
                        f"label {labels[i_min]!r} p={probs[i_min]:.4f} within "
                        f"{self.min_margin / 2.0} of threshold {t}"
                    )
            elif margin_mode == "confidence":
                c = probs[0]
                if c - (1.0 - c) < self.min_margin:
                    low_confidence = True
                    reasons.append(f"confidence {c:.4f} < {(1.0 + self.min_margin) / 2.0:.4f}")

        # Aggregation. A structurally unanswerable state (off-manifold, with no
        # admissible candidate at all, or with a failed detector) is an Abstain.
        # A state that is on-manifold and has candidates, but where the top two
        # are indistinguishable, is a NeedClarification -- the answer probably
        # exists, the question is just under-specified.
        if probs_fired or energy_fired or hull_fired or conformal_fired or low_confidence:
            decision = ABSTAIN
        elif clarify:
            decision = NEED_CLARIFICATION
        else:
            decision = ANSWER

        return AbstentionVerdict(
            decision=decision,
            reasons=reasons,
            free_energy=energy_value,
            conformal_size=conformal_size,
            hull_distance=hull_distance,
            max_probability=max_prob,
        )


class LatentSearchEngine(torch.nn.Module):
    """
    Rhen System Two Latent Tree & Beam Search Engine.

    Performs multi-step non-autoregressive beam search directly in continuous latent space:
    At depth d, expands candidates z_{d+1} = T_theta(z_d, a), evaluates prospective value V(z_{d+1})
    and epistemic variance U(z_{d+1}). Prunes to top beam_width trajectories at each depth.
    Integrates step-wise Process Reward (PRM) scoring and a one-sided Gaussian
    lower bound ``V - z_{1-alpha} * sqrt(Var)`` (kept under the name
    ``conformal_bound``; it is not a conformal guarantee).
    """

    def __init__(
        self,
        state_repr: Optional[Any] = None,
        candidate_options: Optional[Sequence[Union[str, int]]] = None,
        transition_operator: Optional[Callable] = None,
        prospective_value_head: Optional[Callable] = None,
        beam_width: int = 3,
        max_depth: int = 3,
        prm_scorer: Optional[Callable] = None,
        conformal_alpha: float = 0.05,
    ) -> None:
        super().__init__()
        self.transition_operator = transition_operator
        self.prospective_value_head = prospective_value_head
        self.beam_width = int(beam_width)
        self.max_depth = int(max_depth)
        self.prm_scorer = prm_scorer
        self.conformal_alpha = float(conformal_alpha)

        self._action_embeds: Dict[str, torch.Tensor] = {}
        self._stored_state_repr = state_repr
        self._stored_candidate_options = candidate_options
        # Callback bookkeeping for the current search (reset by search()).
        self._callback_ok = 0
        self._callback_fallbacks = 0

    def _get_action_tensor(self, action: Union[str, int], d_model: int, device: torch.device) -> torch.Tensor:
        act_key = str(action)
        if act_key not in self._action_embeds or self._action_embeds[act_key].shape[-1] != d_model:
            g = torch.Generator(device="cpu").manual_seed(_stable_seed("action", act_key))
            vec = torch.randn(d_model, generator=g, dtype=torch.float32).to(device)
            vec = vec / (torch.linalg.vector_norm(vec) + 1e-8)
            self._action_embeds[act_key] = vec
        return self._action_embeds[act_key]

    def _default_transition(self, z: torch.Tensor, action: Union[str, int]) -> torch.Tensor:
        """Fallback latent transition z_{d+1} = T(z_d, a)."""
        d_model = z.shape[-1]
        act_vec = self._get_action_tensor(action, d_model, z.device)
        if z.ndim == 1:
            z_next = z + 0.1 * act_vec
        else:
            z_next = z + 0.1 * act_vec.unsqueeze(0)
        norm = torch.linalg.vector_norm(z_next, dim=-1, keepdim=True) + 1e-8
        return z_next / norm

    def _callback_failed(self, name: str, exc: BaseException) -> None:
        """Count a user-callback failure and log it; the caller uses the heuristic."""
        self._callback_fallbacks += 1
        logger.warning(
            "LatentSearchEngine: %s raised %s (%s); using the explicit heuristic for this call.",
            name, type(exc).__name__, exc,
        )

    def _step_transition(
        self,
        z: torch.Tensor,
        action: Union[str, int],
        transition_op: Optional[Callable],
    ) -> torch.Tensor:
        if transition_op is None:
            return self._default_transition(z, action)
        try:
            res = transition_op(z, action)
            if isinstance(res, torch.Tensor):
                out = res
            elif isinstance(res, (list, tuple)):
                out = torch.as_tensor(res, dtype=torch.float32, device=z.device)
            else:
                raise TypeError(f"transition_operator returned {type(res).__name__}")
        except Exception as exc:
            self._callback_failed("transition_operator", exc)
            return self._default_transition(z, action)
        self._callback_ok += 1
        return out

    def _evaluate_value_and_variance(
        self,
        z: torch.Tensor,
        value_head: Optional[Callable],
    ) -> Tuple[float, float]:
        """Evaluates prospective value V(z_{d+1}) and epistemic variance U(z_{d+1})."""
        if value_head is not None:
            try:
                val_out = value_head(z)
                if isinstance(val_out, tuple) and len(val_out) >= 2:
                    out = (float(val_out[0]), max(float(val_out[1]), 0.0))
                elif isinstance(val_out, torch.Tensor):
                    v = float(val_out.mean().item())
                    u = float(val_out.var().item()) if val_out.numel() > 1 else 0.01
                    out = (v, max(u, 0.0))
                elif isinstance(val_out, (int, float)):
                    out = (float(val_out), 0.01)
                else:
                    raise TypeError(f"prospective_value_head returned {type(val_out).__name__}")
            except Exception as exc:
                self._callback_failed("prospective_value_head", exc)
            else:
                self._callback_ok += 1
                return out

        z_flat = z.detach().reshape(-1)
        mean_val = float(torch.tanh(z_flat.mean()).item())
        var_val = float(torch.var(z_flat).item()) if z_flat.numel() > 1 else 0.01
        return mean_val, max(var_val, 1e-4)

    def _evaluate_prm_reward(
        self,
        z_curr: torch.Tensor,
        action: Union[str, int],
        z_next: torch.Tensor,
        val_next: float,
        prm_scorer: Optional[Callable],
    ) -> float:
        """Step-wise Process Reward Model (PRM) scoring."""
        if prm_scorer is not None:
            try:
                r = prm_scorer(z_curr, action, z_next)
                if isinstance(r, (int, float)):
                    out = float(r)
                elif isinstance(r, torch.Tensor):
                    out = float(r.mean().item())
                else:
                    raise TypeError(f"prm_scorer returned {type(r).__name__}")
            except Exception as exc:
                self._callback_failed("prm_scorer", exc)
            else:
                self._callback_ok += 1
                return out
        z_c_flat = z_curr.detach().reshape(-1)
        val_curr = float(torch.tanh(z_c_flat.mean()).item())
        return val_next - val_curr

    def search(
        self,
        state_repr: Any = None,
        candidate_options: Optional[Sequence[Union[str, int]]] = None,
        transition_operator: Optional[Callable] = None,
        prospective_value_head: Optional[Callable] = None,
        beam_width: Optional[int] = None,
        max_depth: Optional[int] = None,
        prm_scorer: Optional[Callable] = None,
        conformal_alpha: Optional[float] = None,
    ) -> LatentSearchResult:
        """Executes multi-step non-autoregressive latent beam search."""
        s_repr = state_repr if state_repr is not None else self._stored_state_repr
        c_opts = candidate_options if candidate_options is not None else self._stored_candidate_options

        if s_repr is None:
            raise ValueError("LatentSearchEngine.search needs a state_repr (none passed or stored)")
        if not c_opts:
            raise ValueError("LatentSearchEngine.search needs candidate_options (none passed or stored)")

        if isinstance(s_repr, torch.Tensor):
            z_init = s_repr
        elif isinstance(s_repr, (list, tuple)):
            z_init = torch.tensor(s_repr, dtype=torch.float32)
        else:
            # A text state has no latent encoding here: map it to a deterministic pseudo-latent.
            g = torch.Generator(device="cpu").manual_seed(_stable_seed("state", str(s_repr)))
            z_init = torch.randn(128, generator=g, dtype=torch.float32)

        options = [str(o) for o in c_opts]
        trans_op = transition_operator or self.transition_operator
        val_head = prospective_value_head or self.prospective_value_head
        prm = prm_scorer or self.prm_scorer
        user_supplied = any(f is not None for f in (trans_op, val_head, prm))
        self._callback_ok = 0
        self._callback_fallbacks = 0
        b_width = max(1, int(beam_width if beam_width is not None else self.beam_width))
        m_depth = max(1, int(max_depth if max_depth is not None else self.max_depth))
        c_alpha = float(conformal_alpha if conformal_alpha is not None else self.conformal_alpha)
        if not (0.0 < c_alpha < 1.0):
            raise ValueError(f"conformal_alpha must be in (0, 1), got {c_alpha!r}")

        # One-sided Gaussian lower bound V - z_{1-alpha} * sqrt(Var): the value head's
        # variance is treated as Gaussian. This is not a conformal guarantee (nothing is
        # calibrated here); the name is kept for compatibility.
        q_conformal = statistics.NormalDist().inv_cdf(1.0 - c_alpha)

        init_val, init_var = self._evaluate_value_and_variance(z_init, val_head)
        init_conf_bound = init_val - q_conformal * math.sqrt(init_var)

        beam: List[Dict[str, Any]] = [
            {
                "state": z_init,
                "trajectory": [z_init.detach().cpu().numpy().tolist() if isinstance(z_init, torch.Tensor) else list(z_init)],
                "action_sequence": [],
                "step_rewards": [],
                "cum_reward": 0.0,
                "prospective_value": init_val,
                "epistemic_variance": init_var,
                "conformal_bound": init_conf_bound,
                "total_score": init_conf_bound,
            }
        ]

        nodes_tree: List[Dict[str, Any]] = []
        gamma = 0.95

        for depth in range(1, m_depth + 1):
            candidates: List[Dict[str, Any]] = []
            for hyp in beam:
                z_curr = hyp["state"]
                if not isinstance(z_curr, torch.Tensor):
                    z_curr = torch.tensor(z_curr, dtype=torch.float32)

                for act in options:
                    z_next = self._step_transition(z_curr, act, trans_op)
                    val_next, var_next = self._evaluate_value_and_variance(z_next, val_head)
                    prm_r = self._evaluate_prm_reward(z_curr, act, z_next, val_next, prm)
                    cum_r = hyp["cum_reward"] + (gamma ** (depth - 1)) * prm_r

                    conf_bound = val_next - q_conformal * math.sqrt(var_next)
                    score = cum_r + (gamma ** depth) * val_next - 0.1 * var_next

                    z_list = z_next.detach().cpu().numpy().tolist() if isinstance(z_next, torch.Tensor) else list(z_next)
                    new_hyp = {
                        "state": z_next,
                        "trajectory": hyp["trajectory"] + [z_list],
                        "action_sequence": hyp["action_sequence"] + [act],
                        "step_rewards": hyp["step_rewards"] + [float(prm_r)],
                        "cum_reward": cum_r,
                        "prospective_value": float(val_next),
                        "epistemic_variance": float(var_next),
                        "conformal_bound": float(conf_bound),
                        "total_score": float(score),
                    }
                    candidates.append(new_hyp)
                    nodes_tree.append({
                        "depth": depth,
                        "parent_actions": hyp["action_sequence"],
                        "action": act,
                        "prospective_value": float(val_next),
                        "epistemic_variance": float(var_next),
                        "conformal_bound": float(conf_bound),
                        "step_reward": float(prm_r),
                        "score": float(score),
                    })

            if not candidates:
                break

            candidates.sort(key=lambda h: h["total_score"], reverse=True)
            beam = candidates[:b_width]

        best_hyp = beam[0] if beam else {
            "trajectory": [z_init.detach().cpu().numpy().tolist() if isinstance(z_init, torch.Tensor) else list(z_init)],
            "action_sequence": [],
            "prospective_value": init_val,
            "step_rewards": [],
            "conformal_bound": init_conf_bound,
            "epistemic_variance": init_var,
        }

        search_tree_dict = {
            "depth": m_depth,
            "beam_width": b_width,
            "total_expansions": len(nodes_tree),
            "nodes": nodes_tree,
            "best_trajectory_actions": best_hyp["action_sequence"],
            "best_prospective_value": float(best_hyp["prospective_value"]),
            "conformal_alpha": c_alpha,
        }

        return LatentSearchResult(
            best_trajectory=best_hyp["trajectory"],
            best_action_sequence=best_hyp["action_sequence"],
            prospective_value=float(best_hyp["prospective_value"]),
            step_rewards=[float(r) for r in best_hyp["step_rewards"]],
            search_tree=search_tree_dict,
            conformal_bound=float(best_hyp.get("conformal_bound", 0.0)),
            epistemic_variance=float(best_hyp.get("epistemic_variance", 0.0)),
            fallbacks=self._callback_fallbacks,
            source=self._search_source(user_supplied),
        )

    def _search_source(self, user_supplied: bool) -> str:
        """Provenance of the scores used by the last search (see LatentSearchResult)."""
        if not user_supplied:
            return "heuristic"
        if self._callback_fallbacks == 0:
            return "callable"
        if self._callback_ok == 0:
            return "heuristic"
        return "mixed"

    def forward(
        self,
        state_repr: Any = None,
        candidate_options: Optional[Sequence[Union[str, int]]] = None,
        transition_operator: Optional[Callable] = None,
        prospective_value_head: Optional[Callable] = None,
        beam_width: Optional[int] = None,
        max_depth: Optional[int] = None,
        prm_scorer: Optional[Callable] = None,
        conformal_alpha: Optional[float] = None,
    ) -> LatentSearchResult:
        return self.search(
            state_repr=state_repr,
            candidate_options=candidate_options,
            transition_operator=transition_operator,
            prospective_value_head=prospective_value_head,
            beam_width=beam_width,
            max_depth=max_depth,
            prm_scorer=prm_scorer,
            conformal_alpha=conformal_alpha,
        )


# --------------------------------------------------------------------------------------
# Per-primitive result builders
# --------------------------------------------------------------------------------------
# One builder per primitive turns a raw model branch dict into a typed result with its
# abstention verdict. ``RhenEngine.evaluate`` and ``RhenEngine.speculative_cascade`` both
# use them, so the same branch output always yields the same result and verdict.


class _ResultContext:
    """Engine hooks a builder needs; keeps the builders free of ``self``.

    Attributes:
        conformal_and_energy: ``(raw, probabilities, scores, temperature) -> (set, energy)``.
        schema_mutation: ``(raw, question_text) -> Optional[SchemaMutation]``.
        verdict: keyword arguments of ``GeometricAbstentionGate.evaluate`` -> verdict.
        state_text: The state as text, used to locate an extracted span.
    """

    __slots__ = ("conformal_and_energy", "schema_mutation", "verdict", "state_text")

    def __init__(self, conformal_and_energy, schema_mutation, verdict, state_text: str = "") -> None:
        self.conformal_and_energy = conformal_and_energy
        self.schema_mutation = schema_mutation
        self.verdict = verdict
        self.state_text = state_text


def _forced_abstain(verdict: AbstentionVerdict, reason: str, drop_prefix: Optional[str] = None) -> AbstentionVerdict:
    """``verdict`` turned into an Abstain with ``reason`` first (fail closed)."""
    others = [r for r in verdict.reasons if not (drop_prefix and r.startswith(drop_prefix))]
    return AbstentionVerdict(
        decision=ABSTAIN,
        reasons=[reason] + others,
        free_energy=verdict.free_energy,
        conformal_size=verdict.conformal_size,
        hull_distance=verdict.hull_distance,
        max_probability=verdict.max_probability,
    )


def _raw_temperature(raw: Dict[str, Any]) -> float:
    return float(raw.get("temperature", 1.0))


def _raw_probabilities(raw: Dict[str, Any], what: str) -> List[float]:
    probs = raw.get("probabilities")
    if probs is None:
        raise ValueError(f"{what}: the model returned no probabilities")
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().reshape(-1).tolist()
    return [float(p) for p in probs]


def _build_noul_result(q: "Noul", raw: Dict[str, Any], ctx: _ResultContext) -> "NoulResult":
    p_true = _raw_probabilities(raw, f"Noul {q.proposition!r}")[0]
    noul_probs = {"Yes": p_true, "No": 1.0 - p_true}
    temperature = _raw_temperature(raw)
    conf_set, energy = ctx.conformal_and_energy(raw, noul_probs, raw.get("scores"), temperature)
    return NoulResult(
        proposition=q.proposition,
        p_true=p_true,
        decision=bool(p_true >= 0.5),
        confidence=abs(p_true - 0.5) * 2.0,
        temperature=temperature,
        conformal_set=conf_set,
        free_energy=energy,
        schema_mutation=ctx.schema_mutation(raw, q.proposition),
        abstention_verdict=ctx.verdict(probabilities=noul_probs, free_energy=energy, conformal_set=conf_set),
    )


def _build_choice_result(q: "Choice", raw: Dict[str, Any], ctx: _ResultContext) -> "ChoiceResult":
    probs = _raw_probabilities(raw, f"Choice {q.question!r}")
    prob_dict = {opt: p for opt, p in zip(q.options, probs)}
    chosen_index = raw.get("chosen_index")
    if chosen_index is None:
        chosen_index = max(range(len(probs)), key=lambda i: probs[i]) if probs else 0
    chosen_index = int(chosen_index)
    chosen_label = raw.get("chosen_option")
    if chosen_label is None:
        chosen_label = q.options[chosen_index] if 0 <= chosen_index < len(q.options) else ""
    typesafe_conf = raw.get("typesafe_confidence", None)
    if typesafe_conf is None:
        k = max(len(q.options), 2)
        p_max = float(raw.get("confidence", max(probs) if probs else 0.0))
        typesafe_conf = max(0.0, min(1.0, (p_max - 1.0 / k) / (1.0 - 1.0 / k)))
    temperature = _raw_temperature(raw)
    conf_set, energy = ctx.conformal_and_energy(raw, prob_dict, raw.get("scores"), temperature)
    return ChoiceResult(
        question=q.question,
        choice_index=chosen_index,
        choice_label=chosen_label,
        probabilities=prob_dict,
        raw_probabilities=probs,
        confidence=float(typesafe_conf),
        temperature=temperature,
        conformal_set=conf_set,
        free_energy=energy,
        schema_mutation=ctx.schema_mutation(raw, q.question),
        abstention_verdict=ctx.verdict(probabilities=prob_dict, free_energy=energy, conformal_set=conf_set),
    )


def _build_score_result(q: "Score", raw: Dict[str, Any], ctx: _ResultContext) -> "ScoreResult":
    probs = _raw_probabilities(raw, f"Score {q.question!r}")
    num_levels = len(probs)
    norm_weights = [i / max(num_levels - 1, 1) for i in range(num_levels)]
    expected_norm = sum(p * w for p, w in zip(probs, norm_weights))
    expected_score = q.min_score + expected_norm * (q.max_score - q.min_score)

    # Modal ordinal dispersion confidence
    k_mode = int(max(range(num_levels), key=lambda i: probs[i])) if probs else 0
    disp_mode = sum(p * abs(k - k_mode) for k, p in enumerate(probs))
    disp_uniform = sum(abs(k - k_mode) for k in range(num_levels)) / max(num_levels, 1)
    score_conf = max(0.0, min(1.0, 1.0 - (disp_mode / max(disp_uniform, 1e-6))))

    level_dict = {f"Level {k}": p for k, p in enumerate(probs)}
    temperature = _raw_temperature(raw)
    conf_set, energy = ctx.conformal_and_energy(raw, level_dict, raw.get("scores"), temperature)
    return ScoreResult(
        question=q.question,
        score=expected_score,
        min_score=q.min_score,
        max_score=q.max_score,
        level_probabilities=probs,
        confidence=score_conf,
        temperature=temperature,
        conformal_set=conf_set,
        free_energy=energy,
        schema_mutation=ctx.schema_mutation(raw, q.question),
        abstention_verdict=ctx.verdict(probabilities=level_dict, free_energy=energy, conformal_set=conf_set),
    )


def _build_multichoice_result(q: "MultiChoice", raw: Dict[str, Any], ctx: _ResultContext) -> "MultiChoiceResult":
    raw_probs = raw.get("probabilities", []) or []
    if isinstance(raw_probs, torch.Tensor):
        raw_probs = raw_probs.detach().cpu().reshape(-1).tolist()
    raw_probs = [float(p) for p in raw_probs]
    if raw_probs and len(raw_probs) != len(q.options):
        raise ValueError(
            f"MultiChoice {q.question!r}: the model returned {len(raw_probs)} probabilities "
            f"for {len(q.options)} options"
        )
    prob_dict = {opt: p for opt, p in zip(q.options, raw_probs)}
    selected_indices = raw.get("selected_indices", [i for i, p in enumerate(raw_probs) if p >= q.threshold])
    selected_options = raw.get(
        "selected_options", [q.options[i] for i in selected_indices if i < len(q.options)]
    )
    conf = raw.get("confidence")
    if conf is None:
        conf = max(raw_probs) if raw_probs else 0.0
    temperature = _raw_temperature(raw)
    conf_set, energy = ctx.conformal_and_energy(raw, prob_dict, raw.get("scores"), temperature)
    # Labels are independent, so the margin is each label's distance to the threshold.
    verdict = ctx.verdict(
        probabilities=prob_dict, free_energy=energy, conformal_set=conf_set,
        margin_mode="threshold", threshold=float(q.threshold),
    )
    if not raw_probs:
        verdict = _forced_abstain(verdict, "no label probabilities")
    return MultiChoiceResult(
        question=q.question,
        selected_indices=selected_indices,
        selected_options=selected_options,
        probabilities=prob_dict,
        raw_probabilities=raw_probs,
        confidence=float(conf),
        temperature=temperature,
        threshold=q.threshold,
        conformal_set=conf_set,
        free_energy=energy,
        schema_mutation=ctx.schema_mutation(raw, q.question),
        abstention_verdict=verdict,
    )


def _build_range_result(q: "Range", raw: Dict[str, Any], ctx: _ResultContext) -> "RangeResult":
    probs = raw.get("probabilities", [0.5, 0.5])
    if len(probs) >= 2 and sum(probs[:2]) > 0:
        p_high = probs[1] / sum(probs[:2])
    else:
        p_high = 0.5
    default_expected = q.min_val + p_high * (q.max_val - q.min_val)
    expected_val = float(raw.get("expected_value", default_expected))
    conf = float(raw.get("confidence", abs(p_high - 0.5) * 2.0))
    ci = float(raw.get("confidence_interval", 0.95))
    span = q.max_val - q.min_val
    half_w = span * (1.0 - conf) * 0.5 * ci
    int_low = float(raw.get("interval_low", max(q.min_val, expected_val - half_w)))
    int_high = float(raw.get("interval_high", min(q.max_val, expected_val + half_w)))

    # A range has no categorical distribution, so no conformal set or energy is
    # derived from synthetic probabilities or expected values: only the model's
    # own values are used, and the free energy is None unless the model gives one.
    conf_set = raw.get("conformal_set")
    energy = raw.get("free_energy")
    energy = None if energy is None else float(energy)
    verdict = ctx.verdict(probabilities=None, free_energy=energy, conformal_set=conf_set)
    # No probabilities reach the gate for a range, so check its own outputs here.
    if not all(math.isfinite(v) for v in (expected_val, int_low, int_high, conf)):
        verdict = _forced_abstain(verdict, "non-finite range output")
    return RangeResult(
        question=q.question,
        expected_value=expected_val,
        interval_low=int_low,
        interval_high=int_high,
        confidence_interval=ci,
        min_val=q.min_val,
        max_val=q.max_val,
        confidence=conf,
        temperature=_raw_temperature(raw),
        conformal_set=conf_set,
        free_energy=energy,
        schema_mutation=ctx.schema_mutation(raw, q.question),
        abstention_verdict=verdict,
    )


def _build_extract_result(q: "Extract", raw: Dict[str, Any], ctx: _ResultContext) -> "ExtractResult":
    extracted_val = raw.get("extracted_value", None)
    start_i = raw.get("start_idx", None)
    end_i = raw.get("end_idx", None)
    conf = raw.get("confidence", None)

    empty = not extracted_val
    if empty:
        # The model returned no value: report an empty value with zero confidence.
        # No regex or structured-state lookup stands in for the model.
        extracted_val = ""
        start_i = 0
        end_i = 0
        conf = 0.0
    elif conf is None:
        conf = 0.0

    if start_i is None or end_i is None:
        start_i = ctx.state_text.find(extracted_val)
        if start_i == -1:
            start_i = 0
        end_i = start_i + len(extracted_val)

    conf = float(conf)
    temperature = _raw_temperature(raw)
    extract_probs = [conf, max(0.0, 1.0 - conf)]
    conf_set, energy = ctx.conformal_and_energy(raw, extract_probs, raw.get("scores"), temperature)
    # The confidence is the probability that the extracted span is right: test it
    # on its own, not as a margin against its complement (which would let a
    # confidence of 0.02 answer).
    verdict = ctx.verdict(
        probabilities=[conf], free_energy=energy, conformal_set=conf_set, margin_mode="confidence",
    )
    if empty:
        verdict = _forced_abstain(verdict, "no value extracted", drop_prefix="confidence ")
    return ExtractResult(
        slot_name=q.slot_name,
        extracted_value=extracted_val,
        start_idx=int(start_i),
        end_idx=int(end_i),
        confidence=conf,
        temperature=temperature,
        conformal_set=conf_set,
        free_energy=energy,
        schema_mutation=ctx.schema_mutation(raw, q.slot_name),
        abstention_verdict=verdict,
    )


_RESULT_BUILDERS: Dict[str, Callable[[Any, Dict[str, Any], _ResultContext], Any]] = {
    "noul": _build_noul_result,
    "choice": _build_choice_result,
    "score": _build_score_result,
    "multichoice": _build_multichoice_result,
    "range": _build_range_result,
    "extract": _build_extract_result,
}

#: Leaf primitive classes and their builder keys, in dispatch order.
_LEAF_PRIMITIVES: Tuple[Tuple[type, str], ...] = (
    (Noul, "noul"),
    (Choice, "choice"),
    (Score, "score"),
    (MultiChoice, "multichoice"),
    (Range, "range"),
    (Extract, "extract"),
)


def _build_result(kind: str, question: Any, raw: Any, ctx: _ResultContext) -> Any:
    """Typed result for one branch; raw tuples return the model's dict unchanged."""
    if kind == "raw":
        return raw
    if not isinstance(raw, dict):
        # A bare value carries no probabilities or confidence; inventing them would
        # report certainty the model never expressed.
        raise TypeError(f"branch for {kind} returned {type(raw).__name__}, expected a dict")
    return _RESULT_BUILDERS[kind](question, raw, ctx)


def _stage_context_value(res: Any) -> Tuple[Optional[str], Any]:
    """``(key, value)`` a finished stage contributes to a cascade's decisions."""
    if isinstance(res, NoulResult):
        return res.proposition, res.decision
    if isinstance(res, ChoiceResult):
        return res.question, res.choice_label
    if isinstance(res, ScoreResult):
        return res.question, res.score
    if isinstance(res, MultiChoiceResult):
        return res.question, res.selected_options
    if isinstance(res, RangeResult):
        return res.question, res.expected_value
    if isinstance(res, ExtractResult):
        return res.slot_name, res.extracted_value
    return None, None


def _assemble_cascade_result(cascade: "Cascade", stage_results: List[Any]) -> "CascadeResult":
    """Aggregate finished stage results into a :class:`CascadeResult`."""
    context: Dict[str, Any] = {}
    for res in stage_results:
        key, value = _stage_context_value(res)
        if key is not None:
            context[key] = value

    confidences = [res.confidence for res in stage_results if hasattr(res, "confidence")]
    temperatures = [res.temperature for res in stage_results if hasattr(res, "temperature")]
    confidence = sum(confidences) / len(confidences) if confidences else 0.0
    temperature = sum(temperatures) / len(temperatures) if temperatures else 0.0

    stage_energies = [getattr(s, "free_energy", None) for s in stage_results if getattr(s, "free_energy", None) is not None]
    free_energy = max(stage_energies) if stage_energies else None

    stage_mutations = [getattr(s, "schema_mutation", None) for s in stage_results if getattr(s, "schema_mutation", None) is not None]
    schema_mutation = stage_mutations[-1] if stage_mutations else None

    stage_conformal = [getattr(s, "conformal_set", None) for s in stage_results if getattr(s, "conformal_set", None) is not None]
    if stage_conformal:
        is_ambiguous = any(c.get("is_ambiguous", False) for c in stage_conformal)
        is_empty = any(c.get("is_empty", False) for c in stage_conformal)
        conformal_set = {
            "is_ambiguous": is_ambiguous,
            "is_singleton": not is_ambiguous and not is_empty,
            "is_empty": is_empty,
            "stage_conformal_sets": stage_conformal,
        }
    else:
        conformal_set = None

    any_abstained = any(getattr(s, "should_abstain", False) for s in stage_results)
    reasons = [
        f"stage {idx}: {r}"
        for idx, s in enumerate(stage_results)
        if hasattr(s, "abstention_verdict") and s.abstention_verdict
        for r in s.abstention_verdict.reasons
    ]
    cascade_verdict = AbstentionVerdict(
        decision=ABSTAIN if any_abstained else ANSWER,
        reasons=reasons,
        free_energy=free_energy,
    )

    return CascadeResult(
        id=cascade.id,
        stages=stage_results,
        decisions=context,
        confidence=confidence,
        temperature=temperature,
        conformal_set=conformal_set,
        free_energy=free_energy,
        schema_mutation=schema_mutation,
        abstention_verdict=cascade_verdict,
    )


def _flatten_questions(questions: Sequence[Any]) -> Tuple[List[Tuple[str, Any]], List[Any]]:
    """Flatten questions, expanding cascades into their stages.

    Returns ``(leaves, plan)``: ``leaves`` is the ``(kind, question)`` list sent to the
    model as branches, in order; ``plan`` has one entry per input question, either a
    leaf index or ``("cascade", cascade, sub_plan)``.
    """
    leaves: List[Tuple[str, Any]] = []

    def visit(q: Any) -> Any:
        if isinstance(q, Cascade):
            if not q.stages:
                raise ValueError("Cascade requires at least one stage")
            return ("cascade", q, [visit(stage) for stage in q.stages])
        for cls, kind in _LEAF_PRIMITIVES:
            if isinstance(q, cls):
                leaves.append((kind, q))
                return len(leaves) - 1
        if isinstance(q, tuple):
            leaves.append(("raw", q))
            return len(leaves) - 1
        if isinstance(q, JointChoice):
            raise TypeError("JointChoice is only supported as a top-level question, not inside a Cascade")
        raise TypeError(f"Unsupported question specification: {type(q)}")

    plan = [visit(q) for q in questions]
    return leaves, plan


def _assemble_plan(entry: Any, leaf_results: List[Any]) -> Any:
    if isinstance(entry, int):
        return leaf_results[entry]
    _, cascade, sub_plan = entry
    return _assemble_cascade_result(cascade, [_assemble_plan(sub, leaf_results) for sub in sub_plan])


def _check_packed_matches(packed: "PackedRhenSequence", tuples: List[Any]) -> None:
    """A packed state must hold exactly the requested questions, in order."""
    branches = list(getattr(packed, "branches", []) or [])
    if len(branches) != len(tuples):
        raise ValueError(
            f"packed state has {len(branches)} branches but {len(tuples)} questions were asked"
        )
    for idx, (branch, tup) in enumerate(zip(branches, tuples)):
        question = str(tup[0]) if len(tup) > 0 else ""
        options = [str(o) for o in tup[1]] if len(tup) > 1 and isinstance(tup[1], (list, tuple)) else None
        got_q = str(getattr(branch, "question_text", ""))
        got_o = [str(o) for o in (getattr(branch, "options", None) or [])]
        if got_q != question or (options is not None and got_o != options):
            raise ValueError(
                f"packed branch {idx} is {got_q!r} {got_o} but question {idx} is {question!r} {options}"
            )


def _primitive_from_branch(branch: Any) -> Tuple[str, Any]:
    """Rebuild the primitive a packed branch was built from (for speculative trees)."""
    prim = str(getattr(branch, "primitive_type", "choice") or "choice").lower()
    meta = getattr(branch, "metadata", None) or {}
    text = str(getattr(branch, "question_text", ""))
    options = [str(o) for o in (getattr(branch, "options", None) or [])]
    if prim == "noul":
        return "noul", Noul(proposition=text)
    if prim == "score":
        kw: Dict[str, Any] = {"min_score": float(meta.get("min_score", 0.0)), "max_score": float(meta.get("max_score", 10.0))}
        if options:
            kw["levels"] = options
        return "score", Score(question=text, **kw)
    if prim == "multichoice":
        return "multichoice", MultiChoice(question=text, options=options, threshold=float(meta.get("threshold", 0.5)))
    if prim == "range":
        return "range", Range(question=text, min_val=float(meta.get("min_val", 0.0)), max_val=float(meta.get("max_val", 100.0)))
    if prim == "extract":
        return "extract", Extract(slot_name=str(meta.get("slot_name", text)), query=text)
    return "choice", Choice(question=text, options=options)


def _primitive_kind(q: Any) -> Optional[str]:
    for cls, kind in _LEAF_PRIMITIVES:
        if isinstance(q, cls):
            return kind
    return None


class RhenEngine:
    """
    Rhen Parallel Decision Engine.

    Executes non-autoregressive latent decisions over arbitrary states in a single
    EOS forward pass using 2D block-causal branch masking.
    """

    def __init__(
        self,
        config=None,
        model=None,
        tokenizer=None,
        device: Optional[torch.device] = None,
        effort: Optional[str] = None,
    ):
        if isinstance(config, torch.nn.Module):
            if model is not None and tokenizer is None:
                tokenizer = model
            model = config
            config = getattr(model, 'config', None)

        effort_norm: Optional[str] = None
        if effort is not None:
            effort_norm = str(effort).strip().lower()
            if effort_norm not in ("low", "medium", "high"):
                raise ValueError(
                    f"Unknown effort level {effort!r}; expected one of ('low', 'medium', 'high')"
                )

        if model is None:
            if config is None:
                try:
                    from rhen.config import EOSConfig
                except ImportError:
                    from config import EOSConfig
                if effort_norm is not None:
                    config = EOSConfig.from_effort(effort_norm)
                else:
                    config = EOSConfig()
            try:
                from rhen.model import EOSModel
            except ImportError:
                from model import EOSModel
            self.model = EOSModel(config)
        else:
            self.model = model

        if tokenizer is None:
            try:
                from rhen.tokenizer import get_tokenizer
            except ImportError:
                from tokenizer import get_tokenizer
            self.tokenizer = get_tokenizer()
        else:
            self.tokenizer = tokenizer

        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model.to(self.device)
        self.model.eval()

        model_cfg = getattr(self.model, "config", None)
        self.effort = effort_norm or getattr(model_cfg, "effort", "high")
        isolate_opts = bool(getattr(model_cfg, "isolate_branch_options", False))

        self.conformal_engine = ConformalPredictionEngine(alpha=0.05)
        self.ood_detector = EnergyOODDetector(ood_threshold=4.5)
        self.packer = get_rhen_packer(self.tokenizer, isolate_branch_options=isolate_opts)

        # Unified geometry-based selective abstention gate.
        self.abstention_gate = GeometricAbstentionGate()

    @classmethod
    def from_effort(cls, effort: str = "low", **kwargs: Any) -> "RhenEngine":
        """Convenience constructor building a RhenEngine for a named effort level.

        Extra keyword arguments are forwarded as ``EOSConfig.from_effort`` overrides,
        except ``tokenizer``, ``device``, ``model``, and ``config`` which configure
        the engine directly.
        """
        tokenizer = kwargs.pop("tokenizer", None)
        device = kwargs.pop("device", None)
        model = kwargs.pop("model", None)
        config = kwargs.pop("config", None)
        if config is None and model is None:
            try:
                from rhen.config import EOSConfig
            except ImportError:
                from config import EOSConfig
            config = EOSConfig.from_effort(effort, **kwargs)
        return cls(config=config, model=model, tokenizer=tokenizer, device=device, effort=effort)

    def _resolve_effort_loops(
        self,
        effort: Optional[str] = None,
        num_loops: Optional[int] = None,
    ) -> Optional[int]:
        """Resolve per-call recurrent loop budget from ``effort`` and/or ``num_loops``.

        Raises:
            TypeError: ``num_loops`` is not an integer (``bool`` included).
            ValueError: ``num_loops < 1`` or an unknown ``effort``.
        """
        if num_loops is not None:
            if isinstance(num_loops, bool) or not isinstance(num_loops, numbers.Integral):
                raise TypeError(f"num_loops must be an integer >= 1, got {num_loops!r}")
            if num_loops < 1:
                raise ValueError(f"num_loops must be >= 1, got {num_loops}")
            return int(num_loops)
        if effort is None:
            return None
        eff = str(effort).strip().lower()
        cfg = getattr(self.model, "config", None)
        if eff == "low":
            return 1
        if eff == "medium":
            return max(1, min(4, getattr(cfg, "max_recurrent_loops", 4) // 2))
        if eff == "high":
            return getattr(cfg, "max_recurrent_loops", 12)
        raise ValueError(
            f"Unknown effort level {effort!r}; expected one of ('low', 'medium', 'high')"
        )

    # ---------------------------------------------------------------------------------
    # Unified Geometry-Based Selective Abstention
    # ---------------------------------------------------------------------------------

    def abstention_verdict(
        self,
        probabilities: Union[Dict[str, float], List[float], None],
        free_energy: Optional[float] = None,
        conformal_set: Optional[Dict[str, Any]] = None,
        option_latents: Optional[Sequence[Sequence[float]]] = None,
        query_latent: Optional[Sequence[float]] = None,
        *,
        margin_mode: str = "top2",
        threshold: float = 0.5,
    ) -> "AbstentionVerdict":
        """Decide whether to answer, abstain, or ask for clarification.

        This is the single place where "I don't know" is decided. It combines three
        independent failure detectors, each catching a case the others miss:

        1. **Free energy** ``E > ood_detector.ood_threshold`` -- the state is far
           off the training manifold, so *every* answer would be a guess.
        2. **Conformal set** ``|C(S)| = 0`` -- the calibrated prediction set is
           empty, meaning no candidate carries enough mass to commit to.
        3. **Latent convex hull distance** -- the query falls outside the convex
           hull of the candidate option latents, i.e. the state supports no
           candidate at all. This is the detector that still fires when the
           probabilities look *confident* but are confidently extrapolating.

        ``NeedClarification`` is separated from ``Abstain`` because they call for
        different behaviour: an abstain means "no answer exists here", while a
        clarification means "an answer may exist but the question is ambiguous".

        The energy cut-off is the engine's ``ood_detector.ood_threshold`` unless the
        gate was given an explicit ``free_energy_threshold``. ``margin_mode`` and
        ``threshold`` are passed to :meth:`GeometricAbstentionGate.evaluate` when the
        gate's ``evaluate`` accepts them; a gate with the older signature gets the
        older call.
        """
        gate = getattr(self, "abstention_gate", None)
        if gate is None:
            gate = GeometricAbstentionGate()
        accepts = _gate_keywords(gate)
        gate_kwargs: Dict[str, Any] = {}
        if margin_mode != "top2" and {"margin_mode", "threshold"} <= accepts:
            # A gate with the older signature gets the call it understands.
            gate_kwargs["margin_mode"] = margin_mode
            gate_kwargs["threshold"] = threshold
        if "free_energy_threshold" in accepts:
            detector = getattr(self, "ood_detector", None)
            ood_threshold = getattr(detector, "ood_threshold", None)
            if ood_threshold is not None:
                gate_kwargs["free_energy_threshold"] = float(ood_threshold)
        return gate.evaluate(
            probabilities=probabilities,
            free_energy=free_energy,
            conformal_set=conformal_set,
            option_latents=option_latents,
            query_latent=query_latent,
            **gate_kwargs,
        )

    # ---------------------------------------------------------------------------------
    # Inference plumbing
    # ---------------------------------------------------------------------------------

    def _inference_lock(self) -> "threading.RLock":
        """The model's inference lock (shared by every engine on the same model)."""
        return _model_inference_lock(getattr(self, "model", None))

    @contextmanager
    def _inference_context(self):
        """Hold the model lock, disable autograd and run the model in eval mode.

        The caller's train/eval mode is restored on exit. ``no_grad`` is used rather
        than ``inference_mode`` because latents produced here are handed to user
        callables, which may combine them with tensors that require grad.
        """
        model = getattr(self, "model", None)
        with self._inference_lock():
            # Record every submodule's flag: a model may be in train mode with some
            # parts frozen in eval mode, and ``train(True)`` would flatten that.
            modules = list(model.modules()) if isinstance(model, torch.nn.Module) else []
            flags = [m.training for m in modules]
            if any(flags):
                model.eval()
            try:
                with torch.no_grad():
                    yield
            finally:
                for m, flag in zip(modules, flags):
                    m.training = flag

    def _result_context(self, state: Any = "") -> _ResultContext:
        """Bind the engine's hooks for the shared result builders."""
        return _ResultContext(
            conformal_and_energy=lambda raw, probs, scores, temperature: self._extract_conformal_and_energy(
                raw, probabilities=probs, scores=scores, temperature=temperature
            ),
            schema_mutation=self._extract_schema_mutation,
            verdict=self.abstention_verdict,
            state_text=str(state),
        )

    # ---------------------------------------------------------------------------------
    # Dynamic Primitive Morphism
    # ---------------------------------------------------------------------------------

    @staticmethod
    def choice_entropy(probabilities: Union[Dict[str, float], List[float]]) -> float:
        """Shannon entropy ``H(p)`` in nats."""
        if isinstance(probabilities, dict):
            probs = [float(p) for p in probabilities.values()]
        else:
            probs = [float(p) for p in probabilities]
        probs = [p for p in probs if p > 0.0]
        if not probs:
            return 0.0
        return float(-sum(p * math.log(p) for p in probs))

    def should_morph(
        self,
        probabilities: Union[Dict[str, float], List[float]],
        entropy_ratio_threshold: float = 0.85,
    ) -> Tuple[bool, float, float]:
        """Whether a categorical ``Choice`` has become too diffuse to commit to.

        When the ``Choice`` distribution is nearly uniform, the categorical
        readout is not reporting genuine uncertainty between discrete options --
        it is reporting that the *question itself* has a continuous answer. A
        5-way choice at exactly ``p = 0.2`` each has ``H(p) = ln 5``; the model has
        no basis to prefer any single option, and forcing it to pick one produces
        a confident-looking arbitrary answer.

        Args:
            probabilities: The ``Choice`` distribution.
            entropy_ratio_threshold: ``H(p) / ln K`` above which the primitive
                should morph. ``0.85`` is the declared default.

        Returns:
            ``(should_morph, entropy, entropy_ratio)``.
        """
        probs = (
            [float(p) for p in probabilities.values()]
            if isinstance(probabilities, dict)
            else [float(p) for p in probabilities]
        )
        k = len(probs)
        if k < 2:
            return False, 0.0, 0.0
        h = self.choice_entropy(probs)
        max_h = math.log(k)
        ratio = h / max_h if max_h > 0 else 0.0
        return ratio >= float(entropy_ratio_threshold), h, ratio

    def morph_primitive(
        self,
        question: str,
        options: List[str],
        probabilities: Union[Dict[str, float], List[float]],
        entropy_ratio_threshold: float = 0.85,
        min_score: float = 0.0,
        max_score: float = 10.0,
    ) -> Dict[str, Any]:
        """Morph a diffuse ``Choice`` into an ordered ``Score`` or bounded ``Range``.

        A near-uniform categorical distribution is re-interpreted as a
        *gradation* over the options: the expected option index becomes an
        expected value on a continuous scale.

        * **``Score``** for a merely diffuse distribution -- the options become
          ordered levels, the natural reading when the question has a continuum.
        * **``Range``** for a *fully* uniform one, since at ``H(p) = ln K`` the
          model has literally no ordinal information and a bounded interval is
          the only defensible answer.

        The result reports ``morphed_from`` and the triggering entropy, so a
        downstream consumer can tell the categorical answer was not trustworthy.

        Args:
            question: The original question text.
            options: The candidate options, treated as ordered levels.
            probabilities: The diffuse ``Choice`` distribution.
            entropy_ratio_threshold: ``H(p) / ln K`` trigger threshold.
            min_score: Lower bound of the morphed scale.
            max_score: Upper bound of the morphed scale.

        Returns:
            A dict describing the morphed primitive.
        """
        probs = (
            [float(p) for p in probabilities.values()]
            if isinstance(probabilities, dict)
            else [float(p) for p in probabilities]
        )
        k = len(probs)
        morph, entropy, ratio = self.should_morph(probs, entropy_ratio_threshold)

        if not morph:
            return {
                "morphed": False,
                "primitive_type": "choice",
                "entropy": entropy,
                "entropy_ratio": ratio,
                "reason": "categorical distribution is decisive",
            }

        # Expected option index -> normalized [0, 1] -> the requested scale.
        expected_idx = sum(p * i for p, i in zip(probs, range(k))) if k else 0.0
        norm = expected_idx / max(k - 1, 1)
        expected_value = min_score + norm * (max_score - min_score)

        # A fully uniform distribution means "no ordinal preference at all";
        # a bounded interval is then more honest than any single number.
        target = "range" if ratio >= 0.99 else "score"
        # Interval width grows with how far past the threshold the entropy is.
        span = max(1.0 - entropy_ratio_threshold, 1e-6)
        half_width = (max_score - min_score) * 0.5 * (ratio - entropy_ratio_threshold) / span

        return {
            "morphed": True,
            "primitive_type": target,
            "from_primitive": "choice",
            "question": question,
            "entropy": entropy,
            "entropy_ratio": ratio,
            "levels": list(options),
            "level_probabilities": probs,
            "expected_value": expected_value,
            "normalized_expected_value": norm,
            "min_value": min_score,
            "max_value": max_score,
            "confidence_interval": (
                max(min_score, expected_value - half_width),
                min(max_score, expected_value + half_width),
            ),
            "reason": (
                f"H(p)={entropy:.4f} is {ratio:.1%} of ln({k})={math.log(k):.4f}; the "
                f"categorical readout is not decisive, so the decision was re-expressed "
                f"as a continuous {'interval' if target == 'range' else 'score'}"
            ),
        }

    # ---------------------------------------------------------------------------------
    # Non-Autoregressive Latent Beam Search
    # ---------------------------------------------------------------------------------

    def simulate_latent_beam_search(
        self,
        state: Any,
        question: str,
        options: List[str],
        beam_width: int = 4,
        horizon: int = 2,
        length_norm: float = 0.0,
        max_expansions: int = 64,
    ) -> Dict[str, Any]:
        """Expand candidate action sequences directly in continuous latent space.

        Autoregressive search over actions is expensive: each expansion needs a
        model forward pass, and the beam must be extended one discrete action at a
        time. Because Rhen is *non-autoregressive*, every candidate action is
        already scored in a single parallel pass, so a "step" of the search is a
        batched latent transition rather than a token-generation round.

        Hypotheses are ranked by a length-normalised score::

            score(sequence) = (1/h) * sum_t log p(z_t | z_{t-1}, o)

        so sequences of different depths stay comparable. Candidates are scored
        through the model's latent transition operator when the model exposes one.
        Otherwise they are ranked by the calibrated ``Choice`` probabilities, and the
        returned ``source`` says which was used. Model errors propagate.

        This never generates text: it only moves vectors.

        Timing note: ``expansion_ms`` measures the search itself, which is the
        figure the sub-5 ms budget refers to (it is three orders of magnitude
        under budget in practice). ``elapsed_ms`` additionally includes the single
        non-autoregressive forward pass that scores the candidates, so it is
        dominated by the model and grows with sequence length -- it is reported
        separately rather than conflated with the search cost.

        Args:
            state: The structured state.
            question: The decision question.
            options: Candidate actions to search over.
            beam_width: Number of hypotheses kept at each depth.
            horizon: Number of latent steps to expand.
            length_norm: When truthy, divide each score by the hypothesis depth
                (the mean per-step log-probability); 0 disables it.
            max_expansions: Hard cap on total expanded hypotheses, bounding cost.

        Returns:
            A dict with the ranked ``hypotheses``, ``best_option``, the measured
            ``expansion_ms`` / ``elapsed_ms``, and the ``source`` actually used.
        """
        import time as _time

        started = _time.perf_counter()
        opts = list(options)
        if not opts:
            return {
                "hypotheses": [], "best_option": "", "best_score": 0.0,
                "horizon": horizon, "expansions": 0, "expansion_ms": 0.0,
                "expansion_within_5ms": True, "elapsed_ms": 0.0, "source": "empty",
            }

        # Latent-space scoring, when the model exposes the transition operator.
        # Errors from the model propagate; only a missing entry point (None) falls back.
        latent_scores = self._latent_option_values(state, question, opts, horizon)

        if latent_scores is not None and len(latent_scores) == len(opts):
            source = "latent_transition"
            base = latent_scores
        else:
            source = "calibrated_choice"
            res = self.choice(state, question, opts)
            probs = [float(p) for p in res.raw_probabilities]
            base = {o: math.log(max(p, 1e-12)) for o, p in zip(opts, probs)}

        # Beam expansion. Each hypothesis accumulates a per-step log-probability;
        # a wider beam is a strictly larger search, never a different one.
        width = max(1, int(beam_width))
        beam: List[Dict[str, Any]] = sorted(
            ({"option": o, "logp": s, "sequence": [o], "steps": 0} for o, s in base.items()),
            key=lambda h: h["logp"],
            reverse=True,
        )[:width]
        expansions = 0

        # Time the *expansion* separately from scoring the options. The < 5 ms
        # budget in the design refers to the search itself; the dominant cost of a
        # whole call is the single non-autoregressive forward pass that scores the
        # candidates, which any decision needs regardless of beam width.
        expand_started = _time.perf_counter()

        depth = max(1, int(horizon))
        for _step in range(1, depth):
            if expansions >= max_expansions:
                break
            candidates: List[Dict[str, Any]] = []
            for hyp in beam:
                # In latent space the transition is deterministic given the option,
                # so a hypothesis' score accumulates the next option's contribution.
                # That determinism is exactly what makes this non-autoregressive.
                for o, s in base.items():
                    if expansions >= max_expansions:
                        break
                    candidates.append(
                        {
                            "option": o,
                            "logp": hyp["logp"] + s,
                            "sequence": hyp["sequence"] + [o],
                            "steps": hyp["steps"] + 1,
                        }
                    )
                    expansions += 1
            if not candidates:
                break
            candidates.sort(key=lambda h: h["logp"], reverse=True)
            beam = candidates[:width]

        expand_ms = (_time.perf_counter() - expand_started) * 1000.0

        hypotheses = []
        for hyp in beam:
            # A hypothesis of depth h sums h per-step log-probabilities.
            denom = (hyp["steps"] + 1) if length_norm else 1
            hypotheses.append(
                {
                    "sequence": list(hyp["sequence"]),
                    "terminal_option": hyp["option"],
                    "logp": hyp["logp"],
                    "score": hyp["logp"] / denom,
                    "depth": hyp["steps"] + 1,
                }
            )
        hypotheses.sort(key=lambda h: h["score"], reverse=True)

        best = hypotheses[0] if hypotheses else None
        elapsed_ms = (_time.perf_counter() - started) * 1000.0

        return {
            "hypotheses": hypotheses,
            "best_option": best["terminal_option"] if best else opts[0],
            "best_score": best["score"] if best else 0.0,
            "horizon": depth,
            "beam_width": int(beam_width),
            "expansions": expansions,
            # `expansion_ms` is the search itself and is the figure the < 5 ms
            # budget refers to. `elapsed_ms` additionally includes the single
            # forward pass that scores the candidates, so it is dominated by the
            # model and is reported separately rather than conflated.
            "expansion_ms": expand_ms,
            "expansion_within_5ms": expand_ms < 5.0,
            "elapsed_ms": elapsed_ms,
            "source": source,
        }

    def _latent_option_values(
        self,
        state: Any,
        question: str,
        options: List[str],
        horizon: int,
    ) -> Optional[Dict[str, float]]:
        """Prospective value per option via the model's latent operator.

        Returns ``None`` when the model does not expose the required entry point,
        so the caller can fall back to calibrated option probabilities.
        """
        if not hasattr(self.model, "simulate_latent_rollout"):
            return None

        packer = self.packer or get_rhen_packer(self.tokenizer)
        with self._inference_context():
            packed = packer.pack(
                state=state,
                questions_and_options=[(question, list(options))],
                device=self.device,
            )
            if not isinstance(packed, PackedRhenSequence):
                return None
            details = self.model.forward_rhen(packed)[0]
            opts = self._fused_option_latents(details)
            if opts is None:
                return None
            z_init = opts.mean(dim=1)          # [B, D] pooled state latent

            out = self.model.simulate_latent_rollout(
                state_repr=z_init, option_reprs=opts[0], horizon=max(1, int(horizon))
            )
        values = out.get("prospective_values", None)
        if values is None:
            return None

        row = values[0] if values.ndim > 1 else values
        # Detach before converting to Python floats: these are inference-time
        # scores, and `float()` on a grad-tracking tensor warns (and would retain
        # the whole graph for a value we only ever read).
        row = row.detach().reshape(-1).tolist()
        return {opt: float(row[i]) for i, opt in enumerate(options) if i < len(row)}

    def _rhen_module(self) -> Any:
        """The model's Rhen decision module, looking through the checkpoint wrapper."""
        core = getattr(self.model, "_core_block", None)
        if core is None:
            core = getattr(self.model, "recurrent_core", None)
        return getattr(core, "rhen", None) if core is not None else None

    def _fused_option_latents(self, details: Dict[str, Any]) -> Optional[torch.Tensor]:
        """Fuse a branch's per-layer option latents into ``[B, K, D]`` (None if unavailable)."""
        opt_layers = details.get("opt_layers", None)
        if not opt_layers:
            return None
        rhen_mod = self._rhen_module()
        pointer_head = getattr(rhen_mod, "pointer_head", None)
        if pointer_head is None:
            return None
        return pointer_head.fuse_layers([o if o.ndim == 3 else o.unsqueeze(0) for o in opt_layers])

    def _latent_state_details(
        self, state: Any, root_question: Any, candidate_branches: Sequence[Union[str, int]]
    ) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, Any]]]:
        """One locked, gradient-free forward: ``(pooled state latent, branch details)``."""
        if not hasattr(self.model, "forward_rhen"):
            return None, None
        packer = self.packer or get_rhen_packer(self.tokenizer)
        with self._inference_context():
            packed = packer.pack(
                state=state,
                questions_and_options=[(str(root_question), [str(c) for c in candidate_branches])],
                device=self.device,
            )
            details = self.model.forward_rhen(packed)[0]
            opts = self._fused_option_latents(details)
            state_repr = opts.mean(dim=1) if opts is not None else None
        return state_repr, details

    def _extract_conformal_and_energy(
        self,
        raw_res: Dict[str, Any],
        probabilities: Union[List[float], Dict[str, float], None] = None,
        scores: Optional[List[float]] = None,
        temperature: float = 1.0,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
        """
        Extracts conformal prediction set and free energy from raw branch output,
        or queries ConformalPredictionEngine and EnergyOODDetector.
        """
        conformal_set = raw_res.get("conformal_set")
        if conformal_set is None and self.conformal_engine is not None and probabilities is not None:
            conformal_set = self.conformal_engine.predict_set(probabilities)

        free_energy = raw_res.get("free_energy")
        if free_energy is not None:
            try:
                free_energy = float(free_energy)
            except (ValueError, TypeError):
                free_energy = None
        elif self.ood_detector is not None:
            # Energy comes only from explicit raw scores or logits. Never from log(probabilities):
            # at temperature 1, logsumexp(log p) = log(sum p) = 0 for normalized p, so that
            # energy carries no information and the OOD detector could never fire.
            # No explicit scores or logits means no energy (None).
            target_scores = scores if scores is not None else raw_res.get("scores")
            if target_scores is None:
                target_scores = raw_res.get("logits")
            if target_scores is not None and len(target_scores) > 0:
                free_energy = float(self.ood_detector.compute_energy(target_scores, temperature=temperature))
            else:
                free_energy = None

        return conformal_set, free_energy

    def _extract_schema_mutation(
        self,
        raw_res: Union[Dict[str, Any], Any],
        question_text: str = "",
    ) -> Optional[SchemaMutation]:
        """Extracts the dynamic schema mutation from a raw branch result.

        ``schema_logits`` carry one logit per entry of ``SCHEMA_MUTATION_TYPES``. The
        mutation is the argmax over all of them. A logit vector of the wrong width,
        or an unknown mutation type, raises: it is never collapsed onto one type.
        """
        if not isinstance(raw_res, dict):
            return None
        if "schema_mutation" in raw_res and raw_res["schema_mutation"] is not None:
            sm = raw_res["schema_mutation"]
            if isinstance(sm, SchemaMutation):
                return sm
            if isinstance(sm, dict):
                mut_type = sm.get("mutation_type")
                if mut_type not in SCHEMA_MUTATION_TYPES:
                    raise ValueError(
                        f"schema_mutation.mutation_type must be one of {SCHEMA_MUTATION_TYPES}, got {mut_type!r}"
                    )
                return SchemaMutation(
                    parent_question=sm.get("parent_question", question_text),
                    mutation_type=mut_type,
                    mutation_logits=sm.get("mutation_logits", []),
                    confidence=float(sm.get("confidence", 0.5)),
                    metadata=sm.get("metadata"),
                )
        if "schema_logits" in raw_res and raw_res["schema_logits"] is not None:
            raw_logits = raw_res["schema_logits"]
            if isinstance(raw_logits, torch.Tensor):
                logits_list = raw_logits.detach().cpu().reshape(-1).tolist()
            elif isinstance(raw_logits, (list, tuple)):
                logits_list = [float(x) for x in raw_logits]
            else:
                logits_list = []

            if logits_list:
                if len(logits_list) != len(SCHEMA_MUTATION_TYPES):
                    raise ValueError(
                        f"schema_logits must have {len(SCHEMA_MUTATION_TYPES)} entries "
                        f"(one per schema mutation type), got {len(logits_list)}"
                    )
                max_l = max(logits_list)
                exps = [math.exp(l - max_l) for l in logits_list]
                sum_exps = sum(exps)
                probs = [e / max(sum_exps, 1e-12) for e in exps]
                best_idx = max(range(len(logits_list)), key=lambda i: logits_list[i])
                return SchemaMutation(
                    parent_question=question_text,
                    mutation_type=SCHEMA_MUTATION_TYPES[best_idx],
                    mutation_logits=logits_list,
                    confidence=probs[best_idx],
                    metadata=raw_res.get("schema_metadata"),
                )
        return None

    def simulate_latent_outcomes(
        self,
        state: Any,
        question: str,
        options: List[str],
        horizon: int = 2,
    ) -> LatentRolloutResult:
        """
        Projects the calibrated ``Choice`` distribution forward over the horizon.

        This is a heuristic counterfactual projection, not a learned latent rollout:
        each option's calibrated probability is discounted per step. The result's
        ``source`` is ``"calibrated_choice_projection"`` to say so. Model errors propagate.
        """
        choice_res = self.choice(state, question, options)
        probs = choice_res.probabilities
        conf = choice_res.confidence

        prospective_values: Dict[str, float] = {}
        anticipated_trajectories: Dict[str, Any] = {}

        gamma = 0.95
        for opt in options:
            p = float(probs.get(opt, 0.0))
            val = 0.0
            traj = []
            for t in range(1, horizon + 1):
                discount = gamma ** (t - 1)
                step_val = p * (1.0 - (t - 1) / max(horizon * 2, 1)) + (conf / max(horizon, 1))
                val += discount * step_val
                traj.append({
                    "horizon_step": t,
                    "projected_value": round(p * discount, 4),
                    "confidence_decay": round(conf * (0.98 ** (t - 1)), 4),
                })
            prospective_values[opt] = round(val / max(sum(gamma ** (t - 1) for t in range(1, horizon + 1)), 1e-6), 4)
            anticipated_trajectories[opt] = traj

        if prospective_values:
            best_opt = max(prospective_values, key=lambda k: prospective_values[k])
            best_val = prospective_values[best_opt]
        else:
            best_opt = options[0] if options else ""
            best_val = 0.0

        state_summary = str(state)
        if len(state_summary) > 200:
            state_summary = state_summary[:197] + "..."

        return LatentRolloutResult(
            state_summary=state_summary,
            candidate_options=options,
            horizon=horizon,
            prospective_values=prospective_values,
            best_option=best_opt,
            best_value=best_val,
            anticipated_trajectories=anticipated_trajectories,
            source="calibrated_choice_projection",
        )

    def latent_search(
        self,
        state: Any,
        root_question: Any,
        candidate_branches: Sequence[Union[str, int]],
        beam_width: int = 3,
        max_depth: int = 3,
        transition_operator: Optional[Callable] = None,
        prospective_value_head: Optional[Callable] = None,
        prm_scorer: Optional[Callable] = None,
        conformal_alpha: float = 0.05,
        **kwargs: Any,
    ) -> LatentSearchResult:
        """
        Performs multi-step non-autoregressive latent beam search over decision branches.

        Extracts continuous state representations via model packing/forward passes or latent
        projections, expands candidates in pure latent space, scores step-wise Process Rewards (PRM),
        and computes a one-sided Gaussian lower bound on each value (see ``LatentSearchResult``).
        The model forward runs under the model lock, without autograd and in eval mode.
        """
        if isinstance(state, torch.Tensor):
            state_repr = state
        else:
            state_repr, _ = self._latent_state_details(state, root_question, candidate_branches)
        return self._latent_search_from_repr(
            state, root_question, candidate_branches, state_repr,
            beam_width=beam_width, max_depth=max_depth, transition_operator=transition_operator,
            prospective_value_head=prospective_value_head, prm_scorer=prm_scorer,
            conformal_alpha=conformal_alpha,
        )

    def _latent_search_from_repr(
        self,
        state: Any,
        root_question: Any,
        candidate_branches: Sequence[Union[str, int]],
        state_repr: Optional[torch.Tensor],
        beam_width: int = 3,
        max_depth: int = 3,
        transition_operator: Optional[Callable] = None,
        prospective_value_head: Optional[Callable] = None,
        prm_scorer: Optional[Callable] = None,
        conformal_alpha: float = 0.05,
    ) -> LatentSearchResult:
        """Run the latent beam search from an already computed state latent."""
        if state_repr is None:
            # No latent for this state: use a deterministic pseudo-latent (sha256 seed).
            g = torch.Generator(device="cpu").manual_seed(_stable_seed("state", str(state), str(root_question)))
            state_repr = torch.randn(128, generator=g, dtype=torch.float32).to(self.device)

        # Transition, value and PRM come only from the caller's callables. Without
        # them, LatentSearchEngine applies its explicit heuristics and reports
        # source == "heuristic". No model-backed closures are substituted.
        engine = LatentSearchEngine(
            transition_operator=transition_operator,
            prospective_value_head=prospective_value_head,
            beam_width=beam_width,
            max_depth=max_depth,
            prm_scorer=prm_scorer,
            conformal_alpha=conformal_alpha,
        )
        return engine.search(
            state_repr=state_repr,
            candidate_options=candidate_branches,
            beam_width=beam_width,
            max_depth=max_depth,
        )

    @staticmethod
    def _speculative_branch_questions(
        packed: Any, root_question: Any, speculative_branches: Dict[Any, List[Any]]
    ) -> List[Any]:
        """The caller's question object behind each packed branch (None when unknown).

        Branch 0 is the root; every later branch names its parent option in
        ``condition_option_idx`` and appears in the order of that option's list.
        """
        out: List[Any] = [root_question]
        used: Dict[Any, int] = {}
        for meta in list(packed.branches)[1:]:
            key = getattr(meta, "condition_option_idx", None)
            children = speculative_branches.get(key)
            if children is None and key is not None:
                for alt in (str(key),) + ((int(key),) if str(key).lstrip("-").isdigit() else ()):
                    children = speculative_branches.get(alt)
                    if children is not None:
                        key = alt
                        break
            n = used.get(key, 0)
            used[key] = n + 1
            out.append(children[n] if children is not None and n < len(children) else None)
        return out

    def speculative_cascade(
        self,
        state: Any,
        root_question: Any,
        speculative_branches: Dict[int, List[Any]],
        latent_tensors: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Executes a 2D speculative tree cascade in a single O(1) state forward pass.

        Constructs a tree-block-causal mask isolating alternative child branches,
        evaluates root and all speculative child paths simultaneously, and returns
        the unpacked tree hierarchy and active decision path.
        """
        packer = getattr(self, "packer", None) or get_rhen_packer(self.tokenizer)

        with self._inference_lock():
            packed = packer.build_speculative_tree_pack(
                state=state,
                root_question=root_question,
                speculative_branches=speculative_branches,
                latent_tensors=latent_tensors,
                device=self.device,
            )

            if hasattr(self.model, "evaluate_rhen"):
                raw_results = self.model.evaluate_rhen(
                    packed_or_state=packed,
                    tokenizer=self.tokenizer,
                )
            elif hasattr(self.model, "forward_rhen"):
                raw_results = self.model.forward_rhen(
                    packed_or_state=packed,
                    tokenizer=self.tokenizer,
                )
            else:
                raise NotImplementedError("Model does not expose evaluate_rhen or forward_rhen for packed sequences.")

        if isinstance(raw_results, dict):
            if "all_results" in raw_results:
                raw_results = raw_results["all_results"]
            else:
                flat = [raw_results.get("root_result", {})]
                for k in sorted(raw_results.get("speculative_results", {}).keys()):
                    flat.extend(raw_results["speculative_results"][k])
                raw_results = flat
        elif not isinstance(raw_results, list):
            raw_results = [raw_results]

        for b_idx, raw_res in enumerate(raw_results):
            if not isinstance(raw_res, dict):
                # A bare value carries no probabilities or confidence; inventing them would
                # report certainty the model never expressed.
                raise TypeError(
                    f"speculative_cascade branch {b_idx} returned {type(raw_res).__name__}, expected a dict"
                )
        if len(raw_results) != len(packed.branches):
            raise ValueError(
                f"speculative_cascade: the model returned {len(raw_results)} results for "
                f"{len(packed.branches)} packed branches"
            )

        # Typed results come from the same per-primitive builders as ``evaluate``, so
        # verdicts, confidences and the engine's gate settings agree with it.
        ctx = self._result_context(state)
        originals = self._speculative_branch_questions(packed, root_question, speculative_branches)
        unpacked_results: List[Any] = []
        for branch_meta, original, raw_res in zip(packed.branches, originals, raw_results):
            kind = _primitive_kind(original) if original is not None else None
            if kind is not None and str(original.to_tuple()[0]) != str(branch_meta.question_text):
                kind = None  # not the object this branch was packed from
            if kind is None:
                kind, original = _primitive_from_branch(branch_meta)
            unpacked_results.append(_build_result(kind, original, raw_res, ctx))

        root_result = unpacked_results[0]
        unpacked_speculative: Dict[int, List[Any]] = {}

        for b_idx in range(1, len(packed.branches)):
            b_meta = packed.branches[b_idx]
            cond_k = b_meta.condition_option_idx
            try:
                cond_int = int(cond_k) if cond_k is not None else 0
            except (ValueError, TypeError):
                cond_int = cond_k
            unpacked_speculative.setdefault(cond_int, []).append(unpacked_results[b_idx])

        # Identify winning root option
        if isinstance(root_result, ChoiceResult):
            winning_opt_idx = root_result.choice_index
        elif isinstance(root_result, NoulResult):
            winning_opt_idx = 0 if root_result.decision else 1
        elif isinstance(root_result, dict):
            winning_opt_idx = root_result.get("chosen_index", 0)
        else:
            winning_opt_idx = getattr(root_result, "choice_index", getattr(root_result, "chosen_index", 0))

        active_branch = unpacked_speculative.get(winning_opt_idx, [])

        return {
            "root": root_result,
            "speculative_branches": unpacked_speculative,
            "active_branch": active_branch,
            "winning_option_index": winning_opt_idx,
            "all_results": unpacked_results,
            "packed_sequence": packed,
        }

    def noul(
        self,
        state: Any,
        proposition: str,
        effort: Optional[str] = None,
        num_loops: Optional[int] = None,
    ) -> NoulResult:
        """Evaluates a binary semantic proposition."""
        return self.evaluate(
            state, [Noul(proposition=proposition)], effort=effort, num_loops=num_loops
        )[0]

    def choice(
        self,
        state: Any,
        question: str,
        options: List[str],
        effort: Optional[str] = None,
        num_loops: Optional[int] = None,
    ) -> ChoiceResult:
        """Evaluates a categorical choice."""
        return self.evaluate(
            state, [Choice(question=question, options=options)], effort=effort, num_loops=num_loops
        )[0]

    def joint_choice(
        self,
        state: Any,
        question: JointChoice,
        effort: Optional[str] = None,
        num_loops: Optional[int] = None,
    ) -> JointChoiceResult:
        """Compare option orderings and evaluate source requirements in one packed call."""
        return self.evaluate(state, [question], effort=effort, num_loops=num_loops)[0]

    def score(
        self,
        state: Any,
        question: str,
        levels: Optional[List[str]] = None,
        min_score: float = 0.0,
        max_score: float = 10.0,
        effort: Optional[str] = None,
        num_loops: Optional[int] = None,
    ) -> ScoreResult:
        """Evaluates an expected continuous score."""
        return self.evaluate(
            state,
            [Score(
                question=question,
                levels=levels if levels is not None else ["Level 0", "Level 1", "Level 2", "Level 3", "Level 4"],
                min_score=min_score,
                max_score=max_score,
            )],
            effort=effort,
            num_loops=num_loops,
        )[0]

    def multichoice(
        self,
        state: Any,
        question: str,
        options: List[str],
        threshold: float = 0.5,
        effort: Optional[str] = None,
        num_loops: Optional[int] = None,
    ) -> MultiChoiceResult:
        """Evaluates a multi-choice selection where multiple options can exceed threshold."""
        return self.evaluate(
            state,
            [MultiChoice(question=question, options=options, threshold=threshold)],
            effort=effort,
            num_loops=num_loops,
        )[0]

    def range(
        self,
        state: Any,
        question: str,
        min_val: float = 0.0,
        max_val: float = 100.0,
        effort: Optional[str] = None,
        num_loops: Optional[int] = None,
    ) -> RangeResult:
        """Evaluates a continuous expected value and interval range."""
        return self.evaluate(
            state,
            [Range(question=question, min_val=min_val, max_val=max_val)],
            effort=effort,
            num_loops=num_loops,
        )[0]

    def extract(
        self,
        state: Any,
        slot_name: str,
        query: str = "",
        effort: Optional[str] = None,
        num_loops: Optional[int] = None,
    ) -> ExtractResult:
        """Extracts a structured value for a given slot from state."""
        return self.evaluate(
            state,
            [Extract(slot_name=slot_name, query=query)],
            effort=effort,
            num_loops=num_loops,
        )[0]

    def decide_parallel(
        self,
        state: Any,
        questions: List[Union[Noul, Choice, JointChoice, Score, MultiChoice, Range, Extract, Cascade, Tuple[str, List[str]]]],
        effort: Optional[str] = None,
        num_loops: Optional[int] = None,
        **kwargs: Any,
    ) -> List[Union[NoulResult, ChoiceResult, JointChoiceResult, ScoreResult, MultiChoiceResult, RangeResult, ExtractResult, CascadeResult, Dict[str, Any]]]:
        """Evaluates multiple typed decision questions concurrently over shared state."""
        return self.evaluate(
            state, questions, effort=effort, num_loops=num_loops, **kwargs
        )

    def evaluate(
        self,
        state: Any,
        questions: List[Union[Noul, Choice, JointChoice, Score, MultiChoice, Range, Extract, Cascade, Tuple[str, List[str]]]],
        delta_state: Optional[Any] = None,
        is_delta: bool = False,
        latent_tensors: Optional[Dict[str, Any]] = None,
        effort: Optional[str] = None,
        num_loops: Optional[int] = None,
        **kwargs: Any,
    ) -> List[Union[NoulResult, ChoiceResult, JointChoiceResult, ScoreResult, MultiChoiceResult, RangeResult, ExtractResult, CascadeResult, Dict[str, Any]]]:
        """
        Evaluates a batch of mixed decision primitives concurrently over a single state
        in one forward pass ($O(1)$ state compute). Supports state deltas via pack_delta
        and continuous feature grounding via latent_tensors.

        Args:
            state: Any structured state object (dict, list, str, JSON, or PackedRhenSequence).
            questions: List of Noul, Choice, JointChoice, Score, MultiChoice, Range, Extract, Cascade, or raw tuples.
            delta_state: Optional delta state object for incremental state evaluation.
            is_delta: Boolean flag indicating if state represents a delta against base_state.
            latent_tensors: Optional dictionary of continuous feature tensors to ground into latent slots.
            **kwargs: Optional additional packaging arguments (e.g. base_state).

        Returns:
            List of typed results, including JointChoiceResult for joint categorical questions.
        """
        if any(isinstance(question, JointChoice) for question in questions):
            from .joint_choice import evaluate_joint_choices

            return evaluate_joint_choices(
                self.evaluate, state, questions, delta_state=delta_state, is_delta=is_delta,
                latent_tensors=latent_tensors, effort=effort, num_loops=num_loops, **kwargs,
            )

        # Cascades are flattened into the parent batch: their stages are ordinary
        # branches of this one forward (static stages never see each other's output).
        leaves, plan = _flatten_questions(questions)
        tuples = [q if kind == "raw" else q.to_tuple() for kind, q in leaves]
        # Validate before any model work.
        resolved_loops = self._resolve_effort_loops(effort=effort, num_loops=num_loops)

        packer = getattr(self, "packer", None) or get_rhen_packer(self.tokenizer)

        if isinstance(state, PackedRhenSequence):
            _check_packed_matches(state, tuples)

        with self._inference_lock():
            # Support state deltas and continuous latent grounding
            packed_input = None
            if isinstance(state, PackedRhenSequence):
                packed_input = state
            elif delta_state is not None and packer is not None:
                packed_input = packer.pack_delta(
                    base_state=state,
                    delta_state=delta_state,
                    questions=tuples,
                    device=self.device,
                    latent_tensors=latent_tensors,
                )
            elif is_delta and packer is not None:
                base_state = kwargs.get("base_state", "")
                packed_input = packer.pack_delta(
                    base_state=base_state,
                    delta_state=state,
                    questions=tuples,
                    device=self.device,
                    latent_tensors=latent_tensors,
                )
            elif packer is not None and (
                latent_tensors is not None
                or not isinstance(state, str)
                or getattr(packer, "isolate_branch_options", False)
                or hasattr(self.model, "forward_rhen")
            ):
                packed_input = packer.pack(
                    state=state,
                    questions_and_options=tuples,
                    latent_tensors=latent_tensors,
                    device=self.device,
                )
            else:
                packed_input = state

            # Errors from the model or packer propagate: there is no retry with altered questions.
            eval_kwargs: Dict[str, Any] = {
                "packed_or_state": packed_input,
                "questions_and_options": tuples,
                "tokenizer": self.tokenizer,
            }
            if resolved_loops is not None:
                try:
                    sig = inspect.signature(self.model.evaluate_rhen)
                    params = sig.parameters
                    if "num_loops" in params or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                    ):
                        eval_kwargs["num_loops"] = resolved_loops
                except (TypeError, ValueError):
                    eval_kwargs["num_loops"] = resolved_loops

            raw_results = self.model.evaluate_rhen(**eval_kwargs)

        if isinstance(raw_results, dict):
            raw_results = [raw_results]
        raw_results = list(raw_results)
        if len(raw_results) != len(leaves):
            raise ValueError(
                f"the model returned {len(raw_results)} branch results for {len(leaves)} questions"
            )

        ctx = self._result_context(state)
        leaf_results = [
            _build_result(kind, q_obj, raw_res, ctx) for (kind, q_obj), raw_res in zip(leaves, raw_results)
        ]
        return [_assemble_plan(entry, leaf_results) for entry in plan]

    def _evaluate_cascade(
        self,
        cascade: Cascade,
        state: Any,
        delta_state: Optional[Any] = None,
        is_delta: bool = False,
        latent_tensors: Optional[Dict[str, Any]] = None,
        effort: Optional[str] = None,
        num_loops: Optional[int] = None,
        **kwargs: Any,
    ) -> CascadeResult:
        """
        Evaluates a static cascade: every stage is a branch of one batched forward,
        with the caller's ``effort`` / ``num_loops``. Stages see the state only, not
        each other's answers, so batching gives the same numbers as one call per
        stage. Use :meth:`cascade` with callable stages for conditional chains.
        """
        return self.evaluate(
            state, [cascade], delta_state=delta_state, is_delta=is_delta,
            latent_tensors=latent_tensors, effort=effort, num_loops=num_loops, **kwargs,
        )[0]

    def cascade(
        self,
        state: Any,
        stages: Union[
            List[Callable[[Dict[str, Any]], Union[Noul, Choice, Score, MultiChoice, Range, Extract]]],
            List[Union[Noul, Choice, Score, MultiChoice, Range, Extract]],
            Cascade,
        ],
        effort: Optional[str] = None,
        num_loops: Optional[int] = None,
    ) -> Union[List[Union[NoulResult, ChoiceResult, ScoreResult, MultiChoiceResult, RangeResult, ExtractResult]], CascadeResult]:
        """
        Executes a multi-stage decision cascade.

        Static stages (primitives or a :class:`Cascade`) run as one batched forward.
        Callable stages are functions of the context so far, so they run one
        forward each, in order.

        Args:
            state: Any structured state object.
            stages: Either callable stages (functions of context) or explicit primitive list.
            effort: Optional effort level for every stage.
            num_loops: Optional recurrent loop budget for every stage.

        Returns:
            List of typed results for callable stages, or CascadeResult for explicit list.

        Raises:
            ValueError: no stages.
        """
        if isinstance(stages, Cascade):
            return self._evaluate_cascade(stages, state, effort=effort, num_loops=num_loops)

        stages = list(stages)
        if not stages:
            raise ValueError("cascade requires at least one stage")

        if callable(stages[0]):
            context: Dict[str, Any] = {}
            stage_results = []
            for stage_fn in stages:
                question = stage_fn(context)
                res = self.evaluate(state, [question], effort=effort, num_loops=num_loops)[0]
                stage_results.append(res)
                key, value = _stage_context_value(res)
                if key is not None:
                    context[key] = value
            return stage_results

        return self._evaluate_cascade(Cascade(stages=stages), state, effort=effort, num_loops=num_loops)


class AdvancedRhenEngine(RhenEngine):
    """RhenEngine with OOD-calibrated latent search and speculative / schema operations."""

    def __init__(self, config=None, model=None, tokenizer=None, device=None, effort: Optional[str] = None):
        if isinstance(config, torch.nn.Module):
            if model is not None and tokenizer is None:
                tokenizer = model
            model = config
            config = getattr(model, 'config', None)
        elif config is not None:
            if model is None:
                try:
                    from rhen.model import EOSModel
                except ImportError:
                    from model import EOSModel
                model = EOSModel(config)
        elif model is None:
            try:
                from rhen.config import EOSConfig
                from rhen.model import EOSModel
            except ImportError:
                from config import EOSConfig
                from model import EOSModel
            config = EOSConfig.from_effort(effort) if effort is not None else EOSConfig()
            model = EOSModel(config)
        super().__init__(config=config, model=model, tokenizer=tokenizer, device=device, effort=effort)
        self.config = config

    def simulate_latent_outcomes(
        self,
        state: Any,
        question: str,
        options: List[str],
        horizon: int = 2,
    ) -> LatentRolloutResult:
        """Calibrated-choice horizon projection (see ``RhenEngine.simulate_latent_outcomes``)."""
        return super().simulate_latent_outcomes(
            state=state,
            question=question,
            options=options,
            horizon=horizon,
        )

    def latent_search(
        self,
        state: Any,
        root_question: Any,
        candidate_branches: Sequence[Union[str, int]],
        beam_width: int = 3,
        max_depth: int = 3,
        transition_operator: Optional[Callable] = None,
        prospective_value_head: Optional[Callable] = None,
        prm_scorer: Optional[Callable] = None,
        conformal_alpha: float = 0.05,
        **kwargs: Any,
    ) -> LatentSearchResult:
        """Latent search with an OOD-calibrated budget.

        A state whose explicit free energy exceeds the OOD threshold is treated as
        off-manifold and gets a wider and deeper search (at least beam 4, depth 4).
        Otherwise, or when the model gives no explicit energy, the caller's budget
        is used unchanged.
        """
        calibrated_beam = beam_width
        calibrated_depth = max_depth
        state_repr = None
        have_forward = False

        if self.ood_detector is not None:
            # Use only the model's explicit energy (from its raw scores). Energy derived from
            # the normalized choice probabilities would be identically 0 and never fire.
            energy = None
            if not isinstance(state, torch.Tensor) and hasattr(self.model, "forward_rhen"):
                # One forward gives both the latent state and the branch's energy.
                state_repr, details = self._latent_state_details(state, root_question, candidate_branches)
                have_forward = True
                if details is not None:
                    _, energy = self._extract_conformal_and_energy(
                        details, scores=details.get("scores"), temperature=float(details.get("temperature", 1.0))
                    )
            else:
                choice_res = self.choice(state, str(root_question), [str(c) for c in candidate_branches])
                energy = choice_res.free_energy
            if energy is not None and energy > getattr(self.ood_detector, "ood_threshold", 4.5):
                calibrated_beam = max(beam_width, 4)
                calibrated_depth = max(max_depth, 4)

        if have_forward:
            return self._latent_search_from_repr(
                state, root_question, candidate_branches, state_repr,
                beam_width=calibrated_beam, max_depth=calibrated_depth,
                transition_operator=transition_operator, prospective_value_head=prospective_value_head,
                prm_scorer=prm_scorer, conformal_alpha=conformal_alpha,
            )
        return super().latent_search(
            state=state,
            root_question=root_question,
            candidate_branches=candidate_branches,
            beam_width=calibrated_beam,
            max_depth=calibrated_depth,
            transition_operator=transition_operator,
            prospective_value_head=prospective_value_head,
            prm_scorer=prm_scorer,
            conformal_alpha=conformal_alpha,
            **kwargs,
        )

    def speculative_cascade(
        self,
        state: Any,
        root_question: Any,
        speculative_branches: Dict[int, List[Any]],
        latent_tensors: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Expose speculative_cascade for O(1) multi-path tree execution."""
        return super().speculative_cascade(
            state=state,
            root_question=root_question,
            speculative_branches=speculative_branches,
            latent_tensors=latent_tensors,
            **kwargs,
        )

    def dynamic_schema_mutation(
        self,
        state: Any = None,
        question: Optional[Any] = None,
        mutation: Optional[SchemaMutation] = None,
        latent_tensors: Optional[Dict[str, Any]] = None,
        state_or_result: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Executes the dynamic schema mutation carried by a decision, or predicted for a question:

        - ``spawn_child``: expands the decision tree. Requires explicit
          ``speculative_branches``, and ``root_options`` when the question is a string.
        - ``switch_primitive``: re-evaluates the question as another primitive.
        - ``route_tool``: reports the tool route for action-card staging.
        - ``terminate``: halts further cascade progression.
        - ``noop``: no structural change.
        - ``refine`` / ``verify`` / ``escalate``: named by the schema, reported back
          with ``status='not_executed'`` for the caller to act on.

        With no schema mutation available, returns ``action='none'`` and
        ``status='no_mutation'``. No default mutation or option set is invented.
        """
        target = state if state is not None else state_or_result
        if question is None:
            # Called with a single typed result (ChoiceResult, NoulResult, etc.): the
            # result's own schema mutation is the evidence. The state is not recoverable
            # from a result, so it must be passed explicitly for actions that re-evaluate.
            if mutation is None:
                mutation = getattr(target, "schema_mutation", None)
            question = getattr(target, "question", None) or getattr(target, "proposition", None)
            state = kwargs.get("state")
        else:
            state = target
            if mutation is None:
                eval_q = Noul(proposition=question) if isinstance(question, str) else question
                res = self.evaluate(state, [eval_q], latent_tensors=latent_tensors, **kwargs)[0]
                mutation = getattr(res, "schema_mutation", None)

        if mutation is None:
            return {"action": "none", "mutation": None, "status": "no_mutation"}
        if mutation.mutation_type not in SCHEMA_MUTATION_TYPES:
            raise ValueError(f"unknown schema mutation type {mutation.mutation_type!r}")

        mut_type = mutation.mutation_type
        if mut_type in ("spawn_child", "switch_primitive") and (state is None or question is None):
            raise ValueError(f"{mut_type} re-evaluates a decision: pass the state and the question explicitly")

        if mut_type == "spawn_child":
            child_branches = kwargs.get("speculative_branches")
            if not child_branches:
                raise ValueError("spawn_child requires explicit speculative_branches")
            if isinstance(question, str):
                root_options = kwargs.get("root_options")
                if not root_options:
                    raise ValueError("spawn_child on a string question requires root_options (or pass a Choice)")
                root_q = Choice(question=question, options=[str(o) for o in root_options])
            else:
                root_q = question
            cascade_res = self.speculative_cascade(
                state=state,
                root_question=root_q,
                speculative_branches=child_branches,
                latent_tensors=latent_tensors,
            )
            return {
                "action": "spawn_child",
                "mutation": mutation,
                "result": cascade_res,
            }
        if mut_type == "switch_primitive":
            target_prim = (mutation.metadata or {}).get("target_primitive", "choice")
            if target_prim == "choice" and isinstance(question, Noul):
                new_q = Choice(question=question.proposition, options=["Yes", "No", "Uncertain"])
            elif target_prim == "noul" and isinstance(question, Choice):
                new_q = Noul(proposition=question.question)
            elif isinstance(question, str):
                new_q = Choice(question=question, options=["Yes", "No"]) if target_prim == "choice" else Noul(proposition=question)
            else:
                new_q = question
            new_res = self.evaluate(state, [new_q], latent_tensors=latent_tensors, **kwargs)[0]
            return {
                "action": "switch_primitive",
                "mutation": mutation,
                "switched_question": new_q,
                "result": new_res,
            }
        if mut_type == "route_tool":
            return {
                "action": "route_tool",
                "mutation": mutation,
                "route_target": (mutation.metadata or {}).get("tool", "ActionCardStaging"),
            }
        if mut_type == "terminate":
            return {
                "action": "terminate",
                "mutation": mutation,
                "status": "terminated",
            }
        if mut_type == "noop":
            return {"action": "none", "mutation": mutation, "status": "noop"}
        # refine / verify / escalate: returned for the caller; nothing is executed here.
        return {"action": mut_type, "mutation": mutation, "status": "not_executed"}

    apply_schema_mutation = dynamic_schema_mutation
    mutate_schema = dynamic_schema_mutation


RhenEngine.decide = RhenEngine.evaluate


# --------------------------------------------------------------------------------------
# Top-Level Ergonomic API (rhen.decide & rhen.evaluate)
# --------------------------------------------------------------------------------------

_DEFAULT_ENGINE: Optional[RhenEngine] = None
_DEFAULT_ENGINE_LOCK = threading.Lock()


class RhenAbstentionError(RuntimeError):
    """Raised when on_abstain='raise' and a decision is abstained or requires clarification."""
    def __init__(self, message: str, verdict: Optional[AbstentionVerdict] = None, result: Optional[Any] = None):
        super().__init__(message)
        self.verdict = verdict
        self.result = result


def get_default_engine() -> RhenEngine:
    """Return process-level cached default RhenEngine instance."""
    global _DEFAULT_ENGINE
    engine = _DEFAULT_ENGINE
    if engine is None:
        # Double-checked: concurrent first calls build exactly one engine (a full model).
        with _DEFAULT_ENGINE_LOCK:
            engine = _DEFAULT_ENGINE
            if engine is None:
                engine = RhenEngine()
                _DEFAULT_ENGINE = engine
    return engine


def reset_default_engine() -> None:
    """Reset the process-level cached default RhenEngine instance."""
    global _DEFAULT_ENGINE
    with _DEFAULT_ENGINE_LOCK:
        _DEFAULT_ENGINE = None


def _is_raw_question(q: Any) -> bool:
    """Whether ``q`` is one raw ``(question, options, ...)`` tuple."""
    return (
        isinstance(q, tuple)
        and len(q) >= 2
        and isinstance(q[0], str)
        and (isinstance(q[1], (list, tuple)) or isinstance(q[1], str))
    )


def _raw_multichoice_threshold(question: Any) -> Optional[float]:
    """The selection threshold of a raw ``(q, opts, "multichoice", meta)`` tuple, else None."""
    if not isinstance(question, tuple) or len(question) < 3:
        return None
    meta: Any = None
    if isinstance(question[2], Mapping):
        meta = question[2]
        kind = meta.get("primitive_type", meta.get("type"))
    else:
        kind = question[2]
        meta = question[3] if len(question) >= 4 else None
    if not isinstance(kind, str) or kind.strip().lower() != "multichoice":
        return None
    return float(meta.get("threshold", 0.5)) if isinstance(meta, Mapping) else 0.5


def _raw_result_verdict(res: Dict[str, Any], eng: Any, question: Any = None) -> AbstentionVerdict:
    """Verdict for a raw-tuple result, which is the model's plain dict.

    A raw multichoice tuple has independent labels, so it is judged by each
    label's distance to its threshold, as a typed ``MultiChoice`` is.
    """
    probs = res.get("probabilities")
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().reshape(-1).tolist()
    conf_set, energy = res.get("conformal_set"), res.get("free_energy")
    if probs is not None and hasattr(eng, "_extract_conformal_and_energy"):
        conf_set, energy = eng._extract_conformal_and_energy(
            res, probabilities=probs, scores=res.get("scores"),
            temperature=float(res.get("temperature", 1.0)),
        )
    threshold = _raw_multichoice_threshold(question)
    if threshold is not None:
        return eng.abstention_verdict(
            probabilities=probs, free_energy=energy, conformal_set=conf_set,
            margin_mode="threshold", threshold=threshold,
        )
    return eng.abstention_verdict(probabilities=probs, free_energy=energy, conformal_set=conf_set)


def decide(
    state: Any,
    questions: Union[Any, List[Any]],
    on_abstain: str = "return",
    engine: Optional[RhenEngine] = None,
    effort: Optional[str] = None,
    num_loops: Optional[int] = None,
    **kwargs: Any,
) -> Any:
    """
    High-level ergonomic entrypoint for non-autoregressive decision making with Rhen.

    Args:
        state: Structured state (dict, list, JSON string, or raw text). Automatically
               converted to formatted state representation via ContextBuilder.from_data.
        questions: Single decision primitive (e.g. Choice, Noul, Score) or list of primitives.
        on_abstain: Handling policy when an abstention occurs:
                    - 'return': Return the result object as normal (default).
                    - 'raise': Raise RhenAbstentionError if decision is abstained.
                    - 'verdict': Return the AbstentionVerdict object on abstention.
        engine: Optional explicit RhenEngine instance. If None, uses process-level cached default engine.
        **kwargs: Additional parameters passed to engine.evaluate.

    Returns:
        A single result object if a single question was provided, or a list of results if a list was provided.
    """
    if _is_raw_question(questions):
        # ("question", ["a", "b"]) is one raw question, not a list of two items.
        single_input = True
        q_list = [questions]
    elif isinstance(questions, (list, tuple)):
        single_input = False
        q_list = list(questions)
    else:
        single_input = True
        q_list = [questions]

    # Validate upfront
    for q in q_list:
        if isinstance(q, Choice):
            if not q.options or len(q.options) == 0:
                raise ValueError("Choice requires at least one option")
        elif isinstance(q, MultiChoice):
            if not q.options or len(q.options) == 0:
                raise ValueError("Choice requires at least one option")
        elif isinstance(q, tuple) and len(q) >= 2 and isinstance(q[1], (list, tuple)):
            if len(q[1]) == 0:
                raise ValueError("Choice requires at least one option")

    if on_abstain not in ("return", "raise", "verdict"):
        raise ValueError(f"Invalid on_abstain parameter: {on_abstain!r}. Must be 'return', 'raise', or 'verdict'")

    # State normalization via ContextBuilder
    try:
        from rhen.context_builder import ContextBuilder
    except ImportError:
        from context_builder import ContextBuilder

    has_joint = any(isinstance(question, JointChoice) for question in q_list)
    if isinstance(state, (dict, list)):
        normalized_state = ContextBuilder.from_data(state).build_state_string()
    elif isinstance(state, str) and not isinstance(state, PackedRhenSequence):
        stripped = state.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
            try:
                json.loads(stripped)
                normalized_state = ContextBuilder.from_data(state).build_state_string()
            except Exception:
                normalized_state = state
        else:
            normalized_state = state
    else:
        normalized_state = state

    eng = engine if engine is not None else get_default_engine()
    if has_joint and normalized_state is not state:
        # JointChoice reads its sources from the original structured state, but every
        # branch (joint or not) must see the same normalized state text as it would
        # without a JointChoice in the request.
        from .joint_choice import evaluate_joint_choices

        results = evaluate_joint_choices(
            lambda _state, expanded, **kw: eng.evaluate(normalized_state, expanded, **kw),
            state, q_list, effort=effort, num_loops=num_loops, **kwargs,
        )
    else:
        results = eng.evaluate(normalized_state, q_list, effort=effort, num_loops=num_loops, **kwargs)

    processed = []
    for idx, res in enumerate(results):
        if on_abstain == "return":
            processed.append(res)
            continue
        if isinstance(res, dict):
            v = _raw_result_verdict(res, eng, q_list[idx] if idx < len(q_list) else None)
            is_abstained = v.should_abstain
        else:
            v = getattr(res, "abstention_verdict", None)
            is_abstained = getattr(res, "should_abstain", False)
        if is_abstained:
            if on_abstain == "raise":
                reasons = v.reasons if v and v.reasons else ["Decision abstained by selective gate"]
                raise RhenAbstentionError(f"Decision abstained: {reasons}", verdict=v, result=res)
            if v is None:
                probs = (
                    getattr(res, "probabilities", None)
                    or getattr(res, "raw_probabilities", None)
                    or getattr(res, "level_probabilities", None)
                )
                v = eng.abstention_verdict(
                    probabilities=probs,
                    free_energy=getattr(res, "free_energy", None),
                    conformal_set=getattr(res, "conformal_set", None),
                )
            processed.append(v)
            continue
        processed.append(res)

    if single_input:
        return processed[0]
    return processed


evaluate = decide



