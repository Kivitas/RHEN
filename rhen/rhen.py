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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import inspect
import json
import logging
import numbers
import sys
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

# The engine's building blocks live in their own modules; every name is re-exported
# here, so ``from rhen.rhen import X`` and ``rhen.rhen.X`` keep working. None of
# these modules imports ``rhen.rhen``.
from .abstention import (  # noqa: F401  (re-exported)
    ABSTAIN,
    ANSWER,
    NEED_CLARIFICATION,
    _JSON_TO_NONFINITE,
    _NONFINITE_TO_JSON,
    AbstentionVerdict,
    GeometricAbstentionGate,
    _affine_min_norm_weights,
    _is_numeric_field,
    _json_safe,
    _leaf_value_types,
    _min_norm_point,
    _restore_nonfinite,
    _restore_nonfinite_fields,
    _strict_json_dumps,
)
from .primitives import (  # noqa: F401  (re-exported)
    SCHEMA_MUTATION_TYPES,
    Cascade,
    CascadeResult,
    Choice,
    ChoiceResult,
    Extract,
    ExtractResult,
    JointChoice,
    JointChoiceResult,
    LatentRolloutResult,
    LatentSearchResult,
    MultiChoice,
    MultiChoiceResult,
    Noul,
    NoulResult,
    Range,
    RangeResult,
    ResultBase,
    SchemaMutation,
    Score,
    ScoreResult,
    _require_unique_options,
    _robust_serialize_value,
    _stable_seed,
)
from .latent_search import LatentSearchEngine  # noqa: F401  (re-exported)
from .result_builders import (  # noqa: F401  (re-exported)
    _LEAF_PRIMITIVES,
    _RESULT_BUILDERS,
    _assemble_cascade_result,
    _assemble_plan,
    _build_choice_result,
    _build_extract_result,
    _build_multichoice_result,
    _build_noul_result,
    _build_range_result,
    _build_result,
    _build_score_result,
    _check_packed_matches,
    _conformal_and_energy,
    _flatten_questions,
    _forced_abstain,
    _primitive_from_branch,
    _primitive_kind,
    _raw_probabilities,
    _raw_temperature,
    _ResultContext,
    _schema_mutation_from_raw,
    _stage_context_value,
)
from .latent_ops import LatentOpsMixin  # noqa: F401  (re-exported)
from . import abstention as _abstention_mod
from . import latent_ops as _latent_ops_mod
from . import latent_search as _latent_search_mod
from . import primitives as _primitives_mod
from . import result_builders as _result_builders_mod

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


class RhenEngine(LatentOpsMixin):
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
    # Hooks used by LatentOpsMixin. They live here so that the module globals they read
    # (get_rhen_packer, PackedRhenSequence, LatentSearchEngine) are rhen.rhen's, and a
    # patch of those names on rhen.rhen keeps reaching the latent operations.
    # ---------------------------------------------------------------------------------

    def _engine_packer(self) -> Any:
        """The engine's packer, or a default one for this tokenizer."""
        return self.packer or get_rhen_packer(self.tokenizer)

    @staticmethod
    def _is_packed_sequence(packed: Any) -> bool:
        return isinstance(packed, PackedRhenSequence)

    @staticmethod
    def _new_latent_search_engine(**kwargs: Any) -> "LatentSearchEngine":
        return LatentSearchEngine(**kwargs)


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
        return _conformal_and_energy(
            self.conformal_engine, self.ood_detector, raw_res,
            probabilities=probabilities, scores=scores, temperature=temperature,
        )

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
        return _schema_mutation_from_raw(raw_res, question_text)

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


# --------------------------------------------------------------------------------------
# Patch forwarding for the names that moved out of this module
# --------------------------------------------------------------------------------------

#: Modules split out of ``rhen.rhen``. Their code reads its own globals.
_SPLIT_MODULES = (
    _abstention_mod,
    _primitives_mod,
    _latent_search_mod,
    _result_builders_mod,
    _latent_ops_mod,
)

_MISSING = object()


class _SplitCompatModule(type(sys.modules[__name__])):
    """Module type of ``rhen.rhen`` that forwards attribute writes to the split modules.

    Before the split every function read its globals from ``rhen.rhen``, so
    ``monkeypatch.setattr(rhen.rhen, "_min_norm_point", fake)`` changed what the
    abstention gate called. Code that moved now reads the globals of its new module.
    Setting (or deleting) a name here therefore also sets (or deletes) it in every
    split module that holds the same object under that name, which keeps such
    patches, and their undo, effective.
    """

    def __setattr__(self, name: str, value: Any) -> None:
        current = self.__dict__.get(name, _MISSING)
        if current is not _MISSING and not name.startswith("__"):
            for mod in _SPLIT_MODULES:
                if mod.__dict__.get(name, _MISSING) is current:
                    setattr(mod, name, value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        current = self.__dict__.get(name, _MISSING)
        if current is not _MISSING and not name.startswith("__"):
            for mod in _SPLIT_MODULES:
                if mod.__dict__.get(name, _MISSING) is current:
                    delattr(mod, name)
        super().__delattr__(name)


sys.modules[__name__].__class__ = _SplitCompatModule
