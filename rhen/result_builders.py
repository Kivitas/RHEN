"""Per-primitive result builders shared by ``RhenEngine.evaluate`` and ``speculative_cascade``.

Split out of :mod:`rhen.rhen`, which still re-exports every name defined here.
"""

import math
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .abstention import ABSTAIN, ANSWER, AbstentionVerdict
from .primitives import (
    SCHEMA_MUTATION_TYPES,
    Cascade,
    CascadeResult,
    Choice,
    ChoiceResult,
    Extract,
    ExtractResult,
    JointChoice,
    MultiChoice,
    MultiChoiceResult,
    Noul,
    NoulResult,
    Range,
    RangeResult,
    SchemaMutation,
    Score,
    ScoreResult,
)

if TYPE_CHECKING:
    from .rhen_packer import PackedRhenSequence


# --------------------------------------------------------------------------------------
# Per-primitive result builders
# --------------------------------------------------------------------------------------
# One builder per primitive turns a raw model branch dict into a typed result with its
# abstention verdict. ``RhenEngine.evaluate`` and ``RhenEngine.speculative_cascade`` both
# use them, so the same branch output always yields the same result and verdict.


def _conformal_and_energy(
    conformal_engine: Any,
    ood_detector: Any,
    raw_res: Dict[str, Any],
    probabilities: Union[List[float], Dict[str, float], None] = None,
    scores: Optional[List[float]] = None,
    temperature: float = 1.0,
) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    """
    Body of ``RhenEngine._extract_conformal_and_energy``: the conformal set and free
    energy from raw branch output, or from ``conformal_engine`` and ``ood_detector``.
    """
    conformal_set = raw_res.get("conformal_set")
    if conformal_set is None and conformal_engine is not None and probabilities is not None:
        conformal_set = conformal_engine.predict_set(probabilities)

    free_energy = raw_res.get("free_energy")
    if free_energy is not None:
        try:
            free_energy = float(free_energy)
        except (ValueError, TypeError):
            free_energy = None
    elif ood_detector is not None:
        # Energy comes only from explicit raw scores or logits. Never from log(probabilities):
        # at temperature 1, logsumexp(log p) = log(sum p) = 0 for normalized p, so that
        # energy carries no information and the OOD detector could never fire.
        # No explicit scores or logits means no energy (None).
        target_scores = scores if scores is not None else raw_res.get("scores")
        if target_scores is None:
            target_scores = raw_res.get("logits")
        if target_scores is not None and len(target_scores) > 0:
            free_energy = float(ood_detector.compute_energy(target_scores, temperature=temperature))
        else:
            free_energy = None

    return conformal_set, free_energy


def _schema_mutation_from_raw(
    raw_res: Union[Dict[str, Any], Any],
    question_text: str = "",
) -> Optional[SchemaMutation]:
    """Body of ``RhenEngine._extract_schema_mutation``: the schema mutation of a raw branch.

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

