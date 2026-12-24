"""Joint categorical decisions with an option-order check and source requirements."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional

from .abstention import ABSTAIN, ANSWER, NEED_CLARIFICATION, AbstentionVerdict
from .primitives import Choice, ChoiceResult, JointChoice, JointChoiceResult, Noul, NoulResult
from .rhen_packer import PackedRhenSequence


@dataclass
class _SourceCheck:
    option: str
    source_id: str
    proposition: str
    branch: Optional[int]


@dataclass
class _JointChoicePlan:
    question: JointChoice
    start: int
    orders: List[List[str]]
    checks: List[_SourceCheck]


def _distribution(result: ChoiceResult, options: List[str]) -> Dict[str, float]:
    if not isinstance(result, ChoiceResult) or set(result.probabilities) != set(options):
        raise ValueError("JointChoice requires model probabilities for every candidate")
    values = {option: float(result.probabilities[option]) for option in options}
    if any(not 0 <= p <= 1 for p in values.values()):
        raise ValueError("JointChoice requires a finite categorical probability distribution")
    total = math.fsum(values.values())
    # Native and adapted heads can return probabilities rounded to bfloat16.
    if not math.isclose(total, 1, abs_tol=0.005):
        raise ValueError("JointChoice probabilities must sum to one")
    return {option: probability / total for option, probability in values.items()}


def _resolve(plan: _JointChoicePlan, results: List[Any]) -> JointChoiceResult:
    q = plan.question
    options = list(q.options)
    panels = results[plan.start:plan.start + len(plan.orders)]
    distributions = [_distribution(result, options) for result in panels]
    probabilities = {
        option: math.fsum(panel[option] for panel in distributions) / len(distributions)
        for option in options
    }
    ranking = sorted(options, key=lambda option: (-probabilities[option], option))
    candidate, runner_up = ranking[:2]
    confidence = probabilities[candidate]
    margin = confidence - probabilities[runner_up]
    worst_probability = min(panel[candidate] for panel in distributions)
    worst_margin = min(
        panel[candidate] - max(p for option, p in panel.items() if option != candidate)
        for panel in distributions
    )
    tv = max(
        math.fsum(abs(left[option] - right[option]) for option in options) / 2
        for left, right in combinations(distributions, 2)
    )
    perplexity = math.exp(-math.fsum(p * math.log(p) for p in probabilities.values() if p > 0))

    hard_reasons: List[str] = []
    clarification_reasons: List[str] = []
    for index, panel in enumerate(panels, start=1):
        label = f"Option ordering {index}"
        verdict = panel.abstention_verdict
        if verdict is None:
            if panel.should_abstain:
                clarification_reasons.append(f"{label} withheld an answer")
        elif verdict.decision == ABSTAIN:
            hard_reasons.append(f"{label} abstained")
            hard_reasons.extend(f"{label}: {reason}" for reason in verdict.reasons)
        elif not verdict.should_answer:
            clarification_reasons.append(f"{label} requested clarification")
    if worst_margin <= 0:
        clarification_reasons.append("Top option is not unique and consistent across all orderings")
    elif worst_margin < q.min_panel_margin:
        clarification_reasons.append(
            f"Weakest panel margin {worst_margin:.3f} is below {q.min_panel_margin:.3f}"
        )
    if worst_probability < q.min_panel_probability:
        clarification_reasons.append(
            f"Weakest panel probability {worst_probability:.3f} is below {q.min_panel_probability:.3f}"
        )
    if tv > q.max_order_tv:
        clarification_reasons.append(f"Option-order variation {tv:.3f} exceeds {q.max_order_tv:.3f}")
    if margin < q.min_margin:
        clarification_reasons.append(f"Top-two margin {margin:.3f} is below {q.min_margin:.3f}")

    source_checks: Dict[str, List[Dict[str, Any]]] = {}
    for check in plan.checks:
        probability = None
        status = "missing"
        if check.branch is not None:
            result = results[check.branch]
            if not isinstance(result, NoulResult) or not 0 <= result.p_true <= 1:
                raise ValueError("JointChoice requires a finite support probability for each source check")
            probability = float(result.p_true)
            if result.should_abstain:
                status = "uncertain"
            elif probability >= q.min_support:
                status = "supported"
            elif probability <= 1.0 - q.min_support + 1e-12:
                status = "unsupported"
            else:
                status = "uncertain"
        source_checks.setdefault(check.option, []).append({
            "source_id": check.source_id,
            "proposition": check.proposition,
            "probability": probability,
            "status": status,
        })
        if check.option == candidate and status != "supported":
            reasons = hard_reasons if status == "unsupported" else clarification_reasons
            reasons.append(f"Source {check.source_id!r} is {status} for {candidate!r}")
    if q.requirements and not source_checks.get(candidate):
        clarification_reasons.append(f"No source requirements supplied for {candidate!r}")

    decision = ABSTAIN if hard_reasons else NEED_CLARIFICATION if clarification_reasons else ANSWER
    return JointChoiceResult(
        question=q.question,
        choice_label=candidate,
        choice_index=options.index(candidate),
        probabilities=probabilities,
        confidence=confidence,
        margin=margin,
        order_tv=tv,
        decision_perplexity=perplexity,
        order_probabilities=distributions,
        option_orders=plan.orders,
        worst_panel_margin=worst_margin,
        worst_panel_probability=worst_probability,
        source_checks=source_checks,
        abstention_verdict=AbstentionVerdict(
            decision, hard_reasons + clarification_reasons, max_probability=confidence,
        ),
    )


def _option_orders(question: JointChoice) -> List[List[str]]:
    if question.order_strategy == "reverse":
        return [list(question.options), list(reversed(question.options))]
    options = sorted(question.options)
    return [options[offset:] + options[:offset] for offset in range(len(options))]


def evaluate_joint_choices(
    evaluate: Callable[..., List[Any]], state: Any, questions: List[Any], **kwargs: Any,
) -> List[Any]:
    """Expand joint questions, score all branches together, and restore request order."""
    if isinstance(state, PackedRhenSequence):
        raise ValueError("JointChoice needs unpacked state to add comparison and source branches")
    if isinstance(state, str) and state.lstrip().startswith("{"):
        try:
            state = json.loads(state)
        except json.JSONDecodeError:
            pass
    sources = state.get("sources", {}) if isinstance(state, Mapping) else {}
    expanded: List[Any] = []
    requests: List[int | _JointChoicePlan] = []
    for question in questions:
        if not isinstance(question, JointChoice):
            requests.append(len(expanded))
            expanded.append(question)
            continue

        orders = _option_orders(question)
        plan = _JointChoicePlan(question, len(expanded), orders, [])
        requests.append(plan)
        expanded.extend(Choice(question.question, order) for order in orders)
        for option, requirements in question.requirements.items():
            for source_id, proposition in requirements.items():
                text = sources.get(source_id) if isinstance(sources, Mapping) else None
                branch = None
                if isinstance(text, str) and text.strip():
                    branch = len(expanded)
                    prompt = (
                        f"Based only on the quoted source, is the following requirement supported for option {json.dumps(option)}? "
                        f"Requirement: {proposition}\nSource {json.dumps(source_id)}: {json.dumps(text, ensure_ascii=False)}"
                    )
                    expanded.append(Noul(prompt))
                plan.checks.append(_SourceCheck(option, source_id, proposition, branch))

    results = evaluate(state, expanded, **kwargs)
    if len(results) != len(expanded):
        raise RuntimeError(f"Expected {len(expanded)} branch results, received {len(results)}")
    return [
        _resolve(request, results) if isinstance(request, _JointChoicePlan) else results[request]
        for request in requests
    ]
