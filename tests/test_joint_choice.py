"""Regression coverage for packed comparison and source-aware dispositions."""

import json

import pytest
import torch

from cli.decide import run
from rhen.research.data import DecisionExample, DecisionQuestion
from rhen.research.evaluate import joint_choice_report
from rhen import ABSTAIN, ANSWER, NEED_CLARIFICATION, JointChoice, JointChoiceResult, Noul, RhenEngine, decide


class ScriptedModel(torch.nn.Module):
    def __init__(self, panels, support=0.9, energy=0.0, choice_energy=0.0):
        super().__init__()
        self.panels = panels
        self.support = support
        self.energy = energy
        self.choice_energy = choice_energy
        self.calls = []

    def evaluate_rhen(self, packed_or_state, questions_and_options, tokenizer, num_loops=None):
        self.calls.append((questions_and_options, num_loops))
        results = []
        for question, options in questions_and_options:
            if options == ["Yes", "No"]:
                probabilities = [self.support, 1 - self.support]
            else:
                mapping = self.panels[tuple(options)]
                probabilities = [mapping[option] for option in options]
            winner = max(range(len(options)), key=probabilities.__getitem__)
            results.append({
                "chosen_option": options[winner],
                "chosen_index": winner,
                "probabilities": probabilities,
                "confidence": probabilities[winner],
                "temperature": 1.0,
                "free_energy": self.energy if "Based only on the quoted source" in question else self.choice_energy,
            })
        return results


def _engine(original=0.85, reverse=0.75, **kwargs):
    model = ScriptedModel({
        ("Ship", "Wait"): {"Ship": original, "Wait": 1 - original},
        ("Wait", "Ship"): {"Ship": reverse, "Wait": 1 - reverse},
    }, **kwargs)
    return RhenEngine(model=model, device=torch.device("cpu")), model


def _question(**kwargs):
    return JointChoice("What is the next step?", ["Ship", "Wait"], **kwargs)


def test_joint_choice_scores_mixed_primitives_in_one_call_and_round_trips():
    engine, model = _engine()
    state = {"sources": {"inventory": "Three units are available."}}
    joint = _question(requirements={"Ship": {"inventory": "There are units available."}})
    ordinary, result = decide(state, [Noul("Is inventory recorded?"), joint], engine=engine, num_loops=2)

    assert ordinary.p_true == pytest.approx(0.9)
    assert len(model.calls) == 1
    branches, loop_count = model.calls[0]
    assert loop_count == 2
    assert [options for _, options in branches] == [["Yes", "No"], ["Ship", "Wait"], ["Wait", "Ship"], ["Yes", "No"]]
    assert "Three units are available." in branches[-1][0]
    assert result.should_answer and result.abstention_verdict.decision == ANSWER
    assert result.choice_label == "Ship" and result.choice_index == 0
    assert result.confidence == pytest.approx(0.8)
    assert result.margin == pytest.approx(0.6)
    assert result.order_tv == pytest.approx(0.1)
    assert 1 < result.decision_perplexity < 2
    assert result.source_checks["Ship"][0]["status"] == "supported"
    assert JointChoiceResult.from_json(result.to_json()) == result


def test_reversing_caller_options_preserves_the_aggregate_and_remaps_index():
    engine, _ = _engine()
    state = '{"sources": {"inventory": "Three units are available."}}'
    requirements = {"Ship": {"inventory": "There are units available."}}
    forward = engine.joint_choice(state, _question(requirements=requirements))
    backwards = engine.joint_choice(state, JointChoice("What is the next step?", ["Wait", "Ship"], requirements))
    assert forward.probabilities == backwards.probabilities
    assert forward.order_tv == backwards.order_tv
    assert forward.source_checks == backwards.source_checks
    assert forward.choice_label == backwards.choice_label == "Ship"
    assert (forward.choice_index, backwards.choice_index) == (0, 1)
    assert forward.should_answer and backwards.should_answer


@pytest.mark.parametrize(
    ("original", "reverse", "expected_reason"),
    [(0.90, 0.40, "consistent across"), (0.95, 0.65, "variation"), (0.53, 0.52, "margin")],
)
def test_joint_choice_requests_clarification_for_unstable_rankings(original, reverse, expected_reason):
    engine, _ = _engine(original, reverse)
    result = engine.joint_choice("Stock update", _question())
    assert result.abstention_verdict.decision == NEED_CLARIFICATION
    assert any(expected_reason in reason for reason in result.abstention_verdict.reasons)


def test_model_abstention_takes_priority_over_strong_panel_agreement():
    engine, _ = _engine(choice_energy=100.0)
    result = engine.joint_choice("Stock update", _question())
    assert result.abstention_verdict.decision == ABSTAIN
    assert any("free_energy" in reason for reason in result.abstention_verdict.reasons)


@pytest.mark.parametrize(
    ("source_text", "support", "energy", "status", "verdict"),
    [
        ("No units in stock.", 0.20, 0.0, "unsupported", ABSTAIN),
        ("Inventory was unclear.", 0.55, 0.0, "uncertain", NEED_CLARIFICATION),
        ("Inventory report.", 0.99, 100.0, "uncertain", NEED_CLARIFICATION),
        ("", 0.90, 0.0, "missing", NEED_CLARIFICATION),
    ],
)
def test_source_checks_withhold_candidate_when_support_is_unavailable(source_text, support, energy, status, verdict):
    engine, _ = _engine(support=support, energy=energy)
    question = _question(requirements={"Ship": {"inventory": "There are units available."}})
    result = engine.joint_choice({"sources": {"inventory": source_text}}, question)
    assert result.choice_label == "Ship"
    assert result.source_checks["Ship"][0]["status"] == status
    assert result.abstention_verdict.decision == verdict


def test_cli_json_preserves_joint_clarification_and_source_diagnostics(monkeypatch, capsys):
    engine, _ = _engine()
    monkeypatch.setattr("cli.decide.initialize_engine", lambda args: engine)
    question = {
        "type": "joint_choice", "question": "Next step?", "options": ["Ship", "Wait"],
        "requirements": {"Ship": {"inventory": "There are units available."}},
    }
    assert run(["--state", '{"sources": {}}', "--questions-json", json.dumps([question]), "--no-abstain-check"]) == 0
    result = json.loads(capsys.readouterr().out)["results"][0]
    assert result["primitive"] == "joint_choice"
    assert result["source_checks"]["Ship"][0]["status"] == "missing"
    assert result["abstention"]["action"] == NEED_CLARIFICATION


def test_invalid_candidates_and_model_probabilities_fail_closed():
    with pytest.raises(ValueError, match="unique"):
        JointChoice("Next step?", ["Ship", "Ship"])
    engine, _ = _engine(original=float("nan"))
    with pytest.raises(ValueError, match="finite categorical"):
        engine.joint_choice("Stock update", _question())



def test_balanced_orderings_find_a_flip_that_reverse_misses():
    a, b, c = "Hold", "Ship", "Review"
    options = [a, b, c]
    # Ship stays in the middle when reversed. A position-sensitive head favors
    # it in those two panels, but disagrees when it moves out of the middle.
    model = ScriptedModel({
        (a, b, c): {a: 0.10, b: 0.80, c: 0.10},
        (c, b, a): {a: 0.10, b: 0.80, c: 0.10},
        (b, a, c): {a: 0.65, b: 0.25, c: 0.10},
        (a, c, b): {a: 0.15, b: 0.25, c: 0.60},
    })
    engine = RhenEngine(model=model, device=torch.device("cpu"))
    standard = engine.joint_choice("Stock update", JointChoice("Next step?", options))
    balanced = engine.joint_choice("Stock update", JointChoice("Next step?", options, order_strategy="balanced"))
    reordered = engine.joint_choice(
        "Stock update", JointChoice("Next step?", [c, a, b], order_strategy="balanced"),
    )
    assert standard.should_answer
    assert balanced.abstention_verdict.decision == NEED_CLARIFICATION
    assert balanced.probabilities == reordered.probabilities
    assert balanced.option_orders == reordered.option_orders
    assert all({order[position] for order in balanced.option_orders} == set(options) for position in range(3))
    assert balanced.worst_panel_margin < 0
    assert balanced.order_tv == pytest.approx(0.55)
    assert all(len(panels) == expected for (panels, _), expected in zip(model.calls, (2, 3, 3)))


@pytest.mark.parametrize(
    ("threshold", "reason"),
    [({"min_panel_margin": 0.20}, "Weakest panel margin"),
     ({"min_panel_probability": 0.65}, "Weakest panel probability")],
)
def test_worst_panel_threshold_is_applied_even_when_the_average_passes(threshold, reason):
    engine, _ = _engine(original=0.78, reverse=0.58)
    result = engine.joint_choice("Stock update", _question(**threshold))
    assert result.confidence == pytest.approx(0.68)
    assert result.worst_panel_probability == pytest.approx(0.58)
    assert result.worst_panel_margin == pytest.approx(0.16)
    assert result.abstention_verdict.decision == NEED_CLARIFICATION
    assert any(reason in item for item in result.abstention_verdict.reasons)


def test_choice_comparison_distinguishes_labeled_accuracy_from_placeholder_answers():
    engine, _ = _engine(original=0.90, reverse=0.40)
    question = DecisionQuestion("Next step?", ["Ship", "Wait"], "choice", 0)
    ood = DecisionQuestion("Next step?", ["Ship", "Wait"], "choice", 1, {"label_is_placeholder": True})
    invalid = DecisionQuestion("Next step?", ["Wait"], "choice", 0)
    report = joint_choice_report(engine, {
        "test": [DecisionExample("Stock update", [question, invalid])],
        "test_ood": [DecisionExample("Unrelated question", [ood])],
    })
    test = report["splits"]["test"]
    assert test["ineligible_choice_questions"] == 1
    assert test["choice"]["accuracy_when_answered"] == 1.0
    assert test["joint_choice"]["proposal_accuracy"] == 1.0
    assert test["joint_choice"]["labeled_coverage"] == 0.0
    assert test["joint_choice"]["accuracy_when_answered"] is None
    outside = report["splits"]["test_ood"]
    assert outside["choice"]["proposal_accuracy"] is None
    assert outside["choice"]["unlabeled_answer_rate"] == 1.0
    assert outside["joint_choice"]["unlabeled_answer_rate"] == 0.0
