"""Regression tests for the orchestrator audit findings ENG-04, ENG-20 and ENG-21."""

import json

import pytest
import torch

from rhen.config import EOSConfig
from rhen.rhen import Choice, MultiChoice, Noul, Range, Score
from rhen.unified_orchestrator import UnifiedAIOrchestrator


class _FakeModel(torch.nn.Module):
    """Returns one scripted raw result per branch."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def evaluate_rhen(self, packed_or_state=None, questions_and_options=None, **kwargs):
        branches = getattr(packed_or_state, "branches", questions_and_options)
        return [self.fn(branch) for branch in branches]


def _raw(probabilities, **extra):
    best = max(range(len(probabilities)), key=probabilities.__getitem__)
    out = dict(
        probabilities=probabilities,
        confidence=probabilities[best],
        chosen_index=best,
        chosen_option=str(best),
        temperature=1.0,
    )
    out.update(extra)
    return out


def _orchestrator(probabilities, **extra):
    orchestrator = UnifiedAIOrchestrator(EOSConfig.from_effort("low"))
    orchestrator.semantic_engine.model = _FakeModel(lambda branch: _raw(probabilities, **extra))
    return orchestrator


def _ood():
    return _orchestrator([0.99, 0.01], free_energy=50.0, typesafe_confidence=0.98)


# -- ENG-04 -------------------------------------------------------------------

def test_abstained_result_is_staged_withheld_and_cannot_execute():
    orchestrator = _ood()
    result = orchestrator.unified_decide_sync("s", [Choice("q", ["a", "b"])], auto_stage_actions=True)
    card = result["staged_actions"][0]
    certificate = card["decision_certificate"]
    assert certificate["abstained"] is True
    assert certificate["free_energy"] == 50.0
    assert certificate["conformal_set"]["prediction_set"]
    assert [w["card_id"] for w in result["withheld_actions"]] == [card["id"]]
    assert result["withheld_actions"][0]["question_index"] == 0

    ran = []
    executed = orchestrator.execute_action(card["id"], executor_fn=lambda p: ran.append(p))
    assert executed.status == "failed"
    assert not ran


def test_answered_result_is_not_withheld_and_carries_the_conformal_set():
    orchestrator = _orchestrator([0.99, 0.01])
    result = orchestrator.unified_decide_sync("s", [Choice("q", ["a", "b"])], auto_stage_actions=True)
    assert result["withheld_actions"] == []
    certificate = result["staged_actions"][0]["decision_certificate"]
    assert certificate["abstained"] is False
    assert certificate["conformal_set"]["prediction_set"] == ["a"]
    assert certificate["conformal_set"]["calibrated"] is False


def test_wrappers_forward_permissions_approval_and_certificate():
    orchestrator = _orchestrator([0.99, 0.01])
    card = orchestrator.stage_action(
        {"confidence": 0.99}, risk_tier="low", decision_certificate={"abstained": True}
    )
    assert card.decision_certificate["abstained"] is True

    card = orchestrator.stage_action({"confidence": 0.99}, risk_tier="low")
    with pytest.raises(PermissionError):
        orchestrator.execute_action(card.id, require_approval=True)
    assert orchestrator.execute_action(card.id, granted_permissions=[]).status == "failed"


# -- ENG-20 -------------------------------------------------------------------

@pytest.mark.parametrize("label", ["Yes", "yes", True])
def test_noul_feedback_labels_are_normalised(label):
    orchestrator = _orchestrator([0.99, 0.01])
    update = orchestrator.unified_decide_sync("s", [Noul("q")], feedback_label=label)["adaptive_conformal_update"]
    assert update["covered"] is True


def test_index_feedback_label_maps_to_the_option():
    orchestrator = _orchestrator([0.99, 0.01])
    for index, covered in ((0, True), (1, False)):
        out = orchestrator.unified_decide_sync("s", [Choice("q", ["a", "b"])], feedback_label=index)
        assert out["adaptive_conformal_update"]["covered"] is covered


def test_empty_adaptive_set_is_a_miss():
    orchestrator = _orchestrator([0.5, 0.5], conformal_set={"prediction_set": [], "set_size": 0, "is_empty": True})
    orchestrator.adaptive_conformal.quantile_threshold = 0.1  # nothing reaches p >= 0.9
    out = orchestrator.unified_decide_sync("s", [Choice("q", ["a", "b"])], feedback_label="b")
    update = out["adaptive_conformal_update"]
    assert update["prediction_set"] == []
    assert update["covered"] is False


def test_adaptive_loop_is_closed():
    orchestrator = _orchestrator([0.6, 0.36, 0.04])
    question = Choice("q", ["a", "b", "c"])
    update = None
    for _ in range(150):
        update = orchestrator.unified_decide_sync("s", [question], feedback_label="c")["adaptive_conformal_update"]
        if update["covered"]:
            break
    assert update["covered"] is True
    assert "c" in update["prediction_set"]


@pytest.mark.parametrize("question,label", [
    (Choice("q", ["a", "b"]), "zzz"),
    (Choice("q", ["a", "b"]), 2),
    (Choice("q", ["a", "b"]), True),
    (Noul("q"), 0),
])
def test_invalid_feedback_label_raises_before_anything_is_staged(question, label):
    orchestrator = _orchestrator([0.99, 0.01])
    with pytest.raises(ValueError, match="feedback label"):
        orchestrator.unified_decide_sync("s", [question], feedback_label=label, auto_stage_actions=True)
    assert orchestrator.get_staged_actions() == []
    assert orchestrator.adaptive_conformal.history == []


def test_multichoice_feedback_is_covered_only_when_every_label_is():
    orchestrator = _orchestrator([0.99, 0.01])
    question = MultiChoice("q", ["a", "b"])
    out = orchestrator.unified_decide_sync("s", [question], feedback_label=["a", "b"])
    assert out["adaptive_conformal_update"]["covered"] is False


def test_score_feedback_uses_level_names():
    orchestrator = _orchestrator([0.99, 0.01])
    out = orchestrator.unified_decide_sync("s", [Score("q", levels=["lo", "hi"])], feedback_label="hi")
    assert out["adaptive_conformal_update"]["covered"] is False


def test_result_without_a_distribution_is_not_scored():
    orchestrator = _orchestrator([0.99, 0.01])
    out = orchestrator.unified_decide_sync("s", [Range("q")], feedback_label=3.0)
    assert out["adaptive_conformal_update"]["skipped"] is True
    assert out["adaptive_conformal_update"]["covered"] is None
    assert orchestrator.adaptive_conformal.history == []


# -- ENG-21 -------------------------------------------------------------------

def test_result_is_not_circular_and_is_json_serialisable():
    result = _ood().unified_decide_sync("s", [Choice("q", ["a", "b"])], auto_stage_actions=True)
    assert result["meta_cognitive"] is not result
    assert "meta_cognitive" not in result["meta_cognitive"]
    json.dumps(result, default=str)


def test_ood_energy_recommends_escalation():
    result = _ood().unified_decide_sync("s", [Choice("q", ["a", "b"])])
    correction = result["meta_cognitive"]["meta_cognitive_correction"]
    assert correction["recommend_escalation"] is True
    assert correction["energy_ood"] is True
    assert correction["abstained"] is True
    assert result["meta_cognitive_correction"] == correction
    assert result["meta_cognitive"]["uncertainty"] == result["uncertainty"]


def test_every_result_is_monitored_and_one_history_record_is_kept():
    orchestrator = UnifiedAIOrchestrator(EOSConfig.from_effort("low"))
    orchestrator.semantic_engine.model = _FakeModel(
        lambda branch: _raw([0.99, 0.01], free_energy=50.0 if "second" in str(branch) else -10.0)
    )
    result = orchestrator.unified_decide_sync("s", [Choice("first", ["a", "b"]), Choice("second", ["a", "b"])])
    per_result = result["meta_cognitive"]["per_result"]
    assert [p["is_ood"] for p in per_result] == [False, True]
    assert result["meta_cognitive"]["meta_cognitive_correction"]["recommend_escalation"] is True
    assert len(orchestrator.meta_cognitive.decision_history) == 1
