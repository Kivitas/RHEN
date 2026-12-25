"""Regression tests for the final whole-branch review of the overhaul."""

import copy
import json
import math
import pickle
import warnings
from unittest import mock

import pytest
import torch

from rhen.agent_tools import ActionStagingEngine, build_decision_certificate
from rhen.config import EOSConfig
from rhen.model import EOSModel
from rhen.primitives import AbstentionVerdict, ChoiceResult, NoulResult
from rhen.research.calibration import DecisionCalibration
from rhen.research.presets import preset_config
from rhen.result_builders import _assemble_cascade_result
from rhen.rhen import Cascade, Noul, Range
from rhen.unified_orchestrator import UnifiedAIOrchestrator

KEY = b"k" * 32
COSIGNER = "SecurityAgent"
COSIGNER_KEY = b"cosigner-key-0123456789"
BFT_KEYS = {"A": b"bft-key-a-0123456789", "B": b"bft-key-b-0123456789", "C": b"bft-key-c-0123456789"}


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


def _orchestrator(probabilities, calibrate=False, **extra):
    orchestrator = UnifiedAIOrchestrator(EOSConfig.from_effort("low"), action_signing_key=KEY)
    orchestrator.semantic_engine.model = _FakeModel(lambda branch: _raw(probabilities, **extra))
    if calibrate:
        orchestrator.semantic_engine.conformal_engine.calibrate([0.01] * 50)
    return orchestrator


def _finish_critical(engine, card_id):
    engine.register_cosigner_agent(COSIGNER, COSIGNER_KEY)
    assert engine.request_dual_custody_cosign(card_id, COSIGNER, COSIGNER_KEY)
    for voter, key in BFT_KEYS.items():
        engine.collect_bft_ballot(card_id, voter, True, key)


def _failing(result):
    return [c["name"] for c in result["checks"] if not c["passed"]]


def _gate(certificate):
    return ActionStagingEngine._conformal_gate(mock.Mock(decision_certificate=certificate))


def _noul_stage(calibrated):
    return NoulResult(
        proposition="ok?", p_true=0.99, decision=True, confidence=0.98, temperature=1.0,
        conformal_set={"prediction_set": ["Yes"], "set_size": 1, "is_singleton": True,
                       "is_ambiguous": False, "is_empty": False, "calibrated": calibrated},
        abstention_verdict=AbstentionVerdict("Answer", []),
    )


# -- Critical 1: a cascade's conformal set keeps the calibration status ------

@pytest.mark.parametrize("calibrated", [False, None])
def test_uncalibrated_cascade_stage_fails_the_conformal_gate(calibrated):
    stage = _noul_stage(calibrated)
    if calibrated is None:
        del stage.conformal_set["calibrated"]
    agg = _assemble_cascade_result(Cascade(stages=[Noul("ok?")]), [stage])
    assert agg.conformal_set["calibrated"] is False
    assert agg.conformal_set["set_size"] == 1
    passed, _ = _gate(build_decision_certificate(agg))
    assert passed is False


def test_mixed_calibration_cascade_is_uncalibrated():
    stages = [_noul_stage(True), _noul_stage(False)]
    agg = _assemble_cascade_result(Cascade(stages=[Noul("a?"), Noul("b?")]), stages)
    assert agg.conformal_set["calibrated"] is False
    assert _gate(build_decision_certificate(agg))[0] is False


def test_fully_calibrated_singleton_cascade_passes_the_conformal_gate():
    stages = [_noul_stage(True), _noul_stage(True)]
    agg = _assemble_cascade_result(Cascade(stages=[Noul("a?"), Noul("b?")]), stages)
    assert agg.conformal_set["calibrated"] is True
    assert agg.conformal_set["set_size"] == 1
    assert _gate(build_decision_certificate(agg))[0] is True


def _stage_critical_cascade(orchestrator):
    result = orchestrator.unified_decide_sync(
        "s", [Cascade(stages=[Noul("ok?")])], auto_stage_actions=True, auto_stage_risk_tier="critical",
    )
    card = result["staged_actions"][0]
    engine = orchestrator.action_staging
    for voter, key in BFT_KEYS.items():
        engine.bft_engine.register_agent(voter, key)
    _finish_critical(engine, card["id"])
    return result, card, engine.preflight_verification(card["id"])


def test_orchestrator_critical_card_from_uncalibrated_cascade_fails_the_gate():
    result, card, preflight = _stage_critical_cascade(_orchestrator([0.99, 0.01]))
    assert card["decision_certificate"]["conformal_set"]["calibrated"] is False
    assert "Conformal Singleton Gate" in _failing(preflight)
    assert preflight["allowed"] is False


def test_orchestrator_critical_card_from_calibrated_cascade_passes_the_gate():
    result, card, preflight = _stage_critical_cascade(_orchestrator([0.995, 0.005], calibrate=True))
    assert card["decision_certificate"]["conformal_set"]["calibrated"] is True
    assert "Conformal Singleton Gate" not in _failing(preflight)


def test_orchestrator_flags_calibrated_ambiguity_inside_a_cascade():
    orchestrator = _orchestrator([0.5, 0.5], calibrate=False)
    # Calibrate to a wide threshold so that both Noul options are in the set.
    orchestrator.semantic_engine.conformal_engine.calibrate([0.9] * 50)
    result = orchestrator.unified_decide_sync("s", [Cascade(stages=[Noul("ok?")])])
    per_result = result["meta_cognitive"]["per_result"][0]
    assert per_result["conformal_set"]["calibrated"] is True
    assert per_result["conformal_set"]["is_ambiguous"] is True
    assert per_result["recommend_escalation"] is True


# -- Important 2: speculative mode withholds a card when the active branch abstained

def _answered_choice():
    return ChoiceResult("q", 0, "a", {"a": 0.99, "b": 0.01}, [0.99, 0.01], 0.98, 1.0,
                        abstention_verdict=AbstentionVerdict("Answer", []))


def _abstained_noul():
    return NoulResult(proposition="safe?", p_true=0.5, decision=True, confidence=0.0, temperature=1.0,
                      abstention_verdict=AbstentionVerdict("Abstain", ["ood"], free_energy=99.0))


def _speculative(active_branch):
    orchestrator = _orchestrator([0.99, 0.01])
    root = _answered_choice()
    cascade = {
        "root": root, "speculative_branches": {0: active_branch}, "active_branch": active_branch,
        "winning_option_index": 0, "all_results": [root, *active_branch],
    }
    with mock.patch.object(orchestrator.semantic_engine, "speculative_cascade", return_value=cascade):
        result = orchestrator.unified_decide_sync(
            "s", [("q", ["a", "b"])], speculative_branches={0: [Noul("safe?")]}, auto_stage_actions=True,
        )
    return orchestrator, result


def test_speculative_card_is_withheld_when_the_active_branch_abstained():
    orchestrator, result = _speculative([_abstained_noul()])
    card = result["staged_actions"][0]
    certificate = card["decision_certificate"]
    assert certificate["abstained"] is True
    assert any("active branch" in r for r in certificate["abstention_reasons"])
    assert [w["card_id"] for w in result["withheld_actions"]] == [card["id"]]
    ran = []
    executed = orchestrator.execute_action(card["id"], executor_fn=lambda p: ran.append(p))
    assert executed.status == "failed"
    assert not ran


def test_speculative_card_is_not_withheld_when_the_active_branch_answered():
    _, result = _speculative([_answered_choice()])
    assert result["staged_actions"][0]["decision_certificate"]["abstained"] is False
    assert result["withheld_actions"] == []


# -- Minor 4: a non-finite range confidence interval abstains -----------------

def test_range_with_nan_confidence_interval_abstains():
    orchestrator = _orchestrator([0.6, 0.4], confidence_interval=float("nan"))
    res = orchestrator.semantic_engine.evaluate("s", [Range("How much?", 0.0, 10.0)])[0]
    assert math.isnan(res.confidence_interval)
    assert res.should_abstain is True
    assert "non-finite range output" in res.abstention_verdict.reasons


# -- Minor 6: legacy keys in a saved checkpoint get checkpoint wording --------

def _checkpoint_with_legacy_keys(tmp_path):
    torch.manual_seed(0)
    model = EOSModel(EOSConfig(**preset_config("tiny")))
    torch.save(model.state_dict(), str(tmp_path / "model.pt"))
    cfg = model.config.to_dict()
    cfg.update(num_key_value_heads=2, router_type="sigmoid", rhen_halt_confidence_threshold=0.9)
    (tmp_path / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return str(tmp_path)


def test_checkpoint_legacy_keys_warn_once_without_telling_the_user_to_edit_code(tmp_path):
    from rhen.research.checkpointing import load_model_from_checkpoint

    path = _checkpoint_with_legacy_keys(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_model_from_checkpoint(path)
    removed = [w for w in caught if issubclass(w.category, FutureWarning) and "removed" in str(w.message)]
    assert len(removed) == 1
    message = str(removed[0].message)
    assert "delete them" not in message
    assert "ignored" in message
    assert "checkpoint" in message
    for key in ("num_key_value_heads", "router_type", "rhen_halt_confidence_threshold"):
        assert key in message


def test_direct_eosconfig_keeps_the_edit_your_config_wording():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        EOSConfig(num_key_value_heads=2)
    messages = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
    assert any("delete them from your config and code" in m for m in messages)


# -- Minor 7: apply_calibration survives deepcopy and pickling ----------------

class _WeightModel(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(float(value)))

    def evaluate_rhen(self, packed_or_state=None, num_loops=None, **kwargs):
        p = float(torch.sigmoid(self.w.detach()))
        return [{"primitive": "noul", "probabilities": [p, 1.0 - p]}]


class _Engine:
    def __init__(self, model):
        self.model = model


def _calibrated_model():
    from rhen.research.inference import apply_calibration

    engine = _Engine(_WeightModel(2.0))
    apply_calibration(engine, DecisionCalibration(temperature=1.0))
    return engine.model


def test_deepcopied_calibrated_model_evaluates_with_its_own_weights():
    model = _calibrated_model()
    clone = copy.deepcopy(model)
    with torch.no_grad():
        clone.w.fill_(-3.0)
    expected = float(torch.sigmoid(torch.tensor(-3.0)))
    assert clone.evaluate_rhen()[0]["probabilities"][0] == pytest.approx(expected)
    assert model.evaluate_rhen()[0]["probabilities"][0] == pytest.approx(float(torch.sigmoid(torch.tensor(2.0))))


def test_pickled_calibrated_model_evaluates_with_its_own_weights():
    model = _calibrated_model()
    clone = pickle.loads(pickle.dumps(model))
    with torch.no_grad():
        clone.w.fill_(-3.0)
    expected = float(torch.sigmoid(torch.tensor(-3.0)))
    assert clone.evaluate_rhen()[0]["probabilities"][0] == pytest.approx(expected)


def test_calibrated_evaluate_keeps_the_num_loops_signature():
    import inspect

    assert "num_loops" in inspect.signature(_calibrated_model().evaluate_rhen).parameters


def test_cascade_stage_without_a_conformal_set_makes_the_set_uncalibrated():
    plain = NoulResult(proposition="b?", p_true=0.99, decision=True, confidence=0.98, temperature=1.0,
                       abstention_verdict=AbstentionVerdict("Answer", []))
    agg = _assemble_cascade_result(Cascade(stages=[Noul("a?"), Noul("b?")]), [_noul_stage(True), plain])
    assert agg.conformal_set["calibrated"] is False
    assert _gate(build_decision_certificate(agg))[0] is False


def test_calibrated_ambiguous_stage_is_flagged_even_if_another_stage_is_uncalibrated():
    from rhen.unified_orchestrator import _calibrated_ambiguity

    ambiguous = dict(_noul_stage(True).conformal_set, is_ambiguous=True, is_singleton=False,
                     set_size=2, prediction_set=["Yes", "No"])
    stages = [ambiguous, _noul_stage(False).conformal_set]
    aggregate = {"is_ambiguous": True, "calibrated": False, "stage_conformal_sets": stages}
    assert _calibrated_ambiguity(aggregate) is True
    assert _calibrated_ambiguity({"is_ambiguous": True, "calibrated": False}) is False
