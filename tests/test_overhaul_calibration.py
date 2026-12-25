"""Regression tests for the calibration, monitor and cognition audit findings."""

import math
import random
from fractions import Fraction

import pytest
import torch

from rhen.config import EOSConfig
from rhen.meta_cognitive_monitor import (
    ConformalPredictionEngine,
    EnergyOODDetector,
    MetaCognitiveMonitor,
    RhenCalibrator,
)
from rhen.rhen_cognition import (
    DurationThresholdingHead,
    MultilingualDecisionRouter,
    OODRegressionGuard,
    RLCDOptimizer,
)
from rhen.rhen_verify import BranchSparsityTracker

coverage = RhenCalibrator.compute_coverage_at_error_budget


# ENG-06 ----------------------------------------------------------------------

def _brute_force(probabilities, labels, budget):
    """Best (count, threshold, errors) over every threshold that could be used."""
    rows = [(max(p), p.index(max(p)) == y) for p, y in zip(probabilities, labels)]
    best = (0, 1.0, 0)
    for t in {c for c, _ in rows}:
        accepted = [ok for c, ok in rows if c >= t]
        errors = accepted.count(False)
        if errors / len(accepted) <= budget and len(accepted) > best[0]:
            best = (len(accepted), t, errors)
    return best


def test_coverage_remembers_errors_that_exceeded_the_budget():
    out = coverage([[.9, .1], [.8, .2], [.7, .3], [.6, .4]], [1, 1, 0, 0], .05)
    assert out["coverage"] == 0.0
    assert out["accepted_count"] == 0


def test_coverage_does_not_split_confidence_ties():
    out = coverage([[.9, .1], [.9, .1]], [0, 1], .05)
    assert out["accepted_count"] == 0


def test_coverage_matches_brute_force():
    rng = random.Random(0)
    for _ in range(2000):
        n = rng.randint(1, 25)
        confs = [rng.choice([.55, .6, .7, .8, .9, .99]) for _ in range(n)]
        probs = [[c, 1 - c] for c in confs]
        labels = [0 if rng.random() < .8 else 1 for _ in range(n)]
        budget = rng.choice([0.0, .05, .1, .25, .5])
        count, threshold, errors = _brute_force(probs, labels, budget)
        out = coverage(probs, labels, budget)
        assert out["accepted_count"] == count
        assert out["threshold"] == threshold
        assert out["coverage"] == count / n
        assert out["accepted_error"] == (errors / count if count else 0.0)


# ENG-18 ----------------------------------------------------------------------

def test_energy_accepts_tensors():
    detector = EnergyOODDetector()
    expected = detector.compute_energy([10., 1.])
    assert detector.compute_energy(torch.tensor([10., 1.])) == pytest.approx(expected)


@pytest.mark.parametrize("bad", [None, 3.0, "12", torch.tensor(1.0), torch.zeros(1, 3)])
def test_energy_rejects_other_types(bad):
    with pytest.raises(TypeError):
        EnergyOODDetector().compute_energy(bad)


def test_is_ood_uses_strict_exceedance_of_its_threshold_attribute():
    detector = EnergyOODDetector(ood_threshold=4.5)
    assert detector.is_ood(4.5) is False
    assert detector.is_ood(4.5000001) is True
    detector.ood_threshold = 1.0
    assert detector.is_ood(2.0) is True


# ENG-22 ----------------------------------------------------------------------

def test_monitor_uses_the_calibrated_alpha():
    monitor = MetaCognitiveMonitor(EOSConfig.from_effort("low"))
    monitor.conformal_engine.calibrate([i / 100 for i in range(100)], alpha=.2)
    probs = [.5, .3, .2]
    out = monitor.compute_conformal_set(probs)
    assert out == monitor.conformal_engine.predict_set(probs)
    assert out["coverage_guarantee"] == pytest.approx(.8)


# ENG-23 ----------------------------------------------------------------------

@pytest.mark.parametrize("alpha", [0, 1, 5, -0.1, float("nan")])
def test_conformal_rejects_bad_alpha(alpha):
    with pytest.raises(ValueError):
        ConformalPredictionEngine(alpha)
    engine = ConformalPredictionEngine(.1)
    with pytest.raises(ValueError):
        engine.calibrate([.1, .2], alpha=alpha)
    with pytest.raises(ValueError):
        engine.predict_set([.9, .1], alpha=alpha)
    assert engine.alpha == .1 and engine.calibrated is False


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_conformal_rejects_non_finite_scores(bad):
    engine = ConformalPredictionEngine(.1)
    with pytest.raises(ValueError):
        engine.calibrate([.1, bad, .2], alpha=.3)
    assert engine.alpha == .1
    assert engine.calibrated is False and engine.calibration_scores == []


def test_empty_calibration_does_not_change_alpha():
    engine = ConformalPredictionEngine(.05)
    engine.calibrate([.1] * 99)
    engine.calibrate([], alpha=.5)
    assert engine.alpha == .05


def test_conformal_quantile_rank_is_not_inflated_by_float_error():
    for n, percent in [(149, 18), (99, 5), (19, 10), (249, 18), (399, 43)]:
        scores = [i / 1000 for i in range(n)]
        rank = math.ceil((n + 1) * (1 - Fraction(percent, 100)))
        engine = ConformalPredictionEngine(percent / 100)
        assert engine.calibrate(scores) == scores[rank - 1]
        assert engine.predict_set([.5], alpha=percent / 100)["threshold"] == 1 - scores[rank - 1]


# ENG-41 ----------------------------------------------------------------------

def test_platt_scaling_does_not_overflow():
    monitor = MetaCognitiveMonitor(EOSConfig.from_effort("low"))
    assert monitor.apply_platt_scaling(1e-9, temperature=.01) == 0.001
    assert monitor.apply_platt_scaling(1 - 1e-9, temperature=.01) == 0.999
    assert monitor.apply_platt_scaling(.5) == pytest.approx(.5)


# ENG-24 ----------------------------------------------------------------------

def test_rlcd_samples_from_the_policy():
    logits = torch.tensor([5., 0, 0, 0])
    opt = RLCDOptimizer(seed=0, group_size=20000)
    for label in (0, 1):
        sampled = opt.policy_gradient_step(logits, label)["sampled_indices"]
        assert sampled.count(0) / len(sampled) == pytest.approx(float(logits.softmax(0)[0]), abs=.01)


def test_rlcd_samples_from_old_logits_when_given():
    opt = RLCDOptimizer(seed=0, group_size=2000)
    out = opt.policy_gradient_step(torch.zeros(3), 0, old_logits=torch.tensor([0., 9., 0.]))
    assert out["sampled_indices"].count(1) > 1900


def test_rlcd_multi_epoch_on_model_output_needs_logits_fn():
    model = torch.nn.Linear(4, 4)
    sgd = torch.optim.SGD(model.parameters(), lr=.1)
    before = model.weight.detach().clone()
    opt = RLCDOptimizer(seed=0)
    with pytest.raises(ValueError, match="logits_fn"):
        opt.policy_gradient_step(model(torch.ones(4)), 0, optimizer=sgd, num_epochs=2)
    assert torch.equal(model.weight, before)
    assert opt.step_count == 0


def test_rlcd_multi_epoch_with_logits_fn():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 4)
    sgd = torch.optim.SGD(model.parameters(), lr=.5)
    calls = []

    def logits_fn():
        calls.append(1)
        return model(torch.ones(4))

    out = RLCDOptimizer(seed=0, group_size=16).policy_gradient_step(
        model(torch.ones(4)), 0, optimizer=sgd, num_epochs=3, logits_fn=logits_fn)
    assert len(calls) == 2
    assert out["num_epochs"] == 3 and out["kl"] > 0


def test_rlcd_grad_norm_covers_optimizer_parameters():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 4)
    sgd = torch.optim.SGD(model.parameters(), lr=.1)
    out = RLCDOptimizer(seed=0, group_size=16).policy_gradient_step(
        model(torch.ones(4)), 0, optimizer=sgd)
    expected = math.sqrt(sum(float(p.grad.norm()) ** 2 for p in model.parameters()))
    assert expected > 0
    assert out["grad_norm"] == pytest.approx(expected)


def test_rlcd_rejects_non_finite_logits():
    with pytest.raises(ValueError):
        RLCDOptimizer(seed=0).policy_gradient_step(torch.tensor([float("nan"), 0.]), 0)


# ENG-25 ----------------------------------------------------------------------

@pytest.mark.parametrize("text,language", [
    ("Καλημέρα κόσμε, ο διακομιστής", "greek"),
    ("東京都庁舎前駅の障害", "ja"),
    ("服务器无法访问", "zh"),
    ("Restart if requests per second die", "en"),
    ("The server is down", "en"),
    ("Der Server ist nicht erreichbar", "de"),
    ("Como reiniciar el servidor", "es"),
    ("O servidor nao responde", "pt"),
    ("De server is niet beschikbaar", "nl"),
    ("પ્રણાલી સ્થિતિ a", "gujarati"),
])
def test_language_routing(text, language):
    out = MultilingualDecisionRouter().route(text)
    assert out["language"] == language
    assert out["detection_confidence"] > 0.5


def test_uncovered_letters_lower_confidence():
    router = MultilingualDecisionRouter()
    # Cherokee has no script range; its letters must still count.
    out = router.route("ᎠᎡᎢᎣᎤᎥᎦ a")
    assert out["language"] != "en"
    assert router.detect_script("ᎠᎡᎢᎣᎤᎥᎦ a")["script"] == "other"


# ENG-38 ----------------------------------------------------------------------

def test_a_branch_that_moves_again_is_not_frozen():
    tracker = BranchSparsityTracker(threshold=.05, min_loops=2)
    for loop, value in enumerate([0., 0., 1.], 1):
        tracker.observe(loop, {0: torch.full((4,), value)})
    assert tracker.frozen_branches() == []
    assert tracker.active_branches() == [0]
    assert tracker.estimated_savings(6)["estimated_saved_fraction"] == 0.0


# ENG-39 ----------------------------------------------------------------------

def test_no_savings_when_always_at_max_depth():
    head = DurationThresholdingHead(4)
    torch.nn.init.zeros_(head.duration_proj.weight)
    torch.nn.init.constant_(head.duration_proj.bias, 20.)
    assert head.compute_savings(torch.ones(3, 4), min_loops=4) == 0.0
    assert head.expected_loops(torch.ones(3, 4), min_loops=4)["naive_total_loops"] == 24.0


# ENG-40 ----------------------------------------------------------------------

def test_guard_accepts_a_drop_of_exactly_tolerance():
    guard = OODRegressionGuard(tolerance=.02)
    guard.establish_baseline([1] * 100, [1] * 100)
    assert guard.evaluate([1] * 98 + [0] * 2, [1] * 100)["accepted"] is True
    assert guard.evaluate([1] * 97 + [0] * 3, [1] * 100)["accepted"] is False


# Review fix round 1 ---------------------------------------------------------

@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_comparable_delta_never_counts_as_frozen(value):
    tracker = BranchSparsityTracker(threshold=.05, min_loops=2)
    for loop, state in enumerate([0., 0., value, value], 1):
        tracker.observe(loop, {0: torch.full((4,), state)})
    assert tracker.frozen_branches() == []


@pytest.mark.parametrize("label", [99, 4, -1])
def test_rlcd_rejects_out_of_range_label(label):
    opt = RLCDOptimizer(seed=0)
    with pytest.raises(ValueError, match="label_index"):
        opt.policy_gradient_step(torch.zeros(4), label)
    assert opt.step_count == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_rlcd_rejects_non_finite_old_logits(bad):
    with pytest.raises(ValueError, match="old_logits"):
        RLCDOptimizer(seed=0).policy_gradient_step(
            torch.zeros(2), 0, old_logits=torch.tensor([bad, 0.]))


def test_rlcd_equal_rewards_give_no_advantage():
    # One sampled option only: every reward is identical, so the policy must not move.
    logits = torch.tensor([30., 0., 0.], requires_grad=True)
    sgd = torch.optim.SGD([logits], lr=1e6)
    opt = RLCDOptimizer(seed=0, group_size=7, kl_coef=0.0, calibration_weight=.3)
    before = logits.detach().clone()
    out = opt.policy_gradient_step(logits, 1, optimizer=sgd)
    assert out["sampled_indices"] == [0] * 7
    assert out["grad_norm"] == 0.0
    assert torch.equal(logits.detach(), before)


@pytest.mark.parametrize("text,language", [
    ("Serve aiuto per il server", "it"),
    ("Errore per favore", "it"),
    ("Il server non e raggiungibile", "it"),
    ("Como reiniciar o servidor", "pt"),
    ("Como faço isso", "pt"),
    ("O servidor não responde", "pt"),
    ("Como reiniciar el servidor", "es"),
    ("El servidor no esta funcionando", "es"),
    ("Restart if requests per second die", "en"),
    ("requests per second die", "en"),
    ("requests per second", "en"),
    ("Errors per minute", "en"),
    ("Limit is 100 requests per second", "en"),
    ("Please serve the page", "en"),
    ("Καλημέρα κόσμε, ο διακομιστής", "greek"),
    ("東京都庁舎前駅の障害", "ja"),
    ("પ્રણાલી સ્થિતિ a", "gujarati"),
])
def test_latin_language_separation(text, language):
    assert MultilingualDecisionRouter().detect_language(text) == language


@pytest.mark.parametrize("row", [[.9, float("nan")], [float("nan"), .9], [.9, float("inf")]])
def test_coverage_rejects_non_finite_anywhere_in_a_row(row):
    with pytest.raises(ValueError):
        coverage([[.8, .2], row], [0, 0])
