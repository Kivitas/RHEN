"""Regression tests for the library utility findings P5 and P20-P24."""
import math
import random
import types

import pytest

from rhen.decision_pipeline import DecisionPolicy, ForecastAwareDecider, PolicyStatus
from rhen.eos_eval import PreRegistration
from rhen.forecasting import NaiveQuantileForecaster
from rhen.rhen_chunker import SemanticBoundaryChunker, find_fenced_blocks
from rhen.rhen_credit import TrajectoryGraph, fit_boptr


# -- P5: chunker budget and overlap ------------------------------------------------

def _assert_budget(text, budget, overlap):
    chunks = SemanticBoundaryChunker(max_chunk_tokens=budget, overlap_tokens=overlap).chunk(text)
    lines = text.splitlines()
    fences = find_fenced_blocks(lines)
    for c in chunks:
        if c.n_tokens <= budget:
            continue
        body = c.text.splitlines()
        single_line = len(body) == 1
        fence = any(c.start_line == s and c.start_line + len(body) - 1 == e for s, e in fences)
        assert single_line or fence, f"oversized chunk {c.n_tokens} lines {c.start_line}-{c.end_line}"
    covered = set()
    for c in chunks:
        covered.update(range(c.start_line, c.end_line + 1))
    missing = [i for i, ln in enumerate(lines) if ln.strip() and i not in covered]
    assert not missing, f"lines lost: {missing[:5]}"
    return chunks


FILLER = "word " * 5
CASES = {
    "giant_first_line": ("y " * 2000 + "\n" + "\n".join([FILLER] * 400), 100, 16),
    "giant_middle_line": ("\n".join(["word"] * 5 + ["y " * 2000] + [FILLER] * 400), 100, 16),
    "sparse_boundary": ("a: 1\n" + "\n".join([FILLER] * 400) + "\nb: 2\nc: 3", 100, 16),
    "short_tail": (
        "\n".join("k%d: " % i + "w " * 40 for i in range(60)) + "\n" + "\n".join(["z"] * 100),
        200,
        20,
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_chunk_budget_repros(name):
    chunks = _assert_budget(*CASES[name])
    assert len(chunks) > 1


def test_short_tail_lines_do_not_inflate_overlap():
    chunks = _assert_budget(*CASES["short_tail"])
    starts = [c.start_line for c in chunks]
    assert starts == sorted(set(starts))


def _random_line(rng):
    kind = rng.randrange(9)
    if kind == 0:
        return ""
    if kind == 1:
        return "k%d: %s" % (rng.randrange(100), "v " * rng.randrange(30))
    if kind == 2:
        return "# header"
    if kind == 3:
        return "  item %d," % rng.randrange(100)
    if kind == 4:
        return "y " * rng.randrange(100, 600)
    if kind == 5:
        return "z"
    return "word " * rng.randrange(1, 20)


def test_chunk_budget_property():
    rng = random.Random(1234)
    for _ in range(150):
        lines = []
        while len(lines) < rng.randrange(1, 120):
            if rng.random() < 0.05:
                lines += ["```"] + [_random_line(rng) for _ in range(rng.randrange(20))] + ["```"]
            else:
                lines.append(_random_line(rng))
        budget = rng.randrange(20, 250)
        _assert_budget("\n".join(lines), budget, rng.randrange(0, budget))


@pytest.mark.parametrize(
    "text",
    ["z\r\n" * 200, "aaaaaaa\r\n" * 50, "a" * 7 + "\n" + "b" * 395 + "\n"],
    ids=["crlf_short", "crlf", "trailing_newline"],
)
def test_single_window_text_respects_the_budget(text):
    chunker = SemanticBoundaryChunker(max_chunk_tokens=100, overlap_tokens=0)
    assert chunker.describe(text)["token_budget_respected"]


def test_chunk_budget_property_with_crlf_and_trailing_newlines():
    rng = random.Random(99)
    for _ in range(100):
        lines = [_random_line(rng) for _ in range(rng.randrange(1, 40))]
        newline = rng.choice(["\n", "\r\n"])
        budget = rng.randrange(20, 250)
        text = newline.join(lines) + newline * rng.randrange(3)
        _assert_budget(text, budget, rng.randrange(0, budget))


def test_overlap_near_the_budget_is_clamped_and_never_swallows_a_chunk():
    chunker = SemanticBoundaryChunker(max_chunk_tokens=400, overlap_tokens=399)
    chunks = chunker.chunk("z\n" * 2000)
    assert len(chunks) < 30, len(chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start_line > a.start_line
        repeated = "\n".join(["z"] * max(0, a.end_line - b.start_line + 1))
        assert chunker.count_tokens(repeated) <= 200


def test_overlap_does_not_contain_a_whole_small_chunk():
    # A boundary right after the start gives a first chunk smaller than the overlap.
    text = "a: 1\nb: 2\n" + "\n".join(["word " * 5] * 100)
    chunks = SemanticBoundaryChunker(max_chunk_tokens=100, overlap_tokens=60).chunk(text)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start_line > a.start_line, (a.start_line, a.end_line, b.start_line)


# -- P20 / P21: trajectory graph ---------------------------------------------------

def test_terminal_reward_is_averaged_across_rollouts():
    graph = TrajectoryGraph(gamma=1.0)
    for _ in range(10):
        graph.add_rollout(["a", "b"], [0.0], terminal_reward=1.0)
    assert graph.solve() == {"a": pytest.approx(1.0), "b": pytest.approx(1.0)}
    graph.add_rollout(["a", "b"], [0.0], terminal_reward=-10.0)
    assert graph.solve()["b"] == pytest.approx(0.0)


def test_step_advantage_of_identical_rollouts_is_zero_on_every_edge():
    graph = TrajectoryGraph()
    states = ["s%d" % i for i in range(51)]  # longer than the default iteration count
    for _ in range(2):
        graph.add_rollout(states, [0.1] * 50)
    adv = graph.step_level_advantage()
    assert set(adv) == set(zip(states, states[1:]))
    assert all(abs(v) < 1e-9 for v in adv.values()), adv


def test_step_advantage_separates_actions_at_one_state():
    graph = TrajectoryGraph(gamma=1.0)
    graph.add_rollout(["s", "x"], [1.0])
    graph.add_rollout(["s", "y"], [0.0])
    assert graph.step_level_advantage() == {
        ("s", "x"): pytest.approx(0.5),
        ("s", "y"): pytest.approx(-0.5),
    }


def test_step_advantage_discount_override_also_solves_the_values():
    def build(gamma):
        graph = TrajectoryGraph(gamma=gamma)
        graph.add_rollout(["a", "b", "c"], [0.0, 1.0], terminal_reward=1.0)
        graph.add_rollout(["a", "d"], [0.5])
        return graph

    overridden = build(0.99)
    assert overridden.step_level_advantage(discount=0.5) == pytest.approx(
        build(0.5).step_level_advantage()
    )


# -- P22: fit_boptr ----------------------------------------------------------------

def test_fit_boptr_truncates_to_the_shorter_curve():
    fit = fit_boptr([0.1, 0.2], [0.1, 0.2, 0.3])
    assert fit["fitted"] and fit["n_points"] == 2
    assert fit["beta"] == pytest.approx(1.0)


# -- P23: pre-registration ---------------------------------------------------------

def test_prereg_without_measurements_is_inconclusive():
    reg = PreRegistration("c", "m", 0.0)
    reg.record("c", True, value=None)
    assert reg.summary()["verdict"] == "inconclusive"


def test_prereg_min_examples_counts_measurements_not_refusals():
    reg = PreRegistration("c", "m", 0.0, min_examples=3)
    reg.record("c", True, value=1.0)
    reg.record("c", False)
    reg.record("c", False)
    assert reg.summary()["verdict"] == "inconclusive"


# -- P24: NaN confidence and non-finite thresholds ---------------------------------

def test_nan_confidence_abstains():
    policy = DecisionPolicy(utility=lambda o, f: 1.0)
    result = types.SimpleNamespace(
        probabilities={"pay": 0.9, "no": 0.1}, confidence=float("nan"), should_abstain=False
    )
    outcome = policy.evaluate(result, {"uncertainty": 0.0, "breach_prob_any_step_upper": 0.0})
    assert outcome.status == PolicyStatus.ABSTAIN


@pytest.mark.parametrize("probabilities", [{"pay": math.nan, "no": 0.1}, {"no": 0.7, "pay": math.nan}])
def test_nan_probability_abstains_in_either_order(probabilities):
    policy = DecisionPolicy(utility=lambda o, f: 1.0)
    result = types.SimpleNamespace(probabilities=probabilities, confidence=0.9, should_abstain=False)
    outcome = policy.evaluate(result, {"uncertainty": 0.0})
    assert outcome.status == PolicyStatus.ABSTAIN
    assert outcome.option is None


def test_nan_breach_probability_abstains_even_without_approval_tiers():
    policy = DecisionPolicy(utility=lambda o, f: 1.0, approval_required_tiers=())
    result = types.SimpleNamespace(probabilities={"pay": 0.9}, confidence=0.9, should_abstain=False)
    outcome = policy.evaluate(result, {"uncertainty": 0.0, "breach_prob_any_step_upper": math.nan})
    assert outcome.status == PolicyStatus.ABSTAIN


def test_nan_max_forecast_uncertainty_is_rejected():
    with pytest.raises(ValueError):
        DecisionPolicy(utility=lambda o, f: 1.0, max_forecast_uncertainty=float("nan"))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_thresholds_are_rejected(bad):
    fc = NaiveQuantileForecaster().predict([[1, 2, 3, 5, 4, 6]], 3)[0]
    for call in (
        lambda: fc.step_exceedance_probs(bad),
        lambda: fc.prob_exceeds(bad),
        lambda: fc.prob_exceeds(bad, step=0),
        lambda: fc.copula_breach_prob(bad),
    ):
        with pytest.raises(ValueError, match="threshold"):
            call()
    decider = ForecastAwareDecider(
        engine=object(), forecaster=NaiveQuantileForecaster(), policy=DecisionPolicy(utility=lambda o, f: 1.0)
    )
    with pytest.raises(ValueError, match="threshold"):
        decider.decide("s", "q", ["a", "b"], {"x": [1, 2, 3, 5]}, 3, thresholds={"x": bad})
