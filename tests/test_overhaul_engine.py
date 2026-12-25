"""Regression tests for the Task 5 engine overhaul (rhen/rhen.py).

Finding IDs refer to the engine audit (ENG-xx) and the model audit (M-08).
"""

import json
import math
import statistics
import sys
import threading
import time

import pytest
import torch

import rhen.rhen as R
from rhen.config import EOSConfig
from rhen.model import EOSModel
from rhen.rhen import (
    ABSTAIN,
    ANSWER,
    NEED_CLARIFICATION,
    AbstentionVerdict,
    AdvancedRhenEngine,
    Cascade,
    Choice,
    ChoiceResult,
    GeometricAbstentionGate,
    JointChoice,
    LatentSearchEngine,
    MultiChoice,
    Noul,
    NoulResult,
    RhenAbstentionError,
    RhenEngine,
    Score,
    decide,
)
from rhen.tokenizer import get_tokenizer

TOK = get_tokenizer()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _Fake(torch.nn.Module):
    """Stand-in model: returns ``fn(branch)`` for every packed branch."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.calls = 0
        self.seen_loops = []
        self.seen_branches = []

    def evaluate_rhen(self, packed_or_state=None, questions_and_options=None, tokenizer=None, num_loops=None, **kw):
        self.calls += 1
        self.seen_loops.append(num_loops)
        branches = packed_or_state.branches if hasattr(packed_or_state, "branches") else questions_and_options
        self.seen_branches.append([b.question_text if hasattr(b, "question_text") else b[0] for b in branches])
        return [self.fn(b) for b in branches]


def _res(p, **kw):
    m = max(range(len(p)), key=lambda i: p[i]) if p else 0
    d = dict(probabilities=p, confidence=p[m] if p else 0.0, chosen_index=m, chosen_option=str(m), temperature=1.0)
    d.update(kw)
    return d


def _engine(fn):
    return RhenEngine(model=_Fake(fn), tokenizer=TOK, device=torch.device("cpu"))


def _tiny_config(**kw):
    base = dict(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_recurrent_layers=1,
        num_pre_layers=1, num_post_layers=1, max_recurrent_loops=2, enable_mtp=False, use_moe=False,
    )
    base.update(kw)
    return EOSConfig(**base)


def _tiny_engine(**kw):
    torch.manual_seed(0)
    return RhenEngine(model=EOSModel(_tiny_config(**kw)), tokenizer=TOK, device=torch.device("cpu"))


# ---------------------------------------------------------------------------
# ENG-05: thread safety of a shared engine
# ---------------------------------------------------------------------------


def test_concurrent_evaluates_match_sequential():
    engine = _tiny_engine()
    states = [f"state {i} cpu={i * 7} " * (1 + i % 3) for i in range(4)]
    qs = [Choice("act", ["restart", "wait", "page"])]
    ref = [engine.evaluate(s, qs)[0].raw_probabilities for s in states]

    bad, errors = [], []

    def worker(i):
        for _ in range(6):
            try:
                p = engine.evaluate(states[i], qs)[0].raw_probabilities
                if max(abs(a - b) for a, b in zip(p, ref[i])) > 1e-6:
                    bad.append(i)
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(repr(exc))

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(states))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(old)
    assert errors == []
    assert bad == []


def test_engines_sharing_a_model_share_one_lock():
    model = _Fake(lambda b: _res([0.9, 0.1]))
    a = RhenEngine(model=model, tokenizer=TOK, device=torch.device("cpu"))
    b = RhenEngine(model=model, tokenizer=TOK, device=torch.device("cpu"))
    other = RhenEngine(model=_Fake(lambda b: _res([0.9, 0.1])), tokenizer=TOK, device=torch.device("cpu"))
    assert a._inference_lock() is b._inference_lock()
    assert a._inference_lock() is not other._inference_lock()
    # Engines built without __init__ look the lock up lazily from the model.
    bare = RhenEngine.__new__(RhenEngine)
    bare.model = model
    assert bare._inference_lock() is a._inference_lock()


def test_model_lock_is_held_during_the_forward():
    holder = {}

    def fn(branch):
        lock = R._model_inference_lock(engine.model)
        # An RLock owned by this thread can be re-acquired; another thread cannot take it.
        got = []
        t = threading.Thread(target=lambda: got.append(lock.acquire(blocking=False)))
        t.start()
        t.join()
        holder["other_thread_acquired"] = got[0]
        if got[0]:
            lock.release()
        return _res([0.9, 0.1])

    engine = _engine(fn)
    engine.noul("s", "p")
    assert holder["other_thread_acquired"] is False


def test_model_with_lock_can_still_be_deep_copied():
    import copy

    engine = _tiny_engine()
    engine.noul("s", "p")
    copy.deepcopy(engine.model)  # a lock stored on the module would make this raise


# ---------------------------------------------------------------------------
# ENG-07: the abstention gate fails closed
# ---------------------------------------------------------------------------


def test_nan_probabilities_abstain():
    nan = float("nan")
    r = _engine(lambda b: _res([nan, nan])).choice("s", "q", ["a", "b"])
    assert r.abstention_verdict.decision == ABSTAIN
    assert any("non-finite" in reason for reason in r.abstention_verdict.reasons)
    assert GeometricAbstentionGate().evaluate([0.9, nan]).decision == ABSTAIN


def test_empty_extract_abstains():
    r = _engine(lambda b: dict(confidence=0.9, probabilities=[0.5], temperature=1.0)).extract("s", "region")
    assert r.extracted_value == ""
    assert r.confidence == 0.0
    assert r.should_abstain
    assert r.abstention_verdict.decision == ABSTAIN


def test_extract_low_confidence_abstains_and_high_confidence_answers():
    def make(conf):
        return _engine(
            lambda b: dict(extracted_value="zz", start_idx=0, end_idx=1, confidence=conf, temperature=1.0)
        ).extract("s", "region")

    assert make(0.02).should_abstain
    assert make(0.5).should_abstain
    assert not make(0.9).should_abstain


def test_hull_dimension_mismatch_raises_and_nan_query_abstains():
    gate = GeometricAbstentionGate()
    with pytest.raises(ValueError):
        gate.evaluate([0.9, 0.1], option_latents=[[1.0, 0.0], [0.0, 1.0]], query_latent=[9.0, 9.0, 9.0])
    with pytest.raises(ValueError):
        gate.convex_hull_distance([[1.0, 0.0], [0.0, 1.0]], [9.0, 9.0, 9.0])
    v = gate.evaluate([0.9, 0.1], option_latents=[[1.0, 0.0], [0.0, 1.0]], query_latent=[float("nan"), 9.0])
    assert v.decision == ABSTAIN


def test_hull_solver_failure_abstains(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("solver failed")

    import rhen.abstention

    # Patch the defining module: rhen.rhen only re-exports the name.
    monkeypatch.setattr(rhen.abstention, "_min_norm_point", boom)
    v = GeometricAbstentionGate().evaluate([0.9, 0.1], option_latents=[[1.0, 0.0], [0.0, 1.0]], query_latent=[0.5, 0.5])
    assert v.decision == ABSTAIN


def test_multichoice_uses_distance_to_threshold():
    r = _engine(lambda b: _res([0.97, 0.96, 0.01])).multichoice("s", "q", ["a", "b", "c"])
    assert r.abstention_verdict.decision == ANSWER
    near = _engine(lambda b: _res([0.97, 0.52, 0.01])).multichoice("s", "q", ["a", "b", "c"])
    assert near.abstention_verdict.decision == NEED_CLARIFICATION


# ---------------------------------------------------------------------------
# ENG-18: the gate reads the engine's OOD threshold
# ---------------------------------------------------------------------------


def test_gate_uses_engine_ood_threshold():
    e = _engine(lambda b: _res([0.9, 0.1], free_energy=2.0))
    assert e.choice("s", "q", ["a", "b"]).abstention_verdict.decision == ANSWER
    e.ood_detector.ood_threshold = 1.0
    assert e.choice("s", "q", ["a", "b"]).abstention_verdict.decision == ABSTAIN


def test_standalone_gate_keeps_its_default_and_explicit_threshold_wins():
    assert GeometricAbstentionGate().free_energy_threshold == 4.5
    assert GeometricAbstentionGate().evaluate([0.9, 0.1], free_energy=4.0).decision == ANSWER
    e = _engine(lambda b: _res([0.9, 0.1], free_energy=2.0))
    e.ood_detector.ood_threshold = 1.0
    e.abstention_gate = GeometricAbstentionGate(free_energy_threshold=3.0)
    assert e.choice("s", "q", ["a", "b"]).abstention_verdict.decision == ANSWER


# ---------------------------------------------------------------------------
# ENG-15: cascades
# ---------------------------------------------------------------------------


def test_static_cascade_is_one_forward():
    e = _engine(lambda b: _res([0.9, 0.1]))
    c = e.cascade("s", [Noul("a"), Noul("b"), Noul("c"), Noul("d")])
    assert e.model.calls == 1
    assert list(c.decisions) == ["a", "b", "c", "d"]


def test_cascade_inside_evaluate_gets_loops_and_no_dummy_branch():
    e = _engine(lambda b: _res([0.9, 0.1]))
    out = e.evaluate("s", [Noul("x"), Cascade([Noul("a"), Noul("b")]), Noul("y")], num_loops=2)
    assert e.model.calls == 1
    assert e.model.seen_loops == [2]
    assert e.model.seen_branches[0] == ["x", "a", "b", "y"]
    assert [type(r).__name__ for r in out] == ["NoulResult", "CascadeResult", "NoulResult"]
    e.cascade("s", [Noul("a")], effort="low")
    assert e.model.seen_loops[-1] == 1


def test_cascade_over_packed_state_maps_branches():
    def by_q(b):
        return _res([0.9, 0.1]) if "first" in b.question_text else _res([0.1, 0.9])

    e = _engine(by_q)
    pk = e.packer.pack(state="s", questions_and_options=[Noul("first").to_tuple(), Noul("second").to_tuple()])
    c = e.cascade(pk, [Noul("first"), Noul("second")])
    assert c.decisions == {"first": True, "second": False}


def test_empty_cascade_raises():
    e = _engine(lambda b: _res([0.9, 0.1]))
    with pytest.raises(ValueError):
        e.cascade("s", [])
    with pytest.raises(ValueError):
        e.evaluate("s", [Cascade([])])


@pytest.mark.parametrize("isolate", [True, False])
def test_batched_cascade_matches_per_stage_numbers(isolate):
    # Each branch attends to the state and itself only, so batching the
    # stages must not change their numbers.
    e = _tiny_engine(isolate_branch_options=isolate)
    stages = [Noul("is it down"), Choice("act", ["restart", "wait"]), Score("severity"), Noul("page someone")]
    batched = e.cascade("cpu=97 mem=40", stages)
    for stage, got in zip(stages, batched.stages):
        alone = e.evaluate("cpu=97 mem=40", [stage])[0]
        a = getattr(alone, "raw_probabilities", None) or getattr(alone, "level_probabilities", None) or [alone.p_true]
        b = getattr(got, "raw_probabilities", None) or getattr(got, "level_probabilities", None) or [got.p_true]
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-5


# ---------------------------------------------------------------------------
# ENG-16: packed state / question mismatch
# ---------------------------------------------------------------------------


def test_packed_state_question_mismatch_raises():
    e = _engine(lambda b: _res([0.9, 0.1]))
    pk = e.packer.pack(state="s", questions_and_options=[Noul("first").to_tuple(), Noul("second").to_tuple()])
    with pytest.raises(ValueError):
        e.evaluate(pk, [Noul("first"), Noul("second"), Noul("third")])
    with pytest.raises(ValueError):
        e.evaluate(pk, [Noul("second")])
    with pytest.raises(ValueError):
        e.evaluate(pk, [Noul("second"), Noul("first")])
    assert len(e.evaluate(pk, [Noul("first"), Noul("second")])) == 2


def test_model_result_count_mismatch_raises():
    e = _engine(lambda b: _res([0.9, 0.1]))
    e.model.evaluate_rhen = lambda **kw: [_res([0.9, 0.1])]
    with pytest.raises(ValueError):
        e.evaluate("s", [Noul("a"), Noul("b")])


# ---------------------------------------------------------------------------
# ENG-17: speculative_cascade agrees with evaluate
# ---------------------------------------------------------------------------


def test_speculative_cascade_noul_verdict_matches_evaluate():
    e = _engine(lambda b: _res([0.5, 0.5]))
    s = e.speculative_cascade("s", Noul("root"), {0: [Noul("k")]})
    ev = e.noul("s", "root")
    assert s["root"].abstention_verdict is not None
    assert s["root"].abstention_verdict == ev.abstention_verdict
    assert s["root"].should_abstain == ev.should_abstain is True


def test_speculative_cascade_uses_engine_gate():
    e = _engine(lambda b: _res([0.9, 0.1]))
    e.abstention_gate.min_margin = 0.95
    s = e.speculative_cascade("s", Choice("root", ["a", "b"]), {0: [Noul("k")]})
    assert e.choice("s", "root", ["a", "b"]).should_abstain
    assert s["root"].should_abstain


def test_speculative_cascade_score_matches_evaluate():
    e = _engine(lambda b: _res([0.05, 0.1, 0.7, 0.1, 0.05]))
    s = e.speculative_cascade("s", Score("root", min_score=0.0, max_score=4.0), {0: [Score("k")]})
    ev = e.evaluate("s", [Score("root", min_score=0.0, max_score=4.0)])[0]
    assert s["root"].confidence == pytest.approx(ev.confidence)
    assert s["root"].score == pytest.approx(ev.score)
    assert s["root"].max_score == 4.0
    for child in s["all_results"][1:]:
        assert child.abstention_verdict is not None


# ---------------------------------------------------------------------------
# ENG-19: latent-search Gaussian bound
# ---------------------------------------------------------------------------


def test_latent_search_bound_is_monotone_in_alpha():
    le = LatentSearchEngine()
    z = torch.randn(16, generator=torch.Generator().manual_seed(1))
    alphas = [0.01, 0.0499, 0.05, 0.1, 0.2, 0.5]
    bounds = [le.search(z, ["x"], conformal_alpha=a).conformal_bound for a in alphas]
    assert all(b1 <= b2 + 1e-12 for b1, b2 in zip(bounds, bounds[1:])), bounds
    res = le.search(z, ["x"], conformal_alpha=0.1, max_depth=1)
    q = statistics.NormalDist().inv_cdf(0.9)
    assert res.conformal_bound == pytest.approx(res.prospective_value - q * math.sqrt(res.epistemic_variance))


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 5.0, float("nan")])
def test_latent_search_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        LatentSearchEngine().search(torch.zeros(4), ["x"], conformal_alpha=alpha)


# ---------------------------------------------------------------------------
# ENG-28: default engine construction is race-free
# ---------------------------------------------------------------------------


def test_default_engine_is_built_once(monkeypatch):
    built = []

    def slow_engine(*a, **k):
        time.sleep(0.05)
        obj = object()
        built.append(obj)
        return obj

    monkeypatch.setattr(R, "RhenEngine", slow_engine)
    R.reset_default_engine()
    out = []
    try:
        threads = [threading.Thread(target=lambda: out.append(R.get_default_engine())) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        R.reset_default_engine()
    assert len(built) == 1
    assert len({id(o) for o in out}) == 1


# ---------------------------------------------------------------------------
# ENG-29: inference paths run without autograd and in eval mode
# ---------------------------------------------------------------------------


def test_latent_paths_run_without_grad_in_eval_mode():
    e = _tiny_engine()
    seen = []
    f = e.model.forward_rhen

    def spy(*a, **k):
        seen.append((torch.is_grad_enabled(), e.model.training))
        return f(*a, **k)

    e.model.forward_rhen = spy
    e.model.train()
    e.latent_search("s", "q", ["a", "b"])
    e.simulate_latent_beam_search("s", "q", ["a", "b"])
    assert seen and all(g is False and t is False for g, t in seen), seen
    assert e.model.training is True  # caller's mode restored


def test_advanced_latent_search_uses_one_forward():
    torch.manual_seed(0)
    a = AdvancedRhenEngine(model=EOSModel(_tiny_config()), tokenizer=TOK, device=torch.device("cpu"))
    calls = []
    f = a.model.forward_rhen

    def spy(*x, **k):
        calls.append(1)
        return f(*x, **k)

    a.model.forward_rhen = spy
    res = a.latent_search("s", "q", ["a", "b"])
    assert len(calls) == 1
    assert res.best_action_sequence


# ---------------------------------------------------------------------------
# ENG-30 / ENG-31: input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, -1])
def test_num_loops_below_one_raises(n):
    e = _engine(lambda b: _res([0.9, 0.1]))
    with pytest.raises(ValueError):
        e.evaluate("s", [Noul("x")], num_loops=n)
    assert e.model.calls == 0


@pytest.mark.parametrize("n", [1.7, True, "2"])
def test_non_integer_num_loops_raises(n):
    e = _engine(lambda b: _res([0.9, 0.1]))
    with pytest.raises(TypeError):
        e.evaluate("s", [Noul("x")], num_loops=n)


def test_duplicate_choice_options_raise():
    with pytest.raises(ValueError):
        Choice("q", ["a", "a"])
    with pytest.raises(ValueError):
        MultiChoice("q", ["a", "b", "a"])


# ---------------------------------------------------------------------------
# ENG-32: decide()
# ---------------------------------------------------------------------------


def test_decide_accepts_a_single_raw_tuple():
    e = _engine(lambda b: _res([0.9, 0.1]))
    r = decide("s", ("q", ["a", "b"]), engine=e)
    assert isinstance(r, dict) and r["probabilities"] == [0.9, 0.1]


def test_decide_raise_applies_to_raw_tuple_results():
    e = _engine(lambda b: _res([0.5, 0.5]))
    with pytest.raises(RhenAbstentionError):
        decide("s", [("q", ["a", "b"])], engine=e, on_abstain="raise")
    v = decide("s", [("q", ["a", "b"])], engine=e, on_abstain="verdict")[0]
    assert isinstance(v, AbstentionVerdict) and v.should_abstain


def test_joint_choice_does_not_change_sibling_state():
    e = _engine(lambda b: _res([0.9, 0.1]))
    seen = []
    orig = e.model.evaluate_rhen

    def capture(**kw):
        p = kw["packed_or_state"]
        seen.append(p.state_length if hasattr(p, "state_length") else p)
        return orig(**kw)

    e.model.evaluate_rhen = capture
    state = {"cpu": 98, "sources": {"doc": "restart is approved"}}
    decide(state, [Noul("x")], engine=e)
    decide(state, [Noul("x"), JointChoice("q", ["a", "b"])], engine=e)
    assert seen[0] == seen[1]


# ---------------------------------------------------------------------------
# ENG-33: beam search
# ---------------------------------------------------------------------------


def test_beam_length_normalisation_is_the_mean():
    e = _engine(lambda b: _res([0.6, 0.4]))
    b = e.simulate_latent_beam_search("s", "q", ["a", "b"], horizon=2, length_norm=1.0)
    assert b["best_score"] == pytest.approx(math.log(0.6))


def test_beam_horizon_one_respects_beam_width():
    e = _engine(lambda b: _res([0.6, 0.4]))
    b = e.simulate_latent_beam_search("s", "q", ["a", "b"], horizon=1, beam_width=1)
    assert len(b["hypotheses"]) == 1 and b["best_option"] == "a"


# ---------------------------------------------------------------------------
# ENG-42: strict JSON
# ---------------------------------------------------------------------------


def _strict_loads(s):
    def reject(token):
        raise ValueError(f"non-standard JSON constant {token}")

    return json.loads(s, parse_constant=reject)


def test_to_json_is_strict_and_round_trips():
    r = ChoiceResult(
        "q", 0, "a", {"a": 1.0}, [1.0], 1.0, 1.0,
        free_energy=float("inf"),
        abstention_verdict=AbstentionVerdict(ABSTAIN, free_energy=float("inf")),
    )
    _strict_loads(r.to_json())
    _strict_loads(r.abstention_verdict.to_json())
    back = ChoiceResult.from_json(r.to_json())
    assert back.free_energy == float("inf")
    assert back.abstention_verdict.free_energy == float("inf")
    n = NoulResult("p", float("nan"), False, 0.0, 1.0)
    assert math.isnan(NoulResult.from_json(n.to_json()).p_true)


def test_to_json_keeps_text_that_looks_like_a_constant():
    from rhen.rhen import ExtractResult

    r = ExtractResult("slot", "NaN", 0, 3, 0.9, 1.0)
    assert ExtractResult.from_json(r.to_json()).extracted_value == "NaN"


# ---------------------------------------------------------------------------
# M-08: latent option values look through the checkpoint wrapper
# ---------------------------------------------------------------------------


def test_latent_option_values_use_core_block():
    e = _tiny_engine(gradient_checkpointing=True, enable_selective_checkpoint=True)
    # The checkpoint wrapper hides the Rhen module; only _core_block reaches it.
    assert not hasattr(e.model.recurrent_core, "rhen")
    assert e.model._core_block.rhen is not None
    vals = e._latent_option_values("s", "q", ["a", "b"], horizon=2)
    assert vals is not None and set(vals) == {"a", "b"}


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        dict(expected_value=float("nan"), confidence=float("nan"), temperature=1.0),
        dict(expected_value=50.0, interval_low=float("-inf"), interval_high=60.0, confidence=0.9, temperature=1.0),
        dict(expected_value=50.0, interval_low=40.0, interval_high=60.0, confidence=float("nan"), temperature=1.0),
    ],
)
def test_non_finite_range_abstains(raw):
    r = _engine(lambda b: dict(raw)).range("s", "how long", 0.0, 100.0)
    assert r.abstention_verdict.decision == ABSTAIN
    assert "non-finite range output" in r.abstention_verdict.reasons


def test_finite_range_still_answers():
    r = _engine(
        lambda b: dict(expected_value=50.0, interval_low=40.0, interval_high=60.0, confidence=0.9, temperature=1.0)
    ).range("s", "how long", 0.0, 100.0)
    assert r.abstention_verdict.decision == ANSWER


def test_multichoice_without_probabilities_abstains():
    r = _engine(lambda b: dict(temperature=1.0)).multichoice("s", "q", ["a", "b", "c"])
    assert r.abstention_verdict.decision == ABSTAIN


def test_multichoice_probability_count_mismatch_raises():
    with pytest.raises(ValueError):
        _engine(lambda b: _res([0.9, 0.1])).multichoice("s", "q", ["a", "b", "c"])


class _OldSignatureGate:
    def evaluate(self, probabilities=None, free_energy=None, conformal_set=None, option_latents=None, query_latent=None):
        return AbstentionVerdict(ANSWER)


class _OldSignatureSubclassGate(GeometricAbstentionGate):
    def evaluate(self, probabilities=None, free_energy=None, conformal_set=None, option_latents=None, query_latent=None):
        return AbstentionVerdict(ANSWER, reasons=["old"])


@pytest.mark.parametrize("gate_cls", [_OldSignatureGate, _OldSignatureSubclassGate])
def test_old_signature_gates_still_work(gate_cls):
    e = _engine(lambda b: _res([0.97, 0.96, 0.01], extracted_value="zz", start_idx=0, end_idx=1))
    e.abstention_gate = gate_cls()
    assert e.multichoice("s", "q", ["a", "b", "c"]).abstention_verdict.decision == ANSWER
    assert e.extract("s", "region").abstention_verdict.decision == ANSWER


def test_raw_multichoice_tuple_uses_threshold_distance():
    e = _engine(lambda b: _res([0.97, 0.96, 0.01]))
    out = decide("s", [("q", ["a", "b", "c"], "multichoice", {"threshold": 0.5})], engine=e, on_abstain="raise")
    assert out[0]["probabilities"] == [0.97, 0.96, 0.01]
    e2 = _engine(lambda b: _res([0.97, 0.52, 0.01]))
    with pytest.raises(RhenAbstentionError):
        decide("s", [("q", ["a", "b", "c"], "multichoice", {"threshold": 0.5})], engine=e2, on_abstain="raise")


def test_latent_paths_pack_under_the_model_lock():
    e = _tiny_engine()
    held = []
    pack = e.packer.pack

    def spy(*a, **k):
        lock = e._inference_lock()
        got = []
        t = threading.Thread(target=lambda: got.append(lock.acquire(blocking=False)))
        t.start()
        t.join()
        if got[0]:
            lock.release()
        held.append(not got[0])
        return pack(*a, **k)

    e.packer.pack = spy
    e.latent_search("s", "q", ["a", "b"])
    e._latent_option_values("s", "q", ["a", "b"], horizon=2)
    assert held and all(held), held


def test_inference_context_restores_mixed_training_flags():
    e = _tiny_engine()
    e.model.train()
    frozen = e.model.embed_tokens
    frozen.eval()
    e.latent_search("s", "q", ["a", "b"])
    assert e.model.training is True
    assert frozen.training is False
