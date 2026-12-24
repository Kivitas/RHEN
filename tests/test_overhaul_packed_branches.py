"""Task 7 regressions: packed decision branches are independent of each other.

M-01: Rhen slots must not read sibling branches (steering / KV gate leak).
M-02: non-isolated packing restarts RoPE positions per branch.
M-13: sliding-window layers must not re-impose absolute causality on packed masks,
      and pre/post layers alternate SWA like the core layers.
"""
import warnings

import pytest
import torch

from rhen.config import EOSConfig
from rhen.model import EOSModel, MultiLatentAttention
from rhen.rhen_packer import RhenPacker
from rhen.tokenizer import get_tokenizer

warnings.filterwarnings("ignore")

STATE = "Customer reports an unauthorized charge on their card."
Q1 = ("Select category", ["fraud", "billing", "card_lost"])
Q2 = ("How urgent is it", ["low", "medium", "high", "critical now"])
TOL = 1e-5


@pytest.fixture(scope="module")
def tok():
    return get_tokenizer()


def _model(effort, **kw):
    torch.manual_seed(0)
    return EOSModel(EOSConfig.from_effort(effort, **kw)).eval()


def _maxdiff(a, b):
    assert len(a) == len(b)
    return max(abs(x - y) for x, y in zip(a, b))


CONFIGS = [
    ("low", False),
    ("low", True),
    ("medium", False),
    ("medium", True),
]


@pytest.mark.parametrize("effort,iso", CONFIGS)
def test_packed_branches_match_single_branches(tok, effort, iso):
    m = _model(effort, isolate_branch_options=iso)
    p = RhenPacker(tok, isolate_branch_options=iso)
    with torch.no_grad():
        both = m.evaluate_rhen(p.pack(STATE, [Q1, Q2]))
        only1 = m.evaluate_rhen(p.pack(STATE, [Q1]))
        only2 = m.evaluate_rhen(p.pack(STATE, [Q2]))
    assert _maxdiff(both[0]["probabilities"], only1[0]["probabilities"]) < TOL
    assert _maxdiff(both[1]["probabilities"], only2[0]["probabilities"]) < TOL


@pytest.mark.parametrize("effort,iso", CONFIGS)
def test_same_question_at_slot0_and_slot1(tok, effort, iso):
    m = _model(effort, isolate_branch_options=iso)
    p = RhenPacker(tok, isolate_branch_options=iso)
    with torch.no_grad():
        first = m.evaluate_rhen(p.pack(STATE, [Q2, Q1]))
        second = m.evaluate_rhen(p.pack(STATE, [Q1, Q2]))
    assert _maxdiff(first[0]["probabilities"], second[1]["probabilities"]) < TOL
    assert _maxdiff(first[1]["probabilities"], second[0]["probabilities"]) < TOL


def test_non_isolated_pack_restarts_positions_per_branch(tok):
    p = RhenPacker(tok, isolate_branch_options=False)
    packed = p.pack(STATE, [Q1, Q2])
    assert packed.position_ids is not None
    pos = packed.position_ids.reshape(-1).tolist()
    s = packed.state_length
    assert pos[:s] == list(range(s))
    start = s
    for b_len in packed.branch_lengths:
        assert pos[start:start + b_len] == list(range(s, s + b_len))
        start += b_len


def test_forward_rhen_restarts_positions_for_packs_without_position_ids(tok):
    """A hand-built pack without position_ids still gets per-branch positions."""
    m = _model("low")
    p = RhenPacker(tok, isolate_branch_options=False)
    a = p.pack(STATE, [Q1, Q2])
    a.position_ids = None
    b = p.pack(STATE, [Q2])
    b.position_ids = None
    with torch.no_grad():
        ra = m.evaluate_rhen(a)
        rb = m.evaluate_rhen(b)
    assert _maxdiff(ra[1]["probabilities"], rb[0]["probabilities"]) < TOL


def test_rhen_slots_read_only_the_context_mask():
    """Slot cross-attention ignores positions outside ``context_mask`` (M-01)."""
    torch.manual_seed(0)
    cfg = EOSConfig.from_effort("low")
    m = EOSModel(cfg).eval()
    rhen = m._core_block.rhen
    h = torch.randn(1, 10, cfg.hidden_size)
    h2 = h.clone()
    h2[:, 6:] = torch.randn(1, 4, cfg.hidden_size)
    ctx = torch.zeros(1, 10, dtype=torch.bool)
    ctx[:, :6] = True
    with torch.no_grad():
        rhen.reset_state()
        out1 = rhen(h, step_idx=1, context_mask=ctx)
        rhen.reset_state()
        out2 = rhen(h2, step_idx=1, context_mask=ctx)
    # Confidence and KV gate come from the slots only.
    assert torch.allclose(out1[1], out2[1], atol=0, rtol=0)
    assert torch.allclose(out1[3], out2[3], atol=0, rtol=0)
    # Steering of the shared prefix is identical.
    assert torch.allclose(out1[0][:, :6], out2[0][:, :6], atol=0, rtol=0)


def test_rhen_empty_context_mask_is_finite():
    torch.manual_seed(0)
    cfg = EOSConfig.from_effort("low")
    rhen = EOSModel(cfg).eval()._core_block.rhen
    h = torch.randn(2, 5, cfg.hidden_size, requires_grad=True)
    rhen.reset_state()
    out = rhen(h, step_idx=1, context_mask=torch.zeros(2, 5, dtype=torch.bool))
    loss = out[0].sum() + out[1].sum() + out[3].sum()
    loss.backward()
    assert torch.isfinite(out[0]).all() and torch.isfinite(h.grad).all()


def _capture_state_masks(model, packed):
    S = packed.state_length
    seen = {}
    for name, mod in model.named_modules():
        if isinstance(mod, MultiLatentAttention):
            orig = mod._attention

            def wrap(q, k, v, mask, lambda_t=None, _o=orig, _n=name):
                seen.setdefault(_n, mask[0, 0, :S, :S].clone() if mask is not None else None)
                return _o(q, k, v, mask, lambda_t=lambda_t)

            mod._attention = wrap
    with torch.no_grad():
        model.evaluate_rhen(packed)
    return seen


@pytest.mark.parametrize("iso", [False, True])
def test_swa_layers_keep_bidirectional_state_prefix(tok, iso):
    m = _model("medium", interleave_swa=True, isolate_branch_options=iso, num_pre_layers=2)
    packed = RhenPacker(tok, isolate_branch_options=iso).pack(
        "Card declined at store.", [("Why?", ["pin", "funds"])]
    )
    seen = _capture_state_masks(m, packed)
    assert seen
    for name, mask in seen.items():
        assert mask is not None
        assert bool((mask == 0).all()), f"{name}: state prefix lost bidirectional attention"


def test_swa_window_with_explicit_mask_has_no_causal_term():
    """Given an explicit mask and no position_ids, SWA applies only |i-j| < window."""
    cfg = EOSConfig.from_effort("low", interleave_swa=True, swa_window_size=3)
    torch.manual_seed(0)
    attn = MultiLatentAttention(cfg, layer_idx=1).eval()
    captured = {}
    orig = attn._attention

    def wrap(q, k, v, mask, lambda_t=None):
        captured["mask"] = mask.clone()
        return orig(q, k, v, mask, lambda_t=lambda_t)

    attn._attention = wrap
    S = 6
    h =torch.randn(1, S, cfg.hidden_size)
    head_dim = attn.head_dim
    cos = torch.ones(S, head_dim)
    sin = torch.zeros(S, head_dim)
    with torch.no_grad():
        attn(h, cos, sin, attention_mask=torch.zeros(1, 1, S, S))
    allowed = captured["mask"][0, 0] == 0
    idx = torch.arange(S)
    expected = (idx[:, None] - idx[None, :]).abs() < 3
    assert torch.equal(allowed, expected)


def test_pre_and_post_layers_alternate_swa():
    cfg = EOSConfig.from_effort("low", num_pre_layers=2, num_post_layers=2)
    m = EOSModel(cfg)
    pre = [layer.layer_idx for layer in m.pre_layers]
    assert pre == [0, 1]
    base = cfg.num_pre_layers + cfg.num_recurrent_layers
    post = [layer.layer_idx for layer in m.post_layers]
    assert post == [base, base + 1]
