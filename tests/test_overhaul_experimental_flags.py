"""Task 9 regressions: every experimental flag works on CPU or fails fast (ruling R4).

M-04: quantized_kv_cache crashed every forward; fuse_multiloop_attn (Ring-MLA) too.
M-05: cross-loop attention broke backward, leaked future tokens and kept state across calls.
M-06: enable_loop_bypass crashed every forward (float condition in torch.where).
M-07: enable_speculative_decoding recursed forever at construction; generate was broken.
M-11: grouped-GEMM MoE ignored num_experts_per_tok and crashed with one expert.
M-20: config knobs with no effect are wired up or removed through the legacy-key path.

The smoke matrix enumerates the boolean fields of the EOSConfig group dataclasses, so a flag
added later runs through it automatically, and ``test_every_bool_flag_is_reviewed`` fails
until the new flag is listed in ``REVIEWED_FLAGS``.
"""
import copy
import dataclasses
import typing
import warnings

import pytest
import torch

from rhen import config as config_mod
from rhen.config import EOSConfig
from rhen.model import EOSModel, MultiLatentAttention, SparseMoESwiGLUFFN
from rhen.optim.grouped_gemm import GroupedGEMMWrapper
from rhen.rhen_packer import RhenPacker
from rhen.tokenizer import get_tokenizer

GROUPS = (
    config_mod.RecurrentLoopConfig,
    config_mod.MoEConfig,
    config_mod.AttentionMLAConfig,
    config_mod.YaRNConfig,
    config_mod.ActBudgetConfig,
    config_mod.RhenEngineConfig,
    config_mod.LoopControlConfig,
    config_mod.OrchestratorConfig,
)

BASE = dict(
    hidden_size=32,
    intermediate_size=64,
    num_attention_heads=4,
    head_dim=8,
    kv_lora_rank=8,
    q_lora_rank=16,
    num_pre_layers=1,
    num_recurrent_layers=2,
    num_post_layers=1,
    max_recurrent_loops=3,
    min_recurrent_loops=1,
    act_min_loops=1,
    thinking_budget_min_loops=1,
    thinking_budget_max_loops=3,
    max_position_embeddings=128,
    rhen_hidden_dim=16,
    rhen_pointer_rank=8,
    rhen_num_slots=4,
    rhen_num_heads=2,
    num_experts=4,
    num_routed_experts=4,
    num_active_routed=2,
    enable_mtp=False,
)

#: Every boolean flag of the config groups, reviewed for Task 9. Add new flags here once
#: they pass the smoke matrix (or are rejected in EOSConfig validation).
REVIEWED_FLAGS = frozenset({
    # RecurrentLoopConfig
    "enable_ssm_highway", "use_step_modulation", "fuse_multiloop_attn",
    "enable_cross_loop_attention", "enable_loop_bypass", "enable_titans_memory",
    "enable_episodic_memory",
    # MoEConfig
    "use_moe", "use_shared_expert_moe", "use_aux_free_balancing", "enable_grouped_gemm",
    # AttentionMLAConfig
    "use_sdpa", "use_qk_norm", "use_diff_mla", "use_differential_attention",
    "diff_attn_learnable_lambda", "quantized_kv_cache", "use_qkv_bias", "interleave_swa",
    "diff_v2_head_lambda",
    # YaRNConfig
    "use_yarn",
    # ActBudgetConfig
    "enable_act", "act_early_stop", "enable_thinking_budget", "enable_adaptive_loop_router",
    # RhenEngineConfig
    "enable_rhen", "rhen_enable_kv_modulation", "rhen_enable_meta_cognitive",
    "isolate_branch_options",
    # LoopControlConfig
    "enable_step_size_control", "loop_step_anneal", "loop_step_overshoot_rejection",
    "loop_full_update", "enable_flash_loop_sparsity", "enable_loop_curriculum",
    "enable_clam_bridge", "enable_dynamic_ntk_yarn",
    # OrchestratorConfig
    "tie_word_embeddings", "enable_mtp", "gradient_checkpointing", "chunked_ce",
    "enable_selective_checkpoint", "mup_enabled", "enable_speculative_decoding",
})

#: Extra overrides a flag needs to reach its code path; each dict is one more smoke case.
FLAG_CASES = {
    "enable_grouped_gemm": [
        dict(use_shared_expert_moe=False),
        dict(use_shared_expert_moe=False, num_experts_per_tok=1),
        dict(use_shared_expert_moe=False, num_experts=1, num_experts_per_tok=1),
    ],
    "quantized_kv_cache": [dict(kv_quant_dtype="int8"), dict(kv_quant_dtype="fp8")],
    "enable_cross_loop_attention": [{}, dict(gradient_checkpointing=True)],
    "enable_speculative_decoding": [{}, dict(max_draft_tokens=1, draft_loops=1)],
    "enable_loop_bypass": [{}, dict(gradient_checkpointing=True)],
    "enable_selective_checkpoint": [dict(gradient_checkpointing=True)],
}

#: (flag, value) pairs that EOSConfig must reject, with a phrase the error must contain.
REJECTED = {
    ("fuse_multiloop_attn", True): "fuse_multiloop_attn",
}


def _is_bool_field(group, name) -> bool:
    # Resolved hints catch string and PEP 604 (``bool | None``) annotations as well.
    return typing.get_type_hints(group)[name] in (bool, typing.Optional[bool])


def _bool_flags():
    return sorted({
        f.name for group in GROUPS for f in dataclasses.fields(group) if _is_bool_field(group, f.name)
    })


def _smoke_cases():
    cases = []
    for flag in _bool_flags():
        for value in (True, False):
            for i, extra in enumerate(FLAG_CASES.get(flag, [{}])):
                cases.append(pytest.param(flag, value, extra, id=f"{flag}={value}-{i}"))
    return cases


@pytest.fixture(scope="module")
def tok():
    return get_tokenizer()


def _cfg(**overrides) -> EOSConfig:
    return EOSConfig(**{**BASE, **overrides})


def _model(**overrides) -> EOSModel:
    torch.manual_seed(0)
    return EOSModel(_cfg(**overrides))


def _pack(tok, cfg):
    packer = RhenPacker(tok, isolate_branch_options=cfg.isolate_branch_options)
    return packer.pack("Customer reports a charge.", [("Category?", ["fraud", "billing"]),
                                                      ("Urgency?", ["low", "medium", "high"])])


def test_every_bool_flag_is_reviewed():
    flags = set(_bool_flags())
    assert flags - REVIEWED_FLAGS == set(), "new boolean config flags need a Task 9 smoke review"
    assert REVIEWED_FLAGS - flags == set(), "REVIEWED_FLAGS lists flags that no longer exist"
    assert {flag for flag, _ in REJECTED} <= flags
    assert set(FLAG_CASES) <= flags


@pytest.mark.parametrize("flag,value,extra", _smoke_cases())
def test_flag_runs_end_to_end_or_is_rejected(tok, flag, value, extra):
    overrides = {**extra, flag: value}
    if (flag, value) in REJECTED:
        with pytest.raises(ValueError, match=REJECTED[(flag, value)]):
            _cfg(**overrides)
        return

    cfg = _cfg(**overrides)
    torch.manual_seed(0)
    model = EOSModel(cfg)

    # LM path: forward + backward in training mode.
    model.train()
    ids = torch.randint(5, 1000, (2, 6))
    out = model(ids, labels=ids, num_loops=2)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    # Decision path: differentiable forward_rhen + backward.
    model.zero_grad(set_to_none=True)
    results = model.forward_rhen(_pack(tok, cfg))
    loss = -torch.stack([r["probs_tensor"].reshape(-1)[0].clamp_min(1e-9).log() for r in results]).sum()
    assert torch.isfinite(loss)
    loss.backward()

    # Inference: evaluate_rhen and a few generated tokens.
    model.eval()
    with torch.no_grad():
        decided = model.evaluate_rhen(_pack(tok, cfg))
    assert len(decided) == 2
    for res in decided:
        probs = torch.tensor(res["probabilities"])
        assert torch.isfinite(probs).all() and abs(float(probs.sum()) - 1.0) < 1e-4
    generated, _stats = model.generate(ids[:1, :4], max_new_tokens=3, temperature=0.0)
    assert generated.shape == (1, 7)


# ---------------------------------------------------------------------------
# M-04: quantized KV cache and Ring-MLA
# ---------------------------------------------------------------------------

def test_quantized_kv_cache_matches_plain_mla_without_a_cache():
    plain = _model().eval()
    quant = _model(quantized_kv_cache=True, kv_quant_dtype="int8").eval()
    assert isinstance(quant.pre_layers[0].self_attn, MultiLatentAttention)
    # Same parameters as the plain model, so checkpoints move between the two.
    quant.load_state_dict(plain.state_dict(), strict=True)
    ids = torch.randint(5, 1000, (1, 9))
    with torch.no_grad():
        a = plain(ids, num_loops=2).logits
        b = quant(ids, num_loops=2).logits
    assert torch.equal(a, b)


@pytest.mark.parametrize("dtype,store", [("int8", torch.int8), ("fp8", torch.float8_e4m3fn)])
def test_quantized_kv_cache_stores_quantized_latents_and_tracks_full_decoding(dtype, store):
    model = _model(quantized_kv_cache=True, kv_quant_dtype=dtype, enable_act=False).eval()
    assert model.supports_kv_cache()
    ids = torch.randint(5, 1000, (1, 8))
    with torch.no_grad():
        full = model(ids, num_loops=2).logits
        out = model(ids[:, :5], num_loops=2, use_cache=True)
        cache = out.past_key_values
        steps = [out.logits]
        for t in range(5, 8):
            out = model(ids[:, t:t + 1], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            steps.append(out.logits)
    cached = torch.cat(steps, dim=1)
    entry = cache.pre[0]
    stored = [t for t in entry if isinstance(t, torch.Tensor) and t.dtype == store]
    assert stored, f"the cache must hold {dtype} tensors, got {[getattr(t, 'dtype', t) for t in entry]}"
    # Prefill matches; decoding reads dequantized latents, so it is close but not equal.
    assert torch.allclose(cached[:, :5], full[:, :5], atol=1e-5)
    assert not torch.allclose(cached[:, 5:], full[:, 5:], atol=1e-7)
    rel = (cached - full).abs().max() / full.abs().max()
    assert float(rel) < 0.05


def test_quantized_kv_cache_rejects_unknown_dtype():
    with pytest.raises(ValueError, match="kv_quant_dtype"):
        _cfg(quantized_kv_cache=True, kv_quant_dtype="int4")


def test_quantizer_honours_int8_on_cpu():
    from rhen.optim.quantized_kv import QuantizedKVCache

    q = QuantizedKVCache(kv_lora_rank=8, num_heads=2, head_dim=4, quant_dtype="int8")
    assert q.quant_dtype == "int8"
    k = torch.randn(1, 2, 3, 4)
    (qk, _qv), _scales = q.quantize_kv_cache(k, k)
    assert qk.dtype == torch.int8


def test_fuse_multiloop_attn_is_rejected_with_a_clear_error():
    with pytest.raises(ValueError, match="Ring-MLA"):
        EOSConfig(fuse_multiloop_attn=True)


def test_ring_mla_single_process_accepts_a_packed_mask():
    from rhen.optim.ring_mla import RingMLAAttention

    attn = RingMLAAttention(_cfg())
    x = torch.randn(1, 6, 32)
    cos, sin = torch.ones(6, 8), torch.zeros(6, 8)
    mask = torch.zeros(1, 1, 6, 6)
    out, _ = attn(x, cos, sin, attention_mask=mask)
    assert out.shape == (1, 6, 32)
    # Without a mask the path stays causal: the first position ignores later tokens.
    y = x.clone()
    y[:, 5] += 1.0
    a, _ = attn(x, cos, sin)
    b, _ = attn(y, cos, sin)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-6)


def test_ring_mla_multi_process_path_fails_closed():
    from rhen.optim.ring_mla import RingMLAAttention

    attn = RingMLAAttention(_cfg())
    attn.ring_mla.world_size = 2
    with pytest.raises(NotImplementedError, match="Ring-MLA"):
        attn(torch.randn(1, 4, 32), torch.ones(4, 8), torch.zeros(4, 8))


# ---------------------------------------------------------------------------
# M-05: cross-loop attention
# ---------------------------------------------------------------------------

def _cross_loop_model():
    model = _model(enable_cross_loop_attention=True, enable_act=False, enable_thinking_budget=False)
    with torch.no_grad():
        model._core_block.cross_loop_attn.o_proj.weight.normal_(0, 0.5)
    return model


def test_cross_loop_attention_trains_two_steps():
    model = _cross_loop_model().train()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    ids = torch.randint(5, 1000, (2, 6))
    for _ in range(2):
        opt.zero_grad()
        out = model(ids, labels=ids, num_loops=3)
        out.loss.backward()
        opt.step()
    assert model._core_block.cross_loop_attn.q_proj.weight.grad is not None


def test_cross_loop_attention_is_causal():
    model = _cross_loop_model().eval()
    ids = torch.randint(5, 1000, (1, 6))
    edited = ids.clone()
    edited[0, 5] = (edited[0, 5] + 1) % 1000
    with torch.no_grad():
        a = model(ids, num_loops=3).logits
        b = model(edited, num_loops=3).logits
    assert (a[:, :5] - b[:, :5]).abs().max().item() < 1e-5
    assert (a[:, 5] - b[:, 5]).abs().max().item() > 0.0


def test_cross_loop_attention_handles_new_lengths_and_keeps_no_state():
    model = _cross_loop_model().eval()
    ids = torch.randint(5, 1000, (2, 6))
    with torch.no_grad():
        first = model(ids[:1, :4], num_loops=3).logits
        model(ids, num_loops=3)
        again = model(ids[:1, :4], num_loops=3).logits
    assert torch.equal(first, again)
    assert not [k for k in model.state_dict() if "memory_buffer" in k or "memory_valid" in k]


def test_cross_loop_attention_keeps_packed_branches_independent(tok):
    model = _cross_loop_model().eval()
    packer = RhenPacker(tok)
    q1, q2 = ("Category?", ["fraud", "billing"]), ("Urgency?", ["low", "medium", "high"])
    with torch.no_grad():
        both = model.evaluate_rhen(packer.pack("A charge.", [q1, q2]))
        only2 = model.evaluate_rhen(packer.pack("A charge.", [q2]))
    diff = max(abs(x - y) for x, y in zip(both[1]["probabilities"], only2[0]["probabilities"]))
    assert diff < 1e-5


# ---------------------------------------------------------------------------
# M-06: loop bypass router
# ---------------------------------------------------------------------------

def test_loop_bypass_trains_its_router():
    model = _model(enable_loop_bypass=True).train()
    ids = torch.randint(5, 1000, (2, 6))
    out = model(ids, labels=ids, num_loops=3)
    out.loss.backward()
    head = model._core_block.loop_bypass_router.loop_head
    assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0


def test_loop_bypass_router_rejects_steps_past_its_budget():
    from rhen.optim.advanced_loops import LoopBypassRouter

    router = LoopBypassRouter(hidden_size=8, max_loops=2)
    with pytest.raises(ValueError, match="step_idx"):
        router(torch.randn(1, 3, 8), 3)


# ---------------------------------------------------------------------------
# M-07: self-speculative decoding
# ---------------------------------------------------------------------------

SPEC_BASE = dict(enable_act=False, enable_thinking_budget=False)


def test_speculative_model_builds_without_registering_itself():
    model = _model(enable_speculative_decoding=True)
    assert not [k for k in model.state_dict() if "speculative_decoder" in k]
    assert all(m is not model for m in model.speculative_decoder.modules())
    clone = copy.deepcopy(model)
    assert clone.speculative_decoder.model is clone


@pytest.mark.parametrize("max_new_tokens", [1, 6, 9])
def test_speculative_greedy_matches_plain_greedy(max_new_tokens):
    spec = _model(enable_speculative_decoding=True, draft_loops=1, max_draft_tokens=3, **SPEC_BASE).eval()
    plain = _model(**SPEC_BASE).eval()
    plain.load_state_dict(spec.state_dict(), strict=True)
    ids = torch.randint(5, 1000, (2, 5))
    a, stats = spec.generate(ids, max_new_tokens=max_new_tokens, temperature=0.0, num_loops=3)
    b, _ = plain.generate(ids, max_new_tokens=max_new_tokens, temperature=0.0, num_loops=3,
                          use_kv_cache=False)
    assert a.shape == (2, 5 + max_new_tokens)
    assert torch.equal(a, b)
    assert all(s.get("speculative_decoding") for s in stats)
    assert max(s["drafted"] for s in stats) <= 3


def _spec_pair(**overrides):
    spec = _model(enable_speculative_decoding=True, draft_loops=1, max_draft_tokens=3, **overrides).eval()
    plain = _model(**overrides).eval()
    plain.load_state_dict(spec.state_dict(), strict=True)
    return spec, plain


@pytest.mark.parametrize("overrides,num_loops,reason", [
    (dict(), None, "thinking budget"),
    (dict(enable_act=False), None, "thinking budget"),
    (dict(enable_thinking_budget=False), 3, "ACT early stop"),
])
def test_speculative_falls_back_outside_its_exactness_conditions(caplog, overrides, num_loops, reason):
    spec, plain = _spec_pair(**overrides)
    if reason == "ACT early stop":
        # Make ACT halt early so early stop changes the result.
        for m in (spec, plain):
            for name, p in m.named_parameters():
                if "halt" in name and name.endswith("bias"):
                    p.data.fill_(10.0)
    torch.manual_seed(1)
    ids = torch.randint(5, 1000, (2, 5))
    with caplog.at_level("INFO", logger="rhen.optim.advanced_loops"):
        a, _ = spec.generate(ids, max_new_tokens=12, temperature=0.0, num_loops=num_loops)
        spec.generate(ids, max_new_tokens=2, temperature=0.0, num_loops=num_loops)
    b, _ = plain.generate(ids, max_new_tokens=12, temperature=0.0, num_loops=num_loops, use_kv_cache=False)
    assert torch.equal(a, b)
    messages = [r.getMessage() for r in caplog.records if reason in r.getMessage()]
    assert len(messages) == 1, [r.getMessage() for r in caplog.records]


def test_speculative_falls_back_past_the_context_window(caplog):
    spec, plain = _spec_pair(max_position_embeddings=16, **SPEC_BASE)
    ids = torch.randint(5, 1000, (1, 14))
    with caplog.at_level("INFO", logger="rhen.optim.advanced_loops"):
        a, _ = spec.generate(ids, max_new_tokens=10, temperature=0.0, num_loops=3)
    b, _ = plain.generate(ids, max_new_tokens=10, temperature=0.0, num_loops=3, use_kv_cache=False)
    assert torch.equal(a, b)
    assert any("max_position_embeddings" in r.getMessage() for r in caplog.records)


def test_speculative_sampling_returns_the_requested_length():
    model = _model(enable_speculative_decoding=True, max_draft_tokens=2, **SPEC_BASE).eval()
    torch.manual_seed(1)
    out, _ = model.generate(torch.randint(5, 1000, (1, 4)), max_new_tokens=7, temperature=0.8)
    assert out.shape == (1, 11)


def test_speculative_decoding_validates_its_knobs():
    with pytest.raises(ValueError, match="max_draft_tokens"):
        _cfg(enable_speculative_decoding=True, max_draft_tokens=0)
    with pytest.raises(ValueError, match="draft_loops"):
        _cfg(enable_speculative_decoding=True, draft_loops=0)


def test_max_draft_tokens_reaches_the_decoder():
    model = _model(enable_speculative_decoding=True, max_draft_tokens=5)
    assert model.speculative_decoder.max_draft_tokens == 5


# ---------------------------------------------------------------------------
# M-11: grouped-GEMM MoE
# ---------------------------------------------------------------------------

def _grouped_layer_mlp(**overrides):
    model = _model(use_shared_expert_moe=False, **overrides)
    mlp = model.pre_layers[0].mlp
    assert isinstance(mlp, GroupedGEMMWrapper)
    return mlp


def test_grouped_gemm_honours_top_k():
    mlp = _grouped_layer_mlp(num_experts_per_tok=1)
    seen = []
    original = mlp._fused_forward_cpu

    def spy(x, w, sel, rp):
        seen.append(tuple(sel.shape))
        return original(x, w, sel, rp)

    mlp._fused_forward_cpu = spy
    mlp(torch.randn(1, 5, 32))
    assert seen == [(5, 1)]


def test_grouped_gemm_runs_with_a_single_expert():
    mlp = _grouped_layer_mlp(num_experts=1, num_experts_per_tok=1)
    out, aux = mlp(torch.randn(1, 5, 32))
    assert out.shape == (1, 5, 32) and torch.isfinite(aux)


@pytest.mark.parametrize("top_k", [1, 2])
def test_grouped_gemm_matches_sparse_moe(top_k):
    cfg = _cfg(use_shared_expert_moe=False, num_experts_per_tok=top_k)
    torch.manual_seed(0)
    sparse = SparseMoESwiGLUFFN(cfg)
    grouped = _grouped_layer_mlp(num_experts_per_tok=top_k)
    with torch.no_grad():
        grouped.router.weight.copy_(sparse.router.weight)
        for i, expert in enumerate(sparse.experts):
            grouped.experts_gate[i].weight.copy_(expert.gate_proj.weight)
            grouped.experts_up[i].weight.copy_(expert.up_proj.weight)
            grouped.experts_down[i].weight.copy_(expert.down_proj.weight)
    x = torch.randn(2, 5, 32)
    out_s, aux_s = sparse(x)
    out_g, aux_g = grouped(x)
    assert torch.allclose(out_s, out_g, atol=1e-6)
    assert torch.allclose(aux_s, aux_g, atol=1e-6)
    assert all(getattr(d, "_residual_out", False) for d in grouped.experts_down)


# ---------------------------------------------------------------------------
# M-20: knobs with no effect
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key,value", [
    ("num_key_value_heads", 2),
    ("router_type", "sigmoid"),
    ("rhen_halt_confidence_threshold", 0.85),
])
def test_no_op_knobs_are_removed_with_a_future_warning(key, value):
    with pytest.warns(FutureWarning, match=key):
        cfg = EOSConfig(**{key: 99 if key != "router_type" else "softmax"})
    assert key not in vars(cfg)
    assert key not in cfg.to_dict()
    assert key not in EOSConfig.from_dict(cfg.to_dict()).to_dict()
    # A read-only deprecation property keeps reads working for one release: it warns and
    # returns the 1.0.0 default, whatever value was passed.
    with pytest.warns(FutureWarning, match=key):
        assert getattr(cfg, key) == value
    with pytest.raises(AttributeError):
        setattr(cfg, key, value)


def test_ring_size_warns_only_when_set():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        EOSConfig(ring_size=2)
    with pytest.warns(UserWarning, match="ring_size"):
        EOSConfig(ring_size=4)


def test_optim_submodules_are_reachable_as_attributes():
    import importlib
    import subprocess
    import sys

    code = (
        "import rhen.optim\n"
        "assert rhen.optim.quantized_kv.QuantizedMultiLatentAttention\n"
        "assert rhen.optim.ring_mla.RingMLAAttention\n"
        "assert rhen.optim.QuantizedMultiLatentAttention is rhen.optim.quantized_kv.QuantizedMultiLatentAttention\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    with pytest.raises(AttributeError):
        importlib.import_module("rhen.optim").no_such_name  # noqa: B018


def test_grouped_gemm_renormalises_given_router_weights():
    mlp = _grouped_layer_mlp(num_experts_per_tok=2)
    x = torch.randn(1, 5, 32)
    scores = torch.sigmoid(mlp.router(x.view(-1, 32)))
    seen = []
    original = mlp._fused_forward_cpu

    def spy(xf, w, sel, rp):
        seen.append(w)
        return original(xf, w, sel, rp)

    mlp._fused_forward_cpu = spy
    out_given, _ = mlp(x, router_weights=scores)
    out_internal, _ = mlp(x)
    assert torch.allclose(seen[0].sum(-1), torch.ones(5), atol=1e-5)
    assert torch.allclose(out_given, out_internal, atol=1e-6)


@pytest.mark.parametrize("overrides,module_path", [
    (dict(), "pre_layers.0.mlp.routed_experts.0"),
    (dict(), "pre_layers.0.mlp.shared_experts.0"),
    (dict(use_shared_expert_moe=False, enable_grouped_gemm=False), "pre_layers.0.mlp.experts.0"),
])
def test_moe_intermediate_size_sets_the_expert_width(overrides, module_path):
    model = _model(moe_intermediate_size=24, **overrides)
    expert = model.get_submodule(module_path)
    assert expert.gate_proj.out_features == 24
    # The dense FFN keeps intermediate_size.
    dense = _model(use_moe=False).pre_layers[0].mlp
    assert dense.gate_proj.out_features == 64


def test_moe_intermediate_size_sets_the_grouped_gemm_width():
    mlp = _grouped_layer_mlp(moe_intermediate_size=24)
    assert mlp.experts_gate[0].out_features == 24
