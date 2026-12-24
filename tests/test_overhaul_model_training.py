"""Task 8 regressions: model training-path correctness.

M-03  enable_rhen=False decisions are deterministic and use a trained pointer head.
M-08  selective checkpointing keeps decision gradients and every Rhen loss term.
M-09  MTP gives a finite loss on all-ignored targets and is teacher-forced on input_ids.
M-10  JSON (list) extract labels are honoured; malformed labels raise.
M-12  post_init keeps the intended init of step modulation, ACT and the loop router.
M-14  num_loops is validated.
M-15  the ACT geometric-prior KL is non-negative.
M-17  muP init reads the muP config fields.
M-18  tokenizer cache is per path; the custom BPE decodes and needs an explicit save path.
M-19  an untied lm_head stays off Muon.
Also: collated forward_rhen over items of different lengths equals per-item results.
"""
import json
import logging
import os
import sys

import pytest
import torch

from rhen.config import EOSConfig
from rhen.model import EOSModel
from rhen.rhen_loss import compute_rhen_multi_task_loss
from rhen.rhen_packer import RhenPacker
from rhen.tokenizer import DEFAULT_TOKENIZER_DIR, build_custom_bpe_tokenizer, get_tokenizer

sys.path.insert(0, os.path.dirname(__file__))
from test_regressions_model import _tiny  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore")

TOL = 1e-5
STATE = "Card charged twice at the store."
QUESTIONS = [("Category?", ["fraud", "billing", "lost"]), ("Urgent?", ["yes", "no"])]


@pytest.fixture(scope="module")
def tok():
    return get_tokenizer()


# ----------------------------------------------------------------------------------------
# M-03
# ----------------------------------------------------------------------------------------

def test_rhen_disabled_decisions_are_deterministic_and_trainable(tok):
    torch.manual_seed(0)
    model = EOSModel(EOSConfig.from_effort("low", enable_rhen=False)).eval()
    packed = RhenPacker(tok).pack(STATE, QUESTIONS)
    with torch.no_grad():
        a = model.evaluate_rhen(packed)
        b = model.evaluate_rhen(packed)
    for ra, rb in zip(a, b):
        assert ra["probabilities"] == rb["probabilities"]

    head_params = {id(p) for p in model.fallback_pointer_head.parameters()}
    assert head_params and head_params <= {id(p) for p in model.parameters()}
    results = model.train().forward_rhen(packed)
    results[0]["logits_tensor"].sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.fallback_pointer_head.parameters()
    )


def test_rhen_enabled_model_has_no_fallback_head():
    model = EOSModel(_tiny())
    assert model.fallback_pointer_head is None
    assert not any(k.startswith("fallback_pointer_head") for k in model.state_dict())


# ----------------------------------------------------------------------------------------
# M-08
# ----------------------------------------------------------------------------------------

def _ckpt_run(tok, effort, checkpointing):
    torch.manual_seed(0)
    cfg = EOSConfig.from_effort(
        effort,
        gradient_checkpointing=checkpointing,
        enable_selective_checkpoint=checkpointing,
        loop_dropout_prob=0.0,
    )
    model = EOSModel(cfg).train()
    packed = RhenPacker(tok).pack(STATE, QUESTIONS)
    loss, breakdown = compute_rhen_multi_task_loss(
        model, packed, [1, 0], torch.device("cpu"), ddpo_pairs=[(1, 0)], compute_perm_loss=True
    )
    loss.backward()
    grads = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            grads[name.replace("recurrent_core.core.", "recurrent_core.")] = p.grad.clone()
    return loss.item(), breakdown, grads


@pytest.mark.parametrize("effort", ["low", "medium"])
def test_selective_checkpointing_matches_plain_decision_training(tok, effort):
    loss0, bd0, g0 = _ckpt_run(tok, effort, False)
    loss1, bd1, g1 = _ckpt_run(tok, effort, True)
    assert sorted(bd0) == sorted(bd1)
    assert "rhen_ortho" in bd1 and "rhen_perm" in bd1
    assert abs(loss0 - loss1) < TOL
    assert sorted(g0) == sorted(g1)
    for name in g0:
        assert torch.allclose(g0[name], g1[name], atol=TOL, rtol=1e-4), name


def test_checkpoint_snapshot_includes_rhen_slot_state():
    from rhen.optim.checkpoint import _LOOP_STATE_ATTRS

    assert ("rhen", "_active_slots") in _LOOP_STATE_ATTRS
    assert ("rhen", "trajectory_buffer") in _LOOP_STATE_ATTRS


# ----------------------------------------------------------------------------------------
# M-09
# ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("chunked", [True, False])
@pytest.mark.parametrize("which", ["all_ignored", "only_label_1"])
def test_mtp_loss_is_finite_when_targets_are_ignored(chunked, which):
    torch.manual_seed(0)
    model = EOSModel(_tiny(enable_mtp=True, chunked_ce=chunked)).train()
    ids = torch.randint(0, 64, (2, 8))
    labels = torch.full_like(ids, -100)
    if which == "only_label_1":
        labels[:, 1] = 5
    out = model(ids, labels=labels, num_loops=2)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name


def test_mtp_is_teacher_forced_on_input_ids():
    torch.manual_seed(0)
    model = EOSModel(_tiny(enable_mtp=True)).train()
    ids = torch.randint(1, 64, (1, 8))
    labels = ids.clone()
    labels[:, :4] = -100  # masked prompt
    seen = {}
    orig = model.mtp_head.forward

    def spy(trunk, next_emb, *args, **kwargs):
        seen["next_emb"] = next_emb.detach().clone()
        return orig(trunk, next_emb, *args, **kwargs)

    model.mtp_head.forward = spy
    model(ids, labels=labels, num_loops=2)
    expected = model.embed_tokens(ids[:, 1:-1]).detach()
    assert torch.equal(seen["next_emb"], expected)


# ----------------------------------------------------------------------------------------
# M-10
# ----------------------------------------------------------------------------------------

def _extract_setup(tok):
    torch.manual_seed(0)
    model = EOSModel(EOSConfig.from_effort("low")).eval()
    packed = RhenPacker(tok).pack(
        "Order 12345 was delayed by the courier.",
        [("order_id", [], "extract", {"slot_name": "order_id"})],
    )
    return model, packed, model.evaluate_rhen(packed)


def test_list_extract_label_is_used(tok):
    model, packed, res = _extract_setup(tok)
    losses = {}
    for name, lbl in [("tuple", (3, 5)), ("list", json.loads("[3, 5]")), ("zero", (0, 0))]:
        _, bd = compute_rhen_multi_task_loss(model, packed, [lbl], torch.device("cpu"), precomputed_results=res)
        losses[name] = bd["b0_extract_span"]
    assert losses["list"] == pytest.approx(losses["tuple"], abs=1e-6)
    assert losses["list"] != pytest.approx(losses["zero"], abs=1e-3)


@pytest.mark.parametrize("bad", [3, [1, 2, 3], "3,5", None])
def test_malformed_extract_label_raises(tok, bad):
    model, packed, res = _extract_setup(tok)
    with pytest.raises((ValueError, TypeError)):
        compute_rhen_multi_task_loss(model, packed, [bad], torch.device("cpu"), precomputed_results=res)


# ----------------------------------------------------------------------------------------
# M-12
# ----------------------------------------------------------------------------------------

def test_post_init_keeps_custom_inits():
    torch.manual_seed(0)
    model = EOSModel(_tiny(enable_act=True, enable_adaptive_loop_router=True, use_step_modulation=True))
    sm = model._core_block.step_mod
    x = torch.randn(1, 5, 32)
    assert (sm(x, 1) - x).abs().max().item() == 0.0, "step modulation must be the identity at init"
    assert torch.all(sm.step_embedding.weight == 0)
    assert torch.all(sm.adapter.gate.weight == 0)
    assert model.act_halting.gate.bias.item() == -1.0
    assert model.adaptive_loop_router.halt_proj.bias.item() == -1.0


def test_step_adapter_is_not_dead_at_init():
    torch.manual_seed(0)
    model = EOSModel(_tiny(use_step_modulation=True)).train()
    ids = torch.randint(0, 64, (1, 6))
    out = model(ids, labels=ids, num_loops=2)
    out.loss.backward()
    sm = model._core_block.step_mod
    assert sm.step_embedding.weight.grad.abs().sum() > 0
    assert sm.adapter.gate.weight.grad.abs().sum() > 0, "a zero gate with a zero lora_A never trains"


# ----------------------------------------------------------------------------------------
# M-14
# ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0, 4, -1, True, 2.5])
def test_forward_rejects_bad_num_loops(bad):
    model = EOSModel(_tiny(enable_act=True)).eval()
    ids = torch.randint(0, 64, (1, 5))
    with pytest.raises((ValueError, TypeError)):
        model(ids, num_loops=bad)


@pytest.mark.parametrize("bad", [0, 99])
def test_forward_rhen_rejects_bad_num_loops(tok, bad):
    model = EOSModel(EOSConfig.from_effort("low")).eval()
    packed = RhenPacker(tok).pack(STATE, QUESTIONS[:1])
    with pytest.raises(ValueError):
        model.forward_rhen(packed, num_loops=bad)
    with pytest.raises(ValueError):
        model.evaluate_rhen(packed, num_loops=bad)


def test_valid_num_loops_still_work():
    model = EOSModel(_tiny()).eval()
    ids = torch.randint(0, 64, (1, 5))
    for n in (1, 3):
        assert torch.isfinite(model(ids, num_loops=n).logits).all()


# ----------------------------------------------------------------------------------------
# M-15
# ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("bias", [-3.0, 0.0, 3.0])
def test_act_prior_kl_is_non_negative(bias):
    torch.manual_seed(0)
    model = EOSModel(_tiny(enable_act=True, act_early_stop=False)).train()
    model.act_halting.gate.bias.data.fill_(bias)
    ids = torch.randint(0, 64, (2, 8))
    _, _, stats = model(ids, labels=ids, num_loops=3, output_loop_stats=True)
    assert stats["act_prior_loss"] >= -1e-7


# ----------------------------------------------------------------------------------------
# M-17
# ----------------------------------------------------------------------------------------

def test_mup_init_reads_config_fields():
    stds = []
    for base_hidden in (32, 4096):
        torch.manual_seed(0)
        model = EOSModel(_tiny(mup_enabled=True, mup_base_hidden=base_hidden))
        stds.append(model.embed_tokens.weight.std().item())
    assert stds[1] > 5 * stds[0]


def test_create_mup_config_defaults_to_config_fields():
    from rhen.optim.mup import create_mup_config

    cfg = _tiny(mup_enabled=True, mup_base_hidden=256, mup_base_loops=8, lr_scale_factor=0.5)
    mc = create_mup_config(cfg)
    assert (mc.base_hidden, mc.base_loops, mc.lr_scale_factor) == (256, 8, 0.5)
    mc2 = create_mup_config(cfg, base_hidden=64)
    assert mc2.base_hidden == 64


# ----------------------------------------------------------------------------------------
# M-18
# ----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def custom_bpe(tmp_path_factory):
    d = tmp_path_factory.mktemp("tok")
    corpus = d / "c.txt"
    corpus.write_text("hello world this is a tiny corpus for testing\n" * 50)
    tok = build_custom_bpe_tokenizer([str(corpus)], vocab_size=300, save_path=str(d / "bpe"))
    return tok, str(d / "bpe"), str(corpus)


def test_custom_bpe_decodes(custom_bpe):
    tok, _, _ = custom_bpe
    assert tok.decode(tok.encode("hello world")).strip() == "hello world"


def test_get_tokenizer_caches_per_path(custom_bpe):
    tok, path, _ = custom_bpe
    default = get_tokenizer()
    custom = get_tokenizer(path)
    assert custom is not default
    assert custom.vocab_size == tok.vocab_size
    assert get_tokenizer(path) is custom
    assert get_tokenizer() is default


def test_build_custom_bpe_requires_explicit_save_path(custom_bpe, monkeypatch):
    import inspect

    import rhen.tokenizer as tokmod

    _, _, corpus = custom_bpe
    assert inspect.signature(build_custom_bpe_tokenizer).parameters["save_path"].default is None

    # Never let this test write into the bundled assets, even on code without the guard.
    def no_write(*args, **kwargs):
        raise AssertionError("build_custom_bpe_tokenizer tried to write a directory")

    monkeypatch.setattr(tokmod.os, "makedirs", no_write)
    with pytest.raises(ValueError):
        build_custom_bpe_tokenizer([corpus], vocab_size=300, save_path=None)
    with pytest.raises(ValueError):
        build_custom_bpe_tokenizer([corpus], vocab_size=300, save_path=DEFAULT_TOKENIZER_DIR)


# ----------------------------------------------------------------------------------------
# M-19
# ----------------------------------------------------------------------------------------

def test_untied_lm_head_is_not_in_muon_group():
    from rhen.optimizers import split_parameters

    model = EOSModel(_tiny(tie_word_embeddings=False))
    muon, decay, _ = split_parameters(model)
    head = model.get_output_embeddings().weight
    assert all(p is not head for p in muon)
    assert any(p is head for p in decay)


# ----------------------------------------------------------------------------------------
# Collated variable-length forward_rhen
# ----------------------------------------------------------------------------------------

def _tensor_keys(res):
    return [k for k, v in res.items() if isinstance(v, torch.Tensor)]


@pytest.mark.parametrize("isolate", [False, True])
def test_collated_variable_length_forward_rhen_matches_per_item(tok, isolate):
    from rhen.research.data import collate_packed_sequences

    torch.manual_seed(0)
    model = EOSModel(EOSConfig.from_effort("medium", isolate_branch_options=isolate)).eval()
    packer = RhenPacker(tok)
    a = packer.pack("short state", [("Route", ["A", "B"]), ("Why", ["x", "y", "z"])])
    b = packer.pack(
        "a much longer state with many more tokens in it",
        [("Route the ticket now", ["alpha option", "B"]), ("Why", ["x", "a longer y", "z"])],
    )
    assert a.input_ids.shape[-1] != b.input_ids.shape[-1]
    with torch.no_grad():
        ra = model.forward_rhen(a)
        rb = model.forward_rhen(b)
        rab = model.forward_rhen(collate_packed_sequences([a, b]))
    assert len(rab) == len(ra) == len(rb)
    for br_ab, br_a, br_b in zip(rab, ra, rb):
        for key in ("probs_tensor", "logits_tensor", "scores_tensor", "temperature_tensor"):
            batched = br_ab[key]
            assert batched.shape[0] == 2
            assert torch.isfinite(batched).all(), key
            assert torch.allclose(batched[0:1], br_a[key], atol=TOL), key
            assert torch.allclose(batched[1:2], br_b[key], atol=TOL), key
        assert br_ab["probabilities"] == pytest.approx(br_a["probabilities"], abs=TOL)


def test_collated_variable_length_extract_and_kv_latent(tok):
    from rhen.research.data import collate_packed_sequences

    torch.manual_seed(0)
    model = EOSModel(EOSConfig.from_effort("low")).eval()
    packer = RhenPacker(tok)
    qs = [("order_id", [], "extract", {"slot_name": "order_id"}), ("Route", ["A", "B"])]
    a = packer.pack("Order 1 late.", qs)
    b = packer.pack("Order 12345 was delayed by the courier again.", qs)
    with torch.no_grad():
        ra = model.forward_rhen(a)
        rb = model.forward_rhen(b)
        rab = model.forward_rhen(collate_packed_sequences([a, b]))
    la, lb = a.state_length, b.state_length
    for key in ("start_logits", "end_logits"):
        assert torch.allclose(rab[0][key][0:1, :la], ra[0][key], atol=TOL)
        assert torch.allclose(rab[0][key][1:2, :lb], rb[0][key], atol=TOL)
    kv = rab[1]["kv_state_latent"]
    assert torch.allclose(kv[1:2, :lb], rb[1]["kv_state_latent"], atol=TOL)
    mask = rab[1]["kv_state_mask"]
    assert mask[0, :la].all() and not mask[0, la:].any() and mask[1, :lb].all()
    # Rescoring with the padded latent and its mask reproduces the per-item scores.
    head = model._core_block.rhen.pointer_head
    with torch.no_grad():
        rescored = head(rab[1]["q_layers"], rab[1]["opt_layers"], kv_latent=kv, kv_mask=mask)
    assert torch.allclose(rescored[0:1], ra[1]["logits_tensor"], atol=TOL)


def test_collated_variable_length_forward_rhen_backward_is_finite(tok):
    from rhen.research.data import collate_packed_sequences

    torch.manual_seed(0)
    model = EOSModel(EOSConfig.from_effort("low")).train()
    packer = RhenPacker(tok)
    a = packer.pack("short", [("Route", ["A", "B"])])
    b = packer.pack("a longer state here", [("Route", ["A", "B"])])
    res = model.forward_rhen(collate_packed_sequences([a, b]))
    res[0]["logits_tensor"].sum().backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name


def test_collated_items_with_different_branch_structure_raise(tok):
    from rhen.research.data import collate_packed_sequences

    model = EOSModel(EOSConfig.from_effort("low")).eval()
    packer = RhenPacker(tok)
    a = packer.pack("short state", [("Route", ["A", "B"])])
    b = packer.pack("longer state text", [("Route", ["A", "B"]), ("Why", ["x", "y"])])
    with pytest.raises(ValueError, match="branch structure"):
        model.forward_rhen(collate_packed_sequences([a, b]))


def test_collate_padded_rows_attend_to_themselves(tok):
    from rhen.research.data import collate_packed_sequences

    packer = RhenPacker(tok)
    a = packer.pack("short", [("Route", ["A", "B"])])
    b = packer.pack("a much longer state for padding", [("Route", ["A", "B"])])
    c = collate_packed_sequences([a, b])
    la = a.input_ids.shape[-1]
    rows = c.attention_mask[0, 0, la:]
    assert torch.isfinite(rows.max(dim=-1).values).all(), "a padded row with no key gives NaN"
    assert (c.attention_mask[0, 0, :la, la:] == float("-inf")).all()


def test_collate_mixed_options_isolated_fails_closed(tok):
    from rhen.research.data import collate_packed_sequences

    a = RhenPacker(tok, isolate_branch_options=True).pack("s", [("Route", ["A", "B"])])
    b = RhenPacker(tok, isolate_branch_options=False).pack("s", [("Route", ["A", "B"])])
    assert a.options_isolated is True and b.options_isolated is False
    assert collate_packed_sequences([a, b]).options_isolated is False
    assert collate_packed_sequences([a, a]).options_isolated is True


def test_forward_rhen_rejects_state_length_list_of_wrong_size(tok):
    from rhen.research.data import collate_packed_sequences

    model = EOSModel(EOSConfig.from_effort("low")).eval()
    packer = RhenPacker(tok)
    a = packer.pack("same", [("Route", ["A", "B"])])
    c = collate_packed_sequences([a, a])
    c.batch_state_lengths = [a.state_length]
    with pytest.raises(ValueError, match="batch_state_lengths"):
        model.forward_rhen(c)


# ----------------------------------------------------------------------------------------
# bf16 autocast: MoE index_add_ dtypes
# ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("cls_name", ["SparseMoESwiGLUFFN", "SharedExpertFineGrainedMoE"])
def test_moe_forward_under_bf16_autocast(cls_name):
    import rhen.model as model_mod

    torch.manual_seed(0)
    cfg = _tiny(num_experts=4, num_experts_per_tok=2)
    moe = getattr(model_mod, cls_name)(cfg)
    x = torch.randn(2, 5, cfg.hidden_size)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, _ = moe(x)
    assert out.shape == x.shape
    assert torch.isfinite(out.float()).all()


def test_model_forward_under_bf16_autocast():
    torch.manual_seed(0)
    model = EOSModel(_tiny()).train()
    ids = torch.randint(0, 64, (2, 6))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(ids, labels=ids, num_loops=2)
    assert torch.isfinite(out.loss.float())
    out.loss.backward()


def test_rhen_eval_bf16_end_to_end(tmp_path):
    """Unstubbed: tiny preset, ``rhen-eval --precision bf16`` completes and writes its report."""
    from cli import eval as rhen_eval
    from cli import tasks

    data_dir = tmp_path / "data"
    tasks.run([
        "--out-dir", str(data_dir), "--train", "2", "--val", "2", "--test", "2", "--ood", "2", "--quiet",
    ])
    report_path = tmp_path / "report.json"
    code = rhen_eval.run([
        "--decision-dir", str(data_dir),
        "--preset", "tiny",
        "--device", "cpu",
        "--precision", "bf16",
        "--limit", "2",
        "--out", str(report_path),
        "--quiet",
    ])
    assert code == 0
    report = json.loads(report_path.read_text())
    assert report["precision"] == "bf16"
    assert "decisions" in report and "test" in report["decisions"]["splits"]


# ----------------------------------------------------------------------------------------
# Review fixes: old enable_rhen=False checkpoints, resume, metadata, numpy num_loops
# ----------------------------------------------------------------------------------------

def _save_old_rhen_disabled_checkpoint(path):
    cfg = EOSConfig.from_effort("low", enable_rhen=False)
    torch.manual_seed(0)
    model = EOSModel(cfg)
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("fallback_pointer_head")}
    os.makedirs(path, exist_ok=True)
    torch.save(state, os.path.join(path, "model.pt"))
    with open(os.path.join(path, "model_config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, default=str)
    return model, state


def test_state_dict_without_fallback_head_keys_loads_with_warning(caplog):
    cfg = EOSConfig.from_effort("low", enable_rhen=False)
    old = EOSModel(cfg)
    state = {k: v for k, v in old.state_dict().items() if not k.startswith("fallback_pointer_head")}
    torch.manual_seed(1)
    new = EOSModel(cfg)
    before = {k: v.clone() for k, v in new.fallback_pointer_head.state_dict().items()}
    with caplog.at_level(logging.WARNING):
        new.load_state_dict(state, strict=True)
    assert any("fallback_pointer_head" in r.getMessage() for r in caplog.records)
    for k, v in new.fallback_pointer_head.state_dict().items():
        assert torch.equal(v, before[k])
    assert torch.equal(new.embed_tokens.weight, old.embed_tokens.weight)


def test_partial_fallback_head_keys_still_fail_strict_loading():
    cfg = EOSConfig.from_effort("low", enable_rhen=False)
    model = EOSModel(cfg)
    state = model.state_dict()
    state.pop("fallback_pointer_head.head_logits")
    with pytest.raises(RuntimeError, match="fallback_pointer_head"):
        EOSModel(cfg).load_state_dict(state, strict=True)


def test_old_rhen_disabled_checkpoint_loads_through_inference(tmp_path):
    from rhen.research.inference import load_model

    old, _ = _save_old_rhen_disabled_checkpoint(str(tmp_path / "ck"))
    model = load_model(str(tmp_path / "ck"), torch.device("cpu"))
    assert torch.equal(model.embed_tokens.weight, old.embed_tokens.weight)


def test_resume_with_mismatched_optimizer_groups_is_a_clear_error(tmp_path):
    from rhen.research import checkpointing as ckpt
    from rhen.research import distributed as distmod
    from rhen.research.errors import UserInputError

    path = str(tmp_path / "ck")
    old, _ = _save_old_rhen_disabled_checkpoint(path)
    # The old run's optimizer covered only the parameters the old model had.
    old_params = [p for n, p in old.named_parameters() if not n.startswith("fallback_pointer_head")]
    old_opt = torch.optim.AdamW(old_params, lr=1e-3)
    torch.save({"optimizers": [old_opt.state_dict()], "schedulers": [], "scaler": None},
               os.path.join(path, "optimizers.pt"))
    with open(os.path.join(path, "trainer_state.json"), "w", encoding="utf-8") as fh:
        json.dump({"step": 1}, fh)

    model = EOSModel(EOSConfig.from_effort("low", enable_rhen=False))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with pytest.raises(UserInputError, match="init_from"):
        ckpt.load_checkpoint(path, model, model, [opt], [], None, distmod.DistributedContext())


def test_branch_layout_comparison_handles_tensor_metadata(tok):
    from rhen.research.data import collate_packed_sequences

    model = EOSModel(EOSConfig.from_effort("low")).eval()
    packer = RhenPacker(tok)
    a = packer.pack("same state", [("Route", ["A", "B"])])
    b = packer.pack("same state", [("Route", ["A", "B"])])
    a.branches[0].metadata = {"w": torch.tensor([1.0, 2.0])}
    b.branches[0].metadata = {"w": torch.tensor([1.0, 2.0])}
    with torch.no_grad():
        out = model.forward_rhen(collate_packed_sequences([a, b]))
    assert out[0]["probs_tensor"].shape[0] == 2


def test_num_loops_accepts_numpy_integers():
    np = pytest.importorskip("numpy")
    model = EOSModel(_tiny()).eval()
    ids = torch.randint(0, 64, (1, 5))
    assert torch.isfinite(model(ids, num_loops=np.int64(2)).logits).all()
    with pytest.raises(ValueError):
        model(ids, num_loops=np.int64(0))
    with pytest.raises(TypeError):
        model(ids, num_loops=np.bool_(True))
