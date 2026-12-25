"""Regression tests for trainer and sweep robustness (audit P2-P4, P11-P15, P19)."""

import json
import os
import signal
import sys

import pytest

from cli import train as cli_train
from rhen.research import checkpointing as ckpt
from rhen.research import sweep
from rhen.research.train import Trainer, TrainConfig

EXAMPLE = {"state": {"x": 1}, "questions": [{"question": "q", "options": ["a", "b"], "primitive": "choice", "label": 0}]}


@pytest.fixture
def data(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(dict(EXAMPLE, state={"x": i})) + "\n" for i in range(4)))
    return str(path)


def make_cfg(tmp_path, data, **kw):
    base = dict(
        run_dir=str(tmp_path / "run"), preset="tiny", decision_train=data, decision_batch_size=2,
        max_steps=1, warmup_steps=0, schedule="constant", eval_every=0, save_every=1, log_every=1,
        device="cpu", precision="fp32",
    )
    base.update(kw)
    return TrainConfig(**base)


def read_json(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as fh:
        return json.load(fh)


def steps_on_disk(run_dir):
    return sorted(d for d in os.listdir(os.path.join(run_dir, "checkpoints")) if d.startswith("step_"))


# -- P2 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("field", ["decision_train", "decision_val"])
def test_empty_decision_file_raises(tmp_path, data, field):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n")
    with pytest.raises(ValueError, match="no examples"):
        Trainer(make_cfg(tmp_path, data, **{field: str(empty)}))


# -- P3 ------------------------------------------------------------------------------------------
def test_unknown_model_override_is_named_with_a_suggestion():
    cfg = TrainConfig(decision_train="x", model_overrides={"hidden_siz": 32})
    with pytest.raises(ValueError, match=r"hidden_siz.*hidden_size"):
        cfg.validate()


def test_known_and_legacy_model_overrides_are_accepted():
    TrainConfig(decision_train="x", model_overrides={
        "hidden_size": 32, "isolate_branch_options": True, "effort": "low", "use_triton": False,
        "vocab_size": 1000,
    }).validate()


# -- P4 ------------------------------------------------------------------------------------------
def test_resume_never_refuses_a_used_run_dir(tmp_path, data):
    cfg = make_cfg(tmp_path, data, max_steps=2, save_every=2, keep_last=1)
    Trainer(cfg).fit()
    with pytest.raises(ValueError, match="already holds checkpoints"):
        Trainer(make_cfg(tmp_path, data, max_steps=1, keep_last=1, resume="never"))
    assert ckpt.latest_checkpoint(cfg.run_dir).endswith("step_00000002")


def test_prune_never_removes_the_checkpoint_just_written(tmp_path):
    for step in (2, 4, 6):
        os.makedirs(ckpt.checkpoint_dir(str(tmp_path), step))
    ckpt._prune(str(tmp_path), 1, 4)
    assert steps_on_disk(str(tmp_path)) == ["step_00000004", "step_00000006"]


@pytest.mark.parametrize("name", ["step_00000009", ""])
def test_dangling_latest_pointer_raises(tmp_path, name):
    os.makedirs(tmp_path / "checkpoints")
    (tmp_path / "checkpoints" / "latest").write_text(name)
    with pytest.raises(FileNotFoundError, match="latest"):
        ckpt.latest_checkpoint(str(tmp_path))


# -- P11 -----------------------------------------------------------------------------------------
def test_resume_applies_and_records_changed_hyperparameters(tmp_path, data):
    Trainer(make_cfg(tmp_path, data, lr=1e-3)).fit()
    cfg = make_cfg(tmp_path, data, lr=1e-2, weight_decay=0.5, max_steps=2)
    trainer = Trainer(cfg)
    assert trainer.step == 1
    assert [g["lr"] for g in trainer.optimizers[0].param_groups] == [1e-2, 1e-2]
    assert trainer.optimizers[0].param_groups[0]["weight_decay"] == 0.5
    stats = trainer.train_step()
    assert stats["lr"] == 1e-2
    assert read_json(cfg.run_dir, "train_config.json")["lr"] == 1e-2
    manifest = read_json(cfg.run_dir, "manifest.json")
    assert manifest["train_config"]["lr"] == 1e-2
    assert manifest["resumes"][-1]["changed"]["lr"] == [1e-3, 1e-2]


def test_resume_refuses_a_changed_optimizer(tmp_path, data):
    Trainer(make_cfg(tmp_path, data)).fit()
    with pytest.raises(ValueError, match="optimizer"):
        Trainer(make_cfg(tmp_path, data, optimizer="muon", max_steps=2))


# -- P12, P15 ------------------------------------------------------------------------------------
def test_rerunning_a_finished_run_keeps_final_metrics(tmp_path, data):
    cfg = make_cfg(tmp_path, data, decision_val=data, eval_every=1, eval_decision_examples=1)
    first = Trainer(cfg).fit()
    assert first["eval"]
    final_path = os.path.join(cfg.run_dir, "final_metrics.json")
    before = read_json(final_path)
    assert Trainer(cfg).fit() == before
    assert read_json(final_path) == before
    os.remove(final_path)  # e.g. killed between the last checkpoint and the final write
    assert Trainer(cfg).fit()["eval"]
    assert read_json(final_path)["eval"]


def test_save_every_zero_still_saves_the_final_step(tmp_path, data):
    cfg = make_cfg(tmp_path, data, max_steps=2, save_every=0)
    Trainer(cfg).fit()
    assert steps_on_disk(cfg.run_dir) == ["step_00000002"]


# -- P13 -----------------------------------------------------------------------------------------
def _interrupt_after_first_step(monkeypatch, interrupt):
    original = Trainer.train_step

    def train_step(self):
        stats = original(self)
        interrupt()
        return stats

    monkeypatch.setattr(Trainer, "train_step", train_step)


def _cli_args(tmp_path, data):
    return ["--train-data", data, "--run-dir", str(tmp_path / "run"), "--max-steps", "5",
            "--save-every", "1000", "--batch-size", "2", "-d", "cpu", "--precision", "fp32"]


def test_ctrl_c_saves_a_checkpoint_before_claiming_so(tmp_path, data, monkeypatch, capsys):
    handler = signal.getsignal(signal.SIGINT)
    _interrupt_after_first_step(monkeypatch, lambda: signal.raise_signal(signal.SIGINT))
    assert cli_train.run(_cli_args(tmp_path, data)) == 130
    saved = ckpt.latest_checkpoint(str(tmp_path / "run"))
    assert saved.endswith("step_00000001")
    assert f"Saved checkpoint to {saved}" in capsys.readouterr().out
    assert signal.getsignal(signal.SIGINT) is handler


def test_hard_interrupt_does_not_claim_a_checkpoint(tmp_path, data, monkeypatch, capsys):
    def interrupt():
        raise KeyboardInterrupt

    _interrupt_after_first_step(monkeypatch, interrupt)
    assert cli_train.run(_cli_args(tmp_path, data)) == 130
    out = capsys.readouterr().out
    assert "No checkpoint was saved" in out and "Saved checkpoint" not in out


# -- P14 -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("field,value", [
    ("lr", -1), ("lr", "abc"), ("lr", float("nan")), ("muon_lr", 0), ("log_every", 0),
    ("warmup_steps", -5), ("decision_batch_size", 2.5), ("preset", "zzz"), ("device", "zzz"),
    ("device", "cuda:x"), ("precision", "zzz"), ("grad_clip", 0), ("seq_len", 0),
    ("eval_decision_examples", -1), ("eval_every", -1), ("save_every", -1), ("model_overrides", 5),
    ("max_steps", True), ("compile", "False"), ("beta1", 1.0), ("weight_decay", -0.1),
    ("order_consistency_coef", -1), ("decision_num_loops", 0), ("seed", "a"),
])
def test_bad_values_are_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        TrainConfig(**{"decision_train": "x", field: value}).validate()


@pytest.mark.parametrize("field", ["decision_train", "decision_val", "lm_data", "init_from", "resume", "tokenizer_path"])
def test_missing_paths_are_rejected_when_checked(tmp_path, data, field):
    cfg = make_cfg(tmp_path, data, **{field: str(tmp_path / "bogus" / "x")})
    cfg.validate()  # configs can be inspected on a machine without the data
    with pytest.raises(ValueError, match=field):
        cfg.validate(check_paths=True)


def test_dry_run_rejects_missing_train_data(tmp_path, capsys):
    assert cli_train.run(["--dry-run", "--train-data", str(tmp_path / "nope.jsonl")]) == 1
    assert "nope.jsonl" in capsys.readouterr().err


# -- P19 -----------------------------------------------------------------------------------------
@pytest.fixture
def fake_runs(monkeypatch):
    """Stand in for the training subprocess: record the call and write its final metrics."""
    calls = []

    def run(cmd):
        sets = dict(cmd[i + 1].split("=", 1) for i, a in enumerate(cmd) if a == "--set")
        run_dir = json.loads(sets["run_dir"])
        calls.append(run_dir)
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "final_metrics.json"), "w", encoding="utf-8") as fh:
            json.dump({"eval": {"lm_loss": float(sets.get("max_steps", 2))}}, fh)

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setattr(sweep.subprocess, "run", run)
    return calls


def test_sweep_does_not_reuse_results_of_a_different_config(tmp_path, fake_runs):
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"max_steps": 2}))
    out = str(tmp_path / "sw")
    args = (str(base), out, [], [0])
    assert sweep.run_sweep(*args, [])["base"]["seeds_completed"] == 1
    assert sweep.run_sweep(*args, [])["base"]["seeds_completed"] == 1
    assert len(fake_runs) == 1  # unchanged config: reused
    entry = sweep.run_sweep(*args, ["max_steps=4"])["base"]
    assert (entry["seeds_completed"], entry["seeds_failed"], entry["metrics"]) == (0, 1, {})
    base.write_text(json.dumps({"max_steps": 3}))
    assert sweep.run_sweep(*args, [])["base"]["seeds_failed"] == 1
    with pytest.raises(SystemExit) as exc:
        sweep.main(["--config", str(base), "--out", out])
    assert exc.value.code == 1


def test_sweep_exits_nonzero_when_runs_fail(tmp_path, monkeypatch):
    class Result:
        returncode = 2

    monkeypatch.setattr(sweep.subprocess, "run", lambda cmd: Result())
    with pytest.raises(SystemExit) as exc:
        sweep.main(["--config", str(tmp_path / "nope.json"), "--out", str(tmp_path / "sw")])
    assert exc.value.code == 1
