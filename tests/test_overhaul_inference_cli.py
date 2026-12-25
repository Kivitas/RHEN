"""Inference bundle (calibration, tokenizer) and CLI input validation (P1, P6-P10, P16-P18, P26, P27)."""

from __future__ import annotations

import io
import json
import os
import shutil

import numpy as np
import pytest
import torch

from cli import decide, tasks
from cli import eval as rhen_eval
from rhen.config import EOSConfig
from rhen.model import EOSModel
from rhen.research import evaluate as research_evaluate
from rhen.research.calibration import DecisionCalibration
from rhen.research.data import DecisionExample, DecisionQuestion
from rhen.research.presets import preset_config

STATE = '{"amount": 5000, "flagged": false}'
CALIBRATION = "decision_calibration.json"


@pytest.fixture(scope="module")
def base_checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("ckpt")
    torch.manual_seed(0)
    model = EOSModel(EOSConfig(**preset_config("tiny")))
    torch.save(model.state_dict(), str(path / "model.pt"))
    (path / "model_config.json").write_text(json.dumps(model.config.to_dict()), encoding="utf-8")
    return str(path)


@pytest.fixture
def checkpoint(base_checkpoint, tmp_path):
    return shutil.copytree(base_checkpoint, str(tmp_path / "ck"))


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("bench"))
    assert tasks.run([path, "--train", "6", "--val", "12", "--test", "6", "--ood", "6", "--quiet"]) == 0
    return path


def _decide(capsys, *args):
    capsys.readouterr()
    code = decide.run([*args, "--device", "cpu"])
    out = capsys.readouterr()
    assert code == 0, out.err
    return json.loads(out.out)


def _fails(capsys, run, argv):
    capsys.readouterr()
    code = run(argv)
    err = capsys.readouterr().err
    assert code == 1, err
    assert err.startswith("Error: ") and "Traceback" not in err and err.count("\n") == 1, err
    return err


@pytest.fixture(autouse=True)
def _no_stdin(monkeypatch):
    class _Tty(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stdin", _Tty())


# -- P1 ---------------------------------------------------------------------------------------

QUESTIONS = [
    "--noul", "Is it safe?",
    "--choice", "Queue", "Auto", "Manual", "Senior",
    "--score", "Risk",
    "--multichoice", "Checks", "temp", "pressure",
]


def test_p1_decide_applies_saved_calibration(checkpoint, capsys):
    args = ["-c", checkpoint, "-s", STATE, *QUESTIONS]
    raw = _decide(capsys, *args)
    assert raw["calibration"] is None
    assert raw["results"][1]["conformal_set"]["calibrated"] is False

    cal = DecisionCalibration(temperature=0.25, conformal_alpha=0.2, conformal_qhat=0.7, n_calibration=50)
    cal.save(os.path.join(checkpoint, CALIBRATION))
    out = _decide(capsys, *args)
    assert out["calibration"]["temperature"] == 0.25
    noul, choice, score, multi = out["results"]
    raw_noul, raw_choice, raw_score, raw_multi = raw["results"]

    p_true = cal.apply([raw_noul["p_true"], 1.0 - raw_noul["p_true"]])[0]
    assert noul["p_true"] == pytest.approx(p_true, abs=1e-6)
    expected = cal.apply(list(raw_choice["probabilities"].values()))
    assert list(choice["probabilities"].values()) == pytest.approx(expected, abs=1e-6)
    assert choice["probabilities"] != raw_choice["probabilities"]
    assert score["level_probabilities"] == pytest.approx(cal.apply(raw_score["level_probabilities"]), abs=1e-6)

    assert choice["conformal_set"]["calibrated"] is True
    assert choice["conformal_set"]["threshold"] == pytest.approx(0.3)
    assert choice["conformal_set"]["coverage_guarantee"] == pytest.approx(0.8)
    assert choice["conformal_set"]["prediction_set"] == [
        k for k, p in choice["probabilities"].items() if 1.0 - p <= 0.7
    ]
    assert noul["conformal_set"]["calibrated"] is True
    assert score["conformal_set"]["calibrated"] is True
    assert "conformal uncalibrated" not in choice["abstention"]["reasons"]
    # Multi-label answers were not part of the fit, so they keep no coverage claim.
    assert multi["probabilities"] == pytest.approx(raw_multi["probabilities"], abs=1e-6)
    assert multi["conformal_set"]["calibrated"] is False


def test_p1_eval_then_decide_round_trip(checkpoint, data_dir, capsys):
    assert rhen_eval.run(["-c", checkpoint, "-d", data_dir, "--device", "cpu", "--no-order-check", "-q"]) == 0
    cal = DecisionCalibration.load(os.path.join(checkpoint, CALIBRATION))
    out = _decide(capsys, "-c", checkpoint, "-s", STATE, "--choice", "Queue", "Auto", "Manual")
    assert out["calibration"]["temperature"] == cal.temperature
    assert out["results"][0]["conformal_set"]["calibrated"] is True


def test_p1_alpha_conflicting_with_calibration_is_refused(checkpoint, capsys):
    DecisionCalibration(1.5, 0.1, 0.8, 20).save(os.path.join(checkpoint, CALIBRATION))
    base = ["-c", checkpoint, "-s", STATE, "--noul", "ok?", "--device", "cpu"]
    assert "rhen-eval" in _fails(capsys, decide.run, [*base, "--alpha", "0.05"])
    assert decide.run([*base, "--alpha", "0.1"]) == 0


@pytest.mark.parametrize("content", ["not json", '{"temperature": -1}', '{"nope": 1}', '{"conformal_qhat": 7}', "[]"])
def test_p1_corrupt_calibration_fails_closed(checkpoint, capsys, content):
    with open(os.path.join(checkpoint, CALIBRATION), "w", encoding="utf-8") as fh:
        fh.write(content)
    err = _fails(capsys, decide.run, ["-c", checkpoint, "-s", STATE, "--noul", "ok?", "--device", "cpu"])
    assert CALIBRATION in err


# -- P6, P7, P18, P27 -------------------------------------------------------------------------

def test_p6_multichoice_only_val_skips_calibration(checkpoint, tmp_path):
    data = str(tmp_path / "checks")
    assert tasks.run([data, "--families", "checks", "--train", "4", "--val", "4", "--test", "4",
                      "--ood", "4", "--quiet"]) == 0
    assert rhen_eval.run(["-c", checkpoint, "-d", data, "--device", "cpu"]) == 0
    with open(os.path.join(checkpoint, "eval_report.json"), encoding="utf-8") as fh:
        report = json.load(fh)
    assert "calibration" not in report["decisions"]
    assert set(report["decisions"]["splits"]) == {"val", "test", "test_ood"}
    assert not os.path.exists(os.path.join(checkpoint, CALIBRATION))


@pytest.mark.parametrize("flag", ["--val", "--test", "--test-ood", "--decision-dir"])
def test_p7_missing_explicit_split_is_an_error(data_dir, tmp_path, capsys, flag):
    missing = str(tmp_path / "tset.jsonl")
    argv = ["--val", os.path.join(data_dir, "val.jsonl"), flag, missing, "--device", "cpu",
            "-o", str(tmp_path / "r.json")]
    assert "tset.jsonl" in _fails(capsys, rhen_eval.run, argv)
    assert not os.path.exists(tmp_path / "r.json")


def test_p18_precision_is_applied(data_dir, tmp_path, monkeypatch):
    seen = []

    def spy(*args, **kwargs):
        seen.append(torch.is_autocast_enabled("cpu") and torch.get_autocast_dtype("cpu"))
        return {"splits": {}}, None

    monkeypatch.setattr(research_evaluate, "decision_report", spy)
    out = str(tmp_path / "r.json")
    argv = ["-d", data_dir, "--device", "cpu", "-q", "-o", out]
    assert rhen_eval.run([*argv, "--precision", "bf16"]) == 0
    with open(out, encoding="utf-8") as fh:
        assert json.load(fh)["precision"] == "bf16"
    assert rhen_eval.run(argv) == 0
    assert seen == [torch.bfloat16, False]


def test_improvement5_module_main_uses_the_shared_implementation(checkpoint, data_dir, tmp_path, capsys):
    research_evaluate.main(["--checkpoint", checkpoint, "--decision-dir", data_dir, "--device", "cpu",
                            "--no-order-check", "--decision-limit", "4"])
    assert os.path.exists(os.path.join(checkpoint, CALIBRATION))
    with pytest.raises(SystemExit) as exc:
        research_evaluate.main(["--checkpoint", checkpoint, "--decision-dir", str(tmp_path / "nodir"),
                                "--device", "cpu"])
    assert str(exc.value).startswith("Error: ")


def _record_tokenizer(checkpoint, path):
    with open(os.path.join(checkpoint, "trainer_state.json"), "w", encoding="utf-8") as fh:
        json.dump({"step": 1, "train_config": {"tokenizer_path": path}}, fh)


def test_p27_training_tokenizer_is_used(checkpoint, tmp_path, capsys, data_dir):
    from rhen.tokenizer import DEFAULT_TOKENIZER_DIR

    custom = shutil.copytree(DEFAULT_TOKENIZER_DIR, str(tmp_path / "tok"))
    _record_tokenizer(checkpoint, custom)
    args = decide.build_parser().parse_args(["-c", checkpoint, "--device", "cpu"])
    engine = decide.initialize_engine(args)
    assert engine.tokenizer.tokenizer.name_or_path == custom

    _record_tokenizer(checkpoint, str(tmp_path / "gone"))
    base = ["-c", checkpoint, "-s", STATE, "--noul", "ok?", "--device", "cpu"]
    assert "--tokenizer" in _fails(capsys, decide.run, base)
    assert "--tokenizer" in _fails(capsys, rhen_eval.run, ["-c", checkpoint, "-d", data_dir, "--device", "cpu"])
    assert decide.run([*base, "--tokenizer", custom]) == 0


# -- P8, P9, P10, P26 -------------------------------------------------------------------------

@pytest.mark.parametrize("question", [
    ["--score", "How risky?"],
    ["--questions-json", '[{"type": "score", "question": "How risky?"}]'],
])
def test_p8_score_without_levels_uses_five_default_levels(capsys, question):
    out = _decide(capsys, "-s", STATE, *question)
    assert len(out["results"][0]["level_probabilities"]) == 5


def test_p9_text_format_keeps_falsy_and_extracted_values(monkeypatch, capsys):
    results = [
        {"primitive": "noul", "proposition": "p", "decision": False, "confidence": 0.5},
        {"primitive": "score", "question": "s", "score": 0.0, "confidence": 0.5},
        {"primitive": "extract", "slot_name": "a", "extracted_value": "hello", "confidence": 0.5},
    ]
    queue = list(results)

    class _Engine:
        device = torch.device("cpu")

        def evaluate(self, state, questions, num_loops=None):
            return questions

    monkeypatch.setattr(decide, "initialize_engine", lambda args: _Engine())
    monkeypatch.setattr(decide, "_serialize_result", lambda *a, **k: queue.pop(0))
    capsys.readouterr()
    assert decide.run(["-s", STATE, "--noul", "p", "--noul", "s", "--noul", "a", "-f", "text"]) == 0
    text = capsys.readouterr().out
    assert "Decision: False" in text
    assert "Decision: 0.00" in text
    assert "Decision: hello" in text
    assert "[EXTRACT] a" in text


@pytest.mark.parametrize("payload", [{"amount": 5}, {}, 7])
def test_p10_stdin_json_without_state_key_is_the_state(monkeypatch, capsys, payload):
    seen = []
    real = decide.initialize_engine

    def spy(args):
        engine = real(args)
        evaluate = engine.evaluate
        engine.evaluate = lambda state, qs, **kw: (seen.append(state), evaluate(state, qs, **kw))[1]
        return engine

    monkeypatch.setattr(decide, "initialize_engine", spy)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert decide.run(["-s", "-", "--noul", "p", "--device", "cpu"]) == 0
    assert seen == [payload]


@pytest.mark.parametrize("state, warns", [
    ("state.jsn.json", True),
    ("state.jsn", True),
    ("state.josn", True),
    ("data/state.jsn", True),
    ("data\\state", True),
    ("a.json{", True),
    ("./missing/state", True),
    ('{"a": 1', True),
    ("the payment failed and/or was retried.", False),
    ("approved", False),
    ('{"a": 1}', False),
])
def test_p26_state_that_looks_like_a_path_or_broken_json_warns(capsys, state, warns):
    capsys.readouterr()
    decide._parse_state_arg(state)
    assert ("Warning:" in capsys.readouterr().err) is warns


# -- P16, P17 ---------------------------------------------------------------------------------

@pytest.mark.parametrize("argv", [
    ["--range", "q", "abc"],
    ["--range", "q", "10", "0"],
    ["--range", "q", "nan"],
    ["--choice", "q", "a", "a"],
    ["--score", "q", "low", "low"],
    ["--questions-json", "notjson"],
    ["--questions-json", '{"type": "noul"}'],
    ["--questions-json", "[1]"],
    ["--questions-json", "@missing"],
    ["--questions-json", '[{"type": "noul"}]'],
    ["--questions-json", '[{"type": "choice", "question": "q"}]'],
    ["--questions-json", '[{"type": "choice", "question": "q", "options": "ab"}]'],
    ["--questions-json", '[{"type": "range", "question": "q", "min_val": null}]'],
    ["--questions-json", '[{"type": "score", "question": "q", "min_score": 5, "max_score": 5}]'],
    ["--questions-json", '[{"type": "multichoice", "question": "q", "options": ["a"], "threshold": 2}]'],
    ["--questions-json", '[{"type": "bogus", "question": "q"}]'],
    ["-q", "/nonexistent/questions.json"],
    ["--noul", "p", "--alpha", "5"],
    ["--noul", "p", "--ood-threshold", "nan"],
    ["--noul", "p", "-c", "/nonexistent/ck"],
    ["--noul", "p", "--num-loops", "0"],
    ["--noul", "p", "--device", "zzz"],
    ["--noul", "p", "--tokenizer", "/nonexistent/tok"],
])
def test_p16_p17_decide_user_errors(capsys, argv):
    if "--device" not in argv:
        argv = [*argv, "--device", "cpu"]
    _fails(capsys, decide.run, ["-s", STATE, *argv])


@pytest.mark.parametrize("argv", [
    ["--alpha", "2"],
    ["--limit", "-1"],
    ["--limit", "0"],
    ["--num-loops", "0"],
    ["--joint-choice", "reverse", "--joint-min-panel-margin", "5"],
    ["--joint-choice", "reverse", "--joint-min-panel-probability", "-0.1"],
])
def test_p16_p17_eval_validates_before_loading_the_model(data_dir, capsys, monkeypatch, argv):
    def boom(*a, **k):
        raise AssertionError("model was built before the arguments were checked")

    monkeypatch.setattr(rhen_eval, "EOSModel", boom)
    _fails(capsys, rhen_eval.run, ["-d", data_dir, "--device", "cpu", *argv])


def test_p16_eval_bad_checkpoint_and_data(data_dir, tmp_path, capsys):
    empty = tmp_path / "emptyck"
    empty.mkdir()
    _fails(capsys, rhen_eval.run, ["-c", str(empty), "-d", data_dir, "--device", "cpu"])
    bad = tmp_path / "arr.jsonl"
    bad.write_text("\n[1]\n", encoding="utf-8")
    assert "arr.jsonl:2" in _fails(capsys, rhen_eval.run, ["--val", str(bad), "--device", "cpu"])


@pytest.mark.parametrize("argv", [["--families", ""], ["--families", "nope"], ["--train", "-5"], ["--ood", "-1"]])
def test_p16_p17_tasks_user_errors(tmp_path, capsys, argv):
    _fails(capsys, tasks.run, [str(tmp_path / "out"), "--val", "2", "--test", "2", *argv])
    assert not (tmp_path / "out").exists()


def test_p16_tasks_out_dir_is_a_file(tmp_path, capsys):
    target = tmp_path / "f"
    target.write_text("x", encoding="utf-8")
    _fails(capsys, tasks.run, [str(target), "--train", "2"])


# -- review follow-ups ------------------------------------------------------------------------

@pytest.mark.parametrize("state", [
    [1],
    {"train_config": [1]},
    {"train_config": {"tokenizer_path": 5.5}},
])
def test_p27_malformed_trainer_state_is_a_clear_error(checkpoint, capsys, state):
    with open(os.path.join(checkpoint, "trainer_state.json"), "w", encoding="utf-8") as fh:
        json.dump(state, fh)
    err = _fails(capsys, decide.run, ["-c", checkpoint, "-s", STATE, "--noul", "ok?", "--device", "cpu"])
    assert "trainer_state.json" in err


def test_p27_relative_tokenizer_path_is_resolved_against_the_run_directory(tmp_path, monkeypatch):
    from rhen.research.inference import load_tokenizer
    from rhen.tokenizer import DEFAULT_TOKENIZER_DIR

    run_dir = tmp_path / "run"
    ck = run_dir / "checkpoints" / "step_00000001"
    ck.mkdir(parents=True)
    shutil.copytree(DEFAULT_TOKENIZER_DIR, str(run_dir / "tok"))
    _record_tokenizer(str(ck), "tok")
    monkeypatch.chdir(tmp_path)
    assert load_tokenizer(str(ck)).tokenizer.name_or_path == str(run_dir / "tok")

    # Not in the run directory: relative to the current directory, as recorded.
    shutil.copytree(DEFAULT_TOKENIZER_DIR, str(tmp_path / "cwdtok"))
    _record_tokenizer(str(ck), "cwdtok")
    assert load_tokenizer(str(ck)).tokenizer.name_or_path == "cwdtok"


@pytest.mark.parametrize("content", [
    "{}",
    '{"n_calibration": 3}',
    '{"temperature": true}',
    '{"conformal_alpha": 0.1, "conformal_qhat": true}',
    '{"conformal_alpha": true, "conformal_qhat": 0.5}',
])
def test_p1_empty_or_boolean_calibration_is_invalid(checkpoint, capsys, content):
    with open(os.path.join(checkpoint, CALIBRATION), "w", encoding="utf-8") as fh:
        fh.write(content)
    err = _fails(capsys, decide.run, ["-c", checkpoint, "-s", STATE, "--noul", "ok?", "--device", "cpu"])
    assert CALIBRATION in err


def test_p1_apply_calibration_replaces_an_earlier_one(base_checkpoint):
    from rhen import Choice
    from rhen.research.inference import apply_calibration

    args = decide.build_parser().parse_args(["-c", base_checkpoint, "--device", "cpu"])
    engine = decide.initialize_engine(args)
    question = [Choice("Queue", ["Auto", "Manual", "Senior"])]
    raw = list(engine.evaluate(STATE, question)[0].probabilities.values())
    apply_calibration(engine, DecisionCalibration(temperature=0.1))
    cal = DecisionCalibration(temperature=0.25, conformal_alpha=0.2, conformal_qhat=0.7)
    apply_calibration(engine, cal)
    apply_calibration(engine, cal)
    result = engine.evaluate(STATE, question)[0]
    assert list(result.probabilities.values()) == pytest.approx(cal.apply(raw), abs=1e-6)


@pytest.mark.parametrize("argv", [
    ["--noul", ""],
    ["--extract", " "],
    ["--choice", "", "a", "b"],
    ["--range", ""],
])
def test_p17_empty_question_text_is_rejected_on_flags(capsys, argv):
    _fails(capsys, decide.run, ["-s", STATE, *argv, "--device", "cpu"])


@pytest.mark.parametrize("fitted", [True, False])
def test_p1_joint_choice_report_names_its_calibration(checkpoint, data_dir, tmp_path, fitted):
    cal_path = os.path.join(checkpoint, CALIBRATION)
    DecisionCalibration(1.5, 0.1, 0.8, 20).save(cal_path)
    out = str(tmp_path / "r.json")
    split = ["--val", os.path.join(data_dir, "val.jsonl")] if fitted else []
    assert rhen_eval.run(["-c", checkpoint, *split, "--test", os.path.join(data_dir, "test.jsonl"),
                          "--joint-choice", "reverse", "--device", "cpu", "--no-order-check",
                          "-q", "-o", out]) == 0
    with open(out, encoding="utf-8") as fh:
        used = json.load(fh)["joint_choice"]["calibration"]
    if fitted:
        assert used["source"] == "fitted in this run"
        assert used["temperature"] == DecisionCalibration.load(cal_path).temperature
    else:
        assert used["source"] == cal_path and used["temperature"] == 1.5


@pytest.mark.parametrize("error", [ValueError, RuntimeError])
def test_p16_internal_errors_are_not_swallowed(monkeypatch, error):
    def broken(self, *args, **kwargs):
        raise error("internal bug")

    monkeypatch.setattr("rhen.RhenEngine.evaluate", broken)
    with pytest.raises(error, match="internal bug"):
        decide.run(["-s", STATE, "--noul", "ok?", "--device", "cpu"])


def test_p16_num_loops_above_the_model_limit_and_binary_inputs(data_dir, tmp_path, capsys):
    _fails(capsys, decide.run, ["-s", STATE, "--noul", "ok?", "--device", "cpu", "--num-loops", "999"])
    _fails(capsys, rhen_eval.run, ["-d", data_dir, "--device", "cpu", "--num-loops", "999"])
    binary = tmp_path / "bin.json"
    binary.write_bytes(b"\xff\xfe\x00")
    _fails(capsys, decide.run, ["-s", f"@{binary}", "--noul", "ok?", "--device", "cpu"])
    _fails(capsys, decide.run, ["-s", STATE, "-q", str(binary), "--device", "cpu"])
    _fails(capsys, rhen_eval.run, ["--val", str(binary), "--device", "cpu"])


# -- review round 2: user data that reaches constructors ----------------------------------------

def _row(**question):
    question = {"question": "q", "primitive": "choice", "options": ["a", "b"], "label": 0, **question}
    return json.dumps({"state": "s", "questions": [question]}) + "\n"


@pytest.mark.parametrize("flag", ["--test", "--challenge"])
@pytest.mark.parametrize("metadata", [
    {"source_requirements": {"zz": {"s": "p"}}},
    {"source_requirements": {"a": {"s": ""}}},
    {"expected_verdict": "Answer", "challenge_family": [1]},
    {"expected_verdict": "Answer", "counterfactual_id": [1]},
])
def test_p16_bad_joint_choice_metadata_is_a_user_error(tmp_path, capsys, flag, metadata):
    path = tmp_path / "f.jsonl"
    path.write_text(_row(metadata=metadata), encoding="utf-8")
    extra = ["--joint-choice", "reverse"] if flag == "--test" else []
    _fails(capsys, rhen_eval.run, [flag, str(path), *extra, "--device", "cpu", "-q", "-o", str(tmp_path / "r.json")])


@pytest.mark.parametrize("question", [
    {"primitive": "multichoice", "options": [], "label": []},
    {"primitive": "multichoice", "label": [0], "metadata": {"threshold": "abc"}},
    {"primitive": "noul", "options": ["x"], "label": False},
])
def test_p16_unusable_data_rows_are_refused_with_their_line(tmp_path, capsys, question):
    path = tmp_path / "f.jsonl"
    path.write_text(_row(**question), encoding="utf-8")
    err = _fails(capsys, rhen_eval.run, ["--val", str(path), "--device", "cpu", "-q", "-o", str(tmp_path / "r.json")])
    assert "f.jsonl:1" in err


def _corpus(path, tokens=600, meta=None):
    path.mkdir()
    (path / "meta.json").write_text(
        json.dumps({"dtype": "uint16", "vocab_size": 100}) if meta is None else meta, encoding="utf-8"
    )
    (path / "val.bin").write_bytes(b"\x01\x00" * tokens)
    return str(path)


@pytest.mark.parametrize("kwargs, extra", [
    ({"tokens": 4}, []),
    ({"meta": "{broken"}, []),
    ({"meta": "{}"}, []),
    ({"meta": "[]"}, []),
    ({"meta": '{"dtype": "nope", "vocab_size": 100}'}, []),
    ({"meta": '{"dtype": "uint16", "vocab_size": 10000000}'}, []),
    ({}, ["--batch-size", "0"]),
    ({}, ["--seq-len", "0"]),
    ({}, ["--lm-batches", "0"]),
])
def test_p16_bad_lm_data_is_a_user_error(checkpoint, tmp_path, kwargs, extra):
    # batch-size 0 would otherwise collect every window into one batch, not fail
    argv = ["--checkpoint", checkpoint, "--device", "cpu", "--lm-data", _corpus(tmp_path / "lm", **kwargs), *extra]
    with pytest.raises(SystemExit) as exc:
        research_evaluate.main(argv)
    assert str(exc.value).startswith("Error: ")


def test_lm_data_still_evaluates(checkpoint, tmp_path):
    research_evaluate.main(["--checkpoint", checkpoint, "--device", "cpu", "--seq-len", "16",
                            "--lm-data", _corpus(tmp_path / "lm", tokens=64)])
    with open(os.path.join(checkpoint, "eval_report.json"), encoding="utf-8") as fh:
        assert json.load(fh)["lm"]["lm_eval_tokens"] > 0


@pytest.mark.parametrize("threshold", [None, np.float32(0.4), np.int64(1), 0.7])
def test_multichoice_thresholds_training_accepted_still_load(threshold):
    example = DecisionExample.from_dict({"state": "s", "questions": [{
        "question": "q", "primitive": "multichoice", "options": ["a"], "label": [0],
        "metadata": {"threshold": threshold},
    }]})
    assert example.questions[0].metadata["threshold"] is threshold


def test_null_threshold_row_evaluates(tmp_path):
    path = tmp_path / "f.jsonl"
    path.write_text(_row(primitive="multichoice", label=[0], metadata={"threshold": None}), encoding="utf-8")
    assert rhen_eval.run(["--val", str(path), "--device", "cpu", "-q", "-o", str(tmp_path / "r.json")]) == 0


def test_boolean_threshold_is_refused():
    with pytest.raises(ValueError, match="threshold"):
        DecisionQuestion("q", ["a"], "multichoice", [0], {"threshold": True})
