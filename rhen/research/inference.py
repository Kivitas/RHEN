"""What it takes to run a checkpoint the way it was trained and evaluated.

A checkpoint directory is an inference bundle: the weights and model config, the tokenizer
named in ``trainer_state.json`` and, once ``rhen-eval`` has run, the decision calibration.
``rhen-decide`` and ``rhen-eval`` load all of them through this module.
"""

from __future__ import annotations

import functools
import json
import os
import pickle
from typing import Any, Dict, Optional

import torch

from rhen.meta_cognitive_monitor import ConformalPredictionEngine
from rhen.research import device as devmod
from rhen.research.calibration import DecisionCalibration
from rhen.research.checkpointing import load_model_from_checkpoint
from rhen.research.errors import UserInputError, user_input

CALIBRATION_FILE = "decision_calibration.json"

#: Primitives the calibration is fitted on (one correct answer per question).
_CALIBRATED_PRIMITIVES = ("noul", "choice", "score")


def resolve_device(spec: str) -> torch.device:
    try:
        return devmod.resolve_device(spec)
    except (RuntimeError, ValueError) as exc:
        raise UserInputError(str(exc)) from exc


def load_model(checkpoint: str, device: torch.device):
    if not os.path.isdir(checkpoint):
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint}")
    try:
        return load_model_from_checkpoint(checkpoint, device=device)
    except (RuntimeError, ValueError, TypeError, KeyError, EOFError, pickle.UnpicklingError) as exc:
        raise UserInputError(f"cannot load checkpoint {checkpoint}: {exc}") from exc


def check_num_loops(model, num_loops: Optional[int]) -> None:
    limit = model.config.max_recurrent_loops
    if num_loops is not None and not 1 <= num_loops <= limit:
        raise UserInputError(f"--num-loops must be between 1 and {limit} for this model, got {num_loops}")


def _recorded_tokenizer_path(checkpoint: str) -> Optional[str]:
    """``train_config.tokenizer_path`` from ``trainer_state.json``, if there is one.

    A relative path is taken from the run directory (``<run>/checkpoints/step_N``) when it
    exists there, else from the current directory.
    """
    state_path = os.path.join(checkpoint, "trainer_state.json")
    if not os.path.isfile(state_path):
        return None
    with user_input(), open(state_path, "r", encoding="utf-8") as fh:
        state = json.load(fh)
    config = (state.get("train_config") or {}) if isinstance(state, dict) else None
    path = config.get("tokenizer_path") if isinstance(config, dict) else None
    if not isinstance(config, dict) or not (path is None or isinstance(path, str)):
        raise UserInputError(f"{state_path}: expected an object with train_config.tokenizer_path as a string")
    if path and not os.path.isabs(path):
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(checkpoint)))
        in_run = os.path.join(run_dir, path)
        if os.path.exists(in_run):
            return in_run
    return path


def load_tokenizer(checkpoint: Optional[str] = None, override: Optional[str] = None):
    """The tokenizer at ``override``, else the one the checkpoint was trained with.

    Returns None for the bundled tokenizer. A recorded tokenizer that is no longer there is
    an error: reading the weights with another vocabulary would give meaningless answers.
    """
    path = override
    if path is None and checkpoint:
        path = _recorded_tokenizer_path(checkpoint)
        if path and not os.path.exists(path):
            raise UserInputError(
                f"the checkpoint was trained with the tokenizer at {path!r}, which does not exist; "
                "pass its location with --tokenizer"
            )
    if not path:
        return None
    from rhen.tokenizer import EOSTokenizer

    try:
        # Not get_tokenizer(): its process-wide singleton ignores the path once created.
        return EOSTokenizer(path)
    except (RuntimeError, ValueError, TypeError) as exc:
        raise UserInputError(str(exc)) from exc


def load_calibration(checkpoint: str) -> Optional[DecisionCalibration]:
    """The checkpoint's saved calibration, or None if ``rhen-eval`` has not written one."""
    path = os.path.join(checkpoint, CALIBRATION_FILE)
    return DecisionCalibration.load(path) if os.path.exists(path) else None


def apply_calibration(engine, calibration: DecisionCalibration) -> None:
    """Make ``engine`` answer with calibrated probabilities and conformal sets.

    Noul, Choice and Score branches are temperature-scaled before the engine builds its
    results, and get a conformal set at the fitted threshold. MultiChoice, Range and Extract
    were not part of the fit, so the engine's own uncalibrated behaviour is left in place.
    A later call replaces the earlier calibration.
    """
    conformal = None
    if calibration.conformal_qhat is not None:
        conformal = ConformalPredictionEngine(alpha=calibration.conformal_alpha)
        conformal.quantile_threshold = float(calibration.conformal_qhat)
        conformal.calibrated = True
    original = getattr(engine.model, "_uncalibrated_evaluate_rhen", None) or engine.model.evaluate_rhen
    engine.model._uncalibrated_evaluate_rhen = original

    @functools.wraps(original)  # the engine inspects the signature for num_loops
    def evaluate_rhen(*args: Any, **kwargs: Any):
        results = original(*args, **kwargs)
        branches = results["all_results"] if isinstance(results, dict) else results
        for branch in branches:
            _calibrate_branch(branch, calibration, conformal)
        return results

    engine.model.evaluate_rhen = evaluate_rhen
    engine.calibration = calibration


def _calibrate_branch(
    branch: Dict[str, Any], calibration: DecisionCalibration, conformal: Optional[ConformalPredictionEngine]
) -> None:
    primitive = branch.get("primitive")
    if primitive not in _CALIBRATED_PRIMITIVES:
        return
    probs = calibration.apply(branch["probabilities"])
    branch["probabilities"] = probs
    branch["confidence"] = max(probs)
    if "typesafe_confidence" in branch:
        k = max(len(probs), 2)
        branch["typesafe_confidence"] = max(0.0, min(1.0, (max(probs) - 1.0 / k) / (1.0 - 1.0 / k)))
    if conformal is None:
        return
    # The set's members are named as in the engine's typed results.
    if primitive == "noul":
        labels = ["Yes", "No"]
        probs = [probs[0], 1.0 - probs[0]]
    elif primitive == "choice":
        labels = branch["options"]
    else:
        labels = [f"Level {k}" for k in range(len(probs))]
    branch["conformal_set"] = conformal.predict_set(dict(zip(labels, probs)))
