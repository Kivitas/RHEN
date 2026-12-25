"""Evaluation: language-model perplexity and Rhen decision quality.

``python -m rhen.research.evaluate --checkpoint runs/x/checkpoints/step_00001000 \\
    --decision-dir data/decisions --lm-data data/corpus --out report.json``

The decision report fits temperature scaling and a conformal threshold on the ``val`` split,
then reports raw and calibrated metrics on ``test`` and ``test_ood``, OOD detection AUROC
(``test`` vs ``test_ood``) and option-order consistency (how much a decision changes when the
same options are presented in another order).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional

import torch

from rhen.engine import ABSTAIN, ANSWER, NEED_CLARIFICATION, Choice, JointChoice, RhenEngine
from rhen.research import device as devmod
from rhen.research import distributed as distmod
from rhen.research.calibration import DecisionCalibration, calibrate_records, fit_decision_calibration
from rhen.research.data import DecisionExample, DecisionQuestion, TokenWindows, lm_inputs, load_decision_jsonl
from rhen.research.errors import UserInputError, user_input
from rhen.research.inference import CALIBRATION_FILE, check_num_loops, load_model, load_tokenizer, resolve_device
from rhen.research.manifest import write_json
from rhen.research.metrics import ood_detection, summarize
from rhen_loss import ORDER_FREE_PRIMITIVES, sample_option_permutation


def _probs_of(result: dict[str, Any]) -> list[float]:
    tensor = result.get("probs_tensor")
    if tensor is not None:
        return [float(p) for p in tensor[0].detach().float().cpu().tolist()]
    return [float(p) for p in result.get("probabilities", [])]


def _evaluation_label(question: DecisionQuestion) -> Optional[int]:
    if question.metadata.get("label_is_placeholder") or question.metadata.get("ood_type") == "out_of_domain_query":
        return None
    return question.class_index()


@torch.no_grad()
def decision_records(
    model,
    examples: Sequence[DecisionExample],
    tokenizer=None,
    num_loops: Optional[int] = None,
    order_check: bool = False,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """One record per question (see ``rhen.research.metrics``).

    With ``order_check``, each example is evaluated a second time with the options of every
    order-free question reordered, and the record gets ``consistency_tv`` (total variation
    between the two decisions, per option identity) and ``consistency_flip`` (whether the
    chosen option changed).
    """
    from rhen_packer import get_rhen_packer

    packer = get_rhen_packer(tokenizer)
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(int(seed))
    records: list[dict[str, Any]] = []
    try:
        for ex in examples:
            items = [q.packer_item() for q in ex.questions]
            results = model.forward_rhen(packer.pack(state=ex.state, questions_and_options=items), num_loops=num_loops)
            perm_results, perms = None, None
            if order_check:
                perms = [
                    sample_option_permutation(len(q.options), gen) if q.primitive in ORDER_FREE_PRIMITIVES
                    else list(range(len(q.options)))
                    for q in ex.questions
                ]
                permuted = [(it[0], [it[1][i] for i in p], it[2], it[3]) for it, p in zip(items, perms)]
                perm_results = model.forward_rhen(packer.pack(state=ex.state, questions_and_options=permuted), num_loops=num_loops)
            for i, q in enumerate(ex.questions):
                res = results[i]
                probs = _probs_of(res)
                rec: dict[str, Any] = {
                    "task": ex.task,
                    "split": ex.split,
                    "primitive": q.primitive,
                    "probs": probs,
                    "label_index": _evaluation_label(q),
                    "free_energy": res.get("free_energy"),
                }
                if q.primitive == "score":
                    rec["label_value"] = float(q.label)
                if q.primitive == "multichoice":
                    rec["label_set"] = list(q.label)
                if perm_results is not None and q.primitive in ORDER_FREE_PRIMITIVES and len(probs) > 1:
                    permuted_probs = _probs_of(perm_results[i])
                    restored = [0.0] * len(probs)
                    for j, src in enumerate(perms[i]):
                        restored[src] = permuted_probs[j]
                    if q.primitive == "multichoice":
                        rec["consistency_tv"] = sum(abs(a - b) for a, b in zip(probs, restored)) / len(probs)
                        rec["consistency_flip"] = [a >= 0.5 for a in probs] != [b >= 0.5 for b in restored]
                    else:
                        rec["consistency_tv"] = 0.5 * sum(abs(a - b) for a, b in zip(probs, restored))
                        rec["consistency_flip"] = probs.index(max(probs)) != restored.index(max(restored))
                records.append(rec)
    finally:
        model.train(was_training)
    return records


@torch.no_grad()
def evaluate_lm(
    model,
    windows: TokenWindows,
    batch_size: int,
    max_batches: Optional[int],
    device: torch.device,
    policy: Optional[devmod.PrecisionPolicy] = None,
    ctx: Optional[distmod.DistributedContext] = None,
    num_loops: Optional[int] = None,
) -> dict[str, float]:
    """Token-weighted mean cross-entropy and perplexity over sequential windows.

    Batches are split round-robin across ranks and the sums are all-reduced, so every rank
    returns the same numbers.
    """
    ctx = ctx or distmod.DistributedContext(device=device)
    policy = policy or devmod.resolve_precision("fp32", device)
    was_training = model.training
    model.eval()
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_tokens = torch.zeros((), dtype=torch.float64, device=device)
    start = time.perf_counter()
    try:
        for i, window in enumerate(windows.sequential(batch_size, max_batches)):
            if i % ctx.world_size != ctx.rank:
                continue
            inputs, labels = lm_inputs(window)
            inputs, labels = inputs.to(device), labels.to(device)
            with devmod.autocast(device, policy):
                # No labels: the model's loss includes auxiliary terms (MoE, ponder, z-loss), so
                # perplexity is computed from the logits as pure next-token cross-entropy.
                logits = model(input_ids=inputs, num_loops=num_loops).logits
            n = labels[:, 1:].numel()
            ce = torch.nn.functional.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
            )
            total_loss += ce.double() * n
            total_tokens += n
    finally:
        model.train(was_training)
    if ctx.enabled:
        import torch.distributed as dist

        dist.all_reduce(total_loss)
        dist.all_reduce(total_tokens)
    tokens = float(total_tokens.item())
    loss = float(total_loss.item()) / max(tokens, 1.0)
    return {
        "lm_loss": loss,
        "lm_perplexity": math.exp(min(loss, 50.0)),
        "lm_eval_tokens": tokens,
        "lm_eval_seconds": time.perf_counter() - start,
    }


def decision_report(
    model,
    splits: dict[str, Sequence[DecisionExample]],
    tokenizer=None,
    num_loops: Optional[int] = None,
    alpha: float = 0.1,
    order_check: bool = True,
    seed: int = 0,
) -> tuple[dict[str, Any], Optional[DecisionCalibration]]:
    """Raw and calibrated metrics per split.

    Calibration is fitted on ``val`` when it has single-label questions (multichoice answers
    cannot be temperature-scaled).
    """
    records = {
        name: decision_records(model, exs, tokenizer, num_loops, order_check=order_check and name != "val", seed=seed)
        for name, exs in splits.items()
    }
    report: dict[str, Any] = {"splits": {}}
    calibration = None
    if any(r.get("label_index") is not None for r in records.get("val", ())):
        calibration = fit_decision_calibration(records["val"], alpha=alpha, fitted_on="val")
        report["calibration"] = {
            "temperature": calibration.temperature,
            "conformal_alpha": calibration.conformal_alpha,
            "conformal_qhat": calibration.conformal_qhat,
            "n_calibration": calibration.n_calibration,
        }
    for name, recs in records.items():
        entry = {"raw": summarize(recs)}
        if calibration is not None and name != "val":
            entry["calibrated"] = summarize(calibrate_records(recs, calibration), qhat=calibration.conformal_qhat)
        report["splits"][name] = entry
    if records.get("test") and records.get("test_ood"):
        report["ood_detection"] = ood_detection(records["test"], records["test_ood"])
    return report, calibration


def load_examples(path: str, limit: Optional[int] = None) -> list[DecisionExample]:
    """``load_decision_jsonl`` that also names the line holding a non-object record."""
    try:
        with user_input():
            return load_decision_jsonl(path)[:limit]
    except AttributeError as exc:
        with open(path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if line.strip() and not isinstance(json.loads(line), dict):
                    raise UserInputError(f"{path}:{line_no}: each line must be a JSON object") from exc
        raise


def load_splits(
    decision_dir: Optional[str] = None,
    val: Optional[str] = None,
    test: Optional[str] = None,
    test_ood: Optional[str] = None,
    limit: Optional[int] = None,
) -> dict[str, list[DecisionExample]]:
    """The val/test/test_ood examples from explicit files, else from ``decision_dir``.

    A split that ``decision_dir`` does not have is left out; a file or directory named by
    the caller must exist.
    """
    if limit is not None and limit < 1:
        raise UserInputError(f"the example limit must be at least 1, got {limit}")
    if decision_dir is not None and not os.path.isdir(decision_dir):
        raise FileNotFoundError(f"Decision directory not found: {decision_dir}")
    splits = {}
    for name, path in (("val", val), ("test", test), ("test_ood", test_ood)):
        if path is None:
            if decision_dir is None:
                continue
            path = os.path.join(decision_dir, f"{name}.jsonl")
            if not os.path.exists(path):
                continue
        elif not os.path.isfile(path):
            raise FileNotFoundError(f"{name} split file not found: {path}")
        splits[name] = load_examples(path, limit)
    return splits


def evaluate_decisions(
    model,
    splits: dict[str, Sequence[DecisionExample]],
    *,
    device: torch.device,
    policy: devmod.PrecisionPolicy,
    checkpoint: Optional[str] = None,
    tokenizer=None,
    num_loops: Optional[int] = None,
    alpha: float = 0.1,
    order_check: bool = True,
    seed: int = 0,
) -> tuple[dict[str, Any], Optional[DecisionCalibration]]:
    """``decision_report`` in the requested precision; saves the calibration to ``checkpoint``."""
    with devmod.autocast(device, policy):
        report, calibration = decision_report(
            model, splits, tokenizer, num_loops, alpha, order_check=order_check, seed=seed
        )
    if calibration is not None and checkpoint:
        calibration.save(os.path.join(checkpoint, CALIBRATION_FILE))
    return report, calibration


def check_eval_args(alpha: float, num_loops: Optional[int], limit: Optional[int]) -> None:
    """Reject bad numbers before any model is loaded."""
    if not 0.0 < alpha < 1.0:
        raise UserInputError(f"--alpha must be between 0 and 1, got {alpha}")
    if num_loops is not None and num_loops < 1:
        raise UserInputError(f"--num-loops must be at least 1, got {num_loops}")
    if limit is not None and limit < 1:
        raise UserInputError(f"the example limit must be at least 1, got {limit}")


def resolve_precision(precision: str, device: torch.device) -> devmod.PrecisionPolicy:
    try:
        return devmod.resolve_precision(precision, device)
    except (RuntimeError, ValueError) as exc:
        raise UserInputError(str(exc)) from exc


def _selective_summary(records: Sequence[tuple[str, Optional[bool]]]) -> dict[str, Any]:
    labeled = [correct for _, correct in records if correct is not None]
    answered = [correct for verdict, correct in records if verdict == ANSWER and correct is not None]
    unlabeled = [verdict for verdict, correct in records if correct is None]
    dispositions = {name: sum(verdict == name for verdict, _ in records)
                    for name in (ANSWER, NEED_CLARIFICATION, ABSTAIN)}
    return {
        "questions": len(records),
        "labeled_questions": len(labeled),
        "dispositions": dispositions,
        "proposal_accuracy": sum(labeled) / len(labeled) if labeled else None,
        "labeled_coverage": len(answered) / len(labeled) if labeled else None,
        "accuracy_when_answered": sum(answered) / len(answered) if answered else None,
        "unlabeled_questions": len(unlabeled),
        "unlabeled_answer_rate": unlabeled.count(ANSWER) / len(unlabeled) if unlabeled else None,
    }


@dataclass(frozen=True)
class _ChallengeOutcome:
    expected: str
    actual: str
    correct_option: Optional[bool]
    family: str
    pair_id: Optional[str]

    @property
    def correct(self) -> bool:
        return self.actual == self.expected and (self.expected != ANSWER or self.correct_option is True)


def _challenge_summary(records: Sequence[_ChallengeOutcome]) -> dict[str, Any]:
    by_expected: dict[str, list[_ChallengeOutcome]] = defaultdict(list)
    by_family: dict[str, list[_ChallengeOutcome]] = defaultdict(list)
    by_pair: dict[str, list[_ChallengeOutcome]] = defaultdict(list)
    for record in records:
        by_expected[record.expected].append(record)
        by_family[record.family].append(record)
        if record.pair_id:
            by_pair[record.pair_id].append(record)
    complete_pairs = [pair for pair in by_pair.values() if len(pair) == 2]

    return {
        "cases": len(records),
        "accuracy": sum(row.correct for row in records) / len(records),
        "by_expected_verdict": {
            verdict: {
                "cases": len(group),
                "correct": sum(row.correct for row in group),
                "predicted": {name: sum(row.actual == name for row in group)
                              for name in (ANSWER, NEED_CLARIFICATION, ABSTAIN)},
            }
            for verdict, group in by_expected.items()
        },
        "by_family": {
            family: {"cases": len(group), "correct": sum(row.correct for row in group)}
            for family, group in by_family.items()
        },
        "complete_counterfactual_pairs": len(complete_pairs),
        "correct_counterfactual_pairs": sum(all(row.correct for row in pair) for pair in complete_pairs),
    }


@torch.no_grad()
def joint_choice_report(
    engine: RhenEngine,
    splits: dict[str, Sequence[DecisionExample]],
    *,
    order_strategy: str = "reverse",
    min_panel_margin: float = 0.0,
    min_panel_probability: float = 0.0,
    num_loops: Optional[int] = None,
) -> dict[str, Any]:
    """Compare deployed SDK verdicts on the same eligible choice questions."""
    settings = {
        "order_strategy": order_strategy,
        "min_panel_margin": min_panel_margin,
        "min_panel_probability": min_panel_probability,
    }
    report: dict[str, Any] = {"settings": settings, "splits": {}}
    for name, examples in splits.items():
        plain_records: list[tuple[str, Optional[bool]]] = []
        joint_records: list[tuple[str, Optional[bool]]] = []
        plain_challenge: list[_ChallengeOutcome] = []
        joint_challenge: list[_ChallengeOutcome] = []
        skipped = 0
        for example in examples:
            eligible = []
            for question in example.questions:
                if question.primitive != "choice":
                    continue
                if len(set(question.options)) != len(question.options) or len(question.options) < 2 or any(
                    not option.strip() for option in question.options
                ):
                    skipped += 1
                    continue
                for key in ("challenge_family", "counterfactual_id"):
                    value = question.metadata.get(key)
                    if value is not None and not isinstance(value, (str, int)):
                        raise UserInputError(f"metadata {key!r} must be a string or an integer, got {value!r}")
                eligible.append(question)
            if not eligible:
                continue

            plain = engine.evaluate(
                example.state, [Choice(q.question, q.options) for q in eligible], num_loops=num_loops,
            )
            with user_input():  # requirements come from the data file
                joint_questions = [
                    JointChoice(q.question, q.options, requirements=q.metadata.get("source_requirements", {}), **settings)
                    for q in eligible
                ]
            joint = engine.evaluate(example.state, joint_questions, num_loops=num_loops)
            if len(plain) != len(eligible) or len(joint) != len(eligible):
                raise RuntimeError("Choice comparison returned an unexpected number of decisions")
            for question, single, consensus in zip(eligible, plain, joint):
                label = _evaluation_label(question)
                expected = question.metadata.get("expected_verdict")
                if expected is not None and (
                    expected not in (ANSWER, NEED_CLARIFICATION, ABSTAIN)
                    or (label is not None) != (expected == ANSWER)
                ):
                    raise UserInputError("Expected Answer requires a real label and other verdicts require a placeholder")
                for result, records, challenge in (
                    (single, plain_records, plain_challenge),
                    (consensus, joint_records, joint_challenge),
                ):
                    verdict = result.abstention_verdict.decision
                    correct_option = None if label is None else result.choice_index == label
                    records.append((verdict, correct_option))
                    if expected is not None:
                        challenge.append(_ChallengeOutcome(
                            expected, verdict, correct_option, question.metadata.get("challenge_family", "unspecified"),
                            question.metadata.get("counterfactual_id"),
                        ))

        entry = {
            "ineligible_choice_questions": skipped,
            "choice": _selective_summary(plain_records),
            "joint_choice": _selective_summary(joint_records),
        }
        if plain_challenge:
            entry["challenge"] = {
                "choice": _challenge_summary(plain_challenge),
                "joint_choice": _challenge_summary(joint_challenge),
            }
        report["splits"][name] = entry
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate an EOS checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="checkpoint directory (contains model.pt)")
    parser.add_argument("--decision-dir", help="directory with val/test/test_ood .jsonl files")
    parser.add_argument("--decision-limit", type=int, default=None, help="max examples per split")
    parser.add_argument("--lm-data", help="prepared corpus directory (val.bin)")
    parser.add_argument("--lm-batches", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--num-loops", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--no-order-check", action="store_true")
    parser.add_argument("--out", default=None, help="report path (default: <checkpoint>/eval_report.json)")
    args = parser.parse_args(argv)

    try:
        _run(args)
    except (UserInputError, OSError) as exc:
        raise SystemExit(f"Error: {exc}") from exc


def _lm_windows(data_dir: str, seq_len: int, vocab_size: int) -> TokenWindows:
    """The corpus's ``val`` windows; a malformed or unsuitable corpus is the caller's error."""
    try:
        with user_input():
            windows = TokenWindows(data_dir, "val", seq_len)
    except KeyError as exc:
        raise UserInputError(f"{data_dir}: meta.json has no {exc} entry") from exc
    if windows.vocab_size > vocab_size:
        raise UserInputError(
            f"{data_dir} was prepared with {windows.vocab_size} token ids, the model has {vocab_size}"
        )
    return windows


def _run(args: argparse.Namespace) -> None:
    check_eval_args(args.alpha, args.num_loops, args.decision_limit)
    for flag, value in (("--batch-size", args.batch_size), ("--seq-len", args.seq_len), ("--lm-batches", args.lm_batches)):
        if value < 1:
            raise UserInputError(f"{flag} must be at least 1, got {value}")
    device = resolve_device(args.device)
    policy = resolve_precision(args.precision, device)
    splits = load_splits(args.decision_dir, limit=args.decision_limit) if args.decision_dir else {}
    if args.decision_dir and not splits:
        raise UserInputError(f"No decision splits found in {args.decision_dir}")
    model = load_model(args.checkpoint, device)
    check_num_loops(model, args.num_loops)
    report: dict[str, Any] = {
        "checkpoint": os.path.abspath(args.checkpoint), "device": str(device), "precision": policy.name,
    }

    if args.lm_data:
        windows = _lm_windows(args.lm_data, args.seq_len, model.config.vocab_size)
        report["lm"] = evaluate_lm(model, windows, args.batch_size, args.lm_batches, device, policy, num_loops=args.num_loops)

    if splits:
        report["decisions"], _ = evaluate_decisions(
            model, splits, device=device, policy=policy, checkpoint=args.checkpoint,
            tokenizer=load_tokenizer(args.checkpoint, args.tokenizer), num_loops=args.num_loops,
            alpha=args.alpha, order_check=not args.no_order_check,
        )

    out = args.out or os.path.join(args.checkpoint, "eval_report.json")
    write_json(out, report)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
