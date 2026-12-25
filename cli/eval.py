"""rhen-eval: CLI for evaluating RHEN decision accuracy, ECE calibration, Brier score, and OOD AUROC.

Evaluates decision quality metrics:
- Decision Accuracy: Top-1 categorical accuracy and multi-choice exact match
- ECE (Expected Calibration Error): Binned top-label confidence calibration
- Brier Score: Mean squared error of predicted probabilities
- OOD AUROC: Free energy and confidence separation between test and test_ood
- Option Order Consistency: Total variation and flip rate under option permutations
- Conformal Prediction: Empirical coverage and prediction set cardinality
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from typing import Any, Optional

from cli._errors import report_user_errors
from rhen import RhenEngine
from rhen.research import device as devmod
from rhen.research.errors import UserInputError
from rhen.research.evaluate import (
    check_eval_args,
    evaluate_decisions,
    joint_choice_report,
    load_examples,
    load_splits,
    resolve_precision,
)
from rhen.research.inference import (
    CALIBRATION_FILE,
    apply_calibration,
    check_num_loops,
    load_calibration,
    load_model,
    load_tokenizer,
    resolve_device,
)
from rhen.research.manifest import write_json
from rhen.research.presets import preset_config

try:
    from rhen.config import EOSConfig
    from rhen.model import EOSModel
except (ImportError, ModuleNotFoundError):
    from config import EOSConfig
    from model import EOSModel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rhen-eval",
        description="Evaluate RHEN decision accuracy, calibration (ECE), Brier score, and OOD AUROC.",
    )
    # Model specification
    parser.add_argument(
        "-c",
        "--checkpoint",
        default=None,
        help="Path to trained checkpoint directory containing model.pt and model_config.json.",
    )
    parser.add_argument(
        "--preset",
        choices=["tiny", "small", "base"],
        default="tiny",
        help="Model preset if evaluating an initialized model without checkpoint (default: tiny).",
    )

    # Data specification
    parser.add_argument(
        "-d",
        "--decision-dir",
        "--data-dir",
        dest="decision_dir",
        default=None,
        help="Directory containing val.jsonl, test.jsonl, and test_ood.jsonl.",
    )
    parser.add_argument(
        "--val",
        default=None,
        help="Explicit path to validation split JSONL (used for calibration fitting).",
    )
    parser.add_argument(
        "--test",
        default=None,
        help="Explicit path to in-distribution test split JSONL.",
    )
    parser.add_argument(
        "--test-ood",
        "--ood",
        dest="test_ood",
        default=None,
        help="Explicit path to out-of-distribution test split JSONL.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of examples to evaluate per split (useful for smoke tests).",
    )

    parser.add_argument(
        "--challenge", default=None,
        help="Held-out JSONL cases with expected verdicts and optional source requirements.",
    )

    # Evaluation options
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.1,
        help="Conformal prediction error rate alpha (target coverage: 1 - alpha, default: 0.1).",
    )
    parser.add_argument(
        "--num-loops",
        type=int,
        default=None,
        help="Number of recurrent computation loops (default: model config default).",
    )
    parser.add_argument(
        "--no-order-check",
        action="store_true",
        help="Disable option permutation invariance consistency checks.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for permutation evaluation (default: 0).",
    )

    parser.add_argument(
        "--joint-choice", choices=["reverse", "balanced"],
        help="Compare SDK Choice and JointChoice coverage and accuracy on categorical questions.",
    )
    parser.add_argument(
        "--joint-min-panel-margin", type=float, default=0.0,
        help="Require this winner-to-runner-up margin in every JointChoice panel.",
    )
    parser.add_argument(
        "--joint-min-panel-probability", type=float, default=0.0,
        help="Require this winner probability in every JointChoice panel.",
    )

    # Hardware & System
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cpu, cuda, cuda:0, etc. (default: auto).",
    )
    parser.add_argument(
        "--precision",
        choices=["auto", "fp32", "bf16", "fp16"],
        default="fp32",
        help="Compute precision policy: auto, fp32, bf16, fp16 (default: fp32).",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer path or asset directory (default: bundled EOS tokenizer).",
    )

    # Output options
    parser.add_argument(
        "-o",
        "--out",
        default=None,
        help="File path to write complete evaluation JSON report (default: <checkpoint>/eval_report.json or eval_report.json).",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress terminal summary output.",
    )
    return parser


def format_summary_card(report: dict[str, Any]) -> str:
    """Format evaluation results into a clean terminal report card."""
    lines = []
    lines.append("=" * 72)
    lines.append("                  RHEN DECISION EVALUATION REPORT                 ")
    lines.append("=" * 72)

    # Calibration section
    cal = report.get("decisions", {}).get("calibration")
    if cal:
        lines.append(f"Calibration Parameters (fitted on val, n={cal.get('n_calibration', 0)}):")
        lines.append(f"  * Temperature Scaling    : {cal.get('temperature', 1.0):.4f}")
        lines.append(f"  * Conformal Target       : {1.0 - cal.get('conformal_alpha', 0.1):.1%}")
        lines.append(f"  * Conformal Threshold    : {cal.get('conformal_qhat', 0.0):.4f}")
        lines.append("-" * 72)

    # Table per split
    splits = report.get("decisions", {}).get("splits", {})
    col_w = [12, 10, 10, 10, 10, 14]
    header = f"{'SPLIT':<{col_w[0]}} | {'ACCURACY':<{col_w[1]}} | {'BRIER':<{col_w[2]}} | {'ECE':<{col_w[3]}} | {'NLL':<{col_w[4]}} | {'CONF COVERAGE':<{col_w[5]}}"
    if splits:
        lines.append(header)
        lines.append("-" * 72)

    for split_name in ("val", "test", "test_ood"):
        split_data = splits.get(split_name)
        if not split_data:
            continue
        # Prefer calibrated metrics if available, else raw
        raw_m = split_data.get("raw", {}).get("single_label", {})
        cal_m = split_data.get("calibrated", {}).get("single_label", raw_m)

        metrics = {**raw_m, **cal_m}
        acc, brier, ece, nll, coverage = [
            format(metrics[metric], spec) if metric in metrics else "-"
            for metric, spec in (
                ("accuracy", ".2%"), ("brier", ".4f"), ("ece", ".4f"),
                ("nll", ".4f"), ("conformal_coverage", ".1%"),
            )
        ]

        lines.append(f"{split_name:<{col_w[0]}} | {acc:<{col_w[1]}} | {brier:<{col_w[2]}} | {ece:<{col_w[3]}} | {nll:<{col_w[4]}} | {coverage:<{col_w[5]}}")

    if splits:
        lines.append("-" * 72)

    # OOD Detection AUROC
    ood = report.get("decisions", {}).get("ood_detection")
    if ood:
        lines.append("Out-of-Distribution (OOD) Separation (test vs. test_ood):")
        lines.append(f"  * Free Energy AUROC      : {ood.get('auroc_free_energy', 0.0):.4f} (higher = better separation)")
        lines.append(f"  * Uncertainty AUROC      : {ood.get('auroc_max_prob', 0.0):.4f}")
        lines.append("-" * 72)

    # Permutation consistency
    test_split = splits.get("test", {})
    tv_info = test_split.get("raw", {}).get("permutation_consistency")
    if tv_info:
        lines.append("Option Order Invariance (Permutation Consistency on test):")
        lines.append(f"  * Mean Total Variation   : {tv_info.get('mean_total_variation', 0.0):.4f}")
        lines.append(f"  * Argmax Flip Rate       : {tv_info.get('argmax_flip_rate', 0.0):.2%}")
        lines.append("-" * 72)

    comparison = report.get("joint_choice")
    if comparison:
        lines.append("SDK Choice comparison (labeled coverage / accuracy when answered)")
        for split_name, split in comparison["splits"].items():
            for method in ("choice", "joint_choice"):
                metrics = split[method]
                values = [
                    f"{metrics[key]:.1%}" if metrics[key] is not None else "-"
                    for key in ("labeled_coverage", "accuracy_when_answered")
                ]
                lines.append(f"  {split_name:<12} {method:<13} {' / '.join(values)}")
            if split.get("challenge"):
                lines.append(f"  {split_name:<12} exact challenge outcomes")
                for method, scores in split["challenge"].items():
                    lines.append(
                        f"    {method:<13} {scores['accuracy']:.1%} on {scores['cases']} cases"
                        f", pairs {scores['correct_counterfactual_pairs']}/{scores['complete_counterfactual_pairs']}"
                    )
        lines.append("-" * 72)

    lines.append("=" * 72)
    return "\n".join(lines)


@report_user_errors
def run(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    check_eval_args(args.alpha, args.num_loops, args.limit)
    for flag, value in (
        ("--joint-min-panel-margin", args.joint_min_panel_margin),
        ("--joint-min-panel-probability", args.joint_min_panel_probability),
    ):
        if not 0.0 <= value <= 1.0:
            raise UserInputError(f"{flag} must be in [0, 1], got {value}")
    if args.challenge and not os.path.isfile(args.challenge):
        parser.error(f"Challenge file not found: {args.challenge}")
    device = resolve_device(args.device)
    policy = resolve_precision(args.precision, device)

    splits = load_splits(args.decision_dir, args.val, args.test, args.test_ood, args.limit)
    challenge = load_examples(args.challenge, args.limit) if args.challenge else []
    if not splits and not challenge:
        sys.stderr.write(
            "Error: No decision splits found. Specify --decision-dir, --challenge, --val, --test, or --test-ood.\n"
        )
        return 1

    # Load or initialize model
    if args.checkpoint:
        model = load_model(args.checkpoint, device)
    else:
        cfg = EOSConfig(**preset_config(args.preset))
        model = EOSModel(cfg).to(device)
        model.eval()
    check_num_loops(model, args.num_loops)
    tokenizer = load_tokenizer(args.checkpoint, args.tokenizer)

    report: dict[str, Any] = {
        "checkpoint": os.path.abspath(args.checkpoint) if args.checkpoint else f"preset:{args.preset}",
        "device": str(device),
        "precision": policy.name,
    }

    calibration = None
    if splits:
        report["decisions"], calibration = evaluate_decisions(
            model,
            splits,
            device=device,
            policy=policy,
            checkpoint=args.checkpoint,
            tokenizer=tokenizer,
            num_loops=args.num_loops,
            alpha=args.alpha,
            order_check=not args.no_order_check,
            seed=args.seed,
        )

    if args.joint_choice or challenge:
        comparison_splits = dict(splits) if args.joint_choice else {}
        if challenge:
            comparison_splits["challenge"] = challenge
        engine = RhenEngine(model=model, tokenizer=tokenizer, device=device)
        # Compare what rhen-decide would deploy: calibrated, when a calibration exists.
        source = "fitted in this run"
        if calibration is None and args.checkpoint:
            calibration = load_calibration(args.checkpoint)
            source = os.path.join(args.checkpoint, CALIBRATION_FILE)
        if calibration is not None:
            apply_calibration(engine, calibration)
        with devmod.autocast(device, policy):
            report["joint_choice"] = joint_choice_report(
                engine, comparison_splits, order_strategy=args.joint_choice or "balanced",
                min_panel_margin=args.joint_min_panel_margin,
                min_panel_probability=args.joint_min_panel_probability,
                num_loops=args.num_loops,
            )
        report["joint_choice"]["calibration"] = None if calibration is None else {
            "source": source,
            "temperature": calibration.temperature,
            "conformal_alpha": calibration.conformal_alpha,
            "conformal_qhat": calibration.conformal_qhat,
        }

    # Determine report output path
    out_path = args.out
    if not out_path:
        out_path = (
            os.path.join(args.checkpoint, "eval_report.json")
            if args.checkpoint
            else "eval_report.json"
        )

    write_json(out_path, report)

    if not args.quiet:
        print(format_summary_card(report))
        print(f"Complete evaluation report written to: {out_path}\n")

    return 0


def main(argv: Optional[Sequence[str]] = None) -> None:
    sys.exit(run(argv))


if __name__ == "__main__":
    main()
