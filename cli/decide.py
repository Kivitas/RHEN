"""rhen-decide: Evaluate decisions from command line or stdin on a given state and typed questions.

Evaluates typed non-autoregressive decision primitives concurrently in a single forward pass:
- Noul: Binary semantic truth / proposition evaluation
- Choice: Categorical 1-of-K selection
- Score: Ordinal / continuous level scoring
- MultiChoice: Independent subset selection
- Range: Bounded continuous interval regression
- Extract: Non-autoregressive span pointer extraction
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

from cli._errors import report_user_errors
from rhen.research.errors import UserInputError, user_input
from rhen.research.inference import (
    apply_calibration,
    check_num_loops,
    load_calibration,
    load_model,
    load_tokenizer,
    resolve_device,
)
from rhen.research.presets import preset_config
try:
    from rhen.config import EOSConfig
    from rhen.model import EOSModel
except (ImportError, ModuleNotFoundError):
    from config import EOSConfig
    from model import EOSModel

from rhen import (
    Choice,
    ChoiceResult,
    Extract,
    ExtractResult,
    JointChoice,
    JointChoiceResult,
    MultiChoice,
    MultiChoiceResult,
    Noul,
    NoulResult,
    Range,
    RangeResult,
    RhenEngine,
    Score,
    ScoreResult,
)


#: Same five levels as ``RhenEngine.score`` uses when none are given.
DEFAULT_SCORE_LEVELS = ["Level 0", "Level 1", "Level 2", "Level 3", "Level 4"]


def _looks_like_path_or_json(text: str) -> bool:
    if text.startswith(("{", "[")) or text.endswith(("}", "]")):
        return True
    # One token with a path separator or a short extension (".jsn" and other typos included).
    return not any(c.isspace() for c in text) and bool(re.search(r"[/\\]|\.[A-Za-z0-9]{1,5}\W*$", text))


def _parse_state_arg(state_arg: Optional[str]) -> Any:
    """Parse state from CLI argument (JSON string, @file path, or text)."""
    if not state_arg:
        return None
    if state_arg.startswith("@"):
        path = state_arg[1:]
        if not os.path.exists(path):
            raise FileNotFoundError(f"State file not found: {path}")
        with user_input(), open(path, "r", encoding="utf-8") as fh:
            content = fh.read().strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content

    if os.path.isfile(state_arg):
        with user_input(), open(state_arg, "r", encoding="utf-8") as fh:
            content = fh.read().strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content

    try:
        return json.loads(state_arg)
    except (json.JSONDecodeError, ValueError):
        if _looks_like_path_or_json(state_arg.strip()):
            sys.stderr.write(
                f"Warning: state {state_arg[:60]!r} is not a file or valid JSON; reading it as literal text.\n"
            )
        return state_arg


def _string_list(item: Dict[str, Any], key: str) -> List[str]:
    values = item.get(key, [])
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise UserInputError(f"{key!r} must be a list of strings, got {values!r}")
    return values


def _number(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise UserInputError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(number):
        raise UserInputError(f"{name} must be finite, got {value!r}")
    return number


def _bounds(low: Any, high: Any, low_name: str, high_name: str) -> Dict[str, float]:
    bounds = {low_name: _number(low, low_name), high_name: _number(high, high_name)}
    if not bounds[low_name] < bounds[high_name]:
        raise UserInputError(f"{low_name} must be below {high_name}, got {low} and {high}")
    return bounds


def _score(question: str, levels: List[str], min_score: Any = 0.0, max_score: Any = 10.0) -> Score:
    if len(set(levels)) != len(levels):
        raise UserInputError(f"Score levels must be unique, got {levels}")
    return Score(
        question=question,
        levels=list(levels) or list(DEFAULT_SCORE_LEVELS),
        **_bounds(min_score, max_score, "min_score", "max_score"),
    )


@user_input()
def _dict_to_primitive(item: Dict[str, Any]) -> Any:
    """Convert question dict to corresponding RHEN typed primitive."""
    if not isinstance(item, dict):
        raise UserInputError(f"each question must be a JSON object, got {item!r}")
    kind = str(item.get("type", item.get("primitive", "choice"))).lower()
    if kind not in ("noul", "choice", "joint_choice", "score", "multichoice", "range", "extract"):
        raise UserInputError(f"Unknown primitive type: {kind}")
    question = item.get("question", item.get("proposition", ""))
    if kind == "noul":
        question = question or item.get("text", "")
    elif kind == "extract":
        question = item.get("slot_name", item.get("slot", question))
    if not isinstance(question, str) or not question.strip():
        raise UserInputError(f"{kind} question needs non-empty text: {item!r}")

    if kind == "noul":
        return Noul(proposition=question)
    elif kind == "choice":
        return Choice(question=question, options=_string_list(item, "options"))
    elif kind == "joint_choice":
        return JointChoice(
            question, item.get("options", []), requirements=item.get("requirements", {}),
            min_margin=item.get("min_margin", 0.10), max_order_tv=item.get("max_order_tv", 0.20),
            min_support=item.get("min_support", 0.65), order_strategy=item.get("order_strategy", "reverse"),
            min_panel_margin=item.get("min_panel_margin", 0.0),
            min_panel_probability=item.get("min_panel_probability", 0.0),
        )
    elif kind == "score":
        return _score(question, _string_list(item, "levels"), item.get("min_score", 0.0), item.get("max_score", 10.0))
    elif kind == "multichoice":
        threshold = _number(item.get("threshold", 0.5), "threshold")
        if not 0.0 <= threshold <= 1.0:
            raise UserInputError(f"threshold must be in [0, 1], got {threshold}")
        return MultiChoice(question=question, options=_string_list(item, "options"), threshold=threshold)
    elif kind == "range":
        return Range(
            question=question,
            **_bounds(item.get("min_val", 0.0), item.get("max_val", 100.0), "min_val", "max_val"),
        )
    return Extract(slot_name=question, query=item.get("query", ""))


def _questions_from_list(items: Any, source: str) -> List[Any]:
    if not isinstance(items, list):
        raise UserInputError(f"{source} must be a JSON array of question objects")
    return [_dict_to_primitive(item) for item in items]


def _questions_from_json(text: str, source: str) -> List[Any]:
    try:
        items = json.loads(text)
    except json.JSONDecodeError as exc:
        raise UserInputError(f"{source} is not valid JSON: {exc}") from exc
    return _questions_from_list(items, source)


def _serialize_result(res: Any, engine: Optional[RhenEngine] = None, check_abstention: bool = True) -> Dict[str, Any]:
    """Serialize a typed primitive result into a clean dictionary."""
    data: Dict[str, Any] = {}
    free_energy = getattr(res, "free_energy", None)
    conformal_set = getattr(res, "conformal_set", None)

    if isinstance(res, NoulResult):
        data = {
            "primitive": "noul",
            "proposition": res.proposition,
            "decision": bool(res.decision),
            "p_true": float(res.p_true),
            "confidence": float(res.confidence),
        }
    elif isinstance(res, JointChoiceResult):
        data = res.to_dict()
        data["primitive"] = "joint_choice"
        verdict = data.pop("abstention_verdict")
        data["abstention"] = {"action": verdict["decision"], "reasons": verdict["reasons"]}
        return data
    elif isinstance(res, ChoiceResult):
        data = {
            "primitive": "choice",
            "question": res.question,
            "choice_label": str(res.choice_label),
            "choice_index": int(res.choice_index),
            "confidence": float(res.confidence),
            "probabilities": res.probabilities,
        }
    elif isinstance(res, ScoreResult):
        data = {
            "primitive": "score",
            "question": res.question,
            "score": float(res.score),
            "confidence": float(res.confidence),
            "level_probabilities": res.level_probabilities,
        }
    elif isinstance(res, MultiChoiceResult):
        data = {
            "primitive": "multichoice",
            "question": res.question,
            "selected_options": list(res.selected_options),
            "confidence": float(res.confidence),
            "probabilities": res.probabilities,
        }
    elif isinstance(res, RangeResult):
        data = {
            "primitive": "range",
            "question": res.question,
            "expected_value": float(res.expected_value),
            "interval_low": float(res.interval_low),
            "interval_high": float(res.interval_high),
            "confidence": float(res.confidence),
        }
    elif isinstance(res, ExtractResult):
        data = {
            "primitive": "extract",
            "slot_name": res.slot_name,
            "extracted_value": str(res.extracted_value),
            "start_idx": int(res.start_idx),
            "end_idx": int(res.end_idx),
            "confidence": float(res.confidence),
        }
    elif hasattr(res, "__dict__"):
        data = dict(res.__dict__)
    else:
        data = {"result": str(res)}

    if free_energy is not None:
        data["free_energy"] = float(free_energy)
    if conformal_set is not None:
        data["conformal_set"] = conformal_set

    if check_abstention and engine is not None:
        probs = getattr(res, "probabilities", None)
        if probs is None and hasattr(res, "p_true"):
            probs = [float(res.p_true), 1.0 - float(res.p_true)]
        verdict = getattr(res, "abstention_verdict", None)
        if verdict is None:
            verdict = engine.abstention_verdict(
                probabilities=probs, free_energy=free_energy, conformal_set=conformal_set,
            )
        data["abstention"] = {
            "action": verdict.decision,
            "reasons": verdict.reasons,
        }

    return data


def _decision_value(r: Dict[str, Any]) -> str:
    """The decided value of a serialized result; False, 0.0 and "" are values too."""
    if "choice_label" in r:
        return str(r["choice_label"])
    if "decision" in r:
        return str(r["decision"])
    if "score" in r:
        return f"{r['score']:.2f}"
    if "selected_options" in r:
        return str(r["selected_options"])
    if "expected_value" in r:
        return f"{r['expected_value']:.2f}"
    return str(r.get("extracted_value") or "-")


def format_table(results: List[Dict[str, Any]]) -> str:
    """Format evaluation results into a clean ASCII table."""
    lines = []
    header = f"{'PRIMITIVE':<12} | {'QUESTION / PROPOSITION':<32} | {'DECISION / VALUE':<22} | {'CONF':<6} | {'ACTION':<7}"
    lines.append(header)
    lines.append("-" * len(header))
    for r in results:
        prim = r.get("primitive", "-")
        q = r.get("question") or r.get("proposition") or r.get("slot_name") or "-"
        if len(q) > 30:
            q = q[:27] + "..."
        dec = _decision_value(r)
        if len(dec) > 20:
            dec = dec[:17] + "..."
        conf = f"{r.get('confidence', 0.0):.2f}"
        act = r.get("abstention", {}).get("action", "ANSWER")
        lines.append(f"{prim:<12} | {q:<32} | {dec:<22} | {conf:<6} | {act:<7}")
    return "\n".join(lines)


class _QuestionAction(argparse.Action):
    """Accumulate typed questions in the exact order they appear on the command line."""

    @user_input()
    def __call__(self, parser, namespace, values, option_string=None):
        text = values if isinstance(values, str) else values[0]
        if not text.strip():
            raise UserInputError(f"{option_string} needs non-empty text")
        items = getattr(namespace, "ordered_questions", None)
        if items is None:
            items = []
            setattr(namespace, "ordered_questions", items)

        if option_string == "--noul":
            items.append(Noul(proposition=values))
        elif option_string == "--choice":
            if len(values) < 2:
                parser.error("Choice requires at least question and 2 options: --choice 'Q?' opt1 opt2 ...")
            items.append(Choice(question=values[0], options=values[1:]))
        elif option_string == "--score":
            items.append(_score(values[0], values[1:]))
        elif option_string == "--multichoice":
            items.append(MultiChoice(question=values[0], options=values[1:]))
        elif option_string == "--range":
            min_v = values[1] if len(values) > 1 else 0.0
            max_v = values[2] if len(values) > 2 else 100.0
            items.append(Range(question=values[0], **_bounds(min_v, max_v, "min_val", "max_val")))
        elif option_string == "--extract":
            slot = values[0]
            query = values[1] if len(values) > 1 else ""
            items.append(Extract(slot_name=slot, query=query))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rhen-decide",
        description="Evaluate non-autoregressive decisions on structured state and typed questions.",
    )
    # State specification
    parser.add_argument(
        "-s",
        "--state",
        default=None,
        help="Structured state: JSON string, @file path, path to state file, or '-' for stdin.",
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="Force reading state or JSON request from standard input.",
    )

    # Typed questions CLI flags
    parser.add_argument(
        "--noul",
        action=_QuestionAction,
        metavar="PROPOSITION",
        help="Noul: Evaluate binary truth of proposition (can be repeated).",
    )
    parser.add_argument(
        "--choice",
        action=_QuestionAction,
        nargs="+",
        metavar=("QUESTION", "OPTION"),
        help="Choice: 1-of-K selection. Usage: --choice 'Question?' opt1 opt2 ... (can be repeated).",
    )
    parser.add_argument(
        "--score",
        action=_QuestionAction,
        nargs="+",
        metavar="ITEM",
        help="Score: Continuous/ordinal ranking. Usage: --score 'Risk level' [level1 level2 ...] (default: five levels).",
    )
    parser.add_argument(
        "--multichoice",
        action=_QuestionAction,
        nargs="+",
        metavar=("QUESTION", "OPTION"),
        help="MultiChoice: Subset selection. Usage: --multichoice 'Checks?' check1 check2 ...",
    )
    parser.add_argument(
        "--range",
        action=_QuestionAction,
        nargs="+",
        metavar="ITEM",
        help="Range: Interval regression. Usage: --range 'Latency (ms)' [min] [max]",
    )
    parser.add_argument(
        "--extract",
        action=_QuestionAction,
        nargs="+",
        metavar=("SLOT_NAME", "QUERY"),
        help="Extract: Span extraction. Usage: --extract slot_name [query]",
    )
    parser.add_argument(
        "-q",
        "--questions-file",
        default=None,
        help="Path to JSON file containing question definitions array.",
    )
    parser.add_argument(
        "--questions-json",
        default=None,
        help="Inline JSON array of question definitions.",
    )

    # Model and inference options
    parser.add_argument(
        "-c",
        "--checkpoint",
        default=None,
        help="Path to trained checkpoint directory containing model.pt and model_config.json.",
    )
    parser.add_argument(
        "--preset",
        default="tiny",
        choices=["tiny", "small", "base"],
        help="Model preset if no checkpoint is given (default: tiny).",
    )
    parser.add_argument(
        "-d",
        "--device",
        default="auto",
        help="Target device: auto, cpu, cuda, cuda:0, etc. (default: auto).",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer name or directory path (default: the checkpoint's training tokenizer, else bundled).",
    )
    parser.add_argument(
        "--num-loops",
        type=int,
        default=None,
        help="Recurrent loop count (default: config default).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Conformal prediction alpha error rate (default: the checkpoint calibration's alpha, else 0.05).",
    )
    parser.add_argument(
        "--ood-threshold",
        type=float,
        default=4.5,
        help="Free energy threshold for out-of-distribution detection (default: 4.5).",
    )
    parser.add_argument(
        "--no-abstain-check",
        action="store_true",
        help="Disable geometric abstention checking.",
    )

    # Output options
    parser.add_argument(
        "-f",
        "--format",
        default="json",
        choices=["json", "pretty", "table", "text"],
        help="Output format: json, pretty, table, or text (default: json).",
    )
    parser.add_argument(
        "-o",
        "--out",
        default=None,
        help="File path to write evaluation results (default: stdout).",
    )
    return parser


def build_questions_from_args(args: argparse.Namespace) -> List[Any]:
    """Parse typed questions from command-line arguments in order."""
    questions: List[Any] = list(getattr(args, "ordered_questions", []) or [])

    if args.questions_file:
        with user_input(), open(args.questions_file, "r", encoding="utf-8") as fh:
            questions.extend(_questions_from_json(fh.read(), args.questions_file))

    if args.questions_json:
        questions.extend(_questions_from_json(args.questions_json, "--questions-json"))

    return questions


def initialize_engine(args: argparse.Namespace) -> RhenEngine:
    """Initialize RhenEngine using either a checkpoint or a lightweight preset.

    A checkpoint brings its training tokenizer and, if ``rhen-eval`` has run, its decision
    calibration (see ``rhen.research.inference``).
    """
    if args.alpha is not None and not 0.0 < args.alpha < 1.0:
        raise UserInputError(f"--alpha must be between 0 and 1, got {args.alpha}")
    if math.isnan(args.ood_threshold):
        raise UserInputError("--ood-threshold must be a number, got nan")
    device = resolve_device(args.device)
    calibration = None
    if args.checkpoint:
        model = load_model(args.checkpoint, device)
        calibration = load_calibration(args.checkpoint)
    else:
        cfg = EOSConfig(**preset_config(args.preset))
        model = EOSModel(cfg).to(device)

    if calibration is not None and calibration.conformal_qhat is not None and args.alpha is not None:
        if not math.isclose(args.alpha, calibration.conformal_alpha):
            raise UserInputError(
                f"the checkpoint is calibrated for alpha={calibration.conformal_alpha}, not {args.alpha}; "
                f"drop --alpha or rerun rhen-eval with --alpha {args.alpha}"
            )

    check_num_loops(model, args.num_loops)
    tokenizer = load_tokenizer(args.checkpoint, args.tokenizer)
    engine = RhenEngine(model=model, tokenizer=tokenizer, device=device)
    engine.conformal_engine.alpha = 0.05 if args.alpha is None else args.alpha
    engine.ood_detector.ood_threshold = args.ood_threshold
    if calibration is not None:
        apply_calibration(engine, calibration)
    return engine


@report_user_errors
def run(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    state: Any = None
    stdin_data = None

    if args.stdin or args.state == "-" or (not args.state and not sys.stdin.isatty()):
        try:
            stdin_data = sys.stdin.read().strip()
        except Exception:
            stdin_data = None

    # Determine state and questions
    questions = build_questions_from_args(args)

    if stdin_data:
        # Check if stdin is a JSON object with state and questions
        try:
            parsed = json.loads(stdin_data)
        except json.JSONDecodeError:
            if not state:
                state = stdin_data
        else:
            if isinstance(parsed, dict) and ("state" in parsed or "questions" in parsed):
                state = parsed.get("state")
                if "questions" in parsed and not questions:
                    questions.extend(_questions_from_list(parsed["questions"], "stdin 'questions'"))
            elif args.state in (None, "-") or isinstance(parsed, list):
                state = parsed  # the input is the state itself

    if state is None and args.state and args.state != "-":
        state = _parse_state_arg(args.state)

    if state is None:
        parser.error("No state provided. Provide state via --state, @filename, or stdin.")

    if not questions:
        parser.error("No questions specified. Use --choice, --noul, --score, --multichoice, or stdin JSON.")

    engine = initialize_engine(args)

    # Perform single forward-pass evaluation
    start_t = time.perf_counter()
    raw_results = engine.evaluate(state, questions, num_loops=args.num_loops)
    elapsed_ms = (time.perf_counter() - start_t) * 1000.0

    serialized = [
        _serialize_result(r, engine=engine, check_abstention=not args.no_abstain_check)
        for r in raw_results
    ]

    calibration = getattr(engine, "calibration", None)
    output_payload: Dict[str, Any] = {
        "results": serialized,
        "elapsed_ms": round(elapsed_ms, 2),
        "device": str(engine.device),
        "num_questions": len(serialized),
        "calibration": None if calibration is None else {
            "temperature": calibration.temperature,
            "conformal_alpha": calibration.conformal_alpha,
            "conformal_qhat": calibration.conformal_qhat,
            "n_calibration": calibration.n_calibration,
        },
    }

    # Format output
    out_text = ""
    if args.format == "json":
        out_text = json.dumps(output_payload)
    elif args.format == "pretty":
        out_text = json.dumps(output_payload, indent=2)
    elif args.format == "table":
        table_str = format_table(serialized)
        out_text = f"{table_str}\n\nEvaluated {len(serialized)} decision(s) in {elapsed_ms:.1f}ms on {engine.device}"
    elif args.format == "text":
        lines = []
        for r in serialized:
            lines.append(f"[{r['primitive'].upper()}] {r.get('question') or r.get('proposition') or r.get('slot_name')}")
            lines.append(f"  Decision: {_decision_value(r)} (confidence: {r.get('confidence', 0.0):.4f})")
            if "abstention" in r:
                lines.append(f"  Action:   {r['abstention']['action']} (reasons: {r['abstention']['reasons']})")
        lines.append(f"Latency: {elapsed_ms:.1f}ms")
        out_text = "\n".join(lines)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(out_text + "\n")
    else:
        print(out_text)

    return 0


def main(argv: Optional[Sequence[str]] = None) -> None:
    sys.exit(run(argv))


if __name__ == "__main__":
    main()
