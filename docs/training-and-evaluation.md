# Training and evaluation architecture

[Runtime architecture](architecture.md) covers the SDK and model readouts. This guide follows the research path from a decision record to a loss, checkpoint, and evaluation report. The [Banking77 corpus guide](../benchmarks/banking77/corpus.md) gives a concrete example with a grouped synthetic split and two kinds of out-of-distribution evaluation.

## Record to batch to checkpoint

1. [`DecisionExample`](../rhen/research/data.py) loads one state and a list of questions per JSONL line. Each question includes `question`, `options`, `primitive`, and `label`. A categorical label is the zero-based position inside that row's options. A `noul` label is a JSON boolean, and a `noul` question has two options or none (exactly one is refused). `score` takes a numeric position in ordered levels. `multichoice` takes a list of option indices; its optional `threshold` is a number or `null`.
2. [`TrainingModule`](../rhen/research/train.py) builds packer items from those questions. The token input contains the state and question/options. The labels are read separately for loss computation. The trainer groups compatible decision packs for batch evaluation and handles unsupported batch layouts through individual forwards.
3. [`compute_rhen_multi_task_loss`](../rhen/rhen_loss.py) applies objective-specific losses to the corresponding prediction tensors. The research training loop can combine decision microsteps with language-model microsteps. Decision training calls the native differentiable forward method.
4. Optional permutation consistency runs the applicable questions with shuffled options. It compares distributions after restoring the canonical axis order. Remap categorical targets whenever the data builder changes option order. Preserve the natural order of score levels.
5. [Checkpointing](../rhen/research/checkpointing.py) stores model weights and configuration with training state. Training also records the resolved config, a run manifest, and metrics. `resume="never"` refuses a run directory that already holds checkpoints, resume records changed settings in `manifest.json` and refuses a different optimizer, and Ctrl-C saves a checkpoint before stopping (a second Ctrl-C aborts). Retain the corpus manifest alongside the checkpoint if you need to reproduce the exact label inventories, split settings, and data hashes.

Two dataset modes can exercise different parts of the same architecture. A single Banking77 choice measures categorical ranking. A mixed example packs that question with two Noul branches for binary verification over the same request. Its three questions are separate loss inputs associated with one state.

## Evaluation path

[`rhen-eval`](../cli/eval.py) loads a checkpoint or initializes a preset for a smoke test, then calls [`decision_report`](../rhen/research/evaluate.py). With `--checkpoint` and a validation split, it also writes `decision_calibration.json` into the checkpoint directory. A validation split holding only multichoice questions skips calibration. The report can compare raw and calibrated probabilities, supervised metrics, permutation consistency, and OOD detection. Use a trained checkpoint to make claims about model quality.

| Quantity | How the evaluator uses it |
| --- | --- |
| Accuracy, negative log-likelihood, Brier, ECE | Computed on examples with genuine class targets. Metrics aggregate by primitive and task as well as split. Post-hoc scalar temperature preserves the predicted ranking. |
| Selective risk and coverage | Sorts labeled predictions by confidence to measure accuracy under decreasing coverage. SDK abstention and downstream approval are separate decisions. |
| Conformal coverage and set size | The evaluator fits scalar temperature and then a quantile of `1 - p(true)` using validation. It reports empirical coverage and set sizes on test splits with class targets. The marginal split-conformal argument assumes exchangeable scores and a scoring rule fixed independently of the conformal calibration sample. The default report fits both stages on the same validation split. Treat these outputs as empirical calibration results and use a separate calibration sample for a formal guarantee. |
| Permutation consistency | Reorders eligible candidate lists and restores their original order before comparing probabilities. Total variation measures probability movement. Flip rate measures changes in the predicted class or selected set. |
| OOD AUROC | Uses higher free energy or higher uncertainty `1 - max(p)` to rank OOD against ID. AUROC is a ranking statistic. A deployed threshold has its own false-positive and false-negative rates. Free energy may vary with option count, so compare like-sized candidate panels when interpreting separation. |

`rhen-decide --checkpoint` loads that file and applies the fitted temperature and conformal threshold to Noul, Choice and Score answers. MultiChoice, Range and Extract stay uncalibrated. The Python SDK (`RhenEngine`) does not load the file on its own: it uses its configured scoring and abstention path unless you call `rhen.research.inference.apply_calibration`. A trained checkpoint, calibration file, and deployed policy therefore need explicit versioning when comparing offline results with application behavior.

## Compare Choice and JointChoice

Use the same trained checkpoint and labeled decision rows for both policies.

```bash
rhen-eval --checkpoint runs/example/checkpoints/step_00000100 \
  --decision-dir data/shortlist --joint-choice balanced \
  --joint-min-panel-margin 0.10 --out runs/example/joint-comparison.json
```

The additional report compares the ordinary SDK `Choice` verdict with the packed `JointChoice` verdict on the same categorical questions. The comparison uses raw SDK outputs and the supplied decision thresholds. It leaves the separately reported post-hoc calibration metrics in place. The comparison evaluates option ordering and consensus. When decision records carry `source_requirements` metadata, JointChoice also evaluates those checks against the supplied state sources.

| Metric | Denominator |
| --- | --- |
| Proposal accuracy | All labeled questions, including proposals the SDK withheld |
| Labeled coverage | All labeled questions. An `Answer` contributes to coverage. |
| Accuracy when answered | Labeled questions with an `Answer` verdict |
| Unlabeled answer rate | Questions with placeholder labels, such as off-domain examples |

The report also counts each verdict and the categorical questions excluded for unusable candidate lists. Empty denominators produce null metrics in JSON. Compare accuracy when answered together with coverage. A stricter policy may answer fewer questions even when its remaining answers are more accurate. Start with `--joint-choice reverse` on wide candidate lists such as the full Banking77 inventory, and use `balanced` on shorter lists.

For source-sensitive evaluation, use `rhen-eval --challenge` with a separate held-out file. Cases can specify an expected verdict in addition to a real or placeholder label. See the [Banking77 challenge set and scoring rules](../benchmarks/banking77/corpus.md#held-out-decision-challenge).

## Failure modes worth checking

| Symptom | Inspect |
| --- | --- |
| Accuracy drops after candidate shuffling | Verify that each label still points to the same option and that permutation diagnostics restore the original axis order. |
| Smoke-test accuracy looks unusually high | Check whether results use synthetic data, candidate selection based on the known label, or development scenarios whose wrapped variants occur in both splits. |
| A threshold detects broad off-domain examples but misses closely related cases | Compare held-out intents and banking-adjacent requests. Check score distributions at a common option width and review errors by intent or domain. |
| Validation and test disagree | Compare split hashes, candidate lists, model weights, loop count, the calibration split, label distribution, and checkpoints before attributing it to a model change. |
