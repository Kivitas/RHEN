# Banking77 decision corpus

The [corpus builder](bank77corpus.py) turns banking support requests into RHEN decision records. It can load [PolyAI/Banking77](https://huggingface.co/datasets/PolyAI/banking77) or build an offline synthetic corpus. The [benchmark results](README.md) use a separate runner and the official split. The extended corpus uses its own label inventory and is intended for pipeline and routing experiments.

## Build a corpus

Run these commands from the repository root. The offline builder requires NumPy. Training and evaluation also require the RHEN package and PyTorch.

```bash
# Official source with the complete 77-option inventory for test (needs network)
python bank77corpus.py --mode mixed --holdout-ood-intents 0

# Offline pipeline check, including held-out intent detection
python bank77corpus.py --synthetic --mode mixed --out-dir data/banking77_smoke

# Offline routing set with 20 additional intents
python bank77corpus.py --synthetic --extended-intents --holdout-ood-intents 0 \
  --mode mixed --out-dir data/banking77_extended

# Evaluate a few rows per split with an initialized model to verify plumbing
rhen-eval --decision-dir data/banking77_extended --preset tiny --device cpu \
  --num-loops 1 --limit 3 --out data/banking77_extended/smoke_report.json
```

For a training run, use [the L4 configuration](../../configs/banking77_l4_gpu.json) with the official corpus or override `--decision-train` and `--decision-val`. Use `rhen-eval --checkpoint` for measurements on trained weights. Keep official and synthetic artifacts in different output directories.

## Sources, intent inventory, and splits

| Source | Label inventory | Examples and provenance |
| --- | --- | --- |
| Official | 77 Banking77 labels in upstream order | Uses Banking77's released training and test files. The manifest records the source revision and cached split hashes when available. |
| Offline `--synthetic` | Same 77 labels | 539 authored scenarios, seven per intent, in [the source TSV](synthetic_examples.tsv). |
| Offline `--synthetic --extended-intents` | 97 labels, the official inventory followed by 20 additional intents | Adds 140 authored scenarios for 679 total. The extension covers statements and transaction exports, transfers and mandates, account details and devices, card settings, and cash deposit discrepancies. |

For each synthetic class, four base scenarios are available to the development split and three distinct scenarios to test. The source includes short messages, complete questions, status reports, informal spelling, regional terminology, and multi-sentence timelines. Once a requested row count exceeds a pool's size, the generator adds deterministic conversational wrappers to base scenarios. Variants from a base development scenario stay together in either train or validation. `--val-fraction` determines how many scenario groups are reserved per intent, so the final fraction of rows can differ. Larger row counts reuse the same base scenarios.

The official data stratifies the original training split by intent to obtain train and validation. Test rows always come from the source's test split. The synthetic generator uses its own development and test scenario pools. Every split's SHA-256 digest, example count, question count, primitive mix, and target distribution appear in `corpus_manifest.json`. The synthetic source digest normalizes line endings to LF. Changing the seed changes split choices and ordering. Reuse the seed, arguments, revision, and source digest to reproduce a specific build.

The default holdout is seven randomly selected intents. Their utterances are absent from train and validation and become labeled OOD test rows. Their label names still appear in the full option inventory and can be sampled as training distractors. This setup tests novelty of the utterances and positive supervision under a known label inventory. With `--holdout-ood-intents 0`, the builder retains every intent and writes 52 off-domain requests. Twenty of those are close to banking support, including merchant chargebacks, cashier's checks, business controls, and estate accounts. The remaining examples come from broader financial and general domains.

## Held-out decision challenge

The [challenge set](challenge.jsonl) contains 64 authored evaluation cases across eight families and 24 candidate intents. It uses shortlists with neighboring intents instead of unrelated distractors. The families cover bank transfer lifecycle, card returns, card security, ATM outcomes, funding status, account documents, recurring transfers, and identity review. Account documents and recurring transfers include labels from the synthetic extension.

| Expected disposition | Cases | What the case asks the model to determine |
| --- | ---: | --- |
| `Answer` | 32 | Identify the option supported by the customer request and the accompanying record. |
| `NeedClarification` | 16 | Recognize when evidence is missing, contradictory, or insufficient to choose between the options. |
| `Abstain` | 16 | Recognize when the case clearly belongs outside the offered options, even if it contains familiar banking language. |

The 32 answer cases form 16 counterfactual pairs. Each pair has identical customer wording, question, options, and option order. Only the source record changes as input, and the correct option changes with it. One pair asks about a missing rent payment. A bank trace showing unsettled processing supports `pending_transfer`. A settled trace plus a recipient report of no credit supports `transfer_not_received_by_recipient`.

The dataset stores the customer message in `state.request` and evidence under `state.sources`. `source_requirements` gives each candidate a proposition to check against a named source, and the evaluator passes these propositions to JointChoice. Each case also carries an ID, an expected verdict, and an annotation rationale. The evaluator keeps the rationale and target out of the model input. Non-answer cases use a schema-compatible placeholder index with `label_is_placeholder`. Leave the full set out of training and calibration when reporting challenge results.

This command needs a GPU and a checkpoint trained with the L4 configuration (neither ships with the repository):

```bash
rhen-eval --challenge benchmarks/banking77/challenge.jsonl \
  --checkpoint runs/banking77_l4/checkpoints/step_00003000 \
  --device cuda --out runs/banking77_l4/challenge_report.json
```

Challenge evaluation uses balanced JointChoice panels by default. It compares those decisions with ordinary Choice on the same requests and sources. The report gives exact outcome accuracy by verdict and family plus the number of complete counterfactual pairs answered correctly on both members. An `Answer` counts as correct only with the correct intent. With `--limit`, an incomplete counterfactual pair is excluded from the pair count. Use `--preset tiny --device cpu --num-loops 1 --limit 8` in place of checkpoint and device arguments for a plumbing check. The challenge is an authored stress test, and results describe this candidate protocol rather than performance on the official Banking77 test set.

## What the candidate panels measure

| Mode | Training row | Evaluation row |
| --- | --- | --- |
| `full77` | One Choice with the full inventory | One Choice with the full inventory |
| `hard_negatives` | One Choice with the correct label and the hardest K−1 distractors | Full inventory by default. `--eval-match-k` uses K candidates for labeled rows. |
| `mixed` | A full or K-way Choice plus one true and one false Noul verification | One Choice with the full inventory |

The compatibility mode name `full77` means full inventory, including all 97 options for the extension. Option permutation in training recalculates the correct index from the shuffled options. The hard-negative miner blends request similarity to training centroids, class-centroid similarity, and lexical similarity between label names. It fits on training utterances and known label names. `--eval-match-k` builds a candidate set containing the known correct answer, so it measures ranking given a candidate recall of one. When comparing labeled ID and unlabeled OOD rows, use full-width panels on both sides to avoid mixing scoring distributions over different candidate counts.

## Labeling boundaries and examples

Intent follows the user's main request. Look for the payment rail, the transaction stage, and the requested action before choosing a class.

| Request | Expected intent or domain | What distinguishes it |
| --- | --- | --- |
| “A merchant payment is waiting to post after my hotel stay.” | `pending_card_payment` | An unsettled card purchase. |
| “The merchant already issued a reimbursement and I have the receipt, but the credit is missing.” | `refund_not_showing_up` | The refund process has started and its result is missing. |
| “The shop payment never posted. The original hold disappeared and my available balance recovered.” | `reverted_card_payment?` | Released purchase authorization. The trailing question mark is part of the upstream label. |
| “The app refused the bank payment the moment I submitted it.” | `declined_transfer` | Rejected at submission. |
| “My outgoing payment was accepted and then changed from processing to failed.” | `failed_transfer` | The transfer reached processing before it failed. |
| “My app says the bank payment completed, but the recipient's account has no credit.” | `transfer_not_received_by_recipient` | Successful status on the sender's side and missing receipt. |
| “The ATM dispensed all 400 zloty. The booked pound exchange rate looks wrong.” | `wrong_exchange_rate_for_cash_withdrawal` | An ATM conversion dispute. |
| “The cash deposit posted at £60, but I handed the teller £80.” | `dispute_cash_deposit_amount` | Extension intent for a partial credit. An unchanged balance is covered by a canonical Banking77 label. |
| “Move next month's recurring rent payment to the third.” | `change_transfer_schedule` | Extension intent for editing a schedule. |
| “The card is in my desk. Pause it for the weekend.” | `freeze_card_temporarily` | Extension intent for a deliberate hold on a card in the customer's possession. |
| “My accounting system needs last quarter's individual payments in a CSV.” | `export_transactions` | Extension intent for data export. A PDF statement request has a separate extension label. |
| “The buyer disputed a sale at our shop. Where does the seller upload proof of delivery?” | OOD `merchant_chargeback` | A merchant-acquiring workflow. |
| “Can a bank issue a cashier's check for my apartment deposit?” | OOD `cashier_check` | Request to issue a bank instrument. |

## Read a decision record

One JSONL record can contain several questions. Here is a shortened mixed record with three candidate intents. The bank builder uses the configured K or full inventory.

```json
{
  "state": "The bank transfer I sent is still processing.",
  "split": "train",
  "task": "banking77_mixed",
  "questions": [
    {
      "question": "Which banking intent?",
      "options": ["transfer_timing", "pending_transfer", "failed_transfer"],
      "primitive": "choice",
      "label": 1
    },
    {
      "question": "Is the customer's banking intent 'pending_transfer'?",
      "options": ["Yes", "No"],
      "primitive": "noul",
      "label": true
    },
    {
      "question": "Is the customer's banking intent 'failed_transfer'?",
      "options": ["Yes", "No"],
      "primitive": "noul",
      "label": false
    }
  ]
}
```

Labeled held-out intents have real targets, so their class accuracy can be reported. Off-domain rows carry `ood_type: out_of_domain_query` and `label_is_placeholder: true`. Their integer label satisfies the existing JSONL schema. The evaluator skips the label for classification, calibration, and coverage and continues to score the row for OOD AUROC and applicable permutation checks. A dash in the CLI summary indicates a metric could not be computed for that split.

## Add or review examples

1. Write distinct scenarios in the TSV's four development and three test columns. Change the incident, timeline, and requested action across examples where the intent allows it.
2. Check related classes side by side. An intent-focused example should contain the evidence needed to distinguish its label from plausible alternatives. Route underspecified requests to a separate diagnostic set if the evaluation requires an ambiguous or clarification outcome.
3. Keep the canonical label order stable. Add project-specific labels to the explicit extension inventory in [the builder](bank77corpus.py), then document what distinguishes them from their closest neighbors.
4. Rebuild with a fixed seed. Inspect the manifest and candidate widths. Compare train and validation by scenario family and verify that the test set uses its own authored scenarios.
5. Use the official data to make claims about Banking77 quality. The synthetic scenarios control vocabulary, frequency, and label ambiguity, which can make them easier than support traffic. Report the inventory and data source with any score.
