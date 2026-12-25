# RHEN: Non-Autoregressive JEV-Type Decision Engine for Agentic AI

[![CI](https://github.com/Kivitas/RHEN/actions/workflows/ci.yml/badge.svg)](https://github.com/Kivitas/RHEN/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code of Conduct](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)
[![arXiv 2609.30266](https://img.shields.io/badge/arXiv-2609.30266-b31b1b.svg)](https://arxiv.org/abs/2609.30266)
[![arXiv 2609.29327](https://img.shields.io/badge/arXiv-2609.29327-b31b1b.svg)](https://arxiv.org/abs/2609.29327)
[![arXiv 2609.28879](https://img.shields.io/badge/arXiv-2609.28879-b31b1b.svg)](https://arxiv.org/abs/2609.28879)

**RHEN** is a non-autoregressive **JEV-type (Joint Evaluation)** decision engine for Autonomous Agents and Tool Orchestration. It is alpha-quality research code, not validated for production or safety-critical use; see [Known limitations](#known-limitations).

RHEN packs a shared state and caller-supplied decision branches into one sequence. The native backbone scores the branches in a packed forward pass without generating answer tokens. Typed outputs carry probabilities or other primitive-specific diagnostics. See the [runtime architecture](docs/architecture.md), [training and evaluation architecture](docs/training-and-evaluation.md), and [Banking77 corpus guide](benchmarks/banking77/corpus.md).

### 3-Line Quickstart

```python
from rhen import RhenEngine

engine = RhenEngine()
result = engine.choice("Cluster node cpu=99%, disk=full", "Action", ["Throttle", "Restart", "Ignore"])
print(f"Action: {result.choice_label} (Confidence: {result.confidence:.2%}, Abstained: {result.should_abstain})")
```

The repository ships no trained decision weights. A default `RhenEngine()` is randomly initialised, so the answers in this README are not meaningful and confidence is near zero. Train a model (see [CLI Reference](#cli-reference)) before judging decisions.

---

## Table of Contents

- [Why RHEN? Monolithic LLMs vs. JEV/RHEN](#why-rhen-monolithic-llms-vs-jevrhen)
- [The 7 Typed Semantic Primitives](#the-7-typed-semantic-primitives)
  - [1. Noul (Binary Semantic Truth)](#1-noul-binary-semantic-truth)
  - [2. Choice (Categorical 1-of-K Selection)](#2-choice-categorical-1-of-k-selection)
  - [3. Score (Ordered Continuous Spectrum)](#3-score-ordered-continuous-spectrum)
  - [4. MultiChoice (Independent Subset Selection)](#4-multichoice-independent-subset-selection)
  - [5. Range (Bounded Continuous Interval Regression)](#5-range-bounded-continuous-interval-regression)
  - [6. Extract (Non-Autoregressive Span Pointer Extraction)](#6-extract-non-autoregressive-span-pointer-extraction)
  - [7. Cascade (Multi-Stage Workflows)](#7-cascade-multi-stage-workflows)
- [Architecture Overview](#architecture-overview)
  - [2D Block-Causal Sequence Packing](#2d-block-causal-sequence-packing)
  - [Multi-Head Factorized Bilinear Pointer Head](#multi-head-factorized-bilinear-pointer-head)
  - [Question-Adaptive Temperature Calibration](#question-adaptive-temperature-calibration)
- [Two Modes of Operation](#two-modes-of-operation)
  - [Mode 1: Standalone with Native Looped Latent Backbone](#mode-1-standalone-with-native-looped-latent-backbone)
  - [Mode 2: Attached to a HuggingFace / PyTorch Encoder](#mode-2-attached-to-a-huggingface--pytorch-encoder)
- [Statistical Guarantees & Selective Abstention](#statistical-guarantees--selective-abstention)
  - [Split-Conformal Prediction Coverage (1 - alpha)](#split-conformal-prediction-coverage-1---alpha)
  - [Online Adaptive Conformal Risk Control](#online-adaptive-conformal-risk-control)
  - [Helmholtz Free Energy OOD Detection](#helmholtz-free-energy-ood-detection)
  - [Geometric Convex-Hull Selective Gate](#geometric-convex-hull-selective-gate)
- [Cryptographic Safety Fabric](#cryptographic-safety-fabric)
  - [Action Cards & Risk Tiers](#action-cards--risk-tiers)
  - [Dual-Custody Co-Signing & BFT Quorum Consensus](#dual-custody-co-signing--bft-quorum-consensus)
  - [Card Expiry, Decision Certificate & Abstention Gate](#card-expiry-decision-certificate--abstention-gate)
  - [Merkle Action Ledger](#merkle-action-ledger)
  - [Out-of-Band Audit Trail](#out-of-band-audit-trail)
- [Cognitive Extensions](#cognitive-extensions)
- [Predictive layer and forecast-aware decisions](#predictive-layer-and-forecast-aware-decisions)
- [Installation & Quickstart](#installation--quickstart)
- [Agent Framework Integrations](#agent-framework-integrations)
  - [1. LangChain / LangGraph Semantic Router](#1-langchain--langgraph-semantic-router)
  - [2. CrewAI / AutoGen Action Guard](#2-crewai--autogen-action-guard)
  - [3. FastAPI Low-Latency Decision Microservice](#3-fastapi-low-latency-decision-microservice)
- [Serialization & Storage Guide](#serialization--storage-guide)
- [Experimental configuration flags](#experimental-configuration-flags)
- [CLI Reference](#cli-reference)
- [Verification & Test Battery](#verification--test-battery)
- [Known limitations](#known-limitations)

---

## Why RHEN? Monolithic LLMs vs. JEV/RHEN

In typical agent systems, an LLM generates text tokens to choose tool parameters:

```
[Agent State] --> [Decode Token 1] --> [Decode Token 2] ... --> [Parse JSON] --> [Execute Tool]
```

This pipeline is inherently fragile: the LLM must invent syntax characters, probabilities are scattered across dozens of token positions, latency scales with generation length, and agents frequently hallucinate invalid action payloads.

RHEN replaces autoregression with **Joint Evaluation (JEV)**:

```
[Agent State || Branch 1: Q + Options || Branch 2: Q + Options] 
                           |
            [Single Forward Pass (O(1) Step)]
                           |
             [Multi-Head Bilinear Pointer Head]
                           |
[Branch 1: Calibrated Choice] + [Branch 2: Interval Range] + [Action Card HMAC]
```

### Architectural Comparison

| Dimension | Monolithic Autoregressive LLM | RHEN JEV Decision Engine |
| :--- | :--- | :--- |
| **Inference Latency** | $O(N)$ sequential autoregressive token steps (200ms - 3000ms+) | **$O(1)$ single forward pass**. Design target: <15ms on GPU, <50ms CPU. The CPU target is not met by the untrained example configuration (see [Known limitations](#known-limitations)) |
| **Decision Representation** | Free-form text / JSON strings subject to syntax errors | **Typed Semantic Primitives** (`Choice`, `Range`, `Extract`, etc.) |
| **Confidence Calibration** | Uncalibrated token-level softmax; overconfident on hallucinations | Temperature scaling and a Brier term are implemented; calibration is not yet measured on labelled data in this repo. |
| **Statistical Guarantees** | None (heuristic prompting) | Split-conformal and adaptive conformal machinery is implemented and unit-tested on synthetic data; empirical coverage on labelled data is not yet measured. |
| **Out-of-Distribution (OOD)**| Confidently hallucinated answers on unfamiliar distributions | **Helmholtz Free Energy** and **Geometric Convex-Hull Abstention** |
| **Safety & Authorization** | Post-hoc regex or vulnerable prompt guardrails | **Cryptographic HMAC-SHA256 Action Cards**, **Dual-Custody**, & **BFT Consensus** |
| **Auditability** | In-process log files easily deleted by rogue agents (arXiv:2609.30266) | **Out-of-Band Audit Ledger** (records already emitted cannot be rewritten undetected, but a compromised agent can still emit false records; see [Known limitations](#known-limitations)) and **Merkle Tree Inclusion Proofs** (design target: <0.1ms, not yet benchmarked) |
| **Backbone Compatibility** | Locked to proprietary LLM APIs | **Standalone looped core** OR **attached to ANY HuggingFace model** |

---

## The 7 Typed Semantic Primitives

RHEN defines seven formal, differentiable semantic primitives. All seven primitives are evaluated over a shared environment state without generating textual tokens.

```python
from rhen import (
    RhenEngine,
    Noul,
    Choice,
    Score,
    MultiChoice,
    Range,
    Extract,
    Cascade,
)

engine = RhenEngine()
state = "Database cluster db-east-02 CPU 97.8%, disk I/O saturated, lag 1420ms, alerts: HighLag."
```

### 1. Noul (Binary Semantic Truth)
Evaluates whether a proposition is semantically true or false and returns a probability.

```python
res = engine.noul(state, "Is database replication severely degraded?")
print(f"Decision: {res.decision}, P(True): {res.p_true:.4f}, Confidence: {res.confidence:.4f}")
```

### 2. Choice (Categorical 1-of-K Selection)
Selects exactly one option from $K$ candidate actions with type-safe probability distribution.

```python
options = ["Throttle Read Queries", "Restart Replica Pod", "Failover to DR", "Ignore"]
res = engine.choice(state, "Recommended mitigation action", options)
print(f"Selected: {res.choice_label} (Index: {res.choice_index})")
print(f"Probabilities: {res.probabilities}")
```

### 3. Score (Ordered Continuous Spectrum)
Predicts an ordered rating along an ordinal scale (e.g., severity 1-10 or priority levels).

```python
res = engine.score(state, "Incident severity score", min_score=1.0, max_score=10.0)
print(f"Severity Score: {res.score:.2f}, Level Distribution: {res.level_probabilities}")
```

### 4. MultiChoice (Independent Subset Selection)
Selects zero, one, or multiple applicable items from an option pool whose probability passes a threshold.

```python
policies = ["PageOnCall", "QuarantineHost", "RateLimitIngress", "ArchiveTelemetry"]
res = engine.multichoice(state, "Enforce policies", policies, threshold=0.5)
print(f"Selected Policies: {res.selected_options}")
```

### 5. Range (Bounded Continuous Interval Regression)
Predicts continuous numeric values and uncertainty intervals using an analytically fitted Beta distribution parameterized by $(\alpha, \beta)$.

```python
res = engine.range(state, "Estimated time to recovery (minutes)", min_val=0.0, max_val=180.0)
print(f"Expected: {res.expected_value:.1f} min, 95% Interval: [{res.interval_low:.1f}, {res.interval_high:.1f}]")
```

### 6. Extract (Non-Autoregressive Span Pointer Extraction)
Locates exact verbatim substring spans from the environment state via bilinear start/end boundary pointers.

```python
state_with_contact = "Primary on-call responder: alex.dev@internal.infra. System load 99%."
res = engine.extract(state_with_contact, slot_name="contact_email", query="Incident responder email")
print(f"Extracted Value: '{res.extracted_value}' at span ({res.start_idx}, {res.end_idx})")
```

### 7. Cascade (Multi-Stage Workflows)
Evaluates a sequence of stages against the supplied state and returns their decisions and aggregate verdict. A list of primitives (or a `Cascade`) runs as one batched forward; a list of callables runs one forward per stage so each can read the earlier answers.

```python
workflow = [
    Noul("Is critical cluster intervention required?"),
    Choice("Action plan", ["Automated Recovery", "Manual Escalation"]),
]
res = engine.cascade(state, stages=workflow)
print(f"Workflow Decisions: {res.decisions}, Confidence: {res.confidence:.4f}")
```

---

## Architecture Overview

The [runtime architecture guide](docs/architecture.md) traces the SDK, native backbone, external encoder adapter, and policy boundary. The [training and evaluation guide](docs/training-and-evaluation.md) follows the corresponding JSONL records, losses, checkpoint, and calibration report.

For an opt-in decision path with stricter evidence and uncertainty handling, use [`JointChoice`](docs/architecture.md#joint-choice-with-source-checks). It scores the same options in two orderings, can check caller-supplied sources, and returns the proposed choice alongside the reasons to answer, ask for clarification, or abstain.

### 2D Block-Causal Sequence Packing

`RhenPacker` lays out the state once followed by one token block per question. A native flat pack lets each state token see all state tokens and each branch token see the state plus its own causal prefix. The state cannot attend to the branches, and sibling branches have no direct attention links, so a branch's probabilities do not depend on which other questions share its pack. The optional `isolate_branch_options` setting also masks attention between distinct option spans and resets rotary positions at each span. The decision token can still attend to the entire current branch. The dense mask grows with the square of the total sequence length.

### Multi-Head Factorized Bilinear Pointer Head

For a categorical decision, the native head reads the query at `<|decide|>` and builds candidate representations from option spans. Each projection compares the normalized low-rank query and candidate representations, and learned head weights combine the scores. The other primitives have their own readouts, such as independent option probabilities for `MultiChoice` and start/end token scores for `Extract`.

### Question-Adaptive Temperature Calibration

The head can scale scores using a question-dependent temperature before producing probabilities. The research evaluator also supports post-hoc temperature scaling and conformal prediction thresholds fitted on validation data. The [evaluation guide](docs/training-and-evaluation.md#evaluation-path) describes the assumptions behind the metrics.

---

## Two Modes of Operation

### Mode 1: Standalone with Native Looped Latent Backbone
RHEN includes a native, recurrent latent transformer core featuring YaRN rotary embeddings, continuous latent adapters, Modern Hopfield associative trajectory memory, and state-space memory highways.

```python
from rhen import RhenConfig, RhenEngine

config = RhenConfig(
    hidden_size=256,
    intermediate_size=512,
    num_recurrent_layers=2,
    max_recurrent_loops=3,
)
engine = RhenEngine(config=config)
result = engine.choice("CPU at 98%", "Remediation", ["Scale", "Reboot", "Wait"])
```

### Mode 2: Attached to a HuggingFace / PyTorch Encoder
`HuggingFaceEncoderAdapter` connects a compatible encoder to RHEN's pointer head. The encoder must expose hidden states at the expected width. Verify its mask support and use a head trained for the task when measuring decision quality. The first run of this snippet downloads `bert-base-uncased` from Hugging Face (network required). `examples/04_huggingface_adapter.py` runs offline with a locally configured BERT. With a `BertTokenizer`, one warning that latent slot indices are unavailable is logged; this snippet does not use latent slots.

```python
from transformers import AutoModel, AutoTokenizer
from rhen import HuggingFaceEncoderAdapter

# Load any HuggingFace encoder
hf_encoder = AutoModel.from_pretrained("bert-base-uncased")
hf_tok = AutoTokenizer.from_pretrained("bert-base-uncased")

# Attach RHEN pointer head
adapter = HuggingFaceEncoderAdapter(
    encoder=hf_encoder,
    tokenizer=hf_tok,
    hidden_size=768,
    num_heads=4,
    rank=128,
)

# Single forward-pass decision evaluation
decisions = [
    ("Target service", ["auth-api", "billing-worker", "gateway"]),
    ("Action severity", ["P1-Critical", "P2-Major", "P3-Minor"]),
]
results = adapter.evaluate_rhen("Cluster memory pressure detected", decisions)
print(results[0]["chosen_option"])
```

---

## Statistical Guarantees & Selective Abstention

Autonomous agents operating critical infrastructure cannot afford to guess when uncertain. RHEN provides four layers of statistical and geometric protection.

### Split-Conformal Prediction Coverage ($1 - \alpha$)
RHEN implements finite-sample distribution-free split-conformal prediction, targeting coverage $1 - \alpha$ (e.g., 95%). Split-conformal and adaptive conformal machinery is implemented and unit-tested on synthetic data; empirical coverage on labelled data is not yet measured in this repo:

$$C(S) = \left\{ o_k \in \mathcal{O} : P(o_k \mid S) \ge 1.0 - \hat{q} \right\}$$

Where $\hat{q}$ is calibrated on held-out non-conformity scores ($1 - p(\text{true option})$). The finite-sample quantile is the $\lceil (n+1)(1-\alpha) \rceil$-th smallest score and is 1.0 (every option in the set) when that rank exceeds $n$, so at $\alpha = 0.05$ you need at least 19 scores for a non-trivial set:

```python
from rhen import ConformalPredictionEngine

engine = ConformalPredictionEngine(alpha=0.05)  # 95% target coverage
q_hat = engine.calibrate(non_conformity_scores=[0.01 * i for i in range(1, 31)])  # 30 held-out scores
res = engine.predict_set({"ActionA": 0.94, "ActionB": 0.05, "ActionC": 0.01})
print(f"Prediction Set: {res['prediction_set']}, Singleton: {res['is_singleton']}, Calibrated: {res['calibrated']}")
```

A set from an engine that was never calibrated reports `calibrated: False`. For a trained checkpoint, `rhen-eval` fits the threshold and `rhen-decide` applies it (see [Calibration loading](#calibration-loading)).

### Online Adaptive Conformal Risk Control
When data distributions shift over time (non-stationary environments), the `AdaptiveConformalEngine` applies a Robbins-Monro martingale update step:

$$q_{t+1} = \text{clamp}\left(q_t + \eta \cdot (\text{error}_t - \alpha), 0.0, 1.0\right)$$

`drift_detected` becomes True after three consecutive coverage misses, or when at least 10 updates are recorded and the rolling error over the previous (up to 20) updates exceeds $2.5\alpha$. It is a flag only; it does not stop anything by itself.

### Helmholtz Free Energy OOD Detection
Confidence metrics derived purely from softmax outputs are notorious for assigning high confidence to corrupted out-of-distribution inputs. RHEN computes the **Helmholtz Free Energy** over decision logits:

$$E(x; T) = -T \cdot \log \sum_{i=1}^K \exp\left(\frac{s_i}{T}\right)$$

The detector flags a branch when $E(x) > \tau_{\text{OOD}}$ (default 4.5), and the engine then abstains. Free energy also depends on the number of options $K$, and no experiment in this repository shows what energies trained models produce in or out of distribution, so treat the threshold as a heuristic to tune on your own data.

### Geometric Convex-Hull Selective Gate
Confidence thresholding alone fails when an anomalous query vector points in an arbitrary direction in representation space (arXiv:2609.29327). `GeometricAbstentionGate` projects candidate option representations into latent space and measures the **signed Euclidean distance to their convex hull**:

$$\mathcal{H} = \text{Conv}(\{h_{o_1}, h_{o_2}, \dots, h_{o_K}\})$$

```python
from rhen import GeometricAbstentionGate, ANSWER, ABSTAIN, NEED_CLARIFICATION

candidate_vectors = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]  # option latents, [K, D]
query_vector = [0.25, 0.25]                               # query latent, [D]

gate = GeometricAbstentionGate()
verdict = gate.evaluate(
    probabilities=[0.92, 0.05, 0.03],
    free_energy=1.2,
    conformal_set={"prediction_set": ["Restart"]},
    option_latents=candidate_vectors,
    query_latent=query_vector,
)

if verdict.decision == ANSWER:
    print("answer")
elif verdict.decision == ABSTAIN:
    print("reject:", verdict.reasons)
elif verdict.decision == NEED_CLARIFICATION:
    print("ask a human:", verdict.reasons)
```

---

## Cryptographic Safety Fabric

RHEN signs, gates and records proposed agent actions.

### Action Cards & Risk Tiers
Every proposed action is staged as a signed `ActionCard` with one of four risk tiers. Preflight verification (`preflight_verification`, re-run by every `execute_action`) applies these confidence floors (`ActionStagingEngine.RISK_CONFIDENCE_THRESHOLDS`):

| Tier | Typical use | Minimum confidence | Extra requirements |
| :--- | :--- | :--- | :--- |
| **low** | Read-only diagnostics, metric queries | 0.40 | none |
| **medium** | Cache invalidation, pod scaling | 0.65 | none |
| **high** | Service restarts, firewall modifications | 0.85 | none |
| **critical** | Database migrations, traffic drainage, credential rotation | 0.95 | dual custody, BFT quorum, signed singleton conformal set |

The singleton conformal set is required for the critical tier only. All tiers also need the tier's permissions, a valid signature, a fresh and never-executed card, and a decision that did not abstain. No tier is auto-approved.

Each card carries a canonical **HMAC-SHA256 signature** over its signed fields. Changing one of them (the payload included) invalidates the signature. `metadata` is not signed. There is no built-in signing key: pass `secret_key=`, pass `ephemeral_key=True`, or set `RHEN_ACTION_SIGNING_KEY` (at least 16 bytes).

### Dual-Custody Co-Signing & BFT Quorum Consensus
A `critical` card needs a second party. Co-signers and BFT voters are registered out of band; nothing is provisioned on first use.

1. The initiating agent stages and signs the card.
2. A separate registered co-signer (not the card's persona) co-signs that revision.
3. A **Byzantine Fault Tolerant (BFT) quorum** (by default more than two thirds of the registered voters: 3 of 3, 5 of 6, 7 of 9) submits signed affirmative ballots.

```python
from rhen import ActionStagingEngine

voters = {"Validator-Beta": b"bft-beta-secret-key-0001", "Validator-Gamma": b"bft-gamma-secret-key-0002"}
staging = ActionStagingEngine(ephemeral_key=True, registered_bft_agents=voters)
auditor_secret_key = b"security-auditor-cosigner-key"
staging.register_cosigner_agent("SecurityOfficer", auditor_secret_key)

card = staging.stage_action(
    decision_result={"confidence": 0.99},  # normally the engine's result object
    payload={"action": "drain_traffic", "datacenter": "eu-central-1"},
    risk_tier="critical",
    # A calibrated engine result carries its own conformal set; this hand-built one does not.
    metadata={"conformal_set": {"is_singleton": True, "set_size": 1}},
)
staging.request_dual_custody_cosign(card.id, "SecurityOfficer", auditor_secret_key)
for voter, key in voters.items():
    staging.collect_bft_ballot(card.id, voter, vote=True, secret_key=key)

print(staging.preflight_verification(card.id)["allowed"])  # True
done = staging.execute_action(card.id, lambda payload: {"status": "drained"})
print(done.status)  # executed
```

The certificate records what the staging process supplies, so it protects the card after staging. It does not prove that the conformal set came from a calibrated model.

### Card Expiry, Decision Certificate & Abstention Gate
- **Signed decision certificate.** New cards use the `eos-action-v3` digest, which signs the decision's abstention verdict, conformal set and free energy. It is derived from the decision result (and `metadata["conformal_set"]`, read only at staging), or passed as `decision_certificate=`. Older `eos-action-v2` cards without a certificate still verify for low, medium and high tiers, never for critical. The critical tier needs a singleton set that is not marked `calibrated: False`. A cascade's set is marked calibrated only when every stage has a calibrated set, so one uncalibrated stage keeps a cascade out of the critical tier.
- **Abstention gate.** An abstained decision is still staged, but fails the "Decision Abstention Gate" preflight check and cannot execute, whatever its action type. Route an abstained decision to a human through something other than card execution. A card with `action_type="escalate"` whose tier RHEN inferred is exempt from the confidence floor only, not from this gate.
- **Expiry and replay.** A card older than `max_card_age_s` (default 86400 s; `None` disables the age check) or stamped more than 300 s in the future fails preflight. An executed card id is recorded in `executed_id_store` (default: in memory, lost on restart). Pass a shared or persistent store with `seen(card_id)` / `add(card_id)` (and ideally an atomic `claim`) to refuse replays across engines and restarts. An executor that raises still consumes the id.

```python
from rhen import ActionStagingEngine

staging = ActionStagingEngine(ephemeral_key=True, max_card_age_s=600)
card = staging.stage_action(
    decision_result={"confidence": 0.99, "should_abstain": True},
    payload={"action": "restart"},
    risk_tier="medium",
)
result = staging.preflight_verification(card.id)
print(result["allowed"])  # False
print([c["name"] for c in result["checks"] if not c["passed"]])  # ['Decision Abstention Gate']
```

### Merkle Action Ledger
All staged and executed actions are appended into a domain-separated cryptographic Merkle tree:
- Leaf hash: `SHA256(0x00 || data)`, where `data` is the compact JSON array `[event, card.id, card.risk_tier, status, card.signature, repr(float(card.timestamp))]` and `event` is `stage`, `approve`, `execute` or `reject`. Interior nodes are `SHA256(0x01 || left || right)` and the root is `SHA256(0x02 || leaf_count || top)`.
- Design target: inclusion proofs verify in **under 0.1 milliseconds** ($\approx 10\ \mu\text{s}$). This has not been benchmarked in this repository, and no benchmark script for it is included yet.

### Out-of-Band Audit Trail
Recent research (arXiv:2609.30266) demonstrated that LLM agents rewarded for task success easily delete or rewrite their own execution logs. In RHEN, the `OutOfBandAuditLedger` can stream cryptographically sealed audit records over a dedicated UNIX socket or TCP port (`SocketAuditSink`). The agent holds no sealing key, and the receiver seals each record with its own key. Each entry hash is chained to its predecessor, so a record that has already been emitted to the receiver cannot be altered or removed from the middle of the chain without detection. Sequence gaps against a sequence number the auditor already expects are reported as omissions.

**Limitations.** The receiver authenticates what it received, not whether it is true. A compromised agent can still emit new records with false content, and those records will verify. It can also stop emitting, and a silent stop at the end of the stream is not detectable from the stored records alone. Records that were never emitted, or were rewritten before emission, are outside the guarantee. Local sealing modes (`InProcessAuditSink`, `FileAuditSink`) keep the key in the agent's own process and only detect casual edits and corruption. See [Known limitations](#known-limitations).

---

## Cognitive Extensions

| Component | Purpose | Key Metric / Guarantee |
| :--- | :--- | :--- |
| **RLCDOptimizer** | Reinforcement Learning for Calibrated Decisions | Confident-wrong decisions receive severe quadratic penalties; encourages well-calibrated confidence |
| **DurationThresholdingHead (TDT)** | Decision Duration Thresholding | Standalone head that plans a recurrent loop budget per branch. The native forward pass does not exit loops on its own, and no savings figure is measured in this repo |
| **HierarchicalChoiceRouter** | Coarse-to-fine candidate routing | The hierarchical router narrows the candidate set before scoring. Its accuracy against a flat scorer is not measured in this repo; see `benchmarks/banking77/README.md` for the measured baselines. |
| **OODRegressionGuard** | Held-out distribution regression monitor | Rejects updates that degrade held-out OOD accuracy beyond configured tolerance |
| **EvidenceVerificationLattice** | Verification protocol | Seeded observer, permutation-invariance critic, and controlled baseline verifier |
| **MultilingualDecisionRouter** | Cross-lingual decision transfer | Heuristic router that routes by stopword and script rules across about 13 language tags (de, fr, pt, es, it, nl, en, hi, ja, ko, ru, ar, zh); no accuracy evaluation in the repo |

---

## Predictive layer and forecast-aware decisions

RHEN can condition a decision on a forecast of the future. The pipeline is:

```
historical series ──► Forecaster (naive baseline or TimesFM 3.0) ──► Forecast (median path + quantiles)
                                                                        │
state text + forecast summary ──► RhenEngine.choice ──► probabilities ◄─┘
                                                                        │
                    DecisionPolicy: constraints · utility · confidence · forecast uncertainty · risk tier
                                                                        │
          EXECUTE ─────────────────────────► executor(option, decision)
          NEEDS_APPROVAL ──► approve(id, approver) ──► executor(option, decision)
          ABSTAIN / BLOCKED ──► not executed
                                                                        │
                       FeedbackLedger ◄── realized series: pinball loss, coverage, Brier
```

```python
from rhen import (
    RhenEngine, ForecastAwareDecider, DecisionPolicy, FeedbackLedger,
    NaiveQuantileForecaster,
)

weekly_demand = [120.0, 131.0, 118.0, 125.0, 140.0, 137.0, 150.0, 144.0, 139.0, 152.0, 148.0, 160.0]
realized_demand = [158.0, 171.0, 166.0, 169.0, 175.0, 162.0]

def place_order(option):
    print("ordering:", option)

policy = DecisionPolicy(
    utility=lambda option, features: {"restock_now": 1.0, "hold": 0.8}[option],
    constraints=[("within_budget", lambda option, features: features["series"]["demand"]["median_end"] <= 200)],
    min_confidence=0.6,
    max_forecast_uncertainty=0.5,
    approval_required_tiers=("high", "critical"),
)
ledger = FeedbackLedger()
decider = ForecastAwareDecider(RhenEngine(), NaiveQuantileForecaster(), policy=policy, ledger=ledger)

decision = decider.decide(
    state="Warehouse: 40 units on hand, lead time 5 days.",
    question="Should we restock now?",
    options=["restock_now", "hold"],
    series={"demand": weekly_demand},          # list of floats
    horizon=6,
    thresholds={"demand": 165.0},              # the risk tier is gated on the upper bound on P(demand > 165 at some step)
)

status = decision.outcome.status.value
if status == "NEEDS_APPROVAL":
    decider.approve(decision.decision_id, approver="ops-lead")
if status in ("EXECUTE", "NEEDS_APPROVAL"):
    decider.execute(decision, lambda option, d: place_order(option))
else:
    print("not executed:", status, decision.outcome.reasons)

ledger.record_outcome(decision.decision_id, {"demand": realized_demand})   # later, when outcomes are known
print(ledger.calibration_report())
```

`execute` raises `DecisionGateError` for anything that is not EXECUTE or approved. The untrained default engine abstains, so this snippet takes the `else` branch; reaching EXECUTE needs a trained engine.

**Components** (module `rhen/forecasting.py` and `rhen/decision_pipeline.py`):

| Component | Purpose |
| :--- | :--- |
| **`Forecast`** | Median path plus nine quantiles (levels 0.1 to 0.9) per step. `interval(level)` supports `0 < level <= 0.8`. `prob_exceeds(threshold, step)`, `step_exceedance_probs(threshold)` and `uncertainty()` are computed from the quantile function by linear interpolation. Ties resolve to the highest tied level, so for quantiles `[5, 5, 5, 6, ..., 11]` the exceedance at 5 is 0.70. |
| **`NaiveQuantileForecaster`** | Dependency-free random-walk baseline and the default forecaster. Its median is the last value and its bands come from the empirical quantiles of one-step differences, scaled by the square root of the horizon. |
| **`TimesFMForecaster`** | Adapter for Google TimesFM 3.0 through the `timesfm3` package. Requires `pip install "rhen[forecast]"`. See the licence note below. |
| **`ForecastAwareDecider`** | Runs forecast, state augmentation, `RhenEngine.choice`, policy and ledger. `execute` is the only method in this module that calls the executor. It runs an EXECUTE decision, or a NEEDS_APPROVAL decision that has an entry in the decider's private approval registry, which only `approve` writes. This is an in-process guard, not a security boundary against code that can modify the process. |
| **`DecisionPolicy`** | Deterministic gate. Returns `EXECUTE`, `NEEDS_APPROVAL`, `ABSTAIN` or `BLOCKED`, with reasons for each. It never executes anything. |
| **`FeedbackLedger`** | Records decisions and outcomes. Reports pinball loss, interval coverage and Brier score against realized values. Round-trips through JSONL. |
| **Error metrics** | `pinball_loss`, `interval_coverage`, `mase` and `brier_score`. |

**Policy rules**, applied in order: no admissible option gives `BLOCKED`. Constraint predicates block options. Options are then ranked by `P(option) × utility(option, features)`. Utilities must be non-negative gains; a negative utility raises `ValueError`. This is a heuristic over the engine's option probabilities, not a full cost model. The engine confidence and the selected option probability must both meet `min_confidence`. Forecast uncertainty above `max_forecast_uncertainty` or the engine's own abstention also gives `ABSTAIN`. A risk tier in `approval_required_tiers` gives `NEEDS_APPROVAL`. Otherwise the result is `EXECUTE`. The risk tier comes from `tier_fn` if you supply one. Otherwise it is gated on the breach upper bound, the union bound `min(1, Σ_t P(demand_t > threshold))`, against `tier_cutoffs` (0.2, 0.5, 0.8 by default). Gating on the upper bound means the tier is never understated.

**TimesFM 3.0 licence.** The TimesFM 3.0 source code is Apache-2.0, but the 3.0 pretrained weights (`google/timesfm-3.0-pytorch`) are released under `timesfm-non-commercial-license-v1.0`. They are restricted to non-commercial, non-production use. RHEN is MIT-licensed. `TimesFMForecaster` therefore raises `ValueError` unless you pass `license_acknowledged=True`, and you should pass it only if your use is non-commercial and non-production. The example needs both `--timesfm` and `--accept-noncommercial-license`. Nothing in RHEN is licensed to override the weights' terms.

**Limits.**
- RHEN's decision scorer has no trained weights in this repository. The pipeline conditions the decision on the forecast and gates actions on forecast risk. It does not show that the forecast improves decision accuracy, and no benchmark is claimed.
- The policy's rules are deterministic and tested. The utility function, constraints and thresholds are yours to set. The default utility is a constant 1.0, which ranks options by engine probability alone.
- Breach risk is reported as two bounds on P(the series exceeds its threshold at some step within the horizon). The lower bound, `breach_prob_step_max_lower`, is the largest single-step probability. The upper bound, `breach_prob_any_step_upper`, is the union bound, the sum of single-step probabilities capped at 1. The risk tier uses the upper bound. When available, `breach_prob_copula` estimates joint risk from dependence inferred from the supplied history.
- The ledger's breach Brier scores are computed once under each bound, because neither bound is a calibrated probability on its own.
- Quantile tails beyond the 0.1 and 0.9 levels are extrapolated, so exceedance probabilities far outside the band are approximate.
- The ledger measures forecast calibration against realized values. It does not measure whether decisions were good.

---

## Installation & Quickstart

### Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13
- PyTorch 2.0+

### Install via pip

```bash
# Clone the standalone RHEN repository
git clone https://github.com/Kivitas/RHEN.git
cd RHEN

# Install in editable mode
pip install -e .

# Or install with developer test dependencies
pip install -e ".[dev]"
```

### Try the Examples

RHEN includes eight standalone examples in `examples/`. They run from a source checkout without network access. All use randomly initialised models, so their decisions are not meaningful.

```bash
# 1. The typed primitives, one call each
python examples/01_quickstart_primitives.py

# 2. Cryptographic action cards, dual-custody, and Merkle inclusion proofs
python examples/02_action_cards_and_merkle_audit.py

# 3. Conformal prediction sets, free-energy OOD, and geometric abstention
python examples/03_conformal_and_abstention.py

# 4. Mount RHEN decision heads onto a HuggingFace transformer (built locally)
python examples/04_huggingface_adapter.py

# 5. Hierarchical routing, RLCD calibration RL, and TDT loop planning
python examples/05_hierarchical_and_rlcd.py

# 6. Measured RHEN latency next to a SIMULATED autoregressive estimate
python examples/06_latency_and_jev_comparison.py

# 7. Agent framework patterns (router node, action guard, FastAPI); needs extra packages
pip install fastapi pydantic httpx
python examples/07_agent_framework_integrations.py

# 8. Forecast-aware decisions. The optional --timesfm path downloads non-commercial weights
python examples/08_forecast_aware_decisions.py
```

---

## Agent Framework Integrations

RHEN is designed as a drop-in deterministic decision engine for popular agentic frameworks, replacing brittle prompt-based JSON tool callers with typed, calibrated, non-autoregressive decision layers. Complete executable implementations are provided in [`examples/07_agent_framework_integrations.py`](examples/07_agent_framework_integrations.py).

### 1. LangChain / LangGraph Semantic Router
Use RHEN as a fast conditional edge or router node in LangGraph state graphs. Rather than prompting an LLM to generate JSON specifying the next node, RHEN evaluates candidate routes in a single forward pass (the snippet shows the node; it does not import LangGraph):

```python
from rhen import RhenEngine, Choice

engine = RhenEngine()

def rhen_router_node(state: dict) -> dict:
    context = f"Query: {state['query']}\nIntent: {state.get('intent', '')}"
    routes = ["sql_agent", "vector_search", "direct_reply", "human_triage"]
    
    res = engine.choice(context, "Select workflow destination node", routes)
    
    # Conformal abstention fallback: if uncertain, safely route to human triage
    if res.should_abstain or res.confidence < 0.65:
        state["next"] = "human_triage"
    else:
        state["next"] = res.choice_label
    return state
```

### 2. CrewAI / AutoGen Action Guard
In multi-agent systems, agents frequently attempt destructive tool calls without calibrated safety checks. RHEN can act as an in-line **Action Guard**. An untrained model abstains, so here every call is blocked:

```python
from rhen import RhenEngine, ActionStagingEngine

engine = RhenEngine()
staging = ActionStagingEngine(secret_key=b"corp-agent-signing-key")

def gate_agent_tool_call(agent_name: str, tool_name: str, args: dict, risk_tier: str = "medium"):
    state = f"Agent: {agent_name}\nTool: {tool_name}\nArgs: {args}\nTier: {risk_tier}"

    # Single pass policy check
    is_safe = engine.noul(state, "Is this tool invocation safe and compliant?")
    if not is_safe.decision:
        raise PermissionError(f"Action {tool_name} blocked: judged unsafe")

    # Stage a signed ActionCard. Passing the result keeps its confidence and abstention verdict.
    card = staging.stage_action(
        decision_result=is_safe,
        action_type="execute",
        payload={"tool": tool_name, "args": args},
        risk_tier=risk_tier,
        title=f"Tool Gate: {tool_name}",
    )

    preflight = staging.preflight_verification(card.id)
    if not preflight["allowed"]:
        failed = "; ".join(c["message"] for c in preflight["checks"] if not c["passed"])
        raise PermissionError(f"Action {tool_name} blocked by RHEN Action Guard: {failed}")
    return card

try:
    gate_agent_tool_call("OpsAgent", "restart_service", {"name": "api"})
except PermissionError as exc:
    print(exc)
```

### 3. FastAPI Low-Latency Decision Microservice
Serve RHEN as an internal microservice (needs `pip install fastapi pydantic`; latency depends on your model and hardware):

```python
from fastapi import FastAPI
from pydantic import BaseModel
from rhen import RhenEngine

app = FastAPI(title="RHEN Decision Service")
engine = RhenEngine()

class DecisionRequest(BaseModel):
    state: str
    question: str
    options: list[str]

@app.post("/decide")
def decide(req: DecisionRequest):
    res = engine.choice(state=req.state, question=req.question, options=req.options)
    return {
        "choice": res.choice_label,
        "confidence": res.confidence,
        "probabilities": res.probabilities,
        "abstained": res.should_abstain,
    }
```

---

## Serialization & Storage Guide

Result objects and action cards support JSON serialization and deserialization. Non-finite floats are written as the strings `"Infinity"`, `"-Infinity"` and `"NaN"` and restored in numeric fields.

### 1. Decision Results Serialization
Every result object (`NoulResult`, `ChoiceResult`, `ScoreResult`, `MultiChoiceResult`, `RangeResult`, `ExtractResult`, `CascadeResult`) implements `.to_dict()` and `.to_json()` methods, as well as classmethod constructors `.from_dict()` and `.from_json()`:

```python
from rhen import RhenEngine

result = RhenEngine().choice("CPU at 98%", "Remediation", ["Scale", "Reboot", "Wait"])

# Serialize to Python dict or JSON string
data = result.to_dict()
json_str = result.to_json()

# Restore typed result object
from rhen import ChoiceResult
restored = ChoiceResult.from_dict(data)
assert restored.choice_label == result.choice_label
assert restored.confidence == result.confidence
```

### 2. ActionCard & Merkle Inclusion Proofs
Action cards carry cryptographic signatures, canonical payload digests, and risk-tier metadata:

```python
from rhen import ActionCard, ActionStagingEngine

staging = ActionStagingEngine(ephemeral_key=True)
card = staging.stage_action(decision_result={"confidence": 0.9}, payload={"action": "noop"})

# Export signed card for transmission / storage
card_dict = card.to_dict()
card_json = card.to_json()

# Reconstruct and verify
restored_card = ActionCard.from_dict(card_dict)
assert restored_card.signature == card.signature
assert staging.verify_action_digest(restored_card)
```

### 3. Canonical JSON Hashing
So that whitespace and key order do not change the signature, RHEN signs a deterministic JSON form of the payload (`canonical_payload_json`: sorted keys, no whitespace, non-JSON values refused). It is not a full RFC 8785 implementation.

```python
from rhen import canonical_payload_json

# Canonical representation guarantees byte-for-byte identical HMAC digest
clean_json = canonical_payload_json({"b": 2, "a": [1, 2, 3]})
# Output: '{"a":[1,2,3],"b":2}'
```

---

## Experimental configuration flags

These `RhenConfig` flags are not validated for decision quality. All are off by default except `enable_grouped_gemm`, which defaults to True but only matters with `use_moe=True` and `use_shared_expert_moe=False`. Each has been made to construct and run on CPU, or is rejected with an error:

| Flag | Status |
| :--- | :--- |
| `quantized_kv_cache` (with `kv_quant_dtype` `"fp8"` or `"int8"`) | Stores the decoding cache quantized; uncached outputs match the standard attention. |
| `enable_cross_loop_attention` | Attention over earlier loop states; causal, reset on every forward. |
| `enable_loop_bypass` | Learned gate that can skip loop steps (straight-through in training). |
| `enable_speculative_decoding` (`draft_loops`, `max_draft_tokens`) | Draft and verify generation; `use_kv_cache=True` is refused with it. It falls back to plain decoding (logged once at INFO) in three cases: `num_loops=None` while the thinking budget is on (`enable_thinking_budget=True`, the default), so the default config never speculates unless you pass `num_loops`; ACT early stop is on (`enable_act` with `act_early_stop`); or the prefix plus draft would exceed `max_position_embeddings`. |
| `enable_grouped_gemm` | Grouped-GEMM mixture-of-experts path. |
| `fuse_multiloop_attn` | **Rejected** with `ValueError`; the multi-GPU Ring-MLA path needs `torch.distributed`. |

`num_key_value_heads`, `router_type` and `rhen_halt_confidence_threshold` had no effect and are now legacy keys: accepted, dropped with a `FutureWarning`, and readable for one more release with a `FutureWarning`, returning the 1.0.0 default (2, `"sigmoid"` and 0.85).

---

## CLI Reference

Run these from the repository root after `pip install -e .`. Without `--checkpoint`, `rhen-decide` and `rhen-eval` use a randomly initialised preset (`--preset tiny`), so the numbers show the plumbing only. `-d/--device` accepts `auto`, `cpu`, `cuda` or `cuda:0`.

### `rhen-decide`
Evaluates typed questions over a state string or file. `--choice` takes the question followed by each option as a separate argument. `--multichoice` has the same shape. `--noul` takes one proposition. `--score` takes the question and optional level names (five levels by default). `--range` takes the question and optional `min` and `max` (0 and 100 by default). `--extract` takes a slot name and an optional query. Each flag can be repeated.

```bash
rhen-decide --state "Node srv-04 CPU 99%, Disk saturated" \
  --choice "Recommended mitigation" Throttle Restart Failover Ignore \
  --format pretty
```

A state file is passed as `--state @file`, and questions as a JSON array (`-q/--questions-file`, or inline `--questions-json`):

```bash
echo '{"node": "srv-04", "cpu": 0.99}' > telemetry.json
echo '[{"type": "choice", "question": "Recommended mitigation", "options": ["Throttle", "Restart", "Ignore"]}]' > decisions.json

rhen-decide --state @telemetry.json --questions-file decisions.json \
  --alpha 0.05 --ood-threshold 4.5 --format json --out results.json
```

### `rhen-tasks`, `rhen-train` and `rhen-eval`
`rhen-tasks` generates synthetic decision data, `rhen-train` trains (in optimizer steps, not epochs) and `rhen-eval` reports accuracy, calibration error (ECE), conformal coverage and OOD AUROC.

```bash
rhen-tasks data/tasks --train 64 --val 32 --test 32 --ood 32

rhen-train --config configs/decisions_tiny_cpu.json \
  --train-data data/tasks/train.jsonl --val-data data/tasks/val.jsonl \
  --run-dir runs/t1 --lr 3e-4 --max-steps 5 --eval-every 5 --save-every 5

rhen-eval --checkpoint runs/t1/checkpoints/step_00000005 \
  --decision-dir data/tasks --device cpu -o eval_report.json
```

### Calibration loading
When `rhen-eval` evaluates a checkpoint with a validation split, it writes `decision_calibration.json` into that checkpoint directory. `rhen-decide --checkpoint` then applies the fitted temperature and conformal threshold to Noul, Choice and Score answers (`conformal_set.calibrated: true`, and the output names the calibration). `--alpha` defaults to the fitted value, and a different value is refused. A malformed calibration file is an error. MultiChoice, Range and Extract stay uncalibrated. Both tools use the tokenizer recorded at training unless `--tokenizer` is given.

```bash
rhen-decide --checkpoint runs/t1/checkpoints/step_00000005 --device cpu \
  --state "Node srv-04 CPU 99%" --noul "Is the node overloaded?" --format pretty
```

`rhen-sweep` runs a parameter sweep; see `rhen-sweep --help`.

---

## Verification & Test Battery

RHEN is backed by a regression and mathematical verification test battery (51 test modules in `tests/`):

```bash
# Run the master verification battery
python tests/run_tests.py

# Or run with pytest
pytest tests/
```

Key verified properties:
- **Permutation Invariance**: With `isolate_branch_options=True` (off by default), tests check a maximum deviation $|P(\mathcal{O}) - \pi^{-1}(P(\pi(\mathcal{O})))| \le 10^{-5}$ on sample candidate reorderings. Without isolation, option order can change probabilities.
- **Proof-of-Staging**: Merkle inclusion proof generation and verification is checked for correctness by the test battery. The $< 0.1\ \text{ms}$ per-leaf figure is a design target and is not benchmarked in this repository.
- **Tamper Detection**: Changes to signed card fields and broken audit chains are detected.
- **Differentiable Backprop**: Gradients reach both the pointer head and the encoder backbone.

---

## Known limitations

- **Not validated for production or safety-critical use.** RHEN is alpha-quality research code. This repository documents no deployment record or safety evaluation.
- **Calibration is not measured.** Temperature scaling, a Brier term and ECE reporting are implemented. No calibration result on labelled data is committed, so the reliability of the output probabilities is unknown.
- **Conformal coverage is not measured.** Split-conformal and adaptive conformal code is unit-tested on synthetic data. Empirical coverage on labelled data, at any stated alpha, is not reported.
- **Router accuracy is not measured against a flat scorer.** The `HierarchicalChoiceRouter` has no committed accuracy comparison with a flat scorer. The measured Banking77 baselines are in `benchmarks/banking77/README.md`.
- **No trained RHEN decision head is committed.** The only RHEN accuracy figure in the Banking77 benchmark comes from an untrained model on 3 examples (0 of 3 correct). It is a pipeline check, not an accuracy estimate.
- **No comparison has been run** against JEV, Kev, Open-Jev, LAYA or Microsoft-Decision-1. Figures that those projects publish are their own and are not reproduced or ranked here.
- **Audit threat model.** The audit ledger does not prove that logged content is true. A compromised agent can emit new records with false content, and they will verify. A silent stop at the end of the stream is not detectable from the stored records alone. Local sealing modes hold the key inside the agent process. See [Out-of-Band Audit Trail](#out-of-band-audit-trail).
- **Latency targets are not met or measured.** The figures <15ms on GPU, <50ms on CPU and <0.1ms for Merkle proofs are design targets. On a 4-core CPU with `OMP_NUM_THREADS=1`, `examples/06_latency_and_jev_comparison.py` (5 questions, 359-character state, untrained 256-wide model) measured a mean of about 250 ms. GPU latency has not been measured, and no script times Merkle proofs.
- **Checkpoint trust.** `rhen/research/checkpointing.py` loads model, optimizer and RNG state files with `weights_only=True`. An RNG file in the old (NumPy-object) layout is refused unless `load_checkpoint(..., allow_unsafe_legacy_rng=True)` is passed, which loads it with `weights_only=False` and can execute code in the file. Load checkpoints only from a trusted source.
- **Large flat configuration.** `RhenConfig` (an alias of `EOSConfig` in `rhen/config.py`) takes 125 named keyword parameters, plus `**kwargs`. Check parameter names against the source before use.
- **`EOSModel.save_pretrained` fails.** It raises because `recurrent_core.rhen.d_slots` and `recurrent_core.rhen.d_slots_base` share storage and transformers refuses to save shared tensors that are not declared as tied. Save with the project's own checkpointing instead (`rhen-train` checkpoints, or `torch.save(model.state_dict(), ...)` plus `model_config.json`, which `load_model_from_checkpoint` reads).
- **2-D attention masks are not supported by `EOSModel.forward`.** A `[batch, seq]` `attention_mask` raises a size mismatch. Pass a 4-D mask (as the packers build) or no mask.

---

## Community & Governance

- [Contributing Guide](CONTRIBUTING.md) — instructions on setting up your local environment, running the test battery, and opening PRs.
- [Security Policy](SECURITY.md) — vulnerability reporting procedure for ActionCard signatures and audit ledgers.
- [Changelog](CHANGELOG.md) — version history and release notes.
- [Code of Conduct](CODE_OF_CONDUCT.md) — Contributor Covenant v2.1 standards.
- [Citation](CITATION.cff) — BibTeX and CFF citation details for papers and publications.

---

## License

RHEN is licensed under the [MIT License](LICENSE).

