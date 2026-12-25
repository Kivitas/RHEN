# RHEN architecture

RHEN evaluates a set of caller-supplied questions over shared state. Its native decision path returns typed results from a packed forward pass. The backbone can perform recurrent computation inside that pass. An application can use the resulting scores to route a support ticket, extract evidence, or feed a separate execution policy.

- [Training and evaluation](training-and-evaluation.md)
- [Banking77 corpus](../benchmarks/banking77/corpus.md)

## From an SDK call to a typed result

```mermaid
flowchart LR
    A["State and typed questions"] --> B["RhenPacker"]
    B --> C["PackedRhenSequence"]
    C --> D["EOSModel.forward_rhen"]
    D --> E["Primitive-specific outputs"]
    E --> F["RhenEngine.evaluate"]
    F --> G["Typed results and abstention verdicts"]
```

| Boundary | Implementation | Contract |
| --- | --- | --- |
| SDK | [`RhenEngine.evaluate`](../rhen/rhen.py) | Converts typed questions to packer items, dispatches to the selected model, and returns results in question order. |
| Tokenization/packing | [`RhenPacker`](../rhen/rhen_packer.py) and [tokenizer](../rhen/tokenizer.py) | Encodes state once per packed input, adds branch delimiters, and records explicit offsets for reading model outputs. |
| Visibility | [`Rhen2DBranchMask`](../rhen/optim/rhen_mask.py) | Supplies an additive attention mask. A zero permits attention and negative infinity blocks it. |
| Native model | [`EOSModel.forward_rhen`](../rhen/model.py) | Runs embeddings, the recurrent backbone, and the decision heads. Returns tensor outputs for research callers. |
| Inference | [`EOSModel.evaluate_rhen`](../rhen/model.py) and [`ResultBase`](../rhen/primitives.py) | Converts the native outputs for inference. The SDK attaches typed fields, serialization, and an abstention verdict. |
| External encoder | [`HuggingFaceEncoderAdapter`](../rhen/adapter.py) | Reads encoder hidden states and applies RHEN's pointer head for question/option scoring. |

For a support request such as “My payment to the landlord is still processing,” the state is the request text. One branch can pick an intent from `pending_transfer`, `failed_transfer`, and `transfer_timing`. A second branch can ask whether the transfer has settled. Both branches see the same request. With the standard packed mask, the settlement branch cannot use the hidden states of the intent branch. Pass a previous decision back as explicit state when the next question depends on it.

## Packed sequence and attention

A flat pack has the following layout. The abbreviated sequence omits tokenizer-specific spacing and branch tail tokens.

```text
<|state|> customer request
<|q|> intent? <|opt|> pending_transfer <|/opt|> ... <|decide|>
<|q|> settled? <|opt|> Yes <|/opt|> <|opt|> No <|/opt|> <|decide|>
```

`PackedRhenSequence` holds `input_ids` of shape `[1, L]`, an attention mask of shape `[1, 1, L, L]`, the state and branch lengths, and the branch metadata. `PackedBranchMeta` carries absolute offsets for the decision token and option boundaries. A head can use those offsets directly without re-parsing decoded text.

| Token doing the attending | State tokens | Earlier tokens in its branch | Other branches |
| --- | --- | --- | --- |
| State token | All state tokens | — | Blocked |
| Branch token | All state tokens | Visible, including itself | Blocked in a flat pack |

Causality applies inside each branch. State tokens can attend to one another bidirectionally. Branches are independent: non-isolated packs also restart positions at the state length, the learned Rhen slots read only the state prefix, and a branch's probabilities do not depend on which other questions share its pack or its position in it. Sliding-window layers add a distance limit to this mask and no causal term. The dense mask itself allocates `L²` elements, where `L` includes state, questions, options, and control tokens. Packing shares the state prefix across questions. Increasing the number or length of candidates still increases attention work and mask memory.

The native `isolate_branch_options` switch defaults to false. When enabled, tokens inside one option span cannot attend directly to other option spans, and rotary positions restart from the same base for each option. The decision token still sees all candidates. The switch addresses intra-branch ordering effects. The mask, position IDs, recurrent features, and output probabilities are separate pieces to check when measuring permutation consistency.

The packer neutralizes text that resembles control delimiters. Latent slot preservation requires supplying latent tensors or explicitly enabling slots. A structured delta pack includes a base state and a delta in the packed request. Conditional speculative tree packs use parent metadata and an ancestor-aware mask, which differs from the flat mask above.

## How the native heads read the pack

A `forward_rhen` batch of collated items with different lengths runs item by item. Items whose questions differ in primitive or option count raise `ValueError`.

The native model builds shallow, middle, and deep hidden representations. The pointer head fuses layers and uses a question representation from the decision-token offset. Where option boundaries are available, the model pools option spans. Older or manually constructed metadata can supply only end offsets for boundary-token pooling.

For a question vector $q$ and option vectors $o_i$, each head $h$ applies separate query and option projections of rank $r$. The normalized alignment contribution is

$$s_{hi} = \frac{\langle \operatorname{RMSNorm}(q W_{Q,h}), \operatorname{RMSNorm}(o_i W_{O,h}) \rangle}{\sqrt{r}}.$$

The head mixture uses learned weights $w_h = \operatorname{softmax}(\texttt{head_logits})_h$. A basic categorical readout uses the weighted alignment $s_i = \sum_h w_h s_{hi}$ followed by softmax over candidates with a question-dependent temperature. The implementation can include optional scoring features, so use its reported scores and configuration when reconstructing an experiment. Head numbers identify learned projections. Their semantics are hypotheses about what the projections may learn.

| Primitive | Readout | Interpretation |
| --- | --- | --- |
| `Choice` | Candidate score distribution | The index identifies a position in the supplied options. |
| `Noul` | Binary decision | `p_true` is the estimate for Yes. SDK confidence measures distance from the 0.5 boundary. |
| `Score` | Distribution over ordered levels | Level order affects the meaning of the output. |
| `MultiChoice` | Independent option probabilities | Each candidate can cross the selection threshold. Several or zero candidates may be selected. |
| `Range` | Beta parameters mapped to supplied bounds | The point and interval use the caller's units. This branch has no categorical free-energy score. |
| `Extract` | Start and end positions over packed state | These are token positions. The native decoder restricts the chosen end to positions at or after the chosen start. |
| `Cascade` | SDK stage results and aggregate verdict | A list of primitives runs as one batched forward, and no stage sees another's answer. A list of callables runs one forward per stage, so each can read earlier results. |

The adapter attempts a packed 4D mask first. An encoder that rejects it may receive a 2D padding mask or be called without the mask keyword if that keyword is unsupported. Check the encoder path before assuming branch visibility matches the native model. The adapter requires compatible tokenizer and embedding IDs, matching hidden width, and suitable pointer-head weights for semantic accuracy. An arbitrary pretrained encoder supplies embeddings and hidden states, while the RHEN head still needs task evidence.

## From a score to a disposition

- **Model output.** The head can apply a question-dependent temperature to its scores. This changes the distribution's sharpness. The evaluation pipeline can additionally fit a post-hoc scalar temperature to labeled validation data.
- **Selective decision.** `RhenEngine` can combine supplied conformal information, free energy, confidence, and latent geometry. A result may carry a candidate and still have a verdict of `Abstain` or `NeedClarification`. Use the verdict when deciding whether to route or ask a follow-up. The gate fails closed on non-finite values.
- **Policy and audit.** [Action cards](../rhen/agent_tools.py) provide a separate staging and verification path: each new card signs a decision certificate (abstention verdict, conformal set, free energy), an abstained decision cannot execute, and cards expire (see the [README](../README.md#card-expiry-decision-certificate--abstention-gate)). [Forecast-aware decisions](../rhen/decision_pipeline.py) add forecast features before scoring, apply constraints, rank admissible options, and gate approval based on risk. The default forecast policy uses the union bound for threshold risk across a horizon. A copula estimate is available when its inputs permit one. The in-process approval registry and the ledger embody application workflow and audit state.
- **Measurement.** The [research evaluator](../rhen/research/evaluate.py) collects native model outputs. It reports model metrics, while application policy behavior and SDK abstention require their respective evaluation paths.

## Joint choice with source checks

[`JointChoice`](../rhen/joint_choice.py) evaluates a categorical question across candidate orderings. The default uses the supplied order and its reverse. With `order_strategy="balanced"`, the engine sorts option labels and evaluates their cyclic rotations. Every candidate then appears once in every position, and permuting the input list leaves the set of panels identical. This can expose position bias that reversal misses, such as an option that stays in the middle of a three-option list.

The panels and any required source checks are packed into one model call over shared state. The engine aligns panels by option label and averages their distributions. It reports the proposed candidate, top-two margin, largest pairwise total variation across panels, lowest panel probability for the proposed candidate, weakest panel margin, and decision perplexity. Decision perplexity is `exp(entropy)` of the averaged distribution. It ranges from 1 for a concentrated distribution to K for a uniform distribution across K options.

A unique, consistent winner must clear the configured margin and order-variation thresholds. Set `min_panel_margin` or `min_panel_probability` when every panel must give the candidate a minimum level of support. A model abstention takes precedence. If you provide source requirements, the leading candidate must have its own requirements and each must clear the support threshold. A missing or inconclusive source requests clarification. A source that the model rates clearly unsupported makes the system abstain. The result always retains the proposed candidate and its diagnostics, so callers should use `should_answer` before acting on it.

```python
from rhen import JointChoice, RhenEngine

# Supply a model trained for the task when assessing decision quality.
engine = RhenEngine.from_effort("low")
state = {
    "request": "Send an available unit to the customer",
    "sources": {
        "inventory-count": "The morning inventory count shows three available units.",
        "dispatch-log": "The dispatch desk paused new shipments until tomorrow.",
    },
}
question = JointChoice(
    "What is the next step for the order?",
    ["Ship today", "Hold for dispatch", "Ask for an inventory recount"],
    order_strategy="balanced",
    min_panel_margin=0.10,
    requirements={
        "Ship today": {
            "inventory-count": "At least one unit is available.",
            "dispatch-log": "The desk is accepting new shipments today.",
        },
        "Hold for dispatch": {
            "dispatch-log": "New shipments are paused until tomorrow.",
        },
    },
)
result = engine.joint_choice(state, question)
if result.should_answer:
    print(result.choice_label)
else:
    print(result.abstention_verdict.decision, result.abstention_verdict.reasons)
```

With `rhen-decide`, supply the same structured state and use `"type": "joint_choice"` in the JSON question definition. The optional fields are `requirements`, `min_margin` (0.10), `max_order_tv` (0.20), `min_support` (0.65), `order_strategy` (reverse), `min_panel_margin` (0.0), and `min_panel_probability` (0.0). The CLI includes the candidate order, aligned probabilities, and per-source support checks in its JSON output. `decide` and `RhenEngine.evaluate` also accept `JointChoice` alongside ordinary questions over unpacked state.

The probabilities and source support estimates come from the same model. Source IDs refer to text provided in `state["sources"]`. The order, margin, and source thresholds are heuristics. Measure risk and coverage on labeled examples before relying on them for a given dataset. Extra branches increase packed sequence length and dense attention cost. Balanced evaluation creates K panels for K candidates and is best suited to shortlists. Cyclic rotations cover each position and leave many possible neighbor arrangements untested. Use the [evaluation comparison](training-and-evaluation.md#compare-choice-and-jointchoice) to measure the coverage trade-off.

## Forecast policy and execution state

The forecast pipeline appends a deterministic forecast summary to the state and scores the available choices. It filters inadmissible options and ranks the rest by `P(option) × utility(option, features)`. Suppose a model assigns 0.8 to “restock” and 0.2 to “hold.” If a constraint rules out restocking, the candidate becomes “hold.” With a minimum of 0.6, the policy abstains because the selected candidate carries only 0.2 support. Risk-tier approval runs after the confidence checks.

```mermaid
flowchart LR
    A["Forecast features and choice probabilities"] --> B["Constraints and utility ranking"]
    B --> C["Candidate probability, engine confidence and uncertainty"]
    C --> D["Policy disposition"]
    D --> E["Recorded execution plan"]
    E --> F["Approval if required"]
    F --> G["Reserve plan and call executor"]
```

The decider stores the issued plan's status and option independently of the returned report object. It requires the original decision from the same decider and reserves the plan under a lock before calling externally supplied execution code. One in-process plan has one execution attempt. A failure is recorded by the optional ledger and raised to the caller. Approval and execution use the same registered plan. Services that span processes or need restart recovery require durable workflow state outside this decider.

## Where to inspect behavior

| Question | Entry point | Existing checks |
| --- | --- | --- |
| Which state, branch, or option tokens can interact? | [Packer](../rhen/rhen_packer.py) and [mask](../rhen/optim/rhen_mask.py) | [Effort and option isolation](../tests/test_effort_and_option_isolation.py) |
| What does an external encoder receive if its mask support differs? | [Adapter](../rhen/adapter.py) | [SDK regressions](../tests/test_regressions_sdk.py) |
| How does a fitted calibration artifact affect a research report? | [Calibration](../rhen/research/calibration.py) | [Research pipeline](../tests/test_research_pipeline.py) |
| How do forecasts, explicit approvals, and realized outcomes interact? | [Forecast-aware policy](../rhen/decision_pipeline.py) | [Forecast integration](../tests/test_forecast_integration.py) |
