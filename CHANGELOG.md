# Changelog

All notable changes to **RHEN** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added
- **Effort tiers & gated intra-branch option isolation**:
  - Added configurable compute effort tiers (`low`, `medium`, `high`) to scale recurrent deliberation depth at inference time.
  - Added gated intra-branch option isolation (`isolate_branch_options`) so candidate options within a decision branch can be masked from cross-attending to one another to strengthen option-order invariance.
- **Banking77 decision corpus generator & L4 GPU training config**:
  - Added `bank77corpus.py` (backed by `benchmarks/banking77/bank77corpus.py`) to build stratified `train.jsonl`, `val.jsonl`, `test.jsonl`, `test_ood.jsonl`, and `corpus_manifest.json` (with SHA-256 digests and exact training/evaluation commands) in `full77`, `hard_negatives`, and `mixed` modes, plus an offline `--synthetic` smoke mode.
  - Added `configs/banking77_l4_gpu.json`, a `TrainConfig` tuned for single-GPU NVIDIA L4 (24 GB VRAM, `bf16`, `small` preset, Muon + WSD schedule, option-order consistency).
- **Predictive layer** (`rhen/forecasting.py`):
  - `Forecast`: median path plus nine quantiles (levels 0.1 to 0.9) per step, with `interval()`, `prob_exceeds()`, `copula_breach_prob()` (stationary AR(1) Gaussian-copula horizon breach probability clamped within Fréchet-Hoeffding bounds), and `uncertainty(scale_floor=...)` computed from the quantile function.
  - `NaiveQuantileForecaster`: dependency-free random-walk baseline and default forecaster.
  - `TimesFMForecaster`: adapter for TimesFM 3.0 (`timesfm3`). It requires `license_acknowledged=True` because the 3.0 weights are non-commercial only.
  - Error metrics: `pinball_loss`, `interval_coverage`, `mase`, `brier_score`.
- **Forecast-aware decisions** (`rhen/decision_pipeline.py`):
  - `ForecastAwareDecider`: forecasts series, conditions `RhenEngine.choice` on the forecast summary, surfaces `breach_prob_copula` alongside lower/upper breach bounds in decision features, applies the policy, and gates execution through `approve` and `execute`.
  - `DecisionPolicy`: deterministic gate returning `EXECUTE`, `NEEDS_APPROVAL`, `ABSTAIN` or `BLOCKED`, with reasons.
  - `FeedbackLedger`: records decisions and outcomes, reports calibration (pinball loss, coverage, Brier), and round-trips through JSONL.
- `forecast` optional extra: `pip install "rhen[forecast]"` (installs `timesfm[torch]>=3.0.2,<4`).
- Example `examples/08_forecast_aware_decisions.py` (baseline forecaster by default; TimesFM only with `--timesfm --accept-noncommercial-license`).
- Tests in `tests/test_forecast_integration.py` and `tests/test_bank77corpus_and_forecast.py`. The real TimesFM test runs only with `RHEN_TIMESFM_RUN_REAL=1` and a cached checkpoint.
- README section "Predictive layer and forecast-aware decisions".

### Changed
- **Stricter decision data rows.** A noul question with exactly one option is refused at load, in training too (give two options or none), and a multichoice `threshold` may be a number or `null` but no longer a boolean.
- **`rhen/rhen.py` split** (Task 13). The abstention gate, primitives and results, `LatentSearchEngine`, the per-primitive result builders and the engine's latent operations (`LatentOpsMixin`) moved to `rhen/abstention.py`, `rhen/primitives.py`, `rhen/latent_search.py`, `rhen/result_builders.py` and `rhen/latent_ops.py`. `rhen.rhen` re-exports every name as the same object. A patch of a moved name must target its defining module (e.g. `rhen.abstention._min_norm_point`); patching the re-export on `rhen.rhen` no longer reaches the moved code. `rhen.rhen` no longer exposes the unused imports `math`, `hashlib`, `statistics`, `dataclass`, `field` and `fields`. `_robust_serialize_value` has one definition (in `rhen.agent_tools`). No behaviour change. `ExecutedIdStore`, `InMemoryExecutedIdStore` and `build_decision_certificate` are now exported from `rhen`.
- `TrajectoryGraph.step_level_advantage` (P21) returns a TD advantage `reward + gamma*V(head) - V(tail)` keyed by `(tail, head)` instead of a per-state ratio; `discount` also applies to the value solve.
- **Packed decision branches are independent** (M-01, M-02). Rhen slots read only the shared state prefix, so its steering, KV gate and confidence no longer carry sibling questions into a branch. Non-isolated packs now carry per-branch `position_ids` that restart at the state length (new `PackedRhenSequence.options_isolated` flag), and `forward_rhen` does the same for packs without positions. The SSM highway pools by the packed mask. A branch's probabilities no longer depend on which questions share its pack or its slot; packed-branch numerics change (no trained checkpoint is affected).
- **OOD boundary and RLCD sampling** (ENG-18, ENG-24). `EnergyOODDetector.is_ood` is now `energy > ood_threshold` (was `>=`), and `compute_energy` raises `TypeError` for inputs that are not 1-D scores. `RLCDOptimizer` samples its group from the reference policy and no longer forces the label into it.
- **`verify_sealed_records` verdicts** (ENG-10). `all_valid` is True only for one unbroken chain from GENESIS, so restarts, sequence gaps and mid-chain windows fail it. The new `segments_valid` is True when every segment is intact with no repeats and later segments start at GENESIS; an honest restart gives `all_valid` False, `segments_valid` True.
- **Legacy config keys emit a `FutureWarning`**. Python shows it under its default filters, whereas a `DeprecationWarning` is hidden from library callers. The warning names every removed key passed to `EOSConfig`, its group classes, `from_dict` or `from_pretrained`. Those keys are still accepted and dropped, so older configs and checkpoints load.
- **Incremental Merkle append.** `record_event` rehashes only the right edge of the tree (O(log n) per append; 4000 appends take well under 1 s instead of about 15 s). Tree levels are identical to a full rebuild.
- **Merkle proof steps must be a list or tuple** (ENG-11). `verify_inclusion_proof` returns False when the proof steps (the path, or a bundle's `"proof"`) are any other iterable, such as a generator. `MerkleInclusionPath` is a list, so paths from `get_inclusion_proof` are unaffected.
- **Action cards are signed as `eos-action-v3`** (ENG-08). New cards carry a signed `decision_certificate` (abstention verdict, conformal set, free energy). Legacy `eos-action-v2` cards still verify for the low, medium and high tiers; the critical tier now needs a v3 certificate whose conformal set is a singleton (`is_singleton` true, `set_size` 1 if given) and is not marked `calibrated: false`. A cascade's set is marked calibrated only when every stage has a calibrated set, so a cascade with any uncalibrated stage fails the critical tier. `metadata["conformal_set"]` is read only at staging. Cards older than `max_card_age_s` (default 86400 s) or more than 300 s in the future fail preflight ("Card Freshness"). An executor that raises now also consumes the card id.
- **Abstained decisions cannot execute** (ENG-04). Abstained results are still staged, but carry a signed abstention marker and fail the new "Decision Abstention Gate" preflight check, whatever the action type. The orchestrator's auto-staging lists them in `result["withheld_actions"]`.
- **`execute_action` takes `granted_permissions` and `require_approval`** (ENG-04, ENG-14), on `ActionStagingEngine` and the orchestrator. A grant narrowed by `preflight_verification(granted_permissions=...)` is remembered per card and can only shrink; `require_approval` is opt-in.
- **Trainer settings are validated** (P2, P3, P14). Empty decision files, unknown `model_overrides` keys, out-of-range or wrong-typed settings and (in the trainer and `rhen-train`, including `--dry-run`) missing input paths now raise `ValueError`.
- **`resume="never"` refuses an existing run** (P4). A run directory that already holds checkpoints is refused.
- **A stale `latest` is an error** (P11). A `latest` pointer naming a missing checkpoint directory is now an error.
- **Resume refuses an optimizer change** (P15). Resume applies the current lr, betas and weight decay and records changed settings in `manifest.json`; changing the optimizer is refused.
- **Engine `num_loops` and option checks** (ENG-30, ENG-31). `num_loops < 1` raises `ValueError` and a non-integer `num_loops` raises `TypeError`; duplicate `Choice`/`MultiChoice` options raise `ValueError`.
- **LM logits change for multi-layer pre/post blocks with SWA** (M-13). Pre- and post-layers now get distinct layer indices and alternate sliding-window attention like the core layers, so a config with more than one pre- or post-layer and `interleave_swa` gives different logits from the same weights.
- **Static cascades are one batched forward** (ENG-15). `cascade()` with primitive stages and `Cascade` questions inside `evaluate` add their stages to the parent batch (no dummy "Cascade" branch) and receive `effort`/`num_loops`; `cascade()` takes both as new optional arguments. Static stages never saw each other's answers, so the numbers equal one call per stage (measured max difference 6e-8, with and without option isolation). An empty cascade raises `ValueError`.
- **Model init and loop counts** (M-12, M-14). `post_init` no longer overwrites the module-specific inits: step modulation is the identity at init (zero FiLM embedding and adapter gate; `lora_A` now starts small and random so the adapter can train), and the ACT and adaptive-router halting biases start at -1. This changes initial weights. `num_loops` outside `1..max_recurrent_loops` raises `ValueError` in `forward` and `forward_rhen` (0 no longer means the default).
- **`build_custom_bpe_tokenizer` needs `save_path`** (M-18). It no longer defaults to, and refuses, the bundled `tokenizer_assets` directory.
- **`enable_rhen=False` models own a pointer head** (M-03). `EOSModel.fallback_pointer_head` is built once, trained and saved, so decisions are deterministic; such models gain `fallback_pointer_head.*` state-dict keys. A checkpoint saved without them still loads: the keys are filled from the freshly initialised head and a WARNING is logged. Resuming such a run (or any run whose parameters changed) raises `UserInputError` pointing to `init_from`, instead of failing inside the optimizer.
- **`fuse_multiloop_attn=True` is rejected** (M-04, R4). `EOSConfig` raises `ValueError`: the Ring-MLA multi-GPU path needs `torch.distributed` and was not causal, and its single-process path lacked the differential attention, sliding window, Rhen KV modulation and KV cache of MLA. `RingMLA` with more than one rank now raises `NotImplementedError`, and its single-process path accepts a packed mask. `ring_size` is now unused; a non-default value warns.
- **Experimental flags validated at construction** (M-04, M-07). `kv_quant_dtype` must be `"fp8"` or `"int8"` with `quantized_kv_cache=True`; `draft_loops` and `max_draft_tokens` must be ints >= 1 with `enable_speculative_decoding=True`; a non-shared MoE needs `num_experts >= 1` and `num_experts_per_tok >= 1`.
- **Grouped-GEMM MoE routes like `SparseMoESwiGLUFFN`** (M-11). It honours `num_experts_per_tok` (top-1 and one expert work), uses sigmoid scores with the router z-loss, `silu(gate) * up` experts and residual init scaling on `experts_down`; given full `router_weights` are top-k renormalised the same way. Its state-dict keys are unchanged, so existing grouped-GEMM checkpoints load but produce different outputs.
- **`moe_intermediate_size` sets the expert width** (M-20). Shared, routed, sparse and grouped-GEMM experts use it (it still falls back to `intermediate_size`). A config with an explicit `moe_intermediate_size` different from `intermediate_size` now builds narrower or wider experts, so its old checkpoints fail strict load. `max_draft_tokens` now reaches the speculative decoder.
- **`QuantizedMultiLatentAttention` is a `MultiLatentAttention`** (M-04). Same parameters and uncached outputs as MLA; only the decoding cache is stored as int8/fp8 with one scale per position. `rhen.optim` resolves it (and its submodules as attributes) on first access, and `QuantizedKVCache` no longer falls back to fp16 on CPU.
- **Collated `forward_rhen` rejects mixed branch structures.** Collated items whose questions differ in primitive or option count, and collated speculative-tree packs with different layouts, raise `ValueError`; call `forward_rhen` per item.
- **Lint moved to ruff** (`ruff check .`, configured in `pyproject.toml`) in CI, the publish workflow and the contributor docs; pyflakes is gone. The ruff safe auto-fixes (import order, pyupgrade annotations, simplifications) were applied tree-wide with no runtime change intended. The two `socket.timeout` handlers now catch `TimeoutError`, the same class since Python 3.10. Unused `typing` aliases (`Dict`, `List`, `Tuple`, `Union`) were dropped from many modules and shims, not only `rhen.rhen`, and `rhen.primitives.torch` is gone. None of this is public API.

### Removed
- **BREAKING for code that reads these attributes directly.** The 21 deprecated no-op config fields below were removed in the release after 1.0.0. No code read them. Passing them as keywords or in a config dict still works, with the `FutureWarning` above. Reading them as attributes (for example `cfg.use_triton`) now raises `AttributeError`.
  - `RecurrentLoopConfig`: `enable_symplectic_loop`
  - `AttentionMLAConfig`: `use_flash_attn`, `diff_attn_lambda_init`, `enable_prefix_lm_mask`
  - `YaRNConfig`: `yarn_scale_factor`
  - `RhenEngineConfig`: `rhen_calib_loss_coef`, `rhen_enable_deep_reasoning`, `rhen_confidence_threshold`, `rhen_enable_qwen_reasoning`, `rhen_enable_deepseek_reasoning`, `rhen_meta_reasoning_cache_size`, `rhen_enable_three_layer_pipeline`, `rhen_semantic_layer_weight`, `rhen_reasoning_layer_weight`, `rhen_generation_layer_weight`, `rhen_enable_confidence_routing`, `rhen_min_semantic_confidence`, `rhen_max_reasoning_depth`
  - `OrchestratorConfig`: `use_fused_recurrent_kernels`, `checkpoint_policy`, `use_triton`
- **Three more no-op config fields removed** (M-20): `num_key_value_heads` (MLA has no grouped KV heads), `router_type` (the MoE routers are sigmoid-only) and `rhen_halt_confidence_threshold` (never read). They go through the same legacy-key path: accepted, dropped, one `FutureWarning`. For one release `EOSConfig` keeps a read-only property for each that warns and returns the 1.0.0 default (2, `"sigmoid"`, 0.85); they are not stored or serialised. The presets no longer set `num_key_value_heads`.

### Fixed
- **`rhen-decide` applies the checkpoint's calibration** (P1). `decision_calibration.json` now sets the temperature and conformal threshold for Noul, Choice and Score answers (`conformal_set.calibrated: true`; the output names the calibration). `--alpha` defaults to the fitted alpha and a conflicting value is refused; a malformed file (including one with neither temperature nor qhat, or a boolean value) is an error. MultiChoice, Range and Extract stay uncalibrated.
- **Checkpoint tokenizer** (P27). `rhen-eval` and `rhen-decide` use the `tokenizer_path` recorded at training and fail if it is gone, unless `--tokenizer` is given. A relative path is taken from the run directory first.
- **Evaluation** (P6, P7, P18). A multichoice-only `val` split skips calibration instead of crashing; a named split file or directory that does not exist is an error; `--precision` is applied. `rhen.research.evaluate` and `rhen-eval` share one implementation.
- **`rhen-decide` input and output** (P8-P10, P26). `--score` without levels uses five; `--format text` shows False, 0.0 and extracted values; a piped JSON object without `state` is the state; a state that looks like a missing path or broken JSON prints a warning.
- **CLI user errors** (P16, P17). `rhen-decide`, `rhen-eval` and `rhen-tasks` print one `Error:` line and exit 1, and reject out-of-range numbers (including `--num-loops` above the model's limit), empty or duplicate options, empty question text, bad question JSON and unusable data rows or LM corpora. Internal errors keep their traceback.
- **Checkpoints and resume** (P4, P11, P15). Pruning never removes the checkpoint just written, and the final step is saved even with `save_every=0`. The new refusals are under Changed.
- **Finished and interrupted runs** (P12, P13). Re-running a finished run keeps `final_metrics.json`. Ctrl-C finishes the step and saves a checkpoint; a second Ctrl-C aborts without saving.
- **Sweeps** (P19). Results from a different configuration are not reused, and the sweep exits 1 when any run fails.
- **Engine thread safety** (ENG-05, ENG-28). Model calls in `RhenEngine` hold a re-entrant lock keyed to the model, shared by every engine on that model, so concurrent calls on one engine match sequential results. `get_default_engine` builds a single engine under concurrency.
- **Abstention gate fails closed** (ENG-07, ENG-18). Non-finite probabilities, a non-finite hull distance and a failing hull solver abstain; mismatched latent shapes raise `ValueError`. An empty extract abstains, and an extract needs confidence of at least `(1 + min_margin) / 2`. A non-finite Range output abstains. MultiChoice labels (typed or raw tuples) are tested by their distance to the threshold instead of a top-2 margin; a MultiChoice without probabilities abstains and a probability count that differs from the option count raises `ValueError`. Gates with the older `evaluate` signature still work. Inside an engine the gate uses `ood_detector.ood_threshold` unless it has an explicit `free_energy_threshold`.
- **Packed-state and result-count checks** (ENG-16). A packed state must hold exactly the requested questions in order, and the model must return one result per question; otherwise `ValueError`.
- **`speculative_cascade` agrees with `evaluate`** (ENG-17). Both build results with the same per-primitive builders, so every branch carries the engine's verdict and the same confidence.
- **Latent inference paths** (ENG-29, M-08). `latent_search`, the beam search's latent scoring and the rollout run under the model lock, without autograd and in eval mode (the caller's mode is restored), and reach the Rhen module through the checkpoint wrapper. `AdvancedRhenEngine.latent_search` does one forward instead of two.
- **Latent-search bound** (ENG-19). The bound uses `NormalDist().inv_cdf(1 - alpha)`, so it is monotone in alpha; alpha outside (0, 1) raises `ValueError`. It is documented as a Gaussian bound, not a conformal one.
- **`decide()`** (ENG-32). A single raw `(question, options)` tuple is one question; `on_abstain` now applies to raw-tuple results; a `JointChoice` no longer changes the state text its sibling questions see.
- **Latent beam search** (ENG-33). Length normalisation divides by the hypothesis depth (the mean per-step log-probability), and the first beam is cut to `beam_width`.
- **Strict JSON results** (ENG-42). `to_json` writes non-finite floats as `"Infinity"`, `"-Infinity"` or `"NaN"` strings, and `from_json` restores them in numeric fields.
- Chunker (P5): an oversized line or a sparse-boundary document no longer leaves the rest in one chunk, and overlap is measured backwards from each cut and capped at half of `max_chunk_tokens`; only a single line or fenced block can exceed the budget.
- Credit (P20-P22): `TrajectoryGraph` averages terminal rewards; `fit_boptr` accepts a base curve shorter than the RL curve and documents the model it fits.
- Evaluation and policy (P23, P24): `PreRegistration.summary` is `inconclusive` without `min_examples` measurements; NaN confidence, probability or breach probability abstains; non-finite thresholds and a NaN `max_forecast_uncertainty` raise `ValueError`.
- **Sliding-window layers keep the packed mask's structure** (M-13). With an explicit mask, SWA adds only a distance limit `|i - j| < window`, never a causal term, so the state prefix stays bidirectional in every layer. Pre- and post-layers no longer share layer indices (see Changed).
- **Selective coverage and conformal inputs** (ENG-06, ENG-22, ENG-23). `compute_coverage_at_error_budget` counts every error and keeps confidence ties together. The monitor uses the engine's calibrated alpha. `ConformalPredictionEngine` rejects alpha outside (0, 1) and non-finite scores, and its quantile rank no longer rounds up on float error.
- **Energy and Platt inputs** (ENG-18, ENG-41). Tensor scores give a finite energy; `apply_platt_scaling` no longer overflows.
- **RLCD updates** (ENG-24). `num_epochs > 1` on model outputs takes a `logits_fn` (otherwise `ValueError`), and `grad_norm` covers the optimizer's parameters. An out-of-range `label_index` or non-finite `old_logits` raises `ValueError`, and a group with equal rewards has zero advantage.
- **Language routing** (ENG-25). Greek, Gujarati and more ranges are covered, unknown letters count, kana implies Japanese, and Latin-script languages are scored by stopword hits.
- **Savings and guard arithmetic** (ENG-38, ENG-39, ENG-40). A branch that moves again is unfrozen; the duration baseline no longer scales with `min_loops`; a drop of exactly `tolerance` is accepted.
- **Audit receiver no longer loses records** (ENG-02). It keeps idle connections open and serves each on its own thread; `SocketAuditSink` reconnects when the peer has closed. There is still no acknowledgement. A store write failure now stops the receiver with `OSError`.
- **Audit ledger concurrency and restarts** (ENG-09, ENG-10). `record` is thread-safe. `verify_sealed_records` reports `segments` and rejects any repeated record.
- **Audit sink and receiver edges** (ENG-34, ENG-36, ENG-37). `FileAuditSink` failures raise `AuditSinkError`; only authenticated records count toward gaps, `gaps` lists at most 10,000 numbers (`gap_ranges`, `missing_count` are complete); IPv6 loopback works.
- **`GeometrySelectiveClassifier`** (ENG-26). Acceptance uses the predicted class's radius, and `fit` discards earlier classes.
- **Action cards execute at most once under concurrency** (ENG-01). `ActionStagingEngine` holds one re-entrant lock for every state transition and claims a card atomically before its executor runs outside the lock.
- **Orchestrator auto-staging** (ENG-04). Conformal set, free energy and abstention go into each card's signed certificate.
- **Orchestrator adaptive conformal feedback** (ENG-20). Labels are scored against the adaptive set predicted before the update, and an empty set is a miss. Bool and index labels are mapped to option names, an unknown label raises `ValueError`, and results without option probabilities are not scored.
- **Orchestrator monitoring** (ENG-21). The result no longer contains itself, every result is monitored (`meta_cognitive["per_result"]`), and abstention or high free energy recommends escalation.
- **Replay and unsigned critical evidence** (ENG-08). Executed ids go to a pluggable `executed_id_store` (`seen`/`add`, optional atomic `claim`; default `InMemoryExecutedIdStore`); a shared store refuses replays across engines. Editing `metadata["conformal_set"]` no longer affects the critical gate.
- **A narrowed grant binds execution** (ENG-14). Execution is checked against the narrowed grant, not the engine's default one (see Changed).
- **Low-confidence escalations are accepted** (ENG-43). `escalate` cards whose tier `stage_action` inferred (signed as `risk_tier_inferred` in the certificate) are not confidence-gated; an explicitly requested tier keeps its floor.
- **Merkle proofs bind the leaf position** (ENG-11). `verify_inclusion_proof` requires the path's directions to be exactly those of a leaf in a tree of the committed size, so an interior node or the top node no longer verifies as a leaf; a `leaf_index` (from the bundle, the path or the new argument) must match, and conflicting leaf counts are refused. Paths carry `leaf_index`. New `verify_card_inclusion` recomputes the leaf from the card.
- **Verifiers return False on lone surrogates** (ENG-12). Signatures, ballot signatures and roots such as `"\ud800"` no longer raise `UnicodeEncodeError`.
- **No execution without a ledger record** (ENG-13). `execute_action` checks that the execute event can be recorded before anything runs, bypass included; an unsigned card raises `ValueError` and stays staged.
- **Merkle ledger is thread-safe** (ENG-01, ledger part). `MerkleActionLedger` has its own re-entrant lock around appends and tree reads.
- **Adapter mask order.** `HuggingFaceEncoderAdapter` again tries the packed 4D branch-isolation mask first. Any exception from that attempt is retried once with the 2D padding mask, as in 1.0.0. If the 2D attempt also fails, the original 4D error is raised, chained to the second. An encoder without an `attention_mask` keyword is still called without one (DEBUG log).
- **Mask downgrade logging.** The 4D-to-2D downgrade logs one WARNING per encoder instance, because branch isolation may not hold for that encoder.
- **Tokenizer fallback.** `SemanticBoundaryChunker.count_tokens` catches `Exception` again, so tokenizers that raise plain `Exception` subclasses fall back to the character estimate. The fallback logs one WARNING.
- **Other logged fallbacks.** The state-depth and latent-slot fallbacks in `rhen_packer` log one WARNING per site. `FusedSwiGLU` replaces `print()` with logging, and a failed compiled forward logs at DEBUG.
- **Checkpoint trust (`rhen-rng-v2`).** `optimizers.pt` and new `rhen-rng-v2` RNG state checkpoints serialize NumPy/Python/PyTorch RNG state as plain tensors and primitives so they load cleanly with `weights_only=True`. A legacy `rng_rank*.pt` file is refused with `RuntimeError` unless `allow_unsafe_legacy_rng=True` is passed to `load_checkpoint`, which loads it with a warning; `load_checkpoint` documents that legacy checkpoints must come from a trusted source.
- **RLCD margin & PPO optimization.** Fixed `RLCDOptimizer` margin reward and PPO clipped surrogate computation so policy ratio updates and calibration penalties align cleanly during reinforcement learning.
- **Range variance calibration loss.** Fixed `Range` primitive loss to calibrate predictive Beta variance alongside mean accuracy rather than under-regularizing spread.
- **Router grouping.** `HierarchicalChoiceRouter` groups options by character-trigram similarity (balanced, deterministic k-medoids) instead of by position, and labels each group with its medoid. Its accuracy against a flat scorer is not measured in this repo.
- **Banking77 measurement.** `benchmarks/banking77/` reports baselines on the full 3,080-example test split: TF-IDF logistic regression 87.9% (2,707 correct), TF-IDF nearest centroid 80.8%, majority class 1.3%. The untrained RHEN variant was run on 3 examples only (0 of 3 correct). It is a pipeline check, not an accuracy estimate.
- **README claims.** Removed "production-grade" and "Mission-Critical" from the introduction, and removed "empirically calibrated" and "coverage guarantees" wording. Removed the unmeasured router claim "scores <25% of options without accuracy loss". Calibration, conformal coverage, router accuracy and the absence of comparisons with other systems are now listed under "Known limitations".
- **Selective checkpointing and decision losses** (M-08). The checkpoint wrapper snapshots the Rhen slots and trajectory buffer, so decision training no longer fails on recomputation, and `compute_rhen_multi_task_loss` finds the Rhen engine through the wrapper (the ortho and perm terms were silently dropped).
- **Loss NaNs and labels** (M-09, M-10, M-15). The LM and MTP cross-entropies are 0, not NaN, when every target is ignored, and MTP is teacher-forced on `input_ids` (masked labels fed token 0). JSON `[start, end]` extract labels are used (they were replaced by (0, 0)); other shapes raise. The ACT prior is the KL of the PonderNet exit distribution and is never negative.
- **muP, tokenizer cache, Muon** (M-17, M-18, M-19). muP init reads `mup_base_hidden`, `mup_base_loops` and `lr_scale_factor`. `get_tokenizer` caches one tokenizer per path, and custom BPE tokenizers decode bytes correctly. An untied `lm_head` stays on AdamW.
- **Collated `forward_rhen` over items of different layouts.** Items with different lengths gave NaN and item 0's layout for every row. Such batches now run item by item and stack the results (state-length tensors are padded, with a `kv_state_mask`), and padded rows of `collate_packed_sequences` attend to themselves. A batch mixing isolated and non-isolated packs is non-isolated.
- **Experimental flags run end to end on CPU** (M-04..M-07). `quantized_kv_cache=True` no longer crashes every forward. Cross-loop attention trains, is causal (and respects packed masks), resets per forward and has no `memory_buffer` in the state dict. `enable_loop_bypass=True` uses a straight-through gate instead of crashing, and the router rejects out-of-range steps. `enable_speculative_decoding=True` builds (the decoder no longer registers the model as a child), drafts and verifies through `forward`, honours `max_new_tokens`, `eos_token_id` and sampling (speculative rejection sampling), and matches plain greedy decoding; `use_kv_cache=True` with it raises. Where speculation cannot be exact (`num_loops=None` with the thinking budget on, ACT early stop on, or a prefix plus draft longer than `max_position_embeddings`) it falls back to plain uncached decoding and logs the reason once at INFO.
- **bf16 / autocast MoE forward.** Both MoE layers cast expert outputs to the fp32 accumulation buffer before `index_add_`, which raised `Float vs BFloat16` under `--precision bf16`.
- **Non-finite floats restore for `float | None` fields.** Loading a record whose `Infinity`/`NaN` sentinel sits in a PEP 604 optional float field now yields the float; previously the string was kept.
- **Uncalibrated cascades no longer pass the critical tier.** A `CascadeResult`'s aggregate conformal set had no `calibrated` key, so a cascade whose stages came from an uncalibrated engine passed the "Conformal Singleton Gate". The aggregate now carries `calibrated` (true only when every stage has a calibrated set) and `set_size`, and the orchestrator flags a calibrated ambiguous stage inside a cascade for escalation.
- **Speculative auto-staging honours the active branch.** With `speculative_branches`, the card is staged from the root, but if any result on the branch the root selected abstained, the card's certificate is now marked abstained (with an "active branch result N abstained" reason) and the card is listed in `withheld_actions`, so it cannot execute.
- **A NaN Range confidence interval abstains.** `confidence_interval` is now part of the Range finite-output check.
- **Checkpoint legacy-key warning.** Loading a checkpoint whose `model_config.json` carries removed config keys (such as `num_key_value_heads`, `router_type` or `rhen_halt_confidence_threshold`) warns once that the keys are ignored and the checkpoint is fine, instead of telling the user to delete them from code. Direct `EOSConfig(...)` callers keep the old wording.
- **Calibrated models copy correctly.** `apply_calibration` no longer stores a closure over the original model's bound method, so `copy.deepcopy` or pickling a calibrated model gives a copy whose `evaluate_rhen` runs on the copy's own weights.

### Security
- **Audit receiver survives hostile input** (ENG-03). A TCP reset, deeply nested JSON, an oversized number or a lone surrogate no longer stops it; the verifiers report such records as invalid.
- **Audit receiver no longer deletes non-socket files** (ENG-35) at the unix socket path; it raises `ValueError`.

### Documentation
- **README, guides and examples match the code** (R-01..R-20, ENG-27). The `rhen-decide`, `rhen-eval` and `rhen-train` commands use real flags; the high tier is documented as confidence >= 0.85 with no conformal gate; the calibration, dual-custody, forecast and action-guard snippets run as written; card expiry, the decision certificate, the abstention gate, calibration loading and the experimental flags are described. Example 06 labels its autoregressive column SIMULATED and drops the random error-rate and speedup claims; example 05's scorer now picks its target; example 07's guard enforces its own verdict and the abstention flag.

---

## [1.0.0] - 2026-11-07

### Added
- **Initial standalone open-source release of the RHEN decision engine.**
- **The 7 Typed Semantic Primitives**:
  - `Noul`: Binary semantic proposition evaluation ($P(\text{True}) \in [0, 1]$).
  - `Choice`: Categorical 1-of-$K$ selection with normalized simplex probabilities.
  - `Score`: Ordered continuous spectrum over ordinal levels.
  - `MultiChoice`: Independent subset selection against dynamic thresholds.
  - `Range`: Continuous interval regression via fitted Beta distributions.
  - `Extract`: Non-autoregressive extractive span pointers over state tokens.
  - `Cascade`: Multi-stage conditional decision sequences with speculative branch evaluation.
- **Ergonomic Functional API**:
  - `rhen.decide()` and `rhen.evaluate()` with automatic context normalization from raw dictionaries, lists, and JSON strings.
  - Process-level cached default engine via `get_default_engine()`.
- **Bidirectional Serialization**:
  - `to_dict()`, `to_json()`, `from_dict()`, `from_json()` across all 7 primitive results and `ActionCard`.
  - Automatic handling of PyTorch tensors, NumPy types, sets, and nested dataclasses.
- **Universal Backbone Adapters**:
  - `HuggingFaceEncoderAdapter` to attach RHEN's pointer heads to any HuggingFace model (BERT, RoBERTa, DeBERTa, LLaMA, Mistral, Qwen, etc.).
  - Configurable span pooling strategies: `"mean"`, `"last"`, `"cls"`.
  - `MockEncoder` for zero-download local testing and mocking.
- **Statistical Safety & Abstention**:
  - Split-conformal prediction sets ($1 - \alpha$ coverage guarantees).
  - Adaptive conformal martingale updates under non-stationary covariate shift.
  - Helmholtz Free Energy OOD detection ($E > 4.5$).
  - Geometric convex-hull selective abstention (`ANSWER`, `ABSTAIN`, `NEED_CLARIFICATION`).
- **Cryptographic Action Fabric**:
  - HMAC-SHA256 signed `ActionCard`s with canonical RFC-8785 JSON digests.
  - Risk tiers (`low`, `medium`, `high`, `critical`).
  - Dual-custody co-signing protocol and multi-agent BFT consensus.
  - Merkle action ledger with inclusion proofs under 0.1ms per leaf.
  - Out-of-band audit ledger streaming to isolated socket sinks.
- **Cognitive Extensions**:
  - RLCD: Reinforcement Learning for Calibrated Decisions with overconfidence penalties.
  - Duration Thresholding (TDT): Adaptive recurrent loop reduction.
  - Hierarchical Choice Router: Coarse-to-fine clustering for 77+ options (scoring $<25\%$ of options).
  - OOD Regression Guard and Evidence Verification Lattice.
  - Multilingual Decision Router across 10 languages.
- **Command-Line Interface (CLI)**:
  - `rhen-decide`: CLI decision evaluation with piped stdin support.
  - `rhen-train`: Model training and fine-tuning.
  - `rhen-eval`: Evaluation metrics, ECE calibration, and OOD AUROC.
  - `rhen-tasks`: Synthetic benchmark dataset generation across 6 task families.
- **Examples & Framework Integrations**:
  - 7 runnable examples covering quickstart, action cards, conformal prediction, HuggingFace adapters, hierarchical routing, empirical JEV latency benchmarks, and LangChain/CrewAI/FastAPI recipes.
