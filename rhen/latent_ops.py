"""Latent-space operations of :class:`rhen.rhen.RhenEngine`, as a mixin.

Primitive morphing, non-autoregressive latent beam search, latent rollouts and
:meth:`LatentOpsMixin.latent_search`. The packer, the packed-sequence type and
:class:`LatentSearchEngine` are reached through engine hooks defined in
:mod:`rhen.rhen` (``_engine_packer``, ``_is_packed_sequence``,
``_new_latent_search_engine``), so patching those names on ``rhen.rhen`` still
takes effect here.
"""

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .primitives import LatentRolloutResult, LatentSearchResult, _stable_seed


class LatentOpsMixin:
    """Latent-space methods mixed into :class:`rhen.rhen.RhenEngine`."""

    # ---------------------------------------------------------------------------------
    # Dynamic Primitive Morphism
    # ---------------------------------------------------------------------------------

    @staticmethod
    def choice_entropy(probabilities: Union[Dict[str, float], List[float]]) -> float:
        """Shannon entropy ``H(p)`` in nats."""
        if isinstance(probabilities, dict):
            probs = [float(p) for p in probabilities.values()]
        else:
            probs = [float(p) for p in probabilities]
        probs = [p for p in probs if p > 0.0]
        if not probs:
            return 0.0
        return float(-sum(p * math.log(p) for p in probs))

    def should_morph(
        self,
        probabilities: Union[Dict[str, float], List[float]],
        entropy_ratio_threshold: float = 0.85,
    ) -> Tuple[bool, float, float]:
        """Whether a categorical ``Choice`` has become too diffuse to commit to.

        When the ``Choice`` distribution is nearly uniform, the categorical
        readout is not reporting genuine uncertainty between discrete options --
        it is reporting that the *question itself* has a continuous answer. A
        5-way choice at exactly ``p = 0.2`` each has ``H(p) = ln 5``; the model has
        no basis to prefer any single option, and forcing it to pick one produces
        a confident-looking arbitrary answer.

        Args:
            probabilities: The ``Choice`` distribution.
            entropy_ratio_threshold: ``H(p) / ln K`` above which the primitive
                should morph. ``0.85`` is the declared default.

        Returns:
            ``(should_morph, entropy, entropy_ratio)``.
        """
        probs = (
            [float(p) for p in probabilities.values()]
            if isinstance(probabilities, dict)
            else [float(p) for p in probabilities]
        )
        k = len(probs)
        if k < 2:
            return False, 0.0, 0.0
        h = self.choice_entropy(probs)
        max_h = math.log(k)
        ratio = h / max_h if max_h > 0 else 0.0
        return ratio >= float(entropy_ratio_threshold), h, ratio

    def morph_primitive(
        self,
        question: str,
        options: List[str],
        probabilities: Union[Dict[str, float], List[float]],
        entropy_ratio_threshold: float = 0.85,
        min_score: float = 0.0,
        max_score: float = 10.0,
    ) -> Dict[str, Any]:
        """Morph a diffuse ``Choice`` into an ordered ``Score`` or bounded ``Range``.

        A near-uniform categorical distribution is re-interpreted as a
        *gradation* over the options: the expected option index becomes an
        expected value on a continuous scale.

        * **``Score``** for a merely diffuse distribution -- the options become
          ordered levels, the natural reading when the question has a continuum.
        * **``Range``** for a *fully* uniform one, since at ``H(p) = ln K`` the
          model has literally no ordinal information and a bounded interval is
          the only defensible answer.

        The result reports ``morphed_from`` and the triggering entropy, so a
        downstream consumer can tell the categorical answer was not trustworthy.

        Args:
            question: The original question text.
            options: The candidate options, treated as ordered levels.
            probabilities: The diffuse ``Choice`` distribution.
            entropy_ratio_threshold: ``H(p) / ln K`` trigger threshold.
            min_score: Lower bound of the morphed scale.
            max_score: Upper bound of the morphed scale.

        Returns:
            A dict describing the morphed primitive.
        """
        probs = (
            [float(p) for p in probabilities.values()]
            if isinstance(probabilities, dict)
            else [float(p) for p in probabilities]
        )
        k = len(probs)
        morph, entropy, ratio = self.should_morph(probs, entropy_ratio_threshold)

        if not morph:
            return {
                "morphed": False,
                "primitive_type": "choice",
                "entropy": entropy,
                "entropy_ratio": ratio,
                "reason": "categorical distribution is decisive",
            }

        # Expected option index -> normalized [0, 1] -> the requested scale.
        expected_idx = sum(p * i for p, i in zip(probs, range(k))) if k else 0.0
        norm = expected_idx / max(k - 1, 1)
        expected_value = min_score + norm * (max_score - min_score)

        # A fully uniform distribution means "no ordinal preference at all";
        # a bounded interval is then more honest than any single number.
        target = "range" if ratio >= 0.99 else "score"
        # Interval width grows with how far past the threshold the entropy is.
        span = max(1.0 - entropy_ratio_threshold, 1e-6)
        half_width = (max_score - min_score) * 0.5 * (ratio - entropy_ratio_threshold) / span

        return {
            "morphed": True,
            "primitive_type": target,
            "from_primitive": "choice",
            "question": question,
            "entropy": entropy,
            "entropy_ratio": ratio,
            "levels": list(options),
            "level_probabilities": probs,
            "expected_value": expected_value,
            "normalized_expected_value": norm,
            "min_value": min_score,
            "max_value": max_score,
            "confidence_interval": (
                max(min_score, expected_value - half_width),
                min(max_score, expected_value + half_width),
            ),
            "reason": (
                f"H(p)={entropy:.4f} is {ratio:.1%} of ln({k})={math.log(k):.4f}; the "
                f"categorical readout is not decisive, so the decision was re-expressed "
                f"as a continuous {'interval' if target == 'range' else 'score'}"
            ),
        }

    # ---------------------------------------------------------------------------------
    # Non-Autoregressive Latent Beam Search
    # ---------------------------------------------------------------------------------

    def simulate_latent_beam_search(
        self,
        state: Any,
        question: str,
        options: List[str],
        beam_width: int = 4,
        horizon: int = 2,
        length_norm: float = 0.0,
        max_expansions: int = 64,
    ) -> Dict[str, Any]:
        """Expand candidate action sequences directly in continuous latent space.

        Autoregressive search over actions is expensive: each expansion needs a
        model forward pass, and the beam must be extended one discrete action at a
        time. Because Rhen is *non-autoregressive*, every candidate action is
        already scored in a single parallel pass, so a "step" of the search is a
        batched latent transition rather than a token-generation round.

        Hypotheses are ranked by a length-normalised score::

            score(sequence) = (1/h) * sum_t log p(z_t | z_{t-1}, o)

        so sequences of different depths stay comparable. Candidates are scored
        through the model's latent transition operator when the model exposes one.
        Otherwise they are ranked by the calibrated ``Choice`` probabilities, and the
        returned ``source`` says which was used. Model errors propagate.

        This never generates text: it only moves vectors.

        Timing note: ``expansion_ms`` measures the search itself, which is the
        figure the sub-5 ms budget refers to (it is three orders of magnitude
        under budget in practice). ``elapsed_ms`` additionally includes the single
        non-autoregressive forward pass that scores the candidates, so it is
        dominated by the model and grows with sequence length -- it is reported
        separately rather than conflated with the search cost.

        Args:
            state: The structured state.
            question: The decision question.
            options: Candidate actions to search over.
            beam_width: Number of hypotheses kept at each depth.
            horizon: Number of latent steps to expand.
            length_norm: When truthy, divide each score by the hypothesis depth
                (the mean per-step log-probability); 0 disables it.
            max_expansions: Hard cap on total expanded hypotheses, bounding cost.

        Returns:
            A dict with the ranked ``hypotheses``, ``best_option``, the measured
            ``expansion_ms`` / ``elapsed_ms``, and the ``source`` actually used.
        """
        import time as _time

        started = _time.perf_counter()
        opts = list(options)
        if not opts:
            return {
                "hypotheses": [], "best_option": "", "best_score": 0.0,
                "horizon": horizon, "expansions": 0, "expansion_ms": 0.0,
                "expansion_within_5ms": True, "elapsed_ms": 0.0, "source": "empty",
            }

        # Latent-space scoring, when the model exposes the transition operator.
        # Errors from the model propagate; only a missing entry point (None) falls back.
        latent_scores = self._latent_option_values(state, question, opts, horizon)

        if latent_scores is not None and len(latent_scores) == len(opts):
            source = "latent_transition"
            base = latent_scores
        else:
            source = "calibrated_choice"
            res = self.choice(state, question, opts)
            probs = [float(p) for p in res.raw_probabilities]
            base = {o: math.log(max(p, 1e-12)) for o, p in zip(opts, probs)}

        # Beam expansion. Each hypothesis accumulates a per-step log-probability;
        # a wider beam is a strictly larger search, never a different one.
        width = max(1, int(beam_width))
        beam: List[Dict[str, Any]] = sorted(
            ({"option": o, "logp": s, "sequence": [o], "steps": 0} for o, s in base.items()),
            key=lambda h: h["logp"],
            reverse=True,
        )[:width]
        expansions = 0

        # Time the *expansion* separately from scoring the options. The < 5 ms
        # budget in the design refers to the search itself; the dominant cost of a
        # whole call is the single non-autoregressive forward pass that scores the
        # candidates, which any decision needs regardless of beam width.
        expand_started = _time.perf_counter()

        depth = max(1, int(horizon))
        for _step in range(1, depth):
            if expansions >= max_expansions:
                break
            candidates: List[Dict[str, Any]] = []
            for hyp in beam:
                # In latent space the transition is deterministic given the option,
                # so a hypothesis' score accumulates the next option's contribution.
                # That determinism is exactly what makes this non-autoregressive.
                for o, s in base.items():
                    if expansions >= max_expansions:
                        break
                    candidates.append(
                        {
                            "option": o,
                            "logp": hyp["logp"] + s,
                            "sequence": hyp["sequence"] + [o],
                            "steps": hyp["steps"] + 1,
                        }
                    )
                    expansions += 1
            if not candidates:
                break
            candidates.sort(key=lambda h: h["logp"], reverse=True)
            beam = candidates[:width]

        expand_ms = (_time.perf_counter() - expand_started) * 1000.0

        hypotheses = []
        for hyp in beam:
            # A hypothesis of depth h sums h per-step log-probabilities.
            denom = (hyp["steps"] + 1) if length_norm else 1
            hypotheses.append(
                {
                    "sequence": list(hyp["sequence"]),
                    "terminal_option": hyp["option"],
                    "logp": hyp["logp"],
                    "score": hyp["logp"] / denom,
                    "depth": hyp["steps"] + 1,
                }
            )
        hypotheses.sort(key=lambda h: h["score"], reverse=True)

        best = hypotheses[0] if hypotheses else None
        elapsed_ms = (_time.perf_counter() - started) * 1000.0

        return {
            "hypotheses": hypotheses,
            "best_option": best["terminal_option"] if best else opts[0],
            "best_score": best["score"] if best else 0.0,
            "horizon": depth,
            "beam_width": int(beam_width),
            "expansions": expansions,
            # `expansion_ms` is the search itself and is the figure the < 5 ms
            # budget refers to. `elapsed_ms` additionally includes the single
            # forward pass that scores the candidates, so it is dominated by the
            # model and is reported separately rather than conflated.
            "expansion_ms": expand_ms,
            "expansion_within_5ms": expand_ms < 5.0,
            "elapsed_ms": elapsed_ms,
            "source": source,
        }

    def _latent_option_values(
        self,
        state: Any,
        question: str,
        options: List[str],
        horizon: int,
    ) -> Optional[Dict[str, float]]:
        """Prospective value per option via the model's latent operator.

        Returns ``None`` when the model does not expose the required entry point,
        so the caller can fall back to calibrated option probabilities.
        """
        if not hasattr(self.model, "simulate_latent_rollout"):
            return None

        packer = self._engine_packer()
        with self._inference_context():
            packed = packer.pack(
                state=state,
                questions_and_options=[(question, list(options))],
                device=self.device,
            )
            if not self._is_packed_sequence(packed):
                return None
            details = self.model.forward_rhen(packed)[0]
            opts = self._fused_option_latents(details)
            if opts is None:
                return None
            z_init = opts.mean(dim=1)          # [B, D] pooled state latent

            out = self.model.simulate_latent_rollout(
                state_repr=z_init, option_reprs=opts[0], horizon=max(1, int(horizon))
            )
        values = out.get("prospective_values", None)
        if values is None:
            return None

        row = values[0] if values.ndim > 1 else values
        # Detach before converting to Python floats: these are inference-time
        # scores, and `float()` on a grad-tracking tensor warns (and would retain
        # the whole graph for a value we only ever read).
        row = row.detach().reshape(-1).tolist()
        return {opt: float(row[i]) for i, opt in enumerate(options) if i < len(row)}

    def _rhen_module(self) -> Any:
        """The model's Rhen decision module, looking through the checkpoint wrapper."""
        core = getattr(self.model, "_core_block", None)
        if core is None:
            core = getattr(self.model, "recurrent_core", None)
        return getattr(core, "rhen", None) if core is not None else None

    def _fused_option_latents(self, details: Dict[str, Any]) -> Optional[torch.Tensor]:
        """Fuse a branch's per-layer option latents into ``[B, K, D]`` (None if unavailable)."""
        opt_layers = details.get("opt_layers", None)
        if not opt_layers:
            return None
        rhen_mod = self._rhen_module()
        pointer_head = getattr(rhen_mod, "pointer_head", None)
        if pointer_head is None:
            return None
        return pointer_head.fuse_layers([o if o.ndim == 3 else o.unsqueeze(0) for o in opt_layers])

    def _latent_state_details(
        self, state: Any, root_question: Any, candidate_branches: Sequence[Union[str, int]]
    ) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, Any]]]:
        """One locked, gradient-free forward: ``(pooled state latent, branch details)``."""
        if not hasattr(self.model, "forward_rhen"):
            return None, None
        packer = self._engine_packer()
        with self._inference_context():
            packed = packer.pack(
                state=state,
                questions_and_options=[(str(root_question), [str(c) for c in candidate_branches])],
                device=self.device,
            )
            details = self.model.forward_rhen(packed)[0]
            opts = self._fused_option_latents(details)
            state_repr = opts.mean(dim=1) if opts is not None else None
        return state_repr, details

    def simulate_latent_outcomes(
        self,
        state: Any,
        question: str,
        options: List[str],
        horizon: int = 2,
    ) -> LatentRolloutResult:
        """
        Projects the calibrated ``Choice`` distribution forward over the horizon.

        This is a heuristic counterfactual projection, not a learned latent rollout:
        each option's calibrated probability is discounted per step. The result's
        ``source`` is ``"calibrated_choice_projection"`` to say so. Model errors propagate.
        """
        choice_res = self.choice(state, question, options)
        probs = choice_res.probabilities
        conf = choice_res.confidence

        prospective_values: Dict[str, float] = {}
        anticipated_trajectories: Dict[str, Any] = {}

        gamma = 0.95
        for opt in options:
            p = float(probs.get(opt, 0.0))
            val = 0.0
            traj = []
            for t in range(1, horizon + 1):
                discount = gamma ** (t - 1)
                step_val = p * (1.0 - (t - 1) / max(horizon * 2, 1)) + (conf / max(horizon, 1))
                val += discount * step_val
                traj.append({
                    "horizon_step": t,
                    "projected_value": round(p * discount, 4),
                    "confidence_decay": round(conf * (0.98 ** (t - 1)), 4),
                })
            prospective_values[opt] = round(val / max(sum(gamma ** (t - 1) for t in range(1, horizon + 1)), 1e-6), 4)
            anticipated_trajectories[opt] = traj

        if prospective_values:
            best_opt = max(prospective_values, key=lambda k: prospective_values[k])
            best_val = prospective_values[best_opt]
        else:
            best_opt = options[0] if options else ""
            best_val = 0.0

        state_summary = str(state)
        if len(state_summary) > 200:
            state_summary = state_summary[:197] + "..."

        return LatentRolloutResult(
            state_summary=state_summary,
            candidate_options=options,
            horizon=horizon,
            prospective_values=prospective_values,
            best_option=best_opt,
            best_value=best_val,
            anticipated_trajectories=anticipated_trajectories,
            source="calibrated_choice_projection",
        )

    def latent_search(
        self,
        state: Any,
        root_question: Any,
        candidate_branches: Sequence[Union[str, int]],
        beam_width: int = 3,
        max_depth: int = 3,
        transition_operator: Optional[Callable] = None,
        prospective_value_head: Optional[Callable] = None,
        prm_scorer: Optional[Callable] = None,
        conformal_alpha: float = 0.05,
        **kwargs: Any,
    ) -> LatentSearchResult:
        """
        Performs multi-step non-autoregressive latent beam search over decision branches.

        Extracts continuous state representations via model packing/forward passes or latent
        projections, expands candidates in pure latent space, scores step-wise Process Rewards (PRM),
        and computes a one-sided Gaussian lower bound on each value (see ``LatentSearchResult``).
        The model forward runs under the model lock, without autograd and in eval mode.
        """
        if isinstance(state, torch.Tensor):
            state_repr = state
        else:
            state_repr, _ = self._latent_state_details(state, root_question, candidate_branches)
        return self._latent_search_from_repr(
            state, root_question, candidate_branches, state_repr,
            beam_width=beam_width, max_depth=max_depth, transition_operator=transition_operator,
            prospective_value_head=prospective_value_head, prm_scorer=prm_scorer,
            conformal_alpha=conformal_alpha,
        )

    def _latent_search_from_repr(
        self,
        state: Any,
        root_question: Any,
        candidate_branches: Sequence[Union[str, int]],
        state_repr: Optional[torch.Tensor],
        beam_width: int = 3,
        max_depth: int = 3,
        transition_operator: Optional[Callable] = None,
        prospective_value_head: Optional[Callable] = None,
        prm_scorer: Optional[Callable] = None,
        conformal_alpha: float = 0.05,
    ) -> LatentSearchResult:
        """Run the latent beam search from an already computed state latent."""
        if state_repr is None:
            # No latent for this state: use a deterministic pseudo-latent (sha256 seed).
            g = torch.Generator(device="cpu").manual_seed(_stable_seed("state", str(state), str(root_question)))
            state_repr = torch.randn(128, generator=g, dtype=torch.float32).to(self.device)

        # Transition, value and PRM come only from the caller's callables. Without
        # them, LatentSearchEngine applies its explicit heuristics and reports
        # source == "heuristic". No model-backed closures are substituted.
        engine = self._new_latent_search_engine(
            transition_operator=transition_operator,
            prospective_value_head=prospective_value_head,
            beam_width=beam_width,
            max_depth=max_depth,
            prm_scorer=prm_scorer,
            conformal_alpha=conformal_alpha,
        )
        return engine.search(
            state_repr=state_repr,
            candidate_options=candidate_branches,
            beam_width=beam_width,
            max_depth=max_depth,
        )
