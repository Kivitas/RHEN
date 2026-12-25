"""System Two latent beam search engine.

Split out of :mod:`rhen.rhen`, which still re-exports :class:`LatentSearchEngine`.
"""

import logging
import math
import statistics
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .primitives import LatentSearchResult, _stable_seed

# Kept on the historical logger name so existing log filters keep matching.
logger = logging.getLogger("rhen.rhen")


class LatentSearchEngine(torch.nn.Module):
    """
    Rhen System Two Latent Tree & Beam Search Engine.

    Performs multi-step non-autoregressive beam search directly in continuous latent space:
    At depth d, expands candidates z_{d+1} = T_theta(z_d, a), evaluates prospective value V(z_{d+1})
    and epistemic variance U(z_{d+1}). Prunes to top beam_width trajectories at each depth.
    Integrates step-wise Process Reward (PRM) scoring and a one-sided Gaussian
    lower bound ``V - z_{1-alpha} * sqrt(Var)`` (kept under the name
    ``conformal_bound``; it is not a conformal guarantee).
    """

    def __init__(
        self,
        state_repr: Optional[Any] = None,
        candidate_options: Optional[Sequence[Union[str, int]]] = None,
        transition_operator: Optional[Callable] = None,
        prospective_value_head: Optional[Callable] = None,
        beam_width: int = 3,
        max_depth: int = 3,
        prm_scorer: Optional[Callable] = None,
        conformal_alpha: float = 0.05,
    ) -> None:
        super().__init__()
        self.transition_operator = transition_operator
        self.prospective_value_head = prospective_value_head
        self.beam_width = int(beam_width)
        self.max_depth = int(max_depth)
        self.prm_scorer = prm_scorer
        self.conformal_alpha = float(conformal_alpha)

        self._action_embeds: Dict[str, torch.Tensor] = {}
        self._stored_state_repr = state_repr
        self._stored_candidate_options = candidate_options
        # Callback bookkeeping for the current search (reset by search()).
        self._callback_ok = 0
        self._callback_fallbacks = 0

    def _get_action_tensor(self, action: Union[str, int], d_model: int, device: torch.device) -> torch.Tensor:
        act_key = str(action)
        if act_key not in self._action_embeds or self._action_embeds[act_key].shape[-1] != d_model:
            g = torch.Generator(device="cpu").manual_seed(_stable_seed("action", act_key))
            vec = torch.randn(d_model, generator=g, dtype=torch.float32).to(device)
            vec = vec / (torch.linalg.vector_norm(vec) + 1e-8)
            self._action_embeds[act_key] = vec
        return self._action_embeds[act_key]

    def _default_transition(self, z: torch.Tensor, action: Union[str, int]) -> torch.Tensor:
        """Fallback latent transition z_{d+1} = T(z_d, a)."""
        d_model = z.shape[-1]
        act_vec = self._get_action_tensor(action, d_model, z.device)
        if z.ndim == 1:
            z_next = z + 0.1 * act_vec
        else:
            z_next = z + 0.1 * act_vec.unsqueeze(0)
        norm = torch.linalg.vector_norm(z_next, dim=-1, keepdim=True) + 1e-8
        return z_next / norm

    def _callback_failed(self, name: str, exc: BaseException) -> None:
        """Count a user-callback failure and log it; the caller uses the heuristic."""
        self._callback_fallbacks += 1
        logger.warning(
            "LatentSearchEngine: %s raised %s (%s); using the explicit heuristic for this call.",
            name, type(exc).__name__, exc,
        )

    def _step_transition(
        self,
        z: torch.Tensor,
        action: Union[str, int],
        transition_op: Optional[Callable],
    ) -> torch.Tensor:
        if transition_op is None:
            return self._default_transition(z, action)
        try:
            res = transition_op(z, action)
            if isinstance(res, torch.Tensor):
                out = res
            elif isinstance(res, (list, tuple)):
                out = torch.as_tensor(res, dtype=torch.float32, device=z.device)
            else:
                raise TypeError(f"transition_operator returned {type(res).__name__}")
        except Exception as exc:
            self._callback_failed("transition_operator", exc)
            return self._default_transition(z, action)
        self._callback_ok += 1
        return out

    def _evaluate_value_and_variance(
        self,
        z: torch.Tensor,
        value_head: Optional[Callable],
    ) -> Tuple[float, float]:
        """Evaluates prospective value V(z_{d+1}) and epistemic variance U(z_{d+1})."""
        if value_head is not None:
            try:
                val_out = value_head(z)
                if isinstance(val_out, tuple) and len(val_out) >= 2:
                    out = (float(val_out[0]), max(float(val_out[1]), 0.0))
                elif isinstance(val_out, torch.Tensor):
                    v = float(val_out.mean().item())
                    u = float(val_out.var().item()) if val_out.numel() > 1 else 0.01
                    out = (v, max(u, 0.0))
                elif isinstance(val_out, (int, float)):
                    out = (float(val_out), 0.01)
                else:
                    raise TypeError(f"prospective_value_head returned {type(val_out).__name__}")
            except Exception as exc:
                self._callback_failed("prospective_value_head", exc)
            else:
                self._callback_ok += 1
                return out

        z_flat = z.detach().reshape(-1)
        mean_val = float(torch.tanh(z_flat.mean()).item())
        var_val = float(torch.var(z_flat).item()) if z_flat.numel() > 1 else 0.01
        return mean_val, max(var_val, 1e-4)

    def _evaluate_prm_reward(
        self,
        z_curr: torch.Tensor,
        action: Union[str, int],
        z_next: torch.Tensor,
        val_next: float,
        prm_scorer: Optional[Callable],
    ) -> float:
        """Step-wise Process Reward Model (PRM) scoring."""
        if prm_scorer is not None:
            try:
                r = prm_scorer(z_curr, action, z_next)
                if isinstance(r, (int, float)):
                    out = float(r)
                elif isinstance(r, torch.Tensor):
                    out = float(r.mean().item())
                else:
                    raise TypeError(f"prm_scorer returned {type(r).__name__}")
            except Exception as exc:
                self._callback_failed("prm_scorer", exc)
            else:
                self._callback_ok += 1
                return out
        z_c_flat = z_curr.detach().reshape(-1)
        val_curr = float(torch.tanh(z_c_flat.mean()).item())
        return val_next - val_curr

    def search(
        self,
        state_repr: Any = None,
        candidate_options: Optional[Sequence[Union[str, int]]] = None,
        transition_operator: Optional[Callable] = None,
        prospective_value_head: Optional[Callable] = None,
        beam_width: Optional[int] = None,
        max_depth: Optional[int] = None,
        prm_scorer: Optional[Callable] = None,
        conformal_alpha: Optional[float] = None,
    ) -> LatentSearchResult:
        """Executes multi-step non-autoregressive latent beam search."""
        s_repr = state_repr if state_repr is not None else self._stored_state_repr
        c_opts = candidate_options if candidate_options is not None else self._stored_candidate_options

        if s_repr is None:
            raise ValueError("LatentSearchEngine.search needs a state_repr (none passed or stored)")
        if not c_opts:
            raise ValueError("LatentSearchEngine.search needs candidate_options (none passed or stored)")

        if isinstance(s_repr, torch.Tensor):
            z_init = s_repr
        elif isinstance(s_repr, (list, tuple)):
            z_init = torch.tensor(s_repr, dtype=torch.float32)
        else:
            # A text state has no latent encoding here: map it to a deterministic pseudo-latent.
            g = torch.Generator(device="cpu").manual_seed(_stable_seed("state", str(s_repr)))
            z_init = torch.randn(128, generator=g, dtype=torch.float32)

        options = [str(o) for o in c_opts]
        trans_op = transition_operator or self.transition_operator
        val_head = prospective_value_head or self.prospective_value_head
        prm = prm_scorer or self.prm_scorer
        user_supplied = any(f is not None for f in (trans_op, val_head, prm))
        self._callback_ok = 0
        self._callback_fallbacks = 0
        b_width = max(1, int(beam_width if beam_width is not None else self.beam_width))
        m_depth = max(1, int(max_depth if max_depth is not None else self.max_depth))
        c_alpha = float(conformal_alpha if conformal_alpha is not None else self.conformal_alpha)
        if not (0.0 < c_alpha < 1.0):
            raise ValueError(f"conformal_alpha must be in (0, 1), got {c_alpha!r}")

        # One-sided Gaussian lower bound V - z_{1-alpha} * sqrt(Var): the value head's
        # variance is treated as Gaussian. This is not a conformal guarantee (nothing is
        # calibrated here); the name is kept for compatibility.
        q_conformal = statistics.NormalDist().inv_cdf(1.0 - c_alpha)

        init_val, init_var = self._evaluate_value_and_variance(z_init, val_head)
        init_conf_bound = init_val - q_conformal * math.sqrt(init_var)

        beam: List[Dict[str, Any]] = [
            {
                "state": z_init,
                "trajectory": [z_init.detach().cpu().numpy().tolist() if isinstance(z_init, torch.Tensor) else list(z_init)],
                "action_sequence": [],
                "step_rewards": [],
                "cum_reward": 0.0,
                "prospective_value": init_val,
                "epistemic_variance": init_var,
                "conformal_bound": init_conf_bound,
                "total_score": init_conf_bound,
            }
        ]

        nodes_tree: List[Dict[str, Any]] = []
        gamma = 0.95

        for depth in range(1, m_depth + 1):
            candidates: List[Dict[str, Any]] = []
            for hyp in beam:
                z_curr = hyp["state"]
                if not isinstance(z_curr, torch.Tensor):
                    z_curr = torch.tensor(z_curr, dtype=torch.float32)

                for act in options:
                    z_next = self._step_transition(z_curr, act, trans_op)
                    val_next, var_next = self._evaluate_value_and_variance(z_next, val_head)
                    prm_r = self._evaluate_prm_reward(z_curr, act, z_next, val_next, prm)
                    cum_r = hyp["cum_reward"] + (gamma ** (depth - 1)) * prm_r

                    conf_bound = val_next - q_conformal * math.sqrt(var_next)
                    score = cum_r + (gamma ** depth) * val_next - 0.1 * var_next

                    z_list = z_next.detach().cpu().numpy().tolist() if isinstance(z_next, torch.Tensor) else list(z_next)
                    new_hyp = {
                        "state": z_next,
                        "trajectory": hyp["trajectory"] + [z_list],
                        "action_sequence": hyp["action_sequence"] + [act],
                        "step_rewards": hyp["step_rewards"] + [float(prm_r)],
                        "cum_reward": cum_r,
                        "prospective_value": float(val_next),
                        "epistemic_variance": float(var_next),
                        "conformal_bound": float(conf_bound),
                        "total_score": float(score),
                    }
                    candidates.append(new_hyp)
                    nodes_tree.append({
                        "depth": depth,
                        "parent_actions": hyp["action_sequence"],
                        "action": act,
                        "prospective_value": float(val_next),
                        "epistemic_variance": float(var_next),
                        "conformal_bound": float(conf_bound),
                        "step_reward": float(prm_r),
                        "score": float(score),
                    })

            if not candidates:
                break

            candidates.sort(key=lambda h: h["total_score"], reverse=True)
            beam = candidates[:b_width]

        best_hyp = beam[0] if beam else {
            "trajectory": [z_init.detach().cpu().numpy().tolist() if isinstance(z_init, torch.Tensor) else list(z_init)],
            "action_sequence": [],
            "prospective_value": init_val,
            "step_rewards": [],
            "conformal_bound": init_conf_bound,
            "epistemic_variance": init_var,
        }

        search_tree_dict = {
            "depth": m_depth,
            "beam_width": b_width,
            "total_expansions": len(nodes_tree),
            "nodes": nodes_tree,
            "best_trajectory_actions": best_hyp["action_sequence"],
            "best_prospective_value": float(best_hyp["prospective_value"]),
            "conformal_alpha": c_alpha,
        }

        return LatentSearchResult(
            best_trajectory=best_hyp["trajectory"],
            best_action_sequence=best_hyp["action_sequence"],
            prospective_value=float(best_hyp["prospective_value"]),
            step_rewards=[float(r) for r in best_hyp["step_rewards"]],
            search_tree=search_tree_dict,
            conformal_bound=float(best_hyp.get("conformal_bound", 0.0)),
            epistemic_variance=float(best_hyp.get("epistemic_variance", 0.0)),
            fallbacks=self._callback_fallbacks,
            source=self._search_source(user_supplied),
        )

    def _search_source(self, user_supplied: bool) -> str:
        """Provenance of the scores used by the last search (see LatentSearchResult)."""
        if not user_supplied:
            return "heuristic"
        if self._callback_fallbacks == 0:
            return "callable"
        if self._callback_ok == 0:
            return "heuristic"
        return "mixed"

    def forward(
        self,
        state_repr: Any = None,
        candidate_options: Optional[Sequence[Union[str, int]]] = None,
        transition_operator: Optional[Callable] = None,
        prospective_value_head: Optional[Callable] = None,
        beam_width: Optional[int] = None,
        max_depth: Optional[int] = None,
        prm_scorer: Optional[Callable] = None,
        conformal_alpha: Optional[float] = None,
    ) -> LatentSearchResult:
        return self.search(
            state_repr=state_repr,
            candidate_options=candidate_options,
            transition_operator=transition_operator,
            prospective_value_head=prospective_value_head,
            beam_width=beam_width,
            max_depth=max_depth,
            prm_scorer=prm_scorer,
            conformal_alpha=conformal_alpha,
        )
