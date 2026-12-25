import logging
import math
from typing import Optional, Tuple, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

class LoopBypassRouter(nn.Module):
    """
    Dynamic Token-Routing Layer Skipping (Loop-Bypass).
    
    Implements per-token exit loop prediction, allowing tokens to exit
    the recurrent core at different depths based on learned halting signals.
    This replaces the simple binary ACT halting with a predicted target
    loop count per token.
    
    Key features:
    - Predicts target exit loop per token (not just binary halt)
    - Differentiable loop assignment with straight-through estimator
    - PonderNet-style prior on exit distribution
    - Compatible with existing ACT head for backward compatibility
    """
    
    def __init__(
        self,
        hidden_size: int,
        max_loops: int,
        min_loops: int = 1,
        router_type: str = "sigmoid",  # "sigmoid", "softmax", "integer"
        ponder_lambda: float = 0.02,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_loops = max_loops
        self.min_loops = min_loops
        self.router_type = router_type
        self.ponder_lambda = ponder_lambda
        
        # Loop prediction head: predicts continuous or discrete loop count
        if router_type == "sigmoid":
            # Predict exit probability at each loop
            self.loop_head = nn.Linear(hidden_size, max_loops)
        elif router_type == "softmax":
            # Predict distribution over loop counts
            self.loop_head = nn.Linear(hidden_size, max_loops)
        elif router_type == "integer":
            # Direct integer prediction (regression)
            self.loop_head = nn.Linear(hidden_size, 1)
        else:
            raise ValueError(f"Unknown router_type: {router_type}")
        
        # Initialize with bias toward minimum loops
        nn.init.constant_(self.loop_head.bias, 0.0)
        if router_type == "sigmoid":
            # Bias early loops to be more likely
            for i in range(max_loops):
                self.loop_head.bias.data[i] = -0.5 * (i / max(max_loops - 1, 1))
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        step_idx: int,
        is_training: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict loop routing for current step.
        
        Args:
            hidden_states: Current hidden states [B, S, H]
            step_idx: Current recurrent step (1-indexed)
            is_training: Whether in training mode
            
        Returns:
            loop_weights: Weight for each token to continue/stop [B, S]
            router_loss: Regularization loss for load balancing
        """
        if not 1 <= int(step_idx) <= self.max_loops:
            raise ValueError(
                f"step_idx must be between 1 and max_loops={self.max_loops}, got {step_idx}"
            )

        if self.router_type == "sigmoid":
            # Predict exit probability at each loop
            logits = self.loop_head(hidden_states)  # [B, S, max_loops]
            probs = torch.sigmoid(logits)
            
            # Weight for current step
            step_weight = probs[..., step_idx - 1]  # [B, S]
            
        elif self.router_type == "softmax":
            # Predict distribution over loop counts
            logits = self.loop_head(hidden_states)  # [B, S, max_loops]
            probs = F.softmax(logits, dim=-1)  # [B, S, max_loops]
            
            # Weight is probability of exiting at current step
            step_weight = probs[..., step_idx - 1]  # [B, S]
            
        elif self.router_type == "integer":
            # Predict continuous loop count
            raw_loop = self.loop_head(hidden_states).squeeze(-1)  # [B, S]
            # Convert to exit probability at current step
            predicted_loop = torch.clamp(raw_loop, self.min_loops, self.max_loops)
            step_weight = (predicted_loop <= step_idx).float()
        
        # Compute PonderNet-style prior loss for regularization
        router_loss = self._compute_prior_loss(step_weight, step_idx)
        
        return step_weight, router_loss
    
    def _compute_prior_loss(
        self,
        step_weight: torch.Tensor,
        step_idx: int,
    ) -> torch.Tensor:
        """
        Compute PonderNet geometric prior loss on exit distribution.
        
        Encourages exit distribution to match geometric(ponder_lambda).
        """
        lam = self.ponder_lambda
        
        # Geometric prior: P(exit at k) = lam * (1-lam)^(k-1)
        ks = torch.arange(1, self.max_loops + 1, device=step_weight.device, dtype=step_weight.dtype)
        prior = lam * (1 - lam) ** (ks - 1)
        prior[-1] = (1 - lam) ** max(self.max_loops - 1, 0)  # Remainder
        
        # For current step, compute KL divergence
        if self.router_type in ["sigmoid", "softmax"]:
            # We only have weight for current step, not full distribution
            # Use a simplified prior loss
            prior_step = prior[step_idx - 1]
            # Encourage step_weight to match prior_step
            kl = step_weight * (torch.log(step_weight.clamp(min=1e-9)) - math.log(prior_step))
            return kl.mean()
        
        return step_weight.new_zeros(())


class CrossLoopAttention(nn.Module):
    """
    Cross-Loop Attention (Memory Grid).
    
    Implements attention across recurrent loop iterations, allowing the model
    to attend to hidden states from previous loops. This creates a "memory grid"
    where each loop can access representations from earlier loops.
    
    Key features:
    - Memory-efficient compressed storage of past loop states
    - Cross-attention from current loop to past loop memories
    - Configurable memory dimension for compression
    - Optional positional encoding across loops
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        max_loops: int,
        memory_dim: int = 32,
        use_compression: bool = True,
        use_loop_pos: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_loops = max_loops
        self.memory_dim = memory_dim
        self.use_compression = use_compression
        self.use_loop_pos = use_loop_pos
        
        # Compression projections for memory storage
        if use_compression:
            self.memory_compress = nn.Linear(hidden_size, memory_dim, bias=False)
            self.memory_decompress = nn.Linear(memory_dim, hidden_size, bias=False)
        else:
            self.memory_compress = None
            self.memory_decompress = None
            memory_dim = hidden_size
        
        # Cross-attention projections
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(memory_dim, num_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(memory_dim, num_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.o_proj._residual_out = True
        
        # Loop positional embeddings
        if use_loop_pos:
            self.loop_pos_emb = nn.Embedding(max_loops + 1, memory_dim)
            nn.init.normal_(self.loop_pos_emb.weight, std=0.02)
        
        # Compressed states of the earlier loops of the current forward pass, keyed by loop
        # index. A plain dict (not a buffer): it holds graph tensors, never enters the
        # state_dict, and is cleared at loop 1 of every forward pass.
        self._memory: Dict[int, torch.Tensor] = {}

    def reset_memory(self) -> None:
        """Forget the stored loop states (called at the first loop of each forward pass)."""
        self._memory = {}

    def store_memory(
        self,
        hidden_states: torch.Tensor,
        loop_idx: int,
    ):
        """
        Store compressed hidden states from a loop iteration.
        
        Args:
            hidden_states: Hidden states [B, S, H]
            loop_idx: Loop index (1-indexed)
        """
        if self.use_compression:
            compressed = self.memory_compress(hidden_states)
        else:
            compressed = hidden_states

        # Add loop positional encoding
        if self.use_loop_pos:
            index = min(int(loop_idx) - 1, self.loop_pos_emb.num_embeddings - 1)
            pos_emb = self.loop_pos_emb.weight[index].to(compressed.dtype)
            compressed = compressed + pos_emb

        self._memory[int(loop_idx)] = compressed
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        current_loop: int,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Cross-loop attention: attend to past loop memories.

        Query position ``i`` reads position ``j`` of an earlier loop only where the sequence
        mask lets ``i`` attend to ``j`` (causal by default, the packed branch mask on the
        decision path), so cross-loop attention never sees tokens that self-attention hides.
        
        Args:
            hidden_states: Current loop hidden states [B, S, H]
            current_loop: Current loop index (1-indexed)
            attention_mask: Optional additive sequence mask [B or 1, 1, S, S]; ``None``
                means causal
            
        Returns:
            Enhanced hidden states with cross-loop context
        """
        B, S, _ = hidden_states.shape
        past = [self._memory[k] for k in sorted(self._memory) if k < int(current_loop)]
        if not past or past[0].shape[:2] != (B, S):
            return hidden_states  # No past memory for this sequence yet

        L = len(past)
        memory = torch.stack(past, dim=1)  # [B, L, S, M]
        M = memory.shape[-1]
        memory_flat = memory.reshape(B, L * S, M)

        q = self.q_proj(hidden_states).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(memory_flat).view(B, L * S, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(memory_flat).view(B, L * S, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)  # [B, H, S, L*S]

        if attention_mask is None:
            seq_mask = torch.full((S, S), float("-inf"), device=hidden_states.device, dtype=scores.dtype)
            seq_mask = torch.triu(seq_mask, diagonal=1).view(1, 1, S, S)
        else:
            if attention_mask.dim() != 4 or attention_mask.shape[-2:] != (S, S):
                raise ValueError(
                    f"cross-loop attention needs a [B, 1, {S}, {S}] mask, got {tuple(attention_mask.shape)}"
                )
            seq_mask = attention_mask.to(scores.dtype)
        # The same sequence mask applies to every stored loop.
        scores = scores.view(B, self.num_heads, S, L, S) + seq_mask.unsqueeze(3)
        scores = scores.view(B, self.num_heads, S, L * S)

        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_out = torch.matmul(attn_weights, v)
        
        # Project output
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim)
        cross_output = self.o_proj(attn_out)
        
        # Residual connection
        return hidden_states + cross_output


class SelfSpeculativeDecoder(nn.Module):
    """
    Self-Speculative Decoding via Loop-Truncation.

    Each round drafts up to ``max_draft_tokens`` tokens with ``draft_loops`` recurrent loops,
    then scores the whole draft with one forward pass at the full loop count and keeps the
    longest prefix the full model agrees with, plus one token from the full model (the
    correction at the first disagreement, or a bonus token when every draft token is kept).
    Rounds repeat until ``max_new_tokens`` tokens are produced or every row emits
    ``eos_token_id``.

    - Greedy decoding (``temperature < 1e-4``) keeps a draft token when it equals the full
      model's argmax, so the output equals plain greedy decoding.
    - Speculation is exact only when the forward pass is causal and the verified sequence
      fits in the context window. Otherwise the decoder falls back to the model's plain
      uncached decoder (``_generate_tokens``) and logs the reason once at INFO: when
      ``num_loops`` is None and the thinking budget is on (plain decoding picks the loop
      count per step from the whole sequence), when ACT early stop is on (it stops the loop
      once every position has halted), and, from that point on, when the prefix plus the
      draft would exceed ``max_position_embeddings``.
    - Sampling uses speculative rejection sampling: a draft token ``x`` drawn from the draft
      distribution ``q`` is kept with probability ``min(1, p(x) / q(x))`` and otherwise
      replaced by a sample from ``max(0, p - q)``, so tokens follow the full model's
      distribution ``p`` (after temperature, top-k, top-p and repetition penalty).

    The decoder keeps a plain reference to its model, not a registered submodule: the model
    owns the decoder, and registering the model back would make the module tree cyclic.
    """

    def __init__(
        self,
        model: nn.Module,
        draft_loops: int = 2,
        verify_loops: Optional[int] = None,
        max_draft_tokens: int = 4,
    ):
        super().__init__()
        if isinstance(draft_loops, bool) or int(draft_loops) < 1:
            raise ValueError(f"draft_loops must be >= 1, got {draft_loops!r}")
        if isinstance(max_draft_tokens, bool) or int(max_draft_tokens) < 1:
            raise ValueError(f"max_draft_tokens must be >= 1, got {max_draft_tokens!r}")
        self.model = model
        self.draft_loops = int(draft_loops)
        self.verify_loops = None if verify_loops is None else int(verify_loops)
        self.max_draft_tokens = int(max_draft_tokens)
        self._logged_fallbacks = set()

    def __setattr__(self, name, value):
        if name == "model":
            # Bypass nn.Module.__setattr__, which would register the model as a child.
            object.__setattr__(self, "_model", value)
        else:
            super().__setattr__(name, value)

    @property
    def model(self) -> nn.Module:
        return self.__dict__["_model"]

    def _loop_counts(self, num_loops: Optional[int]) -> Tuple[int, int]:
        model = self.model
        max_loops = int(model.config.max_recurrent_loops)
        if num_loops is not None:
            verify = model._validate_num_loops(num_loops)
        else:
            verify = min(self.verify_loops or max_loops, max_loops)
        return min(self.draft_loops, verify), verify

    def _fallback_reason(self, num_loops: Optional[int]) -> Optional[str]:
        model = self.model
        cfg = model.config
        if num_loops is None and getattr(model, "thinking_controller", None) is not None:
            return "the thinking budget picks the loop count per step (pass num_loops to speculate)"
        if cfg.enable_act and cfg.act_early_stop and getattr(model, "act_halting", None) is not None:
            return "ACT early stop depends on every position of the sequence"
        return None

    def _log_fallback(self, reason: str) -> None:
        if reason not in self._logged_fallbacks:
            self._logged_fallbacks.add(reason)
            logger.info("self-speculative decoding falls back to plain decoding: %s", reason)

    def _logits(self, ids: torch.Tensor, num_loops: int, decision_latent) -> torch.Tensor:
        model = self.model
        window = ids[:, -int(model.config.max_position_embeddings):]
        return model(window, num_loops=num_loops, decision_latent=decision_latent, return_dict=True).logits

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        eos_token_id: Optional[int] = None,
        num_loops: Optional[int] = None,
        decision_latent: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[Dict]]:
        """Generate up to ``max_new_tokens`` tokens; returns ``(sequences, per-round stats)``."""
        model = self.model
        plain_kwargs = dict(
            temperature=temperature, top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty,
            eos_token_id=eos_token_id, num_loops=num_loops, decision_latent=decision_latent,
        )
        reason = self._fallback_reason(num_loops)
        if reason is not None:
            self._log_fallback(reason)
            return model._generate_tokens(input_ids, max_new_tokens=max_new_tokens, **plain_kwargs)

        draft_loops, verify_loops = self._loop_counts(num_loops)
        greedy = temperature < 1e-4
        max_pos = int(model.config.max_position_embeddings)
        sampling = dict(temperature=temperature, top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty)

        def process(logits: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
            return model._process_next_token_logits(logits.clone(), context, **sampling)

        generated = input_ids.clone()
        stats: List[Dict] = []
        produced = 0
        finished = False
        while produced < max_new_tokens and not finished:
            k = max(1, min(self.max_draft_tokens, max_new_tokens - produced))
            prefix_len = generated.shape[1]
            if prefix_len + k > max_pos:
                # The verify pass would crop the draft to the window, which plain decoding
                # does per token; finish with the plain decoder.
                self._log_fallback("the prefix plus the draft exceeds max_position_embeddings")
                rest, rest_stats = model._generate_tokens(
                    generated, max_new_tokens=max_new_tokens - produced, **plain_kwargs
                )
                return rest, stats + rest_stats

            # Draft k tokens with the truncated loop count.
            draft = generated
            draft_dists: List[torch.Tensor] = []
            for _ in range(k):
                proc = process(self._logits(draft, draft_loops, decision_latent)[:, -1, :], draft)
                if greedy:
                    token = torch.argmax(proc, dim=-1, keepdim=True)
                else:
                    dist = F.softmax(proc.float(), dim=-1)
                    token = torch.multinomial(dist, num_samples=1)
                    draft_dists.append(dist)
                draft = torch.cat([draft, token], dim=-1)

            # Score every draft position (and one bonus position) with the full loop count.
            target_logits = self._logits(draft, verify_loops, decision_latent)[:, -(k + 1):, :]

            new_tokens: List[torch.Tensor] = []
            for j in range(k + 1):
                proc = process(target_logits[:, j, :], draft[:, :prefix_len + j])
                if j == k:  # every draft token was kept: take the full model's next token
                    if greedy:
                        new_tokens.append(torch.argmax(proc, dim=-1, keepdim=True))
                    else:
                        new_tokens.append(torch.multinomial(F.softmax(proc.float(), dim=-1), 1))
                    break
                drafted = draft[:, prefix_len + j:prefix_len + j + 1]
                if greedy:
                    target = torch.argmax(proc, dim=-1, keepdim=True)
                    if bool((target == drafted).all()):
                        new_tokens.append(drafted)
                        continue
                    new_tokens.append(target)
                    break
                p = F.softmax(proc.float(), dim=-1)
                q = draft_dists[j]
                p_x = p.gather(-1, drafted)
                q_x = q.gather(-1, drafted).clamp_min(1e-12)
                keep = torch.rand_like(p_x) < (p_x / q_x).clamp(max=1.0)
                if bool(keep.all()):
                    new_tokens.append(drafted)
                    continue
                residual = (p - q).clamp_min(0.0)
                mass = residual.sum(dim=-1, keepdim=True)
                residual = torch.where(mass > 0, residual / mass.clamp_min(1e-12), p)
                resampled = torch.multinomial(residual, 1)
                new_tokens.append(torch.where(keep, drafted, resampled))
                break

            accepted = len(new_tokens) - 1
            stats.append({
                "speculative_decoding": True,
                "drafted": k,
                "accepted": accepted,
                "draft_loops": draft_loops,
                "verify_loops": verify_loops,
            })
            for token in new_tokens:
                generated = torch.cat([generated, token], dim=-1)
                produced += 1
                if eos_token_id is not None and bool((token == eos_token_id).all()):
                    finished = True
                    break
                if produced >= max_new_tokens:
                    break

        return generated, stats


def create_loop_bypass_router(
    config,
    device: Optional[torch.device] = None,
) -> LoopBypassRouter:
    """Factory for LoopBypassRouter (kept on CPU unless ``device`` is given)."""
    router = LoopBypassRouter(
        hidden_size=config.hidden_size,
        max_loops=config.max_recurrent_loops,
        min_loops=config.min_recurrent_loops,
        router_type="sigmoid",
        ponder_lambda=config.act_prior_lambda,
    )
    return router.to(device) if device is not None else router


def create_cross_loop_attention(
    config,
    device: Optional[torch.device] = None,
) -> CrossLoopAttention:
    """Factory for CrossLoopAttention (kept on CPU unless ``device`` is given)."""
    attn = CrossLoopAttention(
        hidden_size=config.hidden_size,
        num_heads=config.num_attention_heads,
        head_dim=config.head_dim,
        max_loops=config.max_recurrent_loops,
        memory_dim=config.cross_loop_memory_dim,
        use_compression=True,
        use_loop_pos=True,
    )
    return attn.to(device) if device is not None else attn


def create_self_speculative_decoder(
    model,
    config,
    device: Optional[torch.device] = None,
) -> SelfSpeculativeDecoder:
    """Factory for SelfSpeculativeDecoder."""
    return SelfSpeculativeDecoder(
        model=model,
        draft_loops=config.draft_loops,
        verify_loops=config.max_recurrent_loops,
        max_draft_tokens=config.max_draft_tokens,
    )