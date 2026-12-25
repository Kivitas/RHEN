import torch
import torch.nn as nn
from typing import Optional, Tuple
import warnings

# Imported at module level: rhen.model imports this module lazily (in TransformerLayer), and
# rhen.optim exports QuantizedMultiLatentAttention lazily, so there is no import cycle.
from rhen.model import MultiLatentAttention

class QuantizedKVCache(nn.Module):
    """
    FP8/INT8 Quantized KV Cache for Multi-Latent Attention (MLA).
    
    Implements efficient quantization/dequantization of key-value caches
    for inference with reduced memory footprint. Supports FP8 (e4m3fn) 
    and INT8 quantization with per-tensor scaling.
    
    Features:
    - Per-tensor scale factors for better precision
    - On-the-fly dequantization during attention computation
    - Compatible with MLA latent KV format
    - Automatic fallback for CPU environments
    """
    
    def __init__(
        self,
        kv_lora_rank: int,
        num_heads: int,
        head_dim: int,
        quant_dtype: str = "fp8",  # "fp8" or "int8"
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.kv_lora_rank = kv_lora_rank
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.quant_dtype = quant_dtype
        self.device = device if device is not None else torch.device("cpu")
        
        # Scale factors for quantization (one per tensor)
        self.register_buffer("k_scale", torch.tensor(1.0, device=self.device))
        self.register_buffer("v_scale", torch.tensor(1.0, device=self.device))
        
        # Check quantization support
        # int8 tensors and float8_e4m3fn casts both work on CPU; only a torch without the
        # float8 dtype lacks fp8.
        self.fp8_supported = hasattr(torch, 'float8_e4m3fn')
        self.int8_supported = True
        
        if quant_dtype == "fp8" and not self.fp8_supported:
            warnings.warn(
                "FP8 quantization not supported on this device. "
                "Falling back to INT8 or FP16."
            )
            self.quant_dtype = "int8" if self.int8_supported else "fp16"
        elif quant_dtype == "int8" and not self.int8_supported:
            warnings.warn(
                "INT8 quantization not supported on this device. "
                "Falling back to FP16."
            )
            self.quant_dtype = "fp16"
    
    def quantize(self, x: torch.Tensor, scale: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize a tensor to the target dtype with per-tensor scaling.
        
        Args:
            x: Input tensor to quantize
            scale: Scale factor for quantization
            
        Returns:
            quantized: Quantized tensor
            scale: Updated scale factor
        """
        if self.quant_dtype == "fp8" and self.fp8_supported:
            # FP8 E4M3 quantization
            max_val = x.abs().max()
            scale = max_val / 448.0  # FP8 E4M3 max representable value ~448
            scale = scale.clamp(min=1e-8)
            
            quantized = (x / scale).to(torch.float8_e4m3fn)
            return quantized, scale
            
        elif self.quant_dtype == "int8" and self.int8_supported:
            # INT8 dynamic quantization
            max_val = x.abs().max()
            scale = max_val / 127.0
            scale = scale.clamp(min=1e-8)
            
            quantized = torch.round(x / scale).clamp(-128, 127).to(torch.int8)
            return quantized, scale
            
        else:
            # No quantization, return original
            return x, torch.tensor(1.0, device=x.device, dtype=x.dtype)
    
    def dequantize(
        self, 
        quantized: torch.Tensor, 
        scale: torch.Tensor, 
        target_dtype: torch.dtype = torch.bfloat16
    ) -> torch.Tensor:
        """
        Dequantize a tensor back to the target dtype.
        
        Args:
            quantized: Quantized tensor
            scale: Scale factor used during quantization
            target_dtype: Target dtype for dequantization
            
        Returns:
            Dequantized tensor in target_dtype
        """
        if self.quant_dtype == "fp8" and self.fp8_supported:
            return (quantized.to(target_dtype) * scale).to(target_dtype)
        elif self.quant_dtype == "int8" and self.int8_supported:
            return (quantized.to(target_dtype) * scale).to(target_dtype)
        else:
            return quantized.to(target_dtype)
    
    def quantize_kv_cache(
        self, 
        k: torch.Tensor, 
        v: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        """
        Quantize key and value cache tensors.
        
        Args:
            k: Key tensor [B, H, S, D]
            v: Value tensor [B, H, S, D]
            
        Returns:
            quantized_cache: Tuple of (quantized_k, quantized_v)
            scales: Tuple of (k_scale, v_scale)
        """
        # Per-head channel-wise scaling along trailing dimensions
        max_val = 448.0 if self.quant_dtype == "fp8" else 127.0
        if k.dim() >= 3:
            k_scale = k.abs().amax(dim=(-2, -1), keepdim=True) / max_val
            v_scale = v.abs().amax(dim=(-2, -1), keepdim=True) / max_val
        else:
            k_scale = k.abs().max() / max_val
            v_scale = v.abs().max() / max_val

        k_scale = k_scale.clamp(min=1e-8)
        v_scale = v_scale.clamp(min=1e-8)
        
        if self.quant_dtype == "fp8" and self.fp8_supported:
            quantized_k = (k / k_scale).to(torch.float8_e4m3fn)
            quantized_v = (v / v_scale).to(torch.float8_e4m3fn)
        elif self.quant_dtype == "int8" and self.int8_supported:
            quantized_k = torch.round(k / k_scale).clamp(-128, 127).to(torch.int8)
            quantized_v = torch.round(v / v_scale).clamp(-128, 127).to(torch.int8)
        else:
            return (k, v), (torch.tensor(1.0, device=k.device, dtype=k.dtype), 
                         torch.tensor(1.0, device=v.device, dtype=v.dtype))
        
        return (quantized_k, quantized_v), (k_scale, v_scale)
    
    def dequantize_kv_cache(
        self,
        quantized_cache: Tuple[torch.Tensor, torch.Tensor],
        scales: Tuple[torch.Tensor, torch.Tensor],
        target_dtype: torch.dtype = torch.bfloat16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Dequantize key and value cache tensors.
        
        Args:
            quantized_cache: Tuple of (quantized_k, quantized_v)
            scales: Tuple of (k_scale, v_scale)
            target_dtype: Target dtype for dequantization
            
        Returns:
            Dequantized (k, v) tensors
        """
        quantized_k, quantized_v = quantized_cache
        k_scale, v_scale = scales
        
        if self.quant_dtype == "fp8" and self.fp8_supported:
            k = (quantized_k.to(target_dtype) * k_scale).to(target_dtype)
            v = (quantized_v.to(target_dtype) * v_scale).to(target_dtype)
        elif self.quant_dtype == "int8" and self.int8_supported:
            k = (quantized_k.to(target_dtype) * k_scale).to(target_dtype)
            v = (quantized_v.to(target_dtype) * v_scale).to(target_dtype)
        else:
            return quantized_k.to(target_dtype), quantized_v.to(target_dtype)
        
        return k, v


def _quant_max(quant_dtype: str) -> float:
    return 448.0 if quant_dtype == "fp8" else 127.0


def _storage_dtype(quant_dtype: str) -> torch.dtype:
    if quant_dtype == "fp8":
        return torch.float8_e4m3fn
    return torch.int8


def quantize_per_token(x: torch.Tensor, quant_dtype: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x`` [..., D] with one scale per row (per cached position).

    Returns ``(values, scale)`` with ``values`` in int8 / float8_e4m3fn and ``scale``
    [..., 1] in float32. Rows are independent, so positions cached earlier are never
    re-quantized when new ones are appended.
    """
    if quant_dtype not in ("fp8", "int8"):
        raise ValueError(f"quant_dtype must be 'fp8' or 'int8', got {quant_dtype!r}")
    x32 = x.detach().to(torch.float32)
    scale = (x32.abs().amax(dim=-1, keepdim=True) / _quant_max(quant_dtype)).clamp(min=1e-8)
    scaled = x32 / scale
    if quant_dtype == "int8":
        values = torch.round(scaled).clamp(-127, 127).to(torch.int8)
    else:
        values = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return values, scale


def dequantize_per_token(values: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Inverse of ``quantize_per_token``."""
    return (values.to(torch.float32) * scale).to(dtype)


class QuantizedMultiLatentAttention(MultiLatentAttention):
    """``MultiLatentAttention`` whose decoding cache is stored quantized (int8 or fp8).

    Parameters, training and uncached forward passes are exactly those of
    ``MultiLatentAttention`` (differential attention, sliding window, Rhen KV modulation,
    packed position ids), so checkpoints load into either class. Only the KV cache differs:
    each cached ``kv_latent`` and ``k_rope`` row is stored as int8 / float8_e4m3fn with one
    float32 scale per position, which cuts the cache to about a quarter of its fp32 size.
    The tokens of the current call attend to their own keys at full precision; earlier
    positions are read back dequantized.

    A cache entry is ``(latent_values, latent_scale, rope_values, rope_scale)``; the empty
    entry ``(None, None)`` that ``EOSKVCache`` starts with is accepted.
    """

    def __init__(self, config, layer_idx: int = 0):
        super().__init__(config, layer_idx=layer_idx)
        self.quant_dtype = str(getattr(config, "kv_quant_dtype", "fp8"))
        if self.quant_dtype not in ("fp8", "int8"):
            raise ValueError(f"kv_quant_dtype must be 'fp8' or 'int8', got {self.quant_dtype!r}")

    def _dequantize_entry(self, entry, dtype: torch.dtype):
        if entry is None or entry[0] is None:
            return entry, None
        if len(entry) != 4:
            raise ValueError(
                "QuantizedMultiLatentAttention expects a quantized cache entry "
                f"(latent, latent_scale, rope, rope_scale), got {len(entry)} items"
            )
        lat_q, lat_s, rope_q, rope_s = entry
        plain = (dequantize_per_token(lat_q, lat_s, dtype), dequantize_per_token(rope_q, rope_s, dtype))
        return plain, entry

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache=None,
        kv_modulation: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ):
        seq_len = hidden_states.shape[1]
        plain_cache, stored = self._dequantize_entry(kv_cache, hidden_states.dtype)
        output, new_cache = super().forward(
            hidden_states, cos, sin, attention_mask=attention_mask, kv_cache=plain_cache,
            kv_modulation=kv_modulation, position_ids=position_ids,
        )
        if new_cache is None:
            return output, None
        latent, rope = new_cache
        lat_q, lat_s = quantize_per_token(latent[:, -seq_len:], self.quant_dtype)
        rope_q, rope_s = quantize_per_token(rope[:, -seq_len:], self.quant_dtype)
        if stored is not None:
            lat_q = torch.cat([stored[0], lat_q], dim=1)
            lat_s = torch.cat([stored[1], lat_s], dim=1)
            rope_q = torch.cat([stored[2], rope_q], dim=1)
            rope_s = torch.cat([stored[3], rope_s], dim=1)
        return output, (lat_q, lat_s, rope_q, rope_s)


def apply_rotary_pos_emb(
    q: torch.Tensor, 
    k: torch.Tensor, 
    cos: torch.Tensor, 
    sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings."""
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
    if sin.ndim == 2:
        sin = sin.unsqueeze(0).unsqueeze(0)
    cos = cos.to(q.dtype)
    sin = sin.to(q.dtype)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims for RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def create_quantized_mla(
    config,
    dtype: torch.dtype = torch.bfloat16,
    device: Optional[torch.device] = None,
) -> QuantizedMultiLatentAttention:
    """
    Factory function to create quantized MLA module.
    
    Args:
        config: LoopedLLMConfig containing model configuration
        dtype: Data type for computations
        device: Device to place on
        
    Returns:
        QuantizedMultiLatentAttention instance
    """
    device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return QuantizedMultiLatentAttention(config).to(device=device)