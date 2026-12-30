"""
INT8 KV-Cache Compression & Rollback Utilities
Upgrade B (Priority 1) from upgrade.md:
- Symmetric per-token per-head INT8 quantization for Key and Value caches
  (cuts runtime KV-cache footprint by ~3.5x vs FP32 and ~1.9x vs FP16)
- Clean truncate_kv_caches() supporting rollback for Speculative Decoding
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import torch


def quantize_kv_tensor(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Symmetric per-token per-head INT8 quantization.
    Args:
        x: Tensor of shape (batch, seq_len, n_kv_heads, head_dim)
    Returns:
        (q_int8, scale_fp16)
    """
    scale = x.detach().float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(x.detach().float() / scale), -127, 127).to(torch.int8)
    return q, scale.to(torch.float16)


def dequantize_kv_tensor(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Restore quantized INT8 KV tensor back to working precision."""
    return (q.float() * scale.float()).to(dtype)


@dataclass
class QuantizedKVCache:
    """Stores INT8 quantized Keys and Values with per-token per-head FP16 scales."""

    k_int8: torch.Tensor
    k_scale: torch.Tensor
    v_int8: torch.Tensor
    v_scale: torch.Tensor

    @property
    def seq_len(self) -> int:
        return int(self.k_int8.shape[1])

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self.k_int8.shape)

    def append(self, new_k: torch.Tensor, new_v: torch.Tensor) -> "QuantizedKVCache":
        """Quantize newly computed K/V slice and append along sequence dimension."""
        qk, sk = quantize_kv_tensor(new_k)
        qv, sv = quantize_kv_tensor(new_v)
        return QuantizedKVCache(
            k_int8=torch.cat([self.k_int8, qk], dim=1),
            k_scale=torch.cat([self.k_scale, sk], dim=1),
            v_int8=torch.cat([self.v_int8, qv], dim=1),
            v_scale=torch.cat([self.v_scale, sv], dim=1),
        )

    def to_float(self, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dequantize full K, V sequence for attention computation."""
        return (
            dequantize_kv_tensor(self.k_int8, self.k_scale, dtype=dtype),
            dequantize_kv_tensor(self.v_int8, self.v_scale, dtype=dtype),
        )

    def truncate(self, new_len: int) -> "QuantizedKVCache":
        """Truncate cached sequence length (used for speculative decoding rollback)."""
        return QuantizedKVCache(
            k_int8=self.k_int8[:, :new_len],
            k_scale=self.k_scale[:, :new_len],
            v_int8=self.v_int8[:, :new_len],
            v_scale=self.v_scale[:, :new_len],
        )

    def memory_bytes(self) -> int:
        return (
            self.k_int8.numel() * self.k_int8.element_size()
            + self.k_scale.numel() * self.k_scale.element_size()
            + self.v_int8.numel() * self.v_int8.element_size()
            + self.v_scale.numel() * self.v_scale.element_size()
        )

    @classmethod
    def from_tensors(cls, k: torch.Tensor, v: torch.Tensor) -> "QuantizedKVCache":
        qk, sk = quantize_kv_tensor(k)
        qv, sv = quantize_kv_tensor(v)
        return cls(k_int8=qk, k_scale=sk, v_int8=qv, v_scale=sv)


KVCacheEntry = Union[Tuple[torch.Tensor, torch.Tensor], QuantizedKVCache]


def kv_cache_seq_len(kv_caches: Optional[List[KVCacheEntry]]) -> int:
    """Return cached sequence length from either dense or INT8 KV caches."""
    if not kv_caches:
        return 0
    first = kv_caches[0]
    if isinstance(first, QuantizedKVCache):
        return first.seq_len
    return int(first[0].shape[1])


def truncate_kv_caches(
    kv_caches: Optional[List[KVCacheEntry]], new_len: int
) -> Optional[List[KVCacheEntry]]:
    """Truncate per-layer KV caches to `new_len` tokens."""
    if kv_caches is None:
        return None
    truncated: List[KVCacheEntry] = []
    for entry in kv_caches:
        if isinstance(entry, QuantizedKVCache):
            truncated.append(entry.truncate(new_len))
        else:
            k, v = entry
            truncated.append((k[:, :new_len], v[:, :new_len]))
    return truncated


def kv_cache_memory_bytes(kv_caches: Optional[List[KVCacheEntry]]) -> int:
    """Compute total memory footprint in bytes across all cached layers."""
    if not kv_caches:
        return 0
    total = 0
    for entry in kv_caches:
        if isinstance(entry, QuantizedKVCache):
            total += entry.memory_bytes()
        else:
            k, v = entry
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
    return total
