"""
Speculative Decoding Engine (Leviathan et al., 2023)
Upgrade B (Priority 1) from upgrade.md:
- Pairs a fast draft model (or SelfDraftModel early-exit subset of target layers)
  with the full target backbone
- Proposes gamma draft tokens and verifies all gamma+1 positions in a single parallel
  target forward pass using rejection sampling
- Preserves the exact target probability distribution while reducing target passes
- Fully compatible with GQA, RoPE, SDPA, and INT8 KV-cache compression
"""

from dataclasses import dataclass, asdict
import math
import time
from typing import Dict, Iterator, List, Optional, Tuple, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from kv_cache import (
    KVCacheEntry,
    kv_cache_seq_len,
    truncate_kv_caches,
    kv_cache_memory_bytes,
)


@dataclass
class SpeculativeStats:
    """Telemetry recorded during a speculative decoding run."""

    proposed_tokens: int = 0
    accepted_tokens: int = 0
    tokens_generated: int = 0
    target_forward_passes: int = 0
    acceptance_rate: float = 0.0
    tokens_per_sec: float = 0.0
    elapsed_ms: float = 0.0
    kv_cache_bytes: int = 0
    quantized_kv: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SelfDraftModel(nn.Module):
    """
    Zero-checkpoint early-exit draft wrapper sharing target_model's embeddings,
    first `num_draft_layers` transformer blocks, final RMSNorm, and lm_head.
    """

    def __init__(self, target_model, num_draft_layers: Optional[int] = None):
        super().__init__()
        total_layers = len(target_model.transformer_blocks)
        if num_draft_layers is None:
            num_draft_layers = max(1, total_layers // 2)
        self.num_draft_layers = min(max(1, num_draft_layers), total_layers)
        self.target = target_model

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[KVCacheEntry]] = None,
        start_pos: int = 0,
        use_cache: bool = False,
        quantize_kv: bool = False,
    ):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        x = self.target.token_embedding(input_ids) * math.sqrt(self.target.d_model)
        if start_pos + seq_len > self.target.freqs_cis_real.shape[0]:
            from model import precompute_freqs_cis
            freqs_cis = precompute_freqs_cis(self.target.head_dim, start_pos + seq_len + 512).to(device)
            freqs_cis = freqs_cis[start_pos : start_pos + seq_len]
        else:
            freqs_cis = torch.view_as_complex(self.target.freqs_cis_real)[start_pos : start_pos + seq_len].to(device)

        past_len = kv_cache_seq_len(kv_caches)
        use_sdpa_causal = (
            self.target.use_sdpa
            and hasattr(F, "scaled_dot_product_attention")
            and attention_mask is None
            and kv_caches is None
        )
        mask = None if use_sdpa_causal else self.target.get_causal_mask(seq_len, past_len, device)

        new_kv_caches: List[KVCacheEntry] = []
        for i in range(self.num_draft_layers):
            block = self.target.transformer_blocks[i]
            kv = kv_caches[i] if kv_caches is not None else None
            x, new_kv = block(
                x, freqs_cis, mask, kv, is_causal=use_sdpa_causal, quantize_kv=quantize_kv
            )
            if use_cache:
                new_kv_caches.append(new_kv)

        x = self.target.ln_f(x)
        logits = self.target.lm_head(x)
        if use_cache:
            return logits, new_kv_caches
        return logits


def _logits_to_probs(
    logits_1d: torch.Tensor,
    generated_ctx: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
) -> torch.Tensor:
    """Convert raw 1D logits (vocab,) into a normalized probability vector."""
    work = logits_1d.clone().float()

    if repetition_penalty != 1.0 and generated_ctx.shape[1] > 0:
        unique_tokens = torch.unique(generated_ctx[0])
        neg_mask = work[unique_tokens] < 0
        pos_mask = ~neg_mask
        work[unique_tokens[neg_mask]] *= repetition_penalty
        work[unique_tokens[pos_mask]] /= repetition_penalty

    if temperature <= 0.0:
        probs = torch.zeros_like(work)
        probs[torch.argmax(work)] = 1.0
        return probs

    work = work / max(temperature, 1e-5)

    if top_k > 0:
        k = min(top_k, work.size(-1))
        thresh = torch.topk(work, k)[0][-1]
        work[work < thresh] = float("-inf")

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(work, descending=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_remove = cum_probs > top_p
        sorted_remove[1:] = sorted_remove[:-1].clone()
        sorted_remove[0] = False
        remove_mask = torch.zeros_like(work, dtype=torch.bool).scatter_(0, sorted_indices, sorted_remove)
        work[remove_mask] = float("-inf")

    return F.softmax(work, dim=-1)


@torch.no_grad()
def stream_speculative_generate(
    target_model,
    input_ids: torch.Tensor,
    draft_model: Optional[nn.Module] = None,
    max_length: int = 100,
    gamma: int = 4,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
    eos_token_id: Optional[int] = None,
    quantize_kv: bool = False,
    stats_out: Optional[SpeculativeStats] = None,
) -> Iterator[torch.Tensor]:
    """
    Yield newly generated tokens via lossless speculative decoding.
    Supports batch size 1 and optionally populates `stats_out` with telemetry.
    """
    if input_ids.shape[0] != 1:
        raise ValueError("Speculative decoding currently supports batch_size == 1.")

    t_start = time.perf_counter()
    target_model.eval()
    if draft_model is None:
        draft_model = SelfDraftModel(target_model)
    else:
        draft_model.eval()

    stats = stats_out if stats_out is not None else SpeculativeStats(quantized_kv=quantize_kv)
    stats.quantized_kv = quantize_kv

    generated = input_ids
    seq_len = int(input_ids.shape[1])

    target_kv: Optional[List[KVCacheEntry]] = None
    draft_kv: Optional[List[KVCacheEntry]] = None

    if seq_len > 1:
        prefix = input_ids[:, :-1]
        _, target_kv = target_model(prefix, start_pos=0, use_cache=True, quantize_kv=quantize_kv)
        _, draft_kv = draft_model(prefix, start_pos=0, use_cache=True, quantize_kv=quantize_kv)
        stats.target_forward_passes += 1

    past_len = max(0, seq_len - 1)
    cur_token = input_ids[:, -1:]
    draft_pending_prefix: Optional[torch.Tensor] = None
    tokens_produced = 0

    while tokens_produced < max_length:
        cur_gamma = min(max(1, gamma), max_length - tokens_produced)

        # 1. Draft `cur_gamma` speculative tokens autoregressively
        draft_tokens: List[torch.Tensor] = []
        draft_probs: List[torch.Tensor] = []
        running_ctx = generated
        d_pos = past_len if draft_pending_prefix is None else (past_len - 1)
        d_input = (
            cur_token
            if draft_pending_prefix is None
            else torch.cat([draft_pending_prefix, cur_token], dim=1)
        )

        for _ in range(cur_gamma):
            d_logits, draft_kv = draft_model(
                d_input,
                kv_caches=draft_kv,
                start_pos=d_pos,
                use_cache=True,
                quantize_kv=quantize_kv,
            )
            d_pos += d_input.shape[1]
            q_prob = _logits_to_probs(
                d_logits[0, -1, :],
                running_ctx,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            next_d = torch.multinomial(q_prob, num_samples=1).view(1, 1)
            draft_tokens.append(next_d)
            draft_probs.append(q_prob)
            running_ctx = torch.cat([running_ctx, next_d], dim=1)
            d_input = next_d

        stats.proposed_tokens += cur_gamma

        # 2. Verify all cur_gamma + 1 positions in a single target forward pass
        verify_input = torch.cat([cur_token] + draft_tokens, dim=1)
        t_logits, target_kv = target_model(
            verify_input,
            kv_caches=target_kv,
            start_pos=past_len,
            use_cache=True,
            quantize_kv=quantize_kv,
        )
        stats.target_forward_passes += 1

        # 3. Exact rejection sampling
        accepted_list: List[torch.Tensor] = []
        n_accepted = 0
        ctx_for_target = generated

        for j in range(cur_gamma):
            p_prob = _logits_to_probs(
                t_logits[0, j, :],
                ctx_for_target,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            x_j = draft_tokens[j]
            tok_idx = int(x_j[0, 0].item())

            if temperature <= 0.0:
                target_top = int(torch.argmax(p_prob).item())
                accept = tok_idx == target_top
            else:
                p_val = float(p_prob[tok_idx].item())
                q_val = float(draft_probs[j][tok_idx].item())
                alpha = min(1.0, p_val / max(q_val, 1e-12))
                accept = float(torch.rand(1, device=input_ids.device).item()) <= alpha

            if accept:
                accepted_list.append(x_j)
                ctx_for_target = torch.cat([ctx_for_target, x_j], dim=1)
                n_accepted += 1
                stats.accepted_tokens += 1
            else:
                # Sample corrective token from normalized max(0, p - q)
                residual = torch.clamp(p_prob - draft_probs[j], min=0.0)
                res_sum = float(residual.sum().item())
                if res_sum > 1e-8:
                    residual = residual / res_sum
                    x_corr = torch.multinomial(residual, num_samples=1).view(1, 1)
                else:
                    x_corr = torch.multinomial(p_prob, num_samples=1).view(1, 1)
                accepted_list.append(x_corr)
                break

        all_accepted = n_accepted == cur_gamma
        if all_accepted and (tokens_produced + len(accepted_list) < max_length):
            p_bonus = _logits_to_probs(
                t_logits[0, cur_gamma, :],
                ctx_for_target,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            x_bonus = torch.multinomial(p_bonus, num_samples=1).view(1, 1)
            accepted_list.append(x_bonus)

        # 4. Yield accepted tokens & check EOS / max_length
        hit_eos = False
        emitted_count = 0
        for tok in accepted_list:
            if tokens_produced >= max_length:
                break
            generated = torch.cat([generated, tok], dim=1)
            tokens_produced += 1
            emitted_count += 1
            yield tok
            if eos_token_id is not None and int(tok[0, 0].item()) == eos_token_id:
                hit_eos = True
                break

        if hit_eos or tokens_produced >= max_length:
            break

        # 5. Re-align target & draft KV caches for the next round
        if all_accepted and emitted_count == cur_gamma + 1:
            past_len = past_len + cur_gamma + 1
            cur_token = accepted_list[-1]
            draft_pending_prefix = draft_tokens[-1]
        else:
            new_cache_len = past_len + n_accepted + 1
            target_kv = truncate_kv_caches(target_kv, new_cache_len)
            draft_kv = truncate_kv_caches(draft_kv, new_cache_len)
            past_len = new_cache_len
            cur_token = accepted_list[-1]
            draft_pending_prefix = None

    elapsed_s = max(time.perf_counter() - t_start, 1e-6)
    stats.tokens_generated = tokens_produced
    stats.elapsed_ms = round(elapsed_s * 1000.0, 2)
    stats.tokens_per_sec = round(tokens_produced / elapsed_s, 2)
    stats.acceptance_rate = (
        round(stats.accepted_tokens / stats.proposed_tokens, 4)
        if stats.proposed_tokens > 0
        else 0.0
    )
    stats.kv_cache_bytes = kv_cache_memory_bytes(target_kv)


@torch.no_grad()
def speculative_generate(
    target_model,
    input_ids: torch.Tensor,
    draft_model: Optional[nn.Module] = None,
    max_length: int = 100,
    gamma: int = 4,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
    eos_token_id: Optional[int] = None,
    quantize_kv: bool = False,
) -> Tuple[torch.Tensor, SpeculativeStats]:
    """Run full speculative decoding and return (generated_ids, SpeculativeStats)."""
    stats = SpeculativeStats(quantized_kv=quantize_kv)
    generated = input_ids
    for tok in stream_speculative_generate(
        target_model=target_model,
        input_ids=input_ids,
        draft_model=draft_model,
        max_length=max_length,
        gamma=gamma,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        eos_token_id=eos_token_id,
        quantize_kv=quantize_kv,
        stats_out=stats,
    ):
        generated = torch.cat([generated, tok], dim=1)
    return generated, stats
