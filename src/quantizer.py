"""
Weight Quantization & Edge Bundle Export Engine
Upgrade 6 from upgrade.md:
- Pure-PyTorch symmetric group-wise INT8 and INT4 weight quantization (QLoRA-style)
- Compresses frozen base nn.Linear weights while keeping forward pass differentiable
  for attached adapters
- Exports portable quantized model + domain adapter + tokenizer bundles for edge/mobile
"""

import json
import shutil
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantizedLinear(nn.Module):
    """
    Group-wise quantized linear layer (8-bit or 4-bit symmetric quantization).
    Stores int8 weight tensor (and group scales) for memory compression and
    dequantizes on the fly during forward pass.
    """

    def __init__(self, linear: nn.Linear, bits: int = 8, group_size: int = 64):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bits = bits
        self.group_size = max(1, group_size)

        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.register_buffer("bias", None)

        qmax = 7 if bits == 4 else 127
        w = linear.weight.detach().float()  # (out_features, in_features)
        pad_cols = (self.group_size - (self.in_features % self.group_size)) % self.group_size
        if pad_cols > 0:
            w_padded = F.pad(w, (0, pad_cols))
        else:
            w_padded = w

        num_groups = w_padded.shape[1] // self.group_size
        w_groups = w_padded.view(self.out_features, num_groups, self.group_size)
        max_abs = w_groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scales = max_abs / float(qmax)  # (out_features, num_groups, 1)

        q_groups = torch.clamp(torch.round(w_groups / scales), -qmax, qmax).to(torch.int8)

        if bits == 4:
            # Pack two signed 4-bit values (-7..7 -> shifted +8 -> 0..15) per uint8 byte
            u_flat = (q_groups.view(self.out_features, -1).to(torch.int16) + 8).to(torch.uint8)
            if u_flat.shape[1] % 2 != 0:
                u_flat = F.pad(u_flat, (0, 1))
            packed = (u_flat[:, 0::2] << 4) | (u_flat[:, 1::2] & 0x0F)
            self.register_buffer("qweight", packed)
        else:
            self.register_buffer("qweight", q_groups.view(self.out_features, -1)[:, : self.in_features])

        self.register_buffer("scales", scales.squeeze(-1).half())  # (out_features, num_groups)
        self.padded_in_features = w_padded.shape[1]

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.bits == 4:
            high = ((self.qweight >> 4) & 0x0F).to(torch.int16) - 8
            low = (self.qweight & 0x0F).to(torch.int16) - 8
            unpacked = torch.stack([high, low], dim=-1).view(self.out_features, -1)
            q_vals = unpacked[:, : self.padded_in_features].float()
        else:
            pad_cols = self.padded_in_features - self.in_features
            q_vals = self.qweight.float()
            if pad_cols > 0:
                q_vals = F.pad(q_vals, (0, pad_cols))

        num_groups = self.scales.shape[1]
        q_groups = q_vals.view(self.out_features, num_groups, self.group_size)
        deq = (q_groups * self.scales.float().unsqueeze(-1)).view(self.out_features, -1)
        return deq[:, : self.in_features].to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dequantize_weight(dtype=x.dtype)
        return F.linear(x, weight, self.bias.to(x.dtype) if self.bias is not None else None)


def quantize_model(model: nn.Module, bits: int = 8, group_size: int = 64, skip_modules=("lm_head",)) -> int:
    """Replace nn.Linear layers (except lm_head/routers) with QuantizedLinear."""
    replaced = 0
    for name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            if child_name in skip_modules or "router" in child_name:
                continue
            if isinstance(child, nn.Linear):
                q_layer = QuantizedLinear(child, bits=bits, group_size=group_size)
                setattr(module, child_name, q_layer)
                replaced += 1
    return replaced


def estimate_weight_memory_bytes(model: nn.Module) -> int:
    """Estimate memory footprint of persistent model state weights in bytes."""
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


def export_portable_bundle(
    model: nn.Module,
    domain_id: str,
    domains_dir: Path,
    tokenizer_dir: Path,
    output_dir: Path,
    bits: int = 8,
) -> Dict[str, Any]:
    """
    Quantize a copy of the base model and bundle it with the domain's manifest,
    LoRA/DoRA adapter, and tokenizer config for edge/Flutter deployment.
    """
    import copy

    export_dir = Path(output_dir) / f"{domain_id}_int{bits}_bundle"
    export_dir.mkdir(parents=True, exist_ok=True)

    raw_bytes = estimate_weight_memory_bytes(model)
    q_model = copy.deepcopy(model).cpu()
    layers_quantized = quantize_model(q_model, bits=bits)
    q_bytes = estimate_weight_memory_bytes(q_model)

    torch.save(q_model.state_dict(), export_dir / f"model_int{bits}.pt")

    domain_dir = Path(domains_dir) / domain_id
    for fname in ("config.json", "adapter.pt", "adapter_meta.json", "knowledge.json"):
        src = domain_dir / fname
        if src.exists():
            shutil.copy2(src, export_dir / fname)

    tok_out = export_dir / "tokenizer"
    if Path(tokenizer_dir).exists():
        tok_out.mkdir(parents=True, exist_ok=True)
        for fname in ("vocab.json", "config.json", "merges.pkl"):
            src = Path(tokenizer_dir) / fname
            if src.exists():
                shutil.copy2(src, tok_out / fname)

    manifest = {
        "domain_id": domain_id,
        "quantization_bits": bits,
        "layers_quantized": layers_quantized,
        "original_mb": round(raw_bytes / (1024 * 1024), 3),
        "quantized_mb": round(q_bytes / (1024 * 1024), 3),
        "compression_ratio": round(raw_bytes / max(q_bytes, 1), 2),
        "bundle_dir": str(export_dir),
    }
    (export_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
