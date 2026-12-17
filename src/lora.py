"""
LoRA & DoRA (Weight-Decomposed Low-Rank Adaptation) Module
Enables Parameter-Efficient Fine-Tuning (PEFT), dynamic multi-adapter blending
(LoRA-Hub style composition), and zero-latency weight merging across domains.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Union


class LoRALinear(nn.Module):
    """
    Linear layer augmented with Low-Rank Adaptation (LoRA).
    Freezes original weights W_0 and trains decomposition A * B.
    Output: h = x @ W_0^T + (x @ A @ B) * (alpha / rank)
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad = False
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad = False

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank if rank > 0 else 1.0
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        self.lora_A = nn.Parameter(torch.empty(self.in_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, self.out_features))
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize lora_A with Kaiming uniform and lora_B with zeros (zero initial delta)."""
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def get_delta_weight(self) -> torch.Tensor:
        """Return effective low-rank delta weight of shape (out_features, in_features)."""
        return (self.lora_A @ self.lora_B).T * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = self.base_linear(x)
        dropped_x = self.lora_dropout(x)
        lora_output = (dropped_x @ self.lora_A @ self.lora_B) * self.scaling
        return base_output + lora_output

    def merge_weights(self):
        """Merge LoRA weights permanently into the base linear layer."""
        self.base_linear.weight.data += self.get_delta_weight().to(self.base_linear.weight.device)


class DoRALinear(nn.Module):
    """
    Weight-Decomposed Low-Rank Adaptation (DoRA, Liu et al. 2024).
    Decomposes adapted weight into learnable magnitude m and normalized direction V + dV:
        W' = m * (W_0 + (alpha / r) * (A @ B)^T) / ||W_0 + (alpha / r) * (A @ B)^T||_row
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad = False
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad = False

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank if rank > 0 else 1.0
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        self.lora_A = nn.Parameter(torch.empty(self.in_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, self.out_features))

        # Magnitude vector m initialized to row-wise L2 norms of base weight (out_features, 1)
        with torch.no_grad():
            weight_norm = torch.linalg.norm(base_linear.weight.data.float(), dim=1, keepdim=True)
        self.lora_magnitude = nn.Parameter(weight_norm.to(base_linear.weight.dtype))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def get_effective_weight(self) -> torch.Tensor:
        """Compute magnitude-rescaled directional weight matrix (out_features, in_features)."""
        delta_w = (self.lora_A @ self.lora_B).T * self.scaling
        directional = self.base_linear.weight + delta_w.to(self.base_linear.weight.dtype)
        # Detach norm denominator per Liu et al. (2024) for gradient stability
        col_norm = torch.linalg.norm(directional.float(), dim=1, keepdim=True).detach().clamp(min=1e-8)
        norm_directional = directional / col_norm.to(directional.dtype)
        return self.lora_magnitude * norm_directional

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dropped_x = self.lora_dropout(x)
        effective_weight = self.get_effective_weight()
        return F.linear(dropped_x, effective_weight, self.base_linear.bias)

    def merge_weights(self):
        """Merge DoRA effective weight permanently into base linear layer."""
        with torch.no_grad():
            self.base_linear.weight.data.copy_(self.get_effective_weight())


AdapterLayer = Union[LoRALinear, DoRALinear]


def apply_lora_to_model(
    model: nn.Module,
    target_modules: Optional[List[str]] = None,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    freeze_base_model: bool = True,
    use_dora: bool = False,
) -> Dict[str, AdapterLayer]:
    """
    Search and replace target linear layers with LoRALinear or DoRALinear modules.
    """
    if freeze_base_model:
        for param in model.parameters():
            param.requires_grad = False

    if target_modules is None:
        target_modules = ["W_q", "W_v"]

    adapter_cls = DoRALinear if use_dora else LoRALinear
    lora_modules: Dict[str, AdapterLayer] = {}

    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if child_name in target_modules and isinstance(child, nn.Linear):
                adapter_layer = adapter_cls(
                    base_linear=child,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                )
                setattr(module, child_name, adapter_layer)
                full_name = f"{name}.{child_name}" if name else child_name
                lora_modules[full_name] = adapter_layer

    mode_name = "DoRA" if use_dora else "LoRA"
    print(f"Applied {mode_name} (rank={rank}, alpha={alpha}) to {len(lora_modules)} layers.")
    return lora_modules


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract trainable LoRA/DoRA parameters from the model."""
    adapter_dict = {}
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name or "lora_magnitude" in name:
            adapter_dict[name] = param.detach().cpu()
    return adapter_dict


def load_lora_state_dict(model: nn.Module, lora_state_dict: Dict[str, torch.Tensor]):
    """Load LoRA/DoRA parameters into an already adapter-augmented model."""
    model_params = dict(model.named_parameters())
    for name, tensor in lora_state_dict.items():
        if name in model_params and model_params[name].shape == tensor.shape:
            model_params[name].data.copy_(tensor.to(model_params[name].device))
        elif name not in model_params:
            print(f"Warning: Adapter parameter '{name}' not found in target model.")


def blend_lora_state_dicts(
    adapter_dicts: List[Dict[str, torch.Tensor]],
    weights: List[float],
) -> Dict[str, torch.Tensor]:
    """
    LoRA-Hub style linear composition of multiple domain adapters.
    Blends lora_A, lora_B, and optional lora_magnitude tensors by normalized weights.
    """
    if not adapter_dicts:
        return {}
    if len(adapter_dicts) != len(weights):
        raise ValueError("adapter_dicts and weights must have the same length.")

    total_w = sum(max(w, 0.0) for w in weights)
    if total_w <= 0:
        norm_weights = [1.0 / len(weights)] * len(weights)
    else:
        norm_weights = [max(w, 0.0) / total_w for w in weights]

    blended: Dict[str, torch.Tensor] = {}
    all_keys = set()
    for d in adapter_dicts:
        all_keys.update(d.keys())

    for key in all_keys:
        acc = None
        active_weight_sum = 0.0
        for d, w in zip(adapter_dicts, norm_weights):
            if key in d and w > 0:
                term = d[key].float() * w
                acc = term if acc is None else (acc + term)
                active_weight_sum += w
        if acc is not None:
            # Renormalize if some adapters lacked this key (e.g., mixed LoRA + DoRA magnitude)
            if 0 < active_weight_sum < 1.0 - 1e-6:
                acc = acc / active_weight_sum
            blended[key] = acc
    return blended


def print_trainable_parameters(model: nn.Module):
    """Print the ratio of trainable vs frozen parameters."""
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    ratio = 100 * trainable_params / all_params if all_params > 0 else 0
    print(
        f"Trainable params: {trainable_params:,} || "
        f"All params: {all_params:,} || "
        f"Trainable %: {ratio:.4f}%"
    )
