"""
LoRA (Low-Rank Adaptation) Module for Parameter-Efficient Domain Adaptation
Enables fine-tuning the base transformer for any field (Medical, Legal, Finance, etc.)
with minimal memory footprint and fast domain hot-swapping.
"""

import math
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Set


class LoRALinear(nn.Module):
    """
    Linear layer augmented with Low-Rank Adaptation (LoRA).
    Freezes original weights W_0 and trains decomposition A * B.
    Output: h = x * W_0 + (x * A * B) * (alpha / rank)
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05
    ):
        super().__init__()
        self.base_linear = base_linear
        # Freeze base weights
        self.base_linear.weight.requires_grad = False
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad = False

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank if rank > 0 else 1.0

        if dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=dropout)
        else:
            self.lora_dropout = nn.Identity()

        # Trainable low-rank decomposition matrices
        self.lora_A = nn.Parameter(torch.empty(self.in_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, self.out_features))

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize lora_A with Kaiming uniform and lora_B with zeros (so initial adapter output is 0)"""
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base forward pass (frozen)
        base_output = self.base_linear(x)

        # LoRA forward pass (trainable adapter)
        dropped_x = self.lora_dropout(x)
        lora_output = (dropped_x @ self.lora_A @ self.lora_B) * self.scaling
        return base_output + lora_output

    def merge_weights(self):
        """Merge LoRA weights permanently into the base linear layer (e.g. for deployment)"""
        weight_update = (self.lora_A @ self.lora_B).T * self.scaling
        self.base_linear.weight.data += weight_update.to(self.base_linear.weight.device)


def apply_lora_to_model(
    model: nn.Module,
    target_modules: Optional[List[str]] = None,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    freeze_base_model: bool = True
) -> Dict[str, LoRALinear]:
    """
    Search and replace target linear layers (default: W_q, W_v) with LoRALinear modules.
    If freeze_base_model is True, all existing model weights are frozen first so only
    the injected low-rank adapter matrices are trained.
    Returns dictionary of applied LoRA modules.
    """
    if freeze_base_model:
        for param in model.parameters():
            param.requires_grad = False

    if target_modules is None:
        target_modules = ["W_q", "W_v"]

    lora_modules = {}

    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if child_name in target_modules and isinstance(child, nn.Linear):
                lora_layer = LoRALinear(
                    base_linear=child,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout
                )
                setattr(module, child_name, lora_layer)
                full_name = f"{name}.{child_name}" if name else child_name
                lora_modules[full_name] = lora_layer

    print(f"Applied LoRA (rank={rank}, alpha={alpha}) to {len(lora_modules)} layers.")
    return lora_modules


def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract only trainable LoRA parameters from the model"""
    lora_dict = {}
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            lora_dict[name] = param.detach().cpu()
    return lora_dict


def load_lora_state_dict(model: nn.Module, lora_state_dict: Dict[str, torch.Tensor]):
    """Load LoRA parameters into an already LoRA-augmented model"""
    model_params = dict(model.named_parameters())
    for name, tensor in lora_state_dict.items():
        if name in model_params:
            model_params[name].data.copy_(tensor.to(model_params[name].device))
        else:
            print(f"Warning: LoRA parameter '{name}' not found in target model.")


def print_trainable_parameters(model: nn.Module):
    """Print the ratio of trainable vs frozen parameters"""
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    ratio = 100 * trainable_params / all_params if all_params > 0 else 0
    print(
        f"Trainable params: {trainable_params:,} || "
        f"All params: {all_params:,} || "
        f"Trainable %: {ratio:.4f}%"
    )
