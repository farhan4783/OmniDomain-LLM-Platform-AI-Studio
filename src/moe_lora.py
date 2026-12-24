"""
Token-Level Mixture-of-LoRA-Experts (MoE-LoRA) Router
Upgrade 1 from upgrade.md:
Routes individual tokens dynamically across E low-rank domain experts + 1 shared
generalist expert using Top-K sparse softmax gating and Switch-style auxiliary
load-balancing loss to prevent expert collapse.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional


class MoELoRALinear(nn.Module):
    """
    Token-Level Mixture of LoRA Experts layer.
    Freezes base_linear W_0 and learns:
      - Router gate W_g: (in_features -> num_experts)
      - E low-rank expert pairs (A_e, B_e)
      - Optional shared generalist expert (shared_A, shared_B)
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        num_experts: int = 4,
        top_k: int = 2,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        shared_expert: bool = True,
        aux_loss_coef: float = 0.01,
    ):
        super().__init__()
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad = False
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad = False

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.num_experts = max(2, num_experts)
        self.top_k = min(max(1, top_k), self.num_experts)
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank if rank > 0 else 1.0
        self.aux_loss_coef = aux_loss_coef
        self.use_shared_expert = shared_expert

        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        # Token-level learned router
        self.router = nn.Linear(self.in_features, self.num_experts, bias=False)

        # E specialized low-rank experts: (E, in_features, rank) and (E, rank, out_features)
        self.experts_A = nn.Parameter(torch.empty(self.num_experts, self.in_features, rank))
        self.experts_B = nn.Parameter(torch.zeros(self.num_experts, rank, self.out_features))

        # Shared generalist expert for universal syntax/grammar
        if self.use_shared_expert:
            self.shared_A = nn.Parameter(torch.empty(self.in_features, rank))
            self.shared_B = nn.Parameter(torch.zeros(rank, self.out_features))
        else:
            self.register_parameter("shared_A", None)
            self.register_parameter("shared_B", None)

        self.last_aux_loss: Optional[torch.Tensor] = None
        self.last_expert_usage: Optional[torch.Tensor] = None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        for e in range(self.num_experts):
            nn.init.kaiming_uniform_(self.experts_A[e], a=math.sqrt(5))
        nn.init.zeros_(self.experts_B)
        if self.use_shared_expert:
            nn.init.kaiming_uniform_(self.shared_A, a=math.sqrt(5))
            nn.init.zeros_(self.shared_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        orig_shape = x.shape
        x_flat = self.lora_dropout(x).reshape(-1, self.in_features)  # (N, d_in)

        # Router probabilities across all E experts
        router_logits = self.router(x_flat)  # (N, E)
        router_probs = F.softmax(router_logits, dim=-1)  # (N, E)

        # Select Top-K experts per token
        topk_probs, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)  # (N, K)
        topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        # Load-balancing auxiliary loss: alpha * E * sum(f_i * P_i)
        one_hot = F.one_hot(topk_indices, num_classes=self.num_experts).float()  # (N, K, E)
        tokens_per_expert_frac = one_hot.sum(dim=1).mean(dim=0) / max(self.top_k, 1)  # f_i
        mean_router_prob = router_probs.mean(dim=0)  # P_i
        self.last_aux_loss = self.aux_loss_coef * self.num_experts * torch.sum(
            tokens_per_expert_frac * mean_router_prob
        )
        self.last_expert_usage = tokens_per_expert_frac.detach()

        # Compute all expert projections cleanly and gather weighted Top-K outputs
        # (N, d_in) @ (E, d_in, r) -> (E, N, r) @ (E, r, d_out) -> (E, N, d_out)
        expert_hidden = torch.einsum("nd,edr->enr", x_flat, self.experts_A)
        expert_out = torch.einsum("enr,ero->eno", expert_hidden, self.experts_B)  # (E, N, d_out)
        expert_out = expert_out.permute(1, 0, 2)  # (N, E, d_out)

        # Gather Top-K expert outputs per token: (N, K, d_out)
        gather_idx = topk_indices.unsqueeze(-1).expand(-1, -1, self.out_features)
        selected_out = torch.gather(expert_out, dim=1, index=gather_idx)
        moe_delta = (selected_out * topk_weights.unsqueeze(-1)).sum(dim=1) * self.scaling

        if self.use_shared_expert:
            shared_delta = (x_flat @ self.shared_A @ self.shared_B) * self.scaling
            moe_delta = moe_delta + shared_delta

        return base_out + moe_delta.reshape(*orig_shape[:-1], self.out_features)


def apply_moe_lora_to_model(
    model: nn.Module,
    target_modules: Optional[List[str]] = None,
    num_experts: int = 4,
    top_k: int = 2,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    shared_expert: bool = True,
    aux_loss_coef: float = 0.01,
    freeze_base_model: bool = True,
) -> Dict[str, MoELoRALinear]:
    """Replace target linear layers with token-level MoE-LoRA modules."""
    if freeze_base_model:
        for param in model.parameters():
            param.requires_grad = False

    if target_modules is None:
        target_modules = ["W_q", "W_v"]

    moe_modules: Dict[str, MoELoRALinear] = {}
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if child_name in target_modules and isinstance(child, nn.Linear):
                layer = MoELoRALinear(
                    base_linear=child,
                    num_experts=num_experts,
                    top_k=top_k,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                    shared_expert=shared_expert,
                    aux_loss_coef=aux_loss_coef,
                )
                setattr(module, child_name, layer)
                full_name = f"{name}.{child_name}" if name else child_name
                moe_modules[full_name] = layer

    print(
        f"Applied Token-Level MoE-LoRA (experts={num_experts}, top_k={top_k}, "
        f"rank={rank}, shared={shared_expert}) to {len(moe_modules)} layers."
    )
    return moe_modules


def collect_moe_aux_loss(model: nn.Module) -> torch.Tensor:
    """Aggregate auxiliary load-balancing loss across all MoELoRALinear layers."""
    losses = []
    for module in model.modules():
        if isinstance(module, MoELoRALinear) and module.last_aux_loss is not None:
            losses.append(module.last_aux_loss)
    if not losses:
        device = next(model.parameters()).device
        return torch.tensor(0.0, device=device)
    return torch.stack(losses).sum()


def get_moe_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract all MoE-LoRA parameters (router + experts + shared expert)."""
    moe_keys = ("router.", "experts_A", "experts_B", "shared_A", "shared_B")
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if any(k in name for k in moe_keys)
    }
