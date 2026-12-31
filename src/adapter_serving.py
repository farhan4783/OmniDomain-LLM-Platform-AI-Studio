"""
Thread-Safe Multi-Tenant Adapter Serving & MoE-LoRA Hot-Swapping Engine
Upgrade C (Priority 2) from upgrade.md:
- Wraps frozen base nn.Linear layers ONCE with MultiTenantAdapterLinear
- Preloads LoRA, DoRA, and Token-Level MoE-LoRA adapters into an in-memory bank
- Uses contextvars.ContextVar for zero-race, request-scoped adapter routing
- Supports SGMV/Punica-style per-sample batched multi-tenant execution
  (different samples in the same batch routed to different domain adapters)
- Collects live MoE-LoRA per-expert token routing telemetry
"""

from contextlib import contextmanager
import contextvars
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Any
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AdapterRequestContext:
    """Request-scoped adapter routing configuration and telemetry collector."""

    domain_weights: Dict[str, float] = field(default_factory=dict)
    batch_domain_ids: Optional[List[str]] = None
    telemetry: Dict[str, Any] = field(default_factory=dict)

    def record_moe_usage(self, layer_name: str, domain_id: str, usage: torch.Tensor):
        experts_dict = self.telemetry.setdefault("moe_expert_usage", {})
        entry = experts_dict.setdefault(domain_id, {})
        entry[layer_name] = [round(float(v), 4) for v in usage.detach().cpu().tolist()]


_ACTIVE_ADAPTER_CTX: contextvars.ContextVar[Optional[AdapterRequestContext]] = contextvars.ContextVar(
    "omnidomain_active_adapter_ctx", default=None
)


def get_active_adapter_context() -> Optional[AdapterRequestContext]:
    """Return the active request-scoped adapter context, if any."""
    return _ACTIVE_ADAPTER_CTX.get()


@contextmanager
def activate_existing_context(ctx: AdapterRequestContext):
    """Temporarily bind an already-created AdapterRequestContext for one step."""
    token = _ACTIVE_ADAPTER_CTX.set(ctx)
    try:
        yield ctx
    finally:
        _ACTIVE_ADAPTER_CTX.reset(token)


@contextmanager
def adapter_context(
    domain_weights: Optional[Dict[str, float]] = None,
    batch_domain_ids: Optional[List[str]] = None,
):
    """Thread-safe and async-safe context manager isolating adapter routing per request."""
    ctx = AdapterRequestContext(
        domain_weights=dict(domain_weights or {}),
        batch_domain_ids=list(batch_domain_ids) if batch_domain_ids is not None else None,
    )
    with activate_existing_context(ctx):
        yield ctx


@dataclass
class LoadedLayerAdapter:
    """Holds one domain's LoRA, DoRA, or MoE-LoRA tensors for a single Linear layer."""

    mode: str  # "lora", "dora", or "moe_lora"
    scaling: float
    top_k: int = 2
    # LoRA / DoRA
    lora_A: Optional[torch.Tensor] = None
    lora_B: Optional[torch.Tensor] = None
    lora_magnitude: Optional[torch.Tensor] = None
    # MoE-LoRA
    router_weight: Optional[torch.Tensor] = None
    experts_A: Optional[torch.Tensor] = None
    experts_B: Optional[torch.Tensor] = None
    shared_A: Optional[torch.Tensor] = None
    shared_B: Optional[torch.Tensor] = None


class MultiTenantAdapterLinear(nn.Module):
    """
    Thread-safe multi-adapter wrapper around a frozen base nn.Linear layer.
    Supports concurrent LoRA, DoRA, Token-Level MoE-LoRA, weighted blending,
    and per-sample batched routing without mutating global base weights.
    """

    def __init__(self, base_linear: nn.Linear, layer_name: str):
        super().__init__()
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad = False
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad = False

        self.layer_name = layer_name
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.adapters: Dict[str, LoadedLayerAdapter] = {}

    def register_adapter(self, domain_id: str, adapter: LoadedLayerAdapter):
        """Register or hot-swap a domain adapter entry in memory."""
        self.adapters[domain_id] = adapter

    def _compute_single_adapter_output(
        self,
        x: torch.Tensor,
        adapter: LoadedLayerAdapter,
        domain_id: str,
        ctx: Optional[AdapterRequestContext] = None,
    ) -> torch.Tensor:
        """Compute full layer output (base + adapter) or delta depending on mode."""
        dev = self.base_linear.weight.device
        dt = x.dtype

        if adapter.mode == "dora":
            assert adapter.lora_A is not None and adapter.lora_B is not None and adapter.lora_magnitude is not None
            a = adapter.lora_A.to(device=dev, dtype=dt)
            b = adapter.lora_B.to(device=dev, dtype=dt)
            mag = adapter.lora_magnitude.to(device=dev, dtype=dt)
            delta_w = (a @ b).T * adapter.scaling
            directional = self.base_linear.weight.to(dt) + delta_w
            col_norm = torch.linalg.norm(directional.float(), dim=1, keepdim=True).detach().clamp(min=1e-8)
            eff_w = mag * (directional / col_norm.to(dt))
            return F.linear(x, eff_w, self.base_linear.bias.to(dt) if self.base_linear.bias is not None else None)

        if adapter.mode == "moe_lora":
            assert adapter.router_weight is not None and adapter.experts_A is not None and adapter.experts_B is not None
            base_out = self.base_linear(x)
            orig_shape = x.shape
            x_flat = x.reshape(-1, self.in_features)

            r_w = adapter.router_weight.to(device=dev, dtype=dt)
            e_a = adapter.experts_A.to(device=dev, dtype=dt)
            e_b = adapter.experts_B.to(device=dev, dtype=dt)

            router_logits = F.linear(x_flat, r_w)
            router_probs = F.softmax(router_logits, dim=-1)
            k = min(max(1, adapter.top_k), e_a.shape[0])
            topk_probs, topk_indices = torch.topk(router_probs, k, dim=-1)
            topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            if ctx is not None:
                one_hot = F.one_hot(topk_indices, num_classes=e_a.shape[0]).float()
                usage = one_hot.sum(dim=1).mean(dim=0) / max(k, 1)
                ctx.record_moe_usage(self.layer_name, domain_id, usage)

            expert_hidden = torch.einsum("nd,edr->enr", x_flat, e_a)
            expert_out = torch.einsum("enr,ero->eno", expert_hidden, e_b).permute(1, 0, 2)
            gather_idx = topk_indices.unsqueeze(-1).expand(-1, -1, self.out_features)
            selected_out = torch.gather(expert_out, dim=1, index=gather_idx)
            moe_delta = (selected_out * topk_weights.unsqueeze(-1)).sum(dim=1) * adapter.scaling

            if adapter.shared_A is not None and adapter.shared_B is not None:
                s_a = adapter.shared_A.to(device=dev, dtype=dt)
                s_b = adapter.shared_B.to(device=dev, dtype=dt)
                moe_delta = moe_delta + (x_flat @ s_a @ s_b) * adapter.scaling

            return base_out + moe_delta.reshape(*orig_shape[:-1], self.out_features)

        # Standard LoRA
        assert adapter.lora_A is not None and adapter.lora_B is not None
        a = adapter.lora_A.to(device=dev, dtype=dt)
        b = adapter.lora_B.to(device=dev, dtype=dt)
        return self.base_linear(x) + (x @ a @ b) * adapter.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_active_adapter_context()
        if ctx is None:
            return self.base_linear(x)

        # 1. Per-sample SGMV/Punica-style batched multi-tenant routing
        if ctx.batch_domain_ids is not None and len(ctx.batch_domain_ids) == x.shape[0]:
            outputs = []
            for b_idx, d_id in enumerate(ctx.batch_domain_ids):
                x_b = x[b_idx : b_idx + 1]
                adapter = self.adapters.get(d_id)
                if adapter is None:
                    outputs.append(self.base_linear(x_b))
                else:
                    outputs.append(self._compute_single_adapter_output(x_b, adapter, d_id, ctx=ctx))
            return torch.cat(outputs, dim=0)

        # 2. Request-scoped single-domain or multi-domain weighted blend
        active = [
            (d_id, float(w), self.adapters[d_id])
            for d_id, w in ctx.domain_weights.items()
            if w > 0 and d_id in self.adapters
        ]
        if not active:
            return self.base_linear(x)

        if len(active) == 1 and abs(active[0][1] - 1.0) < 1e-6:
            d_id, _, adapter = active[0]
            return self._compute_single_adapter_output(x, adapter, d_id, ctx=ctx)

        # Weighted blend across multiple domain adapters (even across heterogeneous LoRA/DoRA/MoE)
        total_w = sum(w for _, w, _ in active)
        base_out = self.base_linear(x)
        blended_out = base_out * max(0.0, 1.0 - total_w)
        for d_id, w, adapter in active:
            norm_w = w / total_w if total_w > 1.0 else w
            blended_out = blended_out + norm_w * self._compute_single_adapter_output(x, adapter, d_id, ctx=ctx)
        return blended_out


def install_multi_tenant_adapters(
    model: nn.Module,
    target_modules: Optional[List[str]] = None,
) -> Dict[str, MultiTenantAdapterLinear]:
    """
    Wrap target frozen linear layers with MultiTenantAdapterLinear.
    Safe to call multiple times (idempotent).
    """
    if target_modules is None:
        target_modules = ["W_q", "W_v"]

    installed: Dict[str, MultiTenantAdapterLinear] = {}
    for name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, MultiTenantAdapterLinear):
                installed[full_name] = child
            elif child_name in target_modules and isinstance(child, nn.Linear):
                wrapper = MultiTenantAdapterLinear(child, layer_name=full_name)
                setattr(module, child_name, wrapper)
                installed[full_name] = wrapper
    return installed


def load_adapter_into_multi_tenant_bank(
    model: nn.Module,
    domain_id: str,
    state_dict: Dict[str, torch.Tensor],
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Auto-detect adapter type (lora, dora, or moe_lora) from state_dict keys/shapes
    and register it into every matching MultiTenantAdapterLinear layer.
    Returns detected mode string.
    """
    meta = meta or {}
    uses_moe = any("experts_A" in k for k in state_dict.keys())
    uses_dora = any("lora_magnitude" in k for k in state_dict.keys())
    mode = "moe_lora" if uses_moe else ("dora" if uses_dora else "lora")

    alpha = float(meta.get("alpha") or 32.0)
    top_k = int(meta.get("top_k") or 2)

    wrappers = install_multi_tenant_adapters(model)
    loaded_layers = 0

    for layer_name, wrapper in wrappers.items():
        if mode == "moe_lora":
            k_router = f"{layer_name}.router.weight"
            k_ea = f"{layer_name}.experts_A"
            k_eb = f"{layer_name}.experts_B"
            if k_ea in state_dict and k_eb in state_dict and k_router in state_dict:
                ea = state_dict[k_ea]
                rank = int(ea.shape[-1])
                scaling = alpha / rank if rank > 0 else 1.0
                entry = LoadedLayerAdapter(
                    mode="moe_lora",
                    scaling=scaling,
                    top_k=top_k,
                    router_weight=state_dict[k_router].detach().cpu(),
                    experts_A=ea.detach().cpu(),
                    experts_B=state_dict[k_eb].detach().cpu(),
                    shared_A=state_dict.get(f"{layer_name}.shared_A"),
                    shared_B=state_dict.get(f"{layer_name}.shared_B"),
                )
                wrapper.register_adapter(domain_id, entry)
                loaded_layers += 1
        else:
            k_a = f"{layer_name}.lora_A"
            k_b = f"{layer_name}.lora_B"
            if k_a in state_dict and k_b in state_dict:
                la = state_dict[k_a]
                rank = int(la.shape[-1])
                scaling = alpha / rank if rank > 0 else 1.0
                entry = LoadedLayerAdapter(
                    mode=mode,
                    scaling=scaling,
                    lora_A=la.detach().cpu(),
                    lora_B=state_dict[k_b].detach().cpu(),
                    lora_magnitude=state_dict.get(f"{layer_name}.lora_magnitude"),
                )
                wrapper.register_adapter(domain_id, entry)
                loaded_layers += 1

    print(f"Registered [{domain_id}] ({mode}) into {loaded_layers} multi-tenant layers.")
    return mode
