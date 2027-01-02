"""
LoRA & DoRA (Weight-Decomposed Low-Rank Adaptation) Module
Enables Parameter-Efficient Fine-Tuning (PEFT), dynamic multi-adapter blending
(LoRA-Hub style composition), and zero-latency weight merging across domains.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union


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


def dare_drop_and_rescale(
    tensor: torch.Tensor,
    drop_rate: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """DARE (Drop And REscale): randomly drops parameters with p=drop_rate and rescales survivors by 1/(1-p)."""
    t = tensor.float()
    if drop_rate <= 0.0 or t.numel() == 0:
        return t
    p = min(max(float(drop_rate), 0.0), 0.95)
    keep_mask = (torch.rand(t.shape, generator=generator, device=t.device) >= p).float()
    return (t * keep_mask) / (1.0 - p)


def trim_top_magnitude(tensor: torch.Tensor, density: float = 0.5) -> torch.Tensor:
    """TIES Trim step: retain only the top-density fraction of entries by absolute magnitude."""
    t = tensor.float()
    if density >= 1.0 or t.numel() == 0:
        return t
    if density <= 0.0:
        return torch.zeros_like(t)
    k = max(1, min(t.numel(), math.ceil(float(density) * t.numel())))
    topk_vals = torch.topk(t.abs().reshape(-1), k, sorted=True).values
    threshold = topk_vals[-1]
    return torch.where(t.abs() >= threshold, t, torch.zeros_like(t))


def dare_ties_merge_tensors(
    tensors: List[torch.Tensor],
    weights: Optional[List[float]] = None,
    density: float = 0.5,
    drop_rate: float = 0.0,
    seed: Optional[int] = 42,
) -> torch.Tensor:
    """
    Merge aligned parameter delta tensors using DARE + TIES-Merging:
    1. DARE: stochastic drop & rescale to reduce redundant parameter overlap
    2. Trim: keep top-k largest-magnitude deltas per task
    3. Elect Sign: compute majority sign weighted by trimmed magnitudes
    4. Disjoint Merge: average only values agreeing with the elected sign
    """
    if not tensors:
        raise ValueError("tensors must not be empty")
    if weights is None:
        norm_weights = [1.0 / len(tensors)] * len(tensors)
    else:
        total_w = sum(max(w, 0.0) for w in weights)
        norm_weights = (
            [max(w, 0.0) / total_w for w in weights]
            if total_w > 0
            else [1.0 / len(tensors)] * len(tensors)
        )

    processed: List[torch.Tensor] = []
    for idx, t in enumerate(tensors):
        gen = None
        if seed is not None:
            gen = torch.Generator(device=t.device).manual_seed(int(seed) + idx * 101)
        t_dare = dare_drop_and_rescale(t, drop_rate=drop_rate, generator=gen)
        t_trim = trim_top_magnitude(t_dare, density=density)
        processed.append(t_trim)

    weighted_mass = torch.zeros_like(processed[0], dtype=torch.float32)
    for t_p, w in zip(processed, norm_weights):
        weighted_mass = weighted_mass + t_p * w
    elected_sign = torch.sign(weighted_mass)

    numerator = torch.zeros_like(processed[0], dtype=torch.float32)
    denom = torch.zeros_like(processed[0], dtype=torch.float32)
    for t_p, w in zip(processed, norm_weights):
        if w <= 0:
            continue
        agree_mask = (t_p != 0) & (torch.sign(t_p) == elected_sign)
        numerator = numerator + torch.where(agree_mask, t_p * w, torch.zeros_like(t_p))
        denom = denom + agree_mask.float() * w

    return torch.where(denom > 0, numerator / denom.clamp(min=1e-8), torch.zeros_like(numerator))


def _factorize_delta_svd(delta: torch.Tensor, target_rank: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Factorize a merged (in_features, out_features) LoRA delta back into (lora_A, lora_B)."""
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    usable = min(target_rank, s.numel())
    root_s = torch.sqrt(s[:usable].clamp(min=0.0))
    a = u[:, :usable] * root_s.unsqueeze(0)
    b = root_s.unsqueeze(1) * vh[:usable, :]
    if usable < target_rank:
        a = F.pad(a, (0, target_rank - usable))
        b = F.pad(b, (0, 0, 0, target_rank - usable))
    return a.contiguous(), b.contiguous()


def ties_dare_merge_state_dicts(
    adapter_dicts: List[Dict[str, torch.Tensor]],
    weights: Optional[List[float]] = None,
    density: float = 0.5,
    drop_rate: float = 0.2,
    seed: Optional[int] = 42,
    svd_delta: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Conflict-free fusion of multiple LoRA/DoRA adapters using TIES-Merging + DARE.
    When svd_delta=True (default), reconstructs each adapter's low-rank delta (A @ B),
    applies DARE + TIES sign election in delta space (supporting mixed ranks cleanly),
    and re-factorizes back into compact (lora_A, lora_B) via truncated SVD.
    """
    if not adapter_dicts:
        return {}
    if weights is None:
        weights = [1.0 / len(adapter_dicts)] * len(adapter_dicts)
    if len(adapter_dicts) != len(weights):
        raise ValueError("adapter_dicts and weights must have the same length.")

    total_w = sum(max(w, 0.0) for w in weights)
    norm_weights = (
        [max(w, 0.0) / total_w for w in weights]
        if total_w > 0
        else [1.0 / len(adapter_dicts)] * len(adapter_dicts)
    )

    merged: Dict[str, torch.Tensor] = {}
    all_keys = sorted({k for d in adapter_dicts for k in d.keys()})
    handled_keys = set()

    # Handle paired (lora_A, lora_B) layers in SVD delta space when enabled
    if svd_delta:
        prefixes = sorted({k[:-len(".lora_A")] for k in all_keys if k.endswith(".lora_A")})
        for p_idx, prefix in enumerate(prefixes):
            k_a = f"{prefix}.lora_A"
            k_b = f"{prefix}.lora_B"
            pair_deltas: List[torch.Tensor] = []
            pair_weights: List[float] = []
            max_rank = 0
            for d, w in zip(adapter_dicts, norm_weights):
                if k_a in d and k_b in d and w > 0:
                    a_t = d[k_a].float()
                    b_t = d[k_b].float()
                    max_rank = max(max_rank, a_t.shape[1])
                    pair_deltas.append(a_t @ b_t)
                    pair_weights.append(w)
            if pair_deltas and max_rank > 0:
                layer_seed = None if seed is None else int(seed) + p_idx * 17
                merged_delta = dare_ties_merge_tensors(
                    pair_deltas,
                    weights=pair_weights,
                    density=density,
                    drop_rate=drop_rate,
                    seed=layer_seed,
                )
                merged[k_a], merged[k_b] = _factorize_delta_svd(merged_delta, max_rank)
                handled_keys.add(k_a)
                handled_keys.add(k_b)

    # Handle remaining keys (e.g. lora_magnitude or direct parameter merging when svd_delta=False)
    for k_idx, key in enumerate(all_keys):
        if key in handled_keys:
            continue
        active_tensors = []
        active_weights = []
        for d, w in zip(adapter_dicts, norm_weights):
            if key in d and w > 0:
                active_tensors.append(d[key].float())
                active_weights.append(w)
        if not active_tensors:
            continue
        if "lora_magnitude" in key:
            w_sum = sum(active_weights)
            acc = active_tensors[0] * (active_weights[0] / w_sum)
            for t, w in zip(active_tensors[1:], active_weights[1:]):
                acc = acc + t * (w / w_sum)
            merged[key] = acc
        else:
            key_seed = None if seed is None else int(seed) + k_idx * 31
            merged[key] = dare_ties_merge_tensors(
                active_tensors,
                weights=active_weights,
                density=density,
                drop_rate=drop_rate,
                seed=key_seed,
            )

    return merged


def blend_lora_state_dicts(
    adapter_dicts: List[Dict[str, torch.Tensor]],
    weights: List[float],
    method: str = "linear",
    density: float = 0.5,
    drop_rate: float = 0.2,
    seed: Optional[int] = 42,
    svd_delta: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Multi-domain adapter composition supporting:
    - 'linear': standard LoRA-Hub weighted average
    - 'ties': TIES-Merging (Trim + Elect Sign + Disjoint Merge)
    - 'dare': DARE (random drop & rescale + merge)
    - 'dare_ties': combined DARE + TIES-Merging for conflict-free multi-adapter fusion
    """
    if not adapter_dicts:
        return {}
    if len(adapter_dicts) != len(weights):
        raise ValueError("adapter_dicts and weights must have the same length.")

    m = (method or "linear").lower()
    if m == "ties":
        return ties_dare_merge_state_dicts(
            adapter_dicts, weights, density=density, drop_rate=0.0, seed=seed, svd_delta=svd_delta
        )
    if m == "dare":
        return ties_dare_merge_state_dicts(
            adapter_dicts, weights, density=1.0, drop_rate=drop_rate, seed=seed, svd_delta=svd_delta
        )
    if m == "dare_ties":
        return ties_dare_merge_state_dicts(
            adapter_dicts, weights, density=density, drop_rate=drop_rate, seed=seed, svd_delta=svd_delta
        )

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
