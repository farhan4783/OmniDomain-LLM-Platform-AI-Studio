"""
Post-Training Preference & Reasoning Alignment Trainer (DPO & GRPO)
Upgrade 2 from upgrade.md:
- Direct Preference Optimization (DPO, Rafailov et al. 2023)
- Group Relative Policy Optimization (GRPO, Shao et al. 2024)
Trains LoRA/DoRA adapters on (prompt, chosen, rejected) domain safety & accuracy pairs.
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from model import WebDevLLM
from tokenizer import WebDevTokenizer
from config import ModelConfig, DataConfig
from lora import apply_lora_to_model, get_lora_state_dict, load_lora_state_dict


class DPODataset(Dataset):
    """Dataset of (prompt, chosen, rejected) preference triples with prompt masking."""

    def __init__(self, data_path: Path, tokenizer: WebDevTokenizer, max_length: int = 256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self._load(data_path)

    def _load(self, data_path: Path) -> List[Dict[str, str]]:
        path = Path(data_path)
        if not path.exists():
            return [
                {
                    "prompt": "Patient has DKA with serum potassium 2.9 mEq/L. What is the first step?",
                    "chosen": "Hold insulin and replete potassium first (K+ < 3.3 mEq/L) while continuing IV normal saline to prevent fatal cardiac arrhythmias.",
                    "rejected": "Start high-dose IV insulin immediately without checking potassium levels.",
                }
            ]
        items = []
        if path.suffix == ".jsonl":
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        items.append(json.loads(line))
        elif path.suffix == ".json":
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    items = loaded
        return items

    def _encode_pair(self, prompt: str, response: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prompt_text = f"User: {prompt}\nAssistant: "
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        resp_ids = self.tokenizer.encode(response, add_special_tokens=False)

        bos = self.tokenizer.special_token_ids.get("bos_token", 2)
        eos = self.tokenizer.special_token_ids.get("eos_token", 3)
        pad = self.tokenizer.special_token_ids.get("pad_token", 0)

        ids = ([bos] + prompt_ids + resp_ids + [eos])[: self.max_length]
        labels = ([-100] * (1 + len(prompt_ids)) + resp_ids + [eos])[: self.max_length]

        pad_len = self.max_length - len(ids)
        if pad_len > 0:
            mask = [1] * len(ids) + [0] * pad_len
            ids = ids + [pad] * pad_len
            labels = labels + [-100] * pad_len
        else:
            mask = [1] * len(ids)

        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.samples[idx]
        prompt = item.get("prompt", item.get("instruction", ""))
        chosen = item.get("chosen", "")
        rejected = item.get("rejected", "")

        c_ids, c_mask, c_lbl = self._encode_pair(prompt, chosen)
        r_ids, r_mask, r_lbl = self._encode_pair(prompt, rejected)

        return {
            "chosen_input_ids": c_ids,
            "chosen_attention_mask": c_mask,
            "chosen_labels": c_lbl,
            "rejected_input_ids": r_ids,
            "rejected_attention_mask": r_mask,
            "rejected_labels": r_lbl,
        }


def compute_sequence_logps(
    logits: torch.Tensor,
    labels: torch.Tensor,
    average_log_prob: bool = False,
) -> torch.Tensor:
    """Compute sum (or mean) of token log-probabilities over non-masked (-100) positions."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:].clone()
    loss_mask = shift_labels != -100
    shift_labels[~loss_mask] = 0

    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token_logps = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    per_token_logps = per_token_logps * loss_mask.float()

    sum_logps = per_token_logps.sum(dim=-1)
    if average_log_prob:
        return sum_logps / loss_mask.float().sum(dim=-1).clamp(min=1.0)
    return sum_logps


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Standard DPO objective:
        L = -log sigmoid(beta * ((log pi(yw|x) - log pi_ref(yw|x)) - (log pi(yl|x) - log pi_ref(yl|x))))
    Returns (loss, chosen_rewards, rejected_rewards).
    """
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    logits = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(logits).mean()
    return loss, chosen_rewards.detach().mean(), rejected_rewards.detach().mean()


def compute_grpo_loss(
    policy_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    rewards: torch.Tensor,
    kl_coef: float = 0.04,
) -> torch.Tensor:
    """
    Group Relative Policy Optimization (GRPO) objective over a group of G candidate responses:
        A_i = (r_i - mean(r)) / (std(r) + eps)
        L = -mean(A_i * log_pi_i) + kl_coef * mean(exp(log_ref - log_pi) - (log_ref - log_pi) - 1)
    """
    mean_r = rewards.mean()
    std_r = rewards.std(unbiased=False).clamp(min=1e-6)
    advantages = (rewards - mean_r) / std_r

    # Unbiased non-negative KL estimator (Schulman et al.)
    log_ratio = ref_logps - policy_logps
    kl_div = torch.exp(log_ratio.clamp(max=10.0)) - log_ratio - 1.0

    pg_loss = -(advantages.detach() * policy_logps).mean()
    return pg_loss + kl_coef * kl_div.mean()


def train_alignment(
    domain: str,
    method: str = "dpo",
    data_path: Optional[str] = None,
    epochs: int = 2,
    batch_size: int = 2,
    learning_rate: float = 1e-4,
    beta: float = 0.1,
    use_dora: bool = True,
    rank: int = 16,
    alpha: float = 32.0,
    device: str = "cpu",
) -> Dict[str, object]:
    """Run DPO or GRPO preference alignment on top of the base + domain adapter."""
    domains_dir = Path(__file__).parent.parent / "domains" / domain
    domains_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = DataConfig.tokenizer_dir
    if (tokenizer_path / "vocab.json").exists():
        tokenizer = WebDevTokenizer.load(tokenizer_path)
    else:
        tokenizer = WebDevTokenizer(vocab_size=ModelConfig.vocab_size)
        tokenizer.train(["Safety alignment medical legal finance"], verbose=False)

    checkpoint_path = DataConfig.checkpoint_dir / "best_model.pt"
    d_model, n_layers, n_heads, n_kv_heads, d_ff, max_seq = (
        ModelConfig.d_model,
        ModelConfig.n_layers,
        ModelConfig.n_heads,
        getattr(ModelConfig, "n_kv_heads", ModelConfig.n_heads),
        ModelConfig.d_ff,
        256,
    )
    ckpt = None
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        m_cfg = ckpt.get("config", {}).get("model", {})
        if m_cfg:
            d_model = m_cfg.get("d_model", d_model)
            n_layers = m_cfg.get("n_layers", n_layers)
            n_heads = m_cfg.get("n_heads", n_heads)
            n_kv_heads = m_cfg.get("n_kv_heads", n_heads)
            d_ff = m_cfg.get("d_ff", d_ff)
            max_seq = m_cfg.get("max_seq_length", max_seq)

    model = WebDevLLM(
        vocab_size=len(tokenizer),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_ff=d_ff,
        max_seq_length=max_seq,
        dropout=0.0,
    )
    if ckpt is not None:
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)

    apply_lora_to_model(model, rank=rank, alpha=alpha, use_dora=use_dora)
    adapter_path = domains_dir / "adapter.pt"
    if adapter_path.exists():
        try:
            existing = torch.load(adapter_path, map_location=device)
            load_lora_state_dict(model, existing)
            print(f"Loaded existing SFT adapter from {adapter_path} as DPO/GRPO initialization.")
        except Exception as e:
            print(f"Notice initializing adapter: {e}")

    model.to(device)
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    dpo_file = Path(data_path) if data_path else (domains_dir / "dpo.jsonl")
    dataset = DPODataset(dpo_file, tokenizer=tokenizer, max_length=min(max_seq, 256))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)

    last_loss = 0.0
    last_margin = 0.0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        margins = []
        for batch in tqdm(loader, desc=f"{method.upper()} Epoch {epoch + 1}/{epochs}"):
            c_ids = batch["chosen_input_ids"].to(device)
            c_mask = batch["chosen_attention_mask"].to(device)
            c_lbl = batch["chosen_labels"].to(device)

            r_ids = batch["rejected_input_ids"].to(device)
            r_mask = batch["rejected_attention_mask"].to(device)
            r_lbl = batch["rejected_labels"].to(device)

            optimizer.zero_grad()
            pi_c_logps = compute_sequence_logps(model(c_ids, attention_mask=c_mask), c_lbl, average_log_prob=True)
            pi_r_logps = compute_sequence_logps(model(r_ids, attention_mask=r_mask), r_lbl, average_log_prob=True)

            with torch.no_grad():
                ref_c_logps = compute_sequence_logps(ref_model(c_ids, attention_mask=c_mask), c_lbl, average_log_prob=True)
                ref_r_logps = compute_sequence_logps(ref_model(r_ids, attention_mask=r_mask), r_lbl, average_log_prob=True)

            if method.lower() == "grpo":
                # Treat (chosen, rejected) pairs as a group with rewards (+1.0, -1.0)
                group_pi = torch.cat([pi_c_logps, pi_r_logps], dim=0)
                group_ref = torch.cat([ref_c_logps, ref_r_logps], dim=0)
                rewards = torch.cat(
                    [torch.ones_like(pi_c_logps), -torch.ones_like(pi_r_logps)], dim=0
                )
                loss = compute_grpo_loss(group_pi, group_ref, rewards, kl_coef=beta)
                margin = (pi_c_logps - pi_r_logps).detach().mean().item()
            else:
                loss, c_rew, r_rew = compute_dpo_loss(
                    pi_c_logps, pi_r_logps, ref_c_logps, ref_r_logps, beta=beta
                )
                margin = float((c_rew - r_rew).item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            margins.append(margin)

        last_loss = epoch_loss / max(len(loader), 1)
        last_margin = sum(margins) / max(len(margins), 1)
        print(f"{method.upper()} Epoch {epoch + 1} — Loss: {last_loss:.4f} | Reward Margin: {last_margin:.4f}")

    torch.save(get_lora_state_dict(model), adapter_path)
    meta = {
        "domain": domain,
        "alignment_method": method.lower(),
        "mode": "dora" if use_dora else "lora",
        "rank": rank,
        "alpha": alpha,
        "dpo_loss": round(last_loss, 4),
        "reward_margin": round(last_margin, 4),
        "samples": len(dataset),
        "aligned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path = domains_dir / "adapter_meta.json"
    if meta_path.exists():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            existing_meta.update(meta)
            meta = existing_meta
        except Exception:
            pass
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"✅ Aligned adapter saved to {adapter_path}")
    return meta


def main():
    parser = argparse.ArgumentParser(description="DPO & GRPO Alignment Trainer")
    parser.add_argument("--domain", type=str, default="medical")
    parser.add_argument("--method", type=str, default="dpo", choices=["dpo", "grpo"])
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--no_dora", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_alignment(
        domain=args.domain,
        method=args.method,
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        beta=args.beta,
        use_dora=not args.no_dora,
        device=device,
    )


if __name__ == "__main__":
    main()
