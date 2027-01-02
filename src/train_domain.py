"""
Universal Domain Training & Fine-Tuning Script (LoRA & DoRA)
Allows fine-tuning the base transformer model for any vertical domain
(Healthcare, Legal, Finance, Cybersecurity, Education, etc.) using:
- LoRA or DoRA (Weight-Decomposed Low-Rank Adaptation)
- Prompt-Masked Supervised Fine-Tuning (SFT)
- Cosine LR Schedule with Linear Warmup & Gradient Accumulation
- Automatic Validation Split & Perplexity Tracking
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional, List, Dict, Any
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm

current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from model import WebDevLLM
from tokenizer import WebDevTokenizer
from config import ModelConfig, DataConfig
from lora import (
    apply_lora_to_model,
    get_lora_state_dict,
    load_lora_state_dict,
    print_trainable_parameters,
)
from moe_lora import apply_moe_lora_to_model, collect_moe_aux_loss, get_moe_state_dict
from replay_buffer import ReplayBufferManager


class DomainSFTDataset(Dataset):
    """
    Supervised Fine-Tuning (SFT) Dataset with Prompt Masking.
    Computes cross-entropy loss ONLY on assistant target tokens, not user prompt tokens.
    """

    def __init__(
        self,
        data_path: Optional[Path] = None,
        tokenizer: Optional[WebDevTokenizer] = None,
        max_length: int = 512,
        samples: Optional[List[Dict[str, Any]]] = None,
    ):
        if tokenizer is None:
            raise ValueError("tokenizer is required for DomainSFTDataset")
        self.tokenizer: WebDevTokenizer = tokenizer
        self.max_length = max_length
        self.samples = list(samples) if samples is not None else self._load_data(Path(data_path) if data_path else Path("."))

    def _load_data(self, data_path: Path):
        samples = []
        path = Path(data_path)

        if not path.exists():
            print(f"Dataset path {path} does not exist. Generating fallback samples...")
            return self._generate_fallback_samples()

        if path.suffix == ".jsonl":
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        samples.append(json.loads(line))
        elif path.suffix == ".json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    samples = data

        print(f"Loaded {len(samples)} domain training samples from {data_path}")
        return samples

    def _generate_fallback_samples(self):
        return [
            {
                "instruction": "Explain the primary diagnostic indicator.",
                "input": "Patient presents with persistent severe symptoms.",
                "output": "Clinical assessment requires evaluating vital signs, baseline blood chemistry, and immediate diagnostic imaging.",
            },
            {
                "instruction": "Outline risk mitigation protocols.",
                "input": "Critical compliance and operational boundaries.",
                "output": "Enforce strict verification checkpoints, audit logging, and peer-reviewed safety procedures.",
            },
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]

        instruction = item.get("instruction", item.get("prompt", ""))
        inp = item.get("input", "")
        output = item.get("output", item.get("response", item.get("text", "")))

        if inp:
            prompt = f"User: {instruction}\nInput: {inp}\nAssistant: "
        else:
            prompt = f"User: {instruction}\nAssistant: "

        prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        output_tokens = self.tokenizer.encode(output, add_special_tokens=False)

        bos_id = self.tokenizer.special_token_ids.get("bos_token", 2)
        eos_id = self.tokenizer.special_token_ids.get("eos_token", 3)
        pad_id = self.tokenizer.special_token_ids.get("pad_token", 0)

        input_ids = [bos_id] + prompt_tokens + output_tokens + [eos_id]
        labels = [-100] * (1 + len(prompt_tokens)) + output_tokens + [eos_id]

        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
            labels = labels[: self.max_length]

        pad_len = self.max_length - len(input_ids)
        if pad_len > 0:
            attention_mask = [1] * len(input_ids) + [0] * pad_len
            input_ids = input_ids + [pad_id] * pad_len
            labels = labels + [-100] * pad_len
        else:
            attention_mask = [1] * len(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def _build_warmup_cosine_scheduler(optimizer, total_steps: int, warmup_steps: int):
    """Linear warmup followed by cosine decay down to 10% LR."""
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_domain(
    domain: str,
    data_path: Optional[str] = None,
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 3e-4,
    use_lora: bool = True,
    use_dora: bool = False,
    use_moe: bool = False,
    num_experts: int = 4,
    top_k: int = 2,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    grad_accum: int = 1,
    target_modules: Optional[list] = None,
    device: str = "cpu",
    progress_callback=None,
    replay_ratio: float = 0.18,
    incremental: bool = True,
    domains_root: Optional[Path] = None,
):
    """Fine-tune the model for a designated domain using LoRA, DoRA, or Token-Level MoE-LoRA with replay buffer."""
    mode_label = (
        "MoE-LoRA"
        if use_moe
        else ("DoRA" if (use_lora and use_dora) else ("LoRA" if use_lora else "Full-SFT"))
    )
    print(f"\n{'='*60}")
    print(f"🚀 Domain Fine-Tuning: [{domain.upper()}] | Mode: {mode_label}")
    print(f"Device: {device} | Rank={lora_rank} | Alpha={lora_alpha} | Epochs={epochs} | Replay={replay_ratio:.0%}")
    print(f"{'='*60}\n")

    root_domains_dir = Path(domains_root) if domains_root else Path(__file__).parent.parent / "domains"
    domains_dir = root_domains_dir / domain
    domains_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Tokenizer
    tokenizer_path = DataConfig.tokenizer_dir
    if not (tokenizer_path / "vocab.json").exists():
        print("Tokenizer not found, creating baseline tokenizer...")
        tokenizer = WebDevTokenizer(vocab_size=ModelConfig.vocab_size)
        tokenizer.train(
            ["Hello world", "Function test", "Clinical diagnosis", "Financial report"],
            verbose=False,
        )
        tokenizer.save(tokenizer_path)
    else:
        tokenizer = WebDevTokenizer.load(tokenizer_path)

    # 2. Initialize Model with auto-detected checkpoint architecture
    checkpoint_path = DataConfig.checkpoint_dir / "best_model.pt"
    d_model = ModelConfig.d_model
    n_layers = ModelConfig.n_layers
    n_heads = ModelConfig.n_heads
    n_kv_heads = getattr(ModelConfig, "n_kv_heads", n_heads)
    d_ff = ModelConfig.d_ff
    max_seq_length = ModelConfig.max_seq_length

    ckpt = None
    if checkpoint_path.exists():
        try:
            ckpt = torch.load(checkpoint_path, map_location=device)
            m_cfg = ckpt.get("config", {}).get("model", {})
            if m_cfg:
                d_model = m_cfg.get("d_model", d_model)
                n_layers = m_cfg.get("n_layers", n_layers)
                n_heads = m_cfg.get("n_heads", n_heads)
                n_kv_heads = m_cfg.get("n_kv_heads", n_heads)
                d_ff = m_cfg.get("d_ff", d_ff)
                max_seq_length = m_cfg.get("max_seq_length", max_seq_length)
        except Exception as e:
            print(f"Notice inspecting checkpoint config: {e}")

    model = WebDevLLM(
        vocab_size=len(tokenizer),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_ff=d_ff,
        max_seq_length=max_seq_length,
        dropout=0.05,
    )

    if ckpt is not None:
        print(f"Loading base model checkpoint from {checkpoint_path}...")
        try:
            state_dict = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state_dict, strict=False)
            print(f"Base model weights loaded (d_model={d_model}, layers={n_layers}).")
        except Exception as e:
            print(f"Notice loading base checkpoint weights: {e}")

    model.to(device)

    # 3. Apply MoE-LoRA / DoRA / LoRA (with optional incremental warm-start)
    incremental_resumed = False
    existing_adapter_path = domains_dir / "adapter.pt"
    if use_moe:
        targets = target_modules or ["W_q", "W_v"]
        apply_moe_lora_to_model(
            model,
            target_modules=targets,
            num_experts=num_experts,
            top_k=top_k,
            rank=lora_rank,
            alpha=lora_alpha,
        )
        if incremental and existing_adapter_path.exists():
            try:
                saved = torch.load(existing_adapter_path, map_location=device)
                if any("experts_A" in k for k in saved.keys()):
                    model_params = dict(model.named_parameters())
                    loaded = 0
                    for k, v in saved.items():
                        if k in model_params and model_params[k].shape == v.shape:
                            model_params[k].data.copy_(v.to(device))
                            loaded += 1
                    incremental_resumed = loaded > 0
            except Exception as e:
                print(f"Notice resuming MoE adapter: {e}")
        print_trainable_parameters(model)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.01)
    elif use_lora:
        targets = target_modules or ["W_q", "W_v"]
        apply_lora_to_model(
            model,
            target_modules=targets,
            rank=lora_rank,
            alpha=lora_alpha,
            use_dora=use_dora,
        )
        if incremental and existing_adapter_path.exists():
            try:
                saved = torch.load(existing_adapter_path, map_location=device)
                is_saved_dora = any("lora_magnitude" in k for k in saved.keys())
                is_saved_moe = any("experts_A" in k for k in saved.keys())
                if not is_saved_moe and is_saved_dora == use_dora:
                    load_lora_state_dict(model, saved)
                    incremental_resumed = True
            except Exception as e:
                print(f"Notice resuming LoRA/DoRA adapter: {e}")
        print_trainable_parameters(model)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())

    # 4. Prepare Dataset, Mix Continual Learning Replay Buffer & Optional Validation Split
    resolved_data_path = Path(data_path) if data_path is not None else (domains_dir / "train.jsonl")

    raw_dataset = DomainSFTDataset(
        resolved_data_path, tokenizer=tokenizer, max_length=max_seq_length
    )
    replay_mgr = ReplayBufferManager(domains_dir=root_domains_dir)
    mixed_samples, replay_stats = replay_mgr.build_continual_dataset(
        domain_id=domain,
        current_samples=raw_dataset.samples,
        replay_ratio=replay_ratio,
    )
    if replay_stats["replay_samples_mixed"] > 0:
        print(
            f"🔁 Continual Replay Buffer: mixed {replay_stats['replay_samples_mixed']} historical/anchor samples "
            f"({replay_stats['effective_replay_ratio']:.1%}) -> total {replay_stats['total_samples']} samples"
        )
    full_dataset = DomainSFTDataset(
        tokenizer=tokenizer, max_length=max_seq_length, samples=mixed_samples
    )

    val_loader = None
    if len(full_dataset) >= 5:
        val_size = max(1, int(0.2 * len(full_dataset)))
        train_size = len(full_dataset) - val_size
        gen = torch.Generator().manual_seed(42)
        train_ds, val_ds = random_split(full_dataset, [train_size, val_size], generator=gen)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    else:
        train_loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=True)

    total_optim_steps = max(1, (len(train_loader) * epochs) // max(1, grad_accum))
    warmup_steps = max(1, int(0.1 * total_optim_steps))
    scheduler = _build_warmup_cosine_scheduler(optimizer, total_optim_steps, warmup_steps)

    # 5. Training Loop
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    final_train_loss = 0.0
    final_val_loss = None

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for step_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids, attention_mask=attention_mask)
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss = criterion(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
            if use_moe:
                loss = loss + collect_moe_aux_loss(model)
            scaled_loss = loss / max(1, grad_accum)
            scaled_loss.backward()

            if (step_idx + 1) % max(1, grad_accum) == 0 or (step_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            epoch_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            })

        final_train_loss = epoch_loss / max(num_batches, 1)
        msg = f"Epoch {epoch + 1} — Train Loss: {final_train_loss:.4f}"

        if val_loader is not None:
            model.eval()
            v_loss = 0.0
            v_batches = 0
            with torch.no_grad():
                for v_batch in val_loader:
                    v_ids = v_batch["input_ids"].to(device)
                    v_mask = v_batch["attention_mask"].to(device)
                    v_lbl = v_batch["labels"].to(device)
                    v_logits = model(v_ids, attention_mask=v_mask)
                    s_logits = v_logits[..., :-1, :].contiguous()
                    s_lbl = v_lbl[..., 1:].contiguous()
                    v_loss += criterion(s_logits.view(-1, s_logits.size(-1)), s_lbl.view(-1)).item()
                    v_batches += 1
            final_val_loss = v_loss / max(v_batches, 1)
            val_ppl = math.exp(min(final_val_loss, 20.0))
            msg += f" | Val Loss: {final_val_loss:.4f} | Val PPL: {val_ppl:.2f}"

        print(msg)
        if progress_callback is not None:
            progress_callback({
                "epoch": epoch + 1,
                "epochs": epochs,
                "train_loss": round(final_train_loss, 4),
                "val_loss": round(final_val_loss, 4) if final_val_loss is not None else None,
                "val_perplexity": round(math.exp(min(final_val_loss, 20.0)), 2) if final_val_loss is not None else None,
            })

    # 6. Save Domain Artifacts & Metadata
    meta = {
        "domain": domain,
        "mode": "moe_lora" if use_moe else ("dora" if (use_lora and use_dora) else ("lora" if use_lora else "full")),
        "rank": lora_rank if (use_lora or use_moe) else None,
        "alpha": lora_alpha if (use_lora or use_moe) else None,
        "num_experts": num_experts if use_moe else None,
        "top_k": top_k if use_moe else None,
        "epochs": epochs,
        "samples": len(full_dataset),
        "replay_ratio": replay_stats["effective_replay_ratio"],
        "replay_samples_mixed": replay_stats["replay_samples_mixed"],
        "replay_buffer_size": replay_stats["replay_buffer_size"],
        "incremental_resumed": incremental_resumed,
        "trainable_params": trainable_count,
        "total_params": total_count,
        "trainable_pct": round(100.0 * trainable_count / max(total_count, 1), 4),
        "final_train_loss": round(final_train_loss, 4),
        "final_val_loss": round(final_val_loss, 4) if final_val_loss is not None else None,
        "val_perplexity": round(math.exp(min(final_val_loss, 20.0)), 2) if final_val_loss is not None else None,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    with open(domains_dir / "adapter_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if use_moe:
        adapter_path = domains_dir / "adapter.pt"
        torch.save(get_moe_state_dict(model), adapter_path)
        print(f"\n✅ MoE-LoRA Domain Adapter saved to: {adapter_path}")
    elif use_lora:
        adapter_path = domains_dir / "adapter.pt"
        lora_weights = get_lora_state_dict(model)
        torch.save(lora_weights, adapter_path)
        print(f"\n✅ {mode_label} Domain Adapter saved to: {adapter_path}")
    else:
        model_path = domains_dir / "checkpoint.pt"
        torch.save({"model_state_dict": model.state_dict()}, model_path)
        print(f"\n✅ Domain Checkpoint saved to: {model_path}")

    return meta


def main():
    parser = argparse.ArgumentParser(description="Universal Domain Fine-Tuning (LoRA / DoRA / MoE-LoRA)")
    parser.add_argument("--domain", type=str, default="medical", help="Domain identifier")
    parser.add_argument("--data", type=str, default=None, help="Path to JSON/JSONL dataset")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--no_lora", action="store_true", help="Disable LoRA and train full model")
    parser.add_argument("--dora", action="store_true", help="Use DoRA (Weight-Decomposed LoRA)")
    parser.add_argument("--moe", action="store_true", help="Use Token-Level MoE-LoRA")
    parser.add_argument("--num_experts", type=int, default=4, help="Number of MoE experts")
    parser.add_argument("--top_k", type=int, default=2, help="Top-K experts activated per token")
    parser.add_argument("--rank", type=int, default=16, help="LoRA/DoRA/MoE rank")
    parser.add_argument("--alpha", type=float, default=32.0, help="Scaling alpha")
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--replay_ratio", type=float, default=0.18, help="Continual replay mix ratio (0.15-0.20 recommended)")
    parser.add_argument("--no_replay", action="store_true", help="Disable continual replay buffer mixing")
    parser.add_argument("--no_incremental", action="store_true", help="Start adapter fresh instead of resuming existing adapter.pt")

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_domain(
        domain=args.domain,
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        use_lora=not args.no_lora,
        use_dora=args.dora,
        use_moe=args.moe,
        num_experts=args.num_experts,
        top_k=args.top_k,
        lora_rank=args.rank,
        lora_alpha=args.alpha,
        grad_accum=args.grad_accum,
        device=device,
        replay_ratio=0.0 if args.no_replay else args.replay_ratio,
        incremental=not args.no_incremental,
    )


if __name__ == "__main__":
    main()
