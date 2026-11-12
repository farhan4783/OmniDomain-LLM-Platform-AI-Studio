"""
Universal Domain Training & Fine-Tuning Script
Allows fine-tuning the base transformer model for any vertical domain
(Healthcare, Legal, Finance, Cybersecurity, Education, etc.) using LoRA or full-rank SFT.
"""

import argparse
import json
import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Ensure src is on path
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from model import WebDevLLM
from tokenizer import WebDevTokenizer
from config import ModelConfig, TrainingConfig, DataConfig, SystemConfig
from lora import apply_lora_to_model, get_lora_state_dict, print_trainable_parameters


class DomainSFTDataset(Dataset):
    """
    Supervised Fine-Tuning (SFT) Dataset with Prompt Masking.
    Computes cross-entropy loss ONLY on assistant target tokens, not user prompt tokens.
    """

    def __init__(self, data_path: Path, tokenizer: WebDevTokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self._load_data(data_path)

    def _load_data(self, data_path: Path):
        samples = []
        path = Path(data_path)
        
        if not path.exists():
            print(f"Dataset path {path} does not exist. Generating synthetic fallback samples...")
            return self._generate_fallback_samples()

        if path.suffix == '.jsonl':
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        samples.append(json.loads(line))
        elif path.suffix == '.json':
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    samples = data

        print(f"Loaded {len(samples)} domain training samples from {data_path}")
        return samples

    def _generate_fallback_samples(self):
        """Generate demo samples if user hasn't supplied dataset file yet"""
        return [
            {
                "instruction": "Explain the primary diagnostic indicator.",
                "input": "Patient presents with persistent severe symptoms.",
                "output": "Clinical assessment requires evaluating vital signs, baseline blood chemistry, and immediate diagnostic imaging."
            },
            {
                "instruction": "Outline risk mitigation protocols.",
                "input": "Critical compliance and operational boundaries.",
                "output": "Enforce strict verification checkpoints, audit logging, and peer-reviewed safety procedures."
            }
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

        # BOS + prompt + output + EOS
        bos_id = self.tokenizer.special_token_ids.get("bos_token", 2)
        eos_id = self.tokenizer.special_token_ids.get("eos_token", 3)
        pad_id = self.tokenizer.special_token_ids.get("pad_token", 0)

        input_ids = [bos_id] + prompt_tokens + output_tokens + [eos_id]
        
        # Mask prompt tokens in labels with -100 so loss is computed ONLY on the assistant's answer
        labels = [-100] * (1 + len(prompt_tokens)) + output_tokens + [eos_id]

        # Truncate to max_length
        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
            labels = labels[:self.max_length]

        # Padding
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
            "labels": torch.tensor(labels, dtype=torch.long)
        }


def train_domain(
    domain: str,
    data_path: Optional[str] = None,
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 3e-4,
    use_lora: bool = True,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    device: str = "cpu"
):
    """Fine-tune the model for a designated domain"""
    print(f"\n{'='*60}")
    print(f"🚀 Starting Domain Fine-Tuning for: [{domain.upper()}]")
    print(f"Device: {device} | LoRA: {use_lora} (r={lora_rank}, alpha={lora_alpha}) | Epochs: {epochs}")
    print(f"{'='*60}\n")

    domains_dir = Path(__file__).parent.parent / "domains" / domain
    domains_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Tokenizer
    tokenizer_path = DataConfig.tokenizer_dir
    if not (tokenizer_path / "vocab.json").exists():
        print("Tokenizer not found, creating baseline tokenizer...")
        tokenizer = WebDevTokenizer(vocab_size=ModelConfig.vocab_size)
        tokenizer.train(["Hello world", "Function test", "Clinical diagnosis", "Financial report"], verbose=False)
        tokenizer.save(tokenizer_path)
    else:
        tokenizer = WebDevTokenizer.load(tokenizer_path)

    # 2. Initialize Model with auto-detected checkpoint architecture
    checkpoint_path = DataConfig.checkpoint_dir / "best_model.pt"
    d_model = ModelConfig.d_model
    n_layers = ModelConfig.n_layers
    n_heads = ModelConfig.n_heads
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
                d_ff = m_cfg.get("d_ff", d_ff)
                max_seq_length = m_cfg.get("max_seq_length", max_seq_length)
        except Exception as e:
            print(f"Notice inspecting checkpoint config: {e}")

    model = WebDevLLM(
        vocab_size=len(tokenizer),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_length=max_seq_length,
        dropout=0.05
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

    # 3. Apply LoRA (Parameter-Efficient Domain Adapter)
    if use_lora:
        apply_lora_to_model(model, target_modules=["W_q", "W_v"], rank=lora_rank, alpha=lora_alpha)
        print_trainable_parameters(model)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # 4. Prepare Dataset
    if data_path is None:
        data_path = domains_dir / "train.jsonl"

    dataset = DomainSFTDataset(Path(data_path), tokenizer=tokenizer, max_length=ModelConfig.max_seq_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 5. Training Loop
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    model.train()

    for epoch in range(epochs):
        epoch_loss = 0.0
        num_batches = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}")

        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask=attention_mask)

            # Shift logits and labels for next token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss = criterion(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = epoch_loss / max(num_batches, 1)
        print(f"Epoch {epoch + 1} completed — Average Loss: {avg_loss:.4f}")

    # 6. Save Domain Artifacts
    if use_lora:
        adapter_path = domains_dir / "adapter.pt"
        lora_weights = get_lora_state_dict(model)
        torch.save(lora_weights, adapter_path)
        print(f"\n✅ LoRA Domain Adapter saved successfully to: {adapter_path}")
    else:
        model_path = domains_dir / "checkpoint.pt"
        torch.save({"model_state_dict": model.state_dict()}, model_path)
        print(f"\n✅ Domain Checkpoint saved successfully to: {model_path}")

    print(f"Domain [{domain.upper()}] is ready for serving and live inference!")


def main():
    parser = argparse.ArgumentParser(description="Universal Domain Fine-Tuning for LLM")
    parser.add_argument("--domain", type=str, default="medical", help="Domain identifier (medical, legal, finance, etc.)")
    parser.add_argument("--data", type=str, default=None, help="Path to instruction JSON/JSONL dataset")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--no_lora", action="store_true", help="Disable LoRA and train full model")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--alpha", type=float, default=32.0, help="LoRA alpha scaling factor")

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_domain(
        domain=args.domain,
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        use_lora=not args.no_lora,
        lora_rank=args.rank,
        lora_alpha=args.alpha,
        device=device
    )


if __name__ == "__main__":
    main()
