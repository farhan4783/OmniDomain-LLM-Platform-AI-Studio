"""
Unified Multi-Domain Pretraining Script (Upgrade A: Priority 1)
Supports:
- Grouped-Query Attention (GQA) + PyTorch SDPA FlashAttention + Activation Checkpointing
- Lossless Byte-Level BPE Tokenizer (up to 32k+ vocab)
- Zero-padding Sequence Packing (PackedPretrainDataset)
- bfloat16 / float16 Automatic Mixed Precision + torch.compile
- Step-based Linear Warmup + Cosine LR Decay
- DistributedDataParallel (DDP) via torchrun
"""

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Optional, cast
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from model import WebDevLLM
from tokenizer import WebDevTokenizer
from dataset import WebDevDataModule, _read_texts_from_file
from config import (
    ModelConfig,
    TrainingConfig,
    DataConfig,
    SystemConfig,
    apply_model_preset,
    setup_directories,
)


def _setup_ddp():
    """Initialize DistributedDataParallel if launched via torchrun."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
        else:
            device = "cpu"
        return True, rank, local_rank, world_size, device
    return False, 0, 0, 1, SystemConfig.device


class Trainer:
    """Production Pretraining Loop with AMP (bf16/fp16), Sequence Packing, and DDP."""

    def __init__(
        self,
        model: WebDevLLM,
        tokenizer: WebDevTokenizer,
        data_module: WebDevDataModule,
        config: Any,
        device: str = "cuda",
        is_distributed: bool = False,
        rank: int = 0,
        local_rank: int = 0,
        total_steps_override: Optional[int] = None,
    ):
        self.raw_model: nn.Module = model.to(device)
        self.is_distributed = is_distributed
        self.rank = rank
        self.is_main_process = rank == 0

        if getattr(config, "use_compile", False) and hasattr(torch, "compile"):
            try:
                self.raw_model = cast(nn.Module, torch.compile(self.raw_model))
                if self.is_main_process:
                    print("Enabled torch.compile() graph optimization.")
            except Exception as exc:
                if self.is_main_process:
                    print(f"torch.compile notice: {exc}")

        if is_distributed:
            device_ids = [local_rank] if "cuda" in device else None
            self.model: nn.Module = DDP(self.raw_model, device_ids=device_ids)
        else:
            self.model: nn.Module = self.raw_model

        self.tokenizer = tokenizer
        self.data_module = data_module
        self.config = config
        self.device = device
        self.device_type = "cuda" if "cuda" in device else "cpu"

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            betas=(config.adam_beta1, config.adam_beta2),
            eps=config.adam_epsilon,
            weight_decay=config.weight_decay,
        )

        train_loader = self.data_module.train_dataloader()
        steps_per_epoch = max(1, len(train_loader) // max(1, config.gradient_accumulation_steps))
        self.total_steps = total_steps_override or max(1, steps_per_epoch * config.num_epochs)
        self.scheduler = self._create_scheduler(self.total_steps)

        self.criterion = nn.CrossEntropyLoss(
            ignore_index=tokenizer.special_token_ids["pad_token"]
        )

        # Mixed precision setup (supports bf16 on CUDA & CPU, fp16 + GradScaler on CUDA)
        amp_pref = getattr(config, "amp_dtype", "bfloat16")
        self.use_amp = bool(getattr(config, "use_amp", True))
        if self.device_type == "cuda":
            self.amp_dtype = torch.bfloat16 if (amp_pref == "bfloat16" and torch.cuda.is_bf16_supported()) else torch.float16
            self.scaler = torch.amp.GradScaler("cuda") if (self.use_amp and self.amp_dtype == torch.float16) else None
        else:
            # On CPU, use bf16 autocast only if explicitly requested via amp_dtype == 'bfloat16' and use_amp
            self.amp_dtype = torch.bfloat16
            self.use_amp = self.use_amp and amp_pref == "bfloat16" and hasattr(torch, "bfloat16")
            self.scaler = None

        self.writer = SummaryWriter(log_dir=DataConfig.tensorboard_dir) if self.is_main_process else None

        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")

    def _create_scheduler(self, total_steps: int):
        """Step-level linear warmup + cosine/linear decay scheduler."""
        warmup = min(getattr(self.config, "warmup_steps", 100), max(1, total_steps // 5))
        sched_type = getattr(self.config, "lr_scheduler", "cosine")

        if sched_type == "constant":
            return None

        def lr_lambda(step: int):
            if step < warmup:
                return float(step + 1) / float(max(1, warmup))
            progress = float(step - warmup) / float(max(1, total_steps - warmup))
            progress = min(max(progress, 0.0), 1.0)
            if sched_type == "linear":
                return max(0.1, 1.0 - 0.9 * progress)
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _compute_loss(self, batch) -> torch.Tensor:
        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)
        is_packed = batch.get("is_packed")
        # Packed dense blocks require no padding mask -> triggers SDPA is_causal=True
        if is_packed is not None and bool(is_packed.all().item()):
            attention_mask = None
        else:
            attention_mask = batch["attention_mask"].to(self.device)

        logits = self.model(input_ids, attention_mask=attention_mask)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        return self.criterion(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )

    def train_epoch(self, train_loader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        self.optimizer.zero_grad()

        iterator = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}") if self.is_main_process else train_loader
        accum_steps = max(1, self.config.gradient_accumulation_steps)

        for batch_idx, batch in enumerate(iterator):
            if self.use_amp:
                with torch.amp.autocast(device_type=self.device_type, dtype=self.amp_dtype):
                    raw_loss = self._compute_loss(batch)
                    loss = raw_loss / accum_steps
            else:
                raw_loss = self._compute_loss(batch)
                loss = raw_loss / accum_steps

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

                if self.is_main_process and self.writer is not None:
                    self.writer.add_scalar("train/loss", raw_loss.item(), self.global_step)
                    self.writer.add_scalar("train/lr", self.optimizer.param_groups[0]["lr"], self.global_step)

                if self.is_main_process and self.global_step % self.config.save_every_n_steps == 0:
                    self.save_checkpoint()

                if self.is_main_process and self.global_step % self.config.eval_every_n_steps == 0:
                    self.validate()
                    self.model.train()

            total_loss += float(raw_loss.item())
            num_batches += 1

            if self.is_main_process:
                iterator.set_postfix({
                    "loss": f"{raw_loss.item():.4f}",
                    "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
                })

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def validate(self) -> float:
        """Validate the model and compute perplexity."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        val_loader = self.data_module.val_dataloader()

        for batch in val_loader:
            if self.use_amp:
                with torch.amp.autocast(device_type=self.device_type, dtype=self.amp_dtype):
                    loss = self._compute_loss(batch)
            else:
                loss = self._compute_loss(batch)
            total_loss += float(loss.item())
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        perplexity = math.exp(min(avg_loss, 20.0))

        if self.is_main_process and self.writer is not None:
            self.writer.add_scalar("val/loss", avg_loss, self.global_step)
            self.writer.add_scalar("val/perplexity", perplexity, self.global_step)

        if self.is_main_process:
            print(f"\nValidation - Loss: {avg_loss:.4f}, Perplexity: {perplexity:.2f}")
            if avg_loss < self.best_val_loss:
                self.best_val_loss = avg_loss
                self.save_checkpoint(is_best=True)

        return avg_loss

    def train(self):
        """Main training loop."""
        if self.is_main_process:
            unwrapped = self._unwrap_model()
            print("Starting multi-domain pretraining...")
            print(f"Device: {self.device} | AMP: {self.use_amp} ({self.amp_dtype}) | DDP: {self.is_distributed}")
            print(
                f"Architecture: d_model={unwrapped.d_model}, heads={unwrapped.n_heads}, "
                f"kv_heads={unwrapped.n_kv_heads}, ctx={unwrapped.max_seq_length}, "
                f"params={unwrapped.count_parameters():,}"
            )

        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            train_loader = self.data_module.train_dataloader()
            if self.data_module.train_sampler is not None:
                self.data_module.train_sampler.set_epoch(epoch)

            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate() if self.is_main_process else 0.0

            if self.is_main_process:
                print(
                    f"\nEpoch {epoch + 1}/{self.config.num_epochs} | "
                    f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
                )
                self.generate_sample()

        if self.is_main_process:
            print("\nPretraining complete!")
            if self.writer is not None:
                self.writer.close()

    def _unwrap_model(self) -> WebDevLLM:
        m = self.raw_model
        return cast(WebDevLLM, getattr(m, "_orig_mod", m))

    @torch.no_grad()
    def generate_sample(self):
        """Generate a sample text to monitor training progress."""
        m = self._unwrap_model()
        m.eval()
        prompts = [
            "[DOMAIN: WEBDEV]\nUser: How do React Hooks work?",
            "[DOMAIN: MEDICAL]\nUser: What is the DKA protocol?",
            "[DOMAIN: FINANCE]\nUser: Explain DCF valuation.",
            "[DOMAIN: CYBERSECURITY]\nUser: Prevent SQL injection.",
        ]
        prompt = prompts[self.current_epoch % len(prompts)]
        input_ids = torch.tensor(
            self.tokenizer.encode(prompt, add_special_tokens=True),
            dtype=torch.long,
        ).unsqueeze(0).to(self.device)

        generated = m.generate(
            input_ids,
            max_length=48,
            temperature=0.8,
            top_k=40,
            top_p=0.95,
            eos_token_id=self.tokenizer.special_token_ids["eos_token"],
        )
        generated_text = self.tokenizer.decode(generated[0].tolist())
        print(f"\n=== Sample ({prompt.splitlines()[0]}) ===\n{generated_text[:240]}\n" + "=" * 50)

    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint with complete GQA & architecture metadata."""
        m = self._unwrap_model()
        model_cfg = {k: v for k, v in vars(ModelConfig).items() if not k.startswith("_")}
        model_cfg.update({
            "vocab_size": m.vocab_size,
            "d_model": m.d_model,
            "n_layers": len(m.transformer_blocks),
            "n_heads": m.n_heads,
            "n_kv_heads": m.n_kv_heads,
            "max_seq_length": m.max_seq_length,
            "use_sdpa": m.use_sdpa,
            "use_checkpointing": m.use_checkpointing,
        })
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": m.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "best_val_loss": self.best_val_loss,
            "config": {
                "model": model_cfg,
                "training": {k: v for k, v in vars(TrainingConfig).items() if not k.startswith("_")},
            },
        }

        checkpoint_path = DataConfig.checkpoint_dir / f"checkpoint_step_{self.global_step}.pt"
        torch.save(checkpoint, checkpoint_path)
        print(f"\nSaved checkpoint to {checkpoint_path}")

        if is_best:
            best_path = DataConfig.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"Saved best model to {best_path}")

        self._cleanup_checkpoints()

    def _cleanup_checkpoints(self):
        checkpoints = sorted(
            DataConfig.checkpoint_dir.glob("checkpoint_step_*.pt"),
            key=lambda x: int(x.stem.split("_")[-1]),
        )
        if len(checkpoints) > self.config.keep_last_n_checkpoints:
            for checkpoint in checkpoints[: -self.config.keep_last_n_checkpoints]:
                checkpoint.unlink()

    @classmethod
    def load_checkpoint(cls, checkpoint_path: Path, model, tokenizer, data_module, config, device):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        trainer = cls(model, tokenizer, data_module, config, device)
        trainer._unwrap_model().load_state_dict(checkpoint["model_state_dict"])
        trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scheduler_state_dict") and trainer.scheduler:
            trainer.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        trainer.current_epoch = checkpoint["epoch"]
        trainer.global_step = checkpoint["global_step"]
        trainer.best_val_loss = checkpoint["best_val_loss"]
        return trainer


def _resolve_corpus_paths(corpus_dir: Optional[Path] = None):
    """Prefer unified multi-domain pretrain splits if present, else fallback to processed/."""
    if corpus_dir is not None:
        base = Path(corpus_dir)
        return base / "train.jsonl", base / "val.jsonl", base / "test.jsonl"

    pretrain_dir = DataConfig.data_dir / "pretrain"
    if (pretrain_dir / "train.jsonl").exists():
        return pretrain_dir / "train.jsonl", pretrain_dir / "val.jsonl", pretrain_dir / "test.jsonl"

    return (
        DataConfig.processed_data_dir / "train.json",
        DataConfig.processed_data_dir / "val.json",
        DataConfig.processed_data_dir / "test.json",
    )


def main(
    preset: Optional[str] = None,
    retrain_tokenizer: bool = False,
    pack_sequences: Optional[bool] = None,
    corpus_dir: Optional[str] = None,
):
    """Main pretraining entry point (backward compatible with test_train.py)."""
    torch.manual_seed(SystemConfig.seed)
    setup_directories()
    is_ddp, rank, local_rank, _world_size, device = _setup_ddp()

    if preset:
        apply_model_preset(preset)

    train_path, val_path, test_path = _resolve_corpus_paths(Path(corpus_dir) if corpus_dir else None)

    if rank == 0:
        print(f"Initializing pretraining (corpus={train_path})...")

    tokenizer_path = DataConfig.tokenizer_dir
    if not retrain_tokenizer and (tokenizer_path / "vocab.json").exists():
        if rank == 0:
            print("Loading existing tokenizer...")
        tokenizer = WebDevTokenizer.load(tokenizer_path)
    else:
        if rank == 0:
            print("Training unified Byte-Level BPE tokenizer...")
            texts = _read_texts_from_file(train_path)
            tokenizer = WebDevTokenizer(
                vocab_size=ModelConfig.vocab_size,
                byte_level=getattr(ModelConfig, "byte_level_tokenizer", True),
            )
            tokenizer.train(texts, verbose=True, fast=True)
            tokenizer.save(tokenizer_path)
            if is_ddp:
                dist.barrier()
        else:
            if is_ddp:
                dist.barrier()
            tokenizer = WebDevTokenizer.load(tokenizer_path)

    ModelConfig.vocab_size = len(tokenizer)
    n_kv = getattr(ModelConfig, "n_kv_heads", ModelConfig.n_heads)
    if ModelConfig.n_heads % n_kv != 0:
        n_kv = ModelConfig.n_heads

    model = WebDevLLM(
        vocab_size=ModelConfig.vocab_size,
        d_model=ModelConfig.d_model,
        n_layers=ModelConfig.n_layers,
        n_heads=ModelConfig.n_heads,
        n_kv_heads=n_kv,
        d_ff=ModelConfig.d_ff,
        max_seq_length=ModelConfig.max_seq_length,
        dropout=ModelConfig.dropout,
        use_sdpa=getattr(ModelConfig, "use_sdpa", True),
        use_checkpointing=getattr(ModelConfig, "use_checkpointing", False),
    )

    use_packing = TrainingConfig.pack_sequences if pack_sequences is None else pack_sequences
    data_module = WebDevDataModule(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        tokenizer=tokenizer,
        batch_size=TrainingConfig.batch_size,
        max_length=ModelConfig.max_seq_length,
        num_workers=SystemConfig.num_workers,
        pack_sequences=use_packing,
        distributed=is_ddp,
    )
    data_module.setup()

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        data_module=data_module,
        config=TrainingConfig,
        device=device,
        is_distributed=is_ddp,
        rank=rank,
        local_rank=local_rank,
    )
    trainer.train()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified Multi-Domain GQA Backbone Pretraining")
    parser.add_argument("--preset", type=str, default=None, choices=["base_768", "small_384", "tiny_256"])
    parser.add_argument("--vocab_size", type=int, default=None)
    parser.add_argument("--max_seq_length", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--pack", action="store_true", help="Enable zero-padding sequence packing")
    parser.add_argument("--no_pack", action="store_true", help="Disable sequence packing")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile()")
    parser.add_argument("--checkpointing", action="store_true", help="Enable activation checkpointing")
    parser.add_argument("--no_amp", action="store_true", help="Disable AMP autocast")
    parser.add_argument("--retrain_tokenizer", action="store_true", help="Train a fresh Byte-Level BPE tokenizer")
    parser.add_argument("--corpus_dir", type=str, default=None, help="Directory with train/val/test JSONL")
    args = parser.parse_args()

    if args.preset:
        apply_model_preset(args.preset)
    if args.vocab_size is not None:
        ModelConfig.vocab_size = args.vocab_size
    if args.max_seq_length is not None:
        ModelConfig.max_seq_length = args.max_seq_length
    if args.checkpointing:
        ModelConfig.use_checkpointing = True
    if args.epochs is not None:
        TrainingConfig.num_epochs = args.epochs
    if args.batch_size is not None:
        TrainingConfig.batch_size = args.batch_size
    if args.grad_accum is not None:
        TrainingConfig.gradient_accumulation_steps = args.grad_accum
    if args.lr is not None:
        TrainingConfig.learning_rate = args.lr
    if args.compile:
        TrainingConfig.use_compile = True
    if args.no_amp:
        TrainingConfig.use_amp = False

    pack_flag = True if args.pack else (False if args.no_pack else None)
    main(
        preset=None,
        retrain_tokenizer=args.retrain_tokenizer,
        pack_sequences=pack_flag,
        corpus_dir=args.corpus_dir,
    )
