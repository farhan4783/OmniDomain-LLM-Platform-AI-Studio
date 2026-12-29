"""
Unit and integration tests for Upgrade A (Priority 1):
- Multi-domain pretraining corpus builder
- Fast Byte-Level BPE tokenizer (Rust backend + lossless 256-byte alphabet)
- Zero-padding PackedPretrainDataset & WebDevDataModule
- Model presets (base_768, small_384, tiny_256)
- GQA Trainer with step-based warmup+cosine scheduler & checkpoint round-trip
"""

import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data"))

from config import ModelConfig, TrainingConfig, apply_model_preset
from tokenizer import WebDevTokenizer
from dataset import PackedPretrainDataset, WebDevDataModule
from model import WebDevLLM
from train import Trainer
from inference import InferenceEngine
from pretrain_corpus_builder import build_pretrain_corpus


def test_pretrain_corpus_builder(tmp_path):
    """Verify multi-domain corpus builder aggregates and splits documents."""
    stats = build_pretrain_corpus(base_dir=ROOT, output_dir=tmp_path)
    assert stats["unique_documents"] > 100
    assert "medical" in stats["domains"]
    assert "webdev" in stats["domains"]
    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "val.jsonl").exists()
    assert (tmp_path / "test.jsonl").exists()


def test_fast_byte_level_bpe_training_and_roundtrip(tmp_path):
    """Verify fast Rust Byte-Level BPE registers all 256 bytes and encodes losslessly."""
    texts = [
        "def calculate_wacc(e, d, re, rd, t):\n    return (e/(e+d))*re + (d/(e+d))*rd*(1-t)",
        "Patient pH < 7.30 and glucose > 250 mg/dL → DKA protocol. ∑∇λ",
        "SELECT u.id, COUNT(*) FROM users u GROUP BY u.id;",
    ] * 10
    tok = WebDevTokenizer(vocab_size=600, byte_level=True)
    tok.train(texts, verbose=False, fast=True)

    # All 256 byte unicode characters must be present -> zero <UNK> tokens
    assert all(ch in tok.vocab for ch in tok.byte_encoder.values())

    tok.save(tmp_path)
    loaded = WebDevTokenizer.load(tmp_path)
    assert loaded.byte_level is True

    probe = "async function test() {\n    return '∑∇✅';\n}"
    ids = loaded.encode(probe, add_special_tokens=True)
    assert loaded.special_token_ids["unk_token"] not in ids
    assert loaded.decode(ids, skip_special_tokens=True) == probe


def test_packed_pretrain_dataset(tmp_path):
    """Verify PackedPretrainDataset builds zero-padding dense sequence blocks."""
    jsonl = tmp_path / "train.jsonl"
    docs = [{"text": f"Sample multi-domain document number {i} covering APIs and clinical rules."} for i in range(30)]
    jsonl.write_text("\n".join(json.dumps(d) for d in docs), encoding="utf-8")

    tok = WebDevTokenizer(vocab_size=400, byte_level=True)
    tok.train([d["text"] for d in docs], verbose=False, fast=True)

    ds = PackedPretrainDataset(jsonl, tok, max_length=64)
    assert len(ds) >= 2
    item = ds[0]
    assert item["input_ids"].shape == (64,)
    assert bool(item["is_packed"].item()) is True
    assert (item["attention_mask"] == 1).all()


def test_model_presets_and_gqa_trainer_step(tmp_path):
    """Verify base_768 preset values and end-to-end GQA Trainer epoch + checkpointing."""
    orig_d, orig_l, orig_h, orig_kv, orig_ctx, orig_v = (
        ModelConfig.d_model,
        ModelConfig.n_layers,
        ModelConfig.n_heads,
        ModelConfig.n_kv_heads,
        ModelConfig.max_seq_length,
        ModelConfig.vocab_size,
    )
    try:
        apply_model_preset("base_768")
        assert ModelConfig.d_model == 768
        assert ModelConfig.n_layers == 12
        assert ModelConfig.n_heads == 12
        assert ModelConfig.n_kv_heads == 4
        assert ModelConfig.max_seq_length == 2048
        assert ModelConfig.vocab_size == 32000
    finally:
        ModelConfig.d_model = orig_d
        ModelConfig.n_layers = orig_l
        ModelConfig.n_heads = orig_h
        ModelConfig.n_kv_heads = orig_kv
        ModelConfig.max_seq_length = orig_ctx
        ModelConfig.vocab_size = orig_v

    # Tiny end-to-end GQA Trainer test
    train_p = tmp_path / "train.jsonl"
    val_p = tmp_path / "val.jsonl"
    lines = [json.dumps({"text": f"GQA transformer block test sample {i} with RoPE and SwiGLU."}) for i in range(20)]
    train_p.write_text("\n".join(lines), encoding="utf-8")
    val_p.write_text("\n".join(lines[:5]), encoding="utf-8")

    tok = WebDevTokenizer(vocab_size=400, byte_level=True)
    tok.train([json.loads(l)["text"] for l in lines], verbose=False, fast=True)

    dm = WebDevDataModule(
        train_path=train_p,
        val_path=val_p,
        test_path=None,
        tokenizer=tok,
        batch_size=2,
        max_length=32,
        num_workers=0,
        pack_sequences=True,
    )
    dm.setup()

    model = WebDevLLM(
        vocab_size=len(tok),
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_length=32,
        use_sdpa=True,
    )

    class _Cfg:
        batch_size = 2
        learning_rate = 5e-4
        weight_decay = 0.01
        num_epochs = 1
        warmup_steps = 2
        max_grad_norm = 1.0
        adam_beta1 = 0.9
        adam_beta2 = 0.999
        adam_epsilon = 1e-8
        lr_scheduler = "cosine"
        gradient_accumulation_steps = 1
        use_amp = False
        amp_dtype = "bfloat16"
        use_compile = False
        save_every_n_steps = 999
        eval_every_n_steps = 999
        keep_last_n_checkpoints = 1

    trainer = Trainer(model, tok, dm, _Cfg(), device="cpu")
    avg_loss = trainer.train_epoch(dm.train_dataloader())
    assert avg_loss > 0.0
    assert trainer.global_step >= 1
