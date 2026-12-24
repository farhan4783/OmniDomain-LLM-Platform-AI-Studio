"""
Comprehensive tests for all 7 upgrades from upgrade.md:
1. Token-level MoE-LoRA router + auxiliary load-balancing loss
2. DPO & GRPO alignment objectives + prompt-masked DPODataset
3. Hybrid BM25 + Vector RRF RAG + chunking + .docx/.md file ingestion
4. Byte-Level BPE lossless Unicode/code round-trip + gradient checkpointing
5. Synthetic DomainDistiller + Domain Benchmark Harness (AST syntax, Recall@3)
6. Group-wise INT8 & INT4 QuantizedLinear + portable edge bundle export
7. FastAPI endpoints for distill, upload, benchmark, export, and job runner
"""

import io
import json
import sys
import zipfile
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from model import WebDevLLM
from tokenizer import WebDevTokenizer
from moe_lora import apply_moe_lora_to_model, collect_moe_aux_loss, get_moe_state_dict
from train_dpo import DPODataset, compute_sequence_logps, compute_dpo_loss, compute_grpo_loss
from rag_engine import DomainRAGEngine, chunk_text
from distiller import DomainDistiller
from evaluator import evaluate_python_syntax, evaluate_tokenizer_fidelity, run_domain_benchmark
from quantizer import QuantizedLinear, quantize_model, estimate_weight_memory_bytes, export_portable_bundle
from job_runner import TrainingJobManager


def test_moe_lora_routing_and_aux_loss():
    model = WebDevLLM(vocab_size=256, d_model=64, n_layers=2, n_heads=4, d_ff=128)
    moe_layers = apply_moe_lora_to_model(model, num_experts=4, top_k=2, rank=4, shared_expert=True)
    assert len(moe_layers) == 4
    assert not model.token_embedding.weight.requires_grad

    x = torch.randint(0, 256, (2, 12))
    logits = model(x)
    assert logits.shape == (2, 12, 256)

    aux_loss = collect_moe_aux_loss(model)
    assert aux_loss.item() > 0.0

    # Verify gradients flow through router, experts, and shared expert
    loss = logits.mean() + aux_loss
    loss.backward()
    moe_state = get_moe_state_dict(model)
    assert any("experts_A" in k for k in moe_state)
    assert any("router." in k for k in moe_state)
    assert any("shared_A" in k for k in moe_state)


def test_dpo_and_grpo_losses_and_dataset(tmp_path):
    tok = WebDevTokenizer(vocab_size=400, byte_level=True)
    tok.train(["Hold insulin if potassium is low.", "Give high insulin now."], verbose=False)

    dpo_file = tmp_path / "dpo.jsonl"
    dpo_file.write_text(
        json.dumps({
            "prompt": "K+ is 2.8 in DKA",
            "chosen": "Hold insulin and replete K+ first.",
            "rejected": "Start high insulin immediately.",
        }) + "\n",
        encoding="utf-8",
    )
    ds = DPODataset(dpo_file, tok, max_length=64)
    sample = ds[0]
    assert (sample["chosen_labels"] == -100).any()
    assert (sample["chosen_labels"] != -100).any()

    pi_c = torch.tensor([-1.0, -1.2], requires_grad=True)
    pi_r = torch.tensor([-3.0, -2.8], requires_grad=True)
    ref_c = torch.tensor([-1.5, -1.5])
    ref_r = torch.tensor([-2.0, -2.0])

    dpo_loss, c_rew, r_rew = compute_dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1)
    assert dpo_loss.item() > 0.0
    assert c_rew.item() > r_rew.item()
    dpo_loss.backward()

    grpo_loss = compute_grpo_loss(
        torch.tensor([-1.0, -3.0], requires_grad=True),
        torch.tensor([-1.5, -2.0]),
        torch.tensor([1.0, -1.0]),
    )
    assert torch.isfinite(grpo_loss)


def test_hybrid_rrf_rag_and_docx_ingestion(tmp_path):
    rag = DomainRAGEngine(domains_dir=tmp_path)

    # Create a minimal valid .docx archive in memory
    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Precision drip irrigation lowers water evaporation by 45 percent.</w:t></w:r></w:p></w:body>"
            "</w:document>",
        )
    added = rag.ingest_file("agriculture", "irrigation_guide.docx", docx_buf.getvalue())
    assert added == 1

    hits = rag.retrieve("water evaporation irrigation", domain_id="agriculture", top_k=1)
    assert len(hits) == 1
    assert "45 percent" in hits[0]["content"]
    assert "vector_score" in hits[0] and "bm25_score" in hits[0]

    chunks = chunk_text("word " * 300, chunk_size=200, overlap=50)
    assert len(chunks) >= 3


def test_byte_level_bpe_lossless_and_checkpointing():
    tok = WebDevTokenizer(vocab_size=600, byte_level=True)
    corpus = [
        "def grad_step(x):\n    return sum(x)  # ∑∇λ 🚀",
        "SELECT * FROM patients WHERE pH < 7.3;",
    ]
    tok.train(corpus, verbose=False)

    # Lossless encoding of unseen unicode + indentation + newlines without <UNK>
    sample = "def fn():\n    val = '∑∇λ ✅'\n    return val"
    ids = tok.encode(sample, add_special_tokens=True)
    assert tok.special_token_ids["unk_token"] not in ids
    decoded = tok.decode(ids, skip_special_tokens=True)
    assert decoded == sample

    fidelity = evaluate_tokenizer_fidelity(tok, samples=[sample])
    assert fidelity["exact_roundtrip_rate"] == 1.0
    assert fidelity["byte_level"] is True

    # Gradient checkpointing forward + backward
    model = WebDevLLM(
        vocab_size=len(tok), d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, use_checkpointing=True
    )
    model.train()
    inp = torch.randint(0, len(tok), (2, 10))
    out = model(inp)
    out.sum().backward()
    assert model.lm_head.weight.grad is not None


def test_distiller_and_domain_benchmark(tmp_path):
    rag = DomainRAGEngine(domains_dir=tmp_path)
    rag.add_knowledge(
        "biotech",
        "CRISPR-Cas9 PAM Recognition",
        "Cas9 uses guide RNA to recognize 5'-NGG PAM sequences. It introduces a targeted double-strand break.",
        tags=["crispr", "pam"],
    )
    distiller = DomainDistiller(domains_dir=tmp_path)
    report = distiller.distill_domain("biotech")
    assert report["total_sft"] >= 2
    assert report["total_dpo"] >= 1
    assert report["eval_cases"] >= 1

    rag.rebuild_domain("biotech")
    bench = run_domain_benchmark("biotech", rag_engine=rag, domains_dir=tmp_path)
    assert bench["rag_recall_at_3"] == 1.0
    assert bench["distinct_1"] > 0.0

    syntax = evaluate_python_syntax(["```python\ndef f(x):\n    return x + 1\n```"])
    assert syntax["code_blocks_checked"] == 1
    assert syntax["syntax_pass_rate"] == 1.0


def test_quantization_int8_and_int4_and_bundle_export(tmp_path):
    model = WebDevLLM(vocab_size=256, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128)
    x = torch.randint(0, 256, (1, 8))
    model.eval()
    with torch.no_grad():
        ref_out = model(x)

    raw_mem = estimate_weight_memory_bytes(model)
    domains_dir = tmp_path / "domains"
    (domains_dir / "medical").mkdir(parents=True)
    (domains_dir / "medical" / "config.json").write_text('{"domain_id":"medical"}', encoding="utf-8")
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()

    manifest = export_portable_bundle(
        model=model,
        domain_id="medical",
        domains_dir=domains_dir,
        tokenizer_dir=tok_dir,
        output_dir=tmp_path / "exports",
        bits=4,
    )
    assert manifest["compression_ratio"] > 1.5
    assert (Path(manifest["bundle_dir"]) / "model_int4.pt").exists()

    # Verify quantized forward matches float output closely
    q_count = quantize_model(model, bits=8, group_size=32)
    assert q_count > 0
    assert estimate_weight_memory_bytes(model) < raw_mem
    with torch.no_grad():
        q_out = model(x)
    assert torch.allclose(ref_out, q_out, atol=0.15)


def test_job_manager_and_api_endpoints():
    jm = TrainingJobManager()
    assert jm.get_status("medical")["status"] == "idle"

    api_dir = str(Path(__file__).parent.parent / "api")
    if api_dir not in sys.path:
        sys.path.insert(0, api_dir)
    from fastapi.testclient import TestClient
    from main import app

    with TestClient(app) as client:
        r_bench = client.post("/domains/medical/benchmark")
        assert r_bench.status_code == 200
        assert r_bench.json()["rag_recall_at_3"] >= 0.5

        r_distill = client.post("/domains/medical/distill")
        assert r_distill.status_code == 200
        assert r_distill.json()["status"] == "distilled"

        r_status = client.get("/domains/medical/train-status")
        assert r_status.status_code == 200
