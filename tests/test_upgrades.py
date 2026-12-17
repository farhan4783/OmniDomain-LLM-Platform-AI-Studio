"""
Unit and integration tests for research-aligned upgrades:
- Grouped-Query Attention (GQA) & SDPA forward + KV cache streaming
- DoRA (Weight-Decomposed Low-Rank Adaptation) & zero-init equivalence
- Multi-LoRA weighted blending (LoRA-Hub style composition)
- Semantic Multi-Domain Query Router
- Hybrid BM25 RAG Retrieval & Dynamic Ingestion
- Evaluator metrics (Distinct-n, Tokenizer fidelity, Perplexity)
"""

import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from model import WebDevLLM
from tokenizer import WebDevTokenizer
from lora import (
    apply_lora_to_model,
    get_lora_state_dict,
    blend_lora_state_dicts,
    DoRALinear,
)
from domain_router import DomainRouter
from domain_manager import DomainManager
from rag_engine import DomainRAGEngine
from universal_card_generator import UniversalCardGenerator
from evaluator import compute_distinct_n, evaluate_tokenizer_fidelity, evaluate_perplexity


def test_gqa_and_sdpa_forward_and_stream():
    """Verify GQA (n_kv_heads < n_heads), SDPA forward pass, and token streaming."""
    model = WebDevLLM(
        vocab_size=500,
        d_model=128,
        n_layers=2,
        n_heads=8,
        n_kv_heads=2,
        d_ff=256,
        max_seq_length=128,
        use_sdpa=True,
    )
    x = torch.randint(0, 500, (2, 16))
    logits = model(x)
    assert logits.shape == (2, 16, 500)

    # Verify KV cache tensor has compressed n_kv_heads=2
    _, caches = model(x, use_cache=True)
    assert caches[0][0].shape == (2, 16, 2, 16)  # (batch, seq, n_kv_heads, head_dim)

    # Verify stream_generate yields expected token count
    tokens = list(model.stream_generate(x[:1, :4], max_length=5))
    assert len(tokens) == 5
    assert tokens[0].shape == (1, 1)


def test_dora_zero_init_equivalence_and_grad():
    """Verify DoRA matches base linear output at init and trains magnitude + direction."""
    base = torch.nn.Linear(64, 32, bias=True)
    dora = DoRALinear(base, rank=4, alpha=8.0, dropout=0.0)
    x = torch.randn(3, 10, 64)

    with torch.no_grad():
        base_out = base(x)
        dora_out = dora(x)
    assert torch.allclose(base_out, dora_out, atol=1e-5)

    # Verify DoRA injects magnitude + A + B and freezes base weight
    model = WebDevLLM(vocab_size=300, d_model=64, n_layers=2, n_heads=4, d_ff=128)
    layers = apply_lora_to_model(model, rank=4, alpha=8.0, use_dora=True)
    assert len(layers) == 4
    state = get_lora_state_dict(model)
    assert any("lora_magnitude" in k for k in state)
    assert any("lora_A" in k for k in state)
    assert not model.token_embedding.weight.requires_grad


def test_multi_lora_weighted_blending():
    """Verify weighted blending of two independent adapters."""
    m1 = WebDevLLM(vocab_size=300, d_model=64, n_layers=1, n_heads=4, d_ff=128)
    m2 = WebDevLLM(vocab_size=300, d_model=64, n_layers=1, n_heads=4, d_ff=128)
    apply_lora_to_model(m1, rank=4, alpha=8.0, use_dora=True)
    apply_lora_to_model(m2, rank=4, alpha=8.0, use_dora=True)

    d1 = {k: torch.ones_like(v) * 2.0 for k, v in get_lora_state_dict(m1).items()}
    d2 = {k: torch.ones_like(v) * 4.0 for k, v in get_lora_state_dict(m2).items()}
    blended = blend_lora_state_dicts([d1, d2], [0.5, 0.5])

    first_key = next(iter(blended))
    assert torch.allclose(blended[first_key], torch.ones_like(blended[first_key]) * 3.0)


def test_semantic_domain_router_cross_domain():
    """Verify router identifies multi-domain overlap on cross-disciplinary queries."""
    dm = DomainManager()
    primary, weights = dm.route_query(
        "Build a HIPAA compliant patient REST API secured against SQL injection and JWT attacks"
    )
    assert primary in ("medical", "legal", "cybersecurity", "webdev")
    assert len(weights) >= 2
    assert abs(sum(weights.values()) - 1.0) < 1e-2


def test_rag_retrieval_and_auto_card_generation(tmp_path):
    """Verify Hybrid BM25 RAG retrieval and dynamic ingestion."""
    rag = DomainRAGEngine()
    hits = rag.retrieve("Diabetic Ketoacidosis insulin potassium", domain_id="medical", top_k=2)
    assert len(hits) >= 1
    assert any("Ketoacidosis" in h["title"] or "DKA" in h["content"] for h in hits)

    # Test auto-routed multi-domain card generation
    gen = UniversalCardGenerator(rag_engine=rag)
    card = gen.generate_card("HIPAA Compliant Patient REST API", domain_id="auto")
    assert "detected_domains" in card
    assert len(card["detected_domains"]) >= 1
    assert "sources" in card
    assert len(card["sources"]) >= 1

    # Test dynamic ingestion into isolated tmp domain dir
    tmp_rag = DomainRAGEngine(domains_dir=tmp_path)
    tmp_rag.add_knowledge(
        domain_id="agriculture",
        title="Precision Drip Irrigation",
        content="Drip irrigation reduces water evaporation by 40% in arid climates.",
        tags=["irrigation", "water", "soil"],
    )
    ag_hits = tmp_rag.retrieve("water evaporation drip irrigation", domain_id="agriculture", top_k=1)
    assert len(ag_hits) == 1
    assert "40%" in ag_hits[0]["content"]


def test_evaluator_metrics():
    """Verify Distinct-n, Tokenizer indentation fidelity, and Perplexity computation."""
    assert compute_distinct_n(["a b c d", "a b e f"], n=1) > 0.5
    tok = WebDevTokenizer(vocab_size=500)
    tok.train(["def foo():\n    return 42", "const x = () => {\n  return 1;\n};"], verbose=False)
    fidelity = evaluate_tokenizer_fidelity(tok)
    assert fidelity["newline_preservation_rate"] == 1.0
    assert fidelity["indent_preservation_rate"] == 1.0

    model = WebDevLLM(vocab_size=len(tok), d_model=64, n_layers=1, n_heads=4, d_ff=128)
    ppl = evaluate_perplexity(model, tok, ["def foo():\n    return 42"], max_length=64)
    assert ppl["samples_evaluated"] == 1
    assert ppl["perplexity"] > 1.0
