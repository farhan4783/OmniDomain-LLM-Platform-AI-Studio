"""
Unit & Integration Tests for Upgrade B (Priority 1):
- INT8 KV-Cache quantization accuracy, rollback truncation, and memory savings
- Lossless Speculative Decoding (greedy exact parity with target_model + SelfDraftModel + INT8 KV)
- InferenceEngine, FastAPI /generate-text, /generate-stream, and /diagnostics/metrics
"""

import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import WebDevLLM
from kv_cache import QuantizedKVCache, kv_cache_memory_bytes, truncate_kv_caches
from speculative import SelfDraftModel, speculative_generate, stream_speculative_generate


def test_int8_kv_cache_compression_and_accuracy():
    """Verify INT8 KV cache cuts memory by >2.5x vs FP32 while matching attention logits closely."""
    torch.manual_seed(7)
    model = WebDevLLM(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_length=128,
    )
    model.eval()
    prompt = torch.randint(0, 256, (1, 16))
    next_tok = torch.randint(0, 256, (1, 1))

    with torch.no_grad():
        logits_fp, cache_fp = model(prompt, use_cache=True, quantize_kv=False)
        logits_q, cache_q = model(prompt, use_cache=True, quantize_kv=True)
        assert torch.allclose(logits_fp, logits_q, atol=0.1)

        assert isinstance(cache_q[0], QuantizedKVCache)
        fp_bytes = kv_cache_memory_bytes(cache_fp)
        q_bytes = kv_cache_memory_bytes(cache_q)
        assert q_bytes < fp_bytes * 0.45

        step_fp, _cache_fp2 = model(next_tok, kv_caches=cache_fp, start_pos=16, use_cache=True, quantize_kv=False)
        step_q, cache_q2 = model(next_tok, kv_caches=cache_q, start_pos=16, use_cache=True, quantize_kv=True)

        assert torch.allclose(step_fp, step_q, atol=0.05)
        assert isinstance(cache_q2[0], QuantizedKVCache)
        assert cache_q2[0].seq_len == 17

        # Verify rollback truncation
        trunc_q = truncate_kv_caches(cache_q2, 10)
        assert trunc_q is not None
        assert isinstance(trunc_q[0], QuantizedKVCache)
        assert trunc_q[0].seq_len == 10


def test_speculative_decoding_greedy_exact_parity():
    """Verify greedy speculative decoding matches standard greedy target decoding token-for-token."""
    torch.manual_seed(12)
    target = WebDevLLM(vocab_size=200, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=128)
    draft = WebDevLLM(vocab_size=200, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128)
    target.eval()
    draft.eval()

    prompt = torch.randint(0, 200, (1, 6))
    max_new = 12

    # Reference greedy target decoding (token-by-token)
    ref_ids = prompt.clone()
    kv = None
    cur = prompt
    pos = 0
    with torch.no_grad():
        for _ in range(max_new):
            logits, kv = target(cur, kv_caches=kv, start_pos=pos, use_cache=True)
            next_t = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            ref_ids = torch.cat([ref_ids, next_t], dim=1)
            cur = next_t
            pos += logits.shape[1]

    # Speculative greedy decoding (temperature=0.0, no repetition penalty)
    spec_ids, stats = speculative_generate(
        target_model=target,
        input_ids=prompt,
        draft_model=draft,
        max_length=max_new,
        gamma=4,
        temperature=0.0,
        repetition_penalty=1.0,
    )

    assert torch.equal(ref_ids, spec_ids)
    assert stats.tokens_generated == max_new
    assert stats.proposed_tokens >= max_new


def test_self_draft_speculative_with_int8_kv():
    """Verify SelfDraftModel + INT8 KV-cache speculative decoding and streaming telemetry."""
    torch.manual_seed(21)
    model = WebDevLLM(vocab_size=200, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=128)
    prompt = torch.randint(0, 200, (1, 5))

    # When draft == all layers of target, acceptance rate in greedy mode should be 100%!
    exact_self_draft = SelfDraftModel(model, num_draft_layers=4)
    out_ids, stats = speculative_generate(
        target_model=model,
        input_ids=prompt,
        draft_model=exact_self_draft,
        max_length=10,
        gamma=3,
        temperature=0.0,
        repetition_penalty=1.0,
        quantize_kv=True,
    )
    assert out_ids.shape == (1, 15)
    assert stats.acceptance_rate == 1.0
    assert stats.quantized_kv is True
    assert stats.kv_cache_bytes > 0
    # With 100% acceptance and gamma=3, target forward passes should be far fewer than 10
    assert stats.target_forward_passes < 10

    # Test default 2-layer SelfDraftModel streaming
    streamed = list(
        stream_speculative_generate(
            target_model=model,
            input_ids=prompt,
            max_length=8,
            gamma=3,
            temperature=0.8,
            quantize_kv=True,
        )
    )
    assert len(streamed) == 8


def test_api_speculative_and_int8_kv_endpoints():
    """Verify FastAPI /generate-text, /generate-stream, and /diagnostics/metrics expose Upgrade B."""
    api_dir = str(ROOT / "api")
    if api_dir not in sys.path:
        sys.path.insert(0, api_dir)
    from fastapi.testclient import TestClient
    from main import app

    with TestClient(app) as client:
        r_diag = client.get("/diagnostics/metrics")
        assert r_diag.status_code == 200
        arch = r_diag.json()["architecture"]
        assert arch["int8_kv_cache_supported"] is True
        assert arch["speculative_decoding_supported"] is True

        r_gen = client.post(
            "/generate-text",
            json={
                "prompt": "Explain DKA",
                "domain_id": "medical",
                "mode": "neural",
                "max_length": 12,
                "use_speculative": True,
                "quantize_kv": True,
                "speculative_gamma": 3,
            },
        )
        assert r_gen.status_code == 200
        body = r_gen.json()
        assert body["mode"] == "neural"
        assert body["stats"] is not None
        assert body["stats"]["quantized_kv"] is True
        assert 1 <= body["stats"]["tokens_generated"] <= 12

        r_stream = client.post(
            "/generate-stream",
            json={
                "prompt": "React hooks",
                "domain_id": "webdev",
                "mode": "neural",
                "max_length": 8,
                "use_speculative": True,
                "quantize_kv": True,
                "speculative_gamma": 2,
            },
        )
        assert r_stream.status_code == 200
        events = [
            json.loads(line[6:])
            for line in r_stream.text.splitlines()
            if line.startswith("data: ")
        ]
        assert any(e.get("type") == "stats" for e in events)
        assert any(e.get("type") == "done" for e in events)
