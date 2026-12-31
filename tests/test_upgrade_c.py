"""
Unit & Integration Tests for Upgrade C (Priority 2):
- Heterogeneous LoRA / DoRA / Token-Level MoE-LoRA / base hot-swapping in DomainManager
- Thread-safe concurrent multi-tenant execution (request-scoped ContextVar isolation)
- SGMV/Punica-style per-sample batched multi-tenant routing
- Live MoE-LoRA expert usage telemetry in InferenceEngine & FastAPI endpoints
"""

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import WebDevLLM
from lora import apply_lora_to_model, get_lora_state_dict
from moe_lora import apply_moe_lora_to_model, get_moe_state_dict
from domain_manager import DomainManager


def _make_tiny_model(seed: int = 42) -> WebDevLLM:
    torch.manual_seed(seed)
    model = WebDevLLM(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_length=64,
    )
    model.eval()
    return model


def _build_heterogeneous_domains(tmp_path: Path, base_model: WebDevLLM) -> Path:
    domains_dir = tmp_path / "domains"
    for d_id, name in [
        ("medical", "Medical"),
        ("cybersecurity", "Cybersecurity"),
        ("webdev", "WebDev"),
    ]:
        d_dir = domains_dir / d_id
        d_dir.mkdir(parents=True, exist_ok=True)
        with open(d_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump({"domain_id": d_id, "display_name": name, "default_topics": [name]}, f)

    # 1. Train-like DoRA adapter for medical with non-zero B weights
    dora_model = copy.deepcopy(base_model)
    apply_lora_to_model(dora_model, rank=4, alpha=8.0, use_dora=True)
    with torch.no_grad():
        for name, param in dora_model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.15)
    torch.save(get_lora_state_dict(dora_model), domains_dir / "medical" / "adapter.pt")
    with open(domains_dir / "medical" / "adapter_meta.json", "w", encoding="utf-8") as f:
        json.dump({"mode": "dora", "rank": 4, "alpha": 8.0}, f)

    # 2. MoE-LoRA adapter for cybersecurity with non-zero experts_B & shared_B
    moe_model = copy.deepcopy(base_model)
    apply_moe_lora_to_model(moe_model, rank=4, alpha=8.0, num_experts=4, top_k=2, shared_expert=True)
    with torch.no_grad():
        for name, param in moe_model.named_parameters():
            if "experts_B" in name or "shared_B" in name:
                param.normal_(0.0, 0.15)
    torch.save(get_moe_state_dict(moe_model), domains_dir / "cybersecurity" / "adapter.pt")
    with open(domains_dir / "cybersecurity" / "adapter_meta.json", "w", encoding="utf-8") as f:
        json.dump({"mode": "moe_lora", "rank": 4, "alpha": 8.0, "num_experts": 4, "top_k": 2}, f)

    return domains_dir


def test_heterogeneous_dora_moe_base_hotswap(tmp_path):
    """DomainManager preloads & hot-swaps DoRA, MoE-LoRA, and unadapted base cleanly."""
    base_model = _make_tiny_model(11)
    x = torch.randint(0, 128, (1, 10))
    with torch.no_grad():
        pure_base_logits = base_model(x, use_cache=False)

    domains_dir = _build_heterogeneous_domains(tmp_path, base_model)
    serving_model = copy.deepcopy(base_model)
    dm = DomainManager(domains_dir=domains_dir, model=serving_model, device="cpu")

    assert dm.loaded_adapters.get("medical") == "dora"
    assert dm.loaded_adapters.get("cybersecurity") == "moe_lora"
    assert "webdev" not in dm.loaded_adapters

    assert dm.set_active_domain("cybersecurity")
    assert dm.adapter_mode == "moe_lora"
    assert dm.set_active_domain("medical")
    assert dm.adapter_mode == "dora"
    assert dm.set_active_domain("webdev")
    assert dm.adapter_mode is None

    with torch.no_grad():
        with dm.request_adapter_context({"webdev": 1.0}):
            base_ctx_logits = serving_model(x, use_cache=False)
        assert torch.allclose(base_ctx_logits, pure_base_logits, atol=1e-6)

        with dm.request_adapter_context({"cybersecurity": 1.0}) as moe_ctx:
            moe_logits = serving_model(x, use_cache=False)
        assert not torch.allclose(moe_logits, pure_base_logits, atol=1e-4)
        usage_map = moe_ctx.telemetry.get("moe_expert_usage", {}).get("cybersecurity", {})
        assert len(usage_map) > 0
        first_layer_usage = next(iter(usage_map.values()))
        assert len(first_layer_usage) == 4
        assert abs(sum(first_layer_usage) - 1.0) < 0.05


def test_concurrent_multi_tenant_thread_safety(tmp_path):
    """Concurrent threads hitting different adapters match single-threaded outputs identically."""
    base_model = _make_tiny_model(23)
    domains_dir = _build_heterogeneous_domains(tmp_path, base_model)
    serving_model = copy.deepcopy(base_model)
    dm = DomainManager(domains_dir=domains_dir, model=serving_model, device="cpu")

    x = torch.randint(0, 128, (1, 12))
    configs = [
        ("medical", {"medical": 1.0}),
        ("cybersecurity", {"cybersecurity": 1.0}),
        ("webdev", {"webdev": 1.0}),
        ("blend", {"medical": 0.6, "cybersecurity": 0.4}),
    ]

    baselines = {}
    with torch.no_grad():
        for label, weights in configs:
            with dm.request_adapter_context(weights):
                logits = serving_model(x, use_cache=False)
                baselines[label] = logits.clone()

    # Verify adapters actually produce distinct logits from each other
    assert not torch.allclose(baselines["medical"], baselines["cybersecurity"], atol=1e-4)
    assert not torch.allclose(baselines["medical"], baselines["webdev"], atol=1e-4)

    def _run_one(item):
        label, weights = item
        with torch.no_grad():
            with dm.request_adapter_context(weights):
                logits = serving_model(x, use_cache=False)
                return label, logits

    work_items = configs * 5  # 20 concurrent multi-tenant requests
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_run_one, work_items))

    for label, logits in results:
        assert torch.allclose(logits, baselines[label], atol=1e-5), f"Thread race detected for {label}"


def test_sgmv_batched_multi_tenant_routing(tmp_path):
    """Single batched forward pass routes each sample to its own domain adapter (Punica/SGMV pattern)."""
    base_model = _make_tiny_model(99)
    domains_dir = _build_heterogeneous_domains(tmp_path, base_model)
    serving_model = copy.deepcopy(base_model)
    dm = DomainManager(domains_dir=domains_dir, model=serving_model, device="cpu")

    x_med = torch.randint(0, 128, (1, 8))
    x_sec = torch.randint(0, 128, (1, 8))
    x_web = torch.randint(0, 128, (1, 8))
    x_batch = torch.cat([x_med, x_sec, x_web], dim=0)

    with torch.no_grad():
        with dm.request_adapter_context({"medical": 1.0}):
            med_ref = serving_model(x_med, use_cache=False)
        with dm.request_adapter_context({"cybersecurity": 1.0}):
            sec_ref = serving_model(x_sec, use_cache=False)
        with dm.request_adapter_context({"webdev": 1.0}):
            web_ref = serving_model(x_web, use_cache=False)

        with dm.request_adapter_context(batch_domain_ids=["medical", "cybersecurity", "webdev"]) as ctx:
            batch_out = serving_model(x_batch, use_cache=False)

    assert torch.allclose(batch_out[0:1], med_ref, atol=1e-5)
    assert torch.allclose(batch_out[1:2], sec_ref, atol=1e-5)
    assert torch.allclose(batch_out[2:3], web_ref, atol=1e-5)
    assert "cybersecurity" in ctx.telemetry.get("moe_expert_usage", {})


def test_api_multi_tenant_endpoints_and_moe_telemetry():
    """FastAPI /diagnostics/metrics, /generate-text, /generate-stream, and /domains/batch-infer."""
    sys.path.insert(0, str(ROOT / "api"))
    from fastapi.testclient import TestClient
    import main as api_main

    with TestClient(api_main.app) as client:
        # 1. Diagnostics must show preloaded DoRA & MoE-LoRA adapters
        diag_res = client.get("/diagnostics/metrics")
        assert diag_res.status_code == 200
        diag = diag_res.json()
        assert diag["architecture"]["moe_lora_hotswap_supported"] is True
        serving = diag["multi_tenant_serving"]
        assert serving["loaded_adapters"].get("cybersecurity") == "moe_lora"
        assert serving["loaded_adapters"].get("medical") == "dora"

        # 2. Neural generation on cybersecurity MoE-LoRA exposes per-expert telemetry
        gen_res = client.post(
            "/generate-text",
            json={
                "prompt": "Explain mitigation steps for SQL injection",
                "domain_id": "cybersecurity",
                "mode": "neural",
                "max_length": 12,
                "temperature": 0.5,
            },
        )
        assert gen_res.status_code == 200
        gen_data = gen_res.json()
        assert gen_data["mode"] == "neural"
        assert "moe_expert_usage" in gen_data["stats"]
        assert "cybersecurity" in gen_data["stats"]["moe_expert_usage"]

        # 3. SSE stream generation with MoE-LoRA emits stats telemetry
        with client.stream(
            "POST",
            "/generate-stream",
            json={
                "prompt": "Zero trust architecture",
                "domain_id": "cybersecurity",
                "mode": "neural",
                "max_length": 10,
                "temperature": 0.5,
            },
        ) as stream_res:
            assert stream_res.status_code == 200
            body = "".join(stream_res.iter_text())
        assert '"type": "meta"' in body
        assert '"moe_expert_usage"' in body
        assert '"type": "done"' in body

        # 4. SGMV-style single-batch multi-tenant inference endpoint
        batch_res = client.post(
            "/domains/batch-infer",
            json={
                "items": [
                    {"prompt": "Patient chest pain assessment", "domain_id": "medical"},
                    {"prompt": "Mitigate CSRF vulnerability", "domain_id": "cybersecurity"},
                    {"prompt": "React useEffect cleanup", "domain_id": "webdev"},
                ]
            },
        )
        assert batch_res.status_code == 200
        batch_data = batch_res.json()
        assert batch_data["batch_size"] == 3
        modes = [r["adapter_mode"] for r in batch_data["results"]]
        assert modes == ["dora", "moe_lora", "base"]
        assert "cybersecurity" in batch_data["telemetry"].get("moe_expert_usage", {})
