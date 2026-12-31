"""
Unit & Integration Tests for Upgrade D (Priority 2):
- TIES-Merging (Trim, Elect Sign, Disjoint Merge) & DARE (Drop And REscale) tensor math
- Mixed-rank SVD delta-space state dict fusion (LoRA & DoRA)
- Continual Learning ReplayBufferManager + incremental train_domain() replay mixing
- DomainManager.fuse_adapters() and FastAPI /domains/fuse + /diagnostics/metrics endpoints
"""

import copy
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import WebDevLLM
from lora import (
    apply_lora_to_model,
    get_lora_state_dict,
    dare_drop_and_rescale,
    trim_top_magnitude,
    dare_ties_merge_tensors,
    blend_lora_state_dicts,
)
from replay_buffer import ReplayBufferManager
from distiller import DomainDistiller
from train_domain import train_domain
from domain_manager import DomainManager


def test_ties_sign_election_and_dare_scaling():
    """Verify TIES Trim + Sign Election excludes minority-sign interference and DARE rescales."""
    # Position 0: +3.0, +2.0, -0.5 -> majority sign is (+), so -0.5 is ignored: (3+2)/2 = 2.5
    # Position 1: -4.0, -2.0, +0.1 -> majority sign is (-), and trim(density=0.5) drops tiny vals
    t1 = torch.tensor([3.0, -4.0, 0.05, 0.01])
    t2 = torch.tensor([2.0, -2.0, -0.02, 0.02])
    t3 = torch.tensor([-0.5, 0.1, 0.01, -0.01])

    trimmed = trim_top_magnitude(t1, density=0.5)
    assert trimmed[0] == 3.0 and trimmed[1] == -4.0
    assert trimmed[2] == 0.0 and trimmed[3] == 0.0

    merged = dare_ties_merge_tensors([t1, t2, t3], weights=[1.0, 1.0, 1.0], density=0.5, drop_rate=0.0, seed=42)
    assert torch.isclose(merged[0], torch.tensor(2.5), atol=1e-5)
    assert torch.isclose(merged[1], torch.tensor(-3.0), atol=1e-5)

    # DARE drop & rescale keeps expectation close to original matrix
    torch.manual_seed(0)
    dense = torch.ones((200, 200)) * 2.0
    rescaled = dare_drop_and_rescale(dense, drop_rate=0.25, generator=torch.Generator().manual_seed(7))
    assert abs(rescaled.mean().item() - 2.0) < 0.08
    assert (rescaled == 0).float().mean().item() > 0.20


def test_ties_dare_state_dict_svd_mixed_ranks():
    """Verify DARE+TIES fuses heterogeneous-rank LoRA/DoRA state dicts cleanly."""
    base = WebDevLLM(vocab_size=128, d_model=64, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=128)
    m_small = copy.deepcopy(base)
    m_large = copy.deepcopy(base)
    apply_lora_to_model(m_small, rank=4, alpha=8.0, use_dora=True)
    apply_lora_to_model(m_large, rank=8, alpha=16.0, use_dora=True)

    with torch.no_grad():
        for name, p in m_small.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.1)
        for name, p in m_large.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.1)

    d_small = get_lora_state_dict(m_small)
    d_large = get_lora_state_dict(m_large)

    fused = blend_lora_state_dicts(
        [d_small, d_large],
        [0.4, 0.6],
        method="dare_ties",
        density=0.6,
        drop_rate=0.2,
        seed=42,
    )

    first_a = next(k for k in fused if k.endswith(".lora_A"))
    first_b = first_a.replace(".lora_A", ".lora_B")
    first_m = first_a.replace(".lora_A", ".lora_magnitude")
    assert fused[first_a].shape == d_large[first_a].shape  # preserves max rank=8
    assert fused[first_b].shape == d_large[first_b].shape
    assert torch.all(fused[first_m] > 0)


def test_continual_replay_buffer_and_incremental_training(tmp_path):
    """Verify distill archives to replay_buffer.jsonl and incremental train_domain mixes 15-20% replay."""
    domains_root = tmp_path / "domains"
    med_dir = domains_root / "medical"
    med_dir.mkdir(parents=True)

    initial_docs = [
        {"title": f"Protocol {i}", "content": f"Clinical protocol {i} monitors blood pressure, ECG, and arterial oxygenation safely."}
        for i in range(6)
    ]
    with open(med_dir / "knowledge.json", "w", encoding="utf-8") as f:
        json.dump(initial_docs, f)

    distiller = DomainDistiller(domains_dir=domains_root)
    report = distiller.distill_domain("medical")
    assert report["replay_buffer_size"] >= 6
    assert (med_dir / "replay_buffer.jsonl").exists()

    # Step 1: initial training builds adapter.pt & keeps buffer
    meta1 = train_domain(
        domain="medical",
        epochs=1,
        batch_size=2,
        use_lora=True,
        use_dora=True,
        lora_rank=4,
        lora_alpha=8.0,
        replay_ratio=0.18,
        incremental=True,
        domains_root=domains_root,
        device="cpu",
    )
    assert (med_dir / "adapter.pt").exists()
    assert meta1["incremental_resumed"] is False

    # Step 2: incremental upload with brand-new samples only -> mixes ~20% prior replay & resumes adapter
    new_samples_path = tmp_path / "new_incremental.jsonl"
    with open(new_samples_path, "w", encoding="utf-8") as f:
        for j in range(5):
            rec = {
                "instruction": f"Summarize newly added trauma guideline {j}.",
                "input": "",
                "output": f"New trauma guideline {j} enforces immediate airway stabilization and lactate monitoring.",
            }
            f.write(json.dumps(rec) + "\n")

    meta2 = train_domain(
        domain="medical",
        data_path=str(new_samples_path),
        epochs=1,
        batch_size=2,
        use_lora=True,
        use_dora=True,
        lora_rank=4,
        lora_alpha=8.0,
        replay_ratio=0.20,
        incremental=True,
        domains_root=domains_root,
        device="cpu",
    )
    assert meta2["incremental_resumed"] is True
    assert meta2["replay_samples_mixed"] >= 1
    assert meta2["samples"] == 5 + meta2["replay_samples_mixed"]
    assert 0.14 <= meta2["replay_ratio"] <= 0.30
    assert meta2["replay_buffer_size"] > meta1["replay_buffer_size"]


def test_domain_manager_and_api_fusion_endpoint(tmp_path):
    """Verify DomainManager.fuse_adapters() and FastAPI /domains/fuse + /diagnostics/metrics."""
    domains_dir = tmp_path / "domains"
    base = WebDevLLM(vocab_size=128, d_model=64, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=128)
    base.eval()

    for d_id, seed in [("alpha_dom", 1), ("beta_dom", 2)]:
        d_path = domains_dir / d_id
        d_path.mkdir(parents=True)
        with open(d_path / "config.json", "w", encoding="utf-8") as f:
            json.dump({"domain_id": d_id, "display_name": d_id}, f)
        torch.manual_seed(seed)
        m = copy.deepcopy(base)
        apply_lora_to_model(m, rank=4, alpha=8.0, use_dora=True)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if "lora_B" in n:
                    p.normal_(0.0, 0.15)
        torch.save(get_lora_state_dict(m), d_path / "adapter.pt")
        with open(d_path / "adapter_meta.json", "w", encoding="utf-8") as f:
            json.dump({"mode": "dora", "rank": 4, "alpha": 8.0}, f)

    serving = copy.deepcopy(base)
    dm = DomainManager(domains_dir=domains_dir, model=serving, device="cpu")
    report = dm.fuse_adapters(
        {"alpha_dom": 0.6, "beta_dom": 0.4},
        method="dare_ties",
        density=0.5,
        drop_rate=0.2,
        save_as_domain="fused_dom",
    )
    assert report["method"] == "dare_ties"
    assert report["target_adapter_id"] == "fused_dom"
    assert (domains_dir / "fused_dom" / "adapter.pt").exists()
    assert dm.loaded_adapters.get("fused_dom") == "dora"

    x = torch.randint(0, 128, (1, 6))
    with torch.no_grad():
        with dm.request_adapter_context({"fused_dom": 1.0}):
            logits = serving(x, use_cache=False)
        assert logits.shape == (1, 6, 128)

    sys.path.insert(0, str(ROOT / "api"))
    from fastapi.testclient import TestClient
    import main as api_main

    with TestClient(api_main.app) as client:
        diag = client.get("/diagnostics/metrics").json()
        assert diag["architecture"]["ties_dare_fusion_supported"] is True
        assert diag["architecture"]["continual_replay_supported"] is True

        fuse_res = client.post(
            "/domains/fuse",
            json={
                "domain_weights": {"medical": 1.0},
                "method": "dare_ties",
                "density": 0.5,
                "drop_rate": 0.2,
            },
        )
        assert fuse_res.status_code == 200
        fuse_data = fuse_res.json()
        assert fuse_data["status"] == "fused"
        assert fuse_data["fusion"]["method"] == "dare_ties"
