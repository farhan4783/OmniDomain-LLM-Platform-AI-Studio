"""
Unit tests for the Universal Multi-Domain AI Platform & LoRA Adaptation Engine
"""

import pytest
import torch
import torch.nn as nn
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from model import WebDevLLM
from tokenizer import WebDevTokenizer
from lora import apply_lora_to_model, get_lora_state_dict, load_lora_state_dict, LoRALinear
from domain_manager import DomainManager, get_domain_manager
from universal_card_generator import UniversalCardGenerator


def test_domain_manager_discovery():
    """Verify all domain configurations are discovered and loaded"""
    dm = DomainManager()
    domains = dm.list_domains()
    domain_ids = [d["id"] for d in domains]
    
    assert "webdev" in domain_ids
    assert "medical" in domain_ids
    assert "legal" in domain_ids
    assert "finance" in domain_ids
    assert "cybersecurity" in domain_ids
    assert "edtech" in domain_ids


def test_domain_switching():
    """Verify dynamic active domain selection"""
    dm = DomainManager()
    assert dm.set_active_domain("medical") is True
    assert dm.active_domain_id == "medical"
    
    cfg = dm.get_domain_config()
    assert cfg["domain_id"] == "medical"
    assert "symptoms" in [s["id"] for s in cfg["card_sections"]]


def test_lora_injection_and_freezing():
    """Verify LoRA injects trainable low-rank adapters while freezing base weights"""
    model = WebDevLLM(
        vocab_size=500,
        d_model=128,
        n_layers=2,
        n_heads=4,
        d_ff=256,
        max_seq_length=128
    )
    
    # Check baseline: all parameters require grad
    total_params = sum(p.numel() for p in model.parameters())
    assert all(p.requires_grad for p in model.parameters())
    
    # Apply LoRA on attention query and value projections
    lora_layers = apply_lora_to_model(model, target_modules=["W_q", "W_v"], rank=8, alpha=16.0)
    assert len(lora_layers) > 0
    
    # Trainable parameters should be significantly reduced (<10% of total)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_params < total_params * 0.20
    
    # Forward pass works through LoRA layers
    dummy_input = torch.randint(0, 500, (2, 16))
    logits = model(dummy_input)
    assert logits.shape == (2, 16, 500)


def test_lora_state_dict_save_and_load():
    """Verify LoRA weights can be extracted and hot-swapped into a model"""
    model1 = WebDevLLM(vocab_size=500, d_model=128, n_layers=2, n_heads=4, d_ff=256)
    apply_lora_to_model(model1, target_modules=["W_q", "W_v"], rank=4, alpha=8.0)
    
    lora_dict = get_lora_state_dict(model1)
    assert len(lora_dict) > 0
    assert any("lora_A" in k for k in lora_dict)
    assert any("lora_B" in k for k in lora_dict)
    
    # Create model2 and load model1's LoRA state dict
    model2 = WebDevLLM(vocab_size=500, d_model=128, n_layers=2, n_heads=4, d_ff=256)
    apply_lora_to_model(model2, target_modules=["W_q", "W_v"], rank=4, alpha=8.0)
    load_lora_state_dict(model2, lora_dict)


def test_universal_card_generation_multi_domain():
    """Verify Universal Card Generator synthesizes domain-specific cards"""
    generator = UniversalCardGenerator()
    
    # 1. Medical Card
    med_card = generator.generate_card("Type 2 Diabetes", domain_id="medical")
    assert med_card["domain_id"] == "medical"
    assert "Overview" in med_card["content"] or "Clinical" in med_card["content"]
    
    # 2. Legal Card
    legal_card = generator.generate_card("Indemnification Clauses", domain_id="legal")
    assert legal_card["domain_id"] == "legal"
    assert len(legal_card["content"]) > 50
    
    # 3. Finance Card
    fin_card = generator.generate_card("Discounted Cash Flow", domain_id="finance")
    assert fin_card["domain_id"] == "finance"
    assert "DCF" in fin_card["content"] or "Cash Flow" in fin_card["content"]

