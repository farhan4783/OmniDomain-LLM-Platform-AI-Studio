"""
Domain Manager & Multi-Domain Adaptation Orchestrator
Manages domain configurations, adapter hot-swapping, domain prompt schemas, and knowledge retrieval.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Any
import torch

from lora import apply_lora_to_model, load_lora_state_dict


class DomainManager:
    """Central orchestrator for multi-domain AI capabilities"""

    def __init__(self, domains_dir: Optional[Path] = None, model=None, device="cpu"):
        self.domains_dir = Path(domains_dir) if domains_dir else Path(__file__).parent.parent / "domains"
        self.model = model
        self.device = device
        self.domains: Dict[str, Dict[str, Any]] = {}
        self.active_domain_id = "webdev"
        self.lora_applied = False
        
        self.discover_domains()

    def discover_domains(self):
        """Scan domains directory and register all domain configurations"""
        if not self.domains_dir.exists():
            self.domains_dir.mkdir(parents=True, exist_ok=True)
            return

        for domain_folder in self.domains_dir.iterdir():
            if domain_folder.is_dir():
                cfg_path = domain_folder / "config.json"
                if cfg_path.exists():
                    try:
                        with open(cfg_path, 'r', encoding='utf-8') as f:
                            cfg = json.load(f)
                            domain_id = cfg.get("domain_id", domain_folder.name)
                            self.domains[domain_id] = cfg
                    except Exception as e:
                        print(f"Error loading domain config from {cfg_path}: {e}")

        print(f"Registered {len(self.domains)} domains: {list(self.domains.keys())}")

    def get_domain_config(self, domain_id: Optional[str] = None) -> Dict[str, Any]:
        """Get configuration for specified domain or active domain"""
        target = domain_id or self.active_domain_id
        if target not in self.domains:
            # Fallback to webdev or first available domain
            if "webdev" in self.domains:
                target = "webdev"
            elif self.domains:
                target = next(iter(self.domains.keys()))
            else:
                return {"domain_id": "general", "display_name": "General AI"}
        return self.domains.get(target, {})

    def list_domains(self) -> List[Dict[str, Any]]:
        """List all available domains with metadata"""
        result = []
        for domain_id, cfg in self.domains.items():
            result.append({
                "id": domain_id,
                "name": cfg.get("display_name", domain_id.title()),
                "icon": cfg.get("icon", "🌐"),
                "description": cfg.get("description", ""),
                "is_active": domain_id == self.active_domain_id,
                "card_types": cfg.get("card_types", []),
                "topics_count": len(cfg.get("default_topics", []))
            })
        return result

    def set_active_domain(self, domain_id: str) -> bool:
        """
        Switch active domain.
        If a domain adapter exists in domains/<domain_id>/adapter.pt and model is loaded,
        hot-swaps the LoRA adapter.
        """
        if domain_id not in self.domains:
            print(f"Domain '{domain_id}' not found.")
            return False

        self.active_domain_id = domain_id
        print(f"Active domain switched to: {domain_id}")

        # Check for domain-specific LoRA adapter
        adapter_path = self.domains_dir / domain_id / "adapter.pt"
        if self.model is not None and adapter_path.exists():
            try:
                if not self.lora_applied:
                    apply_lora_to_model(self.model)
                    self.lora_applied = True
                
                adapter_weights = torch.load(adapter_path, map_location=self.device)
                load_lora_state_dict(self.model, adapter_weights)
                print(f"Loaded specialized LoRA adapter for {domain_id}")
            except Exception as e:
                print(f"Notice: Failed to load adapter for {domain_id}: {e}")

        return True

    def get_default_topics(self, domain_id: Optional[str] = None) -> List[str]:
        """Get recommended topics for a domain"""
        cfg = self.get_domain_config(domain_id)
        return cfg.get("default_topics", [])

    def get_card_sections(self, domain_id: Optional[str] = None) -> List[Dict[str, str]]:
        """Get card structure sections for a domain"""
        cfg = self.get_domain_config(domain_id)
        return cfg.get("card_sections", [
            {"id": "overview", "title": "Overview", "type": "markdown"},
            {"id": "details", "title": "Key Details", "type": "markdown"}
        ])


# Global domain manager instance
_domain_manager: Optional[DomainManager] = None


def get_domain_manager(model=None, device="cpu") -> DomainManager:
    """Singleton getter for DomainManager"""
    global _domain_manager
    if _domain_manager is None:
        _domain_manager = DomainManager(model=model, device=device)
    elif model is not None and _domain_manager.model is None:
        _domain_manager.model = model
        _domain_manager.device = device
    return _domain_manager

