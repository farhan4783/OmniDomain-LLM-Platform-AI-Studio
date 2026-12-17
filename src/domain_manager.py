"""
Domain Manager & Multi-Domain Adaptation Orchestrator
Manages domain configurations, LoRA/DoRA adapter hot-swapping,
multi-domain dynamic adapter blending, and semantic routing.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import torch

from lora import apply_lora_to_model, load_lora_state_dict, blend_lora_state_dicts
from domain_router import DomainRouter


class DomainManager:
    """Central orchestrator for multi-domain AI capabilities."""

    def __init__(self, domains_dir: Optional[Path] = None, model=None, device="cpu"):
        self.domains_dir = Path(domains_dir) if domains_dir else Path(__file__).parent.parent / "domains"
        self.model = model
        self.device = device
        self.domains: Dict[str, Dict[str, Any]] = {}
        self.active_domain_id = "webdev"
        self.active_blend_weights: Dict[str, float] = {"webdev": 1.0}
        self.lora_applied = False
        self.adapter_mode: Optional[str] = None
        self.router = DomainRouter()

        self.discover_domains()

    def discover_domains(self):
        """Scan domains directory and register all domain configurations."""
        self.domains.clear()
        if not self.domains_dir.exists():
            self.domains_dir.mkdir(parents=True, exist_ok=True)
            return

        for domain_folder in sorted(self.domains_dir.iterdir()):
            if domain_folder.is_dir():
                cfg_path = domain_folder / "config.json"
                if cfg_path.exists():
                    try:
                        with open(cfg_path, "r", encoding="utf-8") as f:
                            cfg = json.load(f)
                        domain_id = cfg.get("domain_id", domain_folder.name)
                        self.domains[domain_id] = cfg
                    except Exception as e:
                        print(f"Error loading domain config from {cfg_path}: {e}")

        self.router.update_domains(self.domains)
        print(f"Registered {len(self.domains)} domains: {list(self.domains.keys())}")

    def get_adapter_metadata(self, domain_id: str) -> Dict[str, Any]:
        """Return adapter presence and training metadata if available."""
        domain_dir = self.domains_dir / domain_id
        adapter_path = domain_dir / "adapter.pt"
        meta_path = domain_dir / "adapter_meta.json"
        meta: Dict[str, Any] = {
            "has_adapter": adapter_path.exists(),
            "mode": "none",
        }
        if meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta.update(json.load(f))
            except Exception:
                pass
        elif adapter_path.exists():
            meta["mode"] = "lora"
        return meta

    def get_domain_config(self, domain_id: Optional[str] = None) -> Dict[str, Any]:
        """Get configuration for specified domain or active domain."""
        target = domain_id or self.active_domain_id
        if target not in self.domains:
            if "webdev" in self.domains:
                target = "webdev"
            elif self.domains:
                target = next(iter(self.domains.keys()))
            else:
                return {"domain_id": "general", "display_name": "General AI"}
        return self.domains.get(target, {})

    def list_domains(self) -> List[Dict[str, Any]]:
        """List all available domains with adapter and schema metadata."""
        result = []
        for domain_id, cfg in self.domains.items():
            meta = self.get_adapter_metadata(domain_id)
            result.append({
                "id": domain_id,
                "name": cfg.get("display_name", domain_id.title()),
                "icon": cfg.get("icon", "🌐"),
                "description": cfg.get("description", ""),
                "is_active": domain_id == self.active_domain_id,
                "card_types": cfg.get("card_types", []),
                "topics_count": len(cfg.get("default_topics", [])),
                "has_adapter": meta.get("has_adapter", False),
                "adapter_mode": meta.get("mode", "none"),
                "adapter_meta": meta,
            })
        return result

    def _ensure_adapter_layers(self, adapter_weights: Dict[str, torch.Tensor]):
        """Apply LoRA or DoRA wrapper layers matching the adapter weights."""
        if self.model is None or self.lora_applied:
            return
        uses_dora = any("lora_magnitude" in k for k in adapter_weights.keys())
        apply_lora_to_model(self.model, use_dora=uses_dora)
        self.lora_applied = True
        self.adapter_mode = "dora" if uses_dora else "lora"

    def set_active_domain(self, domain_id: str) -> bool:
        """
        Switch active domain. If a trained adapter exists for the domain,
        hot-swaps the LoRA/DoRA adapter weights.
        """
        if domain_id not in self.domains:
            print(f"Domain '{domain_id}' not found.")
            return False

        self.active_domain_id = domain_id
        self.active_blend_weights = {domain_id: 1.0}
        print(f"Active domain switched to: {domain_id}")

        adapter_path = self.domains_dir / domain_id / "adapter.pt"
        if self.model is not None and adapter_path.exists():
            try:
                adapter_weights = torch.load(adapter_path, map_location=self.device)
                self._ensure_adapter_layers(adapter_weights)
                load_lora_state_dict(self.model, adapter_weights)
                print(f"Loaded specialized {self.adapter_mode or 'LoRA'} adapter for {domain_id}")
            except Exception as e:
                print(f"Notice: Failed to load adapter for {domain_id}: {e}")

        return True

    def blend_domains(self, domain_weights: Dict[str, float]) -> Dict[str, float]:
        """
        LoRA-Hub style dynamic multi-domain adapter composition.
        Normalizes weights and merges available adapters into the model in memory.
        """
        valid_weights = {
            k: v for k, v in domain_weights.items() if k in self.domains and v > 0
        }
        if not valid_weights:
            return {self.active_domain_id: 1.0}

        total = sum(valid_weights.values())
        norm_weights = {k: round(v / total, 4) for k, v in valid_weights.items()}
        self.active_blend_weights = norm_weights
        self.active_domain_id = max(norm_weights.items(), key=lambda x: x[1])[0]

        if self.model is not None:
            loaded_dicts = []
            loaded_weights = []
            for d_id, w in norm_weights.items():
                adapter_path = self.domains_dir / d_id / "adapter.pt"
                if adapter_path.exists():
                    try:
                        loaded_dicts.append(torch.load(adapter_path, map_location=self.device))
                        loaded_weights.append(w)
                    except Exception as e:
                        print(f"Notice: skipping adapter {d_id} during blend: {e}")

            if loaded_dicts:
                blended = blend_lora_state_dicts(loaded_dicts, loaded_weights)
                self._ensure_adapter_layers(blended)
                load_lora_state_dict(self.model, blended)

        return norm_weights

    def route_query(self, query: str, apply_blend: bool = False) -> Tuple[str, Dict[str, float]]:
        """Automatically route a query across domains and optionally blend adapters."""
        primary, weights = self.router.route(query)
        if apply_blend and weights:
            weights = self.blend_domains(weights)
        return primary, weights

    def create_domain(
        self,
        domain_id: str,
        display_name: str,
        description: str = "",
        icon: str = "✨",
        default_topics: Optional[List[str]] = None,
        card_sections: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Dynamically scaffold and register a new vertical domain."""
        clean_id = re.sub(r"[^a-z0-9_-]", "", domain_id.lower().replace(" ", "_"))
        if not clean_id:
            raise ValueError("Invalid domain_id.")

        domain_dir = self.domains_dir / clean_id
        domain_dir.mkdir(parents=True, exist_ok=True)

        cfg = {
            "domain_id": clean_id,
            "display_name": display_name.strip() or clean_id.title(),
            "icon": icon or "✨",
            "description": description.strip() or f"Specialized AI domain for {display_name}.",
            "card_sections": card_sections or [
                {"id": "overview", "title": "Core Overview & Principles", "type": "markdown"},
                {"id": "key_practices", "title": "Key Workflows & Guidelines", "type": "list"},
                {"id": "pitfalls", "title": "Risks & Common Pitfalls", "type": "list"},
            ],
            "card_types": ["concept", "workflow_guide", "best_practices", "risk_analysis"],
            "special_tokens": {
                "section_start": f"<{clean_id.upper()}>",
                "section_end": f"</{clean_id.upper()}>",
            },
            "default_topics": default_topics or [f"{display_name} Fundamentals", f"{display_name} Best Practices"],
        }

        with open(domain_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)

        self.discover_domains()
        return cfg

    def get_default_topics(self, domain_id: Optional[str] = None) -> List[str]:
        """Get recommended topics for a domain."""
        cfg = self.get_domain_config(domain_id)
        return cfg.get("default_topics", [])

    def get_card_sections(self, domain_id: Optional[str] = None) -> List[Dict[str, str]]:
        """Get card structure sections for a domain."""
        cfg = self.get_domain_config(domain_id)
        return cfg.get("card_sections", [
            {"id": "overview", "title": "Overview", "type": "markdown"},
            {"id": "details", "title": "Key Details", "type": "markdown"},
        ])


_domain_manager: Optional[DomainManager] = None


def get_domain_manager(model=None, device="cpu") -> DomainManager:
    """Singleton getter for DomainManager."""
    global _domain_manager
    if _domain_manager is None:
        _domain_manager = DomainManager(model=model, device=device)
    elif model is not None and _domain_manager.model is None:
        _domain_manager.model = model
        _domain_manager.device = device
    return _domain_manager
