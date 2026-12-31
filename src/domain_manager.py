"""
Domain Manager & Multi-Domain Adaptation Orchestrator
Manages domain configurations, LoRA/DoRA adapter hot-swapping,
multi-domain dynamic adapter blending, and semantic routing.
"""

import json
import re
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import torch

from lora import apply_lora_to_model, load_lora_state_dict, blend_lora_state_dicts
from adapter_serving import (
    install_multi_tenant_adapters,
    load_adapter_into_multi_tenant_bank,
    adapter_context,
)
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
        self._lock = threading.RLock()
        self.loaded_adapters: Dict[str, str] = {}
        self.last_telemetry: Dict[str, Any] = {}

        self.discover_domains()
        if self.model is not None:
            self.preload_all_adapters()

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

    def attach_model(self, model, device: Optional[str] = None):
        """Attach a neural backbone and preload available domain adapters into memory."""
        with self._lock:
            model_changed = self.model is not model
            self.model = model
            if device is not None:
                self.device = device
            if model is not None and model_changed:
                self.lora_applied = False
                self.loaded_adapters.clear()
                self.preload_all_adapters()

    def _ensure_adapter_layers(self, adapter_weights: Dict[str, torch.Tensor]):
        """Install idempotent multi-tenant adapter wrappers covering LoRA, DoRA, and MoE-LoRA."""
        if self.model is None:
            return
        install_multi_tenant_adapters(self.model)
        self.lora_applied = True
        uses_moe = any("experts_A" in k for k in adapter_weights.keys())
        uses_dora = any("lora_magnitude" in k for k in adapter_weights.keys())
        self.adapter_mode = "moe_lora" if uses_moe else ("dora" if uses_dora else "lora")

    def preload_adapter(self, domain_id: str, force: bool = False) -> Optional[str]:
        """Load a domain's LoRA/DoRA/MoE-LoRA adapter into the multi-tenant bank without mutating base weights."""
        if self.model is None or domain_id not in self.domains:
            return None

        with self._lock:
            install_multi_tenant_adapters(self.model)
            self.lora_applied = True

            if not force and domain_id in self.loaded_adapters:
                return self.loaded_adapters[domain_id]

            adapter_path = self.domains_dir / domain_id / "adapter.pt"
            if not adapter_path.exists():
                self.loaded_adapters.pop(domain_id, None)
                return None

            try:
                adapter_weights = torch.load(adapter_path, map_location=self.device)
                meta = self.get_adapter_metadata(domain_id)
                mode = load_adapter_into_multi_tenant_bank(
                    self.model, domain_id, adapter_weights, meta=meta
                )
                self.loaded_adapters[domain_id] = mode
                return mode
            except Exception as e:
                print(f"Notice: Failed to preload adapter for {domain_id}: {e}")
                return None

    def preload_all_adapters(self, force: bool = False) -> Dict[str, str]:
        """Preload every trained domain adapter into the multi-tenant serving bank."""
        if self.model is None:
            return {}
        with self._lock:
            install_multi_tenant_adapters(self.model)
            self.lora_applied = True
            for domain_id in list(self.domains.keys()):
                self.preload_adapter(domain_id, force=force)
            return dict(self.loaded_adapters)

    def _prepare_domains_locked(self, domain_ids: List[str]):
        """Ensure multi-tenant wrappers exist and requested domain adapters are loaded."""
        if self.model is None:
            return
        with self._lock:
            if not self.lora_applied:
                install_multi_tenant_adapters(self.model)
                self.lora_applied = True
            for d_id in domain_ids:
                if d_id in self.domains and d_id not in self.loaded_adapters:
                    self.preload_adapter(d_id)

    @contextmanager
    def request_adapter_context(
        self,
        domain_weights: Optional[Dict[str, float]] = None,
        batch_domain_ids: Optional[List[str]] = None,
    ):
        """
        Thread-safe request-scoped context manager (Punica/SGMV pattern).
        Activates requested domain adapter(s) or per-sample batch routing without mutating global weights.
        """
        weights = (
            dict(self.active_blend_weights)
            if (domain_weights is None and batch_domain_ids is None)
            else dict(domain_weights or {})
        )
        requested_ids = list(batch_domain_ids) if batch_domain_ids is not None else list(weights.keys())
        self._prepare_domains_locked(requested_ids)
        with adapter_context(domain_weights=weights, batch_domain_ids=batch_domain_ids) as ctx:
            try:
                yield ctx
            finally:
                if ctx.telemetry:
                    with self._lock:
                        self.last_telemetry = dict(ctx.telemetry)

    def prepare_stream_context(
        self, domain_weights: Optional[Dict[str, float]] = None
    ):
        """Prepare an isolated AdapterRequestContext for generator-based token streaming."""
        from adapter_serving import AdapterRequestContext

        weights = dict(self.active_blend_weights) if domain_weights is None else dict(domain_weights)
        self._prepare_domains_locked(list(weights.keys()))
        return AdapterRequestContext(domain_weights=weights)

    @contextmanager
    def step_stream_context(self, ctx):
        """Bind a streaming AdapterRequestContext for a single token generation step."""
        from adapter_serving import activate_existing_context

        with activate_existing_context(ctx):
            yield ctx
        if ctx.telemetry:
            with self._lock:
                self.last_telemetry = dict(ctx.telemetry)

    def get_serving_status(self) -> Dict[str, Any]:
        """Return multi-tenant adapter serving status and latest MoE expert routing telemetry."""
        with self._lock:
            return {
                "multi_tenant_enabled": self.lora_applied,
                "moe_lora_hotswap_supported": True,
                "active_domain": self.active_domain_id,
                "active_blend_weights": dict(self.active_blend_weights),
                "loaded_adapters": dict(self.loaded_adapters),
                "last_telemetry": dict(self.last_telemetry),
            }

    def set_active_domain(self, domain_id: str) -> bool:
        """
        Switch active domain and hot-swap/preload its LoRA, DoRA, or MoE-LoRA adapter
        into the thread-safe multi-tenant bank without mutating base weights.
        """
        if domain_id not in self.domains:
            print(f"Domain '{domain_id}' not found.")
            return False

        with self._lock:
            self.active_domain_id = domain_id
            self.active_blend_weights = {domain_id: 1.0}
            print(f"Active domain switched to: {domain_id}")

            if self.model is not None:
                mode = self.preload_adapter(domain_id)
                self.adapter_mode = mode
                if mode:
                    print(f"Loaded specialized {mode} adapter for {domain_id}")

        return True

    def blend_domains(self, domain_weights: Dict[str, float]) -> Dict[str, float]:
        """
        LoRA-Hub style dynamic multi-domain adapter composition.
        Normalizes weights and ensures constituent adapters (LoRA/DoRA/MoE-LoRA) are preloaded
        for thread-safe request-scoped composition.
        """
        valid_weights = {
            k: v for k, v in domain_weights.items() if k in self.domains and v > 0
        }
        if not valid_weights:
            return {self.active_domain_id: 1.0}

        total = sum(valid_weights.values())
        norm_weights = {k: round(v / total, 4) for k, v in valid_weights.items()}
        with self._lock:
            self.active_blend_weights = norm_weights
            self.active_domain_id = max(norm_weights.items(), key=lambda x: x[1])[0]

            if self.model is not None:
                for d_id in norm_weights.keys():
                    self.preload_adapter(d_id)
                self.adapter_mode = self.loaded_adapters.get(self.active_domain_id)

        return norm_weights

    def fuse_adapters(
        self,
        domain_weights: Dict[str, float],
        method: str = "dare_ties",
        density: float = 0.5,
        drop_rate: float = 0.2,
        save_as_domain: Optional[str] = None,
        seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        """
        Conflict-free adapter fusion using TIES-Merging / DARE (Upgrade D).
        Merges constituent LoRA/DoRA adapters into a consolidated adapter, loads it into
        the multi-tenant serving bank, and optionally persists it to domains/<save_as_domain>/adapter.pt.
        """
        valid_weights = {
            k: float(v) for k, v in domain_weights.items() if k in self.domains and v > 0
        }
        if not valid_weights:
            raise ValueError("No valid positive domain weights supplied for fusion.")

        adapter_dicts: List[Dict[str, torch.Tensor]] = []
        used_weights: List[float] = []
        used_domains: Dict[str, float] = {}
        metas: List[Dict[str, Any]] = []
        skipped: List[str] = []

        for d_id, w in valid_weights.items():
            adapter_path = self.domains_dir / d_id / "adapter.pt"
            if not adapter_path.exists():
                skipped.append(d_id)
                continue
            state = torch.load(adapter_path, map_location=self.device)
            if any("experts_A" in k for k in state.keys()):
                skipped.append(f"{d_id} (moe_lora)")
                continue
            adapter_dicts.append(state)
            used_weights.append(w)
            used_domains[d_id] = w
            metas.append(self.get_adapter_metadata(d_id))

        if not adapter_dicts:
            raise ValueError("No compatible LoRA/DoRA adapters found among requested domains.")

        total_w = sum(used_weights)
        norm_domains = {d: round(w / total_w, 4) for d, w in used_domains.items()}

        fused_state = blend_lora_state_dicts(
            adapter_dicts,
            used_weights,
            method=method,
            density=density,
            drop_rate=drop_rate,
            seed=seed,
        )

        target_id = save_as_domain or "__fused__"
        alpha = max(float(m.get("alpha") or 32.0) for m in metas)
        uses_dora = any("lora_magnitude" in k for k in fused_state.keys())
        fused_mode = "dora" if uses_dora else "lora"

        saved_path = None
        if save_as_domain:
            out_dir = self.domains_dir / save_as_domain
            out_dir.mkdir(parents=True, exist_ok=True)
            saved_path = str(out_dir / "adapter.pt")
            torch.save(fused_state, saved_path)
            with open(out_dir / "adapter_meta.json", "w", encoding="utf-8") as f:
                json.dump({
                    "domain": save_as_domain,
                    "mode": fused_mode,
                    "fusion_method": method,
                    "source_domains": norm_domains,
                    "density": density,
                    "drop_rate": drop_rate,
                    "alpha": alpha,
                }, f, indent=2)

        with self._lock:
            if self.model is not None:
                load_adapter_into_multi_tenant_bank(
                    self.model,
                    target_id,
                    fused_state,
                    meta={"mode": fused_mode, "alpha": alpha},
                )
                self.lora_applied = True
                self.loaded_adapters[target_id] = fused_mode
            self.active_blend_weights = {target_id: 1.0}
            if save_as_domain and save_as_domain in self.domains:
                self.active_domain_id = save_as_domain
            self.adapter_mode = fused_mode

        return {
            "method": method,
            "density": density,
            "drop_rate": drop_rate,
            "source_domains": norm_domains,
            "skipped_domains": skipped,
            "target_adapter_id": target_id,
            "adapter_mode": fused_mode,
            "tensor_count": len(fused_state),
            "saved_path": saved_path,
        }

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
    elif model is not None and _domain_manager.model is not model:
        _domain_manager.attach_model(model, device=device)
    return _domain_manager
