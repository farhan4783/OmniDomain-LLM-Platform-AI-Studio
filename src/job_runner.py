"""
Background Training Job Runner & Observability Tracker
Upgrade 7 from upgrade.md:
Runs LoRA / DoRA / MoE-LoRA SFT and DPO/GRPO alignment jobs asynchronously
in worker threads and exposes live epoch/loss/perplexity state for the UI.
"""

import threading
import time
from typing import Dict, Any, Optional
import torch

from train_domain import train_domain
from train_dpo import train_alignment


class TrainingJobManager:
    """Thread-safe manager for domain fine-tuning and alignment background jobs."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def get_status(self, domain_id: str) -> Dict[str, Any]:
        with self._lock:
            return dict(self._jobs.get(domain_id, {
                "domain_id": domain_id,
                "status": "idle",
                "history": [],
            }))

    def start_job(
        self,
        domain_id: str,
        mode: str = "dora",
        epochs: int = 2,
        batch_size: int = 2,
        learning_rate: float = 3e-4,
        rank: int = 16,
        alpha: float = 32.0,
        num_experts: int = 4,
        top_k: int = 2,
        replay_ratio: float = 0.18,
        incremental: bool = True,
        on_complete=None,
    ) -> Dict[str, Any]:
        with self._lock:
            current = self._jobs.get(domain_id)
            if current and current.get("status") == "running":
                return dict(current)

            job_state = {
                "domain_id": domain_id,
                "mode": mode,
                "status": "running",
                "epochs": epochs,
                "current_epoch": 0,
                "history": [],
                "result": None,
                "error": None,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            self._jobs[domain_id] = job_state

        def _worker():
            device = "cuda" if torch.cuda.is_available() else "cpu"

            def _on_epoch(entry: Dict[str, Any]):
                with self._lock:
                    self._jobs[domain_id]["current_epoch"] = entry["epoch"]
                    self._jobs[domain_id]["history"].append(entry)

            try:
                if mode in ("dpo", "grpo"):
                    result = train_alignment(
                        domain=domain_id,
                        method=mode,
                        epochs=epochs,
                        batch_size=batch_size,
                        learning_rate=min(learning_rate, 1e-4),
                        use_dora=True,
                        rank=rank,
                        alpha=alpha,
                        device=device,
                    )
                else:
                    result = train_domain(
                        domain=domain_id,
                        epochs=epochs,
                        batch_size=batch_size,
                        learning_rate=learning_rate,
                        use_lora=True,
                        use_dora=(mode == "dora"),
                        use_moe=(mode == "moe_lora"),
                        num_experts=num_experts,
                        top_k=top_k,
                        lora_rank=rank,
                        lora_alpha=alpha,
                        device=device,
                        replay_ratio=replay_ratio,
                        incremental=incremental,
                        progress_callback=_on_epoch,
                    )
                with self._lock:
                    self._jobs[domain_id]["status"] = "completed"
                    self._jobs[domain_id]["result"] = result
                    self._jobs[domain_id]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                if on_complete:
                    on_complete(domain_id)
            except Exception as exc:
                with self._lock:
                    self._jobs[domain_id]["status"] = "failed"
                    self._jobs[domain_id]["error"] = str(exc)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return self.get_status(domain_id)


_job_manager: Optional[TrainingJobManager] = None


def get_job_manager() -> TrainingJobManager:
    global _job_manager
    if _job_manager is None:
        _job_manager = TrainingJobManager()
    return _job_manager
