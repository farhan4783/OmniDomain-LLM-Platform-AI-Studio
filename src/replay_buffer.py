"""
Continual Learning Replay Buffer Manager
Upgrade D (Priority 2) from upgrade.md:
Prevents catastrophic forgetting during incremental domain fine-tuning by:
- Persisting deduplicated historical distilled samples per domain in replay_buffer.jsonl
- Mixing 15-20% historical (plus optional cross-domain anchor) samples into new SFT updates
"""

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from guardrails import get_pii_redactor


class ReplayBufferManager:
    """Manages persistent per-domain replay buffers for continual fine-tuning."""

    def __init__(self, domains_dir: Optional[Path] = None, max_buffer_size: int = 1000):
        self.domains_dir = Path(domains_dir) if domains_dir else Path(__file__).parent.parent / "domains"
        self.max_buffer_size = max_buffer_size

    @staticmethod
    def sample_hash(sample: Dict[str, Any]) -> str:
        raw = (
            f"{sample.get('instruction', sample.get('prompt', ''))}||"
            f"{sample.get('input', '')}||"
            f"{sample.get('output', sample.get('response', sample.get('text', '')))}"
        )
        return hashlib.sha1(raw.strip().lower().encode("utf-8")).hexdigest()

    def _buffer_path(self, domain_id: str) -> Path:
        return self.domains_dir / domain_id / "replay_buffer.jsonl"

    def _read_jsonl(self, path: Path) -> List[Dict[str, Any]]:
        if not path.exists():
            return []
        items: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        items.append(json.loads(line))
                    except Exception:
                        continue
        return items

    def load_buffer(self, domain_id: str) -> List[Dict[str, Any]]:
        """Load persisted replay samples for a domain."""
        return self._read_jsonl(self._buffer_path(domain_id))

    def add_samples(
        self,
        domain_id: str,
        samples: List[Dict[str, Any]],
        source_tag: Optional[str] = None,
    ) -> int:
        """Append deduplicated samples into domains/<domain_id>/replay_buffer.jsonl."""
        if not samples:
            return len(self.load_buffer(domain_id))

        buf_path = self._buffer_path(domain_id)
        buf_path.parent.mkdir(parents=True, exist_ok=True)
        existing = self._read_jsonl(buf_path)
        seen = {self.sample_hash(s) for s in existing}

        redactor = get_pii_redactor()
        merged = list(existing)
        for sample in samples:
            clean_sample, _, _ = redactor.redact_record(sample)
            h = self.sample_hash(clean_sample)
            if h not in seen:
                seen.add(h)
                entry = dict(clean_sample)
                if source_tag and "_replay_source" not in entry:
                    entry["_replay_source"] = source_tag
                merged.append(entry)

        if len(merged) > self.max_buffer_size:
            merged = merged[-self.max_buffer_size :]

        with open(buf_path, "w", encoding="utf-8") as f:
            for item in merged:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return len(merged)

    def sample_replay(
        self,
        domain_id: str,
        num_samples: int,
        exclude_hashes: Optional[set] = None,
        seed: int = 42,
        include_cross_domain: bool = True,
    ) -> List[Dict[str, Any]]:
        """Sample up to num_samples historical (plus optional cross-domain) items."""
        if num_samples <= 0:
            return []

        rng = random.Random(seed)
        excluded = set(exclude_hashes or set())

        own_candidates = [
            s for s in self.load_buffer(domain_id) if self.sample_hash(s) not in excluded
        ]
        # Fallback to prior train.jsonl if replay_buffer.jsonl has no non-duplicate history yet
        if not own_candidates:
            train_path = self.domains_dir / domain_id / "train.jsonl"
            own_candidates = [
                s for s in self._read_jsonl(train_path) if self.sample_hash(s) not in excluded
            ]

        selected: List[Dict[str, Any]] = []
        if own_candidates:
            take = min(num_samples, len(own_candidates))
            selected.extend(rng.sample(own_candidates, take))

        remaining = num_samples - len(selected)
        if remaining > 0 and include_cross_domain and self.domains_dir.exists():
            seen_sel = excluded | {self.sample_hash(s) for s in selected}
            cross_candidates: List[Dict[str, Any]] = []
            for d_folder in sorted(self.domains_dir.iterdir()):
                if not d_folder.is_dir() or d_folder.name == domain_id:
                    continue
                buf_items = self._read_jsonl(d_folder / "replay_buffer.jsonl")
                if not buf_items:
                    buf_items = self._read_jsonl(d_folder / "train.jsonl")
                for item in buf_items[:25]:
                    h = self.sample_hash(item)
                    if h not in seen_sel:
                        seen_sel.add(h)
                        cross_candidates.append(item)
            if cross_candidates:
                take_cross = min(remaining, len(cross_candidates))
                selected.extend(rng.sample(cross_candidates, take_cross))

        return selected

    def build_continual_dataset(
        self,
        domain_id: str,
        current_samples: List[Dict[str, Any]],
        replay_ratio: float = 0.18,
        seed: int = 42,
        update_buffer: bool = True,
        include_cross_domain: bool = True,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Mix 15-20% previously distilled/anchor samples with current incremental samples,
        then persist current_samples into the domain's replay buffer.
        """
        ratio = min(max(float(replay_ratio), 0.0), 0.5)
        replay_samples: List[Dict[str, Any]] = []

        if ratio > 0.0 and current_samples:
            n_target = max(1, round(len(current_samples) * ratio / max(1e-6, 1.0 - ratio)))
            current_hashes = {self.sample_hash(s) for s in current_samples}
            replay_samples = self.sample_replay(
                domain_id=domain_id,
                num_samples=n_target,
                exclude_hashes=current_hashes,
                seed=seed,
                include_cross_domain=include_cross_domain,
            )

        if update_buffer and current_samples:
            buffer_size = self.add_samples(domain_id, current_samples, source_tag=domain_id)
        else:
            buffer_size = len(self.load_buffer(domain_id))

        mixed = list(current_samples) + list(replay_samples)
        effective_ratio = round(len(replay_samples) / max(1, len(mixed)), 4)
        stats = {
            "current_samples": len(current_samples),
            "replay_samples_mixed": len(replay_samples),
            "total_samples": len(mixed),
            "requested_replay_ratio": ratio,
            "effective_replay_ratio": effective_ratio,
            "replay_buffer_size": buffer_size,
        }
        return mixed, stats
