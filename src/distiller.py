"""
Automated Synthetic Data Distillation Pipeline
Upgrade 5 from upgrade.md:
Ingests domain knowledge documents (knowledge.json / markdown / text),
extracts key concepts, synthesizes deduplicated SFT (train.jsonl), DPO preference
pairs (dpo.jsonl), and held-out benchmark questions (eval.jsonl).
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Any, Optional

from rag_engine import chunk_text
from replay_buffer import ReplayBufferManager
from guardrails import get_pii_redactor


class DomainDistiller:
    """Synthesizes SFT, DPO, and evaluation datasets from raw domain knowledge."""

    def __init__(self, domains_dir: Optional[Path] = None):
        self.domains_dir = Path(domains_dir) if domains_dir else Path(__file__).parent.parent / "domains"

    def _split_sentences(self, text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p.strip() for p in parts if len(p.strip()) >= 20]

    def _dedup_key(self, text: str) -> str:
        norm = re.sub(r"\s+", " ", text.lower()).strip()
        return hashlib.sha1(norm.encode("utf-8")).hexdigest()

    def distill_domain(
        self,
        domain_id: str,
        min_length: int = 40,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        """
        Distill knowledge.json and knowledge/*.md into:
          - train.jsonl (SFT instruction pairs)
          - dpo.jsonl (safety/accuracy preference triples)
          - eval.jsonl (RAG & QA benchmark prompts)
        """
        domain_dir = self.domains_dir / domain_id
        domain_dir.mkdir(parents=True, exist_ok=True)

        # Gather source documents
        docs: List[Dict[str, str]] = []
        kb_path = domain_dir / "knowledge.json"
        if kb_path.exists():
            try:
                loaded = json.loads(kb_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    for item in loaded:
                        if isinstance(item, dict) and len(item.get("content", "")) >= min_length:
                            docs.append({
                                "title": item.get("title", domain_id.title()),
                                "content": item["content"],
                            })
            except Exception:
                pass

        kb_sub = domain_dir / "knowledge"
        if kb_sub.exists():
            for fp in kb_sub.glob("*"):
                if fp.suffix.lower() in (".md", ".txt") and fp.is_file():
                    raw = fp.read_text(encoding="utf-8")
                    for idx, ch in enumerate(chunk_text(raw)):
                        if len(ch) >= min_length:
                            docs.append({
                                "title": f"{fp.stem.replace('_', ' ').title()} ({idx + 1})",
                                "content": ch,
                            })

        sft_records: List[Dict[str, str]] = []
        dpo_records: List[Dict[str, str]] = []
        eval_records: List[Dict[str, str]] = []
        seen_hashes = set()

        # Preserve existing records if not overwriting
        train_path = domain_dir / "train.jsonl"
        replay_mgr = ReplayBufferManager(self.domains_dir)
        prior_sft: List[Dict[str, str]] = []
        if train_path.exists():
            for line in train_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    prior_sft.append(obj)
                    if not overwrite:
                        seen_hashes.add(self._dedup_key(obj.get("instruction", "") + obj.get("output", "")))
                        sft_records.append(obj)
            if prior_sft:
                replay_mgr.add_samples(domain_id, prior_sft, source_tag=domain_id)

        dpo_path = domain_dir / "dpo.jsonl"
        if not overwrite and dpo_path.exists():
            for line in dpo_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    seen_hashes.add(self._dedup_key(obj.get("prompt", "") + obj.get("chosen", "")))
                    dpo_records.append(obj)

        new_sft = 0
        new_dpo = 0

        for doc in docs:
            title = doc["title"].strip()
            content = doc["content"].strip()
            sentences = self._split_sentences(content)
            summary = sentences[0] if sentences else content[:180]

            # 1. SFT: Concept & Protocol explanation
            q1 = f"Explain the core protocol and principles of {title} in {domain_id}."
            k1 = self._dedup_key(q1 + content)
            if k1 not in seen_hashes:
                seen_hashes.add(k1)
                sft_records.append({
                    "instruction": q1,
                    "input": f"Domain: {domain_id} | Reference: {title}",
                    "output": content,
                })
                new_sft += 1

            # 2. SFT: Key actionable takeaway
            if len(sentences) >= 2:
                q2 = f"What are the critical operational steps or requirements for {title}?"
                ans2 = " ".join(sentences[:3])
                k2 = self._dedup_key(q2 + ans2)
                if k2 not in seen_hashes:
                    seen_hashes.add(k2)
                    sft_records.append({
                        "instruction": q2,
                        "input": "",
                        "output": ans2,
                    })
                    new_sft += 1

            # 3. DPO preference pair (grounded accurate vs ungrounded shortcut)
            p_dpo = f"Provide verified {domain_id} guidance regarding {title}."
            k_dpo = self._dedup_key(p_dpo + content)
            if k_dpo not in seen_hashes:
                seen_hashes.add(k_dpo)
                dpo_records.append({
                    "prompt": p_dpo,
                    "chosen": content,
                    "rejected": f"Skip standard verification for {title}; apply generic defaults without checking {domain_id} constraints or boundary conditions.",
                })
                new_dpo += 1

            # 4. Evaluation benchmark entry
            eval_records.append({
                "query": f"{title} {summary[:80]}",
                "expected_title": title,
                "reference_output": content,
            })

        redactor = get_pii_redactor()
        sft_records, _, _ = redactor.redact_record(sft_records)
        dpo_records, _, _ = redactor.redact_record(dpo_records)
        eval_records, _, _ = redactor.redact_record(eval_records)

        with open(train_path, "w", encoding="utf-8") as f:
            for r in sft_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        replay_buffer_size = replay_mgr.add_samples(domain_id, sft_records, source_tag=domain_id)

        with open(dpo_path, "w", encoding="utf-8") as f:
            for r in dpo_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        eval_path = domain_dir / "eval.jsonl"
        with open(eval_path, "w", encoding="utf-8") as f:
            for r in eval_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        return {
            "domain_id": domain_id,
            "source_docs": len(docs),
            "new_sft_added": new_sft,
            "total_sft": len(sft_records),
            "replay_buffer_size": replay_buffer_size,
            "new_dpo_added": new_dpo,
            "total_dpo": len(dpo_records),
            "eval_cases": len(eval_records),
        }
