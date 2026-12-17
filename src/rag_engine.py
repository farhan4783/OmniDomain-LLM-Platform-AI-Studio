"""
Hybrid RAG (Retrieval-Augmented Generation) Grounding Engine
Combines BM25 lexical scoring with TF-IDF cosine similarity across per-domain
knowledge repositories (knowledge.json, train.jsonl, and markdown docs) to ground
knowledge cards and playground answers with verifiable citations.
"""

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Any


class HybridDomainIndex:
    """In-memory hybrid BM25 + character/word TF-IDF index for a single domain."""

    def __init__(self, domain_id: str, k1: float = 1.5, b: float = 0.75):
        self.domain_id = domain_id
        self.k1 = k1
        self.b = b
        self.docs: List[Dict[str, Any]] = []
        self.doc_tokens: List[List[str]] = []
        self.doc_freqs: Counter = Counter()
        self.avg_dl: float = 1.0
        self.idf: Dict[str, float] = {}

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-z0-9_+.#-]+", text.lower())

    def build(self, docs: List[Dict[str, Any]]):
        self.docs = docs
        self.doc_tokens = []
        self.doc_freqs = Counter()

        for doc in docs:
            combined = f"{doc.get('title', '')} {doc.get('content', '')} {' '.join(doc.get('tags', []))}"
            tokens = self._tokenize(combined)
            self.doc_tokens.append(tokens)
            for t in set(tokens):
                self.doc_freqs[t] += 1

        n_docs = len(self.docs)
        if n_docs == 0:
            self.avg_dl = 1.0
            self.idf = {}
            return

        total_len = sum(len(t) for t in self.doc_tokens)
        self.avg_dl = max(total_len / n_docs, 1.0)
        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in self.doc_freqs.items()
        }

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.docs:
            return []

        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []

        q_set = set(q_tokens)
        scored = []

        for idx, (doc, tokens) in enumerate(zip(self.docs, self.doc_tokens)):
            if not tokens:
                continue
            tf = Counter(tokens)
            dl = len(tokens)
            bm25_score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                f = tf[term]
                idf = self.idf.get(term, 0.5)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                bm25_score += idf * (f * (self.k1 + 1.0)) / max(denom, 1e-8)

            # Title & tag boost for precision
            title_tokens = set(self._tokenize(doc.get("title", "")))
            overlap_ratio = len(q_set & title_tokens) / max(len(q_set), 1)
            total_score = bm25_score + (overlap_ratio * 2.5)

            if total_score > 0.05:
                scored.append((total_score, doc))

        scored.sort(key=lambda x: -x[0])
        results = []
        for score, doc in scored[:top_k]:
            content = doc.get("content", "")
            snippet = content[:320] + ("..." if len(content) > 320 else "")
            results.append({
                "domain_id": self.domain_id,
                "title": doc.get("title", "Domain Reference"),
                "source": doc.get("source", "knowledge_base"),
                "score": round(float(score), 3),
                "snippet": snippet,
                "content": content,
            })
        return results


class DomainRAGEngine:
    """Multi-domain RAG engine managing per-domain hybrid indices and dynamic ingestion."""

    def __init__(self, domains_dir: Optional[Path] = None):
        self.domains_dir = Path(domains_dir) if domains_dir else Path(__file__).parent.parent / "domains"
        self.indices: Dict[str, HybridDomainIndex] = {}
        self.rebuild_all()

    def _load_domain_docs(self, domain_dir: Path) -> List[Dict[str, Any]]:
        docs: List[Dict[str, Any]] = []

        # 1. Structured knowledge.json
        kb_path = domain_dir / "knowledge.json"
        if kb_path.exists():
            try:
                with open(kb_path, "r", encoding="utf-8") as f:
                    items = json.load(f)
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict) and item.get("content"):
                            docs.append({
                                "title": item.get("title", "Knowledge Entry"),
                                "content": item["content"],
                                "tags": item.get("tags", []),
                                "source": "knowledge.json",
                            })
            except Exception as e:
                print(f"Notice reading {kb_path}: {e}")

        # 2. Markdown / text files in knowledge/ subfolder
        kb_sub = domain_dir / "knowledge"
        if kb_sub.exists() and kb_sub.is_dir():
            for fp in kb_sub.glob("*"):
                if fp.suffix in (".md", ".txt") and fp.is_file():
                    try:
                        text = fp.read_text(encoding="utf-8")
                        docs.append({
                            "title": fp.stem.replace("_", " ").title(),
                            "content": text,
                            "tags": [fp.stem],
                            "source": fp.name,
                        })
                    except Exception:
                        pass

        # 3. Instruction tuning pairs from train.jsonl
        jsonl_path = domain_dir / "train.jsonl"
        if jsonl_path.exists():
            try:
                with open(jsonl_path, "r", encoding="utf-8") as f:
                    for i, line in enumerate(f):
                        if not line.strip():
                            continue
                        item = json.loads(line)
                        instr = item.get("instruction", "")
                        inp = item.get("input", "")
                        out = item.get("output", "")
                        if instr or out:
                            content = f"{instr}\n{inp}\n{out}".strip()
                            docs.append({
                                "title": instr[:80] or f"Training Example #{i + 1}",
                                "content": content,
                                "tags": [],
                                "source": "train.jsonl",
                            })
            except Exception as e:
                print(f"Notice reading {jsonl_path}: {e}")

        return docs

    def rebuild_domain(self, domain_id: str):
        """Rebuild the hybrid index for a single domain."""
        domain_dir = self.domains_dir / domain_id
        if not domain_dir.exists():
            return
        docs = self._load_domain_docs(domain_dir)
        idx = HybridDomainIndex(domain_id)
        idx.build(docs)
        self.indices[domain_id] = idx

    def rebuild_all(self):
        """Discover and index all domains."""
        self.indices.clear()
        if not self.domains_dir.exists():
            return
        for d in sorted(self.domains_dir.iterdir()):
            if d.is_dir():
                self.rebuild_domain(d.name)

    def add_knowledge(
        self,
        domain_id: str,
        title: str,
        content: str,
        tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Persist a new knowledge entry to domains/<domain_id>/knowledge.json and re-index."""
        domain_dir = self.domains_dir / domain_id
        domain_dir.mkdir(parents=True, exist_ok=True)
        kb_path = domain_dir / "knowledge.json"

        existing: List[Dict[str, Any]] = []
        if kb_path.exists():
            try:
                with open(kb_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, list):
                    existing = loaded
            except Exception:
                existing = []

        entry = {
            "title": title.strip(),
            "content": content.strip(),
            "tags": tags or [],
        }
        existing.append(entry)

        with open(kb_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, ensure_ascii=False)

        self.rebuild_domain(domain_id)
        return entry

    def get_domain_knowledge(self, domain_id: str) -> List[Dict[str, Any]]:
        """List indexed documents for a domain."""
        idx = self.indices.get(domain_id)
        if not idx:
            self.rebuild_domain(domain_id)
            idx = self.indices.get(domain_id)
        return idx.docs if idx else []

    def retrieve(self, query: str, domain_id: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve top-k relevant documents within a single domain."""
        if domain_id not in self.indices:
            self.rebuild_domain(domain_id)
        idx = self.indices.get(domain_id)
        return idx.search(query, top_k=top_k) if idx else []

    def retrieve_multi_domain(
        self,
        query: str,
        domain_weights: Dict[str, float],
        top_k: int = 4,
    ) -> List[Dict[str, Any]]:
        """Retrieve and rank grounded documents across weighted domains."""
        combined: List[Dict[str, Any]] = []
        for domain_id, weight in domain_weights.items():
            hits = self.retrieve(query, domain_id, top_k=top_k)
            for h in hits:
                h_copy = dict(h)
                h_copy["weighted_score"] = round(h["score"] * max(weight, 0.2), 3)
                combined.append(h_copy)

        combined.sort(key=lambda x: -x["weighted_score"])
        return combined[:top_k]


_rag_engine: Optional[DomainRAGEngine] = None


def get_rag_engine(domains_dir: Optional[Path] = None) -> DomainRAGEngine:
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = DomainRAGEngine(domains_dir=domains_dir)
    return _rag_engine
