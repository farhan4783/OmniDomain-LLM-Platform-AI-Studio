"""
Unified Multi-Domain Pretraining Corpus Builder
Upgrade A (Priority 1) from upgrade.md:
Aggregates balanced, deduplicated training/validation/test corpora across all
registered domains (WebDev, Medical, Legal, Finance, Cybersecurity, EdTech)
into data/pretrain/{train,val,test}.jsonl for GQA backbone pretraining.
"""

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional

BASE_DIR = Path(__file__).parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _dedup_hash(text: str) -> str:
    return hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest()


def collect_multi_domain_documents(base_dir: Optional[Path] = None) -> List[Dict[str, str]]:
    """Gather documents across all vertical domains and webdev knowledge stores."""
    root = Path(base_dir) if base_dir else BASE_DIR
    docs: List[Dict[str, str]] = []
    seen = set()

    def _add(text: str, domain: str, source: str):
        clean = text.strip()
        if len(clean) < 30:
            return
        h = _dedup_hash(clean)
        if h not in seen:
            seen.add(h)
            docs.append({"text": clean, "domain": domain, "source": source})

    # 1. Domain folders: train.jsonl, dpo.jsonl (chosen), knowledge.json, knowledge/*.md|txt
    domains_dir = root / "domains"
    if domains_dir.exists():
        for d_dir in sorted(domains_dir.iterdir()):
            if not d_dir.is_dir():
                continue
            d_id = d_dir.name

            train_jsonl = d_dir / "train.jsonl"
            if train_jsonl.exists():
                for line in train_jsonl.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    instr = item.get("instruction", "").strip()
                    inp = item.get("input", "").strip()
                    out = item.get("output", "").strip()
                    if instr and out:
                        if inp:
                            txt = f"[DOMAIN: {d_id.upper()}]\nUser: {instr}\nInput: {inp}\nAssistant: {out}"
                        else:
                            txt = f"[DOMAIN: {d_id.upper()}]\nUser: {instr}\nAssistant: {out}"
                        _add(txt, d_id, "train.jsonl")

            dpo_jsonl = d_dir / "dpo.jsonl"
            if dpo_jsonl.exists():
                for line in dpo_jsonl.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    prompt = item.get("prompt", "").strip()
                    chosen = item.get("chosen", "").strip()
                    if prompt and chosen:
                        _add(
                            f"[DOMAIN: {d_id.upper()}]\nUser: {prompt}\nAssistant: {chosen}",
                            d_id,
                            "dpo.jsonl",
                        )

            kb_json = d_dir / "knowledge.json"
            if kb_json.exists():
                try:
                    entries = json.loads(kb_json.read_text(encoding="utf-8"))
                    if isinstance(entries, list):
                        for e in entries:
                            if isinstance(e, dict) and e.get("content"):
                                title = e.get("title", d_id.title())
                                _add(
                                    f"[DOMAIN: {d_id.upper()}] {title}\n{e['content']}",
                                    d_id,
                                    "knowledge.json",
                                )
                except Exception:
                    pass

            kb_sub = d_dir / "knowledge"
            if kb_sub.exists():
                for fp in kb_sub.glob("*"):
                    if fp.suffix.lower() in (".md", ".txt") and fp.is_file():
                        _add(
                            f"[DOMAIN: {d_id.upper()}] {fp.stem}\n{fp.read_text(encoding='utf-8')}",
                            d_id,
                            fp.name,
                        )

    # 2. Rich curated knowledge bases in src/
    try:
        from knowledge_base import WEBDEV_KNOWLEDGE
        for key, entry in WEBDEV_KNOWLEDGE.items():
            title = entry.get("title", key)
            concept = entry.get("concept", "")
            code = entry.get("code_example", "")
            bps = "\n".join(f"- {b}" for b in entry.get("best_practices", []))
            txt = f"[DOMAIN: WEBDEV] {title}\n{concept}"
            if code:
                txt += f"\n\n```javascript\n{code}\n```"
            if bps:
                txt += f"\n\nBest Practices:\n{bps}"
            _add(txt, "webdev", "knowledge_base.py")
    except Exception:
        pass

    try:
        from universal_card_generator import DOMAIN_KNOWLEDGE_BASES
        for d_id, entries in DOMAIN_KNOWLEDGE_BASES.items():
            for key, entry in entries.items():
                title = entry.get("title", key)
                parts = [f"[DOMAIN: {d_id.upper()}] {title}"]
                for k, v in entry.items():
                    if k == "title":
                        continue
                    if isinstance(v, list):
                        parts.append(f"{k.replace('_', ' ').title()}:\n" + "\n".join(f"- {x}" for x in v))
                    elif isinstance(v, str):
                        parts.append(f"{k.replace('_', ' ').title()}: {v}")
                _add("\n\n".join(parts), d_id, "universal_card_generator.py")
    except Exception:
        pass

    # 3. Existing processed WebDev corpus (train/val/test JSON)
    processed_dir = root / "data" / "processed"
    for split_file in ("train.json", "val.json", "test.json"):
        fp = processed_dir / split_file
        if fp.exists():
            try:
                items = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(items, list):
                    for item in items:
                        txt = item.get("text", "")
                        if txt:
                            _add(f"[DOMAIN: WEBDEV]\n{txt}", "webdev", f"processed/{split_file}")
            except Exception:
                pass

    return docs


def build_pretrain_corpus(
    base_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    val_ratio: float = 0.1,
    test_ratio: float = 0.05,
    oversample_minority_domains: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Build balanced train/val/test JSONL splits under data/pretrain/.
    Balances non-webdev domain representation via controlled upsampling so
    the backbone learns cross-domain vocabulary and structure evenly.
    """
    root = Path(base_dir) if base_dir else BASE_DIR
    out_dir = Path(output_dir) if output_dir else (root / "data" / "pretrain")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_docs = collect_multi_domain_documents(root)
    rng = random.Random(seed)

    # Group by domain for stratified split & domain balancing
    by_domain: Dict[str, List[Dict[str, str]]] = {}
    for d in raw_docs:
        by_domain.setdefault(d["domain"], []).append(d)

    train_docs: List[Dict[str, str]] = []
    val_docs: List[Dict[str, str]] = []
    test_docs: List[Dict[str, str]] = []

    domain_counts: Dict[str, int] = {}
    for d_id, items in sorted(by_domain.items()):
        rng.shuffle(items)
        domain_counts[d_id] = len(items)
        n = len(items)
        if n <= 2:
            train_docs.extend(items)
            val_docs.extend(items[:1])
            continue

        n_test = max(1, int(n * test_ratio)) if n >= 10 else 0
        n_val = max(1, int(n * val_ratio))
        n_train = max(1, n - n_val - n_test)

        d_train = items[:n_train]
        d_val = items[n_train : n_train + n_val]
        d_test = items[n_train + n_val :]

        # Upsample smaller vertical domains in training split so all 6 domains
        # contribute meaningfully to base GQA representations & Byte-BPE merges
        if oversample_minority_domains and len(d_train) < 40:
            repeat_factor = min(8, max(1, 40 // len(d_train)))
            d_train = d_train * repeat_factor

        train_docs.extend(d_train)
        val_docs.extend(d_val)
        test_docs.extend(d_test)

    rng.shuffle(train_docs)
    rng.shuffle(val_docs)
    rng.shuffle(test_docs)

    for fname, subset in (("train.jsonl", train_docs), ("val.jsonl", val_docs), ("test.jsonl", test_docs)):
        with open(out_dir / fname, "w", encoding="utf-8") as f:
            for item in subset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats = {
        "unique_documents": len(raw_docs),
        "domains": domain_counts,
        "train_samples": len(train_docs),
        "val_samples": len(val_docs),
        "test_samples": len(test_docs),
        "output_dir": str(out_dir),
    }
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    stats = build_pretrain_corpus()
    print("Built unified multi-domain pretraining corpus:")
    print(json.dumps(stats, indent=2))
