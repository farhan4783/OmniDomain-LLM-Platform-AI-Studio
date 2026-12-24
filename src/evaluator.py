"""
Model, Tokenizer, RAG & Domain Benchmark Evaluation Suite
Upgrade 5 from upgrade.md:
Computes Perplexity, Distinct-1/Distinct-2 diversity, tokenizer structural fidelity,
Python AST syntax validity, RAG Recall@k, and full Domain Benchmark reports.
"""

import ast
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Any, Optional
import torch
import torch.nn as nn


def compute_distinct_n(texts: List[str], n: int = 1) -> float:
    """Compute Distinct-n lexical diversity ratio across generated texts."""
    total_ngrams = 0
    unique_ngrams = set()
    for text in texts:
        tokens = text.split()
        if len(tokens) < n:
            continue
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i : i + n])
            unique_ngrams.add(ngram)
            total_ngrams += 1
    return round(len(unique_ngrams) / total_ngrams, 4) if total_ngrams > 0 else 0.0


def evaluate_python_syntax(texts: List[str]) -> Dict[str, Any]:
    """Extract ```python code blocks and verify syntactic validity using Python AST."""
    blocks = []
    for text in texts:
        found = re.findall(r"```python\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        blocks.extend(found)

    if not blocks:
        return {"code_blocks_checked": 0, "syntax_pass_rate": 1.0}

    passed = 0
    for code in blocks:
        try:
            ast.parse(code.strip())
            passed += 1
        except SyntaxError:
            pass

    return {
        "code_blocks_checked": len(blocks),
        "syntax_pass_rate": round(passed / len(blocks), 4),
    }


def evaluate_tokenizer_fidelity(tokenizer, samples: Optional[List[str]] = None) -> Dict[str, Any]:
    """Verify tokenizer preserves newlines, indentation, and unicode symbols."""
    test_samples = samples or [
        "def hello():\n    return 'world'",
        "const App = () => {\n  return <div>Hi</div>;\n};",
    ]
    newline_preserved = 0
    indent_preserved = 0
    exact_roundtrip = 0

    for sample in test_samples:
        encoded = tokenizer.encode(sample, add_special_tokens=True)
        decoded = tokenizer.decode(encoded, skip_special_tokens=True)
        if "\n" in decoded:
            newline_preserved += 1
        if "    " in decoded or "  " in decoded:
            indent_preserved += 1
        if decoded.strip() == sample.strip():
            exact_roundtrip += 1

    total = max(len(test_samples), 1)
    return {
        "samples_tested": len(test_samples),
        "newline_preservation_rate": round(newline_preserved / total, 3),
        "indent_preservation_rate": round(indent_preserved / total, 3),
        "exact_roundtrip_rate": round(exact_roundtrip / total, 3),
        "byte_level": bool(getattr(tokenizer, "byte_level", False)),
        "vocab_size": len(tokenizer),
    }


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    tokenizer,
    texts: List[str],
    max_length: int = 256,
    device: str = "cpu",
) -> Dict[str, float]:
    """Compute token-level cross-entropy loss and perplexity over evaluation texts."""
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.special_token_ids.get("pad_token", 0))
    total_loss = 0.0
    evaluated = 0

    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=True)[:max_length]
        if len(ids) < 2:
            continue
        input_tensor = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        logits = model(input_tensor)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_tensor[..., 1:].contiguous()
        loss = criterion(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        total_loss += float(loss.item())
        evaluated += 1

    avg_loss = total_loss / max(evaluated, 1)
    return {
        "samples_evaluated": evaluated,
        "avg_loss": round(avg_loss, 4),
        "perplexity": round(math.exp(min(avg_loss, 20.0)), 2),
    }


def inspect_adapter_weights(adapter_path: Path) -> Dict[str, Any]:
    """Inspect a saved LoRA/DoRA/MoE adapter file for parameter count and L2 delta norms."""
    if not adapter_path.exists():
        return {"exists": False}

    state = torch.load(adapter_path, map_location="cpu")
    total_elems = sum(t.numel() for t in state.values())
    l2_norm = math.sqrt(sum(float(t.float().pow(2).sum().item()) for t in state.values()))
    uses_moe = any("experts_A" in k for k in state.keys())
    uses_dora = any("lora_magnitude" in k for k in state.keys())
    mode = "moe_lora" if uses_moe else ("dora" if uses_dora else "lora")

    return {
        "exists": True,
        "mode": mode,
        "tensor_count": len(state),
        "adapter_parameters": total_elems,
        "total_l2_norm": round(l2_norm, 4),
        "file_size_kb": round(adapter_path.stat().st_size / 1024.0, 2),
    }


def run_domain_benchmark(
    domain_id: str,
    rag_engine,
    model: Optional[nn.Module] = None,
    tokenizer=None,
    domains_dir: Optional[Path] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Execute end-to-end benchmark for a domain:
    - RAG Recall@3 on eval.jsonl or knowledge.json queries
    - Distinct-1 / Distinct-2 diversity of reference/training outputs
    - Model perplexity on domain outputs (if model & tokenizer loaded)
    - Adapter metadata & L2 diagnostics
    """
    base_dir = Path(domains_dir) if domains_dir else Path(__file__).parent.parent / "domains"
    domain_dir = base_dir / domain_id

    eval_cases: List[Dict[str, str]] = []
    eval_path = domain_dir / "eval.jsonl"
    if eval_path.exists():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                eval_cases.append(json.loads(line))
    elif (domain_dir / "knowledge.json").exists():
        docs = json.loads((domain_dir / "knowledge.json").read_text(encoding="utf-8"))
        for d in docs:
            eval_cases.append({
                "query": d.get("title", ""),
                "expected_title": d.get("title", ""),
                "reference_output": d.get("content", ""),
            })

    # 1. RAG Recall@3
    hits_found = 0
    ref_texts = []
    for case in eval_cases:
        query = case.get("query", "")
        expected = case.get("expected_title", "").lower()
        ref = case.get("reference_output", "")
        if ref:
            ref_texts.append(ref)
        results = rag_engine.retrieve(query, domain_id=domain_id, top_k=3)
        if any(expected in r["title"].lower() or r["title"].lower() in expected for r in results):
            hits_found += 1

    rag_recall = round(hits_found / len(eval_cases), 4) if eval_cases else 0.0

    # 2. Diversity & Syntax
    distinct_1 = compute_distinct_n(ref_texts, n=1)
    distinct_2 = compute_distinct_n(ref_texts, n=2)
    syntax_check = evaluate_python_syntax(ref_texts)

    # 3. Neural Perplexity (if model available)
    ppl_metrics = (
        evaluate_perplexity(model, tokenizer, ref_texts[:10], device=device)
        if (model is not None and tokenizer is not None and ref_texts)
        else None
    )

    # 4. Adapter Inspection
    adapter_stats = inspect_adapter_weights(domain_dir / "adapter.pt")

    return {
        "domain_id": domain_id,
        "eval_cases": len(eval_cases),
        "rag_recall_at_3": rag_recall,
        "distinct_1": distinct_1,
        "distinct_2": distinct_2,
        "syntax": syntax_check,
        "neural_perplexity": ppl_metrics,
        "adapter": adapter_stats,
    }
