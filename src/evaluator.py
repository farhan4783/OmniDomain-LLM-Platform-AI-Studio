"""
Model, Tokenizer & Domain Adapter Evaluation Suite
Provides quantitative metrics: Perplexity, Distinct-1/Distinct-2 diversity,
tokenizer structural fidelity, and LoRA/DoRA adapter delta norms.
"""

import math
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


def evaluate_tokenizer_fidelity(tokenizer, samples: Optional[List[str]] = None) -> Dict[str, Any]:
    """Verify tokenizer preserves newlines, indentation, and code syntax."""
    test_samples = samples or [
        "def hello():\n    return 'world'",
        "const App = () => {\n  return <div>Hi</div>;\n};",
    ]
    newline_preserved = 0
    indent_preserved = 0

    for sample in test_samples:
        encoded = tokenizer.encode(sample, add_special_tokens=True)
        decoded = tokenizer.decode(encoded, skip_special_tokens=True)
        if "\n" in decoded:
            newline_preserved += 1
        if "    " in decoded or "  " in decoded:
            indent_preserved += 1

    total = max(len(test_samples), 1)
    return {
        "samples_tested": len(test_samples),
        "newline_preservation_rate": round(newline_preserved / total, 3),
        "indent_preservation_rate": round(indent_preserved / total, 3),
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
    """Inspect a saved LoRA/DoRA adapter file for parameter count and L2 delta norms."""
    if not adapter_path.exists():
        return {"exists": False}

    state = torch.load(adapter_path, map_location="cpu")
    total_elems = sum(t.numel() for t in state.values())
    l2_norm = math.sqrt(sum(float(t.float().pow(2).sum().item()) for t in state.values()))
    uses_dora = any("lora_magnitude" in k for k in state.keys())

    return {
        "exists": True,
        "mode": "dora" if uses_dora else "lora",
        "tensor_count": len(state),
        "adapter_parameters": total_elems,
        "total_l2_norm": round(l2_norm, 4),
        "file_size_kb": round(adapter_path.stat().st_size / 1024.0, 2),
    }
