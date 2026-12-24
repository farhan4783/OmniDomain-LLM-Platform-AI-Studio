# OmniDomain LLM — Deep Research, Current Innovations & Next-Generation Upgrade Roadmap (`upgrade.md`)

---

## 1. Field Research: What Has Already Been Built in This Domain

Our project sits at the intersection of four fast-moving disciplines in modern AI engineering: **Parameter-Efficient Domain Adaptation (PEFT)**, **Modular Adapter Composition**, **Efficient Transformer Architectures**, and **Grounded Retrieval-Augmented Generation (RAG)**.

### 1.1 Parameter-Efficient Domain Adaptation (LoRA → DoRA → MoE-LoRA)
- **LoRA (Hu et al., 2021)**: Freezes base transformer weights $W_0$ and learns low-rank updates $\Delta W = \frac{\alpha}{r} B A$. This eliminates catastrophic forgetting and allows lightweight (~1% parameter) per-domain specialization, though standard LoRA couples weight magnitude and direction updates together, slightly limiting capacity vs. full fine-tuning.
- **DoRA — Weight-Decomposed Low-Rank Adaptation (Liu et al., NVIDIA, ICML 2024)**: Mathematically decomposes pre-trained weights into a learnable **magnitude vector** $m$ and a **directional matrix** $V + \Delta V$:
  $$W' = m \cdot \frac{W_0 + \frac{\alpha}{r}(AB)^T}{\|W_0 + \frac{\alpha}{r}(AB)^T\|_{\text{row}}}$$
  This decouples scale from direction, closing the accuracy gap with full fine-tuning at zero extra inference latency once merged.
- **MoE-LoRA / Mixture-of-Adapters (e.g., LoRAMoE, HotMoE, MoE-Sieve)**: Replaces a single adapter per domain with token-level sparse expert routing across multiple low-rank experts, preventing cross-domain interference when handling complex multi-disciplinary prompts.

### 1.2 Dynamic Multi-Adapter Composition (LoRA-Hub & LoGo)
- **LoRA-Hub (Huang et al., 2023)** & **LoRA on the Go (LoGo)**: Instead of retraining a brand-new model for combined tasks, existing domain adapters are dynamically weighted and merged at inference time ($W = W_0 + \sum_i w_i \Delta W_i$). A single base model can simultaneously reason over legal compliance, clinical safety, and API security in one pass.

### 1.3 Efficient Transformer Backbones (GQA, RoPE, SwiGLU, FlashAttention / SDPA)
- **Grouped-Query Attention (GQA, Ainslie et al., 2023)**: Shares Key/Value heads across groups of Query heads ($n_{\text{kv}} < n_{\text{heads}}$), shrinking KV-cache memory by $4\times\text{–}8\times$ so multi-tenant servers can host many concurrent domain sessions.
- **FlashAttention / PyTorch SDPA**: Computes tiled attention inside fast SRAM without materializing $O(N^2)$ attention matrices in HBM, cutting training and prefill memory complexity while accelerating throughput.

### 1.4 Hybrid Grounding & Structured Synthesis (RAG + Constrained Schemas)
- Pure parametric weights suffer from knowledge staleness and hallucinations in high-stakes fields (Medicine, Law, Finance). Production domain systems pair **Hybrid Search (BM25 lexical precision + dense/TF-IDF semantic recall)** with **schema-driven output templates** and **verifiable source citations**.

---

## 2. What Innovations We Built in This Upgrade

Building directly on the research above, we upgraded this repository from a single-domain web-dev prototype into **OmniDomain AI** — a modular, research-aligned multi-domain LLM platform:

| Layer | Previous State | Upgraded Architecture & Innovation | File(s) |
|---|---|---|---|
| **Attention & Caching** | Standard MHA, manual matmul softmax, batch-only `generate()` | **Grouped-Query Attention (GQA)** (`n_kv_heads`), **PyTorch SDPA (FlashAttention backend)**, repetition penalty, and `stream_generate()` KV-cache generator | [`src/model.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/model.py), [`src/config.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/config.py) |
| **PEFT & Composition** | Basic `LoRALinear` (single domain only) | **DoRA (`DoRALinear`)** magnitude/direction decomposition + **LoRA-Hub style Multi-Adapter Blending (`blend_lora_state_dicts`)** | [`src/lora.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/lora.py) |
| **Cross-Domain Routing** | Manual domain selection only | **Semantic Multi-Domain Router (`DomainRouter`)** that detects cross-disciplinary queries (e.g., *HIPAA-compliant REST API*) and blends domain weights automatically | [`src/domain_router.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/domain_router.py), [`src/domain_manager.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/domain_manager.py) |
| **Knowledge Grounding** | Static hardcoded dictionary lookup | **Hybrid BM25 RAG Engine (`DomainRAGEngine`)** indexing `knowledge.json`, `train.jsonl`, and markdown docs across all domains with **live ingestion API** and **verifiable citations** | [`src/rag_engine.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/rag_engine.py), [`src/universal_card_generator.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/universal_card_generator.py) |
| **Training & Evaluation** | Fixed LR, no val split, no metrics | **DoRA training (`--dora`)**, linear warmup + cosine LR decay, gradient accumulation, auto val-split perplexity, `adapter_meta.json`, and **`src/evaluator.py`** (Distinct-n, Perplexity, Tokenizer fidelity) | [`src/train_domain.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/train_domain.py), [`src/evaluator.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/evaluator.py) |
| **Serving & Studio UI** | Static REST responses, 4 tabs | **Real-time SSE Streaming (`/generate-stream`)**, **Auto-Route mode**, **Domain & Knowledge Studio tab** (create new domains & ingest RAG docs live in-browser), and live Diagnostics metrics | [`api/main.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/api/main.py), [`frontend/app.jsx`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/frontend/app.jsx) |

---

## 3. Relevant Directions to Take This Project Next

This project can evolve along four high-impact tracks depending on your target goal:

1. **Enterprise Multi-Tenant Domain Assistant ("Private AI in a Box")**:
   A single shared base model hosting isolated, auditable DoRA adapters + RAG stores for Medical Clinics, Law Firms, FinTech teams, and Security Operations Centers (SOCs) on local/on-prem hardware with zero cloud data leakage.
2. **True Mixture-of-Adapters (MoE-LoRA) Research Testbed**:
   Advancing from request-level adapter blending (`blend_lora_state_dicts`) to **token-level learned routing**, where every token dynamically activates the top-$k$ domain experts inside each transformer block.
3. **Zero-Knowledge-to-Specialized-Model Pipeline (Synthetic Distillation)**:
   Integrating automated teacher-student distillation so a user only provides a field name or raw PDFs, and the platform automatically extracts facts, synthesizes verified SFT + DPO preference pairs, trains a DoRA adapter, and benchmarks accuracy.
4. **Edge & Cross-Platform Deployment (`webdev_app` Flutter Client)**:
   Quantizing the backbone + domain adapters to INT4/GGUF and connecting the existing Flutter scaffold (`webdev_app/`) for offline mobile/desktop domain assistance.

---

## 4. Concrete Upgrades Implementation Status (`v2.0` → `v3.0`)

All 7 roadmap upgrades below have been implemented and verified in the codebase:

| Upgrade | Implemented Capabilities | Module(s) | Status |
|---|---|---|---|
| **Upgrade 1: Token-Level MoE-LoRA Router** | `MoELoRALinear` Top-K sparse softmax gating across $E$ experts + shared generalist expert + Switch-style auxiliary load-balancing loss | [`src/moe_lora.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/moe_lora.py), [`src/train_domain.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/train_domain.py) | ✅ Implemented |
| **Upgrade 2: Post-Training DPO / GRPO Alignment** | `DPODataset`, `compute_dpo_loss`, `compute_grpo_loss`, `train_alignment()`, and per-domain `dpo.jsonl` preference pairs | [`src/train_dpo.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/train_dpo.py), [`data/domain_data_gen.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/data/domain_data_gen.py) | ✅ Implemented |
| **Upgrade 3: Hybrid RRF RAG & File Ingestion** | BM25 + TF-IDF subword vector cosine similarity fused via Reciprocal Rank Fusion (`rrf_k=60`), overlapping chunking, and `.txt/.md/.docx/.json/.jsonl/.pdf` ingestion | [`src/rag_engine.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/rag_engine.py) | ✅ Implemented |
| **Upgrade 4: Byte-Level BPE & Checkpointing** | Lossless GPT-2 byte-to-unicode BPE (`byte_level=True`, zero `<UNK>` tokens) + `use_checkpointing` activation checkpointing in `WebDevLLM` | [`src/tokenizer.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/tokenizer.py), [`src/model.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/model.py) | ✅ Implemented |
| **Upgrade 5: Synthetic Data Distillation & Benchmarks** | `DomainDistiller` synthesizing deduplicated SFT/DPO/Eval sets + `run_domain_benchmark` (RAG Recall@3, Distinct-n, AST syntax, Perplexity) | [`src/distiller.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/distiller.py), [`src/evaluator.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/evaluator.py) | ✅ Implemented |
| **Upgrade 6: INT8 / INT4 Quantization & Edge Export** | Group-wise symmetric `QuantizedLinear` (8-bit & packed 4-bit), `quantize_model()`, and `export_portable_bundle()` | [`src/quantizer.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/quantizer.py) | ✅ Implemented |
| **Upgrade 7: In-Browser Training Job Runner & Dashboard** | `TrainingJobManager` background runner, `/upload`, `/distill`, `/train`, `/train-status`, `/benchmark`, `/export` endpoints & Studio UI controls | [`src/job_runner.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/job_runner.py), [`api/main.py`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/api/main.py), [`frontend/app.jsx`](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/frontend/app.jsx) | ✅ Implemented |

---

## 5. Quick Reference: Commands Available Today

```bash
# 1. Generate SFT, DPO, & RAG knowledge bases across all 6 domains
python data/domain_data_gen.py

# 2. Fine-tune any domain using DoRA, LoRA, or Token-Level MoE-LoRA
python src/train_domain.py --domain medical --dora --epochs 3 --batch_size 4
python src/train_domain.py --domain cybersecurity --moe --num_experts 4 --top_k 2 --epochs 2

# 3. Align a domain adapter with DPO or GRPO preference pairs
python src/train_dpo.py --domain medical --method dpo --epochs 2

# 4. Run the complete verification suite (27 tests)
pytest tests/ -v

# 5. Launch the Multi-Domain FastAPI + React Web Studio
python -m uvicorn main:app --app-dir api --host 127.0.0.1 --port 8000 --reload
```
