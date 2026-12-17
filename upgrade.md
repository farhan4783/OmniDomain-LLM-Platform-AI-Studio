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

## 4. Concrete Next Upgrades Roadmap

Below is the prioritized blueprint for the next engineering milestones (`v2.0` → `v3.0`):

### Upgrade 1: Token-Level MoE-LoRA Router (Learned Gating Network)
- **What**: Replace request-level linear blending in `src/lora.py` with a lightweight learned router $G(x) = \text{TopK}(\text{Softmax}(x W_g))$ per transformer layer that routes individual tokens across $E$ domain experts (plus 1 shared generalist expert).
- **Why**: A medical-legal-code query doesn't just blend weights uniformly—code syntax tokens (`async def`, `SELECT`) should route to the `webdev` expert while regulatory tokens (`45 CFR 164.312`, `BAA`) route to `legal`, eliminating representation interference.
- **Key Safeguard**: Add an auxiliary **load-balancing loss** ($\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_i$) to prevent expert collapse.

### Upgrade 2: Post-Training Alignment via DPO / GRPO (Preference & Reasoning Optimization)
- **What**: Add `src/train_dpo.py` implementing **Direct Preference Optimization (DPO)** and **Group Relative Policy Optimization (GRPO)** on top of SFT DoRA adapters.
- **Why**: SFT teaches format and facts, but DPO/GRPO teaches *safety boundaries and reasoning accuracy*—critical for Medicine (refusing unsafe dosages), Finance (verifiable numerical derivations), and Cybersecurity (defensive vs. offensive framing).
- **Dataset Format**: `(prompt, chosen_response, rejected_response)` JSONL pairs per domain.

### Upgrade 3: Dense Vector Embeddings + HNSW Hybrid Retrieval & PDF/Docx Ingestion
- **What**: Upgrade `src/rag_engine.py` from pure BM25 lexical scoring to **Reciprocal Rank Fusion (RRF)** combining BM25 + dense sentence embeddings (e.g., `bge-small-en-v1.5` or `all-MiniLM-L6-v2` cached in FAISS/HNSWlib) plus **chunked PDF, DOCX, and Markdown ingestion** with overlap windows.
- **Why**: Lexical BM25 misses paraphrases (e.g. *"high blood sugar emergency"* vs. *"Diabetic Ketoacidosis"*). Hybrid dense + sparse RRF boosts recall dramatically while preserving exact medical/legal/CVE identifier matching.

### Upgrade 4: Pretraining Scale-Up & Byte-Level BPE (Tiktoken / SentencePiece Parity)
- **What**:
  1. Upgrade `src/tokenizer.py` to **Byte-Level BPE** (256 base byte tokens + zero `<UNK>` tokens) so any Unicode character, mathematical symbol ($\sum, \nabla, \lambda$), chemical formula, or code operator encodes losslessly.
  2. Train a unified **GQA base backbone** (`d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, max_seq_length=2048`) on a balanced multi-domain corpus (FineWeb-Edu + The Stack + PubMed abstracts + SEC/Legal open texts) with `torch.compile`, `bfloat16` AMP, and activation checkpointing.
- **Why**: Right now the local checkpoint in `models/checkpoints/best_model.pt` is a tiny 4-layer dev run (`d_model=256`). A properly pretrained GQA backbone turns DoRA fine-tuning into genuinely fluent, high-reasoning neural generation across every field.

### Upgrade 5: Automated Synthetic Data Distillation & Domain Benchmark Harness
- **What**: Upgrade `data/domain_data_gen.py` + `src/evaluator.py` with:
  - **Self-Instruct / Document-to-QA Pipeline**: Ingest raw domain textbooks/PDFs → chunk → generate verified Q&A + negative distractors → filter by diversity & length → emit `train.jsonl` + `eval.jsonl`.
  - **Domain Accuracy Benchmarks**: Automated multiple-choice & rubric scoring (e.g., MedQA-style clinical vignettes, Legal clause risk detection F1, Python/JS AST syntax execution check for WebDev).

### Upgrade 6: Quantization (QLoRA / INT4 / GGUF) & Multi-Tenant Batched Serving
- **What**:
  - **4-bit NF4 Quantization (QLoRA)** for training 1B–7B backbones on consumer GPUs (6–8 GB VRAM).
  - **SGMV / Punica-style Batched Multi-LoRA Inference**: Serve concurrent requests for different domains (`medical`, `finance`, `legal`) in a single GPU batch without swapping weights globally.
  - **Export to GGUF / ONNX**: Run quantized domain models locally inside the Flutter app (`webdev_app/`) or browser via WebGPU.

### Upgrade 7: In-Browser Training Job Runner & Observability Dashboard
- **What**: Wire `src/train_domain.py` into FastAPI background tasks (`POST /domains/{id}/train`, `GET /domains/{id}/train-status`) with live loss/perplexity charts streamed to the **Domain Studio** tab in React (`frontend/app.jsx`).
- **Why**: Non-technical domain experts (doctors, teachers, lawyers, analysts) can upload domain documents, click **Train DoRA Adapter**, watch perplexity drop live, and test the specialized AI immediately without touching a terminal.

---

## 5. Quick Reference: Commands Available Today

```bash
# 1. Generate SFT datasets & RAG knowledge bases across all 6 domains
python data/domain_data_gen.py

# 2. Fine-tune any domain using DoRA (Weight-Decomposed Low-Rank Adaptation)
python src/train_domain.py --domain medical --dora --epochs 3 --batch_size 4

# 3. Run the complete verification suite (20 tests)
pytest tests/ -v

# 4. Launch the Multi-Domain FastAPI + React Web Studio
python -m uvicorn main:app --app-dir api --host 127.0.0.1 --port 8000 --reload
```
