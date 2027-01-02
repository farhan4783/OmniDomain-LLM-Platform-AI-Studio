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

## 5. Next-Frontier Upgrades Roadmap (`v3.1` → `v4.0`) — What We Can Build Next

Now that the core OmniDomain foundation (GQA + SDPA, DoRA, Token-Level MoE-LoRA, DPO/GRPO, Hybrid RRF RAG, Byte-Level BPE, Distiller, INT4/INT8 Quantizer, and In-Browser Job Runner) is implemented and verified (`27/27` tests passing), here are the highest-impact upgrades to take this project into **production-grade, frontier multi-domain AI**:

---

### Priority 1 — Architecture & Neural Backbone Scale-Up

#### Upgrade A: Multi-Domain GQA Backbone Pretraining (`d_model=768`, Byte-Level BPE `32k`) — ✅ Infrastructure & CPU GQA Backbone Implemented
- **Implemented**:
  1. **Unified Multi-Domain Corpus Builder ([data/pretrain_corpus_builder.py](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/data/pretrain_corpus_builder.py))**: Aggregates and balances documents across all 6 vertical domains (`webdev`, `medical`, `legal`, `finance`, `cybersecurity`, `edtech`) into `data/pretrain/{train,val,test}.jsonl` (`1,908` unique documents).
  2. **Fast Rust-Backed Byte-Level BPE ([src/tokenizer.py](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/tokenizer.py))**: Upgraded `WebDevTokenizer.train(..., fast=True)` with `tokenizers` `ByteLevel` BPE + 256-byte alphabet registration (`0` `<UNK>` tokens) and word caching.
  3. **Zero-Padding Sequence Packing ([src/dataset.py](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/dataset.py))**: Added `PackedPretrainDataset` concatenating documents into dense `max_length` blocks that trigger PyTorch SDPA `is_causal=True` without padding masks.
  4. **Production Pretraining Engine ([src/train.py](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/train.py), [src/config.py](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/config.py))**: Added `MODEL_PRESETS` (`base_768`, `small_384`, `tiny_256`), `n_kv_heads` GQA support, `bfloat16`/`float16` AMP (`torch.amp.autocast`), `torch.compile`, activation checkpointing (`use_checkpointing`), step-based warmup + cosine decay, and `torchrun` DDP support.
  5. **Verified Local GQA + Byte-BPE Backbone**: Pretrained `tiny_256` GQA (`n_heads=8, n_kv_heads=2, vocab_size=8000`) across 568 packed multi-domain blocks (`Val Loss: 2.4554`, `Val PPL: 11.65`) and updated `medical` DoRA (`Val PPL: 33.05`) and `cybersecurity` MoE-LoRA (`Train Loss: 2.4386`).
- **Remaining GPU Scale-Up Step**: Run the `base_768` (`d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, max_seq_length=2048, vocab_size=32000`) preset on a CUDA GPU or `torchrun` cluster once large external pretraining corpora (FineWeb-Edu, The Stack, PubMed, SEC) are mounted:
  ```bash
  python src/train.py --preset base_768 --pack --retrain_tokenizer --checkpointing --compile --epochs 3
  ```

#### Upgrade B: Speculative Decoding & INT8 KV-Cache Compression — ✅ Implemented
- **Implemented**:
  1. **INT8 KV-Cache Compression ([src/kv_cache.py](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/kv_cache.py), [src/model.py](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/model.py))**: Symmetric per-token per-head INT8 `QuantizedKVCache` with FP16 scales (`quantize_kv=True` in `forward()`, `stream_generate()`, `generate()`) and rollback `truncate_kv_caches()`.
  2. **Lossless Speculative Decoding ([src/speculative.py](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/speculative.py))**: Implemented `SelfDraftModel` (layer-early-exit zero-checkpoint draft) and rejection-sampling `speculative_generate()` / `stream_speculative_generate()` with `SpeculativeStats` (acceptance rate, tok/s, target passes, KV bytes).
  3. **API & Playground Integration ([src/inference.py](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/inference.py), [api/main.py](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/api/main.py), [frontend/app.jsx](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/frontend/app.jsx))**: Added `use_speculative`, `quantize_kv`, and `speculative_gamma` toggles and live telemetry badges to `/generate-text`, `/generate-stream`, and the React AI Playground.

---

### Priority 2 — Adapter Composition, Serving & Continual Learning

#### Upgrade C: Thread-Safe Multi-Tenant Adapter Serving & MoE-LoRA Hot-Swapping — ✅ Implemented
- **Implemented (`src/adapter_serving.py`, `src/domain_manager.py`, `src/inference.py`, `api/main.py`, `frontend/app.jsx`)**:
  1. **Universal Adapter Hot-Swapping (`LoRA` / `DoRA` / `MoE-LoRA`)**: Added `MultiTenantAdapterLinear` and `load_adapter_into_multi_tenant_bank()` auto-detecting `experts_A`, `lora_magnitude`, and standard LoRA weights so `DomainManager` can preload and hot-swap heterogeneous adapters (`medical` DoRA, `cybersecurity` MoE-LoRA, unadapted base) without mutating shared base weights or locking the model to one adapter format.
  2. **Request-Scoped & SGMV-Style (Punica) Multi-Tenant Routing**: Added `contextvars`-isolated `adapter_context` / `DomainManager.request_adapter_context` plus per-sample `batch_domain_ids` routing and `POST /domains/batch-infer`, ensuring concurrent requests and heterogeneous batches execute safely without global weight races.
  3. **Live MoE Expert Routing Telemetry**: Surfaced per-layer MoE expert token distribution (`moe_expert_usage`) across `InferenceEngine.generate_grounded()`, SSE `stream_generate()`, `/diagnostics/metrics`, and React Playground + Diagnostics views.
- **Verification**: Verified in `tests/test_upgrade_c.py` covering heterogeneous MoE-LoRA/DoRA/base switching, concurrent multi-thread isolation vs single-thread outputs, SGMV batched multi-domain routing, and FastAPI telemetry endpoints.

#### Upgrade D: TIES-Merging / DARE Adapter Fusion & Continual Learning Replay — ✅ Implemented
- **Implemented (`src/lora.py`, `src/replay_buffer.py`, `src/distiller.py`, `src/train_domain.py`, `src/domain_manager.py`, `api/main.py`, `frontend/app.jsx`)**:
  1. **TIES-Merging & DARE Adapter Fusion**: Added `dare_drop_and_rescale()`, `trim_top_magnitude()`, `dare_ties_merge_tensors()`, and `ties_dare_merge_state_dicts()` in `src/lora.py` with truncated-SVD delta-space merging (supporting heterogeneous LoRA/DoRA ranks without basis interference) exposed via `blend_lora_state_dicts(..., method="ties" | "dare" | "dare_ties")`, `DomainManager.fuse_adapters()`, and `POST /domains/fuse`.
  2. **Continual Learning Replay Buffer**: Created `ReplayBufferManager` in `src/replay_buffer.py` persisting deduplicated historical samples in `domains/<id>/replay_buffer.jsonl`, integrated auto-archiving into `DomainDistiller.distill_domain()`, and wired 15–20% replay mixing (`--replay_ratio 0.18`) plus incremental adapter resume into `src/train_domain.py` & `src/job_runner.py`.
- **Verification**: Verified in `tests/test_upgrade_d.py` covering TIES sign-election math, DARE drop/rescale, mixed-rank SVD delta fusion, continual replay buffer persistence across incremental updates, `DomainManager.fuse_adapters()`, and `POST /domains/fuse`.

---

### Priority 3 — Retrieval, Agentic Verification & Conversation Memory

#### Upgrade E: Dense Bi-Encoder Embeddings, Persistent Vector Index & Cross-Encoder Reranker — ✅ Implemented
- **Implemented (`src/vector_store.py`, `src/rag_engine.py`, `api/main.py`, `frontend/app.jsx`)**:
  1. **Dense Bi-Encoder & Persistent `vector.index`**: Added `DenseBiEncoder` (supporting cached local HuggingFace `bge-small`/`MiniLM` encoders and an offline `semantic-lsa-v1` + concept-bridge dense projection) persisted into `domains/<id>/vector.index` via `PersistentVectorIndex` (FAISS / HNSWlib when installed, or zero-pickle float32 cosine index with SHA1 fingerprint cache hit verification).
  2. **Stage-2 Cross-Encoder Reranker**: Added `CrossEncoderReranker` reranking the top-20 3-way RRF candidates (BM25 + char-TFIDF + dense vector) down to top-K precision passages with `rerank_score` and `dense_score`.
  3. **Native PDF Table/Layout Extraction & URL Ingestion**: Upgraded `extract_text_from_bytes()` (supporting `pdfplumber` tables, `pypdf`, and a built-in native PDF stream extractor) and added `DomainRAGEngine.ingest_url()` + `POST /domains/{id}/ingest-url` scraping prose and HTML tables cleanly.
- **Verification**: Verified in `tests/test_upgrade_e.py` covering paraphrase retrieval (`"heart attack blood thinner"` matching *"myocardial infarction anticoagulation"*), persistent `vector.index` disk reload cache hits, native PDF parsing, `ingest_url()` HTML/table extraction, and FastAPI endpoints.

#### Upgrade F: Agentic Tool-Use & Deterministic Domain Verification — ✅ Implemented
- **Implemented (`src/agent_tools.py`, `src/inference.py`, `api/main.py`, `frontend/app.jsx`)**:
  - **Finance Sandbox**: Added deterministic `calculate_dcf()`, `calculate_wacc()`, `calculate_sharpe_ratio()`, `calculate_var()`, and AST-whitelisted `safe_eval_math()`.
  - **Medical Calculators & Interaction Checks**: Added CKD-EPI 2021 race-free `calculate_egfr()`, `calculate_anion_gap()` (with Figge albumin correction), `calculate_map()`, and clinical `check_drug_interactions()`.
  - **WebDev / Cybersecurity Verifiers**: Added `verify_code_syntax()` (Python AST, JSON, YAML), `lint_sigma_rule()`, and `verify_owasp_checklist()`, integrated into `InferenceEngine` (`generate_grounded`, `stream_generate`), `GET /tools`, `POST /tools/execute`, and React Playground verification badges.
- **Verification**: Verified in `tests/test_upgrade_f.py` across all finance, clinical, and code/security verifiers, hybrid inference tool enrichment, and FastAPI `/tools` + `/generate-text` + `/generate-stream` endpoints.

#### Upgrade G: Multi-Turn Conversational Memory & Claim-Level Inline Citations — ✅ Implemented
- **Implemented (`src/conversation_memory.py`, `src/inference.py`, `api/main.py`, `frontend/app.jsx`)**:
  1. **Session-Backed Multi-Turn Conversation History**: Added thread-safe `ConversationMemoryManager` maintaining per-session turns, automatic sliding-window extractive summarization (`Context Summary`) when turn count or character budgets overflow, and follow-up RAG query expansion (`extract_retrieval_query()`).
  2. **Claim-Level Inline Citations (`[1]`, `[2]`)**: Added `attach_inline_citations()` linking non-code prose claims via semantic/lexical overlap directly to numbered `sources` chunks (`[1]`, `[2]`), returning structured claim-to-source mappings across `/generate-text`, SSE `/generate-stream`, session inspection endpoints (`GET /sessions`, `GET /sessions/{id}`, `DELETE /sessions/{id}`), and clickable React Playground citation badges & chunk drawers.
- **Verification**: Verified in `tests/test_upgrade_g.py` covering automatic context-window compaction/summarization, inline `[1]`/`[2]` citation linking (preserving code fences), multi-turn follow-up RAG enrichment, and FastAPI session + streaming endpoints.

---

### Priority 4 — Production Guardrails, Edge Export & Flutter Client

#### Upgrade H: Enterprise Safety Guardrails, PII/PHI Redaction & RBAC — ✅ Implemented
- **Implemented (`src/guardrails.py`, `src/rag_engine.py`, `src/distiller.py`, `src/replay_buffer.py`, `src/conversation_memory.py`, `src/inference.py`, `api/main.py`, `frontend/app.jsx`)**:
  1. **PII/PHI Redaction Middleware**: Added `PIIRedactor` automatically masking SSNs, emails, phone numbers, MRNs, credit cards, and API tokens before persisting RAG entries (`knowledge.json`), distilled SFT/DPO/eval splits, replay buffers, multi-turn conversation logs, and audit logs (`POST /security/redact`).
  2. **Groundedness / Confidence Gate**: Added configurable `ConfidenceGate` evaluating max RRF retrieval score in sensitive domains (`medical` >= 2.5, `legal` >= 2.5) inside `InferenceEngine` to refuse or flag speculative answers when grounded evidence is insufficient.
  3. **API Key / RBAC Auth & Immutable Audit Trail**: Added `RBACManager` (`viewer < editor < admin`) protecting `/domains/create`, `/domains/{id}/upload`, `/domains/{id}/ingest-url`, `/domains/{id}/distill`, `/domains/{id}/train`, `/domains/{id}/export`, `/domains/fuse`, `/security/audit-logs`, and `/security/thresholds` alongside SHA-256 hash-chained `AuditLogger` (`verify_chain()`).
- **Verification**: Verified in `tests/test_upgrade_h.py` covering PII/PHI scrubbing across datasets & logs, sensitive-domain Confidence Gate refusal vs grounded allowance, RBAC 401/403/200 enforcement, and cryptographic audit chain tamper detection.

#### Upgrade I: ONNX / GGUF Export & Flutter Mobile/Desktop App (`webdev_app/`) — ✅ Implemented
- **Implemented (`src/quantizer.py`, `api/main.py`, `frontend/app.jsx`, `webdev_app/lib/`)**:
  1. **ONNX / GGUF v3 Exporter**: Extended [src/quantizer.py](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/src/quantizer.py) with native zero-dependency GGUF v3 binary serialization (`export_gguf`, `read_gguf_header`, GGML `F32`/`F16`/`Q4_0` 32-weight packed nibbles), `export_onnx()` (native `torch.onnx.export` when installed + `torch.export` `.pt2` `ExportedProgram` & `.onnx_spec.json` edge fallback), and extended `export_portable_bundle()` + `POST /domains/{id}/export` (`export_formats`).
  2. **OmniDomain Flutter Client (`webdev_app/lib/`)**: Built multi-screen Material 3 desktop/mobile Flutter client (`WebDevApp`) with [main.dart](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/webdev_app/lib/main.dart), [omnidomain_api_client.dart](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/webdev_app/lib/services/omnidomain_api_client.dart), [domain_switcher_screen.dart](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/webdev_app/lib/screens/domain_switcher_screen.dart), [card_viewer_screen.dart](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/webdev_app/lib/screens/card_viewer_screen.dart), [streaming_chat_screen.dart](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/webdev_app/lib/screens/streaming_chat_screen.dart), and [offline_bundle_screen.dart](file:///c:/Users/Acer/Desktop/Dekstop/Work/ML/machine_learning/webdev_app/lib/screens/offline_bundle_screen.dart) supporting real-time SSE streaming, inline `[1]`/`[2]` citations, domain hot-swapping, and offline INT4/GGUF bundle loading.
- **Verification**: Verified in `tests/test_upgrade_i.py` covering GGUF v3 F16 & Q4_0 header/tensor serialization, ONNX/TorchScript bundle export, Flutter app file/contract completeness, and FastAPI `/domains/{id}/export` + `/diagnostics/metrics`.

---

## 6. Recommended Execution Order

| Phase | Target Upgrades | Effort | Impact |
|---|---|---|---|
| **Phase A (Quick High-Impact Wins)** | **Upgrade C** (MoE-LoRA hot-swap + thread-safe request routing), **Upgrade D** (TIES-Merging + replay buffer), **Upgrade G** (multi-turn chat + inline citations) | Low–Medium | Immediately upgrades multi-domain concurrency, merge quality, and UX |
| **Phase B (Accuracy & Verification)** | **Upgrade E** (FAISS/HNSW dense vectors + Cross-Encoder + PDF/URL ingest), **Upgrade F** (deterministic domain calculators & code verifier), **Upgrade H** (PII redaction + confidence gate) | Medium | Dramatically improves factual accuracy, math reliability, and domain safety |
| **Phase C (Scale & Edge Deployment)** | **Upgrade A** (32k Byte-BPE + 12-layer GQA pretraining), **Upgrade B** (Speculative decoding + INT8 KV cache), **Upgrade I** (ONNX/GGUF export + `webdev_app/` Flutter client) | High | Unlocks fluent base neural generation and true offline mobile/desktop AI |

---

## 7. Quick Reference: Commands Available Today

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
