# OmniDomain LLM Platform & AI Studio

A modular, domain-adaptable transformer language model and AI studio. The project features an end-to-end Machine Learning pipeline supporting **Grouped-Query Attention (GQA)**, **SDPA/FlashAttention**, **LoRA & DoRA (Weight-Decomposed Low-Rank Adaptation)**, **Semantic Cross-Domain Routing**, and **Hybrid BM25 RAG Grounding** for **any vertical field in day-to-day life** (Healthcare & Clinical Diagnosis, Legal & Compliance, Finance & Markets, Cybersecurity, EdTech, and Web Development), backed by a streaming FastAPI server and a modern React Web Studio.

> See [upgrade.md](upgrade.md) for deep research background, architectural innovations, and the next-generation upgrade roadmap.

## Project Structure

```
machine_learning/
├── domains/                   # Declarative Domain Registry, RAG Knowledge & Adapters
│   ├── webdev/                # Web development manifest & knowledge
│   ├── medical/               # Clinical medicine manifest, RAG docs, SFT data & DoRA adapter
│   ├── legal/                 # Legal & statutory compliance manifest, RAG docs & data
│   ├── finance/               # Financial modeling & market analytics manifest, RAG docs & data
│   ├── cybersecurity/         # Threat intel & vulnerability defense manifest, RAG docs & data
│   └── edtech/                # STEM tutoring & conceptual lessons manifest, RAG docs & data
├── src/                       # Core ML & Adaptation source code
│   ├── model.py               # Transformer (GQA, SDPA, Checkpointing, RoPE, SwiGLU, KV Cache, Streaming)
│   ├── kv_cache.py            # INT8 KV-Cache compression & speculative rollback utilities
│   ├── speculative.py         # Lossless Speculative Decoding (draft-verify + SelfDraftModel)
│   ├── lora.py                # PEFT Engine: LoRA, DoRA, TIES-Merging & DARE Adapter Fusion
│   ├── replay_buffer.py       # Continual Learning Replay Buffer for catastrophic-forgetting prevention
│   ├── moe_lora.py            # Token-Level Mixture-of-LoRA-Experts Router + Load Balancing
│   ├── adapter_serving.py     # Thread-safe Multi-Tenant Punica/SGMV Adapter Serving & MoE Hot-Swap
│   ├── domain_router.py       # Semantic Multi-Domain Query Router
│   ├── domain_manager.py      # Domain discovery, adapter hot-swapping & blending orchestrator
│   ├── rag_engine.py          # 2-Stage Hybrid BM25 + Dense Vector RRF + Cross-Encoder Reranker RAG & URL/PDF ingest
│   ├── agent_tools.py         # Deterministic Finance, Medical & Code/Sigma/OWASP Verification Tools
│   ├── vector_store.py        # Dense Bi-Encoder, Persistent vector.index & Cross-Encoder Reranker
│   ├── conversation_memory.py # Multi-turn Session Memory & Claim-Level Inline Citation Linker
│   ├── guardrails.py          # PII/PHI Redaction, Confidence Gate, RBAC Auth & Hash-Chained Audit Log
│   ├── distiller.py           # Automated SFT/DPO/Eval dataset distillation from domain docs
│   ├── quantizer.py           # Group-wise INT8/INT4, GGUF v3 & ONNX/ExportedProgram edge bundle exporter
│   ├── job_runner.py          # Background training & alignment job manager
│   ├── universal_card_generator.py # Schema-driven RAG-grounded knowledge card generator
│   ├── train_domain.py        # Universal domain SFT + LoRA/DoRA/MoE-LoRA training CLI
│   ├── train_dpo.py           # Post-training DPO & GRPO preference alignment CLI
│   ├── evaluator.py           # Perplexity, Distinct-n, AST syntax, Recall@3 & Benchmark harness
│   ├── tokenizer.py           # Lossless Byte-Level BPE tokenizer
│   ├── dataset.py             # PyTorch Dataset & DataLoader pipelines
│   ├── train.py               # Pretraining loop with AMP & gradient accumulation
│   ├── config.py              # Architecture & training hyperparameters
│   ├── card_generator.py      # Knowledge card generator interface
│   └── inference.py           # Grounded RAG + Autoregressive neural generation & streaming
├── data/
│   ├── pretrain_corpus_builder.py # Builds balanced multi-domain pretrain/{train,val,test}.jsonl
│   ├── domain_data_gen.py     # Generates SFT, DPO, & RAG docs for any domain
│   ├── data_collector.py      # Scrapes documentation & builds corpus
│   ├── preprocessor.py        # Text cleaning, normalization & dataset splits
│   ├── pretrain/              # Unified multi-domain pretraining splits
│   └── processed/             # train.json, val.json, test.json
├── models/
│   ├── checkpoints/           # Trained base model weights (best_model.pt)
│   └── tokenizer/             # BPE vocabulary & merges
├── api/                       # FastAPI backend
│   ├── main.py                # REST + SSE Streaming API & React frontend server
│   └── routes.py              # API route definitions
├── frontend/                  # Multi-Domain React Web Studio
│   ├── index.html             # HTML5 shell with Google Fonts & Lucide icons
│   ├── app.jsx                # Interactive React studio with Auto-Route, SSE, Studio & Benchmarks
│   ├── style.css              # Glassmorphism dark mode design system
│   ├── package.json           # React frontend metadata
├── webdev_app/                # OmniDomain Flutter Mobile/Desktop Client (SSE Chat, Domains, Cards, Offline INT4/GGUF)
│   └── lib/                   # Dart models, SSE API client, offline bundle loader & Material 3 screens
├── tests/                     # Pytest test suite
│   ├── test_model.py          # Model architecture & generation tests
│   ├── test_tokenizer.py      # Tokenizer & whitespace preservation tests
│   ├── test_domain_adaptation.py # LoRA injection, domain switching & card synthesis tests
│   ├── test_upgrades.py       # GQA, SDPA, DoRA, Blending, Router, RAG & Evaluator tests
│   ├── test_v2_upgrades.py    # MoE-LoRA, DPO/GRPO, RRF, Byte-BPE, Distiller, Quantizer & API tests
│   ├── test_upgrade_a.py      # Multi-domain corpus, fast Byte-BPE, packing & GQA pretrain tests
│   ├── test_upgrade_b.py      # Speculative Decoding & INT8 KV-Cache compression tests
│   ├── test_upgrade_c.py      # Thread-safe multi-tenant adapter routing & MoE-LoRA hot-swap tests
│   ├── test_upgrade_d.py      # TIES-Merging, DARE adapter fusion & continual replay buffer tests
│   ├── test_upgrade_e.py      # Dense Bi-Encoder, persistent vector.index, Cross-Encoder & PDF/URL ingest tests
│   ├── test_upgrade_f.py      # Deterministic Finance/Medical calculators & AST/Sigma/OWASP verifier tests
│   ├── test_upgrade_g.py      # Multi-turn conversation memory summarization & inline [1],[2] citations tests
│   ├── test_upgrade_h.py      # PII/PHI redaction, Confidence Gate refusal, RBAC 401/403 & audit trail tests
│   └── test_upgrade_i.py      # GGUF v3 (F16/Q4_0), ONNX/pt2 ExportedProgram & Flutter client contract tests
├── upgrade.md                 # Deep research survey & upgrade roadmap status
└── requirements.txt
```

## Features

- **Modern Transformer Backbone**: Grouped-Query Attention (GQA), PyTorch SDPA (FlashAttention backend), RoPE, RMSNorm, SwiGLU, KV Cache, and `stream_generate()` token streaming.
- **LoRA & DoRA + Dynamic Multi-Adapter Blending**: Train either LoRA or Weight-Decomposed LoRA (**DoRA**) adapters (~1% trainable params) and dynamically blend multiple domain adapters for cross-disciplinary queries.
- **Semantic Auto-Domain Router & Hybrid RAG**: Automatically detects domain weights (e.g., Medical + Legal + Cybersecurity) and grounds answers with verifiable citations from per-domain `knowledge.json` & `train.jsonl` indices.
- **Domain & Knowledge Studio UI**: Create brand-new vertical domains, ingest custom RAG documents in real time, and stream responses over Server-Sent Events (SSE).
- **Automated Evaluation Suite**: Tracks Perplexity, Distinct-n lexical diversity, and Tokenizer newline/indentation fidelity.

## Quickstart

```bash
# 1. Activate virtual environment and install dependencies
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 2. Run unit test suite (31 tests verifying all architecture, PEFT, RAG, quantization & Upgrade A modules)
pytest tests/ -v

# 3. Build unified multi-domain pretraining corpus & pretrain GQA + Byte-BPE backbone
python data/pretrain_corpus_builder.py
python src/train.py --preset tiny_256 --pack --retrain_tokenizer --epochs 3 --batch_size 8
# (On CUDA GPU for full 12-layer 2048-context 32k vocab scale-up):
# python src/train.py --preset base_768 --pack --retrain_tokenizer --checkpointing --compile --epochs 3

# 4. Generate SFT, DPO, & RAG knowledge stores across domains
python data/domain_data_gen.py

# 4. Fine-tune for any domain using DoRA, LoRA, or Token-Level MoE-LoRA
python src/train_domain.py --domain medical --dora --epochs 3 --batch_size 4
python src/train_domain.py --domain cybersecurity --moe --num_experts 4 --top_k 2 --epochs 2

# 5. Align with DPO or GRPO safety/reasoning preference pairs
python src/train_dpo.py --domain medical --method dpo --epochs 2

# 5. Start the Web Studio & API Server
python -m uvicorn main:app --app-dir api --host 127.0.0.1 --port 8000 --reload
```

Navigate to **`http://localhost:8000`** to access the OmniDomain AI Studio!

## API Endpoints

- `GET /` - OmniDomain Web Studio GUI
- `GET /domains` - List all registered vertical domains and adapter metadata
- `POST /domains/select` - Hot-swap active domain and LoRA/DoRA adapter (`{"domain_id": "medical"}`)
- `POST /domains/route` - Classify query across domains and return affinity weights
- `POST /domains/fuse` - Conflict-free TIES-Merging / DARE adapter fusion
- `POST /domains/create` - Dynamically register a new vertical domain manifest
- `GET /domains/{domain_id}/knowledge`, `POST /domains/{domain_id}/knowledge`, `POST /domains/{domain_id}/upload`, & `POST /domains/{domain_id}/ingest-url` - Inspect or ingest `.txt/.md/.docx/.pdf/.json/.jsonl` files & web URLs into RAG + `vector.index`
- `POST /domains/{domain_id}/distill` - Auto-distill SFT (`train.jsonl`), DPO (`dpo.jsonl`), and `eval.jsonl` datasets
- `POST /domains/{domain_id}/train` & `GET /domains/{domain_id}/train-status` - Launch & monitor background LoRA/DoRA/MoE-LoRA/DPO/GRPO jobs
- `POST /domains/{domain_id}/benchmark` - Run RAG Recall@3, Distinct-n, AST syntax & Perplexity benchmark
- `POST /domains/{domain_id}/export` - Export INT8 or packed INT4 quantized edge bundle
- `POST /generate-card` - Generate a RAG-grounded knowledge card (supports `domain_id: "auto"`)
- `POST /generate-text` - Grounded RAG or neural text generation
- `POST /generate-stream` - Real-time Server-Sent Events (SSE) token streaming
- `GET /sessions`, `GET /sessions/{id}`, `DELETE /sessions/{id}` - Multi-turn conversation memory & summary state
- `GET /tools` & `POST /tools/execute` - Deterministic finance, clinical, and code/security verification tools
- `POST /security/redact`, `GET /security/audit-logs`, & `POST /security/thresholds` - PII scrubbing, immutable audit trail & Confidence Gate config
- `POST /domains/batch-infer` - SGMV-style single-batch multi-tenant adapter inference
- `GET /diagnostics/metrics` - Architecture, tokenizer fidelity, and RAG/adapter diagnostics

## Training for a New Custom Domain

To train the model for a brand new domain (e.g., `agriculture`, `realestate`, or `biotech`):
1. Create `domains/<new_domain>/config.json` with card sections, display name, and default topics.
2. Place instruction samples in `domains/<new_domain>/train.jsonl` (using `instruction`, `input`, `output` JSON format).
3. Run the one-line training command:
   ```bash
   python src/train_domain.py --domain <new_domain> --epochs 3 --batch_size 4
   ```
4. The trained adapter is saved to `domains/<new_domain>/adapter.pt` and is immediately selectable in the API and Web Studio!

## License

MIT

