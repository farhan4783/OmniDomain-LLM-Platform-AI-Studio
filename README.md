# OmniDomain LLM Platform & AI Studio

A modular, domain-adaptable transformer language model and AI studio. The project features an end-to-end Machine Learning pipeline supporting Low-Rank Adaptation (LoRA) for **any vertical field in day-to-day life** (Healthcare & Clinical Diagnosis, Legal & Compliance, Finance & Markets, Cybersecurity, EdTech, and Web Development), backed by a high-performance FastAPI server and a modern React Web Studio.

## Project Structure

```
machine_learning/
├── domains/                   # Declarative Domain Registry & Adapters
│   ├── webdev/                # Web development manifest & knowledge
│   ├── medical/               # Clinical medicine manifest, training data & LoRA adapter
│   ├── legal/                 # Legal & statutory compliance manifest & data
│   ├── finance/               # Financial modeling & market analytics manifest & data
│   ├── cybersecurity/         # Threat intel & vulnerability defense manifest & data
│   └── edtech/                # STEM tutoring & conceptual lessons manifest & data
├── src/                       # Core ML & Adaptation source code
│   ├── model.py               # Transformer architecture (RMSNorm, RoPE, SwiGLU, KV Cache, Top-p)
│   ├── lora.py                # Parameter-Efficient Fine-Tuning (LoRA Linear Layers & Adapters)
│   ├── domain_manager.py      # Domain discovery, hot-swapping & schema orchestration
│   ├── universal_card_generator.py # Schema-driven multi-domain knowledge card generator
│   ├── train_domain.py        # Universal domain SFT & LoRA training CLI
│   ├── tokenizer.py           # Whitespace-preserving BPE tokenizer
│   ├── dataset.py             # PyTorch Dataset & DataLoader pipelines
│   ├── train.py               # Pretraining loop with AMP & gradient accumulation
│   ├── config.py              # Architecture & training hyperparameters
│   ├── card_generator.py      # Knowledge card generator interface
│   └── inference.py           # Autoregressive neural generation & KV cache
├── data/
│   ├── domain_data_gen.py     # Generates SFT instruction datasets for any domain
│   ├── data_collector.py      # Scrapes documentation & builds corpus
│   ├── preprocessor.py        # Text cleaning, normalization & dataset splits
│   └── processed/             # train.json, val.json, test.json
├── models/
│   ├── checkpoints/           # Trained base model weights (best_model.pt)
│   └── tokenizer/             # BPE vocabulary & merges
├── api/                       # FastAPI backend
│   ├── main.py                # REST API & React frontend server with multi-domain routes
│   └── routes.py              # API route definitions
├── frontend/                  # Multi-Domain React Web Studio
│   ├── index.html             # HTML5 shell with Google Fonts & Lucide icons
│   ├── app.jsx                # Interactive React application with Domain Switcher
│   ├── style.css              # Glassmorphism dark mode design system
│   └── package.json           # React frontend metadata
├── tests/                     # Pytest test suite (14 passing tests)
│   ├── test_model.py          # Model architecture & generation tests
│   ├── test_tokenizer.py      # Tokenizer & whitespace preservation tests
│   └── test_domain_adaptation.py # LoRA injection, domain switching & card synthesis tests
└── requirements.txt
```

## Features

- **Custom Transformer Architecture**: RoPE (Rotary Position Embeddings), RMSNorm, SwiGLU activation, and Key-Value (KV) cache with verified Top-p nucleus sampling and repetition penalty.
- **Universal Domain Adaptability**: Train for **any field in day-to-day life** by adding a `domains/<field>/config.json` manifest.
- **LoRA (Low-Rank Adaptation)**: Fine-tune only ~0.6% of weights per domain (frozen base weights + trainable low-rank adapters), hot-swapping domains instantaneously without GPU reloading.
- **Whitespace & Indentation-Preserving Tokenizer**: Retains indentation spaces, tabs, and newlines without collapsing code syntax or document formatting.
- **Schema-Driven Knowledge Cards**: Dynamically renders domain-specific sections (e.g. Clinical Protocols for Medical, Precedents for Legal, DCF Models for Finance).
- **Interactive Multi-Domain React Studio**: Dynamic domain switcher dropdown, field-tailored preset topics, live card generation, and diagnostics.
- **Unified FastAPI Backend**: High-throughput REST API serving multi-domain endpoints, model diagnostics, and static web studio.

## Quickstart

```bash
# 1. Activate virtual environment and install dependencies
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 2. Run unit test suite (14 tests verifying architecture & domain adaptation)
pytest tests/

# 3. Generate domain instruction datasets (Medical, Legal, Finance, Cybersecurity, EdTech)
python data/domain_data_gen.py

# 4. Fine-tune for any domain using LoRA (e.g., Medical)
python src/train_domain.py --domain medical --epochs 3 --batch_size 4

# 5. Start the Web Studio & API Server
python -m uvicorn main:app --app-dir api --host 127.0.0.1 --port 8000 --reload
```

Navigate to **`http://localhost:8000`** to access the OmniDomain AI Studio!

## API Endpoints

- `GET /` - OmniDomain Web Studio GUI
- `GET /domains` - List all registered vertical domains and active status
- `POST /domains/select` - Hot-swap active domain and LoRA adapter (`{"domain_id": "medical"}`)
- `POST /generate-card` - Generate a schema-compliant knowledge card for any topic and domain
- `POST /generate-batch` - Generate multiple cards in batch
- `POST /generate-text` - Autoregressive neural text generation with KV cache
- `GET /topics?domain=<id>` - Categorized topics catalog for the selected domain
- `GET /model-info` - Active model parameters, vocabulary, and compute device metadata
- `GET /health` - Backend and compute device health check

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

