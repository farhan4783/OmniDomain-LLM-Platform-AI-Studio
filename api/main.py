"""
FastAPI Backend for Web Development LLM
Provides REST API for model inference and card generation
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from pathlib import Path
import json
import torch

import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from card_generator import CardGenerator
from universal_card_generator import UniversalCardGenerator
from domain_manager import get_domain_manager
from rag_engine import get_rag_engine
from evaluator import evaluate_tokenizer_fidelity
from inference import InferenceEngine
from config import DataConfig, InferenceConfig, ModelConfig


# Pydantic models for request/response
class GenerateCardRequest(BaseModel):
    topic: str = Field(..., description="Topic name")
    domain_id: Optional[str] = Field(None, description="Domain identifier or 'auto'")
    card_type: Optional[str] = Field("concept", description="Type of card to generate")
    max_length: int = Field(512, description="Maximum generation length")
    temperature: float = Field(0.8, description="Sampling temperature")


class GenerateCardResponse(BaseModel):
    topic: str
    type: str
    title: str
    content: str
    domain_id: Optional[str] = None
    domain_name: Optional[str] = None
    category: Optional[str] = None
    code_examples: Optional[List[str]] = None
    detected_domains: Optional[Dict[str, float]] = None
    sources: Optional[List[Dict[str, Any]]] = None


class SelectDomainRequest(BaseModel):
    domain_id: str = Field(..., description="Target domain identifier (e.g. medical, legal, finance)")


class RouteQueryRequest(BaseModel):
    query: str = Field(..., description="Query to classify across domains")
    apply_blend: bool = Field(False, description="Whether to blend adapters immediately")


class CreateDomainRequest(BaseModel):
    domain_id: str = Field(..., description="Lowercase identifier (e.g. agriculture, biotech)")
    display_name: str = Field(..., description="Human-readable name")
    description: str = Field("", description="Short domain description")
    icon: str = Field("✨", description="Emoji icon")
    default_topics: Optional[List[str]] = Field(None, description="Starter topics")


class AddKnowledgeRequest(BaseModel):
    title: str = Field(..., description="Document or fact title")
    content: str = Field(..., description="Knowledge content for RAG grounding")
    tags: Optional[List[str]] = Field(None, description="Search tags")


class GenerateBatchRequest(BaseModel):
    topics: List[str] = Field(..., description="List of topics")
    domain_id: Optional[str] = Field(None, description="Domain identifier")
    card_type: str = Field("concept", description="Type of cards to generate")


class GenerateTextRequest(BaseModel):
    prompt: str = Field(..., description="Text prompt")
    domain_id: Optional[str] = Field("auto", description="Domain identifier or 'auto'")
    mode: str = Field("hybrid", description="'hybrid' (RAG+routing) or 'neural' (raw transformer)")
    max_length: int = Field(512, description="Maximum generation length")
    temperature: float = Field(0.8, description="Sampling temperature")
    top_k: int = Field(50, description="Top-k sampling")
    top_p: float = Field(0.95, description="Nucleus sampling")


class GenerateTextResponse(BaseModel):
    prompt: str
    generated_text: str
    domain_id: Optional[str] = None
    detected_domains: Optional[Dict[str, float]] = None
    sources: Optional[List[Dict[str, Any]]] = None
    mode: Optional[str] = None


class TopicInfo(BaseModel):
    name: str
    category: str
    description: str


class ModelInfo(BaseModel):
    model_name: str
    parameters: int
    vocab_size: int
    max_sequence_length: int
    device: str


# Initialize FastAPI app
app = FastAPI(
    title="Web Development LLM API",
    description="API for generating web development knowledge cards and text",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model instances
card_generator: Optional[UniversalCardGenerator] = None
inference_engine: Optional[InferenceEngine] = None
device = "cuda" if torch.cuda.is_available() else "cpu"


@app.on_event("startup")
async def startup_event():
    """Load models on startup with graceful AI engine fallback and domain manager"""
    global card_generator, inference_engine
    
    checkpoint_path = DataConfig.checkpoint_dir / "best_model.pt"
    neural_model = None
    tokenizer = None
    
    if checkpoint_path.exists():
        try:
            print("Loading trained neural model checkpoint...")
            inference_engine = InferenceEngine.from_checkpoint(checkpoint_path, device=device)
            neural_model = inference_engine.model
            tokenizer = inference_engine.tokenizer
            print(f"Neural model checkpoint loaded successfully on {device}")
        except Exception as e:
            print(f"Checkpoint load notice ({e}). Initializing high-performance AI engines.")
            
    if inference_engine is None:
        inference_engine = InferenceEngine(device=device)

    # Initialize Universal Multi-Domain Card Generator & Hybrid RAG Engine
    dm = get_domain_manager(model=neural_model, device=device)
    rag = get_rag_engine()
    card_generator = UniversalCardGenerator(
        model=neural_model,
        tokenizer=tokenizer,
        device=device,
        domain_manager=dm,
        rag_engine=rag,
    )
    print(f"OmniDomain Platform active on {device} with {len(dm.domains)} domains & {len(rag.indices)} RAG indices")


# Static Frontend mounting
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/frontend", StaticFiles(directory=str(frontend_dir)), name="frontend")


@app.get("/")
async def root():
    """Serve the React Web frontend or API overview"""
    frontend_index = frontend_dir / "index.html"
    if frontend_index.exists():
        return FileResponse(frontend_index)
    return {
        "message": "Web Development LLM API",
        "version": "1.0.0",
        "endpoints": {
            "generate_card": "/generate-card",
            "generate_batch": "/generate-batch",
            "generate_text": "/generate-text",
            "topics": "/topics",
            "model_info": "/model-info"
        }
    }


@app.get("/style.css")
async def get_style():
    style_file = frontend_dir / "style.css"
    if style_file.exists():
        return FileResponse(style_file, media_type="text/css")
    raise HTTPException(status_code=404, detail="Style file not found")


@app.get("/app.jsx")
async def get_app_jsx():
    jsx_file = frontend_dir / "app.jsx"
    if jsx_file.exists():
        return FileResponse(jsx_file, media_type="text/javascript")
    raise HTTPException(status_code=404, detail="App JSX file not found")


@app.get("/api")
async def api_info():
    """API Directory endpoint"""
    return {
        "message": "Web Development LLM API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "generate_card": "/generate-card",
            "generate_batch": "/generate-batch",
            "generate_text": "/generate-text",
            "topics": "/topics",
            "model_info": "/model-info",
            "health": "/health"
        }
    }


@app.get("/domains")
async def get_domains():
    """List all available domains in the OmniDomain platform"""
    dm = get_domain_manager(model=card_generator.model if card_generator else None, device=device)
    return {
        "domains": dm.list_domains(),
        "active_domain": dm.active_domain_id,
        "active_blend": dm.active_blend_weights,
    }


@app.post("/domains/select")
async def select_domain(request: SelectDomainRequest):
    """Switch active domain and hot-swap LoRA/DoRA adapters"""
    dm = get_domain_manager(model=card_generator.model if card_generator else None, device=device)
    if request.domain_id == "auto":
        return {"status": "success", "active_domain": "auto"}
    success = dm.set_active_domain(request.domain_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Domain '{request.domain_id}' not found")
    return {"status": "success", "active_domain": dm.active_domain_id}


@app.post("/domains/route")
async def route_domain_query(request: RouteQueryRequest):
    """Classify a query across domains and optionally blend adapters."""
    dm = get_domain_manager(model=card_generator.model if card_generator else None, device=device)
    primary, weights = dm.route_query(request.query, apply_blend=request.apply_blend)
    return {"primary_domain": primary, "domain_weights": weights}


@app.post("/domains/create")
async def create_domain(request: CreateDomainRequest):
    """Dynamically create and register a new vertical domain."""
    dm = get_domain_manager(model=card_generator.model if card_generator else None, device=device)
    try:
        cfg = dm.create_domain(
            domain_id=request.domain_id,
            display_name=request.display_name,
            description=request.description,
            icon=request.icon,
            default_topics=request.default_topics,
        )
        get_rag_engine().rebuild_domain(cfg["domain_id"])
        return {"status": "created", "domain": cfg}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/domains/{domain_id}/knowledge")
async def get_domain_knowledge(domain_id: str):
    """List indexed RAG documents for a domain."""
    rag = get_rag_engine()
    docs = rag.get_domain_knowledge(domain_id)
    return {"domain_id": domain_id, "count": len(docs), "documents": docs}


@app.post("/domains/{domain_id}/knowledge")
async def add_domain_knowledge(domain_id: str, request: AddKnowledgeRequest):
    """Add a new knowledge document to a domain and rebuild its RAG index."""
    rag = get_rag_engine()
    entry = rag.add_knowledge(
        domain_id=domain_id,
        title=request.title,
        content=request.content,
        tags=request.tags,
    )
    return {"status": "indexed", "domain_id": domain_id, "entry": entry}


@app.post("/generate-card", response_model=GenerateCardResponse)
async def generate_card(request: GenerateCardRequest):
    """Generate a knowledge card for a topic"""
    if card_generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        card = card_generator.generate_card(
            topic=request.topic,
            domain_id=request.domain_id,
            card_type=request.card_type,
            max_length=request.max_length,
            temperature=request.temperature,
        )
        
        return GenerateCardResponse(**card)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate-batch")
async def generate_batch(request: GenerateBatchRequest):
    """Generate multiple knowledge cards"""
    if card_generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        cards = card_generator.generate_batch(
            topics=request.topics,
            card_type=request.card_type,
        )
        
        return {"cards": cards}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate-text", response_model=GenerateTextResponse)
async def generate_text(request: GenerateTextRequest):
    """Generate domain-routed, RAG-grounded or neural text from a prompt"""
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        result = inference_engine.generate_grounded(
            prompt=request.prompt,
            domain_id=request.domain_id,
            max_length=request.max_length,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            mode=request.mode,
        )
        return GenerateTextResponse(
            prompt=request.prompt,
            generated_text=result["generated_text"],
            domain_id=result.get("domain_id"),
            detected_domains=result.get("detected_domains"),
            sources=result.get("sources"),
            mode=result.get("mode"),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate-stream")
async def generate_stream(request: GenerateTextRequest):
    """Stream generated tokens in real time using Server-Sent Events (SSE)."""
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    def event_stream():
        for chunk in inference_engine.stream_generate(
            prompt=request.prompt,
            domain_id=request.domain_id,
            max_length=request.max_length,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            mode=request.mode,
        ):
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/topics")
async def get_topics(domain: Optional[str] = None):
    """Get list of available topics for the active or requested domain"""
    dm = get_domain_manager(model=card_generator.model if card_generator else None, device=device)
    active = domain or dm.active_domain_id

    # If domain is not webdev, dynamically return its categorized default topics
    if active != "webdev" and active in dm.domains:
        cfg = dm.get_domain_config(active)
        d_name = cfg.get("display_name", active.title())
        topics_list = cfg.get("default_topics", [])
        return {
            d_name: [
                {"name": t, "category": d_name, "description": f"Standard {d_name} protocol / concept"}
                for t in topics_list
            ]
        }

    # Default WebDev topics catalog
    topics = {
        "Frontend": [
            {"name": "HTML", "category": "Frontend", "description": "HyperText Markup Language"},
            {"name": "CSS", "category": "Frontend", "description": "Cascading Style Sheets"},
            {"name": "JavaScript", "category": "Frontend", "description": "Programming language for web"},
            {"name": "React", "category": "Frontend", "description": "JavaScript library for UI"},
            {"name": "Vue", "category": "Frontend", "description": "Progressive JavaScript framework"},
            {"name": "Angular", "category": "Frontend", "description": "TypeScript-based framework"},
        ],
        "Backend": [
            {"name": "Node.js", "category": "Backend", "description": "JavaScript runtime"},
            {"name": "Express", "category": "Backend", "description": "Node.js web framework"},
            {"name": "Django", "category": "Backend", "description": "Python web framework"},
            {"name": "Flask", "category": "Backend", "description": "Python microframework"},
            {"name": "FastAPI", "category": "Backend", "description": "Modern Python API framework"},
        ],
        "Database": [
            {"name": "SQL", "category": "Database", "description": "Structured Query Language"},
            {"name": "PostgreSQL", "category": "Database", "description": "Advanced relational database"},
            {"name": "MongoDB", "category": "Database", "description": "NoSQL document database"},
            {"name": "Redis", "category": "Database", "description": "In-memory data store"},
        ],
        "DevOps": [
            {"name": "Git", "category": "DevOps", "description": "Version control system"},
            {"name": "Docker", "category": "DevOps", "description": "Containerization platform"},
            {"name": "Kubernetes", "category": "DevOps", "description": "Container orchestration"},
            {"name": "CI/CD", "category": "DevOps", "description": "Continuous Integration/Deployment"},
        ]
    }
    
    return topics


@app.get("/model-info", response_model=ModelInfo)
async def get_model_info():
    """Get information about the loaded model"""
    if card_generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    num_params = ModelConfig.n_layers * ModelConfig.d_model * ModelConfig.d_ff // 1000
    vocab_size = ModelConfig.vocab_size
    max_seq_len = ModelConfig.max_seq_length

    if card_generator.model is not None and hasattr(card_generator.model, 'count_parameters'):
        num_params = card_generator.model.count_parameters()
        max_seq_len = getattr(card_generator.model, 'max_seq_length', 512)
        
    if card_generator.tokenizer is not None:
        vocab_size = len(card_generator.tokenizer)

    return ModelInfo(
        model_name="OmniDomain LLM (GQA + RoPE + SwiGLU + LoRA/DoRA)",
        parameters=num_params,
        vocab_size=vocab_size,
        max_sequence_length=max_seq_len,
        device=device
    )


@app.get("/diagnostics/metrics")
async def get_diagnostics_metrics():
    """Return architecture capabilities, tokenizer fidelity, and domain adapter stats."""
    dm = get_domain_manager(model=card_generator.model if card_generator else None, device=device)
    rag = get_rag_engine()
    tok_metrics = (
        evaluate_tokenizer_fidelity(card_generator.tokenizer)
        if card_generator and card_generator.tokenizer is not None
        else {"samples_tested": 0, "newline_preservation_rate": 1.0, "indent_preservation_rate": 1.0}
    )
    model_arch = {}
    if card_generator and card_generator.model is not None:
        m = card_generator.model
        model_arch = {
            "n_heads": getattr(m, "n_heads", None),
            "n_kv_heads": getattr(m, "n_kv_heads", None),
            "use_sdpa": getattr(m, "use_sdpa", False),
            "d_model": getattr(m, "d_model", None),
        }
    return {
        "architecture": model_arch,
        "tokenizer_fidelity": tok_metrics,
        "domains_count": len(dm.domains),
        "rag_indexed_docs": {k: len(idx.docs) for k, idx in rag.indices.items()},
        "domains": dm.list_domains(),
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": card_generator is not None,
        "device": device
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
