"""
FastAPI Backend for Web Development LLM
Provides REST API for model inference and card generation
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from pathlib import Path
import json
import torch

import sys
src_dir = str(Path(__file__).parent.parent / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from universal_card_generator import UniversalCardGenerator
from domain_manager import get_domain_manager
from rag_engine import get_rag_engine
from evaluator import evaluate_tokenizer_fidelity, run_domain_benchmark
from distiller import DomainDistiller
from quantizer import export_portable_bundle
from job_runner import get_job_manager
from agent_tools import DomainToolAgent
from guardrails import (
    get_pii_redactor,
    get_confidence_gate,
    get_rbac_manager,
    get_audit_logger,
)
from inference import InferenceEngine
from config import DataConfig, ModelConfig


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


class IngestUrlRequest(BaseModel):
    url: str = Field(..., description="HTTP/HTTPS URL to scrape, chunk, and index")
    chunk_size: int = Field(600, ge=150, le=2000)
    overlap: int = Field(120, ge=0, le=400)


class TrainDomainRequest(BaseModel):
    mode: str = Field("dora", description="lora, dora, moe_lora, dpo, or grpo")
    epochs: int = Field(2, ge=1, le=20)
    batch_size: int = Field(2, ge=1, le=32)
    learning_rate: float = Field(3e-4)
    rank: int = Field(16, ge=2, le=64)
    alpha: float = Field(32.0)
    num_experts: int = Field(4, ge=2, le=8)
    top_k: int = Field(2, ge=1, le=4)
    replay_ratio: float = Field(0.18, ge=0.0, le=0.5, description="Continual learning replay mix ratio")
    incremental: bool = Field(True, description="Resume existing compatible adapter during incremental training")


class FuseAdaptersRequest(BaseModel):
    domain_weights: Dict[str, float] = Field(..., description="Map of domain_id -> positive fusion weight")
    method: str = Field("dare_ties", description="linear, ties, dare, or dare_ties")
    density: float = Field(0.5, gt=0.0, le=1.0, description="TIES top-magnitude density fraction")
    drop_rate: float = Field(0.2, ge=0.0, lt=0.95, description="DARE random drop probability")
    save_as_domain: Optional[str] = Field(None, description="Optional target domain ID to save fused adapter to")


class ExportBundleRequest(BaseModel):
    bits: int = Field(8, description="Quantization bit width: 8 or 4")
    export_formats: Optional[List[str]] = Field(None, description="Formats: pt, gguf, onnx")


class GenerateBatchRequest(BaseModel):
    topics: List[str] = Field(..., description="List of topics")
    domain_id: Optional[str] = Field(None, description="Domain identifier")
    card_type: str = Field("concept", description="Type of cards to generate")


class BatchInferItem(BaseModel):
    prompt: str = Field(..., description="Prompt text")
    domain_id: str = Field("webdev", description="Domain adapter to route this batch item to")


class MultiTenantBatchInferRequest(BaseModel):
    items: List[BatchInferItem] = Field(..., min_length=1, max_length=16)


class GenerateTextRequest(BaseModel):
    prompt: str = Field(..., description="Text prompt")
    domain_id: Optional[str] = Field("auto", description="Domain identifier or 'auto'")
    mode: str = Field("hybrid", description="'hybrid' (RAG+routing) or 'neural' (raw transformer)")
    max_length: int = Field(512, description="Maximum generation length")
    temperature: float = Field(0.8, description="Sampling temperature")
    top_k: int = Field(50, description="Top-k sampling")
    top_p: float = Field(0.95, description="Nucleus sampling")
    quantize_kv: bool = Field(False, description="Use INT8 KV-cache compression")
    use_speculative: bool = Field(False, description="Enable lossless Speculative Decoding")
    speculative_gamma: int = Field(4, ge=1, le=8, description="Draft lookahead tokens")
    run_tools: bool = Field(True, description="Run deterministic domain calculators & verifiers")
    session_id: Optional[str] = Field(None, description="Optional chat session ID for multi-turn memory")
    include_citations: bool = Field(True, description="Attach inline [1], [2] claim citations linked to sources")


class ToolExecuteRequest(BaseModel):
    tool_name: str = Field(..., description="Tool identifier from GET /tools")
    params: Dict[str, Any] = Field(default_factory=dict, description="Structured tool parameters")


class RedactTextRequest(BaseModel):
    text: str = Field(..., description="Text to scrub for SSNs, emails, phone numbers, and MRNs")


class UpdateThresholdRequest(BaseModel):
    domain_id: str = Field(..., description="Domain ID (e.g. medical, legal)")
    threshold: float = Field(..., ge=0.0, le=20.0, description="Minimum RRF score threshold")
    action: Optional[str] = Field(None, description="'refuse' or 'flag'")


class GenerateTextResponse(BaseModel):
    prompt: str
    generated_text: str
    domain_id: Optional[str] = None
    detected_domains: Optional[Dict[str, float]] = None
    sources: Optional[List[Dict[str, Any]]] = None
    mode: Optional[str] = None
    stats: Optional[Dict[str, Any]] = None
    tool_results: Optional[List[Dict[str, Any]]] = None
    citations: Optional[List[Dict[str, Any]]] = None
    session_id: Optional[str] = None
    history_summary: Optional[str] = None
    turns_count: Optional[int] = None
    guardrails: Optional[Dict[str, Any]] = None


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


# Global variables for model instances
card_generator: Optional[UniversalCardGenerator] = None
inference_engine: Optional[InferenceEngine] = None
device = "cuda" if torch.cuda.is_available() else "cpu"


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Load models on startup with graceful AI engine fallback and domain manager."""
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

    dm = get_domain_manager(model=neural_model, device=device)
    if neural_model is not None:
        dm.preload_all_adapters()
    rag = get_rag_engine()
    card_generator = UniversalCardGenerator(
        model=neural_model,
        tokenizer=tokenizer,
        device=device,
        domain_manager=dm,
        rag_engine=rag,
    )
    print(f"OmniDomain Platform active on {device} with {len(dm.domains)} domains & {len(rag.indices)} RAG indices")
    yield


# Initialize FastAPI app
app = FastAPI(
    title="OmniDomain LLM API",
    description="Multi-domain AI platform API for knowledge cards, RAG grounding, and neural generation",
    version="2.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _extract_api_key(http_request: Request) -> Optional[str]:
    key = http_request.headers.get("X-API-Key") or http_request.headers.get("x-api-key")
    if key:
        return key.strip()
    auth = http_request.headers.get("Authorization") or http_request.headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def _authorize_and_audit(
    http_request: Request,
    required_role: str,
    action: str,
    resource: str,
    detail: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    rbac = get_rbac_manager()
    audit = get_audit_logger()
    api_key = _extract_api_key(http_request)
    allowed, status_code, msg, principal = rbac.authorize(required_role, api_key=api_key)
    audit.log_event(
        action=action,
        actor=principal["actor"],
        role=principal["role"],
        resource=resource,
        outcome="allowed" if allowed else f"denied_{status_code}",
        detail=detail or {},
    )
    if not allowed:
        raise HTTPException(status_code=status_code, detail=msg)
    return principal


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


@app.post("/domains/fuse")
async def fuse_domain_adapters(request: FuseAdaptersRequest, http_request: Request):
    """Conflict-free TIES-Merging / DARE fusion of multiple domain adapters."""
    _authorize_and_audit(
        http_request,
        "admin",
        action="domains.fuse",
        resource=request.save_as_domain or "__fused__",
        detail={"method": request.method, "weights": request.domain_weights},
    )
    dm = get_domain_manager(model=card_generator.model if card_generator else None, device=device)
    try:
        report = dm.fuse_adapters(
            domain_weights=request.domain_weights,
            method=request.method,
            density=request.density,
            drop_rate=request.drop_rate,
            save_as_domain=request.save_as_domain,
        )
        return {"status": "fused", "fusion": report}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/domains/create")
async def create_domain(request: CreateDomainRequest, http_request: Request):
    """Dynamically create and register a new vertical domain."""
    _authorize_and_audit(
        http_request,
        "editor",
        action="domains.create",
        resource=request.domain_id,
        detail={"display_name": request.display_name},
    )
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
async def add_domain_knowledge(domain_id: str, request: AddKnowledgeRequest, http_request: Request):
    """Add a new PII-scrubbed knowledge document to a domain and rebuild its RAG index."""
    _authorize_and_audit(
        http_request,
        "editor",
        action="domains.knowledge.add",
        resource=domain_id,
        detail={"title": request.title},
    )
    rag = get_rag_engine()
    entry = rag.add_knowledge(
        domain_id=domain_id,
        title=request.title,
        content=request.content,
        tags=request.tags,
    )
    return {"status": "indexed", "domain_id": domain_id, "entry": entry}


@app.post("/domains/{domain_id}/upload")
async def upload_domain_document(domain_id: str, http_request: Request, file: UploadFile = File(...)):
    """Upload and chunk a .txt, .md, .docx, .json, or .jsonl document into domain RAG."""
    _authorize_and_audit(
        http_request,
        "editor",
        action="domains.upload",
        resource=domain_id,
        detail={"filename": file.filename},
    )
    try:
        raw_bytes = await file.read()
        rag = get_rag_engine()
        chunks_added = rag.ingest_file(domain_id, file.filename or "document.txt", raw_bytes)
        return {
            "status": "ingested",
            "domain_id": domain_id,
            "filename": file.filename,
            "chunks_indexed": chunks_added,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/domains/{domain_id}/ingest-url")
async def ingest_domain_url(domain_id: str, request: IngestUrlRequest, http_request: Request):
    """Fetch a web page (prose + tables), chunk it, and index into domain RAG & vector.index."""
    _authorize_and_audit(
        http_request,
        "editor",
        action="domains.ingest_url",
        resource=domain_id,
        detail={"url": request.url},
    )
    try:
        rag = get_rag_engine()
        report = rag.ingest_url(
            domain_id=domain_id,
            url=request.url,
            chunk_size=request.chunk_size,
            overlap=request.overlap,
        )
        return {"status": "ingested", **report}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/domains/{domain_id}/distill")
async def distill_domain_datasets(domain_id: str, http_request: Request):
    """Automatically distill PII-scrubbed SFT, DPO, and eval.jsonl from RAG docs."""
    _authorize_and_audit(
        http_request,
        "editor",
        action="domains.distill",
        resource=domain_id,
    )
    try:
        distiller = DomainDistiller()
        report = distiller.distill_domain(domain_id)
        get_rag_engine().rebuild_domain(domain_id)
        return {"status": "distilled", "report": report}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/domains/{domain_id}/train")
async def start_domain_training(domain_id: str, request: TrainDomainRequest, http_request: Request):
    """Launch an asynchronous domain training job (LoRA, DoRA, MoE-LoRA, DPO, or GRPO)."""
    _authorize_and_audit(
        http_request,
        "admin",
        action="domains.train",
        resource=domain_id,
        detail={"mode": request.mode, "epochs": request.epochs, "rank": request.rank},
    )
    jm = get_job_manager()
    dm = get_domain_manager(model=card_generator.model if card_generator else None, device=device)
    job = jm.start_job(
        domain_id=domain_id,
        mode=request.mode,
        epochs=request.epochs,
        batch_size=request.batch_size,
        learning_rate=request.learning_rate,
        rank=request.rank,
        alpha=request.alpha,
        num_experts=request.num_experts,
        top_k=request.top_k,
        replay_ratio=request.replay_ratio,
        incremental=request.incremental,
        on_complete=lambda d: (dm.discover_domains(), dm.preload_adapter(d, force=True)),
    )
    return job


@app.get("/domains/{domain_id}/train-status")
async def get_domain_training_status(domain_id: str):
    """Poll live training status, epoch loss, and validation perplexity."""
    return get_job_manager().get_status(domain_id)


@app.post("/domains/{domain_id}/benchmark")
async def benchmark_domain(domain_id: str):
    """Run quantitative RAG Recall@3, Distinct-n, AST syntax, and Perplexity benchmark."""
    rag = get_rag_engine()
    model = card_generator.model if card_generator else None
    tokenizer = card_generator.tokenizer if card_generator else None
    return run_domain_benchmark(
        domain_id=domain_id,
        rag_engine=rag,
        model=model,
        tokenizer=tokenizer,
        device=device,
    )


@app.post("/domains/{domain_id}/export")
async def export_domain_bundle(domain_id: str, request: ExportBundleRequest, http_request: Request):
    """Quantize model to INT8/INT4 and export a portable edge bundle."""
    _authorize_and_audit(
        http_request,
        "admin",
        action="domains.export",
        resource=domain_id,
        detail={"bits": request.bits},
    )
    if card_generator is None or card_generator.model is None:
        raise HTTPException(status_code=503, detail="Base neural model not loaded")
    try:
        manifest = export_portable_bundle(
            model=card_generator.model,
            domain_id=domain_id,
            domains_dir=DataConfig.base_dir / "domains",
            tokenizer_dir=DataConfig.tokenizer_dir,
            output_dir=DataConfig.base_dir / "exports",
            bits=request.bits,
            export_formats=request.export_formats,
        )
        return {"status": "exported", "manifest": manifest}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/generate-card", response_model=GenerateCardResponse)
async def generate_card(request: GenerateCardRequest):
    """Generate a knowledge card for a topic"""
    if card_generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        dm = get_domain_manager(model=card_generator.model if card_generator else None, device=device)
        target_domain = request.domain_id
        if target_domain and target_domain != "auto":
            with dm.request_adapter_context({target_domain: 1.0}):
                card = card_generator.generate_card(
                    topic=request.topic,
                    domain_id=request.domain_id,
                    card_type=request.card_type,
                    max_length=request.max_length,
                    temperature=request.temperature,
                )
        else:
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
            domain_id=request.domain_id,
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
            quantize_kv=request.quantize_kv,
            use_speculative=request.use_speculative,
            speculative_gamma=request.speculative_gamma,
            run_tools=request.run_tools,
            session_id=request.session_id,
            include_citations=request.include_citations,
        )
        redacted_prompt = get_pii_redactor().redact_text(request.prompt).text
        guardrails = result.get("guardrails") or {}
        if guardrails.get("pii_redaction", {}).get("redacted_count", 0) > 0 or not guardrails.get("confidence_gate", {}).get("passed", True):
            get_audit_logger().log_event(
                action="inference.guardrail",
                actor="inference-engine",
                role="system",
                resource=result.get("domain_id") or "auto",
                outcome="flagged_or_refused" if not guardrails.get("confidence_gate", {}).get("passed", True) else "pii_redacted",
                detail={"prompt_preview": redacted_prompt[:120], "guardrails": guardrails},
            )
        return GenerateTextResponse(
            prompt=redacted_prompt,
            generated_text=result["generated_text"],
            domain_id=result.get("domain_id"),
            detected_domains=result.get("detected_domains"),
            sources=result.get("sources"),
            mode=result.get("mode"),
            stats=result.get("stats"),
            tool_results=result.get("tool_results"),
            citations=result.get("citations"),
            session_id=result.get("session_id"),
            history_summary=result.get("history_summary"),
            turns_count=result.get("turns_count"),
            guardrails=guardrails,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate-stream")
async def generate_stream(request: GenerateTextRequest):
    """Stream generated tokens in real time using Server-Sent Events (SSE)."""
    engine = inference_engine
    if engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    def event_stream():
        for chunk in engine.stream_generate(
            prompt=request.prompt,
            domain_id=request.domain_id,
            max_length=request.max_length,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            mode=request.mode,
            quantize_kv=request.quantize_kv,
            use_speculative=request.use_speculative,
            speculative_gamma=request.speculative_gamma,
            run_tools=request.run_tools,
            session_id=request.session_id,
            include_citations=request.include_citations,
        ):
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/sessions")
async def list_chat_sessions():
    """List active multi-turn conversation memory sessions."""
    if inference_engine is None:
        return {"sessions": []}
    return {"sessions": inference_engine.memory.list_sessions()}


@app.get("/sessions/{session_id}")
async def get_chat_session(session_id: str):
    """Retrieve turn history and compressed context summary for a chat session."""
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not loaded")
    return inference_engine.memory.get_session_state(session_id)


@app.delete("/sessions/{session_id}")
async def clear_chat_session(session_id: str):
    """Reset/delete a conversation session."""
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not loaded")
    cleared = inference_engine.memory.clear_session(session_id)
    return {"session_id": session_id, "cleared": cleared}


@app.post("/security/redact")
async def redact_pii_payload(request: RedactTextRequest):
    """Scrub SSNs, emails, phone numbers, MRNs, and secrets from arbitrary text."""
    res = get_pii_redactor().redact_text(request.text)
    return {"redacted_text": res.text, **res.to_dict()}


@app.get("/security/audit-logs")
async def get_security_audit_logs(http_request: Request, limit: int = 50):
    """Inspect the SHA-256 hash-chained immutable audit trail."""
    _authorize_and_audit(http_request, "admin", action="security.audit.read", resource="audit_trail")
    audit = get_audit_logger()
    chain_valid, verified_count = audit.verify_chain()
    return {
        "chain_valid": chain_valid,
        "verified_entries": verified_count,
        "logs": audit.read_logs(limit=limit),
    }


@app.post("/security/thresholds")
async def update_confidence_threshold(request: UpdateThresholdRequest, http_request: Request):
    """Configure sensitive-domain Groundedness / Confidence Gate thresholds."""
    _authorize_and_audit(
        http_request,
        "admin",
        action="security.thresholds.update",
        resource=request.domain_id,
        detail={"threshold": request.threshold, "action": request.action},
    )
    gate = get_confidence_gate()
    gate.set_threshold(request.domain_id, request.threshold, action=request.action)
    return {"thresholds": gate.thresholds, "default_action": gate.default_action}


@app.get("/tools")
async def list_domain_tools():
    """List deterministic finance, medical, and code/security verification tools."""
    agent = inference_engine.tool_agent if inference_engine else DomainToolAgent()
    return {"tools": agent.list_tools()}


@app.post("/tools/execute")
async def execute_domain_tool(request: ToolExecuteRequest):
    """Execute a deterministic domain calculator or code/Sigma/OWASP verifier directly."""
    agent = inference_engine.tool_agent if inference_engine else DomainToolAgent()
    try:
        return agent.execute_tool(request.tool_name, request.params)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/domains/batch-infer")
async def multi_tenant_batch_infer(request: MultiTenantBatchInferRequest):
    """
    SGMV / Punica-style batched multi-tenant forward pass:
    routes heterogeneous domain adapters per sample inside a single shared batch.
    """
    if inference_engine is None or inference_engine.model is None or inference_engine.tokenizer is None:
        raise HTTPException(status_code=503, detail="Base neural model not loaded")

    dm = get_domain_manager(model=inference_engine.model, device=device)
    tok = inference_engine.tokenizer
    pad_id = tok.special_token_ids.get("pad_token", 0)
    encoded = [tok.encode(item.prompt, add_special_tokens=True) or [pad_id] for item in request.items]
    max_len = max(len(seq) for seq in encoded)
    batch_ids = [seq + [pad_id] * (max_len - len(seq)) for seq in encoded]
    last_positions = [len(seq) - 1 for seq in encoded]

    input_tensor = torch.tensor(batch_ids, dtype=torch.long, device=device)
    domain_ids = [item.domain_id for item in request.items]

    with torch.no_grad():
        with dm.request_adapter_context(batch_domain_ids=domain_ids) as ctx:
            out = inference_engine.model(input_tensor, use_cache=False)
            logits = out[0] if isinstance(out, tuple) else out

    results = []
    for idx, item in enumerate(request.items):
        pos = last_positions[idx]
        next_tok_id = int(torch.argmax(logits[idx, pos]).item())
        next_tok_text = tok.decode([next_tok_id], skip_special_tokens=False)
        results.append({
            "domain_id": item.domain_id,
            "adapter_mode": dm.loaded_adapters.get(item.domain_id, "base"),
            "next_token_id": next_tok_id,
            "next_token_text": next_tok_text,
        })

    return {
        "batch_size": len(results),
        "results": results,
        "telemetry": ctx.telemetry,
    }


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
            "int8_kv_cache_supported": True,
            "speculative_decoding_supported": True,
            "multi_tenant_adapters_loaded": len(dm.loaded_adapters),
            "moe_lora_hotswap_supported": True,
            "ties_dare_fusion_supported": True,
            "continual_replay_supported": True,
            "dense_vector_rerank_supported": True,
            "agentic_tools_supported": True,
            "conversational_memory_supported": True,
            "inline_citations_supported": True,
            "pii_redaction_supported": True,
            "confidence_gate_supported": True,
            "rbac_audit_supported": True,
            "gguf_onnx_export_supported": True,
        }
    chain_valid, audit_count = get_audit_logger().verify_chain()
    return {
        "architecture": model_arch,
        "tokenizer_fidelity": tok_metrics,
        "domains_count": len(dm.domains),
        "rag_indexed_docs": {k: len(idx.docs) for k, idx in rag.indices.items()},
        "vector_indices": rag.get_vector_status(),
        "domains": dm.list_domains(),
        "multi_tenant_serving": dm.get_serving_status(),
        "active_sessions": len(inference_engine.memory.list_sessions()) if inference_engine else 0,
        "security_guardrails": {
            "rbac_enforced": get_rbac_manager().enforce_auth,
            "confidence_thresholds": get_confidence_gate().thresholds,
            "audit_chain_valid": chain_valid,
            "audit_entries_count": audit_count,
        },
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
