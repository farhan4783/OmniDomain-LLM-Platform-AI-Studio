"""
Inference utilities for the Web Development LLM
"""

import torch
from typing import List, Optional, Dict, Any, Iterator
from pathlib import Path

from model import WebDevLLM
from tokenizer import WebDevTokenizer
from config import ModelConfig, InferenceConfig, DataConfig
from ai_engine import WebDevAIEngine
from domain_manager import get_domain_manager
from rag_engine import get_rag_engine
from agent_tools import DomainToolAgent
from conversation_memory import ConversationMemoryManager, attach_inline_citations
from guardrails import get_pii_redactor, get_confidence_gate
from speculative import (
    SpeculativeStats,
    speculative_generate,
    stream_speculative_generate,
)


class InferenceEngine:
    """Inference engine for text generation and web development assistance"""
    
    def __init__(
        self,
        model: Optional[WebDevLLM] = None,
        tokenizer: Optional[WebDevTokenizer] = None,
        device: Optional[str] = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device) if model is not None else None
        if self.model is not None:
            self.model.eval()
        self.tokenizer = tokenizer
        self.ai_engine = WebDevAIEngine(neural_model=self.model, tokenizer=self.tokenizer, device=self.device)
        self.domain_manager = get_domain_manager(model=self.model, device=self.device)
        self.rag_engine = get_rag_engine()
        self.tool_agent = DomainToolAgent()
        self.memory = ConversationMemoryManager()
        self.pii_redactor = get_pii_redactor()
        self.confidence_gate = get_confidence_gate()
    
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_length: int = 512,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
        use_neural: bool = True,
        quantize_kv: bool = False,
        use_speculative: bool = False,
        speculative_gamma: int = 4,
        draft_model=None,
        num_return_sequences: int = 1,
    ) -> List[str]:
        """
        Generate text from a prompt using the neural model (with optional
        Speculative Decoding and INT8 KV-Cache Compression), falling back
        to the domain AI engine if the neural model is not loaded.
        """
        if self.model is not None and self.tokenizer is not None and use_neural:
            try:
                input_ids = torch.tensor(
                    self.tokenizer.encode(prompt, add_special_tokens=True),
                    dtype=torch.long,
                    device=self.device
                ).unsqueeze(0)
                
                eos_id = self.tokenizer.special_token_ids.get('eos_token')
                if use_speculative:
                    output_ids, _ = speculative_generate(
                        target_model=self.model,
                        input_ids=input_ids,
                        draft_model=draft_model,
                        max_length=max_length,
                        gamma=speculative_gamma,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        eos_token_id=eos_id,
                        quantize_kv=quantize_kv,
                    )
                else:
                    output_ids = self.model.generate(
                        input_ids=input_ids,
                        max_length=max_length,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        eos_token_id=eos_id,
                        quantize_kv=quantize_kv,
                    )
                
                generated_text = self.tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True)
                return [generated_text]
            except Exception as e:
                print(f"Neural generation notice: {e}, using AI engine")

        # Fallback to intelligent domain answering
        if "function" in prompt or "const " in prompt or "class " in prompt or "<" in prompt:
            return [self.ai_engine.complete_code(prompt)]
        elif "explain" in prompt.lower():
            return [self.ai_engine.explain_code(prompt)]
        elif "user:" in prompt.lower() or "?" in prompt:
            q = prompt.replace("User:", "").replace("Assistant:", "").strip()
            return [self.ai_engine.answer_question(q)]
            
        return [self.ai_engine.answer_question(prompt)]

    def generate_grounded(
        self,
        prompt: str,
        domain_id: Optional[str] = "auto",
        max_length: int = 512,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.95,
        mode: str = "hybrid",
        quantize_kv: bool = False,
        use_speculative: bool = False,
        speculative_gamma: int = 4,
        run_tools: bool = True,
        session_id: Optional[str] = None,
        include_citations: bool = True,
        check_confidence: bool = True,
    ) -> Dict[str, Any]:
        """
        Generate domain-routed, RAG-grounded responses with optional multi-turn
        session memory, inline claim citations ([1], [2]), deterministic tools,
        PII/PHI redaction, and sensitive-domain confidence gating.
        """
        redacted_input = self.pii_redactor.redact_text(prompt.strip())
        clean_prompt = redacted_input.text
        rag_query = (
            self.memory.extract_retrieval_query(session_id, clean_prompt)
            if session_id
            else clean_prompt
        )
        if domain_id == "auto" or domain_id is None:
            primary_domain, detected_domains = self.domain_manager.route_query(
                rag_query, apply_blend=(mode == "neural")
            )
        else:
            primary_domain = domain_id
            detected_domains = {domain_id: 1.0}

        rag_hits = self.rag_engine.retrieve_multi_domain(
            rag_query, detected_domains, top_k=3
        )
        sources = [
            {
                "index": idx,
                "domain_id": h["domain_id"],
                "title": h["title"],
                "source": h["source"],
                "score": h.get("weighted_score", h["score"]),
                "snippet": h["snippet"],
                "content": h.get("content", h["snippet"]),
            }
            for idx, h in enumerate(rag_hits, start=1)
        ]

        pre_tool_results = (
            self.tool_agent.verify_and_enrich(
                clean_prompt,
                primary_domain=primary_domain,
                detected_domains=detected_domains,
            )
            if run_tools
            else []
        )
        conf_assessment = (
            self.confidence_gate.evaluate(
                primary_domain=primary_domain,
                detected_domains=detected_domains,
                rag_hits=rag_hits,
                has_deterministic_tools=bool(pre_tool_results),
            )
            if check_confidence
            else {"gated_domain": False, "passed": True, "action": "allow", "message": None}
        )
        guardrails_meta: Dict[str, Any] = {
            "pii_redaction": redacted_input.to_dict(),
            "confidence_gate": conf_assessment,
        }

        if not conf_assessment["passed"] and conf_assessment["action"] == "refuse":
            refusal_text = f"### 🛡️ Safety Guardrail Triggered\n\n{conf_assessment['message']}"
            session_state = None
            if session_id:
                session_state = self.memory.add_exchange(
                    session_id=session_id,
                    user_prompt=clean_prompt,
                    assistant_response=refusal_text,
                    domain_id=primary_domain,
                    sources=sources,
                    citations=[],
                    tool_results=[],
                )
            return {
                "generated_text": refusal_text,
                "domain_id": primary_domain,
                "detected_domains": detected_domains,
                "sources": sources,
                "mode": mode,
                "stats": {"refused": True} if mode == "neural" else None,
                "tool_results": [],
                "citations": [],
                "session_id": session_id,
                "history_summary": session_state["summary"] if session_state else None,
                "turns_count": session_state["total_turns_count"] if session_state else None,
                "guardrails": guardrails_meta,
            }

        if mode == "neural" and self.model is not None and self.tokenizer is not None:
            neural_prompt = (
                self.memory.build_contextual_prompt(session_id, clean_prompt)
                if session_id
                else clean_prompt
            )
            stats_dict: Optional[Dict[str, Any]] = None
            with self.domain_manager.request_adapter_context(detected_domains) as adapter_ctx:
                if use_speculative:
                    input_ids = torch.tensor(
                        self.tokenizer.encode(neural_prompt, add_special_tokens=True),
                        dtype=torch.long,
                        device=self.device,
                    ).unsqueeze(0)
                    eos_id = self.tokenizer.special_token_ids.get("eos_token")
                    out_ids, spec_stats = speculative_generate(
                        target_model=self.model,
                        input_ids=input_ids,
                        max_length=max_length,
                        gamma=speculative_gamma,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        eos_token_id=eos_id,
                        quantize_kv=quantize_kv,
                    )
                    text = self.tokenizer.decode(out_ids[0].tolist(), skip_special_tokens=True)
                    stats_dict = spec_stats.to_dict()
                else:
                    text = self.generate(
                        prompt=neural_prompt,
                        max_length=max_length,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        use_neural=True,
                        quantize_kv=quantize_kv,
                    )[0]
                    stats_dict = {"quantized_kv": quantize_kv, "speculative": False}
            if adapter_ctx.telemetry:
                stats_dict.update(adapter_ctx.telemetry)
            citations: List[Dict[str, Any]] = []
            if include_citations and sources:
                text, citations = attach_inline_citations(text, sources)
            tool_results = (
                self.tool_agent.verify_and_enrich(
                    clean_prompt,
                    response_text=text,
                    primary_domain=primary_domain,
                    detected_domains=detected_domains,
                )
                if run_tools
                else []
            )
            session_state = None
            if session_id:
                session_state = self.memory.add_exchange(
                    session_id=session_id,
                    user_prompt=clean_prompt,
                    assistant_response=text,
                    domain_id=primary_domain,
                    sources=sources,
                    citations=citations,
                    tool_results=tool_results,
                )
            return {
                "generated_text": text,
                "domain_id": primary_domain,
                "detected_domains": detected_domains,
                "sources": sources,
                "mode": "neural",
                "stats": stats_dict,
                "tool_results": tool_results,
                "citations": citations,
                "session_id": session_id,
                "history_summary": session_state["summary"] if session_state else None,
                "turns_count": session_state["total_turns_count"] if session_state else None,
                "guardrails": guardrails_meta,
            }

        # Hybrid RAG + Domain Synthesis
        session_state_before = self.memory.get_session_state(session_id) if session_id else None
        if rag_hits and (primary_domain != "webdev" or len(detected_domains) > 1):
            cfg = self.domain_manager.get_domain_config(primary_domain)
            domain_title = cfg.get("display_name", primary_domain.title())
            lines = [f"### {cfg.get('icon', '🌐')} {domain_title} — Grounded Response"]
            if len(detected_domains) > 1:
                blend_str = ", ".join(f"{d.upper()} ({int(w*100)}%)" for d, w in detected_domains.items())
                lines.append(f"*Cross-Domain Routing Active: {blend_str}*")
            if session_state_before and session_state_before["summary"]:
                lines.append(f"*Conversation Memory Summary: {session_state_before['summary']}*")
            for idx, hit in enumerate(rag_hits, 1):
                lines.append(f"\n#### {idx}. {hit['title']} (`{hit['domain_id']}`)")
                lines.append(hit["content"])
            text = "\n".join(lines)
        else:
            text = self.generate(
                prompt=clean_prompt,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                use_neural=False,
            )[0]
            if rag_hits:
                text += "\n\n---\n**Grounded References:**\n" + "\n".join(
                    f"- **{h['title']}** (`{h['domain_id']}`)" for h in rag_hits
                )

        citations = []
        if include_citations and sources:
            text, citations = attach_inline_citations(text, sources)

        tool_results = (
            self.tool_agent.verify_and_enrich(
                clean_prompt,
                response_text=text,
                primary_domain=primary_domain,
                detected_domains=detected_domains,
            )
            if run_tools
            else []
        )
        if tool_results:
            text += self.tool_agent.format_markdown_section(tool_results)
        if not conf_assessment["passed"] and conf_assessment["message"]:
            text = f"> ⚠️ **{conf_assessment['message']}**\n\n" + text

        session_state = None
        if session_id:
            session_state = self.memory.add_exchange(
                session_id=session_id,
                user_prompt=clean_prompt,
                assistant_response=text,
                domain_id=primary_domain,
                sources=sources,
                citations=citations,
                tool_results=tool_results,
            )

        return {
            "generated_text": text,
            "domain_id": primary_domain,
            "detected_domains": detected_domains,
            "sources": sources,
            "mode": "hybrid",
            "tool_results": tool_results,
            "citations": citations,
            "session_id": session_id,
            "history_summary": session_state["summary"] if session_state else None,
            "turns_count": session_state["total_turns_count"] if session_state else None,
            "guardrails": guardrails_meta,
        }

    def stream_generate(
        self,
        prompt: str,
        domain_id: Optional[str] = "auto",
        max_length: int = 256,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.95,
        mode: str = "hybrid",
        quantize_kv: bool = False,
        use_speculative: bool = False,
        speculative_gamma: int = 4,
        run_tools: bool = True,
        session_id: Optional[str] = None,
        include_citations: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        """Yield incremental streaming chunks for SSE endpoints with session memory & citations."""
        if mode == "neural" and self.model is not None and self.tokenizer is not None:
            clean_prompt = prompt.strip()
            rag_query = (
                self.memory.extract_retrieval_query(session_id, clean_prompt)
                if session_id
                else clean_prompt
            )
            if domain_id == "auto" or domain_id is None:
                primary_domain, detected_domains = self.domain_manager.route_query(
                    rag_query, apply_blend=True
                )
            else:
                primary_domain = domain_id
                detected_domains = {domain_id: 1.0}

            rag_hits = self.rag_engine.retrieve_multi_domain(rag_query, detected_domains, top_k=3)
            sources = [
                {
                    "index": idx,
                    "domain_id": h["domain_id"],
                    "title": h["title"],
                    "source": h["source"],
                    "score": h.get("weighted_score", h["score"]),
                    "snippet": h["snippet"],
                }
                for idx, h in enumerate(rag_hits, start=1)
            ]

            yield {
                "type": "meta",
                "domain_id": primary_domain,
                "detected_domains": detected_domains,
                "sources": sources,
                "session_id": session_id,
            }

            neural_prompt = (
                self.memory.build_contextual_prompt(session_id, clean_prompt)
                if session_id
                else prompt
            )
            input_ids = torch.tensor(
                self.tokenizer.encode(neural_prompt, add_special_tokens=True),
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(0)
            eos_id = self.tokenizer.special_token_ids.get("eos_token")
            adapter_ctx = self.domain_manager.prepare_stream_context(detected_domains)
            collected_pieces: List[str] = []

            if use_speculative:
                spec_stats = SpeculativeStats(quantized_kv=quantize_kv)
                token_iter = iter(stream_speculative_generate(
                    target_model=self.model,
                    input_ids=input_ids,
                    max_length=max_length,
                    gamma=speculative_gamma,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    eos_token_id=eos_id,
                    quantize_kv=quantize_kv,
                    stats_out=spec_stats,
                ))
                while True:
                    try:
                        with self.domain_manager.step_stream_context(adapter_ctx):
                            next_tok = next(token_iter)
                    except StopIteration:
                        break
                    tok_id = int(next_tok[0, 0].item())
                    token_str = self.tokenizer.decode([tok_id], skip_special_tokens=True)
                    if token_str:
                        collected_pieces.append(token_str)
                        yield {"type": "token", "content": token_str}
                final_stats = spec_stats.to_dict()
                if adapter_ctx.telemetry:
                    final_stats.update(adapter_ctx.telemetry)
                yield {"type": "stats", "stats": final_stats}
            else:
                token_iter = iter(self.model.stream_generate(
                    input_ids=input_ids,
                    max_length=max_length,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    eos_token_id=eos_id,
                    quantize_kv=quantize_kv,
                ))
                while True:
                    try:
                        with self.domain_manager.step_stream_context(adapter_ctx):
                            next_tok = next(token_iter)
                    except StopIteration:
                        break
                    tok_id = int(next_tok[0, 0].item())
                    token_str = self.tokenizer.decode([tok_id], skip_special_tokens=True)
                    if token_str:
                        collected_pieces.append(token_str)
                        yield {"type": "token", "content": token_str}
                final_stats = {"quantized_kv": quantize_kv, "speculative": False}
                if adapter_ctx.telemetry:
                    final_stats.update(adapter_ctx.telemetry)
                yield {"type": "stats", "stats": final_stats}

            full_text = "".join(collected_pieces)
            t_res = (
                self.tool_agent.verify_and_enrich(
                    clean_prompt,
                    response_text=full_text,
                    primary_domain=primary_domain,
                    detected_domains=detected_domains,
                )
                if run_tools
                else []
            )
            if t_res:
                yield {"type": "tools", "tool_results": t_res}

            citations = []
            if include_citations and sources:
                _, citations = attach_inline_citations(full_text, sources)
            if citations:
                yield {"type": "citations", "citations": citations}

            if session_id:
                s_state = self.memory.add_exchange(
                    session_id=session_id,
                    user_prompt=clean_prompt,
                    assistant_response=full_text,
                    domain_id=primary_domain,
                    sources=sources,
                    citations=citations,
                    tool_results=t_res,
                )
                yield {
                    "type": "session",
                    "session_id": session_id,
                    "history_summary": s_state["summary"],
                    "turns_count": s_state["total_turns_count"],
                }

            yield {"type": "done"}
            return

        result = self.generate_grounded(
            prompt=prompt,
            domain_id=domain_id,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            mode=mode,
            run_tools=run_tools,
            session_id=session_id,
            include_citations=include_citations,
        )
        yield {
            "type": "meta",
            "domain_id": result["domain_id"],
            "detected_domains": result["detected_domains"],
            "sources": result["sources"],
            "session_id": result.get("session_id"),
            "history_summary": result.get("history_summary"),
            "turns_count": result.get("turns_count"),
        }
        if result.get("guardrails"):
            yield {"type": "guardrails", "guardrails": result["guardrails"]}
        if result.get("tool_results"):
            yield {"type": "tools", "tool_results": result["tool_results"]}
        if result.get("citations"):
            yield {"type": "citations", "citations": result["citations"]}
        words = result["generated_text"].split(" ")
        chunk_size = 4
        for i in range(0, len(words), chunk_size):
            piece = " ".join(words[i : i + chunk_size])
            if i + chunk_size < len(words):
                piece += " "
            yield {"type": "token", "content": piece}
        yield {"type": "done"}
    
    def complete_code(self, code_snippet: str, max_length: int = 256) -> str:
        """Complete a code snippet accurately"""
        return self.ai_engine.complete_code(code_snippet)
    
    def explain_code(self, code: str) -> str:
        """Explain what a code snippet does in detail"""
        return self.ai_engine.explain_code(code)
    
    def answer_question(self, question: str) -> str:
        """Answer a web development question like a senior engineer"""
        return self.ai_engine.answer_question(question)
    
    @classmethod
    def from_checkpoint(cls, checkpoint_path: Path, device: Optional[str] = None) -> 'InferenceEngine':
        """Create inference engine from checkpoint"""
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model_cfg = checkpoint.get('config', {}).get('model', {})
        
        # Load tokenizer
        tokenizer = WebDevTokenizer.load(DataConfig.tokenizer_dir)
        
        # Create model matching checkpoint dimensions
        model = WebDevLLM(
            vocab_size=model_cfg.get('vocab_size', len(tokenizer)),
            d_model=model_cfg.get('d_model', ModelConfig.d_model),
            n_layers=model_cfg.get('n_layers', ModelConfig.n_layers),
            n_heads=model_cfg.get('n_heads', ModelConfig.n_heads),
            n_kv_heads=model_cfg.get('n_kv_heads', model_cfg.get('n_heads', ModelConfig.n_heads)),
            d_ff=model_cfg.get('d_ff', ModelConfig.d_ff),
            max_seq_length=model_cfg.get('max_seq_length', ModelConfig.max_seq_length),
            dropout=model_cfg.get('dropout', ModelConfig.dropout),
            use_sdpa=model_cfg.get('use_sdpa', ModelConfig.use_sdpa),
        )
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        
        return cls(model, tokenizer, device)


if __name__ == "__main__":
    # Test inference
    checkpoint_path = DataConfig.checkpoint_dir / "best_model.pt"
    
    if not checkpoint_path.exists():
        print(f"No checkpoint found at {checkpoint_path}")
        print("Please train the model first")
        exit(1)
    
    print("Loading model...")
    engine = InferenceEngine.from_checkpoint(checkpoint_path)
    
    # Test different inference modes
    print("\n=== Code Completion ===")
    code_snippet = "function fetchData() {"
    completion = engine.complete_code(code_snippet)
    print(f"Input: {code_snippet}")
    print(f"Completion: {completion}")
    
    print("\n=== Question Answering ===")
    question = "What is React?"
    answer = engine.answer_question(question)
    print(f"Question: {question}")
    print(f"Answer: {answer}")
    
    print("\n=== Code Explanation ===")
    code = "const [state, setState] = useState(0);"
    explanation = engine.explain_code(code)
    print(f"Code: {code}")
    print(f"Explanation: {explanation}")
