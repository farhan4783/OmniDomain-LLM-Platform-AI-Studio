"""
Multi-Turn Conversational Memory & Claim-Level Inline Citations
Upgrade G (Priority 3) from upgrade.md:
- Session-backed conversation history with automatic context-window summarization
- Context-aware follow-up query expansion for RAG retrieval across turns
- Claim-level inline citation linking ([1], [2]) connecting generated paragraphs to retrieved source chunks
"""

from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from vector_store import expand_semantic_text
from guardrails import get_pii_redactor


_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "should", "into", "about",
    "what", "when", "where", "which", "how", "why", "its", "their", "they", "your",
    "you", "all", "also", "more", "than", "then", "use", "using", "used", "such",
})


def _content_tokens(text: str) -> set:
    expanded = expand_semantic_text(text)
    return {
        tok
        for tok in re.findall(r"[a-z0-9_+.#-]{3,}", expanded.lower())
        if tok not in _STOPWORDS
    }


def _summarize_turns(turns: List[Dict[str, Any]], prior_summary: str = "", max_chars: int = 600) -> str:
    """Deterministically compress older conversation turns into a concise context summary."""
    snippets: List[str] = []
    if prior_summary.strip():
        snippets.append(prior_summary.strip())

    for turn in turns:
        role = turn.get("role", "user")
        content = re.sub(r"\s+", " ", str(turn.get("content", ""))).strip()
        if not content:
            continue
        if role == "user":
            snippets.append(f"User asked about: {content[:120]}")
        else:
            # Take first meaningful sentence from assistant response
            first_sent = re.split(r"(?<=[.!?])\s+", content)[0]
            clean_sent = re.sub(r"[#*`]+", "", first_sent).strip()
            if clean_sent:
                snippets.append(f"Assistant covered: {clean_sent[:140]}")

    combined = " | ".join(snippets)
    if len(combined) > max_chars:
        combined = combined[-max_chars:]
        # Avoid cutting mid-word at the front
        first_sep = combined.find(" | ")
        if 0 < first_sep < 160:
            combined = combined[first_sep + 3 :]
    return combined.strip()


@dataclass
class ConversationSession:
    session_id: str
    turns: List[Dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    compacted_turns_count: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class ConversationMemoryManager:
    """
    Thread-safe session memory with automatic sliding-window summarization.
    Maintains recent verbatim turns plus compressed history when context limits are exceeded.
    """

    def __init__(
        self,
        max_recent_turns: int = 6,
        max_context_chars: int = 1800,
        max_summary_chars: int = 600,
    ):
        self.max_recent_turns = max(2, int(max_recent_turns))
        self.max_context_chars = max(400, int(max_context_chars))
        self.max_summary_chars = max(150, int(max_summary_chars))
        self._lock = threading.RLock()
        self._sessions: Dict[str, ConversationSession] = {}

    def get_or_create_session(self, session_id: str) -> ConversationSession:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = ConversationSession(session_id=session_id)
            return self._sessions[session_id]

    def _compact_locked(self, session: ConversationSession):
        """Fold oldest turns into session.summary when turn count or character budget overflows."""
        while True:
            total_chars = sum(len(str(t.get("content", ""))) for t in session.turns)
            if len(session.turns) <= self.max_recent_turns and total_chars <= self.max_context_chars:
                break
            if len(session.turns) <= 2:
                break
            # Pop oldest pair (or oldest single turn)
            batch_size = 2 if len(session.turns) >= 4 else 1
            evicted = session.turns[:batch_size]
            session.turns = session.turns[batch_size:]
            session.summary = _summarize_turns(
                evicted, prior_summary=session.summary, max_chars=self.max_summary_chars
            )
            session.compacted_turns_count += len(evicted)

    def add_exchange(
        self,
        session_id: str,
        user_prompt: str,
        assistant_response: str,
        domain_id: Optional[str] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
        citations: Optional[List[Dict[str, Any]]] = None,
        tool_results: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Append a user + assistant turn pair and run automatic summarization if over budget."""
        now = time.time()
        redactor = get_pii_redactor()
        safe_prompt = redactor.redact_text(user_prompt).text
        safe_response = redactor.redact_text(assistant_response).text
        with self._lock:
            session = self.get_or_create_session(session_id)
            session.turns.append({
                "role": "user",
                "content": safe_prompt,
                "domain_id": domain_id,
                "timestamp": now,
            })
            session.turns.append({
                "role": "assistant",
                "content": safe_response,
                "domain_id": domain_id,
                "sources": list(sources or []),
                "citations": list(citations or []),
                "tool_results": list(tool_results or []),
                "timestamp": now,
            })
            session.updated_at = now
            self._compact_locked(session)
            return self.get_session_state(session_id)

    def extract_retrieval_query(self, session_id: str, current_prompt: str) -> str:
        """Enrich short/follow-up user questions with prior turn context for better RAG recall."""
        clean = current_prompt.strip()
        with self._lock:
            session = self._sessions.get(session_id)
            if not session or (not session.turns and not session.summary):
                return clean

            # Always enrich short/referential follow-ups; keep standalone long queries focused
            is_followup = len(clean.split()) <= 10 or bool(
                re.search(r"\b(it|its|that|this|they|those|same|above|previous|more|dose|dosage|example)\b", clean.lower())
            )
            if not is_followup:
                return clean

            last_user = ""
            for t in reversed(session.turns):
                if t.get("role") == "user":
                    last_user = str(t.get("content", "")).strip()
                    break
            anchor = last_user[:140] if last_user else session.summary[:140]
            return f"{clean} {anchor}".strip()

    def build_contextual_prompt(self, session_id: str, current_prompt: str) -> str:
        """Assemble summary + recent turns + current user turn for neural transformer input."""
        clean = current_prompt.strip()
        with self._lock:
            session = self._sessions.get(session_id)
            if not session or (not session.turns and not session.summary):
                return clean

            parts: List[str] = []
            if session.summary:
                parts.append(f"Context Summary: {session.summary}")
            for t in session.turns[-self.max_recent_turns :]:
                prefix = "User" if t.get("role") == "user" else "Assistant"
                parts.append(f"{prefix}: {str(t.get('content', ''))[:350]}")
            parts.append(f"User: {clean}\nAssistant:")
            return "\n".join(parts)

    def get_session_state(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return {
                    "session_id": session_id,
                    "exists": False,
                    "turns": [],
                    "summary": "",
                    "active_turns_count": 0,
                    "compacted_turns_count": 0,
                    "total_turns_count": 0,
                }
            return {
                "session_id": session.session_id,
                "exists": True,
                "turns": list(session.turns),
                "summary": session.summary,
                "active_turns_count": len(session.turns),
                "compacted_turns_count": session.compacted_turns_count,
                "total_turns_count": len(session.turns) + session.compacted_turns_count,
                "updated_at": session.updated_at,
            }

    def clear_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "session_id": s.session_id,
                    "active_turns_count": len(s.turns),
                    "compacted_turns_count": s.compacted_turns_count,
                    "total_turns_count": len(s.turns) + s.compacted_turns_count,
                    "has_summary": bool(s.summary),
                    "updated_at": s.updated_at,
                }
                for s in self._sessions.values()
            ]


# ==========================================
# Claim-Level Inline Citation Linker
# ==========================================

def attach_inline_citations(
    text: str,
    sources: List[Dict[str, Any]],
    min_overlap: float = 0.12,
    max_citations_per_claim: int = 2,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Link generated prose paragraphs/claims to specific retrieved RAG chunks via inline markers ([1], [2]).
    Preserves fenced code blocks, headings, tool sections, and already-cited lines cleanly.
    Returns (annotated_text, structured_citations_list).
    """
    if not text or not sources:
        return text, []

    source_profiles = []
    for idx, src in enumerate(sources, start=1):
        combined = f"{src.get('title', '')} {src.get('content', src.get('snippet', ''))}"
        source_profiles.append({
            "index": idx,
            "domain_id": src.get("domain_id", ""),
            "title": src.get("title", f"Source {idx}"),
            "source": src.get("source", "knowledge_base"),
            "score": src.get("score", 0.0),
            "snippet": src.get("snippet", ""),
            "tokens": _content_tokens(combined),
            "title_lower": str(src.get("title", "")).lower(),
        })

    lines = text.splitlines()
    out_lines: List[str] = []
    citations: List[Dict[str, Any]] = []
    in_code_fence = False
    in_tool_or_ref_footer = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            out_lines.append(line)
            continue

        if in_code_fence or not stripped:
            out_lines.append(line)
            continue

        if stripped.startswith("### 🛠️") or stripped.startswith("**Grounded References:**"):
            in_tool_or_ref_footer = True
            out_lines.append(line)
            continue

        if in_tool_or_ref_footer or stripped.startswith("#") or stripped == "---" or stripped.startswith("*Cross-Domain"):
            out_lines.append(line)
            continue

        # Skip lines that already carry explicit [n] inline citation markers
        if re.search(r"\[\d+\]\s*$", stripped):
            out_lines.append(line)
            continue

        claim_tokens = _content_tokens(stripped)
        if len(claim_tokens) < 3:
            out_lines.append(line)
            continue

        scored_matches: List[Tuple[float, Dict[str, Any]]] = []
        for prof in source_profiles:
            src_tokens = prof["tokens"]
            if not src_tokens:
                continue
            overlap = len(claim_tokens & src_tokens) / max(min(len(claim_tokens), 18), 1)
            if overlap >= min_overlap:
                scored_matches.append((overlap, prof))

        scored_matches.sort(key=lambda x: -x[0])
        chosen = scored_matches[:max_citations_per_claim]

        if chosen:
            markers = "".join(f"[{m['index']}]" for _, m in chosen)
            out_lines.append(f"{line} {markers}")
            for ov, m in chosen:
                citations.append({
                    "index": m["index"],
                    "domain_id": m["domain_id"],
                    "title": m["title"],
                    "source": m["source"],
                    "score": m["score"],
                    "snippet": m["snippet"],
                    "support_score": round(float(ov), 3),
                    "claim_excerpt": stripped[:140],
                })
        else:
            out_lines.append(line)

    return "\n".join(out_lines), citations
