"""
Unit & Integration Tests for Upgrade G (Priority 3):
- Session-backed Multi-Turn Conversation Memory & automatic context-window summarization
- Claim-level inline citations ([1], [2]) linking generated paragraphs to source chunks
- InferenceEngine follow-up RAG query expansion & FastAPI /sessions + streaming endpoints
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from conversation_memory import ConversationMemoryManager, attach_inline_citations
from inference import InferenceEngine


def test_conversation_memory_sliding_window_summarization():
    """Exceeding turn or character budget triggers automatic summarization while preserving recent turns."""
    mem = ConversationMemoryManager(max_recent_turns=4, max_context_chars=450, max_summary_chars=400)

    exchanges = [
        ("Explain Diabetic Ketoacidosis initial fluid resuscitation.", "Start isotonic saline 0.9% NaCl rapidly while checking potassium levels."),
        ("When do we start intravenous insulin?", "Initiate regular insulin infusion once serum potassium exceeds 3.3 mEq/L."),
        ("What anion gap threshold closes DKA?", "Insulin continues until the serum anion gap normalizes below 12 mEq/L and bicarbonate rises."),
        ("How frequently should glucose be monitored?", "Check capillary blood glucose hourly and transition to dextrose-containing fluids at 200 mg/dL."),
    ]
    state = None
    for q, a in exchanges:
        state = mem.add_exchange("med-s1", q, a, domain_id="medical")

    assert state is not None
    assert state["total_turns_count"] == 8
    assert state["compacted_turns_count"] >= 4
    assert state["active_turns_count"] <= 4
    assert len(state["summary"]) > 20

    # Follow-up referential query gets anchored with recent turn context
    enriched = mem.extract_retrieval_query("med-s1", "What about potassium for it?")
    assert "glucose" in enriched.lower() or "k+" in enriched.lower() or len(enriched) > len("What about potassium for it?")

    prompt_ctx = mem.build_contextual_prompt("med-s1", "Summarize next steps.")
    assert "Context Summary:" in prompt_ctx
    assert "Assistant:" in prompt_ctx


def test_claim_level_inline_citations():
    """Inline [1], [2] markers link supported prose claims to retrieved sources without breaking code fences."""
    sources = [
        {
            "index": 1,
            "domain_id": "cybersecurity",
            "title": "SQL Injection Defense",
            "source": "owasp.md",
            "score": 4.2,
            "snippet": "Parameterized prepared statements bind user inputs safely and prevent SQL injection.",
            "content": "Always use parameterized prepared statements so SQL database engines never interpret user input as executable query syntax.",
        },
        {
            "index": 2,
            "domain_id": "legal",
            "title": "HIPAA Safeguards",
            "source": "hipaa.md",
            "score": 3.8,
            "snippet": "Encrypt protected health information at rest with AES-256 and in transit via TLS.",
            "content": "HIPAA technical safeguards mandate encrypting protected health information at rest and transmitting medical records over TLS.",
        },
    ]

    response_text = (
        "### Security Architecture Overview\n\n"
        "Always enforce parameterized prepared statements to stop SQL injection attacks.\n\n"
        "Medical platforms must encrypt protected health information over TLS under HIPAA rules.\n\n"
        "```python\n"
        "cursor.execute('SELECT * FROM patients WHERE id = %s', (patient_id,))\n"
        "```"
    )

    cited_text, citations = attach_inline_citations(response_text, sources, min_overlap=0.12)
    assert "[1]" in cited_text
    assert "[2]" in cited_text
    # Ensure fenced code block was not mutated with trailing citation markers
    code_tail = cited_text.split("```python")[1]
    assert "[1]" not in code_tail and "[2]" not in code_tail
    assert len(citations) >= 2
    assert {c["index"] for c in citations} >= {1, 2}


def test_inference_multi_turn_followups_and_citations():
    """InferenceEngine preserves session state across turns and emits [1] claim citations."""
    engine = InferenceEngine(device="cpu")
    sid = "eng-multi-1"

    r1 = engine.generate_grounded(
        "Explain emergency management protocol for Diabetic Ketoacidosis (DKA).",
        domain_id="medical",
        mode="hybrid",
        session_id=sid,
        include_citations=True,
    )
    assert r1["session_id"] == sid
    assert r1["turns_count"] == 2
    assert len(r1["citations"]) >= 1
    assert "[1]" in r1["generated_text"]

    r2 = engine.generate_grounded(
        "What potassium level is checked for it?",
        domain_id="medical",
        mode="hybrid",
        session_id=sid,
        include_citations=True,
    )
    assert r2["turns_count"] == 4
    assert len(r2["sources"]) >= 1
    assert len(r2["citations"]) >= 1


def test_api_sessions_and_inline_citations():
    """Verify FastAPI /generate-text, /generate-stream, /sessions endpoints, and diagnostics."""
    sys.path.insert(0, str(ROOT / "api"))
    from fastapi.testclient import TestClient
    import main as api_main

    sid = "api-session-upgrade-g"
    with TestClient(api_main.app) as client:
        diag = client.get("/diagnostics/metrics").json()
        assert diag["architecture"]["conversational_memory_supported"] is True
        assert diag["architecture"]["inline_citations_supported"] is True

        # Clear just in case prior runs touched the same ID
        client.delete(f"/sessions/{sid}")

        # Turn 1 via /generate-text
        res1 = client.post(
            "/generate-text",
            json={
                "prompt": "How do parameterized prepared statements prevent SQL injection?",
                "domain_id": "cybersecurity",
                "mode": "hybrid",
                "session_id": sid,
                "include_citations": True,
            },
        )
        assert res1.status_code == 200
        d1 = res1.json()
        assert d1["session_id"] == sid
        assert d1["turns_count"] == 2
        assert len(d1.get("citations") or []) >= 1
        assert "[1]" in d1["generated_text"]

        # Turn 2 via SSE /generate-stream
        with client.stream(
            "POST",
            "/generate-stream",
            json={
                "prompt": "Why does that protect patient records too?",
                "domain_id": "auto",
                "mode": "hybrid",
                "session_id": sid,
                "include_citations": True,
            },
        ) as s_res:
            assert s_res.status_code == 200
            stream_body = "".join(s_res.iter_text())
        assert '"type": "citations"' in stream_body
        assert '"type": "done"' in stream_body

        # Inspect session state
        sess_res = client.get(f"/sessions/{sid}")
        assert sess_res.status_code == 200
        sess = sess_res.json()
        assert sess["exists"] is True
        assert sess["total_turns_count"] == 4

        list_res = client.get("/sessions").json()
        assert any(s["session_id"] == sid for s in list_res["sessions"])

        del_res = client.delete(f"/sessions/{sid}").json()
        assert del_res["cleared"] is True
