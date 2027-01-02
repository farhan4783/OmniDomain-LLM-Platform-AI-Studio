"""
Unit & Integration Tests for Upgrade E (Priority 3):
- Dense Bi-Encoder semantic paraphrase retrieval ("heart attack" <-> "myocardial infarction")
- Persistent domains/<id>/vector.index write & fingerprint-verified zero-recompute reload
- Stage-2 Cross-Encoder Reranker over RRF candidate pool
- Native PDF stream extraction & HTML/Table URL ingestion (POST /domains/{id}/ingest-url)
"""

import json
import sys
import zlib
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rag_engine import DomainRAGEngine, extract_text_from_bytes


def _build_minimal_pdf(lines):
    """Construct a valid minimal %PDF-1.4 payload with a FlateDecode content stream."""
    stream_cmds = ["BT", "/F1 12 Tf", "72 720 Td"]
    for idx, line in enumerate(lines):
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx > 0:
            stream_cmds.append("0 -16 Td")
        stream_cmds.append(f"({escaped}) Tj")
    stream_cmds.append("ET")
    raw_stream = "\n".join(stream_cmds).encode("latin-1")
    compressed = zlib.compress(raw_stream)

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>\nendobj\n",
        (
            f"4 0 obj\n<< /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode("latin-1")
            + compressed
            + b"\nendstream\nendobj\n"
        ),
    ]
    return b"%PDF-1.4\n" + b"".join(objects) + b"%%EOF\n"


def test_semantic_paraphrase_retrieval_and_reranker(tmp_path):
    """Dense Bi-Encoder + Cross-Encoder bridges medical paraphrase without lexical overlap."""
    domains_dir = tmp_path / "domains"
    med_dir = domains_dir / "medical"
    med_dir.mkdir(parents=True)

    docs = [
        {
            "title": "Acute Coronary Protocol",
            "content": "Immediate management of myocardial infarction requires urgent aspirin administration, anticoagulation, ECG monitoring, and coronary reperfusion.",
            "tags": ["cardiology"],
        },
        {
            "title": "Routine Orthopedic Follow-up",
            "content": "Physical therapy schedule for ankle sprain recovery includes range of motion exercises and gradual weight bearing.",
            "tags": ["orthopedics"],
        },
        {
            "title": "Dermatology Rash Care",
            "content": "Topical hydrocortisone cream relieves mild contact dermatitis and localized redness over seven days.",
            "tags": ["dermatology"],
        },
    ]
    (med_dir / "knowledge.json").write_text(json.dumps(docs), encoding="utf-8")

    rag = DomainRAGEngine(domains_dir=domains_dir)
    # Query has zero exact content words in common with "myocardial infarction ... anticoagulation"
    hits = rag.retrieve("heart attack blood thinner treatment", domain_id="medical", top_k=2)

    assert len(hits) >= 1
    assert hits[0]["title"] == "Acute Coronary Protocol"
    assert hits[0]["retrieval_stage"].startswith("rrf+")
    assert hits[0]["dense_score"] > 0
    assert hits[0]["rerank_score"] > 0


def test_persistent_vector_index_cache_reload(tmp_path):
    """Verify domains/<id>/vector.index persists on disk and reloads without recomputing."""
    domains_dir = tmp_path / "domains"
    fin_dir = domains_dir / "finance"
    fin_dir.mkdir(parents=True)

    docs = [
        {"title": "Liquidity Ratios", "content": "Current ratio measures short term solvency and working capital coverage."},
        {"title": "Amortization", "content": "Loan repayment schedules allocate periodic payments toward principal and interest."},
        {"title": "Sharpe Ratio", "content": "Risk adjusted excess return divided by portfolio return volatility."},
    ]
    (fin_dir / "knowledge.json").write_text(json.dumps(docs), encoding="utf-8")

    rag1 = DomainRAGEngine(domains_dir=domains_dir)
    vec_file = fin_dir / "vector.index"
    assert vec_file.exists()
    assert rag1.indices["finance"].loaded_vector_from_cache is False

    # Reload from disk: untouched corpus must hit cached vector.index
    rag2 = DomainRAGEngine(domains_dir=domains_dir)
    assert rag2.indices["finance"].loaded_vector_from_cache is True
    hits = rag2.retrieve("cash flow working capital", domain_id="finance", top_k=1)
    assert len(hits) == 1
    assert hits[0]["title"] == "Liquidity Ratios"

    # Adding a doc invalidates fingerprint and updates vector.index cleanly
    rag2.add_knowledge("finance", "VaR Metric", "Value at risk estimates tail portfolio market loss thresholds.")
    assert rag2.indices["finance"].loaded_vector_from_cache is False
    assert len(rag2.get_domain_knowledge("finance")) == 4


def test_native_pdf_and_url_ingestion(tmp_path):
    """Verify zero-dependency PDF parsing and HTML/Table web page URL ingestion."""
    pdf_bytes = _build_minimal_pdf([
        "HIPAA Privacy Rule Audit Checklist",
        "Encrypt protected health information at rest and verify BAAs.",
    ])
    extracted = extract_text_from_bytes("hipaa_checklist.pdf", pdf_bytes)
    assert "HIPAA Privacy Rule" in extracted
    assert "protected health information" in extracted

    domains_dir = tmp_path / "domains"
    (domains_dir / "cybersecurity").mkdir(parents=True)
    rag = DomainRAGEngine(domains_dir=domains_dir)

    sample_html = """
    <html>
      <head><title>OWASP Injection Mitigation Guide</title></head>
      <body>
        <nav>Skip Navigation</nav>
        <h1>Defense Against SQL Injection</h1>
        <p>Always use parameterized prepared statements instead of string concatenation in database queries.</p>
        <table>
          <tr><th>Control</th><th>Status</th></tr>
          <tr><td>Prepared Statements</td><td>Mandatory</td></tr>
        </table>
      </body>
    </html>
    """
    report = rag.ingest_url(
        domain_id="cybersecurity",
        url="https://example.org/owasp-sqli",
        fetcher=lambda _: sample_html,
    )
    assert report["chunks_indexed"] >= 1
    assert (domains_dir / "cybersecurity" / "vector.index").exists()

    hits = rag.retrieve("database query injection prepared statements", domain_id="cybersecurity", top_k=1)
    assert len(hits) == 1
    assert "Prepared Statements" in hits[0]["content"]


def test_api_ingest_url_and_diagnostics(tmp_path):
    """Verify FastAPI POST /domains/{id}/ingest-url, PDF upload, and /diagnostics/metrics."""
    sys.path.insert(0, str(ROOT / "api"))
    from fastapi.testclient import TestClient
    import main as api_main

    class _FakeResp:
        text = "<html><head><title>Clinical Sepsis Update</title></head><body><p>Early lactate clearance and broad spectrum antibiotics improve septic shock survival.</p></body></html>"

        def raise_for_status(self):
            return None

    with TestClient(api_main.app) as client:
        diag = client.get("/diagnostics/metrics").json()
        assert diag["architecture"]["dense_vector_rerank_supported"] is True
        assert "vector_indices" in diag
        assert "medical" in diag["vector_indices"]
        assert diag["vector_indices"]["medical"]["vector_index_exists"] is True

        # Isolate API URL ingestion & PDF upload into tmp_path so repo domains/ stay untouched
        isolated_rag = DomainRAGEngine(domains_dir=tmp_path)
        (tmp_path / "medical").mkdir(parents=True, exist_ok=True)
        with patch.object(api_main, "get_rag_engine", return_value=isolated_rag):
            with patch("rag_engine.requests.get", return_value=_FakeResp()):
                res = client.post(
                    "/domains/medical/ingest-url",
                    json={"url": "https://example.org/sepsis-update", "chunk_size": 400, "overlap": 50},
                )
            assert res.status_code == 200
            body = res.json()
            assert body["status"] == "ingested"
            assert body["chunks_indexed"] >= 1
            assert (tmp_path / "medical" / "vector.index").exists()

            pdf_bytes = _build_minimal_pdf(["Lactate Clearance Protocol", "Reassess perfusion after 30 minutes."])
            up_res = client.post(
                "/domains/medical/upload",
                files={"file": ("sepsis_guide.pdf", pdf_bytes, "application/pdf")},
            )
            assert up_res.status_code == 200
            assert up_res.json()["chunks_indexed"] >= 1
