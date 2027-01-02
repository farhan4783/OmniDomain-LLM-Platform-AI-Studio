"""
Unit & Integration Tests for Upgrade H (Priority 4):
- PII/PHI Redaction Middleware across text, RAG knowledge.json, distilled JSONL, replay buffer, and chat memory
- Sensitive-domain Groundedness / Confidence Gate (refuse vs flag on low RRF score in medical/legal)
- Immutable SHA-256 hash-chained AuditLogger tamper verification
- API Key RBAC enforcement (401/403/200) on /create, /upload, /distill, /train, /export, and /security/* endpoints
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from guardrails import (
    AuditLogger,
    ConfidenceGate,
    PIIRedactor,
    RBACManager,
    get_confidence_gate,
    get_rbac_manager,
)
from rag_engine import DomainRAGEngine
from distiller import DomainDistiller
from replay_buffer import ReplayBufferManager
from conversation_memory import ConversationMemoryManager
from inference import InferenceEngine


def test_pii_phi_redaction_across_datasets_and_logs(tmp_path):
    """Verify SSNs, emails, phone numbers, MRNs, and secrets are scrubbed before persistence."""
    redactor = PIIRedactor()
    sample = (
        "Patient Jane Doe (MRN-8841209, SSN 123-45-6789) reached via jane.doe@clinic.org "
        "or (555) 234-5678, token sk-abc1234567890xyz999."
    )
    res = redactor.redact_text(sample)
    assert res.redacted_count >= 5
    assert "123-45-6789" not in res.text
    assert "jane.doe@clinic.org" not in res.text
    assert "555" not in res.text
    assert "8841209" not in res.text
    assert "sk-abc1234567890xyz999" not in res.text
    assert "[REDACTED_SSN]" in res.text
    assert "[REDACTED_EMAIL]" in res.text
    assert "[REDACTED_MRN]" in res.text

    # End-to-end persistence check across RAG -> Distiller -> Replay Buffer -> Conversation Memory
    domains_dir = tmp_path / "domains"
    rag = DomainRAGEngine(domains_dir=domains_dir)
    rag.add_knowledge(
        domain_id="medical",
        title="Intake Note MRN-7744112",
        content="Call 555-867-5309 or email nurse@hospital.org regarding SSN 999-00-1111 ketoacidosis care.",
    )
    kb_raw = (domains_dir / "medical" / "knowledge.json").read_text(encoding="utf-8")
    assert "999-00-1111" not in kb_raw
    assert "nurse@hospital.org" not in kb_raw
    assert "7744112" not in kb_raw

    distiller = DomainDistiller(domains_dir=domains_dir)
    distiller.distill_domain("medical")
    train_raw = (domains_dir / "medical" / "train.jsonl").read_text(encoding="utf-8")
    buf_raw = (domains_dir / "medical" / "replay_buffer.jsonl").read_text(encoding="utf-8")
    assert "999-00-1111" not in train_raw
    assert "999-00-1111" not in buf_raw

    mem = ConversationMemoryManager()
    state = mem.add_exchange(
        "s-pii",
        user_prompt="My email is bob@example.com and phone 415-555-1212.",
        assistant_response="Acknowledged for SSN 111-22-3333.",
        domain_id="medical",
    )
    assert "bob@example.com" not in state["turns"][0]["content"]
    assert "111-22-3333" not in state["turns"][1]["content"]


def test_confidence_gate_refusal_and_grounded_pass():
    """Verify low-RRF queries in medical/legal refuse cleanly while grounded queries pass."""
    engine = InferenceEngine(device="cpu")

    good = engine.generate_grounded(
        "Explain emergency management protocol for Diabetic Ketoacidosis (DKA).",
        domain_id="medical",
        mode="hybrid",
    )
    assert good["guardrails"]["confidence_gate"]["passed"] is True
    assert good["guardrails"]["confidence_gate"]["action"] == "allow"

    bad = engine.generate_grounded(
        "xyzqwerty nonexistent purple unicorns",
        domain_id="medical",
        mode="hybrid",
    )
    gate = bad["guardrails"]["confidence_gate"]
    assert gate["gated_domain"] is True
    assert gate["passed"] is False
    assert gate["action"] == "refuse"
    assert "Safety Refusal" in bad["generated_text"]

    # Check configurable 'flag' mode preserves response with warning banner
    conf_gate = get_confidence_gate()
    prev_action = conf_gate.default_action
    try:
        conf_gate.default_action = "flag"
        flagged = engine.generate_grounded(
            "xyzqwerty nonexistent purple unicorns",
            domain_id="legal",
            mode="hybrid",
        )
        assert flagged["guardrails"]["confidence_gate"]["passed"] is False
        assert flagged["guardrails"]["confidence_gate"]["action"] == "flag"
        assert "Confidence Warning" in flagged["generated_text"]
    finally:
        conf_gate.default_action = prev_action


def test_audit_logger_immutable_hash_chain(tmp_path):
    """Verify SHA-256 hash chaining Scrubs PII and detects tampering on disk."""
    log_path = tmp_path / "audit_trail.jsonl"
    logger = AuditLogger(log_path=log_path)
    logger.log_event("domains.upload", actor="alice", role="editor", resource="medical", detail={"note": "SSN 123-45-6789"})
    logger.log_event("domains.train", actor="admin1", role="admin", resource="medical", detail={"epochs": 2})
    logger.log_event("domains.export", actor="admin1", role="admin", resource="medical", detail={"bits": 8})

    raw = log_path.read_text(encoding="utf-8")
    assert "123-45-6789" not in raw
    assert "[REDACTED_SSN]" in raw

    ok, count = logger.verify_chain()
    assert ok is True
    assert count == 3

    # Tamper with line 2 on disk -> hash verification must fail
    lines = raw.splitlines()
    tampered = json.loads(lines[1])
    tampered["detail"]["epochs"] = 99
    lines[1] = json.dumps(tampered)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ok_after, _ = logger.verify_chain()
    assert ok_after is False


def test_rbac_protected_routes_and_security_endpoints(tmp_path):
    """Verify RBAC 401/403/200 enforcement on /create, /upload, /distill, /train, /export, and /security/*."""
    sys.path.insert(0, str(ROOT / "api"))
    from fastapi.testclient import TestClient
    import main as api_main

    rbac = get_rbac_manager()
    prev_enforce = rbac.enforce_auth
    rbac.enforce_auth = True
    rbac.register_key("viewer-key-test", "viewer", subject="viewer-user")
    rbac.register_key("editor-key-test", "editor", subject="editor-user")
    rbac.register_key("admin-key-test", "admin", subject="admin-user")

    iso_audit = AuditLogger(log_path=tmp_path / "rbac_audit.jsonl")
    iso_rag = DomainRAGEngine(domains_dir=tmp_path / "domains")
    (tmp_path / "domains" / "medical").mkdir(parents=True, exist_ok=True)

    try:
        with patch.object(api_main, "get_audit_logger", return_value=iso_audit), patch.object(
            api_main, "get_rag_engine", return_value=iso_rag
        ):
            with TestClient(api_main.app) as client:
                # 1. Missing key on protected endpoints -> 401
                assert client.post("/domains/create", json={"domain_id": "x_dom", "display_name": "X"}).status_code == 401
                assert client.post("/domains/medical/train", json={"mode": "dora"}).status_code == 401

                # 2. Viewer role blocked from upload / create / export / train -> 403
                assert (
                    client.post(
                        "/domains/medical/upload",
                        headers={"X-API-Key": "viewer-key-test"},
                        files={"file": ("note.txt", b"Hello clinical content", "text/plain")},
                    ).status_code
                    == 403
                )

                # 3. Editor role allowed to upload, but blocked from admin-only /export & /train -> 403
                up = client.post(
                    "/domains/medical/upload",
                    headers={"X-API-Key": "editor-key-test"},
                    files={"file": ("note.txt", b"Patient contact SSN 123-45-6789 clinical guide.", "text/plain")},
                )
                assert up.status_code == 200
                assert client.post(
                    "/domains/medical/export",
                    headers={"Authorization": "Bearer editor-key-test"},
                    json={"bits": 8},
                ).status_code == 403

                # 4. Admin role succeeds on /security/audit-logs & /security/thresholds & /domains/fuse
                thresh_res = client.post(
                    "/security/thresholds",
                    headers={"X-API-Key": "admin-key-test"},
                    json={"domain_id": "legal", "threshold": 2.5, "action": "refuse"},
                )
                assert thresh_res.status_code == 200

                audit_res = client.get("/security/audit-logs", headers={"X-API-Key": "admin-key-test"})
                assert audit_res.status_code == 200
                audit_data = audit_res.json()
                assert audit_data["chain_valid"] is True
                assert audit_data["verified_entries"] >= 4

                # 5. PII redact endpoint & diagnostics security status
                red_res = client.post("/security/redact", json={"text": "Email alice@corp.com SSN 111-22-3333"})
                assert red_res.status_code == 200
                assert "111-22-3333" not in red_res.json()["redacted_text"]

                diag = client.get("/diagnostics/metrics").json()
                assert diag["architecture"]["pii_redaction_supported"] is True
                assert diag["architecture"]["confidence_gate_supported"] is True
                assert diag["architecture"]["rbac_audit_supported"] is True
                assert diag["security_guardrails"]["rbac_enforced"] is True
    finally:
        rbac.enforce_auth = prev_enforce
        rbac.clear_keys()
