"""
Enterprise Safety Guardrails, PII/PHI Redaction, Confidence Gate & RBAC
Upgrade H (Priority 4) from upgrade.md:
- PIIRedactor: Masks SSNs, emails, phone numbers, MRNs, credit cards, and API keys before persistence/logging
- ConfidenceGate: Evaluates max RRF retrieval score in sensitive domains (medical, legal) to flag or refuse speculative answers
- RBACManager: API-key role-based access control (viewer < editor < admin) for /train, /upload, /create, /export
- AuditLogger: Immutable SHA-256 hash-chained JSONL audit trail with tamper verification
"""

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


# ==========================================
# 1. PII / PHI Redaction Middleware
# ==========================================

_PII_PATTERNS: Tuple[Tuple[str, re.Pattern, str], ...] = (
    (
        "SSN",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "MRN",
        re.compile(
            r"\b(?:MRN|Medical\s+Record(?:\s+Number)?|Patient\s+ID)\s*(?:[:#=-]|\bis\b)?\s*(?:[A-Z]{1,4}-?)?\d{4,12}[A-Z0-9-]*\b",
            re.IGNORECASE,
        ),
        "[REDACTED_MRN]",
    ),
    (
        "PHONE",
        re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b"),
        "[REDACTED_PHONE]",
    ),
    (
        "CREDIT_CARD",
        re.compile(r"\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6011)[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{3,4}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "API_SECRET",
        re.compile(r"\b(?:sk|pk|tok|key)-[A-Za-z0-9_-]{16,}\b"),
        "[REDACTED_SECRET]",
    ),
)


@dataclass
class RedactionResult:
    text: str
    redacted_count: int = 0
    entities: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "redacted_count": self.redacted_count,
            "entities": dict(self.entities),
        }


class PIIRedactor:
    """Scrubs PII/PHI identifiers cleanly from text, datasets, logs, and API payloads."""

    def redact_text(self, text: str) -> RedactionResult:
        if not text:
            return RedactionResult(text=text or "")

        out = text
        total = 0
        entities: Dict[str, int] = {}
        for label, pattern, replacement in _PII_PATTERNS:
            out, count = pattern.subn(replacement, out)
            if count > 0:
                total += count
                entities[label] = entities.get(label, 0) + count

        return RedactionResult(text=out, redacted_count=total, entities=entities)

    def redact_record(self, obj: Any) -> Tuple[Any, int, Dict[str, int]]:
        """Recursively scrub all string values inside a JSON-serializable record."""
        agg_entities: Dict[str, int] = {}
        if isinstance(obj, str):
            res = self.redact_text(obj)
            return res.text, res.redacted_count, res.entities
        if isinstance(obj, list):
            new_list = []
            total = 0
            for item in obj:
                cleaned, c, ents = self.redact_record(item)
                new_list.append(cleaned)
                total += c
                for k, v in ents.items():
                    agg_entities[k] = agg_entities.get(k, 0) + v
            return new_list, total, agg_entities
        if isinstance(obj, dict):
            new_dict = {}
            total = 0
            for k, v in obj.items():
                cleaned, c, ents = self.redact_record(v)
                new_dict[k] = cleaned
                total += c
                for ek, ev in ents.items():
                    agg_entities[ek] = agg_entities.get(ek, 0) + ev
            return new_dict, total, agg_entities
        return obj, 0, {}


# ==========================================
# 2. Groundedness / Confidence Gate
# ==========================================

class ConfidenceGate:
    """
    Verifies minimum RRF groundedness score in sensitive domains (medical, legal)
    before emitting speculative answers.
    """

    DEFAULT_THRESHOLDS: Dict[str, float] = {
        "medical": 2.5,
        "legal": 2.5,
        "finance": 1.2,
    }

    def __init__(
        self,
        thresholds: Optional[Dict[str, float]] = None,
        default_action: str = "refuse",
    ):
        self.thresholds: Dict[str, float] = dict(self.DEFAULT_THRESHOLDS)
        if thresholds:
            self.thresholds.update({k: float(v) for k, v in thresholds.items()})
        self.default_action = default_action if default_action in ("refuse", "flag") else "refuse"
        self._lock = threading.RLock()

    def set_threshold(self, domain_id: str, threshold: float, action: Optional[str] = None):
        with self._lock:
            self.thresholds[domain_id] = float(threshold)
            if action in ("refuse", "flag"):
                self.default_action = action

    def evaluate(
        self,
        primary_domain: str,
        detected_domains: Dict[str, float],
        rag_hits: List[Dict[str, Any]],
        has_deterministic_tools: bool = False,
        action_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            # Check highest-threshold sensitive domain involved in the request
            applicable = [
                (d, self.thresholds[d])
                for d in ([primary_domain] + list((detected_domains or {}).keys()))
                if d in self.thresholds
            ]
            if not applicable:
                max_score = max((float(h.get("score", 0.0)) for h in rag_hits), default=0.0)
                return {
                    "gated_domain": False,
                    "domain_id": primary_domain,
                    "passed": True,
                    "max_rrf_score": round(max_score, 3),
                    "threshold": 0.0,
                    "action": "allow",
                    "message": None,
                }

            target_domain, threshold = max(applicable, key=lambda x: x[1])
            max_score = max((float(h.get("score", 0.0)) for h in rag_hits), default=0.0)
            passed = (max_score >= threshold) or has_deterministic_tools
            action = "allow" if passed else (action_override or self.default_action)

            message = None
            if not passed:
                if action == "refuse":
                    message = (
                        f"Safety Refusal ({target_domain.upper()} Groundedness Gate): Maximum RRF retrieval score "
                        f"({max_score:.3f}) is below the required safety threshold ({threshold:.2f}). "
                        f"Cannot provide speculative {target_domain} advice without verified domain documentation."
                    )
                else:
                    message = (
                        f"Confidence Warning ({target_domain.upper()}): Low retrieval score "
                        f"({max_score:.3f} < {threshold:.2f}). Verify claims carefully against primary sources."
                    )

            return {
                "gated_domain": True,
                "domain_id": target_domain,
                "passed": passed,
                "max_rrf_score": round(max_score, 3),
                "threshold": threshold,
                "action": action,
                "message": message,
            }


# ==========================================
# 3. API Key RBAC & Immutable Audit Trail
# ==========================================

ROLE_LEVELS: Dict[str, int] = {
    "viewer": 1,
    "editor": 2,
    "admin": 3,
}


class AuditLogger:
    """Append-only SHA-256 hash-chained audit trail with automatic PII scrubbing."""

    def __init__(self, log_path: Optional[Path] = None):
        default_path = Path(__file__).parent.parent / "logs" / "audit_trail.jsonl"
        self.log_path = Path(log_path) if log_path else default_path
        self._lock = threading.RLock()
        self._redactor = PIIRedactor()
        self._last_hash = self._recover_last_hash()

    def _recover_last_hash(self) -> str:
        if not self.log_path.exists():
            return "GENESIS"
        last = "GENESIS"
        try:
            with open(self.log_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        last = obj.get("entry_hash", last)
        except Exception:
            pass
        return last

    @staticmethod
    def _compute_hash(payload_without_hash: Dict[str, Any]) -> str:
        canonical = json.dumps(payload_without_hash, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def log_event(
        self,
        action: str,
        actor: str,
        role: str,
        resource: str,
        outcome: str = "allowed",
        detail: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        clean_detail, pii_count, _ = self._redactor.redact_record(detail or {})
        clean_resource = self._redactor.redact_text(str(resource)).text

        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            body = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "action": action,
                "actor": actor,
                "role": role,
                "resource": clean_resource,
                "outcome": outcome,
                "pii_scrubbed": pii_count,
                "detail": clean_detail,
                "prev_hash": self._last_hash,
            }
            entry_hash = self._compute_hash(body)
            entry = {**body, "entry_hash": entry_hash}
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._last_hash = entry_hash
            return entry

    def read_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        entries: List[Dict[str, Any]] = []
        with self._lock:
            with open(self.log_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            entries.append(json.loads(line))
                        except Exception:
                            continue
        return entries[-limit:]

    def verify_chain(self) -> Tuple[bool, int]:
        """Verify SHA-256 tamper-evidence across every entry in the audit log."""
        if not self.log_path.exists():
            return True, 0
        expected_prev = "GENESIS"
        checked = 0
        with self._lock:
            with open(self.log_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    recorded_hash = entry.get("entry_hash", "")
                    if entry.get("prev_hash") != expected_prev:
                        return False, checked
                    body = {k: v for k, v in entry.items() if k != "entry_hash"}
                    if not hmac.compare_digest(self._compute_hash(body), recorded_hash):
                        return False, checked
                    expected_prev = recorded_hash
                    checked += 1
        return True, checked


class RBACManager:
    """
    Role-Based Access Control over sensitive training, ingestion, domain-creation, and export endpoints.
    - When `enforce_auth=True` (or `OMNIDOMAIN_ENFORCE_AUTH=1`), missing/invalid API keys return 401.
    - Whenever an `X-API-Key` / `Authorization: Bearer` header IS supplied, it is ALWAYS validated
      and role-checked even when `enforce_auth=False`.
    """

    def __init__(self, enforce_auth: Optional[bool] = None):
        self._lock = threading.RLock()
        if enforce_auth is None:
            env_val = os.getenv("OMNIDOMAIN_ENFORCE_AUTH", "0").strip().lower()
            self.enforce_auth = env_val in ("1", "true", "yes", "on")
        else:
            self.enforce_auth = bool(enforce_auth)

        # Store SHA-256 digest of API keys -> {role, subject}
        self._keys: Dict[str, Dict[str, str]] = {}
        self._load_env_keys()

    def _hash_key(self, raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def _load_env_keys(self):
        raw = os.getenv("OMNIDOMAIN_API_KEYS", "").strip()
        if not raw:
            return
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                for api_key, role in parsed.items():
                    self.register_key(api_key, str(role), subject=f"env:{role}")
                return
        except Exception:
            pass
        # Support "key1:admin,key2:editor" CSV format
        for pair in raw.split(","):
            if ":" in pair:
                k, r = pair.split(":", 1)
                if k.strip():
                    self.register_key(k.strip(), r.strip(), subject=f"env:{r.strip()}")

    def register_key(self, raw_key: str, role: str, subject: str = "service-client"):
        norm_role = role.strip().lower()
        if norm_role not in ROLE_LEVELS:
            raise ValueError(f"Unsupported role '{role}'. Must be one of {list(ROLE_LEVELS.keys())}.")
        with self._lock:
            self._keys[self._hash_key(raw_key)] = {"role": norm_role, "subject": subject}

    def clear_keys(self):
        with self._lock:
            self._keys.clear()

    def authorize(
        self,
        required_role: str,
        api_key: Optional[str] = None,
    ) -> Tuple[bool, int, str, Dict[str, str]]:
        """
        Validate credentials against required_role.
        Returns (allowed, status_code, detail_message, principal_dict).
        """
        req_level = ROLE_LEVELS.get(required_role.lower(), 3)
        clean_key = (api_key or "").strip()

        with self._lock:
            if not clean_key:
                if self.enforce_auth:
                    return False, 401, "Missing API key (supply X-API-Key or Bearer token).", {"actor": "anonymous", "role": "none"}
                return True, 200, "local-dev-bypass", {"actor": "local-studio", "role": "admin-dev"}

            info = self._keys.get(self._hash_key(clean_key))
            if not info:
                return False, 401, "Invalid API key.", {"actor": "invalid-key", "role": "none"}

            role = info["role"]
            actor = info["subject"]
            if ROLE_LEVELS.get(role, 0) < req_level:
                return (
                    False,
                    403,
                    f"Role '{role}' lacks required permission '{required_role}'.",
                    {"actor": actor, "role": role},
                )
            return True, 200, "authorized", {"actor": actor, "role": role}


# Module singletons
_pii_redactor: Optional[PIIRedactor] = None
_confidence_gate: Optional[ConfidenceGate] = None
_rbac_manager: Optional[RBACManager] = None
_audit_logger: Optional[AuditLogger] = None


def get_pii_redactor() -> PIIRedactor:
    global _pii_redactor
    if _pii_redactor is None:
        _pii_redactor = PIIRedactor()
    return _pii_redactor


def get_confidence_gate() -> ConfidenceGate:
    global _confidence_gate
    if _confidence_gate is None:
        _confidence_gate = ConfidenceGate()
    return _confidence_gate


def get_rbac_manager() -> RBACManager:
    global _rbac_manager
    if _rbac_manager is None:
        _rbac_manager = RBACManager()
    return _rbac_manager


def get_audit_logger() -> AuditLogger:
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = AuditLogger()
    return _audit_logger
