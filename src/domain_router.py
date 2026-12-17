"""
Semantic Multi-Domain Query Router
Automatically classifies incoming user prompts or topics into one or more domains
and computes normalized composition weights for Multi-LoRA / RAG blending.
"""

import re
from typing import Dict, List, Tuple, Any, Optional


DEFAULT_DOMAIN_LEXICONS: Dict[str, List[str]] = {
    "medical": [
        "patient", "clinical", "diagnosis", "symptom", "treatment", "therapy", "drug",
        "medication", "insulin", "diabetes", "hypertension", "blood pressure", "cardiac",
        "coronary", "asthma", "pneumonia", "sepsis", "antibiotic", "hipaa", "ehr",
        "pathology", "dosage", "contraindication", "triage", "dka", "ketoacidosis",
        "pharmacology", "hospital", "medical", "healthcare", "disease", "syndrome",
    ],
    "legal": [
        "contract", "clause", "indemnity", "indemnification", "liability", "statute",
        "regulation", "compliance", "gdpr", "ccpa", "hipaa", "nda", "non-disclosure",
        "non-compete", "litigation", "arbitration", "precedent", "caselaw", "court",
        "intellectual property", "patent", "copyright", "ucc", "enforceability", "breach",
        "legal", "law", "attorney", "counsel", "fiduciary", "jurisdiction", "privacy",
    ],
    "finance": [
        "dcf", "valuation", "cash flow", "wacc", "ebitda", "equity", "portfolio", "var",
        "value at risk", "sharpe", "dupont", "roe", "sec", "10-k", "10-q", "basel",
        "capital", "trading", "algorithmic", "credit", "interest rate", "investment",
        "dividend", "balance sheet", "revenue", "margin", "defi", "fintech", "finance",
        "financial", "stock", "bond", "asset", "risk",
    ],
    "cybersecurity": [
        "sql injection", "sqli", "xss", "cross-site", "ssrf", "csrf", "oauth", "jwt",
        "encryption", "vulnerability", "cve", "cwe", "exploit", "ransomware", "malware",
        "yara", "sigma", "snort", "siem", "soc", "firewall", "waf", "zero-trust",
        "authentication", "authorization", "penetration", "phishing", "ioc", "forensic",
        "security", "cybersecurity", "hardening", "breach", "powershell",
    ],
    "edtech": [
        "explain", "analogy", "intuition", "tutorial", "lesson", "quiz", "homework",
        "student", "calculus", "integral", "derivative", "eigenvalue", "eigenvector",
        "linear algebra", "physics", "quantum", "chemistry", "equilibrium", "bayesian",
        "big-o", "complexity", "pedagogy", "study", "learn", "teach", "worked example",
        "theorem", "proof", "limit",
    ],
    "webdev": [
        "html", "css", "javascript", "typescript", "react", "vue", "angular", "next.js",
        "node", "express", "fastapi", "django", "flask", "api", "rest", "graphql",
        "sql", "postgresql", "mongodb", "redis", "docker", "kubernetes", "git",
        "frontend", "backend", "component", "hooks", "flexbox", "grid", "async",
        "await", "promise", "database", "endpoint", "server", "browser", "dom", "jsx",
    ],
}


class DomainRouter:
    """Routes queries across registered domains using manifest metadata and domain lexicons."""

    def __init__(self, domains: Optional[Dict[str, Dict[str, Any]]] = None):
        self.domains = domains or {}

    def update_domains(self, domains: Dict[str, Dict[str, Any]]):
        self.domains = domains

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-z0-9_+.#-]+", text.lower())

    def score_query(self, query: str) -> Dict[str, float]:
        """Compute normalized affinity weights across matching domains."""
        q_lower = query.lower().strip()
        if not q_lower:
            return {"webdev": 1.0} if "webdev" in self.domains else {}

        q_tokens = set(self._tokenize(q_lower))
        raw_scores: Dict[str, float] = {}

        candidate_ids = set(self.domains.keys()) | set(DEFAULT_DOMAIN_LEXICONS.keys())
        for domain_id in candidate_ids:
            if self.domains and domain_id not in self.domains:
                continue

            score = 0.0
            # 1. Exact domain ID or display name mention
            if domain_id in q_lower:
                score += 3.0

            cfg = self.domains.get(domain_id, {})
            display_name = cfg.get("display_name", "").lower()
            for word in self._tokenize(display_name):
                if len(word) > 3 and word in q_tokens:
                    score += 1.5

            # 2. Default topics & description overlap
            for topic in cfg.get("default_topics", []):
                t_lower = topic.lower()
                if t_lower in q_lower:
                    score += 4.0
                else:
                    overlap = len(q_tokens & set(self._tokenize(t_lower)))
                    score += overlap * 0.8

            desc_tokens = set(self._tokenize(cfg.get("description", "")))
            score += len(q_tokens & desc_tokens) * 0.5

            # 3. Domain lexicon signals (supports multi-word phrases)
            for kw in DEFAULT_DOMAIN_LEXICONS.get(domain_id, []):
                if " " in kw or "-" in kw:
                    if kw in q_lower:
                        score += 2.5
                elif kw in q_tokens:
                    score += 2.0

            if score > 0:
                raw_scores[domain_id] = score

        if not raw_scores:
            fallback = "webdev" if "webdev" in self.domains else (next(iter(self.domains.keys()), "webdev"))
            return {fallback: 1.0}

        # Keep top 3 meaningful domains above 15% of max score
        max_score = max(raw_scores.values())
        filtered = {
            k: v for k, v in sorted(raw_scores.items(), key=lambda x: -x[1])[:3]
            if v >= max_score * 0.25
        }
        total = sum(filtered.values())
        return {k: round(v / total, 4) for k, v in filtered.items()}

    def route(self, query: str) -> Tuple[str, Dict[str, float]]:
        """Return (primary_domain_id, normalized_domain_weights)."""
        weights = self.score_query(query)
        primary = max(weights.items(), key=lambda x: x[1])[0] if weights else "webdev"
        return primary, weights
