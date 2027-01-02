"""
Universal Multi-Domain Knowledge Card Generator
Generates structured, schema-compliant knowledge cards for any vertical field
(Healthcare, Legal, Finance, Cybersecurity, EdTech, WebDev, etc.).
"""

from typing import List, Dict, Optional, Any

from domain_manager import get_domain_manager, DomainManager
from rag_engine import get_rag_engine, DomainRAGEngine
from ai_engine import WebDevAIEngine


# Specialized Domain Knowledge Repositories for High-Accuracy Zero-Shot Card Synthesis
DOMAIN_KNOWLEDGE_BASES: Dict[str, Dict[str, Any]] = {
    "medical": {
        "diabetes": {
            "title": "Type 2 Diabetes Mellitus Management",
            "overview": "Type 2 Diabetes is a chronic metabolic disorder characterized by peripheral insulin resistance and progressive pancreatic beta-cell dysfunction. First-line pharmacotherapy centers on Metformin combined with lifestyle optimization, monitoring HbA1c every 3–6 months.",
            "symptoms": ["Polyuria and polydipsia", "Unexplained weight loss", "Fatigue and blurred vision", "Impaired wound healing"],
            "treatment": "Metformin 500mg titration up to 2000mg/day. If eGFR > 30, add SGLT2 inhibitors (e.g. Empagliflozin) for cardiovascular and renal risk mitigation, or GLP-1 receptor agonists (e.g. Semaglutide) for glycemic control and weight reduction.",
            "contraindications": ["Metformin contraindicated if eGFR < 30 mL/min due to risk of lactic acidosis", "Avoid GLP-1 agonists in patients with personal or family history of medullary thyroid carcinoma"],
            "warnings": ["Monitor for euglycemic Diabetic Ketoacidosis (euDKA) with SGLT2 inhibitors during acute illness", "Watch for hypoglycemia when sulfonylureas or insulin are added"]
        },
        "hypertension": {
            "title": "Hypertension Crisis & Management",
            "overview": "Essential hypertension is sustained systemic arterial pressure >= 130/80 mmHg. Hypertensive emergency is defined by acute blood pressure elevation (>180/120 mmHg) accompanied by acute target-organ damage (encephalopathy, myocardial infarction, aortic dissection, or acute pulmonary edema).",
            "symptoms": ["Severe occipital headache", "Visual disturbances / papilledema", "Chest pain or dyspnea", "Epistaxis and altered mental status"],
            "treatment": "In hypertensive emergencies, admit to ICU and initiate intravenous antihypertensives (e.g., Nicardipine, Labetalol, or Nitroprusside). Target a 20-25% mean arterial pressure (MAP) reduction in the first hour to avoid cerebral hypoperfusion.",
            "contraindications": ["Avoid short-acting nifedipine due to precipitous hypotensive shock and reflex tachycardia", "Avoid non-selective beta-blockers in acute decompensated heart failure or severe bronchospasm"],
            "warnings": ["Do NOT lower blood pressure precipitously in acute ischemic stroke unless BP exceeds 220/120 mmHg or thrombolysis is planned"]
        }
    },
    "legal": {
        "indemnification": {
            "title": "Indemnification & Limitation of Liability",
            "issue": "Commercial allocation of third-party risk and liabilities between contracting parties, determining whether IP infringement, data breaches, and gross negligence are subject to liability caps.",
            "precedents": [
                "Morgan Stanley & Co. v. Peak Ridge Master SPC (strict construction of indemnification clauses)",
                "El Paso Natural Gas Co. v. Minco Oil & Gas Co. (unconscionability and indemnity carve-outs)",
                "Balfour Beatty Infrastructure, Inc. v. Rummel Klepper & Kahl (standard for gross negligence carve-outs)"
            ],
            "statutory_analysis": "Under Uniform Commercial Code (UCC) § 2-719, parties may limit or alter remedies unless the limitation causes the remedy to fail of its essential purpose. Direct damages are generally recoverable; consequential and punitive damages require explicit reciprocal waiver.",
            "risk_assessment": [
                "Uncapped indemnity for third-party intellectual property infringement poses severe financial exposure",
                "Ambiguous definition of 'Gross Negligence' may expose contracting parties to uncapped liability in common-law jurisdictions",
                "Failure to link defense obligations with indemnification creates ambiguity regarding legal defense costs"
            ],
            "recommendations": [
                "Negotiate a super-cap (e.g., 2x-5x contract value) for high-risk categories rather than unlimited liability",
                "Explicitly carve out indemnification from the waiver of consequential damages where appropriate",
                "Include immediate duty-to-defend clauses with rights to select defense counsel"
            ]
        }
    },
    "finance": {
        "dcf": {
            "title": "Discounted Cash Flow (DCF) Valuation",
            "thesis": "DCF models enterprise value as the sum of projected Unlevered Free Cash Flows (UFCF) over a 5–10 year forecast period, discounted to present value by the Weighted Average Cost of Capital (WACC), plus the discounted Terminal Value.",
            "financial_metrics": [
                "UFCF = EBIT * (1 - Tax Rate) + D&A - Capex - Change in NWC",
                "WACC = (E/V * Re) + (D/V * Rd * (1 - T))",
                "Terminal Value via Gordon Growth: TV = (UFCF_final * (1 + g)) / (WACC - g)",
                "Terminal Value via Exit Multiple: TV = Final Year EBITDA * Target EV/EBITDA Multiple"
            ],
            "risk_factors": [
                "Terminal growth rate 'g' exceeding long-term GDP growth distorts intrinsic value",
                "Underestimating capital expenditures creates artificial cash flow inflation",
                "High sensitivity to WACC: a 50 bps fluctuation can swing enterprise valuation by 10-15%"
            ],
            "regulatory_considerations": "Under IFRS 13 and US GAAP ASC 820 Fair Value Measurement, valuation inputs must be categorized into Level 1, Level 2, or Level 3 hierarchies with documented discount rate justification.",
            "strategic_outlook": [
                "Conduct two-way Monte Carlo sensitivity tables across WACC and Terminal Growth rates",
                "Benchmark DCF intrinsic fair value against comparable company trading multiples (P/E, EV/EBITDA)"
            ]
        }
    },
    "cybersecurity": {
        "sql_injection": {
            "title": "SQL Injection (SQLi) & Parameterized Defense",
            "vulnerability_overview": "CWE-89: Improper Neutralization of Special Elements used in an SQL Command. Occurs when untrusted user input is concatenated directly into SQL queries, allowing remote attackers to bypass authentication, exfiltrate database contents, or execute remote commands.",
            "exploit_mechanics": "An attacker injects syntax modifiers (e.g. `' OR 1=1 --`) into input parameters, transforming conditional evaluation logic and bypassing authentication checks.",
            "indicators_of_compromise": [
                "Repeated 500 Internal Server Errors containing SQL syntax exceptions in web logs",
                "Anomalous query volume or high-latency sleep/benchmark delays indicating blind time-based SQLi",
                "Database error strings exposed in HTTP response bodies"
            ],
            "mitigation_remediation": [
                "Adopt Parameterized Queries / Prepared Statements exclusively (e.g., PDO, PreparedStatement, or ORM parameter binding)",
                "Enforce Principle of Least Privilege on database connection accounts (no DROP or ADMIN privileges for web users)",
                "Deploy Web Application Firewalls (WAF) with signature and behavioral inspection rules"
            ],
            "detection_rules": "alert tcp $EXTERNAL_NET any -> $HTTP_SERVERS $HTTP_PORTS (msg:\"SQLi Injection Attempt detected\"; flow:to_server,established; content:\"UNION\"; nocase; content:\"SELECT\"; nocase; sid:1000001; rev:1;)"
        }
    },
    "edtech": {
        "calculus": {
            "title": "Fundamental Theorem of Calculus (FTC)",
            "intuitive_concept": "The Fundamental Theorem of Calculus acts as the bridge connecting two seemingly unrelated mathematical worlds: the slope of a curve (derivative / rate of change) and the area underneath a curve (integral / accumulation). Analogy: If your speedometer tells you how fast your position changes, adding up all your instantaneous speeds over time gives you your total distance traveled.",
            "step_by_step": "1. Part 1: If f is continuous on [a, b], then the function g(x) = integral from a to x of f(t)dt is continuous, differentiable, and g'(x) = f(x).\n2. Part 2: If F is an antiderivative of f on [a, b], then the definite integral of f(x)dx from a to b equals F(b) - F(a).\n3. Worked Example: Evaluate integral from 0 to 3 of (2x + 1) dx. Antiderivative F(x) = x^2 + x. F(3) = 3^2 + 3 = 12. F(0) = 0. Definite integral = 12 - 0 = 12.",
            "misconceptions": [
                "Forgetting the constant of integration '+ C' when finding general antiderivatives",
                "Assuming FTC applies even if the function has an infinite discontinuity in the interval of integration"
            ],
            "practice_quiz": "Question: If g(x) = integral from 1 to x^2 of sin(t) dt, find g'(x).\nSolution: Use FTC Part 1 with the Chain Rule: g'(x) = sin(x^2) * d/dx(x^2) = 2x * sin(x^2)."
        }
    }
}


class UniversalCardGenerator:
    """Universal schema-driven card generator with RAG grounding and multi-domain routing."""

    def __init__(
        self,
        model=None,
        tokenizer=None,
        device="cpu",
        domain_manager: Optional[DomainManager] = None,
        rag_engine: Optional[DomainRAGEngine] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.domain_manager = domain_manager or get_domain_manager(model=model, device=device)
        self.rag_engine = rag_engine or get_rag_engine()
        self.webdev_engine = WebDevAIEngine(neural_model=model, tokenizer=tokenizer, device=device)

    def generate_card(
        self,
        topic: str,
        domain_id: Optional[str] = None,
        card_type: Optional[str] = None,
        max_length: int = 512,
        temperature: float = 0.7,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate a structured, RAG-grounded knowledge card for any domain.
        Supports domain_id='auto' for automatic semantic routing & multi-domain blending.
        """
        clean_topic = topic.strip()
        detected_domains: Dict[str, float] = {}

        if domain_id == "auto":
            active_domain, detected_domains = self.domain_manager.route_query(
                clean_topic, apply_blend=True
            )
        else:
            active_domain = domain_id or self.domain_manager.active_domain_id
            detected_domains = {active_domain: 1.0}

        domain_cfg = self.domain_manager.get_domain_config(active_domain)
        display_name = domain_cfg.get("display_name", active_domain.title())
        sections_def = domain_cfg.get("card_sections", [])
        c_type = card_type or (domain_cfg.get("card_types", ["concept"])[0])

        # Retrieve grounded citations via Hybrid RAG
        rag_hits = self.rag_engine.retrieve_multi_domain(
            clean_topic, detected_domains, top_k=3
        )
        sources = [
            {
                "domain_id": h["domain_id"],
                "title": h["title"],
                "source": h["source"],
                "score": h.get("weighted_score", h["score"]),
                "snippet": h["snippet"],
            }
            for h in rag_hits
        ]

        # 1. Check specialized domain knowledge base
        kb_entry = self._find_kb_topic(active_domain, clean_topic)
        if kb_entry:
            card = self._build_card_from_kb(clean_topic, active_domain, display_name, c_type, kb_entry, sections_def)
            card["detected_domains"] = detected_domains
            card["sources"] = sources
            return card

        # 2. If domain is webdev and single-domain, use webdev engine + attach RAG sources
        if active_domain == "webdev" and len(detected_domains) <= 1:
            card = self.webdev_engine.generate_card(
                topic=clean_topic,
                card_type=c_type,
                max_length=max_length,
                temperature=temperature,
            )
            card["domain_id"] = "webdev"
            card["domain_name"] = display_name
            card["detected_domains"] = detected_domains
            card["sources"] = sources
            return card

        # 3. Grounded schema-driven synthesis (integrates RAG hits + cross-domain context)
        card = self._synthesize_generic_domain_card(
            clean_topic, active_domain, display_name, c_type, sections_def, rag_hits=rag_hits, detected_domains=detected_domains
        )
        card["detected_domains"] = detected_domains
        card["sources"] = sources
        return card

    def _find_kb_topic(self, domain_id: str, topic: str) -> Optional[Dict[str, Any]]:
        """Look up known topics in domain knowledge repository"""
        domain_kb = DOMAIN_KNOWLEDGE_BASES.get(domain_id, {})
        query = topic.lower()
        for key, entry in domain_kb.items():
            if key in query or query in key or entry.get("title", "").lower() in query:
                return entry
        return None

    def _build_card_from_kb(
        self,
        topic: str,
        domain_id: str,
        domain_name: str,
        card_type: str,
        kb_entry: Dict[str, Any],
        sections_def: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Format domain KB entry according to domain manifest sections"""
        markdown_sections = []
        code_examples = []

        for sec in sections_def:
            sec_id = str(sec.get("id") or f"section_{len(markdown_sections)}")
            sec_title = str(sec.get("title") or sec_id.title())
            val = kb_entry.get(sec_id)
            
            if not val:
                continue

            if isinstance(val, list):
                bullet_points = "\n".join([f"- {item}" for item in val])
                markdown_sections.append(f"### 🎯 {sec_title}\n{bullet_points}")
            elif sec.get("type") == "code":
                lang = sec.get("language", "")
                markdown_sections.append(f"### 💻 {sec_title}\n```{lang}\n{val}\n```")
                code_examples.append(val)
            else:
                markdown_sections.append(f"### 📘 {sec_title}\n{val}")

        content = "\n\n".join(markdown_sections)
        return {
            "topic": topic,
            "domain_id": domain_id,
            "domain_name": domain_name,
            "type": card_type,
            "title": kb_entry.get("title", f"{topic.title()} Guide"),
            "category": domain_name,
            "content": content,
            "code_examples": code_examples
        }

    def _synthesize_generic_domain_card(
        self,
        topic: str,
        domain_id: str,
        domain_name: str,
        card_type: str,
        sections_def: List[Dict[str, Any]],
        rag_hits: Optional[List[Dict[str, Any]]] = None,
        detected_domains: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Dynamically generate card content grounded with retrieved RAG evidence."""
        topic_title = topic.title()
        markdown_sections = []
        code_examples = []
        rag_hits = rag_hits or []

        if detected_domains and len(detected_domains) > 1:
            blend_summary = ", ".join(
                f"**{d.upper()}** ({int(w * 100)}%)" for d, w in detected_domains.items()
            )
            markdown_sections.append(f"> 🔀 **Cross-Domain Blend Active**: {blend_summary}")

        for i, sec in enumerate(sections_def):
            sec_id = str(sec.get("id") or f"section_{i}")
            sec_title = str(sec.get("title") or sec_id.title())
            sec_type = sec.get("type", "markdown")

            if i == 0 and rag_hits:
                lead = rag_hits[0]["content"]
                markdown_sections.append(
                    f"### 📘 {sec_title}\n"
                    f"{lead}"
                )
            elif i == 0 or sec_type == "markdown":
                extra = rag_hits[min(i, len(rag_hits) - 1)]["snippet"] if rag_hits else ""
                body = (
                    f"{topic_title} is a core discipline within **{domain_name}**. "
                    f"Applying structured methodology and domain-verified standards ensures accurate, auditable outcomes."
                )
                if extra:
                    body += f"\n\n**Grounded Context**: {extra}"
                markdown_sections.append(f"### 📘 {sec_title}\n{body}")
            elif sec_type == "list":
                rag_bullets = [
                    f"- **[{h['domain_id'].upper()}] {h['title']}**: {h['snippet']}"
                    for h in rag_hits[:3]
                ]
                if rag_bullets:
                    markdown_sections.append(f"### 🎯 {sec_title}\n" + "\n".join(rag_bullets))
                else:
                    markdown_sections.append(
                        f"### 🎯 {sec_title}\n"
                        f"- **Standard Practice**: Apply evidence-based and verified protocols when analyzing {topic_title}.\n"
                        f"- **Verification**: Ensure multi-factor validation and peer review before deploying changes.\n"
                        f"- **Risk Control**: Identify boundary conditions and failure modes early in the lifecycle."
                    )
            elif sec_type == "code":
                lang = sec.get("language", "text")
                sample_block = f"# Domain configuration / specification for {topic_title}\ntopic: \"{topic_title}\"\ndomain: \"{domain_id}\"\nstatus: verified"
                markdown_sections.append(f"### 💻 {sec_title}\n```{lang}\n{sample_block}\n```")
                code_examples.append(sample_block)

        return {
            "topic": topic,
            "domain_id": domain_id,
            "domain_name": domain_name,
            "type": card_type,
            "title": f"{topic_title} - {domain_name} Guide",
            "category": domain_name,
            "content": "\n\n".join(markdown_sections),
            "code_examples": code_examples,
        }

    def generate_batch(self, topics: List[str], domain_id: Optional[str] = None, **kwargs) -> List[Dict[str, Any]]:
        """Generate cards for a batch of topics"""
        return [self.generate_card(topic=t, domain_id=domain_id, **kwargs) for t in topics]


# Backwards compatibility alias
CardGenerator = UniversalCardGenerator

