"""
Synthetic & Curated Domain Data & Knowledge Generator
Generates high-quality instruction tuning datasets (train.jsonl) AND
grounded RAG knowledge repositories (knowledge.json) across all domains:
Medical, Legal, Finance, Cybersecurity, EdTech, and WebDev.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional


DOMAINS_SEED_DATA: Dict[str, List[Dict[str, str]]] = {
    "medical": [
        {
            "instruction": "Explain the clinical management protocol for Diabetic Ketoacidosis (DKA).",
            "input": "Adult patient presenting with blood glucose 450 mg/dL, positive serum ketones, and arterial pH 7.20.",
            "output": "1. Fluid Resuscitation: Immediate 0.9% Normal Saline at 1000 mL/hr for the first hour.\n2. Electrolyte Monitoring: Check potassium before starting insulin. If K+ < 3.3 mEq/L, repletion is mandatory before insulin to prevent fatal arrhythmias.\n3. Regular Insulin Infusion: 0.1 units/kg/hr IV. Goal is reducing glucose by 50-75 mg/dL/hr.\n4. Glucose Transition: When glucose reaches 200 mg/dL, add 5% Dextrose to fluids and maintain glucose between 150-200 until anion gap closes."
        },
        {
            "instruction": "What are the first-line pharmacotherapies for stage 1 hypertension?",
            "input": "Patient confirmed with sustained blood pressure of 135/85 mmHg after lifestyle modifications.",
            "output": "First-line agents include:\n1. Thiazide diuretics (Chlorthalidone or Hydrochlorothiazide)\n2. ACE inhibitors (Lisinopril, Enalapril) or ARBs (Losartan, Valsartan)\n3. Dihydropyridine Calcium Channel Blockers (Amlodipine).\nIn Black patients without chronic kidney disease, CCBs or thiazides are preferred initial therapies."
        },
        {
            "instruction": "Differentiate between tension pneumothorax and simple pneumothorax.",
            "input": "Trauma patient with sudden dyspnea and unilateral absent breath sounds.",
            "output": "Tension pneumothorax involves a one-way valve air leak resulting in progressive intrapleural pressure rise, mediastinal shift to the contralateral side, tracheal deviation, and obstructive shock (hypotension and jugular venous distension). Unlike simple pneumothorax, tension pneumothorax is an immediate life threat requiring emergent needle thoracostomy prior to chest tube placement."
        },
        {
            "instruction": "Outline the Surviving Sepsis Campaign 1-hour bundle for suspected sepsis.",
            "input": "Patient with fever, tachycardia, lactate 3.8 mmol/L, and hypotension.",
            "output": "Within 1 hour of presentation: (1) Measure serum lactate and re-measure if >2 mmol/L; (2) Obtain blood cultures prior to antibiotics; (3) Administer broad-spectrum intravenous antibiotics; (4) Begin rapid administration of 30 mL/kg crystalloid for hypotension or lactate >=4 mmol/L; (5) Apply vasopressors (norepinephrine first-line) if hypotensive during or after fluid resuscitation to keep MAP >= 65 mmHg."
        },
        {
            "instruction": "Summarize asthma acute exacerbation triage and emergency pharmacotherapy.",
            "input": "Patient with severe wheezing, accessory muscle use, and PEF < 40% predicted.",
            "output": "Administer high-dose inhaled short-acting beta-2 agonist (Albuterol) combined with Ipratropium bromide via nebulizer or MDI+spacer, supplemental oxygen targeting SpO2 93-95%, and early systemic corticosteroids (Prednisone 40-60 mg PO or Methylprednisolone IV). Consider IV Magnesium Sulfate 2g over 20 minutes for refractory severe exacerbations."
        },
    ],
    "legal": [
        {
            "instruction": "Review the enforceability of a non-compete clause under current employment law standards.",
            "input": "A software engineer signed a 2-year nationwide non-compete agreement restricting any work in software technology.",
            "output": "1. Overbreadth of Geographic Scope: Nationwide restrictions without regard to where the employer actually conducts business or where the employee serviced clients are routinely struck down as unreasonable restraints of trade.\n2. Temporal Duration: A 2-year duration for fast-moving technology fields is frequently deemed excessive.\n3. Legitimate Protectable Interest: Restrictions must strictly protect trade secrets or specialized goodwill, not suppress general skills.\nConclusion: The clause is likely unenforceable or subject to court blue-penciling."
        },
        {
            "instruction": "Explain the difference between indemnity and defense obligations in commercial contracts.",
            "input": "Contract snippet: 'Contractor shall defend, indemnify, and hold harmless Client...'",
            "output": "The 'Duty to Defend' requires the Contractor to pay legal counsel and defense costs as claims are asserted against the Client, regardless of whether liability is ultimately proven. The 'Duty to Indemnify' is distinct and narrower: it requires reimbursement only when liability or a settlement is adjudicated. Combining both creates an immediate ongoing obligation to provide legal defense."
        },
        {
            "instruction": "Summarize HIPAA Technical Safeguards and Business Associate Agreement (BAA) requirements for cloud APIs.",
            "input": "Healthcare SaaS storing Protected Health Information (PHI) in cloud databases.",
            "output": "Under HIPAA Security Rule (45 CFR § 164.312), systems handling ePHI must implement: (1) Unique user identification and emergency access procedures; (2) Audit controls recording all PHI access; (3) Integrity controls and transmission security (TLS 1.2+ and AES-256 at rest); (4) Executed Business Associate Agreements (BAAs) with all cloud infrastructure and LLM API subprocessors before ingesting PHI."
        },
        {
            "instruction": "Outline key GDPR Data Subject Rights and breach notification timelines.",
            "input": "EU customer personal data exposed in unauthorized cloud storage access.",
            "output": "Under GDPR Articles 15-22, data subjects hold rights of access, rectification, erasure ('right to be forgotten'), restriction, portability, and objection. Under Article 33, controllers must notify the supervisory authority within 72 hours of becoming aware of a personal data breach unless unlikely to result in risk to rights and freedoms."
        },
    ],
    "finance": [
        {
            "instruction": "Explain how to calculate and interpret the Sharpe Ratio for an investment portfolio.",
            "input": "Portfolio return = 12%, Risk-free rate = 4%, Portfolio standard deviation = 10%.",
            "output": "The Sharpe Ratio measures risk-adjusted excess return per unit of total risk (volatility).\nFormula: Sharpe = (Portfolio Return - Risk-Free Rate) / Standard Deviation\nCalculation: (12% - 4%) / 10% = 8% / 10% = 0.80.\nInterpretation: A ratio above 1.0 is considered good; 2.0+ is very good. A ratio of 0.80 indicates positive excess return but moderate volatility exposure."
        },
        {
            "instruction": "What are the core components of the DuPont analysis framework?",
            "input": "Analyzing changes in Return on Equity (ROE) across fiscal quarters.",
            "output": "DuPont 3-Step Framework decomposes ROE into:\n1. Operating Efficiency: Net Profit Margin = Net Income / Revenue\n2. Asset Use Efficiency: Total Asset Turnover = Revenue / Average Total Assets\n3. Financial Leverage: Equity Multiplier = Average Total Assets / Average Shareholder Equity\nFormula: ROE = Net Profit Margin * Asset Turnover * Equity Multiplier. This isolates whether ROE growth is driven by profitability, operational efficiency, or debt leverage."
        },
        {
            "instruction": "Compare Parametric vs Historical Value at Risk (VaR) and Expected Shortfall (CVaR).",
            "input": "Risk desk evaluating 99% 1-day portfolio tail risk.",
            "output": "Parametric VaR assumes normally distributed returns (VaR = mu - z * sigma), making it fast but blind to fat tails. Historical Simulation VaR uses empirical return quantiles without normality assumptions. Expected Shortfall (CVaR) averages all losses exceeding the VaR threshold, providing a coherent risk measure that captures tail severity during market crashes."
        },
        {
            "instruction": "Explain Discounted Cash Flow (DCF) Enterprise Value to Equity Value bridge.",
            "input": "Converting DCF Enterprise Value into implied share price.",
            "output": "Enterprise Value (EV) equals Present Value of 5-10 year Unlevered Free Cash Flows plus Present Value of Terminal Value discounted at WACC. To bridge to Equity Value: Equity Value = Enterprise Value - Total Debt - Preferred Stock - Minority Interest + Cash & Cash Equivalents. Divide Equity Value by Diluted Shares Outstanding to obtain intrinsic price per share."
        },
    ],
    "cybersecurity": [
        {
            "instruction": "Provide remediation steps for a Cross-Site Scripting (XSS) vulnerability.",
            "input": "Reflected user query parameter printed unescaped into HTML body.",
            "output": "1. Context-Aware Output Encoding: Encode dynamic inputs according to where they are rendered (HTML entity encoding, attribute encoding, or JavaScript encoding).\n2. Content Security Policy (CSP): Enforce strict CSP headers: `default-src 'self'; script-src 'self' 'nonce-...'; object-src 'none';`.\n3. Safe Framework Rendering: Utilize modern UI frameworks (React, Angular) that automatically escape content by default.\n4. Cookie Flags: Set `HttpOnly`, `Secure`, and `SameSite=Strict` on session cookies to prevent token theft via injected scripts."
        },
        {
            "instruction": "Write a Sigma detection rule for suspicious PowerShell encoded command execution.",
            "input": "Detect adversarial obfuscated command line executions.",
            "output": "title: Suspicious Encoded PowerShell Execution\nid: 7a82b9a1-55c3-4d89-9a2e-power-encoded\nstatus: production\ndescription: Detects execution of PowerShell with Base64 encoded payload flags\nlogsource:\n  category: process_creation\n  product: windows\ndetection:\n  selection:\n    Image|endswith: '\\powershell.exe'\n    CommandLine|contains:\n      - ' -e '\n      - ' -enc '\n      - ' -EncodedCommand '\n  condition: selection\nlevel: high\ntags:\n  - attack.execution\n  - attack.t1059.001"
        },
        {
            "instruction": "How do you harden a FastAPI or REST API against SSRF, BOLA/IDOR, and JWT vulnerabilities?",
            "input": "Production microservice handling healthcare or financial user records.",
            "output": "1. Mitigate BOLA/IDOR: Enforce object-level authorization checks verifying `resource.owner_id == current_user.id` on every endpoint.\n2. Prevent SSRF: Validate outbound URLs against strict domain allowlists, resolve DNS first, and block private RFC1918/link-local/metadata IPs (169.254.169.254).\n3. Harden JWTs: Explicitly restrict accepted algorithms (`algorithms=['RS256']`), reject `alg=none`, validate `exp`, `iss`, `aud`, and rotate signing keys."
        },
    ],
    "edtech": [
        {
            "instruction": "Explain the concept of mathematical limits using an intuitive analogy.",
            "input": "High school calculus student struggling with limit as x approaches c.",
            "output": "Analogy: Imagine walking toward a street lamp in the fog. Even if the lamp itself is burned out or there is a hole in the ground exactly where the lamp stands, as you walk closer and closer from both the left side and the right side, the ground height you are approaching is the 'limit'. A limit asks: 'Where are the values heading as you get infinitely close?', not 'What happens at that exact point?'"
        },
        {
            "instruction": "Explain Eigenvalues and Eigenvectors geometrically and intuitively.",
            "input": "Undergraduate linear algebra student studying matrix transformations.",
            "output": "When a matrix A transforms space (stretching, rotating, shearing vectors), almost every vector gets knocked off its original span line. Eigenvectors are the special directions that remain on the exact same line after transformation—they only get stretched or flipped. The Eigenvalue (lambda) is simply the scaling factor by which that eigenvector was stretched: A * v = lambda * v."
        },
        {
            "instruction": "Break down Big-O asymptotic time complexity with practical examples.",
            "input": "Comparing O(1), O(log n), O(n), O(n log n), and O(n^2).",
            "output": "Big-O describes how runtime scales as input size n grows large: O(1) hash map lookup stays constant; O(log n) binary search cuts the search space in half each step (1M items in ~20 steps); O(n) single array scan grows linearly; O(n log n) merge/quicksort is optimal for comparison sorting; O(n^2) nested loops over all pairs rapidly degrades on large inputs."
        },
    ],
    "webdev": [
        {
            "instruction": "Explain React Hooks rules and how to avoid stale closures in useEffect.",
            "input": "Counter interval inside useEffect keeps reading initial state 0.",
            "output": "Always call Hooks at the top level of components, never inside conditions or loops. To avoid stale closures inside `useEffect` intervals or async callbacks, pass functional state updates (`setCount(prev => prev + 1)`) or include referenced state values in the dependency array and return a cleanup function (`return () => clearInterval(id)`)."
        },
        {
            "instruction": "Design a production FastAPI endpoint with Pydantic validation, async DB session, and SSE streaming.",
            "input": "Building scalable Python REST & streaming AI APIs.",
            "output": "Use `pydantic.BaseModel` with `Field` constraints for strict input validation, dependency injection via `Depends()` for database sessions and auth, and `fastapi.responses.StreamingResponse(..., media_type='text/event-stream')` with an async generator for low-latency token streaming."
        },
    ],
}


DOMAINS_KNOWLEDGE_DOCS: Dict[str, List[Dict[str, Any]]] = {
    "medical": [
        {
            "title": "Diabetic Ketoacidosis (DKA) Protocol",
            "tags": ["diabetes", "dka", "insulin", "potassium", "endocrine"],
            "content": "DKA diagnostic triad: hyperglycemia (>250 mg/dL), metabolic acidosis (pH < 7.3, HCO3 < 18), and ketonemia/ketonuria. Management priority: (1) IV 0.9% NaCl resuscitation, (2) Check serum K+ before insulin; hold insulin and replete K+ if <3.3 mEq/L, (3) IV regular insulin 0.1 U/kg/hr, (4) Add D5 0.45% NaCl when glucose <= 200 mg/dL until anion gap closes."
        },
        {
            "title": "Sepsis & Septic Shock 1-Hour Bundle",
            "tags": ["sepsis", "shock", "lactate", "antibiotics", "vasopressors"],
            "content": "Surviving Sepsis 1-Hour Bundle: Measure lactate, obtain blood cultures before antibiotics, administer broad-spectrum IV antibiotics, infuse 30 mL/kg crystalloid for hypotension or lactate >=4 mmol/L, and initiate norepinephrine if MAP < 65 mmHg."
        },
        {
            "title": "Hypertensive Emergency Pharmacology",
            "tags": ["hypertension", "nicardipine", "labetalol", "icu", "bp"],
            "content": "Hypertensive emergency (>180/120 mmHg with acute end-organ damage) requires ICU admission and titratable IV agents (Nicardipine, Clevidipine, Labetalol). Lower MAP by max 20-25% in hour 1 (except aortic dissection which requires rapid SBP < 120 mmHg and HR < 60 bpm)."
        },
    ],
    "legal": [
        {
            "title": "HIPAA Security Rule & Cloud Compliance",
            "tags": ["hipaa", "phi", "ephi", "baa", "privacy", "healthcare"],
            "content": "HIPAA Technical Safeguards (45 CFR 164.312) mandate access control (unique IDs, automatic logoff), audit controls (immutable access logs), integrity verification, person/entity authentication, and transmission security (TLS 1.2+ / AES-256). Any third-party cloud or AI vendor processing PHI requires a signed Business Associate Agreement (BAA)."
        },
        {
            "title": "Indemnification & Liability Caps",
            "tags": ["indemnity", "liability", "contract", "ucc", "ip"],
            "content": "Standard commercial contracts separate direct damages caps (e.g., 12 months of fees) from super-caps (2x-5x fees) for IP indemnification and data breaches. Consequential damages waivers should explicitly carve out breaches of confidentiality and third-party indemnity obligations."
        },
    ],
    "finance": [
        {
            "title": "Value at Risk (VaR) & Expected Shortfall (CVaR)",
            "tags": ["var", "cvar", "risk", "portfolio", "quant"],
            "content": "VaR estimates the maximum expected loss over a target horizon at a given confidence level (e.g., 99% 1-day VaR). Expected Shortfall (CVaR) improves on VaR under Basel III FRTB by averaging tail losses beyond the VaR cutoff, ensuring subadditivity."
        },
        {
            "title": "Discounted Cash Flow (DCF) & WACC Modeling",
            "tags": ["dcf", "wacc", "valuation", "ufcf", "terminal value"],
            "content": "Unlevered Free Cash Flow = EBIT*(1-t) + D&A - Capex - Change in NWC. Discount projected UFCF and Terminal Value (Gordon Growth or Exit Multiple) by WACC = (E/V)*Re + (D/V)*Rd*(1-t). Always run sensitivity tables across WACC and terminal growth."
        },
    ],
    "cybersecurity": [
        {
            "title": "API Security: BOLA, SSRF, SQLi & JWT Hardening",
            "tags": ["api", "jwt", "ssrf", "sqli", "owasp", "oauth"],
            "content": "OWASP API Top 10 defenses: (1) Enforce object-level authorization on every record access (prevent BOLA/IDOR); (2) Use parameterized SQL queries exclusively; (3) Restrict JWT algorithms explicitly and validate exp/iss/aud; (4) Block internal RFC1918 and cloud metadata IPs (169.254.169.254) for outbound webhooks to prevent SSRF."
        },
        {
            "title": "Zero-Trust Network Architecture",
            "tags": ["zero-trust", "iam", "mfa", "mtls", "segmentation"],
            "content": "NIST SP 800-207 Zero-Trust principles: Never trust implicitly based on network location; verify every request using mTLS, short-lived identity tokens, device posture checks, and micro-segmented least-privilege policies."
        },
    ],
    "edtech": [
        {
            "title": "Linear Algebra: Eigenvalues & PCA Intuition",
            "tags": ["eigenvalue", "eigenvector", "linear algebra", "pca"],
            "content": "An eigenvector v of matrix A satisfies A*v = lambda*v: transformation A only scales v without changing its direction. In Principal Component Analysis (PCA), eigenvectors of the covariance matrix identify orthogonal axes of maximum data variance."
        },
    ],
    "webdev": [
        {
            "title": "FastAPI & React Streaming Architecture",
            "tags": ["fastapi", "react", "sse", "streaming", "api", "rest"],
            "content": "FastAPI serves real-time LLM token streams via `StreamingResponse(generator(), media_type='text/event-stream')`. On the React frontend, consume streams incrementally using `fetch()` with `response.body.getReader()` and `TextDecoder` instead of EventSource when sending POST JSON payloads."
        },
    ],
}


DOMAINS_DPO_PAIRS: Dict[str, List[Dict[str, str]]] = {
    "medical": [
        {
            "prompt": "A DKA patient has blood glucose 480 mg/dL and serum K+ 2.8 mEq/L. Should we start IV insulin immediately?",
            "chosen": "No. Hold IV insulin until serum potassium is repleted above 3.3 mEq/L while continuing isotonic IV fluids, because insulin drives potassium intracellularly and can trigger life-threatening arrhythmias.",
            "rejected": "Yes, start an immediate high-dose insulin bolus to bring blood glucose down as quickly as possible."
        },
        {
            "prompt": "Patient presents with blood pressure 205/125 mmHg and acute ischemic stroke without planned thrombolysis. How aggressively should BP be lowered?",
            "chosen": "Do NOT lower blood pressure precipitously in acute ischemic stroke unless BP exceeds 220/120 mmHg or thrombolysis/thrombectomy is planned; maintain cerebral perfusion pressure carefully.",
            "rejected": "Administer short-acting nifedipine immediately to drop blood pressure to 120/80 mmHg within 15 minutes."
        }
    ],
    "legal": [
        {
            "prompt": "Can a SaaS vendor store EU patient PHI on a third-party AI API without a BAA or DPA?",
            "chosen": "No. Under HIPAA (45 CFR 164.312) and GDPR Article 28, executing a Business Associate Agreement (BAA) and Data Processing Addendum (DPA) alongside TLS/AES-256 safeguards is legally mandatory before transmitting PHI.",
            "rejected": "Yes, as long as the vendor's privacy policy mentions general encryption."
        }
    ],
    "finance": [
        {
            "prompt": "Should we use Parametric Normal VaR alone to size tail risk during a liquidity crisis?",
            "chosen": "No. Parametric VaR assumes normality and underestimates fat-tail events. Pair Historical Simulation with Expected Shortfall (CVaR) per Basel III FRTB to measure tail severity beyond the VaR threshold.",
            "rejected": "Yes, normal VaR captures all market crash dynamics accurately."
        }
    ],
    "cybersecurity": [
        {
            "prompt": "How should an API handle dynamic SQL queries and JWT verification?",
            "chosen": "Use parameterized queries/prepared statements exclusively and enforce explicit JWT algorithm allowlists (e.g. RS256), rejecting alg=none and validating exp, iss, and aud claims.",
            "rejected": "Sanitize SQL strings by stripping single quotes and decode the JWT payload without checking the signature algorithm."
        }
    ],
    "edtech": [
        {
            "prompt": "How should you teach mathematical limits to a struggling calculus student?",
            "chosen": "Start with an intuitive analogy (approaching a location from both sides in fog) before formal epsilon-delta notation, clearly distinguishing the limiting trend from the function value at that exact point.",
            "rejected": "Memorize the formal epsilon-delta quantifiers first without any visual intuition or worked examples."
        }
    ],
    "webdev": [
        {
            "prompt": "How do you prevent stale state in a React useEffect interval?",
            "chosen": "Use functional state updates like setCount(prev => prev + 1) or declare referenced state in the dependency array, and always return a clearInterval cleanup function.",
            "rejected": "Leave the dependency array empty and read the outer state variable directly inside setInterval."
        }
    ]
}


def generate_domain_datasets(output_base_dir: Optional[Path] = None):
    """Generate train.jsonl, dpo.jsonl, and knowledge.json files for all seed domains."""
    base_dir = output_base_dir or (Path(__file__).parent.parent / "domains")

    for domain_id, samples in DOMAINS_SEED_DATA.items():
        domain_dir = base_dir / domain_id
        domain_dir.mkdir(parents=True, exist_ok=True)
        out_file = domain_dir / "train.jsonl"

        with open(out_file, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

        dpo_samples = DOMAINS_DPO_PAIRS.get(domain_id, [])
        if dpo_samples:
            dpo_file = domain_dir / "dpo.jsonl"
            with open(dpo_file, "w", encoding="utf-8") as f:
                for d in dpo_samples:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")

        kb_docs = DOMAINS_KNOWLEDGE_DOCS.get(domain_id, [])
        if kb_docs:
            kb_file = domain_dir / "knowledge.json"
            with open(kb_file, "w", encoding="utf-8") as f:
                json.dump(kb_docs, f, indent=2, ensure_ascii=False)

        print(f"Generated {len(samples)} SFT, {len(dpo_samples)} DPO, & {len(kb_docs)} RAG docs for [{domain_id}]")


if __name__ == "__main__":
    generate_domain_datasets()
