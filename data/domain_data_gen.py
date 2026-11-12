"""
Synthetic & Curated Domain Data Generator
Generates high-quality instruction tuning datasets (SFT format) for any domain:
Medical, Legal, Finance, Cybersecurity, EdTech, and WebDev.
"""

import json
from pathlib import Path
from typing import List, Dict, Any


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
        }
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
        }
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
        }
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
        }
    ],
    "edtech": [
        {
            "instruction": "Explain the concept of mathematical limits using an intuitive analogy.",
            "input": "High school calculus student struggling with limit as x approaches c.",
            "output": "Analogy: Imagine walking toward a street lamp in the fog. Even if the lamp itself is burned out or there is a hole in the ground exactly where the lamp stands, as you walk closer and closer from both the left side and the right side, the ground height you are approaching is the 'limit'. A limit asks: 'Where are the values heading as you get infinitely close?', not 'What happens at that exact point?'"
        }
    ]
}


def generate_domain_datasets(output_base_dir: Optional[Path] = None):
    """Generate sample train.jsonl files for each domain"""
    base_dir = output_base_dir or (Path(__file__).parent.parent / "domains")
    
    for domain_id, samples in DOMAINS_SEED_DATA.items():
        domain_dir = base_dir / domain_id
        domain_dir.mkdir(parents=True, exist_ok=True)
        out_file = domain_dir / "train.jsonl"
        
        with open(out_file, 'w', encoding='utf-8') as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
                
        print(f"Generated {len(samples)} instruction samples for [{domain_id}] -> {out_file}")


if __name__ == "__main__":
    generate_domain_datasets()

