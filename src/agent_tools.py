"""
Agentic Tool-Use & Deterministic Domain Verification Engine
Upgrade F (Priority 3) from upgrade.md:
- Finance Sandbox: DCF, WACC, Sharpe Ratio, Parametric/Historical VaR, AST-checked math evaluator
- Medical Calculators & Interaction Checks: CKD-EPI eGFR, Anion Gap, MAP, Contraindication Lookup
- WebDev / Cybersecurity Verifiers: Python AST syntax check, JSON/YAML Sigma rule linting, OWASP checklist
"""

import ast
import json
import math
import operator
import re
from statistics import mean, stdev
import textwrap
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml


# ==========================================
# Safe AST Math Sandbox (zero eval/exec)
# ==========================================

_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "pow": pow,
}


def safe_eval_math(expression: str) -> float:
    """Evaluate a pure mathematical Python expression using an AST whitelist."""
    tree = ast.parse(expression.strip(), mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
            return _SAFE_UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent exceeds safe limit.")
            return _SAFE_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.List):
            return [_eval(elt) for elt in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(_eval(elt) for elt in node.elts)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn_name = node.func.id
            if fn_name not in _SAFE_FUNCS or node.keywords:
                raise ValueError(f"Unsupported function call: {fn_name}")
            args = [_eval(a) for a in node.args]
            return _SAFE_FUNCS[fn_name](*args)
        raise ValueError(f"Disallowed AST expression node: {type(node).__name__}")

    result = _eval(tree)
    if isinstance(result, (list, tuple)):
        raise ValueError("Expression must evaluate to a scalar number.")
    return float(result)


# ==========================================
# 1. Finance Deterministic Calculators
# ==========================================

def calculate_dcf(
    cash_flows: Sequence[float],
    discount_rate: float,
    terminal_growth: float = 0.02,
    net_debt: float = 0.0,
) -> Dict[str, Any]:
    """Discounted Cash Flow valuation using explicit FCFs + Gordon Growth Terminal Value."""
    flows = [float(x) for x in cash_flows]
    if not flows:
        raise ValueError("cash_flows must contain at least one period.")
    r = float(discount_rate)
    g = float(terminal_growth)
    if r <= g:
        raise ValueError("discount_rate (WACC) must strictly exceed terminal_growth.")

    pv_flows = [cf / ((1.0 + r) ** t) for t, cf in enumerate(flows, start=1)]
    terminal_value = flows[-1] * (1.0 + g) / (r - g)
    pv_terminal = terminal_value / ((1.0 + r) ** len(flows))
    enterprise_value = sum(pv_flows) + pv_terminal
    equity_value = enterprise_value - float(net_debt)

    return {
        "discount_rate": round(r, 6),
        "terminal_growth": round(g, 6),
        "pv_explicit_cash_flows": round(sum(pv_flows), 2),
        "terminal_value": round(terminal_value, 2),
        "pv_terminal_value": round(pv_terminal, 2),
        "enterprise_value": round(enterprise_value, 2),
        "equity_value": round(equity_value, 2),
    }


def calculate_wacc(
    equity_value: float,
    debt_value: float,
    cost_of_equity: float,
    cost_of_debt: float,
    tax_rate: float = 0.21,
) -> Dict[str, Any]:
    """Compute Weighted Average Cost of Capital (WACC)."""
    e = float(equity_value)
    d = float(debt_value)
    v = e + d
    if v <= 0:
        raise ValueError("Total capital (equity + debt) must be positive.")
    ke = float(cost_of_equity)
    kd = float(cost_of_debt)
    t = float(tax_rate)

    wacc_val = (e / v) * ke + (d / v) * kd * (1.0 - t)
    return {
        "equity_weight": round(e / v, 4),
        "debt_weight": round(d / v, 4),
        "after_tax_cost_of_debt": round(kd * (1.0 - t), 6),
        "wacc": round(wacc_val, 6),
        "wacc_pct": round(wacc_val * 100.0, 3),
    }


def calculate_sharpe_ratio(
    portfolio_return: Optional[float] = None,
    risk_free_rate: float = 0.04,
    volatility: Optional[float] = None,
    returns: Optional[Sequence[float]] = None,
    periods_per_year: int = 252,
) -> Dict[str, Any]:
    """Compute annualized Sharpe Ratio from summary stats or periodic return series."""
    rf = float(risk_free_rate)
    if returns is not None and len(returns) >= 2:
        r_list = [float(x) for x in returns]
        ann_return = mean(r_list) * periods_per_year
        ann_vol = stdev(r_list) * math.sqrt(periods_per_year)
    else:
        if portfolio_return is None or volatility is None:
            raise ValueError("Provide either returns sequence or portfolio_return & volatility.")
        ann_return = float(portfolio_return)
        ann_vol = float(volatility)

    if ann_vol <= 0:
        raise ValueError("Volatility must be strictly positive.")
    sharpe = (ann_return - rf) / ann_vol
    return {
        "annualized_return": round(ann_return, 6),
        "risk_free_rate": round(rf, 6),
        "annualized_volatility": round(ann_vol, 6),
        "sharpe_ratio": round(sharpe, 4),
    }


def calculate_var(
    portfolio_value: float,
    mean_return: float = 0.0,
    volatility: float = 0.02,
    confidence: float = 0.95,
    horizon_days: int = 1,
    returns: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Compute Parametric Normal VaR (and Historical VaR when returns are given)."""
    val = float(portfolio_value)
    if val <= 0 or volatility < 0 or horizon_days < 1:
        raise ValueError("Invalid portfolio_value, volatility, or horizon_days.")

    # High-precision Z scores for standard confidence intervals (with erf inverse approximation fallback)
    z_table = {0.90: 1.28155, 0.95: 1.64485, 0.975: 1.95996, 0.99: 2.32635}
    conf = float(confidence)
    if conf in z_table:
        z = z_table[conf]
    else:
        # Bisection over normal CDF 0.5*(1 + erf(z/sqrt(2))) == conf
        lo, hi = -5.0, 5.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
            if cdf < conf:
                lo = mid
            else:
                hi = mid
        z = 0.5 * (lo + hi)

    scaled_mean = float(mean_return) * horizon_days
    scaled_vol = float(volatility) * math.sqrt(horizon_days)
    var_pct = max(0.0, z * scaled_vol - scaled_mean)
    var_amount = val * var_pct

    out: Dict[str, Any] = {
        "portfolio_value": round(val, 2),
        "confidence": conf,
        "horizon_days": int(horizon_days),
        "z_score": round(z, 5),
        "parametric_var_pct": round(var_pct * 100.0, 4),
        "parametric_var_amount": round(var_amount, 2),
    }

    if returns is not None and len(returns) >= 2:
        sorted_r = sorted(float(x) for x in returns)
        q_idx = max(0, min(len(sorted_r) - 1, int((1.0 - conf) * len(sorted_r))))
        hist_loss_pct = max(0.0, -sorted_r[q_idx]) * math.sqrt(horizon_days)
        out["historical_var_pct"] = round(hist_loss_pct * 100.0, 4)
        out["historical_var_amount"] = round(val * hist_loss_pct, 2)

    return out


# ==========================================
# 2. Medical Calculators & Contraindications
# ==========================================

def calculate_egfr(creatinine_mg_dl: float, age: float, sex: str = "female") -> Dict[str, Any]:
    """Race-free CKD-EPI 2021 eGFR equation (mL/min/1.73 m^2)."""
    scr = float(creatinine_mg_dl)
    age_val = float(age)
    if scr <= 0 or age_val <= 0:
        raise ValueError("Creatinine and age must be positive numbers.")

    is_female = sex.strip().lower().startswith("f")
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    sex_factor = 1.012 if is_female else 1.0

    ratio = scr / kappa
    egfr = 142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** age_val) * sex_factor

    if egfr >= 90:
        stage = "G1 (Normal or high)"
    elif egfr >= 60:
        stage = "G2 (Mildly decreased)"
    elif egfr >= 45:
        stage = "G3a (Mild to moderately decreased)"
    elif egfr >= 30:
        stage = "G3b (Moderate to severely decreased)"
    elif egfr >= 15:
        stage = "G4 (Severely decreased)"
    else:
        stage = "G5 (Kidney failure)"

    return {
        "equation": "CKD-EPI 2021 (race-free)",
        "creatinine_mg_dl": scr,
        "age": age_val,
        "sex": "female" if is_female else "male",
        "egfr_ml_min_1_73m2": round(egfr, 2),
        "ckd_stage": stage,
    }


def calculate_anion_gap(
    sodium: float,
    chloride: float,
    bicarbonate: float,
    albumin_g_dl: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute serum Anion Gap (and optional Figge albumin-corrected Anion Gap)."""
    na, cl, hco3 = float(sodium), float(chloride), float(bicarbonate)
    ag = na - (cl + hco3)
    res: Dict[str, Any] = {
        "sodium": na,
        "chloride": cl,
        "bicarbonate": hco3,
        "anion_gap_meq_l": round(ag, 2),
    }
    effective_ag = ag
    if albumin_g_dl is not None:
        alb = float(albumin_g_dl)
        corrected = ag + 2.5 * (4.0 - alb)
        res["albumin_g_dl"] = alb
        res["corrected_anion_gap_meq_l"] = round(corrected, 2)
        effective_ag = corrected

    res["interpretation"] = (
        "High Anion Gap Metabolic Acidosis (HAGMA; evaluate MUDPILES)"
        if effective_ag > 12.0
        else ("Low Anion Gap (< 4 mEq/L)" if effective_ag < 4.0 else "Normal Anion Gap (4-12 mEq/L)")
    )
    return res


def calculate_map(sbp: float, dbp: float) -> Dict[str, Any]:
    """Compute Mean Arterial Pressure: MAP = (SBP + 2 * DBP) / 3."""
    s, d = float(sbp), float(dbp)
    if s <= 0 or d <= 0:
        raise ValueError("Systolic and diastolic blood pressures must be positive.")
    map_val = (s + 2.0 * d) / 3.0
    if map_val < 65.0:
        status = "Hypotensive (< 65 mmHg; inadequate end-organ perfusion risk)"
    elif map_val > 100.0:
        status = "Elevated (> 100 mmHg)"
    else:
        status = "Normotensive target range (65-100 mmHg)"
    return {
        "sbp_mmhg": s,
        "dbp_mmhg": d,
        "map_mmhg": round(map_val, 2),
        "interpretation": status,
    }


DRUG_INTERACTION_RULES: Tuple[Dict[str, Any], ...] = (
    {
        "pair": ({"warfarin", "coumadin"}, {"aspirin", "ibuprofen", "naproxen", "nsaid", "nsaids", "ketorolac"}),
        "severity": "MAJOR",
        "effect": "Significantly elevated GI and intracranial hemorrhage risk via additive antiplatelet + anticoagulant activity.",
        "action": "Avoid concurrent NSAID/aspirin unless specifically indicated; monitor INR closely and add PPI gastroprotection.",
    },
    {
        "pair": ({"sildenafil", "tadalafil", "vardenafil"}, {"nitroglycerin", "isosorbide", "nitrate", "nitrates"}),
        "severity": "CONTRAINDICATED",
        "effect": "Life-threatening refractory hypotension due to synergistic cGMP vasodilation.",
        "action": "Strictly contraindicated; withhold nitrates >= 24-48h after PDE5 inhibitor exposure.",
    },
    {
        "pair": ({"metformin"}, {"iodinated contrast", "iv contrast", "egfr < 30", "severe renal impairment", "lactic acidosis"}),
        "severity": "CONTRAINDICATED",
        "effect": "Risk of metformin-associated lactic acidosis (MALA) when renal clearance is acutely impaired.",
        "action": "Hold metformin at/after iodinated contrast or discontinue if eGFR < 30 mL/min/1.73m2.",
    },
    {
        "pair": ({"lisinopril", "enalapril", "ramipril", "losartan", "valsartan", "ace inhibitor"}, {"spironolactone", "eplerenone", "potassium", "amiloride"}),
        "severity": "MAJOR",
        "effect": "Additive hyperkalemia risk due to dual RAAS suppression and potassium retention.",
        "action": "Monitor serum potassium and creatinine frequently; avoid routine potassium supplementation.",
    },
    {
        "pair": ({"phenelzine", "tranylcypromine", "selegiline", "linezolid", "maoi"}, {"fluoxetine", "sertraline", "escitalopram", "venlafaxine", "ssri", "tramadol"}),
        "severity": "CONTRAINDICATED",
        "effect": "High risk of severe Serotonin Syndrome (hyperthermia, clonus, autonomic instability).",
        "action": "Strictly contraindicated; maintain mandatory >= 14-day washout (5 weeks for fluoxetine).",
    },
    {
        "pair": ({"metoprolol", "atenolol", "carvedilol", "propranolol", "beta-blocker"}, {"verapamil", "diltiazem"}),
        "severity": "MAJOR",
        "effect": "Synergistic AV nodal blockade risking severe bradycardia, heart block, and cardiogenic depression.",
        "action": "Avoid IV/oral combination in conduction disease or reduced EF; monitor ECG & heart rate.",
    },
    {
        "pair": ({"simvastatin", "atorvastatin", "lovastatin"}, {"clarithromycin", "erythromycin", "itraconazole", "ritonavir"}),
        "severity": "CONTRAINDICATED",
        "effect": "CYP3A4 inhibition markedly increases statin exposure, risking rhabdomyolysis and myopathy.",
        "action": "Hold CYP3A4-metabolized statin during macrolide course or switch to azithromycin/pravastatin.",
    },
)


def check_drug_interactions(medications_or_text: Any) -> Dict[str, Any]:
    """Deterministic lookup of drug-drug interactions and clinical contraindications."""
    if isinstance(medications_or_text, (list, tuple)):
        text = " ".join(str(x) for x in medications_or_text).lower()
    else:
        text = str(medications_or_text).lower()

    findings = []
    for rule in DRUG_INTERACTION_RULES:
        group_a, group_b = rule["pair"]
        hits_a = sorted(term for term in group_a if term in text)
        hits_b = sorted(term for term in group_b if term in text)
        if hits_a and hits_b:
            findings.append({
                "agents": f"{hits_a[0]} + {hits_b[0]}",
                "severity": rule["severity"],
                "effect": rule["effect"],
                "recommendation": rule["action"],
            })

    return {
        "interaction_count": len(findings),
        "has_contraindication": any(f["severity"] == "CONTRAINDICATED" for f in findings),
        "findings": findings,
    }


# ==========================================
# 3. WebDev / Cybersecurity Verifiers
# ==========================================

def _extract_code_blocks(text: str) -> List[Tuple[str, str]]:
    """Extract (lang, code) pairs from markdown fenced code blocks."""
    pattern = re.compile(r"```([a-zA-Z0-9_-]*)\s*\n(.*?)```", re.DOTALL)
    return [(m.group(1).strip().lower(), m.group(2).strip()) for m in pattern.finditer(text)]


def verify_code_syntax(text: str) -> Dict[str, Any]:
    """Validate Python AST syntax, JSON structure, and YAML syntax across snippets."""
    blocks = _extract_code_blocks(text)
    stripped = text.strip()
    if not blocks:
        if stripped.startswith("{") or stripped.startswith("["):
            blocks = [("json", stripped)]
        elif any(k in stripped for k in ("def ", "import ", "class ", "async def ")):
            blocks = [("python", stripped)]
        elif "detection:" in stripped and ("title:" in stripped or "logsource:" in stripped):
            blocks = [("yaml", stripped)]

    checks = []
    overall_valid = True
    for lang, code in blocks:
        if lang in ("py", "python", ""):
            try:
                tree = ast.parse(code)
                unsafe_calls = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                            unsafe_calls.append(node.func.id)
                        elif isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen"):
                            unsafe_calls.append(node.func.attr)
                checks.append({
                    "language": "python",
                    "valid": True,
                    "unsafe_calls": sorted(set(unsafe_calls)),
                })
            except SyntaxError as exc:
                # Only treat unlabeled blocks as syntax failures if clearly intended as Python
                if lang in ("py", "python"):
                    overall_valid = False
                    checks.append({
                        "language": "python",
                        "valid": False,
                        "error": f"Line {exc.lineno}: {exc.msg}",
                    })
        elif lang == "json":
            try:
                json.loads(code)
                checks.append({"language": "json", "valid": True})
            except json.JSONDecodeError as exc:
                overall_valid = False
                checks.append({"language": "json", "valid": False, "error": str(exc)})
        elif lang in ("yaml", "yml", "sigma"):
            try:
                parsed = yaml.safe_load(code)
                checks.append({"language": "yaml", "valid": parsed is not None})
            except yaml.YAMLError as exc:
                overall_valid = False
                checks.append({"language": "yaml", "valid": False, "error": str(exc)})

    return {
        "blocks_checked": len(checks),
        "all_valid": overall_valid,
        "checks": checks,
    }


def lint_sigma_rule(rule_source: Any) -> Dict[str, Any]:
    """Lint a YAML Sigma detection rule against Sigma specification structure & semantics."""
    if isinstance(rule_source, dict):
        doc = rule_source
    else:
        raw = str(rule_source)
        blocks = _extract_code_blocks(raw)
        yaml_blocks = [code for lang, code in blocks if lang in ("yaml", "yml", "sigma", "")]
        candidate = textwrap.dedent(yaml_blocks[0] if yaml_blocks else raw).strip()
        try:
            doc = yaml.safe_load(candidate)
        except yaml.YAMLError as exc:
            return {"valid": False, "errors": [f"YAML parse error: {exc}"], "warnings": []}

    if not isinstance(doc, dict):
        return {"valid": False, "errors": ["Sigma rule must parse as a YAML mapping/object."], "warnings": []}

    errors: List[str] = []
    warnings: List[str] = []

    for req_field in ("title", "logsource", "detection"):
        if req_field not in doc or not doc[req_field]:
            errors.append(f"Missing required Sigma field: '{req_field}'.")

    detection = doc.get("detection")
    if isinstance(detection, dict):
        if "condition" not in detection:
            errors.append("Sigma 'detection' block missing 'condition'.")
        else:
            cond = str(detection["condition"])
            sel_keys = {k for k in detection.keys() if k != "condition"}
            cond_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_*]*", cond))
            reserved = {"and", "or", "not", "all", "of", "them", "1"}
            for tok in cond_tokens - reserved:
                if "*" not in tok and tok not in sel_keys:
                    errors.append(f"Condition references undefined detection selector '{tok}'.")
    elif "detection" in doc:
        errors.append("Sigma 'detection' must be a mapping.")

    level = str(doc.get("level", "")).lower()
    valid_levels = {"informational", "low", "medium", "high", "critical"}
    if not level:
        warnings.append("Recommended field 'level' is missing (defaulting to medium).")
    elif level not in valid_levels:
        errors.append(f"Invalid Sigma severity level '{level}'. Expected one of {sorted(valid_levels)}.")

    if "status" not in doc:
        warnings.append("Recommended field 'status' is missing (e.g. experimental, test, stable).")

    return {
        "valid": len(errors) == 0,
        "title": doc.get("title"),
        "level": level or None,
        "errors": errors,
        "warnings": warnings,
    }


def verify_owasp_checklist(text: str) -> Dict[str, Any]:
    """Scan code or architectural snippets against OWASP Top-10 security controls."""
    findings = []

    # A03 Injection (SQL concatenation / f-strings / innerHTML)
    sqli_pat = re.compile(r"(SELECT|INSERT|UPDATE|DELETE)\b[^\n]*(%s|\{\w*\}|\+\s*\w+|\.format\()", re.IGNORECASE)
    if sqli_pat.search(text) or "dangerouslySetInnerHTML" in text or ".innerHTML" in text:
        findings.append({
            "owasp_id": "A03:2021-Injection",
            "status": "fail",
            "detail": "Potential SQL string interpolation/concatenation or unsafe DOM HTML injection detected.",
        })

    # A02 Cryptographic Failures (weak hashes or hardcoded secrets)
    if re.search(r"\b(md5|sha1)\s*\(|(SECRET_KEY|API_KEY|PASSWORD)\s*=\s*['\"][^'\"]{4,}['\"]", text, re.IGNORECASE):
        findings.append({
            "owasp_id": "A02:2021-Cryptographic Failures",
            "status": "fail",
            "detail": "Weak hash primitive (MD5/SHA1) or hardcoded credential literal detected.",
        })

    # A01 Broken Access Control (wildcard CORS with credentials or verify=False)
    if "verify=False" in text or ("allow_origins=['*']" in text.replace('"', "'") and "allow_credentials=True" in text):
        findings.append({
            "owasp_id": "A01:2021-Broken Access Control",
            "status": "fail",
            "detail": "TLS certificate verification disabled (verify=False) or wildcard CORS with credentials enabled.",
        })

    # A05 Security Misconfiguration (debug=True or shell=True)
    if "debug=True" in text or "shell=True" in text:
        findings.append({
            "owasp_id": "A05:2021-Security Misconfiguration",
            "status": "warning",
            "detail": "Production hazard: 'debug=True' or subprocess 'shell=True' detected.",
        })

    has_fail = any(f["status"] == "fail" for f in findings)
    return {
        "passed": not has_fail and len(findings) == 0,
        "has_critical_findings": has_fail,
        "findings_count": len(findings),
        "findings": findings,
    }


# ==========================================
# 4. Unified Agent Tool Dispatcher
# ==========================================

class DomainToolAgent:
    """Routes domain queries & responses through deterministic calculators and verifiers."""

    TOOL_REGISTRY = {
        "finance.dcf": ("Discounted Cash Flow valuation", calculate_dcf),
        "finance.wacc": ("Weighted Average Cost of Capital", calculate_wacc),
        "finance.sharpe": ("Annualized Sharpe Ratio", calculate_sharpe_ratio),
        "finance.var": ("Parametric & Historical Value at Risk", calculate_var),
        "finance.eval_math": ("Safe AST Math Expression Evaluator", safe_eval_math),
        "medical.egfr": ("CKD-EPI 2021 Race-Free eGFR", calculate_egfr),
        "medical.anion_gap": ("Serum Anion Gap & Albumin Correction", calculate_anion_gap),
        "medical.map": ("Mean Arterial Pressure (MAP)", calculate_map),
        "medical.drug_interactions": ("Drug-Drug Contraindication & Interaction Check", check_drug_interactions),
        "verifier.code_syntax": ("Python AST / JSON / YAML Syntax Validator", verify_code_syntax),
        "verifier.sigma_lint": ("YAML Sigma Detection Rule Linter", lint_sigma_rule),
        "verifier.owasp": ("OWASP Top-10 Checklist Verifier", verify_owasp_checklist),
    }

    def list_tools(self) -> List[Dict[str, str]]:
        return [{"name": k, "description": desc} for k, (desc, _) in self.TOOL_REGISTRY.items()]

    def execute_tool(self, tool_name: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if tool_name not in self.TOOL_REGISTRY:
            raise ValueError(f"Unknown tool '{tool_name}'. Available: {list(self.TOOL_REGISTRY.keys())}")
        desc, fn = self.TOOL_REGISTRY[tool_name]
        kwargs = dict(params or {})
        if tool_name == "finance.eval_math":
            res = {"expression": kwargs.get("expression", ""), "value": fn(kwargs["expression"])}
        elif tool_name == "medical.drug_interactions":
            res = fn(kwargs.get("medications") or kwargs.get("text", ""))
        elif tool_name == "verifier.code_syntax":
            res = fn(kwargs.get("code") or kwargs.get("text", ""))
        elif tool_name == "verifier.sigma_lint":
            res = fn(kwargs.get("rule") or kwargs.get("text", ""))
        elif tool_name == "verifier.owasp":
            res = fn(kwargs.get("code") or kwargs.get("text", ""))
        else:
            res = fn(**kwargs)
        return {
            "tool": tool_name,
            "description": desc,
            "status": "verified",
            "result": res,
        }

    def _detect_and_run_medical(self, prompt: str) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        low = prompt.lower()

        # eGFR detector
        if "egfr" in low or "creatinine" in low:
            scr_m = re.search(r"(?:creatinine|scr)\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)", low)
            age_m = re.search(r"(?:age\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?))|(\d+(?:\.\d+)?)\s*(?:yo|y/o|year[- ]old)", low)
            if scr_m and age_m:
                age_val = float(age_m.group(1) or age_m.group(2))
                sex = "male" if re.search(r"\b(male|man)\b", low) and "female" not in low else "female"
                res = calculate_egfr(float(scr_m.group(1)), age_val, sex=sex)
                results.append({
                    "tool": "medical.egfr",
                    "domain": "medical",
                    "status": "verified",
                    "summary": f"eGFR = {res['egfr_ml_min_1_73m2']} mL/min/1.73m² ({res['ckd_stage']})",
                    "data": res,
                })

        # Anion Gap detector
        if "anion gap" in low or ("na" in low and "hco3" in low):
            na_m = re.search(r"\bna\s*[:=]?\s*(\d+(?:\.\d+)?)", low)
            cl_m = re.search(r"\bcl\s*[:=]?\s*(\d+(?:\.\d+)?)", low)
            hco3_m = re.search(r"\bhco3\s*[:=]?\s*(\d+(?:\.\d+)?)", low)
            if na_m and cl_m and hco3_m:
                alb_m = re.search(r"\balbumin\s*[:=]?\s*(\d+(?:\.\d+)?)", low)
                alb = float(alb_m.group(1)) if alb_m else None
                res = calculate_anion_gap(float(na_m.group(1)), float(cl_m.group(1)), float(hco3_m.group(1)), alb)
                results.append({
                    "tool": "medical.anion_gap",
                    "domain": "medical",
                    "status": "warning" if "HAGMA" in res["interpretation"] else "verified",
                    "summary": f"Anion Gap = {res['anion_gap_meq_l']} mEq/L ({res['interpretation']})",
                    "data": res,
                })

        # MAP detector
        if "map" in low or "mean arterial" in low or re.search(r"\bbp\b|\bblood pressure\b", low):
            bp_m = re.search(r"(\d{2,3})\s*/\s*(\d{2,3})", low)
            if bp_m:
                res = calculate_map(float(bp_m.group(1)), float(bp_m.group(2)))
                results.append({
                    "tool": "medical.map",
                    "domain": "medical",
                    "status": "warning" if res["map_mmhg"] < 65.0 else "verified",
                    "summary": f"MAP = {res['map_mmhg']} mmHg ({res['interpretation']})",
                    "data": res,
                })

        # Drug interaction lookup
        ix = check_drug_interactions(prompt)
        if ix["interaction_count"] > 0:
            summary = "; ".join(f"{f['agents']} [{f['severity']}]" for f in ix["findings"])
            results.append({
                "tool": "medical.drug_interactions",
                "domain": "medical",
                "status": "warning" if ix["has_contraindication"] else "verified",
                "summary": f"{ix['interaction_count']} interaction(s): {summary}",
                "data": ix,
            })

        return results

    @staticmethod
    def _parse_rate(val_str: str, had_pct: bool) -> float:
        val = float(val_str)
        return val / 100.0 if (had_pct or val > 1.0) else val

    def _detect_and_run_finance(self, prompt: str) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        low = prompt.lower()

        if "wacc" in low:
            e_m = re.search(r"equity\s*(?:value)?\s*[:=]?\s*\$?(\d+(?:\.\d+)?)", low)
            d_m = re.search(r"debt\s*(?:value)?\s*[:=]?\s*\$?(\d+(?:\.\d+)?)", low)
            ke_m = re.search(r"cost of equity\s*[:=]?\s*(\d+(?:\.\d+)?)(%)?", low)
            kd_m = re.search(r"cost of debt\s*[:=]?\s*(\d+(?:\.\d+)?)(%)?", low)
            if e_m and d_m and ke_m and kd_m:
                tx_m = re.search(r"tax(?:\s*rate)?\s*[:=]?\s*(\d+(?:\.\d+)?)(%)?", low)
                tax = self._parse_rate(tx_m.group(1), bool(tx_m.group(2))) if tx_m else 0.21
                res = calculate_wacc(
                    float(e_m.group(1)),
                    float(d_m.group(1)),
                    self._parse_rate(ke_m.group(1), bool(ke_m.group(2))),
                    self._parse_rate(kd_m.group(1), bool(kd_m.group(2))),
                    tax_rate=tax,
                )
                results.append({
                    "tool": "finance.wacc",
                    "domain": "finance",
                    "status": "verified",
                    "summary": f"WACC = {res['wacc_pct']}%",
                    "data": res,
                })

        if "sharpe" in low:
            r_m = re.search(r"(?:portfolio\s*)?return\s*[:=]?\s*(\d+(?:\.\d+)?)(%)?", low)
            rf_m = re.search(r"risk[- ]free\s*(?:rate)?\s*[:=]?\s*(\d+(?:\.\d+)?)(%)?", low)
            v_m = re.search(r"(?:volatility|std)\s*[:=]?\s*(\d+(?:\.\d+)?)(%)?", low)
            if r_m and v_m:
                rf = self._parse_rate(rf_m.group(1), bool(rf_m.group(2))) if rf_m else 0.04
                res = calculate_sharpe_ratio(
                    portfolio_return=self._parse_rate(r_m.group(1), bool(r_m.group(2))),
                    risk_free_rate=rf,
                    volatility=self._parse_rate(v_m.group(1), bool(v_m.group(2))),
                )
                results.append({
                    "tool": "finance.sharpe",
                    "domain": "finance",
                    "status": "verified",
                    "summary": f"Sharpe Ratio = {res['sharpe_ratio']}",
                    "data": res,
                })

        if "var" in re.findall(r"\bvar\b", low) or "value at risk" in low:
            pv_m = re.search(r"(?:portfolio|value)\s*(?:of|is|=|:)?\s*\$?(\d+(?:\.\d+)?)", low)
            v_m = re.search(r"volatility\s*(?:of|is|=|:)?\s*(\d+(?:\.\d+)?)(%)?", low)
            if pv_m and v_m:
                c_m = re.search(r"(\d{2}(?:\.\d+)?)\s*%\s*conf", low)
                conf = float(c_m.group(1)) / 100.0 if c_m else 0.95
                vol = float(v_m.group(1)) / 100.0 if v_m.group(2) else float(v_m.group(1))
                res = calculate_var(float(pv_m.group(1)), volatility=vol, confidence=conf)
                results.append({
                    "tool": "finance.var",
                    "domain": "finance",
                    "status": "verified",
                    "summary": f"{int(conf*100)}% VaR = ${res['parametric_var_amount']} ({res['parametric_var_pct']}%)",
                    "data": res,
                })

        return results

    def _detect_and_run_verifiers(self, prompt: str, response_text: str) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        combined = f"{prompt}\n{response_text}".strip()

        syn = verify_code_syntax(combined)
        if syn["blocks_checked"] > 0:
            results.append({
                "tool": "verifier.code_syntax",
                "domain": "webdev",
                "status": "verified" if syn["all_valid"] else "warning",
                "summary": f"Checked {syn['blocks_checked']} code/config block(s): {'all syntax valid' if syn['all_valid'] else 'syntax issue found'}",
                "data": syn,
            })

        if "logsource:" in combined and "detection:" in combined:
            sig = lint_sigma_rule(combined)
            results.append({
                "tool": "verifier.sigma_lint",
                "domain": "cybersecurity",
                "status": "verified" if sig["valid"] else "warning",
                "summary": "Sigma rule valid" if sig["valid"] else f"Sigma errors: {'; '.join(sig['errors'])}",
                "data": sig,
            })

        owasp = verify_owasp_checklist(combined)
        if owasp["findings_count"] > 0:
            results.append({
                "tool": "verifier.owasp",
                "domain": "cybersecurity",
                "status": "warning",
                "summary": f"OWASP found {owasp['findings_count']} issue(s): {owasp['findings'][0]['owasp_id']}",
                "data": owasp,
            })

        return results

    def verify_and_enrich(
        self,
        prompt: str,
        response_text: str = "",
        primary_domain: str = "webdev",
        detected_domains: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        """Run relevant deterministic domain calculators and code/security verifiers."""
        all_results: List[Dict[str, Any]] = []
        all_results.extend(self._detect_and_run_medical(prompt))
        all_results.extend(self._detect_and_run_finance(prompt))
        all_results.extend(self._detect_and_run_verifiers(prompt, response_text))
        return all_results

    @staticmethod
    def format_markdown_section(tool_results: List[Dict[str, Any]]) -> str:
        """Render tool results as a readable Markdown block for grounded hybrid output."""
        if not tool_results:
            return ""
        lines = ["\n\n### 🛠️ Deterministic Tool Execution & Verification"]
        for item in tool_results:
            badge = "✅" if item["status"] == "verified" else "⚠️"
            lines.append(f"- {badge} **`{item['tool']}`**: {item['summary']}")
        return "\n".join(lines)
