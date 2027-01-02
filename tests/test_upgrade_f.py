"""
Unit & Integration Tests for Upgrade F (Priority 3):
- Finance Sandbox: DCF, WACC, Sharpe Ratio, Parametric/Historical VaR, AST math sandbox
- Medical Calculators & Interaction Checks: CKD-EPI eGFR, Anion Gap, MAP, Contraindications
- WebDev / Cybersecurity Verifiers: AST syntax check, Sigma YAML rule linter, OWASP checklist
- InferenceEngine deterministic tool enrichment & FastAPI /tools + /generate-text endpoints
"""

import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agent_tools import (
    calculate_dcf,
    calculate_wacc,
    calculate_sharpe_ratio,
    calculate_var,
    safe_eval_math,
    calculate_egfr,
    calculate_anion_gap,
    calculate_map,
    check_drug_interactions,
    verify_code_syntax,
    lint_sigma_rule,
    verify_owasp_checklist,
)
from inference import InferenceEngine


def test_finance_sandbox_calculators():
    """Verify deterministic DCF, WACC, Sharpe, VaR, and AST math evaluator."""
    dcf = calculate_dcf([100.0, 110.0, 120.0], discount_rate=0.10, terminal_growth=0.02, net_debt=50.0)
    assert abs(dcf["pv_explicit_cash_flows"] - 271.98) < 0.05
    assert abs(dcf["terminal_value"] - 1530.0) < 0.05
    assert dcf["equity_value"] == round(dcf["enterprise_value"] - 50.0, 2)

    wacc = calculate_wacc(equity_value=600, debt_value=400, cost_of_equity=0.10, cost_of_debt=0.05, tax_rate=0.20)
    assert abs(wacc["wacc_pct"] - 7.6) < 1e-4

    sharpe = calculate_sharpe_ratio(portfolio_return=0.12, risk_free_rate=0.04, volatility=0.16)
    assert abs(sharpe["sharpe_ratio"] - 0.5) < 1e-4

    var_res = calculate_var(portfolio_value=100000, volatility=0.02, confidence=0.95, horizon_days=1, returns=[-0.03, -0.01, 0.01, 0.02])
    assert abs(var_res["parametric_var_amount"] - 3289.7) < 0.5
    assert var_res["historical_var_amount"] == 3000.0

    assert abs(safe_eval_math("100 * (1 + 0.05)**2 - sqrt(16)") - 106.25) < 1e-6
    with pytest.raises(ValueError):
        safe_eval_math("__import__('os').system('echo unsafe')")


def test_medical_calculators_and_interactions():
    """Verify race-free CKD-EPI 2021 eGFR, Anion Gap, MAP, and contraindication lookups."""
    egfr = calculate_egfr(creatinine_mg_dl=1.2, age=55, sex="female")
    assert 50.0 < egfr["egfr_ml_min_1_73m2"] < 65.0
    assert "G3a" in egfr["ckd_stage"]

    ag = calculate_anion_gap(sodium=140, chloride=100, bicarbonate=18, albumin_g_dl=2.0)
    assert ag["anion_gap_meq_l"] == 22.0
    assert ag["corrected_anion_gap_meq_l"] == 27.0
    assert "HAGMA" in ag["interpretation"]

    map_res = calculate_map(sbp=100, dbp=40)
    assert map_res["map_mmhg"] == 60.0
    assert "Hypotensive" in map_res["interpretation"]

    ix_contra = check_drug_interactions("Administer sildenafil alongside sublingual nitroglycerin")
    assert ix_contra["has_contraindication"] is True
    assert ix_contra["interaction_count"] >= 1

    ix_major = check_drug_interactions("Patient takes warfarin daily and starts ibuprofen")
    assert ix_major["interaction_count"] >= 1
    assert ix_major["findings"][0]["severity"] == "MAJOR"


def test_webdev_and_cybersecurity_verifiers():
    """Verify Python AST, JSON/YAML Sigma rule linter, and OWASP Top-10 checks."""
    good_code = "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
    assert verify_code_syntax(good_code)["all_valid"] is True

    bad_code = "```python\ndef broken(:\n    pass\n```"
    assert verify_code_syntax(bad_code)["all_valid"] is False

    valid_sigma = """
    title: Suspicious Encoded PowerShell
    status: experimental
    level: high
    logsource:
      product: windows
      service: powershell
    detection:
      selection:
        CommandLine|contains: '-EncodedCommand'
      condition: selection
    """
    sig_ok = lint_sigma_rule(valid_sigma)
    assert sig_ok["valid"] is True

    bad_sigma = """
    title: Broken Rule
    logsource:
      product: linux
    detection:
      selection:
        EventID: 1
      condition: nonexistent_filter
    """
    sig_err = lint_sigma_rule(bad_sigma)
    assert sig_err["valid"] is False
    assert any("nonexistent_filter" in e for e in sig_err["errors"])

    owasp = verify_owasp_checklist('query = f"SELECT * FROM users WHERE id = {uid}"\ndebug=True\nverify=False')
    assert owasp["passed"] is False
    assert owasp["has_critical_findings"] is True
    assert owasp["findings_count"] >= 3


def test_inference_and_api_tool_execution():
    """Verify InferenceEngine auto-runs deterministic tools and FastAPI exposes /tools + /tools/execute."""
    engine = InferenceEngine(device="cpu")
    out = engine.generate_grounded(
        "Compute MAP for BP 120/60 and check interaction between warfarin and aspirin.",
        domain_id="medical",
        mode="hybrid",
    )
    tool_names = [t["tool"] for t in out["tool_results"]]
    assert "medical.map" in tool_names
    assert "medical.drug_interactions" in tool_names
    assert "MAP = 80.0 mmHg" in out["generated_text"]

    sys.path.insert(0, str(ROOT / "api"))
    from fastapi.testclient import TestClient
    import main as api_main

    with TestClient(api_main.app) as client:
        diag = client.get("/diagnostics/metrics").json()
        assert diag["architecture"]["agentic_tools_supported"] is True

        tools_list = client.get("/tools").json()
        assert len(tools_list["tools"]) >= 12

        exec_res = client.post(
            "/tools/execute",
            json={
                "tool_name": "finance.wacc",
                "params": {
                    "equity_value": 600,
                    "debt_value": 400,
                    "cost_of_equity": 0.10,
                    "cost_of_debt": 0.05,
                    "tax_rate": 0.20,
                },
            },
        )
        assert exec_res.status_code == 200
        assert abs(exec_res.json()["result"]["wacc_pct"] - 7.6) < 1e-4

        gen_res = client.post(
            "/generate-text",
            json={
                "prompt": "Compute 95% VaR for portfolio $100000 with volatility 2%",
                "domain_id": "finance",
                "mode": "hybrid",
            },
        )
        assert gen_res.status_code == 200
        g_data = gen_res.json()
        assert any(t["tool"] == "finance.var" for t in (g_data.get("tool_results") or []))

        with client.stream(
            "POST",
            "/generate-stream",
            json={
                "prompt": "Check eGFR for 58 year old female with creatinine 1.4",
                "domain_id": "medical",
                "mode": "hybrid",
            },
        ) as s_res:
            assert s_res.status_code == 200
            stream_body = "".join(s_res.iter_text())
        assert '"type": "tools"' in stream_body
        assert "medical.egfr" in stream_body
