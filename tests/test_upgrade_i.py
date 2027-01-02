"""
Unit & Integration Tests for Upgrade I (Priority 4):
- Native GGUF v3 binary export (F16 and Q4_0 packed nibbles) + header validation
- ONNX / TorchScript edge bundle export + manifest compatibility
- OmniDomain Flutter mobile/desktop client files (webdev_app/lib/) & OfflineBundle contract
- FastAPI POST /domains/{id}/export (pt + gguf + onnx) & GET /diagnostics/metrics
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import WebDevLLM
from quantizer import (
    GGML_TYPE_Q4_0,
    export_gguf,
    export_onnx,
    export_portable_bundle,
    read_gguf_header,
)


def test_gguf_v3_export_f16_and_q4_0(tmp_path):
    """Export GQA model to F16 and Q4_0 GGUF v3 binaries and validate headers & size reduction."""
    torch.manual_seed(5)
    model = WebDevLLM(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_length=128,
    )
    model.eval()

    f16_path = tmp_path / "model_f16.gguf"
    q4_path = tmp_path / "model_q4_0.gguf"

    info_f16 = export_gguf(model, f16_path, domain_id="medical", quantize_q4=False)
    info_q4 = export_gguf(model, q4_path, domain_id="medical", quantize_q4=True)

    assert f16_path.exists() and q4_path.exists()
    assert q4_path.stat().st_size < f16_path.stat().st_size
    assert info_q4["tensor_count"] == info_f16["tensor_count"]

    parsed_q4 = read_gguf_header(q4_path)
    assert parsed_q4["magic"] == "GGUF"
    assert parsed_q4["version"] == 3
    assert parsed_q4["metadata"]["general.architecture"] == "llama"
    assert parsed_q4["metadata"]["omnidomain.domain_id"] == "medical"
    assert parsed_q4["metadata"]["llama.attention.head_count"] == 4
    assert parsed_q4["metadata"]["llama.attention.head_count_kv"] == 2
    assert any(t["ggml_type"] == GGML_TYPE_Q4_0 for t in parsed_q4["tensors"])


def test_export_onnx_and_portable_bundle_all_formats(tmp_path):
    """Verify export_onnx and export_portable_bundle generate pt + gguf + onnx/torchscript artifacts."""
    model = WebDevLLM(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_length=64,
    )
    model.eval()

    onnx_info = export_onnx(model, tmp_path / "standalone" / "model.onnx", seq_len=8)
    assert onnx_info["onnx_exported"] is True or onnx_info["exported_program_saved"] is True
    if onnx_info.get("exported_program_saved"):
        pt2_file = Path(onnx_info["pt2_path"])
        assert pt2_file.exists()
        reloaded_ep = torch.export.load(str(pt2_file))
        with torch.no_grad():
            out_pt2 = reloaded_ep.module()(torch.zeros((1, 8), dtype=torch.long))
        assert out_pt2.shape == (1, 8, 256)

    domains_dir = tmp_path / "domains"
    med_dir = domains_dir / "medical"
    med_dir.mkdir(parents=True)
    (med_dir / "config.json").write_text('{"domain_id":"medical","display_name":"Medical"}', encoding="utf-8")
    (med_dir / "knowledge.json").write_text(
        json.dumps([{"title": "DKA", "content": "Check potassium before insulin infusion."}]),
        encoding="utf-8",
    )
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()

    manifest = export_portable_bundle(
        model=model,
        domain_id="medical",
        domains_dir=domains_dir,
        tokenizer_dir=tok_dir,
        output_dir=tmp_path / "exports",
        bits=4,
        export_formats=("pt", "gguf", "onnx"),
    )
    bundle_dir = Path(manifest["bundle_dir"])
    assert (bundle_dir / "model_int4.pt").exists()
    assert (bundle_dir / "model.gguf").exists()
    assert (bundle_dir / "bundle_manifest.json").exists()
    assert (bundle_dir / "knowledge.json").exists()
    assert manifest["gguf"]["quantized_q4_0"] is True
    assert manifest["formats"] == ["gguf", "onnx", "pt"]
    assert read_gguf_header(bundle_dir / "model.gguf")["version"] == 3


def test_flutter_app_structure_and_offline_contract():
    """Verify webdev_app/lib/ Flutter client screens, SSE client, and OfflineBundle loader exist."""
    flutter_lib = ROOT / "webdev_app" / "lib"
    expected_files = [
        "main.dart",
        "models/domain_models.dart",
        "services/omnidomain_api_client.dart",
        "screens/domain_switcher_screen.dart",
        "screens/card_viewer_screen.dart",
        "screens/streaming_chat_screen.dart",
        "screens/offline_bundle_screen.dart",
    ]
    for rel in expected_files:
        fp = flutter_lib / rel
        assert fp.exists(), f"Missing Flutter client file: {fp}"

    main_src = (flutter_lib / "main.dart").read_text(encoding="utf-8")
    assert "class WebDevApp" in main_src  # preserves widget_test.dart smoke entrypoint

    api_src = (flutter_lib / "services" / "omnidomain_api_client.dart").read_text(encoding="utf-8")
    assert "/generate-stream" in api_src
    assert "/generate-card" in api_src
    assert "/domains/select" in api_src
    assert "loadOfflineBundle" in api_src

    models_src = (flutter_lib / "models" / "domain_models.dart").read_text(encoding="utf-8")
    assert "bundle_manifest.json" in models_src
    assert "model.gguf" in models_src
    assert "queryOfflineKnowledge" in models_src


def test_api_edge_export_gguf_and_diagnostics(tmp_path):
    """Verify FastAPI /diagnostics/metrics and POST /domains/{id}/export emit GGUF + INT4 bundles."""
    sys.path.insert(0, str(ROOT / "api"))
    from fastapi.testclient import TestClient
    import main as api_main

    med_dir = tmp_path / "domains" / "medical"
    med_dir.mkdir(parents=True)
    (med_dir / "config.json").write_text('{"domain_id":"medical"}', encoding="utf-8")

    with TestClient(api_main.app) as client:
        diag = client.get("/diagnostics/metrics").json()
        assert diag["architecture"]["gguf_onnx_export_supported"] is True

        with patch.object(api_main.DataConfig, "base_dir", tmp_path):
            res = client.post(
                "/domains/medical/export",
                json={"bits": 4, "export_formats": ["pt", "gguf", "onnx"]},
            )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "exported"
        assert data["manifest"]["gguf"]["format"] == "gguf_v3"
        assert Path(data["manifest"]["gguf"]["path"]).exists()
