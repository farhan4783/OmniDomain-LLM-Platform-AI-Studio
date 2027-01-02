"""
Weight Quantization & Edge Bundle Export Engine
Upgrade 6 from upgrade.md:
- Pure-PyTorch symmetric group-wise INT8 and INT4 weight quantization (QLoRA-style)
- Compresses frozen base nn.Linear weights while keeping forward pass differentiable
  for attached adapters
- Exports portable quantized model + domain adapter + tokenizer bundles for edge/mobile
"""

import copy
import json
import shutil
import struct
from pathlib import Path
from typing import Dict, Any, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantizedLinear(nn.Module):
    """
    Group-wise quantized linear layer (8-bit or 4-bit symmetric quantization).
    Stores int8 weight tensor (and group scales) for memory compression and
    dequantizes on the fly during forward pass.
    """

    bias: Optional[torch.Tensor]
    qweight: torch.Tensor
    scales: torch.Tensor

    def __init__(self, linear: nn.Linear, bits: int = 8, group_size: int = 64):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bits = bits
        self.group_size = max(1, group_size)

        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.register_buffer("bias", None)

        qmax = 7 if bits == 4 else 127
        w = linear.weight.detach().float()  # (out_features, in_features)
        pad_cols = (self.group_size - (self.in_features % self.group_size)) % self.group_size
        if pad_cols > 0:
            w_padded = F.pad(w, (0, pad_cols))
        else:
            w_padded = w

        num_groups = w_padded.shape[1] // self.group_size
        w_groups = w_padded.view(self.out_features, num_groups, self.group_size)
        max_abs = w_groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scales = max_abs / float(qmax)  # (out_features, num_groups, 1)

        q_groups = torch.clamp(torch.round(w_groups / scales), -qmax, qmax).to(torch.int8)

        if bits == 4:
            # Pack two signed 4-bit values (-7..7 -> shifted +8 -> 0..15) per uint8 byte
            u_flat = (q_groups.view(self.out_features, -1).to(torch.int16) + 8).to(torch.uint8)
            if u_flat.shape[1] % 2 != 0:
                u_flat = F.pad(u_flat, (0, 1))
            packed = (u_flat[:, 0::2] << 4) | (u_flat[:, 1::2] & 0x0F)
            self.register_buffer("qweight", packed)
        else:
            self.register_buffer("qweight", q_groups.view(self.out_features, -1)[:, : self.in_features])

        self.register_buffer("scales", scales.squeeze(-1).half())  # (out_features, num_groups)
        self.padded_in_features = w_padded.shape[1]

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.bits == 4:
            high = ((self.qweight >> 4) & 0x0F).to(torch.int16) - 8
            low = (self.qweight & 0x0F).to(torch.int16) - 8
            unpacked = torch.stack([high, low], dim=-1).view(self.out_features, -1)
            q_vals = unpacked[:, : self.padded_in_features].float()
        else:
            pad_cols = self.padded_in_features - self.in_features
            q_vals = self.qweight.float()
            if pad_cols > 0:
                q_vals = F.pad(q_vals, (0, pad_cols))

        num_groups = self.scales.shape[1]
        q_groups = q_vals.view(self.out_features, num_groups, self.group_size)
        deq = (q_groups * self.scales.float().unsqueeze(-1)).view(self.out_features, -1)
        return deq[:, : self.in_features].to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dequantize_weight(dtype=x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)


def quantize_model(model: nn.Module, bits: int = 8, group_size: int = 64, skip_modules=("lm_head",)) -> int:
    """Replace nn.Linear layers (except lm_head/routers) with QuantizedLinear."""
    replaced = 0
    for _name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            if child_name in skip_modules or "router" in child_name:
                continue
            if isinstance(child, nn.Linear):
                q_layer = QuantizedLinear(child, bits=bits, group_size=group_size)
                setattr(module, child_name, q_layer)
                replaced += 1
    return replaced


def estimate_weight_memory_bytes(model: nn.Module) -> int:
    """Estimate memory footprint of persistent model state weights in bytes."""
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
# GGML tensor element types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2

# GGUF metadata value types
_GGUF_VAL_UINT32 = 4
_GGUF_VAL_FLOAT32 = 6
_GGUF_VAL_STRING = 8


def _pack_gguf_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_kv(key: str, value: Any) -> bytes:
    header = _pack_gguf_string(key)
    if isinstance(value, str):
        return header + struct.pack("<I", _GGUF_VAL_STRING) + _pack_gguf_string(value)
    if isinstance(value, float):
        return header + struct.pack("<If", _GGUF_VAL_FLOAT32, float(value))
    return header + struct.pack("<II", _GGUF_VAL_UINT32, int(value))


def _quantize_tensor_q4_0(tensor: torch.Tensor) -> Tuple[bytes, Tuple[int, ...]]:
    """
    Encode tensor into GGML Q4_0 block format (32 weights per block: fp16 scale + 16 packed bytes).
    Returns (raw_bytes, padded_shape).
    """
    orig_shape = tuple(tensor.shape)
    flat = tensor.detach().cpu().float().reshape(-1)
    pad = (32 - (flat.numel() % 32)) % 32
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, 32)
    max_abs = blocks.abs().amax(dim=1, keepdim=True)
    # Match llama.cpp symmetric unsigned nibble offset (+8)
    abs_max_signed = torch.where(max_abs > 0, max_abs, torch.ones_like(max_abs))
    scales = (max_abs / 7.0).squeeze(1)
    q_signed = torch.clamp(torch.round(blocks / (abs_max_signed / 7.0)), -7, 7).to(torch.int16)
    q_signed = torch.where(max_abs > 0, q_signed, torch.zeros_like(q_signed))
    nibbles = (q_signed + 8).to(torch.uint8)
    packed = (nibbles[:, 0::2] & 0x0F) | ((nibbles[:, 1::2] & 0x0F) << 4)

    scales_f16 = scales.numpy().astype(np.float16).view(np.uint8).reshape(-1, 2)
    packed_np = packed.numpy().astype(np.uint8)
    interleaved = np.hstack([scales_f16, packed_np])
    return interleaved.tobytes(), orig_shape


def export_gguf(
    model: nn.Module,
    output_path: Path,
    domain_id: str = "webdev",
    quantize_q4: bool = False,
    alignment: int = 32,
) -> Dict[str, Any]:
    """
    Serialize model weights and architecture metadata to GGUF v3 format
    compatible with llama.cpp / GGML mobile and edge runtimes.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    metadata: Dict[str, Any] = {
        "general.architecture": "llama",
        "general.name": f"OmniDomain-{domain_id}",
        "omnidomain.domain_id": domain_id,
        "llama.context_length": int(getattr(model, "max_seq_length", 512)),
        "llama.embedding_length": int(getattr(model, "d_model", 256)),
        "llama.block_count": int(getattr(model, "n_layers", 4)),
        "llama.attention.head_count": int(getattr(model, "n_heads", 8)),
        "llama.attention.head_count_kv": int(getattr(model, "n_kv_heads", getattr(model, "n_heads", 8))),
        "llama.feed_forward_length": int(getattr(model, "d_ff", 1024)),
        "general.file_type": 2 if quantize_q4 else 1,
    }

    state = model.state_dict()
    tensor_records: List[Tuple[str, Tuple[int, ...], int, bytes, int]] = []
    offset = 0

    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            continue
        t_cpu = tensor.detach().cpu()
        use_q4 = (
            quantize_q4
            and t_cpu.ndim >= 2
            and t_cpu.numel() >= 64
            and t_cpu.dtype.is_floating_point
            and "norm" not in name
        )
        if use_q4:
            payload, shape = _quantize_tensor_q4_0(t_cpu)
            ggml_type = GGML_TYPE_Q4_0
        elif t_cpu.dtype.is_floating_point and t_cpu.ndim >= 2:
            payload = t_cpu.half().numpy().tobytes()
            shape = tuple(t_cpu.shape)
            ggml_type = GGML_TYPE_F16
        else:
            payload = t_cpu.float().numpy().tobytes()
            shape = tuple(t_cpu.shape)
            ggml_type = GGML_TYPE_F32

        pad_len = (alignment - (len(payload) % alignment)) % alignment
        if pad_len > 0:
            payload = payload + (b"\x00" * pad_len)
        tensor_records.append((name, shape, ggml_type, payload, offset))
        offset += len(payload)

    kv_bytes = b"".join(_pack_gguf_kv(k, v) for k, v in metadata.items())
    info_chunks: List[bytes] = []
    for name, shape, ggml_type, _, rel_offset in tensor_records:
        ggml_dims = tuple(reversed(shape)) if shape else (1,)
        info = _pack_gguf_string(name) + struct.pack("<I", len(ggml_dims))
        for d in ggml_dims:
            info += struct.pack("<Q", int(d))
        info += struct.pack("<IQ", int(ggml_type), int(rel_offset))
        info_chunks.append(info)

    header = (
        GGUF_MAGIC
        + struct.pack("<IQQ", GGUF_VERSION, len(tensor_records), len(metadata))
        + kv_bytes
        + b"".join(info_chunks)
    )
    header_pad = (alignment - (len(header) % alignment)) % alignment
    with open(out_path, "wb") as f:
        f.write(header)
        if header_pad > 0:
            f.write(b"\x00" * header_pad)
        for _, _, _, payload, _ in tensor_records:
            f.write(payload)

    return {
        "format": "gguf_v3",
        "path": str(out_path),
        "quantized_q4_0": quantize_q4,
        "tensor_count": len(tensor_records),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 4),
    }


def read_gguf_header(gguf_path: Path) -> Dict[str, Any]:
    """Parse and validate a GGUF v3 binary file's magic, version, metadata, and tensor table."""
    def _read_str(buf: bytes, pos: int) -> Tuple[str, int]:
        length = struct.unpack_from("<Q", buf, pos)[0]
        pos += 8
        return buf[pos : pos + length].decode("utf-8"), pos + length

    raw = Path(gguf_path).read_bytes()
    if len(raw) < 24 or raw[:4] != GGUF_MAGIC:
        raise ValueError("Invalid GGUF magic header.")

    version, tensor_count, kv_count = struct.unpack_from("<IQQ", raw, 4)
    pos = 24
    metadata: Dict[str, Any] = {}
    for _ in range(kv_count):
        key, pos = _read_str(raw, pos)
        val_type = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        if val_type == _GGUF_VAL_STRING:
            val, pos = _read_str(raw, pos)
        elif val_type == _GGUF_VAL_FLOAT32:
            val = struct.unpack_from("<f", raw, pos)[0]
            pos += 4
        elif val_type == _GGUF_VAL_UINT32:
            val = struct.unpack_from("<I", raw, pos)[0]
            pos += 4
        else:
            raise ValueError(f"Unsupported GGUF metadata value type: {val_type}")
        metadata[key] = val

    tensors: List[Dict[str, Any]] = []
    for _ in range(tensor_count):
        t_name, pos = _read_str(raw, pos)
        n_dims = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        dims = list(struct.unpack_from(f"<{n_dims}Q", raw, pos))
        pos += 8 * n_dims
        ggml_type, rel_offset = struct.unpack_from("<IQ", raw, pos)
        pos += 12
        tensors.append({
            "name": t_name,
            "dims": dims,
            "ggml_type": ggml_type,
            "offset": rel_offset,
        })

    return {
        "magic": raw[:4].decode("ascii"),
        "version": int(version),
        "tensor_count": int(tensor_count),
        "kv_count": int(kv_count),
        "metadata": metadata,
        "tensors": tensors,
    }


class _OnnxLogitsWrapper(nn.Module):
    """Stateless wrapper returning logits tensor for clean ONNX/TorchScript tracing."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids, use_cache=False)
        return out[0] if isinstance(out, tuple) else out


def export_onnx(
    model: nn.Module,
    output_path: Path,
    seq_len: int = 16,
    opset: int = 17,
) -> Dict[str, Any]:
    """
    Export model graph to ONNX for onnxruntime mobile/desktop inference when 'onnx'
    is installed, or emit an edge-ready torch.export ExportedProgram (.pt2) + ONNX spec.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m_cpu = copy.deepcopy(model).cpu().eval()
    wrapper = _OnnxLogitsWrapper(m_cpu).eval()
    dummy_input = torch.zeros((1, seq_len), dtype=torch.long)

    try:
        import onnx  # type: ignore  # noqa: F401

        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy_input,),
                str(out_path),
                input_names=["input_ids"],
                output_names=["logits"],
                dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
                opset_version=opset,
                dynamo=False,
            )
        return {
            "onnx_exported": True,
            "backend": "torch.onnx",
            "path": str(out_path),
            "opset": opset,
            "size_mb": round(out_path.stat().st_size / (1024 * 1024), 4),
        }
    except Exception as exc:
        pt2_path = out_path.with_suffix(".pt2")
        pt2_saved = False
        try:
            with torch.no_grad():
                exported_prog = torch.export.export(wrapper, (dummy_input,))
                torch.export.save(exported_prog, str(pt2_path))
                pt2_saved = True
        except Exception:
            pt2_saved = False

        spec_path = out_path.with_suffix(".onnx_spec.json")
        spec_path.write_text(
            json.dumps({
                "input_names": ["input_ids"],
                "output_names": ["logits"],
                "opset_version": opset,
                "vocab_size": int(getattr(model, "vocab_size", 5000)),
                "d_model": int(getattr(model, "d_model", 256)),
                "n_layers": int(getattr(model, "n_layers", 4)),
                "n_heads": int(getattr(model, "n_heads", 8)),
                "n_kv_heads": int(getattr(model, "n_kv_heads", getattr(model, "n_heads", 8))),
                "exported_program_pt2": str(pt2_path) if pt2_saved else None,
            }, indent=2),
            encoding="utf-8",
        )
        return {
            "onnx_exported": False,
            "exported_program_saved": pt2_saved,
            "pt2_path": str(pt2_path) if pt2_saved else None,
            "onnx_spec_path": str(spec_path),
            "notice": f"ONNX package not available ({exc}); saved torch.export ExportedProgram (.pt2) & ONNX graph spec.",
        }


def export_portable_bundle(
    model: nn.Module,
    domain_id: str,
    domains_dir: Path,
    tokenizer_dir: Path,
    output_dir: Path,
    bits: int = 8,
    export_formats: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Quantize a copy of the base model and bundle it with the domain's manifest,
    LoRA/DoRA adapter, offline Flutter RAG knowledge cache, GGUF v3 binary,
    and optional ONNX/TorchScript trace for mobile/edge deployment.
    """
    formats = {f.lower() for f in (export_formats or ("pt", "gguf", "onnx"))}
    export_dir = Path(output_dir) / f"{domain_id}_int{bits}_bundle"
    export_dir.mkdir(parents=True, exist_ok=True)

    raw_bytes = estimate_weight_memory_bytes(model)
    q_model = copy.deepcopy(model).cpu()
    layers_quantized = quantize_model(q_model, bits=bits)
    q_bytes = estimate_weight_memory_bytes(q_model)

    pt_path = export_dir / f"model_int{bits}.pt"
    if "pt" in formats:
        torch.save(q_model.state_dict(), pt_path)

    gguf_info = None
    if "gguf" in formats:
        gguf_info = export_gguf(
            model,
            export_dir / "model.gguf",
            domain_id=domain_id,
            quantize_q4=(bits == 4),
        )

    onnx_info = None
    if "onnx" in formats:
        onnx_info = export_onnx(model, export_dir / "model.onnx")

    domain_dir = Path(domains_dir) / domain_id
    for fname in ("config.json", "adapter.pt", "adapter_meta.json", "knowledge.json"):
        src = domain_dir / fname
        if src.exists():
            shutil.copy2(src, export_dir / fname)

    tok_out = export_dir / "tokenizer"
    if Path(tokenizer_dir).exists():
        tok_out.mkdir(parents=True, exist_ok=True)
        for fname in ("vocab.json", "config.json", "merges.pkl"):
            src = Path(tokenizer_dir) / fname
            if src.exists():
                shutil.copy2(src, tok_out / fname)

    manifest = {
        "domain_id": domain_id,
        "quantization_bits": bits,
        "layers_quantized": layers_quantized,
        "original_mb": round(raw_bytes / (1024 * 1024), 3),
        "quantized_mb": round(q_bytes / (1024 * 1024), 3),
        "compression_ratio": round(raw_bytes / max(q_bytes, 1), 2),
        "bundle_dir": str(export_dir),
        "formats": sorted(formats),
        "gguf": gguf_info,
        "onnx": onnx_info,
    }
    (export_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
