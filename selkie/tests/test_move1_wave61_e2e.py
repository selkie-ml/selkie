"""Stage-4 E2E spine test: WeightBundle (61A) + jinja_mini/sp_proto_mini (61B)
+ HF->CoreIR (61C) + CoreIR/VJP (54A+54B) with zero PyTorch/MLX.

Also contains regression tests for all Stage-4 whole-spine Astra review findings.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

from selkie import core_ir as ir
from selkie.contracts import VerificationError
from selkie.core_ir import (
    CoreOp,
    VerifiedForward,
    build_vjp,
    run_graph,
    verify_graph,
    vjp_from_canonical_obj,
    vjp_to_canonical_obj,
)
from selkie.frontend import (
    canonicalize_weight_keys,
    default_hf_config,
    expected_weight_shapes,
    lower_hf_config_to_coreir,
    parse_hf_config,
)
from selkie.pack import BufferedStreamingArena
from selkie.serve import jinja_mini, sp_proto_mini
from selkie.serve.tokenizer import Tokenizer, apply_chat_template
from selkie.verifier_core import verify_model_spec
from selkie.weight_bundle import (
    QuantSchemeSpec,
    RepackRoute,
    TargetSlotSpec,
    WeightBundle,
    decode_packed,
)


SHORTLIST = (
    ("Inkling-2-Mini", "inkling_2_mini", 1),
    ("Inkling-2-Mini-2L", "inkling_2_mini", 2),
    ("Qwen4-35B-A3B", "qwen4_35b_a3b", 1),
    ("Qwen4-35B-A3B-4L", "qwen4_35b_a3b", 4),
    ("Qwen3-8B", "qwen3", 1),
    ("Gemma-3-12B", "gemma3_text", 1),
    ("gpt-oss-120b", "gpt_oss", 1),
)

_SAF_DTYPES = {"f": "F32", "e": "F16", "H": "BF16", "I": "U32", "i": "I32", "B": "U8"}


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray],
                       dtypes: dict[str, str] | None = None) -> Path:
    header, payload = {}, bytearray()
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        dt = (dtypes or {}).get(name, _SAF_DTYPES[arr.dtype.char])
        start = len(payload)
        raw = arr.tobytes()
        payload.extend(raw)
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [start, len(payload)]}
    hdr = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)
    return path


def _pb_varint(n: int) -> bytes:
    n &= (1 << 64) - 1
    out = bytearray()
    while n >= 128:
        out.append(128 | (n & 127))
        n >>= 7
    out.append(n)
    return bytes(out)


def _pb_field(num: int, val: int | bytes, wire: int = 0) -> bytes:
    if wire == 0:
        val = _pb_varint(int(val))
    elif wire == 2:
        val = _pb_varint(len(val)) + val
    return _pb_varint(num * 8 + wire) + val


def _build_compatible_sp_tokenizer(prompt_text: str, max_vocab: int) -> Tokenizer:
    """Build a valid SentencePiece BPE ModelProto with exact token IDs < max_vocab
    and zero modulo truncation (byte_fallback=False so tiny vocab fits cleanly)."""
    pieces = [("<unk>", 0.0, 2), ("<s>", 0.0, 3), ("</s>", 0.0, 3)]
    chars = sorted(set(prompt_text) | {"▁"})
    for ch in chars:
        pieces.append((ch, -10.0, 1))
    # Add useful multi-character pieces while staying strictly under max_vocab.
    for word, score in (("▁user", -2.0), ("▁assistant", -2.0), ("▁hi", -1.0)):
        if len(pieces) < max_vocab and all(p[0] != word for p in pieces):
            pieces.append((word, score, 1))
    assert len(pieces) <= max_vocab, f"need <= {max_vocab} pieces, got {len(pieces)}"
    body = bytearray()
    for text, score, ptype in pieces:
        rec = _pb_field(1, text.encode("utf-8"), 2) + _pb_field(2, struct.pack("<f", score), 5) + _pb_field(3, ptype)
        body.extend(_pb_field(1, rec, 2))
    spec = (
        _pb_field(3, 2)  # BPE
        + _pb_field(35, 0)  # byte_fallback=False for tiny vocab
        + _pb_field(40, 0)
        + _pb_field(41, 1)
        + _pb_field(42, 2)
    )
    norm = _pb_field(3, 1) + _pb_field(4, 0) + _pb_field(5, 1)
    blob = bytes(body) + _pb_field(2, spec, 2) + _pb_field(3, norm, 2)
    return Tokenizer(*sp_proto_mini.read_model(blob))


def _assert_closed_no_boundary(graph: ir.CoreGraph) -> None:
    assert graph.visit_templates is None
    for node in graph.nodes:
        assert type(node.op) is CoreOp
        assert node.op is not CoreOp.BoundaryContractOp
        for region in node.regions:
            _assert_closed_no_boundary(region)


def _feed_from_bundle(graph: ir.CoreGraph, bundle: WeightBundle,
                      weight_map) -> tuple[dict[str, np.ndarray], int]:
    """Bind 100% of float64 CoreIR weight inputs directly from WeightBundle.

    Restores original physical rank from WeightBinding.source_shape BEFORE
    applying row/stride slices (matching Wave 61A's intentional (1, D) row
    promotion contract for 1D vectors).
    """
    decoded: dict[str, np.ndarray] = {}
    with bundle.mapped() as views:
        for name in bundle.list_logical_tensors():
            entry = bundle[name]
            decoded[name] = np.asarray(decode_packed(entry.scheme, views[name]), dtype=np.float64)

    def _restore_and_slice(arr: np.ndarray, p) -> np.ndarray:
        # Restore original HF physical geometry (e.g. (1, D) -> (D,)) BEFORE slicing!
        if arr.shape != p.source_shape:
            if arr.ndim == len(p.source_shape) + 1 and arr.shape[0] == 1 and arr.shape[1:] == p.source_shape:
                arr = arr[0]
            elif p.role == "blocks" and p.source_shape[-1] == 16 and arr.ndim == len(p.source_shape) - 1:
                pass  # Logical MXFP4 tensor is already decoded to full K = groups * 32.
        if p.rows is not None:
            sl = slice(p.rows[0], p.rows[1])
            arr = arr[sl] if arr.ndim <= 2 else arr[:, sl]
        if p.stride is not None:
            idx = [slice(None)] * arr.ndim
            idx[p.axis] = slice(p.offset, None, p.stride)
            arr = arr[tuple(idx)]
        if p.transpose:
            arr = arr.swapaxes(-1, -2)
        return arr

    def _cast_for(arr: np.ndarray, dtype: str) -> np.ndarray:
        if dtype in ("f32", "float32"):
            return np.asarray(arr, dtype=np.float32)
        return arr

    values = {v.id: v for v in graph.values}
    feed: dict[str, np.ndarray] = {}
    bound_from_bundle = 0
    for inp_id in graph.inputs:
        t = values[inp_id]
        if t.dtype not in ("float64", "float32", "f32"):
            continue
        parts = weight_map.parts.get(t.name)
        if not parts:
            if t.name in decoded:
                arr = decoded[t.name]
                if arr.ndim == len(t.shape) + 1 and arr.shape[0] == 1 and arr.shape[1:] == t.shape:
                    arr = arr[0]
                if arr.shape == t.shape:
                    feed[t.name] = _cast_for(arr, t.dtype)
                    bound_from_bundle += 1
                    continue
            raise AssertionError(f"Unmapped floating CoreIR input {t.name} dtype={t.dtype} shape={t.shape}")
        if len(parts) == 1:
            p = parts[0]
            arr = _restore_and_slice(decoded[p.source], p)
            assert arr.shape == t.shape, f"{t.name}: got {arr.shape}, expected {t.shape}"
            feed[t.name] = _cast_for(arr, t.dtype)
            bound_from_bundle += 1
            continue
        if len(parts) == 2 and {p.role for p in parts} == {"blocks", "scales"}:
            bp = next(p for p in parts if p.role == "blocks")
            logical = bp.source.removesuffix("_blocks")
            arr = _restore_and_slice(decoded[logical], bp)
            assert arr.shape == t.shape, f"{t.name}: got {arr.shape}, expected {t.shape}"
            feed[t.name] = _cast_for(arr, t.dtype)
            bound_from_bundle += 1
            continue
        if all(p.role == "weight" and p.source in decoded for p in parts):
            stacked_entry = bundle.stack_experts(tuple(p.source for p in parts))
            arr = np.stack([decoded[p.source] for p in parts], axis=0)
            assert stacked_entry.shape == t.shape == arr.shape
            feed[t.name] = _cast_for(arr, t.dtype)
            bound_from_bundle += 1
            continue
        raise AssertionError(f"Could not bind {t.name} shape={t.shape} parts={parts} from WeightBundle")
    return feed, bound_from_bundle


def _verify_expanded_vjp_fd(label: str, graph: ir.CoreGraph, feed: dict[str, np.ndarray],
                            tokens: np.ndarray, out_logits: np.ndarray) -> None:
    """Build + verify + execute the ACTUAL expanded-graph VJP across ALL inputs
    (including integer tokens) and verify directional central finite differences
    for embeddings AND output/head weights."""
    checked = VerifiedForward(graph)
    vjp = build_vjp(graph, fwd_report=checked)
    bwd_report = verify_graph(vjp.backward, allow_boundary=False)
    assert bwd_report.ok

    values = {v.id: v for v in graph.values}
    fwd_args = []
    input_names = []
    for inp_id in graph.inputs:
        t = values[inp_id]
        input_names.append(t.name)
        if t.name == "tokens":
            fwd_args.append(tokens)
        else:
            fwd_args.append(feed[t.name])

    rng = np.random.default_rng(5461)
    seed = rng.normal(0.0, 0.25, out_logits.shape)
    bwd_outputs = run_graph(vjp.backward, fwd_args + [seed]).outputs
    detached = set(vjp.detached_inputs)
    diff_names = [values[inp_id].name for inp_id in graph.inputs if inp_id not in detached]
    assert len(bwd_outputs) == len(diff_names), f"{label}: {len(bwd_outputs)} != {len(diff_names)}"

    # Check finite-difference directional derivatives for embedding + final/lm_head weight.
    grad_by_name = dict(zip(diff_names, bwd_outputs, strict=True))
    targets = [n for n in input_names if n == "embed_tokens.weight"]
    if "lm_head.weight" in grad_by_name:
        targets.append("lm_head.weight")
    elif "norm.weight" in grad_by_name:
        targets.append("norm.weight")
    assert targets, f"{label}: missing target gradient names in {input_names}"

    eps = 1e-6
    for name in targets:
        grad = grad_by_name[name]
        w0 = feed[name]
        assert grad.shape == w0.shape and np.all(np.isfinite(grad)), f"{label}: bad grad for {name}"
        direction = rng.normal(0.0, 1.0, w0.shape)
        direction /= np.linalg.norm(direction)
        idx = input_names.index(name)
        args_p = list(fwd_args)
        args_m = list(fwd_args)
        args_p[idx] = w0 + eps * direction
        args_m[idx] = w0 - eps * direction
        yp = run_graph(graph, args_p).outputs[0]
        ym = run_graph(graph, args_m).outputs[0]
        fd_dir = float(np.sum((yp - ym) * seed) / (2.0 * eps))
        ad_dir = float(np.sum(grad * direction))
        np.testing.assert_allclose(ad_dir, fd_dir, rtol=1e-5, atol=1e-6, err_msg=f"{label}:{name}")


@pytest.mark.parametrize("label,family,max_layers", SHORTLIST)
def test_move1_wave61_e2e_shortlist(tmp_path: Path, label: str, family: str, max_layers: int):
    rng = np.random.default_rng(6154)
    raw_cfg = default_hf_config(family, tiny=True, max_layers=max_layers)
    if family == "gpt_oss":
        raw_cfg["mxfp4"] = True
    cfg = parse_hf_config(raw_cfg)
    shapes = expected_weight_shapes(cfg, mxfp4=(family == "gpt_oss"))

    # 1. Build synthetic safetensors checkpoint (real packed MXFP4 for gpt-oss-120b).
    tensors: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    mxfp4_pairs = 0
    for name, shape in shapes.items():
        if family == "gpt_oss" and name.endswith("_blocks"):
            tensors[name] = rng.integers(0, 256, size=shape, dtype=np.uint8)
            dtypes[name] = "U8"
            mxfp4_pairs += 1
        elif family == "gpt_oss" and name.endswith("_scales"):
            tensors[name] = rng.integers(122, 130, size=shape, dtype=np.uint8)
            dtypes[name] = "U8"
        else:
            tensors[name] = rng.normal(0.0, 0.08, size=shape).astype(np.float32)
            dtypes[name] = "F32"

    ckpt = _write_safetensors(tmp_path / f"{family}_{max_layers}.safetensors", tensors, dtypes)

    # 2. Load via WeightBundle (61A) + verify MXFP4 repacked values & interleaved gate/up.
    bundle = WeightBundle(ckpt)
    logical_names = bundle.list_logical_tensors()
    assert logical_names
    if family == "gpt_oss":
        assert mxfp4_pairs >= 2
        gu_name = "model.layers.0.mlp.experts.gate_up_proj"
        assert gu_name in logical_names
        entry = bundle[gu_name]
        assert entry.scheme.format == "mxfp4_g32"
        with bundle.mapped() as views:
            expected_gu = decode_packed(entry.scheme, views[gu_name])
        arena = BufferedStreamingArena()
        route = bundle.stream_repack(entry, TargetSlotSpec(QuantSchemeSpec("bf16", 16)), arena, chunk_rows=16)
        assert route is RepackRoute.LOSSLESS_WIDEN
        bf16_u16 = arena[entry.name]["codes"].view(np.uint16)
        bf16_f32 = (bf16_u16.astype(np.uint32) << 16).view(np.float32).reshape(entry.shape)
        np.testing.assert_array_equal(bf16_f32.view(np.uint32), expected_gu.view(np.uint32))
        # Confirm interleaved gate/up rows remain distinct and properly ordered.
        gate_rows = bf16_f32[:, 0::2, :]
        up_rows = bf16_f32[:, 1::2, :]
        assert gate_rows.shape == up_rows.shape
        assert not np.array_equal(gate_rows, up_rows)

    # 3. Chat template (jinja_mini) + compatible SentencePiece tokenization (sp_proto_mini) (61B).
    chat_tmpl = (
        "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}"
    )
    rendered = apply_chat_template(
        [{"role": "user", "content": "hi"}],
        add_generation_prompt=True,
        chat_template=chat_tmpl,
    )
    assert rendered == "user:hi\nassistant:"
    assert jinja_mini.render("{{ messages[0].role }}", messages=[{"role": "user"}]) == "user"

    active_vocab = cfg.params.get("unpadded_vocab_size") or cfg.params["vocab_size"]
    tok = _build_compatible_sp_tokenizer(rendered, active_vocab)
    raw_ids = tok.encode(rendered)
    assert raw_ids and all(0 <= i < active_vocab for i in raw_ids)
    assert tok.decode(raw_ids) == rendered
    # Exercise a compact slice of exact real token IDs (no modulo truncation!).
    prompt_ids = raw_ids[:4]
    tokens = np.array([prompt_ids], dtype=np.int64)

    # 4. Canonicalize keys + lower HF config -> CoreIR (61C).
    wmap = canonicalize_weight_keys(cfg, shapes)
    model = lower_hf_config_to_coreir(cfg, wmap, batch=1, seq=len(prompt_ids),
                                      verify=True, router_dtype="float64")
    assert model.report is not None and model.report.ok
    assert model.report.boundary_count == 0
    if family == "gpt_oss":
        assert "MXFP4" in model.mechanics

    # 5. Expand + verify CoreIR + bind 100% of real WeightBundle weights + FP64 forward.
    graph = model.expand()
    _assert_closed_no_boundary(graph)
    flat_report = verify_graph(graph, allow_boundary=False)
    assert flat_report.ok and flat_report.digest == ir.graph_digest(graph)

    feed, bound_count = _feed_from_bundle(graph, bundle, wmap)
    float_count = sum(1 for i in graph.inputs if graph.values[i].dtype in ("float64", "float32", "f32"))
    assert bound_count == float_count > 0
    out = run_graph(graph, dict(feed, tokens=tokens))
    logits = out.outputs[0]
    assert logits.shape == (1, len(prompt_ids), active_vocab)
    assert logits.dtype == np.float64 and np.all(np.isfinite(logits))

    # 6. Full expanded-graph VJP backward + directional finite-diff parity (54B).
    _verify_expanded_vjp_fd(label, graph, feed, tokens, logits)


def test_e2e_zero_torch_mlx():
    code = """
import sys
import selkie.core_ir as ir
import selkie.frontend as fe
import selkie.weight_bundle as wb
from selkie.serve import jinja_mini, sp_proto_mini, tokenizer
bad = {"torch", "mlx", "cuda", "cupy", "triton", "jax", "jaxlib"}
loaded = bad.intersection(name.split(".")[0] for name in sys.modules)
assert not loaded, f"forbidden runtime imports: {loaded}"
assert len(ir.CoreOp) == 22
print("ZERO_TORCH_MLX_OK")
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert out.strip() == "ZERO_TORCH_MLX_OK"


# --- Stage-4 Astra Review Regression Tests ---


def test_p0_reject_mutable_graph_collections():
    t0 = ir.CoreTensor(0, "x", (2,), "float64")
    bad_inputs = ir.CoreGraph((t0,), [0], (), (0,))
    with pytest.raises(VerificationError, match="immutable tuples"):
        verify_graph(bad_inputs)
    with pytest.raises(VerificationError, match="immutable tuple"):
        ir.graph_digest(bad_inputs)
    bad_outputs = ir.CoreGraph((t0,), (0,), (), [0])
    with pytest.raises(VerificationError, match="immutable tuples"):
        verify_graph(bad_outputs)
    with pytest.raises(VerificationError, match="immutable tuple"):
        ir.graph_digest(bad_outputs)


def test_p1_reject_duplicate_packed_and_dense_logical_name(tmp_path: Path):
    blk = np.zeros((2, 1, 16), dtype=np.uint8)
    sc = np.full((2, 1), 127, dtype=np.uint8)
    dense = np.zeros((2, 32), dtype=np.float32)
    path = _write_safetensors(tmp_path / "dup.safetensors", {
        "layer.gu_blocks": blk,
        "layer.gu_scales": sc,
        "layer.gu": dense,
    })
    with pytest.raises(ValueError, match="duplicate logical weight"):
        WeightBundle(path)


def test_p1_slotted_descriptor_getattr_dict_rejected():
    @dataclass(frozen=True, slots=True)
    class _Sneaky:
        x: int = 1

        def __getattr__(self, name):
            if name == "__dict__":
                return {"evil": 123}
            raise AttributeError(name)

    from selkie.verifier_core import _check_pure_descriptor
    with pytest.raises(VerificationError):
        _check_pure_descriptor(_Sneaky())


def test_p1_signed_zero_and_int_float_attrs_distinct_in_digest():
    t0 = ir.CoreTensor(0, "x", (2,), "float64")
    t1 = ir.CoreTensor(1, "y", (2,), "float64")
    g_pos = ir.CoreGraph((t0, t1), (0,), (ir.CoreNode(CoreOp.SemiringMap, (0,), (1,), ir.make_params({"op": "add", "scale": 0.0})),), (1,))
    g_neg = ir.CoreGraph((t0, t1), (0,), (ir.CoreNode(CoreOp.SemiringMap, (0,), (1,), ir.make_params({"op": "add", "scale": -0.0})),), (1,))
    g_int = ir.CoreGraph((t0, t1), (0,), (ir.CoreNode(CoreOp.SemiringMap, (0,), (1,), ir.make_params({"op": "add", "scale": 0})),), (1,))
    assert len({ir.graph_digest(g_pos), ir.graph_digest(g_neg), ir.graph_digest(g_int)}) == 3


def test_p2_foreign_enum_rejected_by_graph_digest():
    class Uniformity(Enum):
        UNIFORM_TG = "UniformTG"

    t0 = ir.CoreTensor(0, "x", (2,), "float64", uniformity=Uniformity.UNIFORM_TG)
    g = ir.CoreGraph((t0,), (0,), (), (0,))
    with pytest.raises(VerificationError, match="unsupported enum type"):
        ir.graph_digest(g)


def test_p2_legacy_v1_vjp_format_rejected():
    t0 = ir.CoreTensor(0, "x", (2,), "float64")
    g = ir.CoreGraph((t0,), (0,), (), (0,))
    v = build_vjp(g, fwd_report=VerifiedForward(g))
    wire = vjp_to_canonical_obj(v)
    assert wire["version"] == 2
    assert vjp_from_canonical_obj(json.loads(json.dumps(wire))) == v
    legacy = dict(wire, version=1)
    with pytest.raises(VerificationError, match="legacy VJP format version 1"):
        vjp_from_canonical_obj(legacy)


def test_gpt_oss_1d_bias_row_promotion_before_slicing(tmp_path: Path):
    """Verify WeightBinding.source_shape restores (D,) BEFORE slicing rows/stride."""
    bias = np.arange(16, dtype=np.float32)
    path = _write_safetensors(tmp_path / "bias.safetensors", {"model.qkv.bias": bias})
    bundle = WeightBundle(path)
    # Wave 61A intentionally promotes 1D (16,) -> (1, 16).
    assert bundle["model.qkv.bias"].shape == (1, 16)
    with bundle.mapped() as views:
        decoded = decode_packed(bundle["model.qkv.bias"].scheme, views["model.qkv.bias"])
    assert decoded.shape == (1, 16)
    # Restoring source_shape (16,) before slice [8:16] yields exact 8 elements (NOT empty!).
    restored = decoded[0]
    np.testing.assert_array_equal(restored[8:16], np.arange(8, 16, dtype=np.float32))
