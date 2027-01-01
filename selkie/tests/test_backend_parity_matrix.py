"""Offline parity gate at each backend's actual admission boundary.

A plan is evidence of scheduling, not of a device implementation. Metal 3 and
NAX expose symbolic launch plans and a subset of native primitives. Their
training boundary is the target-specific checkpoint planner. CPU and ANE have
closed primitive vocabularies, so request backward entries there explicitly.
CUDA row launches require custom bindings. TPU planning works without JAX;
when installed, also check the Pallas dispatch and JAX training runtime.

Dtypes denote physical storage (including packed codes), CUDA training codec,
or optimizer parameter precision. For operators with fixed logical types, vary
the decoder projection in the same verified graph, retaining e.g. integer IDs.
"""
import ast
from dataclasses import replace
from functools import cache, partial
from importlib.util import find_spec
import re
from types import SimpleNamespace

import numpy as np
import pytest
from selkie.tests.graphs import mixing_block, routed_block

from selkie import autodiff as ad
from selkie.backends.apple_ane import mil_emit as ane, mil_verify
from selkie.backends.cpu_sme import runner as cpu
from selkie.backends.cuda_cute import emit as cuda, train_emit as cuda_train
from selkie.backends.metal3_simdgroup import emit as metal3
from selkie.backends.metal4 import compile_model as metal4, registry, train_emit as metal_train
from selkie.backends.metal4_nax import emit as nax, emit_generalized as general, superkernels
from selkie.backends.tpu_pallas import train_emit as tpu_train
from selkie.contracts import OrderPolicy, VerificationError
from selkie.dsl import DeploymentOverlay, PrecisionContract
from selkie.ir import AccessMode, ModelSpec, Schedule, WeightPack, WeightSpec
from selkie.lower import checkpointing, execution_plan as ep, plan, tpu_plan
from selkie.lower.check import verify_typed_kernel
from selkie.lower.dsl import _check_codec_support, lower_overlay_to_target
from selkie.lower.fusion import fuse_model
from selkie.model_sim import _geometry_hw, resolve_profile
from selkie.models import Qwen4Config, shortlist_decoder, llama3_8b, qwen4_35b_a3b
from selkie.ops import OpKind
from selkie.pack import repack_weights
from selkie.tests.test_full_model_dsl_compile import _micro_model, _tiny_decoder
from selkie.tests.test_metal4_nax import _gate
from selkie.verifier import verify_model_spec


# Independent witnesses. Never populate this from an enum, registry or emitter.
CASES = {
    OpKind.EmbeddingLookup: "llama", OpKind.RMSNorm: "llama",
    OpKind.Linear: "llama", OpKind.PositionalEncode: "llama",
    OpKind.CausalConv: "hybrid", OpKind.KVQuantCommit: "llama",
    OpKind.GQAAttention: "llama", OpKind.CrossBlockMix: "mixing",
    OpKind.GatedLowRankMix: "mixing", OpKind.TopKRouter: "moe",
    OpKind.GroupedMoE: "moe", OpKind.ElementwiseAct: "llama",
    OpKind.RowReduce: "mixing", OpKind.RecurrentCell: "mixing",
    OpKind.ShortlistGather: "draft", OpKind.StochasticSelect: "llama",
    OpKind.TreeVerifyCommit: "llama", OpKind.DeferredCarrier: "regions",
    OpKind.JoinReduce: "regions", OpKind.RegionEpoch: "regions",
    OpKind.GatedDeltaNet: "hybrid", OpKind.SparseIndexerAttention: "hybrid",
    OpKind.HyperConnection: "hybrid",
}
DTYPES = {"f32": np.float32, "f16": np.float16, "bf16": np.uint16,
          "fp8_e4m3fn": np.uint8, "w8a8": np.int8, "q4_g64": np.uint32}
# These codecs are covered separately for CUDA inference projections only.
CUDA_BLOCK_LINEAR = {"nvfp4": (16, 8, "fp8_e4m3fn"), "mxfp8": (32, 4, "ue8m0")}
METALS = {"metal4_nax": "m5_ultra_80c", "metal3_simdgroup": "m4_max_40c"}
BACKENDS = ("metal4", *METALS, "cpu_sme", "apple_ane", "tpu_pallas", "cuda_cute")
MODES = ("inference", "training")
DECODE = {OpKind.ShortlistGather, OpKind.StochasticSelect, OpKind.TreeVerifyCommit}


def _coverage(kinds):
    assert set(CASES) | {OpKind.CustomOp} == set(kinds), "unclassified OpKind"
    assert len(CASES) == 23 and len(DTYPES) == 6 and len(set(BACKENDS)) == 7


def test_coverage():
    _coverage(OpKind)


def _reject(fn, *args, match, **kwargs):
    """Only the production call can reject. Never validate a return inside this try."""
    try:
        fn(*args, **kwargs)
    except (VerificationError, ValueError, NotImplementedError, KeyError, TypeError) as error:
        assert re.search(match, str(error)), str(error)
        return
    raise AssertionError("FAIL_CLOSED admission returned silently")


def _kernel(source, entry=None):
    """Inspect the requested entry, excluding comments, helpers and sibling kernels."""
    assert isinstance(source, str) and source.strip(), "empty kernel"
    body = re.sub(r'/\*.*?\*/|//[^\n]*|^\s*#[^\n]*|"(?:[^"\\]|\\.)*"', "", source, flags=re.S | re.M)
    # The Metal emitter produces bare bodies with implicit buffer names.
    buffers = {"out", "dst", "active", "probs", "ids", "partials"}
    if entry:
        match = re.search(r"\bvoid\s+" + re.escape(entry) + r"\s*\(([^{}]*)\)\s*\{", body)
        assert match, f"missing kernel {entry}"
        buffers = set(re.findall(r"\*\s*(\w+)\s*(?=\[\[|,|$)", match[1]))
        body = body[match.end():]
        depth = 1
        for brace in re.finditer(r"[{}]", body):
            depth += 1 if brace[0] == "{" else -1
            if depth == 0:
                body = body[:brace.start()]
                break
        assert depth == 0, entry
        # Flash decoding and KV commit store through offsets into a buffer.
        aliases = re.findall(r"\b(\w+)\s*=\s*(?:reinterpret_cast<[^>]+>\()?([a-zA-Z_]\w*)\s*\+", body)
        buffers.update(alias for alias, base in aliases if base in buffers)
    # Require a read and a write. Some entries delegate the whole operation
    # to a device primitive, and the embedding-gradient clear only writes.
    read = re.search(r"\b\w+\s*\[[^;\]]+\](?!\s*=(?!=))|\bdot_q4_g64_warp\(", body)
    writes = re.findall(r"\b(\w+)(?:->\w+)?\s*\[[^;\[\]]+\]\s*[-+*/|]?=(?!=)\s*[^\s{};]", body)
    writes += re.findall(r"\bflag_nonfinite\((\w+)\)", body)
    # Sparse attention delegates all Q/K/V reads and the output store.
    gather = re.search(r"\bsparse_gqa_gather_device<\d+>\(q\+qi,k\+ki,v\+ki,[^;]+,out\+qi,lane\);", body)
    if gather and {"q", "k", "v", "out"} <= buffers:
        return
    primitive = re.search(r"\b(?:op\.run|sparse_gqa_gather_device<\d+>|hyper_connection_read_device|gated_deltanet_verify_journal_device<\d+>)"
                          r"\([^;]+,[^;]+,[^;]+\);", body)
    if primitive and buffers.intersection(re.findall(r"\b\w+\b", body)):
        return
    clear = entry and entry.startswith("train_clear_embedding_grad_")
    assert buffers.intersection(writes) and (read or clear), ("stub kernel", entry, body[-160:])


@cache
def _model(family, codec):
    if family == "llama":
        return llama3_8b(layers=1, d_model=64, n_heads=2, kv_heads=1, head_dim=32,
                         ffn_dim=128, vocab=96, max_len=16, max_verify_m=4,
                         codec=codec, kv_codec="fp8" if codec == "fp8_e4m3fn" else "bf16")
    if family == "moe":
        return _tiny_decoder("qwen3", codec)
    model = {
        "draft": lambda: shortlist_decoder(tiny=True),
        "mixing": mixing_block,
        "regions": _micro_model,
        "hybrid": lambda: qwen4_35b_a3b(Qwen4Config.tiny()),
        "routed": routed_block,
    }[family]()
    head, = (o for o in model.post_ops if o.op is OpKind.Linear)
    typed = replace(head, attrs=tuple(sorted(dict(head.attrs, codec=codec).items())))
    group = 64 if codec == "q4_g64" else 0
    packs = tuple(replace(p, weights=tuple(
        replace(w, codec=codec, group_size=group) if w.name == head.weights[0] else w
        for w in p.weights)) for p in model.weight_packs)
    return replace(model, weight_packs=packs,
                   post_ops=tuple(typed if o is head else o for o in model.post_ops))


def _node(model, kind):
    nodes = model.post_ops if kind is OpKind.Linear else model.ops
    return next(o for o in nodes if o.op is kind)


def _metal4(model, node, codec):
    if CASES[node.op] == "routed":
        graph = fuse_model(model, enabled_rules=())
        region = next(r for r in graph.ops if r.ops == (node,))
        tensors = {t.name: t for o in model.ops for t in o.outputs}
        layout = metal4._Layout(graph, None, model.max_len, tensors, True)
        ctx = registry.EmitContext(graph, layout, metal4.kernels.Tape(layout, 1, "ar"),
                                   "target_ar", False, tensors, {s.name: s for s in model.state_slots})
        with pytest.raises(registry.MissingEmitter, match="no emitter for op:" + node.op.value):
            registry.DEFAULT_REGISTRY.resolve_region(region, ctx)
        _reject(registry.emit_generic, region, ctx, match=node.op.value)
        return

    tape, codecs, deltas = _metal4_tape(model)
    target = node if node.op in (OpKind.EmbeddingLookup, OpKind.GroupedMoE) else _node(model, OpKind.Linear)
    weights = dict(codecs)
    assert all(weights[w] == codec for w in target.weights)
    ep.verify_execution_plan(tape)
    launches = {op.kernel_id for e in tape.epochs for op in e.ops if isinstance(op, ep.LaunchNode)}
    emitted = {key for op, key in deltas if op == node}
    assert emitted and emitted <= launches, node.op_id
    kernels = {k.kernel_id: k for k in tape.kernels}
    for key in emitted:
        _kernel(kernels[key].msl_source, kernels[key].entry_name)


@cache
def _metal4_tape(model):
    # Record each single-op emitter's own tape delta during one compilation.
    # A neighboring op's nonempty shader must never cover a dropped operation.
    deltas = []

    def observe(entry):
        def emit(region, ctx):
            start = len(ctx.tape.ops)
            entry.emitter(region, ctx)
            if len(region.ops) == 1:
                deltas.extend((region.ops[0], op[1]) for op in ctx.tape.ops[start:])
        return replace(entry, emitter=emit)

    default = registry.DEFAULT_REGISTRY
    traced = replace(default, entries=tuple(map(observe, default.entries)))
    compiled = metal4.compile_model_metal4(model, buckets=(1,), enabled_rules=(), registry=traced)
    codecs = tuple((w, desc.physical_codec) for w, desc in compiled.weight_descs.items())
    return compiled.execution_plan, codecs, tuple(deltas)


@cache
def _metal_report(backend, model):
    return lower_overlay_to_target(model, DeploymentOverlay(), METALS[backend], ctx=8)


def _metal_plan(backend, model, node, codec):
    report = _metal_report(backend, model)
    assert report.backend == backend
    tape = report.execution_plan
    ep.verify_execution_plan(tape)
    launches = {op.op_id: op for e in tape.epochs for op in e.ops if isinstance(op, ep.LaunchNode)}
    kernels = {k.kernel_id: k for k in tape.kernels}
    for op in (node, _node(model, OpKind.Linear)):
        name = op.op_id
        launch = launches[name]
        signature = kernels[launch.kernel_id].source_key
        assert op.op.value in signature and min(*launch.grid, *launch.threads) > 0
        assert any(b.access is AccessMode.WRITE for b in launch.bindings)
        if op.op in (OpKind.Linear, OpKind.EmbeddingLookup, OpKind.GroupedMoE):
            assert codec in signature
    if backend == "metal3_simdgroup":
        if node.op is OpKind.Linear and codec == "w8a8":
            _kernel(metal3.emit_w8a8_simdgroup_i32_drain())
        elif node.op is OpKind.Linear and codec == "q4_g64":
            _kernel(metal3.emit_draft_q4_ring_metal3(linear=True))
        elif node.op is OpKind.GQAAttention:
            if codec == "fp8_e4m3fn":
                _kernel(metal3.emit_flash_decoding_metal3())
            elif codec == "q4_g64":
                _kernel(metal3.emit_draft_q4_ring_metal3())
            elif codec == "bf16":
                _kernel(metal3.emit_prefill_attention_metal3())
    elif node.op is OpKind.Linear:
        if codec == "w8a8":
            verify = partial(verify_typed_kernel, build_typed_kernel=superkernels.o_gate_nax_n64)
            checked = verify(_gate(4, 1))
            _, body, meta = nax.emit_checked(checked, verify_typed_kernel=verify)
            assert meta["grid"] == checked.grid
            _kernel(body)
        elif codec == "bf16":
            _kernel(general.emit_bf16_linear(4, 64, 64))
        elif codec == "q4_g64":
            _kernel(general.emit_q4_g64_linear(4, 64, 64))
    elif node.op is OpKind.PositionalEncode:
        rope = dict(node.attrs)
        heads = dict(_node(model, OpKind.GQAAttention).attrs)
        _kernel(general.emit_rope_qk_norm(heads["H"], heads["KV"], rope["head_dim"],
                                          rope["rotary_dim"], rope["theta"], llama3_scaling=rope["scaling"]))
    elif node.op is OpKind.TopKRouter:
        router = dict(node.attrs)
        _kernel(general.emit_router_and_swiglu(router["E"], router["K"], model.d_model, norm=router["norm"]))
    elif node.op is OpKind.KVQuantCommit:
        cache_codec = "fp8" if codec == "fp8_e4m3fn" else codec
        if cache_codec in ("bf16", "fp8"):
            _kernel(general.emit_kv_ring_or_bf16_commit(1, 64, codec=cache_codec))
        else:
            _reject(general.emit_kv_ring_or_bf16_commit, 1, 64, codec=cache_codec, match="cache codec")


def _cpu(kind, dtype, backward_entry):
    # The round ABI (not the separate standalone GEMM convenience API).
    formats = {"f32": "fp32_gemm", "bf16": "bf16_gemm", "w8a8": "int8_gemm"}
    entry = {OpKind.Linear: formats.get(dtype, "fp32_gemm"), OpKind.RMSNorm: "rmsnorm",
             OpKind.ElementwiseAct: "swiglu"}.get(kind, kind.value)
    if backward_entry:
        entry = backward_entry
    dt = np.dtype(DTYPES[dtype])
    out = "int32" if entry == "int8_gemm" else "float32"
    ctrl = ep.StorageClass.CTRL_IO
    slots = (ep.BufferSlot(0, "control", ctrl, 256),
             ep.BufferSlot(1, "output", ctrl, 16, dtype=out, shape=(2, 2)),
             *(ep.BufferSlot(i, name, ep.StorageClass.EPISODE_RW, 4 * dt.itemsize,
                             dtype=dt.name, shape=(2, 2)) for i, name in ((2, "x"), (3, "w"))))
    reads = (2,) if entry == "rmsnorm" else (2, 3)
    bindings = tuple(ep.BufferBinding(i, slot, 0, AccessMode.READ) for i, slot in enumerate(reads))
    bindings += (ep.BufferBinding(len(reads), 1, 0, AccessMode.WRITE),)
    launch = ep.LaunchNode(kind.value, entry, (1, 1, 1), (1, 1, 1), 0, bindings)
    epochs = (ep.EpochStep(0, False, ep.BarrierKind.NONE, (), (launch,)),)
    artifact = ep.KernelArtifactRef(entry, entry, "cpu")
    tape = ep.build_execution_plan(1, slots, epochs, (artifact,), rcb_slot=0, out_slot=1)
    # compile_buckets only needs static plan data. Avoid building a native extension.
    runner = cpu.CpuSmeRunner.__new__(cpu.CpuSmeRunner)
    if backward_entry or kind not in (OpKind.Linear, OpKind.RMSNorm, OpKind.ElementwiseAct):
        _reject(runner.compile_buckets, (tape,), match="unsupported CPU launch")
    elif dtype not in (formats if kind is OpKind.Linear else ("f32",)):
        _reject(runner.compile_buckets, (tape,), match="invalid typed CPU binding")
    else:
        compiled = runner.compile_buckets((tape,))
        assert compiled.plans == (tape,) and compiled.mode == "cpu"
        name, bound = cpu._launch_spec(tape, launch)
        assert name == entry and tuple(b for b, _, _ in bound) == bindings
        assert bound[0][1] == dt and bound[-1][1] == np.dtype(out)


def _ane(kind, dtype, backward_entry):
    if backward_entry or kind not in (OpKind.Linear, OpKind.ElementwiseAct):
        shape = (1, 4, 1, 32)
        entry = backward_entry or kind.value
        op = ane.MilOp(entry, "y", ("x",), shape)
        _reject(ane._render, shape, (), (op,), match="unsupported MIL operation " + entry)
        return
    eye = np.eye(4, dtype=np.float16)
    linear = kind is OpKind.Linear
    package = ane.emit_linear_chain([2 * eye]) if linear else ane.emit_swiglu_block(eye, eye, eye)
    assert " = conv(" in package.mil_text
    if not linear:
        products = package.mil_text.count(" = mul(")
        assert (" = silu(" in package.mil_text and products == 1 or
                " = sigmoid(" in package.mil_text and products == 2)
    x = np.ones(package.input_shape, dtype=DTYPES[dtype])
    if dtype != "f16":
        _reject(mil_verify.eval_mil_numpy, package, x, match="finite FP16 input")
    else:
        # Execute the verified MIL text and blob on nonconstant input. An
        # identity or a constant writer must fail even with valid metadata.
        x = np.linspace(-1, 1, x.size, dtype=np.float16).reshape(x.shape)
        y = mil_verify.eval_mil_numpy(package, x)
        assert y.dtype == np.float16 and y.shape == package.output_shape
        values = x.astype(np.float32)
        expected = 2 * values if linear else values**2 / (1 + np.exp(-values))
        np.testing.assert_allclose(y, expected, atol=1e-3)


def _cuda(model, node, codec, *, arch="sm90"):
    kind = node.op
    specialized = {OpKind.GatedDeltaNet, OpKind.SparseIndexerAttention,
                   OpKind.HyperConnection}
    if kind in specialized:
        # CUDA specializes the full head widths.
        model = qwen4_35b_a3b(layers=4)
        node = _node(model, kind)
        if kind is OpKind.HyperConnection:
            node = next(o for o in model.ops if o.op is kind and dict(o.attrs)["mode"] == "read")
    weights = {w.name: w for p in model.weight_packs for w in p.weights}
    widths = {t.name: t.shape[-1] for o in model.ops for t in o.outputs if t.shape}
    dtypes = {t.name: t.dtype for o in model.ops for t in o.outputs}
    attrs = dict(node.attrs)
    if kind is OpKind.GQAAttention:
        attrs["kv_codec"] = codec
    node = replace(node, attrs=tuple(sorted(attrs.items())))

    def launches():
        return tuple(plan._physical_kernels(node, Schedule(), 1, 1, widths, weights, arch, 1,
                                            input_dtypes=dtypes))

    if CASES[kind] in ("regions", "routed"):
        _reject(launches, match="unsupported CUDA operation " + kind.value)
        return
    if kind is OpKind.Linear and codec == "f32":
        _reject(launches, match="unsupported CUDA linear codec")
        return
    if kind is OpKind.GQAAttention and codec not in ("bf16", "fp8_e4m3fn"):
        _reject(launches, match="FP8 or BF16")
        return
    if kind is OpKind.GroupedMoE and codec not in ("bf16", "q4_g64"):
        _reject(launches, match="invalid grouped MoE")
        return
    stages = launches()
    assert stages and stages[0].op_id == node.op_id
    for stage in stages:
        plan.verify_cuda_geometry(stage.grid, stage.threads, stage.shared_bytes)
    if codec == "f32":
        _reject(cuda.emit_cute_dsl_descriptor, kind.value, arch, (64,), codec, match="supported codec")
    else:
        desc = cuda.emit_cute_dsl_descriptor(kind.value, arch, (64,), codec)
        assert desc.op_kind == kind.value and min(desc.cta_tile) > 0 and desc.mma_atom
    if kind is OpKind.Linear:
        emit = {"fp16": cuda.emit_dense_fp16_kernel, "bf16": cuda.emit_dense_bf16_kernel,
                "fp8_e4m3fn": cuda.emit_dense_fp8_kernel, "w8a8": cuda.emit_dense_w8a8_kernel,
                "nvfp4": cuda.emit_dense_nvfp4_kernel, "mxfp8": cuda.emit_dense_mxfp8_kernel,
                "q4_g64": cuda.emit_q4_g64_linear_kernel}[codec]
        source = emit(arch, *stages[0].kernel_shape)
    elif kind is OpKind.GroupedMoE:
        source = cuda.emit_grouped_moe_kernel(arch, attrs["E"], attrs["K"], model.d_model,
                                              attrs["f"], codec=codec)
        assert len(stages) == 3
    elif kind is OpKind.GQAAttention:
        source = cuda.emit_flash_decoding_kernel(arch, attrs["H"], attrs["KV"], attrs["HD"],
                                                 kv_codec=codec, splits=1)
        assert len(stages) == 2
    elif kind in specialized or kind is OpKind.CausalConv:
        source = cuda.emit_qwen4_kernels(arch)
    else:
        assert len(stages) == 1 and stages[0].kernel_name == kind.name
        assert stages[0].grid == (1, 1, 1) and stages[0].threads == (32, 1, 1)
        return
    for stage in stages:
        _kernel(source, stage.kernel_name)


@pytest.mark.parametrize("arch", ["sm100", "sm103"])
@pytest.mark.parametrize("codec", CUDA_BLOCK_LINEAR)
def test_cuda_block_linear_inference(arch, codec):
    from selkie.backends.cuda_cute import build_cuda_graph_plan

    model = _model("llama", codec)
    node = _node(model, OpKind.Linear)
    _cuda(model, node, codec, arch=arch)
    physical = plan.lower(model)
    stage, = plan.cuda_launches(physical, arch, 4, 1)[node.op_id]
    group, _, scale = CUDA_BLOCK_LINEAR[codec]
    assert stage.weight_layouts == ((codec, scale),)
    assert stage.kernel_name == "selkie_dense_" + codec
    assert (stage.grid, stage.threads, stage.shared_bytes) == ((96, 4, 1), (32, 1, 1), 0)
    emit = getattr(cuda, f"emit_dense_{codec}_kernel")
    source = emit(arch, 4, 96, 33 * group, pdl_overlap=True)
    body = source.split("void " + stage.kernel_name + "(")[1]
    assert "const __nv_bfloat16* x" in body and "__nv_bfloat16* out" in body
    assert "selkie_warp_sum(acc)" in body and "bf16_fence(y)" in body
    assert "cudaGridDependencySynchronize" in body and "cudaTriggerProgrammaticLaunchCompletion" in body
    if codec == "nvfp4":
        assert "nvfp4_dot16_f32(row, words + i*2, scales[i], 2688.f)" in body
    else:
        assert "mxfp8_dot32_f32(row," in body and "words + i*8" in body
        assert 'asm("mul.rn.f32' in source and "mxfp8_scale_antiftz(scale)" in source

    graph = build_cuda_graph_plan(physical, arch=arch)
    nodes = tuple(replace(n, grid=(12, 1, 1)) if n.op_id == node.op_id else n for n in graph.nodes)
    _reject(replace, graph, nodes=nodes, match="disagrees with emitted kernel geometry")


@pytest.mark.parametrize("codec", CUDA_BLOCK_LINEAR)
def test_cuda_block_linear_rejections(codec):
    model = _model("llama", codec)
    node = _node(model, OpKind.Linear)
    emit = getattr(cuda, f"emit_dense_{codec}_kernel")
    group, _, _ = CUDA_BLOCK_LINEAR[codec]
    _reject(_cuda, model, node, codec, match="sm100 or sm103")
    _reject(emit, "sm90", 1, 2, 64, match="sm100 or sm103")
    _reject(emit, "sm103", 1, 2, group + 1, match="complete codec groups")
    _reject(plan.verify_cuda_linear, "sm103", codec, Schedule(split_k=2), match="split-K")
    _reject(plan.kernel_launch_geometry, "dense_" + codec, (1, 2, 64), split_k=2, match="split-K")
    bad = replace(node, outputs=(replace(node.outputs[0], dtype="fp16"),))
    _reject(_cuda, model, bad, codec, arch="sm103", match="BF16")
    post = tuple(replace(op, outputs=(replace(op.outputs[0], dtype="f32"),))
                 if op.outputs[0].name == node.inputs[0] else op for op in model.post_ops)
    _reject(_cuda, replace(model, post_ops=post), node, codec, arch="sm103", match="BF16")


@pytest.mark.parametrize("arch", ["sm100", "sm103"])
@pytest.mark.parametrize("codec", CUDA_BLOCK_LINEAR)
def test_cuda_block_linear_pack(arch, codec):
    group, per_word, scale = CUDA_BLOCK_LINEAR[codec]
    n, k = 3, group * 3
    w = WeightSpec("proj", (n, k), codec, group, scale)
    spec = ModelSpec("weights", 8, 64, 1, 4, 1, (WeightPack(0, "head_embed", (w,)),),
                     (), (), (), ())
    words = np.arange(n * k // per_word, dtype=np.uint32).reshape(n, -1)
    scales = np.arange(n * k // group, dtype=np.uint8).reshape(n, -1)
    scales[0, 1] = 254
    packed = {}
    arena = SimpleNamespace(put=packed.__setitem__, seal=lambda: None)
    repack = partial(repack_weights, spec, profile=SimpleNamespace(schedule_arch=arch), arena=arena)
    pack, = repack({w.name: (words, scales)})
    assert pack.layout_tag == arch + "_packed"
    for src, dst in zip((words, scales), packed.pop(w.name), strict=True):
        np.testing.assert_array_equal(dst, src)
        assert not np.shares_memory(dst, src)
    for shard in ((words,), (words, scales, scales), (words.astype(np.int32), scales),
                  (words[:-1], scales), (words, scales[:-1]), (words, scales.astype(np.uint16))):
        _reject(repack, {w.name: shard}, match="linear shard")
    for bad in ((127, 255) if codec == "nvfp4" else (255,)):
        corrupt = scales.copy()
        corrupt[1, 2] = bad
        _reject(repack, {w.name: (words, corrupt)}, match="nonfinite .*scale")
    if codec == "mxfp8":
        words[1, 2] = 0xff000000
        _reject(repack, {w.name: (words, scales)}, match="nonfinite MXFP8 code")
    assert not packed


@cache
def _tpu_tape(model):
    return tpu_plan.lower_tpu_execution_plan(model, resolve_profile("tpu_v6e_1"))


def _tpu(model, node, codec):
    profile = resolve_profile("tpu_v6e_1")
    tape = _tpu_tape(model)
    tpu_plan.verify_tpu_execution_plan(tape, profile)
    launches = {op_id: launch for launch in tape.launches for op_id in launch.op_ids}
    head = launches[_node(model, OpKind.Linear).op_id]
    assert head.weight_layouts[0][0] == codec
    assert head.family == ("w8a8_dense" if codec == "w8a8" else "dense")
    launch = launches[node.op_id]
    assert launch.schedule.kernel == launch.family and min(launch.grid) > 0 and launch.vmem_bytes > 0
    if node.op is OpKind.SparseIndexerAttention:
        assert launch.family == "sparse_indexer_attn" and launch.budget == dict(node.attrs)["budget"]
    if node.op in (OpKind.EmbeddingLookup, OpKind.GroupedMoE):
        assert tuple(c for c, _ in launch.weight_layouts) == (codec,) * len(node.weights)
    if find_spec("jax") is not None:
        from selkie.backends.tpu_pallas import emit as pallas

        expected = {OpKind.GQAAttention: "flash_attn_fp8_kv", OpKind.GroupedMoE: "ragged_gmm_moe",
                    OpKind.GatedDeltaNet: "verify_delta", OpKind.SparseIndexerAttention: "sparse_indexer_attn"}
        if codec == "w8a8":
            expected[OpKind.Linear] = "w8a8_dense"
        if node.op in expected:
            options = {"codec": codec} if node.op is OpKind.GroupedMoE else {}
            bound = pallas.emit(launch, interpret=True, **options)
            assert bound.func.__name__ == expected[node.op] == launch.family
            assert bound.keywords["interpret"] is True
            if node.op is OpKind.SparseIndexerAttention:
                assert bound.keywords["budget"] == launch.budget
                _reject(pallas.emit, launch, budget=launch.budget + 4, match="budget disagrees")
            if node.op is OpKind.GroupedMoE and codec not in ("q4_g64", "bf16"):
                _reject(bound, np.ones((1, 64)), np.ones((4, 64, 64)),
                        np.array([[0]], np.int32), np.ones((1, 1)), match="unsupported expert codec")
        else:
            _reject(pallas.emit, launch, match="no Pallas kernel for " + repr(launch.family))
        if node.op is OpKind.Linear and codec != "w8a8":
            dense = pallas.emit("w8a8_dense", interpret=True)
            storage = np.float16 if codec == "fp16" else DTYPES[codec]
            _reject(dense, np.ones((1, 8), np.int8), np.ones((2, 8), storage),
                    match="INT8 projection shape, dtype")


@cache
def _graph(model, precision):
    opt = ad.OptimizerSpec(kind="adamw", param_dtype=precision, emb_lr_scale=1., mup_width_scale=False)
    return ad.build_training_graph(model, seq_len=4, opt=opt)


@cache
def _jax_program(source):
    """Check both public paths even on hosts without the optional JAX runtime."""
    module = ast.parse(source)
    functions = {s.name: s for s in module.body if isinstance(s, ast.FunctionDef)}
    # train_step applies the optimizer. The step returned by the builder is
    # the entry that exposes the gradient dictionary to callers.
    build = functions["_build_step"]
    run = next(s for s in build.body if isinstance(s, ast.FunctionDef) and s.name == "run")
    for fn, size in ((functions["train_step"], 4), (run, 2)):
        returns = [s.value for s in ast.walk(fn) if isinstance(s, ast.Return)]
        assert returns, f"stub {fn.name}"
        for result in returns:
            # The gradient path optionally appends expert counts.
            paths = [(result.orelse, size), (result.body, size + 1)] if (
                fn is run and isinstance(result, ast.IfExp)) else [(result, size)]
            for value, arity in paths:
                assert (isinstance(value, ast.Tuple) and len(value.elts) == arity
                        and all(isinstance(x, ast.Name) for x in value.elts)), f"stub {fn.name}"
    return next(ast.literal_eval(s.value) for s in module.body
                if isinstance(s, ast.Assign) and s.targets[0].id == "PROGRAM")


def _jax_step(source, graph):
    """Run one tiny CPU example through the emitted gradient and optimizer paths."""
    import jax

    module = {}
    exec(compile(source, "<training module>", "exec"), module)
    rng = np.random.default_rng(123)
    params = {w.name: rng.normal(0., .05, w.shape).astype(np.float32) if len(w.shape) > 1
              else np.ones(w.shape, np.float32) for w in graph.canonical_weights}
    tokens = np.array([[2, 3, 4, 5]], np.int32)
    args = params, tokens, tokens + 1
    with jax.default_device(jax.devices("cpu")[0]):
        loss, grads = jax.jit(module["build_jax_training_step"]())(*args)
        assert loss is not None and np.shape(loss) == () and np.isfinite(loss), "expected finite scalar loss"
        assert isinstance(grads, dict) and grads and grads.keys() == params.keys(), "missing gradients"
        ref_loss, ref_grads = ad.eval_training_step_numpy(graph, *args)
        np.testing.assert_allclose(loss, ref_loss, rtol=1e-5)
        for key, grad in grads.items():
            assert grad.shape == params[key].shape and np.isfinite(grad).all(), key
            np.testing.assert_allclose(grad, ref_grads[key], atol=1e-5, rtol=1e-4, err_msg=key)
        step_loss, updated, state, metrics = jax.jit(module["train_step"])(*args)
        np.testing.assert_allclose(step_loss, ref_loss, rtol=1e-5)
        assert updated.keys() == params.keys() and metrics["finite"] and int(state["step"]) == 1


def _training(backend, model, kind, codec, dtype):
    # CUDA has a separate compute codec. For quantized checkpoints retain
    # BF16 optimizer parameters and additionally test direct dtype admission.
    precision = codec if codec in ("fp16", "bf16", "f32") else "bf16"
    graph = _graph(model, precision)
    if precision != codec:
        _reject(ad.OptimizerSpec, param_dtype=codec, match="FP32 master and gradient")

    if kind in DECODE:
        # The graph builder strips the inference suffix by design. Explicitly
        # requesting the op in the training tape must fail verification.
        assert all(op.op is not kind for op in graph.forward_ops)
        graph = replace(graph, forward_ops=(*graph.forward_ops, _node(model, kind)))
        if backend in (*METALS, "cpu_sme", "apple_ane"):
            _reject(ad.verify_training_graph, graph, match="invalid forward SSA")
            if backend in METALS:
                return
    else:
        node = next(o for o in graph.forward_ops if o.op is kind)
        backward = next(b for b in graph.backward_ops if b.fwd_op_id == node.op_id)
        assert backward.op is kind and backward.grad_inputs

    if backend in ("cpu_sme", "apple_ane"):
        # Decode-only entries must also fail at the primitive boundary.
        entry = kind.value if kind in DECODE else backward.op_id
        (_cpu if backend == "cpu_sme" else _ane)(kind, dtype, entry)
    elif backend == "metal4":
        reason = ("invalid forward SSA" if kind in DECODE else
                  "allow_dense_projection" if precision == "bf16" else "requires BF16")
        _reject(metal_train.emit_metal4_training_tape, graph, match=reason)
    elif backend in METALS:
        profile = resolve_profile(METALS[backend])
        if backend == "metal3_simdgroup" and precision == "bf16":
            # No native BF16 atom here. Check admission before pricing a VJP.
            _reject(_check_codec_support, (precision,), PrecisionContract(), _geometry_hw(profile),
                    match="unsupported precision bf16")
            return
        remat = checkpointing.solve_remat(graph, profile, policy="per_layer")
        assert remat.peak_act_bytes > 0 and remat.recompute_op_ids and remat.graph_fingerprint
        live = checkpointing.analyze_liveness(graph)
        intervals = {name: (first, last) for name, first, last in live.intervals}
        step = len(graph.forward_ops) + graph.backward_ops.index(backward)
        for name in backward.grad_inputs:
            first, last = intervals[name]
            assert first <= step <= last
    elif backend == "cuda_cute":
        compute = "fp8" if codec == "fp8_e4m3fn" else codec
        if compute not in ("bf16", "fp8"):
            _reject(cuda_train.emit_cuda_training_plan, graph, codec=compute, match="bf16 or fp8 training")
        elif kind in DECODE:
            _reject(cuda_train.emit_cuda_training_plan, graph, codec=compute, match="invalid forward SSA")
        else:
            result = cuda_train.emit_cuda_training_plan(graph, codec=compute)
            jobs = {d.op_id: d for d in result.descriptors}
            for op, phase in ((node, "fwd"), (backward, "dx")):
                job = jobs[op.op_id]
                assert (job.phase, job.op_kind, job.codec) == (phase, kind.value, compute)
                assert job.mma_atom and job.threads > 0 and min(job.shape) > 0
            source = cuda_train.emit_cuda_training_source(result)
            _kernel(source, "selkie_train_ce_bwd")
            assert "SELKIE_CHECK(run(i, launch))" in source
    else:
        assert backend == "tpu_pallas"
        args = graph, None, ad.ShardingPlan()
        if kind in DECODE:
            _reject(tpu_train.emit_jax_training_module, *args, match="invalid forward SSA")
            return
        source = tpu_train.emit_jax_training_module(*args)
        program = _jax_program(source)
        assert program["optimizer"]["param_dtype"] == precision
        outputs = tuple(t.name for t in node.outputs)
        assert any(row[:2] == (kind.value, node.inputs) and row[3] == outputs for row in program["tape"])
        if kind is OpKind.Linear and codec == "bf16" and find_spec("jax") is not None:
            _jax_step(source, graph)
        if CASES[kind] == "regions" and find_spec("jax") is not None:
            # These ops currently serialize into PROGRAM but have no runtime rule.
            xs = [np.zeros((1, 4, model.d_model), np.float32) for _ in node.inputs]
            _reject(tpu_train._run_op, kind.value, dict(node.attrs), node.inputs, outputs,
                    True, xs, (), match="Unsupported training operator " + kind.value)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", CASES, ids=lambda k: k.value)
def test_backend_parity_matrix(kind, dtype, backend, mode):
    codec = "fp16" if dtype == "f16" else dtype
    model = _model(CASES[kind], codec)
    node = _node(model, kind)
    if kind in (OpKind.KVQuantCommit, OpKind.GQAAttention):
        key = "codec" if kind is OpKind.KVQuantCommit else "kv_codec"
        if codec in ("bf16", "fp8_e4m3fn"):
            assert dict(node.attrs)[key] == ("fp8" if codec == "fp8_e4m3fn" else codec)
        else:
            visit, = model.visits
            bad = replace(node, attrs=tuple(sorted({**dict(node.attrs), key: codec}.items())))
            ops = tuple(bad if o is node else o for o in visit.ops)
            _reject(verify_model_spec, replace(model, visits=(replace(visit, ops=ops),)),
                    match="unsupported codec")
    if mode == "training":
        _training(backend, model, kind, codec, dtype)
    elif backend == "cpu_sme":
        _cpu(kind, dtype, None)
    elif backend == "apple_ane":
        _ane(kind, dtype, None)
    elif backend == "metal4":
        _metal4(model, node, codec)
    elif backend in METALS:
        _metal_plan(backend, model, node, codec)
    elif backend == "cuda_cute":
        _cuda(model, node, codec)
    else:
        assert backend == "tpu_pallas"
        _tpu(model, node, codec)


@pytest.mark.parametrize("budget", [4, 32])
def test_tpu_sparse_budget_survives_lowering(budget):
    profile = resolve_profile("tpu_v6e_1")
    model = qwen4_35b_a3b(Qwen4Config.tiny(budget=budget))
    tape = tpu_plan.lower_tpu_execution_plan(model, profile)
    tpu_plan.verify_tpu_execution_plan(tape, profile)
    node = _node(model, OpKind.SparseIndexerAttention)
    launch, = (x for x in tape.launches if node.op_id in x.op_ids)
    assert launch.family == "sparse_indexer_attn" and launch.budget == budget
    assert ("packed_kv_gather" in launch.schedule.phases) == (budget < model.max_len)
    assert all(x.budget is None for x in tape.launches if x is not launch)
    for change in (dict(budget=None), dict(budget=budget + 4), dict(family="unknown_attention")):
        launches = tuple(replace(x, **change) if x is launch else x for x in tape.launches)
        _reject(tpu_plan.verify_tpu_execution_plan, replace(tape, launches=launches), profile,
                match="noncanonical TPU execution plan")


@pytest.mark.parametrize("attrs, reason", [
    (dict(budget=0), "invalid budget"), (dict(budget=4.0), "invalid budget"),
    (dict(budget=5), "invalid sparse index dimensions"), (dict(kv_codec="f32"), "unsupported codec"),
])
def test_tpu_sparse_budget_admission(attrs, reason):
    def lower():
        model = qwen4_35b_a3b(Qwen4Config.tiny(**attrs))
        return tpu_plan.lower_tpu_execution_plan(model, resolve_profile("tpu_v6e_1"))

    _reject(lower, match=reason)


@pytest.mark.parametrize("order", [OrderPolicy.EXACT, OrderPolicy.BOUNDED])
def test_metal_unpack_solver_emission(order, monkeypatch):
    from unittest.mock import Mock
    from selkie.backends.metal4 import fp16_unpack_kernels as unpack
    from selkie.hw_knowledge import UnpackLaw
    from selkie.lower.hw_solver import select_unpack_mode

    hw = resolve_profile("m5_ultra_80c").knowledge
    laws = (UnpackLaw("nvfp4", 8, "native_fp4", rel_speedup=3.),
            UnpackLaw("nvfp4", 4, "lazy_h4", exact_order=False, rel_speedup=2.),
            UnpackLaw("nvfp4", 2, "rb2_f4", rel_speedup=1.5))
    hw = replace(hw, execution=replace(hw.execution, unpack_laws=laws))
    solver = Mock(wraps=select_unpack_mode)
    monkeypatch.setattr(unpack, "select_unpack_mode", solver)
    source = unpack.emit_ms_nvfp4_lazy_kernels(profile_or_hw=hw, order=order)
    modes = ("rb2_f4", "rb2_f4", "stock_f32", "stock_f32") if order is OrderPolicy.EXACT else (
        "lazy_h4", "lazy_h4", "lazy_h4", "stock_f32")
    for rows in (1, 2, 4, 8):
        solver.assert_any_call(hw, codec="nvfp4", rows=rows, order=order,
                               supported_modes=unpack.VALID_UNPACK_MODES)
    for entry, gate in (("gate", "true"), ("down", "false")):
        body = source.split(f"kernel void ms_nvfp4_{entry}_lazy(")[1].split("}")[0]
        calls = re.findall(r"if \(len <= (\d+)u\) return (nvfp4[^()]+)\(", body)
        assert calls == [(str(rows), f"nvfp4<{gate}>" if mode == "stock_f32"
                          else f"nvfp4_{mode}<{gate}, {rows}>")
                         for rows, mode in zip((1, 2, 4, 8), modes, strict=True)]
    _reject(unpack.ms_nvfp4_lazy_kernel_src, "native_fp4", match="unknown NVFP4 unpack mode")
    _reject(select_unpack_mode, hw, codec="nvfp4", rows=8, order=order,
            supported_modes=("lazy_h4",), match="no supported unpack mode")


def test_metal_fp8_and_unknown_dtype():
    model = _model("llama", "fp8_e4m3fn")
    name, = _node(model, OpKind.Linear).weights
    weight, = (w for pack in model.weight_packs for w in pack.weights if w.name == name)
    codec, layout, (plane,) = metal4._encode(weight, np.ones(weight.shape, np.float32))
    assert (codec, layout) == ("fp8_e4m3fn", "dense")
    data = plane[-1]
    assert data.shape == weight.shape and data.dtype == np.uint8 and np.all(data == 56)
    _reject(metal4.compile_model_metal4, _model("regions", "invalid_precision"),
            match="invalid or duplicate weight|unsupported codec")


@pytest.mark.parametrize("arch, codec", [("sm80", "mxfp8"), ("sm90", "q4_g64"),
                                          ("sm90", "bf16"), ("sm90", "nvfp4")])
def test_cuda_fp8_activation_admission(arch, codec):
    _reject(cuda.emit_grouped_moe_kernel, arch, 4, 2, 64, 64, codec=codec,
            quantize_activations_fp8=True, match="FP8 activation quantization")


def test_cuda_fp8_activation_kernel():
    source = cuda.emit_grouped_moe_kernel("sm90", 4, 2, 64, 64, codec="mxfp8",
                                          quantize_activations_fp8=True)
    for phase in ("gate_up", "down", "reduce"):
        _kernel(source, "selkie_grouped_moe_" + phase)
    assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in source


@pytest.mark.parametrize("case", ["routed", "moe", "rope"])
def test_dense_projection_is_explicit(case):
    model = routed_block() if case == "routed" else _model(
        "llama" if case == "rope" else "moe", "bf16")
    if case == "rope":
        visit, = model.visits
        ops = tuple(replace(o, attrs=tuple(sorted(dict(o.attrs, theta=42.).items())))
                    if dict(o.attrs).get("mode") == "rope" else o for o in visit.ops)
        assert ops != visit.ops
        model = replace(model, visits=(replace(visit, ops=ops),))
    graph = _graph(model, "bf16")
    _reject(metal_train.emit_metal4_training_tape, graph, match="allow_dense_projection")
    tape = metal_train.emit_metal4_training_tape(graph, allow_dense_projection=True)
    assert tape.strict_labels and tape.plan.kernels and tape.backward_plan.kernels
    for plan_ in (tape.plan, tape.backward_plan):
        for kernel in plan_.kernels:
            _kernel(kernel.msl_source, kernel.entry_name)


def test_new_opcode_is_detected():
    with pytest.raises(AssertionError, match="unclassified OpKind"):
        _coverage((*OpKind, "NewOpcode"))


def test_silent_rejection_is_detected(monkeypatch):
    monkeypatch.setattr(cpu, "_launch_spec", lambda plan, op: None)
    with pytest.raises(AssertionError, match="returned silently"):
        test_backend_parity_matrix(OpKind.HyperConnection, "bf16", "cpu_sme", "inference")


@pytest.mark.parametrize("stub", ["", "pass", "// placeholder", "/* fake[0] = x; */",
                                  "extern \"C\" __global__ void selkie_dense_bf16() { /* pass */ }"])
def test_empty_emitter_is_detected(monkeypatch, stub):
    monkeypatch.setattr(cuda, "emit_dense_bf16_kernel", lambda *args: stub)
    with pytest.raises(AssertionError, match="kernel"):
        test_backend_parity_matrix(OpKind.Linear, "bf16", "cuda_cute", "inference")


@pytest.mark.parametrize("backend", ["cuda_cute", "metal4_nax", "apple_ane"])
@pytest.mark.parametrize("stub", ["int x = 1;", "int x[1]; x[0] = 1;"])
def test_local_assignment_is_not_a_kernel(monkeypatch, backend, stub):
    if backend == "cuda_cute":
        source = 'extern "C" __global__ void selkie_dense_bf16(float* out) { ' + stub + ' }'
        monkeypatch.setattr(cuda, "emit_dense_bf16_kernel", lambda *args: source)
    elif backend == "metal4_nax":
        monkeypatch.setattr(general, "emit_bf16_linear", lambda *args: stub)
    else:
        monkeypatch.setattr(ane, "_render", lambda *args: stub)
    with pytest.raises(AssertionError, match="stub kernel|conv"):
        test_backend_parity_matrix(OpKind.Linear, "f16" if backend == "apple_ane" else "bf16",
                                   backend, "inference")


@pytest.mark.parametrize("original", [
    "return loss, updated, state, metrics",
    "return (loss, grads, counts) if return_counts else (loss, grads)",
])
def test_missing_training_outputs_are_detected(monkeypatch, original):
    emit = tpu_train.emit_jax_training_module

    def broken(*args):
        source = emit(*args)
        assert source.count(original) == 1
        return source.replace(original, "return (None, None)")

    monkeypatch.setattr(tpu_train, "emit_jax_training_module", broken)
    with pytest.raises(AssertionError, match="stub train_step|stub run"):
        test_backend_parity_matrix(OpKind.Linear, "bf16", "tpu_pallas", "training")
