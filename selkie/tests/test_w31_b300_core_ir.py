"""CPU-only admission, graph provenance and replay checks for Blackwell."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from selkie import dsl, ir, verifier_core
from selkie.backends.cuda_cute import emit, graph_runner as gr, ops_cuh, kernel_utils, decode_helpers
from selkie.contracts import VerificationError
from selkie.hw_knowledge import ExecutionConstraints, StagingLaw
from selkie.lower import check, execution_plan as ep, plan, regions
from selkie.pack import _pack
from selkie.schedule import Schedule, load_nvidia_table, load_v4
from selkie.target import HARDWARE_PROFILES, nvidia_profile_from_table
from . import test_execution_plan as t

B200 = nvidia_profile_from_table("b200_sm100")
MIG = nvidia_profile_from_table("b300_sm103")
FULL = nvidia_profile_from_table("b300_full_sm103")
H100 = nvidia_profile_from_table("h100_sm90")
METAL = HARDWARE_PROFILES["m4_max_40c"]
TILE = ir.Tcgen05Tile(128, 128, 96, 1, "per_128", 128)
COUNTER = ep.BufferSlot(6, "iteration", ep.StorageClass.SCRATCH_TEMP, 128, dtype="uint32")
LOOP = ep.BoundedConditional("WHILE", 1, 6, 6)
INIT = ep.FillNode("init", t.OUT, 0, 128)
BODY = t._launch("body", ep.BufferBinding(0, t.WEIGHT, 0, t.READ),
                 ep.BufferBinding(1, t.OUT, 0, t.WRITE))


def _plan(*ops, cuda=None, profile=MIG, counter=COUNTER, **kwargs):
    epochs = tuple(o if type(o) is ep.EpochStep else t._epoch(i, o) for i, o in enumerate(ops))
    kernels = tuple(ep.KernelArtifactRef(o.kernel_id, o.kernel_id, o.kernel_id, cuda=cuda)
                    for e in epochs for o in e.ops if type(o) is ep.LaunchNode)
    return ep.build_execution_plan(8, (*t.SLOTS, counter), epochs, kernels, rcb_slot=t.RCB,
                                   out_slot=t.OUT, profile=profile, **kwargs)


def test_legacy_digests_and_nested_fields():
    assert ep.compute_plan_digest(t.hybrid.__wrapped__()) == (
        "a1cc7c9d7e629a891b896df84bc8d5f7bcdf755522c8fe8aeeba65031ce20d7c")
    assert ep.compute_plan_digest(t._build(t._epoch(0, t.OUTPUT))) == (
        "a7ed0cd3a692297d425584032573df56fde85a8e7f73a70331e386fe6d7411bf")
    base = _plan(INIT, BODY)
    cuda = ep.CudaResources("sm103", 0, 0, TILE)
    variants = [base, _plan(INIT, BODY, cuda=cuda),
                _plan(INIT, BODY, cuda=replace(cuda, tile=replace(TILE, tmem_cols=256)))]
    for c in (LOOP, replace(LOOP, max_iters=1), ep.BoundedConditional("IF", 1, 1, 6)):
        variants.append(_plan(INIT, replace(BODY, conditional=c)))
    assert len({p.plan_digest for p in variants}) == len(variants)


@pytest.mark.parametrize("group", [1, 2])
def test_tile_layout(group):
    assert ir.MemSpace.TMEM.value == "tmem" and "TMEM" not in ep.StorageClass.__members__
    tile = replace(TILE, cta_group=group, m=128 * group)
    tile.validate("sm103")
    replace(tile, n=256, scale_layout="per_k", tmem_cols=512).validate("sm103")
    replace(tile, k=64).validate("sm100")
    for change in (dict(n=256), dict(scale_layout="per_k"), dict(m=64), dict(k=32),
                   dict(n=64), dict(cta_group=True), dict(cta_group=3),
                   dict(tmem_cols=16), dict(tmem_cols=96), dict(tmem_cols=1024)):
        with pytest.raises(VerificationError):
            replace(tile, **change).validate("sm103")
    with pytest.raises(VerificationError, match="K96"):
        _plan(BODY, cuda=ep.CudaResources("sm100", 0, 0, tile), profile=B200)


def _recipe(regs, threads):
    spec = ir.KernelSpec("post_qkv_prep", None, (ir.TensorSpec("x", "float32", (128,)),),
                         (ir.TensorSpec("dst", "float32", (128,), space="device"),),
                         dict(m=1, h=2, kv=1), threads=threads, tg_stride=threads, est_vgprs=regs)
    schedule = Schedule(simdgroups=threads // 32)

    def build(spec, sched):
        return ir.kernel_recipe(spec, sched, grid=(4, 1, 1), sram={}, body=(), est_vgprs=regs)
    return replace(build(spec, schedule), spec=spec), build


def test_tmem_cannot_escape_kernel():
    kernel, build = _recipe(32, 128)
    valid = check.verify_typed_kernel(kernel, build_typed_kernel=build)
    bad = replace(kernel, buffers=(replace(kernel.buffers[0], space=ir.MemSpace.TMEM),))
    with pytest.raises(VerificationError, match="TMEM"):
        check.verify_typed_kernel(bad, build_typed_kernel=build)
    with pytest.raises(VerificationError, match="TMEM"):
        regions._derive(SimpleNamespace(bindings=()), replace(valid, kernel=bad), None)


@pytest.mark.parametrize("profile", [B200, MIG, FULL])
def test_cuda_caps_and_legacy_metadata(profile):
    limits = profile.knowledge.execution
    assert limits.tmem_bytes_per_sm == 262144
    old = limits.to_dict()
    del old["tmem_bytes_per_sm"]
    assert ExecutionConstraints.from_dict(old).tmem_bytes_per_sm == 0
    law = StagingLaw("bf16", "unpacked", "row", "direct_global", 1., 16, tmem_cols=32).to_dict()
    del law["tmem_cols"]
    assert StagingLaw.from_dict(law).tmem_cols == 0
    for regs in (144, 255):
        kernel, build = _recipe(regs, 320)
        check.verify_typed_kernel(kernel, build_typed_kernel=build, profile=profile)
    for regs, threads in ((256, 320), (144, 321), (144, 1056)):
        kernel, build = _recipe(regs, threads)
        with pytest.raises(VerificationError):
            check.verify_typed_kernel(kernel, build_typed_kernel=build, profile=profile)
    cuda = ep.CudaResources(profile.key.arch, 1024, 231424)
    op = replace(BODY, tg_mem_bytes=cuda.dynamic_smem)
    tape = _plan(op, cuda=cuda, profile=profile)
    ep.verify_execution_plan(tape, profile=profile)
    assert gr.build_cuda_graph_plan(tape, arch=profile.key.arch, profile=profile).nodes[-1].cuda == cuda
    for bad in (dict(static_smem=1025), dict(static_smem=True), dict(static_smem=-1),
                dict(dynamic_smem=0), dict(dynamic_smem=-1), dict(dynamic_smem=231424.)):
        with pytest.raises(VerificationError):
            _plan(op, cuda=replace(cuda, **bad), profile=profile)
    with pytest.raises(VerificationError):
        ep.verify_execution_plan(tape)
    tiles = (ir.SRAMTile("a", 32767, 0, 0), ir.SRAMTile("b", 1, 0, 0))
    with pytest.raises(VerificationError):
        check._allocate(tiles)
    assert check._allocate(tiles, limit=232448)[0] == 32769


@pytest.mark.parametrize("profile", [None, METAL, H100, SimpleNamespace(shared_bytes=232448)])
def test_no_extended_caps_without_trusted_target(profile):
    _plan(replace(BODY, tg_mem_bytes=32768), profile=profile)
    with pytest.raises(VerificationError):
        _plan(replace(BODY, tg_mem_bytes=32769), profile=profile)
    with pytest.raises(VerificationError):
        _plan(BODY, profile=profile, cuda=ep.CudaResources("sm103", 0, 0))
    for regs, threads in ((97, 128), (80, 320)):
        kernel, _ = _recipe(regs, threads)
        with pytest.raises(VerificationError):
            check._abi(kernel.spec, kernel.schedule, profile=profile)


@pytest.mark.parametrize("codec,group,dtype,per_word", [
    ("mxfp8", 32, "e8m0", 4), ("mxfp8", 32, "ue8m0", 4), ("nvfp4", 16, "fp8_e4m3fn", 8)])
def test_block_float_scales(codec, group, dtype, per_word):
    w = ir.WeightSpec("proj", (2, 64), codec, group, dtype)

    def verify(weight):
        verifier_core._weights((ir.WeightPack(0, "head_embed", (weight,)),))
    verify(w)
    assert ir.DTYPE_BYTES[dtype] == 1
    assert dsl.codec_weight_nbytes(w.shape, codec, dtype) == 2 * (64 // per_word * 4 + 64 // group)
    wrong = "e8m0" if codec == "nvfp4" else "fp8_e4m3fn"
    with pytest.raises(VerificationError):
        verify(replace(w, scale_dtype=wrong))
    with pytest.raises(VerificationError):
        verify(replace(w, group_size=8))
    with pytest.raises(VerificationError):
        dsl.codec_weight_nbytes(w.shape, codec, wrong)
    words = np.zeros((2, 64 // per_word), np.uint32)
    scales = np.zeros((2, 64 // group), np.uint8)
    for arch in ("sm100", "sm103"):
        plan.verify_cuda_linear(arch, codec, Schedule())
        _pack(w, (words, scales), arch=arch)
        source = getattr(emit, f"emit_dense_{codec}_kernel")(arch, 4, 2, 64)
        assert ("2688.f)" if codec == "nvfp4" else "mxfp8_scale_antiftz(scale)") in source
        if codec == "mxfp8":
            assert "0x00400000u" in source and "mul.rn.f32" in source
            assert ops_cuh.mxfp8_scale_decode_ref([0])[0] == 2.**-127
            with pytest.raises(VerificationError):
                _plan(BODY, counter=replace(COUNTER, dtype=dtype))
    scales[1, -1] = 255
    with pytest.raises(VerificationError):
        _pack(w, (words, scales), arch="sm103")
    with pytest.raises(VerificationError):
        plan.verify_cuda_linear("sm90", codec, Schedule())
    with pytest.raises(VerificationError):
        plan.verify_cuda_linear("sm103", codec, Schedule(split_k=2))


def test_profiles_and_partition_guard():
    table = load_nvidia_table("sm103")
    row = table["profiles"]["b300_288gb_sm103"]
    assert row["calibrated"] is False and row["partition"] == "full"
    assert (row["cores"], row["ram_gib"], table["shared_bytes"]) == (148, 288, 232448)
    assert load_v4("b300_sm103", "llama3_8b").sku == "b300_mig1g_sm103"
    assert load_v4("b300_full_sm103", "llama3_8b").sku == "b300_288gb_sm103"
    for original, other in ((MIG, FULL), (FULL, MIG)):
        for change in (dict(partition=other.key.partition), dict(cores=other.key.cores),
                       dict(sku="unknown", partition=other.key.partition)):
            with pytest.raises(ValueError):
                load_v4(SimpleNamespace(key=replace(original.key, **change), warp_size=32), "llama3_8b")
    assert len({gr.build_cuda_graph_plan(_plan(BODY), arch="sm103", profile=p).plan_digest
                for p in (MIG, FULL)}) == 2


def _pdl_launch(name, *ranges):
    return replace(t._launch(name, *(ep.BufferBinding(i, slot, lo, mode, hi - lo)
                                     for i, (slot, lo, hi, mode) in enumerate(ranges))),
                   pdl_overlap=True)


PRODUCER = _pdl_launch("produce", (t.TEMP, 0, 128, t.WRITE))
CONSUMER = _pdl_launch("consume", (t.TEMP, 0, 128, t.READ))
PROOF = gr.PdlProof("produce", "consume", ((t.TEMP, 0, 128),))


def _graph(*ops, proofs=(PROOF,)):
    return gr.build_cuda_graph_plan(_plan(*ops), arch="sm103", profile=MIG,
                                    pdl_overlap=True, pdl_proofs=proofs)


def _edges(graph):
    return {(graph.nodes[e.src_id].op_id, graph.nodes[e.dst_id].op_id): e.kind for e in graph.edges}


def test_raw_proof_and_completion_frontier():
    tail = _pdl_launch("tail", (t.TEMP, 128, 256, t.WRITE))
    read = _pdl_launch("consume", (t.TEMP, 0, 256, t.READ))
    graph = _graph(t._epoch(0, PRODUCER, tail), read, t._launch("opaque"))
    edges = _edges(graph)
    assert edges["produce", "consume"] == "PDL_OVERLAP"
    assert edges["tail", "consume"] == "DEVICE_RAW"
    assert edges["produce", "opaque"] == edges["consume", "opaque"] == "DEVICE_RAW"
    assert ("tail", "opaque") not in edges
    safe = _graph(PRODUCER, CONSUMER, proofs=())
    assert not safe.has_pdl and _edges(safe)["produce", "consume"] == "DEVICE_RAW"
    assert safe.plan_digest != _graph(PRODUCER, CONSUMER).plan_digest
    partial = replace(PROOF, resources=((t.TEMP, 0, 127),))
    assert _graph(PRODUCER, CONSUMER, proofs=(partial,)) == safe
    for span in ((t.TEMP, 0, 129), (t.STATE, 0, 128)):
        with pytest.raises(ValueError, match="coverage"):
            _graph(PRODUCER, CONSUMER, proofs=(replace(PROOF, resources=(span,)),))


def test_war_waw_blit_and_global_fences():
    overwrite = _pdl_launch("rewrite", (t.TEMP, 0, 128, t.WRITE))
    graph = _graph(PRODUCER, CONSUMER, overwrite, ep.FillNode("clear", t.TEMP, 0, 256))
    assert _edges(graph)["produce", "rewrite"] == "DEVICE_RAW"
    assert _edges(graph)["consume", "rewrite"] == "EXEC_WAR"
    assert _edges(graph)["rewrite", "clear"] == "BLIT_TO_DISPATCH"
    for mode in (t.READ, t.WRITE):
        producer = _pdl_launch("produce", (t.TEMP, 0, 128, t.WRITE), (t.STATE, 0, 4, mode))
        read = _pdl_launch("consume", (t.TEMP, 0, 128, t.READ), (t.STATE, 0, 4, t.WRITE))
        with pytest.raises(ValueError, match="coverage"):
            _graph(producer, read)
    with pytest.raises(ValueError, match="coverage"):
        _graph(PRODUCER, replace(t._epoch(1, CONSUMER), pre_barrier=ep.BarrierKind.DEVICE_RAW))
    with pytest.raises(ValueError, match="singleton"):
        _graph(PRODUCER, t._epoch(1, CONSUMER, BODY))
    with pytest.raises(VerificationError, match="nonconcurrent"):
        _plan(PRODUCER, replace(t._epoch(1, CONSUMER, BODY), pre_barrier=ep.BarrierKind.PDL_OVERLAP))


def test_pdl_binding_protocol_and_opaque_fallback():
    graph = _graph(PRODUCER, CONSUMER)
    factory = MagicMock()
    bindings = {n.op_id: gr.CudaKernelBinding(n.grid, n.threads, n.shared_bytes, factory, factory,
                                              supports_pdl_sync=True, resource_plan_digest=graph.plan_digest)
                for n in graph.nodes if n.kernel_name}
    with pytest.raises(ValueError, match="supports_pdl_trigger"):
        gr._validate_bindings(graph, bindings)
    bindings["produce"] = replace(bindings["produce"], supports_pdl_trigger=True)
    gr._validate_bindings(graph, bindings)
    bindings["consume"] = replace(bindings["consume"], supports_pdl_sync=False)
    with pytest.raises(ValueError, match="supports_pdl_sync"):
        gr._validate_bindings(graph, bindings)
    bindings["consume"] = replace(bindings["consume"], resource_plan_digest=None)
    safe = gr._bound_graph(graph, bindings)
    assert not safe.has_pdl and not any(n.pdl_overlap for n in safe.nodes)
    assert all(not e.raw_pdl and e.kind != "PDL_OVERLAP" for e in safe.edges)
    assert _edges(safe)["produce", "consume"] == "DEVICE_RAW"
    factory.assert_not_called()


def test_child_graph_is_opaque_to_pdl():
    ops = (gr._ChildLaunch("a", (), ("x",)), gr._ChildLaunch("b", ("x",), ("y",)))
    child = SimpleNamespace(slots=(), wipe_slots=(), bucket_m=1,
                            epochs=tuple(SimpleNamespace(ops=(op,), concurrent=False) for op in ops))
    graph = gr.build_cuda_graph_plan(child, arch="sm103", pdl_overlap=True, pdl_raw=True)
    assert not graph.has_pdl and _edges(graph)["a", "b"] == "DEVICE_RAW"
    with pytest.raises(ValueError):
        gr.build_cuda_graph_plan(child, arch="sm103", pdl_overlap=True, pdl_proofs=(PROOF,))


@pytest.mark.parametrize("condition", [LOOP, ep.BoundedConditional("IF", 1, 1, 6)])
def test_replay_resets_counter_and_fences(condition):
    body = replace(BODY, conditional=condition)
    tape = _plan(INIT, body, t._launch("after"))
    assert [e.pre_barrier for e in tape.epochs[1:]] == [
        ep.BarrierKind.BLIT_TO_DISPATCH, ep.BarrierKind.DEVICE_RAW]
    assert condition.counter_slot in tape.wipe_slots
    graph = gr.build_cuda_graph_plan(tape, arch="sm103", profile=MIG, cuda_version="12.9")
    assert graph.nodes[2].conditional == condition
    with pytest.raises(ValueError, match="provenance"):
        gr._bound_graph(graph, {"body": None})
    driver = gr.MockCudaGraphDriver()
    with gr.CudaGraphSession(graph, driver=driver) as session:
        for active in (1, 2, 6, 8, 1, 2):
            driver.buffers[6].fill(255)
            session.launch_round(ep.make_rcb(active_M=active, bucket_M=8, flash_splits=16).pack())
            assert int.from_bytes(session.read_slot(6)[:4], "little") == min(active - 1, condition.max_iters)
    assert session.wipe_receipt.passed
    with pytest.raises(VerificationError):
        condition.trip_count(SimpleNamespace(active_M=2))


@pytest.mark.parametrize("change", [
    dict(kind="IF"), dict(kind="external"), dict(first_row=-1), dict(max_iters=0),
    dict(max_iters=True), dict(first_row=3), dict(counter_slot=t.OUT), dict(counter_slot=t.RCB),
    dict(counter_slot=t.TEMP), dict(counter_slot=7), dict(kind=LOOP)])
def test_conditional_bounds(change):
    with pytest.raises(VerificationError):
        _plan(INIT, replace(BODY, conditional=replace(LOOP, **change)))


def test_conditional_rejects_aliases_uninitialized_and_unbounded_actions():
    body = replace(BODY, conditional=LOOP)
    for before in ((), (replace(INIT, nbytes=127),), (INIT, ep.FillNode("touch", 6, 0, 4)),
                   (INIT, ep.FillNode("control", t.RCB, 0, 4))):
        with pytest.raises(VerificationError):
            _plan(*before, body)
    for change in (dict(align=4), dict(dtype="int32"), dict(wipe_on_exit=False)):
        with pytest.raises(VerificationError):
            _plan(INIT, body, counter=replace(COUNTER, **change))
    for change in (dict(uses_rcb=False), dict(pdl_overlap=True),
                   dict(grid_policy=ep.GridPolicy.BOUNDED_BMA_GROUPS_Y),
                   dict(conditional=INIT), dict(bindings=()),
                   dict(bindings=(ep.BufferBinding(0, 6, 0, t.READ),)),
                   dict(bindings=(ep.BufferBinding(0, t.STATE, 0, t.ATOMIC),)),
                   dict(bindings=(ep.BufferBinding(0, t.TEMP, 0, t.READ, 257),)),
                   dict(bindings=(ep.BufferBinding(0, t.OUT, 0, t.WRITE, 128,
                                                   (ep.ByteSpan(0, 129, t.WRITE),)),))):
        with pytest.raises(VerificationError):
            _plan(INIT, replace(body, **change))
    with pytest.raises(VerificationError):
        _plan(INIT, t._epoch(1, body, PRODUCER))
    with pytest.raises(VerificationError):
        _plan(INIT, body, profile=None)
    with pytest.raises(VerificationError):
        _plan(INIT, body, auto_barriers=False)
    with pytest.raises(ValueError):
        _graph(INIT, body, proofs=())


def test_native_protocol_and_enum_namespaces():
    assert gr.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION == 6
    src = gr.graph_cuda_source()
    assert "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION == 6" in src
    assert "cuFuncSetAttribute(func, 8, shared)" in Path(gr.__file__).with_name("blackwell_driver.py").read_text()
    for text in ("cuGraphConditionalHandleCreate", "CU_GRAPH_COND_ASSIGN_DEFAULT", "cuGraphAddNode_v2",
                 "phGraph_out[0]", "cudaGraphSetConditional", "reset ? 0u", "iteration < trip",
                 "cuModuleLoadData", "CU_GRAPH_COND_TYPE_WHILE", "CU_GRAPH_COND_TYPE_IF"):
        assert text in src
    assert src.index("cudaGraphExecDestroy") < src.index("cudaGraphDestroy") < src.index("cuModuleUnload")


def test_architecture_is_forwarded(monkeypatch):
    library = MagicMock()
    compile_lib = MagicMock(return_value=library)
    monkeypatch.setattr(decode_helpers, "compile_cuda_library", compile_lib)
    monkeypatch.setattr(kernel_utils, "compile_cuda_library", compile_lib)
    decode_helpers._driver_library.cache_clear()
    kernel_utils.compile_kernels.cache_clear()
    try:
        assert decode_helpers.ChildDriver(arch="sm103").arch == "sm103"
        kernel_utils.compile_kernels("example", ("kernel",), arch="sm103")
        assert [c.args[1] for c in compile_lib.call_args_list] == ["sm103", "sm103"]
        assert decode_helpers.graph_plan(4, arch="sm103").arch == "sm103"
        assert decode_helpers.graph_plan(4).arch == "sm89"
    finally:
        decode_helpers._driver_library.cache_clear()
        kernel_utils.compile_kernels.cache_clear()


def test_explicit_pdl_fence_and_aliased_storage():
    step = replace(t._epoch(1, CONSUMER), pre_barrier=ep.BarrierKind.PDL_OVERLAP)
    assert _edges(_graph(PRODUCER, step))["produce", "consume"] == "PDL_OVERLAP"
    states = tuple(ir.StateSlot(name, (64,), "float32", "recurrent", "episode", "overwrite", "pool")
                   for name in ("a", "b"))
    physical = plan.lower(ir.ModelSpec("alias", 128, 64, 1, 4096, 8, (), states, (), (), ()))
    slots = (*t.SLOTS, *(ep.BufferSlot(i, s.name, ep.StorageClass.EPISODE_RW, 256)
                         for i, s in enumerate(states, 6)))
    produce = _pdl_launch("produce", (6, 0, 128, t.WRITE))
    consume = _pdl_launch("consume", (7, 0, 128, t.READ))
    kernels = tuple(ep.KernelArtifactRef(k, k, k) for k in ("produce", "consume"))
    tape = ep.build_execution_plan(8, slots, (t._epoch(0, produce), t._epoch(1, consume)),
                                   kernels, rcb_slot=t.RCB, out_slot=t.OUT, physical=physical)
    assert _edges(gr.build_cuda_graph_plan(tape, arch="sm103"))["produce", "consume"] == "DEVICE_RAW"
    proof = gr.PdlProof("produce", "consume", ((7, 0, 128),))
    graph = gr.build_cuda_graph_plan(tape, arch="sm103", pdl_overlap=True, pdl_proofs=(proof,))
    assert _edges(graph)["produce", "consume"] == "PDL_OVERLAP"


def test_conditional_ltw_rejected():
    slab = replace(t.COUNTERS, slot_id=7)
    body = replace(BODY, conditional=LOOP, bindings=(*BODY.bindings, ep.BufferBinding(2, 7, 0, t.ATOMIC)))
    with pytest.raises(VerificationError, match="LTW"):
        ep.build_execution_plan(8, (*t.SLOTS, COUNTER, slab),
                                (t._epoch(0, INIT), t._epoch(1, ep.FillNode("zero", 7, 0, 256)),
                                 t._epoch(2, body)),
                                (ep.KernelArtifactRef("body", "body", "body"),),
                                rcb_slot=t.RCB, out_slot=t.OUT, ltw_slab_slot=7, profile=MIG)


def test_native_conditional_argument_order():
    cuda = ep.CudaResources("sm103", 1024, 32768)
    tape = _plan(INIT, replace(BODY, conditional=LOOP, tg_mem_bytes=32768), cuda=cuda)
    node = gr.build_cuda_graph_plan(tape, arch="sm103", profile=MIG, cuda_version="12.9").nodes[-1]
    # Pass only dummy handles to a recording bridge. No toolchain or device.
    driver = gr.LiveCudaGraphDriver("sm103", library=MagicMock())
    driver.indices = {6: 3}
    driver._private_counters = {6}
    with pytest.raises(ValueError, match="private"):
        driver._slot_pointer(6)
    binding = gr.CudaKernelBinding(node.grid, node.threads, 32768, lambda *_: (42, ()), lambda *_: True)
    calls = []
    driver._call = lambda *args: calls.append(args)
    driver.add_kernel_node(node, binding)
    assert calls[0] == ("check_resources", driver._handle, 42, 1024, 32768)
    assert calls[1][0] == "add_conditional" and calls[1][-6:] == (32768, False, True, 1, 6, 3)
