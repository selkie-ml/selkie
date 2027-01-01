"""CPU checks for fixed CUDA launch contracts, masks and deferred replay."""
import ctypes
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import re
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from selkie import resolve_profile
from selkie.backends.cuda_cute import cascade_attn as attn, compact_moe as moe, graph_runner as gr
from selkie.contracts import VerificationError
from selkie.dsl import SharedPrefixAttnTile
from selkie.lower import compact_tiles as tiles, execution_plan as ep, prefix_tree as tree
from selkie.verifier import verify_execution_plan_static_isolation
from . import test_w31_b300_core_ir as legacy
from .test_cuda_cute import _check_cuda_source


L4 = resolve_profile("l4_24gb_sm89")
SHAPE = dict(D=64, I_DIM=128)
RCB = ep.make_rcb(flash_splits=16)


@pytest.mark.parametrize("bm", [16, 32])
@pytest.mark.parametrize("cut", [4, 6, 8])
@pytest.mark.parametrize("rows,k", [(8, 1), (64, 8), (4096, 1), (512, 8)])
def test_compact_grid_and_layout(rows, k, bm, cut):
    p = tiles.plan_tiles(rows, 128, k, bm, cut, profile=L4)
    result = moe.build_compact_moe_plan(p, **SHAPE, arch="sm_89", profile=L4)
    src, tape, table = result.source, result.tape, result.table
    assert src == moe.emit_compact_moe_source(p, **SHAPE, profile=L4)
    assert result.source_key == tiles.source_key(p, src)
    assert all(kernel.source_key == result.source_key for kernel in tape.kernels)
    assert result.graph.arch == "sm89" and all(n.conditional is None for n in result.graph.nodes)
    nodes = [n for n in result.graph.nodes if n.kind == gr.CudaGraphNodeKind.KERNEL]
    assert [n.kernel_name for n in nodes] == [
        "compact", "thin_gu", "thick_gu", "activate", "thin_down", "thick_down", "combine"]
    assert all(f'extern "C" __global__ void {n.kernel_name}(' in src for n in nodes)
    assert nodes[0].grid == (1, 1, 1) and nodes[0].threads == (512, 1, 1)
    assert nodes[1].grid == (32, p.small_cap, 1)
    assert nodes[2].grid == (4, max(1, p.n_large_max), 1)
    assert nodes[4].grid == (8, p.small_cap, 1)
    assert nodes[5].grid == (1, max(1, p.n_large_max), 1)
    assert all(op.grid_policy is ep.GridPolicy.FIXED for e in tape.epochs for op in e.ops)
    assert table.header == (0, 128)
    for field in ("counts", "offsets", "inverse_perm", "sorted_routes", "run_experts",
                  "small_runs", "large_tiles", "projected"):
        region = getattr(table, field)
        assert region.offset % 128 == 0 and f"+{region.offset}ULL" in src
    if p.route_capacity == 4096 and bm == 16:
        assert nodes[5].grid[1] == 376
    tiles.verify(p, table, profile=L4)
    verify_execution_plan_static_isolation(tape)
    ep.verify_execution_plan(tape, strict_wipes=True, wipe_contract=result.wipe_contract, profile=L4)
    assert result.wipe_contract.wipe_spans == result.graph.wipe_spans


def test_compact_source_and_capacity_witness():
    p = tiles.plan_tiles(512, 128, 8)
    ids = np.repeat(np.arange(128), [17]*120 + [257]*8)
    np.random.default_rng(9).shuffle(ids)
    parts = tiles.compact_and_partition_routes(ids, len(ids), p.E, p.K)
    assert parts.header == (128, 0, 376, 4096, 0, 1)
    assert parts.large_tiles[:, 2].sum() == len(ids)
    np.testing.assert_array_equal(parts.inverse_perm[parts.sorted_routes], np.arange(len(ids)))
    tape, wipe = tiles.build_tile_tape(p)
    tiles.verify(p, tape, wipe_contract=wipe)
    src = moe.emit_compact_moe_source(p, D=2048, I_DIM=768)
    _check_cuda_source(src)
    moe.verify_no_atomics(src)
    assert not any(x in src for x in ("atomicAdd", "#include", "malloc", "cudaMemcpy"))
    with pytest.raises(VerificationError):
        moe.verify_no_atomics(src + "atomicAdd(x, y);")
    for text in ("__align__(128) Table", "LARGE_CAP=376", "max(0,*rows)", "offsets()[E]=base",
                 "inverse_perm()[s]=slot", "sorted_routes()[slot]=s", "tile[2]=min(BM,len-m)",
                 "job>=(Thick ? t->large : t->small)", "r<len", "count>CUT", "mma.sync",
                 "rank=0;rank<K;rank++", "projected[Index(inv[s])*STRIDE+d]", "weights[s]"):
        assert text in src
    assert src.index("job>=") < src.index("int run=Thick")
    assert "STRIDE=64" in moe.emit_compact_moe_source(p, D=33, I_DIM=17)
    a = moe.build_compact_moe_plan(p, **SHAPE)
    b = moe.build_compact_moe_plan(p, D=64, I_DIM=64)
    assert a.source_key != b.source_key and a.graph.plan_digest != b.graph.plan_digest
    with pytest.raises(VerificationError):
        ep.verify_execution_plan(a.tape, strict_wipes=True, wipe_contract=a.table.wipe_contract())
    for d in (0, -1, True, 2**31):
        with pytest.raises(VerificationError):
            moe.emit_compact_moe_source(p, D=d, I_DIM=128)


@pytest.mark.parametrize("hw", [legacy.B200, legacy.MIG])
def test_device_if_flag_provenance_and_replay(hw):
    hw = replace(hw, key=replace(hw.key, driver="12090"))
    p = tiles.plan_tiles(8, 128, 8)
    result = moe.build_compact_moe_plan(p, **SHAPE, arch=hw.key.arch, profile=hw,
                                         device_conditionals=True)
    graph = result.graph
    nodes = [n for n in graph.nodes if n.conditional]
    assert [n.device_flag for n in nodes] == [(2, 16), (2, 20)]*2
    assert all(n.conditional.predicate == "device_counter" for n in nodes)
    assert len({n.conditional.counter_slot for n in nodes}) == 4
    assert not graph.has_pdl and not graph.concurrent_epochs
    verify_execution_plan_static_isolation(result.tape)
    with pytest.raises(ValueError, match="provenance"):
        gr._bound_graph(graph, {})
    with pytest.raises(VerificationError):
        gr.build_cuda_graph_plan(result.tape, arch="sm89", profile=L4)
    with pytest.raises(VerificationError):
        moe.build_compact_moe_plan(p, **SHAPE, arch="sm_89", profile=hw, device_conditionals=True)
    with pytest.raises(VerificationError):
        tiles.build_tile_tape(p, profile=L4, device_conditionals=True)
    proof, wipe = tiles.build_tile_tape(p, profile=hw, device_conditionals=True)
    tiles.verify(p, proof, profile=hw, wipe_contract=wipe)
    flags = gr.build_cuda_graph_plan(proof, arch=hw.key.arch, profile=hw)
    assert [n.device_flag for n in flags.nodes if n.conditional] == [(2, 16), (2, 20)]
    # Supply classifier output explicitly because the mock only executes graph control.
    driver = gr.MockCudaGraphDriver()
    with gr.CudaGraphSession(graph, driver=driver) as session:
        for small, large in ((1, 0), (0, 1), (0, 0), (1, 1)):
            session.write_slot(2, np.array([0, 0, 0, 0, small, large], dtype=np.uint32))
            session.enqueue(RCB.pack())
            session.wait()
            assert [int.from_bytes(session.read_slot(n.conditional.counter_slot)[:4], "little")
                    for n in nodes] == [small, large]*2
    assert session.wipe_receipt.passed and not session.wipe_receipt.leaked_bytes
    native = gr.LiveCudaGraphDriver(hw.key.arch, library=MagicMock())
    native.indices = {slot: i for i, (slot, _, _) in enumerate(graph.wipe_spans)}
    addresses = {k.entry_name: i + 1 for i, k in enumerate(result.tape.kernels)}
    options = dict(gate_up=0x1000, down=0x2000, reference_check=lambda *_: True)
    bindings = result.kernel_bindings(addresses, **options)
    assert gr._bound_graph(graph, bindings) is graph
    gr._validate_bindings(graph, bindings, require_reference=True)
    with pytest.raises(VerificationError):
        result.kernel_bindings({}, **options)
    with pytest.raises(VerificationError):
        replace(result, source="").kernel_bindings(addresses, **options)
    node = nodes[1]
    binding = bindings[node.op_id]
    address, args = binding(node, lambda slot, off: ctypes.c_void_p(slot + off))
    assert address == addresses["thick_gu"] and [p.value for p in args] == [6, 0x1000, 2, 9]
    native._slot_pointer = lambda slot, off: ctypes.c_void_p(slot + off)
    with patch.object(native, "_call") as call:
        native.add_kernel_node(node, binding)
    assert call.call_args.args[0] == "add_device_if"
    assert call.call_args.args[-3:] == (native.indices[node.conditional.counter_slot], 2, 20)


def test_unbound_device_guard_rejected():
    guard = ep.BoundedConditional("IF", 0, 1, 6, predicate="device_counter")
    tape = legacy._plan(legacy.INIT, replace(legacy.BODY, conditional=guard))
    with pytest.raises(ValueError, match="classified"):
        gr.build_cuda_graph_plan(tape, arch="sm_103", profile=legacy.MIG, cuda_version="12.9")


def test_cascade_abis_and_empty_guards():
    src = attn.emit_cascade_prefix_attn_source("sm_89", n_heads=32, kv_heads=8,
                                               head_dim=128, prefix_kv_splits=4)
    _check_cuda_source(src)
    assert "#include" not in src and "atomicAdd" not in src
    assert src.count("plen,slen,nullptr,tree,partial,out") == 6
    assert src.count("plen,slen,active_m,tree,partial,out") == 6
    assert "tree && active_m ? min(M,max(0,active_m[stream])) : M" in src
    assert src.count("history=tree ? max(0,limit-live) : limit") == 2
    assert src.count("z/G%M<live_count(tree,active_m,b,M)") == 2
    assert src.count("u<live &&") == 2
    scalar, tensor = src.split("void tensor_cascade(")
    for code, bound in ((scalar, "end"), (tensor, "stop")):
        assert code.index(f"live_row && {bound}[r]>lo") < code.index("float l_part=p[1]")
        assert "l_part > 0.0f" in code and "mass[r]>0" in code
    assert "z/G%M>=live" in scalar and "candidate[r]>=0" in tensor
    assert "mass[r]>0.f ? __expf(peak[r]-next) : 0.f" in scalar
    assert "(x==empty || next==empty) ? 0.f : __expf(x-next)" in scalar
    assert "mass[r]>0 ? acc[r][c] : 0.f" in scalar
    assert "mass[r]>0 ? acc[r][c]/mass[r] : 0.f" in scalar
    assert "tensor_cascade<1>" in tensor and "cascade<1>" in tensor


def test_ragged_window_and_poisoned_partials():
    active = (0, 3, 8, 16)
    masks = tuple((1 | (1 << m)) if m < count else 0 for count in active for m in range(16))
    ctrl = tree.PrefixTreeControlIO(16, (2048, 512, 0, 2048), (0, 5, 19, 64), active, masks)
    plan = tree.plan_tree(range(-1, 15), [0]*16, range(16), 2048, None, 4,
                          profile=tree.L4_SM89, H=2, KV=1, D=32, control_io=ctrl,
                          suffix_len=64, canon_lo=512)
    desc = attn.lower_prefix_tree_plan(plan, arch="sm89")
    assert desc["route"] == tree.TWO_STAGE_CASCADE and desc["max_suffix_len"] == 80
    assert desc["control_io"] == asdict(ctrl) and desc["slen"] == (0, 8, 27, 80)
    assert desc["partial_shape"] == (1, 4, 128, 34)
    for entry in desc["kernels"]:
        assert entry["name"].endswith("_active_m") and entry["fp32_entry"] in desc["source"]
    other = replace(ctrl, plen=(0, 0, 0, 2048))
    changed = attn.lower_prefix_tree_plan(plan, arch="sm89", control_io=other)
    assert changed["source_key"] == desc["source_key"] and changed["control_io"] != desc["control_io"]
    with pytest.raises(VerificationError):
        attn.lower_prefix_tree_plan(plan, arch="sm89", control_io=replace(ctrl, plen=(4096,)*4))
    with pytest.raises(VerificationError):
        attn.lower_prefix_tree_plan(replace(plan, bucket_m=17), arch="sm89")
    q = np.ones((4, 16, 2, 32))
    pk = np.zeros((2048, 1, 32))
    sk = np.zeros((4, 80, 1, 32))
    sv = np.broadcast_to(np.arange(80)[None, :, None, None], sk.shape)
    arrays = (q, pk, pk, sk, sv)
    poisoned = tuple(np.full((4, 4, 16, 2) + tail, 1.e4) for tail in ((), (), (32,)))
    expected, _ = tree.oracle(plan, *arrays, poisoned_partials=poisoned)
    got = attn.cascade_prefix_attn_reference(
        *arrays, prefix_len=ctrl.plen, suffix_len=desc["slen"], active_m=active, canon_lo=512,
        ancestors=np.reshape(masks, (4, 16)), prefix_kv_splits=4)
    np.testing.assert_allclose(got, expected)
    assert not expected[0].any() and expected[1, 0, 0, 0] == 2.5
    assert not expected[1, 3:].any() and np.all(poisoned[1][:3] == 1.e4)
    empty = attn.cascade_prefix_attn_reference([[[[1.]]]], [[[-np.inf]]], [[[4.]]], [[]], [[]])
    assert empty == [[[[0.]]]]


def test_single_and_legacy_descriptors():
    tile = SharedPrefixAttnTile("test", shared_only=False, prefix_kv_splits=4,
                                suffix_mode="stream_grouped_cascade")
    desc = attn.lower_shared_prefix_attn_tile(tile, arch="sm89", n_heads=32, kv_heads=8,
                                             head_dim=128, max_prefix_len=4096, max_suffix_len=256,
                                             max_batch=16, max_verify_m=4)
    assert tree.attach_control_io(desc, None) is desc
    assert desc | attn.lower_prefix_tree_plan(None, arch="sm89") == desc
    assert sha256(json.dumps(desc, sort_keys=True).encode()).hexdigest() == (
        "e0e91f8b350b9871865a4ffc20fef2a810220bfd82e7faa77b2437fe6e1e14f6")
    plan = tree.plan_tree([-1, 0, 0], [0]*3, [0, 1, 1], 512, 64, 4, suffix_len=64,
                          profile=tree.L4_SM89, H=32, KV=8, D=128)
    single = attn.lower_prefix_tree_plan(plan, arch="sm_89")
    assert single["route"] == tree.SINGLE_CTA_TREE and single["partial_bytes"] == 0
    assert len(single["kernels"]) == 1 and "single_pass" in single["kernels"][0]["name"]
    assert "control_io" not in single and "WINDOW=64" in single["source"]
    assert "lower[r]>=0" in single["source"] and "positions[]=" not in single["source"]
    assert "const unsigned* tree, const int* positions, float* partial" in single["source"]
    with pytest.raises(ValueError):
        attn.lower_prefix_tree_plan(plan, arch="sm75")


def test_native_deferred_abi():
    src = gr.graph_cuda_source()
    lib = gr._native_api(MagicMock())
    ptr, gpu = ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)
    assert lib.selkie_graph_enqueue.argtypes == [ptr, ptr]
    assert lib.selkie_graph_wait.argtypes == [ptr, gpu]
    assert lib.selkie_graph_launch.argtypes == [ptr, ptr, gpu]
    launch, rest = src.split('extern "C" int selkie_graph_enqueue(')
    queue, rest = rest.split('extern "C" int selkie_graph_wait(')
    wait = rest.split('extern "C"')[0]
    assert "cudaEventSynchronize(s->stop)" in launch and "cudaEventElapsedTime" in launch
    for token in ("cudaMemcpyAsync", "cudaEventRecord(s->ready", "cudaStreamWaitEvent(s->stream_main",
                  "cudaGraphLaunch", "cudaEventRecord(s->stop", "s->host_ring"):
        assert token in queue
    assert all(token not in queue for token in ("Synchronize", "cudaMalloc", "cudaEventQuery"))
    assert "cudaEventSynchronize(s->stop)" in wait and "if (gpu_us)" in wait
    assert "cudaFreeHost(host_ring)" in src and "leaked += kRingBytes" in src
    native = gr.LiveCudaGraphDriver(library=lib)
    with patch.object(native, "_call") as call:
        native.enqueue(RCB.pack())
        native.wait()
    assert [item.args[0] for item in call.call_args_list] == ["enqueue", "wait"]
    assert call.call_args.args[-1] is None


def test_native_pending_update_and_host_ring_cleanup():
    src = gr.graph_cuda_source()
    update = src.split('extern "C" int selkie_graph_exec_update(')[1].split("\n}")[0]
    close = src.split("int Session::selkie_graph_close_episode(")[1].split("\n}")[0]
    assert update.index("if (s->pending) return cudaErrorInvalidValue;") < update.index(
        "if (staging_offset == s->staging_offset)")
    assert close.index("cudaFreeHost(host_ring)") < close.index("host_ring = nullptr;")


def test_enqueue_rejects_offset_change_while_pending():
    graph = moe.build_compact_moe_plan(tiles.plan_tiles(8, 16, 2), **SHAPE).graph
    driver = gr.MockCudaGraphDriver()
    with gr.CudaGraphSession(graph, driver=driver) as session:
        session.enqueue(RCB.pack(), staging_offset=256)
        before = session._pending, session._offset, session.exec_updates
        with patch.object(driver, "exec_update") as update, patch.object(driver, "enqueue") as enqueue:
            with pytest.raises(RuntimeError, match="wait for queued rounds before changing staging_offset"):
                session.enqueue(RCB.pack(), staging_offset=512)
            update.assert_not_called()
            enqueue.assert_not_called()
        assert (session._pending, session._offset, session.exec_updates) == before


def test_enqueue_reuses_offset_while_pending():
    graph = moe.build_compact_moe_plan(tiles.plan_tiles(8, 16, 2), **SHAPE).graph
    driver = gr.MockCudaGraphDriver()
    with gr.CudaGraphSession(graph, driver=driver) as session:
        session.enqueue(RCB.pack(), staging_offset=256)
        session.enqueue(RCB.pack(), staging_offset=256)
        assert session._pending == len(driver._pending) == 2
        assert session.exec_updates == driver.exec_updates == 1
        session.wait()
        assert session.round_index == 2


def test_enqueue_does_not_wait_or_recapture():
    graph = moe.build_compact_moe_plan(tiles.plan_tiles(8, 16, 2), **SHAPE).graph
    driver = gr.MockCudaGraphDriver()
    with gr.CudaGraphSession(graph, driver=driver) as session, \
            patch.object(driver, "wait", wraps=driver.wait) as wait, \
            patch.object(driver, "launch", wraps=driver.launch) as launch:
        for epoch in range(4):
            session.enqueue(replace(RCB, ltw_epoch=epoch).pack())
        assert not wait.called and not launch.called and session.round_index == 0
        assert driver.instantiations == 1 and driver.recaptures == driver.exec_updates == 0
        for action in (lambda: session.enqueue(RCB.pack()), lambda: session.launch_round(RCB.pack()),
                       lambda: session.read_slot(0), lambda: session.write_slot(0, RCB.pack())):
            with pytest.raises(RuntimeError, match="wait"):
                action()
        session.wait()
        session.wait()
        assert wait.call_count == 1 and session.round_index == 4
        snapshot = session.read_slot(0)
        assert snapshot.tobytes() == replace(RCB, ltw_epoch=3).pack()
        assert session.launch_round(RCB.pack()).round_index == 4 and launch.call_count == 1
        session.enqueue(RCB.pack(), staging_offset=256)
        queued = driver._pending[0]
    assert session.wipe_receipt.passed and session.wipe_receipt.leaked_bytes == 0
    assert not snapshot.any() and not any(queued)


@pytest.mark.parametrize("fault", ["enqueue", "wait"])
def test_partial_submission_forces_drain_on_close(fault):
    graph = moe.build_compact_moe_plan(tiles.plan_tiles(1, 8, 8), **SHAPE).graph
    driver = gr.MockCudaGraphDriver()
    with gr.CudaGraphSession(graph, driver=driver) as session:
        session.enqueue(RCB.pack())
        snapshot = driver._pending[0]
        with patch.object(driver, fault, side_effect=RuntimeError("failed submission")):
            with pytest.raises(RuntimeError, match="failed submission"):
                if fault == "enqueue":
                    session.enqueue(RCB.pack())
                else:
                    session.wait()
        with pytest.raises(RuntimeError, match="no active episode"):
            session.enqueue(RCB.pack())
    assert session.wipe_receipt.passed and not any(snapshot)


@pytest.mark.parametrize("cond,expected_tape,expected_graph", [
    (None, "46e3f08f958854963913aa0d444295a220687c94e48c77689dbf698bc89cf67d",
     "4d24b06815252fea22dcbf4cb17e1bfcbb54532c9461f7de635efe1f1b425811"),
    (legacy.LOOP, "8a8050e6a8ef58e6efc341188163317a09c9a9d3e8fb8c0275b7d70fa560e67e",
     "a0c2449c5ca12c34ed0a4372b5c569cac1e86836f6ecc43cab52f9ca8c69730e"),
])
def test_legacy_payloads(cond, expected_tape, expected_graph):
    assert moe.build_compact_moe_plan(None, **SHAPE) is None
    assert moe.emit_compact_moe_source(None, **SHAPE) == ""
    for guard in (cond, replace(cond, predicate="rcb_active_m") if cond else None):
        tape = legacy._plan(legacy.INIT, replace(legacy.BODY, conditional=guard))
        assert ep.compute_plan_digest(tape) == tape.plan_digest == expected_tape
        graph = gr.build_cuda_graph_plan(tape, arch="sm103", profile=legacy.MIG, cuda_version="12.9")
        assert graph.plan_digest == expected_graph


def test_classifier_bounds():
    tape = legacy._plan(legacy.BODY)

    def build(cut):
        kernel = replace(tape.kernels[0], classify_cutoff=cut)
        return ep.build_execution_plan(tape.bucket_m, tape.slots, tape.epochs, [kernel],
                                       rcb_slot=tape.rcb_slot, out_slot=tape.out_slot)

    assert build(16).plan_digest == "a9c8b2c064947583e6e35fd41a270906f40c67a00cccde769deb09c83fa35aa2"
    for cut in (0, 17, True):
        with pytest.raises(VerificationError, match="classification"):
            build(cut)


@pytest.mark.parametrize("batch,z,expected", [(1, 1, 4), (4, 1, 4), (16, 4, 4), (20, 5, 3),
                                              (32, 8, 2), (64, 16, 1)])
def test_split_load(batch, z, expected):
    assert tree.select_splits(4, 8, z, 58, batch_size=batch) == expected
    assert tree.select_splits(4, 8, 1, 58, batch_size=batch) == expected
    plan = tree.plan_tree([-1]*4, [0]*4, [0]*4, 4096, None, 4, profile=tree.L4_SM89,
                          H=32, KV=8, D=128, batch_size=batch)
    assert plan.splits == expected and plan.z_tiles == z
    tree.verify(plan)
    assert tree.select_splits(4, 8, 14, 58) == 4
    assert tree.select_splits(4, 8, 15, 58, batch_size=1) == 1
    with pytest.raises(VerificationError):
        tree.select_splits(4, 8, 1, 58, batch_size=0)


def test_public_vocabulary():
    restricted = {"c59fd3d883aee8c7", "538c89ff59cdcfdf", "2492c2a18ce9f3ca",
                  "693b286515bd1dd0", "28d79d50ff515a79", "1b6405d1ef5a8161"}
    for module in (ep, tree, moe, attn, gr, None):
        path = Path(module.__file__ if module else __file__)
        words = set(re.findall("[a-z]+", path.read_text().lower()))
        if module is gr:
            words.update(re.findall("[a-z]+", gr.graph_cuda_source().lower()))
        assert restricted.isdisjoint(sha256(word.encode()).hexdigest()[:16] for word in words)
