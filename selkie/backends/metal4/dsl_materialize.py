"""Executable Metal 4.1 certification for the integer, uniform-attention DSL subset.

Run with python3 -m selkie.backends.metal4.dsl_materialize on an Apple10 host.
Only the bounded integer workload below has reference shaders. Unsupported
graphs must fail before any shader is bound to a deployment.
"""
from dataclasses import dataclass, replace
import json

import numpy as np

from ...contracts import require
from ...dsl import (
    AttentionTileContract, BatchTopology, DeploymentOverlay, PrecisionContract,
    ProjectionSplitContract, StratifiedPartition, SyncContract,
)
from ...hw_knowledge import reference_hw_knowledge
from ...ir import ModelSpec, OpNode, StateSlot, TensorSpec, WeightPack, WeightSpec
from ...lower.dsl import (
    StreamControlBlock, TopologyControlBlock, TargetLoweringReport,
    lower_overlay_to_target, lower_projection_split,
)
from ...lower.execution_plan import (
    ExecutionPlan, GridPolicy, LaunchNode, StorageClass, compute_plan_digest, make_rcb,
    partition_segments, verify_execution_plan,
)
from ...ops import OpKind
from ...pack import col_panel64
from .buckets import RCB_MSL
from .build_ext import load_metal4_ext
from .runner import Metal4Runner, plan_to_ext_specs


def materialize_model_metal4_plan(model, overlay=None, profile_or_hw=None, *, weights=None,
                                  max_len=None, mode="direct_m4", registry=None, **kwargs):
    """Compile a full decoder independently of the fixed certification workload."""
    from .compile_model import compile_model_metal4
    return compile_model_metal4(model, overlay, profile_or_hw=profile_or_hw, weights=weights,
                                max_len=max_len, mode=mode, registry=registry, **kwargs)


@dataclass(frozen=True, slots=True)
class MaterializedMetal4Plan:
    lowering: TargetLoweringReport
    execution_plan: ExecutionPlan
    mode: str


def certification_workload():
    """Two streams with distinct trees, a split projection and a mixed signed head."""
    def tensor(name, dtype="i32", width=128):
        return TensorSpec(name, dtype, (2, 4, width))

    def linear(name, source, outputs, weight):
        return OpNode(name, OpKind.Linear, (source,), outputs, (weight,),
                      attrs=(("bias", False), ("codec", "w8a8"), ("rot128", False),
                             ("segments", tuple(t.shape[-1] for t in outputs)), ("softcap", 0.)))

    prefix = WeightSpec("SHARED_PREFIX_RO", (256, 128), "f32")
    weights = (prefix, WeightSpec("proj", (512, 128), "w8a8"),
               WeightSpec("head", (256, 128), "w8a8"))
    states = tuple(StateSlot(name, (2, 4, 4), "f32", "recurrent", "episode", "overwrite")
                   for name in ("history", "context"))
    add = (("gate_cap", 0.), ("op", "add"), ("up_cap", 0.))
    ops = (
        OpNode("embedding", OpKind.EmbeddingLookup, ("tokens",), (tensor("embedding", "f32"),),
               (prefix.name,), ("history", "context"), attrs=(("codec", "f32"), ("d", 128), ("vocab", 256))),
        OpNode("mix", OpKind.CrossBlockMix, ("embedding",), (tensor("mixed", "i8"),),
               attrs=(("S", 1), ("mode", "fixed_alpha"))),
        linear("projection", "mixed", tuple(tensor(n) for n in ("query", "key", "value", "gate")), "proj"),
        OpNode("attention", OpKind.GQAAttention,
               ("query", "key", "value", "position", "ancestors", "active_M", "gate"),
               (tensor("attended", "i8"),),
               attrs=(("H", 1), ("HD", 128), ("KV", 1), ("kv_codec", "bf16"), ("o_gate", True),
                      ("rel", False), ("sinks", False), ("tree", True), ("window", 0))),
        OpNode("residual", OpKind.ElementwiseAct, ("attended", "mixed"), (tensor("sum"),), attrs=add),
        OpNode("output", OpKind.ElementwiseAct, ("sum", "mixed"), (tensor("features_out", "i8"),), attrs=add),
        linear("logits", "features_out", (tensor("logits", width=256),), "head"),
        OpNode("selected", OpKind.StochasticSelect, ("logits",), (TensorSpec("ids", "i32", (2, 4)),),
               attrs=(("mode", "greedy"), ("temperature", 0.), ("top_p", 1.))),
    )
    model = ModelSpec("integer_attention", 256, 128, 2, 128, 4,
                      (WeightPack(0, "head_embed", weights),), states, (), (), ops)
    split = ProjectionSplitContract("projection", 512, 64, (("qkv", 0, 384), ("o_gate", 384, 128)))
    region = lower_projection_split(model, split, concurrent_consumer="attention",
                                    est_bw_gbs=100.).sync_contract
    chain = SyncContract("chain", "sram_chain", ("embedding",), ("mix",), state_bytes=4096)
    join = SyncContract("join", "ltw_continuation", ("residual",), ("output",),
                        fan_in=2, state_bytes=4096)
    head = StratifiedPartition("head", "rows", ((0, 128, "w8a8", "float32"),
                                                (128, 256, "w4a8", "float32")))
    batch = BatchTopology(2, 4, "shared_prefix_ro", heterogeneous_pos=True,
                          parents_per_stream=((-1, 0, 0, 1), (-1, 0, 0, 2)))
    overlay = DeploymentOverlay(
        precision=PrecisionContract("opt_in_quality_gated", allow_emulated=True, max_kl_mbpb=.25),
        sync_contracts=(chain, region, join), partitions=(head,), batch=batch,
        projection_splits=(split,), attention_tiles=(AttentionTileContract("attention", 4, 4),))
    return model, overlay


_MSL = RCB_MSL + """
struct alignas(128) Stream {
    ulong pos, seed, epoch;
    uint active, width, depth, conv, ring, span, splits, flags, ctx, pad;
    int tokens[16], anc[16];
    uint row_pos[16];
    ulong mask[16];
};
static_assert(sizeof(Stream) == 384, "stream ABI");

inline int panel_dot(device const char *x, device const char *w, uint r, uint n) {
    int acc = 0;
    for (uint k = 0; k < 128; ++k)
        acc += int(x[k]) * int(w[(r/64*128+k)*64+r%64]);
    return acc * int(((device const float *)(w+n*128))[r]);
}
"""

# Bodies use the slot names of the verified launch. Argument indices, constness,
# width and threadgroup reservations come from the tape, never a second capture.
_TYPES = {
    "$topology": "Stream", "SHARED_PREFIX_RO": "float", "history": "float", "context": "float",
    "mixed": "char", "proj": "char", "query": "int", "key": "int", "value": "int", "gate": "int",
    "$partials.attention": "int", "attended": "char", "features_out": "char", "$coherent.join": "int",
    "$ltw": "atomic_uint", "head": "char", "logits": "int", "ids": "int",
}
_BODIES = {
    "chain": """
    for (uint i = lane; i < 8*128; i += 128) {
        uint b = i / 512, m = (i / 128) % 4;
        float v = 0;
        if (m < topology[b].active) {
            uint t = uint(topology[b].tokens[m]);
            v = SHARED_PREFIX_RO[(t % 256)*128 + i%128] + float(topology[b].pos);
            for (uint j = 0; j < 4; ++j) {
                uint pos = b*16 + m*4 + j;
                if ((topology[b].mask[m] >> j) & 1ul)
                    v += history[pos] + context[pos];
            }
        }
        tile[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 8*128; i += 128) {
        float v = tile[i] + ((i & 1u) ? -tile[i-1] : tile[i+1]);
        mixed[i] = isfinite(v) ? char(clamp(v, -127.0f, 127.0f)) : char(-128);
    }
""",
    "qkv": """
    if (lane >= 64) return;
    uint r = g.x*64 + lane, i = g.y*128 + r%128;
    int v = panel_dot(mixed + g.y*128, proj, r, 512);
    if (r < 128) query[i] = v;
    else if (r < 256) key[i] = v;
    else value[i] = v;
""",
    "o_gate": """
    if (lane >= 64) return;
    uint r = g.x*64 + lane;
    gate[g.y*128+r] = panel_dot(mixed + g.y*128, proj, 384+r, 512);
""",
    "attention": """
    if (g.x >= rcb.flash_splits) return;
    uint b = g.y;
    for (uint m = 0; m < 4; ++m) {
        int sum = 0;
        for (uint j = g.x; j < 4; j += rcb.flash_splits) {
            if ((topology[b].mask[m] >> j) & 1ul) {
                uint i = (b*4+j)*128 + lane;
                // The uniform attention specialization requires zero Q and K.
                sum += (query[(b*4+m)*128+lane] || key[i]) ? -32768 : value[i];
            }
        }
        partials_attention[((g.x*8 + b*4 + m)*130) + lane] = sum;
    }
""",
    "attention.merge": """
    uint i = g.x*128+lane;
    int count = max(1, int(popcount(uint(topology[g.x/4].mask[g.x%4]))));
    int sum = 0;
    for (uint s = 0; s < rcb.flash_splits; ++s)
        sum += partials_attention[(s*8+g.x)*130 + lane];
    attended[i] = gate[i] > 0 ? char(clamp(sum/count, -127, 127)) : char(0);
""",
    "join": """
    // All inputs have already passed the dispatch visibility barrier. The
    // counter elects a single continuation, it does not publish device writes.
    threadgroup uint last;
    if (lane == 0)
        last = atomic_fetch_add_explicit(ltw + 32*g.y, 1u, memory_order_relaxed) + 1u == grid.x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!last) return;
    uint i = g.y*128+lane;
    bool active = g.y%4 < topology[g.y/4].active;
    coherent_join[i] = active ? int(attended[i]) + int(mixed[i]) : 0;
    features_out[i] = char(clamp(coherent_join[i] + int(mixed[i]), -127, 127));
""",
    "logits": """
    if (lane >= 64) return;
    uint r = g.x*64 + lane;
    device const char *x = features_out + g.y*128;
    int acc = 0;
    if (r < 128) {
        acc = panel_dot(x, head, r, 128);
    } else {
        device const uchar *cold = (device const uchar *)(head + 128*(128+4));
        device const uchar *scale = cold + 128*64;
        uint j = r-128;
        for (uint k = 0; k < 128; ++k) {
            int code = (cold[j*64+k/2] >> (4*(k&1u))) & 15;
            int w = (code >= 8 ? code-16 : code) * int(scale[j*8+k/16]);
            acc += int(x[k]) * w;
        }
    }
    logits[g.y*256+r] = acc;
""",
    "selected": """
    if (lane != 0) return;
    uint best = 0;
    for (uint i = 1; i < 256; ++i)
        if (logits[g.x*256+i] > logits[g.x*256+best]) best = i;
    ids[g.x] = int(best);
""",
}


def _shader(tape, node, entry):
    params = []
    for binding in node.bindings:
        slot = tape.slots[binding.slot_id]
        require(slot.name in _TYPES and binding.byte_offset == 0,
                f"unsupported Metal argument for {node.op_id}")
        name = slot.name.lstrip("$").replace(".", "_")
        const = "const " if binding.access.value == "read" else ""
        params.append(f"device {const}{_TYPES[slot.name]} *{name} [[buffer({binding.arg_index})]]")
    if node.tg_mem_bytes:
        params.append(f"threadgroup float *tile [[threadgroup({node.tg_mem_index})]]")
    params.extend(("constant RoundControlBlock &rcb [[buffer(30)]]",
                   "uint3 g [[threadgroup_position_in_grid]]",
                   "uint3 grid [[threadgroups_per_grid]]",
                   "uint lane [[thread_index_in_threadgroup]]"))
    return "kernel void " + entry + "(" + ",\n    ".join(params) + ") {\n" + _BODIES[node.op_id] + "}\n"


def materialize_dsl_metal4_plan(model, overlay, profile_or_hw, *, ctx=64, mode="direct_m4") -> MaterializedMetal4Plan:
    """Specialize a verified deployment without changing its launches, slots or barriers."""
    require(mode in ("direct_m4", "hybrid_icb4"), "unknown Metal execution mode")
    report = lower_overlay_to_target(model, overlay, profile_or_hw, ctx=ctx)
    tape = report.execution_plan
    require(report.backend == "metal4_nax" and tape is not None, "expected Metal 4 deployment")
    verify_execution_plan(tape)
    supported, template = certification_workload()
    require(model == supported and len(overlay.attention_tiles) == 1,
            "unsupported Metal 4 integer certification model")
    tile, = overlay.attention_tiles
    require(overlay == replace(template, attention_tiles=(replace(template.attention_tiles[0],
                                                                kv_splits=tile.kv_splits),)),
            "unsupported Metal 4 integer certification overlay")
    proof = report.batch_isolation
    slots = {s.name: s for s in tape.slots}
    require(proof and {s.allocation: s.stop for s in proof.episode_wipe} ==
            {s.name: s.nbytes for s in tape.slots if s.storage is StorageClass.EPISODE_RW}
            and slots["SHARED_PREFIX_RO"].storage is StorageClass.WEIGHT_RO
            and proof.shared_prefix_bytes == slots["SHARED_PREFIX_RO"].nbytes,
            "Metal slot layout disagrees with batch isolation proof")
    require(slots["head"].nbytes == overlay.partitions[0].partition_weight_nbytes((256, 128))
            and slots["$partials.attention"].nbytes == tile.kv_splits * 8 * 130 * 4
            and slots["$ltw"].nbytes == 8 * 128, "wrong Metal precision or scratch layout")
    nodes = {op.kernel_id: op for e in tape.epochs for op in e.ops if isinstance(op, LaunchNode)}
    require(nodes.keys() == _BODIES.keys() and tape.bucket_m == 8
            and all(op.threads == (128, 1, 1) and op.uses_rcb for op in nodes.values())
            and nodes["chain"].tg_mem_bytes == 4096 and nodes["join"].grid == (2, 8, 1)
            and nodes["attention"].grid == (tile.kv_splits, 2, 1)
            and nodes["attention"].grid_policy is GridPolicy.FLASH_SPLITS_X
            and nodes["o_gate"].grid_policy is GridPolicy.FIXED
            and nodes["attention.merge"].grid_policy is GridPolicy.FIXED
            and nodes["logits"].grid_policy is GridPolicy.FIXED
            and nodes["selected"].grid_policy is GridPolicy.FIXED
            and any(e.concurrent and {n.op_id for n in e.ops} == {"o_gate", "attention"}
                    for e in tape.epochs), "unsupported Metal launch layout")
    source = _MSL + "".join(_shader(tape, nodes[k.kernel_id], k.entry_name) for k in tape.kernels)
    # Keep fixed-grid ops direct so native fixed-grid policy is enforced in both modes.
    fixed_direct = {"logits", "o_gate", "attention.merge", "selected"}
    kernels = tuple(replace(k, msl_source=source, required_threads=nodes[k.kernel_id].threads,
                            support_icb=k.kernel_id not in fixed_direct) for k in tape.kernels)
    segments = partition_segments(tape.epochs, {k.kernel_id: k for k in kernels},
                                  force_direct=mode == "direct_m4")
    plan = replace(tape, kernels=kernels, segments=segments)
    plan = replace(plan, plan_digest=compute_plan_digest(plan))
    verify_execution_plan(plan)
    plan_to_ext_specs((plan,))
    return MaterializedMetal4Plan(report, plan, mode)


def _inputs(batch, episode):
    rng = np.random.default_rng(8)
    prefix = rng.integers(-3, 4, size=(256, 128)).astype("<f4")
    proj = rng.integers(-1, 2, size=(512, 128), dtype=np.int8)
    proj[:256] = 0
    hot = rng.integers(-100, 101, size=(128, 128), dtype=np.int8)
    cold = rng.integers(-8, 8, size=(128, 128), dtype=np.int8)
    hot_scale = rng.integers(1, 4, size=128).astype("<f4")
    cold_scale = rng.integers(1, 4, size=(128, 8), dtype=np.uint8)
    packed = (cold[:, ::2] & 15) | (cold[:, 1::2] << 4)
    head = b"".join(a.tobytes() for a in (col_panel64(hot), hot_scale, packed, cold_scale))
    weights = np.concatenate((hot*hot_scale[:, None], cold*cold_scale.repeat(16, axis=1))).astype("<i4")
    initial = {"SHARED_PREFIX_RO": prefix.tobytes(), "head": head,
               "proj": col_panel64(proj).tobytes() + np.ones(512, "<f4").tobytes()}
    streams = []
    state = np.empty((2, 2, 4, 4), dtype="<f4")
    for b, parents in enumerate(batch.parents_per_stream):
        active = 3 + episode - b
        masks = (1, 3, 5, 11 if not b else 13)
        pos = 3 + 8*b
        streams.append(StreamControlBlock(pos=pos, ring_cursor=pos, active_M=active, bucket_M=4,
                       tree_depth=2, tokens=(2 + episode, 5, 1, 7)[:active], anc=parents[:active],
                       row_pos=(pos, pos+1, pos+1, pos+2)[:active], tree_mask=masks[:active]))
        for m in range(4):
            for j in range(4):
                state[:, b, m, j] = ((1+j+b, 1+m) if m < active and masks[m] & (1 << j)
                                     else (np.nan, np.inf))
    for name, data in zip(("history", "context"), state, strict=True):
        initial[name] = data.tobytes()
    return initial, TopologyControlBlock(tuple(streams)), (state, prefix, proj, weights)


def _reference(control, state, prefix, proj, weights):
    """Walk parents independently of packed masks, panel layouts and split count."""
    result = np.zeros((2, 4, 256), dtype="<i4")
    for b, stream in enumerate(control.streams):
        values = []
        for m in range(stream.active_M):
            path, j = [], m
            while j >= 0:
                path.append(j)
                j = stream.anc[j]
            v = prefix[stream.tokens[m]].astype("<i4") + stream.pos + int(state[:, b, m, path].sum())
            x = np.stack((v[::2] + v[1::2], v[1::2] - v[::2]), axis=1).ravel().clip(-127, 127)
            _, _, value, gate = np.split(proj @ x, 4)
            values.append(value)
            y = np.mean([values[i] for i in path], axis=0).astype("<i4").clip(-127, 127)
            result[b, m] = weights @ (y * (gate > 0) + 2*x).clip(-127, 127)
    return result


def _reject(reason, call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except ValueError as exc:
        require(reason in str(exc), f"unexpected rejection: {exc}")
        return
    raise AssertionError(f"missing rejection for {reason}")


def _negative_controls(session, plan):
    control = make_rcb(bucket_M=8, active_M=8, flash_splits=4)
    # Multistream flattened ops are FIXED so sparse holes in stream 0 can never skip stream 1.
    for reason, name, grid in (("fixed", "logits", (3, 8, 1)),
                               ("fixed", "o_gate", (2, 5, 1)),
                               ("fixed", "attention.merge", (5, 1, 1)),
                               ("fixed", "selected", (5, 1, 1)),
                               ("flash", "attention", (2, 1, 1))):
        grids = {name: grid}
        _reject(reason, session.submit, plan.bucket_m, control, grid_overrides=grids)
        _reject(reason, session.prepare_round, 1, plan.bucket_m, grid_overrides=grids)
    # Flash X override must still match rcb.flash_splits at direct and prepared commit.
    grids = {"attention": (1, 2, 1)}
    _reject("flash", session.submit, plan.bucket_m, control, grid_overrides=grids)
    session.prepare_round(1, plan.bucket_m, grid_overrides=grids)
    grids.clear()  # The native command must retain the encoded dimensions.
    _reject("flash", session.commit_prepared, 1, control)
    # No override still means the encoded producer has four groups on X.
    mismatch = replace(control, flash_splits=2)
    _reject("flash", session.submit, plan.bucket_m, mismatch)
    session.prepare_round(1, plan.bucket_m)
    _reject("flash", session.commit_prepared, 1, mismatch)
    require(session.stats()["next_ticket"] == 0, "rejected command was submitted")


def _episode(runner, compiled, materialized, batch, episode):
    plan = materialized.execution_plan
    proof = materialized.lowering.batch_isolation
    ids = {s.name: s.slot_id for s in plan.slots}
    initial, topology, inputs = _inputs(batch, episode)
    bindings = {s.slot_id: ("owned", "private", initial[s.name]) for s in plan.slots
                if s.storage is StorageClass.WEIGHT_RO}
    with runner.open_episode(compiled, bindings) as session:
        require(bool(session.stats()["icb_count"]) == (materialized.mode == "hybrid_icb4"),
                "unexpected indirect execution mode")
        for span in proof.episode_wipe:
            slot = ids[span.allocation]
            require(session.read_slot_bytes(slot) == bytes(span.stop), "dirty episode state on entry")
            session.write_slot_bytes(slot, initial[span.allocation])
        session.write_slot_bytes(plan.ltw_slab_slot, b"*" * 1024)
        _negative_controls(session, plan)

        def execute(control, splits, *, prepared=False):
            control = replace(control, streams=tuple(replace(s, flash_splits=splits) for s in control.streams))
            session.write_slot_bytes(ids["$topology"], control.pack(batch))
            rcb = make_rcb(bucket_M=plan.bucket_m, active_M=plan.bucket_m, flash_splits=splits)
            grids = {"attention": (splits, 2, 1)}
            session.write_slot_bytes(ids["attended"], b"*" * 1024)
            if prepared:
                session.prepare_round(2, plan.bucket_m, use_rcb_copy=True, grid_overrides=grids)
                ticket = session.commit_prepared(2, rcb)
            else:
                ticket = session.submit(plan.bucket_m, rcb, grid_overrides=grids)
            require(session.wait(ticket).ticket.completed, "incomplete Metal round")
            expected = _reference(control, *inputs)
            logits = np.frombuffer(session.read_slot_bytes(ids["logits"]), "<u4").reshape(expected.shape)
            selected = np.frombuffer(session.read_output(), "<u4").reshape(2, 4)
            np.testing.assert_array_equal(logits, expected.view("<u4"))
            np.testing.assert_array_equal(selected, expected.argmax(axis=-1))
            for b, stream in enumerate(control.streams):
                require(not logits[b, stream.active_M:].any() and
                        logits[b, :stream.active_M, :128].any() and logits[b, :stream.active_M, 128:].any(),
                        "inactive row leak or empty head partition")
            counters = np.frombuffer(session.read_slot_bytes(plan.ltw_slab_slot), "<u4").reshape(8, 32)
            require(np.all(counters[:, 0] == 2) and not counters[:, 1:].any(), "wrong LTW counters")
            return logits, selected

        execute(topology, 2)
        original, _ = execute(topology, 4, prepared=True)
        # Row 2 is a leaf. Its sibling and its sibling's descendants must not move.
        a, b = topology.streams
        tokens = (*a.tokens[:2], 17, *a.tokens[3:])
        changed = replace(topology, streams=(replace(a, tokens=tokens), b))
        logits, selected = execute(changed, 4)
        np.testing.assert_array_equal(np.argwhere((original != logits).any(axis=2)), [[0, 2]])

        for first, second in zip(*proof.stream_wipes, strict=True):
            slot = ids[second.allocation]
            before = session.read_slot_bytes(slot)
            require(before == initial[second.allocation] and any(before[second.start:]), "invalid stream state")
            session.write_slot_range(slot, second.start, bytes(second.stop-second.start))
            require(session.read_slot_bytes(slot) == before[:first.stop] + bytes(second.stop-second.start),
                    "stream teardown crossed slot ownership")
        _reject("read-only", session.write_slot_range, ids["SHARED_PREFIX_RO"], 0, bytes(4))
        require(session.read_slot_bytes(ids["SHARED_PREFIX_RO"]) == initial["SHARED_PREFIX_RO"],
                "shared prefix changed")
    wipe = session.wipe_receipt
    require(wipe.verified_zero and wipe.residency_detached and not wipe.quarantine_triggered
            and wipe.verify_zero_status == wipe.allocation_count == 0
            and wipe.wiped_slots == plan.wipe_slots and not selected.any()
            and wipe.wiped_bytes == 4*256 + sum(s.nbytes for s in plan.slots if s.wipe_on_exit),
            "incomplete Metal episode teardown")
    return wipe.wiped_bytes


def run_live_dsl_metal4_cert(*, ext=None) -> dict:
    """Compile both modes and check each against the oracle in two fresh episodes."""
    if ext is None:
        ext = load_metal4_ext()
        require(not ext.is_quarantined() and ext.device_info()["supports_apple10"],
                "Metal 4 certification needs an available Apple10 device")
    model, overlay = certification_workload()
    hw = reference_hw_knowledge("m5_ultra_80c")
    result = {}
    for mode in ("direct_m4", "hybrid_icb4"):
        materialized = materialize_dsl_metal4_plan(model, overlay, hw, mode=mode)
        runner = Metal4Runner(mode=mode, ext=ext)
        compiled = runner.compile_buckets((materialized.execution_plan,))
        wiped = [_episode(runner, compiled, materialized, overlay.batch, n) for n in range(2)]
        result[mode] = dict(episodes=len(wiped), wiped_bytes=wiped, max_u32_error=0)
    return result


if __name__ == "__main__":
    print(json.dumps(run_live_dsl_metal4_cert(), sort_keys=True))
