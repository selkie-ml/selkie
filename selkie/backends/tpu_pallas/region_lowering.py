"""Offline Pallas linking with lazy binding to the runtime supplied by the caller."""
from dataclasses import dataclass, replace
from inspect import getsource
from math import prod

from ...algebra.layout import check_memory_bounds
from ...contracts import require
from ...lower.decode_work import AttentionWork, folded_attention_work
from ...lower.dsl import lower_overlay_to_target
from ...lower.region_lowering import Dispatch, capabilities_for, commit_groups, decoder_guard, emit_graph
from ...lower.tpu_plan import verify_tpu_execution_plan
from ...lower.tpu_schedule import load_tpu_v1
from ...ops import OpKind
from ...schedule import schedule_arch
from .emit import emit


def dense_bf16(bound, args, jax, jnp, pl, pltpu, interpret):
    """One Pallas grid for a projection or both projections and the SwiGLU epilogue."""
    x, *weights = args
    s = bound.launches[0].schedule
    tm, tn, tk = s.tile_m, s.tile_n, s.tile_k
    n, k = weights[0].shape
    m = x.shape[1]
    mp, npad, kp = m + -m % tm, n + -n % tn, k + -k % tk
    count = len(weights)

    def kernel(lhs, *refs):
        rhs, out, acc = refs[:count], refs[count], refs[count+1:]
        step = pl.program_id(2)

        @pl.when(step == 0)
        def init():
            for a in acc:
                a[...] = jnp.zeros((tm, tn), jnp.float32)

        for a, w in zip(acc, rhs):
            a[...] = a[...] + jnp.dot(lhs[...], w[...].T, preferred_element_type=jnp.float32)

        @pl.when(step == kp // tk - 1)
        def publish():
            y = acc[0][...].astype(jnp.bfloat16)
            if count == 2:
                gate = y.astype(jnp.float32)
                up = acc[1][...].astype(jnp.bfloat16).astype(jnp.float32)
                y = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
            out[...] = y

    run = pl.pallas_call(
        kernel, name="dense_swiglu" if count == 2 else "dense_bf16",
        grid=(mp//tm, npad//tn, kp//tk),
        in_specs=(pl.BlockSpec((tm, tk), lambda i, j, p: (i, p)),
                  *(pl.BlockSpec((tn, tk), lambda i, j, p: (j, p)) for _ in weights)),
        out_specs=pl.BlockSpec((tm, tn), lambda i, j, p: (i, j)),
        out_shape=jax.ShapeDtypeStruct((mp, npad), jnp.bfloat16),
        scratch_shapes=tuple(pltpu.VMEM((tm, tn), jnp.float32) for _ in weights),
        interpret=interpret,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")))
    result = run(jnp.pad(x[0], ((0, mp-m), (0, kp-k))),
                 *(jnp.pad(w, ((0, npad-n), (0, kp-k))) for w in weights))
    return result[None, :m, :n]


def _ancestry(parents, active, jnp):
    rows = jnp.arange(parents.size)
    cursor = rows
    mask = jnp.zeros((parents.size, parents.size), dtype=bool)
    for _ in range(parents.size):
        mask |= cursor[:, None] == rows[None, :]
        cursor = jnp.where(cursor >= 0, parents.reshape(-1)[cursor], -1)
    return mask & (rows[:, None] < active.reshape(-1)[0])


def flash_attn_fp8_kv(bound, args, jax, jnp, pl, pltpu, interpret):
    q, k, v, position, parents, active, state = args
    a = dict(bound.attrs)
    m, d = q.shape[1], a["HD"]
    visible = _ancestry(parents, active, jnp)
    # Insert pending rows in a functional view of the unused tail, keeping
    # the native KV bound and tile count. Only commit updates episode state.
    pos = position.reshape(-1)[0]
    index = jnp.arange(state.shape[2]) - pos
    mask = (index < 0) | ((index < m) & visible[:, jnp.clip(index, 0, m-1)])
    planes = tuple(state[:, i].at[:, pos+jnp.arange(m)].set(t.reshape(1, m, a["KV"], d))
                   for i, t in enumerate((k, v)))
    launch, = bound.launches
    kernel = emit(launch, arch=bound.arch, interpret=interpret, tile_q=launch.schedule.tile_m,
                  tile_kv=launch.schedule.tile_k)
    out = kernel(q.reshape(1, m, a["H"], d), *planes, mask=mask[None])
    return out.reshape(q.shape).astype(jnp.bfloat16)


def decoder_row(bound, args, jax, jnp, pl, pltpu, interpret):
    """Traceable, static-shape JAX fallback for non-MXU decoder families."""
    a, kind = dict(bound.attrs), bound.launches[0].family
    x = args[0]
    if kind == "EmbeddingLookup":
        return args[1][x]
    if kind == "RMSNorm":
        y = x.astype(jnp.float32)
        y = y * jax.lax.rsqrt(jnp.mean(y*y, -1, keepdims=True) + a["eps"])
        if a["bf16_before_scale"]:
            y = y.astype(jnp.bfloat16).astype(jnp.float32)
        return (y * args[1]).astype(x.dtype)
    if kind == "ElementwiseAct":
        y = x.astype(jnp.float32)
        return ((y + args[1]) if a["op"] == "add" else (jax.nn.silu(y) * args[1])).astype(x.dtype)
    if kind == "PositionalEncode":
        _, position, parents, active = args
        d = a["head_dim"]
        factor, low, high, length = a["scaling"]
        freq = a["theta"] ** (-jnp.arange(0, d, 2, dtype=jnp.float32)/d)
        smooth = jnp.clip((length * freq / (2*jnp.pi) - low) / (high-low), 0, 1)
        pos = position.reshape(-1)[0] + _ancestry(parents, active, jnp).sum(-1) - 1
        phase = pos[:, None, None] * freq * (smooth + (1-smooth)/factor)
        u, v = jnp.split(x.reshape(x.shape[1], -1, d), 2, -1)
        co, si = jnp.cos(phase), jnp.sin(phase)
        return jnp.concatenate((u*co-v*si, v*co+u*si), -1).reshape(x.shape).astype(x.dtype)
    if kind == "KVQuantCommit":
        return args[:2]
    if kind == "StochasticSelect":
        return jnp.argmax(x, -1).astype(jnp.int32)
    if kind == "TreeVerifyCommit":
        ids, tokens, parents, active, pos, *values = args
        pending, caches = values[:2*bound.states], values[2*bound.states:]
        out, parent, depth = jnp.full_like(ids, -1), -1, 0
        for i in range(ids.shape[1]):
            take = (i < active.reshape(-1)[0]) & (parents[0, i] == parent)
            if i:
                take &= tokens[0, i] == ids[0, parent]
            out = jnp.where(take, out.at[0, depth].set(ids[0, i]), out)
            for j, cache in enumerate(caches):
                row = jnp.stack([v[0, i] for v in pending[2*j:2*j+2]]).reshape(2, *cache.shape[3:])
                update = cache.at[0, :, pos.reshape(-1)[0]+depth].set(row)
                caches[j] = jnp.where(take, update, cache)
            parent, depth = jnp.where(take, i, parent), depth + take.astype(jnp.int32)
        return (out, *caches)
    raise ValueError(f"unsupported TPU leaf {kind}")


@dataclass(frozen=True, slots=True)
class PallasProgram:
    arch: str
    launches: tuple
    attrs: tuple
    states: int
    entry: str

    def __call__(self, *args, jax, jnp, pl, pltpu, interpret=False):
        fn = _ENTRIES[self.entry]
        return fn(self, args, jax, jnp, pl, pltpu, interpret)


_ENTRIES = {f.__name__: f for f in (dense_bf16, flash_attn_fp8_kv, decoder_row)}


def _emit(region, ctx, cap, by_op):
    model = ctx.physical.model
    require(all(decoder_guard(model, o) for o in region.ops), f"unsupported TPU leaf {region.fused_id}")
    stages = tuple(by_op[o.op_id] for o in region.ops)
    first = stages[0]
    for op, stage in zip(region.ops, stages):
        require(stage.op_ids == (op.op_id,) and stage.schedule.kernel == stage.family
                and not stage.policy.waits and not stage.policy.pdl_trigger and not stage.policy.routing
                and stage.schedule.split_k == 1, "unsupported TPU launch options")
    arch = schedule_arch(ctx.profile)
    memory = first.vmem_bytes
    attrs = dict(region.ops[0].attrs)
    attention = AttentionWork()
    s = first.schedule
    if first.family == "dense":
        if len(stages) > 1:
            if (len(stages) != 3 or stages[1].schedule != first.schedule or stages[1].grid != first.grid
                    or region.ops[0].inputs != region.ops[1].inputs or len(region.outputs) != 1
                    or region.ops[2].inputs != tuple(o.outputs[0].name for o in region.ops[:2])):
                return ()
            memory = sum(s.vmem_bytes for s in stages)
        fn = dense_bf16
    elif first.family == "flash_attn_fp8_kv":
        require(attrs["HD"] in (128, 256) and first.policy.attention is None, "unsupported TPU flash ABI")
        attention = folded_attention_work(
            batch=model.max_batch, m=model.max_verify_m, heads=attrs["H"], kv=attrs["KV"],
            length=model.max_len, tile=load_tpu_v1(arch).mxu_dim, tile_q=s.tile_m, tile_kv=s.tile_k)
        fn = flash_attn_fp8_kv
    else:
        require(first.family == region.ops[0].op.value, "unsupported TPU family")
        fn = decoder_row
    if memory > cap.local_memory_limit:
        return ()
    check_memory_bounds(memory, configured=first.schedule.vmem_limit_bytes,
                        architecture=load_tpu_v1(arch).max_vmem_limit_bytes)
    program = PallasProgram(arch, stages, region.ops[0].attrs, len(region.state_writes), fn.__name__)
    inputs = region.ops[0].inputs if len(stages) == 1 else region.inputs
    reads = inputs + region.weights + region.state_reads
    writes = tuple(t.name for t in region.outputs) + region.state_writes
    dispatch = Dispatch(fn.__name__, getsource(_ancestry) + getsource(fn), reads, writes,
                        (prod(first.grid), 1, 1), (1, 1, 1), memory, program,
                        attention=attention,
                        tile=(s.tile_m, s.tile_n, s.tile_k) if fn is dense_bf16 else None)
    if first.family != "TreeVerifyCommit":
        return (dispatch,)
    groups = []
    for group in commit_groups(model, read_state=True):
        slots = tuple(b.slot for b in group)
        pending = tuple(key for b in group for key in b.values)
        groups.append(replace(dispatch, reads=inputs[:5] + pending + slots,
                              writes=writes[:1] + slots, native=replace(program, states=len(group))))
    return tuple(groups)


class TpuAdapter:
    backend = "tpu_pallas"

    def realize(self, graph, profile, overlay):
        require(not overlay.batch or (overlay.batch.prefix_mode == "none"
                and not overlay.batch.heterogeneous_pos and not overlay.batch.parents_per_stream),
                "unsupported TPU topology")
        report = lower_overlay_to_target(graph.model, overlay, profile, ctx=graph.model.max_len)
        verify_tpu_execution_plan(report.tpu_plan, profile)
        by_op = {i: k for k in report.tpu_plan.launches for i in k.op_ids}

        def emit_stage(region, ctx, cap):
            return _emit(region, ctx, cap, by_op)

        caps = capabilities_for(profile, ("dense_swiglu",), ("op:GQAAttention",))
        return emit_graph(graph, report, profile, emit_stage, caps, report.tpu_plan, overlay)
