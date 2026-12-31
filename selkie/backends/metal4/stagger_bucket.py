"""Two independent causal decode streams on one Metal 4.1 execution tape.

Attention reads the first D features of a float32 residual of width N.
Each projection updates all N features. The two streams share only the
immutable weights in the shared case. Every schedule reuses the same launches.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import ceil, prod

import numpy as np

from ...contracts import require
from ...hw_knowledge import harmonic_cache_hit_rate
from ...ir import AccessMode
from ...lower.execution_plan import (
    RCB_SIZE, BarrierKind, BufferBinding, BufferSlot, EpochStep, ExecutionPlan,
    GridPolicy, KernelArtifactRef, LaunchNode, StorageClass, build_execution_plan,
    make_rcb, order_concurrent_ops,
)
from ...model_sim import resolve_profile
from ...sim import _STEP_US, apply_metal4_overlay
from ..base import EpisodeBindings
from .buckets import RCB_MSL
from .build_ext import load_metal4_ext
from .runner import Metal4Runner


@dataclass(frozen=True, slots=True)
class StaggerWorkloadConfig:
    layers: int = 16
    ctx: int = 4096
    d_model: int = 2048
    n_ffn: int = 4096
    n_heads: int = 16
    kv_heads: int = 4
    head_dim: int = 128
    m: int = 8
    shares_cold_weights: bool = True

    @classmethod
    def m5_cert(cls, shares_cold_weights: bool = True) -> StaggerWorkloadConfig:
        # Match total weight storage when the streams have separate matrices.
        return cls(n_ffn=4096 if shares_cold_weights else 2048,
                   shares_cold_weights=shares_cold_weights)

    @classmethod
    def m5_heldout(cls, ctx: int = 2048, n_ffn: int = 4096,
                   shares_cold_weights: bool = True) -> StaggerWorkloadConfig:
        return cls(ctx=ctx, n_ffn=n_ffn, shares_cold_weights=shares_cold_weights)

    def __post_init__(self):
        dims = (self.layers, self.ctx, self.d_model, self.n_ffn, self.n_heads,
                self.kv_heads, self.head_dim, self.m)
        require(all(type(n) is int and n > 0 for n in dims)
                and type(self.shares_cold_weights) is bool, "invalid stagger workload dimensions")
        require(self.m in (1, 4, 8) and self.ctx >= self.m, "invalid causal bucket width")
        require(self.d_model == self.n_heads * self.head_dim
                and self.n_heads % self.kv_heads == 0, "invalid grouped query dimensions")
        require(self.head_dim % 32 == 0 and self.head_dim <= 256
                and self.ctx * self.kv_heads * self.head_dim % 64 == 0,
                "expected SIMD-aligned heads and 128-byte aligned KV planes")
        require(self.n_ffn >= self.d_model and self.n_ffn % 16 == 0
                and self.m * self.n_ffn % 32 == 0,
                "expected complete 16-column tiles covering the query and 128-byte aligned residuals")


_THREADS = (128, 1, 1)
_ATTENTION = "stagger_attn_bf16"
_GEMM = "stagger_gemm_bf16"


_STAGGER_MSL = """
// All 32 lanes receive the same sum in a fixed butterfly order.
inline float tree_sum(float x) {
    #pragma unroll
    for (ushort step = 16; step > 0; step >>= 1)
        x += simd_shuffle_xor(x, step);
    return x;
}

// Packed lane i stores original features i, i+32, ... in that order.
enum : uint { P = HD / 32 };
struct Stripe { bfloat elem[P]; };

inline Stripe load_stripe(device const bfloat *src) {
    Stripe result;
    #pragma unroll
    for (uint j = 0; j + 4 <= P; j += 4) {
        bfloat4 vec;
        if (P % 4 == 0) {
            // One aligned vector per lane for HD=128.
            vec = *reinterpret_cast<device const bfloat4 *>(src + j);
        } else {
            // Other lane strides only guarantee BF16 alignment.
            ushort4 bits = ushort4(*reinterpret_cast<device const packed_ushort4 *>(src + j));
            vec = as_type<bfloat4>(bits);
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i) result.elem[j+i] = vec[i];
    }
    #pragma unroll
    for (uint j = (P / 4) * 4; j < P; ++j) result.elem[j] = src[j];
    return result;
}

kernel void stagger_attn_bf16(
    device const float *x [[buffer(0)]],
    device const bfloat *keys [[buffer(1)]],
    device const bfloat *values [[buffer(2)]],
    device float *attn [[buffer(3)]],
    constant RoundControlBlock &rcb [[buffer(30)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    // Each SIMD group streams every fourth key. No masked K/V is fetched.
    const uint kv_start = (g.x / GQA) * CTX * HD + lane * P;
    const uint stop = CTX - M + g.y + 1;
    float query[P], num[P] = {};
    #pragma unroll
    for (uint j = 0; j < P; ++j)
        query[j] = x[g.y*N + g.x*HD + 32*j + lane];
    float peak = -INFINITY, mass = 0.0f;
    Stripe key = {}, value = {};
    if (sg < stop) {
        key = load_stripe(keys + kv_start + sg*HD);
        value = load_stripe(values + kv_start + sg*HD);
    }
    for (uint t = sg; t < stop; t += 4) {
        float score = 0.0f;
        #pragma unroll
        for (uint j = 0; j < P; ++j)
            score = fma(query[j], float(key.elem[j]), score);
        // Issue both loads before the current butterfly and online softmax.
        const Stripe current = value;
        if (t + 4 < stop) {
            uint next = kv_start + (t + 4)*HD;
            key = load_stripe(keys + next);
            value = load_stripe(values + next);
        }
        score = tree_sum(score) * rsqrt(float(HD));
        float new_peak = max(peak, score);
        float a = exp(peak - new_peak), b = exp(score - new_peak);
        mass = fma(a, mass, b);
        #pragma unroll
        for (uint j = 0; j < P; ++j)
            num[j] = fma(a, num[j], b * float(current.elem[j]));
        peak = new_peak;
    }

    threadgroup float peaks[4], sums[4], partial[4*HD];
    if (lane == 0) {
        peaks[sg] = peak;
        sums[sg] = mass;
    }
    #pragma unroll
    for (uint j = 0; j < P; ++j)
        partial[sg*HD + 32*j + lane] = num[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // At least one key is visible. Empty partitions contribute exp(-inf).
    float top = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
    float w0 = exp(peaks[0]-top), w1 = exp(peaks[1]-top);
    float w2 = exp(peaks[2]-top), w3 = exp(peaks[3]-top);
    float denom = (w0*sums[0] + w1*sums[1]) + (w2*sums[2] + w3*sums[3]);
    for (uint j = sg*32 + lane; j < HD; j += 128) {
        float left = w0*partial[j] + w1*partial[HD+j];
        float right = w2*partial[2*HD+j] + w3*partial[3*HD+j];
        attn[g.y*D + g.x*HD + j] = (left + right) / denom;
    }
}

kernel void stagger_gemm_bf16(
    device const float *attn [[buffer(0)]],
    device const bfloat4 *weight [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant RoundControlBlock &rcb [[buffer(30)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    // Each SIMD group owns four columns. k indexes [k/32, lane] in
    // the packed matrix, so adjacent lanes fetch adjacent bfloat4s.
    const uint group = g.x*4 + sg;
    float4 acc[M] = {};
    for (uint k = lane; k < D; k += 32) {
        float4 w = float4(weight[group*D + k]);
        #pragma unroll
        for (uint row = 0; row < M; ++row)
            acc[row] = fma(w, float4(attn[row*D + k]), acc[row]);
    }
    #pragma unroll
    for (uint row = 0; row < M; ++row) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            float sum = tree_sum(acc[row][j]);
            uint i = row*N + group*4 + j;
            if (lane == 0) y[i] = x[i] + sum;
        }
    }
}
"""


def _stagger_kernels(c):
    source = RCB_MSL + f"""
enum : uint {{
    M = {c.m}, D = {c.d_model}, N = {c.n_ffn},
    CTX = {c.ctx}, HD = {c.head_dim}, GQA = {c.n_heads // c.kv_heads}
}};
""" + _STAGGER_MSL
    key = sha256(source.encode()).hexdigest()
    return tuple(KernelArtifactRef(name, name, key, source, support_icb=True,
                                   required_threads=_THREADS) for name in (_ATTENTION, _GEMM))


def _stagger_slots(c):
    slots = [BufferSlot(0, "rcb", StorageClass.CTRL_IO, RCB_SIZE)]

    def tensor(name, storage, shape, dtype="float32"):
        nbytes = prod(shape) * (4 if dtype == "float32" else 2)
        slots.append(BufferSlot(len(slots), name, storage, nbytes, dtype=dtype, shape=shape,
                                wipe_on_exit=storage is not StorageClass.WEIGHT_RO))

    residual = (2, c.m, c.n_ffn)
    tensor("output", StorageClass.CTRL_IO, residual)
    tensor("input", StorageClass.EPISODE_RW, residual)
    tensor("state", StorageClass.SCRATCH_TEMP, residual)
    tensor("attn", StorageClass.SCRATCH_TEMP, (2, c.m, c.d_model))
    tensor("kv", StorageClass.EPISODE_RW,
           (2, c.layers, 2, c.kv_heads, c.ctx, 32, c.head_dim // 32), "bfloat16")
    for stream in range(1 if c.shares_cold_weights else 2):
        tensor(f"weights_w{stream}", StorageClass.WEIGHT_RO,
               (c.layers, c.n_ffn // 4, c.d_model // 32, 32, 4), "bfloat16")
    require(sum(s.nbytes for s in slots) + 4*RCB_SIZE < 3 * 2**29,
            "stagger slots and control ring must fit below 1.5 GiB")
    return tuple(slots)


def build_stagger_bucket_plans(config: StaggerWorkloadConfig,
                               mode: str = "direct_m4", *,
                               include_isolated: bool = False) -> dict[str, ExecutionPlan]:
    """Build three schedules and optional serial single-kernel timing plans.

    Warm up attention before gemm_only to populate both streams' scratch.
    """
    require(mode in ("direct_m4", "hybrid_icb4"), "unknown Metal execution mode")
    c = config
    slots = _stagger_slots(c)
    ids = {s.name: s.slot_id for s in slots}
    kernels = _stagger_kernels(c)
    residual = 4 * c.m * c.n_ffn
    attn = 4 * c.m * c.d_model
    plane = 2 * c.kv_heads * c.ctx * c.head_dim
    matrix = 2 * c.n_ffn * c.d_model

    def bind(arg, name, index, size, access=AccessMode.READ):
        return BufferBinding(arg, ids[name], index * size, access, size)

    def stream_ops(stream, *, chain=True):
        x = "input"
        weights = "weights_w0" if c.shares_cold_weights else f"weights_w{stream}"
        for layer in range(c.layers):
            kv = 2 * (stream * c.layers + layer)
            yield LaunchNode(
                f"A{stream}_L{layer}", _ATTENTION, (c.n_heads, c.m, 1), _THREADS, 0,
                (bind(0, x, stream, residual), bind(1, "kv", kv, plane),
                 bind(2, "kv", kv+1, plane), bind(3, "attn", stream, attn, AccessMode.WRITE)),
                grid_policy=GridPolicy.FIXED)
            # Choose the first destination by parity so the last is always output.
            y = "output" if (c.layers - layer) % 2 else "state"
            yield LaunchNode(
                f"G{stream}_L{layer}", _GEMM, (c.n_ffn // 16, 1, 1), _THREADS, 0,
                (bind(0, "attn", stream, attn), bind(1, weights, layer, matrix),
                 bind(2, x, stream, residual), bind(3, y, stream, residual, AccessMode.WRITE)),
                grid_policy=GridPolicy.FIXED)
            if chain:
                x = y

    def plan(groups):
        # Include the entry fence for reused episode storage. The runner only
        # emits the pre-barrier before the first launch of a concurrent epoch.
        epochs = tuple(EpochStep(i, len(group) > 1, BarrierKind.DEVICE_RAW, (),
                                 order_concurrent_ops(group))
                       for i, group in enumerate(groups))
        return build_execution_plan(c.m, slots, epochs, kernels, rcb_slot=ids["rcb"],
                                    out_slot=ids["output"], force_direct=mode == "direct_m4",
                                    auto_barriers=False)

    left, right = tuple(stream_ops(0)), tuple(stream_ops(1))
    serial = ((op,) for i in range(0, len(left), 2)
              for op in (*left[i:i+2], *right[i:i+2]))
    staggered = [(left[0],), *zip(left[1:], right[:-1]), (right[-1],)]
    plans = {"seq": plan(serial), "batch_seq": plan(zip(left, right)), "ping_pong": plan(staggered)}
    if include_isolated:
        # Each launch reads its original stream input, independent of earlier layers.
        pairs = tuple(zip(stream_ops(0, chain=False), stream_ops(1, chain=False)))
        attn_pairs = pairs[::2]
        gemm_pairs = pairs[1::2]
        plans["attn_only"] = plan((op,) for pair in attn_pairs for op in pair)
        plans["gemm_only"] = plan((op,) for pair in gemm_pairs for op in pair)
        plans["attn_paired"] = plan(attn_pairs)
        plans["gemm_paired"] = plan(gemm_pairs)
        plans["mixed_isolated"] = plan(
            group for (a0, a1), (g0, g1) in zip(attn_pairs, gemm_pairs, strict=True)
            for group in ((a0, g1), (g0, a1)))
    return plans


@dataclass(frozen=True, slots=True)
class _ShaderWork:
    grid: int
    footprint: int
    rereads: int
    fp32_ops: int
    exp_ops: int
    shuffle_ops: int
    serial_chain_us: float
    scratch_bytes: int = 0


def _op_spec(config, op, cores):
    """Count consistent lane arithmetic, lane SFU, lane shuffles and device transfers."""
    m, d, n = config.m, config.d_model, config.n_ffn
    grid = prod(op.grid)
    q_bytes = 4 * m * d
    # tree_sum has five dependent shuffle/add pairs across all 32 SIMD lanes.
    shuffles = 5
    butterfly_chain = 5 * 2
    if op.kernel_id == _ATTENTION:
        hd = config.head_dim
        pairs = config.n_heads * (m * config.ctx - m * (m - 1) // 2)
        bank = 4 * config.kv_heads * config.ctx * hd
        rereads = 3 * q_bytes + 4 * hd * pairs - bank
        # Dot and numerator take five FLOPs per feature; each lane also adds
        # five butterfly terms plus scale, max, two subtracts and mass FMA.
        ops = pairs * (5 * hd + 32 * (shuffles + 6))
        # Four-way final reduction of peaks, mass and numerator.
        ops += grid * (128 * (3 + 4 + 7) + hd * 8)
        # All 32 lanes evaluate two exp() calls per loop step, plus all 128
        # threads evaluate four exp() calls in the final four-way reduction.
        exp_ops = 64 * pairs + 512 * grid
        shuffle_ops = 32 * shuffles * pairs
        # Follow the longest partition through dot, tree, scale, max,
        # subtract, multi-cycle SFU exp, value multiply and FMA. The two exp
        # paths issue concurrently; include the four-part merge and norm.
        chain = ceil(config.ctx / 4) * (hd // 32 + butterfly_chain + 10) + (2 + 2 + 3 + 1)
        return _ShaderWork(grid, bank + 2 * q_bytes, rereads, ops, exp_ops, shuffle_ops,
                           chain * _STEP_US, 4 * (4 * hd + 8))
    require(op.kernel_id == _GEMM, "unknown stagger operation")
    # Each core broadcasts q_bytes once from outer cache into L1 across its
    # resident SIMD groups; each lane issues M activation loads plus M*4
    # dual-issued FP32 FMAs per K slice followed by M*4 butterfly reductions.
    w_bytes, residual = 2 * n * d, 4 * m * n
    rereads = max(0, min(grid, cores) - 1) * q_bytes
    ops = m * n * (2 * d + 32 * shuffles + 1)
    shuffle_ops = 32 * shuffles * m * n
    chain = (d // 32) * (3 * m) + m * 4 * butterfly_chain + 1
    return _ShaderWork(grid, w_bytes + q_bytes + 2 * residual, rereads, ops, 0, shuffle_ops,
                       chain * _STEP_US)


def compute_cache_eviction_pressure(working_bytes, cache):
    """Fraction of a repeated sweep that misses the measured outer cache."""
    return 1 - harmonic_cache_hit_rate(working_bytes, cache.full_hit_bytes,
                                       cache.partial_hit_tail_bytes)


def _payload_us(work, dram, hw, alu_f32_tops):
    """Independent resource bounds for a launch or a concurrent group."""
    limits = hw.execution
    main, cache = hw.memory.main_level(), hw.memory.outer_cache()
    # Both shaders fit eight 128-thread groups/core on the reference
    # device at the register ceiling. Account for the largest per-group
    # scratch allocation in the wave when attention is present.
    threads = prod(_THREADS)
    residency = min(limits.max_threads_per_core // threads,
                    limits.regs_per_core // (threads * limits.max_regs_per_thread))
    scratch_bytes = max(s.scratch_bytes for s in work)
    if scratch_bytes:
        scratch = hw.memory.scratchpad()
        residency = min(residency, (scratch.alloc_cap_bytes or scratch.full_hit_bytes) // scratch_bytes)
    capacity = limits.cores * residency
    grid = sum(s.grid for s in work)
    # Parallel memory and compute pipelines saturate at core granularity,
    # while concurrent residency slots govern wave counts for serial chains.
    core_tail = ceil(grid / limits.cores) * limits.cores / grid
    hits = sum(s.footprint + s.rereads for s in work) - dram
    dram_us = dram / (1e3 * main.read_gbs)
    cache_us = hits / (1e3 * cache.read_gbs)
    # alu_f32_tops counts FP32 FMA FLOPs (2 FLOPs/lane-cycle). Lane shuffles
    # issue at up to 1/lane-cycle (alu_f32_tops/2) and SFU exp at 1/4 lane-cycle
    # (alu_f32_tops/8), matching the lane-level op counts in _op_spec.
    fp32_us = sum(s.fp32_ops for s in work) / (1e6 * alu_f32_tops)
    sfu_us = sum(s.exp_ops for s in work) / (1e6 * (alu_f32_tops / 8))
    shuffle_us = sum(s.shuffle_ops for s in work) / (1e6 * (alu_f32_tops / 2))
    # Fill waves in descending chain length. A short sibling can use
    # spare slots without shortening the long sibling's dependency path.
    occupied = 0
    dep_us = 0.
    for spec in sorted(work, key=lambda s: -s.serial_chain_us):
        new_waves = ceil((occupied + spec.grid) / capacity) - ceil(occupied / capacity)
        dep_us += new_waves * spec.serial_chain_us
        occupied += spec.grid
    return max(core_tail * max(dram_us, cache_us, fp32_us, sfu_us, shuffle_us), dep_us)


def _predict_tape(config, plan, mode):
    """Warm replay time, off-chip DRAM bytes and predicted cache traffic."""
    profile, _, _ = apply_metal4_overlay(resolve_profile("m5_ultra_80c"), mode)
    hw = profile.knowledge
    sync, cache = hw.sync, hw.memory.outer_cache()
    us = sync.graph_launch_us * sum(s.kind == "icb" for s in plan.segments)
    graph_miss = compute_cache_eviction_pressure(sum(s.nbytes for s in plan.slots), cache)
    total_dram = 0.
    total_cache = 0.
    # Each replay starts cold for graphs larger than the outer cache, but
    # a second stream can reuse a layer before its panel is evicted.
    panel = 2 * config.n_ffn * config.d_model
    position, previous = 0, {}
    for epoch in plan.epochs:
        us += (epoch.pre_barrier is not BarrierKind.NONE) * sync.serial_drain_us
        us += len(epoch.ops) * sync.issue_us
        groups = (epoch.ops,) if epoch.concurrent else ((op,) for op in epoch.ops)
        for group in groups:
            work = [_op_spec(config, op, hw.execution.cores) for op in group]
            span = sum(s.footprint for s in work)
            shared = (config.shares_cold_weights and len(group) == 2
                      and all(op.kernel_id == _GEMM for op in group))
            if shared:
                span -= panel
            local_miss = compute_cache_eviction_pressure(span, cache)
            dram = []
            for op, spec in zip(group, work):
                traffic = spec.footprint * graph_miss + spec.rereads * local_miss
                if shared:
                    # Split the first fetch evenly between simultaneous readers.
                    traffic -= panel * graph_miss / 2
                elif config.shares_cold_weights and op.kernel_id == _GEMM:
                    weight = next(b for b in op.bindings if b.arg_index == 1)
                    if weight in previous:
                        miss = compute_cache_eviction_pressure(position - previous[weight], cache)
                        traffic -= panel * graph_miss * (1 - miss)
                    previous[weight] = position
                dram.append(traffic)
            position += span
            group_dram = sum(dram)
            group_cache = max(0., sum(s.footprint + s.rereads for s in work) - group_dram)
            total_dram += group_dram
            total_cache += group_cache
            # Conserve each resource over the combined grid. Mixed grids
            # must also satisfy the slowest sibling's standalone wave bound.
            payload = _payload_us(work, group_dram, hw, profile.alu_f32_tops)
            if len(work) > 1:
                for spec, traffic in zip(work, dram):
                    payload = max(payload, _payload_us([spec], traffic, hw, profile.alu_f32_tops))
            us += payload
    return us / 1000, total_dram, total_cache


def predict_stagger_bucket_ms(config, plan=None, mode="direct_m4"):
    """Predict hardware milliseconds for one tape or all three schedules."""
    if plan is None:
        return {name: predict_stagger_bucket_ms(config, tape, mode)
                for name, tape in build_stagger_bucket_plans(config, mode=mode).items()}
    return _predict_tape(config, plan, mode)[0]


def _bf16_values(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def _attention64(config, state, kv, groups):
    """Stable grouped attention for the trailing causal queries of each stream."""
    m, d = config.m, config.head_dim
    repeats = config.n_heads // config.kv_heads
    q = state[..., :config.d_model].reshape(2, m, config.kv_heads, repeats, d)
    # Restore feature 32*i + lane from the adjacent values owned by each lane.
    packed = kv[:, :, groups]
    logical = packed.swapaxes(-1, -2).reshape(*packed.shape[:-2], d)
    k, v = _bf16_values(logical).swapaxes(0, 1)
    scores = np.einsum("bmkgh,bkth->bkmgt", q[:, :, groups], k) / np.sqrt(d)
    end = config.ctx - m + 1 + np.arange(m)
    scores = np.where(np.arange(config.ctx) < end[:, None, None], scores, -np.inf)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    return np.einsum("bkmgt,bkth->bmkgh", probs, v).reshape(2, m, -1)


def _project64(attn, weights, layer, columns):
    # Gather before conversion so sampled checks never unpack a full matrix.
    d = attn.shape[-1]
    cols = np.arange(weights[0].shape[1] * 4)[columns]
    w = _bf16_values(np.stack([bank[layer].reshape(-1, d, 4)[cols // 4, :, cols % 4]
                               for bank in weights]))
    return attn @ w.swapaxes(-2, -1)


def reference_stagger(config, inputs, kv, weights):
    """Full FP64 oracle for small cases with packed BF16 KV and weight banks."""
    x = inputs.astype(np.float64)
    for layer in range(config.layers):
        attn = _attention64(config, x, kv[:, layer], slice(None))
        x += _project64(attn, weights, layer, slice(None))
    return x


def _reference_mode(kv, weights):
    size = kv.nbytes + sum(w.nbytes for w in weights)
    return "full_fp64" if size <= 8 << 20 else "sampled_last_layer"


def _reference_ok(config, session, ids, inputs, kv, weights, output):
    def close(actual, expected):
        return bool(np.allclose(actual, expected, rtol=1e-4, atol=1e-4))

    if _reference_mode(kv, weights) == "full_fp64":
        return close(output, reference_stagger(config, inputs, kv, weights))

    # The last layer leaves its residual and attention live. Check one KV
    # group and its query heads, then independently check columns spanning
    # the projection using all the actual attention heads as operands.
    def read(name, width):
        data = session.read_slot_bytes(ids[name])
        return np.frombuffer(data, np.float32).reshape(2, config.m, width).astype(np.float64)

    x = read("state", config.n_ffn) if config.layers > 1 else inputs.astype(np.float64)
    attn = read("attn", config.d_model)
    expected = _attention64(config, x, kv[:, -1], slice(-1, None))
    cols = np.linspace(0, config.n_ffn - 1, min(32, config.n_ffn), dtype=int)
    projected = _project64(attn, weights, -1, cols)
    return (close(attn[..., -expected.shape[-1]:], expected)
            and close(output[..., cols], x[..., cols] + projected))


def _fixture(config, plan):
    """Read-only synthetic initializers shared by fresh, separately owned leases."""
    rng = np.random.default_rng(1729)
    ids = {s.name: s.slot_id for s in plan.slots}
    inputs = rng.random((2, config.m, config.n_ffn), dtype=np.float32) - 0.5
    slots = {ids["input"]: inputs.tobytes()}

    def packed(name, shape, exponent, axes):
        # Draw in logical order, then materialize the transpose directly into
        # the initializer. Retain only a read-only view of those packed bytes.
        bits = rng.integers(0, 1 << 16, size=shape, dtype=np.uint16)
        bits &= 0x81ff
        bits |= exponent
        data = slots[ids[name]] = bits.transpose(axes).tobytes()
        return np.frombuffer(data, np.uint16).reshape(plan.slots[ids[name]].shape)

    kv_shape = (2, config.layers, 2, config.kv_heads, config.ctx, config.head_dim // 32, 32)
    kv = packed("kv", kv_shape, 0x3e00, (0, 1, 2, 3, 4, 6, 5))
    w_shape = (config.layers, config.n_ffn // 4, 4, config.d_model // 32, 32)
    weights = tuple(packed(f"weights_w{i}", w_shape, 0x3a00, (0, 1, 3, 4, 2))
                    for i in range(1 if config.shares_cold_weights else 2))
    bindings = EpisodeBindings(tuple((i, ("owned", "private", data)) for i, data in slots.items()))
    return bindings, ids, inputs, kv, weights


_END_TO_END = ("seq", "batch_seq", "ping_pong")
_ISOLATED = ("attn_only", "gemm_only", "attn_paired", "gemm_paired", "mixed_isolated")
_COUNTERS_NOTE = (
    "Metal4Runner exposes GPU command-buffer timestamps only; hardware DRAM/SLC "
    "performance counters are unavailable in this runtime."
)


def _check_schedules(config, session, plans, rcb, ids, inputs, kv, weights):
    poison = np.full_like(inputs, np.nan).tobytes()

    def execute(name):
        session.write_slot_bytes(ids["output"], poison)
        session.wait(session.submit(config.m, rcb, plan_kind=name))
        # read_output aliases the shared buffer, including subsequent poison.
        return np.frombuffer(session.read_output(), np.float32).reshape(inputs.shape).copy()

    def ordered_bits(y):
        # Reverse negative encodings so ULP distances work across signs.
        # Signed zeroes remain distinct for the bitwise schedule contract.
        bits = y.view("<u4").astype(np.int64)
        return np.where(bits >= 0x80000000, 0xffffffff - bits, 0x80000000 + bits)

    baseline = execute("seq")
    reference_ok = _reference_ok(config, session, ids, inputs, kv, weights, baseline)
    outputs = {name: baseline if name == "seq" else execute(name) for name in _END_TO_END}
    base_bits = ordered_bits(baseline)
    max_ulp = int(max(np.abs(ordered_bits(y) - base_bits).max() for y in outputs.values()))
    valid = all(np.isfinite(y).all() and np.any(y, axis=-1).all()
                and np.any(y != inputs, axis=-1).all() for y in outputs.values())

    def write_kv(stream, times=None):
        # Negate K and V at the selected times. Limit host and private-buffer
        # staging to a single layer. With no selection restore the fixture.
        for layer, bank in enumerate(kv[stream]):
            if times is not None:
                bank = bank.copy()
                bank[:, :, times] ^= 0x8000
            offset = stream * kv.strides[0] + layer * kv.strides[1]
            session.write_slot_range(ids["kv"], offset, bank.tobytes())

    def isolated(stream):
        changed = inputs.copy()
        changed[stream] += 0.25
        session.write_slot_bytes(ids["input"], changed.tobytes())
        write_kv(stream, slice(None))
        ok = True
        for name, original in outputs.items():
            y = execute(name)
            delta = y.view("<u4") != original.view("<u4")
            ok &= bool(np.isfinite(y).all() and delta[stream].any() and not delta[1-stream].any())
        session.write_slot_bytes(ids["input"], inputs.tobytes())
        write_kv(stream)
        return ok

    forward, reverse = isolated(0), isolated(1)
    for stream in range(2):
        write_kv(stream, -1)
    causal = True
    for name, original in outputs.items():
        y = execute(name)
        delta = y.view("<u4") != original.view("<u4")
        causal &= bool(np.isfinite(y).all() and not delta[:, :-1].any()
                       and delta[:, -1].any(axis=-1).all())
    return dict(max_ulp=max_ulp, stream_isolation_ok=forward, reverse_isolation_ok=reverse,
                causal_mask_ok=causal, causal_mask_rows_per_stream=config.m - 1,
                causal_mask_vacuous=config.m == 1, reference_ok=reference_ok, finite_nontrivial_ok=valid)


def _benchmark(config, runner, session, plans, rcb, blocks):
    def measure(name):
        ticket = session.submit(config.m, rcb, plan_kind=name, profile="hw")
        return session.wait(ticket).gpu_ms

    # The sequential warmup initializes the two attention scratch spans
    # read by the projection-only tape.
    for name in _END_TO_END:
        measure(name)
    timings, baselines, speedups = {}, {}, {}
    for name in ("batch_seq", "ping_pong"):
        a, b = runner.benchmark_abba(lambda: measure("seq"), lambda: measure(name), blocks=blocks)
        require(a > 0 and b > 0, "expected positive Metal hardware times")
        baselines[name], timings[name], speedups[name] = a, b, a / b
    timings["seq"] = sum(baselines.values()) / len(baselines)
    isolated = {}
    if "attn_only" in plans:
        for name in _ISOLATED:
            if name in plans:
                measure(name)
        if "attn_paired" in plans:
            a_s, a_p = runner.benchmark_abba(lambda: measure("attn_only"),
                                             lambda: measure("attn_paired"), blocks=blocks)
            g_s, g_p = runner.benchmark_abba(lambda: measure("gemm_only"),
                                             lambda: measure("gemm_paired"), blocks=blocks)
            require(min(a_s, a_p, g_s, g_p) > 0, "expected positive isolated hardware times")
            isolated.update(attn_only=a_s, attn_paired=a_p, gemm_only=g_s, gemm_paired=g_p)
            if "mixed_isolated" in plans:
                _, mixed = runner.benchmark_abba(lambda: measure("seq"),
                                                 lambda: measure("mixed_isolated"), blocks=blocks)
                require(mixed > 0, "expected positive mixed isolated hardware time")
                isolated["mixed_isolated"] = mixed
        else:
            a_s, g_s = runner.benchmark_abba(lambda: measure("attn_only"),
                                             lambda: measure("gemm_only"), blocks=blocks)
            require(a_s > 0 and g_s > 0, "expected positive isolated hardware times")
            isolated.update(attn_only=a_s, gemm_only=g_s)
    return timings, baselines, speedups, isolated


def _wipe_ok(plan, receipt):
    return (receipt.verified_zero and receipt.residency_detached and not receipt.quarantine_triggered
            and receipt.verify_zero_status == receipt.allocation_count == 0
            and receipt.wiped_slots == plan.wipe_slots
            and receipt.wiped_bytes == 4 * RCB_SIZE + sum(plan.slots[i].nbytes for i in plan.wipe_slots))


def _certify(config, runner, plans, fixture, blocks):
    plan = plans["seq"]
    compiled = runner.compile_buckets((), named_plans={name: (tape,) for name, tape in plans.items()})
    rcb = make_rcb(bucket_M=config.m, active_M=config.m, pos=config.ctx - config.m,
                   max_ctx=config.ctx, kv_span=config.ctx).pack()
    predicted, dram, cache_traffic = {}, {}, {}
    for name in _END_TO_END:
        predicted[name], dram[name], cache_traffic[name] = _predict_tape(
            config, plans[name], runner.mode)
    iso_pred = {name: _predict_tape(config, plans[name], runner.mode)[0]
                for name in _ISOLATED if name in plans}
    # Useful bytes per dispatch, independent of tile reloads and cache hits.
    m, d, n = config.m, config.d_model, config.n_ffn
    kv = 4 * config.kv_heads * config.ctx * config.head_dim
    logical = 2 * config.layers * (kv + 2 * n * d + 12 * m * d + 8 * m * n)
    regime = "shared_cold" if config.shares_cold_weights else "disjoint_slc"
    expected_icbs = sum(s.kind == "icb" for tape in plans.values() for s in tape.segments)
    result = dict(regime=regime, mode=runner.mode, is_holdout=config.ctx != 4096,
                  verdict="✗", correctness_verdict="✗", perf_verdict="✗",
                  wipe_ok=False, wiped_bytes=[], episodes=0,
                  config=asdict(config), episode_bytes=4 * RCB_SIZE + sum(s.nbytes for s in plan.slots),
                  reference_mode=_reference_mode(*fixture[3:]),
                  logical_bytes=logical, logical_eff_gbs=dict.fromkeys(_END_TO_END),
                  predicted_dram_bytes=dram, predicted_dram_gbs=dict.fromkeys(_END_TO_END),
                  predicted_cache_bytes=cache_traffic, predicted_cache_gbs=dict.fromkeys(_END_TO_END),
                  measured_dram_bytes=None, measured_dram_gbs=None,
                  hardware_dram_counters_available=False,
                  hardware_dram_counters_note=_COUNTERS_NOTE,
                  selkie_sim_pred_ms=predicted, selkie_sim_mape_pct=None, speedup_mape_pct=None,
                  isolated_pred_ms=iso_pred, isolated_hw_ms=None, isolated_mape_pct=None,
                  attn_only_hw_ms=None, gemm_only_hw_ms=None,
                  isolated_attn_hw_ms=None, isolated_gemm_hw_ms=None,
                  batch_seq_speedup=None, ping_pong_speedup=None)
    for name in _END_TO_END:
        result[f"{name}_hw_ms"] = result[f"{name}_eff_gbs"] = None
    icb_ok = True
    for episode in range(2):
        with runner.open_episode(compiled, fixture[0]) as session:
            count = session.stats()["icb_count"]
            icb_ok &= count == expected_icbs
            result["icb_count"] = count
            if episode == 0:
                result.update(_check_schedules(config, session, plans, rcb, *fixture[1:]))
            else:
                timings, baselines, speedups, isolated = _benchmark(
                    config, runner, session, plans, rcb, blocks)
        result["episodes"] += 1
        result["wiped_bytes"].append(session.wipe_receipt.wiped_bytes)
        if not _wipe_ok(plan, session.wipe_receipt):
            return result
    result["wipe_ok"] = True
    attn = isolated.get("attn_only")
    gemm = isolated.get("gemm_only")
    iso_mape = (100 * sum(abs(iso_pred[k] / t - 1) for k, t in isolated.items()) / len(isolated)
                if isolated else None)
    result.update(paired_seq_hw_ms=baselines, attn_only_hw_ms=attn, gemm_only_hw_ms=gemm,
                  isolated_attn_hw_ms=attn, isolated_gemm_hw_ms=gemm,
                  isolated_hw_ms=isolated or None, isolated_mape_pct=iso_mape,
                  selkie_sim_mape_pct=100 * sum(abs(predicted[k] / t - 1)
                                                for k, t in timings.items()) / len(timings),
                  speedup_mape_pct=100 * sum(abs(predicted["seq"] / predicted[k] / ratio - 1)
                                             for k, ratio in speedups.items()) / len(speedups))
    for name, ms in timings.items():
        result[f"{name}_hw_ms"] = ms
        result[f"{name}_eff_gbs"] = result["logical_eff_gbs"][name] = logical / (ms * 1e6)
        result["predicted_dram_gbs"][name] = dram[name] / (ms * 1e6)
        result["predicted_cache_gbs"][name] = cache_traffic[name] / (ms * 1e6)
    for name, ratio in speedups.items():
        result[f"{name}_speedup"] = ratio
    if (icb_ok and result["finite_nontrivial_ok"] and result["reference_ok"]
            and result["max_ulp"] == 0 and result["stream_isolation_ok"]
            and result["reverse_isolation_ok"] and result["causal_mask_ok"]):
        result["correctness_verdict"] = "✓"
    if (speedups["batch_seq"] > 1.05 and speedups["ping_pong"] > 1.02
            and result["selkie_sim_mape_pct"] < 15.0):
        result["perf_verdict"] = "✓"
    if result["correctness_verdict"] == "✓" and result["perf_verdict"] == "✓":
        result["verdict"] = "✓"
    return result


def run_live_stagger_metal4_cert(ext=None, configs=None, modes=("direct_m4", "hybrid_icb4"),
                                 blocks=8, include_isolated=True):
    """Verify and time three schedules in two fresh episodes per configuration and mode.

    Divide logical dispatch bytes, simulator-estimated DRAM bytes and predicted
    cache traffic by the measured time for each schedule. Hardware DRAM counters
    are reported explicitly as unavailable. Speedups use paired sequential
    baselines. Both correctness and performance verdicts must pass for overall ✓.
    """
    if configs is None:
        configs = (StaggerWorkloadConfig.m5_cert(shares_cold_weights=True),
                   StaggerWorkloadConfig.m5_cert(shares_cold_weights=False),
                   StaggerWorkloadConfig.m5_heldout(),
                   StaggerWorkloadConfig.m5_heldout(ctx=512, shares_cold_weights=False))
    configs, modes = tuple(configs), tuple(modes)
    require(configs and modes and type(blocks) is int and blocks > 0, "empty certification")
    if ext is None:
        ext = load_metal4_ext()
        require(not ext.is_quarantined() and ext.device_info()["supports_apple10"],
                "Metal 4 certification needs an available Apple10 device")
    results = []
    for config in configs:
        fixture = None
        for mode in modes:
            plans = build_stagger_bucket_plans(config, mode=mode, include_isolated=include_isolated)
            if fixture is None:
                fixture = _fixture(config, plans["seq"])
            result = _certify(config, Metal4Runner(mode=mode, ext=ext), plans, fixture, blocks)
            results.append(result)
            if not result["wipe_ok"]:
                return dict(verdict="✗", correctness_verdict="✗", perf_verdict="✗",
                            all_mape_pct=None, holdout_mape_pct=None, results=results)
    correctness = "✓" if all(row["correctness_verdict"] == "✓" for row in results) else "✗"
    perf = "✓" if all(row["perf_verdict"] == "✓" for row in results) else "✗"
    overall = "✓" if correctness == "✓" and perf == "✓" else "✗"
    all_mapes = [row["selkie_sim_mape_pct"] for row in results if row["selkie_sim_mape_pct"] is not None]
    holdout_mapes = [row["selkie_sim_mape_pct"] for row in results
                     if row["is_holdout"] and row["selkie_sim_mape_pct"] is not None]
    return dict(verdict=overall, correctness_verdict=correctness, perf_verdict=perf,
                all_mape_pct=sum(all_mapes) / len(all_mapes) if all_mapes else None,
                holdout_mape_pct=sum(holdout_mapes) / len(holdout_mapes) if holdout_mapes else None,
                results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit compact JSON")
    args = parser.parse_args()
    try:
        report = run_live_stagger_metal4_cert()
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        report = dict(verdict="✗", correctness_verdict="✗", perf_verdict="✗", error=str(exc), results=[])
    print(json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False,
                     indent=None if args.json else 2))
    raise SystemExit(int(report["correctness_verdict"] != "✓" or report["perf_verdict"] != "✓"))
