"""Stable routed projection. Packed expert panels stay in HBM until selected."""
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ....lower.tpu_schedule import (moe_panel_tiles, packed_panel_rows, resident_moe_buffers,
                                    resident_moe_bytes, resolve_vmem_limit)
from ....segmented_work import capacity_tiles, plan_segmented_work, raw_tiles
from .primitives import swar_e4m3fn_decode_jax, tile_size
from .repack_q4 import _checked_f16_bits
from .w8a8_dense import _decode_stream, _int_dot, quantize_int8


__all__ = (
    "PackedTpuMoeWeights", "pack_moe_weights_tpu", "ragged_gmm_moe",
    "ragged_dot_moe", "select_tpu_moe_dispatch", "fp16_u16_to_fp32_jax",
    "fp16_u16_to_bf16_jax", "e2m1_to_fp32_jax", "q4_fused_decode", "pack_q4_split_pairs", "q4_packed_panel_rows",
)


def fp16_u16_to_fp32_jax(h_u32):
    """Widen the low 16 bits without relying on TPU FP16 support."""
    h = jnp.asarray(h_u32, jnp.uint32)
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 31
    mantissa = h & 1023
    normal = (jnp.where(exp == 31, jnp.uint32(255), exp + 112) << 23) | (mantissa << 13)
    tiny = mantissa.astype(jnp.int32).astype(jnp.float32) * (2.0 ** -24)
    bits = jnp.where(exp == 0, lax.bitcast_convert_type(tiny, jnp.uint32), normal)
    return lax.bitcast_convert_type(sign | bits, jnp.float32)


def fp16_u16_to_bf16_jax(h_u32):
    """Rebias FP16 bits and round once with the native BF16 conversion."""
    h = jnp.asarray(h_u32, jnp.uint32)
    sign = (h & 0x8000) << 16
    mag = (h & 0x7fff) << 13
    normal = mag + jnp.where(mag >= 31 << 23, jnp.uint32(224 << 23), jnp.uint32(112 << 23))
    # At exponent -14 each FP16 mantissa unit is exactly 2**-24.
    # Subtract the implicit one, then restore the sign (including -0).
    tiny = lax.bitcast_convert_type(mag | jnp.uint32(113 << 23), jnp.float32) - 2.0 ** -14
    bits = jnp.where(mag < 1 << 23, lax.bitcast_convert_type(tiny, jnp.uint32), normal)
    return lax.bitcast_convert_type(sign | bits, jnp.float32).astype(jnp.bfloat16)


def e2m1_to_fp32_jax(c):
    """Decode an NVFP4 nibble, including negative zero."""
    c = jnp.asarray(c, jnp.uint32)
    m = c & 7
    sign = (c & 8) << 28
    sub = jnp.where(m == 1, jnp.uint32(0x3F000000), jnp.uint32(0))
    bits = jnp.where(m >= 2, (m + 252) << 22, sub)
    return lax.bitcast_convert_type(bits | sign, jnp.float32)


def _e2m1_nibble_fp32_fast(words, s):
    """Extract nibble s (0..7) from uint32 words directly into signed FP32 E2M1.

    Uses FMA-pipe subnormal correction (2*f - 1) and direct bit-position shifts
    to eliminate redundant &15/&7 masks and a second integer select on TPU VPU.
    """
    sh_m = 22 - 4 * s
    mag22 = ((words << sh_m) if sh_m > 0 else (words >> -sh_m)) & jnp.uint32(0x01C00000)
    sh_s = 28 - 4 * s
    sign = (words if sh_s == 0 else (words << sh_s)) & jnp.uint32(0x80000000)
    f = lax.bitcast_convert_type(mag22 + jnp.uint32(0x3F000000), jnp.float32)
    sub = jnp.float32(2.0) * f - jnp.float32(1.0)
    mag = jnp.where(mag22 < jnp.uint32(0x00800000), sub, f)
    return lax.bitcast_convert_type(lax.bitcast_convert_type(mag, jnp.uint32) | sign, jnp.float32)


def _routes(ids, experts, rows):
    """Map every flattened route to a unique padded row, preserving rank."""
    flat = ids.ravel()
    order = jnp.argsort(flat, stable=True)
    counts = jnp.bincount(flat, length=experts)
    starts = jnp.cumsum(counts) - counts
    sizes = (counts + rows-1) // rows
    ends = jnp.cumsum(sizes)
    tiles = capacity_tiles(flat.size, experts, rows)
    active = jnp.searchsorted(ends, jnp.arange(tiles), side="right")
    offsets = (ends - sizes)*rows
    sorted_ids = flat[order]
    spots = offsets[sorted_ids] + jnp.arange(flat.size) - starts[sorted_ids]
    positions = jnp.zeros_like(order).at[order].set(spots)
    return active.astype(jnp.int32), positions


def _unpack(words, nv, integer):
    lanes = (words[:, None, :] >> (4*jnp.arange(8, dtype=jnp.uint32))[None, :, None]) & 15
    c = lanes.reshape(-1, words.shape[1])
    if not integer:
        return e2m1_to_fp32_jax(c) if nv else c.astype(jnp.int32).astype(jnp.float32)
    c = c.astype(jnp.int32)
    if not nv:
        return c
    # Twice the E2M1 significand including sign, exactly representable as INT8.
    m = c & 7
    mag = jnp.where(m <= 4, m, jnp.where(m == 5, 6, jnp.where(m == 6, 8, 12)))
    return jnp.where(c >= 8, -mag, mag)


def _bf16_weight(weight):
    """Selkie stores BF16 shards as raw uint16 bits."""
    weight = jnp.asarray(weight)
    return weight.view(jnp.bfloat16) if weight.dtype == jnp.uint16 else weight.astype(jnp.bfloat16)


def _bf16_dot(a, b):
    """Native BF16xBF16->FP32 MXU dot immune to enclosing default_matmul_precision."""
    return lax.dot_general(
        a, b, (((1,), (0,)), ((), ())),
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )


def _project(x, weights, active, rows, t, codec, mode, interpret, *, pipeline_dma=True):
    nv = codec == "nvfp4"
    packed = codec != "bf16"
    integer = mode == "w4a8"
    words = weights[0] if packed else weights
    e, n, width = words.shape
    m, k = x.shape
    group = 16 if nv else 64
    if packed and (words.dtype != jnp.uint32 or width*8 != k or k % group):
        raise ValueError("expected uint32 packed words with complete scale groups")
    if not packed and (k != width or integer):
        raise ValueError("expected BF16 projection dimensions and w4a16 execution")
    kp, npad = k + (-k % t), n + (-n % t)
    kt, nt = kp//t, npad//t
    x = jnp.pad(x, ((0, 0), (0, kp-k)))
    if integer:
        x, sx = quantize_int8(x)
    else:
        x = x.astype(jnp.bfloat16)
    panel = t//8 if packed else t
    w = jnp.pad(jnp.asarray(words) if packed else _bf16_weight(words),
                ((0, 0), (0, npad-n), (0, kt*panel-width)))
    w = w.reshape(e, nt, t, kt, panel).transpose(0, 1, 3, 4, 2)
    operands = [x, w]
    specs = [
        pl.BlockSpec((rows, t), lambda i, j, p, ids: (i, p)),
        pl.BlockSpec(memory_space=pl.ANY),
    ]

    def expert(i, j, p, ids):
        return jnp.minimum(ids[i], e-1), j, p, 0, 0

    if packed:
        _, scale, extra = weights
        groups = t//group
        pad = max(groups, 8)
        if scale.shape != (e, n, k//group) or nv and scale.dtype != jnp.uint8:
            raise ValueError("expected one scale per quantization group")

        def panels(x):
            # Keep half-precision metadata as bits across the Mosaic boundary.
            if not nv and x.dtype == jnp.float16:
                x = lax.bitcast_convert_type(x, jnp.uint16)
            x = jnp.pad(x, ((0, 0), (0, npad-n), (0, (kp-k)//group)))
            x = x.reshape(e, nt, t, kt, groups).transpose(0, 1, 3, 4, 2)
            return jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, pad-groups), (0, 0)))

        specs.append(pl.BlockSpec((None, None, None, pad, t), expert))
        operands.append(panels(jnp.asarray(scale)))
        if nv:
            gain = jnp.broadcast_to(jnp.asarray(extra, jnp.float32), (e,)) / 2688.
            operands.append(jnp.broadcast_to(gain[:, None, None], (e, 8, 128)))
            specs.append(pl.BlockSpec((None, 8, 128),
                                      lambda i, j, p, ids: (jnp.minimum(ids[i], e-1), 0, 0)))
        else:
            if extra.shape != scale.shape:
                raise ValueError("expected affine bias per group")
            operands.append(panels(jnp.asarray(extra)))
            specs.append(specs[-1])
        if integer:
            operands.append(jnp.broadcast_to(sx[:, None], (m, 128)))
            specs.append(pl.BlockSpec((rows, 128), lambda i, j, p, ids: (i, 0)))

    def accumulate(total, activations, tile, s_all=None, e_all=None):
        if not packed:
            return total + _bf16_dot(activations, tile)
        codes = _unpack(tile, nv, integer)
        if not nv:
            def affine(x):
                return fp16_u16_to_fp32_jax(x) if x.dtype == jnp.uint16 else x.astype(jnp.float32)

            s_all, e_all = affine(s_all), affine(e_all)
        if not integer:
            # Apply all group scales before a single full-width BF16 MXU dot.
            values = codes.reshape(groups, group, t)
            s = s_all[:groups, :]
            if nv:
                scale = swar_e4m3fn_decode_jax(s) * e_all[:1, :1]
                decoded = values * scale[:, None, :]
            else:
                decoded = values*s[:, None, :] + e_all[:groups, None, :]
            rhs = decoded.reshape(t, t).astype(jnp.bfloat16)
            return total + _bf16_dot(activations, rhs)
        for g in range(groups):
            s = s_all[g:g+1, :]
            if nv:
                s = swar_e4m3fn_decode_jax(s) * e_all[:1, :1] * .5
            else:
                b = e_all[g:g+1, :]
            w = codes[g*group:(g+1)*group, :]
            lhs = activations[:, g*group:(g+1)*group]
            dot = _int_dot(lhs, w.astype(jnp.int8))
            if nv:
                value = dot.astype(jnp.float32) * s
            else:
                row_sum = jnp.sum(lhs, axis=1, keepdims=True, dtype=jnp.int32)
                value = dot.astype(jnp.float32) * s + row_sum*b
            total = total + value
        return total

    if pipeline_dma:
        # With K inside the program, stream the activation and group metadata
        # too. Only the per-expert gain and activation scale are K-invariant.
        streams = 2 + int(packed) + int(packed and not nv)
        specs = [pl.BlockSpec(memory_space=pl.ANY)] * streams
        if nv:
            specs.append(pl.BlockSpec((None, 8, 128),
                                      lambda i, j, ids: (jnp.minimum(ids[i], e-1), 0, 0)))
        if integer:
            specs.append(pl.BlockSpec((rows, 128), lambda i, j, ids: (i, 0)))
        dma = pltpu.SemaphoreType.DMA
        buffers = (pltpu.VMEM((2, rows, t), x.dtype), pltpu.VMEM((2, panel, t), w.dtype),
                   *(pltpu.VMEM((2, pad, t), v.dtype) for v in operands[2:streams]))
        scratch = (*buffers, *(dma((2,)) for _ in buffers), pltpu.VMEM((rows, t), jnp.float32))

        def pipelined(ids, *refs):
            i, j = pl.program_id(0), pl.program_id(1)
            expert_id = ids[i]
            inputs = refs[:len(operands)]
            out, *work = refs[len(operands):]
            tiles, sems, acc = work[:streams], work[streams:-1], work[-1]
            acc[...] = jnp.zeros((rows, t), jnp.float32)

            @pl.when(expert_id < e)
            def compute():
                def transfer(p, wait):
                    slot = p & 1
                    for idx in range(streams):
                        src = (inputs[0].at[pl.ds(i * rows, rows), pl.ds(p * t, t)] if idx == 0
                               else inputs[idx].at[expert_id, j, p])
                        op = pltpu.make_async_copy(src, tiles[idx].at[slot], sems[idx].at[slot])
                        op.wait() if wait else op.start()

                transfer(jnp.int32(0), False)

                def step(p, _):
                    @pl.when(p + 1 < kt)
                    def prefetch():
                        transfer(p + 1, False)

                    transfer(p, True)
                    slot = p & 1
                    meta = (tiles[2][slot], inputs[3][...] if nv else tiles[3][slot]) if packed else ()
                    acc[...] = accumulate(acc[...], tiles[0][slot], tiles[1][slot], *meta)

                lax.fori_loop(0, kt, step, None)

            out[...] = acc[...] * inputs[-1][...][:, :1] if integer else acc[...]

        grid = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(active.size, nt), in_specs=tuple(specs),
            out_specs=pl.BlockSpec((rows, t), lambda i, j, ids: (i, j)), scratch_shapes=scratch)
        return pl.pallas_call(
            pipelined, name="ragged_gmm_moe_pipelined", grid_spec=grid, interpret=interpret,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
            out_shape=jax.ShapeDtypeStruct((m, npad), jnp.float32),
        )(active, *operands)[:, :n]

    scratch = (pltpu.VMEM((panel, t), w.dtype), pltpu.SemaphoreType.DMA,
               pltpu.VMEM((rows, t), jnp.float32))

    def kernel(ids, a, source, *refs):
        out, tile, sem, acc = refs[-(len(scratch)+1):]
        i, j, p = (pl.program_id(axis) for axis in range(3))
        expert_id = ids[i]

        @pl.when(p == 0)
        def init():
            acc[...] = jnp.zeros((rows, t), jnp.float32)

        @pl.when(expert_id < e)
        def compute():
            copy = pltpu.make_async_copy(source.at[expert_id, j, p], tile, sem)
            copy.start()
            copy.wait()
            meta = (refs[0][...], refs[1][...]) if packed else ()
            acc[...] = accumulate(acc[...], a[...], tile[...], *meta)

        @pl.when(p == kt-1)
        def publish():
            out[...] = acc[...] * refs[2][...][:, :1] if integer else acc[...]

    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, grid=(active.size, nt, kt), in_specs=tuple(specs),
        out_specs=pl.BlockSpec((rows, t), lambda i, j, p, ids: (i, j)),
        scratch_shapes=scratch)
    return pl.pallas_call(
        kernel, name="ragged_gmm_moe", grid_spec=grid, interpret=interpret,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
        out_shape=jax.ShapeDtypeStruct((m, npad), jnp.float32),
    )(active, *operands)[:, :n]


def ragged_gmm_moe(x, weights, ids, probabilities, *, codec="q4_g64", mode="w4a16",
                   down=None, shared=None, arch="v6e", interpret=False,
                   max_chunk_rows=None, pipeline_dma=True, q4_decode=None, k_chunk=128,
                   layer_idx=None, tile_m: int | None = None, compact_routes=False, vmem_resident: bool = False,
                   dma_slots: int = 2, symmetric_zero_bias: bool = False,
                   two_stage_moe: bool = False, moe_workers: int = 4):
    """Route [M,K] rows to [E,N,K] weights, returning weighted [M,N].

    Pass pack_moe_weights_tpu output to run the persistent BF16 pipeline
    with its stored codec, architecture and optional down projection. Raw
    weights follow numpy_ref and accept a separate down projection.
    tile_m overrides the raw segmented planner with 8, 16, 32 or 64 rows.
    max_chunk_rows controls packed route reuse (8, 16, 64 or 128). None
    selects 128 only when average routes per expert exceed 64. Multitile
    pairs always process eight rows at a time.
    pipeline_dma selects the overlapping K loop for raw projections.
    None or "auto" selects w4a16_factored_q for BF16-exact v6e coarse
    multitile banks and legacy elsewhere. Packed Q4 supports legacy,
    magic_f32, w4a16_magic_bf16 and experimental
    bf16_vpu decode. Multitile also supports w4a16_factored (16+q) and
    w4a16_factored_q (q). Both apply affine metadata after each 64-wide
    dot. Banks whose affine values need BF16 rounding fall back to legacy
    for factored modes. Coarse w4a8_int8 uses one signed activation
    carrier per row and projection. The _fast variants share group sums,
    and _k128/_k256 batch two/four independently scaled groups.
    Coarse _pipelined variants stagger the two projection DMAs, using
    independent group sums or wider BF16 contractions (w4a16_mxu_pipelined).
    k_chunk selects up to 2048 decoded K rows per unpack.
    Factored and INT8 dots use one affine group (64 rows by default).
    Multitile down uses the full width if smaller, or a dividing subchunk.
    layer_idx addresses coarse [layers*experts, ...] panel banks directly.
    compact_routes uses a prefix scan for packed multitile decode.
    Keep logical gu_shape and dn_shape per layer so routing stays local.
    vmem_resident keeps up to 64 input and output rows on chip and streams
    coarse panel pairs once per active expert, with two or three DMA slots.
    two_stage_moe shards active experts over moe_workers, then reduces
    staged BF16 routes in FP32. It requires coarse split panels.
    """
    if two_stage_moe and (vmem_resident or not isinstance(weights, PackedTpuMoeWeights)
                          or not weights.coarse_panels or weights.q4_layout == "legacy"
                          or x.shape[0] > 64):
        raise ValueError("two_stage_moe requires coarse split panels, <=64 rows and vmem_resident=False")
    if type(moe_workers) is not int or moe_workers < 1:
        raise ValueError("moe_workers must be a positive integer")
    if isinstance(weights, PackedTpuMoeWeights):
        if tile_m is not None:
            raise ValueError("raw tile_m cannot describe a packed MoE launch")
        if down is not None or mode != "w4a16":
            raise ValueError("packed weights include down and require w4a16 execution")
        return _packed_moe(x, weights, ids, probabilities, shared, interpret, max_chunk_rows,
                           q4_decode=q4_decode, k_chunk=k_chunk, layer_idx=layer_idx,
                           compact_routes=compact_routes, vmem_resident=vmem_resident,
                           two_stage_moe=two_stage_moe, moe_workers=moe_workers,
                           dma_slots=dma_slots, symmetric_zero_bias=symmetric_zero_bias)
    if tile_m is not None and (type(tile_m) is not int or tile_m not in (8, 16, 64)):
        raise ValueError("tile_m requires raw weights and 8, 16 or 64 rows")
    if (q4_decode not in (None, "auto", "legacy") or k_chunk != 128 or layer_idx is not None
            or vmem_resident or dma_slots != 2 or symmetric_zero_bias):
        raise ValueError("decode tuning requires packed Q4")
    t = tile_size(arch)
    if codec not in ("q4_g64", "nvfp4", "bf16") or mode not in ("w4a8", "w4a16"):
        raise ValueError("unsupported expert codec or contraction")
    e, n, _ = (weights if codec == "bf16" else weights[0]).shape
    m, k = x.shape
    safe, valid = _validate_routes(x, ids, probabilities, e, k)
    if min(e, n, k) <= 0:
        raise ValueError("invalid expert or route dimensions")
    if down is not None and (n % 2 or (down if codec == "bf16" else down[0]).shape[:2] != (e, k)):
        raise ValueError("expected matching gate/up and down expert projections")
    supported = raw_tiles(t)
    if tile_m is not None and (type(tile_m) is not int or tile_m not in supported):
        raise ValueError("unsupported raw MoE tile_m")
    if not safe.size:
        ordered = jnp.zeros((0, n if down is None else k), jnp.float32)
    else:
        rows = tile_m if tile_m is not None else plan_segmented_work(
            safe.size, e, safe.shape[1], supported_tiles=supported).tile_m
        active, positions = _routes(safe, e, rows)
        indices = jnp.arange(safe.size) // safe.shape[1]
        x = jnp.asarray(x, jnp.bfloat16 if mode == "w4a16" else jnp.float32)
        routed = jnp.zeros((rows*active.size, k), x.dtype).at[positions].set(
            x[indices], unique_indices=True)
        values = _project(routed, weights, active, rows, t, codec, mode, interpret, pipeline_dma=pipeline_dma)
        if down is not None:
            gate, up = jnp.split(values.astype(jnp.bfloat16).astype(jnp.float32), 2, axis=1)
            hidden = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
            values = _project(hidden, down, active, rows, t, codec, mode, interpret, pipeline_dma=pipeline_dma)
            values = values.astype(jnp.bfloat16).astype(jnp.float32)
        ordered = values[positions]
    return _mix(ordered, probabilities, valid, shared, round_output=down is not None)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PackedTpuMoeWeights:
    """Logical [expert, output, input] shapes and DMA-ready MXU panels."""
    codec: str
    arch: str
    tile_n: int
    tile_k: int
    gu_shape: tuple
    dn_shape: tuple | None
    gu_panels: object = None
    dn_panels: object = None
    fused_panels: object = None
    gu_gains: object = None
    dn_gains: object = None
    fused_gains: object = None
    fused_multitile: bool = False
    coarse_panels: bool = False
    affine_bf16_exact: bool = False
    q4_layout: str = "legacy"
    vmem_limit_bytes: int | None = None
    group_size: int = 64

    def tree_flatten(self):
        leaves = (self.gu_panels, self.dn_panels, self.fused_panels,
                  self.gu_gains, self.dn_gains, self.fused_gains)
        metadata = (self.codec, self.arch, self.tile_n, self.tile_k, self.gu_shape, self.dn_shape,
                    self.fused_multitile, self.coarse_panels, self.affine_bf16_exact, self.q4_layout,
                    self.vmem_limit_bytes, self.group_size)
        return leaves, metadata

    @classmethod
    def tree_unflatten(cls, metadata, leaves):
        # Wave 43 stored a single optional VMEM limit after the six base fields.
        if len(metadata) == 7 and type(metadata[6]) is not bool:
            return cls(*metadata[:6], *leaves, vmem_limit_bytes=metadata[6])
        return cls(*metadata[:6], *leaves, *metadata[6:])


def _weights_vmem_limit(weights):
    return resolve_vmem_limit(weights.arch, weights.vmem_limit_bytes)


def _round_up(n, tile):
    return n + (-n % tile)


def q4_packed_panel_rows(bk: int, group_size: int = 64) -> int:
    """Word rows plus an eight-row-aligned tail of FP16 scale/bias pairs."""
    if type(group_size) is not int or group_size not in (64, 128, 256):
        raise ValueError("group_size must be 64, 128 or 256")
    return bk // 8 + math.ceil(bk / (8 * group_size)) * 8


def _weight_shape(weight, codec, group_size: int = 64):
    if codec == "bf16":
        e, n, k = weight.shape
    else:
        words, scale, extra = weight
        e, n, width = words.shape
        k = width * 8
        group = 16 if codec == "nvfp4" else group_size
        if words.dtype != np.uint32 or k % group or scale.shape != (e, n, k // group):
            raise ValueError("expected uint32 words and one scale per complete group")
        if codec == "nvfp4":
            if scale.dtype != np.uint8 or np.broadcast_shapes(np.shape(extra), (e,)) != (e,):
                raise ValueError("expected uint8 NVFP4 scales and scalar or per-expert gain")
        else:
            if extra.shape != scale.shape:
                raise ValueError("expected affine bias per group")
            if any(a.dtype not in (np.float16, np.float32) for a in (scale, extra)):
                raise ValueError("TPU packed Q4 requires float16 or float32 scales and biases")
    if min(e, n, k) <= 0:
        raise ValueError("empty expert weight dimension")
    return e, n, k


def _fill_panels(dest, weight, codec, bk, split=False, *, allow_lossy_meta=False, group_size: int = 64):
    """Pack on the host, limiting temporary arrays to one tile across experts."""
    _, nt, kt, _, bn = dest.shape
    bf = codec == "bf16"
    raw = np.asarray(weight if bf else weight[0])
    if bf and raw.dtype == np.uint16:
        raw = raw.view(jnp.bfloat16)
    n = raw.shape[1]
    if not bf:
        scale = np.asarray(weight[1])
        if codec == "q4_g64":
            bias = np.asarray(weight[2])
    # A fused panel puts gate and up in separate, equally sized halves.
    halves = 2 if split else 1
    width = n // 2 if split else bn
    for j in range(nt * halves):
        src = slice(j*width, min((j+1)*width, n))
        start = j % halves * (bn//halves)
        for p in range(kt):
            panel = dest[:, j//halves, p, :, start:start+src.stop-src.start]
            if bf:
                values = raw[:, src, p*bk:(p+1)*bk]
                panel[:, :values.shape[-1]] = values.swapaxes(1, 2)
                continue
            # Transpose 8x8 nibbles within each 64-element K group. Each
            # shift of eight adjacent words now yields eight consecutive rows.
            words = raw[:, src, p*(bk//8):(p+1)*(bk//8)]
            for s in range(8):
                lanes = words[..., s::8].swapaxes(1, 2)
                for r in range(8):
                    panel[:, r:8*lanes.shape[1]:8] |= ((lanes >> (4*r)) & 15) << (4*s)
            metadata = panel[:, bk//8:]
            if codec == "q4_g64":
                idx = (slice(None), src, slice(p*(bk//group_size), (p+1)*(bk//group_size)))
                lo = _checked_f16_bits(scale[idx], allow_lossy=allow_lossy_meta)
                hi = _checked_f16_bits(bias[idx], allow_lossy=allow_lossy_meta)
                metadata[:, :lo.shape[-1]] = (lo | (hi << 16)).swapaxes(1, 2)
            else:
                scales = scale[:, src, p*(bk//16):(p+1)*(bk//16)]
                for i in range(4):
                    byte = scales[..., i::4].swapaxes(1, 2)
                    metadata[:, :byte.shape[1]] |= byte.astype(np.uint32) << (8*i)


def _packed_vmem_bytes(codec, bk, bn, d_pad, rows, fused, *, full=False, group_size: int = 64):
    """Persistent scratch excluding scalar metadata, semaphores and compiler spills."""
    panel_rows = q4_packed_panel_rows(bk, group_size) if codec == "q4_g64" else packed_panel_rows(codec, bk)
    weights = 2 * panel_rows * bn * (2 if codec == "bf16" else 4)
    # Full FFNs retain FP32 in both output buffers until the route mix.
    output = (8 if full or fused else 4) * bn
    return weights + rows * (4 * d_pad + output + 4 * bn + (2 * bk if fused else 0))


def _affine_bf16_exact(weight):
    """Factoring elides legacy BF16 rounding. Check all 16 values once on the host."""
    for scale, bias in zip(np.asarray(weight[1]), np.asarray(weight[2]), strict=True):
        s, b = scale.astype(np.float32), bias.astype(np.float32)
        for q in range(16):
            values = q*s + b
            if not np.isfinite(values).all() or np.any(values.view(np.uint32) & 0xffff):
                return False
    return True


def pack_q4_split_pairs(panel, tile_k, q4_layout="byte_pair", *, group_size: int = 64):
    """Reorder legacy [..., packed_rows, N] panels once, before transfer.

    TPU bitcast expands the penultimate axis, interleaving lanes *within*
    each word. For P outputs per word, extraction i must therefore read
    K = 8*P*i + P*row + lane from legacy [shift, row] order. Keep all
    eight nibbles and copy the aligned FP16 metadata verbatim.
    """
    lanes = {"bf16_pair": 2, "byte_pair": 4, "native_u4": 8}.get(q4_layout)
    rows = q4_packed_panel_rows(tile_k, group_size)
    if (not lanes or tile_k <= 0 or tile_k % group_size or panel.dtype != np.uint32
            or panel.shape[-2] != rows):
        raise ValueError("expected aligned Q4 panels and a split layout")
    # Restrict temporaries to one plane. Also works in a jitted offline repack.
    xp = np if isinstance(panel, np.ndarray) else jnp
    words = panel[..., :tile_k//8, :].reshape(*panel.shape[:-2], tile_k//64, 8, panel.shape[-1])
    packed = xp.zeros_like(words)
    for s in range(8):
        i, lane = s % (8//lanes), s // (8//lanes)
        k = 8*lanes*i + lanes*np.arange(8) + lane
        shifts = xp.asarray((k//8*4).astype(np.uint32))[:, None]
        plane = (words[..., k % 8, :] >> shifts) & 15
        packed = packed | (plane << (4*s))
    packed = packed.reshape(*panel.shape[:-2], tile_k//8, panel.shape[-1])
    return xp.concatenate((packed, panel[..., tile_k//8:, :]), axis=-2)


_BYTE_EPI = ("w4a8_byte_factored_epi_bf16", "w4a8_split_u8_factored_epi_bf16")
_BYTE_FACTORED = ("w4a8_byte_factored_bf16", "w4a8_split_u8_factored_bf16", *_BYTE_EPI)
_BYTE_MXU_S = ("w4a8_byte_mxu_s_bf16", "w4a8_split_u8_mxu_s_bf16")
_BYTE_FACTORED_I8 = ("w4a8_byte_factored_i8", "w4a8_split_u8_factored_i8")
_BYTE_FACTORED_I8_C = ("w4a8_byte_factored_i8_c", "w4a8_split_u8_factored_i8_c")
_FACTORED_BYTES = (*_BYTE_FACTORED, *_BYTE_FACTORED_I8, *_BYTE_FACTORED_I8_C)


def _integer_activations(mode):
    return mode.startswith("w4a8") and "_mxu_" not in mode and mode not in _BYTE_FACTORED


def _split_mode(layout, mode):
    choices = {
        "bf16_pair": ("w4a16_factored_pair", "w4a16_factored_pair_exact", "w4a16_centered_pair", "w4a16_mxu_pair",
                      "w4a16_factored_pair_pipelined", "w4a16_mxu_pair_vec",
                      "w4a16_mxu_pair_bf16", "w4a16_centered_mxu_bf16"),
        "byte_pair": ("w4a8_byte_pair", "w4a8_split_u8", "w4a8_byte_pair_pipelined",
                      "w4a8_split_u8_pipelined", "w4a8_byte_mxu_bf16", "w4a8_byte_mxu_f32",
                      "w4a8_split_u8_mxu_bf16", *_FACTORED_BYTES, *_BYTE_MXU_S),
        "native_u4": ("w4a8_native_u4", "w4a8_native_i4"),
    }.get(layout)
    if not choices or mode not in (None, "auto", *choices):
        raise ValueError("incompatible split Q4 layout and decode mode")
    return choices[0] if mode in (None, "auto") else mode


def pack_moe_weights_tpu(gu, down=None, *, codec="q4_g64", arch="v5e",
                         tile_n=None, tile_k=None, fuse_multitile=False, coarse_panels=None,
                         q4_layout="legacy", vmem_limit_bytes: int | None = None,
                         allow_lossy_meta: bool = False, group_size: int = 64):
    """Pack once before device_put. Abstract inputs describe the same layout.

    fuse_multitile uses two full-width gate/up panels per K step and a
    separate [512,F] down layout. For Qwen use tile_n=768, tile_k=1024.
    coarse_panels stores each complete projection in one contiguous DMA,
    selected automatically for v6e multitile banks that fit VMEM.
    Only metadata rows need rounding to a multiple of eight. Supply one
    FP16 scale/bias pair per Q4 group in both projections.
    """
    tile_size(arch)
    if codec not in ("q4_g64", "nvfp4", "bf16"):
        raise ValueError("unsupported expert codec")
    if (type(group_size) is not int or group_size not in (64, 128, 256)
            or group_size != 64 and codec != "q4_g64"):
        raise ValueError("group_size must be 64, 128 or 256 for Q4")
    shape = _weight_shape(gu, codec, group_size)
    e, n, k = shape
    dn_shape = None if down is None else _weight_shape(down, codec, group_size)
    if dn_shape is not None and (n % 2 or dn_shape != (e, k, n//2)):
        raise ValueError("expected matching gate/up and down projections")
    bn, bk = moe_panel_tiles(arch, codec, n, k, dn_shape is not None, tile_n, tile_k)
    if bk % group_size:
        raise ValueError("tile_k must be a multiple of group_size")
    nt, kt = _round_up(n, bn)//bn, _round_up(k, bk)//bk
    nd = _round_up(k, bn)//bn
    fused = dn_shape is not None and nt == 1 and bn >= 256 and n//2 <= bk
    rows = q4_packed_panel_rows(bk, group_size) if codec == "q4_g64" else packed_panel_rows(codec, bk)
    d_pad = kt * bk
    # Unfused projections reuse the scratch layout at different input widths.
    max_input = max(d_pad, _round_up(n//2, bk)) if dn_shape and not fused else d_pad
    vmem_limit = resolve_vmem_limit(arch, vmem_limit_bytes)
    est_scratch = _packed_vmem_bytes(codec, bk, bn, max_input, 64, fused,
                                     full=dn_shape is not None, group_size=group_size)
    if coarse_panels and not fuse_multitile:
        raise ValueError("coarse_panels requires fuse_multitile=True")
    if fuse_multitile:
        if codec != "q4_g64" or not dn_shape or n != 2*bn or k % 512:
            raise ValueError("multitile requires packed Q4 gate/up with F=tile_n and D divisible by 512")
        if coarse_panels is None:
            coarse_panels = arch == "v6e" and _multitile_vmem_bytes(
                bk, bn, k, True, group_size=group_size) < vmem_limit
        est_scratch = _multitile_vmem_bytes(bk, bn, k if coarse_panels else d_pad, coarse_panels,
                                            group_size=group_size)
    if group_size != 64 and down is not None and (not coarse_panels or q4_layout == "legacy"):
        raise ValueError(f"G{group_size} expert pairs require coarse split panels")
    if fused and (buffers := resident_moe_buffers(64, e, k, bn, bk, codec)):
        # At most 64 tokens use the resident path. Its input, routing table,
        # double-buffered weights and FP32 output coexist in VMEM.
        est_scratch = max(est_scratch, resident_moe_bytes(buffers, codec))
    if est_scratch >= vmem_limit:
        raise ValueError(f"packed MoE tiles ({bn}, {bk}) exceed {vmem_limit} B VMEM limit")
    dtype = jnp.bfloat16 if codec == "bf16" else np.uint32
    metadata = codec, arch, bn, bk, shape, dn_shape
    source = gu if codec == "bf16" else gu[0]
    abstract = isinstance(source, (jax.ShapeDtypeStruct, jax.core.Tracer))
    exact = fuse_multitile and not abstract and _affine_bf16_exact(gu) and _affine_bf16_exact(down)
    if q4_layout != "legacy":
        _split_mode(q4_layout, None)
        if not coarse_panels or (q4_layout == "bf16_pair" and not (abstract or exact)):
            raise ValueError("split Q4 needs coarse panels and BF16-exact affine values for BF16 pairs")

    def allocate(*dims):
        if abstract:
            return jax.ShapeDtypeStruct((*dims, rows, bn), dtype)
        return np.zeros((*dims, rows, bn), dtype)

    def gains(*weights):
        if abstract:
            return jax.ShapeDtypeStruct((2, e), np.float32)
        result = np.ones((2, e), np.float32)
        if codec == "nvfp4":
            for i, weight in enumerate(weights):
                result[i] = np.asarray(weight[2], np.float32) / np.float32(2688)
        return result

    if fused:
        panels = allocate(e, kt+nd)
        if not abstract:
            _fill_panels(panels[:, None, :kt], gu, codec, bk, True, allow_lossy_meta=allow_lossy_meta)
            _fill_panels(panels[:, kt:, None], down, codec, bk, allow_lossy_meta=allow_lossy_meta)
        return PackedTpuMoeWeights(*metadata, fused_panels=panels, fused_gains=gains(gu, down),
                                   vmem_limit_bytes=vmem_limit_bytes)

    if coarse_panels:
        def whole(weight, width, outputs):
            dims = (e, 1, 1, q4_packed_panel_rows(width, group_size), outputs)
            if abstract:
                return jax.ShapeDtypeStruct(dims, dtype)
            panel = np.zeros(dims, dtype)
            _fill_panels(panel, weight, codec, width, allow_lossy_meta=allow_lossy_meta, group_size=group_size)
            if q4_layout != "legacy":
                return pack_q4_split_pairs(panel, width, q4_layout, group_size=group_size)
            return panel

        return PackedTpuMoeWeights(*metadata, gu_panels=whole(gu, k, n), dn_panels=whole(down, bn, k),
                                   fused_multitile=True, coarse_panels=True, affine_bf16_exact=exact,
                                   q4_layout=q4_layout, vmem_limit_bytes=vmem_limit_bytes,
                                   group_size=group_size)
    a = allocate(e, nt, kt)
    if fuse_multitile:
        dims = (e, k//512, 1, packed_panel_rows(codec, bn), 512)
        b = jax.ShapeDtypeStruct(dims, dtype) if abstract else np.zeros(dims, dtype)
        if not abstract:
            _fill_panels(a, gu, codec, bk, allow_lossy_meta=allow_lossy_meta)
            _fill_panels(b, down, codec, bn, allow_lossy_meta=allow_lossy_meta)
        return PackedTpuMoeWeights(*metadata, gu_panels=a, dn_panels=b, fused_multitile=True,
                                   affine_bf16_exact=exact, vmem_limit_bytes=vmem_limit_bytes)
    b = None if down is None else allocate(e, nd, _round_up(n//2, bk)//bk)
    if not abstract:
        _fill_panels(a, gu, codec, bk, allow_lossy_meta=allow_lossy_meta, group_size=group_size)
        if down is not None:
            _fill_panels(b, down, codec, bk, allow_lossy_meta=allow_lossy_meta, group_size=group_size)
    return PackedTpuMoeWeights(*metadata, gu_panels=a, dn_panels=b, gu_gains=gains(gu),
                               dn_gains=None if down is None else gains(down),
                               vmem_limit_bytes=vmem_limit_bytes, group_size=group_size)


def select_tpu_moe_dispatch(codec, *, prepacked=False, fused_swiglu=False,
                            custom_epilogue=False, arch="v5e", m_per_expert=16):
    """Prefer native ragged_dot for unpacked BF16/FP8/S8; Pallas W4A16 for 4-bit or fused ops."""
    tile_size(arch)
    w4 = codec in ("q4_g64", "nvfp4")
    custom = w4 or prepacked or fused_swiglu or custom_epilogue
    # Both q4_g64 (g=64) and nvfp4 (g=16) have group_size < MXU_K (128 v5e / 256 v6e),
    # so W4A16 strictly beats W4A8 across all batch sizes on TPU v5e and v6e.
    return {"backend": "tpu_pallas" if custom else "ragged_dot", "mode": "w4a16"}


def _validate_routes(x, ids, probabilities, e, k):
    if isinstance(ids, np.ndarray) and ids.dtype.kind in "iu" and ids.itemsize > 4:
        # XLA with x64 disabled would otherwise wrap 2**32 onto expert zero.
        ids = np.where((ids >= 0) & (ids < e), ids, e).astype(np.int32)
    ids = jnp.asarray(ids)
    if (ids.ndim != 2 or ids.shape != probabilities.shape or ids.shape[0] != x.shape[0]
            or x.ndim != 2 or x.shape[1] != k or not jnp.issubdtype(ids.dtype, jnp.integer)):
        raise ValueError("invalid expert or route dimensions")
    if ids.dtype.itemsize < 4:
        ids = ids.astype(jnp.int32)
    valid = (ids >= 0) & (ids < e)
    return jnp.where(valid, ids, 0).astype(jnp.int32), valid


def _mix(ordered, probabilities, valid, shared, round_output=False):
    routes = ordered.reshape(*valid.shape, ordered.shape[-1]).astype(jnp.float32)
    result = jnp.sum(routes * jnp.asarray(probabilities, jnp.float32)[..., None], axis=1)
    if round_output:
        result = result.astype(jnp.bfloat16).astype(jnp.float32)
    # Out-of-range routes fail visibly under JIT without a host callback.
    result = jnp.where(jnp.all(valid, axis=1, keepdims=True), result, jnp.nan)
    return result if shared is None else result + shared


def ragged_dot_moe(x, gate_up, ids, probabilities, *, down=None, shared=None,
                   weights_transposed=False, precomputed_routes=None):
    """BF16 grouped dot on logical [E,N,K] weights, or [E,K,N] if transposed.

    When precomputed_routes=(sizes, order) is passed, the caller guarantees that
    sizes == bincount(ids.ravel(), minlength=E) and order is a valid permutation
    matching ids.ravel(); static shapes and integer dtypes are validated here.
    """
    def rhs(w):
        w = _bf16_weight(w)
        return w if weights_transposed else w.swapaxes(1, 2)

    gate_up = rhs(gate_up)
    e, k, n = gate_up.shape
    safe, valid = _validate_routes(x, ids, probabilities, e, k)
    if down is not None:
        down = rhs(down)
        if n % 2 or down.shape != (e, n//2, k):
            raise ValueError("expected matching gate/up and down projections")
    if not safe.size:
        empty = jnp.zeros((0, k if down is not None else n), jnp.float32)
        return _mix(empty, probabilities, valid, shared, down is not None)
    if precomputed_routes is None:
        sizes = jnp.bincount(safe.ravel(), length=e)
        order = jnp.argsort(safe.ravel(), stable=True)
    else:
        if len(precomputed_routes) != 2:
            raise ValueError("expected (sizes, order) for precomputed_routes")
        sizes, order = (jnp.asarray(v) for v in precomputed_routes)
        if (sizes.shape != (e,) or order.shape != (safe.size,)
                or not jnp.issubdtype(sizes.dtype, jnp.integer)
                or not jnp.issubdtype(order.dtype, jnp.integer)):
            raise ValueError("invalid precomputed_routes shapes or dtypes")
        sizes, order = sizes.astype(jnp.int32), order.astype(jnp.int32)
    rows = jnp.asarray(x, jnp.bfloat16)[order // safe.shape[1]]
    values = lax.ragged_dot(
        rows, gate_up, sizes, precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)
    if down is not None:
        gate, up = jnp.split(values, 2, axis=1)
        hidden = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
        values = lax.ragged_dot(
            hidden, down, sizes, precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)
    ordered = jnp.zeros_like(values).at[order].set(values, unique_indices=True)
    return _mix(ordered, probabilities, valid, shared, down is not None)


def _direct_routes(safe, experts):
    """Direct O(r^2) unique-expert routing for small decode batches (B <= 4).

    Avoids the O(r * E) indicator matrix and E-wide prefix scans of
    _compact_routes when only a handful of experts are active, while preserving
    disjoint chunk ownership and bit-exact MoE outputs (including duplicate
    expert IDs). Note: active `owners` are emitted in first-appearance order
    rather than ascending expert-ID order.
    """
    flat = safe.ravel()
    r = flat.size
    m_e = min(r, experts)
    eq = flat[:, None] == flat[None, :]
    tri = jnp.tril(eq)
    rank = jnp.sum(tri, axis=1, dtype=jnp.int32) - 1
    is_first = rank == 0
    exp_slot = jnp.cumsum(is_first, dtype=jnp.int32) - 1
    total = jnp.sum(is_first, dtype=jnp.int32)[None]
    counts = jnp.sum(eq, axis=1, dtype=jnp.int32)
    slot_match = (jnp.arange(m_e, dtype=jnp.int32)[:, None] == exp_slot[None, :]) & is_first[None, :]
    owners = jnp.sum(jnp.where(slot_match, flat[None, :], 0), axis=1, dtype=jnp.int32)
    slot_counts = jnp.sum(jnp.where(slot_match, counts[None, :], 0), axis=1, dtype=jnp.int32)
    slot_chunks = (slot_counts + 7) // 8
    ends = jnp.cumsum(slot_chunks, dtype=jnp.int32)
    starts = ends - slot_chunks
    owner_slot = jnp.sum(jnp.where(tri & is_first[None, :], exp_slot[None, :], 0), axis=1, dtype=jnp.int32)
    positions = starts[owner_slot] * 8 + rank
    r_pad = capacity_tiles(r, experts, 8) * 8
    return total, owners, starts, ends, positions, r_pad


def _compact_routes(safe, experts, *, by_expert=False):
    """Stable 8-row microtiles for decode. Trade a small [routes,E] prefix
    scan for argsort, inverse permutation and binary-search gathers.
    """
    flat = safe.ravel()
    r = flat.size
    selected = flat[:, None] == jnp.arange(experts)
    ranks = jnp.cumsum(selected, axis=0, dtype=jnp.int32)
    chunks = (ranks[-1] + 7) // 8
    ends = jnp.cumsum(chunks)
    offsets = (ends-chunks)*8
    positions = jnp.sum(jnp.where(selected, offsets+ranks-1, 0), axis=1)
    r_pad = capacity_tiles(r, experts, 8) * 8
    if by_expert:
        # One scalar descriptor per active expert, irrespective of skew.
        active = jnp.cumsum(chunks > 0, dtype=jnp.int32)
        indices = jnp.arange(min(r, experts), dtype=jnp.int32)
        owners = jnp.minimum(jnp.sum(indices[:, None] >= active, axis=1), experts-1)
        return active[-1:], owners, (ends-chunks)[owners], ends[owners], positions, r_pad
    indices = jnp.arange(r_pad//8, dtype=jnp.int32)
    owners = jnp.sum(indices[:, None] >= ends, axis=1)
    owners = jnp.minimum(owners, experts-1)
    return ends[-1:], owners, indices*8, None, positions, r_pad


def _packed_routes(safe, experts, max_chunk_rows=128, *, microtiles=False):
    """Split stable expert runs without changing the padding or inverse permutation."""
    if type(max_chunk_rows) is not int or max_chunk_rows not in (8, 16, 64, 128):
        raise ValueError("max_chunk_rows must be 8, 16, 64 or 128")
    cap = 8 if microtiles else max_chunk_rows
    flat = safe.ravel()
    r = flat.size
    order = jnp.argsort(flat, stable=True)
    counts = jnp.bincount(flat, length=experts).astype(jnp.int32)
    chunks = (counts + cap - 1) // cap
    ends = jnp.cumsum(chunks)
    num_chunks = ends[-1:]
    indices = jnp.arange(max(1, capacity_tiles(r, experts, cap)), dtype=jnp.int32)
    chunk_e = jnp.minimum(jnp.searchsorted(ends, indices, side="right"), experts-1)
    offsets = indices - (ends - chunks)[chunk_e]
    raw = jnp.minimum(cap, counts[chunk_e] - offsets*cap)
    lengths = jnp.where(indices < num_chunks[0], (raw+7)//8*8, 0)
    starts = jnp.cumsum(lengths) - lengths
    padded = (counts+7)//8*8
    prefix = (jnp.cumsum(padded) - padded) - (jnp.cumsum(counts) - counts)
    spots = prefix[flat[order]] + jnp.arange(r, dtype=jnp.int32)
    positions = jnp.zeros_like(order).at[order].set(spots, unique_indices=True)
    return num_chunks, chunk_e, starts, lengths, positions, capacity_tiles(r, experts, 8) * 8


def _decode_panel_meta(buf, slot, bk, codec, gain, q4_decode="legacy", *, group_size: int = 64):
    """Load aligned (8k, B_N) metadata rows once per panel and decode in VREGs."""
    if codec == "bf16":
        return None
    first = bk // 8
    meta = buf[slot, first:q4_packed_panel_rows(bk, group_size), :]
    if codec == "q4_g64":
        # Shifted BF16 pairs need their bias correction in FP32 before rounding.
        if ("_mxu_" in q4_decode and q4_decode.endswith("_bf16")
                and q4_decode not in (*_BYTE_MXU_S, "w4a16_centered_mxu_bf16", "w4a16_mxu_pair_bf16")):
            return fp16_u16_to_bf16_jax(meta), fp16_u16_to_bf16_jax(meta >> 16)
        scale, bias = fp16_u16_to_fp32_jax(meta), fp16_u16_to_fp32_jax(meta >> 16)
        if q4_decode in ("w4a16_centered_pair", "w4a16_centered_mxu_bf16"):
            bias = bias + jnp.float32(8) * scale
        if q4_decode in ("magic_f32", "bf16_vpu", "w4a16_magic_bf16",
                         "w4a16_factored", "w4a16_factored_bits", "w4a16_factored_pair", "w4a16_mxu_pair",
                         "w4a16_factored_pair_pipelined", "w4a16_mxu_pair_vec", "w4a16_mxu_pair_bf16"):
            bias = bias - jnp.float32(16) * scale
        if q4_decode in ("bf16_vpu", "w4a16_centered_mxu_bf16", "w4a16_mxu_pair_bf16"):
            scale, bias = scale.astype(jnp.bfloat16), bias.astype(jnp.bfloat16)
        return scale, bias
    return tuple(swar_e4m3fn_decode_jax((meta >> (8 * j)) & 255) * gain for j in range(4))


def _decode_rhs(buf, slot, ks, codec, decoded_meta, q4_decode="legacy", k_chunk=128, *, group_size: int = 64):
    """Expand complete groups from aligned (8, B_N) VREG blocks."""
    if codec == "bf16":
        return buf[slot, ks*128:(ks+1)*128, :]
    blocks = []
    groups = k_chunk // 64
    for g in range(groups * ks, groups * (ks + 1)):
        words = buf[slot, 8*g:8*g + 8, :]
        if codec == "q4_g64" and decoded_meta is not None:
            index = g*64//group_size
            scale = decoded_meta[0][index:index + 1, :]
            bias = decoded_meta[1][index:index + 1, :]
        elif codec != "q4_g64":
            scales = tuple(m[g:g + 1, :] for m in decoded_meta)
        for s in range(8):
            if q4_decode in ("w4a16_factored_q", "w4a8_int8"):
                dtype = jnp.int8 if q4_decode == "w4a8_int8" else jnp.bfloat16
                blocks.append(((words >> (4*s)) & 15).astype(jnp.int32).astype(dtype))
                continue
            if codec == "q4_g64" and q4_decode != "legacy":
                # At exponent 4 the high four mantissa bits contribute 8,4,2,1.
                sh = 19 - 4*s
                shifted = words << sh if sh > 0 else words >> -sh
                bits = (shifted & jnp.uint32(0x00780000)) | jnp.uint32(0x41800000)
                q16 = lax.bitcast_convert_type(bits, jnp.float32)
                if q4_decode == "w4a16_factored":
                    blocks.append(q16.astype(jnp.bfloat16))
                    continue
                if q4_decode in ("bf16_vpu", "w4a16_magic_bf16"):
                    q16 = q16.astype(jnp.bfloat16)
                v = q16 * scale + bias
            elif codec == "q4_g64":
                q = words if s == 0 else (words >> (4 * s))
                if s != 7:
                    q = q & 15
                v = q.astype(jnp.int32).astype(jnp.float32) * scale + bias
            else:
                v = _e2m1_nibble_fp32_fast(words, s) * scales[s // 2]
            blocks.append(v.astype(jnp.bfloat16))
    return jnp.concatenate(blocks, axis=0)


def _unpack_groups(words, mode):
    """[G,8,N] transposed words -> [G,64,N], with shift-major K order."""
    groups, _, n = words.shape
    if mode in ("w4a16_factored_pair", "w4a16_factored_pair_exact", "w4a16_centered_pair", "w4a16_mxu_pair",
                "w4a16_factored_pair_pipelined", "w4a16_mxu_pair_vec",
                "w4a16_mxu_pair_bf16", "w4a16_centered_mxu_bf16"):
        # Each shifted word contains two independent BF16 mantissas.
        # 0x4180 | q<<3 represents 16+q exactly, including q=15.
        bits = (words << 3, words >> 1, words >> 5, words >> 9)
        rhs = jnp.concatenate([pltpu.bitcast((x & 0x00780078) | 0x41804180, jnp.bfloat16)
                               for x in bits], axis=1)
        # Optional extra subtraction avoids cancellation in long residual chains.
        if mode in ("w4a16_centered_pair", "w4a16_centered_mxu_bf16"):
            # Contract q-8 directly. Symmetric groups then have zero correction.
            return rhs - jnp.bfloat16(24)
        return rhs - jnp.bfloat16(16) if "exact" in mode else rhs
    if mode.startswith("w4a8_byte_"):
        lo = pltpu.bitcast(words & 0x0f0f0f0f, jnp.int8)
        hi = pltpu.bitcast((words >> 4) & 0x0f0f0f0f, jnp.int8)
        return jnp.concatenate((lo, hi), axis=1)
    if mode.startswith("w4a8_split_u8"):
        b = pltpu.bitcast(words, jnp.uint8)
        return jnp.concatenate((b & 15, b >> 4), axis=1).astype(jnp.int8)
    if mode == "w4a8_native_u4":
        return pltpu.bitcast(words, jnp.uint4).astype(jnp.int8)
    if mode == "w4a8_native_i4":
        return pltpu.bitcast(words, jnp.int4).astype(jnp.int8) & 15
    if mode.endswith(("_pipelined", "_shift")) or mode == "w4a16_mxu_fast":
        # Convert each word once. The mask also removes sign extension
        # from the high nibble. Adjacent shift planes form one MXU RHS.
        signed = words.astype(jnp.int32)
        dtype = (jnp.int8 if mode.startswith("w4a8") else
                 jnp.float32 if mode.startswith("w4a16_mxu") else jnp.bfloat16)
        planes = [((signed >> (4*s)) & 15).astype(dtype) for s in range(8)]
        return jnp.concatenate(planes, axis=1)
    # Keep shifts static for single-group Mosaic kernels. The batched
    # variants broadcast the shift axis over all groups in one operation.
    if groups == 1:
        codes = jnp.stack([(words >> (4*s)) & 15 for s in range(8)], axis=1)
    else:
        shifts = 4*jnp.arange(8, dtype=jnp.uint32)
        codes = (words[:, None] >> shifts[None, :, None, None]) & 15
    if mode == "w4a16_factored_bits":
        # Preserve the old 16+q affine convention without changing bitwidth.
        codes = codes + 16
    dtype = jnp.int8 if mode == "w4a8_int8_fast" else jnp.bfloat16
    return codes.astype(jnp.int32).astype(dtype).reshape(groups, 64, n)


def _q4_panel_dot(lhs, buf, slot, width, acc, mode, k_chunk, dummy=None, *, symmetric_zero_bias=False,
                  group_size: int = 64):
    """Contract one packed panel. INT8 callers scale once after the entire K reduction."""
    if mode == "_fast_unpack_only":
        for g in range(width // 64):
            words = buf[slot, 8*g:8*g+8, :][None]
            rhs = _unpack_groups(words, "w4a16_factored_q_fast")
            # Keep every lane observable without a horizontal FP32 reduce
            # on each group. Eight exact 4-bit additions fit in BF16.
            lanes = [rhs[0, s:s+8] for s in range(0, 64, 8)]
            while len(lanes) > 1:
                lanes = [a+b for a, b in zip(lanes[::2], lanes[1::2])]
            acc += lanes[0].astype(jnp.float32)
        return (acc + jnp.sum(lhs, axis=1, keepdims=True, dtype=jnp.float32)) / width
    if mode == "_unpack_only":
        # Reduce every decoded lane and keep both projections observable.
        for g in range(width // 64):
            rhs = _decode_rhs(buf, slot, g, "q4_g64", None, "w4a16_factored_q", 64)
            acc += jnp.sum(rhs.reshape(8, 8, -1), axis=1, dtype=jnp.float32)
        return (acc + jnp.sum(lhs, axis=1, keepdims=True, dtype=jnp.float32)) / width
    meta = _decode_panel_meta(buf, slot, width, "q4_g64", None, mode, group_size=group_size)
    groups = width//group_size
    factored = mode in _FACTORED_BYTES
    int_factored = mode in (*_BYTE_FACTORED_I8, *_BYTE_FACTORED_I8_C)
    # Center before rounding to BF16. A raw zero offset already needs
    # no correction. A symmetric bank may also encode b = -8*s.
    center = symmetric_zero_bias or mode in (*_BYTE_EPI, *_BYTE_MXU_S)
    if mode in _BYTE_FACTORED_I8_C and not symmetric_zero_bias:
        meta = meta[0], meta[1] + 8.*meta[0]
    if center:
        shift = jnp.where(meta[1] == 0, 0., 8.)
        if not symmetric_zero_bias:
            meta = meta[0], meta[1] + shift*meta[0]
        shift = shift.astype(jnp.int8 if int_factored else jnp.bfloat16)

    def unpack(start, stop):
        # Larger groups share metadata across independently permuted G64 blocks.
        words = buf[slot, start*(group_size//8):stop*(group_size//8), :]
        codes = _unpack_groups(words.reshape(-1, 8, words.shape[-1]), mode)
        codes = codes.reshape(stop-start, group_size, -1)
        if center:
            if int_factored:
                return (codes.astype(jnp.int16) - shift[start:stop, None, :].astype(jnp.int16)).astype(jnp.int8)
            return codes.astype(shift.dtype) - shift[start:stop, None, :]
        if mode in _BYTE_FACTORED_I8_C:
            return (codes.astype(jnp.int16) - jnp.int16(8)).astype(jnp.int8)
        return codes

    def add_bias(value, sums, biases):
        # Rounding the group sums or offsets to BF16 before cancellation
        # loses significant bits for asymmetric G64 min/max weights.
        return value + lax.dot_general(sums, biases[:groups], (((1,), (0,)), ((), ())),
                                       precision=lax.Precision.HIGHEST, preferred_element_type=jnp.float32)

    if mode in ("w4a16_mxu_pair_vec", "w4a16_mxu_pair_bf16", "w4a16_centered_mxu_bf16",
                "w4a8_byte_mxu_bf16", "w4a8_byte_mxu_f32", "w4a8_split_u8_mxu_bf16", *_BYTE_MXU_S):
        # The metadata dtype controls the wide affine. The dot always uses
        # BF16 operands with FP32 accumulation, independent of packing.
        k_chunk = max(k_chunk, group_size)
        for start in range(0, width, k_chunk):
            stop = min(width, start+k_chunk)
            q = unpack(start//group_size, stop//group_size)
            scale, bias = (v[start//group_size:stop//group_size, None, :] for v in meta)
            if mode in _BYTE_MXU_S:
                rhs = q.astype(jnp.bfloat16)*scale.astype(jnp.bfloat16)
            else:
                rhs = q.astype(scale.dtype)*scale + bias
            acc += _bf16_dot(lhs[:, start:stop], rhs.astype(jnp.bfloat16).reshape(stop-start, -1))
        if mode in _BYTE_MXU_S and not symmetric_zero_bias:
            sums = jnp.sum(lhs.reshape(lhs.shape[0], groups, group_size), axis=-1, dtype=jnp.float32)
            return add_bias(acc, sums, meta[1])
        return acc
    if mode in ("w4a16_mxu_pipelined", "w4a16_mxu_fast", "w4a16_mxu_pair"):
        # Amortize the affine epilogue across rows for large decode batches.
        # Reconstruct each group's affine weights before combining K groups.
        chunk = 512 if mode == "w4a16_mxu_fast" and k_chunk == 512 else 256
        if mode == "w4a16_mxu_pair":
            chunk = max(256, k_chunk)
        for start in range(0, width, chunk):
            stop = min(width, start+chunk)
            blocks = []
            for g in range(start//group_size, stop//group_size):
                q = unpack(g, g+1)[0]
                rhs = q.astype(jnp.float32)*meta[0][g:g+1] + meta[1][g:g+1]
                blocks.append(rhs.astype(jnp.bfloat16))
            acc += _bf16_dot(lhs[:, start:stop], jnp.concatenate(blocks, axis=0))
        return acc
    pipelined = mode.endswith("_pipelined") or factored and groups >= 2
    wide = factored or mode == "w4a8_split_u8_pipelined" or k_chunk > 256 and mode in (
        "w4a8_byte_pair_pipelined", "w4a16_factored_pair_pipelined",
        "w4a8_split_u8", "w4a8_byte_pair", "w4a16_factored_pair", "w4a16_centered_pair")
    if pipelined or wide:
        # Unpack contiguous groups together. Scales vary along both K and
        # N, so retain per-group dots. Two independent accumulation chains
        # allow scheduling the next dot alongside the previous affine.
        if not symmetric_zero_bias and not int_factored:
            if group_size == 64 and groups % 2 == 0:
                wide_lhs = lhs.astype(jnp.float32).reshape(lhs.shape[0], groups // 2, 128)
                lo_mask = (jnp.arange(128) < 64)[None, None, :]
                lo_sum = jnp.sum(jnp.where(lo_mask, wide_lhs, 0.), axis=-1)
                hi_sum = jnp.sum(jnp.where(lo_mask, 0., wide_lhs), axis=-1)
                sums = jnp.stack((lo_sum, hi_sum), axis=-1).reshape(lhs.shape[0], groups)
            else:
                sums = jnp.sum(lhs.reshape(lhs.shape[0], groups, group_size), axis=-1, dtype=jnp.float32)
        scales, biases = meta
        if mode in _BYTE_EPI:
            scales = scales.astype(jnp.bfloat16)
        batch = max(1, k_chunk//group_size) if wide else 1
        if factored:
            batch = max(2, batch)
        partial = [acc, jnp.zeros_like(acc)] if pipelined else [acc]
        for start in range(0, groups, batch):
            stop = min(start+batch, groups)
            rhs = unpack(start, stop)
            if mode in _BYTE_FACTORED:
                rhs = rhs.astype(jnp.bfloat16)
            for first in range(start, stop, len(partial)):
                # Issue both independent dots before consuming either result.
                dots = []
                for g in range(first, min(first+len(partial), stop)):
                    a = lhs[:, g*group_size:(g+1)*group_size]
                    w = rhs[g-start]
                    dots.append(_int_dot(a, w) if _integer_activations(mode) else _bf16_dot(a, w))
                for g, dot in enumerate(dots, first):
                    if mode in _BYTE_EPI:
                        value = (dot.astype(jnp.bfloat16)*scales[g:g+1]).astype(jnp.float32)
                    else:
                        value = dot.astype(jnp.float32)*scales[g:g+1]
                    if not factored:
                        value += sums[:, g:g+1]*biases[g:g+1]
                    partial[g % len(partial)] += value
        acc = partial[0] + partial[1] if pipelined else partial[0]
        if factored and not symmetric_zero_bias:
            if int_factored:
                sums = jnp.sum(lhs.reshape(lhs.shape[0], groups, group_size), axis=-1,
                               dtype=jnp.int32).astype(jnp.float32)
            return add_bias(acc, sums, biases)
        return acc
    if mode in ("w4a16_factored_q_fast", "w4a16_factored_bits", "w4a16_factored_q_k128",
                "w4a16_factored_q_k256", "w4a8_int8_fast", "w4a16_factored_q_shift", "w4a8_int8_shift",
                "w4a16_factored_pair", "w4a16_factored_pair_exact", "w4a16_centered_pair", "w4a8_byte_pair",
                "w4a8_split_u8", "w4a8_native_u4", "w4a8_native_i4"):
        scales, biases = meta
        sums = jnp.sum(lhs.reshape(lhs.shape[0], groups, group_size), axis=-1, dtype=jnp.float32)
        batch = 4 if mode.endswith("_k256") else 2 if mode.endswith("_k128") else 1
        for g in range(0, groups, batch):
            count = min(batch, groups-g)
            a = lhs[:, group_size*g:group_size*(g+count)]
            rhs = unpack(g, g+count)
            if count == 1:
                dots = (_int_dot(a, rhs[0]).astype(jnp.float32) if mode.startswith("w4a8")
                        else _bf16_dot(a, rhs[0]))[None]
            else:
                dots = lax.dot_general(
                    a.reshape(a.shape[0], count, group_size).transpose(1, 0, 2), rhs,
                    (((2,), (1,)), ((0,), (0,))), precision=lax.Precision.DEFAULT,
                    preferred_element_type=jnp.float32)
            for i in range(count):
                j = g+i
                acc = acc + (dots[i] * scales[j:j+1] + sums[:, j:j+1] * biases[j:j+1])
        return acc
    if mode in ("w4a16_factored", "w4a16_factored_q", "w4a8_int8", "_dot_only"):
        scales, biases = meta
        for g in range(width // 64):
            a = lhs[:, 64*g:64*(g+1)]
            rhs = dummy if mode == "_dot_only" else _decode_rhs(buf, slot, g, "q4_g64", meta, mode, 64)
            sums = jnp.sum(a, axis=1, keepdims=True, dtype=jnp.float32)
            dots = (_int_dot(a, rhs).astype(jnp.float32) if mode == "w4a8_int8"
                    else _bf16_dot(a, rhs))
            acc = acc + (dots * scales[g:g+1] + sums * biases[g:g+1])
        return acc
    # Down F=768 uses 256 for a 512 request, and 768 for 1024.
    chunk = min(width, k_chunk)
    while width % chunk:
        chunk //= 2
    for ks in range(width // chunk):
        rhs = _decode_rhs(buf, slot, ks, "q4_g64", meta, mode, chunk)
        acc = acc + _bf16_dot(lhs[:, ks*chunk:(ks+1)*chunk], rhs)
    return acc


def q4_fused_decode(x, banks, layer_idx, *, tile_k: int | tuple[int, ...] = 1024,
                    mode=None, q4_layout="legacy", k_chunk=256,
                    residual=None, norm=None, rms_eps=1e-5, interpret=False, vmem_budget=None,
                    uniform_symmetric_scale=None, input_norm=None, dma_slots: int = 2,
                    symmetric_zero_bias: bool = False, group_size: int = 64):
    """Stream rank-5 Q4 banks for one projection, FFN, or O + residual + FFN.

    Factored mode computes the original FP16 affine values in FP32. Use
    w4a16_mxu_pipelined to retain the legacy BF16 weight rounding boundary.
    For split layouts, pass the same q4_layout used by pack_q4_split_pairs.
    Byte-layout MXU and factored BF16 modes keep BF16 activations. Only
    full-affine MXU _bf16 variants round metadata before reconstruction.
    symmetric_zero_bias certifies b=0 or b=-8*s per group. It elides
    the group sums and bias dot for raw or centered codes respectively.
    MXU pairs contract up to 4096 decoded rows per dot. For factored
    and byte pairs the default retains the single-group unpack for A/B
    comparisons. Larger chunks batch unpacking, preserving per-group dots.
    For centered pairs, uniform_symmetric_scale explicitly overrides panel
    metadata with (q-8)*scale. Only use for banks packed with that single
    scale and zero point. This permits the same K reduction as MXU pairs.
    """
    if q4_layout != "legacy":
        mode = _split_mode(q4_layout, mode)
    elif mode is None:
        mode = "w4a16_factored_q_pipelined"
    if symmetric_zero_bias and mode not in (*_FACTORED_BYTES, *_BYTE_MXU_S):
        raise ValueError("symmetric_zero_bias requires byte factored or scale-only MXU mode")
    if uniform_symmetric_scale is not None and (
            mode != "w4a16_centered_pair" or type(uniform_symmetric_scale) not in (float, int)
            or not 0 < uniform_symmetric_scale < float("inf")):
        raise ValueError("a positive uniform scale requires centered pairs")
    tile_ks = (tile_k,) * len(banks) if type(tile_k) is int else tile_k
    if (q4_layout == "legacy" and mode not in ("w4a16_factored_q_pipelined", "w4a8_int8_fast_pipelined",
                                               "w4a16_mxu_pipelined")
            or type(k_chunk) is not int or k_chunk not in (256, 512, 1024, 2048, 4096)
            or k_chunk != 256 and (q4_layout not in ("bf16_pair", "byte_pair")
                                   or mode == "w4a16_factored_pair_exact")
            or not banks or not isinstance(tile_ks, tuple) or len(tile_ks) != len(banks)
            or any(type(tk) is not int or tk <= 0 or tk % 128 or a.ndim != 5
                   or a.shape[-2] != q4_packed_panel_rows(tk, group_size) or tk % group_size
                   for a, tk in zip(banks, tile_ks))):
        raise ValueError("invalid pipelined Q4 mode or panel layout")

    def dot(lhs, buf, slot, width, acc):
        if uniform_symmetric_scale is not None:
            for start in range(0, width, k_chunk):
                end = min(start+k_chunk, width)
                words = buf[slot, start//8:end//8, :].reshape((end-start)//64, 8, -1)
                rhs = _unpack_groups(words, mode).reshape(end-start, -1)
                acc += _bf16_dot(lhs[:, start:end], rhs) * uniform_symmetric_scale
            return acc
        return _q4_panel_dot(lhs, buf, slot, width, acc, mode, k_chunk,
                             symmetric_zero_bias=symmetric_zero_bias, group_size=group_size)

    # Reserve additional VMEM for the wider decoded BF16 RHS.
    extra = 0
    if "_mxu_" in mode or uniform_symmetric_scale is not None:
        extra = max(0, min(max(tile_ks), k_chunk)-256)*banks[0].shape[-1]*2
    tile_k = tile_ks[0] if all(t == tile_ks[0] for t in tile_ks) else tile_ks
    return _decode_stream(x, banks, layer_idx, tile_k=tile_k, q4_dot=dot,
                          integer=_integer_activations(mode), residual=residual, norm=norm, dma_slots=dma_slots,
                          rms_eps=rms_eps, interpret=interpret, vmem_budget=vmem_budget,
                          q4_extra_bytes=extra, input_norm=input_norm)


def _multitile_vmem_bytes(bk, bn, d_pad, coarse_panels=False, dma_slots=2, group_size: int = 64):
    # Two streams of uint32 panels, BF16 X/Y, BF16 hidden and FP32 live sums.
    down_rows = q4_packed_panel_rows(bn, group_size)
    if coarse_panels:
        return (4*dma_slots * (q4_packed_panel_rows(d_pad, group_size)*2*bn + down_rows*d_pad)
                + 8 * (4*dma_slots*d_pad + 2*bn + 4*(2*bn + d_pad)))
    return (8 * (q4_packed_panel_rows(bk, group_size)*bn + down_rows*512)
            + 8 * (4*d_pad + 2*bn + 4*(2*bn + 512)))


def _coarse_swiglu(x, gu_buf, dn_buf, slot, bn, mode, k_chunk, symmetric_zero_bias,
                   *, wait_down=None, dummy=None, group_size: int = 64):
    """Preserve the BF16 gate/up, hidden and down boundaries in both coarse paths."""
    def project(a, buf, n):
        if _integer_activations(mode):
            a, scale = quantize_int8(a)
        result = _q4_panel_dot(a, buf, slot, a.shape[1], jnp.zeros((8, n), jnp.float32),
                               mode, k_chunk, None if dummy is None else dummy[:, :n],
                               symmetric_zero_bias=symmetric_zero_bias, group_size=group_size)
        if _integer_activations(mode):
            result *= scale[:, None]
        return result.astype(jnp.bfloat16)

    pair = project(x, gu_buf, 2*bn)
    gate, up = jnp.split(pair.astype(jnp.float32), 2, axis=1)
    hidden = (jax.nn.silu(gate)*up).astype(jnp.bfloat16)
    if wait_down is not None:
        wait_down()
    return project(hidden, dn_buf, x.shape[1])


def _ring_slot(i, dma_slots: int):
    return i & (dma_slots - 1) if dma_slots in (2, 4) else lax.rem(i, jnp.int32(dma_slots))


def _project_fused_multitile_tpu(x, routes, weights, interpret, q4_decode, k_chunk, *, dma_only=False,
                                 dma_slots: int = 2, symmetric_zero_bias: bool = False):
    """Stream full gate and up tiles, then contract [8,F] directly with down.

    Each sorted eight-row group owns one output DMA. Experts with more than
    eight routes replay their panels, so this layout targets sparse decode.
    """
    count, experts, starts, _, _, r_pad = routes
    gu, dn = weights.gu_panels, weights.dn_panels
    bk, bn = weights.tile_k, weights.tile_n
    kt, nd = gu.shape[2], dn.shape[1]
    coarse = weights.coarse_panels
    d = weights.gu_shape[2]
    bf = jnp.bfloat16
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA
    scratch = (vmem((dma_slots, 8, d) if coarse else (8, kt*bk), bf),
               vmem((dma_slots, 8, d) if coarse else (8, d), bf),
               vmem((dma_slots, *gu.shape[-2:]), gu.dtype), vmem((dma_slots, *dn.shape[-2:]), dn.dtype),
               dma((dma_slots,)), dma((dma_slots,)), dma((2, dma_slots) if coarse else (2,)))

    def dot(lhs, buf, slot, width, acc):
        return _q4_panel_dot(lhs, buf, slot, width, acc, q4_decode, k_chunk, group_size=weights.group_size)

    if q4_decode == "w4a16_mxu_fast":
        # The dynamic grid contains exactly the active eight-row chunks.
        # BlockSpec owns all DMA, including the two full expert panels.
        def block(ids, offsets, src, gate_up, down, dst):
            pair = dot(src[...], gate_up, 0, d, jnp.zeros((8, 2*bn), jnp.float32))
            gate, up = jnp.split(pair.astype(bf).astype(jnp.float32), 2, axis=1)
            hidden = (jax.nn.silu(gate)*up).astype(bf)
            dst[...] = dot(hidden, down, 0, bn, jnp.zeros((8, d), jnp.float32)).astype(bf)

        def panel(bank):
            return pl.BlockSpec((None, None, 1, *bank.shape[-2:]),
                                lambda c, ids, offsets: (ids[c], 0, 0, 0, 0))

        rows = pl.BlockSpec((None, 8, d), lambda c, ids, offsets: (offsets[c], 0, 0))
        grid = pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2, grid=(count[0],),
                                            in_specs=(rows, panel(gu), panel(dn)), out_specs=rows,
                                            scratch_shapes=())
        result = pl.pallas_call(
            block, grid_spec=grid, name="moe_mxu_fast", interpret=interpret,
            out_shape=jax.ShapeDtypeStruct((r_pad//8, 8, d), bf),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                                 vmem_limit_bytes=_weights_vmem_limit(weights)),
        )(experts, lax.div(starts, jnp.int32(8)), x.reshape(-1, 8, d), gu, dn)
        return result.reshape(r_pad, d)

    def coarse_kernel(total, ids, offsets, src, gate_up, down, *refs):
        *extra, dest, x_buf, y_buf, gu_buf, dn_buf, gu_sem, dn_sem, io_sem = refs
        zero = jnp.int32(0)
        # Keep the winning simultaneous GU/down DMA schedule for pair
        # layouts. Only the two independent dot accumulators change.
        stagger = q4_decode.endswith("_pipelined") and not q4_decode.endswith("_pair_pipelined")

        def slot(c):
            return _ring_slot(c, dma_slots)

        def inputs(c, include_down=True):
            s = slot(c)
            e = ids[c]
            copies = (pltpu.make_async_copy(src.at[offsets[c]], x_buf.at[s], io_sem.at[zero, s]),
                      pltpu.make_async_copy(gate_up.at[e, zero, zero], gu_buf.at[s], gu_sem.at[s]))
            if include_down:
                copies += (pltpu.make_async_copy(down.at[e, zero, zero], dn_buf.at[s], dn_sem.at[s]),)
            return copies

        def store(c):
            s = slot(c)
            return pltpu.make_async_copy(y_buf.at[s], dest.at[offsets[c]], io_sem.at[jnp.int32(1), s])

        def start(c):
            @pl.when(c < total[0])
            def begin():
                for op in inputs(c, include_down=not stagger):
                    op.start()

        for i in range(dma_slots-1):
            start(jnp.int32(i))

        def expert(c, _):
            s = slot(c)
            load, gu_copy, dn_copy = inputs(c)
            if stagger:
                # Queue this down panel ahead of the next gate/up, and
                # defer the following down until the next iteration.
                dn_copy.start()

            start(c + (dma_slots-1))
            load.wait()
            gu_copy.wait()
            if dma_only:
                dn_copy.wait()
                result = x_buf[s]
            else:
                result = _coarse_swiglu(x_buf[s], gu_buf, dn_buf, s, bn, q4_decode, k_chunk,
                                         symmetric_zero_bias, wait_down=dn_copy.wait,
                                         dummy=extra[0] if extra else None, group_size=weights.group_size)

            @pl.when(c >= dma_slots)
            def retire():
                store(c-dma_slots).wait()

            y_buf[s] = result
            store(c).start()

        lax.fori_loop(zero, total[0], expert, None)
        for lag in range(dma_slots, 0, -1):
            @pl.when(total[0] >= lag)
            def drain(lag=lag):
                store(total[0]-lag).wait()

    def kernel(total, ids, offsets, src, gate_up, down, dest, x_buf, y_buf,
               gu_buf, dn_buf, gu_sem, dn_sem, io_sem):
        zero = jnp.int32(0)

        def copy_gu(c, t):
            panel = gate_up.at[ids[c], lax.div(t, jnp.int32(kt)), lax.rem(t, jnp.int32(kt))]
            return pltpu.make_async_copy(panel, gu_buf.at[t & 1], gu_sem.at[t & 1])

        def copy_dn(c, j):
            return pltpu.make_async_copy(down.at[ids[c], j, zero], dn_buf.at[j & 1], dn_sem.at[j & 1])

        @pl.when(total[0] > 0)
        def begin():
            copy_gu(zero, zero).start()

        def expert(c, _):
            load = pltpu.make_async_copy(src.at[offsets[c]], x_buf, io_sem.at[zero])
            load.start()
            copy_dn(c, zero).start()
            load.wait()

            def project(base):
                def step(p, acc):
                    t = base + p

                    @pl.when(t + 1 < 2*kt)
                    def prefetch():
                        copy_gu(c, t+1).start()

                    copy_gu(c, t).wait()
                    if dma_only:
                        return acc
                    return dot(x_buf[:, pl.ds(p*bk, bk)], gu_buf, t & 1, bk, acc)

                result = lax.fori_loop(0, kt, step, jnp.zeros((8, bn), jnp.float32))
                # Preserve the two-launch BF16 projection boundary in registers.
                return result.astype(bf).astype(jnp.float32)

            gate, up = project(0), project(kt)
            if not dma_only:
                hidden = (jax.nn.silu(gate) * up).astype(bf)

            @pl.when(c + 1 < total[0])
            def next_expert():
                copy_gu(c+1, zero).start()

            def emit(j, _):
                @pl.when(j + 1 < nd)
                def prefetch():
                    copy_dn(c, j+1).start()

                copy_dn(c, j).wait()
                if dma_only:
                    y_buf[:, pl.ds(j*512, 512)] = x_buf[:, pl.ds(j*512, 512)]
                    return
                result = dot(hidden, dn_buf, j & 1, bn, jnp.zeros((8, 512), jnp.float32))
                y_buf[:, pl.ds(j*512, 512)] = result.astype(bf)

            lax.fori_loop(0, nd, emit, None)
            store = pltpu.make_async_copy(y_buf, dest.at[offsets[c]], io_sem.at[jnp.int32(1)])
            store.start()
            store.wait()

        lax.fori_loop(zero, total[0], expert, None)

    hbm = pl.BlockSpec(memory_space=pl.ANY)
    specs, extra = (hbm,)*3, ()
    if q4_decode == "_dot_only":
        # A single dynamic BF16 tile resides in VMEM across the expert loop.
        shape = (64, max(2*bn, d))
        specs += (pl.BlockSpec(shape, lambda *_: (0, 0)),)
        extra = (jnp.ones(shape, bf),)
    grid = pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=3, grid=(1,), in_specs=specs,
                                        out_specs=hbm, scratch_shapes=scratch)
    out = pl.pallas_call(
        coarse_kernel if coarse else kernel, name="packed_moe_dma" if dma_only else "packed_moe_swiglu_multitile",
        grid_spec=grid, interpret=interpret,
        out_shape=jax.ShapeDtypeStruct((r_pad//8, 8, d), bf),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=_weights_vmem_limit(weights)),
    )(count, experts, lax.div(starts, jnp.int32(8)), x.reshape(-1, 8, x.shape[1]), gu, dn, *extra)
    return out.reshape(r_pad, d)


def _project_fused_unrolled_tpu(x, panels, gains, routes, weights, interpret, *,
                                q4_decode="legacy", k_chunk=128):
    """Straight-line expert-unrolled fused gate_up+SwiGLU+down persistent kernel.

    Eliminates per-tile branches, 4D HBM input/output transposes, and VMEM
    spills of acc/h on the <=32-row fast path. Requires even (kt + nt) and
    either even nt or nt == 1.
    """
    num_chunks, chunk_e, starts, lengths, _, r_pad = routes
    bk, bn = weights.tile_k, weights.tile_n
    kt = _round_up(x.shape[1], bk) // bk
    nt = panels.shape[1] - kt
    steps = kt + nt
    d_pad = kt * bk
    k_tiles = bk // k_chunk
    r_pad_8 = r_pad // 8
    bf = jnp.bfloat16
    starts_8 = lax.div(starts, jnp.int32(8))
    # Zero-cost reshape: x is already (r_pad + 64, d_pad) in HBM.
    x_hbm = x.reshape(r_pad_8 + 8, 8, d_pad)
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA
    scratch = (
        vmem((2, 4, 8, d_pad), bf), vmem((2, 4, 8, d_pad), bf),
        vmem((2, *panels.shape[-2:]), panels.dtype),
        vmem((2, 4, 8, bn), jnp.float32), vmem((2, 4, 8, bn), jnp.float32),
        dma((2,)), dma((2,)), dma((2,)), dma((2, 3)), dma((2, 3)),
    )

    def kernel(count, experts, start_8, length, scale, src, weights_ref, dest,
               x_lo, x_hi, w_buf, y_lo, y_hi,
               w_sem, x_sem_lo, x_sem_hi, y_sem_lo, y_sem_hi):
        zero = jnp.int32(0)

        def copy_w(c, u_idx, slot):
            u_idx, slot = jnp.int32(u_idx), jnp.int32(slot)
            return pltpu.make_async_copy(
                weights_ref.at[experts[c], u_idx], w_buf.at[slot], w_sem.at[slot]
            )

        def copy_x(c, slot, wait):
            def transfer(buf, sem, row_8):
                op = pltpu.make_async_copy(src.at[pl.ds(row_8, 4)], buf.at[slot], sem.at[slot])
                op.wait() if wait else op.start()

            transfer(x_lo, x_sem_lo, start_8[c])

            @pl.when(length[c] > 32)
            def upper():
                transfer(x_hi, x_sem_hi, start_8[c] + 4)

        def copy_y_half(buf, sem, slot, base_8, rows, ni, wait):
            slot = jnp.int32(slot)
            col = slice(ni * bn, (ni + 1) * bn)
            for i, block in enumerate((32, 16, 8)):
                if block > r_pad:
                    continue
                b8 = block // 8

                @pl.when((rows & block) != 0)
                def piece():
                    off_8 = lax.div(rows & ~(2 * block - 1), jnp.int32(8))
                    a = buf.at[slot, pl.ds(off_8, b8)]
                    b = dest.at[pl.ds(base_8 + off_8, b8), :, col]
                    op = pltpu.make_async_copy(a, b, sem.at[slot, jnp.int32(i)])
                    op.wait() if wait else op.start()

        def copy_y(c, slot, ni, wait):
            row_8 = start_8[c]
            size = length[c]
            copy_y_half(y_lo, y_sem_lo, slot, row_8, jnp.minimum(size, 32), ni, wait)

            @pl.when(size > 32)
            def upper():
                copy_y_half(y_hi, y_sem_hi, slot, row_8 + 4, size - 32, ni, wait)

        def store_half(buf, slot, mat32):
            for r4 in range(4):
                buf[slot, r4] = mat32[r4 * 8:(r4 + 1) * 8, :]

        def compute_swiglu(acc_val):
            gate, up = jnp.split(acc_val, 2, axis=1)
            h = (jax.nn.silu(gate) * up).astype(bf)
            if bk > bn // 2:
                h = jnp.pad(h, ((0, 0), (0, bk - bn // 2)))
            return h[:, :bk]

        def dot_tile_32(w_slot, u_idx, x_slot, h_lo_reg, acc_lo_reg, gain):
            if weights.codec == "bf16":
                lhs = (x_lo[x_slot, :, :, u_idx * bk:(u_idx + 1) * bk].reshape(32, bk)
                       if u_idx < kt else h_lo_reg)
                return acc_lo_reg + _bf16_dot(lhs, w_buf[w_slot])
            decoded_meta = _decode_panel_meta(w_buf, w_slot, bk, weights.codec, gain, q4_decode)
            for ks in range(k_tiles):
                rhs = _decode_rhs(w_buf, w_slot, ks, weights.codec, decoded_meta, q4_decode, k_chunk)
                if u_idx < kt:
                    c0 = u_idx * bk + ks * k_chunk
                    lhs = x_lo[x_slot, :, :, c0:c0 + k_chunk].reshape(32, k_chunk)
                else:
                    lhs = h_lo_reg[:, ks * k_chunk:(ks + 1) * k_chunk]
                acc_lo_reg = acc_lo_reg + _bf16_dot(lhs, rhs)
            return acc_lo_reg

        def dot_tile_64(w_slot, u_idx, x_slot, h_lo_reg, h_hi_reg, acc_lo_reg, acc_hi_reg, gain):
            if weights.codec == "bf16":
                rhs = w_buf[w_slot]
                if u_idx < kt:
                    c0, c1 = u_idx * bk, (u_idx + 1) * bk
                    l_lo = x_lo[x_slot, :, :, c0:c1].reshape(32, bk)
                    l_hi = x_hi[x_slot, :, :, c0:c1].reshape(32, bk)
                else:
                    l_lo, l_hi = h_lo_reg, h_hi_reg
                d_lo = _bf16_dot(l_lo, rhs)
                d_hi = _bf16_dot(l_hi, rhs)
                return acc_lo_reg + d_lo, acc_hi_reg + d_hi
            decoded_meta = _decode_panel_meta(w_buf, w_slot, bk, weights.codec, gain, q4_decode)
            for ks in range(k_tiles):
                rhs = _decode_rhs(w_buf, w_slot, ks, weights.codec, decoded_meta, q4_decode, k_chunk)
                if u_idx < kt:
                    c0 = u_idx * bk + ks * k_chunk
                    l_lo = x_lo[x_slot, :, :, c0:c0 + k_chunk].reshape(32, k_chunk)
                    l_hi = x_hi[x_slot, :, :, c0:c0 + k_chunk].reshape(32, k_chunk)
                else:
                    l_lo = h_lo_reg[:, ks * k_chunk:(ks + 1) * k_chunk]
                    l_hi = h_hi_reg[:, ks * k_chunk:(ks + 1) * k_chunk]
                acc_lo_reg = acc_lo_reg + _bf16_dot(l_lo, rhs)
                acc_hi_reg = acc_hi_reg + _bf16_dot(l_hi, rhs)
            return acc_lo_reg, acc_hi_reg

        def run_expert(c, has_hi):
            x_slot = c & 1
            nxt_x_slot = x_slot ^ 1
            e = experts[c]
            gu_gain = scale[0, e] if weights.codec == "nvfp4" else None
            dn_gain = scale[1, e] if weights.codec == "nvfp4" else None

            acc_lo = jnp.zeros((32, bn), jnp.float32)
            acc_hi = jnp.zeros((32, bn), jnp.float32) if has_hi else None

            # Gate/Up tiles u = 0 .. kt - 1 (all compile-time static offsets & slots).
            for u_idx in range(kt):
                cur_s = u_idx & 1
                nxt_s = cur_s ^ 1
                copy_w(c, u_idx + 1, nxt_s).start()
                copy_w(c, u_idx, cur_s).wait()
                if u_idx == 0:
                    copy_x(c, x_slot, True)
                if has_hi:
                    acc_lo, acc_hi = dot_tile_64(
                        cur_s, u_idx, x_slot, None, None, acc_lo, acc_hi, gu_gain)
                else:
                    acc_lo = dot_tile_32(cur_s, u_idx, x_slot, None, acc_lo, gu_gain)

            h_lo_reg = compute_swiglu(acc_lo)
            h_hi_reg = compute_swiglu(acc_hi) if has_hi else None

            # Down tiles u = kt .. kt + nt - 1 (in-register h, overlapped output DMA).
            for ni in range(nt):
                u_idx = kt + ni
                cur_s = u_idx & 1
                nxt_s = cur_s ^ 1
                if u_idx + 1 < steps:
                    copy_w(c, u_idx + 1, nxt_s).start()
                else:
                    @pl.when(c + 1 < count[0])
                    def prefetch_next_expert_w():
                        copy_w(c + 1, 0, nxt_s).start()
                if ni == 0:
                    @pl.when(c + 1 < count[0])
                    def prefetch_next_expert_x():
                        copy_x(c + 1, nxt_x_slot, False)
                copy_w(c, u_idx, cur_s).wait()

                out_lo = jnp.zeros((32, bn), jnp.float32)
                if has_hi:
                    out_lo, out_hi = dot_tile_64(
                        cur_s, u_idx, x_slot, h_lo_reg, h_hi_reg,
                        out_lo, jnp.zeros((32, bn), jnp.float32), dn_gain)
                else:
                    out_lo = dot_tile_32(cur_s, u_idx, x_slot, h_lo_reg, out_lo, dn_gain)

                if nt % 2 == 0:
                    y_slot = ni & 1
                    if ni >= 2:
                        copy_y(c, y_slot, ni - 2, True)
                    else:
                        @pl.when(c > 0)
                        def retire_prev_y():
                            copy_y(c - 1, y_slot, nt - 2 + ni, True)
                    store_half(y_lo, y_slot, out_lo)
                    if has_hi:
                        store_half(y_hi, y_slot, out_hi)
                    copy_y(c, y_slot, ni, False)
                else:
                    # nt == 1
                    y_slot = c & 1
                    @pl.when(c >= 2)
                    def retire_prev_y1():
                        copy_y(c - 2, y_slot, 0, True)
                    store_half(y_lo, y_slot, out_lo)
                    if has_hi:
                        store_half(y_hi, y_slot, out_hi)
                    copy_y(c, y_slot, 0, False)

        @pl.when(count[0] > 0)
        def prologue():
            copy_w(zero, zero, zero).start()
            copy_x(zero, zero, False)

        def expert_step(c, _):
            lax.cond(
                length[c] > 32,
                lambda: run_expert(c, True),
                lambda: run_expert(c, False),
            )
            return None

        lax.fori_loop(zero, count[0], expert_step, None)

        if nt % 2 == 0:
            @pl.when(count[0] > 0)
            def drain_even():
                last = count[0] - 1
                copy_y(last, 0, nt - 2, True)
                copy_y(last, 1, nt - 1, True)
        else:
            @pl.when(count[0] >= 1)
            def drain_odd1():
                last = count[0] - 1
                copy_y(last, last & 1, 0, True)

            @pl.when(count[0] >= 2)
            def drain_odd2():
                prev = count[0] - 2
                copy_y(prev, prev & 1, 0, True)

    hbm = pl.BlockSpec(memory_space=pl.ANY)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=5, grid=(1,), in_specs=(hbm, hbm),
        out_specs=hbm, scratch_shapes=scratch)
    params = pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                  vmem_limit_bytes=_weights_vmem_limit(weights))
    out = pl.pallas_call(
        kernel, name="packed_moe_swiglu_unrolled",
        out_shape=jax.ShapeDtypeStruct((r_pad_8, 8, nt * bn), jnp.float32), grid_spec=grid,
        interpret=interpret, compiler_params=params,
    )(num_chunks, chunk_e, starts_8, lengths, gains, x_hbm, panels)
    return out.reshape(r_pad, nt * bn)


def _project_packed_tpu(x, panels, gains, routes, weights, interpret, max_chunk_rows, *,
                        q4_decode="legacy", k_chunk=128):
    """One persistent Mosaic program, including all routed chunks and tiles."""
    num_chunks, chunk_e, starts, lengths, _, r_pad = routes
    bk, bn = weights.tile_k, weights.tile_n
    fused = panels.ndim == 4
    # A standalone projection has a BF16 output contract. With a down projection
    # the only intermediate BF16 fence is after SwiGLU, before the next MXU dot.
    out_dtype = jnp.float32 if weights.dn_shape is not None else jnp.bfloat16
    kt = _round_up(x.shape[1], bk)//bk
    nt = panels.shape[1] - kt if fused else panels.shape[1]
    d_pad = kt * bk
    d_tiles = d_pad // 128
    k_tiles = bk // k_chunk
    r_pad_8 = r_pad // 8
    bf = jnp.bfloat16
    starts_8 = lax.div(starts, jnp.int32(8))
    # Only the last live fragment can over-read, by at most 24 rows.
    x = jnp.pad(x.astype(bf), ((0, 32), (0, d_pad-x.shape[1])))
    x = x.reshape(r_pad_8 + 4, 8, d_tiles, 128).swapaxes(1, 2)
    fragments = max_chunk_rows // 32
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA
    scratch = (
        vmem((2, fragments, 4, d_tiles, 8, 128), bf),
        vmem((2, *panels.shape[-2:]), panels.dtype),
        vmem((fragments, 32, bn), jnp.float32),
        vmem((2, fragments, 4, 8, bn), out_dtype),
        dma((2,)), dma((2, fragments)), dma((2, fragments, 3)),
    )
    if fused:
        scratch += (vmem((fragments, 32, bk), bf),)

    def kernel(count, experts, start_8, length, scale, src, weights_ref, dest,
               x_buf, w_buf, acc, y_buf, w_sem, x_sem, y_sem, *hidden):
        steps = jnp.int32(kt + nt if fused else kt * nt)
        k_count = jnp.int32(kt)
        total = count[0] * steps
        zero = jnp.int32(0)

        def copy_w(c, u, slot):
            e = experts[c]
            panel = weights_ref.at[e, u] if fused else weights_ref.at[e, lax.div(u, k_count), lax.rem(u, k_count)]
            return pltpu.make_async_copy(panel, w_buf.at[slot], w_sem.at[slot])

        def copy_x(c, slot, wait):
            for f in range(fragments):
                @pl.when(length[c] > f * 32)
                def transfer():
                    op = pltpu.make_async_copy(src.at[pl.ds(start_8[c] + 4*f, 4)],
                                               x_buf.at[slot, f], x_sem.at[slot, f])
                    op.wait() if wait else op.start()

        def copy_y(slot, row_8, size, n, wait):
            # Decompose the final partial fragment into aligned 16/8-row DMAs.
            for f in range(fragments):
                rows = jnp.clip(size - 32*f, 0, 32)
                for i, block in enumerate((32, 16, 8)):
                    if 32*f + block > r_pad:
                        continue
                    b8 = block // 8

                    @pl.when((rows & block) != 0)
                    def piece():
                        off = lax.div(rows & ~(2*block-1), jnp.int32(8))
                        a = y_buf.at[slot, f, pl.ds(off, b8)]
                        b = dest.at[n, pl.ds(row_8 + 4*f + off, b8)]
                        op = pltpu.make_async_copy(a, b, y_sem.at[slot, f, i])
                        op.wait() if wait else op.start()

        @pl.when(total > 0)
        def prologue():
            copy_w(zero, zero, zero).start()
            copy_x(zero, zero, False)

        def step(t, carry):
            c, u = lax.div(t, steps), lax.rem(t, steps)
            slot, x_slot = t & 1, c & 1
            m_len = length[c]
            p = jnp.where(u < kt, u, 0) if fused else lax.rem(u, k_count)

            @pl.when(t+1 < total)
            def prefetch():
                copy_w(lax.div(t+1, steps), lax.rem(t+1, steps), slot ^ 1).start()

            @pl.when((u == (kt if fused else steps-1)) & (c+1 < count[0]))
            def prefetch_x():
                copy_x(c+1, x_slot ^ 1, False)

            copy_w(c, u, slot).wait()

            @pl.when(u == 0)
            def wait_x():
                copy_x(c, x_slot, True)

            reset = ((u == 0) | (u >= kt)) if fused else (p == 0)
            # The first fragment always exists. Keep its partial sum in
            # registers through the K slices even on single-fragment runs.
            first = lax.cond(reset, lambda: jnp.zeros((32, bn), jnp.float32), lambda: acc[0])
            for f in range(1, fragments):
                @pl.when(reset & (m_len > 32*f))
                def clear():
                    acc[f] = jnp.zeros((32, bn), jnp.float32)

            gain = None
            if weights.codec == "nvfp4":
                index = (u >= kt).astype(jnp.int32) if fused else zero
                gain = scale[index, experts[c]]
            decoded_meta = _decode_panel_meta(w_buf, slot, bk, weights.codec, gain, q4_decode,
                                              group_size=weights.group_size)

            for ks in range(k_tiles):
                rhs = _decode_rhs(w_buf, slot, ks, weights.codec, decoded_meta, q4_decode, k_chunk,
                                  group_size=weights.group_size)

                # Decode once, then consume that RHS in every live fragment
                # before moving to the next K slice.
                def product(f):
                    def from_x():
                        if k_chunk == 128:
                            return x_buf[x_slot, f, :, p*k_tiles + ks, :, :].reshape(32, 128)
                        slices = k_chunk // 128
                        t0 = (p*k_tiles + ks) * slices
                        return jnp.concatenate([x_buf[x_slot, f, :, t0+i, :, :].reshape(32, 128)
                                                for i in range(slices)], axis=1)
                    lhs = lax.cond(
                        u < kt, from_x, lambda: hidden[0][f, :, ks*k_chunk:(ks+1)*k_chunk]
                    ) if fused else from_x()
                    return _bf16_dot(lhs, rhs)

                first = first + product(0)
                for f in range(1, fragments):
                    @pl.when(m_len > 32*f)
                    def dot():
                        acc[f] = acc[f] + product(f)

            acc[0] = first
            if fused:
                for f in range(fragments):
                    @pl.when((u == kt-1) & (m_len > 32*f))
                    def swiglu():
                        gate, up = jnp.split(acc[f], 2, axis=1)
                        h = (jax.nn.silu(gate) * up).astype(bf)
                        if bk > bn//2:
                            h = jnp.pad(h, ((0, 0), (0, bk - bn//2)))
                        hidden[0][f] = h[:, :bk]

            def publish(state):
                parity, a, b = state
                old = tuple(jnp.where(parity == 0, i, j) for i, j in zip(a, b))

                @pl.when(old[0] > 0)
                def retire():
                    copy_y(parity, *old[1:], True)

                for f in range(fragments):
                    @pl.when(m_len > 32*f)
                    def stage():
                        value = acc[f].astype(out_dtype)
                        for r4 in range(4):
                            y_buf[parity, f, r4] = value[r4*8:(r4+1)*8, :]

                n = u-kt if fused else lax.div(u, k_count)
                copy_y(parity, start_8[c], m_len, n, False)
                new = jnp.int32(1), start_8[c], m_len, n
                a = tuple(jnp.where(parity == 0, i, j) for i, j in zip(new, a))
                b = tuple(jnp.where(parity == 1, i, j) for i, j in zip(new, b))
                return parity ^ 1, a, b

            out = (u >= kt) if fused else (p == kt-1)
            return lax.cond(out, publish, lambda state: state, carry)

        empty = (zero,) * 4
        _, a, b = lax.fori_loop(zero, total, step, (zero, empty, empty))
        for slot, info in enumerate((a, b)):
            @pl.when(info[0] > 0)
            def drain():
                copy_y(jnp.int32(slot), *info[1:], True)

    hbm = pl.BlockSpec(memory_space=pl.ANY)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=5, grid=(1,), in_specs=(hbm, hbm),
        out_specs=hbm, scratch_shapes=scratch)
    params = pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                  vmem_limit_bytes=_weights_vmem_limit(weights))
    out = pl.pallas_call(
        kernel, name="packed_moe_swiglu" if fused else "packed_moe_projection",
        out_shape=jax.ShapeDtypeStruct((nt, r_pad_8, 8, bn), out_dtype), grid_spec=grid,
        interpret=interpret, compiler_params=params,
    )(num_chunks, chunk_e, starts_8, lengths, gains, x, panels)
    return out.transpose(1, 2, 0, 3).reshape(r_pad, nt * bn)


def _project_fused_vmem_resident_tpu(x, e_probs, selected, active_e, num_active, panels, gains,
                                     weights, interpret, *, q4_decode="legacy", k_chunk=128):
    """VMEM-resident fused gate_up+SwiGLU+down kernel for M<=64, E<=64.

    Eliminates argsort(R), HBM activation scatter/gather, per-expert X/Y DMAs,
    and post-kernel weighted reduction by holding x (<=256 KiB), y (<=512 KiB),
    and per-expert routing probabilities in VMEM across all active experts.
    """
    bk, bn = weights.tile_k, weights.tile_n
    e_total, n_gu, k_in = weights.gu_shape
    m_in = x.shape[0]
    m_pad = _round_up(m_in, 8)
    kt = _round_up(k_in, bk) // bk
    nt = panels.shape[1] - kt
    steps = kt + nt
    d_pad = kt * bk
    k_tiles = bk // k_chunk
    bf = jnp.bfloat16
    x_hbm = jnp.pad(jnp.asarray(x, bf), ((0, m_pad - m_in), (0, d_pad - k_in)))
    # Use the alignment padding to distinguish an absent route from a selected
    # route with zero weight, including repeated IDs whose weights cancel.
    probs_hbm = jnp.where(jnp.arange(128) == 0, e_probs[..., None], selected[..., None])
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA
    scratch = (
        vmem((m_pad, d_pad), bf),
        vmem((e_total, m_pad, 128), jnp.float32),
        vmem((2, *panels.shape[-2:]), panels.dtype),
        vmem((m_pad, nt * bn), jnp.float32),
        dma((2,)), dma((2,)), dma,
    )

    def kernel(count, experts, scale, x_src, p_src, w_src, y_dst,
               x_vmem, p_vmem, w_buf, y_vmem, w_sem, io_sem, out_sem):
        zero = jnp.int32(0)

        def copy_w(c, u_idx, slot):
            u_idx, slot = jnp.int32(u_idx), jnp.int32(slot)
            return pltpu.make_async_copy(
                w_src.at[experts[c], u_idx], w_buf.at[slot], w_sem.at[slot]
            )

        x_copy = pltpu.make_async_copy(x_src, x_vmem, io_sem.at[zero])
        p_copy = pltpu.make_async_copy(p_src, p_vmem, io_sem.at[jnp.int32(1)])
        x_copy.start()
        p_copy.start()
        y_vmem[...] = jnp.zeros((m_pad, nt * bn), jnp.float32)

        @pl.when(count[0] > 0)
        def start_first_w():
            copy_w(zero, zero, zero).start()

        x_copy.wait()
        p_copy.wait()

        def expert_step(c, _):
            e = experts[c]
            gu_gain = scale[0, e] if weights.codec == "nvfp4" else None
            dn_gain = scale[1, e] if weights.codec == "nvfp4" else None

            acc = jnp.zeros((m_pad, bn), jnp.float32)
            for u_idx in range(kt):
                cur_s = u_idx & 1
                nxt_s = cur_s ^ 1
                copy_w(c, u_idx + 1, nxt_s).start()
                copy_w(c, u_idx, cur_s).wait()
                if weights.codec == "bf16":
                    lhs = x_vmem[:, u_idx * bk:(u_idx + 1) * bk]
                    acc = acc + _bf16_dot(lhs, w_buf[cur_s])
                else:
                    decoded_meta = _decode_panel_meta(w_buf, cur_s, bk, weights.codec, gu_gain, q4_decode)
                    for ks in range(k_tiles):
                        rhs = _decode_rhs(w_buf, cur_s, ks, weights.codec, decoded_meta, q4_decode, k_chunk)
                        c0 = u_idx * bk + ks * k_chunk
                        lhs = x_vmem[:, c0:c0 + k_chunk]
                        acc = acc + _bf16_dot(lhs, rhs)

            gate, up = jnp.split(acc, 2, axis=1)
            h_reg = (jax.nn.silu(gate) * up).astype(bf)
            if bk > bn // 2:
                h_reg = jnp.pad(h_reg, ((0, 0), (0, bk - bn // 2)))
            h_reg = h_reg[:, :bk]
            route = p_vmem[e]
            p_col, chosen = route[:, :1], route[:, 1:2] != 0.

            for ni in range(nt):
                u_idx = kt + ni
                cur_s = u_idx & 1
                nxt_s = cur_s ^ 1
                if u_idx + 1 < steps:
                    copy_w(c, u_idx + 1, nxt_s).start()
                else:
                    @pl.when(c + 1 < count[0])
                    def prefetch_next_e():
                        copy_w(c + 1, 0, nxt_s).start()
                copy_w(c, u_idx, cur_s).wait()

                if weights.codec == "bf16":
                    out_tile = _bf16_dot(h_reg, w_buf[cur_s])
                else:
                    out_tile = jnp.zeros((m_pad, bn), jnp.float32)
                    decoded_meta = _decode_panel_meta(w_buf, cur_s, bk, weights.codec, dn_gain, q4_decode)
                    for ks in range(k_tiles):
                        rhs = _decode_rhs(w_buf, cur_s, ks, weights.codec, decoded_meta, q4_decode, k_chunk)
                        lhs = h_reg[:, ks * k_chunk:(ks + 1) * k_chunk]
                        out_tile = out_tile + _bf16_dot(lhs, rhs)

                c0, c1 = ni * bn, (ni + 1) * bn
                y_vmem[:, c0:c1] = y_vmem[:, c0:c1] + jnp.where(chosen, out_tile * p_col, 0.)
            return None

        lax.fori_loop(zero, count[0], expert_step, None)
        out_copy = pltpu.make_async_copy(y_vmem, y_dst, out_sem)
        out_copy.start()
        out_copy.wait()

    hbm = pl.BlockSpec(memory_space=pl.ANY)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3, grid=(1,), in_specs=(hbm, hbm, hbm),
        out_specs=hbm, scratch_shapes=scratch)
    params = pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                  vmem_limit_bytes=_weights_vmem_limit(weights))
    out = pl.pallas_call(
        kernel, name="packed_moe_swiglu_vmem",
        out_shape=jax.ShapeDtypeStruct((m_pad, nt * bn), jnp.float32), grid_spec=grid,
        interpret=interpret, compiler_params=params,
    )(num_active, active_e, gains, x_hbm, probs_hbm, panels)
    return out[:m_in, :k_in]


def _project_coarse_vmem_resident_tpu(x, safe, probabilities, weights, interpret, q4_decode, k_chunk,
                                       *, offset=0, dma_slots: int = 2, symmetric_zero_bias: bool = False):
    """Stream each active expert once. Form eight-row selectors only in VMEM."""
    m, d = x.shape
    rows = _round_up(m, 8)
    e = weights.gu_shape[0]
    bf = jnp.bfloat16
    gu, dn = weights.gu_panels, weights.dn_panels
    # Aggregate duplicates, retaining membership even for zero or cancelling
    # probabilities. One aligned row holds both probabilities and token ranks.
    tok = jnp.repeat(jnp.arange(m, dtype=jnp.int32), safe.shape[1])
    p = jnp.asarray(probabilities, jnp.float32).ravel()
    updates = jnp.stack((p, jnp.ones_like(p)), axis=1)
    pairs = jnp.zeros((e, 2, rows), jnp.float32).at[safe.ravel(), :, tok].add(updates)
    prob, chosen = pairs[:, 0], pairs[:, 1] > 0
    counts = chosen.sum(axis=1, dtype=jnp.int32)
    active = counts > 0
    count = active.sum(dtype=jnp.int32)[None]
    experts = jnp.argsort(~active, stable=True).astype(jnp.int32)
    chunks = () if rows == 8 else ((counts[experts] + 7) // 8,)
    ranks = chosen if rows == 8 else jnp.where(chosen, jnp.cumsum(chosen, axis=1), 0)
    table = jnp.pad(jnp.concatenate((prob, ranks), axis=1), ((0, -e % 8), (0, 128-2*rows)))
    src = jnp.asarray(x, bf)
    if m != rows:
        src = jnp.pad(src, ((0, rows-m), (0, 0)))

    def kernel(total, ids, owners, *refs):
        *lengths, x_buf, routes, gate_up, down, y_buf, gu_buf, dn_buf, gu_sem, dn_sem = refs
        zero = jnp.int32(0)

        def slot(i):
            return _ring_slot(i, dma_slots)

        def copies(i):
            s, e = slot(i), ids[i]
            return (pltpu.make_async_copy(gate_up.at[e, zero, zero], gu_buf.at[s], gu_sem.at[s]),
                    pltpu.make_async_copy(down.at[e, zero, zero], dn_buf.at[s], dn_sem.at[s]))

        def start(i):
            @pl.when(i < total[0])
            def prefetch():
                for op in copies(i):
                    op.start()

        # Ring indices count distinct experts, never chunks. Each start
        # is retired once before the inner loop reads either panel.
        for i in range(dma_slots-1):
            start(jnp.int32(i))
        y_buf[...] = jnp.zeros((rows, d), jnp.float32)
        inputs = x_buf[...]
        valid = jnp.isfinite(inputs.astype(jnp.float32))
        inputs = jnp.where(valid, inputs, bf(0))

        def expert(i, _):
            for op in copies(i):
                op.wait()
            start(i + (dma_slots-1))
            s = slot(i)
            # Read a tile-aligned window even when the owner is not aligned.
            owner = owners[i]
            tile = routes[pl.ds(owner & -8, 8), :]
            match = jnp.arange(8)[:, None] == (owner & 7)
            route = jnp.sum(jnp.where(match, tile, 0.), axis=0, keepdims=True)
            p, rank = route[:, :rows], route[:, rows:2*rows]

            def project(lhs):
                return _coarse_swiglu(lhs, gu_buf, dn_buf, s, weights.tile_n, q4_decode,
                                      k_chunk, symmetric_zero_bias, group_size=weights.group_size)

            if rows == 8:
                result = project(jnp.where(rank.T > 0, inputs, bf(0)))
                finite = jnp.isfinite(result.astype(jnp.float32))
                bad = jnp.max((~finite).astype(jnp.int32), axis=1, keepdims=True)
                mixed = jnp.where(bad > 0, jnp.nan, p.T * result)
                y_buf[...] += jnp.where(rank.T > 0, mixed, 0.)
                return

            def chunk(c, _):
                mask = rank == (c*8 + 1 + jnp.arange(8))[:, None]
                select = mask.astype(bf)
                lhs = _bf16_dot(select, inputs).astype(bf)
                result = project(lhs)
                finite = jnp.isfinite(result.astype(jnp.float32))
                clean = jnp.where(finite, result, bf(0))
                weighted = jnp.where(mask, p, 0.).T
                # Exact 3-term BF16 split covers all 24 FP32 significand bits,
                # eliminating cancellation sign flips without FP32 dot emulation.
                high = weighted.astype(bf)
                rem1 = weighted - high.astype(jnp.float32)
                mid = rem1.astype(bf)
                low = (rem1 - mid.astype(jnp.float32)).astype(bf)
                mixed = _bf16_dot(jnp.concatenate((high, mid, low), axis=1),
                                  jnp.concatenate((clean, clean, clean), axis=0))
                bad_row = jnp.max((~finite).astype(jnp.int32), axis=1, keepdims=True)
                bad = _bf16_dot(select.T, jnp.broadcast_to(bad_row.astype(bf), (8, 128)))[:, :1]
                y_buf[...] = jnp.where(bad > 0, jnp.nan, y_buf[...] + mixed)

            lax.fori_loop(zero, lengths[0][i], chunk, None)

        lax.fori_loop(zero, total[0], expert, None)
        invalid = jnp.max((~valid).astype(jnp.int32), axis=1, keepdims=True)
        y_buf[...] = jnp.where(invalid == 0, y_buf[...], jnp.nan)

    # Whole-array BlockSpecs transfer the small input and routing tables
    # once and write the final FP32 accumulator only at kernel exit.
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3+len(chunks), grid=(1,), in_specs=(pl.BlockSpec(),)*2 + (hbm, hbm),
        out_specs=pl.BlockSpec(),
        scratch_shapes=(vmem((dma_slots, *gu.shape[-2:]), gu.dtype),
                        vmem((dma_slots, *dn.shape[-2:]), dn.dtype), dma((dma_slots,)), dma((dma_slots,))))
    out = pl.pallas_call(
        kernel, grid_spec=grid, name="coarse_moe_swiglu_vmem", interpret=interpret,
        out_shape=jax.ShapeDtypeStruct((rows, d), jnp.float32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=_weights_vmem_limit(weights)),
    )(count, experts + offset, experts, *chunks, src, table, gu, dn)
    return out[:m]


def _project_two_stage_moe(x, safe, probabilities, weights, interpret, q4_decode, k_chunk, *,
                           offset, dma_slots: int, symmetric_zero_bias: bool, workers: int):
    """Stream each active expert once and stage its disjoint eight-row chunks."""
    m, d = x.shape
    d_pad = _round_up(d, 128)
    bf = jnp.bfloat16
    gu, dn = weights.gu_panels, weights.dn_panels
    if m <= 4 and safe.size <= 32:
        total, owners, starts, ends, positions, capacity = _direct_routes(
            safe, weights.gu_shape[0])
    else:
        total, owners, starts, ends, positions, capacity = _compact_routes(
            safe, weights.gu_shape[0], by_expert=True)
    workers = min(workers, owners.size)
    rows = jnp.broadcast_to(jnp.asarray(x, bf)[:, None, :], (*safe.shape, d)).reshape(-1, d)
    routed = jnp.zeros((capacity, d_pad), bf).at[positions, :d].set(rows, unique_indices=True)
    chunks = routed.reshape(-1, 8, d_pad)

    def kernel(count, ids, begin, end, inputs, gate_up, down, staged,
               gu_buf, dn_buf, gu_sem, dn_sem, x_buf, y_buf, io_sem):
        worker = pl.program_id(0)
        zero = jnp.int32(0)
        size = lax.div(count[0] + workers-1-worker, jnp.int32(workers))

        def slot(i):
            return _ring_slot(i, dma_slots)

        def gu_copy(i):
            s, e = slot(i), ids[worker + i*workers]
            return pltpu.make_async_copy(gate_up.at[e, zero, zero], gu_buf.at[s], gu_sem.at[s])

        def dn_copy(i):
            s, e = slot(i), ids[worker + i*workers]
            return pltpu.make_async_copy(down.at[e, zero, zero], dn_buf.at[s], dn_sem.at[s])

        def start(i):
            @pl.when(i < size)
            def prefetch():
                gu_copy(i).start()
                dn_copy(i).start()

        def load(c):
            s = slot(c)
            return pltpu.make_async_copy(inputs.at[c], x_buf.at[s], io_sem.at[zero, s])

        def store(c):
            s = slot(c)
            return pltpu.make_async_copy(y_buf.at[s], staged.at[c], io_sem.at[jnp.int32(1), s])

        def retire(c):
            @pl.when(c >= 0)
            def wait():
                store(c).wait()

        for i in range(dma_slots-1):
            start(jnp.int32(i))

        def expert(i, previous):
            # Prefetch the 4th in-flight expert ahead of waiting so all dma_slots
            # overlap simultaneously while preserving exact 2*dma_slots+2 dma_start count.
            start(i + (dma_slots-1))
            owner = worker + i*workers
            first, stop = begin[owner], end[owner]

            def chunk(next_c, pending):
                # Prime the input before waiting for the gate/up panel. Defer
                # down-panel wait into _coarse_swiglu so down DMA overlaps gate/up + SwiGLU.
                @pl.when(next_c < stop)
                def prefetch():
                    load(next_c).start()

                @pl.when(next_c == first)
                def wait_gu():
                    gu_copy(i).wait()

                c = next_c - 1

                @pl.when(next_c > first)
                def compute():
                    load(c).wait()
                    s = slot(c)

                    def wait_down():
                        @pl.when(c == first)
                        def wait_dn():
                            dn_copy(i).wait()

                    result = _coarse_swiglu(x_buf[s, :, :d], gu_buf, dn_buf, slot(i), weights.tile_n,
                                            q4_decode, k_chunk, symmetric_zero_bias,
                                            wait_down=wait_down, group_size=weights.group_size)
                    # One outstanding store overlaps the entire next projection.
                    # Its exact chunk can jump across experts assigned to other workers.
                    retire(pending)
                    if d != d_pad:
                        result = jnp.pad(result, ((0, 0), (0, d_pad-d)))
                    y_buf[s] = result
                    store(c).start()

                return lax.select(next_c > first, c, pending)

            return lax.fori_loop(first, stop+1, chunk, previous)

        retire(lax.fori_loop(zero, size, expert, jnp.int32(-1)))

    hbm = pl.BlockSpec(memory_space=pl.ANY)
    vmem, dma = pltpu.VMEM, pltpu.SemaphoreType.DMA
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=4, grid=(workers,), in_specs=(hbm, hbm, hbm), out_specs=hbm,
        scratch_shapes=(vmem((dma_slots, *gu.shape[-2:]), gu.dtype),
                        vmem((dma_slots, *dn.shape[-2:]), dn.dtype), dma((dma_slots,)), dma((dma_slots,)),
                        vmem((dma_slots, 8, d_pad), bf), vmem((dma_slots, 8, d_pad), bf), dma((2, dma_slots))))
    # Each active owner occurs on just one worker. Its [begin, end) range
    # comes from the exclusive/inclusive prefix sums of expert chunk counts.
    staged = pl.pallas_call(
        kernel, grid_spec=grid, name="two_stage_moe", interpret=interpret,
        out_shape=jax.ShapeDtypeStruct(chunks.shape, bf), metadata={"disjoint_dma_output": "0"},
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=_weights_vmem_limit(weights)),
    )(total, owners + offset, starts, ends, chunks, gu, dn)
    selected = staged.reshape(capacity, d_pad)[positions, :d].reshape(m, safe.shape[1], d)
    # Check every selected lane before weighting, even for zero or cancelling routes.
    bad = ~jnp.isfinite(selected).all(axis=(1, 2))[:, None] | ~jnp.isfinite(x).all(axis=1, keepdims=True)
    mixed = jnp.sum(selected.astype(jnp.float32) * jnp.asarray(probabilities, jnp.float32)[..., None], axis=1)
    return jnp.where(bad, jnp.nan, mixed)


def _packed_moe(x, weights, ids, probabilities, shared, interpret, max_chunk_rows=None, *,
                q4_decode=None, k_chunk=128, layer_idx=None, compact_routes=False,
                two_stage_moe: bool = False, moe_workers: int = 4,
                vmem_resident: bool = False, dma_slots: int = 2, symmetric_zero_bias: bool = False):
    if max_chunk_rows is not None and (
            type(max_chunk_rows) is not int or max_chunk_rows not in (8, 16, 64, 128)):
        raise ValueError("max_chunk_rows must be None, 8, 16, 64 or 128")
    e, n, k = weights.gu_shape
    bank_size = e
    if layer_idx is not None:
        if not (weights.fused_multitile and weights.coarse_panels):
            raise ValueError("layer_idx requires coarse multitile panels")
        bank_size = weights.gu_panels.shape[0]
        index = jnp.asarray(layer_idx)
        if (not bank_size or bank_size % e or index.ndim or not jnp.issubdtype(index.dtype, jnp.integer)
                or isinstance(layer_idx, int) and not 0 <= layer_idx < bank_size // e):
            raise ValueError("invalid expert bank or layer_idx")
    full = weights.dn_shape is not None
    bn, bk = weights.tile_n, weights.tile_k
    split = weights.q4_layout != "legacy"
    allowed_slots = (2, 3) if vmem_resident else ((2, 3, 4, 5, 6) if weights.coarse_panels else (2,))
    if type(dma_slots) is not int or dma_slots not in allowed_slots:
        raise ValueError("dma_slots must be 2 or, for coarse panels, 3..6 (2 or 3 for vmem_resident)")
    if vmem_resident and (not weights.coarse_panels or x.shape[0] > 64):
        raise ValueError("vmem_resident requires coarse panels and at most 64 tokens")
    if split:
        q4_decode = _split_mode(weights.q4_layout, q4_decode)
    elif q4_decode in (None, "auto"):
        use_q = (weights.arch == "v6e" and weights.coarse_panels and weights.fused_multitile
                 and weights.affine_bf16_exact)
        q4_decode = "w4a16_factored_q" if use_q else "legacy"
    group_size = weights.group_size
    if group_size != 64 and full and not (split and weights.coarse_panels):
        raise ValueError(f"G{group_size} expert pairs require coarse split panels")
    if symmetric_zero_bias and q4_decode not in (*_FACTORED_BYTES, *_BYTE_MXU_S):
        raise ValueError("symmetric_zero_bias requires byte factored or scale-only MXU mode")
    if vmem_resident and q4_decode.startswith("_"):
        raise ValueError("vmem_resident requires a full projection")
    coarse_only = split or q4_decode in ("w4a16_factored_q_pipelined", "w4a8_int8_fast_pipelined",
                                "w4a16_mxu_fast", "w4a16_factored_q_shift", "w4a8_int8_shift",
                                "w4a16_mxu_pipelined", "_dma_only", "_fast_unpack_only", "_dot_only")
    grouped = coarse_only or q4_decode in ("w4a16_factored", "w4a16_factored_q", "w4a16_factored_q_fast",
                            "w4a16_factored_bits", "w4a16_factored_q_k128", "w4a16_factored_q_k256",
                            "w4a8_int8", "w4a8_int8_fast")
    chunks = (64, 128, 256, 512, 1024, 2048) if grouped else (128, 256, 512, 1024, 2048)
    if (not grouped and q4_decode not in ("legacy", "magic_f32", "bf16_vpu", "w4a16_magic_bf16")
            or grouped and not weights.fused_multitile
            or (coarse_only or q4_decode in ("w4a8_int8", "w4a8_int8_fast")) and not weights.coarse_panels
            or type(k_chunk) is not int or k_chunk not in chunks
            or not weights.coarse_panels and bk % k_chunk
            or weights.codec != "q4_g64" and (q4_decode != "legacy" or k_chunk != 128)):
        raise ValueError("invalid packed Q4 decode mode or K chunk")
    panel_rows = (q4_packed_panel_rows(bk, group_size) if weights.codec == "q4_g64"
                  else packed_panel_rows(weights.codec, bk))
    if bk % group_size or (weights.coarse_panels and bn % group_size):
        raise ValueError("packed panels must contain complete groups")
    k_chunk = max(k_chunk, group_size)
    panel = (panel_rows, bn)
    kt, nd = _round_up(k, bk)//bk, _round_up(k, bn)//bn
    if weights.coarse_panels and not weights.fused_multitile:
        raise ValueError("coarse panels require multitile execution")
    if weights.fused_multitile:
        gu_dims = (e, 2, kt, *panel)
        dn_dims = (e, k//512, 1, packed_panel_rows("q4_g64", bn), 512)
        if weights.coarse_panels:
            gu_dims = (bank_size, 1, 1, q4_packed_panel_rows(k, group_size), n)
            dn_dims = (bank_size, 1, 1, q4_packed_panel_rows(bn, group_size), k)
        if (weights.codec != "q4_g64" or weights.dn_shape != (e, k, bn) or n != 2*bn
                or k % 512 or weights.fused_panels is not None
                or weights.gu_panels.shape != gu_dims or weights.dn_panels.shape != dn_dims):
            raise ValueError("multitile expert panels disagree with packed layout")
    elif weights.fused_panels is not None:
        if (not full or n > bn or n//2 > bk
                or weights.fused_panels.shape != (e, kt+nd, *panel)):
            raise ValueError("fused expert panels disagree with packed layout")
    elif (weights.gu_panels.shape != (e, _round_up(n, bn)//bn, kt, *panel)
          or full and weights.dn_panels.shape != (e, nd, _round_up(n//2, bk)//bk, *panel)):
        raise ValueError("expert panels disagree with packed layout")
    safe, valid = _validate_routes(x, ids, probabilities, e, k)
    if not safe.size:
        empty = jnp.zeros((0, k if full else n), jnp.float32)
        return _mix(empty, probabilities, valid, shared)
    if weights.fused_multitile:
        if (q4_decode.startswith("w4a16_factored") or q4_decode == "w4a16_centered_pair") and not weights.affine_bf16_exact:
            if split:
                raise ValueError("BF16 pairs require exact affine metadata")
            q4_decode = "legacy"
        width = k if weights.coarse_panels else kt*bk
        live = _multitile_vmem_bytes(bk, bn, width, weights.coarse_panels, dma_slots, group_size)
        if weights.coarse_panels and "_mxu_" in q4_decode:
            live += 2*max(min(width, k_chunk)*2*bn, min(bn, k_chunk)*width)
        if vmem_resident:
            # Two BlockSpec buffers each for BF16 inputs, FP32 outputs and route rows.
            live += 2*(6*_round_up(x.shape[0], 8)*width + 4*_round_up(e, 8)*128)
        # two_stage_moe uses the X/Y rings already counted by _multitile_vmem_bytes.
        if live >= _weights_vmem_limit(weights):
            raise ValueError("multitile projection exceeds VMEM limit")
        offset = 0
        if layer_idx is not None:
            valid = valid & (index >= 0) & (index < bank_size // e)
            offset = jnp.clip(index, 0, bank_size // e - 1).astype(jnp.int32) * e
        if vmem_resident or two_stage_moe:
            project = _project_two_stage_moe if two_stage_moe else _project_coarse_vmem_resident_tpu
            opts = dict(workers=moe_workers) if two_stage_moe else {}
            result = project(
                x, safe, probabilities, weights, interpret, q4_decode, k_chunk, offset=offset,
                dma_slots=dma_slots, symmetric_zero_bias=symmetric_zero_bias, **opts)
            result = jnp.where(jnp.all(valid, axis=1, keepdims=True), result, jnp.nan)
            return result if shared is None else result + shared
        routes = _compact_routes(safe, e) if compact_routes else _packed_routes(safe, e, microtiles=True)
        if layer_idx is not None:
            routes = (routes[0], routes[1] + offset, *routes[2:])
        positions, r_pad = routes[-2:]
        rows = jnp.broadcast_to(jnp.asarray(x, jnp.bfloat16)[:, None, :], (*safe.shape, k)).reshape(-1, k)
        routed = jnp.zeros((r_pad, width), rows.dtype).at[positions, :k].set(rows, unique_indices=True)
        values = _project_fused_multitile_tpu(routed, routes, weights, interpret, q4_decode, k_chunk,
                                             dma_only=q4_decode == "_dma_only", dma_slots=dma_slots,
                                             symmetric_zero_bias=symmetric_zero_bias)
        return _mix(values[positions], probabilities, valid, shared)
    if weights.fused_panels is not None:
        m_in = x.shape[0]
        buffers = resident_moe_buffers(m_in, e, k, weights.tile_n, weights.tile_k, weights.codec)
        if buffers and max_chunk_rows not in (8, 16):
            m_pad = buffers[0][0]
            tok_idx = jnp.repeat(jnp.arange(m_in, dtype=jnp.int32), safe.shape[1])
            e_probs = jnp.zeros((e, m_pad), jnp.float32).at[safe.ravel(), tok_idx].add(
                jnp.asarray(probabilities, jnp.float32).ravel()
            )
            selected = jnp.zeros((e, m_pad), bool).at[safe.ravel(), tok_idx].set(True)
            active_mask = jnp.any(selected, axis=1)
            num_active = jnp.sum(active_mask, dtype=jnp.int32)[None]
            active_e = jnp.argsort(~active_mask, stable=True).astype(jnp.int32)
            result = _project_fused_vmem_resident_tpu(
                x, e_probs, selected, active_e, num_active, weights.fused_panels,
                weights.fused_gains, weights, interpret, q4_decode=q4_decode, k_chunk=k_chunk)
            result = jnp.where(jnp.all(valid, axis=1, keepdims=True), result, jnp.nan)
            return result if shared is None else result + shared
    fused = weights.fused_panels is not None
    max_input = max(kt * bk, _round_up(n//2, bk)) if full and not fused else kt * bk
    limit = _weights_vmem_limit(weights)
    # Both projections share the route table. Use the wider input for admission.
    if max_chunk_rows is None:
        # Auto-select 128 only when average routes/expert > 64 (avoids -2.9%
        # scratch/branch overhead measured on uniform <=64-route batches on v6e).
        max_chunk_rows = 128 if safe.size > 64 * e else 64
    if safe.size <= 64 or _packed_vmem_bytes(
            weights.codec, bk, bn, max_input, 128, fused, full=full, group_size=group_size) >= limit:
        max_chunk_rows = min(max_chunk_rows, 64)
    # The generic projection allocates whole 32-row accumulator fragments.
    fragment_rows = max(max_chunk_rows, 32)
    if _packed_vmem_bytes(weights.codec, bk, bn, max_input, fragment_rows, fused,
                          full=full, group_size=group_size) >= limit:
        raise ValueError("packed projection exceeds VMEM limit")
    routes = _packed_routes(safe, e, max_chunk_rows)
    positions, r_pad = routes[-2:]
    indices = jnp.arange(safe.size) // safe.shape[1]
    rows = jnp.asarray(x, jnp.bfloat16)[indices]

    def project(lhs, panels, gains):
        return _project_packed_tpu(lhs, panels, gains, routes, weights, interpret, fragment_rows,
                                   q4_decode=q4_decode, k_chunk=k_chunk)

    if weights.fused_panels is not None:
        d_pad = kt * bk
        if max_chunk_rows == 64 and (kt + nd) % 2 == 0 and (nd % 2 == 0 or nd == 1):
            # Single padded allocation directly matching the unrolled kernel (zero extra pad/transpose).
            routed_pad = jnp.zeros((r_pad + 64, d_pad), rows.dtype)
            if k == d_pad:
                routed_pad = routed_pad.at[positions].set(rows, unique_indices=True)
            else:
                routed_pad = routed_pad.at[positions, :k].set(rows, unique_indices=True)
            values = _project_fused_unrolled_tpu(
                routed_pad, weights.fused_panels, weights.fused_gains, routes, weights, interpret,
                q4_decode=q4_decode, k_chunk=k_chunk)
        else:
            routed = jnp.zeros((r_pad, k), rows.dtype).at[positions].set(rows, unique_indices=True)
            values = project(routed, weights.fused_panels, weights.fused_gains)
    else:
        routed = jnp.zeros((r_pad, k), rows.dtype).at[positions].set(rows, unique_indices=True)
        values = project(routed, weights.gu_panels, weights.gu_gains)
        if full:
            gate, up = jnp.split(values[:, :n].astype(jnp.float32), 2, axis=1)
            hidden = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
            values = project(hidden, weights.dn_panels, weights.dn_gains)
    ordered = values[positions, :k if full else n]
    return _mix(ordered, probabilities, valid, shared)
