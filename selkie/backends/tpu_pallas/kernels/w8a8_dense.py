"""Signed INT8 projections and the row-quantizing DeferredCarrier prologue."""
from dataclasses import dataclass
import json

import jax
from jax import export, lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ....algebra.layout import check_memory_bounds, tpu_dense_vmem_bytes
from ....lower.tpu_schedule import fused_w8a8_rows, load_tpu_v1, resolve_vmem_limit
from .primitives import tile_size


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PackedW8A8Weight:
    """MXU panels with a static layout and a single dynamic INT8 operand."""

    data: jax.Array
    n: int
    k: int
    arch: str
    tile_n: int
    tile_k: int
    split_k: int

    def tree_flatten(self):
        return (self.data,), (self.n, self.k, self.arch, self.tile_n, self.tile_k, self.split_k)

    @classmethod
    def tree_unflatten(cls, metadata, children):
        return cls(children[0], *metadata)


export.register_pytree_node_serialization(
    PackedW8A8Weight, serialized_name="selkie.tpu_pallas.PackedW8A8Weight",
    serialize_auxdata=lambda metadata: json.dumps(metadata).encode(),
    deserialize_auxdata=lambda data: tuple(json.loads(data)),
)


def max_abs_bits(x):
    """Unsigned IEEE peak, including NaN payload bits."""
    bits = lax.bitcast_convert_type(jnp.asarray(x, jnp.float32), jnp.uint32)
    # Mosaic has no unsigned reduce_max. Clearing the sign bit first
    # guarantees identical order under its signed integer reduction.
    mag = bits & jnp.uint32(0x7fffffff)
    return jnp.max(mag.astype(jnp.int32), axis=-1).astype(jnp.uint32)


def _exact_div_127(bound):
    """IEEE-exact float32(127.0) / bound, resilient to TPU reciprocal ULP drift."""
    big = bound > jnp.float32(1e20)
    scale = jnp.where(big, jnp.float32(2.0 ** -64), jnp.float32(1.0))
    inv_num = jnp.where(big, jnp.float32((2.0 ** 64) / 127.0), jnp.float32(1.0 / 127.0))
    bs = bound * scale
    num = jnp.float32(127.0) * scale
    r = num / bs
    # Veltkamp-Dekker exact product bs * r = hi + lo (no FMA assumption).
    c = jnp.float32(4097.0)
    bp = bs * c
    bh = bp - (bp - bs)
    bl = bs - bh
    rp = r * c
    rh = rp - (rp - r)
    rl = r - rh
    hi = bs * r
    lo = ((bh * rh - hi) + bh * rl + bl * rh) + bl * rl
    res = (num - hi) - lo
    return r + res * (r * inv_num)


def quantize_int8(x):
    x = jnp.asarray(x, jnp.float32)
    bits = max_abs_bits(x)
    poison = bits >= jnp.uint32(0x7f800000)
    bound = jnp.where(poison, jnp.inf,
                      jnp.maximum(lax.bitcast_convert_type(bits, jnp.float32), 1e-8))
    clean = jnp.where(poison[..., None], 0., x)
    inv = jnp.where(poison, jnp.float32(0.), _exact_div_127(bound))
    codes = lax.round(clean * inv[..., None], lax.RoundingMethod.TO_NEAREST_EVEN)
    return jnp.clip(codes, -127., 127.).astype(jnp.int8), bound / 127.


def _int_dot(a, w):
    # Explicit DEFAULT precision prevents an enclosing
    # jax.default_matmul_precision("highest") from tagging i8 tpu.matmul with
    # fp32 contract precision, which TPU Mosaic rejects ("Bad lhs type").
    return lax.dot_general(
        a, w, (((1,), (0,)), ((), ())),
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.int32,
    )


def _split_dot(a, w, rows, split_k, interpret, compiler_options):
    """Each split owns one plane of partial sums and reduces K in VMEM."""
    if w.ndim == 4:
        nt, kt, tk, tn = w.shape
        w = w.reshape(nt, split_k, kt // split_k, tk, tn)
    nt, _, steps, tk, tn = w.shape

    def kernel(x_ref, w_ref, partials, acc):
        p = pl.program_id(3)

        @pl.when(p == 0)
        def init():
            acc[...] = jnp.zeros((rows, tn), jnp.int32)

        acc[...] = acc[...] + _int_dot(x_ref[...], w_ref[...])

        @pl.when(p == steps - 1)
        def publish():
            partials[...] = acc[...]

    partials = pl.pallas_call(
        kernel, name="w8a8_dense_split_k", grid=(a.shape[0] // rows, nt, split_k, steps),
        in_specs=(pl.BlockSpec((rows, tk), lambda i, j, s, p: (i, s*steps + p)),
                  pl.BlockSpec((None, None, None, tk, tn), lambda i, j, s, p: (j, s, p, 0, 0))),
        out_specs=pl.BlockSpec((None, rows, tn), lambda i, j, s, p: (s, i, j)),
        out_shape=jax.ShapeDtypeStruct((split_k, a.shape[0], nt*tn), jnp.int32),
        scratch_shapes=(pltpu.VMEM((rows, tn), jnp.int32),), interpret=interpret,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"), **compiler_options),
    )(a, w)
    return jnp.sum(partials, axis=0, dtype=jnp.int32)


def resolve_w8a8_tiles(m, n, k, *, fused=False, arch="v6e", tile_m=None, tile_n=None,
                       tile_k=None, split_k=1, vmem_budget=None) -> tuple[int, int, int]:
    """Resolve (M, N, K) tiles for unscaled codes or fused row quantization."""
    return _resolve_tiles(m, n, k, fused, arch, tile_m, tile_n, tile_k, split_k, vmem_budget,
                          scaled=fused)


def _resolve_tiles(m, n, k, fused, arch, tile_m, tile_n, tile_k, split_k, vmem_budget, *,
                   scaled, compiler_options=None, allow_wide_k=False):
    t = tile_size(arch)
    if any(type(v) is not int or v < 1 for v in (m, n, k)) or k*128**2 >= 2**31:
        raise ValueError("invalid INT8 projection shape or accumulator range")
    wide = fused and k > 8192
    if wide and not (allow_wide_k and arch == "v6e" and k <= 16384 and m <= 64
                     and split_k == 1 and (tile_m is None or type(tile_m) is int and tile_m <= 64)):
        raise ValueError("fused quantization needs K <=8192 or opt-in v6e decode K <=16384")
    table = load_tpu_v1(arch)
    if type(split_k) is not int or split_k not in table.split_k:
        raise ValueError(f"unsupported split_k for {arch}")
    large = arch == "v6e" and vmem_budget is None

    def default_tile(width):
        return 1 << min(11, max(7, width.bit_length() - 1))

    if tile_n is not None:
        tn = tile_n
    elif large:
        tn = default_tile(n)
    elif not fused and m >= 2 * t and n >= 4 * t and vmem_budget is None and arch == "v5e":
        tn = 4 * t
    elif not fused and m >= t and n >= 2 * t and vmem_budget is None:
        tn = 2 * t
    else:
        tn = t
    if tile_k is not None:
        tk = tile_k
    elif large:
        tk = default_tile(k // split_k)
    elif not fused and m >= t and k >= 4 * t * split_k and vmem_budget is None:
        tk = 4 * t
    elif not fused and m >= t and k >= 2 * t * split_k and vmem_budget is None:
        tk = 2 * t
    else:
        tk = t
    if (any(type(v) is not int or v < 1 or v % 128 for v in (tn, tk))
            or tile_m is not None and (type(tile_m) is not int or tile_m < 1 or tile_m % 8)):
        raise ValueError("expected positive (8,128,128)-aligned dense TPU tiles")
    if tile_m is not None:
        rows = tile_m
    elif wide:
        rows = m + (-m % 8)
    elif fused:
        rows = 8  # Minimum admission cost before choosing the row tile.
    elif m <= 8:
        rows = 8
    elif m >= 2 * t and n >= 4 * t and vmem_budget is None and arch == "v5e":
        rows = 2 * t
    elif m >= t and vmem_budget is None:
        rows = t
    else:
        rows = t // 2
    auto_rows = fused and not wide and tile_m is None
    limit = (table.default_vmem_limit_bytes * 3 // 4 if auto_rows
             else table.max_vmem_limit_bytes - 1)
    while True:
        actual = tpu_dense_vmem_bytes(rows, tn, tk, k, split_k, scaled=scaled, fused=fused)
        if not large or actual <= limit:
            break
        if tile_n is None and tn > 128:
            tn //= 2
        elif tile_k is None and tk > 128:
            tk //= 2
        else:
            break
    if auto_rows:
        rows = fused_w8a8_rows(m, k, tn, tk, table, vmem_budget, split_k)
        actual = tpu_dense_vmem_bytes(rows, tn, tk, k, split_k, scaled=scaled, fused=True)
    limit = table.default_vmem_limit_bytes
    if actual >= limit:
        limit = min(table.max_vmem_limit_bytes, max(32 << 20, actual + (4 << 20)))
    limit = resolve_vmem_limit(arch, limit)
    check_memory_bounds(actual, configured=limit, reservation=vmem_budget)
    if compiler_options is not None:
        compiler_options["vmem_limit_bytes"] = limit
    return rows, tn, tk


def _panel_grid(n, k, tn, tk, split_k):
    return (n + (-n % tn)) // tn, (k + (-k % (tk * split_k))) // tk


def _pack_panels(weight, nt, kt, tk, tn):
    # Each physical panel is already in [K,N] order when loaded by the MXU.
    n, k = weight.shape
    padded = jnp.pad(weight, ((0, nt*tn-n), (0, kt*tk-k)))
    return padded.reshape(nt, tn, kt, tk).transpose(0, 2, 3, 1)


def pack_w8a8_weight(weight, *, arch="v6e", tile_n=None, tile_k=None, split_k=1,
                     m_hint=None, fused=False, vmem_budget=None) -> PackedW8A8Weight:
    """Pack signed [N,K] codes once outside the jitted projection for reuse.

    The row hint defaults to 1 for fused quantization and 2 * tile_size(arch)
    otherwise. Pass scales separately at projection time.
    """
    if getattr(weight, "ndim", None) != 2 or weight.dtype != jnp.int8:
        raise ValueError("expected a rank-2 INT8 weight")
    n, k = weight.shape
    if m_hint is None:
        m_hint = 1 if fused else 2 * tile_size(arch)
    _, tn, tk = resolve_w8a8_tiles(m_hint, n, k, fused=fused, arch=arch, tile_n=tile_n,
                                   tile_k=tile_k, split_k=split_k, vmem_budget=vmem_budget)
    nt, kt = _panel_grid(n, k, tn, tk, split_k)
    data = _pack_panels(weight, nt, kt, tk, tn)
    if split_k > 1:
        data = data.reshape(nt, split_k, kt // split_k, tk, tn)
    return PackedW8A8Weight(data, n, k, arch, tn, tk, split_k)


def _persistent_projection(x, weight, scale, *, arch, interpret, tile_m, tile_n, tile_k,
                           vmem_budget, out_dtype, swiglu):
    """One M owner, with a single quantization and a continuous ping-pong DMA stream."""
    m, k = x.shape
    if not jnp.issubdtype(x.dtype, jnp.floating):
        raise ValueError("persistent projection requires floating rows")
    if out_dtype not in (jnp.float32, jnp.bfloat16):
        raise ValueError("expected FP32 or BF16 output")
    packed = isinstance(weight, PackedW8A8Weight)
    if packed:
        if (weight.arch != arch or weight.split_k != 1 or weight.k != k
                or tile_n is not None and tile_n != weight.tile_n
                or tile_k is not None and tile_k != weight.tile_k):
            raise ValueError("packed weight arch, split_k, K or tile mismatch")
        n, tile_n, tile_k = weight.n, weight.tile_n, weight.tile_k
    else:
        n, kw = weight.shape
        if kw != k or weight.dtype != jnp.int8:
            raise ValueError("expected signed [N,K] codes")
    if scale is None or scale.shape != (n,) or swiglu and n % 2:
        raise ValueError("expected matching projections and one scale per output row")
    rows, tn, tk = resolve_w8a8_tiles(m, n, k, fused=True, arch=arch, tile_m=tile_m,
                                     tile_n=tile_n, tile_k=tile_k, vmem_budget=vmem_budget)
    halves = 2 if swiglu else 1
    width = n // halves
    nt, kt = _panel_grid(width, k, tn, tk, 1)
    mp, npad, kp = m + (-m % rows), nt * tn, kt * tk
    # BlockSpec owns a complete output stripe and all its scales. Budget
    # both compiler buffers, the two manual panels, carrier and live sums.
    table = load_tpu_v1(arch)
    output_bytes = 2 if out_dtype == jnp.bfloat16 else 4
    live = (2 * (4*rows*kp + 8*halves*npad*4 + output_bytes*rows*npad + tk*tn)
            + rows * (kp + 4*128 + 4*halves*tn))
    check_memory_bounds(live, configured=table.max_vmem_limit_bytes, reservation=vmem_budget)
    limit = table.default_vmem_limit_bytes
    if live >= limit:
        limit = min(table.max_vmem_limit_bytes, max(32 << 20, live + (4 << 20)))
    if packed:
        panels = weight.data
        if (swiglu and width != npad or panels.dtype != jnp.int8
                or panels.shape != (halves*nt, kt, tk, tn)):
            raise ValueError("invalid packed panels or unaligned packed gate/up boundary")
    else:
        # Pad the two projections independently so each DMA is contiguous.
        panels = jnp.concatenate([_pack_panels(part, nt, kt, tk, tn)
                                  for part in jnp.split(weight, halves)], axis=0)
    a = jnp.pad(jnp.asarray(x, jnp.float32), ((0, mp-m), (0, kp-k)))
    sw = jnp.pad(jnp.asarray(scale, jnp.float32).reshape(halves, width),
                 ((0, 0), (0, npad-width))).reshape(-1)

    def kernel(src, weights, scales, out, codes, sx, buf, sem):
        def copy(index, slot):
            return pltpu.make_async_copy(weights.at[jnp.int32(index)], buf.at[slot], sem.at[slot])

        zero = jnp.int32(0)
        copy(zero, zero).start()
        q, s = quantize_int8(src[...])
        codes[...] = q
        sx[...] = jnp.broadcast_to(s[:, None], (rows, 128))

        def project(j, next_j, sequence):
            def contract(p, acc):
                slot = (sequence*kt + p) & 1
                last = p == kt-1

                @pl.when(~last | (next_j < halves*nt))
                def prefetch():
                    index = jnp.where(last, next_j*kt, j*kt + p+1)
                    copy(index, slot ^ 1).start()

                copy(j*kt + p, slot).wait()
                return acc + _int_dot(codes[:, pl.ds(p*tk, tk)], buf[slot])

            acc = lax.fori_loop(0, kt, contract, jnp.zeros((rows, tn), jnp.int32))
            weight_scale = scales[:, pl.ds(j*tn, tn)][:1, :]
            return acc.astype(jnp.float32) * (sx[...][:, :1] * weight_scale)

        def emit(j, _):
            if swiglu:
                gate = project(j, j+nt, 2*j)
                up = project(j+nt, jnp.where(j == nt-1, 2*nt, j+1), 2*j+1)
                value = jax.nn.silu(gate) * up
            else:
                value = project(j, j+1, j)
            out[:, pl.ds(j*tn, tn)] = value.astype(out_dtype)

        lax.fori_loop(0, nt, emit, None)

    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0, grid=(mp // rows,),
        in_specs=(pl.BlockSpec((rows, kp), lambda i: (i, 0)),
                  pl.BlockSpec(memory_space=pl.ANY),
                  pl.BlockSpec((8, halves*npad), lambda i: (0, 0))),
        out_specs=pl.BlockSpec((rows, npad), lambda i: (i, 0)),
        scratch_shapes=(pltpu.VMEM((rows, kp), jnp.int8), pltpu.VMEM((rows, 128), jnp.float32),
                        pltpu.VMEM((2, tk, tn), jnp.int8), pltpu.SemaphoreType.DMA((2,))))
    result = pl.pallas_call(
        kernel, name="w8a8_gate_up_silu" if swiglu else "w8a8_dense_persistent",
        grid_spec=grid, out_shape=jax.ShapeDtypeStruct((mp, npad), out_dtype),
        interpret=interpret, compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=limit),
    )(a, panels.reshape(-1, tk, tn), jnp.broadcast_to(sw, (8, halves*npad)))
    return result[:m, :width]


def w8a8_gate_up_silu(x, gate_up_w, gate_up_scale, *, arch="v6e", interpret=False,
                      persistent=True, out_dtype=jnp.float32, tile_m=None, tile_n=None,
                      tile_k=None, vmem_budget=None, split_k=1):
    """Project concatenated [gate; up] INT8 [2F,K] with [2F] scales to [M,F].

    Raw halves are padded independently. Prepacked weights require F divisible
    by tile_n. For v6e M>=64 and F>=14336 use the external SiLU epilogue
    to preserve down-projection quantization across layers.
    """
    if not persistent or type(split_k) is not int or split_k != 1:
        raise ValueError("fused gate/up requires persistent=True and split_k=1")
    # Pass 4 reproduced identical drift at 32 and 64 rows. A 1-ULP SiLU
    # difference changed zero down codes at 1L, but quantize_int8 rounding
    # ties amplified it across 4L. External SiLU restored exact agreement.
    n = gate_up_w.n if isinstance(gate_up_w, PackedW8A8Weight) else gate_up_w.shape[0]
    if arch == "v6e" and x.shape[0] >= 64 and n >= 2*14336:
        if n % 2 or gate_up_scale is None or out_dtype not in (jnp.float32, jnp.bfloat16):
            raise ValueError("invalid gate/up shape, scale or dtype")
        pair = w8a8_dense(x, gate_up_w, weight_scale=gate_up_scale, arch=arch, interpret=interpret,
                          tile_m=tile_m, tile_n=tile_n, tile_k=tile_k, vmem_budget=vmem_budget)
        gate, up = jnp.split(pair, 2, axis=1)
        return (jax.nn.silu(gate) * up).astype(out_dtype)
    return _persistent_projection(x, gate_up_w, gate_up_scale, arch=arch, interpret=interpret,
                                  tile_m=tile_m, tile_n=tile_n, tile_k=tile_k,
                                  vmem_budget=vmem_budget, out_dtype=out_dtype, swiglu=True)


def w8a8_dense(x, weight, x_scale=None, weight_scale=None, *, arch="v6e", interpret=False,
               tile_m=None, tile_n=None, tile_k=None, split_k=1, vmem_budget=None,
               reuse_carrier=None, persistent=False, out_dtype=jnp.float32, allow_wide_k=False,
               layer_idx=None):
    """Compute x[M,K] @ weight[N,K].T, optionally rescaled into FP32.

    Weights can be raw codes or PackedW8A8Weight with matching arch and split_k.
    Signed codes without scales return the exact INT32 accumulator. Passing
    floating activations and per-output weight scales quantizes each full
    row before the dot. With one split this runs inside the same launch.
    Persistent execution requires floating rows, one split and carrier reuse.
    Scaled results can optionally be written directly in BF16.
    allow_wide_k opts into single-split nonpersistent v6e decode up to
    K=16384 and M=64. Pack wide weights with fused=False.
    layer_idx selects a layer from packed [L,Nt,Kt,Ktile,Ntile] weights
    and optional [L,N] scales. The grid addresses the bank directly.
    """
    indexed = layer_idx is not None
    if indexed:
        if (persistent or split_k != 1 or not isinstance(weight, PackedW8A8Weight)
                or weight.data.ndim != 5 or not weight.data.shape[0]):
            raise ValueError("layer_idx requires a nonpersistent single-split rank-5 packed bank")
        layers = weight.data.shape[0]
        idx = jnp.asarray(layer_idx)
        if idx.ndim or not jnp.issubdtype(idx.dtype, jnp.integer):
            raise ValueError("layer_idx must be an integer scalar")
        if isinstance(layer_idx, int) and not 0 <= layer_idx < layers:
            raise ValueError("layer_idx outside packed bank")
        idx = jnp.clip(idx, 0, layers-1).astype(jnp.int32)
        if weight_scale is not None:
            if weight_scale.shape != (layers, weight.n):
                raise ValueError("expected [L,N] weight scales")
            weight_scale = jnp.asarray(weight_scale)[idx]
    if persistent:
        if type(split_k) is not int or split_k != 1 or x_scale is not None or reuse_carrier is False:
            raise ValueError("persistent requires split_k=1, floating rows and carrier reuse")
        return _persistent_projection(x, weight, weight_scale, arch=arch, interpret=interpret,
                                      tile_m=tile_m, tile_n=tile_n, tile_k=tile_k,
                                      vmem_budget=vmem_budget, out_dtype=out_dtype, swiglu=False)
    m, k = x.shape
    packed = isinstance(weight, PackedW8A8Weight)
    if packed:
        n = weight.n
        if any(type(v) is not int for v in (weight.k, weight.split_k, weight.tile_n, weight.tile_k)):
            raise ValueError("invalid packed weight dimensions or split_k")
        if weight.arch != arch or weight.split_k != split_k or weight.k != k:
            raise ValueError("packed weight arch, split_k or K mismatch")
        if ((tile_n is not None and tile_n != weight.tile_n)
                or (tile_k is not None and tile_k != weight.tile_k)):
            raise ValueError("packed weight tile_n or tile_k mismatch")
        tile_n = weight.tile_n if tile_n is None else tile_n
        tile_k = weight.tile_k if tile_k is None else tile_k
    else:
        n, kw = weight.shape
        if k != kw or weight.dtype != jnp.int8:
            raise ValueError("invalid INT8 projection shape or dtype")
    fused = x.dtype != jnp.int8
    if fused and (not jnp.issubdtype(x.dtype, jnp.floating) or x_scale is not None
                  or weight_scale is None):
        raise ValueError("fused quantization needs floating rows <=8192 and weight scales only")
    if not fused and (x_scale is None) != (weight_scale is None):
        raise ValueError("signed codes need both scales or neither")
    scaled = weight_scale is not None
    if out_dtype != jnp.float32 and (not scaled or out_dtype != jnp.bfloat16):
        raise ValueError("expected FP32 or scaled BF16 output")
    if scaled and (weight_scale.shape != (n,) or not fused and x_scale.shape != (m,)):
        raise ValueError("expected one scale per input and weight row")
    compiler_options = {}
    rows, tn, tk = _resolve_tiles(m, n, k, fused, arch, tile_m, tile_n, tile_k, split_k,
                                  vmem_budget, scaled=scaled, compiler_options=compiler_options,
                                  allow_wide_k=allow_wide_k)
    nt, kt = _panel_grid(n, k, tn, tk, split_k)
    mp, npad, kp = m + (-m % rows), nt * tn, kt * tk
    if packed:
        shape = (nt, kt, tk, tn) if split_k == 1 else (nt, split_k, kt // split_k, tk, tn)
        if indexed:
            shape = (layers, *shape)
        w = weight.data
        if getattr(w, "dtype", None) != jnp.int8 or w.shape != shape:
            raise ValueError("packed weight data has invalid dtype or shape")
    else:
        w = _pack_panels(weight, nt, kt, tk, tn)
    if split_k > 1 and fused:
        x, x_scale = quantize_int8(x)
    a = jnp.pad(jnp.asarray(x, jnp.float32 if fused and split_k == 1 else jnp.int8),
                ((0, mp-m), (0, kp-k)))
    if split_k > 1:
        result = _split_dot(a, w, rows, split_k, interpret, compiler_options)[:m, :n]
        if scaled:
            sx = jnp.asarray(x_scale, jnp.float32)[:, None]
            sw = jnp.asarray(weight_scale, jnp.float32)
            return (result.astype(jnp.float32) * (sx * sw)).astype(out_dtype)
        return result
    operands = [a, w]
    specs = [
        pl.BlockSpec((rows, kp if fused else tk), lambda i, j, p, *_: (i, 0 if fused else p)),
        (pl.BlockSpec((None, None, None, tk, tn), lambda i, j, p, li: (li[0], j, p, 0, 0))
         if indexed else pl.BlockSpec((None, None, tk, tn), lambda i, j, p: (j, p, 0, 0))),
    ]
    scratch = [pltpu.VMEM((rows, tn), jnp.int32)]
    if scaled:
        sw = jnp.pad(jnp.asarray(weight_scale, jnp.float32), (0, npad-n))
        operands.append(jnp.broadcast_to(sw, (8, npad)))
        specs.append(pl.BlockSpec((8, tn), lambda i, j, p, *_: (0, j)))
        if fused:
            scratch.extend((pltpu.VMEM((rows, kp), jnp.int8), pltpu.VMEM((rows, 128), jnp.float32)))
        else:
            sx = jnp.pad(jnp.asarray(x_scale, jnp.float32), (0, mp-m))
            operands.append(jnp.broadcast_to(sx[:, None], (mp, 128)))
            specs.append(pl.BlockSpec((rows, 128), lambda i, j, p, *_: (i, 0)))

    # Order N as well as K under one M owner. The carrier survives all N
    # panels, while each output still has its own ordered K reduction.
    reuse = fused and nt > 1 and (arch == "v6e" and rows > 8 if reuse_carrier is None else reuse_carrier)

    def kernel(x_ref, w_ref, *refs):
        metadata = refs[:len(operands)-2]
        out, acc, *carrier = refs[len(operands)-2:]
        p = pl.program_id(2)

        @pl.when(p == 0)
        def init():
            acc[...] = jnp.zeros((rows, tn), jnp.int32)

        if fused:
            @pl.when((p == 0) & (pl.program_id(1) == 0) if reuse else p == 0)
            def quantize():
                codes, scales = quantize_int8(x_ref[...])
                carrier[0][...] = codes
                carrier[1][...] = jnp.broadcast_to(scales[:, None], (rows, 128))

        # The carrier read spans a complete, aligned MXU panel.
        lhs = carrier[0][:, pl.ds(p*tk, tk)] if fused else x_ref[...]
        acc[...] = acc[...] + _int_dot(lhs, w_ref[...])

        @pl.when(p == kt-1)
        def publish():
            if scaled:
                sx_ref = carrier[1] if fused else metadata[1]
                value = acc[...].astype(jnp.float32) * (sx_ref[...][:, :1] * metadata[0][...][:1, :])
                out[...] = value.astype(out_dtype)
            else:
                out[...] = acc[...]

    grid = dict(grid=(mp // rows, nt, kt), in_specs=tuple(specs), scratch_shapes=tuple(scratch),
                out_specs=pl.BlockSpec((rows, tn), lambda i, j, p, *_: (i, j)))
    args = operands
    if indexed:
        grid = dict(grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, **grid))
        args = (idx.reshape(1), *operands)
    result = pl.pallas_call(
        (lambda li, *refs: kernel(*refs)) if indexed else kernel, name="w8a8_dense", **grid,
        out_shape=jax.ShapeDtypeStruct((mp, npad), out_dtype if scaled else jnp.int32),
        interpret=interpret,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary" if reuse else "parallel", "arbitrary"),
            **compiler_options),
    )(*args)
    return result[:m, :n]


def hyper_connection_down_and_inject(x, down, inject, down_scale, *, arch="v6e", interpret=False):
    """Normalized flattened four-stream input to SiLU rank features and four gates."""
    packed = isinstance(down, PackedW8A8Weight)
    down_shape = (down.n, down.k) if packed else down.shape
    if down_shape != (256, x.shape[-1]) or inject.shape != (4, x.shape[-1]):
        raise ValueError("expected 256 down rows and four injection rows")
    x = jnp.asarray(x, jnp.float32) * .25
    rank = w8a8_dense(x, down, weight_scale=down_scale, arch=arch, interpret=interpret,
                      split_k=down.split_k if packed else 1)
    # Keep four FP32 VPU reductions off the 256-row MXU projection.
    logits = jnp.sum(x[:, None, :] * jnp.asarray(inject, jnp.float32)[None, :, :], axis=-1)
    return jax.nn.silu(rank), 2 * jax.nn.sigmoid(logits)


def _decode_stream(x, banks, layer_idx, *, tile_k: int | tuple[int, ...], scales=(), residual=None, norm=None,
                   q4_dot=None, integer=True, interpret=False, vmem_budget=None, guard_rounding=False,
                   rms_eps=1e-5, q4_extra_bytes=0, input_norm=None, dma_slots: int = 2):
    """One row owner streams one projection, a gated FFN, or O + residual + FFN.

    All weights use [L,Nt,Kt,panel_rows,Ntile]. One DMA queue spans K, N,
    and projection boundaries. Each layer reads its panels directly from HBM.
    """
    m, width = x.shape
    count = len(banks)
    tile_ks = (tile_k,) * count if type(tile_k) is int else tile_k
    if type(dma_slots) is not int or dma_slots not in (2, 3, 4, 5, 6):
        raise ValueError("dma_slots must be in 2..6")
    if (count not in (1, 2, 3) or not 0 < m <= 64 or not jnp.issubdtype(x.dtype, jnp.floating)
            or any(a.ndim != 5 for a in banks) or not isinstance(tile_ks, tuple) or len(tile_ks) != count):
        raise ValueError("expected aligned rank-5 decode banks and 1..64 floating rows")
    layers, _, _, _, tn = banks[0].shape
    prs = tuple(a.shape[3] for a in banks)
    max_pr = max(prs)
    homogeneous = all(pr == max_pr for pr in prs)
    if not layers or not tn or tn % 128:
        raise ValueError("invalid decode tile geometry")
    idx = jnp.asarray(layer_idx)
    if (idx.ndim or not jnp.issubdtype(idx.dtype, jnp.integer)
            or isinstance(layer_idx, int) and not 0 <= layer_idx < layers):
        raise ValueError("invalid decode layer_idx")
    idx = jnp.clip(idx, 0, layers-1).astype(jnp.int32).reshape(1)
    outputs = tuple(a.shape[1]*tn for a in banks)
    hidden = outputs[-2]//2 if count > 1 else 0
    inputs = (width,) if count == 1 else (width,)*(count-1) + (hidden,)
    # F=14336 cuts the middle N=4096 panel in half. Keep all seven
    # gate/up panels contiguous and split in VMEM after the projection.
    split_after = hidden % tn != 0
    mid_width = 2*hidden if split_after else hidden
    return_norm = count == 1 and (residual is not None or norm is not None)
    if (input_norm is not None and (count != 1 or return_norm or input_norm.shape != (width,))
            or rms_eps <= 0 or count > 1 and (outputs[-1] != width or hidden % 128)
            or count == 3 and (outputs[0] != width or getattr(residual, "shape", None) != x.shape
                               or getattr(norm, "shape", None) != (width,))
            or return_norm and (getattr(residual, "shape", None) != (m, outputs[0])
                                or getattr(norm, "shape", None) != (outputs[0],))
            or count == 2 and (residual is not None or norm is not None)):
        raise ValueError("incompatible FFN, residual or normalization layout")
    for a, k, n, tk_s, pr_s in zip(banks, inputs, outputs, tile_ks, prs):
        if (type(tk_s) is not int or tk_s <= 0 or tk_s % 128 or min(n, k) < 1 or k > 16384 or k % tk_s
                or pr_s <= 0 or pr_s % 8 or (q4_dot is None and pr_s != tk_s)
                or a.shape != (layers, n//tn, k//tk_s, pr_s, tn)
                or a.dtype != (jnp.int8 if q4_dot is None else jnp.uint32)):
            raise ValueError("incompatible decode bank tiles or dtype")
    if q4_dot is None and (len(scales) != count
                           or any(s.shape != (layers, n) for s, n in zip(scales, outputs))):
        raise ValueError("expected per-output [L,N] scales")
    rows = m + (-m % 8)
    largest = max(inputs)
    # Two compiler buffers for external rows and scales, the panel ring,
    # hidden, carrier, residual and live gate/up accumulators.
    panel_bytes = max_pr*tn*(1 if q4_dot is None else 4)
    live = (dma_slots*panel_bytes + q4_extra_bytes + 8*rows*(width + outputs[-1] + (width if count == 3 else 0))
            + 64*(sum(outputs) if scales else 0) + 64*width
            + rows*(4*mid_width + 2*largest + 4*width + 16*tn + 512))
    if return_norm:
        live += (16*rows + 64)*outputs[0]
    if guard_rounding:
        if count < 2 or q4_dot is not None:
            raise ValueError("rounding guard requires a W8A8 FFN")
        live += 2*rows*128*4
    check_memory_bounds(live, configured=48 << 20, reservation=vmem_budget)
    limit = min(48 << 20, max(16 << 20, live + (4 << 20)))
    offsets = [0]
    for bank in banks:
        offsets.append(offsets[-1] + bank.shape[1]*bank.shape[2])
    ahead = dma_slots - 1

    def kernel(li, src, *refs):
        weights = refs[:count]
        sw = refs[count:count+len(scales)]
        *io, buf, sem, carrier, intermediate, skip = refs[count+len(scales):]
        if guard_rounding:
            *extra, out, risk = io
        elif return_norm:
            *extra, out, normed = io
        else:
            *extra, out = io

        def copy(stage, j, p, slot):
            # Each stage is static, including lookahead across bank boundaries.
            dst = buf.at[slot] if homogeneous or prs[stage] == max_pr else buf.at[slot, pl.ds(0, prs[stage])]
            return pltpu.make_async_copy(weights[stage].at[li[0], j, p], dst, sem.at[slot])

        def slot(seq):
            return seq & (dma_slots-1) if dma_slots in (2, 4) else lax.rem(seq, jnp.int32(dma_slots))

        def start(stage, seq):
            nt, kt = banks[stage].shape[1:3]
            local = seq - offsets[stage]
            j = lax.div(local, jnp.int32(kt))
            if stage == count-2 and not split_after:
                # Gate and up panels alternate in consumption order.
                j = (j >> 1) + (j & 1)*(nt//2)
            copy(stage, j, lax.rem(local, jnp.int32(kt)), slot(seq)).start()

        for seq in range(min(ahead, offsets[-1])):
            stage = next(i for i in range(count) if seq < offsets[i+1])
            start(stage, jnp.int32(seq))

        def run(stage, activation, dest, gated=False):
            nt, kt = banks[stage].shape[1:3]
            tk_s = tile_ks[stage]
            k = inputs[stage]
            offset = offsets[stage]
            if integer:
                codes, factor = quantize_int8(activation)
                if guard_rounding and stage > 0:
                    # FP32 RMS/SiLU can differ by a few ULPs from XLA.
                    # Flag rows near an INT8 half step before errors can
                    # propagate through the remaining decoder layers.
                    code = codes.astype(jnp.float32)
                    error = jnp.abs(activation - code*factor[:, None])
                    margin = (1. + jnp.abs(code)) * (4. * 2.**-23)
                    close = error >= (.5-margin)*factor[:, None]
                    flag = jnp.max(close.astype(jnp.int32), axis=1, keepdims=True)
                    flag = jnp.broadcast_to(flag, (rows, 128))
                    risk[...] = flag if stage == 1 else jnp.maximum(flag, risk[...])
            else:
                codes = activation.astype(jnp.bfloat16)
            carrier[:, :k] = codes

            def project(j, order):
                def step(p, acc):
                    seq = offset + order*kt + p
                    current = slot(seq)
                    future = seq + ahead
                    # The next free slot precedes current in the ring. A
                    # short projection may fit entirely in the lookahead.
                    for target in range(stage, count):
                        lo, hi = offsets[target:target+2]
                        if lo >= offsets[stage+1] + ahead:
                            break

                        @pl.when((future >= lo) & (future < hi))
                        def prefetch():
                            start(target, future)

                    copy(stage, j, p, current).wait()
                    lhs = carrier[:, pl.ds(p*tk_s, tk_s)]
                    if q4_dot is not None:
                        return q4_dot(lhs, buf, current, tk_s, acc)
                    rhs = buf[current] if homogeneous else buf[current, :tk_s, :]
                    return acc + _int_dot(lhs, rhs)

                dtype = jnp.int32 if q4_dot is None else jnp.float32
                acc = lax.fori_loop(0, kt, step, jnp.zeros((rows, tn), dtype))
                if q4_dot is not None:
                    return acc * factor[:, None] if integer else acc
                scale = sw[stage][:, pl.ds(j*tn, tn)][:1, :]
                return acc.astype(jnp.float32) * (factor[:, None] * scale)

            def emit(j, _):
                if gated:
                    gate = project(j, j*2)
                    up = project(j+nt//2, j*2+1)
                    value = jax.nn.silu(gate)*up
                else:
                    value = project(j, j)
                dest[:, pl.ds(j*tn, tn)] = value

            lax.fori_loop(0, nt//2 if gated else nt, emit, None)

        a = src[...]
        if input_norm is not None:
            a = a * lax.rsqrt(jnp.mean(a*a, axis=1, keepdims=True) + rms_eps) * extra[0][:1, :]
        if count == 3 or return_norm:
            if return_norm:
                skip = out
            run(0, a, skip)
            a = skip[...] + extra[0][...]
            skip[...] = a
            a = a * lax.rsqrt(jnp.mean(a*a, axis=1, keepdims=True) + rms_eps) * extra[1][:1, :]
            if return_norm:
                normed[...] = a
                return
        if count > 1:
            run(count-2, a, intermediate, gated=not split_after)
            if split_after:
                a = jax.nn.silu(intermediate[:, :hidden])*intermediate[:, hidden:]
            else:
                a = intermediate[...]
        run(count-1, a, out)
        if count == 3:
            out[...] = skip[...] + out[...]

    def padded(a):
        return jnp.pad(a.astype(jnp.float32), ((0, rows-m), (0, 0)))

    def whole(shape):
        return pl.BlockSpec(shape, lambda *_: (0, 0))

    metadata = tuple(jnp.broadcast_to(s[idx[0]].astype(jnp.float32), (8, n))
                     for s, n in zip(scales, outputs))
    if input_norm is not None:
        metadata += (jnp.broadcast_to(input_norm.astype(jnp.float32), (8, width)),)
    if count == 3 or return_norm:
        metadata += (padded(residual), jnp.broadcast_to(norm.astype(jnp.float32), (8, outputs[0])))
    shape = (rows, outputs[-1])
    out_spec = whole(shape)
    out_shape = jax.ShapeDtypeStruct(shape, jnp.float32)
    if return_norm:
        out_spec = (out_spec, out_spec)
        out_shape = (out_shape, out_shape)
    if guard_rounding:
        out_spec = (out_spec, whole((rows, 128)))
        out_shape = (out_shape, jax.ShapeDtypeStruct((rows, 128), jnp.int32))
    vmem = pltpu.VMEM
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, grid=(1,),
        in_specs=(whole((rows, width)),) + (pl.BlockSpec(memory_space=pl.ANY),)*count
                 + tuple(whole(a.shape) for a in metadata),
        out_specs=out_spec,
        scratch_shapes=(vmem((dma_slots, max_pr, tn), banks[0].dtype), pltpu.SemaphoreType.DMA((dma_slots,)),
                        vmem((rows, largest), jnp.int8 if integer else jnp.bfloat16),
                        vmem((rows, mid_width or 128), jnp.float32),
                        vmem((rows, width if count == 3 else 128), jnp.float32)))
    result = pl.pallas_call(
        kernel, grid_spec=grid, out_shape=out_shape,
        name=("q4" if q4_dot else "w8a8") + f"_stream_{count}", interpret=interpret,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=limit),
    )(idx, padded(x), *banks, *metadata)
    if guard_rounding:
        return result[0][:m], jnp.any(result[1][:m, 0] != 0)
    if return_norm:
        return result[0][:m], result[1][:m]
    return result[:m]


def w8a8_fused_decode(x, projections, layer_idx, *, residual=None, norm=None,
                      interpret=False, vmem_budget=None, guard_rounding=False, rms_eps=1e-5):
    """Stream (packed bank, scale bank) pairs for [O,] gate_up + down or QKV.

    The three-projection form returns the final residual. All other forms
    return the final projection. guard_rounding replays the projections
    with external RMS and SiLU when a carrier is near a rounding tie.
    This is a heuristic. Validate the full decoder against the scan.
    """
    weights, scales = zip(*projections)
    tk = weights[0].tile_k
    if any(w.arch != "v6e" or w.split_k != 1 or w.tile_k != tk or w.data.ndim != 5
           or (w.n, w.k) != (w.data.shape[1]*w.tile_n, w.data.shape[2]*tk)
           or w.tile_n != w.data.shape[-1] for w in weights):
        raise ValueError("expected aligned v6e rank-5 single-split weights")
    result = _decode_stream(x, tuple(w.data for w in weights), layer_idx, tile_k=tk,
                            scales=scales, residual=residual, norm=norm, interpret=interpret,
                            vmem_budget=vmem_budget, guard_rounding=guard_rounding, rms_eps=rms_eps)
    if not guard_rounding:
        return result

    def replay(_):
        def project(a, i):
            return _decode_stream(a, (weights[i].data,), layer_idx, tile_k=tk, scales=(scales[i],),
                                  interpret=interpret, vmem_budget=vmem_budget)

        a = x
        if residual is not None:
            skip = residual + project(a, 0)
            a = skip*lax.rsqrt(jnp.mean(skip*skip, axis=-1, keepdims=True)+rms_eps)*norm
        g, u = jnp.split(project(a, -2), 2, axis=-1)
        down = project(jax.nn.silu(g)*u, -1)
        return down if residual is None else skip + down

    value, risky = result
    return lax.cond(risky, replay, lambda _: value, None)
