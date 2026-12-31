"""Single-token Q4 decoder stacks. Inputs and outputs are residual streams.

Weights are indexed in HBM. Donate the final cache argument to a jitted
decode loop to keep the one-token writes in place. No embedding or LM head.
"""
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ...lower.tpu_schedule import packed_panel_rows
from .kernels.flash_attn_fp8_kv import PIPELINED_DECODE, encode_fp8, flash_attn_fp8_kv, flash_attn_fp8_kv_decode
from .kernels.primitives import swar_e4m3fn_decode_jax
from .kernels.ragged_gmm_moe import PackedTpuMoeWeights, q4_fused_decode, ragged_gmm_moe
from .train_emit import _rotary


@dataclass(frozen=True)
class DecodeSpec:
    layers: int
    d_model: int
    n_heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    theta: float
    eps: float
    qk_norm: bool
    experts: int = 0
    top_k: int = 0

    @property
    def projections(self):
        d, width = self.d_model, self.n_heads * self.head_dim
        attention = ((width + 2*self.kv_heads*self.head_dim, d), (d, width))
        return attention if self.experts else (*attention, (2*self.intermediate, d), (d, self.intermediate))

    @property
    def norm_widths(self):
        return (self.d_model,)*2 + (self.head_dim,)*(2 if self.qk_norm else 0)

    def storage(self, batch, context, *, fp8=False):
        """Logical panel bytes including metadata padding, BF16 router and FP32 norms."""
        d, f, e = self.d_model, self.intermediate, self.experts
        expert = 4*(packed_panel_rows("q4_g64", d)*2*f + packed_panel_rows("q4_g64", f)*d)
        dense = sum(4*n*packed_panel_rows("q4_g64", k) for n, k in self.projections)
        fixed = dense + 2*d*e + 4*sum(self.norm_widths)
        kv = 2*batch*self.kv_heads*context*self.head_dim*(1 if fp8 else 2)
        scales = 2*batch*self.kv_heads*4 if fp8 else 0
        return dict(weight_bytes=self.layers*(fixed + expert*e), fixed_bytes_per_layer=fixed,
                    expert_panel_bytes=expert if e else 0, kv_bytes_per_layer=kv,
                    kv_bytes_total=self.layers*kv, kv_scale_bytes=self.layers*scales,
                    resident_bytes=self.layers*(fixed + expert*e + kv + scales))


LLAMA3_8B = DecodeSpec(32, 4096, 32, 8, 128, 14336, 500_000., 1e-5, False)
QWEN3_8B = DecodeSpec(36, 4096, 32, 8, 128, 12288, 1_000_000., 1e-6, True)
QWEN3_30B_A3B = DecodeSpec(48, 2048, 32, 4, 128, 768, 1_000_000., 1e-6, True, 128, 8)


class DecodeWeights(NamedTuple):
    norms: tuple
    projections: tuple
    router: object = None
    experts: PackedTpuMoeWeights | None = None


def rms_norm(x, weight, eps=1e-6):
    x = x.astype(jnp.float32)
    return x * lax.rsqrt(jnp.mean(x*x, axis=-1, keepdims=True) + eps) * weight


def route_top_k(x, router, top_k, *, logits_first=False):
    logits = jnp.matmul(x, router.T, preferred_element_type=jnp.float32)
    if logits_first:
        scores, ids = lax.top_k(logits, top_k)
        return ids, jax.nn.softmax(scores, axis=-1)
    scores, ids = lax.top_k(jax.nn.softmax(logits, axis=-1), top_k)
    return ids, scores / scores.sum(axis=-1, keepdims=True)


def rope_token(x, pos, spec, qk):
    b, d, kv = len(x), spec.head_dim, spec.kv_heads
    q, k, v = jnp.split(x, (spec.n_heads*d, (spec.n_heads+kv)*d), axis=-1)

    def rotate(a, j):
        a = a.reshape(b, -1, d)
        if spec.qk_norm:
            a = rms_norm(a, qk[j], spec.eps)
        return _rotary(a, jnp.asarray(pos), d, theta=spec.theta)

    return rotate(q, 0).reshape(b, kv, -1, d), jnp.stack((rotate(k, 1), v.reshape(b, kv, d)))


def append_kv(cache, layer, pos, pair, scales=None):
    """Use calibrated scales for the current block. Never requantize prior tokens."""
    if scales is not None:
        blocks, length = scales.shape[-2], cache.shape[-2]
        if length % blocks:
            raise ValueError("append requires equal-size scale blocks")
        scale = lax.dynamic_index_in_dim(scales, pos // (length//blocks), -2, keepdims=False)
        pair = encode_fp8(pair, scale, as_bytes=cache.dtype == jnp.uint8)
    elif cache.dtype in (jnp.float8_e4m3fn, jnp.uint8):
        raise ValueError("quantized append requires calibrated scales")
    token = pair.astype(cache.dtype)[None, :, :, :, None, :]
    return lax.dynamic_update_slice(cache, token, (layer, 0, 0, 0, pos, 0))


def decode_attention(q, kv, pos, scales=None, *, backend="xla", interpret=False,
                     tile_kv=512, layer_idx=None):
    """[B,KV,G,D] GQA with a shared scalar position and inclusive causal prefix."""
    b, h, g, d = q.shape
    length = kv.shape[-2]
    if backend in ("pallas_decode", "pallas_decode_fp8_dot", *PIPELINED_DECODE):
        k, v = (kv, None) if layer_idx is not None else kv
        ks, vs = (None, None) if scales is None else scales
        return flash_attn_fp8_kv_decode(
            q, k, v, pos, k_scale=ks, v_scale=vs, layer_idx=layer_idx, tile_kv=tile_kv,
            backend=backend if backend in PIPELINED_DECODE else "pallas_decode",
            fp8_dot=backend.endswith("fp8_dot"), interpret=interpret).reshape(b, -1)
    folded_chunk = backend == "xla_folded_pmask_chunked"
    if layer_idx is not None and not folded_chunk:
        kv = kv[layer_idx]
    if backend == "pallas":
        mask = jnp.broadcast_to(jnp.arange(length) <= pos, (b, 1, length))
        ks, vs = (None, None) if scales is None else scales
        return flash_attn_fp8_kv(q.reshape(b, 1, h*g, d), *kv, mask, kv_heads_first=True,
                                 k_scale=ks, v_scale=vs, fast=True, tile_kv=512,
                                 interpret=interpret).reshape(b, -1)
    if backend not in ("xla", "chunked", "xla_folded_bf16", "xla_folded_pmask", "xla_bf16_scores",
                       "xla_fp8_dot", "xla_fp8_dot_pmask", "xla_folded_pmask_exp2",
                       "xla_folded_pmask_chunked", "xla_dequant_ref"):
        raise ValueError("unknown decode attention backend")
    blocks = 1 if scales is None else scales.shape[-2]
    if length % blocks:
        raise ValueError("XLA decode requires equal-size scale blocks")
    width = length // blocks
    tile = tile_kv if (backend == "chunked" or folded_chunk) and width % tile_kv == 0 else width
    bf = jnp.bfloat16
    opts = dict(precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)
    complete = isinstance(pos, int) and pos == length-1
    if backend == "xla_dequant_ref":
        # Independent full-stack oracle. The caller appends the quantized
        # token before dequantization, just as for the timed FP8 candidates.
        from .kernels.flash_attn_fp8_kv import dequantize_fp8_kv
        key, value = (dequantize_fp8_kv(a, scale) for a, scale in zip(kv, scales))
        precision = lax.Precision.HIGHEST
        live = jnp.arange(length) <= pos
        logits = jnp.matmul(q.astype(jnp.float32), key.swapaxes(-1, -2), precision=precision) * d**-.5
        p = jax.nn.softmax(jnp.where(live, logits, -jnp.inf), axis=-1)
        out = jnp.matmul(jnp.where(live, p, 0.), jnp.where(live[:, None], value, 0.), precision=precision)
        return out.reshape(b, -1)
    if backend.startswith("xla_") and not folded_chunk:
        if blocks != 1 or scales is None:
            raise ValueError("folded XLA decode requires per-head scales")
        ks, vs = scales
        base2 = backend in ("xla_fp8_dot_pmask", "xla_folded_pmask_exp2")
        query = q.astype(jnp.float32) * (ks * (d**-.5 * (1.4426950408889634 if base2 else 1.)))
        native = backend in ("xla_fp8_dot", "xla_fp8_dot_pmask")
        if native:
            if kv.dtype == jnp.uint8 and base2:
                kv = lax.bitcast_convert_type(kv, jnp.float8_e4m3fn)
            if kv.dtype != jnp.float8_e4m3fn:
                raise ValueError("native FP8 dots require E4M3FN")
            unit = jnp.maximum(jnp.abs(query).max(-1, keepdims=True), 1.e-12) / 448.
            query = encode_fp8(query, unit)
            key, val = kv
        else:
            query = query.astype(bf)
            key, val = (a.astype(bf) if a.dtype != jnp.uint8 else swar_e4m3fn_decode_jax(a).astype(bf)
                        for a in kv)
        batch = ((0, 1), (0, 1))
        logits = lax.dot_general(query, key, (((3,), (3,)), batch), **opts)
        if native:
            logits = logits * unit
        if backend == "xla_bf16_scores":
            logits = logits.astype(bf)
        live = jnp.arange(length) <= pos
        logits = jnp.where(live, logits, -jnp.inf)
        # A zero probability alone cannot mask a NaN. Skip rewriting V
        # entirely for a known full cache, sanitize only NaNs otherwise.
        pmask = "pmask" in backend
        if not pmask:
            val = jnp.where(live[:, None], val, jnp.zeros_like(val))
        elif not complete:
            val = jnp.where(live[:, None], val, jnp.zeros_like(val))
        if base2:
            p = jnp.where(live, jnp.exp2(logits-logits.max(-1, keepdims=True)), 0.)
            gain = 448. if native else 1.
            vs = vs / (gain*jnp.maximum(p.sum(-1, keepdims=True), 1.))
            p = (gain*p).astype(query.dtype)
        elif native:
            p = jnp.exp(logits-logits.max(-1, keepdims=True))
            vs = vs / (448.*p.sum(-1, keepdims=True))
            p = (448.*p).astype(jnp.float8_e4m3fn)
        else:
            p = jax.nn.softmax(logits, -1).astype(bf)
            if pmask:
                p = jnp.where(live, p, 0)
        return (lax.dot_general(p, val, (((3,), (2,)), batch), **opts)*vs).reshape(b, -1)

    def load(plane):
        if plane.dtype == jnp.uint8:
            plane = swar_e4m3fn_decode_jax(plane)
        return plane.astype(bf)

    if folded_chunk:
        if blocks != 1 or scales is None:
            raise ValueError("folded XLA decode requires per-head scales")
        q = (q.astype(jnp.float32) * (scales[0] * d**-.5)).astype(bf)

    def scores(i):
        offset = i*tile
        if folded_chunk and layer_idx is not None:
            block = lax.dynamic_slice(kv, (layer_idx, 0, 0, 0, offset, 0), (1, 2, b, h, tile, d))[0]
        else:
            block = lax.dynamic_slice_in_dim(kv, offset, tile, axis=-2)
        ks, vs = (1., 1.) if scales is None or folded_chunk else lax.dynamic_slice_in_dim(
            scales, offset // width, 1, axis=-2)
        s = jnp.einsum("bhgd,bhtd->bhgt", q.astype(bf), load(block[0]), **opts)
        live = offset + jnp.arange(tile) <= pos
        return jnp.where(live, s if folded_chunk else s * (ks * d**-.5), -jnp.inf), load(block[1]), vs, live

    def contract(p, v, vs, live):
        if not folded_chunk or not complete:
            v = jnp.where(live[:, None], v, 0)
        if folded_chunk:
            p = jnp.where(live, p, 0.)
        return jnp.einsum("bhgt,bhtd->bhgd", p.astype(bf), v, **opts) * vs

    if tile == length and not folded_chunk:
        s, v, vs, live = scores(0)
        return contract(jax.nn.softmax(s, -1), v, vs, live).reshape(b, -1)

    def visit(i, state):
        peak, mass, acc = state
        s, v, vs, live = scores(i)
        origin = jnp.maximum(peak, s.max(axis=-1, keepdims=True))
        if folded_chunk:
            origin = jnp.where(origin == -jnp.inf, 0., origin)
        factor = jnp.exp(peak - origin)
        p = jnp.exp(s - origin)
        return origin, mass*factor + p.sum(-1, keepdims=True), acc*factor + contract(p, v, vs, live)

    zeros = jnp.zeros((b, h, g, 1), jnp.float32)
    _, mass, acc = lax.fori_loop(0, length//tile, visit,
                                 (zeros - jnp.inf, zeros, jnp.zeros(q.shape, jnp.float32)))
    if folded_chunk:
        return (acc * (scales[1]/jnp.maximum(mass, 1.))).reshape(b, -1)
    return (acc/mass).reshape(b, -1)


def make_decode(spec, mode, *, backend="xla", tile_kv=512, fusion=3, k_chunk=256, interpret=False,
                trace=False, mxu_prefix=0, expert_mode=None, uniform_symmetric_scale=None,
                compact_routes=False, expert_chunk=128, fuse_qkv_norm=False):
    """Build a stack over layer-major banks, with one carried [L,2,B,KV,S,D] cache.

    The optional trace returns per-layer residuals and selected expert IDs for
    accuracy and active-panel traffic accounting outside the timed execution.
    With trace="routes" only the final residual and route IDs are returned.
    """
    layout = "byte_pair" if mode.startswith("w4a8") else "bf16_pair"
    if mode in ("w4a16_mxu_pipelined", "w4a8_int8_fast_pipelined"):
        layout = "legacy"
    if fusion not in (0, 2, 3) or mxu_prefix and layout != "bf16_pair":
        raise ValueError("invalid decode fusion or prefix")

    def decode(x, weights, pos, scales, cache, *, first_layer=0):
        # For contexts larger than HBM, the caller may stage consecutive
        # cache segments and feed each residual to the next segment.
        if cache.shape[0] > spec.layers or weights.projections[0].shape[0] != spec.layers:
            raise ValueError("inconsistent layer count")
        if isinstance(first_layer, int) and not 0 <= first_layer <= spec.layers - cache.shape[0]:
            raise ValueError("invalid cache segment")
        if spec.experts and (weights.experts is None or weights.experts.q4_layout != layout):
            raise ValueError("expert panels do not match decode layout")
        if (scales is None) != (cache.dtype == jnp.bfloat16):
            raise ValueError("expected BF16 cache or scaled E4M3FN cache")
        if scales is not None and (cache.dtype not in (jnp.float8_e4m3fn, jnp.uint8)
                                   or scales.shape[:-2] != cache.shape[:-2] or scales.shape[-1] != 1):
            raise ValueError("invalid scaled E4M3FN cache")

        def layer(local, state, variant, fuse):
            i = first_layer + local
            x, cache = state
            n1, n2, *qk = (n[i] for n in weights.norms)
            banks = weights.projections

            def stream(a, panels, **kwargs):
                return q4_fused_decode(a, panels, i, mode=variant, q4_layout=layout,
                                       tile_k=a.shape[-1]//panels[0].shape[2], k_chunk=k_chunk,
                                       uniform_symmetric_scale=uniform_symmetric_scale,
                                       rms_eps=spec.eps, interpret=interpret, **kwargs)

            qkv = (stream(x, banks[:1], input_norm=n1) if fuse_qkv_norm else
                   stream(rms_norm(x, n1, spec.eps), banks[:1]))
            q, pair = rope_token(qkv, pos, spec, qk)
            scale = None if scales is None else scales[local]
            cache = append_kv(cache, local, pos, pair, scale)
            a = decode_attention(q, cache, pos, scale, backend=backend, interpret=interpret,
                                 tile_kv=tile_kv, layer_idx=local)
            ids = None
            if not spec.experts and fuse == 3:
                x = stream(a, banks[1:], residual=x, norm=n2)
            else:
                x = x + stream(a, banks[1:2])
                y = rms_norm(x, n2, spec.eps)
                if spec.experts:
                    ids, probs = route_top_k(y, weights.router[i], spec.top_k, logits_first=compact_routes)
                    x = x + ragged_gmm_moe(y, weights.experts, ids, probs, layer_idx=i,
                                           compact_routes=compact_routes, k_chunk=expert_chunk,
                                           q4_decode=expert_mode or variant, interpret=interpret)
                elif fuse == 2:
                    x = x + stream(y, banks[2:])
                else:
                    gate, up = jnp.split(stream(y, banks[2:3]), 2, axis=-1)
                    x = x + stream(jax.nn.silu(gate)*up, banks[3:])
            if trace == "routes":
                return (x, cache), ids
            return (x, cache), (x, ids) if trace else None

        def step(state, i):
            if mxu_prefix:
                return lax.cond(first_layer+i < mxu_prefix, lambda: layer(i, state, "w4a16_mxu_pair", 0),
                                lambda: layer(i, state, mode, fusion))
            return layer(i, state, mode, fusion)

        result, history = lax.scan(step, (x, cache), jnp.arange(cache.shape[0], dtype=jnp.int32))
        if trace == "routes":
            return (result[0], history), result[1]
        return (history, result[1]) if trace else result

    return decode
