"""Standalone Tier-0 epilogue kernels and host-side numerical references."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from textwrap import indent

import numpy as np

from ..core_ir.quality_epilogue import (
    MAX_RES_FP32_CHUNK, MAX_RES_FP32_SCRATCH_BYTES, PrecisionContract, RISK_GATE_MASKS,
    RISK_GATE_MODES, R1TopKEpilogueSpec,
)
from ..quality_uplift import EpilogueAttrs, expand_paired_scales, kv_fwht_b64
from ..rope import RoPESpec
from ..weight_bundle import decode_bf16
from .common import BACKEND_TARGETS, EmittedKernel, TargetSpec, _target


_ALIASES = {"metal": "msl", "metal4": "msl", "tpu_pallas": "pallas"}
_HEADERS = {
    "cuda": """#if !defined(__CUDACC_RTC__)
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#endif
#include <cuda_fp16.h>
#include <cuda_bf16.h>
__device__ __forceinline__ float selkie_bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 selkie_f32_to_bf16(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float selkie_f16_to_f32(__half x) { return __half2float(x); }""",
    "hip": """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <math.h>
#include <stdint.h>
__device__ __forceinline__ float selkie_bf16_to_f32(hip_bfloat16 x) { return static_cast<float>(x); }
__device__ __forceinline__ hip_bfloat16 selkie_f32_to_bf16(float x) { return hip_bfloat16(x); }
__device__ __forceinline__ float selkie_f16_to_f32(__half x) { return __half2float(x); }""",
    "msl": """// MTLLanguageVersion4_1 MTLMathModeSafe
#include <metal_stdlib>
using namespace metal;
inline float selkie_bf16_to_f32(bfloat x) { return float(x); }
inline bfloat selkie_f32_to_bf16(float x) { return bfloat(x); }
inline float selkie_f16_to_f32(half x) { return float(x); }""",
    "pallas": """import jax
import jax.numpy as jnp
from jax import ShapeDtypeStruct
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu""",
}
_BF16 = {"cuda": "__nv_bfloat16", "hip": "hip_bfloat16", "msl": "bfloat"}
_U64 = {"cuda": "unsigned long long", "hip": "unsigned long long", "msl": "ulong"}


def _resolve(target) -> TargetSpec:
    if isinstance(target, str) and target in _ALIASES:
        return BACKEND_TARGETS[_ALIASES[target]]
    if not isinstance(target, (TargetSpec, str)):
        raise ValueError("expected a TargetSpec or target name")
    return _target(target)


def _scratch(chunk_size, hidden_dim):
    if type(chunk_size) is not int or not 1 <= chunk_size <= MAX_RES_FP32_CHUNK:
        raise ValueError("chunk_size must be in [1, 2048]")
    size = PrecisionContract(hidden_dim=hidden_dim).scratch_bytes(chunk_size)
    if size > MAX_RES_FP32_SCRATCH_BYTES:
        raise ValueError("FP32 residual scratch exceeds 32 MiB")
    return size


def _pallas_align(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _kernel(backend, name, args, body):
    """Emit a linear grid with explicit Metal buffer bindings and portable scalar types."""
    if backend == "msl":
        params = []
        for i, arg in enumerate(args):
            decl = "device " + arg if "*" in arg else "constant " + arg.replace("unsigned int ", "unsigned int& ")
            params.append(f"{decl} [[buffer({i})]]")
        params.append("unsigned int i [[thread_position_in_grid]]")
        signature = "kernel void"
    else:
        signature = 'extern "C" __global__ void'
        params = args
        body = "const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n" + body
    arguments = ",\n    ".join(params)
    return f"{signature} {name}(\n    {arguments}) {{\n{indent(body, '    ')}\n}}\n"


def emit_chunked_fp32_residual(target, *, chunk_size=2048, hidden_dim=4096) -> str:
    """Run once per layer on one chunk. Only the branch crosses the BF16 fence."""
    size = _scratch(chunk_size, hidden_dim)
    backend = _resolve(target).backend
    if backend == "pallas":
        return f"""# One row tile of a <= {chunk_size} x {hidden_dim} chunk, scratch_bytes={size}.
def chunked_fp32_residual(master_ref, delta_ref, updated_ref, branch_ref):
    if master_ref.shape[-1] != {hidden_dim} or master_ref.shape[0] > {chunk_size}:
        raise ValueError("invalid residual tile")
    updated = master_ref[...].astype(jnp.float32) + delta_ref[...].astype(jnp.float32)
    updated_ref[...] = updated
    branch_ref[...] = updated.astype(jnp.bfloat16)
"""
    bf = _BF16[backend]
    u64 = _U64[backend]
    return _kernel(backend, "chunked_fp32_residual",
                   ("float* master", "const float* delta", f"{bf}* branch", "unsigned int tokens"),
                   f"""// One chunk per launch, scratch_bytes={size}.
if (tokens > {chunk_size}u || static_cast<{u64}>(i) >= static_cast<{u64}>(tokens) * {hidden_dim}ull) return;
const float updated = master[i] + delta[i];
master[i] = updated;
branch[i] = selkie_f32_to_bf16(updated);""")


def _dyadic(backend, spec, query):
    name = "q_rope_dyadic_scale" if query else "k_pack_paired_dyadic_div"
    half = spec.rotary_dim // 2
    sign = "" if query else "-"
    layout = spec.layout
    # Precompute integer exponents once from the manifest's dyadic FP16 scales.
    note = f"{layout} paired 2^k, 0-ULP for normal BF16. FlashAttention inner loop unchanged (0 VGPR)."
    if backend == "pallas":
        pad_d = _pallas_align(spec.head_dim, 128)
        expand = ("jnp.concatenate((power, power), axis=-1)" if layout == "neox"
                  else "jnp.repeat(power, 2, axis=-1)")
        result = ("scaled" if spec.rotary_dim == spec.head_dim else
                  f"jnp.concatenate((scaled, values[..., {spec.rotary_dim}:]), axis=-1)")
        # Preserve BF16 subnormals (e.g. 0x0040) identically without FTZ via integer exponent ops.
        return f"""# {note}
# TPU BlockSpec note: align tile shape to (8, {pad_d}); map each head tile to its KV exponent tile.
def {name}(head_ref, power_ref, result_ref):
    def bf16_ldexp_exact(u16, p):
        exp = ((u16 >> 7) & 255).astype(jnp.int32)
        mant = (u16 & 127).astype(jnp.int32)
        zero = (exp == 0) & (mant == 0)
        sub = (exp == 0) & ~zero
        sig_s = mant
        sh = jnp.zeros_like(sig_s)
        for _ in range(7):
            small = sub & (sig_s < 128)
            sig_s = jnp.where(small, sig_s << 1, sig_s)
            sh = jnp.where(small, sh + 1, sh)
        exp = jnp.where(sub, 1 - sh, exp) + p
        mant = jnp.where(sub, sig_s - 128, mant)
        mag = (exp << 7) | mant
        tiny = (exp <= 0) & ~zero
        shift = jnp.clip(1 - exp, 1, 30)
        sig = 128 + mant
        bias = (1 << (shift - 1)) - 1 + ((sig >> shift) & 1)
        mag = jnp.where(tiny, (sig + bias) >> shift, mag)
        mag = jnp.where(zero, 0, mag)
        return (u16 & jnp.uint16(0x8000)) | mag.astype(jnp.uint16)
    power = power_ref[...].astype(jnp.int32)
    paired = {expand}
    bits = head_ref[...].astype(jnp.bfloat16).view(jnp.uint16)
    scaled = bf16_ldexp_exact(bits[..., :{spec.rotary_dim}], {sign}paired)
    out = scaled if {spec.rotary_dim == spec.head_dim} else jnp.concatenate((scaled, bits[..., {spec.rotary_dim}:]), axis=-1)
    result_ref[...] = out.view(jnp.bfloat16)
"""
    bf = _BF16[backend]
    u64 = _U64[backend]
    ldexp = "ldexp" if backend == "msl" else "ldexpf"
    first, offset = ("j", half) if layout == "neox" else ("2u * j", 1)
    args = (f"{bf}* heads", "const int* powers", "unsigned int rows", "unsigned int kv_heads")
    if query:
        args += ("unsigned int queries_per_kv",)
    kv = "(row / queries_per_kv) % kv_heads" if query else "row % kv_heads"
    return _kernel(backend, name, args, f"""// {note}
const unsigned int row = i / {half}u, j = i % {half}u;
if (row >= rows) return;
const unsigned int kv = {kv};
const int exponent = powers[static_cast<{u64}>(kv) * {half}ull + j];
const {u64} a = static_cast<{u64}>(row) * {spec.head_dim}ull + {first}, b = a + {offset}ull;
heads[a] = selkie_f32_to_bf16({ldexp}(selkie_bf16_to_f32(heads[a]), {sign}exponent));
heads[b] = selkie_f32_to_bf16({ldexp}(selkie_bf16_to_f32(heads[b]), {sign}exponent));""")


def emit_q_rope_dyadic_scale(target, *, head_dim=128, rotary_dim=128, layout="neox") -> str:
    return _dyadic(_resolve(target).backend, RoPESpec(layout, head_dim, rotary_dim), True)


def emit_k_pack_epilogue(target, *, op="paired_dyadic_div", head_dim=128, rotary_dim=128,
                         layout="neox") -> str:
    backend = _resolve(target).backend
    if op == "paired_dyadic_div":
        return _dyadic(backend, RoPESpec(layout, head_dim, rotary_dim), False)
    if op != "fwht_b64":
        raise ValueError(f"invalid K-pack op {op!r}")
    return _fwht_b64(backend, "k_pack_fwht_b64", head_dim)


def _fwht_b64(backend, name, head_dim):
    if type(head_dim) is not int or head_dim <= 0 or head_dim % 64:
        raise ValueError("fwht_b64 requires head_dim divisible by 64")
    if backend == "pallas":
        return f"""# Register-local FWHT outside FlashAttention. Pre-scale alternate stages (0.125 total).
def {name}(head_ref, result_ref):
    v = head_ref[...].astype(jnp.float32)
    for stride in (1, 2, 4, 8, 16, 32):
        blocks = v.reshape((-1, 2, stride))
        a, b = blocks[:, 0, :], blocks[:, 1, :]
        if stride in (1, 4, 16):
            a, b = a * jnp.float32(0.5), b * jnp.float32(0.5)
        v = jnp.stack((a + b, a - b), axis=1).reshape(v.shape)
    result_ref[...] = v.astype(result_ref.dtype)
"""
    u64 = _U64[backend]
    return _kernel(backend, name, ("float* heads", "unsigned int rows"),
                   f"""// Register-local FWHT, outside the FlashAttention inner loop.
const {u64} base = static_cast<{u64}>(i) * 64ull;
if (static_cast<{u64}>(i) >= static_cast<{u64}>(rows) * {head_dim // 64}ull) return;
float v[64];
#pragma unroll
for (int j = 0; j < 64; ++j) v[j] = heads[base + j];
// Butterfly strides 1, 2, 4, 8, 16, 32 with pre-scaling on alternate stages (0.125f total).
#pragma unroll
for (int stride = 1; stride <= 32; stride *= 2) {{
    const float scale = (stride == 1 || stride == 4 || stride == 16) ? 0.5f : 1.0f;
    #pragma unroll
    for (int j = 0; j < 64; ++j) {{
        if ((j & stride) == 0) {{
            const float a = scale * v[j], b = scale * v[j + stride];
            v[j] = a + b;
            v[j + stride] = a - b;
        }}
    }}
}}
#pragma unroll
for (int j = 0; j < 64; ++j) heads[base + j] = v[j];""")


def _r1_pallas_vmem_bytes(top_k: int, hidden_dim: int, group_size: int) -> tuple[int, int]:
    """Tile the K candidate dimension so huge K stays within TPU VMEM limits."""
    k_tile = min(top_k, 64)
    k_pad = _pallas_align(k_tile, 8)
    d_pad = _pallas_align(hidden_dim, 128)
    groups_pad = _pallas_align(hidden_dim // group_size, 128)
    # x [8, d_pad] f32 + w [k_pad, d_pad] i8 (dequant f32 tile) + scales [k_pad, groups_pad] f16 + out
    bytes_used = (8 * d_pad * 4) + (k_pad * d_pad * 5) + (k_pad * groups_pad * 4) + (k_pad * 4)
    return k_tile, bytes_used


def _kernel_2d(backend, name, args, body):
    """Emit a fixed-grid 2D kernel (grid=(top_k, B), block=(32, 1, 1)) with Metal buffer bindings."""
    if backend == "msl":
        params = []
        for i, arg in enumerate(args):
            decl = "device " + arg if "*" in arg else "constant " + arg.replace("unsigned int ", "unsigned int& ")
            params.append(f"{decl} [[buffer({i})]]")
        params.append("uint2 gid [[threadgroup_position_in_grid]]")
        params.append("unsigned int lane [[thread_index_in_simdgroup]]")
        signature = "kernel void"
    else:
        signature = 'extern "C" __global__ void'
        params = args
        body = "const unsigned int k = blockIdx.x;\nconst unsigned int t = blockIdx.y;\nconst unsigned int lane = threadIdx.x;\n" + body
    arguments = ",\n    ".join(params)
    if backend == "msl":
        body = "const unsigned int k = gid.x;\nconst unsigned int t = gid.y;\n" + body
    return f"{signature} {name}(\n    {arguments}) {{\n{indent(body, '    ')}\n}}\n"


def emit_r1_forced_token_guard(target, *, hidden_dim=4096, group_size=64) -> str:
    """Emit a NaN-safe forced-token (risk==00) bypass guard kernel.

    Guards greedy lm_head bypass with isfinite(rstd[t]) and optional 1-row Q8_G64
    dot(h_t, W_lm_q8[forced_id]) (4,224 B at D=4096, G=64) so NaNs are never swallowed.
    """
    target_spec = _resolve(target)
    backend = target_spec.backend
    if type(group_size) is not int or group_size != 64:
        raise ValueError("Q8_G64 requires group_size=64")
    if type(hidden_dim) is not int or hidden_dim <= 0 or hidden_dim > 0xFFFFFFFF or hidden_dim % group_size:
        raise ValueError("hidden_dim must be a positive 32-bit multiple of group_size")
    groups = hidden_dim // group_size
    if backend == "pallas":
        return f"""# NaN-safe guard for DFA-forced (risk==00) greedy lm_head bypass.
def r1_greedy_forced_bypass_guard(h, rstd, W_lm_q8, scales_f16, dfa_risk_bits, forced_ids, *, verify_row_dot=False):
    def _one(h_row, rstd_val, risk_val, fid):
        def _check(_):
            finite_rstd = jnp.isfinite(rstd_val) & (rstd_val > 0)
            finite_h = jnp.all(jnp.isfinite(h_row))
            if verify_row_dot:
                safe_fid = jnp.where((fid >= 0) & (fid < W_lm_q8.shape[0]), fid, 0)
                w = W_lm_q8[safe_fid].astype(jnp.float32).reshape(({groups}, 64))
                w = w * scales_f16[safe_fid].astype(jnp.float32)[:, None]
                dot = jnp.sum(w.reshape(({hidden_dim},)) * h_row.astype(jnp.float32), dtype=jnp.float32)
                valid_fid = (fid >= 0) & (fid < W_lm_q8.shape[0])
                return ~(finite_rstd & finite_h & valid_fid & jnp.isfinite(dot))
            return ~(finite_rstd & finite_h)
        return jax.lax.cond((risk_val & 3) == 0, _check, lambda _: jnp.bool_(False), operand=None)
    return jax.lax.map(lambda args: _one(*args), (h, rstd, dfa_risk_bits, forced_ids)).astype(jnp.uint8)
"""
    byte, half = ("char", "half") if backend == "msl" else ("signed char", "__half")
    u64 = _U64[backend]
    shfl = ("simd_shuffle_down(acc, offset)" if backend == "msl"
            else "__shfl_down(acc, offset, 32)" if backend == "hip"
            else "__shfl_down_sync(0xffffffffu, acc, offset)")
    shfl_bad = ("simd_shuffle_down(bad_h, offset)" if backend == "msl"
                else "__shfl_down(bad_h, offset, 32)" if backend == "hip"
                else "__shfl_down_sync(0xffffffffu, bad_h, offset)")
    return _kernel_2d(
        backend,
        "r1_greedy_forced_bypass_guard",
        ("const float* h", "const float* rstd", f"const {byte}* W_lm_q8",
         f"const {half}* scales_f16", "const unsigned char* dfa_risk_bits",
         "const unsigned int* forced_ids", "unsigned char* fallback_flags",
         "unsigned int tokens", "unsigned int vocab_size",
         "unsigned int verify_row_dot"),
        f"""// Fixed grid (1, B), blockDim.x=32; sets fallback_flags[t]=1 on any non-finite rstd, h, or row dot.
(void)k;
if (t >= tokens) return;
const unsigned int raw = (dfa_risk_bits != nullptr) ? static_cast<unsigned int>(dfa_risk_bits[t]) : 3u;
if ((raw & 3u) != 0u || raw > 7u) {{
    if (lane == 0u) fallback_flags[t] = 0u;
    return;
}}
if (!isfinite(rstd[t]) || rstd[t] <= 0.0f) {{
    if (lane == 0u) fallback_flags[t] = 1u;
    return;
}}
const {u64} h_row = static_cast<{u64}>(t) * {hidden_dim}ull;
float bad_h = 0.0f;
if (verify_row_dot == 0u) {{
    // Always verify hidden state h[t] is finite so NaN/+-Inf can NEVER be swallowed.
    for (unsigned int g = 0; g < {groups}u; ++g) {{
        const {u64} d0 = static_cast<{u64}>(g) * 64ull + lane;
        const {u64} d1 = d0 + 32ull;
        if (!isfinite(h[h_row + d0]) || !isfinite(h[h_row + d1])) bad_h = 1.0f;
    }}
    for (int offset = 16; offset > 0; offset >>= 1) {{
        bad_h += {shfl_bad};
    }}
    if (lane == 0u) fallback_flags[t] = (bad_h != 0.0f) ? 1u : 0u;
    return;
}}
const unsigned int id = forced_ids[t];
if (id >= vocab_size) {{
    if (lane == 0u) fallback_flags[t] = 1u;
    return;
}}
const {u64} w_row = static_cast<{u64}>(id) * {hidden_dim}ull;
const {u64} s_row = static_cast<{u64}>(id) * {groups}ull;
float acc = 0.0f;
for (unsigned int g = 0; g < {groups}u; ++g) {{
    const float scale = selkie_f16_to_f32(scales_f16[s_row + g]);
    const {u64} d0 = static_cast<{u64}>(g) * 64ull + lane;
    const {u64} d1 = d0 + 32ull;
    const float h0 = h[h_row + d0];
    const float h1 = h[h_row + d1];
    if (!isfinite(h0) || !isfinite(h1)) bad_h = 1.0f;
    acc += h0 * (static_cast<float>(W_lm_q8[w_row + d0]) * scale);
    acc += h1 * (static_cast<float>(W_lm_q8[w_row + d1]) * scale);
}}
for (int offset = 16; offset > 0; offset >>= 1) {{
    acc += {shfl};
    bad_h += {shfl_bad};
}}
if (lane == 0u) fallback_flags[t] = (bad_h == 0.0f && isfinite(acc)) ? 0u : 1u;""",
    )


def emit_r1_topk_lmhead_q8(target, *, top_k=8, hidden_dim=4096, group_size=64,
                          mode="overwrite_q8", vocab_size=151936,
                          risk_gate_mode="always", dfa_sha256=None) -> str:
    """Emit fixed-grid (top_k, B) 100% HBM R1_topK_lmhead_q8 with uniform per-lane risk gating.

    Consumes unique candidate IDs selected strictly *after* DFA masking.
    Zero dynamic cudaMemcpyAsync, zero pinned-host hot-4K fallback (CUDA Graph safe).
    """
    target_spec = _resolve(target)
    backend = target_spec.backend
    spec = R1TopKEpilogueSpec(top_k=top_k, hidden_dim=hidden_dim, group_size=group_size,
                              mode=mode, vocab_size=vocab_size,
                              risk_gate_mode=risk_gate_mode, dfa_sha256=dfa_sha256)
    groups = hidden_dim // group_size
    delta = mode == "delta_q8"
    weights = "delta_W_lm_q8" if delta else "W_lm_q8"
    risk_mask = spec.risk_mask
    note = (f"Post-DFA-mask Q4 scan supplies {top_k} unique topk_ids (logit descending, id ascending). "
            f"Stage 2 Q8_G64 {mode}, read_bytes={spec.topk_read_bytes} per token, stateless, "
            f"risk_gate_mode={spec.risk_gate_mode} (mask=0x{risk_mask:x}), "
            f"resident_bytes={spec.separate_q8_resident_bytes}.")
    if backend == "pallas":
        k_tile, vmem_bytes = _r1_pallas_vmem_bytes(top_k, hidden_dim, group_size)
        target_spec.check_vmem(vmem_bytes)
        d_pad = _pallas_align(hidden_dim, 128)
        update = "add" if delta else "set"
        if spec.risk_gate_mode == "always":
            dispatch = """    if h.ndim == 1:
        return _one_token(h, logits, topk_ids)
    return jax.vmap(_one_token)(h, logits, topk_ids)"""
        else:
            dispatch = f"""    def _gated_token(args):
        h_row, logit_row, ids_row, raw_val = args
        force_active = (raw_val & 4) != 0
        safe_risk = jnp.where((raw_val >= 0) & (raw_val <= 7), raw_val & 3, 3)
        active = force_active | ((({risk_mask} >> safe_risk) & 1) != 0)
        return jax.lax.cond(active, lambda _: _one_token(h_row, logit_row, ids_row), lambda _: logit_row, operand=None)
    if h.ndim == 1:
        return _gated_token((h, logits, topk_ids, jnp.asarray(3 if dfa_risk_bits is None else dfa_risk_bits, jnp.int32)))
    risks = jnp.full((h.shape[0],), 3, jnp.int32) if dfa_risk_bits is None else dfa_risk_bits.astype(jnp.int32)
    return jax.lax.map(_gated_token, (h, logits, topk_ids, risks))"""
        sig_risk = "" if spec.risk_gate_mode == "always" else ", dfa_risk_bits=None"
        return f"""# {note}
# Supports unbatched [D]/[V]/[K] and batched [B, D]/[B, V]/[B, K]; k_tile={k_tile}, vmem_bytes={vmem_bytes}.
def r1_topk_lmhead_q8(h, logits, topk_ids, {weights}, scales_f16{sig_risk}, *, interpret=False):
    def _one_token(h_row, logit_row, ids_row):
        def dot_tile(x_ref, w_ref, s_ref, out_ref):
            w = w_ref[...].astype(jnp.float32).reshape((-1, {groups}, 64))
            w = w * s_ref[...].astype(jnp.float32)[..., None]
            products = w.reshape((-1, {hidden_dim})) * x_ref[...].astype(jnp.float32)
            out_ref[...] = jnp.sum(products, axis=-1, dtype=jnp.float32)
        vocab = logit_row.shape[0]
        valid_ids = (ids_row >= 0) & (ids_row < vocab)
        safe_ids = jnp.where(valid_ids, ids_row, 0)
        scores_parts = []
        for start in range(0, {top_k}, {k_tile}):
            stop = min(start + {k_tile}, {top_k})
            tile_k = stop - start
            tile_ids = safe_ids[start:stop]
            # Pad vector length to TPU {d_pad} alignment when lowering via BlockSpec.
            dot = pl.pallas_call(
                dot_tile,
                out_shape=ShapeDtypeStruct((tile_k,), jnp.float32),
                interpret=interpret,
            )
            scores_parts.append(dot(h_row, {weights}[tile_ids], scales_f16[tile_ids]))
        scores = jnp.concatenate(scores_parts, axis=0) if len(scores_parts) > 1 else scores_parts[0]
        def _scatter(i, acc):
            ok = valid_ids[i]
            idx = safe_ids[i]
            val = scores[i]
            return jax.lax.cond(ok, lambda r: r.at[idx].{update}(val), lambda r: r, acc)
        return jax.lax.fori_loop(0, {top_k}, _scatter, logit_row)
{dispatch}
"""
    if hidden_dim > 0xFFFFFFFF:
        raise ValueError("hidden_dim exceeds 32-bit bound")
    byte, half = ("char", "half") if backend == "msl" else ("signed char", "__half")
    u64 = _U64[backend]
    update = "+=" if delta else "="
    shfl = ("simd_shuffle_down(acc, offset)" if backend == "msl"
            else "__shfl_down(acc, offset, 32)" if backend == "hip"
            else "__shfl_down_sync(0xffffffffu, acc, offset)")
    return _kernel_2d(backend, "r1_topk_lmhead_q8",
                      ("const float* h", "float* logits", "const unsigned int* topk_ids",
                       f"const {byte}* {weights}", f"const {half}* scales_f16",
                       "unsigned int tokens", "unsigned int vocab_size",
                       "const unsigned char* dfa_risk_bits"),
                      f"""// {note}
// Fixed grid ({top_k}, B), blockDim.x=32 (1 warp per candidate, 0 shared mem, 0 spills).
// dfa_risk_bits[t] bit 0..1: risk class (0..3); bit 2 (0x4): force-active override (logprobs/sampling/spec/guard fallback).
// All flattened pointer offsets widened to 64-bit unsigned to prevent 32-bit wrap.
if (k >= {top_k}u || t >= tokens) return;
const unsigned int raw = (dfa_risk_bits != nullptr) ? static_cast<unsigned int>(dfa_risk_bits[t]) : 3u;
const bool force_active = (raw & 4u) != 0u;
const unsigned int risk = (raw <= 7u) ? (raw & 3u) : 3u;
if (!force_active && ((({risk_mask}u >> risk) & 1u) == 0u)) return;
const unsigned int id = topk_ids[static_cast<{u64}>(t) * {top_k}ull + k];
if (id >= vocab_size) return;
const {u64} w_row = static_cast<{u64}>(id) * {hidden_dim}ull;
const {u64} s_row = static_cast<{u64}>(id) * {groups}ull;
const {u64} h_row = static_cast<{u64}>(t) * {hidden_dim}ull;
float acc = 0.0f;
for (unsigned int g = 0; g < {groups}u; ++g) {{
    const float scale = selkie_f16_to_f32(scales_f16[s_row + g]);
    const {u64} d0 = static_cast<{u64}>(g) * 64ull + lane;
    const {u64} d1 = d0 + 32ull;
    acc += h[h_row + d0] * (static_cast<float>({weights}[w_row + d0]) * scale);
    acc += h[h_row + d1] * (static_cast<float>({weights}[w_row + d1]) * scale);
}}
for (int offset = 16; offset > 0; offset >>= 1) {{
    acc += {shfl};
}}
if (lane == 0u) {{
    logits[static_cast<{u64}>(t) * static_cast<{u64}>(vocab_size) + id] {update} acc;
}}""")


def emit_quality_epilogues(target, attrs: EpilogueAttrs, *, hidden_dim=4096, head_dim=128,
                           rotary_dim=128, layout="neox",
                           r1_topk: R1TopKEpilogueSpec | None = None,
                           precision: PrecisionContract | None = None) -> EmittedKernel:
    target = _resolve(target)
    router_precision = PrecisionContract(hidden_dim=hidden_dim) if precision is None else precision
    for field_name in ("router_compute_dtype", "router_accum_dtype", "router_logits_dtype",
                       "router_score_dtype", "router_topk_dtype"):
        if str(getattr(router_precision, field_name)).lower() not in ("f32", "fp32", "float32"):
            raise ValueError(f"{field_name} must be f32")
    rwdt = str(router_precision.router_weight_dtype).lower()
    if rwdt not in ("f32", "fp32", "float32") and not (
            router_precision.allow_bf16_router_weights and rwdt in ("bf16", "bfloat16")):
        raise ValueError("router_weight_dtype must be f32 (or opt-in bf16)")
    chunk = attrs.res_fp32_chunk
    snippets = {"chunked_fp32_residual": emit_chunked_fp32_residual(
        target, chunk_size=chunk, hidden_dim=hidden_dim)}
    rope = dict(head_dim=head_dim, rotary_dim=rotary_dim, layout=layout)
    if attrs.q_rope_mul_s:
        snippets["q_rope_dyadic_scale"] = emit_q_rope_dyadic_scale(target, **rope)
    elif attrs.k_pack_op == "fwht_b64":
        snippets["q_fwht_b64"] = _fwht_b64(target.backend, "q_fwht_b64", head_dim)
    if attrs.k_pack_op != "none":
        snippets["k_pack_" + attrs.k_pack_op] = emit_k_pack_epilogue(target, op=attrs.k_pack_op, **rope)
    vmem_bytes = 0
    if target.backend == "pallas":
        # Chunked residual tile uses padded (8, d_pad) FP32 working set.
        vmem_bytes = 8 * _pallas_align(hidden_dim, 128) * 12
    if r1_topk is not None and r1_topk.enabled:
        if r1_topk.hidden_dim != hidden_dim:
            raise ValueError("R1_topK hidden_dim must match residual hidden_dim")
        snippets["r1_topk_lmhead_q8"] = emit_r1_topk_lmhead_q8(
            target, top_k=r1_topk.top_k, hidden_dim=hidden_dim,
            group_size=r1_topk.group_size, mode=r1_topk.mode,
            vocab_size=r1_topk.vocab_size,
            risk_gate_mode=r1_topk.risk_gate_mode,
            dfa_sha256=r1_topk.dfa_sha256)
        if r1_topk.risk_gate_mode != "always":
            snippets["r1_greedy_forced_bypass_guard"] = emit_r1_forced_token_guard(
                target, hidden_dim=hidden_dim, group_size=r1_topk.group_size)
        if target.backend == "pallas":
            _, r1_vmem = _r1_pallas_vmem_bytes(r1_topk.top_k, hidden_dim, r1_topk.group_size)
            vmem_bytes = max(vmem_bytes, r1_vmem)
    if target.backend == "pallas":
        target.check_vmem(vmem_bytes)
    source = "\n\n".join([_HEADERS[target.backend], *snippets.values()])
    router_meta = dict(
        router_weight_dtype=router_precision.router_weight_dtype,
        router_compute_dtype=router_precision.router_compute_dtype,
        router_accum_dtype=router_precision.router_accum_dtype,
        router_logits_dtype=router_precision.router_logits_dtype,
        router_score_dtype=router_precision.router_score_dtype,
        router_topk_dtype=router_precision.router_topk_dtype,
        allow_bf16_router_weights=router_precision.allow_bf16_router_weights,
    )
    metadata = dict(**asdict(attrs), **router_meta, flash_attn_vgpr_delta=0,
                    scratch_bytes=_scratch(chunk, hidden_dim),
                    r1_topk_read_bytes=r1_topk.topk_read_bytes if r1_topk else 0,
                    r1_separate_resident_bytes=r1_topk.separate_q8_resident_bytes if r1_topk else 0,
                    risk_gate_mode=r1_topk.risk_gate_mode if r1_topk else "always",
                    risk_mask=r1_topk.risk_mask if r1_topk else RISK_GATE_MASKS["always"],
                    dfa_sha256=r1_topk.dfa_sha256 if r1_topk else None,
                    kv_mode="paired_smooth" if attrs.q_rope_mul_s else attrs.k_pack_op,
                    epilogue_ops=tuple(snippets), vmem_bytes=vmem_bytes)
    identity = (asdict(target), metadata, asdict(r1_topk) if r1_topk else None, rope, source)
    key = sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return EmittedKernel("quality_epilogues", target.backend, target, source, tuple(snippets),
                         stages=(), shared_mem_bytes=0, vmem_bytes=vmem_bytes, register_estimate=0,
                         cache_key=key, metadata=metadata)


def ref_chunked_fp32_residual(x_init, deltas, *, chunk_size=2048, hidden_dim=None) -> np.ndarray:
    """Stream layers once, applying each layer to disjoint FP32 output tiles."""
    x = np.asarray(x_init)
    if x.ndim != 2 or hidden_dim is not None and (type(hidden_dim) is not int or hidden_dim != x.shape[1]):
        raise ValueError("expected x_init shaped [T, hidden_dim]")
    _scratch(chunk_size, x.shape[1])
    out = x.astype(np.float32, copy=True)
    for layer in deltas:
        delta = np.asarray(layer)
        if delta.shape != x.shape:
            raise ValueError("delta shape must match x_init")
        for start in range(0, len(out), chunk_size):
            tile = slice(start, start + chunk_size)
            np.add(out[tile], delta[tile], out=out[tile], dtype=np.float32)
    return out


def _scale_bf16(bits, s_pair, spec, query):
    bits = np.asarray(bits)
    if bits.dtype != np.uint16 or bits.ndim < 2 or bits.shape[-1] != spec.head_dim:
        raise ValueError("expected BF16 uint16 [..., heads, head_dim]")
    scales = expand_paired_scales(s_pair, spec)
    heads = bits.shape[-2]
    if (scales.ndim != 2 or not scales.shape[0] or not heads or heads % scales.shape[0]
            or not query and heads != scales.shape[0]):
        raise ValueError("expected [KV, half_rot] scales, H divisible by KV and matching K heads")
    # The paired scale validator guarantees positive normal FP16 powers of two.
    power = (scales.view(np.uint16) >> 10).astype(np.int32) - 15
    power = power.repeat(heads // scales.shape[0], axis=0) if query else -power
    exponent = ((bits >> 7) & 255).astype(np.int32)
    if np.any(exponent == 255):
        raise ValueError("nonfinite BF16 input")
    mantissa = (bits & 127).astype(np.int32)
    zero = (exponent == 0) & (mantissa == 0)
    sub = (exponent == 0) & ~zero
    if sub.any():
        # Normalize subnormals before shifting their exponent, retaining all seven bits.
        significand = mantissa[sub]
        shifts = np.zeros_like(significand)
        for _ in range(7):
            small = significand < 128
            significand[small] <<= 1
            shifts += small
        exponent[sub] = 1 - shifts
        mantissa[sub] = significand - 128
    exponent += power
    if np.any(exponent >= 255):
        raise ValueError("BF16 dyadic scale overflow")
    magnitude = (exponent << 7) | mantissa
    tiny = (exponent <= 0) & ~zero
    if tiny.any():
        # One round-to-nearest-even at the BF16 subnormal quantum, including carry to 0x80.
        shift = 1 - exponent[tiny]
        sig = 128 + mantissa[tiny]
        bias = (1 << (shift - 1)) - 1 + ((sig >> shift) & 1)
        magnitude[tiny] = (sig + bias) >> shift
    magnitude[zero] = 0
    result = (bits & 0x8000) | magnitude.astype(np.uint16)
    return result, decode_bf16(result)


def ref_q_rope_dyadic_scale_bf16(q_bf16_u16, s_pair_fp16, rope_spec: RoPESpec
                                  ) -> tuple[np.ndarray, np.ndarray]:
    return _scale_bf16(q_bf16_u16, s_pair_fp16, rope_spec, True)


def ref_k_pack_dyadic_div_bf16(k_bf16_u16, s_pair_fp16, rope_spec: RoPESpec
                                ) -> tuple[np.ndarray, np.ndarray]:
    return _scale_bf16(k_bf16_u16, s_pair_fp16, rope_spec, False)


def ref_q_fwht_b64(q: np.ndarray) -> np.ndarray:
    return kv_fwht_b64(q)


def ref_k_pack_kv_fwht_b64(k: np.ndarray) -> np.ndarray:
    """Share the six-stage, independently normalized 64-channel host butterfly."""
    return kv_fwht_b64(k)


def ref_r1_topk_lmhead_q8(h_f32, q4_logits_f32, w_lm_q8_int8, w_lm_q8_scales_f16, *,
                          top_k=8, group_size=64, mode="overwrite_q8",
                          dfa_legal_mask=None,
                          dfa_risk_bits=None,
                          risk_gate_mode="always",
                          dfa_sha256=None,
                          rstd_f32=None,
                          forced_token_ids=None,
                          return_logprobs=False,
                          temperature_sampling=False,
                          spec_verify=False
                          ) -> tuple[np.ndarray, np.ndarray, int]:
    """Refine up to K post-DFA-mask candidate rows per token using FP32 reduction along D.

    - Enforces DFA-before-R1 ordering: when dfa_legal_mask is supplied, illegal tokens
      are masked out strictly *before* selecting top_k candidates (never mixing Q8 and Q4
      scales across unconstrained vs constrained top-K). Untouched logits stay bit-exact.
    - When dfa_risk_bits is supplied, risk_gate_mode gates each lane uniformly via
      ((risk_mask >> risk_bits[t]) & 1).
    - On DFA-forced (risk==00) bypassed lanes in greedy mode, guards against silently
      swallowing NaNs via isfinite(rstd[t]) or a 1-row Q8_G64 dot check.
    """
    h = np.asarray(h_f32, dtype=np.float32)
    logits = np.asarray(q4_logits_f32, dtype=np.float32)
    weights, scales = np.asarray(w_lm_q8_int8), np.asarray(w_lm_q8_scales_f16)
    if h.ndim not in (1, 2) or logits.shape[:-1] != h.shape[:-1] or logits.ndim != h.ndim:
        raise ValueError("expected h and logits shaped [D], [V] or [T, D], [T, V]")
    d, vocab = h.shape[-1], logits.shape[-1]
    if risk_gate_mode not in RISK_GATE_MODES:
        raise ValueError(f"risk_gate_mode must be one of {sorted(RISK_GATE_MODES)}")
    spec = R1TopKEpilogueSpec(top_k=top_k, group_size=group_size, hidden_dim=d,
                              vocab_size=vocab, mode=mode,
                              risk_gate_mode=risk_gate_mode, dfa_sha256=dfa_sha256)
    if weights.shape != (vocab, d) or weights.dtype != np.int8:
        raise ValueError("expected int8 weights [V, D]")
    if scales.shape != (vocab, d // group_size) or scales.dtype != np.float16:
        raise ValueError("expected float16 scales [V, D // group_size]")
    batch_shape = h.shape[:-1]
    n_tok = 1 if h.ndim == 1 else h.shape[0]
    if dfa_legal_mask is not None:
        legal_arr = np.asarray(dfa_legal_mask, dtype=bool)
        if legal_arr.shape != logits.shape:
            raise ValueError("dfa_legal_mask shape must match logits")
        legal_2d = np.atleast_2d(legal_arr)
    else:
        legal_2d = None
    if dfa_risk_bits is not None:
        risk_arr = np.asarray(dfa_risk_bits)
        if risk_arr.shape != batch_shape or risk_arr.dtype.kind not in "iu":
            raise ValueError("dfa_risk_bits must be integer array matching batch shape")
        risk_1d = np.atleast_1d(risk_arr).astype(np.int64)
        if np.any((risk_1d < 0) | (risk_1d > 3)):
            raise ValueError("dfa_risk_bits entries must be in 0..3")
    else:
        risk_1d = None
    if rstd_f32 is not None:
        rstd_arr = np.asarray(rstd_f32, dtype=np.float32)
        if rstd_arr.shape != batch_shape:
            raise ValueError("rstd_f32 must match batch shape")
        rstd_1d = np.atleast_1d(rstd_arr)
    else:
        rstd_1d = None
    if forced_token_ids is not None:
        fid_arr = np.asarray(forced_token_ids)
        if fid_arr.shape != batch_shape or fid_arr.dtype.kind not in "iu":
            raise ValueError("forced_token_ids must be integer array matching batch shape")
        fid_1d = np.atleast_1d(fid_arr).astype(np.int64)
    else:
        fid_1d = None

    out = logits.copy()
    ids = np.full((*batch_shape, top_k), -1, dtype=np.int64)
    total_read_bytes = 0
    risk_mask = spec.risk_mask
    row_bytes = spec.row_bytes_q8_g64
    bypass_allowed = not (return_logprobs or temperature_sampling or spec_verify)

    h_2d = np.atleast_2d(h)
    out_2d = np.atleast_2d(out)
    ids_2d = np.atleast_2d(ids)
    for t in range(n_tok):
        x = h_2d[t]
        row = out_2d[t]
        selected = ids_2d[t]
        risk = 3 if risk_1d is None else int(risk_1d[t])
        active = bool((risk_mask >> risk) & 1)
        if not active and risk == 0:
            if not bypass_allowed:
                active = True
            else:
                # Fail-closed NaN/Inf guard on greedy 00 forced bypass:
                # NEVER silently swallow non-finite rstd (incl. <=0) or non-finite h[t]!
                h_finite = bool(np.isfinite(x).all())
                if fid_1d is not None:
                    fid_check = int(fid_1d[t])
                    if not (0 <= fid_check < vocab):
                        raise ValueError("forced_token_id out of vocab bounds")
                    if legal_2d is not None:
                        legal_idx_check = np.flatnonzero(legal_2d[t])
                        if legal_idx_check.size != 1 or int(legal_idx_check[0]) != fid_check:
                            raise ValueError(
                                "forced_token_id does not match singleton DFA legal token"
                            )
                if rstd_1d is None and fid_1d is None:
                    # Neither guard available -> fail closed, run R1!
                    active = True
                else:
                    rstd_ok = True if rstd_1d is None else bool(np.isfinite(rstd_1d[t]) and rstd_1d[t] > 0.0)
                    if not rstd_ok or not h_finite:
                        if fid_1d is not None:
                            row[int(fid_1d[t])] = np.float32(np.nan)
                        else:
                            active = True
                    elif rstd_1d is None and fid_1d is not None:
                        fid = int(fid_1d[t])
                        # 1-row Q8_G64 dot check (4,224 B at D=4096, G=64).
                        total_read_bytes += row_bytes
                        w1 = weights[fid].astype(np.float32).reshape(-1, group_size)
                        w1 *= scales[fid].astype(np.float32)[:, None]
                        score1 = np.sum(w1.reshape(d) * x, dtype=np.float32)
                        if not np.isfinite(score1):
                            row[fid] = np.float32(np.nan)
                        continue
                if not active:
                    continue
        elif not active:
            continue

        # Select top_k strictly AFTER DFA masking (sort only legal indices so
        # illegal tokens with -inf/NaN can never be selected).
        if legal_2d is not None:
            legal_idx = np.flatnonzero(legal_2d[t])
            if legal_idx.size == 0:
                continue
            k_eff = min(top_k, legal_idx.size)
            order = np.argsort(-row[legal_idx], kind="stable")[:k_eff]
            chosen = legal_idx[order]
        else:
            k_eff = top_k
            # Stable sorting preserves ascending vocabulary ID within each tie.
            chosen = np.argsort(-row, kind="stable")[:k_eff]
        selected[:k_eff] = chosen
        w = weights[chosen].astype(np.float32).reshape(k_eff, -1, group_size)
        w *= scales[chosen].astype(np.float32)[..., None]
        scores = np.sum(w.reshape(k_eff, d) * x, axis=1, dtype=np.float32)
        if mode == "delta_q8":
            scores += row[chosen]
        row[chosen] = scores
        total_read_bytes += k_eff * row_bytes
    return out, ids, (spec.topk_read_bytes if dfa_legal_mask is None and dfa_risk_bits is None else total_read_bytes)
