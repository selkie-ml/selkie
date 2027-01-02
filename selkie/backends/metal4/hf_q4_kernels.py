"""Native affine Q4 weight layout, direct dispatch plans and Metal source."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import math
import os
import struct

from selkie.lower.batch_regime_solver import BatchRegimeSolver, RegimeQuery, apple10_m5u_caps

FLAG_CAPTURE_LOGITS = 1
FLAG_SKIP_HEAD = 2
MAX_PREFILL_CHUNK = 1024
MAX_METAL4_MODEL_LEN = 32768
DECODE_BUCKETS = ((1, 32), (4, 8), (16, 4), (32, 4), (64, 4))
DENSE_NAX_BUCKETS = ((1, 32), (2, 8), (4, 8), (16, 8), (32, 4), (64, 4))
MAX_BATCH = DECODE_BUCKETS[-1][0]
BURST_SEED = struct.Struct("<10I88x")
BURST_STATE = struct.Struct("<4I112x")
BURST_RESULT = struct.Struct("<4I16I48x")
MAX_STOPS = 256


def burst_flash_splits(positions, k, capacity):
    """Number of logical 256-token pages spanned, including the final iteration."""
    return (min(capacity, max(positions) + k) + 255) // 256


def is_aligned_dense_nax(config, use_nax) -> bool:
    """Whether dense Q4 decode satisfies Apple10 capability & SK4 alignment predicates."""
    if not (bool(use_nax) and config is not None and config.num_experts == 0):
        return False
    return (config.hidden_size % 256 == 0
            and config.q_dim % 256 == 0
            and config.kv_dim % 64 == 0
            and config.intermediate_size % 256 == 0)


def decode_buckets(batch, *, config=None, use_nax=False):
    """Include the smallest bucket covering batch, even for partial capacities."""
    buckets = DENSE_NAX_BUCKETS if is_aligned_dense_nax(config, use_nax) else DECODE_BUCKETS
    for i, (width, _) in enumerate(buckets):
        if batch <= width:
            return buckets[:i+1]
    return buckets


@lru_cache(maxsize=32)
def _control_layout(chunk, used=None):
    width = max(64, chunk)
    used = width if used is None else used
    pad = (width - used) * 4
    return struct.Struct(f"<{used}i{pad}x{used}I{pad}x8I")


@dataclass(frozen=True)
class HFQ4Config:
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    group_size: int
    bits: int
    has_qk_norm: bool
    tie_word_embeddings: bool
    max_position_embeddings: int
    embed_quantized: bool
    lm_head_quantized: bool
    rope_scaling: dict | None = None
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    norm_topk_prob: bool = False
    shared_expert: bool = False
    eos_token_ids: tuple[int, ...] = ()
    router_dtype: str = "F32"
    sliding_window: int | None = None

    def __post_init__(self):
        if self.sliding_window is not None and (type(self.sliding_window) is not int or self.sliding_window <= 0):
            raise ValueError("Expected a positive integer sliding_window")
        if (self.model_type not in ("qwen3", "qwen3_moe", "qwen2", "llama", "mistral")
                or self.has_qk_norm != self.model_type.startswith("qwen3")):
            raise ValueError("Expected Qwen3 with QK norm or Qwen2/Llama without QK norm")
        if self.router_dtype not in ("F32", "BF16"):
            raise ValueError(
                f"MoE router_dtype={self.router_dtype!r} forbidden; expected 'F32' (or opt-in 'BF16')"
            )
        if self.model_type == "qwen3_moe":
            from .hf_q4_moe import validate_moe
            validate_moe(self)
        if (self.bits, self.group_size) != (4, 64):
            raise ValueError("Expected 4-bit affine weights with group size 64")
        dims = (self.vocab_size, self.hidden_size, self.intermediate_size, self.num_hidden_layers,
                self.num_attention_heads, self.num_key_value_heads, self.head_dim,
                self.max_position_embeddings)
        if any(type(n) is not int or n <= 0 or n >= 2**31 for n in dims):
            raise ValueError("Expected positive model dimensions")
        if (self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2
                or any(k % 8 for k in (self.hidden_size, self.intermediate_size, self.q_dim))):
            raise ValueError("Expected integral GQA, even head_dim and whole Q4 words per row")
        if self.tie_word_embeddings and self.embed_quantized != self.lm_head_quantized:
            raise ValueError("Tied embeddings must use the same encoding")
        if not all(math.isfinite(x) and x > 0 for x in (self.rms_norm_eps, self.rope_theta)):
            raise ValueError("Invalid RMS epsilon or RoPE base")
        scale = self.rope_scaling or {}
        kind = scale.get("rope_type", scale.get("type", "default"))
        if kind == "llama3":
            if not (scale["factor"] >= 1 and scale["original_max_position_embeddings"] > 0
                    and 0 < scale["low_freq_factor"] < scale["high_freq_factor"]):
                raise ValueError("Invalid Llama 3 RoPE scaling")
        elif kind != "default":
            raise ValueError(f"Unsupported RoPE scaling {kind}")

    @property
    def q_dim(self):
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self):
        return self.num_key_value_heads * self.head_dim


@dataclass(frozen=True)
class HFQ4Ctrl:
    """One control block per submit. Positions are absolute for every live row."""
    tokens: tuple[int, ...] = ()
    pos: tuple[int, ...] = ()
    batch_size: int = 1
    active_batch: int = 1
    batch_idx: int = 0
    start_pos: int = 0
    seq_len: int = 1
    flags: int = 0
    max_len: int = 2048
    valid_vocab: int = 0

    def __post_init__(self):
        tokens, pos = tuple(self.tokens), tuple(self.pos)
        width = max(64, len(tokens), len(pos))
        if width > MAX_PREFILL_CHUNK:
            raise ValueError("Too many rows for one submit")
        for field, values in (("tokens", tokens), ("pos", pos)):
            object.__setattr__(self, field, values + (0,) * (width - len(values)))

    def pack(self, chunk=None):
        width = len(self.tokens) if chunk is None else max(64, chunk)
        if not len(self.tokens) <= width <= MAX_PREFILL_CHUNK:
            raise ValueError("Invalid control capacity")
        # The packer clears unused tail bytes directly, even for B=1 decode.
        layout = _control_layout(width, len(self.tokens))
        return layout.pack(*self.tokens, *self.pos, self.batch_size, self.active_batch,
                           self.batch_idx, self.start_pos, self.seq_len, self.flags, self.max_len, self.valid_vocab)

    @classmethod
    def unpack(cls, data, *, bursts=False):
        if bursts:
            data = data[:-MAX_BATCH*4]  # trailing device-owned row latches
        width, remainder = divmod(len(data) - 32, 8)
        if remainder or not 64 <= width <= MAX_PREFILL_CHUNK:
            raise ValueError("Invalid HFQ4Ctrl size")
        words = _control_layout(width).unpack(data)
        return cls(words[:width], words[width:2*width], *words[2*width:])


def _align(n):
    return (n + 127) & ~127


def weight_layout(c):
    """Map checkpoint tensors directly to aligned Metal bindings.

    Each fused matrix has three contiguous planes. Only the start of a plane
    needs alignment, so concatenated rows have no padding between projections.
    """
    sizes, tensors = {}, {}

    def plane(family, dtype, entries):
        offset = _align(sizes.get(family, 0))
        for name, shape in entries:
            tensors[name] = (family, offset, dtype, shape)
            offset += math.prod(shape) * (4 if dtype in ("U32", "F32") else 2)
        sizes[family] = _align(offset)

    def matrix(family, columns, rows, quantized=True):
        if not quantized:
            plane(family, "BF16", [(key + ".weight", (n, columns)) for key, n in rows])
            return
        groups = (columns + 63) // 64
        for suffix, dtype, width in (("weight", "U32", columns // 8),
                                     ("scales", "BF16", groups),
                                     ("biases", "BF16", groups)):
            plane(family, dtype, [(key + "." + suffix, (n, width)) for key, n in rows])

    h, f = c.hidden_size, c.intermediate_size
    matrix("embed", h, [("model.embed_tokens", c.vocab_size)], c.embed_quantized)
    if not c.tie_word_embeddings:
        matrix("lm_head", h, [("lm_head", c.vocab_size)], c.lm_head_quantized)
    plane("norms", "BF16", [("model.norm.weight", (h,))])
    for layer in range(c.num_hidden_layers):
        prefix = f"model.layers.{layer}."
        attn, mlp = prefix + "self_attn.", prefix + "mlp."
        for name in ("input_layernorm", "post_attention_layernorm"):
            plane("norms", "BF16", [(prefix + name + ".weight", (h,))])
        if c.has_qk_norm:
            for name in ("q_norm", "k_norm"):
                plane("norms", "BF16", [(attn + name + ".weight", (c.head_dim,))])
        matrix("qkv", h, [(attn + "q_proj", c.q_dim), (attn + "k_proj", c.kv_dim),
                          (attn + "v_proj", c.kv_dim)])
        matrix("o_proj", c.q_dim, [(attn + "o_proj", h)])
        if c.model_type == "qwen3_moe":
            from .hf_q4_moe import expert_layout
            if c.router_dtype not in ("F32", "BF16"):
                raise ValueError(f"Q4/quantized MoE router forbidden: router_dtype={c.router_dtype!r}")
            plane("router", c.router_dtype, [(mlp + "gate.weight", (c.num_experts, h))])
            expert_layout(c, mlp, plane)
        else:
            matrix("gate_up", h, [(mlp + "gate_proj", f), (mlp + "up_proj", f)])
            matrix("down_proj", f, [(mlp + "down_proj", h)])
    return sizes, tensors


def _rope_frequency(c, i):
    freq = c.rope_theta ** (-2.0 * i / c.head_dim)
    scaling = c.rope_scaling or {}
    if scaling.get("rope_type", scaling.get("type")) == "llama3":
        low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
        cycles = scaling["original_max_position_embeddings"] * freq / math.tau
        blend = min(1, max(0, (cycles - low) / (high - low)))
        freq *= blend + (1 - blend) / scaling["factor"]
    return f"{freq:.10e}f"


_HEADER = """
#include <metal_stdlib>
using namespace metal;
@CONSTANTS
struct alignas(128) RoundControlBlock {
    ulong pos, seed, ltw_epoch;
    uint active_M, bucket_M, tree_depth, conv_cursor, ring_cursor, kv_span;
    uint flash_splits, flags, max_ctx, _rsv0;
    int tokens[8], anc[8];
    uint row_pos[8];
    ushort tree_mask[8];
    uint _pad[20];
};
struct HFQ4Ctrl {
    int tokens[@ROWS];
    uint pos[@ROWS];
    uint batch_size, active_batch, batch_idx, start_pos, seq_len, flags, max_len, valid_vocab;
    @LATCHES
};
static_assert(sizeof(RoundControlBlock) == 256, "round ABI");
static_assert(sizeof(HFQ4Ctrl) == @BYTES, "affine Q4 ABI");

inline float bf16_to_f32(ushort x) { return as_type<float>(uint(x) << 16); }
inline float4 unpack4(ushort4 x) { return as_type<float4>(uint4(x) << 16); }
inline ushort f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline ushort4 pack4_bf16(float4 x) {
    uint4 u = as_type<uint4>(x);
    return ushort4((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float4 nibbles(uint w) {
    return float4((uint4(w) >> uint4(0,4,8,12)) & 15u);
}
// An even-width head always consists of whole, naturally aligned packets.
constant constexpr uint PACK = D % 4 == 0 ? 4 : 2;
[[maybe_unused]] constant constexpr uint WIDTH_KV = D / PACK;
using AttnBF = vec<ushort, PACK>;
using AttnF = vec<float, PACK>;
using AttnU = vec<uint, PACK>;
inline AttnF unpack_attn(AttnBF x) { return as_type<AttnF>(AttnU(x) << 16); }
inline AttnBF pack_attn(AttnF x) {
    AttnU u = as_type<AttnU>(x);
    return AttnBF((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline uint batch_for(constant HFQ4Ctrl &c, uint row) {
    return c.batch_idx + (c.seq_len == 1 ? row : 0u);
}
inline bool active_row(constant HFQ4Ctrl &c, uint row) {
    return @ACTIVE;
}
inline float candidate(constant HFQ4Ctrl &c, uint col, float v) {
    if (col >= (c.valid_vocab ? c.valid_vocab : VOCAB)) return -INFINITY;
    // Positive infinity wins every panel and propagates to the final reduction.
    return isfinite(v) ? v : INFINITY;
}
inline bool fits(constant HFQ4Ctrl &c, uint row, uint batch_cap, uint kv_cap) {
    uint batch = batch_for(c, row);
    return row < @ROWS && c.active_batch > 0 && c.active_batch <= c.batch_size
        && c.batch_idx < batch_cap && c.active_batch <= batch_cap - c.batch_idx
        && batch < batch_cap && c.max_len <= kv_cap && c.pos[row] < c.max_len
        && uint(c.tokens[row]) < VOCAB;
}
"""


_BURST = """
struct alignas(128) BurstSeed {
    uint token, pos, rows, width, steps, limit, stops, eos_start, valid_vocab, capacity;
};
struct alignas(128) BurstState { uint token, pos, count, reason; };
struct alignas(128) BurstResult { uint token, pos, count, reason, ids[16]; };
static_assert(sizeof(BurstSeed)==128 && sizeof(BurstState)==128 && sizeof(BurstResult)==128);
"""

_INIT = """
    if (tid >= seed->rows || tid >= BATCH) return;
    if (tid == 0) {
        ctrl->active_batch = seed->rows;
        ctrl->batch_size = seed->width;
        ctrl->max_len = seed->capacity;
        ctrl->batch_idx = ctrl->start_pos = 0;
        ctrl->seq_len = 1;
        ctrl->flags = 4;
        ctrl->valid_vocab = seed->valid_vocab;
    }
    uint pos=seed[tid].pos, token=seed[tid].token;
    uint reason = !seed->limit ? 3u : pos >= CAP ? 4u : 0u;
    state[tid].token = result[tid].token = token;
    state[tid].pos = result[tid].pos = pos;
    state[tid].count = result[tid].count = 0;
    state[tid].reason = result[tid].reason = reason;
    ctrl->done[tid] = reason;
    ctrl->tokens[tid] = int(token);
    ctrl->pos[tid] = pos;
"""

_ADVANCE = """
    if (tid >= seed->rows || tid >= BATCH) return;
    device BurstState &s = state[tid];
    if (s.reason || s.count >= min(16u, seed->steps)) return;
    uint token = uint(prediction[tid]);
    if (token >= seed->valid_vocab) {
        s.reason = 5;
    } else {
        result[tid].ids[s.count++] = token;
        s.token = token;
        ++s.pos;
        for (uint i=0; i<min(seed->stops,256u); ++i) {
            if (token == stops[i]) {
                s.reason = i < seed->eos_start ? 1u : 2u;
                break;
            }
        }
        if (!s.reason && s.count >= seed->limit) s.reason = 3;
        if (!s.reason && s.pos >= CAP) s.reason = 4;
    }
    result[tid].token = s.token;
    result[tid].pos = s.pos;
    result[tid].count = s.count;
    result[tid].reason = s.reason;
    ctrl->done[tid] = s.reason;
    ctrl->tokens[tid] = int(s.token);
    ctrl->pos[tid] = s.pos;
"""

_EMBED_Q4 = """
    uint t = c.tokens[row];
    for (uint i = tid; i < H/8; i += 256) {
        uint w = words[ulong(t)*(H/8)+i];
        ulong g = ulong(t)*((H+63)/64)+i/8;
        float4 s = float4(bf16_to_f32(scales[g])), b = float4(bf16_to_f32(biases[g]));
        y[row*(H/4)+2*i] = pack4_bf16(fma(nibbles(w), s, b));
        y[row*(H/4)+2*i+1] = pack4_bf16(fma(nibbles(w >> 16), s, b));
    }
"""
_EMBED_DENSE = """
    for (uint i = tid; i < H/4; i += 256)
        y[row*(H/4)+i] = words[ulong(c.tokens[row])*(H/4)+i];
"""
_NORM = """
    threadgroup float sums[8];
    static_assert(sizeof(sums) <= 16384);
    float sum = 0;
    uint base = row*(H/4);
    for (uint i = tid; i < H/4; i += 256) {
        float4 a = unpack4(x[base+i]);
        sum += dot(a,a);
    }
    sum = simd_sum(sum);
    if (lane == 0) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < 8 ? sums[lane] : 0.0f) / float(H) + EPS);
    for (uint i = tid; i < H/4; i += 256)
        y[base+i] = pack4_bf16(unpack4(x[base+i]) * inv * unpack4(norm[i]));
"""

# The split-K residual epilogue and embedding own a complete row. Keep the
# rounded residual in registers for the same reduction tree as _NORM.
_ROW_NORM = """
    threadgroup float sums[8];
    static_assert(sizeof(sums) <= 16384);
    ushort4 saved[(H + 1023) / 1024];
    float sum = 0;
    #pragma unroll
    for (uint i = tid; i < H/4; i += 256) {
        uint dst = row*(H/4)+i;
        @HIDDEN
        hidden[dst] = value;
        saved[i/256] = value;
        float4 a = unpack4(value);
        sum += dot(a,a);
    }
    sum = simd_sum(sum);
    if (lane == 0) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < 8 ? sums[lane] : 0.0f) / float(H) + EPS);
    #pragma unroll
    for (uint i = tid; i < H/4; i += 256)
        normalized[row*(H/4)+i] = pack4_bf16(unpack4(saved[i/256]) * inv * unpack4(norm[i]));
"""
_EMBED_ROW = """
        ulong offset = ulong(c.tokens[row])*(H/4)+i;
        float s = bf16_to_f32(scales[offset/16]), b = bf16_to_f32(biases[offset/16]);
        ushort4 value = pack4_bf16(fma(nibbles(words[offset/2] >> (16*(i%2))), float4(s), float4(b)));
"""
_RESIDUAL_ROW = """
        float4 v = float4(0);
        #pragma unroll
        for (uint s = 0; s < SK; ++s)
            v += sk_in[s*rows*(H/4)+dst];
        ushort4 value = pack4_bf16(unpack4(hidden[dst]) + unpack4(pack4_bf16(v)));
"""

def _rotary(c):
    # Vectorize only when both NeoX halves start on a vector boundary.
    vector = c.head_dim % 8 == 0
    dtype, storage = ("float4", "ushort4") if vector else ("float", "ushort")
    load, pack = ("unpack4", "pack4_bf16") if vector else ("bf16_to_f32", "f32_to_bf16")
    freq = ("float4(inv_freq[i*4], inv_freq[i*4+1], inv_freq[i*4+2], inv_freq[i*4+3])"
            if vector else "inv_freq[i]")
    norm = f"""
    float sum = 0;
    for (uint i = lane; i < WIDTH; i += 32) {{
        {dtype} a = {load}(x[base+i]);
        sum += {"dot(a,a)" if vector else "a*a"};
    }}
    float inv = rsqrt(simd_sum(sum) / float(D) + EPS);
    device const {storage} *norm = is_k ? kn : qn;
""" if c.has_qk_norm else ""
    apply = f"""
        a = {load}({pack}(a * inv * {load}(norm[i])));
        b = {load}({pack}(b * inv * {load}(norm[j])));
""" if c.has_qk_norm else ""
    return f"""
    constexpr uint WIDTH = {c.head_dim // 4 if vector else c.head_dim};
    uint head = tg.x*4 + sg;
    if (head >= NQ+NK) return;
    bool is_k = head >= NQ;
    uint base = (row*(NQ+2*NK) + head)*WIDTH;
    uint pos = c.pos[row];
    uint dst = (is_k ? (batch_for(c,row)*NK + head-NQ)*CAP + pos : row*NQ+head)*WIDTH;
    device {storage} *target = is_k ? keys : query;
{norm}
    for (uint i = lane; i < WIDTH/2; i += 32) {{
        uint j = i + WIDTH/2;
        {dtype} a = {load}(x[base+i]), b = {load}(x[base+j]);
{apply}
        {dtype} angle = float(pos) * {freq};
        {dtype} co = cos(angle), si = sin(angle);
        target[dst+i] = {pack}(a*co - b*si);
        target[dst+j] = {pack}(b*co + a*si);
        if (is_k) {{
            values[dst+i] = x[base+NK*WIDTH+i];
            values[dst+j] = x[base+NK*WIDTH+j];
        }}
    }}
"""


# Single-row fallback and B=1. Each SIMD group streams every fourth key.
_ATTENTION = """
    constexpr uint HEADS = NQ/NK;
    uint first = tg.x*HEADS;
    uint base = (batch_for(c,row)*NK + tg.x)*CAP*WIDTH_KV;
    // Fixed interleaved SIMD stripes visit every page. Mask the tail against
    // this row's current position even when the burst spans another page.
    uint last = (c.flags & 4u) ? min(c.pos[row], rcb.flash_splits*256u-1u) : c.pos[row];
    AttnF q[HEADS][V], acc[HEADS][V] = {};
    float m[HEADS], mass[HEADS] = {};
    #pragma unroll
    for (uint g = 0; g < HEADS; ++g) {
        m[g] = -INFINITY;
        uint src = (row*NQ + first+g)*WIDTH_KV;
        #pragma unroll
        for (uint i = 0; i < V; ++i) {
            uint d = lane+32*i;
            q[g][i] = d < WIDTH_KV ? unpack_attn(query[src+d]) : AttnF(0);
        }
    }
    for (uint t = tg.z*4+sg; t <= last; t += SPLITS*4) {
        uint p = base + t*WIDTH_KV;
        AttnF k[V], v[V];
        #pragma unroll
        for (uint i = 0; i < V; ++i) {
            uint d = lane+32*i;
            k[i] = d < WIDTH_KV ? unpack_attn(keys[p+d]) : AttnF(0);
            v[i] = d < WIDTH_KV ? unpack_attn(values[p+d]) : AttnF(0);
        }
        #pragma unroll
        for (uint g = 0; g < HEADS; ++g) {
            float dotp = 0;
            #pragma unroll
            for (uint i = 0; i < V; ++i) dotp += dot(q[g][i], k[i]);
            float score = simd_sum(dotp) * rsqrt(float(D));
            float next_m = max(m[g], score);
            float decay = mass[g] == 0 ? 0.0f : fast::exp(m[g]-next_m);
            float w = fast::exp(score-next_m);
            mass[g] = mass[g]*decay + w;
            m[g] = next_m;
            #pragma unroll
            for (uint i = 0; i < V; ++i) acc[g][i] = acc[g][i]*decay + v[i]*w;
        }
    }

    // Separate statistics from numerators to preserve vector alignment.
    threadgroup float2 stream_stats[4*STAGE];
    threadgroup AttnF stream_num[4*STAGE*WIDTH_KV];
    static_assert(sizeof(stream_stats) + sizeof(stream_num) <= 16384);
    #pragma unroll
    for (uint start = 0; start < HEADS; start += STAGE) {
        if (start) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < STAGE; ++j) {
            uint g = start+j;
            if (g >= HEADS) break;
            uint off = j*4+sg;
            if (lane == 0) stream_stats[off] = float2(m[g], mass[g]);
            #pragma unroll
            for (uint i = 0; i < V; ++i) {
                uint d = lane+32*i;
                if (d < WIDTH_KV) stream_num[off*WIDTH_KV+d] = acc[g][i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint g = start+sg;
        if (sg >= STAGE || g >= HEADS) continue;
        uint qi = row*NQ + first+g;
        constexpr uint COUNT = 4;
        threadgroup const float2 *stats = stream_stats + sg*COUNT;
        threadgroup const AttnF *parts = stream_num + sg*COUNT*WIDTH_KV;
        @REDUCE
        @OUTPUT
    }
"""


# Each group owns 16 rows of one query head. Their absolute positions
# need not be sorted. Every SIMD group computes the same loop bound.
_FLASH = """
    using F = @TYPE;
    struct Tile {
        alignas(16) F q[2048], kv[4096], p[512];
        float s[512];
        @EXTRA
    };
    threadgroup Tile t;
    static_assert(sizeof(t) <= @LIMIT && D == 128 && (NQ == NK*4 || NQ == NK*8));
    uint live=min(16u,rows-row);
    uint last=min(CAP-1,simd_max(lane<live ? c.pos[row+lane] : 0u));
    uint base=(c.batch_idx*NK+tg.x/(NQ/NK))*CAP*32;
    auto q=reinterpret_cast<threadgroup vec<F,4>*>(t.q);
    auto kv=reinterpret_cast<threadgroup vec<F,4>*>(t.kv);
    float peak[4]={}, mass[4]={};
    #pragma unroll
    for(uint i=tid;i<512;i+=128) {
        uint src=((row+i/32)*NQ+tg.x)*32+lane;
        q[i]=i/32<live ? vec<F,4>(unpack4(query[src])) : vec<F,4>(0);
    }
    @INIT
    for(uint b=0;b<=last;b+=32) {
        @SCORE
        @SYNC
        for(uint i=tid;i<1024;i+=128)
            kv[i]=b+i/32<=last ? vec<F,4>(unpack4(values[base+b*32+i])) : vec<F,4>(0);
        #pragma unroll
        for(uint j=0;j<4;j++) {
            uint r=sg+4*j, i=r*32+lane;
            bool valid=r<live && b+lane<=c.pos[row+r];
            // Scale in FP32 to avoid a second quantization of Q.
            float s=valid ? t.s[i]*(1.44269504089f*rsqrt(128.f)) : -INFINITY;
            float m=simd_max(s);
            if(mass[j]>0) m=max(m,peak[j]);
            if(r>=live) m=0.f;
            float a=mass[j]>0 ? fast::exp2(peak[j]-m) : 0.f;
            float w=valid ? fast::exp2(s-m) : 0.f;
            t.p[i]=F(w);
            peak[j]=m;
            mass[j]=mass[j]*a+simd_sum(w);
            @RESCALE
        }
        @SYNC
        @PV
    }
    @FINISH
"""
_FLASH_KEYS = """
        for(uint i=tid;i<1024;i+=128)
            kv[i]=b+i/32<=last ? vec<F,4>(unpack4(keys[base+b*32+i])) : vec<F,4>(0);
        @SYNC
"""
_FLASH_ADD = """
        @SYNC
        for(uint j=0;j<4;j++) o[j]+=out4[tid+128*j];
        @SYNC
"""
_FLASH_WRITE = """
    for(uint j=0;j<4;j++) {
        uint r=sg+4*j;
        if(r<live) y[((row+r)*NQ+tg.x)*32+lane]=pack4_bf16(@NUM/mass[j]);
    }
"""
_FLASH_NAX = """
    struct Tile {
        alignas(16) bfloat q[16*128], p[16*64];
        float s[16*64], decay[16];
    };
    threadgroup Tile t;
    static_assert(sizeof(t)<=16384 && D==128 && (NQ==4*NK || NQ==8*NK));
    uint live=min(16u,rows-row);
    uint last=min(CAP-1,simd_max(lane<live ? c.pos[row+lane] : 0u));
    uint base=(c.batch_idx*NK+tg.x/(NQ/NK))*CAP*32;
    auto q=reinterpret_cast<threadgroup bfloat4*>(t.q);
    for(uint i=tid;i<512;i+=256)
        q[i]=i/32<live ? as_type<bfloat4>(query[((row+i/32)*NQ+tg.x)*32+lane]) : bfloat4(0);

    constexpr auto qk=matmul2d_descriptor(16,64,128,false,true,false);
    // Both PV operands use the same bounded inner dimension on the last block.
    constexpr auto update=matmul2d_descriptor(16,128,dynamic_length_v<int>,false,false,false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk,execution_simdgroups<8>> op;
    matmul2d<update,execution_simdgroups<8>> pv;
    auto qt=tensor(t.q,dextents<int,2>{128,16},array<int,2>{1,128});
    auto st=tensor(t.s,dextents<int,2>{64,16},array<int,2>{1,64});
    auto kd=const_cast<device bfloat*>(reinterpret_cast<device const bfloat*>(keys+base));
    auto vd=const_cast<device bfloat*>(reinterpret_cast<device const bfloat*>(values+base));
    using P=decltype(tensor(t.p,dextents<int,2>{64,16},array<int,2>{1,64}));
    using V=decltype(tensor(vd,dextents<int,2>{128,64},array<int,2>{1,128}));
    auto acc=pv.get_destination_cooperative_tensor<P,V,float>();
    #pragma unroll
    for(int i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) acc[i]=0.f;
    float peak[2]={}, mass[2]={};
    @SYNC
    for(uint b=0;b<=last;b+=64) {
        int len=int(min(64u,last+1-b));
        auto kt=tensor(kd+b*128,dextents<int,2>{128,len},array<int,2>{1,128});
        op.run(qt,kt,st);
        @SYNC
        #pragma unroll
        for(uint j=0;j<2;++j) {
            uint r=sg+8*j, i=r*64+lane;
            uint end=r<live ? min(last,c.pos[row+r])+1 : 0u;
            bool lo=b+lane<end, hi=b+lane+32<end;
            constexpr float scale=1.44269504089f*0.08838834764831845f;
            float x=lo ? t.s[i]*scale : -INFINITY;
            float z=hi ? t.s[i+32]*scale : -INFINITY;
            float m=simd_max(max(x,z));
            if(mass[j]>0) m=max(m,peak[j]);
            if(r>=live) m=0.f;
            float a=mass[j]>0 ? fast::exp2(peak[j]-m) : 0.f;
            float u=lo ? fast::exp2(x-m) : 0.f;
            float v=hi ? fast::exp2(z-m) : 0.f;
            t.p[i]=bfloat(u);
            t.p[i+32]=bfloat(v);
            peak[j]=m;
            mass[j]=mass[j]*a+simd_sum(u+v);
            if(lane==0) t.decay[r]=a;
        }
        @SYNC
        #pragma unroll
        for(int i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i))
            acc[i]*=t.decay[acc.get_multidimensional_index(i)[1]];
        auto pt=tensor(t.p,dextents<int,2>{len,16},array<int,2>{1,64});
        auto vt=tensor(vd+b*128,dextents<int,2>{128,len},array<int,2>{1,128});
        pv.run(pt,vt,acc);
    }
    @SYNC
    if(lane==0) for(uint j=0;j<2;++j)
        t.decay[sg+8*j]=mass[j]>0.f ? 1.f/mass[j] : 0.f;
    @SYNC
    auto dst=reinterpret_cast<device ushort*>(y);
    #pragma unroll
    for(int i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) {
        auto idx=acc.get_multidimensional_index(i);
        uint r=idx[1];
        if(r<live && row+r<rows)
            dst[((row+r)*NQ+tg.x)*128+idx[0]]=f32_to_bf16(acc[i]*t.decay[r]);
    }
"""
_FLASH_SIMD = """
        {
            constexpr uint N=@N, K=@K;
            uint r=sg/2*8, col=sg%2*(N/2);
            simdgroup_matrix<float,8,8> acc[N/16];
            for(uint j=0;j<N/16;j++)
                acc[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
            for(uint k=0;k<K;k+=8) {
                simdgroup_matrix<half,8,8> x,w;
                simdgroup_load(x,@X+r*K+k,K);
                #pragma unroll
                for(uint j=0;j<N/16;j++) {
                    uint n=col+j*8;
                    simdgroup_load(w,t.kv+@W);
                    simdgroup_multiply_accumulate(acc[j],x,w,acc[j]);
                }
            }
            @SYNC
            for(uint j=0;j<N/16;j++)
                simdgroup_store(acc[j],@Y+r*N+col+j*8,N);
        }
"""


def _windowed_attention(body, window, flash):
    if window is None:
        return body
    # A flash tile can contain unsorted queries. Start at the earliest
    # visible key in the tile, then mask each query independently.
    prefix = f"    constexpr uint SLIDING_WINDOW = {min(window, 1 << 29)}u;\n"
    if not flash:
        return prefix + """
    uint pos = c.pos[row];
    uint first_k = pos >= SLIDING_WINDOW ? pos - SLIDING_WINDOW + 1u : 0u;
""" + body.replace("uint t = tg.z*4+sg", "uint t = first_k+tg.z*4+sg")
    return prefix + (body.replace("for(uint b=0;", """
    uint earliest=simd_min(lane<live ? c.pos[row+lane] : CAP);
    uint first_k=earliest>=SLIDING_WINDOW ? earliest-SLIDING_WINDOW+1u : 0u;
    for(uint b=first_k;""")
        .replace("b+lane<=c.pos[row+r];", "b+lane<=c.pos[row+r] && b+lane+SLIDING_WINDOW>c.pos[row+r];")
        .replace("bool lo=b+lane<end, hi=b+lane+32<end;", """
            uint begin=end>SLIDING_WINDOW ? end-SLIDING_WINDOW : 0u;
            bool lo=b+lane>=begin && b+lane<end, hi=b+lane+32>=begin && b+lane+32<end;"""))


def _flash_attention(nax):
    if nax:
        return _FLASH_NAX.replace("@SYNC", "threadgroup_barrier(mem_flags::mem_threadgroup);")

    def mm(n,k,x,w,y):
        return (_FLASH_SIMD.replace("@N",str(n)).replace("@K",str(k))
                .replace("@X",x).replace("@W",w).replace("@Y",y))

    init = "auto out4=reinterpret_cast<threadgroup float4*>(t.kv);\n    float4 o[4]={};"
    score = _FLASH_KEYS + mm(32,128,"t.q","n*K+k,K,ulong2(0),true","t.s")
    pv = mm(128,32,"t.p","k*N+n,N","reinterpret_cast<threadgroup float*>(out4)") + _FLASH_ADD
    rescale, finish = "o[j]*=a;", _FLASH_WRITE.replace("@NUM", "o[j]")
    return (_FLASH.replace("@TYPE","half").replace("@EXTRA","").replace("@LIMIT","16384")
            .replace("@INIT",init).replace("@RESCALE",rescale).replace("@FINISH",finish)
            .replace("@SCORE",score).replace("@PV",pv)
            .replace("@SYNC","threadgroup_barrier(mem_flags::mem_threadgroup);"))



_REDUCE_ATTN = """
    static_assert(COUNT <= 32);
    float2 state = lane < COUNT ? stats[lane] : float2(-INFINITY, 0);
    float peak = simd_max(state.x);
    float weight = state.y == 0 ? 0 : fast::exp(state.x-peak);
    float total = simd_sum(weight*state.y);
    AttnF num[V] = {};
    #pragma unroll
    for (uint s = 0; s < COUNT; ++s) {
        float w = simd_shuffle(weight, ushort(s));
        #pragma unroll
        for (uint i = 0; i < V; ++i) {
            uint d = lane+32*i;
            if (d < WIDTH_KV) num[i] = fma(parts[s*WIDTH_KV+d], AttnF(w), num[i]);
        }
    }
"""
_PARTIAL = """
    // Per query head, SPLITS float2 statistics precede SPLITS aligned D-vectors.
    static_assert(SPLITS % 2 == 0);
    device float2 *out_stats = partial + qi*SPLITS*(1+D/2);
    device AttnF *out_num = reinterpret_cast<device AttnF *>(out_stats+SPLITS);
    if (lane == 0) out_stats[tg.z] = float2(peak, total);
    for (uint i = 0; i < V; ++i) {
        uint d = lane+32*i;
        if (d < WIDTH_KV) out_num[tg.z*WIDTH_KV+d] = num[i];
    }
"""
_MERGE = """
    constexpr uint COUNT = SPLITS;
    uint qi = row*NQ + tg.x;
    device const float2 *stats = partial + qi*SPLITS*(1+D/2);
    device const AttnF *parts = reinterpret_cast<device const AttnF *>(stats+SPLITS);
"""
_MERGE_WIDE = """
    // One SIMD group computes the 32 split weights and denominator once.
    // All four groups then reduce eight float4 packets per lane in parallel.
    static_assert(COUNT == 32 && WIDTH_KV == 32 && V == 1);
    threadgroup float weights[COUNT+1];
    threadgroup AttnF sums[3*32];
    static_assert(sizeof(weights) + sizeof(sums) <= 16384);
    if (sg == 0) {
        float2 state = stats[lane];
        float peak = simd_max(state.x);
        float w = state.y == 0 ? 0 : fast::exp(state.x-peak);
        weights[lane] = w;
        float total = simd_sum(w*state.y);
        if (lane == 0) weights[COUNT] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    AttnF sum = AttnF(0);
    #pragma unroll
    for (uint s = sg; s < COUNT; s += 4)
        sum = fma(parts[s*WIDTH_KV+lane], AttnF(weights[s]), sum);
    if (sg != 0) sums[(sg-1)*32+lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        sum = (sum + sums[lane]) + (sums[32+lane] + sums[64+lane]);
        y[qi*WIDTH_KV+lane] = pack_attn(sum / weights[COUNT]);
    }
"""
_MERGE_8 = """
    // Specialized zero-barrier single-SIMD-group merge for 8-split D=128 GQA decode.
    static_assert(COUNT == 8 && WIDTH_KV == 32 && V == 1);
    float2 state = lane < 8u ? stats[lane] : float2(-INFINITY, 0.0f);
    float peak = simd_max(state.x);
    float weight = state.y == 0.0f ? 0.0f : fast::exp(state.x - peak);
    float total = simd_sum(weight * state.y);
    AttnF num = AttnF(0);
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) {
        float w = simd_shuffle(weight, ushort(s));
        num = fma(parts[s * 32u + lane], AttnF(w), num);
    }
    y[qi * 32u + lane] = pack_attn(num / total);
"""
_FINISH = """
    for (uint i = 0; i < V; ++i) {
        uint d = lane+32*i;
        if (d < WIDTH_KV) y[qi*WIDTH_KV+d] = pack_attn(num[i]/total);
    }
"""


_NAX_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template <uint Width> struct Q4WeightTilesFor {
    alignas(16) bfloat ws[2*64*Width];
};
using Q4WeightTiles = Q4WeightTilesFor<64>;
static_assert(sizeof(Q4WeightTiles) == 16384);
static_assert(sizeof(Q4WeightTilesFor<32>) == 8192);
"""

_NAX_PRIME = """
        constexpr uint THREADS = SG*32, PACKETS = THREADS/WIDTH, WORDS = 8/PACKETS;
        static_assert(PACKETS*WIDTH == THREADS && sizeof(*words) == WORDS*sizeof(uint));
        ulong group = ulong(col0+plane*N+tid/PACKETS)*(K/64) + k_start/64;
        auto next_packet = words[group*PACKETS+tid%PACKETS];
        ushort next_scale = scales[group], next_bias = biases[group];
"""
_NAX_UNPACK = """\
            #pragma unroll
            for (uint j = 0; j < WORDS; ++j) {
                uint w = packet[j];
                w4[tid*WORDS*2+2*j] = bfloat4(fma(nibbles(w), s, b));
                w4[tid*WORDS*2+2*j+1] = bfloat4(fma(nibbles(w >> 16), s, b));
            }
"""
_NAX_Q4 = """
            auto packet = next_packet;
            float4 s = float4(bf16_to_f32(next_scale));
            float4 b = float4(bf16_to_f32(next_bias));
            if (k0+64 < k_end) {
                ++group;
                next_packet = words[group*PACKETS+tid%PACKETS];
                next_scale = scales[group];
                next_bias = biases[group];
            }
""" + _NAX_UNPACK
_NAX_DENSE = """
            #pragma unroll
            for (uint i = tid; i < WIDTH*16; i += SG*32)
                w4[i] = as_type<bfloat4>(words[ulong(col0+i/16)*(K/4)+k0/4+i%16]);
"""
_NAX_BODY = """
    static_assert(sizeof(t) <= 24576);
    static_assert(K%64 == 0 && N%64 == 0);
    uint col0 = tg.x*WIDTH, live = min(M, rows-row);
    constexpr auto desc = matmul2d_descriptor(M, WIDTH, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    threadgroup bfloat *ws = t.ws;
    auto xs = const_cast<device bfloat*>(
        reinterpret_cast<device const bfloat*>(x) + ulong(row)*K);
    using MatX = decltype(tensor(xs, dextents<int,2>{64,int(live)}, array<int,2>{1,K}));
    using MatW = decltype(tensor(ws, dextents<int,2>{64,int(WIDTH)}, array<int,2>{1,64}));
    using Acc = decltype(op.template get_destination_cooperative_tensor<MatX,MatW,float>());
    @SAVED
    for (uint plane = tg.z/SK; plane < tg.z/SK+PLANES; ++plane) {
        @PRIME
        Acc acc;
        #pragma unroll
        for (int j = 0; j < acc.get_capacity(); ++j)
            if (acc.is_valid_element(j)) acc[j] = 0.f;
        for (uint k0 = k_start; k0 < k_end; k0 += 64) {
            auto tile = ws + ((k0/64)&1)*(64*WIDTH);
            auto w4 = reinterpret_cast<threadgroup bfloat4 *>(tile);
            @WEIGHTS
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto lx = tensor(xs+k0, dextents<int,2>{64,int(live)}, array<int,2>{1,K});
            auto rw = tensor(tile, dextents<int,2>{64,int(WIDTH)}, array<int,2>{1,64});
            op.run(lx, rw, acc);
        }
        @EPILOGUE
        #pragma unroll
        for (int j = 0; j < acc.get_capacity(); ++j) if (acc.is_valid_element(j)) {
            auto idx = acc.get_multidimensional_index(j);
            uint col = col0+idx[0], r = idx[1];
            if (r < live && col < N && active_row(c,row+r)) {
                uint dst = (row+r)*N+col;
                float v = acc[j];
                @STORE
            }
        }
        @SYNC
    }
"""
_NAX_GATE = """
                if (plane == 0) saved[j] = v;
                else {
                    float g = bf16_to_f32(f32_to_bf16(saved[j]));
                    float u = bf16_to_f32(f32_to_bf16(v));
                    y[dst] = f32_to_bf16((g / (1.0f + fast::exp(-g))) * u);
                }
"""
_NAX_GATE_MEM = """
                if (plane == 0) y[dst] = f32_to_bf16(v);
                else {
                    float g = bf16_to_f32(y[dst]);
                    float u = bf16_to_f32(f32_to_bf16(v));
                    y[dst] = f32_to_bf16((g / (1.0f + fast::exp(-g))) * u);
                }
"""
_NAX_HEAD = """
                f[r*WIDTH+idx[0]] = candidate(c,col,v);
                if (c.flags & 1u) logits[dst] = v;
"""
_NAX_HEAD_STAGE = """
        // Retire the last weight tile before reusing its storage for scores.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        static_assert(M*WIDTH*sizeof(float) <= sizeof(t.ws));
        auto f = reinterpret_cast<threadgroup float *>(t.ws);
"""
_NAX_REDUCE = """
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto scores = reinterpret_cast<threadgroup float *>(t.ws);
    for (uint r = sg; r < live; r += SG) {
        if (!active_row(c,row+r)) continue;
        float a = scores[r*WIDTH+lane];
        float b = (WIDTH == 64) ? scores[r*WIDTH+lane+32] : -INFINITY;
        float peak = simd_max(max(a,b));
        uint id = simd_min(a == peak ? lane : ((WIDTH == 64 && b == peak) ? lane+32 : WIDTH));
        if (lane == 0)
            candidates[(row+r)*(N/WIDTH)+tg.x] = uint2(as_type<uint>(peak), col0+id);
    }
"""


def _nax_simdgroups(rows, width):
    return 4 if rows == 64 or width == 32 else 8


def _nax_projection(kind, k, n, quantized, split_k=1, *, rows=16, width=64,
                    fused_residual=False):
    gate, head = kind == "gate_up", kind == "lm_head"
    barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);"
    planes = 2 if gate and split_k == 1 else 1
    prefix = f"""
    constexpr uint K = {k}, N = {n}, PLANES = {planes}, SK = {split_k}, M = {rows};
    constexpr uint SG = {_nax_simdgroups(rows, width)};
    constexpr uint WIDTH = {width};
    threadgroup Q4WeightTilesFor<WIDTH> t;
    uint k_start = SK > 1 ? (tg.z % SK) * (K / SK) : 0u;
    uint k_end = SK > 1 ? k_start + (K / SK) : K;
"""
    if split_k > 1:
        store = "sk_out[ulong(tg.z) * rows * N + dst] = v;"
    else:
        residual = "y[dst] = f32_to_bf16(bf16_to_f32(y[dst]) + v);" if fused_residual else _RESIDUAL
        store = {"qkv": "y[dst] = f32_to_bf16(v);", "gate_up": _NAX_GATE_MEM if rows >= 64 else _NAX_GATE,
                 "lm_head": _NAX_HEAD, "router": "y[dst] = v;"}.get(kind, residual)
    # An odd number of K groups can end and restart on the same buffer.
    sync = barrier if planes == 2 and k % 128 else ""
    body = (_NAX_BODY.replace("@PRIME", _NAX_PRIME if quantized else "")
            .replace("@EPILOGUE", _NAX_HEAD_STAGE if head else "")
            .replace("@WEIGHTS", _NAX_Q4 if quantized else _NAX_DENSE)
            .replace("@SAVED", "Acc saved;" if planes == 2 and rows < 64 else "")
            .replace("@STORE", store).replace("@SYNC", sync))
    return prefix + body + (_NAX_REDUCE if head else "")

# Each half-buffer stores [row block, K block, 8, 8]. Loads of both
# operands therefore use an 8-half pitch, including the transposed operand.
# M=64: 8 FP32 accumulator matrices per SIMD group. M=16: 4 per group.
_SIMD_TILE = """
    using Input = simdgroup_matrix<half, 8, 8>;
    using Mat = simdgroup_matrix<float, 8, 8>;
    constexpr uint THREADS = M == 16 ? 128 : 256;
    constexpr uint COLS = M <= 32 ? 2 : 4;
    constexpr uint BK = 32, WORDS = 256/THREADS;
    threadgroup float4 tile[(M+64)*BK*2/8];
    threadgroup float *t = reinterpret_cast<threadgroup float *>(tile);
    static_assert(sizeof(tile) <= 16384 && sizeof(tile) >= M*64*sizeof(float));
    uint col0 = tg.x*64, live = min(M, rows-row);
    uint i = sg/(8/COLS)*16, j = sg%(8/COLS)*8*COLS;
    uint start = (tg.z%SK)*(K/SK), end = start+K/SK;
    @SAVED
    for (uint plane=tg.z/SK; plane<tg.z/SK+PLANES; ++plane) {
        Mat acc[2][COLS];
        #pragma unroll
        for (uint m=0; m<2; ++m)
            for (uint n=0; n<COLS; ++n)
                acc[m][n] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        // Each SIMD group fetches four words for each of eight output
        // columns. Reuse the affine pair across both halves of each group.
        uint packet[WORDS];
        ushort scale[WORDS], bias[WORDS];
        uint col = lane/4, word = lane%4;
        ulong base = ulong(plane*N+col0+sg*8+col)*(K/64);
        #pragma unroll
        for (uint w=0; w<WORDS; ++w) {
            ulong g = base + w*(THREADS/4)*(K/64) + start/64;
            packet[w] = words[g*8+word];
            scale[w] = scales[g];
            bias[w] = biases[g];
        }
        for (uint k0=start; k0<end; k0+=64) {
            #pragma unroll
            for (uint h=0; h<2; ++h) {
                auto xs = reinterpret_cast<threadgroup half *>(tile)+h*(M+64)*BK;
                auto ws = xs+M*BK;
                #pragma unroll
                for (uint d=tid; d<M*8; d+=THREADS) {
                    // Read eight adjacent packets per row, scatter into 8x8 blocks.
                    uint r = d/8, k = d%8;
                    uint src = (row+r)*(K/4)+k0/4+h*8+k;
                    uint dst = (r/8)*64 + (k/2)*16 + (r%8)*2 + k%2;
                    reinterpret_cast<threadgroup half4 *>(xs)[dst] =
                        r < live ? half4(unpack4(x[src])) : half4(0);
                }
                #pragma unroll
                for (uint w=0; w<WORDS; ++w) {
                    uint q = packet[w];
                    float4 s = float4(bf16_to_f32(scale[w])), b = float4(bf16_to_f32(bias[w]));
                    ulong g = base + w*(THREADS/4)*(K/64) + k0/64;
                    if (h == 0) {
                        packet[w] = words[g*8+4+word];
                    } else if (k0+64 < end) {
                        packet[w] = words[(g+1)*8+word];
                        scale[w] = scales[g+1];
                        bias[w] = biases[g+1];
                    }
                    uint block = sg + w*(THREADS/32);
                    auto dst = reinterpret_cast<threadgroup half4 *>(ws) + block*64 + word*16 + col*2;
                    float4 lo = fma(nibbles(q),s,b), hi = fma(nibbles(q>>16),s,b);
                    dst[0] = half4(@RAW_WEIGHT ? lo : unpack4(pack4_bf16(lo)));
                    dst[1] = half4(@RAW_WEIGHT ? hi : unpack4(pack4_bf16(hi)));
                }
                // Publishing this half also retires reads of the other half.
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint z=0; z<BK/8; ++z) {
                    Input ax[2], bw[COLS];
                    #pragma unroll
                    for (uint m=0; m<2; ++m)
                        simdgroup_load(ax[m], xs+(i+8*m)*BK+z*64, 8);
                    #pragma unroll
                    for (uint n=0; n<COLS; ++n)
                        simdgroup_load(bw[n], ws+(j+8*n)*BK+z*64, 8, ulong2(0), true);
                    #pragma unroll
                    for (uint m=0; m<2; ++m)
                        for (uint n=0; n<COLS; ++n)
                            simdgroup_multiply_accumulate(acc[m][n],ax[m],bw[n],acc[m][n]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m=0; m<2; ++m)
            for (uint n=0; n<COLS; ++n)
                simdgroup_store(acc[m][n], t+(i+8*m)*64+j+8*n, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        @OUTPUT
        if (PLANES == 2) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""
_SIMD_WRITE = """
        #pragma unroll
        for (uint d=tid; d<M*16; d+=THREADS) {
            if (d/16 >= live || !active_row(c,row+d/16)) continue;
            uint dst = (row+d/16)*(N/4)+col0/4+d%16;
            float4 v = tile[d];
            @STORE
        }
"""
_SIMD_HEAD = """
        for (uint r=sg; r<live; r+=(THREADS/32)) {
            if (!active_row(c,row+r)) continue;
            float a=t[r*64+lane], b=t[r*64+lane+32];
            if (c.flags & 1u) {
                logits[(row+r)*N+col0+lane] = a;
                logits[(row+r)*N+col0+lane+32] = b;
            }
            a=candidate(c,col0+lane,a);
            b=candidate(c,col0+lane+32,b);
            float peak=simd_max(max(a,b));
            uint id=simd_min(a==peak ? lane : (b==peak ? lane+32 : 64u));
            if (lane==0) candidates[(row+r)*(N/64)+tg.x] = uint2(as_type<uint>(peak),col0+id);
        }
"""


def _simd_projection(kind, k, n, tile, fused_residual, sk, *, prefill=False):
    gate = kind == "gate_up" and sk == 1
    prefix = f"    constexpr uint K = {k}, N = {n}, M = {tile}, SK = {sk}, PLANES = {2 if gate else 1};\n"
    saved = "ushort4 saved[M*16/THREADS];" if gate else ""
    if sk > 1:
        store = "reinterpret_cast<device float4 *>(sk_out)[tg.z*rows*(N/4)+dst] = v;"
    elif gate:
        store = """
            if (plane == 0) saved[d/THREADS] = pack4_bf16(v);
            else {
                float4 g = unpack4(saved[d/THREADS]), u = unpack4(pack4_bf16(v));
                y[dst] = pack4_bf16((g / (1.0f + fast::exp(-g))) * u);
            }"""
    elif kind == "qkv":
        store = "y[dst] = pack4_bf16(v);"
    else:
        value = "v" if fused_residual else "unpack4(pack4_bf16(v))"
        store = f"y[dst] = pack4_bf16(unpack4(y[dst]) + {value});"
    output = _SIMD_HEAD if kind == "lm_head" else _SIMD_WRITE.replace("@STORE", store)
    # Preserve the wide prefill BF16 rounding fence even on short prompts.
    raw = "false" if prefill and tile == 16 else "M == 16"
    return prefix + _SIMD_TILE.replace("@SAVED", saved).replace("@OUTPUT", output).replace("@RAW_WEIGHT", raw)

_RESIDUAL = "y[dst] = f32_to_bf16(bf16_to_f32(y[dst]) + bf16_to_f32(f32_to_bf16(v)));"


_GATE_COMBINE = """
    y[dst] = pack4_bf16((g / (1.0f + fast::exp(-g))) * u);
"""


def _reduce_projection(kind, n, split_k):
    # FP32 partials are laid out as [plane, split, live row, channel].
    body = f"""
    constexpr uint V = {n//4};
    uint i = tg.x*256 + tid;
    if (i >= V) return;
    uint dst = row*V + i;
    constexpr uint SK = {split_k};
    float4 v = float4(0);
    #pragma unroll
    for (uint s = 0; s < SK; ++s)
        v += sk_in[s*rows*V + dst];
"""
    if kind == "gate_up":
        return body + """
    float4 other = float4(0);
    #pragma unroll
    for (uint s = SK; s < 2*SK; ++s)
        other += sk_in[s*rows*V + dst];
    float4 g = unpack4(pack4_bf16(v)), u = unpack4(pack4_bf16(other));
""" + _GATE_COMBINE
    if kind != "qkv":
        body += "    v = unpack4(y[dst]) + unpack4(pack4_bf16(v));\n"
    return body + "    y[dst] = pack4_bf16(v);\n"


# For each 32-channel packet, accumulate the raw code dot product and
# activation sum separately. The affine pair is applied once per packet.
_Q4_DOT = """
    for (uint k = lane*32; k < K; k += 1024) {
        uint4 packet[OUT] = {};
        float scale[OUT] = {}, bias[OUT] = {};
        #pragma unroll
        for (uint o = 0; o < OUT; ++o) {
            uint col = col0 + o%R;
            if (N%(4*R) && col >= N) continue;
            ulong wrow = col + (tg.z+o/R)*N;
            @LOAD_PACKET
            ulong group = wrow*((K+63)/64) + k/64;
            scale[o] = bf16_to_f32(scales[group]);
            bias[o] = bf16_to_f32(biases[group]);
        }
@DOT
    }
"""
_Q4_DOT_ROWS = """        #pragma unroll
        for (uint r = 0; r < TILE; ++r) {
            if (r >= live) continue;
            float4 sx = float4(0);
            float qx[OUT] = {};
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                if (K%32 && k+8*j >= K) break;
                uint a = (row+r)*(K/4) + k/4 + j*2;
                float4 x0 = unpack4(x[a]), x1 = unpack4(x[a+1]);
                sx += x0+x1;
                #pragma unroll
                for (uint o = 0; o < OUT; ++o) {
                    uint w = packet[o][j];
                    qx[o] += dot(x0,nibbles(w)) + dot(x1,nibbles(w>>16));
                }
            }
            float sum = dot(sx,float4(1));
            #pragma unroll
            for (uint o=0; o<OUT; ++o)
                acc[o][r] += fma(scale[o],qx[o],bias[o]*sum);
        }"""
# Keep the larger accumulator set local to M=4. Decode each weight word
# once for all live rows, preserving the per-row packet summation order.
_Q4_DOT_M4 = """        float4 sx[TILE] = {};
        float qx[OUT][TILE] = {};
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            if (K%32 && k+8*j >= K) break;
            float4 lo[OUT], hi[OUT];
            #pragma unroll
            for (uint o = 0; o < OUT; ++o) {
                uint w = packet[o][j];
                lo[o] = nibbles(w);
                hi[o] = nibbles(w>>16);
            }
            #pragma unroll
            for (uint r = 0; r < TILE; ++r) {
                if (r >= live) continue;
                uint a = (row+r)*(K/4) + k/4 + j*2;
                float4 x0 = unpack4(x[a]), x1 = unpack4(x[a+1]);
                sx[r] += x0+x1;
                #pragma unroll
                for (uint o = 0; o < OUT; ++o)
                    qx[o][r] += dot(x0,lo[o]) + dot(x1,hi[o]);
            }
        }
        #pragma unroll
        for (uint r = 0; r < TILE; ++r) {
            if (r >= live) continue;
            float sum = dot(sx[r],float4(1));
            #pragma unroll
            for (uint o = 0; o < OUT; ++o)
                acc[o][r] += fma(scale[o],qx[o][r],bias[o]*sum);
        }"""
# Fast exact-TILE M=4 Q4 decode with register-tight 16-bit half4 nibble storage
# (exact for integers 0..15) and branchless FP32 dot + float4 sx (immune to FP16
# 65504 overflow up to 3.4e38, exact affine cancellation, zero cross-row coupling).
_Q4_DOT_M4_H4 = """        if (live == TILE) {
            float4 sx[TILE] = {};
            float qx[OUT][TILE] = {};
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                half4 lo[OUT], hi[OUT];
                #pragma unroll
                for (uint o = 0; o < OUT; ++o) {
                    uint w = packet[o][j];
                    lo[o] = half4(nibbles(w));
                    hi[o] = half4(nibbles(w>>16));
                }
                #pragma unroll
                for (uint r = 0; r < TILE; ++r) {
                    uint a = (row+r)*(K/4) + k/4 + j*2;
                    float4 fx0 = unpack4(x[a]), fx1 = unpack4(x[a+1]);
                    sx[r] += fx0 + fx1;
                    #pragma unroll
                    for (uint o = 0; o < OUT; ++o)
                        qx[o][r] += dot(fx0, float4(lo[o])) + dot(fx1, float4(hi[o]));
                }
            }
            #pragma unroll
            for (uint r = 0; r < TILE; ++r) {
                float sum = dot(sx[r], float4(1));
                #pragma unroll
                for (uint o = 0; o < OUT; ++o)
                    acc[o][r] += fma(scale[o], qx[o][r], bias[o]*sum);
            }
        } else {
""" + _Q4_DOT_M4 + "\n        }"
# Exact-TILE bfloat4-unpacked / float4-dot M=2/M=4 fast path (float4 sx preserves
# exact affine cancellation; 3.4e38 range — 100% immune to FP16 overflow).
_Q4_DOT_M2_BF4 = """        if (live == TILE) {
            float4 sx[TILE] = {};
            float qx[OUT][TILE] = {};
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                bfloat4 lo[OUT], hi[OUT];
                #pragma unroll
                for (uint o = 0; o < OUT; ++o) {
                    uint w = packet[o][j];
                    lo[o] = bfloat4(nibbles(w));
                    hi[o] = bfloat4(nibbles(w>>16));
                }
                #pragma unroll
                for (uint r = 0; r < TILE; ++r) {
                    uint a = (row+r)*(K/4) + k/4 + j*2;
                    float4 x0 = unpack4(x[a]), x1 = unpack4(x[a+1]);
                    sx[r] += x0 + x1;
                    #pragma unroll
                    for (uint o = 0; o < OUT; ++o)
                        qx[o][r] += dot(x0, float4(lo[o])) + dot(x1, float4(hi[o]));
                }
            }
            #pragma unroll
            for (uint r = 0; r < TILE; ++r) {
                float sum = dot(sx[r], float4(1));
                #pragma unroll
                for (uint o = 0; o < OUT; ++o)
                    acc[o][r] += fma(scale[o], qx[o][r], bias[o]*sum);
            }
        } else {
""" + _Q4_DOT_M4 + "\n        }"
_Q4_DOT_M4_BF4 = _Q4_DOT_M2_BF4
_TAIL_PACKET = """
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                if (k+8*j < K) packet[o][j] = words[wrow*(K/8)+k/8+j];
"""
_DENSE_DOT = """
    for (uint k = lane; k < K/4; k += 32) {
        #pragma unroll
        for (uint o = 0; o < R; ++o) {
            if (col0+o >= N) continue;
            float4 w = unpack4(words[ulong(col0+o)*(K/4)+k]);
            #pragma unroll
            for (uint r = 0; r < TILE; ++r)
                if (r < live) acc[o][r] += dot(w, unpack4(x[(row+r)*(K/4)+k]));
        }
    }
"""

_HEAD = """
    constexpr uint PANEL = 4*R, PANELS = (N+PANEL-1)/PANEL;
    threadgroup float scores[TILE*PANEL];
    static_assert(sizeof(scores) <= 16384);
    #pragma unroll
    for (uint o = 0; o < R; ++o) {
        uint col = col0+o;
        #pragma unroll
        for (uint r = 0; r < TILE; ++r) {
            if (r >= live || !active_row(c,row+r)) continue;
            float v = simd_sum(acc[o][r]);
            if (lane == 0) {
                scores[r*PANEL+sg*R+o] = candidate(c,col,v);
                if ((c.flags & 1u) && col < N) logits[(row+r)*N+col] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < live && active_row(c,row+tid)) {
        uint best = 0;
        for (uint j = 1; j < PANEL; ++j)
            if (scores[tid*PANEL+j] > scores[tid*PANEL+best]) best = j;
        candidates[(row+tid)*PANELS+tg.x] = uint2(as_type<uint>(scores[tid*PANEL+best]), tg.x*PANEL+best);
    }
"""
_ARGMAX = """
    threadgroup float scores[8];
    threadgroup uint ids[8];
    static_assert(sizeof(scores) + sizeof(ids) <= 16384);
    float best = -INFINITY;
    uint id = VOCAB;
    for (uint i = tid; i < PANELS; i += 256) {
        uint2 pair = candidates[row*PANELS+i];
        float value = as_type<float>(pair.x);
        if (value > best || (value == best && pair.y < id)) {
            best = value;
            id = pair.y;
        }
    }
    float peak = simd_max(best);
    uint chosen = simd_min(best == peak ? id : VOCAB);
    if (lane == 0) {
        scores[sg] = peak;
        ids[sg] = chosen;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        peak = simd_max(lane < 8 ? scores[lane] : -INFINITY);
        chosen = simd_min(lane < 8 && scores[lane] == peak ? ids[lane] : VOCAB);
        if (lane == 0) result[row] = isfinite(peak) ? int(chosen) : -1;
    }
"""


def _projection(kind, k, n, tile, quantized, outputs, *, fuse_gate, dot_mode="f32"):
    body = f"""
    constexpr uint K = {k}, N = {n}, TILE = {tile}, R = {outputs}, OUT = {outputs*(2 if fuse_gate else 1)};
    uint live = TILE == 1 ? 1u : min(TILE, rows-row);
    uint col0 = (tg.x*4+sg)*R;
    float acc[OUT][TILE] = {{}};
"""
    load = _TAIL_PACKET if k % 32 else "packet[o] = words[wrow*(K/32)+k/32];"
    if tile in (2, 4) and k % 32 == 0 and dot_mode == "h4":
        dot = _Q4_DOT_M4_H4
    elif tile in (2, 4) and k % 32 == 0 and dot_mode == "bf4":
        dot = _Q4_DOT_M2_BF4
    elif tile in (2, 4):
        dot = _Q4_DOT_M4
    else:
        dot = _Q4_DOT_ROWS
    body += _Q4_DOT.replace("@LOAD_PACKET", load).replace("@DOT", dot) if quantized else _DENSE_DOT
    if kind == "lm_head":
        # The shared M=1 kernel consumes the last prefill row but returns one prediction.
        return body + ("    row = 0;\n" if tile == 1 else "") + _HEAD
    if fuse_gate:
        epilogue = """
            float u = bf16_to_f32(f32_to_bf16(simd_sum(acc[R+o][r])));
            float g = bf16_to_f32(f32_to_bf16(v));
            if (lane == 0) y[dst] = f32_to_bf16((g / (1.0f + fast::exp(-g))) * u);"""
    elif kind == "gate_up":
        epilogue = "if (lane == 0) sk_out[tg.z*rows*N+dst] = v;"
    else:
        epilogue = "if (lane == 0) " + ("y[dst] = f32_to_bf16(v);" if kind == "qkv" else _RESIDUAL)
    return body + """
    #pragma unroll
    for (uint o = 0; o < R; ++o) {
        if (N%(4*R) && col0+o >= N) continue;
        #pragma unroll
        for (uint r = 0; r < TILE; ++r) {
            if (r >= live || !active_row(c,row+r)) continue;
            uint dst = (row+r)*N + col0+o;
            float v = simd_sum(acc[o][r]);
            """ + epilogue + """
        }
    }
"""


def _panel_width(kind, tile, k, n, use_nax=False, quantized=True):
    if k % 64 == n % 64 == 0 and ((use_nax and tile in (4, 16, 32, 64))
                                  or (quantized and tile in (16, 32, 64))):
        return 64
    if tile == 1:
        return 16 if kind == "lm_head" else 8 if kind == "gate_up" or n > 6144 else 4
    if tile in (2, 4):
        return 16 if kind == "lm_head" else 8
    return 4


@lru_cache(maxsize=4)
def _metal4_regime_solver(use_nax: bool) -> BatchRegimeSolver:
    """Build Metal 4 Apple10 BatchRegimeSolver from frozen A0 apple10_m5u_caps()."""
    base = apple10_m5u_caps()
    vec_h4, vec_f32, mat, direct, grouped, attn = base.kernels
    kernels = [
        # Fast M=4 SIMT (not FP16-overflow-safe in A0; solver skips when overflow_sensitive=True).
        replace(vec_h4, op_kinds=("dense_proj",), n_align=8, k_align=64, bn_choices=(8, 16)),
        # Overflow-safe SIMT (M=1,2,4,8; overflow_sensitive down_proj routes here -> bf4/f32).
        replace(vec_f32, op_kinds=("dense_proj",), n_align=4, k_align=64, bn_choices=(8, 16)),
        # lm_head SIMT: exact M=1,2; M=4/8 carries 2x argmax panel & R=4 register cost vs NAX W32.
        replace(vec_f32, symbol="hf_lm_head_simt", op_kinds=("lm_head",), n_align=1, k_align=64,
                bm_choices=(1, 2), bn_choices=(16,)),
        replace(vec_f32, symbol="hf_lm_head_simt_m4", op_kinds=("lm_head",), n_align=1, k_align=64,
                bm_choices=(4, 8), bn_choices=(16,), priority_bias_us=20.0),
    ]
    if use_nax:
        # Apple10 NAX matmul2d uses bfloat inputs -> float accumulators (FP16-overflow-safe).
        kernels.append(replace(
            mat, symbol="hf_simd_nax", op_kinds=("dense_proj",),
            bm_choices=(16, 32, 64), bn_choices=(32, 64), n_align=64, k_align=64,
            overflow_safe_fp16=True,
        ))
        kernels.append(replace(
            mat, symbol="hf_lm_head_nax", op_kinds=("lm_head",),
            bm_choices=(16, 32, 64), bn_choices=(32, 64), split_k_choices=(1,),
            n_align=64, k_align=64, overflow_safe_fp16=True,
        ))
    else:
        # _SIMD_TILE narrows activations to half4, so it is NOT FP16-overflow-safe.
        kernels.append(replace(
            mat, symbol="hf_simd_tile", op_kinds=("dense_proj", "lm_head"),
            bm_choices=(16,), bn_choices=(64,), bk_choices=(64,), n_align=64, k_align=64,
            overflow_safe_fp16=False,
        ))
    kernels.extend((direct, grouped, attn))
    return BatchRegimeSolver(replace(base, kernels=tuple(kernels)))


@lru_cache(maxsize=512)
def _solve_decode_bucket(kind: str, bucket_rows: int, k: int, n: int,
                         use_nax: bool, quantized: bool, dense_nax: bool):
    """Cached BatchRegimeSolver query + realizable Metal 4 contraction geometry."""
    head = (kind == "lm_head")
    overflow_sensitive = (kind == "down_proj")

    if k % 64 == 0 and (head or n % 4 == 0):
        op = "lm_head" if head else "dense_proj"
        n_dims = (n, n) if kind == "gate_up" else (n,)
        quant = "q4_g64" if quantized else "bf16"
        query = RegimeQuery(op, bucket_rows, n_dims, k, quant,
                            overflow_sensitive=overflow_sensitive)
        run = _metal4_regime_solver(use_nax).solve(query).runs[0]

        if bucket_rows == 1:
            panel = _panel_width(kind, 1, k, n, use_nax, quantized)
            return ("simt", 1, panel, 4, 1, "f32")
        if bucket_rows == 2:
            if not head and quantized and n % 8 == 0:
                return ("simt", 2, 8, 4, 1, "bf4")
            panel = _panel_width(kind, 2, k, n, use_nax, quantized)
            return ("simt", 2, panel, 4, 1, "f32")
        if bucket_rows == 4:
            if not head and quantized and run.engine_family == "simt_vec" and n % 8 == 0:
                if use_nax:
                    dot_mode = "h4" if run.symbol == "hf_gemv_m4_h4" else "bf4"
                    # Single-plane projections (qkv/o_proj/down_proj) use R=4 (width=16, OUT=4,
                    # matching fused gate_up's register footprint) to halve L2/SLC activation
                    # rereads when N/16 >= 128 TGs AND either activation rows exceed L1 (K>=16384)
                    # or wave occupancy on Apple10 cores is non-regressing (avoids tail-wave waste).
                    width = 8
                    if kind != "gate_up" and n % 16 == 0 and n >= 2048:
                        cores = apple10_m5u_caps().cores
                        g16, g8 = n // 16, n // 8
                        eta16 = g16 / (math.ceil(g16 / cores) * cores)
                        eta8 = g8 / (math.ceil(g8 / cores) * cores)
                        if k >= 16384 or eta16 >= eta8:
                            width = 16
                else:
                    dot_mode = "f32"
                    width = 8
                return ("simt", 4, width, 4, 1, dot_mode)
            if head and use_nax and run.engine_family == "simd_mat" and n % 64 == 0:
                return ("nax", 16, 32, 4, 1, "nax")
            if head or not use_nax:
                panel = _panel_width(kind, 4, k, n, False, quantized)
                return ("simt", 4, panel, 4, 1, "f32")

    panel = _panel_width(kind, bucket_rows, k, n, use_nax, quantized)
    if use_nax and panel in (32, 64) and k % 64 == n % 64 == 0:
        if dense_nax and bucket_rows <= 16:
            w, m, sg = (64, 16, 8) if head else (32, 16, 4)
        elif dense_nax:
            w, m = 64, (32 if bucket_rows == 32 else 64)
            sg = _nax_simdgroups(m, w)
        else:
            m = max(16, bucket_rows)
            w, sg = 64, _nax_simdgroups(m, 64)
        sk = 1
        if not head and k % 256 == 0:
            sk = 4 if (dense_nax and kind == "gate_up" and bucket_rows <= 16) else (2 if kind == "gate_up" else 4)
        return ("nax", m, w, sg, sk, "nax")
    tile = min(bucket_rows, 16)
    simd = (not use_nax) and panel == 64
    sk = 2 if (simd and kind == "gate_up" and k % 256 == 0) else (4 if (simd and not head and k % 256 == 0) else 1)
    return ("simd" if simd else "simt", tile, panel, 4, sk, "f32")


def select_decode_contraction(kind, rows, k, n, *, use_nax=False, quantized=True,
                              dense_nax=False, model_type=None):
    """Select continuous live-row contraction mode via BatchRegimeSolver(apple10_m5u_caps()).

    Uses only alignment & capability predicates (zero model-name or width-cap gates):
    - B=1: SIMT M1 (zero SK, zero NAX staging).
    - B=2 (quantized, K%64==0, N%8==0): SIMT M2 R2 BF4 (0% wasted rows, overflow-immune).
    - B=4 (dense body, quantized, K%64==0, N%8==0): BatchRegimeSolver routes overflow_sensitive
      down_proj to overflow-immune SIMT M4 R2 BF4 and other projections to overflow-guarded
      SIMT M4 R2 H4 (0% wasted M-tile, 0 SK, zero model-name gate).
    - B=4 (lm_head): BatchRegimeSolver prices NAX M16 W32 SG4 SK1 (when K%64==N%64==0) vs SIMT M4.
    - B>=16 (aligned K%64==N%64==0): NAX M16 W32 SK4 (dense_nax <=16), M32/M64 W64 SK4/2.
    """
    del model_type  # Dispatch depends solely on capability & alignment predicates, never model_type.
    live_rows = max(1, int(rows))
    buckets = DENSE_NAX_BUCKETS if dense_nax else DECODE_BUCKETS
    bucket_rows = next((w for w, _ in buckets if live_rows <= w), buckets[-1][0])
    engine, tile, width, simdgroups, split_k, dot_mode = _solve_decode_bucket(
        kind, bucket_rows, int(k), int(n), bool(use_nax), bool(quantized), bool(dense_nax))
    return dict(engine=engine, tile=tile, width=width, simdgroups=simdgroups,
                split_k=split_k, dot_mode=dot_mode, live_m_util=min(1.0, live_rows / tile))


def compute_dependency_barriers(epochs, slots, *, region_sizes=None, indirect_slot_ids=(),
                                rcb_slot=None):
    """Assign minimal sound Metal 4 pre_barrier codes from true buffer dependencies.

    Barrier codes (matching runner.cpp):
      0 = NONE (no hazard since previous barrier)
      1 = EXEC_WAR (execution-only ordering for WAR/WAW without un-flushed RAW)
      2 = DEVICE_RAW (full execution + device visibility for RAW, atomic, or indirect_grid)

    Compute-only analyzer: rejects non-launch (blit) ops so callers cannot
    silently elide BLIT_TO_DISPATCH barriers. Implicitly registers reads of
    rcb_slot when uses_rcb is true (matching runner.cpp argument 30).
    """
    slot_map = {s["slot_id"]: s for s in slots}
    sizes = region_sizes or {}
    ind_slots = set(indirect_slot_ids)

    def span(sid, off):
        n = sizes.get((sid, off))
        if n is None:
            s = slot_map[sid]
            n = max(1, int(s["nbytes"]) - int(off))
        return (int(sid), int(off), int(off) + int(n))

    def overlaps(a, b):
        return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]

    def any_overlap(xs, ys):
        return any(overlaps(x, y) for x in xs for y in ys)

    # Writes since last DEVICE_RAW barrier (require visibility flush before read or WAW).
    pending_raw_writes = []
    # Writes and reads since last execution barrier (EXEC_WAR or DEVICE_RAW).
    pending_exec_writes = []
    pending_exec_reads = []
    codes = []
    n_none = n_war = n_raw = 0

    for epoch in epochs:
        reads, writes, atomics = [], [], []
        force_device_raw = False
        for op in epoch["ops"]:
            if op.get("kind", "launch") != "launch":
                raise ValueError(f"compute_dependency_barriers rejects non-launch op kind={op.get('kind')!r}")
            if rcb_slot is not None and op.get("uses_rcb", True):
                rcb_s = slot_map.get(rcb_slot)
                if rcb_s is not None and rcb_s["storage"] != 0:
                    reads.append(span(rcb_slot, 0))
            for b in op.get("bindings", ()):
                sid = b["slot_id"]
                slot = slot_map.get(sid)
                if slot is None or slot["storage"] == 0:
                    continue
                iv = span(sid, b["byte_offset"])
                acc = b.get("access", "read")
                if acc == "read":
                    reads.append(iv)
                elif acc == "atomic_add":
                    writes.append(iv)
                    atomics.append(iv)
                else:
                    writes.append(iv)
            ig = op.get("indirect_grid")
            if ig is not None:
                # runner.cpp:414 strictly enforces DEVICE_RAW for indirect_grid launches.
                force_device_raw = True
                reads.append(span(ig["slot_id"], ig["byte_offset"]))
            elif ind_slots:
                for b in op.get("bindings", ()):
                    if b["slot_id"] in ind_slots and b.get("access") != "read":
                        force_device_raw = force_device_raw or any_overlap([span(b["slot_id"], b["byte_offset"])], pending_exec_reads)

        if not codes:
            code = 0
        elif force_device_raw:
            code = 2
        elif (any_overlap(reads, pending_raw_writes)
              or any_overlap(writes, pending_raw_writes)
              or any_overlap(atomics, pending_raw_writes)):
            code = 2
        elif any_overlap(writes, pending_exec_reads) or any_overlap(writes, pending_exec_writes):
            code = 1
        else:
            code = 0

        codes.append(code)
        if code == 2:
            n_raw += 1
            pending_raw_writes = []
            pending_exec_writes = []
            pending_exec_reads = []
        elif code == 1:
            n_war += 1
            pending_exec_writes = []
            pending_exec_reads = []
        else:
            n_none += 1

        pending_raw_writes.extend(writes)
        pending_exec_writes.extend(writes)
        pending_exec_reads.extend(reads)

    stats = dict(epochs=len(epochs), none=n_none, exec_war=n_war, device_raw=n_raw,
                 total_barriers=n_war + n_raw,
                 elided_vs_all_raw=max(0, len(epochs) - 1) - n_raw)
    return codes, stats


def _fuse_gate(tile, split_k, dense, nax, simd, dot_mode):
    return split_k == 1 and (tile == 1 or dense or nax or simd or dot_mode in ("h4", "bf4"))


def scratch_region_layout(config, max_batch, prefill_chunk, *, use_nax=False):
    """Return the scratch capacity and ordered (name, offset, size, bytes/row) regions."""
    c, batch = config, max_batch
    rows = max(batch, prefill_chunk)
    dense = is_aligned_dense_nax(c, use_nax)
    decodes = decode_buckets(batch, config=c, use_nax=use_nax)
    moe = c.model_type == "qwen3_moe"
    projections = [("qkv", c.hidden_size, c.q_dim + 2*c.kv_dim),
                   ("o_proj", c.q_dim, c.hidden_size)]
    if not moe:
        projections.extend((("gate_up", c.hidden_size, c.intermediate_size),
                            ("down_proj", c.intermediate_size, c.hidden_size)))
    # Unaligned prefill uses two unfused gate planes. Decode reductions
    # share this final region, including SIMD split-K on non-NAX devices.
    sk = 0
    if not moe and (c.hidden_size % 64 or c.intermediate_size % 64):
        sk = 2 * prefill_chunk * c.intermediate_size * 4
    candidates = 0
    for width, _ in decodes:
        live = min(batch, width)
        panel = select_decode_contraction("lm_head", width, c.hidden_size, c.vocab_size,
                                          use_nax=use_nax, quantized=c.lm_head_quantized,
                                          dense_nax=dense)["width"]
        candidates = max(candidates, live * ((c.vocab_size+panel-1)//panel) * 8)
        for kind, k, n in projections:
            pol = select_decode_contraction(kind, width, k, n, use_nax=use_nax, dense_nax=dense)
            parts = pol["split_k"]
            if kind == "gate_up" and not _fuse_gate(pol["tile"], parts, dense, pol["engine"] == "nax",
                                                    pol["engine"] == "simd", pol["dot_mode"]):
                parts *= 2
            if parts > 1:
                sk = max(sk, parts * live * n * 4)
    partial = (max(min(batch, width)*splits for width, splits in decodes)
               * c.num_attention_heads*(c.head_dim+2)*4)
    regions = []
    offset = 0
    for name, cols in (("hidden", c.hidden_size), ("normalized", c.hidden_size),
                       ("qkv", c.q_dim + 2*c.kv_dim), ("query", c.q_dim), ("attention", c.q_dim),
                       ("mlp", 0 if moe else c.intermediate_size)):
        size = _align(rows * cols * 2)
        regions.append((name, offset, size, cols * 2))
        offset += size
    for name, size in (("partial", partial), ("candidates", candidates), ("nax_sk", sk)):
        regions.append((name, offset, _align(size), 0))
        offset += _align(size)
    return offset, regions


class _Program:
    """Use the same argument list for shader declarations and native bindings."""

    # Shared with the sparse projection emitter.
    nax_unpack = _NAX_UNPACK
    nax_projection = staticmethod(_nax_projection)

    def __init__(self, c, batch, capacity, chunk, use_nax=False, *, bursts=False, moe_dispatch="auto",
                 grouped_min_rows=None, short_prefill: bool = False):
        self.use_nax = use_nax
        self.short_prefill = short_prefill and not use_nax
        self.dense_nax = is_aligned_dense_nax(c, use_nax)
        self.bursts, self.moe_dispatch = bursts, moe_dispatch
        self.grouped_min_rows = grouped_min_rows
        self.c = c
        self.batch, self.capacity, self.chunk = batch, capacity, chunk
        self.kernels, self.sources, self.plans = {}, {}, {}
        self.ids, self.slots, self.locations = {}, [], {}
        sizes, tensors = weight_layout(c)
        for family, size in sizes.items():
            self.slot(family, 0, size)
        for key, (family, offset, _, _) in tensors.items():
            self.locations[key] = (self.ids[family], offset)
        self.slot("rcb", 4, 256)
        self.ctrl_size = _control_layout(chunk).size + (MAX_BATCH*4 if bursts else 0)
        self.slot("ctrl", 4, self.ctrl_size)
        self.slot("out", 4, batch*4)
        self.slot("logits", 1, batch*c.vocab_size*4)
        self.layer_stride = _align(batch*capacity*c.kv_dim*2)
        for name in ("kv_k", "kv_v"):
            self.slot(name, 1, self.layer_stride*c.num_hidden_layers)

        rows = max(batch, chunk)
        if c.model_type == "qwen3_moe":
            from .hf_q4_moe_kernels import allocate_routes
            allocate_routes(self, rows)
        total, regions = scratch_region_layout(c, batch, chunk, use_nax=use_nax)
        self.slot("scratch", 2, total)
        if bursts:
            for key, abi in (("seed", BURST_SEED), ("state", BURST_STATE), ("result", BURST_RESULT)):
                self.slot("burst_"+key, 2 if key == "state" else 4, abi.size*batch)
            self.slot("burst_stops", 4, MAX_STOPS*4)
        self.region_sizes = {}
        for name, offset, aligned, _ in regions:
            self.locations[name] = (self.ids["scratch"], offset)
            if aligned > 0:
                self.region_sizes[(self.ids["scratch"], offset)] = aligned

    def slot(self, name, storage, size):
        sid = len(self.slots)
        self.ids[name] = sid
        self.locations[name] = (sid, 0)
        self.slots.append(dict(slot_id=sid, storage=storage, nbytes=size, align=128,
                               wipe_on_exit=bool(storage)))

    def decodes(self):
        return decode_buckets(self.batch, config=self.c, use_nax=self.use_nax)

    @property
    def flash(self):
        return self.c.head_dim == 128 and self.c.num_attention_heads // self.c.num_key_value_heads in (4, 8)

    def emit(self, name, grid, threads, args, body, row="tg.y", *, head=False,
             tiled=False, control=False, indirect=None):
        signature, bindings = [], []
        for i, (var, dtype, key) in enumerate(args):
            # A leading * denotes a writable device pointer, including in-place residuals.
            write = dtype.startswith("*")
            qualifier = "" if write else "const "
            signature.append(f"device {qualifier}{dtype.lstrip('*')} *{var} [[buffer({i})]]")
            sid, off = self.locations[key]
            bindings.append(dict(arg_index=i, slot_id=sid, byte_offset=off,
                                 access="write" if write else "read"))
        i = len(args)
        ctrl = "device HFQ4Ctrl *ctrl" if control else "constant HFQ4Ctrl &c"
        signature.append(f"{ctrl} [[buffer({i})]]")
        bindings.append(dict(arg_index=i, slot_id=self.ids["ctrl"], byte_offset=0,
                             access="write" if control else "read"))
        if name not in self.kernels:
            self.kernels[name] = dict(name=name, threads=(threads, 1, 1))
            params = ",\n    ".join(signature)
            guard = "if (c.flags & 2u) return;\n    " if head else ""
            if not control:
                guard += "uint rows = max(c.active_batch, c.seq_len);\n    "
            if row is not None:
                # A tile can have a stopped leading row and live neighbours.
                check = "" if tiled else " || !active_row(c,row) || !fits(c, row, BATCH, CAP)"
                guard += f"""uint row = {row};
    if (row >= rows{check} || c.seq_len > CHUNK
        || !c.seq_len || (c.seq_len > 1 && c.active_batch != 1)) return;"""
            self.sources[name] = f"""
kernel void {name}(
    {params},
    constant RoundControlBlock &rcb [[buffer(30)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {{
    {guard}
{body}
}}
"""
        op = dict(kind="launch", op_id=f"{len(self.epochs)}_{name}", kernel_id=name,
                  threads=(threads, 1, 1), grid=grid, bindings=bindings, uses_rcb=True,
                  tg_mem_bytes=0, tg_mem_index=0)
        if indirect is not None:
            op.update(grid_policy="indirect_threadgroups", indirect_grid=indirect)
        self.epochs.append(dict(pre_barrier=2 if self.epochs else 0, ops=[op]))
        return op["op_id"]

    @staticmethod
    def matrix(key, quantized, packet="uint4"):
        if not quantized:
            return [("words", "ushort4", key+".weight")]
        return [("words", packet, key+".weight"),
                ("scales", "ushort", key+".scales"), ("biases", "ushort", key+".biases")]

    @staticmethod
    def norm_outputs(key):
        return [("hidden", "*ushort4", "hidden"), ("norm", "ushort4", key+".weight"),
                ("normalized", "*ushort4", "normalized")]

    def project(self, kind, key, src, dst, k, n, quantized=True, *, norm=None):
        head, gate = kind == "lm_head", kind == "gate_up"
        dense_decode = self.dense_nax and not self.prefill
        tile = 1 if head and self.prefill else self.tile
        wide = self.prefill and not head and k % 64 == n % 64 == 0
        dot_mode = "f32"
        if not self.prefill and not wide:
            pol = select_decode_contraction(
                kind, self.rows, k, n, use_nax=self.use_nax, quantized=quantized,
                dense_nax=dense_decode, model_type=self.c.model_type)
            nax = pol["engine"] == "nax"
            simd = pol["engine"] == "simd"
            tile = pol["tile"]
            panel = pol["width"]
            split_k = pol["split_k"]
            dot_mode = pol["dot_mode"]
        else:
            panel = _panel_width(kind, tile, k, n, self.use_nax, quantized)
            nax = self.use_nax and (wide or (not self.prefill and panel == 64))
            simd = not self.use_nax and panel == 64
            if wide:
                panel = 64
                if nax:
                    tile = 128 if self.rows >= 128 else 64
                else:
                    tile = 16 if self.rows <= 16 else (32 if self.rows <= 32 else 64)
            elif nax:
                tile = max(16, tile)
            else:
                tile = min(tile, 16)
            split_k = 1
        groups = 1 if head and self.prefill else (self.rows + tile - 1)//tile
        fuse_gate = gate and _fuse_gate(tile, split_k, dense_decode, nax, simd, dot_mode)
        planes = 2 if gate and not fuse_gate else 1
        reduce = split_k > 1 or planes == 2
        if nax:
            sg = _nax_simdgroups(tile, panel)
            # Each thread owns one packet of the eight Q4 words per column.
            packets = sg*32//panel
            packet = f"uint{8//packets}"
        else:
            sg = 4 if simd and tile == 16 else (8 if wide else 4)
            packet = "uint" if simd or k % 32 else "uint4"
        args = [("x", "ushort4", src)] + self.matrix(key, quantized, packet)
        if head:
            args.extend([("logits", "*float", "logits"), ("candidates", "*uint2", "candidates")])
        elif reduce:
            args.append(("sk_out", "*float", "nax_sk"))
        else:
            args.append(("y", "*ushort4" if simd else "*ushort", dst))
        prefix = f"hf_{kind}_"
        if nax and panel == 32 and (dense_decode or head):
            name = prefix + f"w32_sk{split_k}_nax"
        elif wide and nax:
            name = prefix + "wide_nax"
        elif wide and (tile == 64 or (self.rows < 16 and not self.short_prefill)):
            # Keep the legacy wide name for custom sub-16 chunk capacities.
            name = prefix + "wide_simd"
        elif simd:
            name = prefix + f"m{tile}_simd"
            # Decode may bind a split-K output and uses a different weight rounding fence.
            if not head and not self.prefill and (self.short_prefill or self.chunk == 16):
                name += "_decode"
        elif not nax and not simd and dot_mode in ("h4", "bf4"):
            name = prefix + f"m{tile}_{dot_mode}"
        else:
            name = prefix + (f"m{tile}_nax" if nax and tile > 16
                             else f"sk{split_k}_nax" if split_k > 1 else "nax" if nax else f"m{tile}")
        body = ""
        if name not in self.kernels:
            # Decouple row_norm from residual precision: always preserve the BF16 projection
            # fence before residual addition so prefill and decode match bit-for-bit.
            if simd:
                body = _simd_projection(kind, k, n, tile, False, split_k, prefill=self.prefill)
            elif nax:
                body = _nax_projection(kind, k, n, quantized, split_k,
                                       rows=tile, width=panel, fused_residual=False)
            else:
                body = _projection(kind, k, n, tile, quantized, panel//4,
                                   fuse_gate=fuse_gate, dot_mode=dot_mode)
        # M=1 is shared with prefill (c.seq_len is always one on decode).
        row = "c.seq_len-1" if head and tile == 1 else f"tg.y*{tile}"
        panels = (n+panel-1)//panel
        self.emit(name, (panels, groups, planes*split_k), sg*32,
                  args, body, row, head=head, tiled=tile > 1 and not self.prefill)
        if reduce:
            sid, offset = self.locations["nax_sk"]
            stride = 4*(self.chunk if self.prefill else min(self.rows, self.batch))
            end = offset + planes*split_k*stride*n
            if end > self.slots[sid]["nbytes"]:
                raise ValueError("projection exceeds scratch reduction region")
            rname = prefix + f"sk{split_k}_red"
            read = [("sk_in", "float4", "nax_sk")]
            if self.row_norm and kind in ("o_proj", "down_proj"):
                body = f"    constexpr uint SK = {split_k};\n" + _ROW_NORM.replace("@HIDDEN", _RESIDUAL_ROW)
                self.emit(rname, (1, self.rows, 1), 256, read + self.norm_outputs(norm), body)
            else:
                self.emit(rname, ((n+1023)//1024, self.rows, 1), 256, read + [("y", "*ushort4", dst)],
                          _reduce_projection(kind, n, split_k))
        elif self.row_norm and kind in ("o_proj", "down_proj"):
            self.norm(norm, final=norm == "model.norm")
        if head:
            self.emit(f"hf_argmax_{panel}", (1, 1 if self.prefill else self.rows, 1), 256,
                      [("candidates", "uint2", "candidates"), ("result", "*int", "out")],
                      f"    constexpr uint PANELS = {panels};\n" + _ARGMAX, head=True)

    def norm(self, key, *, final=False):
        # Final prefill consumes just the last normalized activation.
        rows = 1 if final and self.prefill else self.rows
        row = "c.seq_len-1+tg.y" if final else "tg.y"
        self.emit("hf_final_norm" if final else "hf_rmsnorm", (1, rows, 1), 256,
                  [("x", "ushort4", "hidden"), ("norm", "ushort4", key+".weight"),
                   ("y", "*ushort4", "normalized")], _NORM, row, head=final)

    def layer(self, layer, splits):
        c = self.c
        prefix = f"model.layers.{layer}."
        attn, mlp = prefix+"self_attn.", prefix+"mlp."
        before, after = prefix+"input_layernorm", prefix+"post_attention_layernorm"
        following = (f"model.layers.{layer+1}.input_layernorm" if layer+1 < c.num_hidden_layers
                     else "model.norm")
        if not self.row_norm:
            self.norm(before)
        self.project("qkv", attn+"q_proj", "normalized", "qkv", c.hidden_size, c.q_dim+2*c.kv_dim,
                     norm=before)
        for name in ("kv_k", "kv_v"):
            self.locations[name] = (self.ids[name], layer*self.layer_stride)
        elem = "ushort4" if c.head_dim % 8 == 0 else "ushort"
        args = [("x", elem, "qkv"), ("query", "*"+elem, "query"),
                ("keys", "*"+elem, "kv_k"), ("values", "*"+elem, "kv_v")]
        if c.has_qk_norm:
            args.extend([("qn", elem, attn+"q_norm.weight"), ("kn", elem, attn+"k_norm.weight")])
        heads = c.num_attention_heads
        self.emit("hf_qk_norm_rope_kv", ((heads+c.num_key_value_heads+3)//4, self.rows, 1),
                  128, args, _rotary(c))
        args = [("query", "AttnBF", "query"), ("keys", "AttnBF", "kv_k"), ("values", "AttnBF", "kv_v")]
        output = ("y", "*AttnBF", "attention")
        args.append(output if self.prefill else ("partial", "*float2", "partial"))
        constants = f"    constexpr uint SPLITS = {splits}, V = (WIDTH_KV+31)/32;\n"
        flash = self.flash and self.prefill
        tile = 16 if flash else 1
        if flash:
            constants = ""
            body = _flash_attention(self.use_nax)
        else:
            body = (_ATTENTION.replace("@REDUCE", _REDUCE_ATTN)
                    .replace("@OUTPUT", _FINISH if self.prefill else _PARTIAL))
        body = _windowed_attention(body, c.sliding_window, flash)
        grid = (heads if flash else c.num_key_value_heads, (self.rows+tile-1)//tile, splits)
        flash_nax = flash and self.use_nax
        suffix = "_nax" if flash_nax else ""
        self.emit(f"hf_gqa_split_{splits}{suffix}", grid, 256 if flash_nax else 128, args,
                  constants + body, row=f"tg.y*{tile}")
        if not self.prefill:
            wide = splits == 32 and c.head_dim == 128
            merge8 = splits == 8 and c.head_dim == 128
            reduce = _MERGE_WIDE if wide else (_MERGE_8 if merge8 else _REDUCE_ATTN + _FINISH)
            self.emit(f"hf_gqa_merge_{splits}", (heads, self.rows, 1), 128 if wide else 32,
                      [("partial", "float2", "partial"), output], constants + _MERGE + reduce)
        self.project("o_proj", attn+"o_proj", "attention", "hidden", c.q_dim, c.hidden_size, norm=after)
        if not self.row_norm:
            self.norm(after)
        if c.model_type == "qwen3_moe":
            from .hf_q4_moe_kernels import emit_moe
            emit_moe(self, mlp, self.dispatch)
            if self.row_norm:
                self.norm(following, final=following == "model.norm")
            return
        self.project("gate_up", mlp+"gate_proj", "normalized", "mlp", c.hidden_size, c.intermediate_size,
                     norm=after)
        self.project("down_proj", mlp+"down_proj", "mlp", "hidden", c.intermediate_size, c.hidden_size,
                     norm=following)

    def plan(self, rows, splits, *, prefill=False, dispatch="gather", suffix=""):
        self.epochs = []
        self.dispatch = dispatch
        self.rows, self.prefill, self.tile = rows, prefill, 16 if prefill else rows
        c = self.c
        # _ROW_NORM uses saved[(H + 1023) / 1024] (up to 16 ushort4 regs for H <= 16384);
        # embed_quantized needs H % 64 == 0 for group-64 scale/bias indexing.
        row_norm_cap = (c.hidden_size >= 1024 and c.hidden_size <= 16384
                        and c.hidden_size % 64 == 0)
        if prefill:
            self.row_norm = (row_norm_cap
                             and c.q_dim % 64 == 0 and c.intermediate_size % 64 == 0)
        else:
            o_pol = select_decode_contraction(
                "o_proj", rows, c.q_dim, c.hidden_size,
                use_nax=self.use_nax, quantized=True, dense_nax=self.dense_nax)
            down_has_sk = (c.num_experts > 0) or (select_decode_contraction(
                "down_proj", rows, c.intermediate_size, c.hidden_size,
                use_nax=self.use_nax, quantized=True, dense_nax=self.dense_nax)["split_k"] > 1)
            self.row_norm = (row_norm_cap and self.use_nax
                             and o_pol["split_k"] > 1 and down_has_sk)
        embed = self.matrix("model.embed_tokens", c.embed_quantized, "uint")
        if self.row_norm:
            load = _EMBED_ROW if c.embed_quantized else "ushort4 value = words[ulong(c.tokens[row])*(H/4)+i];"
            self.emit("hf_embed_norm", (1, rows, 1), 256,
                      embed + self.norm_outputs("model.layers.0.input_layernorm"),
                      _ROW_NORM.replace("@HIDDEN", load))
        else:
            self.emit("hf_embed", (1, rows, 1), 256, embed + [("y", "*ushort4", "hidden")],
                      _EMBED_Q4 if c.embed_quantized else _EMBED_DENSE)
        for layer in range(c.num_hidden_layers):
            self.layer(layer, splits)
        if not self.row_norm:
            self.norm("model.norm", final=True)
        head = "model.embed_tokens" if c.tie_word_embeddings else "lm_head"
        self.project("lm_head", head, "normalized", None, c.hidden_size, c.vocab_size, c.lm_head_quantized)
        name = f"prefill_c{rows}" if prefill else f"decode_b{rows}"
        self.save_plan(name + suffix)

    def save_plan(self, name):
        ind_slots = (self.ids["indirect_grids"],) if "indirect_grids" in self.ids else ()
        codes, stats = compute_dependency_barriers(
            self.epochs, self.slots, region_sizes=self.region_sizes,
            indirect_slot_ids=ind_slots, rcb_slot=self.ids["rcb"])
        for epoch, code in zip(self.epochs, codes):
            epoch["pre_barrier"] = code
        if not hasattr(self, "barrier_stats"):
            self.barrier_stats = {}
        self.barrier_stats[name] = stats
        self.plans[name, 1] = dict(
            bucket_m=1, slots=self.slots, rcb_slot=self.ids["rcb"], out_slot=self.ids["out"],
            wipe_slots=[s["slot_id"] for s in self.slots if s["storage"]], epochs=self.epochs,
            segments=[dict(kind="direct", start_epoch=0, end_epoch=len(self.epochs))])

    def build(self):
        c = self.c
        if self.bursts:
            for name, body in (("init", _INIT), ("advance", _ADVANCE)):
                self.epochs = []
                args = [("seed", "BurstSeed", "burst_seed"), ("state", "*BurstState", "burst_state"),
                        ("result", "*BurstResult", "burst_result")]
                if name == "advance":
                    args += [("prediction", "int", "out"), ("stops", "uint", "burst_stops")]
                self.emit("hf_q4_burst_"+name, (1, 1, 1), 64, args, body, None, control=True)
                self.save_plan("burst_"+name)
        grouped = self.moe_dispatch == "grouped_indirect" and c.model_type == "qwen3_moe"
        dispatch = "grouped_indirect" if grouped else "gather"
        for width, splits in self.decodes():
            self.plan(width, splits, dispatch=dispatch)
            if (self.moe_dispatch == "auto" and c.model_type == "qwen3_moe"
                    and self.grouped_min_rows is not None and width >= self.grouped_min_rows):
                self.plan(width, splits, dispatch="grouped_indirect", suffix="_grouped")
        chunks = [n for n in (16, 32) if self.short_prefill and n < self.chunk]
        for rows in [*chunks, self.chunk]:
            self.plan(rows, 1, prefill=True, dispatch=dispatch)
            if (self.moe_dispatch == "auto" and c.model_type == "qwen3_moe"
                    and self.grouped_min_rows is not None and rows >= self.grouped_min_rows):
                self.plan(rows, 1, prefill=True, dispatch="grouped_indirect", suffix="_grouped")
        freqs = ", ".join(_rope_frequency(c, i) for i in range(c.head_dim//2))
        stage = min(4, c.num_attention_heads//c.num_key_value_heads, 16384//(16*(c.head_dim+2)))
        constants = f"""
constant constexpr uint D = {c.head_dim}, VOCAB = {c.vocab_size};
constant constexpr uint BATCH = {self.batch}, CAP = {self.capacity}, CHUNK = {self.chunk};
[[maybe_unused]] constant constexpr uint NQ = {c.num_attention_heads}, NK = {c.num_key_value_heads};
[[maybe_unused]] constant constexpr uint H = {c.hidden_size}, STAGE = {stage};
[[maybe_unused]] constant constexpr float EPS = {c.rms_norm_eps:.10e}f;
[[maybe_unused]] constant float inv_freq[D/2] = {{{freqs}}};
"""
        # Cache one library per family and isolate the tensor headers from SIMD kernels.
        header = (_HEADER.replace("@CONSTANTS", constants).replace("@ROWS", str(max(64, self.chunk)))
                  .replace("@BYTES", str(self.ctrl_size))
                  .replace("@LATCHES", "uint done[64];" if self.bursts else "")
                  .replace("@ACTIVE", "!(c.flags & 4u) || !c.done[row]" if self.bursts else "true"))
        if self.bursts:
            header += _BURST
        for nax in (False, True):
            names = [name for name in self.sources if name.endswith("_nax") == nax]
            source = header + (_NAX_HEADER if nax else "") + "".join(self.sources[name] for name in names)
            for name in names:
                self.kernels[name]["source"] = source
        return self.kernels, self.plans, self.ids


def supports_nax(device_info: dict | None = None) -> bool:
    return (os.getenv("SELKIE_METAL_DISABLE_NAX") != "1"
            and os.getenv("SELKIE_METAL_LANG_VERSION") != "4.0"
            and (device_info is None or bool(device_info.get("supports_apple10", False))))


def build_hf_q4_program_spec(config, *, max_batch=16, max_seq_len=2048, prefill_chunk=64,
                             use_nax: bool | None = None, bursts=False, moe_dispatch="auto",
                             grouped_min_rows=None, short_prefill: bool = False):
    """Build direct Metal plans with one runner lane and independent Q4 row controls."""
    if not (all(type(n) is int for n in (max_batch, max_seq_len, prefill_chunk))
            and 1 <= max_batch <= MAX_BATCH and 1 <= prefill_chunk <= MAX_PREFILL_CHUNK
            and 1 <= max_seq_len <= min(config.max_position_embeddings, MAX_METAL4_MODEL_LEN)):
        raise ValueError("Invalid batch, prefill chunk or sequence capacity")
    if 4*(config.head_dim+2)*4 > 16384 or max_batch*max_seq_len*config.kv_dim >= 2**32:
        raise ValueError("Attention exceeds threadgroup storage or per-layer index range")
    if use_nax is None and supports_nax():
        from .build_ext import load_metal4_ext
        try:
            use_nax = supports_nax(load_metal4_ext().device_info())
        except (RuntimeError, OSError):
            use_nax = False
    return _Program(config, max_batch, max_seq_len, prefill_chunk, bool(use_nax and supports_nax()),
                    bursts=bursts, moe_dispatch=moe_dispatch, grouped_min_rows=grouped_min_rows,
                    short_prefill=short_prefill).build()
