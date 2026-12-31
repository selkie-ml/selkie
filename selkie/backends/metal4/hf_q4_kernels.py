"""Native affine Q4 weight layout, direct dispatch plans and Metal source."""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct

FLAG_CAPTURE_LOGITS = 1
FLAG_SKIP_HEAD = 2
_CTRL = struct.Struct("<64i64I8I")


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

    def __post_init__(self):
        if self.model_type not in ("qwen3", "llama") or self.has_qk_norm != (self.model_type == "qwen3"):
            raise ValueError("Expected Qwen3 with QK norm or Llama without QK norm")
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

    def __post_init__(self):
        for field in ("tokens", "pos"):
            values = tuple(getattr(self, field))
            if len(values) > 64:
                raise ValueError(f"At most 64 {field} per submit")
            object.__setattr__(self, field, values + (0,) * (64 - len(values)))

    def pack(self):
        return _CTRL.pack(*self.tokens, *self.pos, self.batch_size, self.active_batch,
                          self.batch_idx, self.start_pos, self.seq_len, self.flags, self.max_len, 0)

    @classmethod
    def unpack(cls, data):
        if len(data) != _CTRL.size:
            raise ValueError("Expected 544 bytes for HFQ4Ctrl")
        words = _CTRL.unpack(data)
        return cls(words[:64], words[64:128], *words[128:-1])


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
            offset += math.prod(shape) * (4 if dtype == "U32" else 2)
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
    int tokens[64];
    uint pos[64];
    uint batch_size, active_batch, batch_idx, start_pos, seq_len, flags, max_len, _pad;
};
static_assert(sizeof(RoundControlBlock) == 256, "round ABI");
static_assert(sizeof(HFQ4Ctrl) == 544, "affine Q4 ABI");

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
inline float4 head4(device const ushort *ptr, uint d) {
    if (d >= D) return float4(0);
    if (D % 4 == 0)
        return unpack4(reinterpret_cast<device const ushort4 *>(ptr)[d/4]);
    ushort4 x = ushort4(ptr[d], ptr[d+1], 0, 0);
    if (d+3 < D) x.zw = ushort2(ptr[d+2], ptr[d+3]);
    return unpack4(x);
}
inline uint batch_for(constant HFQ4Ctrl &c, uint row) {
    return c.batch_idx + (c.seq_len == 1 ? row : 0u);
}
inline bool fits(constant HFQ4Ctrl &c, uint row, uint batch_cap, uint kv_cap) {
    uint batch = batch_for(c, row);
    return row < 64 && c.active_batch > 0 && c.active_batch <= c.batch_size
        && c.batch_idx < batch_cap && c.active_batch <= batch_cap - c.batch_idx
        && batch < batch_cap && c.max_len <= kv_cap && c.pos[row] < c.max_len
        && uint(c.tokens[row]) < VOCAB;
}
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


# Each SIMD group processes a strided stream of keys. Keep the G queries and
# numerators in registers, sharing each KV packet across all G dot products.
_ATTENTION = """
    constexpr uint G = NQ/NK, V = (D+127)/128;
    uint first = tg.x*G;
    uint base = (batch_for(c,row)*NK + tg.x)*CAP*D;
    float4 q[G][V], acc[G][V] = {};
    float m[G], mass[G] = {};
    #pragma unroll
    for (uint g = 0; g < G; ++g) {
        m[g] = -INFINITY;
        #pragma unroll
        for (uint i = 0; i < V; ++i)
            q[g][i] = head4(query + (row*NQ+first+g)*D, 4*lane+128*i);
    }
    for (uint t = tg.z*4+sg; t <= c.pos[row]; t += SPLITS*4) {
        uint p = base + t*D;
        float4 k[V], v[V];
        #pragma unroll
        for (uint i = 0; i < V; ++i) {
            k[i] = head4(keys+p, 4*lane+128*i);
            v[i] = head4(values+p, 4*lane+128*i);
        }
        #pragma unroll
        for (uint g = 0; g < G; ++g) {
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

    // Remap four streams per head to one SIMD group per output head.
    // Only the reduction is staged when G exceeds four or D is large.
    threadgroup float parts[4*STAGE*(D+2)];
    static_assert(sizeof(parts) <= 16384);
    #pragma unroll
    for (uint start = 0; start < G; start += STAGE) {
        if (start) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < STAGE; ++j) {
            uint g = start+j;
            if (g >= G) break;
            uint off = (j*4+sg)*(D+2);
            if (lane == 0) {
                parts[off+D] = m[g];
                parts[off+D+1] = mass[g];
            }
            #pragma unroll
            for (uint i = 0; i < V; ++i) {
                uint d = lane*4+128*i;
                #pragma unroll
                for (uint a = 0; a < 4; ++a)
                    if (d+a < D) parts[off+d+a] = acc[g][i][a];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= STAGE || start+sg >= G) continue;
        uint head = first+start+sg;
        uint qi = (row*NQ+head)*D;
        uint dst = ((row*NQ+head)*SPLITS+tg.z)*(D+2);
        uint off = sg*4*(D+2);
        float peak = simd_max(lane < 4 ? parts[off+lane*(D+2)+D] : -INFINITY);
        float total = 0, num[L] = {};
        for (uint s = 0; s < 4; ++s) {
            uint p = off+s*(D+2);
            if (parts[p+D+1] == 0) continue;
            float w = fast::exp(parts[p+D]-peak);
            total += w*parts[p+D+1];
            for (uint d = lane; d < D; d += 32) num[d/32] += w*parts[p+d];
        }
        @OUTPUT
    }
"""
_PARTIAL = """
    if (lane == 0) {
        partial[dst+D] = peak;
        partial[dst+D+1] = total;
    }
    for (uint d = lane; d < D; d += 32) partial[dst+d] = num[d/32];
"""
_MERGE = """
    uint qi = (row*NQ + tg.x)*D;
    uint base = (row*NQ + tg.x)*SPLITS*(D+2);
    float peak = simd_max(lane < SPLITS ? partial[base+lane*(D+2)+D] : -INFINITY);
    float total = 0, num[L] = {};
    for (uint s = 0; s < SPLITS; ++s) {
        uint p = base + s*(D+2);
        if (partial[p+D+1] == 0) continue;
        float w = fast::exp(partial[p+D]-peak);
        total += w*partial[p+D+1];
        for (uint d = lane; d < D; d += 32) num[d/32] += w*partial[p+d];
    }
"""
_FINISH = """
    for (uint d = lane; d < D; d += 32) y[qi+d] = f32_to_bf16(num[d/32]/total);
"""


_NAX_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct Q4Tile {
    alignas(16) bfloat xs[16*64], ws[64*64];
};
struct Q4OutputTile {
    Q4Tile inputs;
    alignas(16) float f[16*64];
};
static_assert(sizeof(Q4Tile) == 10240 && sizeof(Q4OutputTile) == 14336);
"""

# One group of 64 channels per weight row. Four adjacent lanes cover that
# group, each converting two words directly to four vectors in the tile.
_NAX_Q4 = """
            ulong group = ulong(col0+plane*N+tid/4)*(K/64) + k0/64;
            uint2 packet = words[group*4+tid%4];
            float4 s = float4(bf16_to_f32(scales[group]));
            float4 b = float4(bf16_to_f32(biases[group]));
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                uint w = packet[j];
                w4[tid*4+2*j] = bfloat4(fma(nibbles(w), s, b));
                w4[tid*4+2*j+1] = bfloat4(fma(nibbles(w >> 16), s, b));
            }
"""
_NAX_DENSE = """
            #pragma unroll
            for (uint i = tid; i < 64*16; i += 256)
                w4[i] = as_type<bfloat4>(words[ulong(col0+i/16)*(K/4)+k0/4+i%16]);
"""
_NAX_BODY = """
    static_assert(sizeof(t) <= 16384);
    static_assert(K%64 == 0 && N%64 == 0);
    uint col0 = tg.x*64, live = min(16u, rows-row);
    constexpr auto desc = matmul2d_descriptor(16, 64, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    using MatX = decltype(tensor(xs, dextents<int,2>{64,16}, array<int,2>{1,64}));
    using MatW = decltype(tensor(ws, dextents<int,2>{64,64}, array<int,2>{1,64}));
    threadgroup bfloat4 *w4 = reinterpret_cast<threadgroup bfloat4 *>(ws);
    for (uint plane = 0; plane < PLANES; ++plane) {
        auto acc = op.template get_destination_cooperative_tensor<MatX,MatW,float>();
        #pragma unroll
        for (int j = 0; j < acc.get_capacity(); ++j)
            if (acc.is_valid_element(j)) acc[j] = 0.f;
        for (uint k0 = 0; k0 < K; k0 += 64) {
            reinterpret_cast<threadgroup bfloat4 *>(xs)[tid] = tid/16 < live
                ? as_type<bfloat4>(x[(row+tid/16)*(K/4)+k0/4+tid%16]) : bfloat4(0);
            @WEIGHTS
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto lx = tensor(xs, dextents<int,2>{64,16}, array<int,2>{1,64});
            auto rw = tensor(ws, dextents<int,2>{64,64}, array<int,2>{1,64});
            op.run(lx, rw, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (int j = 0; j < acc.get_capacity(); ++j) if (acc.is_valid_element(j)) {
            auto idx = acc.get_multidimensional_index(j);
            uint col = col0+idx[0], r = idx[1], i = r*64+idx[0];
            if (r < live && col < N) {
                uint dst = (row+r)*N+col;
                float v = acc[j];
                @STORE
            }
        }
        @SYNC
    }
"""
_NAX_GATE = """
                if (plane == 0) t.f[i] = v;
                else {
                    float g = bf16_to_f32(f32_to_bf16(t.f[i]));
                    float u = bf16_to_f32(f32_to_bf16(v));
                    y[dst] = f32_to_bf16((g / (1.0f + fast::exp(-g))) * u);
                }
"""
_NAX_HEAD = """
                t.f[i] = v;
                if (c.flags & 1u) logits[dst] = v;
"""
_NAX_REDUCE = """
    for (uint r = sg; r < live; r += 8) {
        float a = t.f[r*64+lane], b = t.f[r*64+lane+32];
        float peak = simd_max(max(a,b));
        uint id = simd_min(a == peak ? lane : (b == peak ? lane+32 : 64u));
        if (lane == 0)
            candidates[r*(N/64)+tg.x] = uint2(as_type<uint>(peak), col0+id);
    }
"""
_RESIDUAL = "y[dst] = f32_to_bf16(bf16_to_f32(y[dst]) + bf16_to_f32(f32_to_bf16(v)));"


def _nax_projection(kind, k, n, quantized, split_k=1):
    # Gate and up run sequentially with one cooperative accumulator. The
    # vocabulary kernel uses the same extra 4 KiB for per-row reduction.
    gate, head = kind == "gate_up", kind == "lm_head"
    tile, inputs = ("Q4OutputTile", "t.inputs") if gate or head else ("Q4Tile", "t")
    prefix = f"""
    constexpr uint K = {k}, N = {n}, PLANES = {2 if gate else 1}, SK = {split_k};
    threadgroup {tile} t;
    threadgroup bfloat *xs = {inputs}.xs, *ws = {inputs}.ws;
    uint k_start = SK > 1 ? tg.z * (K / SK) : 0u;
    uint k_end = SK > 1 ? k_start + (K / SK) : K;
"""
    if split_k > 1:
        store = "sk_out[ulong(tg.z) * 16u * N + dst] = v;"
    else:
        store = {"qkv": "y[dst] = f32_to_bf16(v);", "gate_up": _NAX_GATE,
                 "lm_head": _NAX_HEAD}.get(kind, _RESIDUAL)
    sync = "threadgroup_barrier(mem_flags::mem_threadgroup);" if gate or head else ""
    body = (_NAX_BODY.replace("for (uint k0 = 0; k0 < K; k0 += 64)",
                              "for (uint k0 = k_start; k0 < k_end; k0 += 64)")
            .replace("@WEIGHTS", _NAX_Q4 if quantized else _NAX_DENSE)
            .replace("@STORE", store).replace("@SYNC", sync))
    return prefix + body + (_NAX_REDUCE if head else "")


def _nax_sk_reduce(n, split_k, residual):
    store = ("y[dst] = f32_to_bf16(bf16_to_f32(y[dst]) + bf16_to_f32(f32_to_bf16(v)));"
             if residual else "y[dst] = f32_to_bf16(v);")
    return f"""
    constexpr uint N = {n}, SK = {split_k};
    uint live = min(16u, rows - row);
    uint col0 = tg.x * 64u;
    for (uint idx = tid; idx < live * 64u; idx += 256u) {{
        uint r = idx / 64u, col = col0 + idx % 64u;
        uint dst = (row + r) * N + col;
        float v = 0.0f;
        #pragma unroll
        for (uint s = 0; s < SK; ++s)
            v += sk_in[ulong(s) * 16u * N + dst];
        {store}
    }}
"""


# For each 32-channel packet, accumulate the raw code dot product and
# activation sum separately. The affine pair is applied once per packet.
_Q4_DOT = """
    for (uint k = lane*32; k < K; k += 1024) {
        uint4 packet[OUT] = {};
        float scale[OUT] = {}, bias[OUT] = {};
        #pragma unroll
        for (uint o = 0; o < OUT; ++o) {
            uint col = col0 + o%R;
            if (col >= N) continue;
            ulong wrow = col + (o/R)*N;
            @LOAD_PACKET
            ulong group = wrow*((K+63)/64) + k/64;
            scale[o] = bf16_to_f32(scales[group]);
            bias[o] = bf16_to_f32(biases[group]);
        }
        float qx[OUT][TILE] = {};
        float4 sx[TILE] = {};
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            if (K%32 && k+8*j >= K) break;
            float4 lo[OUT], hi[OUT];
            #pragma unroll
            for (uint o = 0; o < OUT; ++o) {
                lo[o] = nibbles(packet[o][j]);
                hi[o] = nibbles(packet[o][j] >> 16);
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
            float sum = dot(sx[r], float4(1.0f));
            #pragma unroll
            for (uint o = 0; o < OUT; ++o)
                acc[o][r] += fma(scale[o], qx[o][r], bias[o]*sum);
        }
    }
"""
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
    #pragma unroll
    for (uint o = 0; o < R; ++o) {
        uint col = col0+o;
        #pragma unroll
        for (uint r = 0; r < TILE; ++r) {
            if (r >= live) continue;
            float v = simd_sum(acc[o][r]);
            if (lane == 0) {
                scores[r*PANEL+sg*R+o] = col < N ? v : -INFINITY;
                if ((c.flags & 1u) && col < N) logits[r*N+col] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < live) {
        uint best = 0;
        for (uint j = 1; j < PANEL; ++j)
            if (scores[tid*PANEL+j] > scores[tid*PANEL+best]) best = j;
        candidates[tid*PANELS+tg.x] = uint2(as_type<uint>(scores[tid*PANEL+best]), tg.x*PANEL+best);
    }
"""
_ARGMAX = """
    threadgroup float scores[8];
    threadgroup uint ids[8];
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
        if (lane == 0) result[row] = int(chosen);
    }
"""


def _projection(kind, k, n, tile, quantized, outputs):
    gate = kind == "gate_up"
    body = f"""
    constexpr uint K = {k}, N = {n}, TILE = {tile}, R = {outputs}, OUT = {outputs*(2 if gate else 1)};
    uint live = min(TILE, rows-row);
    uint col0 = (tg.x*4+sg)*R;
    float acc[OUT][TILE] = {{}};
"""
    load = _TAIL_PACKET if k % 32 else "packet[o] = words[wrow*(K/32)+k/32];"
    body += _Q4_DOT.replace("@LOAD_PACKET", load) if quantized else _DENSE_DOT
    if kind == "lm_head":
        return body + _HEAD
    if gate:
        epilogue = """
            float u = bf16_to_f32(f32_to_bf16(simd_sum(acc[R+o][r])));
            float g = bf16_to_f32(f32_to_bf16(v));
            if (lane == 0) y[dst] = f32_to_bf16((g / (1.0f + fast::exp(-g))) * u);"""
    else:
        epilogue = "if (lane == 0) " + ("y[dst] = f32_to_bf16(v);" if kind == "qkv" else _RESIDUAL)
    return body + """
    #pragma unroll
    for (uint o = 0; o < R; ++o) {
        if (col0+o >= N) continue;
        #pragma unroll
        for (uint r = 0; r < TILE; ++r) {
            if (r >= live) continue;
            uint dst = (row+r)*N + col0+o;
            float v = simd_sum(acc[o][r]);
            """ + epilogue + """
        }
    }
"""


def _panel_width(kind, tile, k, n):
    if tile == 16 and k % 64 == n % 64 == 0:
        return 64
    if tile == 1:
        return 8 if kind == "gate_up" else 16
    return 4


class _Program:
    """Use the same argument list for shader declarations and native bindings."""

    def __init__(self, c, batch, capacity, chunk):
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
        self.slot("ctrl", 4, _CTRL.size)
        self.slot("out", 4, batch*4)
        self.slot("logits", 1, batch*c.vocab_size*4)
        self.layer_stride = _align(batch*capacity*c.kv_dim*2)
        for name in ("kv_k", "kv_v"):
            self.slot(name, 1, self.layer_stride*c.num_hidden_layers)

        rows = max(batch, chunk)
        panels = [_panel_width("lm_head", width, c.hidden_size, c.vocab_size)
                  for width, _ in self.decodes()]
        scratch = {
            "hidden": rows*c.hidden_size*2,
            "normalized": rows*c.hidden_size*2,
            "qkv": rows*(c.q_dim+2*c.kv_dim)*2,
            "query": rows*c.q_dim*2,
            "attention": rows*c.q_dim*2,
            "mlp": rows*c.intermediate_size*2,
            "partial": max(min(batch, width)*splits for width, splits in self.decodes())
                       * c.num_attention_heads*(c.head_dim+2)*4,
            "candidates": max(min(batch, width)*((c.vocab_size+p-1)//p)
                              for (width, _), p in zip(self.decodes(), panels))*8,
            "nax_sk": 4*min(batch, 16)*max(c.q_dim+2*c.kv_dim, c.hidden_size)*4,
        }
        self.slot("scratch", 2, sum(map(_align, scratch.values())))
        offset = 0
        for name, size in scratch.items():
            self.locations[name] = (self.ids["scratch"], offset)
            offset += _align(size)

    def slot(self, name, storage, size):
        sid = len(self.slots)
        self.ids[name] = sid
        self.locations[name] = (sid, 0)
        self.slots.append(dict(slot_id=sid, storage=storage, nbytes=size, align=128,
                               wipe_on_exit=bool(storage)))

    def decodes(self):
        return [(1, 32)] + ([(4, 8)] if self.batch > 1 else []) + ([(16, 4)] if self.batch > 4 else [])

    def emit(self, name, grid, threads, args, body, row="tg.y", *, head=False):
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
        signature.append(f"constant HFQ4Ctrl &c [[buffer({i})]]")
        bindings.append(dict(arg_index=i, slot_id=self.ids["ctrl"], byte_offset=0, access="read"))
        if name not in self.kernels:
            self.kernels[name] = dict(name=name, threads=(threads, 1, 1))
            params = ",\n    ".join(signature)
            guard = "if (c.flags & 2u) return;\n    " if head else ""
            self.sources[name] = f"""
kernel void {name}(
    {params},
    constant RoundControlBlock &rcb [[buffer(30)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {{
    {guard}uint rows = max(c.active_batch, c.seq_len);
    uint row = {row};
    if (row >= rows || !fits(c, row, BATCH, CAP) || c.seq_len > CHUNK
        || !c.seq_len || (c.seq_len > 1 && c.active_batch != 1)) return;
{body}
}}
"""
        op = dict(kind="launch", op_id=f"{len(self.epochs)}_{name}", kernel_id=name,
                  threads=(threads, 1, 1), grid=grid, bindings=bindings, uses_rcb=True,
                  tg_mem_bytes=0, tg_mem_index=0)
        self.epochs.append(dict(pre_barrier=2 if self.epochs else 0, ops=[op]))

    @staticmethod
    def matrix(key, quantized, packet="uint4"):
        if not quantized:
            return [("words", "ushort4", key+".weight")]
        return [("words", packet, key+".weight"),
                ("scales", "ushort", key+".scales"), ("biases", "ushort", key+".biases")]

    def project(self, kind, key, src, dst, k, n, quantized=True):
        head = kind == "lm_head"
        tile = 1 if head and self.prefill else self.tile
        groups = 1 if head else (self.rows + tile - 1)//tile
        panel = _panel_width(kind, tile, k, n)
        nax = panel == 64
        split_k = (4 if (nax and not self.prefill and kind in ("qkv", "o_proj", "down_proj")
                         and k % 256 == 0) else 1)
        packet = "uint2" if nax else "uint" if k % 32 else "uint4"
        args = [("x", "ushort4", src)] + self.matrix(key, quantized, packet)
        if head:
            args.extend([("logits", "*float", "logits"), ("candidates", "*uint2", "candidates")])
        elif split_k > 1:
            args.append(("sk_out", "*float", "nax_sk"))
        else:
            args.append(("y", "*ushort", dst))
        name = (f"hf_{kind}_sk{split_k}_nax" if split_k > 1
                else f"hf_{kind}_nax" if nax else f"hf_{kind}_m{tile}")
        body = ""
        if name not in self.kernels:
            body = (_nax_projection(kind, k, n, quantized, split_k) if nax
                    else _projection(kind, k, n, tile, quantized, panel//4))
        row = "c.seq_len-1" if head else f"tg.y*{tile}"
        panels = (n+panel-1)//panel
        self.emit(name, (panels, groups, split_k), 256 if nax else 128, args, body, row, head=head)
        if split_k > 1:
            residual = kind != "qkv"
            rname = f"hf_{kind}_sk{split_k}_red"
            self.emit(rname, (panels, groups, 1), 256,
                      [("sk_in", "float", "nax_sk"), ("y", "*ushort", dst)],
                      _nax_sk_reduce(n, split_k, residual), row)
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
        self.norm(prefix+"input_layernorm")
        self.project("qkv", attn+"q_proj", "normalized", "qkv", c.hidden_size, c.q_dim+2*c.kv_dim)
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
        args = [("query", "ushort", "query"), ("keys", "ushort", "kv_k"), ("values", "ushort", "kv_v")]
        output = ("y", "*ushort", "attention")
        args.append(output if self.prefill else ("partial", "*float", "partial"))
        constants = f"    constexpr uint SPLITS = {splits};\n"
        self.emit(f"hf_gqa_split_{splits}", (c.num_key_value_heads, self.rows, splits), 128, args,
                  constants + _ATTENTION.replace("@OUTPUT", _FINISH if self.prefill else _PARTIAL))
        if not self.prefill:
            self.emit(f"hf_gqa_merge_{splits}", (heads, self.rows, 1), 32,
                      [("partial", "float", "partial"), output], constants + _MERGE + _FINISH)
        self.project("o_proj", attn+"o_proj", "attention", "hidden", c.q_dim, c.hidden_size)
        self.norm(prefix+"post_attention_layernorm")
        self.project("gate_up", mlp+"gate_proj", "normalized", "mlp", c.hidden_size, c.intermediate_size)
        self.project("down_proj", mlp+"down_proj", "mlp", "hidden", c.intermediate_size, c.hidden_size)

    def plan(self, rows, splits, *, prefill=False):
        self.epochs = []
        self.rows, self.prefill, self.tile = rows, prefill, 16 if prefill else rows
        c = self.c
        embed = self.matrix("model.embed_tokens", c.embed_quantized, "uint")
        self.emit("hf_embed", (1, rows, 1), 256, embed + [("y", "*ushort4", "hidden")],
                  _EMBED_Q4 if c.embed_quantized else _EMBED_DENSE)
        for layer in range(c.num_hidden_layers):
            self.layer(layer, splits)
        self.norm("model.norm", final=True)
        head = "model.embed_tokens" if c.tie_word_embeddings else "lm_head"
        self.project("lm_head", head, "normalized", None, c.hidden_size, c.vocab_size, c.lm_head_quantized)
        name = f"prefill_c{rows}" if prefill else f"decode_b{rows}"
        self.plans[name, 1] = dict(
            bucket_m=1, slots=self.slots, rcb_slot=self.ids["rcb"], out_slot=self.ids["out"],
            wipe_slots=[s["slot_id"] for s in self.slots if s["storage"]], epochs=self.epochs,
            segments=[dict(kind="direct", start_epoch=0, end_epoch=len(self.epochs))])

    def build(self):
        c = self.c
        for width, splits in self.decodes():
            self.plan(width, splits)
        self.plan(self.chunk, 1, prefill=True)
        freqs = ", ".join(_rope_frequency(c, i) for i in range(c.head_dim//2))
        stage = min(4, c.num_attention_heads//c.num_key_value_heads, 16384//(16*(c.head_dim+2)))
        constants = f"""
constant constexpr uint H = {c.hidden_size}, D = {c.head_dim}, L = {(c.head_dim+31)//32};
constant constexpr uint Q = {c.q_dim}, KV = {c.kv_dim}, NQ = {c.num_attention_heads}, NK = {c.num_key_value_heads};
constant constexpr uint BATCH = {self.batch}, CAP = {self.capacity}, CHUNK = {self.chunk};
constant constexpr uint VOCAB = {c.vocab_size}, STAGE = {stage};
constant constexpr float EPS = {c.rms_norm_eps:.10e}f;
constant float inv_freq[D/2] = {{{freqs}}};
"""
        # Cache one library per family and isolate the tensor headers from SIMD kernels.
        header = _HEADER.replace("@CONSTANTS", constants)
        for nax in (False, True):
            names = [name for name in self.sources if name.endswith("_nax") == nax]
            source = header + (_NAX_HEADER if nax else "") + "".join(self.sources[name] for name in names)
            for name in names:
                self.kernels[name]["source"] = source
        return self.kernels, self.plans, self.ids


def build_hf_q4_program_spec(config, *, max_batch=16, max_seq_len=2048, prefill_chunk=64):
    """Build direct Metal plans with one runner lane and independent Q4 row controls."""
    if not (all(type(n) is int for n in (max_batch, max_seq_len, prefill_chunk))
            and 1 <= max_batch <= 16 and 1 <= prefill_chunk <= 64
            and 1 <= max_seq_len <= min(config.max_position_embeddings, 1 << 29)):
        raise ValueError("Invalid batch, prefill chunk or sequence capacity")
    if 4*(config.head_dim+2)*4 > 16384 or max_batch*max_seq_len*config.kv_dim >= 2**32:
        raise ValueError("Attention exceeds threadgroup storage or per-layer index range")
    return _Program(config, max_batch, max_seq_len, prefill_chunk).build()
