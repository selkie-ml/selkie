// Included inside the gfx942 translation unit. No state persists across
// launches except the buffers passed by the caller.
#ifndef GFX942_GQA_B4_T4
#define GFX942_GQA_B4_T4 1
#endif

namespace transformer {
using bf = uint16_t;

__device__ inline float load(const void *p, size_t i, bool fp32) {
    return fp32 ? static_cast<const float *>(p)[i] : mat_f32(static_cast<const bf *>(p)[i]);
}

__device__ inline void store(void *p, size_t i, float value, bool fp32) {
    if (fp32) static_cast<float *>(p)[i] = value;
    else static_cast<bf *>(p)[i] = mat_bf16(value);
}

struct HipLoopState {
    int cursor, steps, done, nonfinite;
};
struct HipLoopConfig {
    int rows, vocab, capacity, max_steps, eos;
};
static_assert(sizeof(HipLoopState) == 16);

__global__ void hip_loop_init(HipLoopState *state, const int *cursor, const int *tokens,
                              HipLoopConfig cfg) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= cfg.rows) return;
    int pos = *cursor;
    state[r] = {pos, 0, pos < 0 || pos >= cfg.capacity || !cfg.max_steps ||
                tokens[r] == cfg.eos || unsigned(tokens[r]) >= unsigned(cfg.vocab), 0};
}

// A null metadata pointer selects BF16. Q4 accepts separate or interleaved halves.
template<bool RowsX>
__global__ void embed(const int *ids, const bf *table, void *y, int vocab, int dim, bool fp32,
                      const __half *meta, const __half *bias, const HipLoopState *state = nullptr) {
    int row = RowsX ? blockIdx.x : blockIdx.y;
    if (state && state[row].done) return;
    int col = (RowsX ? blockIdx.y : blockIdx.x) * blockDim.x + threadIdx.x, token = ids[row];
    if (col >= dim) return;
    float value = NAN;
    if (unsigned(token) < unsigned(vocab)) {
        size_t idx = size_t(token) * dim + col;
        if (meta) {
            size_t group = idx / 64;
            float s = float(meta[bias ? group : 2 * group]);
            float z = bias ? float(bias[group]) : float(meta[2 * group + 1]);
            u32 word = reinterpret_cast<const u32 *>(table)[idx / 8];
            value = fmaf(float((word >> (4 * (idx % 8))) & 15), s, z);
        } else {
            value = mat_f32(table[idx]);
        }
    }
    store(y, size_t(row) * dim + col, value, fp32);
}

// Four wavefronts per row. All threads receive the sum.
__device__ inline float block_sum(float x) {
    __shared__ float part[4];
    x = sum_lanes(x);
    if (threadIdx.x % 64 == 0) part[threadIdx.x / 64] = x;
    __syncthreads();
    return (part[0] + part[1]) + (part[2] + part[3]);
}

__global__ void norm(void *x, const void *w, void *y, const void *res, int dim, float eps,
                     bool xf, bool wf, bool yf) {
    size_t base = size_t(blockIdx.x) * dim;
    float sum = 0;
    for (int i = threadIdx.x; i < dim; i += 256) {
        float value = load(x, base + i, xf);
        if (res) {
            value += load(res, base + i, xf);
            store(x, base + i, value, xf);
            if (!xf) value = mat_f32(mat_bf16(value));
        }
        sum = fmaf(value, value, sum);
    }
    float scale = rsqrtf(block_sum(sum) / dim + eps);
    for (int i = threadIdx.x; i < dim; i += 256) {
        float value = load(x, base + i, xf) * scale;
        store(y, base + i, w ? value * load(w, i, wf) : value, yf);
    }
}

__global__ void silu_mul(const void *gate, const void *up, void *y, int n, bool xf, bool yf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) store(y, i, gated(load(gate, i, xf), load(up, i, xf)), yf);
}

// Flatten [batch, tokens] in row-major order. A device cursor overrides
// base on replay. An exhausted cache must never address the next sequence.
struct Context {
    int tokens, heads, kv, capacity, base;
    const int *cursor;
    const HipLoopState *state = nullptr;

    __device__ int position(int row) const {
        if (tokens < 1) return -1;
        if (state && state[row / tokens].done) return -1;
        int start = state ? state[row / tokens].cursor : (cursor ? *cursor : base);
        int offset = row % tokens;
        if (offset < 0 || start < 0 || offset >= capacity || start >= capacity - offset)
            return -1;
        return start + offset;
    }
    __device__ size_t slot(int row, int t, int head) const {
        return (size_t(row / tokens) * capacity + t) * kv + head;
    }
};

// Each wave rotates a whole head. Pair the two halves, matching rotate_half.
template<bool RowsX>
__global__ void rotate(bf *q, const bf *k, const bf *v, const bf *qw, const bf *kw,
                       bf *kc, bf *vc, Context ctx, float theta, float eps) {
    int row = RowsX ? blockIdx.x : blockIdx.y, lane = threadIdx.x, pos = ctx.position(row);
    int head = RowsX ? blockIdx.y : blockIdx.x;
    bool query = head < ctx.heads;
    int h = query ? head : head - ctx.heads;
    size_t i = (size_t(row) * (query ? ctx.heads : ctx.kv) + h) * 128 + lane;
    if (pos < 0) {
        if (query) q[i] = q[i + 64] = mat_bf16(NAN);
        return;
    }
    const bf *src = query ? q : k;
    const bf *weight = query ? qw : kw;
    float a = mat_f32(src[i]), b = mat_f32(src[i + 64]);
    if (weight) {
        float scale = rsqrtf(sum_lanes(a * a + b * b) / 128.f + eps);
        a *= scale * mat_f32(weight[lane]);
        b *= scale * mat_f32(weight[lane + 64]);
    }
    float angle = pos * powf(theta, -float(lane) / 64.f);
    float c = cosf(angle), s = sinf(angle);
    size_t dst = query ? i : ctx.slot(row, pos, h) * 128 + lane;
    bf *out = query ? q : kc;
    out[dst] = mat_bf16(a * c - b * s);
    out[dst + 64] = mat_bf16(b * c + a * s);
    if (!query) {
        vc[dst] = v[i];
        vc[dst + 64] = v[i + 64];
    }
}

// Precomputed cosine/sine rotary table path: eliminates per-step powf/cosf/sinf.
template<bool RowsX>
__global__ void rotate_table(bf *q, const bf *k, const bf *v, const bf *qw, const bf *kw,
                             bf *kc, bf *vc, Context ctx, float eps,
                             const float *cos_tab, const float *sin_tab) {
    int row = RowsX ? blockIdx.x : blockIdx.y, lane = threadIdx.x, pos = ctx.position(row);
    int head = RowsX ? blockIdx.y : blockIdx.x;
    bool query = head < ctx.heads;
    int h = query ? head : head - ctx.heads;
    size_t i = (size_t(row) * (query ? ctx.heads : ctx.kv) + h) * 128 + lane;
    if (pos < 0) {
        if (query) q[i] = q[i + 64] = mat_bf16(NAN);
        return;
    }
    const bf *src = query ? q : k;
    const bf *weight = query ? qw : kw;
    float a = mat_f32(src[i]), b = mat_f32(src[i + 64]);
    if (weight) {
        float scale = rsqrtf(sum_lanes(a * a + b * b) / 128.f + eps);
        a *= scale * mat_f32(weight[lane]);
        b *= scale * mat_f32(weight[lane + 64]);
    }
    size_t tab = size_t(pos) * 64 + lane;
    float c = cos_tab[tab], s = sin_tab[tab];
    size_t dst = query ? i : ctx.slot(row, pos, h) * 128 + lane;
    bf *out = query ? q : kc;
    out[dst] = mat_bf16(a * c - b * s);
    out[dst + 64] = mat_bf16(b * c + a * s);
    if (!query) {
        vc[dst] = v[i];
        vc[dst + 64] = v[i + 64];
    }
}

__device__ inline float4 unpack(u32 a, u32 b) {
    return {mat_f32(bf(a)), mat_f32(bf(a >> 16)), mat_f32(bf(b)), mat_f32(bf(b >> 16))};
}

__device__ inline u64 pack(float4 x, float scale) {
    return u64(mat_bf16(x.x * scale)) | (u64(mat_bf16(x.y * scale)) << 16)
         | (u64(mat_bf16(x.z * scale)) << 32) | (u64(mat_bf16(x.w * scale)) << 48);
}

__device__ inline u64 normalized_pack(float4 x, float mass) {
    if (!(mass > 0.f) || !isfinite(mass)) return u64(0);
    return pack(x, 1.f / mass);
}

__device__ inline uint4 bf_vector(u64 lo, u64 hi) {
    return make_uint4(u32(lo), u32(lo >> 32), u32(hi), u32(hi >> 32));
}

template<int Count>
__global__ void norm_vec(const uint4 *x, const uint4 *w, uint4 *y, float eps, int vectors) {
    int tid = threadIdx.x;
    size_t base = size_t(blockIdx.x) * vectors + tid;
    float4 lo[Count], hi[Count];
    uint4 weights[Count];
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        bool live = tid + 256*i < vectors;
        uint4 a = live ? x[base + 256*i] : uint4{};
        weights[i] = live ? w[tid + 256*i] : uint4{};
        lo[i] = unpack(a.x,a.y);
        hi[i] = unpack(a.z,a.w);
        sum += dot4(lo[i],lo[i]) + dot4(hi[i],hi[i]);
    }
    float scale = rsqrtf(block_sum(sum) / (vectors*8) + eps);
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        if (tid + 256*i >= vectors) continue;
        uint4 b = weights[i];
        float4 a = lo[i], c = hi[i], u = unpack(b.x,b.y), v = unpack(b.z,b.w);
        y[base + 256*i] = bf_vector(
            pack({a.x*scale*u.x,a.y*scale*u.y,a.z*scale*u.z,a.w*scale*u.w}, 1.f),
            pack({c.x*scale*v.x,c.y*scale*v.y,c.z*scale*v.z,c.w*scale*v.w}, 1.f));
    }
}

__device__ inline u64 gated4(float4 a, float4 b) {
    return pack({gated(a.x,b.x),gated(a.y,b.y),gated(a.z,b.z),gated(a.w,b.w)}, 1.f);
}

__global__ void silu_mul_vec(const uint4 *gate, const uint4 *up, uint4 *out, int vectors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vectors) return;
    uint4 a = gate[i], b = up[i];
    out[i] = bf_vector(gated4(unpack(a.x,a.y),unpack(b.x,b.y)),
                       gated4(unpack(a.z,a.w),unpack(b.z,b.w)));
}

template<int Lanes>
__device__ inline float4 merge(float4 a, float scale) {
    return {group_sum<Lanes>(a.x * scale), group_sum<Lanes>(a.y * scale),
            group_sum<Lanes>(a.z * scale), group_sum<Lanes>(a.w * scale)};
}

// Empty groups must contribute the identity even when their payload is NaN.
template<bool Base2>
__device__ inline void merge_groups(float &peak, float &mass, float4 &a, float4 &b) {
    if (!(mass > 0.f) || !isfinite(mass) || !isfinite(peak)) {
        peak = -INFINITY;
        mass = 0.f;
        a = b = {};
    }
    float scale;
    if constexpr (Base2) {
        float old = peak;
        #pragma unroll
        for (int bit = 16; bit < 64; bit *= 2)
            peak = fmaxf(peak, __shfl_xor(peak, bit, 64));
        scale = mass ? exp2f(old - peak) : 0.f;
    } else {
        scale = group_scale<16>(peak, mass);
    }
    mass = group_sum<16>(mass * scale);
    a = merge<16>(a, scale);
    b = merge<16>(b, scale);
}

__device__ inline void finish_split(u64 *y, float4 *tmp, int head, int splits, bool active,
                                    float peak, float mass, float4 a, float4 b) {
    if (active) merge_groups<false>(peak, mass, a, b);
    int lane = threadIdx.x;
    if (lane >= 16) return;
    if (splits == 1) {
        auto out = y + size_t(head) * 32 + 2 * lane;
        out[0] = normalized_pack(a, mass);
        out[1] = normalized_pack(b, mass);
    } else {
        auto out = tmp + (size_t(head) * splits + blockIdx.y) * 33;
        bool valid = mass > 0.f && isfinite(mass) && isfinite(peak);
        if (!lane) out[0] = valid ? float4{peak, mass, 0.f, 0.f} : float4{-INFINITY, 0.f, 0.f, 0.f};
        out[1 + 2 * lane] = valid ? a : float4{};
        out[2 + 2 * lane] = valid ? b : float4{};
    }
}

// Four groups of 16 lanes process four positions in parallel. Each uint4
// fetch is reused across Heads query heads sharing a single KV head.
template<int Heads>
__global__ void attn_split(const uint4 *q, const uint4 *kc, const uint4 *vc, u64 *y,
                           float4 *tmp, Context ctx, int splits) {
    int lane = threadIdx.x % 16, group = threadIdx.x / 16;
    int row = blockIdx.x * Heads, token = row / ctx.heads;
    int kv_head = (row % ctx.heads) / (ctx.heads / ctx.kv);
    int pos = ctx.position(token), end = pos < 0 ? 0 : pos + 1;
    int first = size_t(end) * blockIdx.y / splits;
    int last = size_t(end) * (blockIdx.y + 1) / splits;
    float peak[Heads], mass[Heads] = {};
    float4 query[Heads][2], acc[Heads][2] = {};
    #pragma unroll
    for (int h = 0; h < Heads; ++h) {
        peak[h] = -INFINITY;
        if (first >= last) continue;
        uint4 x = q[size_t(row + h) * 16 + lane];
        query[h][0] = unpack(x.x, x.y);
        query[h][1] = unpack(x.z, x.w);
    }
    for (int t = first + group; t < last; t += 4) {
        size_t offset = ctx.slot(token, t, kv_head) * 16 + lane;
        uint4 k = kc[offset], v = vc[offset];
        float4 key0 = unpack(k.x, k.y), key1 = unpack(k.z, k.w);
        float4 val0 = unpack(v.x, v.y), val1 = unpack(v.z, v.w);
        #pragma unroll
        for (int h = 0; h < Heads; ++h) {
            float dot = dot4(query[h][0], key0, dot4(query[h][1], key1));
            float score = sum_lanes<16>(dot) * rsqrtf(128.f);
            float next = fmaxf(peak[h], score);
            float keep = expf(peak[h] - next), add = expf(score - next);
            mass[h] = mass[h] * keep + add;
            peak[h] = next;
            acc[h][0] = weighted4(acc[h][0], keep, val0, add);
            acc[h][1] = weighted4(acc[h][1], keep, val1, add);
        }
    }
    #pragma unroll
    for (int h = 0; h < Heads; ++h)
        finish_split(y, tmp, row + h, splits, first < last, peak[h], mass[h], acc[h][0], acc[h][1]);
}

// Cooperative eight-wave GQA decode for one KV-head group (Heads query
// heads sharing every K/V load). All waves reduce deterministically in LDS
// with zero split workspace and zero second-pass reduction launch.
// Optional Swizzle=true compacts 8-XCD runs (F3b: +3.69% on MoE B=64, 0 bit diffs).
template<int Heads, int Waves, bool Swizzle = false>
__global__ void gqa_cta_split(const uint4 *q, const uint4 *kc, const uint4 *vc, u64 *y,
                              Context ctx) {
    static_assert(Waves * Heads * (128 + 2) * sizeof(float) <= 32768,
                  "gqa_cta_split LDS exceeds 32 KiB cap");
    constexpr float Scale = 0.08838834764831845f * 1.4426950408889634f;
    __shared__ float s_peak[Waves][Heads], s_mass[Waves][Heads];
    __shared__ float4 s_acc[Waves][Heads][2][16];
    int wave = threadIdx.x / 64, lane = threadIdx.x % 16, group = (threadIdx.x % 64) / 16;
    int cta = Swizzle ? xcd_column() : int(blockIdx.x);
    int row = cta * Heads, token = row / ctx.heads;
    int kv_head = (row % ctx.heads) / (ctx.heads / ctx.kv);
    int pos = ctx.position(token), end = pos < 0 ? 0 : pos + 1;
    float peak[Heads], mass[Heads] = {};
    float4 query[Heads][2], acc[Heads][2] = {};
    #pragma unroll
    for (int h = 0; h < Heads; ++h) {
        peak[h] = -INFINITY;
        if (!end) continue;
        uint4 x = q[size_t(row + h) * 16 + lane];
        query[h][0] = unpack(x.x, x.y);
        query[h][1] = unpack(x.z, x.w);
    }
    int t = wave * 4 + group;
    size_t stride = size_t(4 * Waves * ctx.kv) * 16;
    size_t off = ctx.slot(token, t, kv_head) * 16 + lane;
    for (; t < end; t += 4 * Waves, off += stride) {
        uint4 k = kc[off], v = vc[off];
        float4 k0 = unpack(k.x, k.y), k1 = unpack(k.z, k.w);
        float4 v0 = unpack(v.x, v.y), v1 = unpack(v.z, v.w);
        #pragma unroll
        for (int h = 0; h < Heads; ++h) {
            float sc = sum_lanes<16>(dot4(query[h][0], k0, dot4(query[h][1], k1))) * Scale;
            float nxt = fmaxf(peak[h], sc);
            float kp = exp2f(peak[h] - nxt), ad = exp2f(sc - nxt);
            mass[h] = mass[h] * kp + ad;
            peak[h] = nxt;
            acc[h][0] = weighted4(acc[h][0], kp, v0, ad);
            acc[h][1] = weighted4(acc[h][1], kp, v1, ad);
        }
    }
    #pragma unroll
    for (int h = 0; h < Heads; ++h) {
        if (end) merge_groups<true>(peak[h], mass[h], acc[h][0], acc[h][1]);
        if (!group) {
            if (!lane) {
                s_peak[wave][h] = peak[h];
                s_mass[wave][h] = mass[h];
            }
            s_acc[wave][h][0][lane] = acc[h][0];
            s_acc[wave][h][1][lane] = acc[h][1];
        }
    }
    __syncthreads();
    if (!wave && !group) {
        #pragma unroll
        for (int h = 0; h < Heads; ++h) {
            float p = -INFINITY, m = 0.f;
            float4 a = {}, b = {};
            #pragma unroll
            for (int w = 0; w < Waves; ++w) {
                float wm = s_mass[w][h];
                float wp = s_peak[w][h];
                if (!(wm > 0.f) || !isfinite(wm) || !isfinite(wp)) continue;
                float np = fmaxf(p, wp), kp = exp2f(p - np), ad = exp2f(wp - np);
                m = m * kp + wm * ad;
                p = np;
                a = weighted4(a, kp, s_acc[w][h][0][lane], ad);
                b = weighted4(b, kp, s_acc[w][h][1][lane], ad);
            }
            y[size_t(row + h) * 32 + 2 * lane] = normalized_pack(a, m);
            y[size_t(row + h) * 32 + 2 * lane + 1] = normalized_pack(b, m);
        }
    }
}

// Each group of 16 lanes strides over every fourth position. For one
// or two heads, process two positions per iteration and rescale once.
// Keep split statistics in natural log units for the existing reducer.
template<int Heads>
__global__ void attn_split_v2(const uint4 *q, const uint4 *kc, const uint4 *vc, u64 *y,
                              float4 *tmp, Context ctx, int splits) {
    constexpr float Log2E = 1.4426950408889634f;
    int lane = threadIdx.x % 16, group = threadIdx.x / 16;
    int row = blockIdx.x * Heads, token = row / ctx.heads;
    int kv_head = (row % ctx.heads) / (ctx.heads / ctx.kv);
    int pos = ctx.position(token), end = pos < 0 ? 0 : pos + 1;
    int first = size_t(end) * blockIdx.y / splits;
    int last = size_t(end) * (blockIdx.y + 1) / splits;
    float peak[Heads], mass[Heads] = {};
    float4 query[Heads][2], acc[Heads][2] = {};
    #pragma unroll
    for (int h = 0; h < Heads; ++h) {
        peak[h] = -INFINITY;
        if (first >= last) continue;
        uint4 x = q[size_t(row+h)*16 + lane];
        query[h][0] = unpack(x.x, x.y);
        query[h][1] = unpack(x.z, x.w);
    }
    int t = first + group;
    size_t offset = ctx.slot(token, t, kv_head) * 16 + lane;
    size_t stride = size_t(64) * ctx.kv;
    uint4 k = {}, v = {};
    if (t < last) { k = kc[offset]; v = vc[offset]; }
    if constexpr (Heads <= 2) {
        uint4 k2 = {}, v2 = {};
        if (t + 4 < last) { k2 = kc[offset+stride]; v2 = vc[offset+stride]; }
        for (; t + 4 < last; t += 8) {
            uint4 key = k, val = v, key2 = k2, val2 = v2;
            offset += 2*stride;
            if (t + 8 < last) { k = kc[offset]; v = vc[offset]; }
            if (t + 12 < last) { k2 = kc[offset+stride]; v2 = vc[offset+stride]; }
            float4 ka = unpack(key.x,key.y), kb = unpack(key.z,key.w);
            float4 kc2 = unpack(key2.x,key2.y), kd = unpack(key2.z,key2.w);
            #pragma unroll
            for (int h = 0; h < Heads; ++h) {
                float a = dot4(query[h][0], ka, dot4(query[h][1], kb));
                float b = dot4(query[h][0], kc2, dot4(query[h][1], kd));
                a = sum_lanes<16>(a) * rsqrtf(128.f);
                b = sum_lanes<16>(b) * rsqrtf(128.f);
                float next = fmaxf(peak[h], fmaxf(a,b));
                float keep = exp2f((peak[h]-next)*Log2E);
                float pa = exp2f((a-next)*Log2E), pb = exp2f((b-next)*Log2E);
                mass[h] = mass[h] * keep + pa + pb;
                peak[h] = next;
                float4 lo = weighted4(acc[h][0], keep, unpack(val.x,val.y), pa);
                float4 hi = weighted4(acc[h][1], keep, unpack(val.z,val.w), pa);
                acc[h][0] = weighted4(lo, 1.f, unpack(val2.x,val2.y), pb);
                acc[h][1] = weighted4(hi, 1.f, unpack(val2.z,val2.w), pb);
            }
        }
    }
    // At most one remaining position per group for the paired path.
    for (; t < last; t += 4) {
        uint4 key = k, val = v;
        if constexpr (Heads > 2) {
            offset += stride;
            if (t + 4 < last) { k = kc[offset]; v = vc[offset]; }
        }
        float4 k0 = unpack(key.x,key.y), k1 = unpack(key.z,key.w);
        float4 v0 = unpack(val.x,val.y), v1 = unpack(val.z,val.w);
        #pragma unroll
        for (int h = 0; h < Heads; ++h) {
            float dot = dot4(query[h][0], k0, dot4(query[h][1], k1));
            float score = sum_lanes<16>(dot) * rsqrtf(128.f);
            float next = fmaxf(peak[h], score);
            float keep = exp2f((peak[h]-next)*Log2E), add = exp2f((score-next)*Log2E);
            mass[h] = mass[h] * keep + add;
            peak[h] = next;
            acc[h][0] = weighted4(acc[h][0], keep, v0, add);
            acc[h][1] = weighted4(acc[h][1], keep, v1, add);
        }
    }
    #pragma unroll
    for (int h = 0; h < Heads; ++h)
        finish_split(y, tmp, row + h, splits, first < last, peak[h], mass[h], acc[h][0], acc[h][1]);
}

// Four waves each own sixteen query rows. Compute K Q^T so that the
// four scores in each lane are already a contiguous BF16 operand for
// V^T P. Carry the BF16 rounding residual in a second MFMA. All waves
// share each causal 16-position KV panel, including the last partial one.
__global__ __launch_bounds__(256, 2)
void gqa_prefill_attn_bf16(const u64 *q, const uint4 *kc, const u64 *vc, u64 *out, Context ctx) {
    __shared__ u64 keys[2][16*32], values[2][16*32];
    int tid = threadIdx.x, lane = tid % 64, part = lane / 16, col = lane % 16;
    int head = blockIdx.x % ctx.heads, tile = blockIdx.x / ctx.heads;
    int count = (ctx.tokens + 63) / 64, seq = tile / count, first = tile % count * 64;
    int pos = first + tid / 64 * 16 + col;
    int kv = head / (ctx.heads / ctx.kv);
    int last = ctx.base + (first + 64 < ctx.tokens ? first + 64 : ctx.tokens);
    size_t row = (size_t(seq) * ctx.tokens + pos) * ctx.heads + head;
    u64 query[8];
    f4 acc[8] = {};
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        query[j] = pos < ctx.tokens ? q[row*32 + 4*j + part] : 0;
    float peak = -INFINITY, mass = 0.f;
    for (int base = 0, s = 0; base < last; base += 16, s ^= 1) {
        int t = base + tid / 16, f = tid % 16;
        size_t slot = ctx.slot(seq * ctx.tokens, t, kv);
        uint4 key = t < last ? kc[slot*16 + f] : uint4{};
        keys[s][dense_slot<128>(tid/16, 2*f)] = u64(key.x) | (u64(key.y) << 32);
        keys[s][dense_slot<128>(tid/16, 2*f+1)] = u64(key.z) | (u64(key.w) << 32);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            values[s][(tid/16)*32 + f + 16*i] = t < last ? vc[slot*32 + f + 16*i] : 0;
        __syncthreads();
        f4 score = {};
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            score = mma<BF16>(keys[s][dense_slot<128>(col, 4*j+part)], query[j], score);
        float next = peak;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            score[i] = base + part*4+i <= ctx.base + pos
                ? score[i] * (1.4426950408889634f * 0.08838834764831845f) : -INFINITY;
            next = fmaxf(next, score[i]);
        }
        next = fmaxf(next, __shfl_xor(next,16,64));
        next = fmaxf(next, __shfl_xor(next,32,64));
        float keep = exp2f(peak-next), sum = 0.f;
        peak = next;
        u64 prob = 0, error = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float p = exp2f(score[i]-peak);
            sum += p;
            bf rounded = mat_bf16(p);
            prob |= u64(rounded) << (16*i);
            error |= u64(mat_bf16(p - mat_f32(rounded))) << (16*i);
        }
        mass = mass*keep + group_sum<16>(sum);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            u64 v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = values[s][(4*part+i)*32 + 16*half + col];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                u64 a = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) a |= u64(bf(v[i] >> (16*j))) << (16*i);
                int index = 4*half+j;
                f4 x = mma<BF16>(a, prob, acc[index]*keep);
                acc[index] = mma<BF16>(a, error, x);
            }
        }
    }
    if (pos < ctx.tokens) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int a = (j / 4) * 4, r = j % 4;
            out[row*32 + (j/4)*16 + 4*part + r] = normalized_pack(
                {acc[a][r], acc[a+1][r], acc[a+2][r], acc[a+3][r]}, mass);
        }
    }
}

__global__ void attn_reduce(const float4 *tmp, u64 *y, int splits) {
    // Preserve the ascending FP32 combine order, including both product roundings.
    #ifdef __clang__
    #pragma clang fp contract(off)
    #endif
    int head = blockIdx.x, lane = threadIdx.x;
    if (lane >= 32) return;
    float peak = -INFINITY, mass = 0.f;
    float4 acc = {};
    for (int s = 0; s < splits; ++s) {
        auto src = tmp + (size_t(head) * splits + s) * 33;
        float4 stats = src[0];
        if (!(stats.y > 0.f) || !isfinite(stats.y) || !isfinite(stats.x)) continue;
        float4 value = src[1 + lane];
        if (!(mass > 0.f)) {
            peak = stats.x;
            mass = stats.y;
            acc = value;
            continue;
        }
        float next = fmaxf(peak, stats.x);
        float keep = expf(peak - next), add = expf(stats.x - next);
        acc = {acc.x * keep + value.x * add, acc.y * keep + value.y * add,
               acc.z * keep + value.z * add, acc.w * keep + value.w * add};
        mass = mass * keep + stats.y * add;
        peak = next;
    }
    y[size_t(head) * 32 + lane] = normalized_pack(acc, mass);
}

// High-occupancy 4-wave (256-thread) warp-cooperative attention split reducer.
// Fixes the B=1 32-CTA bottleneck (F1: 21-26% of step) by partitioning head_dim
// across ColChunks CTAs (each owning 32/ColChunks contiguous float4 lanes = 128B
// cache line at ColChunks=4) and reducing 32 (or 8) splits in parallel per CTA.
template<int ColChunks>
__global__ __launch_bounds__(256)
void attn_reduce_coop(const float4 *tmp, u64 *y, int splits) {
    #ifdef __clang__
    #pragma clang fp contract(off)
    #endif
    static_assert(ColChunks == 1 || ColChunks == 4);
    constexpr int DPerCta = 32 / ColChunks;      // 8 float4s (128B) or 32 float4s (512B)
    constexpr int SplitWorkers = 256 / DPerCta;  // 32 or 8 parallel splits in flight
    constexpr int MaxCachedSplits = 256;
    __shared__ float s_peak[4];
    __shared__ float s_w[MaxCachedSplits];
    __shared__ float s_mass[4];
    __shared__ float4 s_acc[4][DPerCta];

    int head = blockIdx.x;
    int col_base = int(blockIdx.y) * DPerCta;
    int tid = threadIdx.x;
    int wave = tid >> 6, wlane = tid & 63;
    int lane_d = tid & (DPerCta - 1);
    int lane_s = tid >> (ColChunks == 4 ? 3 : 5);
    int d4 = col_base + lane_d;
    const float4 *head_base = tmp + size_t(head) * splits * 33;

    // Pass 1: parallel global maximum over valid split stats.
    float my_peak = -INFINITY;
    float cached_p = -INFINITY, cached_m = 0.f;
    bool cached_valid = false;
    if (splits <= MaxCachedSplits) {
        if (tid < splits) {
            float4 st = head_base[size_t(tid) * 33];
            if (st.y > 0.f && isfinite(st.y) && isfinite(st.x)) {
                cached_p = st.x;
                cached_m = st.y;
                cached_valid = true;
                my_peak = st.x;
            }
        }
    } else {
        for (int s = tid; s < splits; s += 256) {
            float4 st = head_base[size_t(s) * 33];
            if (st.y > 0.f && isfinite(st.y) && isfinite(st.x))
                my_peak = fmaxf(my_peak, st.x);
        }
    }
    #pragma unroll
    for (int delta = 32; delta; delta >>= 1)
        my_peak = fmaxf(my_peak, __shfl_xor(my_peak, delta, 64));
    if (!wlane) s_peak[wave] = my_peak;
    __syncthreads();
    float global_peak = fmaxf(fmaxf(s_peak[0], s_peak[1]), fmaxf(s_peak[2], s_peak[3]));

    if (!isfinite(global_peak)) {
        if (tid < DPerCta) y[size_t(head) * 32 + col_base + tid] = u64(0);
        return;
    }

    // Pass 2: parallel weight & coalesced value accumulation across SplitWorkers splits.
    float total_mass = 0.f;
    float4 acc = {};
    if (splits <= MaxCachedSplits) {
        float w = cached_valid ? expf(cached_p - global_peak) : 0.f;
        if (tid < splits) s_w[tid] = w;
        total_mass = block_sum(cached_valid ? cached_m * w : 0.f);
        __syncthreads();
        for (int s = lane_s; s < splits; s += SplitWorkers) {
            float ws = s_w[s];
            if (ws > 0.f) {
                float4 v = head_base[size_t(s) * 33 + 1 + d4];
                acc = {acc.x + v.x * ws, acc.y + v.y * ws,
                       acc.z + v.z * ws, acc.w + v.w * ws};
            }
        }
    } else {
        float local_mass = 0.f;
        int s_limit = ((splits + SplitWorkers - 1) / SplitWorkers) * SplitWorkers;
        for (int s = lane_s; s < s_limit; s += SplitWorkers) {
            float ws = 0.f;
            if (s < splits && lane_d == 0) {
                float4 st = head_base[size_t(s) * 33];
                if (st.y > 0.f && isfinite(st.y) && isfinite(st.x)) {
                    ws = expf(st.x - global_peak);
                    local_mass += st.y * ws;
                }
            }
            ws = __shfl(ws, wlane & ~(DPerCta - 1), 64);
            if (s < splits && ws > 0.f) {
                float4 v = head_base[size_t(s) * 33 + 1 + d4];
                acc = {acc.x + v.x * ws, acc.y + v.y * ws,
                       acc.z + v.z * ws, acc.w + v.w * ws};
            }
        }
        // Reduce local_mass across all lanes inside wave64 then across 4 waves.
        #pragma unroll
        for (int delta = 32; delta >= DPerCta; delta >>= 1)
            local_mass += __shfl_xor(local_mass, delta, 64);
        if (!wlane) s_mass[wave] = local_mass;
    }

    // Intra-wave reduction across split workers while preserving lane_d.
    #pragma unroll
    for (int delta = 32; delta >= DPerCta; delta >>= 1) {
        acc.x += __shfl_xor(acc.x, delta, 64);
        acc.y += __shfl_xor(acc.y, delta, 64);
        acc.z += __shfl_xor(acc.z, delta, 64);
        acc.w += __shfl_xor(acc.w, delta, 64);
    }
    if (wlane < DPerCta) s_acc[wave][wlane] = acc;
    __syncthreads();

    if (tid < DPerCta) {
        if (splits > MaxCachedSplits)
            total_mass = (s_mass[0] + s_mass[1]) + (s_mass[2] + s_mass[3]);
        float4 a0 = s_acc[0][tid], a1 = s_acc[1][tid];
        float4 a2 = s_acc[2][tid], a3 = s_acc[3][tid];
        float4 merged = {
            (a0.x + a1.x) + (a2.x + a3.x),
            (a0.y + a1.y) + (a2.y + a3.y),
            (a0.z + a1.z) + (a2.z + a3.z),
            (a0.w + a1.w) + (a2.w + a3.w),
        };
        y[size_t(head) * 32 + col_base + tid] = normalized_pack(merged, total_mass);
    }
}

// GQA-Packed CDNA3 16x16x16 BF16 MFMA Flash-Decode (Dk=Dv=128).
// Packs Heads (4 or 8) query heads sharing one KV head into a single MFMA
// QK dot and 3-term compensated BF16 MFMA PV (eliminating the 2-term BF16
// probability-rounding failure on Astra's 2-token counterexample; opt-in via
// W71B_ATTN_MFMA, while attn_split_v2 / gqa_cta_split remain canonical SIMT
// fallbacks for catastrophic-cancellation QK regimes). Supports splits==1 and
// splits>1 (writing natural-log partial records compatible with attn_reduce /
// attn_reduce_coop).
template<int Heads, int Waves = 4, int CompensatedTerms = 3, bool Swizzle = false>
__global__ __launch_bounds__(Waves * 64, 2)
void gqa_decode_mfma_bf16(const uint4 *q, const uint4 *kc, const uint4 *vc, u64 *y,
                          float4 *tmp, Context ctx, int splits) {
    static_assert(Heads == 4 || Heads == 8);
    static_assert(Waves == 2 || Waves == 4);
    static_assert(CompensatedTerms == 2 || CompensatedTerms == 3);
    union Storage {
        u64 kv[Waves][16 * 32];
        struct {
            // Stride 33 (132 dwords) avoids 32-bank LDS conflicts across head lanes.
            float4 acc[Waves][Heads][33];
            float peak[Waves][Heads];
            float mass[Waves][Heads];
        } merge;
    };
    static_assert(sizeof(Storage) <= 32768, "gqa_decode_mfma_bf16 LDS exceeds 32 KiB cap");
    __shared__ Storage lds;

    constexpr float Scale = 0.08838834764831845f;  // rsqrt(128)
    int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    int part = lane >> 4, col = lane & 15;
    int cta = Swizzle ? xcd_column() : int(blockIdx.x);
    size_t row = size_t(cta) * Heads;
    int token = int(row / ctx.heads);
    int kv_head = int((row % ctx.heads) / (ctx.heads / ctx.kv));
    int pos = ctx.position(token);
    int64_t end = pos < 0 ? 0 : int64_t(pos) + 1;
    int64_t first = (end * blockIdx.y) / splits;
    int64_t last = (end * (int64_t(blockIdx.y) + 1)) / splits;

    const u64 *q64 = reinterpret_cast<const u64 *>(q);
    const u64 *vc64 = reinterpret_cast<const u64 *>(vc);

    u64 query[8] = {};
    if (col < Heads && first < last) {
        size_t qbase = (row + size_t(col)) * 32;
        #pragma unroll
        for (int j = 0; j < 8; ++j) query[j] = q64[qbase + 4 * j + part];
    }

    f4 acc[8] = {};
    float peak = -INFINITY, mass = 0.f;
    int64_t total_panels = first < last ? (last - first + 15) / 16 : 0;
    int64_t iters = (total_panels + Waves - 1) / Waves;
    int t_row = lane >> 4, f = lane & 15;

    for (int64_t it = 0; it < iters; ++it) {
        int64_t t_base = first + (it * Waves + wave) * 16;
        // Stage 16-token K panel into per-wave LDS using bank-conflict-free dense_slot<128>.
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int krow = r * 4 + t_row;
            int64_t t = t_base + krow;
            uint4 key = t < last ? kc[ctx.slot(token, int(t), kv_head) * 16 + f] : uint4{};
            lds.kv[wave][dense_slot<128>(krow, 2 * f)] = u64(key.x) | (u64(key.y) << 32);
            lds.kv[wave][dense_slot<128>(krow, 2 * f + 1)] = u64(key.z) | (u64(key.w) << 32);
        }
        __syncthreads();

        // QK dot via CDNA3 16x16x16 BF16 MFMA.
        f4 score = {};
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            score = mma<BF16>(lds.kv[wave][dense_slot<128>(col, 4 * j + part)], query[j], score);

        float next = peak;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int64_t t = t_base + 4 * part + i;
            float s = (t < last && col < Heads) ? score[i] * Scale : -INFINITY;
            score[i] = s;
            next = fmaxf(next, s);
        }
        next = fmaxf(next, __shfl_xor(next, 16, 64));
        next = fmaxf(next, __shfl_xor(next, 32, 64));

        bool has_valid = isfinite(next);
        float keep = (has_valid && isfinite(peak)) ? expf(peak - next) : 1.f;
        if (has_valid) peak = next;

        float sum = 0.f;
        u64 prob0 = 0, prob1 = 0, prob2 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float p = (has_valid && isfinite(score[i])) ? expf(score[i] - peak) : 0.f;
            sum += p;
            bf r0 = mat_bf16(p);
            float e1 = p - mat_f32(r0);
            bf r1 = mat_bf16(e1);
            prob0 |= u64(r0) << (16 * i);
            prob1 |= u64(r1) << (16 * i);
            if constexpr (CompensatedTerms >= 3) {
                bf r2 = mat_bf16(e1 - mat_f32(r1));
                prob2 |= u64(r2) << (16 * i);
            }
        }
        float added_mass = group_sum<16>(sum);
        if (has_valid) mass = mass * keep + added_mass;

        __syncthreads();
        // Reuse the same per-wave LDS for the 16-token V panel.
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int vrow = r * 4 + t_row;
            int64_t t = t_base + vrow;
            size_t slot = t < last ? ctx.slot(token, int(t), kv_head) : 0;
            lds.kv[wave][vrow * 32 + f] = t < last ? vc64[slot * 32 + f] : u64(0);
            lds.kv[wave][vrow * 32 + f + 16] = t < last ? vc64[slot * 32 + f + 16] : u64(0);
        }
        __syncthreads();

        // PV via 3-term compensated BF16 MFMA (passes exact FP32 numeric contract).
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            u64 v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = lds.kv[wave][(4 * part + i) * 32 + 16 * half + col];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                u64 a = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    a |= u64(bf(v[i] >> (16 * j))) << (16 * i);
                int index = 4 * half + j;
                f4 x = mma<BF16>(a, prob0, acc[index] * keep);
                x = mma<BF16>(a, prob1, x);
                if constexpr (CompensatedTerms >= 3)
                    x = mma<BF16>(a, prob2, x);
                acc[index] = x;
            }
        }
        __syncthreads();
    }

    // Deterministic cross-wave merge in reused LDS (ascending wave order).
    if (col < Heads) {
        if (part == 0) {
            lds.merge.peak[wave][col] = peak;
            lds.merge.mass[wave][col] = mass;
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int a = 4 * half;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int d4 = 16 * half + 4 * part + r;
                lds.merge.acc[wave][col][d4] = float4{acc[a][r], acc[a + 1][r], acc[a + 2][r], acc[a + 3][r]};
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < Heads * 32; idx += Waves * 64) {
        int h = idx >> 5, d4 = idx & 31;
        float mp = -INFINITY, mm = 0.f;
        float4 ma = {};
        #pragma unroll
        for (int w = 0; w < Waves; ++w) {
            float wm = lds.merge.mass[w][h];
            float wp = lds.merge.peak[w][h];
            if (!(wm > 0.f) || !isfinite(wm) || !isfinite(wp)) continue;
            float4 wa = lds.merge.acc[w][h][d4];
            if (!(mm > 0.f)) {
                mp = wp;
                mm = wm;
                ma = wa;
                continue;
            }
            float np = fmaxf(mp, wp);
            float kp = expf(mp - np), ad = expf(wp - np);
            mm = mm * kp + wm * ad;
            mp = np;
            ma = weighted4(ma, kp, wa, ad);
        }
        if (splits == 1) {
            y[size_t(row + h) * 32 + d4] = normalized_pack(ma, mm);
        } else {
            auto out = tmp + (size_t(row + h) * splits + blockIdx.y) * 33;
            bool valid = mm > 0.f && isfinite(mm) && isfinite(mp);
            if (!d4) out[0] = valid ? float4{mp, mm, 0.f, 0.f} : float4{-INFINITY, 0.f, 0.f, 0.f};
            out[1 + d4] = valid ? ma : float4{};
        }
    }
}

struct Candidate {
    float score;
    int id;
};

__device__ inline Candidate best(Candidate a, Candidate b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

__device__ inline Candidate wave_best(Candidate a) {
    #pragma unroll
    for (int i = 32; i; i >>= 1)
        a = best(a, {__shfl_xor(a.score, i, 64), __shfl_xor(a.id, i, 64)});
    return a;
}

// Hold one or two token rows in registers while streaming an expert.
template<bool Gate, int Rows>
__device__ inline void bf_dot(const bf *const (&src)[Rows], const uint4 *w, const uint4 *up,
                              size_t row, int k, float (&result)[Rows]) {
    float a[Rows] = {}, b[Rows] = {};
    for (int j = threadIdx.x % 16; j < k / 8; j += 16) {
        size_t offset = row * (k / 8) + j;
        uint4 g = w[offset], u = {};
        if constexpr (Gate) u = up[offset];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            uint4 x = reinterpret_cast<const uint4 *>(src[r])[j];
            float4 lo = unpack(x.x, x.y), hi = unpack(x.z, x.w);
            a[r] += dot4(lo, unpack(g.x, g.y)) + dot4(hi, unpack(g.z, g.w));
            if constexpr (Gate)
                b[r] += dot4(lo, unpack(u.x, u.y)) + dot4(hi, unpack(u.z, u.w));
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        result[r] = sum_lanes<16>(a[r]);
        if constexpr (Gate) result[r] = gated(result[r], sum_lanes<16>(b[r]));
    }
}

// One workgroup computes a complete router distribution. The first wave
// selects without replacement, using the lower expert index to break ties.
__global__ void router(const bf *x, const uint4 *w, int *ids, float *probs,
                       int experts, int top, int dim, bool renorm, int *trace,
                       const int *cursor, int maxlen, int layer) {
    __shared__ float logits[128];
    int tid = threadIdx.x;
    const bf *src[1] = {x + size_t(blockIdx.x) * dim};
    for (int e = tid / 16; e < experts; e += 16) {
        float dot[1];
        bf_dot<false, 1>(src, w, nullptr, e, dim, dot);
        if (!(tid % 16)) logits[e] = dot[0];
    }
    __syncthreads();
    if (tid >= 64) return;
    Candidate a = {tid < experts ? logits[tid] : -INFINITY, tid};
    Candidate b = {tid + 64 < experts ? logits[tid + 64] : -INFINITY, tid + 64};
    Candidate pick = wave_best(best(a, b));
    float peak = pick.score;
    float mass = sum_lanes(expf(a.score - peak) + expf(b.score - peak));
    float chosen = 0.f;
    int base = blockIdx.x * top;
    for (int j = 0; j < top; ++j) {
        if (j) pick = wave_best(best(a, b));
        float prob = expf(pick.score - peak) / mass;
        chosen += prob;
        if (!tid) {
            ids[base + j] = pick.id;
            probs[base + j] = prob;
            if (trace && unsigned(*cursor) < unsigned(maxlen)) {
                size_t step = size_t(layer) * maxlen + *cursor;
                trace[step * gridDim.x * top + base + j] = pick.id;
            }
        }
        if (pick.id == a.id) a.score = -INFINITY;
        if (pick.id == b.id) b.score = -INFINITY;
    }
    if (!tid && renorm)
        for (int j = 0; j < top; ++j) probs[base + j] /= chosen;
}

// Fused single-launch router supporting up to 256 experts (eliminating the
// router_scores -> router_select serial drain and HBM logit round-trip, F1).
// Caches the BF16 input row in LDS when dim <= 8192 for bit-exact bf_dot parity.
__global__ __launch_bounds__(256)
void router_fused_w71b(const bf *x, const uint4 *w, int *ids, float *probs,
                       int experts, int top, int dim, bool renorm, int *trace,
                       const int *cursor, int maxlen, int layer) {
    constexpr int MaxCachedVec4 = 1024;  // 16 KiB LDS -> covers dim <= 8192 BF16
    __shared__ uint4 s_x[MaxCachedVec4];
    __shared__ float logits[256];
    int tid = threadIdx.x;
    int vectors = dim / 8;
    const uint4 *x4 = reinterpret_cast<const uint4 *>(x + size_t(blockIdx.x) * dim);
    bool cached = vectors <= MaxCachedVec4;
    if (cached) {
        for (int j = tid; j < vectors; j += 256) s_x[j] = x4[j];
        __syncthreads();
    }
    const uint4 *src4 = cached ? s_x : x4;
    int e_limit = ((experts + 15) / 16) * 16;
    for (int e = tid / 16; e < e_limit; e += 16) {
        float acc = 0.f;
        if (e < experts) {
            size_t row_base = size_t(e) * vectors;
            for (int j = tid % 16; j < vectors; j += 16) {
                uint4 g = w[row_base + j];
                uint4 xv = src4[j];
                float4 lo = unpack(xv.x, xv.y), hi = unpack(xv.z, xv.w);
                acc += dot4(lo, unpack(g.x, g.y)) + dot4(hi, unpack(g.z, g.w));
            }
        }
        float dot = sum_lanes<16>(acc);
        if (e < experts && !(tid % 16)) logits[e] = dot;
    }
    __syncthreads();
    if (tid >= 64) return;
    Candidate c[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = tid + 64 * k;
        c[k] = {idx < experts ? logits[idx] : -INFINITY, idx};
    }
    Candidate pick = wave_best(best(best(c[0], c[1]), best(c[2], c[3])));
    float peak = pick.score;
    float local_exp = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) local_exp += expf(c[k].score - peak);
    float mass = sum_lanes(local_exp);
    float chosen = 0.f;
    size_t base = size_t(blockIdx.x) * top;
    for (int j = 0; j < top; ++j) {
        if (j) pick = wave_best(best(best(c[0], c[1]), best(c[2], c[3])));
        float prob = expf(pick.score - peak) / mass;
        chosen += prob;
        if (!tid) {
            ids[base + j] = pick.id;
            probs[base + j] = prob;
            if (trace && unsigned(*cursor) < unsigned(maxlen)) {
                size_t step = size_t(layer) * maxlen + size_t(*cursor);
                trace[step * size_t(gridDim.x) * top + base + j] = pick.id;
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            if (pick.id == c[k].id) c[k].score = -INFINITY;
    }
    if (!tid && renorm)
        for (int j = 0; j < top; ++j) probs[base + j] /= chosen;
}

__global__ void router_scores(const bf *x, const uint4 *w, float *logits, int experts, int dim) {
    int e = blockIdx.x * 4 + threadIdx.x / 16;
    if (e >= experts) return;
    const bf *src[1] = {x + size_t(blockIdx.y)*dim};
    float dot[1];
    bf_dot<false,1>(src, w, nullptr, e, dim, dot);
    if (!(threadIdx.x % 16)) logits[size_t(blockIdx.y)*experts + e] = dot[0];
}

__global__ void router_select(const float *scores, int *ids, float *probs, int experts, int top,
                              bool renorm, int *trace, const int *cursor, int maxlen, int layer) {
    const float *logits = scores + size_t(blockIdx.x)*experts;
    int tid = threadIdx.x;
    Candidate a = {tid < experts ? logits[tid] : -INFINITY, tid};
    Candidate b = {tid + 64 < experts ? logits[tid + 64] : -INFINITY, tid + 64};
    Candidate pick = wave_best(best(a, b));
    float peak = pick.score;
    float mass = sum_lanes(expf(a.score - peak) + expf(b.score - peak));
    float chosen = 0.f;
    int base = blockIdx.x * top;
    for (int j = 0; j < top; ++j) {
        if (j) pick = wave_best(best(a, b));
        float prob = expf(pick.score - peak) / mass;
        chosen += prob;
        if (!tid) {
            ids[base + j] = pick.id;
            probs[base + j] = prob;
            if (trace && unsigned(*cursor) < unsigned(maxlen)) {
                size_t step = size_t(layer) * maxlen + *cursor;
                trace[step * gridDim.x * top + base + j] = pick.id;
            }
        }
        if (pick.id == a.id) a.score = -INFINITY;
        if (pick.id == b.id) b.score = -INFINITY;
    }
    if (!tid && renorm)
        for (int j = 0; j < top; ++j) probs[base + j] /= chosen;
}

using Panel = Packed<__half>;

template<bool Gate, bool Q4, int Rows, bool Fast>
__device__ inline void expert_tile(const bf *x, Panel w, Panel up, void *out,
                                  int top, int n, int k, int expert, int col,
                                  int base, u64 mask) {
    int route[Rows];
    const bf *src[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        route[r] = base + __builtin_ctzll(mask);
        mask &= mask - 1;
        src[r] = x + size_t(Gate ? route[r] / top : route[r]) * k;
    }
    size_t row = size_t(expert) * n + col;
    float result[Rows] = {};
    if constexpr (Q4)
        q4_vec_dot<32, Gate, Rows, true, Fast>(src, w, up, row, row, k, result);
    else
        bf_stream_dot<32, Gate, Rows>(src, w.words, up.words, row, k, result);
    if (!(threadIdx.x % 32)) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r)
            store(out, size_t(route[r]) * n + col, result[r], !Gate);
    }
}

// A wave-wide ballot groups all matching routes within an eight-token
// window. Only the first matching route issues loads for this expert.
template<bool Gate, bool Q4, bool Fast>
__global__ void experts(const bf *x, const int *ids, Panel w, Panel up, void *out,
                        int e, int top, int n, int k, int routes) {
    int route = blockIdx.y + blockIdx.z * gridDim.y;
    if (route >= routes) return;
    int expert = ids[route];
    int base = route / (8 * top) * (8 * top);
    int lane = threadIdx.x % 64;
    u64 mask = __ballot(lane < 8 * top && base + lane < routes && ids[base + lane] == expert);
    int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (col >= n) return;
    if (unsigned(expert) >= unsigned(e)) {
        if (!(lane % 32)) store(out, size_t(route) * n + col, NAN, !Gate);
        return;
    }
    if (route != base + __builtin_ctzll(mask)) return;
    while (mask) {
        u64 rest = mask & (mask - 1);
        if (rest)
            expert_tile<Gate, Q4, 2, Fast>(x, w, up, out, top, n, k, expert, col, base, mask);
        else
            expert_tile<Gate, Q4, 1, Fast>(x, w, up, out, top, n, k, expert, col, base, mask);
        mask = rest & (rest - 1);
    }
}

__global__ void combine(const float *partial, const float *probs, bf *out,
                        const bf *res, int top, int dim, int rows) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y + blockIdx.z * gridDim.y;
    if (col >= dim || row >= rows) return;
    size_t idx = size_t(row) * dim + col;
    float total = 0;
    for (int j = 0; j < top; ++j) {
        int route = row * top + j;
        total = fmaf(probs[route], partial[size_t(route) * dim + col], total);
    }
    out[idx] = mat_bf16(total + (res ? mat_f32(res[idx]) : 0.f));
}

template<bool Q4, bool Fast>
int launch_experts(hipStream_t stream, void **p, const int *d) {
    int m = d[0], e = d[1], top = d[2], dim = d[3], hidden = d[4];
    if (hidden < 1 || hidden % 64 || !aligned4(p[3], p[4], p[5], p[6]) ||
        !p[3] || !p[4] || !p[5] || !p[6] || !p[7] || !p[8] ||
        (Q4 && (!p[10] || !p[11] || !p[12]))) return hipErrorInvalidValue;
    auto panel = [p](int j) -> Panel {
        return {static_cast<uint4 *>(p[3 + j]),
                Q4 ? static_cast<__half *>(p[10 + j]) : nullptr, nullptr};
    };
    auto ids = static_cast<int *>(p[1]);
    auto active = static_cast<bf *>(p[6]);
    auto partial = static_cast<float *>(p[7]);
    // B=16, T=512, top=8 already needs 65536 route blocks. Keep
    // the ballot window in flattened route order across grid planes.
    auto grid = [](unsigned cols, unsigned rows) {
        unsigned planes = blocks(rows, 65535);
        return dim3(cols, blocks(rows, planes), planes);
    };
    RUN((experts<true, Q4, Fast>), grid(blocks(hidden, 8), m * top), 256,
        static_cast<bf *>(p[0]), ids, panel(0), panel(1), active, e, top, hidden, dim, m * top);
    RUN((experts<false, Q4, Fast>), grid(blocks(dim, 8), m * top), 256,
        active, ids, panel(2), Panel{}, partial, e, top, dim, hidden, m * top);
    RUN(combine, grid(blocks(dim), m), 256, partial, static_cast<float *>(p[2]),
        static_cast<bf *>(p[8]), static_cast<bf *>(p[9]), top, dim, m);
    return hipSuccess;
}

// Batch-global deterministic expert grouping (histogram -> exclusive prefix sum
// -> stable ascending-route scatter -> 16-row tile descriptors) followed by
// grouped BM16 Q4 MFMA (m_e >= 8) or multi-route vector dot (m_e < 8).
struct alignas(16) ExpertTile {
    int expert;        // 0..e-1, or -1 for invalid-route NaN tile
    int start;         // start index in route_order[0..routes-1]
    int count;         // 1..16 valid rows in this tile
    int bucket_count;  // total routes in this expert bucket (m_e)
};

inline int64_t moe_max_tiles(int64_t routes, int e) {
    int64_t cap = int64_t(e) + 1 + routes / 16;
    return routes < cap ? routes : cap;
}

inline size_t moe_group_align4(size_t n) { return (n + 3) & ~size_t(3); }

struct MoeGroupOffsets {
    size_t counts;
    size_t offsets;
    size_t route_order;
    size_t tile_count;
    size_t tiles;
    size_t total_bytes;
};

inline MoeGroupOffsets moe_group_offsets(int64_t routes, int e) {
    size_t off_counts = 0;
    size_t off_offsets = off_counts + moe_group_align4(size_t(e) + 1);
    size_t off_order = off_offsets + moe_group_align4(size_t(e) + 2);
    size_t off_tcount = off_order + moe_group_align4(size_t(routes));
    size_t off_tiles = off_tcount + 4;
    int64_t max_t = moe_max_tiles(routes, e);
    size_t total_ints = off_tiles + size_t(max_t) * 4;
    return {off_counts, off_offsets, off_order, off_tcount, off_tiles, total_ints * sizeof(int)};
}

struct MoeGroupLayout {
    int *counts;
    int *offsets;
    int *route_order;
    int *tile_count;
    ExpertTile *tiles;
    size_t total_bytes;
};

inline MoeGroupLayout moe_group_bind(void *base, const MoeGroupOffsets &off) {
    int *p = static_cast<int *>(base);
    return {p + off.counts, p + off.offsets, p + off.route_order, p + off.tile_count,
            reinterpret_cast<ExpertTile *>(p + off.tiles), off.total_bytes};
}

// Exact 9-ballot match-any in wave64 for 9-bit bucket IDs in [0, 256].
// Uniform across all 64 lanes (zero divergence, zero loops over active experts).
__device__ inline u64 wave64_match_bucket(int b, bool active) {
    u64 mask = __ballot(active);
    #pragma unroll
    for (int bit = 0; bit < 9; ++bit) {
        bool set = active && ((b >> bit) & 1);
        u64 bit_mask = __ballot(set);
        mask &= set ? bit_mask : ~bit_mask;
    }
    return active ? mask : u64(0);
}

// Uniform wave64 inclusive scan using __shfl (works on CDNA3 wave64 and CPU emulator).
__device__ inline int wave64_inclusive_scan(int x) {
    int lane = threadIdx.x & 63;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        int src = lane >= d ? lane - d : 0;
        int other = __shfl(x, src, 64);
        if (lane >= d) x += other;
    }
    return x;
}

// Zero-atomic deterministic parallel warp-LDS histogram + parallel prefix-sum
// + parallel ballot scatter for e <= 256 experts (F1: eliminates 1.92 ms 1-CTA
// serial prefix + O(routes) bucket-scan stall while producing bit-identical
// strictly-ascending route_order and tile descriptors).
__global__ __launch_bounds__(256)
void moe_group_build(const int *ids, int routes, int e,
                     int *counts, int *offsets, int *route_order,
                     int *tile_count, ExpertTile *tiles) {
    constexpr int MaxBuckets = 257;  // e <= 256 experts + 1 invalid sentinel bucket
    __shared__ int s_wave_counts[4][MaxBuckets];
    __shared__ int s_wave_base[4][MaxBuckets];
    __shared__ int s_counts[MaxBuckets];
    __shared__ int s_offsets[MaxBuckets + 1];
    __shared__ int s_tile_off[MaxBuckets + 1];
    __shared__ int s_carry[8];

    int tid = threadIdx.x;
    int wave = tid >> 6, lane = tid & 63;
    int buckets = e + 1;

    // Zero per-wave private histograms in parallel (no atomics).
    for (int b = tid; b < buckets; b += 256) {
        s_wave_counts[0][b] = 0;
        s_wave_counts[1][b] = 0;
        s_wave_counts[2][b] = 0;
        s_wave_counts[3][b] = 0;
    }
    __syncthreads();

    // Contiguous wave partition preserves global ascending route order across waves.
    // Uniform chunk loop with explicit __syncthreads() guarantees standard HIP LDS
    // memory ordering even when elected bucket leaders change across chunks.
    int per_wave = (routes + 3) / 4;
    int max_chunks = (per_wave + 63) / 64;
    int w_begin = wave * per_wave;
    if (w_begin > routes) w_begin = routes;
    int w_end = w_begin + per_wave;
    if (w_end > routes) w_end = routes;
    u64 lower_mask = (u64(1) << lane) - 1;

    // Pass 1: zero-atomic per-wave histogram via wave64 ballot match-any.
    for (int chunk = 0; chunk < max_chunks; ++chunk) {
        int r = w_begin + chunk * 64 + lane;
        bool active = r < w_end;
        int ex = active ? ids[r] : 0;
        int b = active ? ((unsigned(ex) < unsigned(e)) ? ex : e) : 0;
        u64 eq = wave64_match_bucket(b, active);
        int rank = active ? __builtin_popcountll(eq & lower_mask) : 1;
        if (active && rank == 0)
            s_wave_counts[wave][b] += __builtin_popcountll(eq);
        __syncthreads();
    }

    // Pass 2: parallel 4-wave exclusive prefix sum over buckets[0..min(255, buckets-1)].
    int total_c = 0, ntiles = 0;
    if (tid < buckets) {
        int c0 = s_wave_counts[0][tid];
        int c1 = s_wave_counts[1][tid];
        int c2 = s_wave_counts[2][tid];
        int c3 = s_wave_counts[3][tid];
        total_c = c0 + c1 + c2 + c3;
        ntiles = (total_c + 15) / 16;
        counts[tid] = total_c;
        s_counts[tid] = total_c;
        s_wave_base[0][tid] = 0;
        s_wave_base[1][tid] = c0;
        s_wave_base[2][tid] = c0 + c1;
        s_wave_base[3][tid] = c0 + c1 + c2;
    }
    int scan_c = wave64_inclusive_scan(total_c);
    int scan_t = wave64_inclusive_scan(ntiles);
    if (lane == 63) {
        s_carry[wave] = scan_c;
        s_carry[4 + wave] = scan_t;
    }
    __syncthreads();

    int c_carry = 0, t_carry = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < wave) {
            c_carry += s_carry[w];
            t_carry += s_carry[4 + w];
        }
    }
    if (tid < buckets) {
        int excl_c = (scan_c - total_c) + c_carry;
        int excl_t = (scan_t - ntiles) + t_carry;
        s_offsets[tid] = excl_c;
        offsets[tid] = excl_c;
        s_tile_off[tid] = excl_t;
        s_wave_base[0][tid] += excl_c;
        s_wave_base[1][tid] += excl_c;
        s_wave_base[2][tid] += excl_c;
        s_wave_base[3][tid] += excl_c;
    }
    if (tid == 0) {
        int sum_c = (s_carry[0] + s_carry[1]) + (s_carry[2] + s_carry[3]);
        int sum_t = (s_carry[4] + s_carry[5]) + (s_carry[6] + s_carry[7]);
        if (buckets == 257) {
            int c0 = s_wave_counts[0][256];
            int c1 = s_wave_counts[1][256];
            int c2 = s_wave_counts[2][256];
            int c3 = s_wave_counts[3][256];
            int last_c = c0 + c1 + c2 + c3;
            int last_t = (last_c + 15) / 16;
            counts[256] = last_c;
            s_counts[256] = last_c;
            s_offsets[256] = sum_c;
            offsets[256] = sum_c;
            s_tile_off[256] = sum_t;
            s_wave_base[0][256] = sum_c;
            s_wave_base[1][256] = sum_c + c0;
            s_wave_base[2][256] = sum_c + c0 + c1;
            s_wave_base[3][256] = sum_c + c0 + c1 + c2;
            sum_c += last_c;
            sum_t += last_t;
        }
        s_offsets[buckets] = sum_c;
        offsets[buckets] = sum_c;
        s_tile_off[buckets] = sum_t;
        *tile_count = sum_t;
    }
    __syncthreads();

    // Generate BM16 tile descriptors in parallel across all buckets.
    for (int b = tid; b < buckets; b += 256) {
        int c = s_counts[b];
        int start = s_offsets[b];
        int tbase = s_tile_off[b];
        int expert_id = b < e ? b : -1;
        int nt = (c + 15) / 16;
        for (int t = 0; t < nt; ++t) {
            int rem = c - t * 16;
            tiles[tbase + t] = ExpertTile{expert_id, start + t * 16, rem < 16 ? rem : 16, c};
        }
    }

    // Pass 3: deterministic zero-atomic parallel scatter in strictly ascending route order.
    // Explicit __syncthreads() enforces LDS read-before-write cursor ordering across chunks.
    for (int chunk = 0; chunk < max_chunks; ++chunk) {
        int r = w_begin + chunk * 64 + lane;
        bool active = r < w_end;
        int ex = active ? ids[r] : 0;
        int b = active ? ((unsigned(ex) < unsigned(e)) ? ex : e) : 0;
        u64 eq = wave64_match_bucket(b, active);
        int rank = active ? __builtin_popcountll(eq & lower_mask) : 0;
        int cnt = active ? __builtin_popcountll(eq) : 0;
        int dst_base = active ? s_wave_base[wave][b] : 0;
        __syncthreads();
        if (active) {
            route_order[dst_base + rank] = r;
            if (rank == 0) s_wave_base[wave][b] = dst_base + cnt;
        }
        __syncthreads();
    }
}

template<int BK>
struct GroupedAStrip {
    static constexpr int V = BK / 8, Count = (16 * V + 255) / 256;
    uint4 data[Count];

    __device__ void fetch(const uint4 *x, const int *route_order, int tile_start,
                          int tile_count, bool is_gate, int top,
                          int stride, int start, int end) {
        #pragma unroll
        for (int j = 0; j < Count; ++j) {
            int v = threadIdx.x + 256 * j, row = v / V, col = start + v % V;
            if (v < 16 * V && row < tile_count && col < end) {
                int route = route_order[tile_start + row];
                int src_row = is_gate ? route / top : route;
                data[j] = x[size_t(src_row) * stride + col];
            } else {
                data[j] = uint4{};
            }
        }
    }

    __device__ void deposit(u64 *dst) const {
        #pragma unroll
        for (int j = 0; j < Count; ++j) {
            int v = threadIdx.x + 256 * j;
            if (v < 16 * V) {
                uint4 a = data[j];
                dst[dense_slot<BK>(v / V, 2 * (v % V))] = u64(a.x) | (u64(a.y) << 32);
                dst[dense_slot<BK>(v / V, 2 * (v % V) + 1)] = u64(a.z) | (u64(a.w) << 32);
            }
        }
    }
};

template<int Rows, bool Gate, bool Fast>
__device__ inline void expert_group_vec_chunk(const bf *x, const int *route_order, int pos,
                                              Panel w, Panel up, void *out,
                                              int top, int n, int k, size_t row, int col) {
    int routes_r[Rows];
    const bf *src[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        routes_r[r] = route_order[pos + r];
        src[r] = x + size_t(Gate ? routes_r[r] / top : routes_r[r]) * k;
    }
    float res[Rows] = {};
    q4_vec_dot<32, Gate, Rows, true, Fast>(src, w, up, row, row, k, res);
    if (!(threadIdx.x % 32)) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r)
            store(out, size_t(routes_r[r]) * n + col, res[r], !Gate);
    }
}

// Batch-uniform grouped vector kernel (used for m < 16): exact FP32 affine
// arithmetic independent of sibling expert occupancy (zero 7->8 drift), while
// reusing each expert weight across up to 4 grouped routes per tile.
template<int BN, bool Gate, bool Fast>
__global__ __launch_bounds__(256, 2)
void experts_grouped_vec(const bf *x, const int *route_order, const int *tile_count,
                         const ExpertTile *tiles, Panel w, Panel up, void *out,
                         int top, int n, int k) {
    static_assert(BN == 16 || BN == 32);
    int tile_idx = blockIdx.y + blockIdx.z * gridDim.y;
    if (tile_idx >= *tile_count) return;
    ExpertTile tile = tiles[tile_idx];
    int col_base = blockIdx.x * BN;
    int tid = threadIdx.x;

    if (tile.expert < 0) {
        for (int c = tid / 32; c < BN; c += 8) {
            int col = col_base + c;
            if (col < n && !(tid % 32)) {
                for (int r = 0; r < tile.count; ++r)
                    store(out, size_t(route_order[tile.start + r]) * n + col, NAN, !Gate);
            }
        }
        return;
    }

    for (int c_off = 0; c_off < BN; c_off += 8) {
        int col = col_base + c_off + tid / 32;
        if (col >= n) continue;
        size_t row = size_t(tile.expert) * n + col;
        int rem = tile.count;
        int pos = tile.start;
        while (rem > 0) {
            if (rem >= 4) {
                expert_group_vec_chunk<4, Gate, Fast>(x, route_order, pos, w, up, out, top, n, k, row, col);
                pos += 4; rem -= 4;
            } else if (rem == 3) {
                expert_group_vec_chunk<3, Gate, Fast>(x, route_order, pos, w, up, out, top, n, k, row, col);
                pos += 3; rem -= 3;
            } else if (rem == 2) {
                expert_group_vec_chunk<2, Gate, Fast>(x, route_order, pos, w, up, out, top, n, k, row, col);
                pos += 2; rem -= 2;
            } else {
                expert_group_vec_chunk<1, Gate, Fast>(x, route_order, pos, w, up, out, top, n, k, row, col);
                pos += 1; rem -= 1;
            }
        }
    }
}

// Batch-uniform grouped BM16 Q4 MFMA kernel (used for m >= 16): every bucket
// uses the exact same BF16 MFMA rounding and K-reduction order regardless of
// sibling routing occupancy (guarantees same_vs_distinct == 0.0 and prefill
// causality across forced 7->8 transitions). Zero B-LDS exchange!
// F1b: BM is strictly 16 (BM=8 cut by +32.6% real-route tile bloat).
template<int BN, bool Gate, bool Fast, bool Finite = false>
__device__ inline __attribute__((always_inline))
void experts_grouped_mfma_body(const bf *x, const int *route_order, const int *tile_count,
                               const ExpertTile *tiles, Panel w, Panel up, void *out,
                               int top, int n, int k) {
    constexpr int Panels = Gate ? 2 : 1;
    using Tile = Q4Tile<16, BN, Panels, Finite>;
    static_assert(BN == 16 || BN == 32);
    static_assert(sizeof(typename Tile::Storage) <= 32768);
    __shared__ typename Tile::Storage lds;

    int tile_idx = blockIdx.y + blockIdx.z * gridDim.y;
    if (tile_idx >= *tile_count) return;
    ExpertTile tile = tiles[tile_idx];
    int col_base = blockIdx.x * BN;
    int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;

    if (tile.expert < 0) {
        for (int c = tid / 32; c < BN; c += 8) {
            int col = col_base + c;
            if (col < n && !(tid % 32)) {
                for (int r = 0; r < tile.count; ++r)
                    store(out, size_t(route_order[tile.start + r]) * n + col, NAN, !Gate);
            }
        }
        return;
    }

    constexpr int Split = Tile::Split, NW = Tile::NW, BK = Tile::BK;
    const uint4 *x4 = reinterpret_cast<const uint4 *>(x);
    size_t w_off = size_t(tile.expert) * n * (k / 32);
    Panel ew{w.words + w_off, w.scales + w_off, nullptr};
    Panel eup{Gate ? up.words + w_off : nullptr, Gate ? up.scales + w_off : nullptr, nullptr};

    GroupedAStrip<BK> a;
    Q4Vector weight[Panels];
    f4 acc[Panels] = {};
    int k_stride4 = k / 8;
    int k_stride32 = k / 32;

    auto fetch_stage = [&](int64_t start) {
        a.fetch(x4, route_order, tile.start, tile.count, Gate, top, k_stride4, int(start / 8), k_stride4);
        int w_row = wave / Split * 16 + lane / 4;
        int w_v = int(start / 32) + wave % Split * 4 + lane % 4;
        #pragma unroll
        for (int p = 0; p < Panels; ++p)
            weight[p].template fetch<true, Finite>(p ? eup : ew, col_base + w_row, n, k_stride32, w_v, k_stride32);
    };

    int64_t k64 = k;
    fetch_stage(0);
    #pragma unroll 1
    for (int64_t base = 0, s = 0; base < k64; base += BK, s ^= 1) {
        u64 *a_tile = lds.stage[s];
        Q4Vector current[Panels];
        #pragma unroll
        for (int p = 0; p < Panels; ++p) current[p] = weight[p];
        a.deposit(a_tile);
        if (base + BK < k64) fetch_stage(base + BK);
        int src = (lane % 16) * 4 + lane / 16;
        #pragma unroll
        for (int p = 0; p < Panels; ++p) current[p] = current[p].from_lane(src);
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            int frag = (wave % Split * 4 + lane / 16) * 8 + t;
            u64 av = a_tile[dense_slot<BK>(lane % 16, frag)];
            #pragma unroll
            for (int p = 0; p < Panels; ++p)
                acc[p] = mma<BF16>(av, current[p].template fragment_t<Finite>(t), acc[p]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < Panels; ++p) lds.partial[wave][p][lane] = acc[p];
    __syncthreads();
    if (wave % Split) return;
    #pragma unroll
    for (int j = 1; j < Split; ++j) {
        #pragma unroll
        for (int p = 0; p < Panels; ++p) acc[p] += lds.partial[wave + j][p][lane];
    }
    int out_col = col_base + (wave / Split % NW) * 16 + lane % 16;
    if (out_col < n) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int local_row = 4 * (lane / 16) + r;
            if (local_row < tile.count) {
                float value = acc[0][r];
                if constexpr (Gate)
                    value = gated(mat_f32(mat_bf16(value)), mat_f32(mat_bf16(acc[1][r])));
                int dst_row = route_order[tile.start + local_row];
                store(out, size_t(dst_row) * n + out_col, value, !Gate);
            }
        }
    }
}

template<int BN, bool Gate, bool Fast>
__global__ __launch_bounds__(256, 2)
void experts_grouped_mfma(const bf *x, const int *route_order, const int *tile_count,
                          const ExpertTile *tiles, Panel w, Panel up, void *out,
                          int top, int n, int k) {
    experts_grouped_mfma_body<BN, Gate, Fast, false>(
        x, route_order, tile_count, tiles, w, up, out, top, n, k);
}

// Certified proven-finite grouped BM16 Q4 MFMA (F3c: +22.2% gate_up, +16.5% down, 0 bit diffs).
template<int BN, bool Gate, bool Fast>
__global__ __launch_bounds__(256, 2)
void experts_grouped_finite_mfma(const bf *x, const int *route_order, const int *tile_count,
                                 const ExpertTile *tiles, Panel w, Panel up, void *out,
                                 int top, int n, int k) {
    experts_grouped_mfma_body<BN, Gate, Fast, true>(
        x, route_order, tile_count, tiles, w, up, out, top, n, k);
}

template<bool Fast, bool Finite = false>
int launch_experts_grouped(hipStream_t stream, void **p, const int *d) {
    int m = d[0], e = d[1], top = d[2], dim = d[3], hidden = d[4];
    if (m < 1 || e < 1 || e > 256 || top < 1 || top > 8 || top > e ||
        dim < 1 || dim % 64 || dim > INT32_MAX - 512 ||
        hidden < 1 || hidden % 64 || hidden > INT32_MAX - 512 ||
        !aligned4(p[0], p[3], p[4], p[5], p[6], p[13]) ||
        !p[1] || !p[2] || !p[3] || !p[4] || !p[5] || !p[6] || !p[7] || !p[8] ||
        !p[10] || !p[11] || !p[12] || !p[13] ||
        ((uintptr_t(p[1]) | uintptr_t(p[2]) | uintptr_t(p[7])) % alignof(int)) ||
        ((uintptr_t(p[8]) | uintptr_t(p[9])) % alignof(bf)) ||
        ((uintptr_t(p[10]) | uintptr_t(p[11]) | uintptr_t(p[12])) % alignof(Q4Params<__half>)))
        return hipErrorInvalidValue;
    int64_t routes64 = int64_t(m) * top;
    if (routes64 < 1 || routes64 > 0x3fffffff) return hipErrorInvalidValue;
    int routes = int(routes64);
    MoeGroupOffsets off = moe_group_offsets(routes64, e);
    if (d[6] < 0 || off.total_bytes > size_t(INT32_MAX) || size_t(d[6]) < off.total_bytes)
        return hipErrorInvalidValue;
    MoeGroupLayout work = moe_group_bind(p[13], off);
    auto panel = [p](int j) -> Panel {
        return {static_cast<uint4 *>(p[3 + j]), static_cast<__half *>(p[10 + j]), nullptr};
    };
    auto ids = static_cast<int *>(p[1]);
    auto active = static_cast<bf *>(p[6]);
    auto partial = static_cast<float *>(p[7]);
    int max_tiles = int(moe_max_tiles(routes64, e));
    unsigned planes = blocks(max_tiles, 65535);
    unsigned tile_y = blocks(max_tiles, planes);
    auto combine_grid = [](unsigned cols, unsigned rows) {
        unsigned p_cnt = blocks(rows, 65535);
        return dim3(cols, blocks(rows, p_cnt), p_cnt);
    };
    RUN(moe_group_build, 1, 256, ids, routes, e, work.counts, work.offsets,
        work.route_order, work.tile_count, work.tiles);
    if (m >= 16) {
        if constexpr (Finite) {
            if (!(hidden % 32)) {
                RUN((experts_grouped_finite_mfma<32, true, Fast>), dim3(blocks(hidden, 32), tile_y, planes), 256,
                    static_cast<bf *>(p[0]), work.route_order, work.tile_count, work.tiles,
                    panel(0), panel(1), active, top, hidden, dim);
            } else {
                RUN((experts_grouped_finite_mfma<16, true, Fast>), dim3(blocks(hidden, 16), tile_y, planes), 256,
                    static_cast<bf *>(p[0]), work.route_order, work.tile_count, work.tiles,
                    panel(0), panel(1), active, top, hidden, dim);
            }
            if (!(dim % 32)) {
                RUN((experts_grouped_finite_mfma<32, false, Fast>), dim3(blocks(dim, 32), tile_y, planes), 256,
                    active, work.route_order, work.tile_count, work.tiles,
                    panel(2), Panel{}, partial, top, dim, hidden);
            } else {
                RUN((experts_grouped_finite_mfma<16, false, Fast>), dim3(blocks(dim, 16), tile_y, planes), 256,
                    active, work.route_order, work.tile_count, work.tiles,
                    panel(2), Panel{}, partial, top, dim, hidden);
            }
        } else {
            if (!(hidden % 32)) {
                RUN((experts_grouped_mfma<32, true, Fast>), dim3(blocks(hidden, 32), tile_y, planes), 256,
                    static_cast<bf *>(p[0]), work.route_order, work.tile_count, work.tiles,
                    panel(0), panel(1), active, top, hidden, dim);
            } else {
                RUN((experts_grouped_mfma<16, true, Fast>), dim3(blocks(hidden, 16), tile_y, planes), 256,
                    static_cast<bf *>(p[0]), work.route_order, work.tile_count, work.tiles,
                    panel(0), panel(1), active, top, hidden, dim);
            }
            if (!(dim % 32)) {
                RUN((experts_grouped_mfma<32, false, Fast>), dim3(blocks(dim, 32), tile_y, planes), 256,
                    active, work.route_order, work.tile_count, work.tiles,
                    panel(2), Panel{}, partial, top, dim, hidden);
            } else {
                RUN((experts_grouped_mfma<16, false, Fast>), dim3(blocks(dim, 16), tile_y, planes), 256,
                    active, work.route_order, work.tile_count, work.tiles,
                    panel(2), Panel{}, partial, top, dim, hidden);
            }
        }
    } else {
        RUN((experts_grouped_vec<16, true, Fast>), dim3(blocks(hidden, 16), tile_y, planes), 256,
            static_cast<bf *>(p[0]), work.route_order, work.tile_count, work.tiles,
            panel(0), panel(1), active, top, hidden, dim);
        RUN((experts_grouped_vec<16, false, Fast>), dim3(blocks(dim, 16), tile_y, planes), 256,
            active, work.route_order, work.tile_count, work.tiles,
            panel(2), Panel{}, partial, top, dim, hidden);
    }
    RUN(combine, combine_grid(blocks(dim), m), 256, partial, static_cast<float *>(p[2]),
        static_cast<bf *>(p[8]), static_cast<bf *>(p[9]), top, dim, m);
    return hipSuccess;
}

__device__ inline Candidate block_best(Candidate a) {
    __shared__ Candidate part[4];
    a = wave_best(a);
    if (!(threadIdx.x % 64)) part[threadIdx.x / 64] = a;
    __syncthreads();
    a = best(best(part[0], part[1]), best(part[2], part[3]));
    __syncthreads();
    return a;
}

struct Chunk {
    Candidate pick;
    int bad;
};
static_assert(sizeof(Chunk) == 12);

__global__ void select_chunks(const float *logits, Chunk *tmp, int vocab) {
    Candidate pick = {-INFINITY, 0};
    int bad = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = blockIdx.x * 1024 + threadIdx.x + 256 * j;
        if (i < vocab) {
            float value = logits[size_t(blockIdx.y) * vocab + i];
            if (isfinite(value)) pick = best(pick, {value, i});
            else ++bad;
        }
    }
    pick = block_best(pick);
    int count = int(block_sum(float(bad)));
    if (!threadIdx.x) tmp[blockIdx.y * gridDim.x + blockIdx.x] = {pick, count};
}

__global__ void advance(const Chunk *tmp, int *out, int *input, int *cursor, int *nf, int chunks) {
    Candidate pick = {-INFINITY, 0};
    int bad = 0;
    for (int j = threadIdx.x; j < chunks; j += 64) {
        Chunk x = tmp[blockIdx.x * chunks + j];
        pick = best(pick, x.pick);
        bad += x.bad;
    }
    pick = wave_best(pick);
    int count = int(sum_lanes(float(bad)));
    if (!threadIdx.x) {
        out[blockIdx.x] = pick.id;
        if (input) input[blockIdx.x] = pick.id;
        if (!blockIdx.x && cursor) ++*cursor;
        if (nf && count) atomicAdd(nf, count);
    }
}

// Selection finishes across all rows before the independent publication kernel.
__global__ void hip_loop_select(const Chunk *tmp, int *selected, int *bad, int chunks,
                                const HipLoopState *state) {
    int row = blockIdx.x;
    if (state[row].done) return;
    Candidate pick = {-INFINITY, 0};
    int count = 0;
    for (int j = threadIdx.x; j < chunks; j += 64) {
        Chunk x = tmp[row * chunks + j];
        pick = best(pick, x.pick);
        count += x.bad;
    }
    pick = wave_best(pick);
    count = int(sum_lanes(float(count)));
    if (!threadIdx.x) {
        selected[row] = pick.id;
        bad[row] = count;
    }
}

__global__ void hip_loop_advance(HipLoopState *state, const int *selected, const int *bad,
                                 int *tokens, int *out, int *history, HipLoopConfig cfg) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= cfg.rows) return;
    HipLoopState &s = state[r];
    if (s.done) return;
    if (unsigned(s.cursor) >= unsigned(cfg.capacity) ||
        unsigned(s.steps) >= unsigned(cfg.max_steps) || bad[r] ||
        unsigned(selected[r]) >= unsigned(cfg.vocab)) {
        s.done = 1;
        s.nonfinite = bad[r];
        return;
    }
    int token = selected[r];
    history[size_t(s.steps) * cfg.rows + r] = token;
    out[r] = tokens[r] = token;
    ++s.cursor;
    ++s.steps;
    s.done = token == cfg.eos || s.cursor >= cfg.capacity || s.steps >= cfg.max_steps;
}

// Diagnostic path: compute the full log normalizer, retaining five IDs.
__global__ void log_top5(const float *logits, int *ids, float *logp, int vocab) {
    logits += size_t(blockIdx.x) * vocab;
    Candidate prev = {INFINITY, -1};
    float peak = 0.f, log_mass = 0.f;
    for (int rank = 0; rank < 5; ++rank) {
        Candidate pick = {-INFINITY, vocab};
        for (int i = threadIdx.x; i < vocab; i += 256) {
            float x = logits[i];
            if (x < prev.score || (x == prev.score && i > prev.id)) pick = best(pick, {x, i});
        }
        prev = block_best(pick);
        if (!rank) {
            peak = prev.score;
            float mass = 0;
            for (int i = threadIdx.x; i < vocab; i += 256) mass += expf(logits[i] - peak);
            log_mass = logf(block_sum(mass));
        }
        if (!threadIdx.x) {
            ids[5 * blockIdx.x + rank] = prev.id;
            logp[5 * blockIdx.x + rank] = (prev.score - peak) - log_mass;
        }
    }
}

template<bool Fast>
int launch_attention(hipStream_t stream, void **p, Context ctx, int m, int splits, bool prefill) {
    if (splits < 1 || !p[3] || (splits > 1 && !p[5]) ||
        !aligned4(p[0], p[1], p[2], p[3], p[5])) return hipErrorInvalidValue;
    auto q = static_cast<uint4 *>(p[0]);
    auto kc = static_cast<uint4 *>(p[1]);
    auto vc = static_cast<uint4 *>(p[2]);
    auto y = static_cast<u64 *>(p[3]);
    auto tmp = static_cast<float4 *>(p[5]);
    // The prefill grid can exceed 65535 head groups. Keep those on the X axis.
    if (prefill) {
        if (ctx.cursor || splits != 1) return hipErrorInvalidValue;
        unsigned tiles = blocks(ctx.tokens, 64) * (m / ctx.tokens) * ctx.heads;
        RUN(gqa_prefill_attn_bf16, tiles, 256, static_cast<u64 *>(p[0]), kc,
            static_cast<u64 *>(p[2]), y, ctx);
    } else if (Fast && ctx.tokens == 1 && (m > 1 || ctx.capacity >= 256)) {
        int total = m * ctx.heads, ratio = ctx.heads / ctx.kv;
        if (splits == 1 && total >= 1024 && ratio % 4 == 0) {
            RUN((gqa_cta_split<4, 8>), total / 4, 512, q, kc, vc, y, ctx);
        } else if ((m == 1 || (GFX942_GQA_B4_T4 && m == 4)) && splits <= 32 && ratio % 4 == 0) {
            RUN((attn_split_v2<4>), dim3(total / 4, splits), 64, q, kc, vc, y, tmp, ctx, splits);
        } else if (m == 1 || ratio % 2) {
            RUN((attn_split_v2<1>), dim3(total, splits), 64, q, kc, vc, y, tmp, ctx, splits);
        } else {
            RUN((attn_split_v2<2>), dim3(total / 2, splits), 64, q, kc, vc, y, tmp, ctx, splits);
        }
    } else if (ctx.heads / ctx.kv == 8) {
        RUN((attn_split<8>), dim3(m * ctx.heads / 8, splits), 64, q, kc, vc, y, tmp, ctx, splits);
    } else if ((ctx.heads / ctx.kv) % 4 == 0) {
        RUN((attn_split<4>), dim3(m * ctx.heads / 4, splits), 64, q, kc, vc, y, tmp, ctx, splits);
    } else {
        RUN((attn_split<1>), dim3(m * ctx.heads, splits), 64, q, kc, vc, y, tmp, ctx, splits);
    }
    if (splits > 1)
        RUN(attn_reduce, m * ctx.heads, 64, tmp, y, splits);
    return hipSuccess;
}

// Wave 71B live-falsified MI300X decode attention dispatcher:
// - Enforces power-of-two splits (F3b: splits=7 cut, s8 wins everywhere)
// - Replaces B=1 32-CTA attn_reduce with high-occupancy attn_reduce_coop<4/1>
// - Wires v2h4_s8 at B=16 (+7.5% Llama / +4.7% Qwen3-30B) and cta_xcd at B=64 MoE (+3.7%)
// - Exposes GQA-packed 16x16x16 BF16 MFMA flash-decode with 3-term compensated PV (d[8] & 1)
enum W71bAttnFlags {
    W71B_ATTN_MFMA = 1,
    W71B_ATTN_XCD_SWIZZLE = 2,
    W71B_ATTN_V2H4 = 4,
};

template<bool Fast>
int launch_attention_w71b(hipStream_t stream, void **p, Context ctx, int m, int splits, int flags) {
    if (!Fast || ctx.tokens != 1 || splits < 1 || splits > 65535 || (splits & (splits - 1)) ||
        !p[3] || (splits > 1 && !p[5]) || !aligned4(p[0], p[1], p[2], p[3], p[5]))
        return hipErrorInvalidValue;
    if ((ctx.cursor && (uintptr_t(ctx.cursor) % alignof(int))) ||
        (ctx.state && (uintptr_t(ctx.state) % alignof(HipLoopState))))
        return hipErrorInvalidValue;
    int64_t total64 = int64_t(m) * ctx.heads;
    if (total64 < 1 || total64 > INT32_MAX) return hipErrorInvalidValue;
    int total = int(total64), ratio = ctx.heads / ctx.kv;
    auto q = static_cast<uint4 *>(p[0]);
    auto kc = static_cast<uint4 *>(p[1]);
    auto vc = static_cast<uint4 *>(p[2]);
    auto y = static_cast<u64 *>(p[3]);
    auto tmp = static_cast<float4 *>(p[5]);
    bool use_mfma = (flags & W71B_ATTN_MFMA) != 0;
    bool use_xcd = (flags & W71B_ATTN_XCD_SWIZZLE) != 0;
    bool force_v2h4 = (flags & W71B_ATTN_V2H4) != 0;

    if (use_mfma) {
        if (ratio % 4 != 0) return hipErrorInvalidValue;
        if (ratio % 8 == 0) {
            if (use_xcd) {
                RUN((gqa_decode_mfma_bf16<8, 4, 3, true>), dim3(total / 8, splits), 256,
                    q, kc, vc, y, tmp, ctx, splits);
            } else {
                RUN((gqa_decode_mfma_bf16<8, 4, 3, false>), dim3(total / 8, splits), 256,
                    q, kc, vc, y, tmp, ctx, splits);
            }
        } else {
            if (use_xcd) {
                RUN((gqa_decode_mfma_bf16<4, 4, 3, true>), dim3(total / 4, splits), 256,
                    q, kc, vc, y, tmp, ctx, splits);
            } else {
                RUN((gqa_decode_mfma_bf16<4, 4, 3, false>), dim3(total / 4, splits), 256,
                    q, kc, vc, y, tmp, ctx, splits);
            }
        }
    } else if (splits == 1 && total >= 1024 && ratio % 4 == 0) {
        // F3b: xcd_column wins +3.69% on MoE B=64 (ratio==8); keep linear default on dense unless requested.
        bool swizzle = use_xcd || (flags == 0 && ratio == 8);
        if (swizzle) {
            RUN((gqa_cta_split<4, 8, true>), total / 4, 512, q, kc, vc, y, ctx);
        } else {
            RUN((gqa_cta_split<4, 8, false>), total / 4, 512, q, kc, vc, y, ctx);
        }
    } else if ((force_v2h4 || (splits <= 32 && (m == 1 || (GFX942_GQA_B4_T4 && m == 4) || m >= 16))) &&
               ratio % 4 == 0) {
        // F3b: v2h4_s8 beats v2h2_s8 at B=16 (+7.48% Llama / +4.73% Qwen3-30B).
        RUN((attn_split_v2<4>), dim3(total / 4, splits), 64, q, kc, vc, y, tmp, ctx, splits);
    } else if (m == 1 || ratio % 2) {
        RUN((attn_split_v2<1>), dim3(total, splits), 64, q, kc, vc, y, tmp, ctx, splits);
    } else {
        RUN((attn_split_v2<2>), dim3(total / 2, splits), 64, q, kc, vc, y, tmp, ctx, splits);
    }

    if (splits > 1) {
        if (total <= 128) {
            RUN((attn_reduce_coop<4>), dim3(total, 4), 256, tmp, y, splits);
        } else {
            RUN((attn_reduce_coop<1>), dim3(total, 1), 256, tmp, y, splits);
        }
    }
    return hipSuccess;
}
} // namespace transformer

// Large prefill exceeds the Y grid limit.
template<bool RowsX, bool Fast>
int launch_transformer(const char *op, hipStream_t stream, void **p, const int *d, const float *f) {
    using namespace transformer;
    auto is = [op](const char *name) { return std::strcmp(op, name) == 0; };
    auto b = [p](int i) { return static_cast<bf *>(p[i]); };
    auto i32 = [p](int i) { return static_cast<int *>(p[i]); };
    auto fp = [p](int i) { return static_cast<float *>(p[i]); };
    auto vec = [p](int i) { return static_cast<uint4 *>(p[i]); };
    auto basic = [&]() { return d[0] > 0 && d[1] > 0 && p[0] && p[1] && p[2]; };
    if (is("hip_loop_init") || is("hip_loop_advance")) {
        HipLoopConfig cfg{d[0], d[1], d[2], d[3], d[4]};
        if (!basic() || cfg.capacity <= 0 || cfg.max_steps < 0 ||
            cfg.eos < -1 || cfg.eos >= cfg.vocab) return hipErrorInvalidValue;
        auto state = static_cast<HipLoopState *>(p[0]);
        if (is("hip_loop_init")) {
            RUN(hip_loop_init, blocks(cfg.rows), 256, state, i32(1), i32(2), cfg);
        } else {
            if (!p[3] || !p[4] || !p[5]) return hipErrorInvalidValue;
            RUN(hip_loop_advance, blocks(cfg.rows), 256, state, i32(1), i32(2),
                i32(3), i32(4), i32(5), cfg);
        }
    } else if (is("hip_loop_select")) {
        if (!basic() || !p[3] || !p[4]) return hipErrorInvalidValue;
        auto tmp = static_cast<Chunk *>(p[3]);
        int chunks = blocks(d[1], 1024);
        RUN(select_chunks, dim3(chunks, d[0]), 256, fp(0), tmp, d[1]);
        RUN(hip_loop_select, d[0], 64, tmp, i32(1), i32(2), chunks,
            static_cast<HipLoopState *>(p[4]));
    } else if (is("embed_bf16") || is("hip_loop_embed")) {
        if (!basic() || d[2] < 1 || (p[3] && d[2] % 64)) return hipErrorInvalidValue;
        dim3 grid = RowsX ? dim3(d[0], blocks(d[2])) : dim3(blocks(d[2]), d[0]);
        RUN(embed<RowsX>, grid, 256, i32(0), b(1), p[2], d[1], d[2], d[3],
            static_cast<__half *>(p[3]), static_cast<__half *>(p[4]),
            is("hip_loop_embed") ? static_cast<HipLoopState *>(p[5]) : nullptr);
    } else if (is("rmsnorm_bf16")) {
        if (d[0] < 1 || d[1] < 1 || !p[0] || !p[2] || !f || !(f[0] > 0))
            return hipErrorInvalidValue;
        if (Fast && !d[2] && !d[3] && !d[4] && p[1] && !p[3] &&
            aligned4(p[0],p[1],p[2]) && !(d[1] % 8) && d[1] <= 4096) {
            if (d[1] <= 2048) {
                RUN(norm_vec<1>, d[0], 256, vec(0), vec(1), vec(2), f[0], d[1]/8);
            } else {
                RUN(norm_vec<2>, d[0], 256, vec(0), vec(1), vec(2), f[0], d[1]/8);
            }
            return hipSuccess;
        }
        RUN(norm, d[0], 256, p[0], p[1], p[2], p[3], d[1], f[0], d[2], d[3], d[4]);
    } else if (is("silu_mul_bf16")) {
        if (d[0] < 1 || !p[0] || !p[1] || !p[2]) return hipErrorInvalidValue;
        if (Fast && !d[1] && !d[2] && !(d[0] % 8) && aligned4(p[0],p[1],p[2])) {
            RUN(silu_mul_vec, blocks(d[0]/8), 256, vec(0), vec(1), vec(2), d[0]/8);
            return hipSuccess;
        }
        RUN(silu_mul, blocks(d[0]), 256, p[0], p[1], p[2], d[0], d[1], d[2]);
    } else if (is("hip_loop_rope") || is("hip_loop_attention") || (Fast && is("hip_loop_rope_table")) ||
               is("qk_norm_rope_kv_bf16") || (Fast && is("qk_norm_rope_kv_table_bf16")) ||
               is("gqa_decode_attn_bf16") || (Fast && is("gqa_prefill_attn_bf16")) ||
               (Fast && (is("gqa_decode_attn_w71b_bf16") || is("hip_loop_attention_w71b")))) {
        bool rope_table = Fast && (is("qk_norm_rope_kv_table_bf16") || is("hip_loop_rope_table"));
        bool rope = rope_table || is("qk_norm_rope_kv_bf16") || is("hip_loop_rope");
        bool w71b_attn = Fast && (is("gqa_decode_attn_w71b_bf16") || is("hip_loop_attention_w71b"));
        Context ctx{d[1], d[2], d[3], d[5], d[6], i32(rope ? 7 : 4)};
        if (is("hip_loop_rope") || is("hip_loop_rope_table") || is("hip_loop_attention") ||
            is("hip_loop_attention_w71b")) {
            if (!ctx.cursor || ctx.tokens != 1) return hipErrorInvalidValue;
            ctx.state = reinterpret_cast<const HipLoopState *>(ctx.cursor);
            ctx.cursor = nullptr;
        }
        if (!basic() || ctx.heads < 1 || ctx.kv < 1 || ctx.heads % ctx.kv ||
            d[4] != 128 || ctx.capacity < ctx.tokens ||
            (!ctx.cursor && (ctx.base < 0 || ctx.base > ctx.capacity - ctx.tokens)))
            return hipErrorInvalidValue;
        int64_t m64 = int64_t(d[0]) * d[1];
        if (m64 < 1 || m64 > 0x3fffffff) return hipErrorInvalidValue;
        int m = int(m64);
        if (w71b_attn) return launch_attention_w71b<Fast>(stream, p, ctx, m, d[7], d[8]);
        if (!rope) return launch_attention<Fast>(stream, p, ctx, m, d[7], is("gqa_prefill_attn_bf16"));
        if (!p[5] || !p[6] || !f || !(f[0] > 0) || ((p[3] || p[4]) && !(f[1] > 0)))
            return hipErrorInvalidValue;
        dim3 grid = RowsX ? dim3(m, ctx.heads + ctx.kv) : dim3(ctx.heads + ctx.kv, m);
        if (rope_table) {
            if (!p[8] || !p[9] || ((uintptr_t(p[8]) | uintptr_t(p[9])) % alignof(float)))
                return hipErrorInvalidValue;
            RUN(rotate_table<RowsX>, grid, 64, b(0), b(1), b(2), b(3), b(4),
                b(5), b(6), ctx, f[1], fp(8), fp(9));
            return hipSuccess;
        }
        RUN(rotate<RowsX>, grid, 64, b(0), b(1), b(2), b(3), b(4),
            b(5), b(6), ctx, f[0], f[1]);
    } else if (is("moe_router_topk") || (Fast && is("moe_router_topk_fused")) ||
               is("moe_bf16_decode") ||
               (Fast && (is("moe_bf16_grouped") || is("moe_bf16_grouped_finite")))) {
        bool fused_router = Fast && is("moe_router_topk_fused");
        bool grouped_any = Fast && (is("moe_bf16_grouped") || is("moe_bf16_grouped_finite"));
        int max_experts = (fused_router || grouped_any) ? 256 : 128;
        if (!basic() || d[1] > max_experts || d[2] < 1 || d[2] > 8 || d[2] > d[1] ||
            d[3] < 1 || d[3] % 64 || !p[3] || !aligned4(p[0])) return hipErrorInvalidValue;
        if (grouped_any) {
            if (d[5] != 2) return hipErrorInvalidValue;
            if (is("moe_bf16_grouped_finite"))
                return launch_experts_grouped<Fast, true>(stream, p, d);
            return launch_experts_grouped<Fast, false>(stream, p, d);
        }
        if (is("moe_bf16_decode")) {
            if (d[5] == 1) return launch_experts<true, Fast>(stream, p, d);
            if (d[5] == 0) return launch_experts<false, false>(stream, p, d);
            return hipErrorInvalidValue;
        }
        // The eight-token ballot window is local to experts. A trace
        // contains gridDim.x rows at each (layer, position).
        if (!aligned4(p[1]) || (p[4] && (!p[5] || d[5] < 1 || d[6] < 0)))
            return hipErrorInvalidValue;
        if (fused_router) {
            if (d[0] > 65535 || int64_t(d[0]) * d[2] > INT32_MAX ||
                (uintptr_t(p[2]) % alignof(int)) || (uintptr_t(p[3]) % alignof(float)) ||
                (p[4] && ((uintptr_t(p[4]) % alignof(int)) || (uintptr_t(p[5]) % alignof(int)))))
                return hipErrorInvalidValue;
            RUN(router_fused_w71b, d[0], 256, b(0), static_cast<uint4 *>(p[1]), i32(2), fp(3),
                d[1], d[2], d[3], d[4], i32(4), i32(5), d[5], d[6]);
            return hipSuccess;
        }
        if (Fast && p[6] && d[0] <= 65535) {
            RUN(router_scores, dim3(blocks(d[1],4), d[0]), 64, b(0), vec(1), fp(6), d[1], d[3]);
            RUN(router_select, d[0], 64, fp(6), i32(2), fp(3), d[1], d[2], d[4],
                i32(4), i32(5), d[5], d[6]);
            return hipSuccess;
        }
        RUN(router, d[0], 256, b(0), static_cast<uint4 *>(p[1]), i32(2), fp(3),
            d[1], d[2], d[3], d[4], i32(4), i32(5), d[5], d[6]);
    } else if (is("argmax_advance")) {
        if (d[0] < 1 || d[1] < 1 || !p[0] || !p[1] || !p[5]) return hipErrorInvalidValue;
        auto tmp = static_cast<transformer::Chunk *>(p[5]);
        int chunks = blocks(d[1], 1024);
        RUN(select_chunks, dim3(chunks, d[0]), 256, fp(0), tmp, d[1]);
        RUN(advance, d[0], 64, tmp, i32(1), i32(2), i32(3), i32(4), chunks);
    } else if (is("log_softmax_top5")) {
        if (!basic() || d[1] < 5) return hipErrorInvalidValue;
        RUN(log_top5, d[0], 256, fp(0), i32(1), fp(2), d[1]);
    } else {
        return -1;
    }
    return hipSuccess;
}
