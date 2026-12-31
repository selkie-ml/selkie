// Included inside the gfx942 translation unit. No state persists across
// launches except the buffers passed by the caller.
namespace transformer {
using bf = uint16_t;

__device__ inline float load(const void *p, size_t i, bool fp32) {
    return fp32 ? static_cast<const float *>(p)[i] : mat_f32(static_cast<const bf *>(p)[i]);
}

__device__ inline void store(void *p, size_t i, float value, bool fp32) {
    if (fp32) static_cast<float *>(p)[i] = value;
    else static_cast<bf *>(p)[i] = mat_bf16(value);
}

// A null metadata pointer selects BF16. Q4 accepts separate or interleaved halves.
template<bool RowsX>
__global__ void embed(const int *ids, const bf *table, void *y, int vocab, int dim, bool fp32,
                      const __half *meta, const __half *bias) {
    int row = RowsX ? blockIdx.x : blockIdx.y;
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

    __device__ int position(int row) const {
        unsigned start = cursor ? *cursor : base;
        int offset = row % tokens;
        return start < unsigned(capacity - offset) ? int(start) + offset : -1;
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

__device__ inline float4 unpack(u32 a, u32 b) {
    return {mat_f32(bf(a)), mat_f32(bf(a >> 16)), mat_f32(bf(b)), mat_f32(bf(b >> 16))};
}

__device__ inline u64 pack(float4 x, float scale) {
    return u64(mat_bf16(x.x * scale)) | (u64(mat_bf16(x.y * scale)) << 16)
         | (u64(mat_bf16(x.z * scale)) << 32) | (u64(mat_bf16(x.w * scale)) << 48);
}

template<int Lanes>
__device__ inline float4 merge(float4 a, float scale) {
    return {group_sum<Lanes>(a.x * scale), group_sum<Lanes>(a.y * scale),
            group_sum<Lanes>(a.z * scale), group_sum<Lanes>(a.w * scale)};
}

// Four groups of 16 lanes process four positions in parallel. Each uint4
// fetch is reused across Heads query heads sharing a single KV head.
template<int Heads>
__global__ void attn_split(const uint4 *q, const uint4 *kc, const uint4 *vc, u64 *y,
                           float4 *tmp, Context ctx, int splits) {
    int lane = threadIdx.x % 16, group = threadIdx.x / 16;
    int row = blockIdx.x * Heads, token = row / ctx.heads;
    int kv_head = (row % ctx.heads) / (ctx.heads / ctx.kv);
    int end = ctx.position(token) + 1;
    int first = size_t(end) * blockIdx.y / splits;
    int last = size_t(end) * (blockIdx.y + 1) / splits;
    float peak[Heads], mass[Heads] = {};
    float4 query[Heads][2], acc[Heads][2] = {};
    #pragma unroll
    for (int h = 0; h < Heads; ++h) {
        uint4 x = q[size_t(row + h) * 16 + lane];
        query[h][0] = unpack(x.x, x.y);
        query[h][1] = unpack(x.z, x.w);
        peak[h] = -INFINITY;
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
    for (int h = 0; h < Heads; ++h) {
        float scale = group_scale<16>(peak[h], mass[h]);
        float sum = group_sum<16>(mass[h] * scale);
        float4 a = merge<16>(acc[h][0], scale), b = merge<16>(acc[h][1], scale);
        if (group == 0) {
            if (splits == 1) {
                auto out = y + size_t(row + h) * 32 + 2 * lane;
                out[0] = pack(a, 1.f / sum);
                out[1] = pack(b, 1.f / sum);
            } else {
                auto out = tmp + (size_t(row + h) * splits + blockIdx.y) * 33;
                if (!lane) out[0] = {peak[h], sum, 0.f, 0.f};
                out[1 + 2 * lane] = a;
                out[2 + 2 * lane] = b;
            }
        }
    }
}

__global__ void attn_reduce(const float4 *tmp, u64 *y, int splits) {
    int group = threadIdx.x / 8, col = 8 * blockIdx.x + threadIdx.x % 8;
    float peak = -INFINITY, mass = 0;
    float4 acc = {};
    for (int j = group; j < splits; j += 8) {
        auto src = tmp + (size_t(blockIdx.y) * splits + j) * 33;
        float4 stats = src[0];
        if (!stats.y) continue;
        float next = fmaxf(peak, stats.x);
        float keep = expf(peak - next), add = expf(stats.x - next);
        acc = weighted4(acc, keep, src[1 + col], add);
        mass = mass * keep + stats.y * add;
        peak = next;
    }
    float scale = group_scale<8>(peak, mass);
    float total = group_sum<8>(mass * scale);
    float4 value = merge<8>(acc, scale);
    if (!group) y[size_t(blockIdx.y) * 32 + col] = pack(value, 1.f / total);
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

using Panel = Packed<__half>;

template<bool Gate, bool Q4, int Rows>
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
        q4_vec_dot<32, Gate, Rows, true>(src, w, up, row, row, k, result);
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
template<bool Gate, bool Q4>
__global__ void experts(const bf *x, const int *ids, Panel w, Panel up, void *out,
                        int e, int top, int n, int k, int routes) {
    int route = blockIdx.y, expert = ids[route];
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
            expert_tile<Gate, Q4, 2>(x, w, up, out, top, n, k, expert, col, base, mask);
        else
            expert_tile<Gate, Q4, 1>(x, w, up, out, top, n, k, expert, col, base, mask);
        mask = rest & (rest - 1);
    }
}

__global__ void combine(const float *partial, const float *probs, bf *out,
                        const bf *res, int top, int dim) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= dim) return;
    size_t idx = size_t(blockIdx.y) * dim + col;
    float total = 0;
    for (int j = 0; j < top; ++j) {
        int route = blockIdx.y * top + j;
        total = fmaf(probs[route], partial[size_t(route) * dim + col], total);
    }
    out[idx] = mat_bf16(total + (res ? mat_f32(res[idx]) : 0.f));
}

template<bool Q4>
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
    RUN((experts<true, Q4>), dim3(blocks(hidden, 8), m * top), 256,
        static_cast<bf *>(p[0]), ids, panel(0), panel(1), active, e, top, hidden, dim, m * top);
    RUN((experts<false, Q4>), dim3(blocks(dim, 8), m * top), 256,
        active, ids, panel(2), Panel{}, partial, e, top, dim, hidden, m * top);
    RUN(combine, dim3(blocks(dim), m), 256, partial, static_cast<float *>(p[2]),
        static_cast<bf *>(p[8]), static_cast<bf *>(p[9]), top, dim);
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

int launch_attention(hipStream_t stream, void **p, Context ctx, int m, int splits) {
    if (splits < 1 || !p[3] || (splits > 1 && !p[5]) ||
        !aligned4(p[0], p[1], p[2], p[3], p[5])) return hipErrorInvalidValue;
    auto q = static_cast<uint4 *>(p[0]);
    auto kc = static_cast<uint4 *>(p[1]);
    auto vc = static_cast<uint4 *>(p[2]);
    auto y = static_cast<u64 *>(p[3]);
    auto tmp = static_cast<float4 *>(p[5]);
    // The prefill grid can exceed 65535 head groups. Keep those on the X axis.
    if (ctx.heads / ctx.kv == 8) {
        RUN((attn_split<8>), dim3(m * ctx.heads / 8, splits), 64, q, kc, vc, y, tmp, ctx, splits);
    } else if ((ctx.heads / ctx.kv) % 4 == 0) {
        RUN((attn_split<4>), dim3(m * ctx.heads / 4, splits), 64, q, kc, vc, y, tmp, ctx, splits);
    } else {
        RUN((attn_split<1>), dim3(m * ctx.heads, splits), 64, q, kc, vc, y, tmp, ctx, splits);
    }
    if (splits > 1)
        RUN(attn_reduce, dim3(4, m * ctx.heads), 64, tmp, y, splits);
    return hipSuccess;
}
} // namespace transformer

// Large prefill exceeds the Y grid limit.
template<bool RowsX>
int launch_transformer(const char *op, hipStream_t stream, void **p, const int *d, const float *f) {
    using namespace transformer;
    auto is = [op](const char *name) { return std::strcmp(op, name) == 0; };
    auto b = [p](int i) { return static_cast<bf *>(p[i]); };
    auto i32 = [p](int i) { return static_cast<int *>(p[i]); };
    auto fp = [p](int i) { return static_cast<float *>(p[i]); };
    auto basic = [&]() { return d[0] > 0 && d[1] > 0 && p[0] && p[1] && p[2]; };
    if (is("embed_bf16")) {
        if (!basic() || d[2] < 1 || (p[3] && d[2] % 64)) return hipErrorInvalidValue;
        dim3 grid = RowsX ? dim3(d[0], blocks(d[2])) : dim3(blocks(d[2]), d[0]);
        RUN(embed<RowsX>, grid, 256, i32(0), b(1), p[2], d[1], d[2], d[3],
            static_cast<__half *>(p[3]), static_cast<__half *>(p[4]));
    } else if (is("rmsnorm_bf16")) {
        if (d[0] < 1 || d[1] < 1 || !p[0] || !p[2] || !f || !(f[0] > 0))
            return hipErrorInvalidValue;
        RUN(norm, d[0], 256, p[0], p[1], p[2], p[3], d[1], f[0], d[2], d[3], d[4]);
    } else if (is("silu_mul_bf16")) {
        if (d[0] < 1 || !p[0] || !p[1] || !p[2]) return hipErrorInvalidValue;
        RUN(silu_mul, blocks(d[0]), 256, p[0], p[1], p[2], d[0], d[1], d[2]);
    } else if (is("qk_norm_rope_kv_bf16") || is("gqa_decode_attn_bf16")) {
        bool rope = is("qk_norm_rope_kv_bf16");
        Context ctx{d[1], d[2], d[3], d[5], d[6], i32(rope ? 7 : 4)};
        if (!basic() || ctx.heads < 1 || ctx.kv < 1 || ctx.heads % ctx.kv ||
            d[4] != 128 || ctx.capacity < ctx.tokens ||
            (!ctx.cursor && (ctx.base < 0 || ctx.base > ctx.capacity - ctx.tokens)))
            return hipErrorInvalidValue;
        int m = d[0] * d[1];
        if (!rope) return launch_attention(stream, p, ctx, m, d[7]);
        if (!p[5] || !p[6] || !f || !(f[0] > 0) || ((p[3] || p[4]) && !(f[1] > 0)))
            return hipErrorInvalidValue;
        dim3 grid = RowsX ? dim3(m, ctx.heads + ctx.kv) : dim3(ctx.heads + ctx.kv, m);
        RUN(rotate<RowsX>, grid, 64, b(0), b(1), b(2), b(3), b(4),
            b(5), b(6), ctx, f[0], f[1]);
    } else if (is("moe_router_topk") || is("moe_bf16_decode")) {
        if (!basic() || d[1] > 128 || d[2] < 1 || d[2] > 8 || d[2] > d[1] ||
            d[3] < 1 || d[3] % 64 || !p[3] || !aligned4(p[0])) return hipErrorInvalidValue;
        if (is("moe_bf16_decode")) {
            if (d[5] == 1) return launch_experts<true>(stream, p, d);
            if (d[5] == 0) return launch_experts<false>(stream, p, d);
            return hipErrorInvalidValue;
        }
        if (!aligned4(p[1]) || (p[4] && (!p[5] || d[0] > 8 || d[5] < 1 || d[6] < 0)))
            return hipErrorInvalidValue;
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
