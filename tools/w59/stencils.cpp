// Standalone leaf images. Each marker is one contiguous MOVZ/MOVK pair.
#include "mock_abi.h"
#include <algorithm>
#include <bit>
#include <cmath>

#pragma GCC optimize ("no-reorder-blocks", "no-reorder-blocks-and-partition")
#define LAND() asm volatile("hint #34" ::: "memory")
#define IMM(i) ({ uint32_t value;                                             \
    asm volatile("movz %w0, #0x590" #i "\nmovk %w0, #0xb159, lsl #16"        \
                 : "=r"(value)); value; })

extern "C" uint64_t stencil_dfa_ranges(const SjArgs* a) {
    LAND();
    const unsigned count = IMM(0), span = IMM(1);
    const auto* m = a->meta + 2;
    float* y = a->out;
    const auto* x = a->x;
    for (unsigned j = 0; j < count; ++j, m += 2) {
        unsigned n = span ? span : m[1] - m[0];
        const float* src = x + m[0];
        for (unsigned i = 0; i < n; ++i) y[i] = src[i];
        y += n;
    }
    return y - a->out;
}

template<bool meter>
static inline __attribute__((always_inline)) uint64_t arithmetic(const SjArgs* a) {
    LAND();
    float scale = std::bit_cast<float>(IMM(0)), bias = std::bit_cast<float>(IMM(1));
    float low = std::bit_cast<float>(IMM(2)), high = std::bit_cast<float>(IMM(3));
    uint64_t hits = 0;
    const auto* x = a->x;
    const auto* r = a->rhs;
    auto* y = a->out;
    for (uint64_t i = 0; i < a->n; ++i) {
        float u = x[i], v = r[i];
        float z = u * scale + bias;
        float sig = 0.5f + 0.5f * z / (1.0f + std::fabs(z));
        y[i] = std::min(std::max(z * sig + v, low), high);
        if constexpr (meter)
            hits += !std::isfinite(u) || !std::isfinite(v) || !std::isfinite(y[i]);
    }
    return hits;
}

extern "C" uint64_t stencil_fused_f32(const SjArgs* a) { return arithmetic<false>(a); }
extern "C" __attribute__((optimize("no-tree-vectorize")))
uint64_t stencil_fused_f32_nan(const SjArgs* a) { return arithmetic<true>(a); }

// CSR layout: columns, rows, rows+1 boundaries, packed column offsets.
extern "C" uint64_t stencil_sparse_dot(const SjArgs* a) {
    LAND();
    const unsigned n = IMM(0);
    float sum = 0;
    for (unsigned i = 0; i < n; ++i) sum += a->x[a->meta[4+i]] * a->rhs[i];
    *a->out = sum;
    return 0;
}

extern "C" uint64_t stencil_sparse_matvec(const SjArgs* a) {
    LAND();
    const unsigned rows = IMM(0);
    const auto* starts = a->meta + 2;
    const auto* col = starts + rows + 1;
    for (unsigned j = 0; j < rows; ++j) {
        float sum = 0;
        for (unsigned i = starts[j]; i < starts[j+1]; ++i)
            sum += a->x[col[i]] * a->rhs[i];
        a->out[j] = sum;
    }
    return 0;
}
