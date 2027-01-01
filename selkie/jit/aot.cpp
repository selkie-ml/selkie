// Separate non-LTO baselines. Comparisons preserve the first operand on
// unordered input (in particular a NaN arithmetic result survives clamping).
#if defined(__has_include) && __has_include("abi.h")
#include "abi.h"
#else
#include "../../tools/w59/mock_abi.h"
#endif
#include <algorithm>
#include <bit>
#include <cmath>

static inline float lane(float x, float r, const float* p) {
    float z = x * p[0] + p[1];
    float sig = 0.5f + 0.5f * z / (1.0f + std::fabs(z));
    return std::min(std::max(z * sig + r, p[2]), p[3]);
}

extern "C" {
void aot_fused_unrestricted(const float* x, const float* r, float* y, size_t n, const float* p) {
    for (size_t i = 0; i < n; ++i) y[i] = lane(x[i], r[i], p);
}

void aot_fused_restricted(const float* __restrict__ x, const float* __restrict__ r,
                          float* __restrict__ y, size_t n, const float* __restrict__ p) {
    for (size_t i = 0; i < n; ++i) y[i] = lane(x[i], r[i], p);
}

void aot_fused_restricted_fixed(const float* __restrict__ x, const float* __restrict__ r,
                                float* __restrict__ y, size_t n) {
    constexpr float p[] = {1.37f, -0.25f, -4.f, 4.f};
    for (size_t i = 0; i < n; ++i) y[i] = lane(x[i], r[i], p);
}

uint64_t aot_stripped(const SjArgs* a) {
    aot_fused_unrestricted(a->x, a->rhs, a->out, a->n, a->params);
    return 0;
}

uint64_t aot_instrumented(const SjArgs* a) {
    uint64_t hits = 0;
    for (size_t i = 0; i < a->n; ++i) {
        float x = a->x[i], r = a->rhs[i];
        float y = lane(x, r, a->params);
        hits += !std::isfinite(x) || !std::isfinite(r) || !std::isfinite(y);
        a->out[i] = y;
    }
    return hits;
}

uint64_t aot_dfa_ranges(const SjArgs* a) {
    size_t k = 0;
    const auto* m = a->meta;
    for (size_t j = 0; j < m[1]; ++j) {
        size_t lo = m[2*j+2], hi = m[2*j+3];
        std::copy(a->x + lo, a->x + hi, a->out + k);
        k += hi - lo;
    }
    return k;
}

uint64_t aot_dfa_bitmask(const SjArgs* a) {
    size_t k = 0;
    for (size_t j = 0; j < (a->n + 31) / 32; ++j) {
        for (uint32_t bits = a->meta[j]; bits; bits &= bits - 1)
            a->out[k++] = a->x[32*j + std::countr_zero(bits)];
    }
    return k;
}

float aot_sparse_dense_dot(const float* __restrict__ x, const float* __restrict__ w, size_t n) {
    float sum = 0;
    for (size_t i = 0; i < n; ++i) sum += x[i] * w[i];
    return sum;
}

void aot_sparse_dense_matvec(const float* __restrict__ x, const float* __restrict__ w,
                             float* __restrict__ y, size_t n, size_t rows) {
    for (size_t row = 0; row < rows; ++row) y[row] = aot_sparse_dense_dot(x, w + row*n, n);
}
}  // extern "C"

template<bool packed>
static inline float gather(const SjArgs* a, size_t row) {
    const auto* starts = a->meta + 2;
    const auto* offsets = starts + a->rows + 1;
    size_t i = starts[row], end = starts[row+1];
    auto term = [&](size_t k) { return a->x[offsets[k]] * a->rhs[k]; };
    float sum = 0;
    if constexpr (packed) {
        float b = 0, c = 0, d = 0;
        for (; i + 4 <= end; i += 4) {
            sum += term(i);
            b += term(i+1);
            c += term(i+2);
            d += term(i+3);
        }
        sum = (sum + b) + (c + d);
    }
    for (; i < end; ++i) sum += term(i);
    return sum;
}

extern "C" uint64_t aot_sparse_list_dot(const SjArgs* a) {
    *a->out = gather<false>(a, 0);
    return 0;
}
extern "C" uint64_t aot_sparse_packed_dot(const SjArgs* a) {
    *a->out = gather<true>(a, 0);
    return 0;
}
extern "C" uint64_t aot_sparse_list_matvec(const SjArgs* a) {
    for (size_t j = 0; j < a->rows; ++j) a->out[j] = gather<false>(a, j);
    return 0;
}
extern "C" uint64_t aot_sparse_packed_matvec(const SjArgs* a) {
    for (size_t j = 0; j < a->rows; ++j) a->out[j] = gather<true>(a, j);
    return 0;
}
