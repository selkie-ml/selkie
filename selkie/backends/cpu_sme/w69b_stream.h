#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#if defined(__x86_64__) && defined(__SSE2__)
#include <immintrin.h>
#endif

#pragma GCC visibility push(hidden)
namespace selkie::cpu58 {
struct alignas(16) Pair69 { uint64_t a, b; };

inline bool aligned69(const void* p) {
    return !(reinterpret_cast<uintptr_t>(p) & 15);
}

// Callers supply a complete vector in ordinary, non-atomic memory.
inline Pair69 load69(const void* p, bool nt) {
    Pair69 v;
    if (nt && aligned69(p)) {
#if defined(__aarch64__)
        asm volatile("ldnp %0,%1,[%2]" : "=&r"(v.a),"=&r"(v.b) : "r"(p) : "memory");
        return v;
#elif defined(__x86_64__) && defined(__SSE4_1__)
        auto x = _mm_stream_load_si128((__m128i*)p);
        std::memcpy(&v, &x, 16);
        return v;
#endif
    }
    std::memcpy(&v, p, 16);
    return v;
}

inline void store69(void* p, Pair69 v, bool nt) {
    if (nt && aligned69(p)) {
#if defined(__aarch64__)
        asm volatile("stnp %1,%2,[%0]" :: "r"(p),"r"(v.a),"r"(v.b) : "memory");
        return;
#elif defined(__x86_64__) && defined(__SSE2__)
        __m128i x;
        std::memcpy(&x, &v, 16);
        _mm_stream_si128(static_cast<__m128i*>(p), x);
        return;
#endif
    }
    std::memcpy(p, &v, 16);
}

inline void publish69(bool nt) {
    if (!nt) return;
#if defined(__aarch64__)
    asm volatile("dmb ishld\n dmb ishst" ::: "memory");
#elif defined(__x86_64__) && defined(__SSE2__)
    _mm_sfence();
#endif
}

inline void copy69(uint8_t* dst, const uint8_t* src, size_t n, bool nt) {
    if (nt && aligned69(src) && aligned69(dst)) {
        while (n >= 16) {
            store69(dst, load69(src, true), true);
            src += 16;
            dst += 16;
            n -= 16;
        }
    }
    if (n) std::memcpy(dst, src, n);
}

inline size_t align_up(size_t payload, size_t page) {
    if (!page || (page & (page-1)) || payload > SIZE_MAX-(page-1)) return 0;
    return (payload+page-1) & ~(page-1);
}

inline const uint8_t* kv_block_ptr(const uint8_t* base, size_t id, size_t stride, size_t offset) {
    if (!stride || id > (SIZE_MAX-offset)/stride) return nullptr;
    size_t at = offset + id*stride;
    return at > UINTPTR_MAX-reinterpret_cast<uintptr_t>(base) ? nullptr : base+at;
}

struct Layout69 {
    size_t blocks, page, k, v, ks, vs, offset;
};
int run_kv_strided(const uint8_t*, size_t, const Layout69&, const size_t*, size_t,
                   uint8_t*, size_t, bool);
void run_lut_stream(const uint8_t*, const uint8_t*, uint8_t*, size_t, bool);
float run_sparse_stream_dot(const float*, const float*, const uint8_t*, size_t, bool);
} // namespace selkie::cpu58
#pragma GCC visibility pop
