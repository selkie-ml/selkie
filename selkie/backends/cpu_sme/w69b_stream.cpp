#include "w69b_stream.h"
#include "wipe.h"
#include <cstdlib>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace {
constexpr size_t alignment = 2u << 20;
bool valid(const void* p, size_t n) {
    return p && n <= UINTPTR_MAX-reinterpret_cast<uintptr_t>(p);
}
bool separate(const void* a, size_t n, const void* b, size_t m) {
    auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return valid(a,n) && valid(b,m) && (x+n <= y || y+m <= x);
}
} // namespace

extern "C" void* w69b_slab_alloc(size_t bytes) {
    void* p = nullptr;
    if (!bytes || bytes > PTRDIFF_MAX || posix_memalign(&p, alignment, bytes)) return nullptr;
    if (reinterpret_cast<uintptr_t>(p)%alignment) {
        std::free(p);
        return nullptr;
    }
#ifdef MADV_HUGEPAGE
    // Advisory only. Do not advise a partial last page owned by malloc.
    madvise(p, bytes/alignment*alignment, MADV_HUGEPAGE);
#endif
    std::memset(p, 0, bytes);
    return p;
}

extern "C" int w69b_slab_wipe_free(void* p, size_t bytes) {
    if (!valid(p, bytes) || secure_erase(p, bytes) || verify_zero(p, bytes)) return -1;
    std::free(p);
    return 0;
}

extern "C" int w69b_stream_copy(const uint8_t* src, uint8_t* dst, size_t n, bool nt) {
    if (!separate(src,n,dst,n)) return -1;
    selkie::cpu58::copy69(dst,src,n,nt);
    selkie::cpu58::publish69(nt);
    return 0;
}

extern "C" int w69b_lut_stream(const uint8_t* table, size_t entries, const uint8_t* src,
                                uint8_t* dst, size_t n, bool nt) {
    if (!entries || entries > 256 || !separate(src,n,dst,n) ||
        !separate(table,entries,dst,n)) return -1;
    if (entries < 256)
        for (size_t i=0; i<n; ++i) if (src[i] >= entries) return -1;
    selkie::cpu58::run_lut_stream(table,src,dst,n,nt);
    return 0;
}

extern "C" int w69b_sparse_stream_dot(const float* x, const float* weight, const uint8_t* mask,
                                       size_t n, float* out, bool nt) {
    if (n > SIZE_MAX/sizeof(float) || !valid(x,n*sizeof(float)) ||
        !valid(weight,n*sizeof(float)) || !valid(mask,n) || !valid(out,sizeof(float)) ||
        (uintptr_t(x)|uintptr_t(weight)|uintptr_t(out))%alignof(float)) return -1;
    *out = selkie::cpu58::run_sparse_stream_dot(x,weight,mask,n,nt);
    return 0;
}

extern "C" int w69b_kv_gather_strided(const uint8_t* src, size_t bytes,
                                       const size_t* layout,
                                       const size_t* ids, size_t count,
                                       uint8_t* dst, size_t space, bool nt) {
    if (count > SIZE_MAX/sizeof(size_t) || !separate(src,bytes,dst,space) ||
        !separate(ids,count*sizeof(size_t),dst,space) ||
        !separate(layout,7*sizeof(size_t),dst,space) ||
        (uintptr_t(ids)|uintptr_t(layout))%alignof(size_t)) return -1;
    const selkie::cpu58::Layout69 spec{layout[0],layout[1],layout[2],layout[3],
                                       layout[4],layout[5],layout[6]};
    return selkie::cpu58::run_kv_strided(src,bytes,spec,ids,count,dst,space,nt);
}
