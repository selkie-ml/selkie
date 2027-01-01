#pragma once
#include "rt_engine_vtable.h"
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>
#include <type_traits>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#endif

namespace rt {
inline void free_aligned(void *p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
inline bool secure_erase(void *p, size_t n) noexcept {
    if (!n) return true;
#if defined(__APPLE__)
    if (!memset_s(p,n,0,n)) return true;
#elif defined(_WIN32)
    SecureZeroMemory(p,n);
    return true;
#elif defined(__GLIBC__) || defined(__FreeBSD__) || defined(__OpenBSD__)
    explicit_bzero(p,n);
    return true;
#endif
    auto b=static_cast<volatile unsigned char*>(p);
    while(n--) *b++=0;
#if defined(__APPLE__)
    return false;
#else
    return true;
#endif
}
inline uint64_t verify_zero_u64(const void *p,size_t n) noexcept {
    auto b=static_cast<const volatile unsigned char*>(p);
    uint64_t bits=0;
    while(n && (reinterpret_cast<uintptr_t>(b)&7)) { bits|=*b++; --n; }
    while(n>=8) {
        bits|=*reinterpret_cast<const volatile uint64_t*>(b);
        b+=8; n-=8;
    }
    while(n--) bits|=*b++;
    return bits;
}
using Receipt=SelkieRtWipeReceipt;
inline bool clean(const Receipt &r) noexcept {
    return !r.status && !r.verify_zero_u64 && !r.allocation_count && r.verified_zero==1
        && r.residency_detached==1 && !r.quarantined && !r.live_resources;
}
class RtArena {
    unsigned char *base=nullptr;
    size_t capacity=0, used=0;
    bool failed=false, quarantine=false;
    uint64_t canary=0;
    uint32_t count=0;
public:
    RtArena()=default;
    RtArena(const RtArena&)=delete;
    RtArena& operator=(const RtArena&)=delete;
    RtArena(RtArena&& a) noexcept : base(std::exchange(a.base,nullptr)),
        capacity(std::exchange(a.capacity,0)),used(std::exchange(a.used,0)),
        failed(a.failed),quarantine(a.quarantine),canary(a.canary),count(a.count) {}
    ~RtArena() { if(base) { wipe_and_verify(); free_aligned(base); } }
    bool open(size_t bytes) noexcept {
        if(base || !bytes || bytes>SIZE_MAX-63 || quarantine) return false;
        capacity=(bytes+63)&~size_t(63);
#ifdef _WIN32
        base=static_cast<unsigned char*>(_aligned_malloc(capacity,64));
#else
        base=static_cast<unsigned char*>(std::aligned_alloc(64,capacity));
#endif
        if(!base) { capacity=0; return false; }
        std::memset(base,0,capacity);
        return true;
    }
    size_t mark() const noexcept { return used; }
    void* alloc(size_t n,size_t align=64) noexcept {
        if(!base || quarantine || !align || (align&(align-1))) return nullptr;
        size_t pad=(-reinterpret_cast<uintptr_t>(base+used))&(align-1);
        if(pad>capacity-used || n>capacity-used-pad) return nullptr;
        used+=pad+n; ++count;
        return base+used-n;
    }
    template<class T> T *take(size_t n=1) {
        static_assert(std::is_trivially_destructible_v<T>);
        auto p=n<=SIZE_MAX/sizeof(T)?alloc(n*sizeof(T)):nullptr;
        if(!p) throw std::bad_alloc();
        return ::new(p) T[n]{};
    }
    bool reset_scratch(size_t pos) noexcept {
        if(pos>used || !base || quarantine) return false;
        bool ok=secure_erase(base+pos,used-pos);
        quarantine=verify_zero_u64(base+pos,used-pos)!=0 || !ok;
        used=pos;
        return !quarantine;
    }
    void inject_wipe_fail(bool v) noexcept { failed=v; }
    void inject_verify_nonzero(uint64_t v) noexcept { canary=v; }
    bool quarantined() const noexcept { return quarantine; }
    Receipt wipe_and_verify() noexcept {
        bool ok=secure_erase(base,capacity) && !failed;
        auto bits=verify_zero_u64(base,capacity)|canary;
        quarantine|=!ok || bits!=0;
        used=0;
        return {bits,capacity,0,std::exchange(count,0),!bits && ok,1,quarantine,0,-int(quarantine)};
    }
};

#ifdef SELKIE_RT_COUNT_ALLOCS
inline thread_local uint64_t *counter=nullptr;
struct Count {
    uint64_t *old;
    explicit Count(uint64_t &n):old(std::exchange(counter,&n)) {}
    ~Count(){counter=old;}
};
#else
struct Count { explicit Count(uint64_t&) {} };
#endif
}

#ifdef SELKIE_RT_COUNT_ALLOCS
// One translation unit per instrumented DSO. Bind locally at link time.
void* operator new(size_t n) {
    if(rt::counter) ++*rt::counter;
    if(auto p=std::malloc(n?n:1)) return p;
    throw std::bad_alloc();
}
void* operator new[](size_t n) { return ::operator new(n); }
void* operator new(size_t n,std::align_val_t alignment) {
    if(rt::counter) ++*rt::counter;
#ifdef _WIN32
    void *p=_aligned_malloc(n?n:1,size_t(alignment));
    if(!p) throw std::bad_alloc();
#else
    void *p=nullptr;
    if(posix_memalign(&p,size_t(alignment),n?n:1)) throw std::bad_alloc();
#endif
    return p;
}
void* operator new[](size_t n,std::align_val_t a) { return ::operator new(n,a); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p,size_t) noexcept { std::free(p); }
void operator delete[](void *p,size_t) noexcept { std::free(p); }
void operator delete(void *p,std::align_val_t) noexcept { rt::free_aligned(p); }
void operator delete[](void *p,std::align_val_t) noexcept { rt::free_aligned(p); }
void operator delete(void *p,size_t,std::align_val_t) noexcept { rt::free_aligned(p); }
void operator delete[](void *p,size_t,std::align_val_t) noexcept { rt::free_aligned(p); }
#endif
