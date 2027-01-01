#pragma once
#include "abi.h"
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/memfd.h>
#include <sys/auxv.h>
#include <sys/syscall.h>
#ifndef MFD_EXEC
#define MFD_EXEC 0x0010U
#endif
#ifndef PROT_BTI
#define PROT_BTI 0x10
#endif
#ifndef HWCAP2_BTI
#define HWCAP2_BTI (1UL << 17)
#endif
#elif defined(__APPLE__) && defined(__aarch64__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif

namespace sj {
#if defined(__aarch64__)
constexpr unsigned native_isa = SJ_ISA_AARCH64;
#elif defined(__x86_64__)
constexpr unsigned native_isa = SJ_ISA_X86_64;
#else
constexpr unsigned native_isa = SJ_ISA_UNKNOWN;
#endif

// Collect process and OS information before forking a trial.
inline SjProbe environment() noexcept {
    SjProbe p{};
    p.abi = SJ_ABI_VERSION;
    p.size = sizeof p;
    long page = sysconf(_SC_PAGESIZE);
    if (page > 0) p.page_size = page;
#if defined(__linux__)
    p.method = SJ_METHOD_MEMFD;
#if defined(__aarch64__)
    p.features = getauxval(AT_HWCAP2) & HWCAP2_BTI;
#endif
#elif defined(__APPLE__) && defined(__aarch64__)
    p.method = SJ_METHOD_MAP_JIT;
#endif
    return p;
}

inline int memory_policy() noexcept {
#ifdef __linux__
#if defined(SJ_ENABLE_TEST_HOOKS) && defined(SJ_TEST_DENY_MEMFD)
    return 2;
#endif
    int fd = open("/proc/sys/vm/memfd_noexec", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT ? 0 : -1;
    char buf[8];
    ssize_t n;
    do { n = read(fd, buf, sizeof buf); } while (n < 0 && errno == EINTR);
    close(fd);
    if ((n != 1 && !(n == 2 && buf[1] == '\n')) || buf[0] < '0' || buf[0] > '9')
        return -1;
    return buf[0] - '0';
#else
    return 0;
#endif
}

#if defined(__APPLE__) && defined(__aarch64__)
inline thread_local bool in_write_window = false;
struct WriteWindow {
    WriteWindow() noexcept {
        in_write_window = true;
        pthread_jit_write_protect_np(0);
    }
    ~WriteWindow() noexcept {
        pthread_jit_write_protect_np(1);
        in_write_window = false;
    }
};
#endif

struct Arena {
    static constexpr size_t bytes = 8 * 1024 * 1024;
    static constexpr unsigned count = bytes / SJ_MAX_CODE_BYTES;
    static_assert(count == 4096 && SJ_MAX_CODE_BYTES % 64 == 0);
    uint8_t *rw = nullptr, *rx = nullptr;
    size_t length = 0;
    uint64_t ctr = 0;

    Arena() = default;
    Arena(const Arena &) = delete;
    Arena &operator=(const Arena &) = delete;
    ~Arena() { reset(); }

    void reset() noexcept {
        if (rx && rx != rw) munmap(rx, length);
        if (rw) munmap(rw, length);
        rw = rx = nullptr;
    }

    bool fail(SjProbe &p, int error) noexcept {
        p.error_no = error;
        reset();
        return false;
    }

    bool create(SjProbe &p) noexcept {
        p = environment();
        return create_with_policy(p, memory_policy());
    }

    bool create_with_policy(SjProbe &p, int policy) noexcept {
        p.stage = SJ_STAGE_CREATE;
        if (!native_isa || !p.page_size || p.page_size - 1 > SIZE_MAX - bytes)
            return fail(p, EINVAL);
        length = (bytes + p.page_size - 1) / p.page_size * p.page_size;
#if defined(__linux__)
        if (policy < 0 || policy >= 2) return fail(p, EPERM);
        unsigned flags = MFD_CLOEXEC | MFD_EXEC | MFD_ALLOW_SEALING;
        int fd = int(syscall(SYS_memfd_create, "selkie-jit", flags));
        if (fd < 0 && errno == EINVAL && !policy) {
            flags &= ~MFD_EXEC;
            fd = int(syscall(SYS_memfd_create, "selkie-jit", flags));
            if (fd < 0 && errno == EINVAL) {
                flags = MFD_CLOEXEC;
                fd = int(syscall(SYS_memfd_create, "selkie-jit", flags));
            }
        }
        if (fd < 0) return fail(p, errno);
        auto rollback = [&](int error) { close(fd); return fail(p, error); };
        p.stage = SJ_STAGE_TRUNCATE;
        if (ftruncate(fd, length)) return rollback(errno);
        if ((flags & MFD_ALLOW_SEALING) &&
            fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) < 0 &&
            errno != EINVAL && errno != EOPNOTSUPP) return rollback(errno);
        p.stage = SJ_STAGE_MAP_RW;
        void *mapping = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mapping == MAP_FAILED) return rollback(errno);
        rw = static_cast<uint8_t *>(mapping);
        p.stage = SJ_STAGE_MAP_RX;
        int prot = PROT_READ | PROT_EXEC;
#if defined(__aarch64__)
        if (p.features & HWCAP2_BTI) prot |= PROT_BTI;
        asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
#endif
        mapping = mmap(nullptr, length, prot, MAP_SHARED, fd, 0);
        if (mapping == MAP_FAILED) return rollback(errno);
        rx = static_cast<uint8_t *>(mapping);
        if (!advise(rw) || !advise(rx)) return rollback(errno);
        close(fd);
#elif defined(__APPLE__) && defined(__aarch64__)
        (void)policy;
        if (!pthread_jit_write_protect_supported_np()) return fail(p, ENOTSUP);
        p.stage = SJ_STAGE_MAP_RW;
        void *mapping = mmap(nullptr, length, PROT_READ | PROT_WRITE | PROT_EXEC,
                             MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
        if (mapping == MAP_FAILED) return fail(p, errno);
        rw = rx = static_cast<uint8_t *>(mapping);
#else
        (void)policy;
        return fail(p, ENOTSUP);
#endif
        p.stage = SJ_STAGE_NONE;
        return true;
    }

#ifdef __linux__
    bool advise(void *addr) const noexcept {
#ifdef MADV_DONTFORK
        if (madvise(addr, length, MADV_DONTFORK)) return false;
#endif
#ifdef MADV_DONTDUMP
        if (madvise(addr, length, MADV_DONTDUMP)) return false;
#endif
        return true;
    }
#endif

    bool write(size_t offset, const void *src, size_t used) noexcept {
        if (!rw || offset > length || used > length - offset) return false;
#if defined(__APPLE__) && defined(__aarch64__)
        if (in_write_window) return false;
        WriteWindow window;
#endif
        std::memcpy(rw + offset, src, used);
        return true;
    }

    void synchronize(size_t offset, size_t used) const noexcept {
#if defined(__linux__) && defined(__aarch64__)
        // CTR_EL0.DminLine is [19:16], IminLine is [3:0], in log2 words.
        if (!(ctr & (1ULL << 28))) {
            uintptr_t step = 4u << ((ctr >> 16) & 15);
            uintptr_t start = uintptr_t(rw + offset);
            for (auto a = start & ~(step - 1); a < start + used; a += step)
                asm volatile("dc cvau, %0" :: "r"(a) : "memory");
        }
        asm volatile("dsb ish" ::: "memory");
        if (!(ctr & (1ULL << 29))) {
            uintptr_t step = 4u << (ctr & 15);
            uintptr_t start = uintptr_t(rx + offset);
            for (auto a = start & ~(step - 1); a < start + used; a += step)
                asm volatile("ic ivau, %0" :: "r"(a) : "memory");
            asm volatile("dsb ish" ::: "memory");
        }
#elif defined(__APPLE__) && defined(__aarch64__)
        sys_icache_invalidate(rx + offset, used);
#else
        (void)offset;
        (void)used;
#endif
    }

#ifdef SJ_ENABLE_TEST_HOOKS
    bool create_mprotect_bench_only() noexcept {
        length = size_t(sysconf(_SC_PAGESIZE));
        void *m = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (m == MAP_FAILED) return false;
        rw = rx = static_cast<uint8_t *>(m);
#if defined(__linux__) && defined(__aarch64__)
        asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
#endif
        return true;
    }
#endif
};
} // namespace sj
