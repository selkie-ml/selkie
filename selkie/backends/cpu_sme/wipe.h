#pragma once
#ifndef __STDC_WANT_LIB_EXT1__
#define __STDC_WANT_LIB_EXT1__ 1
#endif
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifdef _WIN32
#include "cpu58_win.h"
#endif

// Owners are held by Py_buffer through the worker fence and verification.
[[nodiscard]] inline int secure_erase(void *p, size_t n) noexcept {
    if (!n) return 0;
    if (!p) return EINVAL;
#if defined(__APPLE__)
    const errno_t rc = memset_s(p, n, 0, n);
    return rc == 0 ? 0 : static_cast<int>(rc ? rc : EIO);
#elif defined(_WIN32)
    SecureZeroMemory(p, n);
    return 0;
#elif defined(__GLIBC__) || defined(__FreeBSD__) || defined(__OpenBSD__)
    explicit_bzero(p, n);
    return 0;
#else
    auto dst = static_cast<volatile unsigned char *>(p);
    while (n--) *dst++ = 0;
    return 0;
#endif
}

inline uint64_t verify_zero(const void *p, size_t n) noexcept {
    auto bytes = static_cast<const volatile unsigned char *>(p);
    uint64_t nz = 0;
    while (n && reinterpret_cast<uintptr_t>(bytes) % sizeof(uint64_t)) {
        nz |= *bytes++;
        --n;
    }
    auto words = reinterpret_cast<const volatile uint64_t *>(bytes);
    while (n >= sizeof(uint64_t)) {
        nz |= *words++;
        n -= sizeof(uint64_t);
    }
    bytes = reinterpret_cast<const volatile unsigned char *>(words);
    while (n--) nz |= *bytes++;
    return nz;
}
