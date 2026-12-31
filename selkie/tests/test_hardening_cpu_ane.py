"""Standalone Linux CPU checks. Sanitizers run outside the Python interpreter."""
from contextlib import contextmanager
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile

import pytest


CPU = Path(__file__).resolve().parents[1] / "backends" / "cpu_sme"
pytestmark = pytest.mark.skipif(
    platform.system() != "Linux" or not shutil.which("g++"), reason="Linux g++ drivers"
)


@contextmanager
def _driver(source, *flags, opt="-O1"):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "driver"
        subprocess.run(
            ["g++", "-std=c++20", opt, "-g", "-Wall", "-Wextra", "-Werror", "-pthread",
             "-I", CPU, "-x", "c++", "-", *flags, "-o", exe],
            input=source, text=True, check=True, timeout=90,
        )
        yield exe


def _run(exe, *args, leaks=False):
    env = dict(os.environ, ASAN_OPTIONS=f"detect_leaks={int(leaks)}:halt_on_error=1",
               UBSAN_OPTIONS="halt_on_error=1", TSAN_OPTIONS="halt_on_error=1")
    result = subprocess.run([exe, *args], env=env, capture_output=True, text=True, timeout=90)
    err = result.stderr
    if (leaks and result.returncode and "LeakSanitizer has encountered a fatal error" in err
            and (re.search(r"Can't open /proc/\d+/task for reading", err)
                 or not os.access(f"/proc/{os.getpid()}/task", os.R_OK))
            and "ERROR:" not in err and "runtime error:" not in err
            and "SUMMARY:" not in err and "WARNING:" not in err):
        pytest.skip("LeakSanitizer cannot enumerate threads in this container's /proc")
    assert result.returncode == 0 and not err, err


_KERNELS = r"""
#include "hot_pool.h"
#include "wipe.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

extern "C" size_t __sanitizer_get_current_allocated_bytes();

#ifdef TEST_NEON
void neon_moe(void*, int, int) noexcept;
void neon_vector(void*, int, int) noexcept;
constexpr Task moe = neon_moe, vec = neon_vector;
#else
constexpr Task moe = portable_moe, vec = portable_vector;
#endif

void run(Task fn, void* job) {
    for (int tid = 0; tid < 3; ++tid) fn(job, tid, 3);
}

template<class T>
void gemm(int kind, size_t step, size_t m, size_t n, size_t k, T value, int product) {
    using Out = std::conditional_t<std::is_same_v<T, int8_t>, int32_t, float>;
    size_t stride = ((k + step - 1) / step) * step * 32;
    std::vector<T> a((m + 31) / 32 * stride, value), b((n + 31) / 32 * stride, value);
    std::vector<Out> out(m * n, -1);
    Gemm job{kind, a.data(), b.data(), out.data(), m, n, k};
    run(portable_gemm, &job);
    for (Out y : out) assert(std::abs(double(y) - double(k) * product) < 1e-5);
}

void shapes() {
    constexpr size_t sizes[] = {0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33};
    for (auto m : sizes) for (auto n : sizes) for (auto k : sizes) {
        gemm<uint16_t>(0, 2, m, n, k, 0x3f80, 1);
        gemm<float>(1, 1, m, n, k, -2, 4);
        gemm<int8_t>(2, 4, m, n, k, -128, 16384);
        gemm<uint16_t>(3, 1, m, n, k, 0x3f80, 1);
        gemm<uint16_t>(4, 1, m, n, k, 0x3c00, 1);

        // NVFP4 uses the routed GEMM path with complete 16-channel groups.
        // Route every row to the last expert, leaving two empty experts.
        size_t padded = (k + 15) / 16 * 16;
        std::vector<float> x(m * padded), out(m * n, -1);
        for (size_t row = 0; row < m; ++row)
            for (size_t j = 0; j < k; ++j) x[row * padded + j] = 1;
        std::vector<int32_t> ids(m, 2);
        std::vector<uint32_t> words(3 * n * padded / 8, 0x22222222);
        std::vector<uint8_t> scales(3 * n * padded / 16, 0x38);
        float gain[] = {0, 0, 2688};
        Moe job{1, x.data(), ids.data(), words.data(), scales.data(), gain, nullptr,
                out.data(), m, 1, n, padded, false, false, 3};
        run(moe, &job);
        for (float y : out) assert(std::abs(y - float(k)) < 1e-5f);
    }
}

void specials() {
    for (float a : {NAN, INFINITY, -INFINITY, std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::denorm_min()}) {
        float x[32]{a}, b[32]{1}, y = 0;
        Gemm job{1, x, b, &y, 1, 1, 1};
        run(portable_gemm, &job);
        if (std::isnan(a)) assert(std::isnan(y));
        else if (std::isinf(a)) assert(std::isinf(y) && std::signbit(a) == std::signbit(y));
        else assert(std::abs(y - a) < 1e-5f);
    }
}

void nvfp4(bool zero_scale) {
    // 4-column body plus tail. NumPy decodes 3 and -1 with scale 1/2688
    // into FP32 before widening. The residual disappears if scaled after dot.
    float x[16]{0x1p24f, 0x1.8p25f}, out[5]{};
    if (zero_scale) x[0] = std::numeric_limits<float>::max();
    int32_t id = 0;
    uint32_t words[10]{};
    uint8_t scales[5]{};
    for (int n = 0; n < 5; ++n) {
        words[n * 2] = 0xa5;
        scales[n] = zero_scale ? 0 : 0x38;
    }
    Moe job{1, x, &id, words, scales, nullptr, nullptr, out, 1, 1, 5, 16, false, false, 1};
    run(moe, &job);
    float expected = zero_scale ? 0 : 0.00048828125f;
    for (float y : out) {
        if (!(std::abs(y - expected) < 1e-5f)) {
            std::fprintf(stderr, "NVFP4 expected %.12g got %.12g\n", expected, y);
            std::exit(1);
        }
    }
}

void empty_experts() {
    int32_t id = 0;
    float y = -1;
    Moe job{1, nullptr, &id, nullptr, nullptr, nullptr, nullptr, &y,
            1, 0, 1, 16, false, false, 0};
    run(moe, &job);
    assert(!job.invalid_id && y < 0);
    job.top = 1;
    run(moe, &job);
    assert(job.invalid_id && y < 0);
}

void wipe_edges() {
    assert(secure_erase(nullptr, 0) == 0);
    assert(!verify_zero(nullptr, 0));
    for (size_t start = 0; start < 8; ++start) {
        for (size_t n : {0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 4097}) {
            std::vector<uint8_t> buf(start + n + 1, 0xa5);
            auto p = buf.data() + start;
            assert(secure_erase(p, n) == 0);
            assert(!verify_zero(p, n));
            for (size_t i = 0; i < buf.size(); ++i)
                assert(buf[i] == (i >= start && i < start + n ? 0 : 0xa5));
            if (n) {
                p[n-1] = 1;
                assert(verify_zero(p, n));
            }
        }
    }
}

int main(int argc, char** argv) {
    assert(argc == 2);
    if (!std::strcmp(argv[1], "rounding")) nvfp4(false);
    else if (!std::strcmp(argv[1], "zero_scale")) nvfp4(true);
    else if (!std::strcmp(argv[1], "empty_experts")) empty_experts();
    else if (!std::strcmp(argv[1], "empty_vector")) {
        Vector v{};
        run(vec, &v);
    } else {
        // Check outstanding heap bytes even if LSan cannot access /proc.
        const size_t before = __sanitizer_get_current_allocated_bytes();
        shapes();
        assert(__sanitizer_get_current_allocated_bytes() == before);
        specials();
        wipe_edges();
    }
}
"""


@pytest.fixture(scope="module", params=("portable", "neon"))
def kernels(request):
    flags = ["-fsanitize=address,undefined", CPU / "portable_kernels.cpp"]
    if request.param == "neon":
        if platform.machine() != "aarch64" or "asimddp" not in Path("/proc/cpuinfo").read_text():
            pytest.skip("requires Arm NEON with dot product")
        flags.extend(["-DTEST_NEON", "-march=armv8.2-a+dotprod", CPU / "neon_moe_kernels.cpp"])
    # GCC's instrumented BF16 inner loop is especially slow at -O1 on Arm.
    with _driver(_KERNELS, *flags, opt="-O2") as exe:
        yield exe


@pytest.mark.parametrize("case", ("shapes", "rounding", "zero_scale", "empty_experts", "empty_vector"))
def test_cpu_asan_ubsan(kernels, case):
    _run(kernels, case)


def test_cpu_lsan(kernels):
    _run(kernels, "shapes", leaks=True)


def test_dead_buffer_wipe_survives_optimization():
    # Observe the libc call through the linker, with no source-level read
    # that could force an ordinary memset of the dead stack buffer to survive.
    if platform.libc_ver()[0] != "glibc":
        pytest.skip("tests the glibc explicit_bzero path")
    with _driver(r"""
#include "wipe.h"
#include <cassert>
volatile size_t erased;
extern "C" void __real_explicit_bzero(void*, size_t);
extern "C" void __wrap_explicit_bzero(void* p, size_t n) {
    __real_explicit_bzero(p, n);
    erased = erased + n;
}
// With glibc fortification, the compiler emits the checked variant.
extern "C" void __real___explicit_bzero_chk(void*, size_t, size_t);
extern "C" void __wrap___explicit_bzero_chk(void* p, size_t n, size_t capacity) {
    __real___explicit_bzero_chk(p, n, capacity);
    erased = erased + n;
}
__attribute__((noinline)) void cleanup() {
    unsigned char scratch[97];
    std::memset(scratch, 0xa5, sizeof scratch);
    assert(secure_erase(scratch, sizeof scratch) == 0);
}
int main() {
    cleanup();
    assert(erased == 97);
}
""", "-Wl,--wrap=explicit_bzero", "-Wl,--wrap=__explicit_bzero_chk", opt="-O3") as exe:
        _run(exe)


_POOL = r"""
#include <cassert>
#include <cerrno>
#include <pthread.h>
#include <thread>
#include <unistd.h>
#include <vector>

// Keep multiple active workers even on constrained builders.
long test_sysconf(int name) {
    return name == _SC_NPROCESSORS_ONLN ? 8 : sysconf(name);
}
int fail_after = -1;
int test_pthread_create(pthread_t* t, const pthread_attr_t* a, void*(*f)(void*), void* p) {
    if (fail_after == 0) return EAGAIN;
    if (fail_after > 0) --fail_after;
    return pthread_create(t, a, f, p);
}

// Inject failures only in pool construction. Leave TSan's interceptors alone.
#define pthread_create test_pthread_create
#define sysconf test_sysconf
#include "hot_pool.h"
#undef sysconf
#undef pthread_create

struct Work {
    int count;
    int visits[max_workers]{};
};
void task(void* ctx, int tid, int workers) noexcept {
    auto& w = *static_cast<Work*>(ctx);
    assert(workers == w.count && tid >= 0 && tid < workers);
    ++w.visits[tid];
}

int main() {
    std::mutex fence;
    for (int fail : {0, 2, 6}) {
        fail_after = fail;
        try {
            Pools p(fence);
            // Four fast workers start eagerly. The sixth failure point is
            // reached only when the first wide submission requests its pool.
            assert(!p.wide_allocated());
            p.select(max_workers);
            assert(false);
        } catch (const std::runtime_error&) {
            assert(fail_after == 0);
        }
    }
    fail_after = -1;
    for (int repeat = 0; repeat < 8; ++repeat) {
        Pools pools(fence);
        std::vector<std::thread> clients;
        for (int c = 0; c < 8; ++c) clients.emplace_back([&, c] {
            for (int i = 0; i < 32; ++i) {
                int request = (i + c) % 5 + 1;
                if (request == 5) request = max_workers;
                Work work{std::min(request, worker_cap())};
                try {
                    // Same fence as ext.cpp. Tasks themselves are noexcept.
                    std::lock_guard lock(pools.submit);
                    pools.select(request).dispatch(task, &work, request);
                    if (i % 7 == 0) throw std::runtime_error("submission failed");
                } catch (const std::runtime_error&) {
                    assert(i % 7 == 0);
                }
                for (int j = 0; j < max_workers; ++j) assert(work.visits[j] == (j < work.count));
            }
        });
        for (auto& client : clients) client.join();
    }
}
"""


def test_hot_pool_tsan():
    with _driver(_POOL, "-fsanitize=thread", "-static-libtsan", "-no-pie") as exe:
        _run(exe)
