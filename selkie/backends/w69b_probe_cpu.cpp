// Unprivileged, precompiled probe. Only relative budgets cross the ABI.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
#include <time.h>
#ifdef __APPLE__
#include <mach/mach_time.h>
#endif
#if defined(__SSE4_1__)
#include <smmintrin.h>
#endif

namespace {
using u64 = uint64_t;
constexpr unsigned counts = 8, levels = 4, repeats = 5, hops = 4096;
constexpr size_t stream_size = 4 << 20;

u64 now() {
#ifdef __APPLE__
    static const auto scale = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return double(info.numer) / info.denom;
    }();
    return u64(mach_absolute_time() * scale);
#else
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return u64(ts.tv_sec) * 1000000000 + ts.tv_nsec;
#endif
}

struct Scratch {
    void* base;
    size_t bytes;
    ~Scratch() {
        memset(base, 0, bytes);
        asm volatile("" :: "r"(base) : "memory");
    }
};

// Shuffle nodes, not edges, to ensure a single cycle. Rotate page offsets
// so the spaced and dense controls exercise the same cache sets.
uint32_t chain(uint32_t* mem, unsigned n, unsigned stride, uint32_t* order, unsigned seed) {
    std::iota(order, order+n, 0);
    std::shuffle(order, order+n, std::mt19937(seed));
    auto slot = [stride](unsigned i) { return (i*stride + (i*128)%stride)/4; };
    for (unsigned i = 0; i < n; ++i)
        mem[slot(order[i])] = slot(order[(i+1)%n]);
    return slot(order[0]);
}

template<unsigned N>
double chase(const uint32_t* mem, unsigned start, unsigned count = hops) {
    unsigned pos[N];
    pos[0] = start;
    for (unsigned j = 1; j < N; ++j) {
        pos[j] = pos[j-1];
        for (unsigned i = 0; i < 113; ++i) pos[j] = mem[pos[j]];
    }
    unsigned initial[N];
    memcpy(initial, pos, sizeof pos);
    auto t = now();
    for (unsigned i = 0; i < count; ++i)
        for (unsigned j = 0; j < N; ++j) pos[j] = mem[pos[j]];
    asm volatile("" :: "m"(pos) : "memory");
    double elapsed = double(now()-t)/count;
    return memcmp(initial, pos, sizeof pos) ? 0 : elapsed;
}

// Missing sysfs geometry in virtual machines. Sweep *effective* instruction
// and random-data working sets once at prepare time, outside the fast path.
template<int KB>
__attribute__((noinline)) void nop_sled() {
#if defined(__aarch64__)
    asm volatile(".rept %c0\n nop\n .endr" :: "i"(KB*256) : "memory");
#elif defined(__x86_64__)
    asm volatile(".rept %c0\n nop\n .endr" :: "i"(KB*1024) : "memory");
#endif
}

template<int KB>
__attribute__((noinline)) double instruction_time() {
    auto t = now();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (int i = 0; i < 4096/KB; ++i) {
        nop_sled<KB>();
    }
    return double(now()-t);
}

double threads(const uint32_t* mem, unsigned start, unsigned n, u64 end) {
    std::thread workers[3];
    std::atomic<unsigned> ready{0};
    std::atomic<bool> go{false};
    u64 begin[4]{}, finish[4]{};
    double latency[4]{};
    auto work = [&](unsigned id) {
        unsigned pos = start;
        for (unsigned i = 0; i < id*239; ++i) pos = mem[pos];
        ++ready;
        while (!go && now() < end) {}
        if (now() >= end) return;
        begin[id] = now();
        latency[id] = chase<1>(mem, pos, 8*hops);
        finish[id] = now();
    };
    try {
        for (unsigned i = 1; i < n; ++i) workers[i-1] = std::thread(work, i);
    } catch (...) {
        go = true;
        for (auto& w : workers) if (w.joinable()) w.join();
        return 0;
    }
    while (ready < n-1 && now() < end) {}
    go = true;
    work(0);
    for (unsigned i = 1; i < n; ++i) workers[i-1].join();
    if (*std::min_element(latency, latency+n) <= 0 ||
        *std::max_element(begin, begin+n) >= *std::min_element(finish, finish+n)) return 0;
    return double(*std::max_element(finish, finish+n)-*std::min_element(begin, begin+n))/(8*hops);
}

constexpr unsigned chunk_bytes = 16384;
void stream_batch(const uint8_t* p, bool hint) {
    for (unsigned i = 0; i < chunk_bytes; i += 16) {
#if defined(__aarch64__)
        u64 a, b;
        if (hint) asm volatile("ldnp %0,%1,[%2]" : "=&r"(a),"=&r"(b) : "r"(p+i) : "memory");
        else asm volatile("ldp %0,%1,[%2]" : "=&r"(a),"=&r"(b) : "r"(p+i) : "memory");
#elif defined(__SSE4_1__)
        auto q = (__m128i*)(p+i);
        auto v = hint ? _mm_stream_load_si128(q) : _mm_load_si128(q);
        asm volatile("" :: "x"(v) : "memory");
#else
        (void)hint;
        u64 v[2];
        memcpy(v, p+i, 16);
        asm volatile("" :: "m"(v) : "memory");
#endif
    }
#if defined(__aarch64__)
    // Complete the loads before publishing the chunk count to the victim.
    asm volatile("dmb ishld" ::: "memory");
#endif
}

// One atomic counter represents both completed chunks and their exact byte
// count. Sample it at the boundaries of four equal intervals of victim work.
struct Window { u64 times[5], chunks[5]; };
struct Sample { double solo; Window normal, hinted; };
struct Result {
    double compact[3][counts], spaced[3][counts], mlp[levels], workers[3];
    Sample samples[repeats];
};

double victim(const uint32_t* mem, unsigned start, const std::atomic<u64>& batches,
              Window& window, u64 end) {
    unsigned pos = start;
    for (unsigned part = 0; part <= 4; ++part) {
        window.times[part] = now();
        window.chunks[part] = batches.load(std::memory_order_acquire);
        if (window.times[part] >= end) return 0;
        if (part == 4) break;
        for (unsigned i = 0; i < 2*hops; ++i) pos = mem[pos];
        asm volatile("" :: "r"(pos) : "memory");
    }
    return pos == start ? double(window.times[4]-window.times[0])/(8*hops) : 0;
}

double compete(const uint32_t* mem, unsigned start, const uint8_t* stream, bool hint,
               Window& window, u64 end) {
    std::atomic<bool> stop{false};
    std::atomic<u64> batches{0};
    std::thread bg([&] {
        auto t = now();
        while (!stop && now() < end) {
            stream_batch(stream + (batches*chunk_bytes)%stream_size, hint);
            // Pace at 8 bytes/ns. Only the victim's samples establish throughput.
            u64 target = t + (++batches)*(chunk_bytes/8);
            while (!stop && now() < std::min(target, end)) {}
        }
    });
    while (!batches && now() < end) {}
    double latency = victim(mem, start, batches, window, end);
    stop = true;
    bg.join();
    return latency;
}
} // namespace

extern "C" void w69b_geometry(uint32_t* mem, uint32_t* order, double* data, double* code) {
    Scratch a{mem, 32<<20}, b{order, 1<<20};
    for (unsigned i = 0; i < 11; ++i) {
        unsigned n = 256u << i;
        auto start = chain(mem, n, 128, order, 37);
        chase<1>(mem, start, n);
        data[i] = chase<1>(mem, start, std::max(n, hops));
    }
    using Fn = double (*)();
    Fn tests[] = {instruction_time<32>, instruction_time<64>, instruction_time<128>,
                  instruction_time<192>, instruction_time<256>, instruction_time<384>,
                  instruction_time<512>};
    for (unsigned i = 0; i < 7; ++i) {
        tests[i]();
        code[i] = std::min({tests[i](), tests[i](), tests[i]()});
    }
}

extern "C" int w69b_probe(uint8_t* scratch, size_t bytes, unsigned page, u64 budget_ns, Result* out) {
    const u64 begin = now();
    if (!scratch || page < 128 || page > 65536 || bytes < page*2048 + stream_size ||
        !budget_ns || budget_ns > UINT64_MAX-begin) return 0;
    const u64 end = begin + budget_ns;
    Scratch wipe{scratch, bytes};
    uint32_t order[2048], start = 0;
    auto mem = reinterpret_cast<uint32_t*>(scratch);
    auto stream = scratch + page*2048;
    for (unsigned rep = 0; rep < 3; ++rep) {
        for (unsigned i = 0; i < counts; ++i) {
            for (unsigned j = 0; j < 2; ++j) {
                if (now() >= end) return 0;
                bool spaced = (j+rep)%2;
                start = chain(mem, 16u << i, spaced ? page : 128, order, rep+123);
                auto& cell = spaced ? out->spaced[rep][i] : out->compact[rep][i];
                cell = chase<1>(mem, start);
                if (!cell) return 0;
            }
        }
    }
    for (unsigned i = 0; i < levels; ++i) {
        if (now() >= end) return 0;
        out->mlp[i] = i == 0 ? chase<1>(mem,start) : i == 1 ? chase<2>(mem,start) :
                      i == 2 ? chase<4>(mem,start) : chase<8>(mem,start);
    }
    for (unsigned i = 0; i < 3; ++i) {
        for (unsigned attempt = 0; attempt < 2; ++attempt) {
            if (now() >= end) return 0;
            out->workers[i] = threads(mem, start, 1u<<i, end);
            if (out->workers[i]) break;
        }
    }
    for (unsigned r = 0; r < repeats; ++r) {
        if (now() >= end) return 0;
        Sample& s = out->samples[r];
        Window control{};
        const std::atomic<u64> idle{0};
        s.solo = victim(mem, start, idle, control, end);
        if (!s.solo) return 0;
        for (unsigned j = 0; j < 2; ++j) {
            if (now() >= end) return 0;
            bool hint = (j+r)%2;
            try {
                auto& window = hint ? s.hinted : s.normal;
                if (!compete(mem, start, stream, hint, window, end)) return 0;
            } catch (...) { return 0; }
        }
    }
    return now() < end;
}
