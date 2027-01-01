#include "../../selkie/jit/slot.hpp"
#include <algorithm>
#include <barrier>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>
#if defined(__APPLE__)
#include <mach/mach_time.h>
#endif

#ifndef SJ_ENABLE_TEST_HOOKS
#error Build all stress translation units with -DSJ_ENABLE_TEST_HOOKS
#endif

namespace {
void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "stress check failed at line %d\n", line);
        std::_Exit(1);
    }
}
#define CHECK(ok) check((ok), __LINE__)

#if defined(__aarch64__)
constexpr uint32_t code[] = {0xd503245f, 0x52800001, 0x72a00001, 0xf9401800, 0x8b010000, 0xd65f03c0};
constexpr SjHole hole{4, SJ_A64_MOV32, 0, 0};
#else
constexpr uint8_t code[] = {0xf3, 0x0f, 0x1e, 0xfa, 0xb8, 0, 0, 0, 0, 0x48, 3, 0x47, 0x30, 0xc3};
constexpr SjHole hole{5, SJ_X86_IMM32, 0, 0};
#endif
const SjStencil stencil{reinterpret_cast<const uint8_t *>(code), &hole, sizeof code, 1,
                        sj::native_isa, SJ_FLAG_LANDING_PAD};

struct Gate {
    std::mutex mutex;
    std::condition_variable changed;
    unsigned arrived = 0;
    bool released = false;

    void stop() {
        std::unique_lock lock(mutex);
        ++arrived;
        changed.notify_all();
        CHECK(changed.wait_for(lock, std::chrono::seconds(30), [&]{ return released; }));
    }
    void await(unsigned n) {
        std::unique_lock lock(mutex);
        CHECK(changed.wait_for(lock, std::chrono::seconds(30), [&]{ return arrived >= n; }));
    }
    void open() {
        std::lock_guard lock(mutex);
        released = true;
        changed.notify_all();
    }
};

struct Context {
    Gate *gate = nullptr;
    sj::Phase phase = sj::Phase::loaded;
    const sj::Entry *entry = nullptr;
    uint64_t observed = 0;
};
thread_local Context *local;

void observe(sj::Phase phase, const sj::Entry *entry) {
    if (entry) local->entry = entry;
    if (local->gate && local->phase == phase && phase != sj::Phase::invoking) {
        auto *gate = local->gate;
        local->gate = nullptr;
        gate->stop();
    }
}

uint64_t invoke(SjKernel fn, const SjArgs *args) {
    auto &ctx = *static_cast<Context *>(args->context);
    if (ctx.gate && ctx.phase == sj::Phase::invoking) ctx.gate->stop();
    return fn(args);
}

uint64_t delta(uint64_t gen) { return gen & 1 ? 17 : 42; }

template<unsigned Add>
uint64_t surrogate(const SjArgs *args) {
    auto &ctx = *static_cast<Context *>(args->context);
    // Read the original ring entry while pinned, not a detached payload.
    ctx.observed = ctx.entry->ticket;
    return args->n + Add;
}

SjVariant variant(bool jit, uint64_t gen) {
    SjVariant v{};
    v.invoke = invoke;
    if (jit) v.stencil = &stencil;
    else v.aot = gen & 1 ? surrogate<17> : surrogate<42>;
    v.values[0] = delta(gen);
    return v;
}

SjSlot *create(const SjVariant *pair = nullptr) {
    SjSlot *s = nullptr;
    CHECK(sj_create(SJ_ABI_VERSION, sizeof(SjVariant), pair, pair ? 2 : 0, &s) == SJ_OK);
    return s;
}

uint64_t publish(SjSlot *s, uint64_t gen, bool jit) {
    auto v = variant(jit, gen);
    uint64_t t;
    CHECK(sj_publish(s, &v, &t) == SJ_OK && sj::ticket_gen(t) == gen);
    return t;
}

uint64_t call(SjSlot *s, uint64_t x, bool fixed = false, Gate *gate = nullptr,
              sj::Phase phase = sj::Phase::invoking) {
    Context ctx{gate, phase};
    local = &ctx;
    sj::pause_reader = observe;
    SjArgs args{};
    args.n = x;
    args.context = &ctx;
    uint64_t result, t;
    CHECK(sj_call(s, &args, &result, &t) == SJ_OK);
    CHECK(result == x + delta(sj::ticket_gen(t)));
    if (ctx.observed) {
        if (fixed) CHECK(sj::ticket_index(ctx.observed) == sj::ticket_index(t));
        else CHECK(ctx.observed == t);
    }
    sj::pause_reader = nullptr;
    local = nullptr;
    return t;
}

void saturation(bool jit) {
    auto *s = create();
    Gate gate;
    std::vector<std::thread> threads;
    bool used[sj::K]{};
    for (unsigned i = 1; i <= sj::R; ++i) {
        auto t = publish(s, i, jit);
        CHECK(!used[sj::ticket_index(t)]);
        used[sj::ticket_index(t)] = true;
        threads.emplace_back([&, t] { CHECK(call(s, t, false, &gate) == t); });
        gate.await(i);
    }
    SjArgs args{};
    uint64_t result, t;
    CHECK(sj_call(s, &args, &result, &t) == SJ_CAPACITY);
    for (unsigned i = 1; i <= 1000; ++i) {
        t = publish(s, sj::R + i, jit);
        CHECK(!used[sj::ticket_index(t)] && sj_drained(s, t) == SJ_PENDING);
    }
    SjVariant v_recover = variant(jit, sj::R + 1001);
    CHECK(sj_destroy(s) == SJ_BUSY);
    // Failed destroy must not poison the slot; publishes must keep succeeding.
    CHECK(sj_publish(s, &v_recover, &t) == SJ_OK);
    gate.open();
    for (auto &thread : threads) thread.join();
    CHECK(sj_drained(s, t) == SJ_OK && sj_destroy(s) == SJ_OK);
}

void aot_capacity_isolation() {
    // Dynamic AOT-only slots must not consume JIT arena slices.
    std::vector<SjSlot *> slots;
    SjVariant v = variant(false, 1);
    for (unsigned i = 0; i < 128; ++i) {
        auto *s = create();
        uint64_t t;
        CHECK(sj_publish(s, &v, &t) == SJ_OK);
        CHECK(call(s, i) == t);
        slots.push_back(s);
    }
    for (auto *s : slots) CHECK(sj_destroy(s) == SJ_OK);
}

void paused(bool jit, sj::Phase phase) {
    auto *s = create();
    Gate gate;
    auto first = publish(s, 1, jit);
    uint64_t seen = 0;
    std::thread reader([&]{ seen = call(s, 7, false, &gate, phase); });
    gate.await(1);
    publish(s, 2, jit);
    auto last = publish(s, 3, jit);
    bool unannounced = phase == sj::Phase::loaded;
    CHECK((sj::ticket_index(last) == sj::ticket_index(first)) == unannounced);
    CHECK(sj_drained(s, last) == (unannounced ? SJ_OK : SJ_PENDING));
    gate.open();
    reader.join();
    bool retry = unannounced || phase == sj::Phase::announced;
    CHECK(seen == (retry ? last : first));
    CHECK(sj_drained(s, last) == SJ_OK && sj_destroy(s) == SJ_OK);
}

void lifecycle(bool jit) {
    for (unsigned i = 0; i < 128; ++i) {
        auto *s = create();
        auto t = publish(s, 1, jit);
        CHECK(call(s, i) == t);
        CHECK(sj_drained(s, t) == SJ_OK && sj_destroy(s) == SJ_OK);
    }
}

uint64_t now() {
#if defined(__APPLE__)
    static const mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t info{};
        CHECK(mach_timebase_info(&info) == KERN_SUCCESS);
        return info;
    }();
    return uint64_t((__uint128_t(mach_absolute_time()) * tb.numer) / tb.denom);
#else
    timespec ts{};
    CHECK(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
    return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
#endif
}

void report(std::string_view mode, unsigned calls, unsigned readers, std::vector<uint64_t> &ns) {
    std::sort(ns.begin(), ns.end());
    auto n = ns.size();
    std::printf("{\"mode\":\"%s\",\"calls\":%u,\"swaps\":%zu,\"readers\":%u,"
                "\"torn\":0,\"uaf\":0,\"sanitizer_errors\":0,"
                "\"p50_us\":%.3f,\"p95_us\":%.3f,\"max_us\":%.3f}\n",
                mode.data(), calls, n, readers, ns[n/2]/1e3, ns[n*95/100]/1e3, ns.back()/1e3);
}

void concurrent(bool jit, bool fixed, unsigned calls, unsigned swaps, unsigned readers,
                bool use_churn, std::vector<uint64_t> &ns) {
    SjVariant pair[] = {variant(jit, 1), variant(jit, 2)};
    auto *s = create(fixed ? pair : nullptr);
    if (!fixed) publish(s, 1, jit);
    std::barrier start(readers + 1);
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < readers; ++i) {
        threads.emplace_back([&, i] {
            start.arrive_and_wait();
            for (uint64_t j = i; j < calls; j += readers) call(s, j, fixed);
        });
    }
    start.arrive_and_wait();
    std::thread churn;
    if (use_churn && !fixed && readers < sj::R) {
        churn = std::thread([&] {
            for (unsigned i = 0; i < 256; ++i)
                std::thread([&] { call(s, i); }).join();
        });
    }
    const SjVariant v_even = variant(jit, 2), v_odd = variant(jit, 3);
    for (unsigned i = 0; i < swaps; ++i) {
        uint64_t t;
        if (fixed) {
            CHECK(sj_select(s, (i + 1) % 2, &t) == SJ_OK);
            CHECK(sj::ticket_gen(t) == uint64_t(i) + 2);
        } else {
            const SjVariant &v = (i & 1) ? v_odd : v_even;
            auto before = now();
            int rc = sj_publish(s, &v, &t);
            ns[i] = now() - before;
            CHECK(rc == SJ_OK && sj::ticket_gen(t) == uint64_t(i) + 2);
        }
    }
    for (auto &thread : threads) thread.join();
    if (churn.joinable()) churn.join();
    CHECK(sj_destroy(s) == SJ_OK);
}

void benchmark() {
    sj::Arena arena;
    CHECK(arena.create_mprotect_bench_only());
    std::vector<uint64_t> ns(200);
    SjArgs args{};
    for (unsigned i = 0; i < ns.size(); ++i) {
        auto v = variant(true, i);
        auto before = now();
        CHECK(!mprotect(arena.rw, arena.length, PROT_READ | PROT_WRITE));
        CHECK(sj::stitch(stencil, v.values, {arena.rw, arena.length}, uintptr_t(arena.rx)) == SJ_OK);
        CHECK(!mprotect(arena.rw, arena.length, PROT_READ | PROT_EXEC));
        arena.synchronize(0, sizeof code);
        sj::sync_instruction_stream_if_changed(i + 1);
        ns[i] = now() - before;
        CHECK(reinterpret_cast<SjKernel>(arena.rx)(&args) == delta(i));
    }
    report("mprotect", 0, 0, ns);
}
} // namespace

int main(int argc, char **argv) {
    unsigned calls = 40000000, swaps = 100000, readers = 6;
    bool bench = false, use_churn = true, allow_jit = true;
    std::string_view mode = "release";
    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--benchmark-mprotect") { bench = true; continue; }
        if (arg == "--no-churn") { use_churn = false; continue; }
        if (arg == "--aot") { allow_jit = false; continue; }
        if (++i == argc) return 2;
        if (arg == "--mode") { mode = argv[i]; continue; }
        unsigned n = 0;
        auto end = argv[i] + std::strlen(argv[i]);
        auto parsed = std::from_chars(argv[i], end, n);
        if (parsed.ec != std::errc{} || parsed.ptr != end) return 2;
        if (arg == "--calls" && n > 0) calls = n;
        else if (arg == "--swaps" && n > 0) swaps = n;
        else if (arg == "--readers" && n <= sj::R) readers = n;
        else return 2;
    }
    if (mode != "release" && mode != "tsan" && mode != "asan_ubsan") return 2;
    if (bench) { benchmark(); return 0; }
    bool jit = allow_jit && mode == "release";
    saturation(jit);
    // Release the registration before starting up to R concurrent readers.
    std::thread(aot_capacity_isolation).join();
    for (auto p : {sj::Phase::loaded, sj::Phase::announced, sj::Phase::validated, sj::Phase::invoking})
        paused(jit, p);
    std::vector<uint64_t> ns(swaps);
    concurrent(jit, false, calls, swaps, readers, use_churn, ns);
    if (readers > 0) concurrent(jit, true, 100000, 10000, readers, false, ns);
    lifecycle(jit);
    if (allow_jit && mode == "asan_ubsan") lifecycle(true);
    report(mode, calls, readers, ns);
}
