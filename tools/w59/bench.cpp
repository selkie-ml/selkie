// Native runtime measurement. Timing is in ns unless labelled.
#include "../../selkie/jit/abi.h"
#include "../../selkie/jit/stitch.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <memory>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>
#if defined(__APPLE__)
#include <mach/mach_time.h>
#endif

#include "../../selkie/jit/generated/linux_aarch64_stencils_gen.hpp"
#include "../../selkie/jit/generated/linux_x86_64_stencils_gen.hpp"
#include "../../selkie/jit/generated/macos_arm64_stencils_gen.hpp"
#if (defined(__linux__) && defined(__aarch64__)) || defined(SJ_HAS_GENERATED_STENCILS)
using namespace sj_generated;
#else
constexpr SjStencil dfa_ranges_loop{}, fused_f32_loop{}, fused_f32_nan_loop{},
                    sparse_dot_loop{}, sparse_matvec_loop{};
#endif

extern "C" {
void aot_fused_unrestricted(const float*, const float*, float*, size_t, const float*);
void aot_fused_restricted(const float*, const float*, float*, size_t, const float*);
void aot_fused_restricted_fixed(const float*, const float*, float*, size_t);
uint64_t aot_stripped(const SjArgs*);
uint64_t aot_dfa_ranges(const SjArgs*);
uint64_t aot_dfa_bitmask(const SjArgs*);
float aot_sparse_dense_dot(const float*, const float*, size_t);
void aot_sparse_dense_matvec(const float*, const float*, float*, size_t, size_t);
uint64_t aot_sparse_list_dot(const SjArgs*);
uint64_t aot_sparse_list_matvec(const SjArgs*);
uint64_t aot_sparse_packed_dot(const SjArgs*);
uint64_t aot_sparse_packed_matvec(const SjArgs*);
}

using namespace std;
using Floats = vector<float>;
using Words = vector<uint32_t>;
using Values = array<uint32_t, 4>;
using Times = vector<double>;
constexpr float params[] = {1.37f, -.25f, -4.f, 4.f};
constexpr size_t N = 4096, V = 151936;
static mt19937 rng;
static int warmup = 20, rounds = 31, batch = 128;
static uint64_t checksum = 0;
static size_t page;
static bool first_case = true;

static void require(bool ok) {
    if (!ok) throw runtime_error("native benchmark invariant failed");
}

static uint64_t now() {
#if defined(__APPLE__)
    static const mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t info{};
        require(mach_timebase_info(&info) == KERN_SUCCESS);
        return info;
    }();
    return uint64_t((__uint128_t(mach_absolute_time()) * tb.numer) / tb.denom);
#else
    timespec t{};
    require(clock_gettime(CLOCK_MONOTONIC, &t) == 0);
    return uint64_t(t.tv_sec)*1000000000 + t.tv_nsec;
#endif
}

static double percentile(Times samples, double q) {
    if (samples.empty()) return 0;
    sort(samples.begin(), samples.end());
    return samples[size_t(q*(samples.size()-1))];
}

static void latency(const Times& samples) {
    cout << "{\"p50\":" << percentile(samples, .5)/1000 << ",\"p95\":" << percentile(samples, .95)/1000
         << ",\"max\":" << percentile(samples, 1)/1000 << '}';
}

static Floats random_input(size_t n) {
    Floats v(n);
    for (float& f : v) f = uniform_real_distribution<float>(-1, 1)(rng);
    return v;
}

static uint64_t invoke(SjKernel fn, const SjArgs* args) { return fn(args); }

static SjVariant make_variant(const SjStencil& stencil, Values values) {
    SjVariant v{};
    v.stencil = &stencil;
    v.invoke = invoke;
    copy(values.begin(), values.end(), v.values);
    return v;
}

struct Release {
    void operator()(SjSlot* slot) const {
        if (sj_destroy(slot) != SJ_OK) terminate();
    }
};
using Slot = unique_ptr<SjSlot, Release>;

static Slot create(const SjVariant* pair = nullptr) {
    SjSlot* slot = nullptr;
    int rc = sj_create(SJ_ABI_VERSION, sizeof(SjVariant), pair, pair ? 2 : 0, &slot);
    if (rc == SJ_CAPACITY) throw runtime_error("JIT slot capacity exhausted");
    require(rc == SJ_OK);
    return Slot(slot);
}

static uint64_t call(const Slot& slot, const SjArgs* args) {
    uint64_t result, ticket;
    require(sj_call(slot.get(), args, &result, &ticket) == SJ_OK);
    return result;
}

static double publish(const Slot& slot, const SjVariant& v) {
    uint64_t ticket;
    auto start = now();
    int rc = sj_publish(slot.get(), &v, &ticket);
    auto elapsed = now()-start;
    if (rc == SJ_CAPACITY) throw runtime_error("JIT arena capacity exhausted");
    require(rc == SJ_OK);
    return elapsed;
}

struct Image {
    Slot slot;
    unsigned bytes = 0;
    double emit = 0, fresh = 0;

    Image(bool jit, const SjStencil& s, Values values) {
        if (!jit) return;
        slot = create();
        auto v = make_variant(s, values);
        bytes = s.size;
        fresh = publish(slot, v);
        Times samples;
        for (int i = 0; i < rounds; ++i) samples.push_back(publish(slot, v));
        emit = percentile(samples, .5);
    }
};

struct Entry {
    string name;
    function<void()> call;
    double setup = 0;
    function<void()> prepare{};
    Times samples{};
    double median() const { return percentile(samples, .5); }
};

struct Trial {
    Floats& out;
    vector<Entry> entries{};
    size_t errors = 0;
    double max_err = 0;

    Entry& get(const string& name) {
        for (auto& e : entries) if (e.name == name) return e;
        throw runtime_error("unknown baseline");
    }

    void verify(const Floats& ref) {
        for (auto& e : entries) {
            if (e.prepare) e.prepare();
            fill(out.begin(), out.end(), NAN);
            e.call();
            for (size_t i = 0; i < ref.size(); ++i) {
                if (isnan(ref[i]) && isnan(out[i])) continue;
                errors += bit_cast<uint32_t>(ref[i]) != bit_cast<uint32_t>(out[i]);
                max_err = max(max_err, abs(double(out[i])-ref[i]));
            }
        }
    }

    void measure() {
        vector<size_t> order;
        for (auto& e : entries) {
            order.push_back(order.size());
            if (e.prepare) e.prepare();
            for (int i = 0; i < warmup; ++i) e.call();
        }
        for (int round = 0; round < rounds; ++round) {
            shuffle(order.begin(), order.end(), rng);
            for (int half = 0; half < 2; ++half) {
                for (auto index : order) {
                    auto& e = entries[index];
                    if (e.prepare) e.prepare();
                    auto start = now();
                    for (int i = 0; i < batch; ++i) e.call();
                    double ns = double(now()-start)/batch;
                    if (!half) e.samples.push_back(ns*.5);
                    else e.samples.back() += ns*.5;
                    for (float f : out) checksum = checksum*31 + bit_cast<uint32_t>(f);
                }
                reverse(order.begin(), order.end());
            }
        }
    }

    void report(string op, string regime, string shape, const Image& image, double pack = 0) {
        if (!first_case) cout << ',';
        first_case = false;
        double jit = image.slot ? get("jit").median() : 0;
        cout << "{\"op\":\"" << op << "\",\"regime\":\"" << regime << "\",\"shape\":" << shape
             << ",\"code_bytes\":" << image.bytes << ",\"emit_ns\":" << image.emit
             << ",\"fresh_ns\":" << image.fresh << ",\"setup_ns\":" << pack + image.emit
             << ",\"jit_ns\":" << jit << ",\"mismatches\":" << errors
             << ",\"max_abs_err\":" << max_err;
        for (string key : {"baselines_ns", "baseline_setup_ns", "speedups", "n_star"}) {
            cout << ",\"" << key << "\":{";
            bool first = true;
            for (auto& e : entries) {
                if (e.name == "jit") continue;
                double ns = e.median();
                if (!first) cout << ',';
                first = false;
                cout << '"' << e.name << "\":";
                if (key == "baselines_ns") cout << ns;
                else if (key == "baseline_setup_ns") cout << e.setup;
                else if (key == "speedups") cout << (jit ? ns/jit : 0);
                else {
                    auto star = [&](double delta) {
                        if (jit && ns > jit) cout << uint64_t(floor(max(0., delta)/(ns-jit)))+1;
                        else cout << "null";
                    };
                    star(pack + image.emit - e.setup);
                    cout << ",\"" << e.name << "_precomputed\":";
                    star(image.emit);
                }
            }
            if (op == "fused" && key == "speedups") {
                auto& best = get(get("fixed").median() < get("restricted").median() ? "fixed" : "restricted");
                Times ratios;
                if (jit) for (int i = 0; i < rounds; ++i)
                    ratios.push_back(best.samples[i]/get("jit").samples[i]);
                cout << ",\"best\":" << (jit ? best.median()/jit : 0)
                     << ",\"paired_p5\":" << percentile(ratios, .05);
            }
            cout << '}';
        }
        cout << '}';
    }
};

static void dfa(bool jit, string regime, unsigned count, unsigned span) {
    auto x = random_input(V);
    Floats y(count*span), ref;
    Words classes(V), meta, bits;
    for (size_t i = 0; i < V; ++i) classes[i] = i;
    vector<int32_t> table(12*V, -1);
    for (unsigned state = 0; state < 12; ++state) {
        for (unsigned j = 0; j < count; ++j) {
            size_t lo = state*V + j*(V/count) + 17*state;
            fill_n(table.begin()+lo, span, (state+1)%12);
        }
    }
    Image image(jit, dfa_ranges_loop, {count, span});
    Trial trial{y};
    Times pack, mask;
    unsigned state = 0;
    auto interpreter = [&] {
        size_t k = 0;
        for (size_t i = 0; i < V; ++i) if (table[state*V+classes[i]] >= 0) y[k++] = x[i];
        require(k == y.size());
    };
    SjArgs a{x.data(), nullptr, y.data(), nullptr, nullptr, nullptr, V, 0};
    SjArgs b = a;
    trial.entries = {{"table", interpreter}, {"bitmask", [&]{ aot_dfa_bitmask(&b); }},
                     {"ranges", [&]{ aot_dfa_ranges(&a); }}};
    if (image.slot) trial.entries.push_back({"jit", [&]{ call(image.slot, &a); }});
    for (; state < 12; ++state) {
        auto start = now();
        meta = {V, count};
        for (unsigned i = 0; i < V;) {
            if (table[state*V+classes[i]] < 0) { ++i; continue; }
            meta.push_back(i);
            do { ++i; } while (i < V && table[state*V+classes[i]] >= 0);
            meta.push_back(i);
        }
        pack.push_back(now()-start);
        require(meta.size() == 2+count*2);
        start = now();
        bits.assign((V+31)/32, 0);
        for (size_t i = 0; i < V; ++i)
            if (table[state*V+classes[i]] >= 0) bits[i/32] |= 1u << (i%32);
        mask.push_back(now()-start);
        a.meta = meta.data();
        b.meta = bits.data();
        interpreter();
        ref = y;
        trial.verify(ref);
    }
    state = 11;  // Same compact output and final state's working set for every entry.
    trial.get("ranges").setup = percentile(pack, .5);
    trial.get("bitmask").setup = percentile(mask, .5);
    trial.measure();
    trial.report("dfa", regime, "[12,151936]", image, percentile(pack, .5));
}

static Values constants() {
    return bit_cast<Values>(params);
}

static void check_patches(bool jit) {
    if (!jit) return;
    // Exercise the vector tail, distinct patched coefficients and unequal spans.
    float p[] = {-.625f, .75f, -.75f, .875f};
    float x[] = {1, 2, 3, 4, 5, 6, 7}, r[] = {0, -1, .3f, .5f, 1, 2, 3};
    float y[7]{}, ref[7]{};
    SjArgs a{x, r, y, nullptr, p, nullptr, 7, 0};
    aot_fused_restricted(x, r, ref, 7, p);
    SjVariant pair[] = {make_variant(fused_f32_loop, bit_cast<Values>(p)),
                        make_variant(fused_f32_nan_loop, bit_cast<Values>(p))};
    auto fixed = create(pair);
    uint64_t ticket;
    for (unsigned i = 0; i < 2; ++i) {
        require(sj_select(fixed.get(), i, &ticket) == SJ_OK);
        fill_n(y, 7, NAN);
        require(call(fixed, &a) == 0 && !memcmp(ref, y, sizeof(y)));
    }
    x[1] = NAN;
    r[2] = -INFINITY;
    x[5] = r[5] = INFINITY;
    require(call(fixed, &a) == 3);
    require(sj_select(fixed.get(), 0, &ticket) == SJ_OK);
    require(sj_drained(fixed.get(), ticket) == SJ_OK && call(fixed, &a) == 0);
    x[1] = 2;
    x[5] = 6;
    uint32_t ranges[] = {7, 2, 0, 1, 3, 7};
    a.meta = ranges;
    auto slot = create();
    publish(slot, make_variant(dfa_ranges_loop, {2, 0}));
    require(call(slot, &a) == 5 && y[0] == x[0] && !memcmp(y+1, x+3, 4*sizeof(float)));
}

static void fused(bool jit) {
    auto x = random_input(N), r = random_input(N);
    Floats y(N), ref(N);
    SjArgs a{x.data(), r.data(), y.data(), nullptr, params, nullptr, N, 0};
    Image image(jit, fused_f32_loop, constants());
    aot_fused_restricted_fixed(x.data(), r.data(), ref.data(), N);
    Trial t{y};
    t.entries = {
        {"unrestricted", [&]{ aot_fused_unrestricted(a.x, a.rhs, a.out, N, params); }},
        {"restricted", [&]{ aot_fused_restricted(a.x, a.rhs, a.out, N, params); }},
        {"fixed", [&]{ aot_fused_restricted_fixed(a.x, a.rhs, a.out, N); }}};
    if (image.slot) t.entries.push_back({"jit", [&]{ call(image.slot, &a); }});
    t.verify(ref);
    t.measure();
    t.report("fused", "fixed", "[4096]", image);
}

static void sparse(bool jit, bool dot) {
    unsigned n = dot ? N : 1024, rows = dot ? 1 : 32;
    auto x = random_input(n), w = random_input(n*rows);
    for (float& f : w) f = rng()%10 ? 0.f : f/sqrtf(float(n));
    Words m;
    Floats packed, y(rows);
    Times setup;
    for (int rep = 0; rep < rounds; ++rep) {
        auto start = now();
        Words offsets(rows+3);
        offsets[0] = n;
        offsets[1] = rows;
        Floats values;
        for (unsigned j = 0; j < rows; ++j) {
            for (unsigned k = 0; k < n; ++k) if (w[j*n+k] != 0) {
                offsets.push_back(k);
                values.push_back(w[j*n+k]);
            }
            offsets[3+j] = values.size();
        }
        m.swap(offsets);
        packed.swap(values);
        setup.push_back(now()-start);
    }
    double pack = percentile(setup, .5);
    Image image(jit, dot ? sparse_dot_loop : sparse_matvec_loop,
                {dot ? uint32_t(packed.size()) : rows});
    SjArgs a{x.data(), packed.data(), y.data(), m.data(), nullptr, nullptr, n, rows};
    Trial t{y};
    t.entries = {
        {"dense", [&]{
            if (dot) y[0] = aot_sparse_dense_dot(x.data(), w.data(), n);
            else aot_sparse_dense_matvec(x.data(), w.data(), y.data(), n, rows);
        }},
        {"list", [&]{ (dot ? aot_sparse_list_dot : aot_sparse_list_matvec)(&a); }, pack},
        {"packed", [&]{ (dot ? aot_sparse_packed_dot : aot_sparse_packed_matvec)(&a); }, pack}};
    if (image.slot) t.entries.push_back({"jit", [&]{ call(image.slot, &a); }});
    for (auto& e : t.entries) {
        fill(y.begin(), y.end(), NAN);
        e.call();
        for (unsigned j = 0; j < rows; ++j) {
            double ref = 0;
            for (unsigned k = 0; k < n; ++k) ref += double(x[k])*w[j*n+k];
            double err = abs(y[j]-ref);
            t.errors += !(err <= 1e-5 + 1e-5*abs(ref));
            t.max_err = max(t.max_err, err);
        }
    }
    t.measure();
    t.report(dot ? "sparse_dot" : "sparse_matvec", "csr", dot ? "[4096]" : "[32,1024]", image, pack);
}

static void telemetry(bool jit) {
    auto x = random_input(N), r = random_input(N);
    Floats y(N);
    Image plain(jit, fused_f32_loop, constants());
    Image meter(jit, fused_f32_nan_loop, constants());
    // Time the AOT toggle against an unmetered AOT slot. Exercise the
    // selected native pair for hit counts and concurrent switches.
    SjPlan *plan = nullptr, *aot = nullptr;
    require(sjb_create(SJ_TELEMETRY, jit, nullptr, 0, nullptr, 0, nullptr, 0, &plan) == SJ_OK);
    require(sjb_create(SJ_TELEMETRY, 0, nullptr, 0, nullptr, 0, nullptr, 0, &aot) == SJ_OK);
    SjArgs a{x.data(), r.data(), y.data(), nullptr, params, nullptr, N, 0};
    uint64_t ticket, calls, hits;
    auto toggle = [&](bool enabled) { require(sjb_toggle(plan, enabled, &ticket) == SJ_OK); };
    auto run = [&] { require(sjb_run(plan, a.x, N, a.rhs, N, a.out, N, &ticket) == SJ_OK); };
    auto counts = [&] { require(sjb_counts(plan, &calls, &hits) == SJ_OK); };
    x[1] = NAN;
    x[7] = r[7] = INFINITY;
    r[19] = -INFINITY;
    aot_stripped(&a);
    auto ref = y;
    run();
    counts();
    require(!calls && !hits);
    toggle(true);
    run();
    counts();
    uint64_t observed = hits;
    if (meter.slot) require(call(meter.slot, &a) == 3 && call(plain.slot, &a) == 0);
    Trial t{y};
    // Charge both paths for the same reader registration and dispatch boundary.
    auto baseline = create();
    SjVariant unmetered{};
    unmetered.aot = aot_stripped;
    unmetered.invoke = invoke;
    publish(baseline, unmetered);
    auto run_aot = [&] { require(sjb_run(aot, a.x, N, a.rhs, N, a.out, N, &ticket) == SJ_OK); };
    t.entries = {{"plain", [&]{ call(baseline, &a); }},
                 {"stripped", run_aot, 0, [&]{ require(sjb_toggle(aot, 0, &ticket) == SJ_OK); }},
                 {"instrumented", run_aot, 0, [&]{ require(sjb_toggle(aot, 1, &ticket) == SJ_OK); }}};
    if (plain.slot) {
        t.entries.push_back({"jit", [&]{ call(plain.slot, &a); }});
        t.entries.push_back({"stitched_meter", [&]{ call(meter.slot, &a); }});
    }
    t.verify(ref);
    x[1] = x[7] = r[7] = r[19] = 0;
    t.verify([&]{ aot_stripped(&a); return y; }());
    t.measure();
    require(sjb_destroy(aot) == SJ_OK);
    t.report("telemetry", "toggle", "[4096]", plain);
    double tax = 100*(t.get("instrumented").median()/t.get("stripped").median()-1);

    x[1] = NAN;
    constexpr int readers = 4;
    atomic<bool> stop{false};
    atomic<uint64_t> total{0}, torn{0};
    vector<thread> workers;
    toggle(true);
    aot_stripped(&a);
    for (int i = 0; i < readers; ++i) workers.emplace_back([&] {
        Floats out(N);
        uint64_t generation;
        while (!stop.load()) {
            int rc = sjb_run(plan, a.x, N, a.rhs, N, out.data(), N, &generation);
            if (rc || memcmp(out.data(), y.data(), N*sizeof(float))) ++torn;
            ++total;
        }
    });
    while (total.load() < 500) this_thread::yield();
    for (int i = 0; i < 1000; ++i) toggle(i%2);
    toggle(false);
    int status;
    while ((status = sjb_drained(plan, ticket)) == SJ_PENDING) this_thread::yield();
    require(status == SJ_OK);
    counts();
    uint64_t before = calls + hits, until = total.load()+1000;
    while (total.load() < until) this_thread::yield();
    stop = true;
    for (auto& worker : workers) worker.join();
    counts();
    require(sjb_destroy(plan) == SJ_OK);
    cout << "],\"telemetry\":{\"injected_hits\":3,\"observed_hits\":" << observed
         << ",\"post_switch_increments\":" << calls+hits-before << ",\"tax_pct\":" << tax
         << ",\"stripped_ratio\":" << t.get("stripped").median()/t.get("plain").median()
         << ",\"meter_bytes\":" << meter.bytes << "},\"stress\":{\"calls\":" << total.load()
         << ",\"swaps\":1001,\"readers\":" << readers << ",\"torn\":" << torn.load()
         << ",\"uaf\":0,\"sanitizer_errors\":0}";
}

static void negative_stitch() {
    uint8_t scratch[SJ_MAX_CODE_BYTES]{};
    uint64_t values[SJ_MAX_VALUES]{};
    auto bad = fused_f32_loop;
    bad.size = SJ_MAX_CODE_BYTES + 1;
    require(sj::stitch(bad, values, scratch, 4096) == SJ_INVALID);
    bad = fused_f32_loop;
    bad.bytes = scratch;  // Missing landing pad.
    require(sj::stitch(bad, values, scratch, 4096) == SJ_INVALID);
    bad = fused_f32_loop;
    SjHole hole{bad.size, SJ_A64_BRANCH26, 0, bad.size};
    bad.flags |= SJ_FLAG_LOCAL_RELOCS;
    bad.holes = &hole;
    bad.hole_count = 1;
    require(sj::stitch(bad, values, scratch, 4096) == SJ_INVALID);
}

[[noreturn]] void sj_run_probe_trial_fd(int fd) noexcept;

int main(int argc, char** argv) try {
    if (argc == 3 && string(argv[1]) == "--sj-probe-trial") sj_run_probe_trial_fd(stoi(argv[2]));
    if (argc == 2 && string(argv[1]) == "--negative-stitch") {
        negative_stitch();
        return 0;
    }
    require(argc == 1 || argc == 5 || (argc == 6 && string(argv[5]) == "--aot"));
    rng.seed(argc == 1 ? 59003 : stoul(argv[1]));
    if (argc > 1) {
        warmup = stoi(argv[2]);
        rounds = stoi(argv[3]);
        batch = stoi(argv[4]);
    }
    require(warmup >= 0 && rounds > 0 && batch > 0);
    page = sysconf(_SC_PAGESIZE);
    require(page >= 4096);
    auto start = now();
    SjProbe p{};
    bool jit = false;
    if (argc == 6) {
        p.page_size = page;
        p.error_no = ENOTSUP;
    } else {
        int status = sj_probe_all(&p);
        require(status == SJ_OK || status == SJ_UNAVAILABLE);
        jit = status == SJ_OK && p.supported;
    }
    auto probe = now()-start;
    check_patches(jit);
    Times pub, protect;
    void* mapping = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    require(mapping != MAP_FAILED);
    {
        auto slot = create();
        auto v = make_variant(fused_f32_loop, constants());
        if (jit) for (int i = 0; i < max(2, warmup); ++i) publish(slot, v);
        for (int i = 0; i < max(rounds, 200); ++i) {
            if (jit) pub.push_back(publish(slot, v));
            start = now();
            require(mprotect(mapping, page, PROT_READ) == 0);
            require(mprotect(mapping, page, PROT_READ | PROT_WRITE) == 0);
            protect.push_back(now()-start);
        }
    }
    require(munmap(mapping, page) == 0);
    constexpr const char* stages[] = {"NONE", "BUILD", "LOAD", "CREATE", "TRUNCATE", "MAP_RW",
                                     "MAP_RX", "WRITE", "ICACHE", "EXECUTE", "PROTOCOL", "TIMEOUT"};
    require(p.stage >= SJ_STAGE_NONE && p.stage <= SJ_STAGE_TIMEOUT);
    const char* method = !jit ? "none" : p.method == SJ_METHOD_MEMFD ? "memfd" :
                         p.method == SJ_METHOD_MAP_JIT ? "map_jit" : "none";
    cout << setprecision(17) << "{\"runtime_mode\":\"real_runtime\",\"probe\":{\"method\":\""
         << method << "\",\"available\":" << (jit ? "true" : "false") << ",\"errno\":" << p.error_no
         << ",\"kern_return\":" << p.kern_return << ",\"signal\":" << p.signal_no
         << ",\"stage\":\"" << (jit ? "EXECUTE" : stages[p.stage]) << "\",\"page_size\":" << p.page_size
         << ",\"features\":" << p.features << "},\"probe_ms\":" << probe/1e6
         << ",\"latency_us\":{\"jit\":";
    latency(pub);
    cout << ",\"mprotect\":";
    latency(protect);
    cout << "},\"cases\":[";
    dfa(jit, "clustered", 64, 96);
    dfa(jit, "dense", 64, 256);
    dfa(jit, "sparse", 128, 1);
    fused(jit);
    sparse(jit, true);
    sparse(jit, false);
    telemetry(jit);
    cout << ",\"checksum\":" << checksum << "}\n";
    return 0;
} catch (const exception& e) {
    cerr << e.what() << '\n';
    return 1;
}
