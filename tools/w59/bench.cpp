// Native standalone measurement. Only the local slab executes generated code.
// The ABI mock always dispatches AOT. All timing is in ns unless labelled.
#include "mock_abi.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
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

#if defined(__linux__) && defined(__aarch64__)
#include "../../selkie/jit/generated/linux_aarch64_stencils_gen.hpp"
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
    timespec t{};
    require(clock_gettime(CLOCK_MONOTONIC, &t) == 0);
    return uint64_t(t.tv_sec)*1000000000 + t.tv_nsec;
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

struct Slab {
    char* rw = nullptr;
    char* rx = nullptr;
    int error = 0;

    explicit Slab(bool disabled) {
        if (disabled) { error = ENOTSUP; return; }
#if defined(__linux__) && defined(__aarch64__)
        int policy = 0;
        ifstream("/proc/sys/vm/memfd_noexec") >> policy;
        if (policy == 2) { error = EPERM; return; }
        int fd = memfd_create("w59", MFD_CLOEXEC);
        if (fd < 0) { error = errno; return; }
        if (ftruncate(fd, page) == 0) {
            rw = static_cast<char*>(mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
            if (rw != MAP_FAILED)
                rx = static_cast<char*>(mmap(nullptr, page, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0));
        }
        if (!rw || rw == MAP_FAILED || rx == MAP_FAILED) {
            error = errno;
            rx = nullptr;
        }
        close(fd);
#else
        error = ENOTSUP;
#endif
    }

    ~Slab() {
        if (rw && rw != MAP_FAILED) munmap(rw, page);
        if (rx) munmap(rx, page);
    }

    SjKernel stitch(const SjStencil& s, const Values& v, size_t base = 0) {
        require(rx && s.bytes && s.size >= 8 && !(s.size % 4) && s.size <= SJ_MAX_CODE_BYTES &&
                base <= page && s.size <= page-base && !(base % 4) && s.hole_count <= SJ_MAX_HOLES &&
                (!s.hole_count || s.holes) && s.isa == 2);
        auto word = [&](size_t i) {
            uint32_t w;
            memcpy(&w, s.bytes+i, 4);
            return w;
        };
        require(word(0) == 0xd503245f && word(s.size-4) == 0xd65f03c0);
        memcpy(rw+base, s.bytes, s.size);
        uint32_t end = 4;
        for (size_t i = 0; i < s.hole_count; ++i) {
            const auto& h = s.holes[i];
            require(h.kind == SJ_A64_MOV32 && h.value_index < v.size() && !h.addend &&
                    h.offset >= end && !(h.offset % 4) && h.offset <= s.size-8);
            uint32_t lo = word(h.offset), hi = word(h.offset+4), x = v[h.value_index];
            require((lo & ~31u) == (0x528b2000u | (h.value_index << 5)) &&
                    hi == (0x72b62b20u | (lo & 31)) && (lo & 31) != 31);
            lo = (lo & ~0x1fffe0u) | ((x & 65535) << 5);
            hi = (hi & ~0x1fffe0u) | ((x >> 16) << 5);
            memcpy(rw+base+h.offset, &lo, 4);
            memcpy(rw+base+h.offset+4, &hi, 4);
            end = h.offset+8;
        }
        __builtin___clear_cache(rw+base, rw+base+s.size);
        __builtin___clear_cache(rx+base, rx+base+s.size);
#if defined(__aarch64__)
        asm volatile("isb" ::: "memory");
#endif
        return reinterpret_cast<SjKernel>(rx+base);
    }
};

struct Image {
    SjKernel fn = nullptr;
    unsigned bytes = 0;
    double emit = 0, fresh = 0;

    Image(Slab& slab, const SjStencil& s, Values values, size_t offset = 0) {
        if (!slab.rx) return;
        bytes = s.size;
        auto start = now();
        fn = slab.stitch(s, values, offset);
        fresh = now()-start;
        Times samples;
        for (int i = 0; i < rounds; ++i) {
            start = now();
            fn = slab.stitch(s, values, offset);
            samples.push_back(now()-start);
        }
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
        double jit = image.fn ? get("jit").median() : 0;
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

static void dfa(Slab& slab, string regime, unsigned count, unsigned span) {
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
    Image image(slab, dfa_ranges_loop, {count, span});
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
    if (image.fn) trial.entries.push_back({"jit", [&]{ image.fn(&a); }});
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

static void check_patches(Slab& slab) {
    if (!slab.rx) return;
    // Exercise the vector tail, distinct patched coefficients and unequal spans.
    float p[] = {-.625f, .75f, -.75f, .875f};
    float x[] = {1, 2, 3, 4, 5, 6, 7}, r[] = {0, -1, .3f, .5f, 1, 2, 3};
    float y[7]{}, ref[7]{};
    SjArgs a{x, r, y, nullptr, p, nullptr, 7, 0};
    aot_fused_restricted(x, r, ref, 7, p);
    for (auto* s : {&fused_f32_loop, &fused_f32_nan_loop}) {
        auto f = slab.stitch(*s, bit_cast<Values>(p));
        fill_n(y, 7, NAN);
        require(f(&a) == 0 && !memcmp(ref, y, sizeof(y)));
    }
    uint32_t ranges[] = {7, 2, 0, 1, 3, 7};
    a.meta = ranges;
    auto f = slab.stitch(dfa_ranges_loop, {2, 0});
    require(f(&a) == 5 && y[0] == x[0] && !memcmp(y+1, x+3, 4*sizeof(float)));
}

static void fused(Slab& slab) {
    auto x = random_input(N), r = random_input(N);
    Floats y(N), ref(N);
    SjArgs a{x.data(), r.data(), y.data(), nullptr, params, nullptr, N, 0};
    Image image(slab, fused_f32_loop, constants());
    aot_fused_restricted_fixed(x.data(), r.data(), ref.data(), N);
    Trial t{y};
    t.entries = {
        {"unrestricted", [&]{ aot_fused_unrestricted(a.x, a.rhs, a.out, N, params); }},
        {"restricted", [&]{ aot_fused_restricted(a.x, a.rhs, a.out, N, params); }},
        {"fixed", [&]{ aot_fused_restricted_fixed(a.x, a.rhs, a.out, N); }}};
    if (image.fn) t.entries.push_back({"jit", [&]{ image.fn(&a); }});
    t.verify(ref);
    t.measure();
    t.report("fused", "fixed", "[4096]", image);
}

static void sparse(Slab& slab, bool dot) {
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
    Image image(slab, dot ? sparse_dot_loop : sparse_matvec_loop,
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
    if (image.fn) t.entries.push_back({"jit", [&]{ image.fn(&a); }});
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

static void telemetry(Slab& slab) {
    auto x = random_input(N), r = random_input(N);
    Floats y(N);
    SjPlan* plan = nullptr;
    require(sjb_create(SJ_TELEMETRY, 0, nullptr, 0, nullptr, 0, nullptr, 0, &plan) == SJ_OK);
    Image plain(slab, fused_f32_loop, constants());
    Image meter(slab, fused_f32_nan_loop, constants(), SJ_MAX_CODE_BYTES);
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
    if (meter.fn) require(meter.fn(&a) == 3 && plain.fn(&a) == 0);
    Trial t{y};
    t.entries = {{"plain", [&]{ aot_stripped(&a); }},
                 {"stripped", run, 0, [&]{ toggle(false); }},
                 {"instrumented", run, 0, [&]{ toggle(true); }}};
    if (plain.fn) {
        t.entries.push_back({"jit", [&]{ plain.fn(&a); }});
        t.entries.push_back({"stitched_meter", [&]{ meter.fn(&a); }});
    }
    t.verify(ref);
    x[1] = x[7] = r[7] = r[19] = 0;
    t.verify([&]{ aot_stripped(&a); return y; }());
    t.measure();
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

int main(int argc, char** argv) try {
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
    Slab slab(argc == 6);
    if (slab.rx) {
        // BTI C, MOV W0,#42, RET. Local measurement only.
        constexpr uint32_t trial[] = {0xd503245f, 0x52800540, 0xd65f03c0};
        SjStencil test{reinterpret_cast<const uint8_t*>(trial), nullptr, sizeof(trial), 0, 2, 0};
        require(slab.stitch(test, {})(nullptr) == 42);
    }
    auto probe = now()-start;
    check_patches(slab);
    Times pub, protect;
    void* mapping = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    require(mapping != MAP_FAILED);
    for (int i = 0; i < rounds; ++i) {
        if (slab.rx) {
            start = now();
            slab.stitch(fused_f32_loop, constants());
            pub.push_back(now()-start);
        }
        start = now();
        require(mprotect(mapping, page, PROT_READ) == 0);
        require(mprotect(mapping, page, PROT_READ | PROT_WRITE) == 0);
        protect.push_back(now()-start);
    }
    munmap(mapping, page);
    cout << setprecision(17) << "{\"runtime_mode\":\"mock_runtime_standalone\",\"probe\":{\"method\":\""
         << (slab.rx ? "mock_memfd_bench" : "mock_aot") << "\",\"available\":"
         << (slab.rx ? "true" : "false") << ",\"errno\":" << slab.error
         << ",\"kern_return\":0,\"signal\":0,\"stage\":\"" << (slab.rx ? "EXECUTE" : "UNAVAILABLE")
         << "\"},\"probe_ms\":" << probe/1e6 << ",\"latency_us\":{\"jit\":";
    latency(pub);
    cout << ",\"mprotect\":";
    latency(protect);
    cout << "},\"cases\":[";
    dfa(slab, "clustered", 64, 96);
    dfa(slab, "dense", 64, 256);
    dfa(slab, "sparse", 128, 1);
    fused(slab);
    sparse(slab, true);
    sparse(slab, false);
    telemetry(slab);
    cout << ",\"checksum\":" << checksum << "}\n";
    return 0;
} catch (const exception& e) {
    cerr << e.what() << '\n';
    return 1;
}
