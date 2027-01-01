#include "cpu58_plans.h"
#include <chrono>
#include <cmath>

#ifdef SELKIE_CPU58_PLANS
#include "w69b_stream.h"
namespace selkie::cpu58 {
float run_sparse_stream_dot(const float* x, const float* w, const uint8_t* mask,
                            size_t n, bool nt) {
    float sum = 0;
    size_t i = 0;
    if (nt && n >= 1024 && aligned69(w)) {
        for (; i+4 <= n; i+=4) {
            float values[4];
            auto v = load69(w+i,true);
            std::memcpy(values,&v,16);
            for (unsigned j=0; j<4; ++j)
                if (mask[i+j]) sum = std::fma(x[i+j],values[j],sum);
        }
        publish69(true);
    }
    for (; i<n; ++i) if (mask[i]) sum = std::fma(x[i],w[i],sum);
    return sum;
}
} // namespace selkie::cpu58
#endif

namespace selkie::cpu58 {
int size_sparse(const CpuCall& c, PlanHeader58& h) noexcept {
    auto m = h.p[0], n = h.p[1], k = h.p[2];
    const bool kn = c.flags & C58_KN, block = c.flags & C58_BLOCK16, q = c.flags & C58_Q4;
    if (!m || !n || !k || (kn && block) || h.p[3] != (q ? 64 : 0) ||
        !shape(c.in[0], C58_F32, {m, k}) || !shape(c.out[0], C58_F32, {m, n}))
        return C58_EINVAL;
    auto major = kn ? k : n, minor = kn ? n : k;
    if (!shape(c.in[1], q ? C58_U8 : C58_BF16, {major, q ? ceil_div(minor, 2) : minor}))
        return C58_EINVAL;
    for (unsigned i = 3; i < c.nin; ++i)
        if (!shape(c.in[i], C58_F32, {kn ? ceil_div(k, 64) : n, kn ? n : ceil_div(k, 64)}))
            return C58_EINVAL;

    const auto& mask = c.in[2];
    const auto units = block ? ceil_div(k, 16) : k;
    if (mask.dtype != C58_U8) return C58_EINVAL;
    if (!kn && !block && !(c.flags & C58_FORCE_DENSE)) return C58_EFALLBACK;
    // Exact activation shape takes precedence if M happens to equal N.
    if (!shape(mask, C58_U8, {m, units})) {
        if (shape(mask, C58_U8, {m, n, k}) || shape(mask, C58_U8, {n, k}) ||
            shape(mask, C58_U8, {k, n})) return C58_EFALLBACK;
        return C58_EINVAL;
    }
    // M rows of [count, ascending unit indices...], then one union bitmap byte/unit.
    uint64_t slots;
    if (!add(mask.bytes, m, slots) || !mul(slots, sizeof(uint64_t), slots) ||
        !add(slots, units, h.work_bytes)) return C58_EOVERFLOW;
    return C58_OK;
}

namespace {
struct Linear {
    const CpuCall& c;
    const PlanHeader58& h;
    uint64_t units, width;
    const uint64_t* rows;

    template<bool KN, bool Q4>
    float weight(uint64_t n, uint64_t k) const noexcept {
        uint64_t major = KN ? k : n, minor = KN ? n : k;
        uint64_t stride = KN ? h.p[1] : h.p[2];
        if constexpr (!Q4)
            return widen(static_cast<const uint16_t*>(c.in[1].data)[major * stride + minor]);
        const auto packed = static_cast<const uint8_t*>(c.in[1].data);
        unsigned code = (packed[major * ceil_div(stride, 2) + minor / 2] >> (4 * (minor % 2))) & 15;
        uint64_t z = KN ? k / 64 * h.p[1] + n : n * ceil_div(h.p[2], 64) + k / 64;
        float scale = static_cast<const float*>(c.in[3].data)[z];
        float bias = c.nin == 5 ? static_cast<const float*>(c.in[4].data)[z] : 0.f;
        return float(code) * scale + bias;
    }
};

template<bool KN, bool Q4>
void linear(void* ctx, int id, int workers) noexcept {
    const auto& a = *static_cast<Linear*>(ctx);
    auto m = a.h.p[0], n = a.h.p[1], k = a.h.p[2];
    const auto end = split(n, id + 1, workers);
    const bool sparse = a.h.mode;
    // KN traverses contiguous output stripes. NK walks each weight row in order.
    constexpr uint64_t stripe = KN ? 32 : 1;
    for (uint64_t r = 0; r < m; ++r) {
        auto x = static_cast<const float*>(a.c.in[0].data) + r * k;
        auto y = static_cast<float*>(a.c.out[0].data) + r * n;
        auto mask = static_cast<const uint8_t*>(a.c.in[2].data) + r * a.units;
        auto row = a.rows + r * (a.units + 1);
        const auto count = sparse ? row[0] : a.units;
        for (uint64_t col = split(n, id, workers); col < end; col += stripe) {
            const auto cols = std::min(stripe, end - col);
            float total[stripe]{};
            uint64_t pos = 0;
            for (uint64_t start = 0; start < k; start += 256) {
                float acc[stripe]{};
                const auto stop = std::min(k, start + 256);
                while (pos < count) {
                    uint64_t unit = sparse ? row[pos + 1] : pos;
                    uint64_t first = unit * a.width;
                    if (first >= stop) break;
                    ++pos;
                    if (!sparse && !mask[unit]) continue;
                    for (uint64_t i = first; i < std::min(first + a.width, stop); ++i)
                        for (uint64_t j = 0; j < cols; ++j)
                            acc[j] = std::fma(x[i], a.weight<KN, Q4>(col + j, i), acc[j]);
                }
                // Even a fully skipped tile has an ordered partial drain.
                for (uint64_t j = 0; j < cols; ++j) total[j] += acc[j];
            }
            std::copy_n(total, cols, y + col);
        }
    }
}

void select(PlanHeader58& h) noexcept {
    const auto before = h.mode;
    h.ratio = h.dense_est_ns / h.sparse_est_ns;
    // At the calibrated crossing the common rolling cost cancels exactly.
    // Avoid flicker between adjacent doubles when the estimates round separately.
    if ((h.flags & C58_BLOCK16) && h.sync_ns == 0 &&
        h.last_row_density == h.threshold && std::isfinite(h.ratio)) h.ratio = 1.10;
    if ((h.flags & C58_FORCE_DENSE) || !(h.dense_est_ns > 0 && h.sparse_est_ns > 0) ||
        !std::isfinite(h.ratio) || !std::isfinite(h.sparse_est_ns)) {
        h.mode = h.streak = 0;
    } else if (h.mode) {
        if (h.ratio < 1.03) h.mode = h.streak = 0;
    } else if (h.ratio >= 1.10) {
        if (++h.streak == 3) h.mode = 1;
    } else {
        h.streak = 0;
    }
    h.switch_count += before != h.mode;
    h.used_sparse = h.mode;
}
} // namespace

int run_sparse(const CpuHost& host, const CpuCall& c, PlanHeader58& h, void* work) noexcept {
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    const auto workers = team(host);
    const bool kn = h.flags & C58_KN, q = h.flags & C58_Q4;
    const auto profile = host.profile;
    const uint32_t locality = !profile ? C58_LOCAL :
        (workers > profile->fast_cap ? C58_WIDE : C58_CLUSTER);
    if (h.workers != workers || h.locality_class != locality) {
        h.mode = h.streak = 0;
        h.ns_per_unit = q ? 1.5 : 1.;
        h.locality_class = locality;
    }
    h.sync_ns = profile ? profile->sync_ns[workers] : 0.;
    const uint64_t m = h.p[0], n = h.p[1], k = h.p[2], units = c.in[2].dim[1];
    auto rows = static_cast<uint64_t*>(work);
    auto seen = reinterpret_cast<uint8_t*>(rows + m * (units + 1));
    std::memset(seen, 0, units);
    const auto support = static_cast<const uint8_t*>(c.in[2].data);
    uint64_t active = 0, distinct = 0;
    for (uint64_t r = 0; r < m; ++r) {
        auto row = rows + r * (units + 1);
        row[0] = 0;
        for (uint64_t i = 0; i < units; ++i) {
            if (!support[r * units + i]) continue;
            row[++row[0]] = i;
            if (!seen[i]) {
                seen[i] = 1;
                ++distinct;
            }
        }
        active += row[0];
    }
    h.last_active_blocks = active;
    h.last_row_density = double(active) / c.in[2].bytes;
    h.last_union_density = double(distinct) / units;
    const double dense = double(m) * k * n / std::min<uint64_t>(workers, n);
    double sparse;
    if (kn) {
        // Scan + offset stores are serial. Contiguous channel traffic is
        // amortized across rows sharing a channel, less so across clusters.
        const double scan = double(m) * k * .20 + active * .35;
        const double traffic = h.last_union_density * k * double(n) /
                               workers * (locality == C58_WIDE ? .35 : .20);
        sparse = scan + traffic + dense * h.last_row_density;
    } else {
        // Fit the 1.10 entry point at the Stage-1 batch density, with
        // a fixed scan cost even for empty rows.
        const auto batch = std::min<uint64_t>(m, 4) - 1;
        h.threshold = (q ? 264 - 13 * batch : 150 - 25 * batch) / 300.;
        sparse = dense * (.05 + .95 * h.last_row_density / h.threshold) / 1.10;
    }
    h.dense_est_ns = dense * h.ns_per_unit + h.sync_ns;
    h.sparse_est_ns = sparse * h.ns_per_unit + h.sync_ns;
    select(h);
    Linear a{c, h, units, h.flags & C58_BLOCK16 ? 16u : 1u, rows};
    CpuTask fn = kn ? (q ? linear<true, true> : linear<true, false>)
                    : (q ? linear<false, true> : linear<false, false>);
    if (int rc = dispatch(host, fn, &a)) return rc;
    const double elapsed = std::chrono::duration<double, std::nano>(Clock::now() - begin).count();
    const double sample = (elapsed - h.sync_ns) / (h.mode ? sparse : dense);
    if (sample > 0 && std::isfinite(sample)) h.ns_per_unit = .875 * h.ns_per_unit + .125 * sample;
    return C58_OK;
}
} // namespace selkie::cpu58
