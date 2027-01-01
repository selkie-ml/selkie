#define CPU58_PICK_API CPU58_API
#include "cpu58_abi.h"
#include <algorithm>
#include <cmath>

namespace {
bool valid(double x) noexcept { return std::isfinite(x) && x >= 0; }

bool score(const CpuIsaProfile& p, const CpuCandidate& c, double& cost) noexcept {
    if ((c.ops && !(valid(c.ops_ns) && c.ops_ns > 0)) ||
        (c.traffic && !(valid(c.bytes_ns) && c.bytes_ns > 0)) ||
        !valid(c.fixed_ns) || !valid(c.epi_ns) || !valid(c.pairs) || !valid(c.zeros) ||
        (c.pairs && !valid(p.pair_ns)) || (c.zeros && !valid(p.zero_ns))) return false;

    const double sync = c.workers == 1 ? 0 : p.sync_ns[c.workers];
    if (!valid(sync)) return false;
    const double cross = c.regime == C58_WIDE && p.fast_cap && c.workers > p.fast_cap &&
                         valid(p.cross_ns) ? p.cross_ns : 0;
    const double compute = c.ops ? double(c.ops) / c.ops_ns : 0;
    const double memory = c.traffic ? double(c.traffic) / c.bytes_ns : 0;
    cost = std::max(compute, memory) + c.fixed_ns + c.epi_ns +
           (c.pairs ? c.pairs * p.pair_ns : 0) + (c.zeros ? c.zeros * p.zero_ns : 0) +
           sync + cross;
    return valid(cost);
}
}

extern "C" CPU58_API int32_t cpu58_pick(const CpuIsaProfile* p, const CpuCandidate* candidates,
                              uint32_t count, uint32_t contract, uint32_t cap,
                              uint32_t* index, double* cost_ns) noexcept {
    if (!p || !candidates || !index || !cost_ns || !count || !cap ||
        contract < C58_ORDERED || contract > C58_INT_EXACT) return C58_EINVAL;
    if (p->abi != CPU58_ABI || p->size < sizeof(*p)) return C58_EABI;
    cap = std::min({cap, p->allowed ? p->allowed : cap, CPU58_MAX_TEAM});
    uint32_t best = count;
    double lowest = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const auto& c = candidates[i];
        if (c.contract != contract || (c.needs & ~p->usable) ||
            !c.workers || c.workers > cap || c.regime < C58_LOCAL || c.regime > C58_WIDE ||
            c.kernel < C58_SCALAR || c.kernel > C58_DICTIONARY ||
            (c.regime == C58_LOCAL && c.workers != 1)) continue;
        // Tile accumulation does not preserve the ordered FP32 sequence.
        if (contract == C58_ORDERED && c.kernel >= C58_TILE_BLOCKED && c.kernel <= C58_TILE_L1)
            continue;
        double cost;
        if (!score(*p, c, cost)) continue;
        if (best == count || cost < lowest ||
            (cost == lowest && (c.workers < candidates[best].workers ||
             (c.workers == candidates[best].workers && c.kernel < candidates[best].kernel)))) {
            best = i;
            lowest = cost;
        }
    }
    if (best == count) return C58_EISA;
    *index = best;
    *cost_ns = lowest;
    return C58_OK;
}
