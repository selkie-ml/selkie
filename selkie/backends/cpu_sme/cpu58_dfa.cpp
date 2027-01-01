#include "cpu58_plans.h"
#include <cmath>

namespace selkie::cpu58 {
namespace {
// CSR in plan order: S+1 uint32 offsets, then E pairs sorted within rows.
struct Edge { int32_t token, dest; };
static_assert(sizeof(Edge) == 8);

struct Best {
    int32_t token = -1, dest = -1;
    float score = 0;
    int error = C58_OK;

    void offer(int32_t t, int32_t d, float value) noexcept {
        if (token < 0 || value > score || (value == score && t < token)) {
            token = t;
            dest = d;
            score = value;
        }
    }
};
struct Scan {
    const CpuView& logits;
    const Edge* edges;
    uint64_t count, states;
    Best results[CPU58_MAX_TEAM];
};

void scan(void* ctx, int id, int workers) noexcept {
    auto& s = *static_cast<Scan*>(ctx);
    Best best;
    const auto end = split(s.count, id + 1, workers);
    for (uint64_t i = split(s.count, id, workers); i < end; ++i) {
        auto [token, dest] = s.edges[i];
        if (token < 0 || uint64_t(token) >= s.logits.dim[0] ||
            dest < 0 || uint64_t(dest) >= s.states) {
            best.error = C58_EBOUNDS;
            break;
        }
        float v = s.logits.dtype == C58_F32 ?
            static_cast<const float*>(s.logits.data)[token] :
            widen(static_cast<const uint16_t*>(s.logits.data)[token]);
        if (!std::isfinite(v)) {
            best.error = C58_EFALLBACK;
            break;
        }
        best.offer(token, dest, v);
    }
    s.results[id] = best;
}
} // namespace

int size_dfa(const CpuCall& c, PlanHeader58& h) noexcept {
    auto states = h.p[0], vocab = h.p[1];
    uint64_t offs_len = 0;
    h.edges = c.in[2].dim[0];
    if (!states || !vocab || !add(states, 1, offs_len) ||
        (h.dtype != C58_F32 && h.dtype != C58_BF16) ||
        !shape(c.in[0], h.dtype, {vocab}) ||
        !shape(c.in[1], C58_U32, {offs_len}) ||
        !shape(c.in[2], C58_I32, {h.edges}) ||
        !shape(c.in[3], C58_I32, {h.edges}) ||
        !shape(c.out[0], C58_I32, {2})) return C58_EINVAL;
    const uint64_t risk_bytes = dfa_risk_bytes(states);
    if (c.nin == 5 && !shape(c.in[4], C58_U8, {risk_bytes})) return C58_EINVAL;
    if (h.p[2] >= states) return C58_EBOUNDS;
    uint64_t edge_bytes = 0;
    if (h.edges > UINT32_MAX || !mul(h.edges, sizeof(Edge), edge_bytes) ||
        !add(h.plan_bytes, c.in[1].bytes, h.plan_bytes) ||
        !add(h.plan_bytes, edge_bytes, h.plan_bytes) ||
        !add(h.plan_bytes, risk_bytes, h.plan_bytes)) return C58_EOVERFLOW;
    return C58_OK;
}

int init_dfa(const CpuCall& c, PlanHeader58& h) noexcept {
    auto offsets = static_cast<uint32_t*>(std::memcpy(&h + 1, c.in[1].data, c.in[1].bytes));
    auto states = h.p[0];
    if (offsets[0] || offsets[states] != h.edges) return C58_EINVAL;
    auto edges = reinterpret_cast<Edge*>(offsets + states + 1);
    auto tokens = static_cast<const int32_t*>(c.in[2].data);
    auto dests = static_cast<const int32_t*>(c.in[3].data);
    const uint64_t risk_bytes = dfa_risk_bytes(states);
    auto risk = reinterpret_cast<uint8_t*>(edges + h.edges);
    if (c.nin == 5) {
        std::memcpy(risk, c.in[4].data, risk_bytes);
        if ((states & 3u) != 0 && (risk[risk_bytes - 1] >> (2u * (states & 3u))) != 0)
            return C58_EINVAL;
    } else {
        std::memset(risk, 0, risk_bytes);
    }
    for (uint64_t s = 0; s < states; ++s) {
        uint32_t first = offsets[s], end = offsets[s + 1];
        if (end < first || end > h.edges) return C58_EINVAL;
        for (uint32_t i = first; i < end; ++i) {
            Edge e{tokens[i], dests[i]};
            if (e.token < 0 || uint64_t(e.token) >= h.p[1] ||
                e.dest < 0 || uint64_t(e.dest) >= states) return C58_EBOUNDS;
            edges[i] = e;
        }
        std::sort(edges + first, edges + end,
                  [](Edge a, Edge b) { return a.token < b.token; });
        for (uint32_t i = first; i < end; ++i)
            if (i != first && edges[i - 1].token == edges[i].token) return C58_EINVAL;
        const uint32_t deg = end - first;
        if (c.nin == 5) {
            const uint8_t r = dfa_get_risk(risk, s);
            if ((r == C58_DFA_RISK_FORCED) != (deg == 1)) return C58_EINVAL;
            if (deg == 0 && r != C58_DFA_RISK_ENUM) return C58_EINVAL;
        } else {
            dfa_set_risk(risk, s, deg == 1 ? C58_DFA_RISK_FORCED : C58_DFA_RISK_ENUM);
        }
    }
    return C58_OK;
}

int run_dfa(const CpuHost& host, const CpuCall& c, PlanHeader58& h) noexcept {
    auto offsets = reinterpret_cast<const uint32_t*>(&h + 1);
    auto edges = reinterpret_cast<const Edge*>(offsets + h.p[0] + 1);
    if (offsets[0] || offsets[h.p[0]] != h.edges) return C58_EINVAL;
    auto first = offsets[c.p[2]], end = offsets[c.p[2] + 1];
    if (end < first || end > h.edges) return C58_EINVAL;
    if (first == end) return C58_EEMPTY;
    Scan s{c.in[0], edges + first, end - first, h.p[0], {}};
    if (int rc = dispatch(host, scan, &s)) return rc;
    Best best;
    for (unsigned i = 0; i < team(host); ++i) {
        auto b = s.results[i];
        if (b.error) return b.error;
        if (b.token >= 0) best.offer(b.token, b.dest, b.score);
    }
    if (best.token < 0) return C58_EINTERNAL;
    auto out = static_cast<int32_t*>(c.out[0].data);
    out[0] = best.token;
    out[1] = best.dest;
    h.scanned = s.count;
    return C58_OK;
}
} // namespace selkie::cpu58
