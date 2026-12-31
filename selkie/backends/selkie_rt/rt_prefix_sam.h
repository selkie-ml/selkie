#pragma once
#include "rt_arena.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace rt {

constexpr int kPrefixSamMaxStreams = 32;
constexpr int kPrefixSamMaxDraft = 16;
constexpr int kPrefixSamMaxRows = 128;
constexpr int kPrefixSamMaxBuckets = 8;
constexpr int32_t kPrefixSamAbstain = -1; // Never token 0 (valid Sparse MoE token).

enum PrefixRoute : int32_t {
    kRouteNeural = 0,
    kRouteSamOnly = 1,
    kRouteSamNeuralHybrid = 2,
    kRouteBinaryFork = 3,
};

struct PrefixSamConfig {
    int max_prefix_tokens = 0; // 0 disables allocation inside RtArena.
    int max_streams = kPrefixSamMaxStreams;
    int vocab_size = 0;        // 0 = unbounded nonnegative; >0 enforces [0, vocab_size).
    int min_match_len = 3;
    int terms[64]{};
    int nt = 0;
};

struct SamDraft {
    int32_t match_len = 0;
    int32_t draft_len = 0;
    int32_t match_end = -1;
    int32_t tokens[kPrefixSamMaxDraft]{};
};

struct WaterFillStreamInput {
    int32_t stream_id = 0;
    int32_t base_pos = 0;
    int32_t max_nodes = kPrefixSamMaxDraft;
    int32_t sam_match_len = 0;
    int32_t sam_draft_len = 0;
    int32_t binary_fork_root_bin = 15;
    int32_t prev_m = 0;
    bool active = false;
    bool allow_binary_fork = false;
    double fork_child2_mass = 0.0;
    double fork_child2_hazard = 0.54;
    double hazard[kPrefixSamMaxDraft - 1]{};
};

struct WaterFillConfig {
    int32_t max_budget = kPrefixSamMaxRows;
    int32_t ctx_end = 0; // >0 defensively clamps max_nodes[s] <= max(1, ctx_end - base_pos[s]).
    int32_t prev_bucket = 0;
    int32_t n_buckets = 4;
    int32_t buckets[kPrefixSamMaxBuckets]{16, 32, 64, 128, 0, 0, 0, 0};
    // Solo M5U anchors: r16=47.49, r32=58.61, r64=63.3315, r128=86.64 ms at R=b
    // with c_intra=0.14 ms/row -> T_wave(b, R) = T_fixed(b) + c_intra(b) * R
    // strictly increasing in both b and R and exact at R = b.
    double bucket_fixed_ms[kPrefixSamMaxBuckets]{45.25, 54.13, 54.3715, 68.72, 0.0, 0.0, 0.0, 0.0};
    double c_intra_ms[kPrefixSamMaxBuckets]{0.14, 0.14, 0.14, 0.14, 0.0, 0.0, 0.0, 0.0};
    double fairness_alpha = 0.25;
    double promo_hysteresis = 0.03;
    double neural_floor_h1 = 0.50;
};

struct WaterFillPlan {
    int32_t bucket_rows = 16;
    int32_t live_rows = 0;
    int32_t n_streams = 0;
    int32_t m_s[kPrefixSamMaxStreams]{};
    int32_t route_s[kPrefixSamMaxStreams]{};
    int32_t sam_used_s[kPrefixSamMaxStreams]{};
    int32_t parents_s[kPrefixSamMaxStreams][kPrefixSamMaxDraft]{};
    double expected_tokens_s[kPrefixSamMaxStreams]{};
    double total_expected_tokens = 0.0;
    double predicted_wave_ms = 0.0;
    double renewal_tok_per_ms = 0.0;
};

// Zero-alloc, trivially-destructible shared prefix Suffix Automaton in RtArena.
// Shared prefix arrays (text, states, edges, slots) are strictly const after build_prefix().
// Per-stream state is confined to cursors[s] and wiped independently via retire_stream(s).
struct RtPrefixSam {
    struct State {
        int32_t len;
        int32_t link;
        int32_t end;  // Deterministic earliest endpos (< n-1 whenever repeated before suffix end).
        int32_t head; // 1-based linked-list head into edges[].
    };
    struct Edge {
        int32_t from;
        int32_t tok;
        int32_t to;
        int32_t next;
    };
    struct Cursor {
        int32_t state;
        int32_t len;
    };

    PrefixSamConfig cfg{};
    int32_t *text = nullptr;
    State *states = nullptr;
    Edge *edges = nullptr;
    int32_t *slots = nullptr;
    int32_t state_cap = 0;
    int32_t edge_cap = 0;
    int32_t slot_cap = 0;
    int32_t slot_mask = 0;
    int32_t prefix_len = 0;
    int32_t used_states = 0;
    int32_t num_edges = 0;
    bool built = false;
    Cursor cursors[kPrefixSamMaxStreams]{};

    static inline size_t align64(size_t n) noexcept {
        return (n + 63u) & ~size_t(63u);
    }

    static inline int32_t pow2_slots(int32_t min_slots) noexcept {
        int32_t cap = 64;
        while (cap < min_slots && cap < (1 << 29)) cap <<= 1;
        return cap;
    }

    static inline uint64_t mix64(uint64_t x) noexcept {
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static size_t required_bytes(int max_prefix_tokens) noexcept {
        if (max_prefix_tokens <= 0) return 0;
        const size_t n = size_t(max_prefix_tokens);
        const size_t sc = 2u * n + 1u;
        const size_t ec = 3u * n + 1u;
        const size_t sl = size_t(pow2_slots(int32_t(6u * n)));
        return align64(sizeof(RtPrefixSam))
             + align64(n * sizeof(int32_t))
             + align64(sc * sizeof(State))
             + align64(ec * sizeof(Edge))
             + align64(sl * sizeof(int32_t));
    }

    static RtPrefixSam *create(RtArena &arena, const PrefixSamConfig &c) {
        if (c.max_prefix_tokens <= 0) return nullptr;
        auto *sam = arena.take<RtPrefixSam>();
        sam->cfg = c;
        if (sam->cfg.max_streams < 1 || sam->cfg.max_streams > kPrefixSamMaxStreams) {
            sam->cfg.max_streams = kPrefixSamMaxStreams;
        }
        if (sam->cfg.min_match_len < 1) sam->cfg.min_match_len = 1;
        const int32_t n = c.max_prefix_tokens;
        sam->state_cap = 2 * n + 1;
        sam->edge_cap = 3 * n + 1;
        sam->slot_cap = pow2_slots(6 * n);
        sam->slot_mask = sam->slot_cap - 1;
        sam->text = arena.take<int32_t>(size_t(n));
        sam->states = arena.take<State>(size_t(sam->state_cap));
        sam->edges = arena.take<Edge>(size_t(sam->edge_cap));
        sam->slots = arena.take<int32_t>(size_t(sam->slot_cap));
        return sam;
    }

    size_t allocated_bytes() const noexcept {
        return required_bytes(cfg.max_prefix_tokens);
    }

    bool valid_token(int32_t tok) const noexcept {
        if (tok < 0) return false;
        if (cfg.vocab_size > 0 && tok >= cfg.vocab_size) return false;
        for (int i = 0; i < cfg.nt; ++i) {
            if (tok == cfg.terms[i]) return false;
        }
        return true;
    }

    int32_t probe_slot(int32_t from, int32_t tok) const noexcept {
        const uint64_t key = (uint64_t(uint32_t(from)) << 32) | uint32_t(tok);
        int32_t idx = int32_t(mix64(key) & uint64_t(slot_mask));
        while (slots[idx]) {
            const Edge &e = edges[slots[idx]];
            if (e.from == from && e.tok == tok) break;
            idx = (idx + 1) & slot_mask;
        }
        return idx;
    }

    bool add_edge(int32_t slot_idx, int32_t from, int32_t tok, int32_t to) noexcept {
        if (num_edges + 1 >= edge_cap) return false;
        const int32_t id = ++num_edges;
        slots[slot_idx] = id;
        edges[id] = {from, tok, to, states[from].head};
        states[from].head = id;
        return true;
    }

    // Full-capacity verified zero wipe before indexing a new shared prefix.
    bool wipe_all_internal() noexcept {
        const size_t n_text = size_t(cfg.max_prefix_tokens) * sizeof(int32_t);
        const size_t n_states = size_t(state_cap) * sizeof(State);
        const size_t n_edges = size_t(edge_cap) * sizeof(Edge);
        const size_t n_slots = size_t(slot_cap) * sizeof(int32_t);
        const size_t n_cur = sizeof(cursors);
        bool ok = secure_erase(text, n_text)
               && secure_erase(states, n_states)
               && secure_erase(edges, n_edges)
               && secure_erase(slots, n_slots)
               && secure_erase(cursors, n_cur);
        uint64_t nz = verify_zero_u64(text, n_text)
                    | verify_zero_u64(states, n_states)
                    | verify_zero_u64(edges, n_edges)
                    | verify_zero_u64(slots, n_slots)
                    | verify_zero_u64(cursors, n_cur);
        prefix_len = 0;
        used_states = 0;
        num_edges = 0;
        built = false;
        return ok && (nz == 0);
    }

    // Streaming zero-alloc prefix ingestion into RtArena text[] buffer.
    bool begin_prefix(int32_t n) noexcept {
        if (n < 0 || n > cfg.max_prefix_tokens) return false;
        if (!wipe_all_internal()) return false;
        prefix_len = n;
        return true;
    }

    bool set_prefix_token(int32_t idx, int32_t tok) noexcept {
        if (idx < 0 || idx >= prefix_len) return false;
        text[idx] = tok;
        return true;
    }

    bool finish_prefix() noexcept {
        const int32_t n = prefix_len;
        if (n < 0 || n > cfg.max_prefix_tokens) return false;
        used_states = 1;
        num_edges = 0;
        states[0] = {0, -1, -1, 0};
        if (n == 0) {
            built = true;
            return true;
        }
        int32_t last = 0;
        for (int32_t k = 0; k < n; ++k) {
            if (used_states >= state_cap) return false;
            const int32_t cur = used_states++;
            const int32_t tok = text[k];
            int32_t p = last;
            states[cur] = {states[p].len + 1, 0, k, 0};
            while (p >= 0) {
                const int32_t s_idx = probe_slot(p, tok);
                if (slots[s_idx]) break;
                if (!add_edge(s_idx, p, tok, cur)) return false;
                p = states[p].link;
            }
            if (p >= 0) {
                const int32_t q = edges[slots[probe_slot(p, tok)]].to;
                if (states[p].len + 1 == states[q].len) {
                    states[cur].link = q;
                } else {
                    if (used_states >= state_cap) return false;
                    const int32_t clone = used_states++;
                    states[clone] = {states[p].len + 1, states[q].link, states[q].end, 0};
                    for (int32_t e_id = states[q].head; e_id; e_id = edges[e_id].next) {
                        const int32_t et = edges[e_id].tok;
                        const int32_t eto = edges[e_id].to;
                        if (!add_edge(probe_slot(clone, et), clone, et, eto)) return false;
                    }
                    while (p >= 0) {
                        const int32_t e_id = slots[probe_slot(p, tok)];
                        if (!e_id || edges[e_id].to != q) break;
                        edges[e_id].to = clone;
                        p = states[p].link;
                    }
                    states[cur].link = clone;
                    states[q].link = clone;
                }
            }
            last = cur;
        }
        built = true;
        return true;
    }

    bool build_prefix(const int32_t *tokens, int32_t n) noexcept {
        if (n < 0 || n > cfg.max_prefix_tokens || (n > 0 && !tokens)) return false;
        if (!begin_prefix(n)) return false;
        if (n > 0) std::memcpy(text, tokens, size_t(n) * sizeof(int32_t));
        return finish_prefix();
    }

    // Strictly const read-only lookup over immutable shared prefix SAM.
    // Never mutates text/states/edges/slots. Pads unused tokens with -1 (never 0).
    // Stops copying immediately before any terminal or out-of-vocab token.
    void lookup_const(const int32_t *query, int32_t qlen, int32_t depth,
                      Cursor &cursor_out, SamDraft &out) const noexcept {
        const int32_t clamped_depth = std::clamp(depth, 0, kPrefixSamMaxDraft);
        out.match_len = 0;
        out.draft_len = 0;
        out.match_end = -1;
        for (int i = 0; i < kPrefixSamMaxDraft; ++i) out.tokens[i] = kPrefixSamAbstain;
        cursor_out = {0, 0};
        if (!built || prefix_len <= 0 || !query || qlen <= 0) return;

        Cursor c{0, 0};
        for (int32_t i = 0; i < qlen; ++i) {
            const int32_t tok = query[i];
            if (tok < 0) {
                c = {0, 0};
                continue;
            }
            int32_t e_id = slots[probe_slot(c.state, tok)];
            while (!e_id && c.state != 0) {
                c.state = states[c.state].link;
                c.len = states[c.state].len;
                e_id = slots[probe_slot(c.state, tok)];
            }
            if (e_id) {
                c.state = edges[e_id].to;
                ++c.len;
            }
        }
        cursor_out = c;
        out.match_len = c.len;
        if (c.state > 0) {
            out.match_end = states[c.state].end;
        }
        if (c.len >= cfg.min_match_len && c.state > 0) {
            const int32_t start = states[c.state].end + 1;
            if (start < prefix_len) {
                const int32_t avail = std::min(clamped_depth, prefix_len - start);
                for (int32_t k = 0; k < avail; ++k) {
                    const int32_t tok = text[start + k];
                    if (!valid_token(tok)) break;
                    out.tokens[k] = tok;
                    out.draft_len = k + 1;
                }
            }
        }
    }

    // Per-stream lookup mutating ONLY cursors[stream_id]; shared prefix stays const.
    bool draft_stream(int32_t stream_id, const int32_t *query, int32_t qlen,
                      int32_t depth, SamDraft &out) noexcept {
        if (stream_id < 0 || stream_id >= cfg.max_streams) return false;
        lookup_const(query, qlen, depth, cursors[stream_id], out);
        return true;
    }

    // Retire a single stream by wiping ONLY cursors[stream_id], leaving shared prefix untouched.
    bool retire_stream(int32_t stream_id, uint64_t *nonzero_out = nullptr) noexcept {
        if (stream_id < 0 || stream_id >= cfg.max_streams) return false;
        bool ok = secure_erase(&cursors[stream_id], sizeof(Cursor));
        uint64_t nz = verify_zero_u64(&cursors[stream_id], sizeof(Cursor));
        if (nonzero_out) *nonzero_out = nz;
        return ok && (nz == 0);
    }

    uint64_t cursor_nonzero_u64(int32_t stream_id) const noexcept {
        if (stream_id < 0 || stream_id >= cfg.max_streams) return UINT64_MAX;
        return verify_zero_u64(&cursors[stream_id], sizeof(Cursor));
    }
};

static_assert(std::is_trivially_destructible_v<RtPrefixSam::State>);
static_assert(std::is_trivially_destructible_v<RtPrefixSam::Edge>);
static_assert(std::is_trivially_destructible_v<RtPrefixSam::Cursor>);
static_assert(std::is_trivially_destructible_v<RtPrefixSam>);
static_assert(std::is_trivially_destructible_v<SamDraft>);
static_assert(std::is_trivially_destructible_v<WaterFillPlan>);

// Calibrated pre-draw F0 hazard synthesis combining SAM avail_len (draft_len, NOT raw match_len)
// with per-depth neural draft hazards. Zero future information.
inline void synthesize_sam_neural_hazards(int32_t sam_match_len, int32_t sam_draft_len,
                                          int32_t min_match_len,
                                          const double *neural_hazards, int32_t n_neural,
                                          double *out_hazards) noexcept {
    const int32_t avail = std::clamp(sam_draft_len, 0, kPrefixSamMaxDraft - 1);
    double sam_h0 = 0.0;
    double sam_cont = 0.0;
    if (avail > 0 && sam_match_len >= min_match_len) {
        if (sam_match_len >= 10) {
            sam_h0 = 0.96;
            sam_cont = 0.96;
        } else if (sam_match_len >= 5) {
            sam_h0 = 0.82;
            sam_cont = 0.88;
        } else {
            sam_h0 = 0.55;
            sam_cont = 0.72;
        }
    }
    for (int32_t d = 0; d < kPrefixSamMaxDraft - 1; ++d) {
        double nh = (neural_hazards && d < n_neural) ? std::clamp(neural_hazards[d], 0.0, 1.0) : 0.0;
        if (d < avail) {
            const double sh = (d == 0) ? sam_h0 : sam_cont;
            out_hazards[d] = std::max(nh, sh);
        } else {
            // Strictly neural beyond sam_draft_len (including avail == 0 when end == n - 1).
            out_hazards[d] = nh;
        }
    }
}

// Track-20 primary-branch-first fork split index for M = 8.
inline int32_t binary_fork_cut_m8(int32_t root_bin) noexcept {
    if (root_bin <= 6) return 5;
    if (root_bin <= 11) return 6;
    return 7;
}

// Exact O(R_max log B) zero-alloc Joint Renewal Water-Filling planner.
// All inputs are strictly pre-draw F0-measurable.
inline bool plan_prefix_waterfill(const WaterFillStreamInput *streams, int32_t n_streams,
                                  const WaterFillConfig &cfg, WaterFillPlan &out) noexcept {
    out = {};
    if (!streams || n_streams < 1 || n_streams > kPrefixSamMaxStreams) return false;
    if (cfg.max_budget < 1 || cfg.max_budget > kPrefixSamMaxRows) return false;
    if (cfg.n_buckets < 1 || cfg.n_buckets > kPrefixSamMaxBuckets) return false;

    int32_t active_idx[kPrefixSamMaxStreams]{};
    int32_t n_live = 0;
    int32_t eff_max[kPrefixSamMaxStreams]{};
    int32_t sam_avail[kPrefixSamMaxStreams]{};
    bool fork_beats_chain[kPrefixSamMaxStreams]{};
    int32_t fork_cut[kPrefixSamMaxStreams]{};
    double val[kPrefixSamMaxStreams][kPrefixSamMaxDraft + 1]{};
    double h1[kPrefixSamMaxStreams]{};

    int32_t sum_max = 0;
    for (int32_t i = 0; i < n_streams; ++i) {
        if (!streams[i].active) continue;
        active_idx[n_live++] = i;
        int32_t mn = std::clamp(streams[i].max_nodes, 1, kPrefixSamMaxDraft);
        if (cfg.ctx_end > 0) {
            const int32_t rem = cfg.ctx_end - streams[i].base_pos;
            mn = std::min(mn, std::max(1, rem));
        }
        eff_max[i] = mn;
        sam_avail[i] = std::clamp(streams[i].sam_draft_len, 0, mn - 1);
        sum_max += mn;

        // Precompute exact pre-draw E[L_s(m)] for m = 1..eff_max[i].
        val[i][1] = 1.0;
        double surv = 1.0;
        for (int32_t m = 2; m <= mn; ++m) {
            const double hj = std::clamp(streams[i].hazard[m - 2], 0.0, 1.0);
            if (m == 2) h1[i] = hj;
            surv *= hj;
            val[i][m] = val[i][m - 1] + surv;
        }
        // Track-20 M=8 binary fork evaluation (primary-branch-first numbering).
        if (streams[i].allow_binary_fork && mn >= 8
            && streams[i].binary_fork_root_bin >= 0 && streams[i].binary_fork_root_bin < 15
            && streams[i].fork_child2_mass > 0.0) {
            const int32_t cut = binary_fork_cut_m8(streams[i].binary_fork_root_bin);
            const int32_t b2 = 8 - cut;
            const double p2 = std::clamp(streams[i].fork_child2_mass, 0.0, 1.0);
            const double h2 = std::clamp(streams[i].fork_child2_hazard, 0.0, 1.0);
            double branch2 = 0.0;
            double s2 = p2;
            for (int32_t k = 0; k < b2; ++k) {
                branch2 += s2;
                s2 *= h2;
            }
            const double v_fork8 = val[i][cut] + branch2;
            if (v_fork8 > val[i][8] + 1e-12) {
                fork_beats_chain[i] = true;
                fork_cut[i] = cut;
                // Primary-branch-first: intermediate m in [cut+1..8] adds secondary nodes monotonically.
                double acc2 = val[i][cut];
                double term2 = p2;
                for (int32_t m = cut + 1; m <= 8; ++m) {
                    acc2 += term2;
                    term2 *= h2;
                    if (acc2 > val[i][m]) val[i][m] = acc2;
                }
            }
        }
    }

    if (n_live == 0 || n_live > cfg.max_budget) return false;

    // Verify at least one bucket can fit n_live within max_budget.
    bool any_bucket = false;
    for (int32_t bi = 0; bi < cfg.n_buckets; ++bi) {
        const int32_t b = cfg.buckets[bi];
        if (b >= n_live && b <= cfg.max_budget && cfg.bucket_fixed_ms[bi] > 0.0) {
            any_bucket = true;
        }
    }
    if (!any_bucket) return false;

    const int32_t r_hi = std::min(cfg.max_budget, sum_max);
    const double alpha = std::max(0.0, cfg.fairness_alpha);
    const double hyst_div = 1.0 + std::max(0.0, cfg.promo_hysteresis);
    const bool floor_feasible = (2 * n_live <= cfg.max_budget);

    // Compute upper-concave-hull marginal score with alpha-fairness and soft neural floor.
    auto compute_priority = [&](int32_t idx, int32_t cur_m, int32_t &tier_out) noexcept -> double {
        const int32_t mn = eff_max[idx];
        if (cur_m >= mn) {
            tier_out = 0;
            return -1.0;
        }
        // Upper concave hull slope across [cur_m + 1 .. mn] handles fork bundles cleanly.
        double best_slope = 0.0;
        const double base_v = val[idx][cur_m];
        for (int32_t k = cur_m + 1; k <= mn; ++k) {
            const double slope = (val[idx][k] - base_v) / double(k - cur_m);
            if (slope > best_slope) best_slope = slope;
        }
        double weighted = best_slope;
        if (alpha > 0.0 && base_v > 1.0) {
            weighted /= std::pow(base_v, alpha);
        }
        if (streams[idx].prev_m > 0 && (cur_m + 1) > streams[idx].prev_m) {
            weighted /= hyst_div;
        }
        // Soft neural floor: M_s >= 2 when pre-draw h_{s,1} >= 0.50 and bucket fits 2*B_live.
        tier_out = (floor_feasible && cur_m == 1 && h1[idx] >= cfg.neural_floor_h1) ? 1 : 0;
        return weighted;
    };

    struct HeapItem {
        int32_t tier;
        double key;
        int32_t idx;
    };
    auto better = [](const HeapItem &a, const HeapItem &b) noexcept -> bool {
        if (a.tier != b.tier) return a.tier > b.tier;
        if (a.key != b.key) return a.key > b.key;
        return a.idx < b.idx; // Deterministic tie-break.
    };

    HeapItem heap[kPrefixSamMaxStreams]{};
    int32_t heap_sz = 0;
    auto heap_push = [&](HeapItem item) noexcept {
        int32_t pos = heap_sz++;
        heap[pos] = item;
        while (pos > 0) {
            int32_t par = (pos - 1) >> 1;
            if (!better(heap[pos], heap[par])) break;
            HeapItem tmp = heap[par];
            heap[par] = heap[pos];
            heap[pos] = tmp;
            pos = par;
        }
    };
    auto heap_pop = [&]() noexcept -> HeapItem {
        HeapItem top = heap[0];
        heap[0] = heap[--heap_sz];
        int32_t pos = 0;
        for (;;) {
            int32_t left = (pos << 1) + 1;
            int32_t right = left + 1;
            int32_t best = pos;
            if (left < heap_sz && better(heap[left], heap[best])) best = left;
            if (right < heap_sz && better(heap[right], heap[best])) best = right;
            if (best == pos) break;
            HeapItem tmp = heap[pos];
            heap[pos] = heap[best];
            heap[best] = tmp;
            pos = best;
        }
        return top;
    };

    int32_t cur_m[kPrefixSamMaxStreams]{};
    double l_star[kPrefixSamMaxRows + 1]{};
    int32_t step_stream[kPrefixSamMaxRows + 1]{};

    double cur_el = 0.0;
    for (int32_t a = 0; a < n_live; ++a) {
        const int32_t idx = active_idx[a];
        cur_m[idx] = 1;
        cur_el += val[idx][1];
        if (eff_max[idx] > 1) {
            int32_t tier = 0;
            double key = compute_priority(idx, 1, tier);
            heap_push({tier, key, idx});
        }
    }
    l_star[n_live] = cur_el;

    // Trace exact L*(R) from R = n_live up to R = r_hi in O(R_max log B).
    int32_t max_r_reached = n_live;
    for (int32_t r = n_live + 1; r <= r_hi && heap_sz > 0; ++r) {
        HeapItem top = heap_pop();
        const int32_t idx = top.idx;
        const int32_t old_m = cur_m[idx];
        const int32_t new_m = old_m + 1;
        cur_m[idx] = new_m;
        cur_el += (val[idx][new_m] - val[idx][old_m]);
        l_star[r] = cur_el;
        step_stream[r] = idx;
        max_r_reached = r;
        if (new_m < eff_max[idx]) {
            int32_t tier = 0;
            double key = compute_priority(idx, new_m, tier);
            heap_push({tier, key, idx});
        }
    }

    // Joint (b*, R*) = argmax L*(R) / T_wave(b, R) with optional bucket promotion hysteresis.
    int32_t best_b = -1;
    int32_t best_r = n_live;
    double best_rate = -1.0;
    double best_wave_ms = 0.0;

    // First compute best rate achievable at prev_bucket (if valid) for promotion hysteresis.
    double prev_bucket_best_rate = -1.0;
    if (cfg.prev_bucket > 0) {
        for (int32_t bi = 0; bi < cfg.n_buckets; ++bi) {
            const int32_t b = cfg.buckets[bi];
            if (b != cfg.prev_bucket || b < n_live || b > cfg.max_budget) continue;
            const double tf = cfg.bucket_fixed_ms[bi];
            const double ci = std::max(0.0, cfg.c_intra_ms[bi]);
            if (tf <= 0.0) continue;
            const int32_t r_cap = std::min(b, max_r_reached);
            for (int32_t r = n_live; r <= r_cap; ++r) {
                const double t_ms = tf + ci * double(r);
                const double rate = l_star[r] / t_ms;
                if (rate > prev_bucket_best_rate) prev_bucket_best_rate = rate;
            }
        }
    }

    for (int32_t bi = 0; bi < cfg.n_buckets; ++bi) {
        const int32_t b = cfg.buckets[bi];
        if (b < n_live || b > cfg.max_budget) continue;
        const double tf = cfg.bucket_fixed_ms[bi];
        const double ci = std::max(0.0, cfg.c_intra_ms[bi]);
        if (tf <= 0.0) continue;
        const int32_t r_cap = std::min(b, max_r_reached);
        for (int32_t r = n_live; r <= r_cap; ++r) {
            const double t_ms = tf + ci * double(r);
            const double raw_rate = l_star[r] / t_ms;
            double eff_rate = raw_rate;
            if (cfg.prev_bucket > 0 && b > cfg.prev_bucket && prev_bucket_best_rate > 0.0) {
                // Require > promo_hysteresis improvement to promote to a larger bucket.
                if (raw_rate <= prev_bucket_best_rate * hyst_div) {
                    eff_rate = raw_rate / hyst_div;
                }
            }
            if (eff_rate > best_rate + 1e-15
                || (std::abs(eff_rate - best_rate) <= 1e-15
                    && (best_b < 0 || b < best_b || (b == best_b && r < best_r)))) {
                best_rate = eff_rate;
                best_b = b;
                best_r = r;
                best_wave_ms = t_ms;
            }
        }
    }

    if (best_b < 0) return false;

    // Reconstruct final {M_s} at R = best_r cleanly.
    int32_t final_m[kPrefixSamMaxStreams]{};
    for (int32_t a = 0; a < n_live; ++a) final_m[active_idx[a]] = 1;
    for (int32_t r = n_live + 1; r <= best_r; ++r) {
        ++final_m[step_stream[r]];
    }

    out.bucket_rows = best_b;
    out.live_rows = best_r;
    out.n_streams = n_streams;
    out.total_expected_tokens = l_star[best_r];
    out.predicted_wave_ms = best_wave_ms;
    out.renewal_tok_per_ms = (best_wave_ms > 0.0) ? (l_star[best_r] / best_wave_ms) : 0.0;

    for (int32_t i = 0; i < n_streams; ++i) {
        if (!streams[i].active) {
            out.m_s[i] = 0;
            out.route_s[i] = kRouteNeural;
            out.sam_used_s[i] = 0;
            out.expected_tokens_s[i] = 0.0;
            continue;
        }
        const int32_t m = final_m[i];
        out.m_s[i] = m;
        out.expected_tokens_s[i] = val[i][m];
        const bool use_fork = (m == 8 && fork_beats_chain[i]);
        if (use_fork) {
            const int32_t cut = fork_cut[i];
            out.parents_s[i][0] = -1;
            for (int32_t d = 1; d < cut; ++d) out.parents_s[i][d] = d - 1;
            out.parents_s[i][cut] = 0;
            for (int32_t d = cut + 1; d < 8; ++d) out.parents_s[i][d] = d - 1;
            out.sam_used_s[i] = std::min(cut - 1, sam_avail[i]);
            out.route_s[i] = kRouteBinaryFork;
        } else {
            out.parents_s[i][0] = -1;
            for (int32_t d = 1; d < m; ++d) out.parents_s[i][d] = d - 1;
            const int32_t used_sam = std::min(m - 1, sam_avail[i]);
            out.sam_used_s[i] = used_sam;
            if (used_sam == 0) {
                out.route_s[i] = kRouteNeural;
            } else if (used_sam == m - 1) {
                out.route_s[i] = kRouteSamOnly;
            } else {
                out.route_s[i] = kRouteSamNeuralHybrid;
            }
        }
    }
    return true;
}

} // namespace rt
