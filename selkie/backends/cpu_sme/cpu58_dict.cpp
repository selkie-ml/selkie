#include "cpu58_plans.h"
#include <cmath>

namespace selkie::cpu58 {
namespace {
enum : uint32_t { RAW, TOP15, ROW_LOCAL_K256 };

uint64_t packed_index(uint64_t k, unsigned j) noexcept {
    return k / 2 * 64 + j * 2 + k % 2;
}
uint8_t exponent(uint16_t w) noexcept {
    return (w >> 7) & 255;
}

// Compressed payload: 16 bytes per palette, then one sign/mantissa
// byte per logical weight, paired low-first codes, escapes, 8-byte pad.
// Local tile metadata is implicit: palette index = (k / 256) * cols + j.
uint64_t encoded_size(uint64_t count, uint64_t palettes, uint64_t escapes) noexcept {
    uint64_t size;
    if (!mul(palettes, 16, size) || !add(size, count, size) ||
        !add(size, ceil_div(count, 2), size) || !add(size, escapes, size) ||
        !add(size, 7, size)) return UINT64_MAX;
    return size & ~uint64_t(7);
}

unsigned lookup(const uint8_t* palette, unsigned count, uint8_t exp) noexcept {
    unsigned i = 0;
    while (i < count && palette[i] != exp) ++i;
    return i;
}

// Only try this encoding when its complete footprint already wins.
bool local_palettes(const uint16_t* w, uint64_t k, unsigned cols, uint8_t* dst) noexcept {
    for (uint64_t start = 0; start < k; start += 256) {
        for (unsigned j = 0; j < cols; ++j, dst += 16) {
            unsigned used = 0;
            std::memset(dst, 0, 16);
            for (uint64_t i = start; i < std::min(start + 256, k); ++i) {
                uint8_t e = exponent(w[packed_index(i, j)]);
                if (lookup(dst, used, e) == used) {
                    if (used == 16) return false;
                    dst[used++] = e;
                }
            }
        }
    }
    return true;
}

void encode(const uint16_t* w, uint64_t k, uint64_t raw, Panel58& panel,
            uint8_t* dst) noexcept {
    const auto cols = panel.cols;
    const auto count = k * cols;
    uint64_t freq[256]{};
    for (uint64_t i = 0; i < k; ++i)
        for (unsigned j = 0; j < cols; ++j)
            ++freq[exponent(w[packed_index(i, j)])];

    uint8_t palette[16]{};
    uint64_t escapes = count;
    for (unsigned slot = 0; slot < 15; ++slot) {
        auto best = std::max_element(freq, freq + 256);
        if (!*best) break;
        palette[slot] = uint8_t(best - freq);
        escapes -= *best;
        *best = 0;
    }
    const auto limit = count / 10000 * 37 + ceil_div(count % 10000 * 37, 10000);
    const auto top = escapes < limit ? encoded_size(count, 1, escapes) : UINT64_MAX;
    const auto tiles = ceil_div(k, 256) * cols;
    const auto local = encoded_size(count, tiles, 0);
    uint64_t palettes = 1;
    if (local < std::min(top, raw) && local_palettes(w, k, cols, dst)) {
        panel.mode = ROW_LOCAL_K256;
        panel.bytes = local;
        palettes = tiles;
    } else if (top < raw) {
        panel.mode = TOP15;
        panel.bytes = top;
        panel.escapes = escapes;
        std::memcpy(dst, palette, 16);
    } else {
        panel.bytes = raw;
        std::memcpy(dst, w, raw);
        return;
    }
    auto sm = dst + palettes * 16;
    auto codes = sm + count;
    auto side = codes + ceil_div(count, 2);
    std::memset(codes, 0, panel.bytes - (codes - dst));
    uint64_t used = 0;
    for (uint64_t i = 0; i < k; ++i) {
        for (unsigned j = 0; j < cols; ++j) {
            const uint64_t index = i * cols + j;
            const uint16_t bits = w[packed_index(i, j)];
            const auto e = exponent(bits);
            sm[index] = ((bits >> 8) & 128) | (bits & 127);
            unsigned code = panel.mode == TOP15 ? lookup(dst, 15, e) :
                lookup(dst + (i / 256 * cols + j) * 16, 16, e);
            if (code == 16 || (panel.mode == TOP15 && code == 15 && used == escapes)) {
                // A changed source cannot overrun the provisioned side stream.
                panel.mode = RAW;
                panel.bytes = raw;
                panel.escapes = 0;
                std::memcpy(dst, w, raw);
                return;
            }
            if (panel.mode == TOP15 && code == 15) side[used++] = e;
            codes[index / 2] |= uint8_t(code << (4 * (index % 2)));
        }
    }
    if (panel.mode == TOP15 && used != escapes) {
        panel.mode = RAW;
        panel.bytes = raw;
        panel.escapes = 0;
        std::memcpy(dst, w, raw);
    }
}

bool validate_panel(const PlanHeader58& h, const Panel58& p, uint32_t expected_cols,
                    uint64_t raw, uint64_t& offset) noexcept {
    const uint64_t k = h.p[1], count = k * p.cols;
    uint64_t end;
    if (p.offset != offset || p.cols != expected_cols ||
        p.mode > ROW_LOCAL_K256 || (p.mode != TOP15 && p.escapes)) return false;
    const auto palettes = p.mode == TOP15 ? 1 : ceil_div(k, 256) * p.cols;
    const auto bytes = p.mode == RAW ? raw : encoded_size(count, palettes, p.escapes);
    if (bytes > raw || bytes != p.bytes || !add(offset, bytes, end) || end > h.plan_bytes)
        return false;
    if (p.mode == TOP15) {
        const auto data = reinterpret_cast<const uint8_t*>(&h) + p.offset;
        const auto codes = data + 16 + count;
        uint64_t counted = 0;
        for (uint64_t idx = 0; idx < count; ++idx)
            counted += ((codes[idx / 2] >> (4 * (idx % 2))) & 15) == 15;
        if (counted != p.escapes) return false;
    }
    offset = end;
    return true;
}

struct Gemv {
    const PlanHeader58& h;
    const uint16_t* x;
    float* y;
    bool failed[CPU58_MAX_TEAM];
};

template<unsigned Mode>
bool project(const Gemv& g, const Panel58& panel, float* out) noexcept {
    const uint64_t k = g.h.p[1], cols = panel.cols;
    const auto data = reinterpret_cast<const uint8_t*>(&g.h) + panel.offset;
    const uint64_t palettes = Mode == ROW_LOCAL_K256 ? ceil_div(k, 256) * cols : 1;
    const auto sm = Mode == RAW ? data : data + palettes * 16;
    const auto codes = Mode == RAW ? data : sm + k * cols;
    auto side = Mode == RAW ? data : codes + ceil_div(k * cols, 2);
    const auto side_end = side + panel.escapes;
    std::fill_n(out, cols, 0.f);
    for (uint64_t start = 0; start < k; start += 256) {
        float acc[32]{};
        for (uint64_t i = start; i < std::min(k, start + 256); ++i) {
            float x = widen(g.x[packed_index(i, 0)]);
            for (unsigned j = 0; j < cols; ++j) {
                uint16_t bits;
                if constexpr (Mode == RAW) {
                    bits = reinterpret_cast<const uint16_t*>(data)[packed_index(i, j)];
                } else {
                    uint64_t index = i * cols + j;
                    unsigned code = (codes[index / 2] >> (4 * (index % 2))) & 15;
                    uint8_t e;
                    if constexpr (Mode == TOP15) {
                        if (code == 15 && side == side_end) return false;
                        e = code == 15 ? *side++ : data[code];
                    } else e = data[(i / 256 * cols + j) * 16 + code];
                    uint8_t byte = sm[index];
                    bits = ((byte & 128) << 8) | (e << 7) | (byte & 127);
                }
                acc[j] = std::fma(x, widen(bits), acc[j]);
            }
        }
        for (unsigned j = 0; j < cols; ++j) out[j] += acc[j];
    }
    return side == side_end;
}

void gemv(void* ctx, int id, int workers) noexcept {
    auto& g = *static_cast<Gemv*>(ctx);
    auto panels = reinterpret_cast<const Panel58*>(&g.h + 1);
    const auto end = split(g.h.panel_count, id + 1, workers);
    for (uint64_t p = split(g.h.panel_count, id, workers); p < end; ++p) {
        float* out = g.y + p * 32;
        auto fn = panels[p].mode == TOP15 ? project<TOP15> :
                  panels[p].mode == ROW_LOCAL_K256 ? project<ROW_LOCAL_K256> : project<RAW>;
        if (!fn(g, panels[p], out)) {
            g.failed[id] = true;
            return;
        }
    }
}
} // namespace

int size_dict(const CpuCall& c, PlanHeader58& h) noexcept {
    if (c.flags != (C58_ALLOW_DICT | C58_FROZEN)) return C58_EFALLBACK;
    auto n = h.p[0], k = h.p[1], pairs = ceil_div(k, 2);
    h.panel_count = ceil_div(n, 32);
    if (!n || !k || !shape(c.in[0], C58_BF16, {1, pairs, 32, 2}) ||
        !shape(c.in[1], C58_BF16, {h.panel_count, pairs, 32, 2}) ||
        !shape(c.out[0], C58_F32, {1, n})) return C58_EINVAL;
    // Each compressed panel must beat physical raw bytes including alignment.
    if (!add(h.plan_bytes, h.panel_count * sizeof(Panel58), h.plan_bytes) ||
        !add(h.plan_bytes, c.in[1].bytes, h.plan_bytes)) return C58_EOVERFLOW;
    h.raw_total_bytes = h.plan_bytes;
    return C58_OK;
}

int init_dict(const CpuCall& c, PlanHeader58& h) noexcept {
    auto panels = reinterpret_cast<Panel58*>(&h + 1);
    auto base = reinterpret_cast<uint8_t*>(&h);
    auto w = static_cast<const uint16_t*>(c.in[1].data);
    uint64_t raw = c.in[1].bytes / h.panel_count;
    h.compressed_total_bytes = sizeof(h) + h.panel_count * sizeof(Panel58);
    for (uint64_t p = 0; p < h.panel_count; ++p) {
        unsigned cols = std::min<uint64_t>(32, h.p[0] - p * 32);
        auto& panel = panels[p];
        panel = {h.compressed_total_bytes, 0, 0, RAW, cols};
        encode(w, h.p[1], raw, panel, base + panel.offset);
        h.escape_count += panel.escapes;
        h.compressed_total_bytes += panel.bytes;
        w += raw / sizeof(uint16_t);
    }
    uint64_t check_off = sizeof(h) + h.panel_count * sizeof(Panel58);
    for (uint64_t p = 0; p < h.panel_count; ++p) {
        const uint32_t expected_cols = static_cast<uint32_t>(std::min<uint64_t>(32, h.p[0] - p * 32));
        if (!validate_panel(h, panels[p], expected_cols, raw, check_off)) return C58_EINVAL;
    }
    if (check_off != h.compressed_total_bytes) return C58_EINVAL;
    if (h.compressed_total_bytes < h.plan_bytes)
        std::memset(base + h.compressed_total_bytes, 0, h.plan_bytes - h.compressed_total_bytes);
    return C58_OK;
}

int run_dict(const CpuHost& host, const CpuCall& c, PlanHeader58& h) noexcept {
    // Descriptors are outside the fixed header checksum. Validate the
    // complete stream layout and escape counts before publishing output.
    if (!h.p[0] || !h.p[1] || h.panel_count != ceil_div(h.p[0], 32)) return C58_EINVAL;
    const auto panels = reinterpret_cast<const Panel58*>(&h + 1);
    const auto raw = c.in[1].bytes / h.panel_count;
    uint64_t offset = sizeof(h) + h.panel_count * sizeof(Panel58);
    for (uint64_t i = 0; i < h.panel_count; ++i) {
        const uint32_t expected_cols = static_cast<uint32_t>(std::min<uint64_t>(32, h.p[0] - i * 32));
        if (!validate_panel(h, panels[i], expected_cols, raw, offset)) return C58_EINVAL;
    }
    if (offset != h.compressed_total_bytes) return C58_EINVAL;
    Gemv g{h, static_cast<const uint16_t*>(c.in[0].data), static_cast<float*>(c.out[0].data), {}};
    if (int rc = dispatch(host, gemv, &g)) return rc;
    for (bool failed : g.failed)
        if (failed) return C58_EINVAL;
    return C58_OK;
}
} // namespace selkie::cpu58
