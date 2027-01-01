#pragma once
#include "abi.h"
#include <cstring>
#include <span>

namespace sj {
inline uint32_t word(const uint8_t *p) noexcept {
    uint32_t w;
    std::memcpy(&w, p, sizeof w);
    return w;
}

inline bool landing_pad(const SjStencil &s) noexcept {
    if (s.isa == SJ_ISA_UNKNOWN) return !(s.flags & SJ_FLAG_LANDING_PAD);
    if (s.size < 4) return false;
    if (s.isa == SJ_ISA_X86_64) return word(s.bytes) == 0xfa1e0ff3;
    return s.isa == SJ_ISA_AARCH64 && !(s.size % 4) && word(s.bytes) == 0xd503245f;
}

struct Patch {
    uint32_t offset, size;
    uint32_t words[4];
};

inline bool page_offset(uint32_t w, uint32_t offset, uint32_t &out) noexcept {
    if ((w & 0x3b000000) == 0x39000000) {
        unsigned scale = w >> 30;
        if (w & (1u << 23)) {
            if (w & (1u << 26)) {
                if (scale) return false;
                scale = 4; // Q register
            } else if (scale == 3 || (scale == 2 && (w & (1u << 22)))) {
                return false; // PRFM or reserved
            }
        }
        if (offset & ((1u << scale) - 1)) return false;
        offset >>= scale;
    } else if ((w & 0xffc00000) != 0x91000000) {
        return false;
    }
    out = (w & ~0x003ffc00u) | (offset << 10);
    return true;
}

inline bool x86_modrm_len(const uint8_t *code, uint32_t size, uint32_t &pos) noexcept {
    if (pos >= size) return false;
    uint8_t modrm = code[pos++];
    unsigned mod = modrm >> 6, rm = modrm & 7;
    if (mod != 3 && rm == 4) {
        if (pos >= size) return false;
        uint8_t sib = code[pos++];
        if (mod == 0 && (sib & 7) == 5) {
            if (size - pos < 4) return false;
            pos += 4;
        }
    }
    unsigned disp = (mod == 1) ? 1 : (mod == 2 || (mod == 0 && rm == 5)) ? 4 : 0;
    if (size - pos < disp) return false;
    pos += disp;
    return true;
}

// Returns 1 if verified mov r32, imm32 at hole offset; 0 if definitively invalid; -1 if unknown prior opcode.
inline int x86_check_mov_imm32(const uint8_t *code, uint32_t size, uint32_t off) noexcept {
    uint32_t pos = 0;
    while (pos < off) {
        if (size - pos >= 4 && code[pos] == 0xf3 && code[pos + 1] == 0x0f &&
            code[pos + 2] == 0x1e && code[pos + 3] == 0xfa) {
            pos += 4;
            continue;
        }
        bool p66 = false, rex = false, rex_w = false;
        while (pos < size) {
            uint8_t b = code[pos];
            if (b == 0x66) { p66 = true; ++pos; }
            else if (b == 0x67 || b == 0xf0 || b == 0xf2 || b == 0xf3 ||
                     b == 0x26 || b == 0x2e || b == 0x36 || b == 0x3e ||
                     b == 0x64 || b == 0x65) { ++pos; }
            else break;
        }
        if (pos < size && (code[pos] & 0xf0) == 0x40) {
            rex = true;
            rex_w = (code[pos] & 0x08) != 0;
            ++pos;
        }
        if (pos >= size) return 0;
        uint8_t op = code[pos++];
        if ((op & 0xf8) == 0xb8) {
            if (pos == off) return (!p66 && !rex_w) ? 1 : 0;
            unsigned imm = rex_w ? 8 : (p66 ? 2 : 4);
            if (size - pos < imm) return 0;
            pos += imm;
        } else if (op == 0xc7) {
            if (pos >= size) return 0;
            uint8_t modrm = code[pos];
            if (!x86_modrm_len(code, size, pos)) return 0;
            if (pos == off) return (!p66 && !rex_w && ((modrm >> 3) & 7) == 0) ? 1 : 0;
            unsigned imm = p66 ? 2 : 4;
            if (size - pos < imm) return 0;
            pos += imm;
        } else if (op == 0x83) {
            if (!x86_modrm_len(code, size, pos) || pos >= size) return 0;
            ++pos;
        } else if (op == 0x05 || op == 0x0d || op == 0x15 || op == 0x1d ||
                   op == 0x25 || op == 0x2d || op == 0x35 || op == 0x3d) {
            unsigned imm = p66 ? 2 : 4;
            if (size - pos < imm) return 0;
            pos += imm;
        } else if (op == 0x01 || op == 0x03 || op == 0x09 || op == 0x0b ||
                   op == 0x21 || op == 0x23 || op == 0x29 || op == 0x2b ||
                   op == 0x31 || op == 0x33 || op == 0x39 || op == 0x3b ||
                   op == 0x89 || op == 0x8b || op == 0x8d) {
            if (!x86_modrm_len(code, size, pos)) return 0;
        } else if (op == 0x0f && pos < size && code[pos] == 0x1f) {
            ++pos;
            if (!x86_modrm_len(code, size, pos)) return 0;
        } else if (op == 0x90 || op == 0xc3 || (op & 0xf0) == 0x50) {
            (void)rex;
        } else {
            return -1;
        }
        if (pos > off) return 0;
    }
    return 0;
}

inline bool prepare(const SjStencil &s, const SjHole &h, uint64_t value,
                    uintptr_t base, Patch &p) noexcept {
    const auto off = h.offset;
    p.offset = off;
    p.size = h.kind == SJ_A64_MOV64 ? 16 : h.kind == SJ_A64_MOV32 ? 8 : 4;
    if (off > s.size || p.size > s.size - off || (s.isa && off < 4)) return false;
    const auto *src = s.bytes + off;
    const uint64_t target = value + h.addend;
    if (h.kind == SJ_X86_IMM32) {
        if (s.isa == SJ_ISA_AARCH64 || !off) return false;
        int checked = x86_check_mov_imm32(s.bytes, s.size, off);
        if (checked == 0) return false;
        if (checked < 0) {
            // Unknown preceding opcode: fail closed on any REX.W or 0x66 in contiguous prefix run.
            const unsigned opcode = (src[-1] & 0xf8) == 0xb8 ? 1 : 2;
            if (opcode == 2 && !(off >= 2 && src[-2] == 0xc7 && (src[-1] & 0xf8) == 0xc0))
                return false;
            unsigned k = off - opcode;
            while (k && (s.bytes[k - 1] & 0xf0) == 0x40) {
                if (s.bytes[k - 1] & 0x08) return false;
                --k;
            }
            while (k) {
                uint8_t b = s.bytes[k - 1];
                if (b == 0x66) return false;
                if (b == 0x67 || b == 0xf0 || b == 0xf2 || b == 0xf3 ||
                    b == 0x26 || b == 0x2e || b == 0x36 || b == 0x3e ||
                    b == 0x64 || b == 0x65) --k;
                else break;
            }
        }
        p.words[0] = uint32_t(target);
        return true;
    }
    if (s.isa == SJ_ISA_X86_64 || (off & 3) || (base & 3)) return false;
    const uint32_t w = word(src);
    constexpr uint32_t imm = 0x001fffe0;
    if (h.kind == SJ_A64_MOV32 || h.kind == SJ_A64_MOV64) {
        const uint32_t sf = h.kind == SJ_A64_MOV64 ? 0x80000000 : 0;
        for (unsigned i = 0; i < p.size / 4; ++i) {
            const auto op = sf | (i ? 0x72800000 : 0x52800000) | (i << 21) | (w & 31);
            if ((word(src + 4*i) & ~imm) != op) return false;
            p.words[i] = op | ((uint32_t(target >> (16*i)) << 5) & imm);
        }
        return true;
    }
    if ((h.addend < 0 && target > value) || (h.addend > 0 && target < value)) return false;
    const uint64_t pc = base + off;
    switch (h.kind) {
    case SJ_A64_BRANCH26:
        if ((w & 0x7c000000) != 0x14000000 || (target & 3) ||
            (target >= pc ? target - pc >= (1u << 27) : pc - target > (1u << 27)))
            return false;
        p.words[0] = (w & 0xfc000000) | (uint32_t((target - pc) >> 2) & 0x03ffffff);
        return true;
    case SJ_A64_PAGE21: {
        const int64_t pages = int64_t(target >> 12) - int64_t(pc >> 12);
        if ((w & 0x9f000000) != 0x90000000 || pages < -(1 << 20) || pages >= (1 << 20))
            return false;
        p.words[0] = (w & 0x9f00001f) | ((uint32_t(pages) & 3) << 29) |
                     ((uint32_t(pages) >> 2 & 0x7ffff) << 5);
        return true;
    }
    case SJ_A64_PAGEOFF12:
        return page_offset(w, target & 4095, p.words[0]);
    default:
        return false;
    }
}

// Validate and encode the complete patch set before touching the destination.
// Extracted local address relocations use the installed RX base as their symbol.
inline int stitch(const SjStencil &s, const uint64_t *values, std::span<uint8_t> rw,
                  uintptr_t rx_base) noexcept {
    if (!s.bytes || !s.size || s.size > SJ_MAX_CODE_BYTES || s.size > rw.size() ||
        s.hole_count > SJ_MAX_HOLES || (s.hole_count && (!s.holes || !values)) ||
        rx_base > UINTPTR_MAX - (s.size - 1) || !landing_pad(s)) return SJ_INVALID;
    Patch patches[SJ_MAX_HOLES];
    for (unsigned i = 0; i < s.hole_count; ++i) {
        const SjHole &h = s.holes[i];
        if (h.value_index >= SJ_MAX_VALUES) return SJ_INVALID;
        auto value = values[h.value_index];
        if ((s.flags & SJ_FLAG_LOCAL_RELOCS) && h.kind >= SJ_A64_BRANCH26) {
            if (h.addend < 0 || h.addend >= s.size) return SJ_INVALID;
            value = rx_base;
        }
        auto &p = patches[i];
        if (!prepare(s, h, value, rx_base, p)) return SJ_INVALID;
        for (unsigned j = 0; j < i; ++j) {
            const auto &q = patches[j];
            if (p.offset < q.offset + q.size && q.offset < p.offset + p.size) return SJ_INVALID;
        }
    }
    std::memmove(rw.data(), s.bytes, s.size);
    for (unsigned i = 0; i < s.hole_count; ++i) {
        const auto &p = patches[i];
        std::memcpy(rw.data() + p.offset, p.words, p.size);
    }
    return SJ_OK;
}
} // namespace sj
