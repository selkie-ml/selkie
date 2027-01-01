/* Scalar integer probes. Callers own all buffers and supply disjoint storage.
 * Zero process-global mutable state; compile with -mgeneral-regs-only
 * -ffreestanding -fno-builtin on AArch64 for streaming-mode safety. */
#include <stddef.h>
#include <stdint.h>
#ifdef _WIN32
#define W60_API __declspec(dllexport)
#else
#define W60_API
#endif

W60_API const char *w60_probe_abi(void) {
    return "w60.a0.v1";
}

/* Per-slot spinlock stored in slot[3] (0 when unlocked, W60_SLOT_LOCK when held).
 * Zero global mutable state: unrelated episodes never contend and fresh/wiped
 * arenas after fork() start unlocked. Using a distinct sentinel prevents
 * deadlocking if a caller seeds slot[3] with stale non-zero metadata, and the
 * finite spin bound fails closed (status 1) on a corrupted/poisoned lock word. */
#define W60_SLOT_LOCK 0x4C4F434Bu
#define W60_LOCK_MAX_SPINS 16777216u

static int lock_slot(uint32_t slot[4]) {
    uint32_t expected = __atomic_load_n(&slot[3], __ATOMIC_RELAXED);
    for (uint32_t spins = 0; spins < W60_LOCK_MAX_SPINS; ++spins) {
        if (expected == W60_SLOT_LOCK) {
            expected = __atomic_load_n(&slot[3], __ATOMIC_RELAXED);
            continue;
        }
        if (__atomic_compare_exchange_n(&slot[3], &expected, W60_SLOT_LOCK,
                                        0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
            return 0;
        }
    }
    return 1;
}

static void unlock_slot(uint32_t slot[4]) {
    __atomic_store_n(&slot[3], 0u, __ATOMIC_RELEASE);
}

static int clear_slot(const uint32_t *slot) {
    if (!slot) return 0;
    uint32_t word = __atomic_load_n(&slot[0], __ATOMIC_ACQUIRE);
    return word == 0u || word == UINT32_MAX;
}

W60_API int w60_b_fault_min_cas_u32(uint32_t slot[4], uint32_t op_ordinal,
                            uint32_t trap_code, uint32_t lane, uint32_t value) {
    if (!slot || op_ordinal > 0xffffffu || !trap_code || trap_code > 255u) return 1;
    uint32_t word = (op_ordinal << 8) | trap_code;
    if (word == UINT32_MAX) return 1;
    if (lock_slot(slot) != 0) return 1;
    uint32_t current = __atomic_load_n(&slot[0], __ATOMIC_RELAXED);
    if (current == 0u || current == UINT32_MAX || word < current) {
        slot[1] = lane;
        slot[2] = value;
        __atomic_store_n(&slot[0], word, __ATOMIC_RELEASE);
    }
    unlock_slot(slot);
    return 0;
}

W60_API int w60_a_encode_bf16_16(const uint16_t words[16], uint8_t out_bytes[32],
                         uint32_t *out_len, uint8_t *out_escaped, uint32_t fault_slot[4]) {
    if (!clear_slot(fault_slot) || !words || !out_bytes || !out_len || !out_escaped)
        return 1;
    for (unsigned i = 0; i < 16; ++i) {
        unsigned e = (words[i] >> 7) & 255u;
        if (e != 127 && e != 128) {
            for (unsigned j = 0; j < 16; ++j) {
                out_bytes[2*j] = (uint8_t)words[j];
                out_bytes[2*j+1] = (uint8_t)(words[j] >> 8);
            }
            *out_len = 32;
            *out_escaped = 1;
            return 0;
        }
    }
    uint32_t bits = 0;
    unsigned used = 0, pos = 0;
    for (unsigned i = 0; i < 16; ++i) {
        uint32_t w = words[i], e = (w >> 7) & 255u;
        uint32_t code = ((w >> 15) << 8) | ((e - 127) << 7) | (w & 127u);
        bits |= code << used;
        used += 9;
        while (used >= 8) {
            out_bytes[pos++] = (uint8_t)bits;
            bits >>= 8;
            used -= 8;
        }
    }
    while (pos < 32) out_bytes[pos++] = 0;
    *out_len = 18;
    *out_escaped = 0;
    return 0;
}

W60_API int w60_a_decode_bf16_16(const uint8_t *in_bytes, uint32_t in_len,
                         uint8_t escaped, uint16_t out_words[16]) {
    if (!in_bytes || !out_words || escaped > 1 || in_len != (escaped ? 32u : 18u))
        return 1;
    for (unsigned i = 0; i < 16; ++i) {
        unsigned pos = escaped ? 2*i : (9*i)/8;
        uint32_t pair = in_bytes[pos] | ((uint32_t)in_bytes[pos+1] << 8);
        uint32_t code = (pair >> (i % 8)) & 511u;
        out_words[i] = escaped ? (uint16_t)pair :
            (uint16_t)(((code & 256u) << 7) | ((127u << 7) + (code & 255u)));
    }
    return 0;
}

static uint32_t reference_pair(int32_t x, int32_t y) {
    int64_t l0 = (int64_t)x - y, l1 = (int64_t)y - x;
    return (uint32_t)(l1 > l0);
}

W60_API int w60_b_head_cert_pair(int32_t x, int32_t y, uint32_t *out_token_id,
                         uint8_t *out_certified, uint32_t fault_slot[4]) {
    if (!clear_slot(fault_slot) || !out_token_id || !out_certified) return 1;
    int cert = -2 <= x && x <= 2 && -1 <= y && y <= 1 && (x < -1 || x > 1);
    *out_token_id = cert ? (uint32_t)(x < 0) : reference_pair(x, y);
    *out_certified = (uint8_t)cert;
    return 0;
}

W60_API int w60_b_head_ref_pair(int32_t x, int32_t y, uint32_t *out_token_id,
                        uint32_t fault_slot[4]) {
    if (!clear_slot(fault_slot) || !out_token_id) return 1;
    *out_token_id = reference_pair(x, y);
    return 0;
}

/* Ordered endpoints give the exact distance modulo 2^64, even across zero. */
static uint64_t distance(int64_t high, int64_t low) {
    return (uint64_t)high - (uint64_t)low;
}

W60_API int w60_b_check_margin_i64(int64_t top1_score, int64_t top2_score,
                           int64_t eps_abs, uint8_t *out_pass) {
    if (!out_pass) return 1;
    *out_pass = 0;
    if (eps_abs < 0 || top1_score < top2_score) return 1;
    *out_pass = distance(top1_score, top2_score) > 2u * (uint64_t)eps_abs;
    return 0;
}

static int valid_shape(uint32_t v, uint32_t d) {
    return v && d && v <= SIZE_MAX / d && sizeof(int64_t) <= SIZE_MAX / v;
}

static int64_t dot(const int8_t *x, const int8_t *row, uint32_t d) {
    /* At most UINT32_MAX products of magnitude <= 16384. */
    int64_t score = 0;
    for (uint32_t j = 0; j < d; ++j)
        score += (int64_t)x[j] * row[j];
    return score;
}

static uint32_t exact_winner(const int8_t *x, const int8_t *w, uint32_t v, uint32_t d) {
    uint32_t winner = 0;
    int64_t best = INT64_MIN;
    for (uint32_t k = 0; k < v; ++k) {
        int64_t score = dot(x, w + (size_t)k*d, d);
        if (score > best) {
            best = score;
            winner = k;
        }
    }
    return winner;
}

W60_API int w60_b_sdot6_vocab_ref(const int8_t *x_q, const int8_t *w_exact,
                          uint32_t vocab_v, uint32_t dim_d, uint32_t *out_token_id,
                          uint32_t fault_slot[4]) {
    if (!clear_slot(fault_slot) || !x_q || !w_exact || !out_token_id ||
        !valid_shape(vocab_v, dim_d)) return 1;
    *out_token_id = exact_winner(x_q, w_exact, vocab_v, dim_d);
    return 0;
}

/* Caller certifies eps_abs bounds each score error. Always replay a singleton
 * and scan the entire exact vocabulary on replay, including on overflow. */
W60_API int w60_b_sdot6_vocab_decide(const int8_t *x_q, const int8_t *w_q6,
                             const int8_t *w_exact, uint32_t vocab_v, uint32_t dim_d,
                             int64_t eps_abs, int64_t *staged_scores, uint32_t *retry_ids,
                             uint32_t cap_r, uint32_t *out_retry_count,
                             uint8_t *out_retry_overflow, uint32_t *out_token_id,
                             uint8_t *out_certified, uint32_t fault_slot[4]) {
    if (!clear_slot(fault_slot) || !x_q || !w_q6 || !w_exact ||
        !valid_shape(vocab_v, dim_d) || eps_abs < 0 || !staged_scores ||
        (!retry_ids && cap_r) || !out_retry_count || !out_retry_overflow ||
        !out_token_id || !out_certified) return 1;

    int64_t first = INT64_MIN, second = INT64_MIN;
    uint32_t winner = 0, count = 0;
    for (uint32_t k = 0; k < vocab_v; ++k) {
        int64_t score = dot(x_q, w_q6 + (size_t)k*dim_d, dim_d);
        staged_scores[k] = score;
        if (score > first) {
            second = first;
            first = score;
            winner = k;
        } else if (score > second) {
            second = score;
        }
    }
    uint8_t cert = 0;
    if (vocab_v > 1) w60_b_check_margin_i64(first, second, eps_abs, &cert);
    if (!cert) {
        for (uint32_t k = 0; k < vocab_v; ++k) {
            if (distance(first, staged_scores[k]) <= 2u * (uint64_t)eps_abs) {
                if (count < cap_r) retry_ids[count] = k;
                ++count;
            }
        }
        winner = exact_winner(x_q, w_exact, vocab_v, dim_d);
    }
    *out_retry_count = count;
    *out_retry_overflow = count > cap_r;
    *out_token_id = winner;
    *out_certified = cert;
    return 0;
}

W60_API int w60_wipe_zero(void *ptr, size_t n) {
    if (!ptr && n) return 1;
    volatile unsigned char *p = ptr;
    for (size_t i = 0; i < n; ++i) p[i] = 0;
    return 0;
}

W60_API uint64_t w60_verify_zero(const void *ptr, size_t n) {
    if (!ptr && n) return UINT64_MAX;
    const volatile unsigned char *p = ptr;
    uint64_t bits = 0;
    for (size_t i = 0; i < n; ++i) bits |= p[i];
    return bits;
}
