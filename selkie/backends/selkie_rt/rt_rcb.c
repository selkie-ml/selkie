#include "rt_rcb.h"

int selkie_rt_rcb_funded(const SelkieRtCreditEntry *entry) {
    if (!entry || !entry->rate_tok_per_s || entry->width > 32 ||
        entry->idle != (entry->width == 0)) {
        return 0;
    }

    /* Active costs are at most 35 * UINT64_MAX. Idle costs are at most
       5 * UINT64_MAX. Hence cost fits in 70 bits, but cost * rate can
       require 134 bits. Keep every bit above bit 63 in a separate limb. */
    typedef unsigned __int128 Wide;
    Wide cost = (Wide)entry->elapsed_ns + entry->fixed_ns + entry->jitter_ns
                + (Wide)entry->width * entry->row_cost_ns;
    if (entry->idle) {
        cost += (Wide)entry->self_ns + entry->switch_ns;
    }
    const Wide credit = (Wide)entry->committed_tokens * 1000000000u;
    const Wide low = (Wide)(uint64_t)cost * entry->rate_tok_per_s;
    const Wide high = (cost >> 64) * entry->rate_tok_per_s + (low >> 64);
    return (credit >> 64) > high ||
           ((credit >> 64) == high && (uint64_t)credit >= (uint64_t)low);
}
