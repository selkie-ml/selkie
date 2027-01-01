#ifndef SELKIE_RT_RCB_H
#define SELKIE_RT_RCB_H

#include "rt_engine_vtable.h"

#ifdef __cplusplus
extern "C" {
#define SELKIE_RT_RCB_ASSERT static_assert
#else
#define SELKIE_RT_RCB_ASSERT _Static_assert
#endif

/* Independent of the engine vtable. Width zero requires idle == 1. */
typedef struct {
    uint64_t committed_tokens, rate_tok_per_s, elapsed_ns, fixed_ns;
    uint64_t width, row_cost_ns, jitter_ns, idle, self_ns, switch_ns;
} SelkieRtCreditEntry;

SELKIE_RT_RCB_ASSERT(SELKIE_RT_ABI_VERSION == 1, "unexpected engine ABI version");
SELKIE_RT_RCB_ASSERT(sizeof(SelkieRtEngineVTable) == 8 * 8, "unexpected vtable layout");
SELKIE_RT_RCB_ASSERT(sizeof(SelkieRtCreditEntry) == 10 * 8, "unexpected credit layout");
#undef SELKIE_RT_RCB_ASSERT

#ifdef _WIN32
__declspec(dllexport)
#endif
int selkie_rt_rcb_funded(const SelkieRtCreditEntry *entry);

#ifdef __cplusplus
}
#endif
#endif
