#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define SELKIE_RT_ABI_VERSION 1u
#define SELKIE_RT_VTABLE_CAPSULE_NAME "selkie.rt.engine_vtable.v1"

typedef struct {
    uint64_t verify_zero_u64, wiped_bytes;
    uint32_t allocation_count, wiped_allocation_count;
    int32_t verified_zero, residency_detached, quarantined, live_resources, status;
} SelkieRtWipeReceipt;
typedef struct {
    uint32_t abi_version, unit_cap;
    int32_t healthy, quarantined, live_episodes, live_iosurfaces, live_events, live_models;
    char engine_id[64];
} SelkieRtDeviceInfo;
typedef struct {
    uint64_t tick_id, seed;
    uint32_t flags, work_units;
    uint64_t mock_work_ns;
    const void *payload;
    size_t payload_bytes;
} SelkieRtSubmitArgs;
typedef struct {
    int32_t status;
    uint32_t output_tokens_count;
    uint64_t start_ns, end_ns, hw_start_ns, hw_end_ns, checksum;
    double hw_ms;
    int32_t output_tokens[16];
} SelkieRtWaitResult;

/* The capsule owns the table and context. Its destructor alone calls destroy_ctx.
 * Bind exclusively for one episode. Session retains the capsule through drain,
 * independent wipe and thread join. All calls run without the GIL, must never
 * throw, and return zero on success. Failed submit leaves no work outstanding.
 * wait MUST drain even on timeout/error, before returning ownership of payload.
 * wipe_and_verify is a final fence and must report remaining allocations. */
typedef struct {
    uint32_t abi_version, struct_size;
    uint64_t flags;
    void *ctx;
    int32_t (*submit)(void *, const SelkieRtSubmitArgs *, uint64_t *);
    int32_t (*wait)(void *, uint64_t, double, SelkieRtWaitResult *);
    int32_t (*wipe_and_verify)(void *, SelkieRtWipeReceipt *);
    int32_t (*device_info)(void *, SelkieRtDeviceInfo *);
    void (*destroy_ctx)(void *);
} SelkieRtEngineVTable;
#ifdef __cplusplus
}
#endif
