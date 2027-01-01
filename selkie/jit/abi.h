#ifndef SELKIE_JIT_ABI_H
#define SELKIE_JIT_ABI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SJ_ABI_VERSION 1u
#define SJ_MAX_CODE_BYTES 2048u
#define SJ_MAX_HOLES 16u
#define SJ_MAX_VALUES 8u

typedef struct SjSlot SjSlot;
typedef struct SjPlan SjPlan;

enum {
    SJ_OK = 0, SJ_UNAVAILABLE = 1, SJ_BUSY = 2, SJ_INVALID = 3, SJ_CAPACITY = 4,
    SJ_STALE = 5, SJ_OVERFLOW = 6, SJ_PENDING = 7, SJ_INTERNAL = 8
};
enum {
    SJ_X86_IMM32 = 1, SJ_A64_MOV32 = 2, SJ_A64_MOV64 = 3, SJ_A64_BRANCH26 = 4,
    SJ_A64_PAGE21 = 5, SJ_A64_PAGEOFF12 = 6
};
enum { SJ_ISA_UNKNOWN = 0, SJ_ISA_X86_64 = 1, SJ_ISA_AARCH64 = 2 };
enum { SJ_FLAG_LANDING_PAD = 1u, SJ_FLAG_LOCAL_RELOCS = 2u };

typedef struct {
    uint32_t offset;
    uint16_t kind, value_index;
    int64_t addend;
} SjHole;
typedef struct {
    const uint8_t *bytes;
    const SjHole *holes;
    uint32_t size, hole_count, isa, flags;
} SjStencil;
typedef struct {
    const float *x, *rhs;
    float *out;
    const uint32_t *meta;
    const float *params;
    void *context;
    uint64_t n, rows;
} SjArgs;
typedef uint64_t (*SjKernel)(const SjArgs *);
typedef uint64_t (*SjInvoke)(SjKernel, const SjArgs *);
typedef struct {
    const SjStencil *stencil;
    SjKernel aot;
    SjInvoke invoke;
    uint64_t values[SJ_MAX_VALUES];
} SjVariant;

enum {
    SJ_METHOD_NONE = 0, SJ_METHOD_MEMFD = 1, SJ_METHOD_MAP_JIT = 2,
    SJ_METHOD_MPROTECT_BENCH = 3
};
enum {
    SJ_STAGE_NONE = 0, SJ_STAGE_BUILD = 1, SJ_STAGE_LOAD = 2, SJ_STAGE_CREATE = 3,
    SJ_STAGE_TRUNCATE = 4, SJ_STAGE_MAP_RW = 5, SJ_STAGE_MAP_RX = 6,
    SJ_STAGE_WRITE = 7, SJ_STAGE_ICACHE = 8, SJ_STAGE_EXECUTE = 9,
    SJ_STAGE_PROTOCOL = 10, SJ_STAGE_TIMEOUT = 11
};
typedef struct {
    uint32_t abi, size, method, supported;
    int32_t error_no, kern_return, signal_no, stage;
    uint64_t page_size, features;
} SjProbe;

uint32_t sj_abi_version(void);
int32_t sj_probe_all(SjProbe *out);
int32_t sj_create(uint32_t abi, uint32_t variant_size, const SjVariant *fixed,
                  uint32_t nfixed, SjSlot **out);
int32_t sj_publish(SjSlot *, const SjVariant *, uint64_t *ticket);
int32_t sj_select(SjSlot *, uint32_t index, uint64_t *ticket);
int32_t sj_call(SjSlot *, const SjArgs *, uint64_t *result, uint64_t *ticket);
int32_t sj_drained(SjSlot *, uint64_t ticket);
int32_t sj_destroy(SjSlot *);

enum { SJ_DFA = 1, SJ_TELEMETRY = 2, SJ_FUSED = 3, SJ_SPARSE_DOT = 4, SJ_SPARSE_MATVEC = 5 };
int32_t sjb_create(uint32_t op, uint32_t use_jit, const uint32_t *meta, size_t nmeta,
                   const float *weights, size_t nw, const float *params, size_t np, SjPlan **out);
int32_t sjb_run(SjPlan *, const float *x, size_t nx, const float *rhs, size_t nr,
                float *out, size_t ny, uint64_t *ticket);
int32_t sjb_toggle(SjPlan *, uint32_t enabled, uint64_t *ticket);
int32_t sjb_drained(SjPlan *, uint64_t ticket);
int32_t sjb_counts(SjPlan *, uint64_t *calls, uint64_t *hits);
int32_t sjb_destroy(SjPlan *);

typedef struct SjGatherPlan SjGatherPlan;
int32_t sjg_create(uint32_t abi, const uint32_t *indices, size_t count,
                   size_t source_blocks, uint32_t block_bytes, size_t code_budget,
                   SjGatherPlan **out);
int32_t sjg_run(SjGatherPlan *, const SjArgs *, uint64_t *result, uint64_t *ticket);
int32_t sjg_info(SjGatherPlan *, size_t *emitted_bytes, uint32_t *using_jit);
int32_t sjg_destroy(SjGatherPlan *);
/* Policy fallback. Never requests executable memory. */
int32_t sjg_create_aot(uint32_t abi, const uint32_t *indices, size_t count,
                      size_t source_blocks, uint32_t block_bytes, SjGatherPlan **out);

#ifdef __cplusplus
}
#endif
#endif
