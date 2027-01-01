#pragma once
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
    SJ_OK = 0, SJ_UNAVAILABLE = 1, SJ_BUSY = 2,
    SJ_INVALID = 3, SJ_CAPACITY = 4, SJ_STALE = 5,
    SJ_OVERFLOW = 6, SJ_PENDING = 7, SJ_INTERNAL = 8
};

enum {
    SJ_X86_IMM32 = 1, SJ_A64_MOV32 = 2,
    SJ_A64_MOV64 = 3, SJ_A64_BRANCH26 = 4,
    SJ_A64_PAGE21 = 5, SJ_A64_PAGEOFF12 = 6
};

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

typedef struct {
    uint32_t abi, size, method, supported;
    int32_t error_no, kern_return, signal_no, stage;
    uint64_t page_size, features;
} SjProbe;

uint32_t sj_abi_version(void);
int32_t sj_probe_all(SjProbe *out);

int32_t sj_create(uint32_t abi, uint32_t variant_size,
                  const SjVariant *fixed, uint32_t nfixed,
                  SjSlot **out);

int32_t sj_publish(SjSlot *, const SjVariant *, uint64_t *ticket);
int32_t sj_select(SjSlot *, uint32_t index, uint64_t *ticket);

int32_t sj_call(SjSlot *, const SjArgs *,
                uint64_t *result, uint64_t *ticket);

int32_t sj_drained(SjSlot *, uint64_t ticket);
int32_t sj_destroy(SjSlot *);

enum {
    SJ_DFA = 1, SJ_TELEMETRY = 2, SJ_FUSED = 3,
    SJ_SPARSE_DOT = 4, SJ_SPARSE_MATVEC = 5
};

int32_t sjb_create(uint32_t op, uint32_t use_jit,
                   const uint32_t *meta, size_t nmeta,
                   const float *weights, size_t nw,
                   const float *params, size_t np,
                   SjPlan **out);

int32_t sjb_run(SjPlan *, const float *x, size_t nx,
                const float *rhs, size_t nr,
                float *out, size_t ny, uint64_t *ticket);

int32_t sjb_toggle(SjPlan *, uint32_t enabled, uint64_t *ticket);
int32_t sjb_drained(SjPlan *, uint64_t ticket);
int32_t sjb_counts(SjPlan *, uint64_t *calls, uint64_t *hits);
int32_t sjb_destroy(SjPlan *);

#ifdef __cplusplus
}
#endif
