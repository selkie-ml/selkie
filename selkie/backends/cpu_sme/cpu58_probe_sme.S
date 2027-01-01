// Private leaf functions. All scalable loads/stores except ZT0 require SVL=64
// (checked by the caller). No call, stack frame or non-streaming SVE use.
#ifdef __APPLE__
#define SYM(name) _##name
#else
#define SYM(name) name
#endif
.macro entry name
    .p2align 2
    .globl \name
\name:
.endm
// SMSTART/SMSTOP zero Z0-Z31, including AAPCS64 callee-saved d8-d15.
// Save and restore them strictly outside streaming mode.
.macro save_callee_fp
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
.endm
.macro restore_callee_fp
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
.endm
.text

entry SYM(c58_sme_svl_bytes)
    rdsvl x0, #1
    ret

entry SYM(c58_sme_probe_base)
    save_callee_fp
    smstart sm
    smstart za
    rdsvl x0, #1
    zero {za}
    smstop za
    smstop sm
    restore_callee_fp
    ret

entry SYM(c58_sme_probe_sme2)
    save_callee_fp
    smstart sm
    smstart za
    zero {za}
    zero {zt0}
    smstop za
    smstop sm
    restore_callee_fp
    ret

.macro product op, tile, src, store, row
    save_callee_fp
    smstart sm
    smstart za
    zero {za}
    ptrue p0.b
    ldr z0, [x0]
    \op \tile, p0/m, p0/m, \src, \src
    mov w12, #0
    \store {\row[w12, 0]}, p0, [x1]
    zero {za}
    smstop za
    smstop sm
    restore_callee_fp
    ret
.endm

entry SYM(c58_sme_probe_bfmopa)
    product bfmopa, za0.s, z0.h, st1w, za0h.s
entry SYM(c58_sme_probe_fmopa)
    product fmopa, za0.s, z0.h, st1w, za0h.s
entry SYM(c58_sme_probe_smopa)
    product smopa, za0.s, z0.b, st1w, za0h.s
entry SYM(c58_sme_probe_b16b16)
    product bfmopa, za0.h, z0.h, st1h, za0h.h
entry SYM(c58_sme_probe_f16f16)
    product fmopa, za0.h, z0.h, st1h, za0h.h

// ZT0 has sixteen 32-bit slots even for .b. Each .b result takes
// the low byte of its slot. Segment 0 starts at the least significant bit.
entry SYM(c58_sme_probe_luti2)
    save_callee_fp
    smstart sm
    smstart za
    ldr zt0, [x0]
    ldr z4, [x1]
    luti2 {z0.b-z3.b}, zt0, z4[0]
    str z0, [x2]
    str z1, [x2, #1, mul vl]
    str z2, [x2, #2, mul vl]
    str z3, [x2, #3, mul vl]
    luti2 {z0.s-z3.s}, zt0, z4[0]
    str z0, [x2, #4, mul vl]
    str z1, [x2, #5, mul vl]
    str z2, [x2, #6, mul vl]
    str z3, [x2, #7, mul vl]
    zero {zt0}
    zero {za}
    smstop za
    smstop sm
    restore_callee_fp
    ret

entry SYM(c58_sme_probe_luti4)
    save_callee_fp
    smstart sm
    smstart za
    ldr zt0, [x0]
    ldr z4, [x1]
    luti4 {z0.b, z1.b}, zt0, z4[0]
    str z0, [x2]
    str z1, [x2, #1, mul vl]
    luti4 {z0.s, z1.s}, zt0, z4[0]
    str z0, [x2, #2, mul vl]
    str z1, [x2, #3, mul vl]
    zero {zt0}
    zero {za}
    smstop za
    smstop sm
    restore_callee_fp
    ret

// Transition-only loop never writes ZA.
entry SYM(c58_sme_bench_pair)
    save_callee_fp
1:  smstart
    smstop
    subs w0, w0, #1
    b.ne 1b
    restore_callee_fp
    ret

entry SYM(c58_sme_bench_zero)
    save_callee_fp
    smstart
1:  zero {za}
    subs w0, w0, #1
    b.ne 1b
    smstop
    restore_callee_fp
    ret

// This diagnostic alone deliberately performs scalar FP in streaming mode.
entry SYM(c58_sme_diag_sfp_in_sm)
    save_callee_fp
    smstart sm
    fmov s0, #1.0
    fmov s1, #1.0
1:  fadd s0, s0, s1
    subs w0, w0, #1
    b.ne 1b
    smstop sm
    restore_callee_fp
    ret

entry SYM(c58_sme_diag_sfp_outside)
    fmov s0, #1.0
    fmov s1, #1.0
1:  fadd s0, s0, s1
    subs w0, w0, #1
    b.ne 1b
    ret

#ifndef __APPLE__
.section .note.GNU-stack,"",%progbits
#endif
