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

entry SYM(c58_luti2)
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
    zero {zt0}
    zero {za}
    smstop za
    smstop sm
    restore_callee_fp
    ret
entry SYM(c58_luti4)
    save_callee_fp
    smstart sm
    smstart za
    ldr zt0, [x0]
    ldr z4, [x1]
    luti4 {z0.b, z1.b}, zt0, z4[0]
    str z0, [x2]
    str z1, [x2, #1, mul vl]
    zero {zt0}
    zero {za}
    smstop za
    smstop sm
    restore_callee_fp
    ret
#ifndef __APPLE__
.section .note.GNU-stack,"",%progbits
#endif
