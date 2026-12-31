"""Regression tests for Rank #3 (0-ULP lazy unpack, MS fused epochs, superpage gating)."""
from dataclasses import replace

import numpy as np
import pytest

from selkie.backends.metal4.fp16_unpack_kernels import (
    VALID_UNPACK_MODES,
    emit_lazy_unpack_helpers,
    emit_ms_nvfp4_lazy_kernels,
    ms_nvfp4_lazy_kernel_src,
    rewrite_nvfp4_accum_block,
    select_nvfp4_unpack_mode,
    verify_e2m1_bitexact_fp32_table,
)
from selkie.backends.metal4.superpage_arena import (
    allocate_metal_superpage_slab,
    pack_interleaved_slab,
    qwen4_expert_layout,
    unpack_interleaved_slab,
    va_alignment_report,
)
from selkie.contracts import OrderPolicy
from selkie.hw_knowledge import UnpackLaw
from selkie.lower.hw_solver import select_superpage_arena, select_unpack_mode
from selkie.target import REFERENCE_TARGET_PROFILES


def _profile_with(hw_kwargs=None, mem_kwargs=None, exec_kwargs=None):
    base = REFERENCE_TARGET_PROFILES["m5_ultra_80c"]
    hw = base.knowledge
    if mem_kwargs:
        hw = replace(hw, memory=replace(hw.memory, **mem_kwargs))
    if exec_kwargs:
        hw = replace(hw, execution=replace(hw.execution, **exec_kwargs))
    if hw_kwargs:
        hw = replace(hw, **hw_kwargs)
    return hw


def test_select_unpack_mode_strict_order_and_no_slower_law():
    hw = _profile_with(exec_kwargs=dict(unpack_laws=(
        UnpackLaw("nvfp4", 8, "lazy_h4", exact_order=False, reg_l1_gbs=10.0, rel_speedup=1.5),
        UnpackLaw("nvfp4", 8, "lazy_f4", exact_order=True, reg_l1_gbs=20.0, rel_speedup=0.75),
    )))
    with pytest.raises(ValueError, match="OrderPolicy"):
        select_unpack_mode(hw, codec="nvfp4", rows=4, order="exact")
    with pytest.raises(ValueError):
        select_unpack_mode(hw, codec="nvfp4", rows=0)
    with pytest.raises(ValueError):
        select_unpack_mode(hw, codec="", rows=4)
    # Must reject relaxed law under EXACT and reject slower 0.75x law vs implicit 1.0x stock.
    dec = select_unpack_mode(hw, codec="nvfp4", rows=4, order=OrderPolicy.EXACT)
    assert dec.mode == "stock_f32" and dec.rel_speedup == 1.0
    # Under BOUNDED order, relaxed 1.5x wins.
    dec_any = select_unpack_mode(hw, codec="nvfp4", rows=4, order=OrderPolicy.BOUNDED)
    assert dec_any.mode == "lazy_h4" and dec_any.rel_speedup == 1.5


def test_select_unpack_mode_accepts_rb2_f4_and_select_superpage_validates():
    hw = _profile_with(
        mem_kwargs=dict(superpage_bytes=2 << 20, va_preserves_superpage=True, mmu_tlb_sensitive=True),
        exec_kwargs=dict(unpack_laws=(
            UnpackLaw("nvfp4", 8, "native_fp4", exact_order=True, rel_speedup=1.5),
            UnpackLaw("nvfp4", 8, "rb2_f4", exact_order=True, rel_speedup=1.05),
        )),
    )
    assert select_unpack_mode(hw, codec="nvfp4", rows=8, supported_modes=VALID_UNPACK_MODES).mode == "rb2_f4"
    assert select_superpage_arena(hw, n_buffers=4, total_bytes=4 << 20).enabled is True
    with pytest.raises(ValueError):
        select_superpage_arena(hw, n_buffers=0, total_bytes=4 << 20)
    with pytest.raises(ValueError):
        select_superpage_arena(hw, n_buffers=4, total_bytes=-1)
    with pytest.raises(ValueError):
        select_superpage_arena(hw, n_buffers=4, total_bytes=4 << 20, stream_count=0)


def test_fp16_unpack_kernels_64bit_block_index_and_fp_contract():
    assert verify_e2m1_bitexact_fp32_table() is True
    assert "rb2_f4" in VALID_UNPACK_MODES
    assert select_nvfp4_unpack_mode(1) == "lazy_f4"
    assert select_nvfp4_unpack_mode(2) == "lazy_f4"
    assert select_nvfp4_unpack_mode(4) == "lazy_h4"
    assert select_nvfp4_unpack_mode(8) == "lazy_f4"
    helpers = emit_lazy_unpack_helpers()
    assert "#pragma clang fp contract(off)" in helpers
    assert "inline half2 k2_e2m1_h2(" in helpers
    helpers_nobase = emit_lazy_unpack_helpers(include_base_e2m1=False)
    assert "#pragma clang fp contract(off)" in helpers_nobase
    assert "inline half2 k2_e2m1_h2(" not in helpers_nobase
    assert "inline void k2_word_h_lazy(" in helpers_nobase
    assert "inline void k2_word_f_lazy(" in helpers_nobase
    src = emit_ms_nvfp4_lazy_kernels()
    assert "ulong block=(ulong(row)*K+k)/16;" in src
    assert "block=(row*K+k)/16" not in src
    assert "acc[j]+=d0_a[j]*scale.x" not in src  # no premature single-term accumulation
    for mode in ("auto", "lazy_f4", "lazy_h4", "rb2_h4", "rb2_f4"):
        s = ms_nvfp4_lazy_kernel_src(mode)
        assert "ms_nvfp4_gate_lazy" in s and "ms_nvfp4_down_lazy" in s
    # Exact substring rewriter must raise on missing pattern rather than no-op.
    with pytest.raises(ValueError):
        rewrite_nvfp4_accum_block("kernel void x(){}", "MISSING_PATTERN_RUN_ROWS", input_row_expr="r")


def test_superpage_arena_validates_extra_keys_and_wipes_on_seal_failure():
    layout = qwen4_expert_layout(2, (4, 4), (4, 1), (4, 4), (4, 1), include_biases=False)
    tensors = {
        "gu_w": np.arange(32, dtype=np.uint32).reshape(2, 4, 4),
        "gu_s": np.ones((2, 4, 1), dtype=np.float16),
        "dn_w": np.arange(32, dtype=np.uint32).reshape(2, 4, 4),
        "dn_s": np.ones((2, 4, 1), dtype=np.float16),
    }
    slab, plan = pack_interleaved_slab(tensors, layout)
    back = unpack_interleaved_slab(slab, layout, plan)
    for k, v in tensors.items():
        assert np.array_equal(back[k], v)

    # Unexpected bias tensor must fail instead of being silently dropped.
    with pytest.raises(ValueError, match="unexpected"):
        pack_interleaved_slab({**tensors, "gu_b": tensors["gu_s"]}, layout)

    # Missing tensor must raise before calling alloc_weight_buffer.
    calls = []
    class _FakeBuf:
        def __init__(self, n):
            self.data = bytearray(n)
            self.sealed = False
        def __buffer__(self, flags):
            return memoryview(self.data)
        def __memoryview__(self):
            return memoryview(self.data)
        def seal(self):
            raise RuntimeError("seal failed")
    class _Runner:
        class ext:
            @staticmethod
            def alloc_weight_buffer(n):
                b = _FakeBuf(n)
                calls.append(b)
                return b
    hw_on = _profile_with(mem_kwargs=dict(superpage_bytes=16, va_preserves_superpage=True, mmu_tlb_sensitive=True))
    with pytest.raises(ValueError, match="missing"):
        allocate_metal_superpage_slab(_Runner, {k: v for k, v in tensors.items() if k != "dn_s"}, layout, profile_or_hw=hw_on)
    assert calls == []
    # Seal failure must wipe buffer contents before propagating.
    with pytest.raises(RuntimeError, match="seal failed"):
        allocate_metal_superpage_slab(_Runner, tensors, layout, profile_or_hw=hw_on)
    assert len(calls) == 1 and not any(calls[0].data)
    # Check va_alignment_report
    rep = va_alignment_report(0x10000080000, 2 << 20)
    assert rep == {"mod_16k": 0, "mod_superpage": 524288, "is_superpage_aligned": False}
