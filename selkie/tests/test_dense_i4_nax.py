"""Portable Apple10 signed-nibble planning, layout and ABI tests."""
from dataclasses import replace

import pytest

from selkie.backends.metal4_nax.superkernels import o_proj_w4a8_schedule, proj6_w4a8_schedule
from selkie.contracts import VerificationError
from selkie.ir import QuantizedContract, SegmentedGridUnion, TensorSpec
from selkie.lower.check import _abi
from selkie.lower.counters import BACKING_WORDS, STRIDE
from selkie.lower.hw_solver import (
    WorkloadQuery, _coalescing_bytes, check_hardware_guardrails, solve_hardware_plan,
)
from selkie.lower.signatures import kernel_signature, proj6_coeff_layout
from selkie.target import REFERENCE_TARGET_PROFILES


W4 = "w4a8_nax"


def test_signed_nibbles_pay_for_strided_cache_lines():
    hw = REFERENCE_TARGET_PROFILES["m5_ultra_80c"].hw
    q = WorkloadQuery(M=1, N=2048, K=2304, allowed_dtypes=("s4",), packing="prepacked")
    atom = next(a for a in hw.atoms if a.tag == "s8_s4")
    laws = {law.layout: law for law in hw.execution.staging_laws
            if law.dtype_key == "s4" and law.packing == "prepacked"}
    line = hw.memory.cache_line_bytes
    # One full cache line holds 2*line nibbles. Include a one-column tail.
    nt = laws["nt"]
    assert _coalescing_bytes(hw.memory, replace(q, N=2*line+1), atom, nt, 2*line) == (2*line-1)*line
    assert _coalescing_bytes(hw.memory, replace(q, K=2*line), atom, nt, 64) == 0
    assert _coalescing_bytes(hw.memory, q, atom, laws["col_panel64"], 64) == 0
    plan = solve_hardware_plan(hw, q)
    assert (plan.atom_tag, plan.layout, plan.staging_mode) == ("s8_s4", "col_panel64", "direct_global")
    assert plan.guardrails == check_hardware_guardrails(hw, plan, q)
    assert plan.guardrails and all(passed for _, passed in plan.guardrails)


@pytest.mark.parametrize("m,proj_groups,out_groups", [(1, 2, 2), (4, 8, 8), (8, 8, 4)])
def test_projection_schedules(m, proj_groups, out_groups):
    proj, out = proj6_w4a8_schedule(m), o_proj_w4a8_schedule(m)
    assert (proj.split_k, proj.simdgroups, proj.double_buffer_x) == (4, proj_groups, m > 1)
    assert (out.split_k, out.simdgroups, out.double_buffer_x) == (6, out_groups, False)
    for sched in (proj, out):
        assert (sched.layout, sched.matmul_engine, sched.sync_mode) == ("col_panel64", "nax", "ltw_slab")


@pytest.mark.parametrize("chunks,proj_split,out_split", [(1, 1, 1), (10, 2, 2), (9, 3, 3),
                                                         (8, 4, 4), (6, 3, 6), (12, 4, 6)])
def test_small_piece_schedules(chunks, proj_split, out_split):
    for build, split in ((proj6_w4a8_schedule, proj_split), (o_proj_w4a8_schedule, out_split)):
        sched = build(4, k=32*chunks)
        assert sched.split_k == split
        assert sched.sync_mode == ("none" if split == 1 else "ltw_slab")


@pytest.mark.parametrize("bias", [False, True])
def test_paired_coefficient_abi(bias):
    tail = (("q_scale", (24, 128)), ("rel_scale", (24, 16)), ("config", (5,)),
            ("k_taps", (4, 1024)), ("k_bias", (1024,)), ("v_taps", (4, 1024)), ("v_bias", (1024,)))
    if not bias:
        tail = tuple(t for t in tail if not t[0].endswith("_bias"))
    legacy = (("sq", (6552,)), ("sk", (1024,)), ("sv", (1024,))) + tail
    assert proj6_coeff_layout(bias) == proj6_coeff_layout(bias, codec="w8a8_nax", split_k=4) == legacy
    affine = (("sq", (4, 6552)), ("bq", (4, 6552)), ("sk", (4, 1024)), ("bk", (4, 1024)),
              ("sv", (4, 1024)), ("bv", (4, 1024)))
    assert proj6_coeff_layout(bias, codec=W4, split_k=4) == affine + tail
    for invalid in (True, 0, -1, 1.5):
        with pytest.raises(ValueError):
            proj6_coeff_layout(bias, codec=W4, split_k=invalid)


@pytest.mark.parametrize("codec,expected,wrong", [(W4, "float32", "int32"), ("w8a8_nax", "int32", "float32")])
@pytest.mark.parametrize("paired", [True, False])
def test_ltw_scratch_depends_on_contract(codec, expected, wrong, paired):
    sched = proj6_w4a8_schedule(4) if paired else o_proj_w4a8_schedule(4)
    arch = QuantizedContract(codec, split_k=sched.split_k)
    name, params = "o_proj_int32_splitk_conv_res", dict(m=4, k=3072, n=2304)
    if paired:
        arch = SegmentedGridUnion((arch,)*3, (103, 119, 135))
        name, params = "proj6_post_qkv_n64", dict(m=4, k=2304)
    if codec == W4:
        params["codec"] = codec
    spec = kernel_signature(name, arch, (), (), sched, params, lpt_families=(),
                            slab_words=BACKING_WORDS, stride=STRIDE)
    spec = replace(spec, threads=32*sched.simdgroups, tg_stride=32*sched.simdgroups)
    scratch, = spec.outputs
    assert (scratch.name, scratch.dtype) == ("scratch", expected)
    assert _abi(spec, sched) == 3
    with pytest.raises(VerificationError, match="LTW scratch"):
        _abi(replace(spec, outputs=(replace(scratch, dtype=wrong),)), sched)
    if paired:
        full = replace(spec, inputs=spec.inputs + tuple(TensorSpec(f"field{i}", "float32", (8,))
                                                       for i in range(27)))
        assert _abi(full, sched) == 30
        with pytest.raises(VerificationError, match="buffer limit"):
            _abi(replace(full, injected_shape_stride_meta=1), sched)
