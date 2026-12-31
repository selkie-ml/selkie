"""Flat profile edits must preserve independent hardware observations."""
from dataclasses import replace

import pytest

from selkie.target import (REFERENCE_TARGET_PROFILES, SYNTHETIC_M5U_PROFILE, TargetProfile,
                           replace_profile_consistent)


def test_flat_edits_keep_rich_profile_consistent():
    p = REFERENCE_TARGET_PROFILES["m5_ultra_80c"]
    original = p.hw
    matrix = dict(p.matrix_tops) | {"s8": 200.}
    updated = replace_profile_consistent(
        p, key=replace(p.key, cores=64, dies=1), warp_size=16, max_threads=512,
        max_vgprs=96, max_bindings=24, ram_bytes=128 << 30, shared_bytes=24 << 10,
        cache_bytes=144 << 20, cache_gbs=2050., dram_read_gbs=810., dram_write_gbs=730.,
        dram_rw_gbs=740., bw_coh_1tg_gbs=31., alu_f32_tops=30., matrix_tops=tuple(matrix.items()),
        issue_us=.2, serial_drain_us=2., scope_us=.02, enc_switch_us=0., graph_us=3.3,
        event_us=.25, has_pdl=True)
    hw = updated.hw
    staging = tuple(replace(law, realized_tops=law.realized_tops * (200. / p.matrix_rate_exact("s8")))
                    if law.dtype_key == "s8" else law for law in original.execution.staging_laws)
    assert {law.layout: law.realized_tops for law in hw.execution.staging_laws if law.dtype_key == "s4"} == {
        "nt": 212., "col_panel64": 212.}
    assert hw.execution == replace(original.execution, cores=64, dies=1, warp_size=16,
                                   max_threads_per_group=512, max_regs_per_thread=96,
                                   max_bindings=24, staging_laws=staging)
    assert hw.memory.main_level() == replace(
        original.memory.main_level(), full_hit_bytes=128 << 30, partial_hit_tail_bytes=128 << 30,
        read_gbs=810., write_gbs=730., rw_gbs=740.)
    assert hw.memory.scratchpad() == replace(original.memory.scratchpad(), alloc_cap_bytes=24 << 10)
    assert hw.memory.outer_cache() == replace(
        original.memory.outer_cache(), full_hit_bytes=144 << 20, partial_hit_tail_bytes=144 << 20,
        read_gbs=2050., write_gbs=2050., rw_gbs=2050.)
    assert hw.memory.coherent_1tg_gbs == 31.
    assert hw.sync == replace(original.sync, issue_us=.2, eager_dispatch_us=.2, serial_drain_us=2.,
                              scope_us=.02, enc_switch_us=0., graph_launch_us=3.3,
                              event_us=.25, has_pdl=True)
    assert hw.dvfs is original.dvfs
    atoms = {atom.tag: atom for atom in hw.atoms}
    assert atoms["s8"].sustained_tops == 200.
    assert atoms["fp32"].resident_tops == 30.
    assert atoms["s8_s4"] is next(a for a in original.atoms if a.tag == "s8_s4")
    assert TargetProfile.from_dict(updated.to_dict()) == updated
    assert p.hw is original and p.key.cores == 80
    with pytest.raises(ValueError, match="inconsistent hardware limit"):
        replace(p, key=updated.key)


def test_profile_edits_preserve_legacy_and_update_explicit_memory():
    p = SYNTHETIC_M5U_PROFILE
    assert replace_profile_consistent(p, issue_us=.2) == replace(p, issue_us=.2)
    p = REFERENCE_TARGET_PROFILES["tpu_v6e_1"]
    caps = replace(p.tpu, mosaic_limit_bytes=32 << 20, vmem_gbs=15000., dma_overlap_eff=.5,
                   mxu_dim=128)
    updated = replace_profile_consistent(p, tpu=caps)
    assert updated.shared_bytes == 32 << 20
    assert updated.hw.memory.scratchpad() == replace(
        p.hw.memory.scratchpad(), alloc_cap_bytes=32 << 20, dma_overlap_eff=.5,
        read_gbs=15000., write_gbs=15000., rw_gbs=15000.)
    assert updated.hw.memory.host_level() == p.hw.memory.host_level()
    assert all(a.atom_m == a.atom_n == a.atom_k == 128 for a in updated.hw.atoms
               if a.operand_spaces == ("scratchpad",))
    assert all(law.best_k_step == 128 for law in updated.hw.execution.staging_laws)
    reduced = replace_profile_consistent(updated, shared_bytes=16 << 20)
    assert reduced.tpu.mosaic_limit_bytes == reduced.hw.memory.scratchpad().alloc_cap_bytes == 16 << 20
    with pytest.raises(ValueError, match="shared_bytes"):
        replace_profile_consistent(p, tpu=caps, shared_bytes=16 << 20)


def test_matrix_edits_preserve_other_probes_and_lift_new_formats():
    p = REFERENCE_TARGET_PROFILES["tesla_t4_sm75"]
    before = next(a for a in p.hw.atoms if a.tag == "s8_s32")
    matrix = dict(p.matrix_tops) | {"s8_s32": 80., "s8_i4_16x64x128_indep8": 42.}
    updated = replace_profile_consistent(p, matrix_tops=tuple(matrix.items()))
    atoms = {a.tag: a for a in updated.hw.atoms}
    assert atoms["s8_s32"] == replace(before, sustained_tops=80.)
    added = atoms["s8_i4_16x64x128_indep8"]
    assert (added.atom_m, added.atom_n, added.atom_k) == (16, 64, 128)
    assert (added.b_dtype, added.w_bytes_per_elem, added.sustained_tops) == ("s4", .5, 42.)
