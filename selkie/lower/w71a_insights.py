"""Offline Wave 71 receipt, search hints and portable hardware facts."""
from dataclasses import dataclass, replace
from functools import cache
import json
from pathlib import Path
from sys import float_info

from ..hw_knowledge import HardwareKnowledge, PlatformKnowledge, hw_from_nvidia_table
from ..insights_contracts import (
    CandidateOrderPrior, FieldRef, MinimaxRegretCertificate, PredicateAnd,
    PredicateCompare, PredicateOr, PredicatedDominancePruner, RobustInsightBank,
)
from ..model_sim import EXTENDED_HARDWARE_PROFILES
from ..target import HETEROGENEOUS_PROFILES, TargetProfile
from .launch_geometry import ChipletTopology

# SHA-256 of wave71_falsifier/summary.json, release_v040 4a00988, MI300X VF.
WAVE71_FALSIFIER_PROVENANCE_DIGEST = "8be744c178f73a0a63737d679f44c999f74663b5412c5a1d7eb485113fffe8da"


@cache
def default_wave71_insight_bank() -> RobustInsightBank:
    digest = WAVE71_FALSIFIER_PROVENANCE_DIGEST
    gfx = PredicateCompare("==", FieldRef("arch"), "gfx942")
    mfma = PredicateCompare("==", FieldRef("atom_kind"), "mfma_16x16x16")

    def rule(name, loser, winner, margin, *conditions):
        predicate = conditions[0] if len(conditions) == 1 else PredicateAnd(conditions)
        return PredicatedDominancePruner(name, loser, winner, predicate, margin, digest)

    def prior(name, motif, gain, *candidates):
        return CandidateOrderPrior(name, "gfx942:" + motif, candidates, digest, expected_gain_ratio=gain)

    def certificate(candidate, slices, *, exact=False, structural=False):
        # Zero *observed* slowdown relative to rho0 only on these receipt slices.
        # No KL measurement for reassociated reductions. Fail closed on finite budgets.
        return MinimaxRegretCertificate(
            "w71_" + candidate, candidate, "gfx942_f1_f4", slices, 0.,
            0. if exact else float_info.max,
            "structural_hard" if structural else "distribution_bounded",
            not structural, None if structural else "canonical_rho0", digest)

    return RobustInsightBank(
        pruners=(
            rule("f1b_prune_moe_mfma_bm8", "moe_mfma_bm8", "moe_mfma_bm16", .3256,
                 PredicateCompare("==", FieldRef("op_kind"), "moe_grouped_gemm"), mfma),
            rule("f2_prune_gfx942_stream_nt_mfma_or_b16", "stream_cs_nt", "default", .007, gfx,
                 PredicateOr((mfma, PredicateCompare(">=", FieldRef("batch"), 16)))),
            rule("f2_prune_stream_nt_reuse", "stream_cs_nt", "default", .007,
                 PredicateCompare(">=", FieldRef("r_intra"), 2)),
            rule("f3b_prune_gfx942_nonpow2_split7", "v2h4_s7", "v2h4_s8", .0355, gfx,
                 PredicateCompare("==", FieldRef("op_kind"), "flash_decode")),
            rule("f3c_prune_gfx942_magic_bias", "magic_bias", "native_cvt", 2 / 17, gfx),
            rule("f3d_prune_gemv_small_batch_swizzle", "domain_swizzle_on", "domain_swizzle_off",
                 .0139, PredicateCompare("==", FieldRef("atom_kind"), "gemv"),
                 PredicateCompare("<=", FieldRef("batch"), 4)),
        ),
        priors=(
            prior("f2_mi300x_gemv_b1", "gemv:b1", 1.0176, "stream_cs_nt", "default"),
            prior("f3a_mi300x_oproj_b64", "dense_gemm:o_proj:b64", 1.5825, "64x32_s4_xcd",
                  "32x16_s1_256t_xcd", "32x16_s1_128t_xcd", "64x16_s1_xcd"),
            prior("f3b_mi300x_attn_b16", "flash_decode:b16", 1.0748, "v2h4_s8", "v2h2_s8", "cta0_s1"),
            prior("f3b_mi300x_moe_attn_b64", "flash_decode:moe:b64", 1.0369, "cta1_s1", "cta0_s1"),
        ),
        certificates=(
            certificate("64x32_s4_xcd", ("llama_o_proj_b64", "qwen30b_o_proj_b64")),
            certificate("cta1_s1", ("qwen30b_b64",), exact=True),
            certificate("mat_bf16_finite", ("finite_fp16_nibbles", "endpoint_checked"),
                        exact=True, structural=True),
            certificate("v2h4_s8", ("llama_b16", "qwen30b_b16")),
        ))


@dataclass(frozen=True, slots=True)
class TargetHardware:
    arch: str
    cores: int
    l2_bytes: int
    dram_read_gbs: float
    dram_write_gbs: float
    matrix_tops: float
    vector_tops: float
    issue_us: float
    serial_drain_us: float
    knowledge: HardwareKnowledge | PlatformKnowledge
    coherent_1tg_gbs: float | None = None
    supports_split_k: bool = True


@cache
def _mi300x():
    # The discrete GPU tables share a schema (also used by fusion_cost).
    table = json.loads((Path(__file__).parents[1] / "tables/amd_gfx942_mi300x.json").read_text())
    hw = hw_from_nvidia_table(table, table["profiles"]["mi300x_gfx942"])
    return replace(hw, schedule_arch=table["arch"])


def resolve_target_hardware(target) -> TargetHardware:
    """Resolve only offline records. Unknown SKUs must never trigger probing."""
    if isinstance(target, TargetHardware):
        return target
    if isinstance(target, str):
        if target == "cpu":
            target = HETEROGENEOUS_PROFILES["apple10_cpu_ane"].knowledge
        elif target == "mi300x_gfx942":
            target = _mi300x()
        elif target in EXTENDED_HARDWARE_PROFILES:
            target = EXTENDED_HARDWARE_PROFILES[target]
        else:
            raise ValueError(f"unknown offline target {target!r}")
    if isinstance(target, PlatformKnowledge):
        engine = next(e for e in target.engines if e.pool)
        pool = engine.pool[0]
        rates = {r.key: r.tops for r in engine.gemm_tops}
        workers = pool.workers[-1]
        return TargetHardware("cpu", workers, pool.slc_bytes,
                              pool.dram_read_gbs, pool.dram_write_gbs, max(rates.values()),
                              rates.get("fp32", min(rates.values())), pool.barrier_fast_us,
                              pool.barrier_wide_us, target, coherent_1tg_gbs=None,
                              supports_split_k=workers > 1)
    if isinstance(target, TargetProfile):
        hw, arch = target.knowledge, target.schedule_arch or target.key.arch
    elif isinstance(target, HardwareKnowledge):
        hw, arch = target, target.schedule_arch or "generic"
        # The shared table loader predates schedule_arch. Only recover a
        # missing identity on matching execution records, never by CU count alone.
        if arch == "generic":
            if hw.execution.warp_size == 64 and hw.execution == _mi300x().execution:
                arch = "gfx942"
            else:
                arch = next((p.key.arch for p in EXTENDED_HARDWARE_PROFILES.values()
                             if p.hw is not None and p.hw.execution == hw.execution), arch)
    else:
        raise TypeError("expected a SKU, target profile or hardware/platform knowledge")
    main, outer = hw.memory.main_level(), hw.memory.outer_cache()
    atoms = tuple(a for a in hw.atoms if not a.is_emulated) or hw.atoms
    rates = {a.b_dtype: a.sustained_tops for a in atoms}
    return TargetHardware(arch, hw.execution.cores, outer.full_hit_bytes if outer else 0,
                          main.read_gbs, main.write_gbs, rates.get("bf16", max(rates.values())),
                          rates.get("fp32", min(rates.values())), hw.sync.issue_us,
                          hw.sync.serial_drain_us, hw,
                          coherent_1tg_gbs=hw.memory.coherent_1tg_gbs,
                          supports_split_k=hw.execution.cores > 1 or hw.execution.supports_split_k_single_core)


def chiplet_topology_for_target(target) -> ChipletTopology:
    hw = resolve_target_hardware(target)
    if hw.arch == "gfx942" and hw.cores == 304:
        return ChipletTopology(8, 4 << 20, 256 << 20, supports_domain_swizzle=True)
    if hw.arch == "apple10" and hw.knowledge.execution.dies > 1:
        return ChipletTopology(2, max(1, hw.l2_bytes // 2), hw.l2_bytes)
    return ChipletTopology(1, max(1, hw.l2_bytes or 1 << 20), 0)
