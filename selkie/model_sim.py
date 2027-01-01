"""Offline, shape-only pricing of immutable model specifications."""
from collections import Counter, OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from graphlib import TopologicalSorter
from hashlib import sha256
import json
from math import ceil, isfinite, prod
from pathlib import Path
from threading import Lock
from types import MappingProxyType

from ._schedule import Schedule
from .contracts import DraftKLNeutral, require
from .dsl import (
    AttentionTileContract, CODEC_REGISTRY, CausalSlicePlan, DeploymentOverlay, ExpertLoadStats,
    StratifiedPartition, SyncContract,
    _tensor_bytes, codec_weight_nbytes, derive_loop_topology, estimate_unique_experts,
    verify_overlay_structure,
)
from .hw_knowledge import HardwareKnowledge, harmonic_cache_hit_rate
from .ir import _operation_parents, ModelSpec, OpNode, StateSlot, TensorSpec, WeightSpec
from .probe import probe
from .schedule import NVIDIA_ARCHES, is_schedule_arch, load_nvidia_table, schedule_arch, schedule_backend
from .sim import (MoePrunePolicy, OpSpec, PlatformReport, SelkieSim, TpuStage, _coerce_physical_overlay,
                  expected_unique_experts, global_flash_splits, resolve_moe_prune_policy)
from .target import (HARDWARE_PROFILES, NVIDIA_SKU_ALIASES, REFERENCE_TARGET_PROFILES,
                     TPU_HARDWARE_PROFILES, CalibrationCoeffs, DeviceKey, HardwareProfile,
                     PhysicalCalibrationOverlay, SkuFingerprint, TargetProfile, TpuCapabilities,
                     _projection, flat_drain_us,
                     load_hardware_profile, nvidia_profile_from_table, replace_profile_consistent)


SUPPORTED_CODECS = ("bf16", "w8a8", "w4a8", "mxfp8", "q4_g64", "nvfp4")
OP_FAMILIES = ("dense", "moe", "attention", "deltanet", "ple", "norm_act", "lm_head", "overheads")


DEFAULT_PROJECTION_CHIPS = (
    "m5_ultra_80c", "m5_ultra_64c", "m5_max_40c", "m5_pro_20c",
    "m4_max_40c", "m4_pro_20c", "m3_max_40c", "tpu_v6e_1", "tpu_v5e_1", "a100_sm80",
)
ALL_PROJECTION_CHIPS = (*DEFAULT_PROJECTION_CHIPS[:8], "tpu_v6e_4", *DEFAULT_PROJECTION_CHIPS[8:],
                        "rtx4090_sm89", "h100_sm90", "b200_sm100")
TARGET_ALIASES: MappingProxyType[str, str] = MappingProxyType({
    "m5u": "m5_ultra_80c", "m5_ultra": "m5_ultra_80c", "m5u_80c": "m5_ultra_80c",
    "m5u_64c": "m5_ultra_64c", "m5_max": "m5_max_40c", "m5_pro": "m5_pro_20c",
    "m4_max": "m4_max_40c", "m4_pro": "m4_pro_20c", "m3_max": "m3_max_40c",
    "tpu_v6e": "tpu_v6e_1", "v6e": "tpu_v6e_1", "tpu_v5e": "tpu_v5e_1", "v5e": "tpu_v5e_1",
    "t4": "tesla_t4_sm75", "sm75": "tesla_t4_sm75", "l4": "l4_sm89", "b300": "b300_288gb_sm100",
    "a100": "a100_sm80", "sm80": "a100_sm80", "rtx4090": "rtx4090_sm89", "sm89": "rtx4090_sm89",
    "h100": "h100_sm90", "sm90": "h100_sm90", "b200": "b200_sm100", "sm100": "b200_sm100",
    "sm103": "b300_mig1g_sm103", "sm_103": "b300_mig1g_sm103",
})


def resolve_profile(target="auto", *, probe_fn=None) -> TargetProfile:
    if isinstance(target, TargetProfile):
        return target
    if isinstance(target, HardwareKnowledge):
        return _profile_from_hw(target)
    if isinstance(target, str):
        key = target.strip().lower().replace("-", "_")
        profile = EXTENDED_HARDWARE_PROFILES.get(TARGET_ALIASES.get(key, key))
        if profile is not None:
            return profile
    return (probe_fn or probe)(target)


@lru_cache(64)
def _profile_from_hw(hw: HardwareKnowledge) -> TargetProfile:
    """Project measured resources into the flat simulator ABI without probing."""
    e, mem, sync = hw.execution, hw.memory, hw.sync
    main, cache, scratch = mem.main_level(), mem.outer_cache(), mem.scratchpad()
    shared = (scratch.alloc_cap_bytes or scratch.full_hit_bytes) if scratch else 1
    alu = next((a.resident_tops for a in hw.atoms if a.tag == "fp32"), None)
    if alu is None:
        raise ValueError("whole-model simulation requires a scalar fp32 rate")
    rates = tuple((a.tag, a.sustained_tops) for a in hw.atoms)
    caps = None
    if e.requires_explicit_staging and any(
            law.mode == "vmem_dma_double_buf" for law in e.staging_laws):
        host = mem.host_level()
        if scratch is None:
            raise ValueError("explicit DMA requires a scratchpad")
        d = max(a.atom_m for a in hw.atoms)
        rates = tuple((f"{a.a_dtype}_issued_{d}x{d}x{d}", a.sustained_tops)
                      for a in hw.atoms if a.atom_m == d and a.a_dtype == a.b_dtype)
        caps = TpuCapabilities(
            scratch.full_hit_bytes, shared, d, 1, scratch.read_gbs, scratch.dma_overlap_eff,
            host.full_hit_bytes if host else 1, h2d_gbs=host.read_gbs if host else None,
            chips=prod(hw.mesh), mesh=hw.mesh, ici_bw_gbs=hw.ici_bw_gbs, ici_latency_us=hw.ici_latency_us,
            d2h_gbs=host.write_gbs if host else None, h2d_latency_us=host.latency_us if host else None,
            vpu_tops=(("f32", alu), ("fp32", alu), ("unpack", alu), ("exp", alu/4)))
    identity = sha256(json.dumps(asdict(hw), sort_keys=True, allow_nan=False).encode()).hexdigest()
    key = DeviceKey("synthetic", identity, "offline", "opaque", e.cores, e.dies, "full",
                    "offline", "offline", "offline", "offline", "offline", (), 1, 1)
    profile = TargetProfile(
        key, e.warp_size, e.max_threads_per_group, shared, e.max_regs_per_thread,
        e.max_bindings, main.full_hit_bytes, sync.has_pdl,
        main.read_gbs, main.write_gbs, main.rw_gbs, cache.full_hit_bytes if cache else None,
        cache.read_gbs if cache else None, (), alu, rates, mem.coherent_1tg_gbs,
        sync.issue_us, flat_drain_us(sync.issue_us, sync.serial_drain_us), sync.scope_us,
        None if caps else sync.enc_switch_us, sync.graph_launch_us, sync.event_us,
        (("heavy", 1),), (), tpu=caps, hw=hw, schedule_arch=hw.schedule_arch)
    arch = schedule_arch(profile)
    return replace(profile, schedule_arch=arch) if is_schedule_arch(arch) else profile


def backend_for_profile(profile: TargetProfile) -> str:
    return schedule_backend(profile) or profile.key.backend


_draft_reference = ContextVar("draft_reference", default=None)


@contextmanager
def calibrated_draft_profile(reference: ModelSpec):
    """Opt in to replaying fixed sparse decode measurements for an exact graph.

    The caller supplies the graph used for calibration. Bindings are local to
    the current context, and names alone never select a measured profile.
    """
    if not isinstance(reference, ModelSpec) or reference.max_batch != 1:
        raise ValueError("Expected a single-stream reference graph")
    token = _draft_reference.set(reference)
    try:
        yield
    finally:
        _draft_reference.reset(token)


def is_calibrated_draft_spec(spec) -> bool:
    reference = _draft_reference.get()
    return reference is not None and isinstance(spec, ModelSpec) and (
        spec is reference or replace(spec, name=reference.name) == reference)


def _has_calibrated_geometry(summary):
    """Check the binding in this context even when a graph summary is cached."""
    return is_calibrated_draft_spec(summary.spec)


def _catalog():
    profiles = {**REFERENCE_TARGET_PROFILES, **HARDWARE_PROFILES, **TPU_HARDWARE_PROFILES}
    for arch in NVIDIA_ARCHES:
        for sku in load_nvidia_table(arch)["profiles"]:
            profiles[sku] = nvidia_profile_from_table(sku)
    for sku in NVIDIA_SKU_ALIASES:
        profiles[sku] = nvidia_profile_from_table(sku)
    profiles["tesla_t4_sm75"] = REFERENCE_TARGET_PROFILES["tesla_t4_sm75"]
    # Reuse the synthetic key, cache sweep and signed join observations from target.
    for sku, cores, arch, *rates in (
        ("m4_pro_20c", 20, "apple9", 24, 24, 215., 195., 202., 540., 5.5,
         (3., 2.75, 2.5), .45, 6., .43, 28.),
        ("m3_max_40c", 40, "apple9", 64, 48, 330., 300., 312., 860., 9.5,
         (5.2, 4.8, 4.3), .48, 6.2, .45, 26.),
    ):
        if sku in profiles:
            continue
        p = _projection(sku, cores, 1, arch, *rates)
        profiles[sku] = replace(p, max_vgprs=80)
    return MappingProxyType(profiles)


EXTENDED_HARDWARE_PROFILES: MappingProxyType[str, TargetProfile] = _catalog()


@dataclass(frozen=True, slots=True)
class ArchLaws:
    arch: str
    atom_m: int
    atom_n: int
    direct_device_preferred: bool
    staging_policy: str
    swizzle_rows: int
    swizzle_llc_boost: float
    max_accum_ilp: int
    manual_loop_k_min: int
    dynamic_k_in_loop_forbidden: bool
    fp32_accum_tax: float
    relaxed_f32_gain: float
    min_atoms_per_simdgroup: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def arch_laws(profile: TargetProfile | str) -> ArchLaws:
    return _arch_laws(resolve_profile(profile))


@lru_cache(128)
def _geometry_hw(p):
    """Legacy unified probes timed whole panels. Recover native atom geometry."""
    hw = p.knowledge
    if hw.schedule_arch and hw.memory.unified_host_memory and not hw.execution.staging_laws:
        # Flat probes retain the instruction family even after anonymization.
        # Do not select an arbitrary reference when geometry is ambiguous.
        matches = [ref.hw for ref in REFERENCE_TARGET_PROFILES.values()
                   if ref.hw.memory.unified_host_memory and schedule_arch(ref) == hw.schedule_arch]
        if len(matches) == 1:
            return matches[0]
    return hw


@lru_cache(128)
def _arch_laws(p):
    arch = schedule_arch(p)
    hw = _geometry_hw(p)
    limits = hw.execution
    atom = next((a for a in hw.atoms if not a.is_emulated and a.atom_k > 1), None)
    m, n = (atom.atom_m, atom.atom_n) if atom else (1, 1)
    ilp = limits.max_safe_ilp
    if p.tpu is not None:
        return ArchLaws(arch, m, n, False, "vmem_async_dma", 0, 1., ilp, m, False, 0., 1.)
    best = max((law for law in limits.staging_laws if law.fused_epilogue is not True),
               key=lambda law: law.realized_tops, default=None)
    if hw.memory.unified_host_memory:
        direct = best.mode == "direct_global" if best else any(
            a.atom_k > 1 and "direct" in a.operand_spaces for a in hw.atoms)
        policy = "direct_device_l1" if direct else "threadgroup_sram"
        spill = limits.k_call_spill_bytes > 0
        rates = {a.tag: a.sustained_tops for a in hw.atoms}
        strict = rates.get("fp32_strict", p.alu_f32_tops)
        paired = limits.max_bindings <= 32 and (m, n) == (16, 16)
        return ArchLaws(arch, m, n, direct, policy, 8 if direct else 4,
                        98.4/93.3 if direct else 1., ilp, 256 if spill else 32,
                        spill, 0., rates.get("fp32_relaxed", strict) / strict,
                        min_atoms_per_simdgroup=2 if paired else 0)
    scratch = hw.memory.scratchpad()
    direct = best is not None and best.mode == "direct_global"
    policy = "cp_async_smem" if scratch and scratch.async_copy else "threadgroup_sram"
    return ArchLaws(arch, m, n, direct, "direct_device" if direct else policy,
                    8, 1.05, ilp, 32, False, 0., 1.)


@dataclass(frozen=True, slots=True)
class ArchGuardrailReport:
    checks: tuple[tuple[str, bool], ...]
    reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return all(ok for _, ok in self.checks)

    @property
    def failures(self) -> tuple[str, ...]:
        return tuple(name for name, ok in self.checks if not ok)

    @property
    def namespaced_checks(self) -> tuple[tuple[str, bool], ...]:
        return tuple((f"arch.{name}", ok) for name, ok in self.checks)

    def to_dict(self) -> dict:
        return dict(asdict(self), passed=self.passed, failures=self.failures,
                    namespaced_checks=self.namespaced_checks)


def check_arch_guardrails(
    profile: TargetProfile | str, *, tile_m: int = 16, tile_n: int = 64,
    simdgroups: int = 2, accum_ilp: int = 1, manual_k_loop: bool = False,
    k_per_call: int = 256, dynamic_k_in_loop: bool = False,
) -> ArchGuardrailReport:
    if any(type(x) is not int or x < 1 for x in (tile_m, tile_n, simdgroups, accum_ilp, k_per_call)):
        raise ValueError("Expected positive tile, SIMD group, accumulator and K extents")
    if type(manual_k_loop) is not bool or type(dynamic_k_in_loop) is not bool:
        raise ValueError("Expected boolean K loop options")
    laws = arch_laws(profile)
    reasons = []
    if manual_k_loop and k_per_call < laws.manual_loop_k_min:
        reasons.append(f"G9 manual K loop requires at least {laws.manual_loop_k_min} per call")
    if dynamic_k_in_loop and laws.dynamic_k_in_loop_forbidden:
        reasons.append("G9 dynamic K inside a loop is forbidden")
    k_failures = len(reasons)
    atoms = max(1, (tile_m // laws.atom_m) * (tile_n // laws.atom_n))
    if laws.min_atoms_per_simdgroup:
        groups = max(1, atoms // laws.min_atoms_per_simdgroup)
        if simdgroups > groups:
            reasons.append(f"G10 tile allows at most {groups} SIMD groups")
    if accum_ilp > laws.max_accum_ilp:
        reasons.append(f"G10 accumulator ILP exceeds {laws.max_accum_ilp}")
    checks = (("G9", not k_failures), ("G10", len(reasons) == k_failures))
    return ArchGuardrailReport(checks, tuple(reasons))


def matrix_tile_m(profile: TargetProfile | str, m: int) -> int:
    return _tile_m(arch_laws(profile).atom_m, m)


def _tile_m(atom_m, m):
    return max(atom_m, 8 if m <= 8 else 16 if m <= 16 else 32)


def col_panel64_penalty(profile: TargetProfile | HardwareKnowledge | str, m: int, *,
                        fused_epilogue: bool = False) -> float:
    """Time ratio panel/NT. Fused decode shares lines across adjacent outputs."""
    if type(m) is not int or m < 1 or type(fused_epilogue) is not bool:
        raise ValueError("expected positive width and boolean fusion flag")
    p = resolve_profile(profile)
    laws = _arch_laws(p)
    if not _geometry_hw(p).memory.unified_host_memory or not laws.direct_device_preferred:
        return 1.
    if fused_epilogue and m <= laws.atom_m:
        return _geometry_hw(p).fused_panel_ratio
    if m < 4:
        return 1.
    return 1.24 if m <= 16 else 1.18 if m >= 64 else 1.21


def _apple_projection_base(p):
    if p.hw is not None or not p.projection_fixture:
        return None
    base = next((f for f in HARDWARE_PROFILES.values() if f.projection_fixture == p.projection_fixture), None)
    if base is None or dict(base.matrix_tops).keys() != dict(p.matrix_tops).keys():
        return None
    key = p.key
    if key.backend == "synthetic" and key.device_uuid == base.key.device_uuid:
        return base
    # A retained marker also identifies an unmodified fixture after full
    # anonymization. Partial identity edits cannot certify a measurement.
    if (key.backend not in ("synthetic", "metal4_nax", "metal3_simdgroup", "cuda_cute", "tpu_pallas")
            and not is_schedule_arch(key.arch) and key.sku not in HARDWARE_PROFILES
            and key.device_uuid != base.key.device_uuid
            and (key.cores, key.dies) == (base.key.cores, base.key.dies)
            and p.matrix_tops == base.matrix_tops and p.alu_f32_tops == base.alu_f32_tops):
        return base
    return None


@lru_cache(128)
def _tiers(p):
    hw = p.knowledge
    direct = hw.memory.unified_host_memory and _arch_laws(p).direct_device_preferred
    bf_scale = int_scale = 1.
    alu = p.alu_f32_tops
    base = _apple_projection_base(p) if direct else None
    if base:
        # Legacy Apple fixtures predate the reference dtype sweep. Scale its
        # rates by core count and preserve each resource's sensitivity edits.
        hw = _geometry_hw(p)
        fraction = p.key.cores / hw.execution.cores
        bf_scale = fraction * p.matrix_rate("bf16") / base.matrix_rate("bf16")
        int_scale = fraction * p.matrix_rate("s8") / base.matrix_rate("s8")
        alu = next(a.resident_tops for a in hw.atoms if a.tag == "fp32") * fraction * alu / base.alu_f32_tops
    rates = {}
    for atom in hw.atoms:
        rate = atom.sustained_tops * (int_scale if atom.a_dtype == "s8" else bf_scale)
        rates[atom.tag] = rate
        rates.setdefault(atom.a_dtype, rate)
        if atom.a_dtype == "s8" and atom.b_dtype == "s4":
            rates["s8_s4"] = rate
    bf = rates.get("bf16", rates.get("fp16", alu))
    signed = rates.get("s8", bf)
    strict = rates.get("fp32_strict", alu)
    relaxed = rates.get("fp32_relaxed", strict)
    # Encoded formats without a matching atom unpack to a supported input.
    tiers = dict(bf16=bf, w8a8=signed, w4a8=rates.get("s8_s4", .875*signed),
                 mxfp8=rates.get("fp8", bf) * (.91 if direct else 1.),
                 q4_g64=bf * (.973 if direct else 1. if p.tpu else .95),
                 nvfp4=rates.get("fp4", bf * (.865 if direct else 1.)))
    tiers.update(f32_alu=alu, f32_strict=strict, f32_relaxed=relaxed,
                 fp32_alu=alu, fp32_strict=strict, fp32_relaxed=relaxed,
                 f32=strict, fp32=strict, fp16=rates.get("fp16", bf),
                 fp8=rates.get("fp8", bf), fp8_e4m3fn=rates.get("fp8", bf),
                 e4m3=tiers["mxfp8"], e5m2=tiers["mxfp8"], e2m1=tiers["nvfp4"])
    for src in ("bf16", "fp16"):
        for dst in ("bf16", "fp16", "fp32"):
            tiers[f"{src}_{dst}"] = rates.get(f"{src}_{dst.replace('fp', 'f')}", tiers[src])
    return tiers


def dtype_pair_tiers(profile: TargetProfile | str) -> dict[str, float]:
    """Realized or projected matrix TOP/s by operand format and accumulator."""
    return _tiers(resolve_profile(profile)).copy()


def dtype_pair_tops(profile: TargetProfile | str, codec: str) -> float:
    tiers = _tiers(resolve_profile(profile))
    try:
        return tiers[codec]
    except KeyError as error:
        raise ValueError(f"Unsupported matrix codec {codec!r}") from error


_WIDTH = {"bf16": 2, "fp16": 2, "f32": 4, "fp8_e4m3fn": 1, "fp8": 1}
_REPACK = {"dense_w8a8", "qkv_split_ogate", "lm_head", "moe_nvfp4_gu", "moe_nvfp4_down",
           "moe_mxfp8_gu", "moe_mxfp8_down"}


def codec_bytes_per_elem(codec: str, scale_dtype: str = "float16") -> float:
    """Asymptotic bandwidth cost. W8 row scales and padding need the actual shape."""
    layout = CODEC_REGISTRY.get("fp8_e4m3fn" if codec == "fp8" else codec)
    if layout is None:
        raise ValueError(f"Unsupported codec {codec!r}")
    if not layout.group_size:
        return layout.bits / 8
    return codec_weight_nbytes((1, layout.group_size), codec, scale_dtype) / layout.group_size


def _quantizable(w):
    if w.placement == "host_ram" or len(w.shape) < 2 or w.repack_role == "ple_table":
        return False
    if w.repack_role in _REPACK:
        return True
    name = w.name.removesuffix(".weight").rsplit(".", 1)[-1]
    if name.endswith("router") or name in ("shared_expert_gate", "static_ids", "alpha", "bias"):
        return False
    if name in ("a", "b") and min(w.shape) <= 128:
        return False
    return prod(w.shape) >= 65536


def _weight_codec(w, codec_override):
    return codec_override if codec_override and _quantizable(w) else w.codec


def _scale_dtype(w, codec):
    return "float16" if codec == "q4_g64" and codec != w.codec else w.scale_dtype


def weight_nbytes(w: WeightSpec, codec_override: str | None = None, *, aligned_nvfp4=True,
                  nvfp4_global_scales=True) -> int:
    if w.tied_to is not None:
        return 0
    codec = _weight_codec(w, codec_override)
    gains = (nvfp4_global_scales and codec == "nvfp4" and len(w.shape) == 3
             and w.repack_role in ("moe_nvfp4_gu", "moe_nvfp4_down"))
    return codec_weight_nbytes(w.shape, "fp8_e4m3fn" if codec == "fp8" else codec,
                               _scale_dtype(w, codec), aligned_nvfp4=aligned_nvfp4,
                               nvfp4_global_scales=gains,
                               scale_only=codec == "q4_g64" and w.repack_role == "scale_only")


@lru_cache(maxsize=384)
def _pack_bytes(summary, codec):
    if summary.deployment_bytes is not None:
        return summary.deployment_bytes
    device = host = 0
    for weight, count in summary.weights:
        size = count * weight_nbytes(weight, codec)
        if weight.placement == "host_ram":
            host += size
        else:
            device += size
    return device, host


def weight_pack_bytes(spec: ModelSpec, *, codec_override: str | None = None) -> tuple[int, int]:
    return _pack_bytes(_summary(spec), codec_override)


def _slot_bytes(slot, max_len, ctx, kv_codec_override, block_size=4):
    size = slot.nbytes
    if (slot.kind.startswith("kv_") and kv_codec_override
            and slot.dtype in ("bf16", "bfloat16", "fp8", "fp8_e4m3fn")):
        size = prod(slot.shape) * _WIDTH[kv_codec_override]
    if ctx is not None:
        if slot.kind == "index_blocks":
            blocks_max = slot.shape[1]
            step = max(1, block_size)
            blocks_ctx = (ctx + step - 1) // step
            size = (size // blocks_max) * blocks_ctx
        elif slot.kind == "kv_linear" and max_len > 0:
            size = (size * ctx + max_len - 1) // max_len
        elif slot.kind == "kv_ring":
            cap = slot.shape[2]
            size = size * min(ctx, cap) // cap
    return size


@lru_cache(maxsize=512)
def _state_bytes(summary, ctx, kv_codec):
    return sum(n * _slot_bytes(slot, summary.spec.max_len, ctx, kv_codec,
                               summary.index_block_size)
               for slot, n in summary.slots)


def state_slot_bytes(spec: ModelSpec, *, ctx: int | None = None,
                     kv_codec_override: str | None = None) -> int:
    return _state_bytes(_summary(spec), ctx, kv_codec_override)


@dataclass(frozen=True, slots=True)
class _Projection:
    """A matrix dispatch bounded by both codec spans and named projection slices."""
    n: int
    k: int
    codec: str
    scale_dtype: str
    nbytes: int
    endpoint: str = ""
    experts: int = 1
    down: bool = False


def _projection_spans(weight, part, split, codec, *, down=False):
    shape = weight.shape
    n, k = shape[-2:]
    experts = prod(shape[:-2])
    fmt = _weight_codec(weight, codec)
    dtype = _scale_dtype(weight, fmt)
    spans = part.spans if part else ((0, n, fmt, dtype),)
    slices = split.slices if split else (("", 0, n),)
    for lo, hi, fmt, dtype in spans:
        count = experts
        if part and part.axis != "rows":
            count, lo, hi = hi - lo, 0, n
        packed = codec_weight_nbytes((count, hi - lo, k), fmt, dtype, aligned_nvfp4=part is None)
        for name, offset, width in slices:
            start, end = max(lo, offset), min(hi, offset + width)
            if start < end:
                # A slice reads part of its packed span, without repacking the panels.
                size = packed * (end - lo) // (hi - lo) - packed * (start - lo) // (hi - lo)
                yield _Projection(end - start, k, fmt, dtype, size, name, count, down)


@dataclass(frozen=True, slots=True, eq=False)
class _Op:
    node: OpNode
    kind: str
    role: str
    family: str
    attrs: MappingProxyType
    weights: tuple[WeightSpec, ...]
    inputs: tuple[TensorSpec, ...]
    reads: tuple[StateSlot, ...]
    writes: tuple[StateSlot, ...]
    input_bytes: int  # Per candidate, including batch
    output_bytes: int
    deployed_sizes: tuple[int, ...] = ()
    load: ExpertLoadStats | None = None
    cache_hit: float = 0.
    projections: tuple[_Projection, ...] = ()
    tile: AttentionTileContract | None = None
    stage_counts: tuple[int, int, int] | None = None

    def weight_bytes(self, codec, *, device_only=False, aligned_nvfp4=True):
        # Charge the optional resident per-expert gains to admission. The
        # streaming model transfers only packed panels and block scales.
        return sum(self.deployed_sizes[i] if self.deployed_sizes else
                   weight_nbytes(w, codec, aligned_nvfp4=aligned_nvfp4, nvfp4_global_scales=False)
                   for i, w in enumerate(self.weights) if not device_only or w.placement == "device")

    @property
    def linear_streams(self):
        # The same matrix projects each stream in a packed row (Qwen4 MTP).
        return sum(out.shape[-1] for out in self.node.outputs) // sum(self.attrs["segments"])


@dataclass(frozen=True, slots=True, eq=False)
class _CompiledModelSummary:
    spec: ModelSpec
    groups: tuple[tuple[int, tuple[_Op, ...]], ...]  # (multiplicity, representative ops)
    pre: tuple[_Op, ...]
    post: tuple[_Op, ...]
    weights: tuple[tuple[WeightSpec, int], ...]
    slots: tuple[tuple[StateSlot, int], ...]
    uses: MappingProxyType
    section_nodes: tuple[tuple[tuple[OpNode, ...], ...], ...]
    custom_nodes: tuple[OpNode, ...]
    index_block_size: int = 4
    deployment_bytes: tuple[int, int] | None = None
    sync_contracts: tuple[SyncContract, ...] = ()

    @property
    def sections(self):
        return ((1, self.pre), *self.groups, (1, self.post))


_summaries: OrderedDict[tuple[int, int], _CompiledModelSummary] = OrderedDict()
_summary_lock = Lock()


def summary_token(spec: ModelSpec) -> tuple[int, int]:
    """Reuse this token only within a single search over unchanged geometry."""
    return id(spec), hash(spec)


def _compile_by_token(spec_id, spec_hash, spec):
    # Each summary holds the spec alive, preventing reuse of its identity.
    key = spec_id, spec_hash
    with _summary_lock:
        if key in _summaries:
            _summaries.move_to_end(key)
        else:
            _summaries[key] = _compile(spec)
            if len(_summaries) > 64:
                _summaries.popitem(last=False)
        return _summaries[key]


def _summary(spec, token=None):
    if token is None or token[0] != id(spec):
        token = summary_token(spec)
    return _compile_by_token(*token, spec)


_FAMILY = {
    "CustomOp": "norm_act",
    "GroupedMoE": "moe", "GQAAttention": "attention", "SparseIndexerAttention": "attention",
    "KVQuantCommit": "attention", "GatedDeltaNet": "deltanet",
}


def _histogram(items, signature):
    representatives = {}
    counts = Counter(representatives.setdefault(signature(x), x) for x in items)
    return tuple(counts.items())


def _prune_survival(route, width):
    """Use mean phase threshold as a pruning prior and retain each stream's root."""
    if route is None or not route.prune_taus:
        return 1.
    tau = sum(route.prune_taus) / len(route.prune_taus)
    return 1. - (width - 1) / width * min(tau, 1 - route.k_min / route.top_k)


def _deployment_shape(spec, batch, width):
    """Bind the logical row dimensions before allocation or launch expansion."""
    if (batch, width) == (spec.max_batch, spec.max_verify_m):
        return spec

    def resize(node):
        attrs = tuple((key, width if key == "max_M" else value) for key, value in node.attrs)
        outputs = tuple(replace(t, shape=(batch, width, *t.shape[2:]), strides=())
                        for t in node.outputs)
        return replace(node, outputs=outputs, attrs=attrs)

    return replace(spec, max_batch=batch, max_verify_m=width,
                   state_slots=tuple(replace(s, shape=(batch, *s.shape[1:])) for s in spec.state_slots),
                   pre_ops=tuple(map(resize, spec.pre_ops)), post_ops=tuple(map(resize, spec.post_ops)),
                   visits=tuple(replace(v, ops=tuple(map(resize, v.ops))) for v in spec.visits))


def _deployed_summary(spec, overlay, hw, m, codec):
    # Snapshot nested descriptors and retain the full key for collision-safe equality.
    return _deployed_by_value(spec, deepcopy(overlay), hw, m, codec)


@lru_cache(maxsize=32, typed=True)
def _deployed_by_value(spec, overlay, hw, m, codec):
    """Specialize before grouping so overlays affect only their named visits."""
    batch = overlay.batch.max_streams if overlay.batch else spec.max_batch
    spec = _deployment_shape(spec, batch, spec.max_verify_m)
    weights = {w.name: w for p in spec.weight_packs for w in p.weights if not w.tied_to}
    sizes = {name: weight_nbytes(w, codec) for name, w in weights.items()}
    partitions = {p.weight_name: p for p in overlay.partitions}
    splits = {p.source_op: p for p in overlay.projection_splits}
    # A stratified expert dispatch reads both matrices as separate planes.
    # Represent its unpartitioned partner as one full-width expert span.
    if partitions:
        for node in spec.ops:
            if node.op.value != "GroupedMoE" or not partitions.keys() & set(node.weights):
                continue
            for name in node.weights[:2]:
                w = weights[name]
                if name not in partitions and _weight_codec(w, codec) == "nvfp4":
                    span = (0, w.shape[0], "nvfp4", w.scale_dtype)
                    partitions[name] = StratifiedPartition(name, "experts", (span,))
    for part in partitions.values():
        w = weights.get(part.weight_name)
        if w is None:
            raise ValueError("partition requires a physical model weight")
        sizes[w.name] = part.partition_weight_nbytes(w.shape)
    host = sum(sizes[w.name] for w in weights.values() if w.placement == "host_ram")
    total = sum(sizes.values()) - host, host

    routing = {r.op_id: r for r in overlay.moe_routing}
    routers = {t.name: n.op_id for n in spec.ops if n.op.value == "TopKRouter" for t in n.outputs}
    loads, projections = {}, {}
    for node in spec.ops:
        if node.op.value == "GroupedMoE" or (node.op.value == "Linear" and (
                node.op_id in splits or any(name in partitions for name in node.weights))):
            projections[node.op_id] = tuple(
                span for i, name in enumerate(node.weights)
                for span in _projection_spans(weights[name], partitions.get(name),
                                              splits.get(node.op_id), codec, down=i == 1))
        if node.op.value != "GroupedMoE":
            continue
        a = dict(node.attrs)
        e, k = a["E"], a["K"]
        rule = routing.get(node.op_id) or next(
            (routing[routers[t]] for t in node.inputs if routers.get(t) in routing), None)
        if rule and (rule.experts, rule.top_k) != (e, k):
            raise ValueError("routing contract does not match the expert projection")
        per_expert = ceil(sum(sizes[w] for w in node.weights) / e)
        loads[node.op_id] = estimate_unique_experts(
            e, k, batch * m, expert_weight_bytes=per_expert, prune_survival=_prune_survival(rule, m))

    hits = {}
    cache = hw.memory.outer_cache()
    if cache is not None:
        topology = derive_loop_topology(spec)
        packs = {p.pack_id: {w.name for w in p.weights if w.placement == "device" and not w.tied_to}
                 for p in spec.weight_packs}
        pack_bytes = {pid: sum(sizes[name] for name in names) for pid, names in packs.items()}
        for i, distance in enumerate(topology.reuse_distances):
            if not distance:
                continue
            # Count distinct packs since the last visit, including the
            # shared pack itself. Visit-local weights never get hit credit.
            live = {pid for v in spec.visits[i-distance:i] for pid in (v.shared_pack_id, v.visit_pack_id)
                    if pid is not None}
            hit = harmonic_cache_hit_rate(sum(pack_bytes[pid] for pid in live),
                                           cache.full_hit_bytes, cache.partial_hit_tail_bytes)
            visit = spec.visits[i]
            for node in visit.ops:
                if node.weights and packs[visit.shared_pack_id].issuperset(node.weights):
                    hits[node.op_id] = hit
    return _compile(spec, sizes=sizes, loads=loads, hits=hits, total=total, projections=projections,
                    tiles={t.op_id: t for t in overlay.attention_tiles}, sync_contracts=overlay.sync_contracts)


def _compile(spec: ModelSpec, *, sizes=None, loads=None, hits=None, total=None,
             projections=None, tiles=None, sync_contracts=()) -> _CompiledModelSummary:
    """Compile the immutable geometry once. SSA identifiers are local to a visit."""
    nodes = spec.ops
    tensors = {t.name: t for node in nodes for t in node.outputs}
    weights = {w.name: w for pack in spec.weight_packs for w in pack.weights}
    slots = {s.name: s for s in spec.state_slots}
    uses = Counter(n for node in nodes for n in node.inputs)
    weight_shapes = {w.name: (w.shape, w.codec, w.scale_dtype, w.placement,
                              w.repack_role, _quantizable(w)) for w in weights.values()}
    slot_shapes = {s.name: (s.kind, s.shape, s.dtype, s.commit_rule) for s in slots.values()}

    def describe(node, stage_counts=None):
        kind = node.op.value
        attrs = dict(node.attrs)
        role = attrs.get("role", node.op_id.rsplit(".", 1)[-1])
        params = tuple(weights[n] for n in node.weights)
        family = _FAMILY.get(kind, "norm_act")
        if kind == "Linear":
            if role == "lm_head" or (params and params[0].repack_role == "lm_head"):
                family = role = "lm_head"
            else:
                family = "dense"
        # Tied parameters count once for residency but every use reads the backing store.
        params = tuple(weights[w.tied_to] if w.tied_to else w for w in params)
        inputs = tuple(tensors[n] for n in node.inputs if n in tensors)
        return _Op(node, kind, role, family, MappingProxyType(attrs), params, inputs,
                   tuple(slots[n] for n in node.state_reads), tuple(slots[n] for n in node.state_writes),
                   sum(map(_tensor_bytes, inputs)) // spec.max_verify_m,
                   sum(map(_tensor_bytes, node.outputs)) // spec.max_verify_m,
                   tuple(sizes[w.name] for w in params) if sizes is not None else (),
                   loads.get(node.op_id) if loads else None, hits.get(node.op_id, 0.) if hits else 0.,
                   projections.get(node.op_id, ()) if projections else (),
                   tiles.get(node.op_id) if tiles else None,
                   stage_counts if kind == "GroupedMoE" else None)

    def signature(node):
        # Extensions can price individual call sites differently even when
        # their tensor shapes and attributes are identical.
        if node.op.value == "CustomOp":
            return node.op, node.op_id
        attrs = node.attrs
        params = tuple(map(weight_shapes.__getitem__, node.weights))
        if node.op.value == "CrossBlockMix":
            # Draft's fixed-alpha vector grows with S. As in visit_classes,
            # those scalar coefficients do not change the projection schedule.
            attrs = tuple(pair for pair in attrs if pair[0] != "S")
            params = ()
        return (node.op, attrs, node.order, tuple((t.shape, t.dtype) for t in node.outputs),
                params,
                tuple(map(slot_shapes.__getitem__, node.state_reads + node.state_writes)))

    index_block_size = next(
        (dict(node.attrs)["block_size"] for node in nodes
         if node.op.value == "SparseIndexerAttention" and "block_size" in dict(node.attrs)),
        4,
    )
    n_visits = len(spec.visits)
    pack_counts = Counter(v.shared_pack_id for v in spec.visits)
    repeated = [idx for idx, v in enumerate(spec.visits) if pack_counts[v.shared_pack_id] > 1]
    if repeated:
        lo, hi = repeated[0], repeated[-1]
        visit_stages = tuple(0 if idx < lo else (1 if idx <= hi else 2) for idx in range(n_visits))
    elif n_visits >= 3:
        # Non-looped architectures partition visits into 1/8 prelude, 6/8 body, 1/8 coda.
        edge = max(1, n_visits // 8)
        visit_stages = tuple(0 if idx < edge else (2 if idx >= n_visits - edge else 1)
                             for idx in range(n_visits))
    else:
        visit_stages = (1,) * n_visits

    groups = {}
    group_stages = {}
    for idx, visit in enumerate(spec.visits):
        gkey = visit.visit_id if sizes is not None else tuple(map(signature, visit.ops))
        groups.setdefault(gkey, []).append(visit)
        counts = group_stages.setdefault(gkey, [0, 0, 0])
        counts[visit_stages[idx]] += 1
    return _CompiledModelSummary(
        spec, tuple((len(vs), tuple(describe(op, tuple(group_stages[gk])) for op in vs[0].ops))
                    for gk, vs in groups.items()),
        tuple(map(describe, spec.pre_ops)), tuple(map(describe, spec.post_ops)),
        _histogram((w for w in weights.values() if w.tied_to is None), lambda w: weight_shapes[w.name]),
        _histogram(slots.values(), lambda s: slot_shapes[s.name]), MappingProxyType(uses),
        ((spec.pre_ops,), *(tuple(v.ops for v in group) for group in groups.values()),
         (spec.post_ops,)), tuple(node for node in nodes if node.op.value == "CustomOp"),
        index_block_size, total, sync_contracts)


# GPU pricing

# The dependent instruction prior used in SelkieSim's online softmax fold.
_STEP_US = .014
_QKV = ("q", "qkv", "q_proj", "q_gate_proj", "k_proj", "v_proj")
_ATTENTION = ("GQAAttention", "SparseIndexerAttention")
@lru_cache(32)
def _gpu_layout(summary):
    """Partition by schedule dependency, sharing identical geometry across visits."""
    base, qkv, output, attention = {}, {}, {}, {}
    representatives, sections = {}, []
    moe_stages = {}
    for count, ops in summary.sections:
        section = []
        recurrent = any(op.kind == "RecurrentCell" for op in ops)
        for op in ops:
            fold = recurrent and op.role == "lm_head"
            key = (op.kind, op.role, op.family, tuple(op.attrs.items()), op.input_bytes,
                   op.output_bytes, op.deployed_sizes, op.load, op.cache_hit, op.projections, op.tile,
                   op.node.op_id if summary.sync_contracts or op.kind == "CustomOp" else None, tuple(t.shape for t in op.node.outputs),
                   tuple((w.shape, w.codec, w.scale_dtype, w.repack_role) for w in op.weights))
            raw_sc = op.stage_counts
            op = representatives.setdefault((key, fold), op)
            bucket = base
            if op.kind == "Linear":
                if op.role in _QKV:
                    bucket = qkv
                elif op.role in ("o_proj", "projected"):
                    bucket = output
            elif op.kind in _ATTENTION or op.kind == "KVQuantCommit":
                bucket = attention
            bucket[op, fold] = bucket.get((op, fold), 0) + count
            if op.kind == "GroupedMoE" and raw_sc is not None:
                prev = moe_stages.get((op, fold), (0, 0, 0))
                moe_stages[op, fold] = (prev[0] + raw_sc[0], prev[1] + raw_sc[1], prev[2] + raw_sc[2])
            section.append(op)
        sections.append((count, tuple(section)))
    return (tuple(tuple(b.items()) for b in (base, qkv, output, attention)),
            tuple(sections), tuple(moe_stages.items()))


@lru_cache(128)
def _gpu_schedule(tile_m, split):
    return Schedule(tile_m=tile_m, tile_k=128, split_k=split)


def _derived_simulator(sim, profile, **options):
    """Retain the verified calibration when specializing compute rates or runtime."""
    overlay = sim.physical_overlay
    return SelkieSim(profile, sim.coeffs, moe_prune=sim.moe_prune, physical_overlay=overlay,
                     expected_sku=overlay.sku if overlay else None, **options)


@lru_cache(128)
def _gpu_engine(sim, rate_scale):
    """Use the same resource envelope in isolated dispatches and sibling epochs."""
    p = sim.profile
    tiers = _tiers(p)
    measured = dict(p.matrix_tops)

    def _tile_factors(prefix, tm):
        # Preserve each measured tile's resident and reload ratios instead of
        # collapsing distinct tile measurements into one worst-case scalar.
        base_res = next((r for k, r in p.matrix_tops
                         if k.startswith(prefix + "_") and not k.endswith("_reload")), None)
        exact = [(k, r) for k, r in p.matrix_tops
                 if k.startswith(f"{prefix}_{tm}x") and not k.endswith("_reload")]
        if not exact:
            exact = [(k, r) for k, r in p.matrix_tops
                     if k.startswith(prefix + "_") and not k.endswith("_reload")]
        if not exact or not base_res:
            return 1., 1.
        key, res = exact[0]
        res_factor = res / base_res
        rel_factor = measured[key + "_reload"] / res if (key + "_reload") in measured else 1.
        return res_factor, rel_factor

    matrix = []
    for fmt in dict.fromkeys((*SUPPORTED_CODECS, *_WIDTH)):
        rate = tiers[fmt] * rate_scale
        prefix = "s8" if fmt in ("w8a8", "w4a8") else "bf16"
        matrix.append((fmt, rate))
        for tm in (8, 16, 32):
            res_f, rel_f = _tile_factors(prefix, tm)
            tile_rate = rate * res_f
            key = f"{fmt}_{tm}x64x128"
            matrix.extend(((key, tile_rate), (key + "_reload", tile_rate * rel_f)))
    priced = replace_profile_consistent(p, matrix_tops=tuple(matrix), alu_f32_tops=tiers["f32_alu"])
    return _derived_simulator(sim, priced)


def _stage_pruned_unique(num_experts, top_k, m, batch, policy, stage, *,
                         exponent=0.58, base_unique=None):
    """Apply per-verify-block pruning at width m, preserving batched single-token no-op."""
    rows = m * batch
    base = min(float(num_experts), top_k * (rows ** exponent)) if base_unique is None else float(base_unique)
    if not policy.enabled or m <= 1:
        return base, float(top_k * rows)
    st = 1 if stage is None else stage
    u_seq_base = min(float(num_experts), top_k * (m ** exponent))
    u_seq_pruned = expected_unique_experts(num_experts, top_k, m, policy, stage=st,
                                           exponent=exponent, base_unique=u_seq_base)
    if batch == 1 and base_unique is None:
        unique = u_seq_pruned
    else:
        floor = float(top_k if policy.root_protect else policy.k_min)
        unique = max(floor, base * (u_seq_pruned / u_seq_base))
    max_drop = float(batch * (m - int(policy.root_protect)) * (top_k - policy.k_min))
    dropped = min(max(0., base - unique), max_drop)
    unique = base - dropped
    active = max(float(rows * policy.k_min), float(top_k * rows) - dropped)
    return unique, active


def _dequant_alu_mult(codec):
    return {"bf16": 1.0, "fp16": 1.0, "f32": 1.0, "w8a8": 1.0,
            "mxfp8": 1.25, "q4_g64": 1.75, "nvfp4": 2.0}.get(codec, 1.0)


def _tile_scratch(tile, attrs, m, batch):
    """Partial value, maximum and denominator per padded query row and split."""
    eff_m = tile.tile_m if tile.shared_kv_across_m else 1
    rows = batch * ceil(m / eff_m) * eff_m
    return 4 * rows * attrs["H"] * (attrs["HD"] + 2) * tile.kv_splits


def _sync_latency_delta(contract, hw):
    """Incremental cost in microseconds relative to a device visibility barrier."""
    sync = hw.sync
    drain = sync.serial_drain_us
    if contract.kind == "barrier_device":
        return 0.
    if contract.kind == "barrier_war":
        return sync.effective_exec_war_drain_us - drain
    if contract.kind == "concurrent_region":
        require(sync.effective_has_intra_encoder_concurrency, "concurrent epochs unavailable")
        require(contract.est_bw_gbs <= sync.bw_concurrency_cap * hw.memory.main_level().read_gbs,
                "concurrent bandwidth cap exceeded")
        return sync.scope_us  # _gpu_us credits every displaced boundary.
    if contract.kind == "sram_chain":
        level = hw.memory.scratchpad()
        require(level and 0 < contract.state_bytes <= (level.alloc_cap_bytes or level.full_hit_bytes),
                "chain exceeds available SRAM")
        return -drain
    if contract.kind == "ltw_continuation":
        require(sync.has_atomic_ltw, "LTW unavailable")
        require(not sync.ltw_max_coherent_bytes or contract.state_bytes <= sync.ltw_max_coherent_bytes,
                "LTW coherent limit")
        return contract.state_bytes / (1000 * hw.memory.coherent_1tg_gbs * contract.n_winners) - drain
    require(contract.kind == "pdl_overlap" and sync.has_pdl, "PDL overlap unavailable")
    return -sync.pdl_saved_us


def _gpu_op(op, sim, m, codec, split, ctx, kv_codec, fold, peaks, traffic, cache_boost,
            force_matrix, atom_m, fused_traffic=None, *, stage=None,
            attn_tile_m: int | None = None, attn_splits: int | None = None):
    """Return kernel time, serial edges, LTW adjustment and peak sibling dispatch."""
    kind, role, a, ws, family = op.kind, op.role, op.attrs, op.weights, op.family
    p = sim.profile
    batch = op.node.outputs[0].shape[0] if op.node.outputs else 1
    rows = m * batch
    inp, out = m * op.input_bytes, m * op.output_bytes
    total = peak = join = 0.
    edges = 0
    dominant = None

    def add(kernel, repeats=1, endpoint=""):
        nonlocal total, edges, dominant, peak
        us = sim.op_cost(kernel).us
        total += repeats * us
        edges += repeats
        if us > peak:
            peak, dominant = us, kernel
        if endpoint and us > peaks.get(endpoint, (0., None))[0]:
            peaks[endpoint] = us, kernel

    def project(height, n, k, weight, read, write, fmt, dtype, repeats=1, experts=1,
                endpoint="", fused=False):
        nonlocal total
        # Steady-state decode can overlap traffic, but the first K panel must
        # be unpacked before the dot starts. Charge this dependency once per
        # dispatch, outside its overlap-eligible steady-state time.
        unpack = _dequant_alu_mult(fmt) - 1
        first_panel = min(k, 128 * split) * n
        total += repeats * first_panel * unpack / (1e6 * p.alu_f32_tops)
        factor = fused_traffic if fused_traffic is not None and fused and fmt == "w8a8" else traffic
        if height == 1 and not force_matrix:
            domains = ceil(n/4)
            add(OpSpec(family, domains*split, read*factor, write*factor,
                       reusable_bytes=op.cache_hit*weight*factor,
                       alu_ops=2*n*k + (n*k - first_panel)*unpack), repeats, endpoint)
            return domains, 4*min(n, 4)
        schedule = _gpu_schedule(_tile_m(atom_m, height), split)
        panels = ceil(height / schedule.tile_m)
        domains = ceil(n / schedule.tile_n) * panels
        # Charge inter-tile reloads for the active K slices. Weight streaming
        # within each tile is already included in the measured matrix rates.
        active = min(weight, p.key.cores * schedule.tile_n * schedule.tile_k
                     * codec_bytes_per_elem(fmt, dtype))
        reuse = (panels - 1) * active
        # Express cache hits as equivalent bytes at the unswizzled rate.
        # Cache misses still pay the full DRAM cost.
        budget = sim._fraction * (p.cache_bytes or 0)
        hits = (panels - 1) * min(active, budget)
        # Column tiles of the same expert share an activation slice. Bound
        # those cache reads to one concurrent wave and the remaining cache.
        columns = min(p.key.cores, ceil(n / (schedule.tile_n * experts)))
        activation = min(read - weight, panels * experts * schedule.tile_m * schedule.tile_k * 2,
                         max(0., budget - active))
        shared = (columns - 1) * activation
        hits += shared
        reuse += shared
        cached = hits / cache_boost
        reuse += cached - hits
        add(OpSpec(family, domains*split, (read + reuse)*factor, write*factor,
                   reusable_bytes=(cached + op.cache_hit*weight)*factor,
                   M=height, N=n, K=k, matrix=fmt, schedule=schedule), repeats, endpoint)
        return domains, 4 * min(height, schedule.tile_m) * min(n, schedule.tile_n)

    if kind == "Linear":
        n = sum(a["segments"])
        k = ws[0].shape[-1] if ws else op.inputs[0].shape[-1]
        fmt = _weight_codec(ws[0], codec) if ws else a["codec"]
        # The GRU feeds a serial vocabulary fold. Each row sees a new state.
        repeats = m if fold else 1
        height = rows * op.linear_streams // repeats
        scale = _scale_dtype(ws[0], fmt) if ws else "float16"
        spans = op.projections or (_Projection(n, k, fmt, scale, op.weight_bytes(codec)),)
        for span in spans:
            write = out * span.n // (n * repeats)
            scratch = 4*span.n*height*split if split > 1 else write
            domains, payload = project(height, span.n, span.k, span.nbytes, span.nbytes + inp // repeats,
                                       scratch, span.codec, span.scale_dtype, repeats, endpoint=span.endpoint,
                                       fused=bool(a.get("softcap") or a.get("bias")))
            if split > 1:
                reducers = min(4*p.key.cores, ceil(split / 16)*domains)
                add(OpSpec(family, reducers, scratch, write, scratch, inp, scratch,
                           alu_ops=height*span.n*split))
                hw_eff = _geometry_hw(p)
                coh_cap = hw_eff.sync.ltw_max_coherent_bytes
                if (hw_eff.memory.unified_host_memory and hw_eff.sync.has_atomic_ltw
                        and (not coh_cap or scratch <= coh_cap)):
                    join += sim.delta_ltw(split, domains, payload)
        # Parallel projections issue individually but drain as one group.
        if role in ("k_proj", "v_proj", "index_q", "up_proj", "z", "a", "b", "shared_expert_gate"):
            edges -= 1
    elif kind == "GroupedMoE":
        d, f, top = ws[0].shape[-1], a["f"], a["K"]
        if op.load is None:
            if sim.moe_prune.enabled and m > 1:
                unique, active = _stage_pruned_unique(a["E"], top, m, batch, sim.moe_prune, stage,
                                                      exponent=.58)
            else:
                unique = min(a["E"], top * rows**.58)
                active = top*rows
        else:
            unique = op.load.unique_experts
            active = round(unique * op.load.mean_run_len)
            if sim.moe_prune.enabled and m > 1:
                unique, active = _stage_pruned_unique(a["E"], top, m, batch, sim.moe_prune, stage,
                                                      exponent=.58, base_unique=unique)
        hidden, partial = active*f*2, active*d*2
        # Ballot and sort the routes before the two expert projections.
        add(OpSpec(family, rows, active*8, active*8, alu_ops=active*a["E"]))
        # Each occupied expert issues its own padded row tiles.
        height = ceil(active/unique)
        spans = op.projections or tuple(span for i, w in enumerate(ws[:2])
                                        for span in _projection_spans(w, None, None, codec, down=i == 1))
        for span in spans:
            # Uniform assignment prior across experts, separate packed traffic for GU and down.
            fraction = span.experts / a["E"]
            occupied = ceil(unique * fraction)
            weight = unique * span.nbytes / a["E"]
            read = weight + (hidden if span.down else inp) * fraction
            write = (partial if span.down else hidden) * fraction * span.n / (d if span.down else 2*f)
            project(height, occupied*span.n, span.k, weight, read, write, span.codec,
                    span.scale_dtype, experts=occupied, fused=not span.down)
        add(OpSpec(family, ceil(rows*d/4), partial, out, partial, hidden, partial,
                   alu_ops=2*active*d, residency="medium"))
    elif kind in _ATTENTION:
        if any(x is not None and (type(x) is not int or x < 1)
               for x in (attn_tile_m, attn_splits)):
            raise ValueError("expected positive integer attention tile and split counts")
        h, kv, hd = a["H"], a["KV"], a["HD"]
        window = a.get("window", 0)
        span = min(ctx, window) if window else ctx
        if kind == "SparseIndexerAttention":
            blocks = ctx // a["block_size"]
            span = min(ctx, a["budget"] + a["block_size"])
            scores = rows * blocks
            index = scores * a["index_heads"] * a["index_dim"]
            grid = max(1, ceil(scores / 32))
            add(OpSpec(family, grid, 2*index, 4*scores, alu_ops=2*index))
            add(OpSpec(family, grid, 4*scores, 4*rows*ceil(span / a["block_size"]),
                       alu_ops=scores*blocks.bit_length()))
        sparse = kind == "SparseIndexerAttention"
        sliding = window > 0 and span <= 1024
        tile = op.tile
        if tile:
            fanin = tile.kv_splits
            eff_tile_m = tile.tile_m if tile.shared_kv_across_m else 1
            groups = batch * ceil(m / eff_tile_m)
            history = 2*kv*hd*span*batch * codec_bytes_per_elem(kv_codec or a["kv_codec"])
            history *= ceil(m / eff_tile_m)
            scratch = _tile_scratch(tile, a, m, batch)
            tiled_sliding = False
            chain = _STEP_US * 5 * ceil(h/kv) * ceil(span / (4*fanin))
            depth = fanin
        else:
            fanin = attn_splits or (2 if sliding else split)
            tile_m = 1 if sparse else (attn_tile_m or (1 if sliding else 4))
            groups = batch * ceil(m / tile_m)
            history = 2*kv*hd*span*batch * codec_bytes_per_elem(kv_codec or a["kv_codec"])
            if sparse or attn_tile_m is not None:
                # Sparse tokens select distinct block histories and explicit tiles
                # replay the KV stream once per query tile.
                history *= ceil(m / tile_m)
            scratch = 4*rows*h*(hd+2)*fanin
            tiled_sliding = sliding and not sparse and attn_tile_m is not None and tile_m > 1
            key_lanes = fanin if tiled_sliding else (8 if sliding else 4)*fanin
            chain = _STEP_US * 5 * ceil(h/kv) * ceil(span / key_lanes)
            depth = fanin + 2 if tiled_sliding else fanin
        add(OpSpec(family, kv*groups*fanin, history + inp, scratch,
                   alu_ops=4*rows*h*hd*span, latency_us=chain,
                   residency="medium" if tiled_sliding else "heavy"))
        add(OpSpec(family, kv*rows, scratch, out, scratch, out, scratch,
                   alu_ops=scratch//4, latency_us=_STEP_US*29*depth))
    elif kind == "KVQuantCommit":
        values = rows * sum(t.shape[-1] for t in op.node.outputs)
        write = values * codec_bytes_per_elem(kv_codec or a["codec"])
        add(OpSpec(family, ceil(values/128), inp, write, alu_ops=3*values))
    elif kind == "GatedDeltaNet":
        hv, dv, dk = a["H_v"], a["D_v"], a["D_k"]
        state = batch*hv*dv*dk*4
        journal = rows*(a["H_k"]*dk + hv*(dv+1))*4
        add(OpSpec(family, batch*hv*dv, state + inp, state + rows*hv*dv*4 + journal,
                   alu_ops=6*rows*hv*dv*dk))
    elif kind == "CustomOp":
        add(sim.custom_kernels[op.node.op_id])
    elif kind == "RecurrentCell":
        width = a["state_dim"]
        cells = sum(prod(w.shape) for w in ws)
        weights = op.weight_bytes(codec)
        state = batch*width*4
        add(OpSpec(family, 3*width, weights + op.input_bytes + state,
                   op.output_bytes + state, alu_ops=2*batch*cells + 12*batch*width), m)
    elif kind == "ShortlistGather":
        entries = rows*(a["static_n"] + a["ring_n"])
        add(OpSpec(family, ceil(entries/128), entries*6, out, alu_ops=entries))
    else:
        weight = op.weight_bytes(codec)
        if kind == "CausalConv":
            inp += sum(slot.nbytes for slot in op.reads)
        elif kind == "EmbeddingLookup":
            weight = rows*weight / a["vocab"]
        grid = max(rows, ceil((inp + out + weight) / 1024))
        alu = 4*(inp + out) + rows*weight
        if kind == "TopKRouter":
            alu += rows*a["E"]*a["K"]
        add(OpSpec(family, grid, weight + inp, out, reusable_bytes=op.cache_hit*weight, alu_ops=alu))
        # Fold elementwise epilogues, RoPE, Q/K and gated norms into adjacent
        # groups. The separate issue charge for each kernel remains above.
        if (kind in ("ElementwiseAct", "PositionalEncode", "HyperConnection") or
                role in ("q_norm", "k_norm", "delta_norm", "value", "hc_norm") or
                kind == "CausalConv" and role in ("mlp", "output")):
            edges -= 1
    return total, edges, join, (peak, dominant)


@lru_cache(1024)
def _gpu_bucket(bucket, sim, m, codec, policy, split=1, ctx=0, kv_codec=None, stage_map=(),
                attn_tile_m: int | None = None, attn_splits: int | None = None):
    times = dict.fromkeys(OP_FAMILIES, 0.)
    peaks = {}
    drains = 0
    stages_by_op = dict(stage_map) if stage_map else None
    for (op, fold), count in bucket:
        sc = stages_by_op.get((op, fold)) if stages_by_op is not None and op.kind == "GroupedMoE" else None
        if sc is not None and sim.moe_prune.enabled and m > 1:
            peak_best = None
            for st, c_st in enumerate(sc):
                if not c_st:
                    continue
                us, edges, join, pk = _gpu_op(op, sim, m, codec, split, ctx, kv_codec, fold, peaks, *policy,
                                              stage=st, attn_tile_m=attn_tile_m, attn_splits=attn_splits)
                times[op.family] += c_st * us
                times["overheads"] += c_st * join
                drains += c_st * edges
                if peak_best is None or pk[0] > peak_best[0]:
                    peak_best = pk
            peaks[op] = peak_best
        else:
            us, edges, join, peaks[op] = _gpu_op(op, sim, m, codec, split, ctx, kv_codec, fold, peaks, *policy,
                                                 attn_tile_m=attn_tile_m, attn_splits=attn_splits)
            times[op.family] += count*us
            times["overheads"] += count*join
            drains += count*edges
    times["overheads"] += sim.overhead_us(edges=drains)
    return tuple(times.values()), peaks


def _gpu_matches(op, node, name):
    role = op.role if "role" in op.attrs or op.family == "lm_head" else node.op_id.rsplit(".", 1)[-1]
    if name == "shared_expert":
        return role in ("shared_expert_gate", "gate_proj", "up_proj", "down_proj")
    if name == "draft":
        return op.kind in ("RecurrentCell", "ShortlistGather")
    return name in (op.family, role, op.kind, node.op_id)


def _gpu_reachable(nodes, slots=()):
    """Transitive successors through tensors and ordered state hazards in a section."""
    parents = tuple(_operation_parents(nodes, slots))
    reachable = [set() for _ in nodes]
    order = TopologicalSorter(dict(enumerate(parents))).static_order()
    for i in reversed(tuple(order)):
        for parent in parents[i]:
            reachable[parent].add(i)
            reachable[parent].update(reachable[i])
    return reachable


@lru_cache(128)
def _gpu_siblings(summary, pairs):
    epochs = Counter()
    # Explicit regions own their endpoints even when a pair uses a role alias,
    # the reverse order, or a whole projection containing an overlapped slice.
    reserved = {name for edge in summary.sync_contracts if edge.kind == "concurrent_region"
                for name in edge.producers + edge.consumers}
    # Fully qualified groups can use direct lookups. Mixed role/name hints
    # retain the original family and role matching rules.
    ids = {op.op_id for op in summary.spec.ops}
    exact = {names for names in pairs if all(name in ids for name in names)}
    # Geometry can be shared across visits with different names and dependencies.
    for (_, section), group in zip(_gpu_layout(summary)[1], summary.section_nodes, strict=True):
        for nodes in group:
            positions = {node.op_id: i for i, node in enumerate(nodes)}
            reachable = _gpu_reachable(nodes, summary.spec.state_slots)
            used = set()
            if reserved:
                used = {i for i, node in enumerate(nodes) if node.op_id in reserved or
                        any(span.endpoint in reserved for span in section[i].projections)}
            for names in pairs:
                if names in exact:
                    if not all(name in positions for name in names):
                        continue
                    members = [{positions[name]} for name in names]
                else:
                    members = [{i for i, node in enumerate(nodes) if _gpu_matches(section[i], node, name)}
                               for name in names]
                if not all(members):
                    continue
                endpoints = set()
                for matches in members:
                    if (matches & endpoints or any(reachable[i] & endpoints for i in matches)
                            or any(reachable[i] & matches for i in endpoints)):
                        raise ValueError(f"Cannot overlap dependent operations: {names!r}")
                    endpoints.update(matches)
                chains = tuple(tuple(section[i] for i in sorted(matches - used))
                               for matches in members)
                if all(chains):
                    epochs[chains] += 1
                    used.update(endpoints)
    return tuple(epochs.items())


def _gpu_us(summary, sim, m, ctx, codec, kv_codec, q_split, o_split, flash, pairs, rho,
            eliminate_switch, policy, attn_tile_m: int | None = None,
            attn_splits: int | None = None):
    siblings = _gpu_siblings(summary, pairs) if pairs else ()
    (base, qkv, output, attention), _, moe_stages = _gpu_layout(summary)
    stage_map = moe_stages if sim.moe_prune.enabled and m > 1 else ()
    costs = (_gpu_bucket(base, sim, m, codec, policy, stage_map=stage_map),
             _gpu_bucket(qkv, sim, m, codec, policy, q_split),
             _gpu_bucket(output, sim, m, codec, policy, o_split),
             _gpu_bucket(attention, sim, m, None, (1., 1., False, policy[3]), flash, ctx, kv_codec,
                         attn_tile_m=attn_tile_m, attn_splits=attn_splits))
    totals = list(map(sum, zip(*(t for t, _ in costs))))
    cuda = backend_for_profile(sim.profile) == "cuda_cute"
    switches = 0 if eliminate_switch or sim.profile.enc_switch_us is None else len(summary.spec.visits)
    # Each kernel group has one incoming edge except the first in the round.
    graphs = sim._native["icb_segments"] if sim._native is not None else int(cuda)
    if not sim.profile.knowledge.sync.has_graph:
        graphs = 0
    totals[-1] += sim.overhead_us(switches=switches, graphs=graphs)
    totals[-1] = max(0., totals[-1] - sim.overhead_us(edges=1))
    if siblings or summary.sync_contracts:
        peaks = {op: peak for _, dispatches in costs for op, peak in dispatches.items()}

    def hide_work(dispatches, count, *, barrier="serial", setup_us=0.):
        epoch = sorted(dispatches, key=lambda item: item[0])
        delta = sim.epoch_us([k for _, k in epoch], rho) - sum(t for t, _ in epoch)
        displaced = (len(epoch) - 1) * sim.epoch_drain_us(barrier)
        totals[-1] = max(0., totals[-1] - count * displaced) + count * setup_us
        if delta > 0:
            totals[OP_FAMILIES.index(epoch[-1][1].family)] += count * delta
            return
        saved = -delta
        for duration, kernel in epoch[:-1]:
            hidden = min(duration, saved)
            totals[OP_FAMILIES.index(kernel.family)] -= count*hidden
            saved -= hidden

    if siblings and rho:
        sync = sim.profile.knowledge.sync
        setup = sim.overhead_us(scopes=1, events=2 * int(cuda and not sync.has_graph_fork_join))
        if sync.has_graph_fork_join and not sync.effective_has_intra_encoder_concurrency:
            setup += sync.fork_join_event_us
        for chains, count in siblings:
            # Only each chain's dominant dispatch participates. Reductions stay serial.
            hide_work((max(map(peaks.get, chain), key=lambda item: item[0]) for chain in chains),
                      count, setup_us=setup)
    if summary.sync_contracts:
        by_name = {op if isinstance(op, str) else op.node.op_id: peak for op, peak in peaks.items()}
        for edge in summary.sync_contracts:
            if edge.kind == "concurrent_region":
                hide_work((by_name[name] for name in edge.producers + edge.consumers), 1)
    return tuple(totals)


# TPU pricing


@lru_cache(32)
def _tpu_w4_engine(sim):
    """Preserve the signed MXU work basis and its small-M utilization curve."""
    p = sim.profile
    tiers = _tiers(p)
    factor = tiers["w4a8"] / tiers["w8a8"]

    def scale(rates):
        return tuple((key, rate*factor if key.startswith("s8_") else rate) for key, rate in rates)

    caps = replace(p.tpu, small_m_rates=scale(p.tpu.small_m_rates))
    return _derived_simulator(sim, replace_profile_consistent(p, matrix_tops=scale(p.matrix_tops), tpu=caps))


def _tpu_stage(op, model, sim, m, ctx, codec, kv_codec, delta, split=1, carrier=None,
               projection=None, flash=1, stage=None, block_size=4):
    """Mirror the default double-buffered Mosaic program for one operation."""
    caps = sim.profile.tpu
    d, tm, buffers = caps.mxu_dim, 8, 2
    batch = model.max_batch
    rows = batch * m
    kind, attrs = op.kind, op.attrs
    if kind == "Linear":
        rows *= op.linear_streams
    family = kind
    read, write = m * op.input_bytes, m * op.output_bytes
    if delta:
        read += m * sum(delta.get(name, 0) for name in op.node.inputs)
        write += m * sum(delta.get(t.name, 0) for t in op.node.outputs)
    # Mosaic expert tiles read code and scale planes separately. The aligned
    # half-block padding in the resident pack is not part of that transfer.
    weights = op.weight_bytes(codec, device_only=True, aligned_nvfp4=kind != "GroupedMoE")
    for slot in op.reads:
        read += _slot_bytes(slot, model.max_len, ctx, kv_codec, attrs.get("block_size", block_size))
    for slot in op.writes:
        size = _slot_bytes(slot, model.max_len, None, kv_codec)
        if slot.commit_rule in ("append", "ring_wrap"):
            capacity = slot.shape[2 if slot.kind.startswith("kv") else 1]
            size = size * min(m, capacity) // capacity
        elif slot.commit_rule == "index_complete_prefix":
            # The raw tail is rewritten in full. Only newly closed blocks
            # append to the index, including a partial block carried in.
            completed = (ctx + m) // block_size - ctx // block_size
            size = size // slot.shape[1] * completed
        write += size

    tiles = ceil(rows / tm)
    blocks = ((tm, d),)
    live = buffers * tm * d * 8
    vpu = write // 2
    ops = ici = host = 0
    logical = (0, 0, 0)
    basis = ""
    if kind == "Linear":
        n = sum(attrs["segments"])
        k = op.weights[0].shape[-1] if op.weights else op.inputs[0].shape[-1]
        fmt = _weight_codec(op.weights[0], codec) if op.weights else attrs["codec"]
        if projection:
            write = write * projection.n // n
            n, k, fmt = projection.n, projection.k, projection.codec
            weights = projection.nbytes
            vpu = write // 2 + ceil(n*k*(_dequant_alu_mult(fmt) - 1))
        signed = fmt in ("w8a8", "w4a8")
        family = "w8a8_dense" if signed else "dense"
        basis = "s8" if signed else "bf16"
        logical = (rows, n, k)
        tiles *= ceil(n/d) * ceil(k/d)
        blocks = ((tm, d), (d, d), (tm, d))
        width = 1 if signed else 2
        live = buffers * (width*(tm*d + d*d) + 4*tm*d + 4*(8*d + tm*128)) + 4*tm*d
        if carrier is not None:
            read += m * (carrier.input_bytes - carrier.output_bytes)
            live += tm * (9 * ceil(k/d)*d + 128*4)
            vpu += 4 * rows * k
        if split > 1:
            partials = rows * n * 4 * split
            read += partials
            write += partials
    elif kind in _ATTENTION:
        sparse = kind == "SparseIndexerAttention"
        family = "sparse_indexer_attn" if sparse else "flash_attn_fp8_kv"
        h, kv, hd = attrs["H"], attrs["KV"], attrs["HD"]
        span = min(ctx, attrs.get("window") or ctx)
        indirect = sparse and span > attrs["budget"]
        if indirect:
            span = min(span, attrs["budget"] + attrs["block_size"])
        tile = op.tile
        fanin = tile.kv_splits if tile else flash
        fold_m = (tile.tile_m if tile.shared_kv_across_m else 1) if tile else 1 if indirect else m
        groups = batch * ceil(m / fold_m)
        folded = fold_m * (h // kv)
        tm = min(ceil(folded/8)*8, d//2)
        tiles = groups * kv * ceil(folded/tm) * fanin * ceil(span / (d * fanin))
        padded = ceil(hd/128) * 128
        blocks = ((tm, padded), (d, padded), (tm, d))
        if sparse:
            blocks += ((8, padded),)
        width = 1 if (kv_codec or attrs["kv_codec"]) in ("fp8", "fp8_e4m3fn") else 2
        live = buffers * (8*tm*padded + 2*width*d*padded + 4*tm*d) + 4*tm*(256+padded)
        if tile:
            live = max(live, tile.sram_bytes) if tile.sram_alias_kv else live + tile.sram_bytes
        basis = "bf16"
        ops = 4 * tiles * tm * padded * d
        vpu += 6 * rows * h * span
        if tile or fanin > 1:
            partials = _tile_scratch(tile, attrs, m, batch) if tile else 4*rows*h*(hd+2)*fanin
            read += partials
            write += partials
            vpu += partials // 4
        if indirect or tile:
            read -= sum(_slot_bytes(s, model.max_len, ctx, kv_codec) for s in op.reads
                        if s.kind.startswith("kv"))
            copies = rows if indirect or not tile.shared_kv_across_m else groups
            packed = copies * 2 * span * kv * hd * width
            read += packed
            if indirect:
                read += packed
                write += packed
    elif kind == "GroupedMoE":
        family = "ragged_gmm_moe"
        if op.load is None:
            base_routes = rows * attrs["K"]
            base_active = min(base_routes, attrs["E"])
            if sim.moe_prune.enabled and m > 1:
                pruned_u, pruned_routes = _stage_pruned_unique(
                    attrs["E"], attrs["K"], m, batch, sim.moe_prune, stage,
                    base_unique=float(base_active))
                active = max(1, round(pruned_u))
                routes = max(rows * sim.moe_prune.k_min, round(pruned_routes))
            else:
                active = base_active
                routes = base_routes
            weights = ceil(weights * active / attrs["E"])
        elif sim.moe_prune.enabled and m > 1:
            pruned_u, pruned_routes = _stage_pruned_unique(
                attrs["E"], attrs["K"], m, batch, sim.moe_prune, stage,
                base_unique=float(op.load.unique_experts))
            active = max(1, round(pruned_u))
            routes = max(rows * sim.moe_prune.k_min, round(pruned_routes))
            weights = ceil(weights * active / attrs["E"])
        else:
            routes = round(op.load.unique_experts * op.load.mean_run_len)
            active = ceil(op.load.unique_experts)
            weights = op.load.expert_weight_bytes
        tm = 8 if routes <= 64 else d//4
        f, hidden = attrs["f"], model.d_model
        tiles = active * ceil(2*f/d) * ceil(hidden/d)
        blocks = ((tm, d), (d, d), (8, d))
        live = buffers*(6*tm*d + 4*8*d) + 4*tm*d + 6*d*d
        fmt = _weight_codec(op.weights[0], codec)
        basis = "s8" if fmt in ("w8a8", "w4a8") else "bf16"
        ops = 6 * active * ceil(routes/active/tm)*tm * ceil(f/d)*d * ceil(hidden/d)*d
        vpu += routes * (5*f + hidden)
        if projection:
            fraction = projection.experts / attrs["E"]
            count = ceil(active * fraction)
            n, k = projection.n, projection.k
            share = fraction * n / (hidden if projection.down else 2*f)
            eff_unique = active if (sim.moe_prune.enabled and m > 1) else op.load.unique_experts
            weights = ceil(projection.nbytes * eff_unique / attrs["E"])
            basis = "s8" if projection.codec in ("w8a8", "w4a8") else "bf16"
            tiles = count * ceil(n/d) * ceil(k/d)
            ops = 2 * count * ceil(routes/active/tm)*tm * ceil(n/d)*d * ceil(k/d)*d
            vpu = ceil(vpu * share / 2 + count*n*k*(_dequant_alu_mult(projection.codec) - 1))
            read = ceil((routes*f*2 if projection.down else read) * fraction)
            write = ceil((write if projection.down else routes*f*2) * share)
        if caps.chips > 1:
            ici = 4 * routes * hidden * (caps.chips - 1) // caps.chips
            if projection:
                ici = ceil(ici * share) if projection.down else 0
    elif kind == "GatedDeltaNet":
        # Price sub-chunk lengths by extrapolating the verification kernel.
        family = "verify_delta"
        hv, c = attrs["H_v"], attrs["chunk_c"]
        dk, dv = ceil(attrs["D_k"]/128)*128, ceil(attrs["D_v"]/128)*128
        tiles = batch * hv
        blocks = ((dv, dk), (8, dk))
        live = (buffers+1)*dv*dk*4 + buffers*8*dk*4*7
        vpu += 6 * rows * hv * dk * dv
        if m >= c:
            family = "chunked_gated_deltanet"
            tiles *= ceil(m/c)
            blocks = ((dv, dk), (c, dk), (8, dk))
            terms = 4 * tiles * (2*c*(dk+dv) + c*c + 1)
            read += terms
            write += terms
            live = (2*buffers+1)*dv*dk*4 + buffers*4*(c*(2*dv + 4*dk) + 8*dk)
    elif kind == "RegionEpoch":
        family = "tpu_ici_overlap" if caps.chips > 1 else "tpu_pipeline"
    elif kind == "DeferredCarrier":
        family = "deferred_carrier"
        width = ceil(op.node.outputs[0].shape[-1]/128)*128
        if tm*(7*width + 512) < caps.mosaic_limit_bytes:
            live = tm*(7*width + 512)
        else:
            read += write
    elif kind == "EmbeddingLookup":
        weights = ceil(rows * weights / attrs["vocab"])

    read += weights
    key = ""
    if basis:
        useful = f"{basis}_useful_m{logical[0]}_n{logical[1]}_k{logical[2]}"
        key = useful if useful in sim._matrix else f"{basis}_issued_{d}x{d}x{d}"
    stage = TpuStage(family, read, write, read + write, live, ops, key, vpu, "f32",
                     tiles, buffers, ici_bytes=ici, split_k=split, block_shapes=blocks,
                     logical_m=logical[0], logical_n=logical[1], logical_k=logical[2], tile_m=tm)
    return stage, host


@lru_cache(maxsize=64)
def _tpu_pending_deltas(summary, kv_codec):
    """Adjust both sides of each transient KV edge, including the final commit."""
    if kv_codec is None:
        return {}
    width = 2 if kv_codec == "bf16" else 1
    return {t.name: (width - (2 if t.dtype == "bf16" else 1)) * prod(t.shape)
            // summary.spec.max_verify_m
            for node in summary.spec.ops if node.op.value == "KVQuantCommit" for t in node.outputs}


def _tpu_groups(summary, codec):
    """Fuse a carrier only when its entire result stays in one MXU program."""
    for count, ops in summary.sections:
        carrier = None
        for i, op in enumerate(ops):
            if op.kind == "DeferredCarrier" and i + 1 < len(ops):
                dot = ops[i + 1]
                outputs = {t.name for t in op.node.outputs}
                if (dot.kind == "Linear" and dot.node.inputs[0] in outputs
                        and all(summary.uses.get(n, 0) == dot.node.inputs.count(n) for n in outputs)
                        and not dot.projections and _weight_codec(dot.weights[0], codec) == "w8a8"
                        and op.attrs["partial_monoid"] == "max_abs_bits"
                        and op.node.outputs[0].shape[-1] <= 8192):
                    carrier = op
                    continue
            yield count, op, carrier
            carrier = None


def _tpu_accumulate(totals, groups, costs):
    for (count, op), cost in zip(groups, costs, strict=True):
        totals[op.family] += count * cost.body_us
        totals["overheads"] += count * (
            cost.issue_us + cost.serial_drain_us + cost.ici_us + cost.d2h_us)


@lru_cache(maxsize=128)
def _tpu_fixed(summary, sim, m, codec, kv_codec, q_split, o_split):
    """Cache stages independent of the prefix length and index-block alignment."""
    model = summary.spec
    delta = _tpu_pending_deltas(summary, kv_codec)
    programs, dynamic = {}, []
    host = 0
    custom_us = 0.
    for count, op, carrier in _tpu_groups(summary, codec):
        if op.kind == "CustomOp":
            custom_us += count * sim.op_cost(sim.custom_kernels[op.node.op_id]).us
            continue
        if (op.kind in _ATTENTION
                or any(slot.commit_rule == "index_complete_prefix" for slot in op.writes)):
            dynamic.append((count, op))
            continue
        split = 1
        if op.kind == "Linear":
            if op.role in ("q", "qkv", "q_proj", "q_gate_proj"):
                split = q_split
            elif op.role in ("projected", "o_proj"):
                split = o_split
        if sim.moe_prune.enabled and m > 1 and op.kind == "GroupedMoE" and op.stage_counts is not None:
            stage_items = tuple((st, c_st) for st, c_st in enumerate(op.stage_counts) if c_st)
        else:
            stage_items = ((None, count),)
        for st, c_st in stage_items:
            for projection in op.projections or (None,):
                stage_obj, transfer = _tpu_stage(op, model, sim, m, model.max_len, codec, kv_codec,
                                                 delta, split, carrier, projection, stage=st)
                fmt = projection.codec if projection else codec
                engine = _tpu_w4_engine(sim) if fmt == "w4a8" else sim
                stages, fixed = programs.setdefault(engine, ([], []))
                stages.append(stage_obj)
                fixed.append((c_st, op))
                host += c_st * transfer
    totals = dict.fromkeys(OP_FAMILIES, 0.)
    totals["norm_act"] = custom_us
    # prepare_tpu_stages deduplicates equal geometries and checks G5_TPU on each.
    for engine, (stages, fixed) in programs.items():
        _tpu_accumulate(totals, fixed, engine.prepare_tpu_stages(stages))
    return totals, tuple(dynamic), host


@lru_cache(maxsize=256)
def _tpu_us(summary, sim, m, ctx, codec, kv_codec, q_split, o_split, ple_overlap_us, flash):
    fixed, dynamic, host = _tpu_fixed(summary, sim, m, codec, kv_codec, q_split, o_split)
    delta = _tpu_pending_deltas(summary, kv_codec)
    stages = tuple(_tpu_stage(op, summary.spec, sim, m, ctx, codec, kv_codec, delta, flash=flash,
                              block_size=summary.index_block_size)[0]
                   for _, op in dynamic)
    priced = sim.simulate_tpu_stages(stages, ple_host_bytes=host,
                                     overlapped_l0_us=0. if ple_overlap_us is None else ple_overlap_us)
    totals = fixed.copy()
    _tpu_accumulate(totals, dynamic, priced["stages"])
    totals["overheads"] += priced["ple_stall_us"]
    return tuple(totals.values())


@dataclass(frozen=True, slots=True)
class ModelSimReport:
    """Per-round predictions. Family values are in milliseconds, host gap in microseconds."""
    model_name: str
    target_sku: str
    backend: str
    m: int
    ctx: int
    e_l: float
    codec: str
    kv_codec: str
    dense: float
    moe: float
    attention: float
    deltanet: float
    ple: float
    norm_act: float
    lm_head: float
    overheads: float
    peak_ram_bytes: int
    weight_bytes: int
    host_weight_bytes: int
    state_bytes: int
    scratch_bytes: int
    ram_budget_bytes: int
    fits_ram: bool
    gpu_ms_per_round: float
    wall_ms_per_round: float
    tok_per_s: float
    gpu_tok_per_s: float
    breakdown: tuple[tuple[str, float], ...]
    split_k_qkv: int
    split_k_oproj: int
    flash_splits: int
    concurrent_pairs: tuple[tuple[str, ...], ...]
    host_us: float
    used_calibrated_draft: bool
    weight_layout: str = "auto"
    operand_staging: str = "auto"
    swizzle_2d: bool = False
    g9_passed: bool = True
    g10_passed: bool = True
    extrapolated: bool = False
    calibration_provenance: object | None = None

    dense_ms = property(lambda self: self.dense)
    moe_ms = property(lambda self: self.moe)
    attention_ms = property(lambda self: self.attention)
    deltanet_ms = property(lambda self: self.deltanet)
    ple_ms = property(lambda self: self.ple)
    norm_act_ms = property(lambda self: self.norm_act)
    lm_head_ms = property(lambda self: self.lm_head)
    overheads_ms = property(lambda self: self.overheads)

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.calibration_provenance is None:
            del data["calibration_provenance"]
        return data


@lru_cache(maxsize=64)
def _simulator(profile, coeffs, moe_prune=None, physical_overlay=None, expected_sku=None):
    return SelkieSim(profile, coeffs, moe_prune=moe_prune,
                     physical_overlay=physical_overlay, expected_sku=expected_sku)


@lru_cache(maxsize=64)
def _geometry(summary):
    """Per-candidate extents for retained logits, journals and reusable temporaries."""
    codec = kv_codec = None
    q = o = flash = journal = live = 0
    for count, ops in summary.sections:
        for op in ops:
            a = op.attrs
            live = max(live, op.input_bytes + op.output_bytes)
            if op.kind == "Linear":
                codec = codec or a["codec"]
                if op.role in _QKV:
                    q = max(q, sum(a["segments"]))
                elif op.role in ("projected", "o_proj"):
                    o = max(o, sum(a["segments"]))
            elif op.kind in _ATTENTION:
                kv_codec = kv_codec or a["kv_codec"]
                flash = max(flash, a["H"] * (a["HD"] + 2))
            elif op.kind == "GatedDeltaNet":
                journal += count * (a["H_k"]*a["D_k"] + a["H_v"]*(a["D_v"]+1))
    return codec or "model_default", kv_codec or "model_default", q, o, flash, journal, live


def _sparse_moe_ms(sim, m, ctx, e_l, flash, eliminate_switch):
    if flash is None and not eliminate_switch and sim._native is None:
        result = sim.simulate_round(m, ctx, "greedy", e_l)
        gpu, wall = result["gpu_ms_per_round"], result["wall_ms_per_round"]
        parts = {k.removesuffix("_ms"): v for k, v in result.items() if k.endswith("_ms")}
        switch = 0.
    else:
        parts = sim.breakdown("full", m, ctx, "greedy", e_l, flash_splits=flash)
        switch = 24 * (sim.profile.enc_switch_us or 0.) / 1000. if eliminate_switch else 0.
        gpu, wall = sum(parts.values()) - switch, None
    norm = parts.get("router", 0.) + parts.get("loopmix", 0.)
    overhead = sum(parts.get(k, 0.) for k in ("overhead", "serial_drain", "joins", "draft"))
    times = (parts["dense"], parts["moe"], parts["attn"], 0., 0., norm, parts["lm_head"],
             overhead - switch)
    return times, gpu, wall


def _gpu_policy(sim, laws, m, layout, staging, swizzle, manual, k, dynamic, groups, ilp):
    traffic = col_panel64_penalty(sim.profile, m) if layout == "col_panel64" else 1.
    fused = col_panel64_penalty(sim.profile, m, fused_epilogue=True) if layout == "col_panel64" else 1.
    rate = 1.
    staging_cost = 1.
    if laws.direct_device_preferred and _geometry_hw(sim.profile).memory.unified_host_memory:
        if staging == "threadgroup_sram":
            staging_cost = 1.06
        if manual and k < laws.manual_loop_k_min:
            rate *= .43 if k <= 16 else .74 if k <= 32 else .81 if k <= 64 else .85
        if dynamic:
            rate *= .85
        atoms = (_tile_m(laws.atom_m, m) // laws.atom_m) * (64 // laws.atom_n)
        if groups > max(1, atoms // 2):
            rate *= .72
        if ilp > laws.max_accum_ilp:
            rate *= .25
    elif laws.staging_policy == "cp_async_smem" and staging in ("direct_device", "direct_device_l1"):
        staging_cost = 1.35
    boost = laws.swizzle_llc_boost if swizzle else 1.
    # Forcing a spilling matrix schedule displaces vector decode. Spills and
    # occupancy loss limit both useful arithmetic and load/store throughput.
    return _gpu_engine(sim, rate/staging_cost), (
        traffic*staging_cost/rate, boost, rate < 1., laws.atom_m, fused*staging_cost/rate)


def simulate_model(
    spec: ModelSpec,
    profile: TargetProfile | HardwareKnowledge | str,
    *,
    registry=None,
    m: int = 1,
    ctx: int = 2048,
    e_l: float = 1.0,
    codec_override: str | None = None,
    kv_codec_override: str | None = None,
    concurrent_pairs: tuple[tuple[str, ...], ...] = (),
    split_k_qkv: int | None = None,
    split_k_oproj: int | None = None,
    flash_splits: int | None = None,
    attn_tile_m: int | None = None,
    attn_splits: int | None = None,
    host_us: float | None = None,
    overlap_rho: float = 0.65,
    coeffs: CalibrationCoeffs | None = None,
    runtime: str = "auto",
    metal4_overlay: dict | None = None,
    use_calibrated_draft: bool = True,
    eliminate_enc_switch: bool = False,
    ple_overlap_us: float | None = None,
    weight_layout: str | None = None,
    operand_staging: str | None = None,
    swizzle_2d: bool | None = None,
    simdgroups: int | None = None,
    accum_ilp: int = 1,
    manual_k_loop: bool = False,
    k_per_call: int = 256,
    dynamic_k_in_loop: bool = False,
    allow_extrapolation: bool = False,
    overlay: DeploymentOverlay | None = None,
    physical_overlay: PhysicalCalibrationOverlay | str | Path | None = None,
    expected_sku: SkuFingerprint | None = None,
    moe_prune: str | MoePrunePolicy = "off",
    _summary_token: tuple[int, int] | None = None,
    calibration_provenance=None,
) -> ModelSimReport:
    """Price a round. Mean acceptance e_l is per stream, throughput is aggregate."""
    if not isinstance(spec, ModelSpec):
        raise TypeError("Expected a ModelSpec")
    if overlay is not None:
        if type(overlay) is not DeploymentOverlay:
            raise TypeError("Expected a DeploymentOverlay")
        verify_overlay_structure(spec, overlay, allow_extrapolation=allow_extrapolation)
        if flash_splits is not None:
            require(all(t.kv_splits == flash_splits for t in overlay.attention_tiles),
                    "flash_splits conflicts with an attention tile")
        if overlay.batch is not None:
            m = overlay.batch.verify_width_per_stream
    if type(m) is not int or type(ctx) is not int or min(m, ctx) < 1:
        raise ValueError("Expected positive integer width and context")
    if isinstance(e_l, bool) or not isfinite(e_l) or e_l <= 0:
        raise ValueError("Expected a positive finite mean acceptance")
    if e_l > m:
        raise ValueError("Mean accepted tokens e_l cannot exceed m")
    streams = overlay.batch.max_streams if overlay and overlay.batch else spec.max_batch
    extrapolated = m > spec.max_verify_m or ctx > spec.max_len or streams > spec.max_batch
    if extrapolated and not allow_extrapolation:
        raise ValueError(f"Requested m={m}, ctx={ctx} exceeds model bounds "
                         f"max_verify_m={spec.max_verify_m}, max_len={spec.max_len} "
                         "(pass allow_extrapolation=True for diagnostic extrapolation)")
    if codec_override is not None and codec_override not in SUPPORTED_CODECS:
        raise ValueError("Unsupported weight codec")
    if kv_codec_override not in (None, "bf16", "fp8", "fp8_e4m3fn"):
        raise ValueError("Unsupported KV codec")
    prune_policy = resolve_moe_prune_policy(moe_prune)
    pruning = prune_policy.enabled and m > 1
    if pruning:
        require(not isinstance(spec.contract, DraftKLNeutral), "draft proposal law must be preserved")
    if overlay:
        require(m == 1 or overlay.precision.row_invariant, "verification requires row invariance")
        codec_changed = bool(codec_override and any(
            _weight_codec(w, codec_override) != w.codec
            for pack in spec.weight_packs for w in pack.weights))
        kv_changed = bool(kv_codec_override and any(
            dict(op.attrs)["kv_codec"].removesuffix("_e4m3fn")
            != kv_codec_override.removesuffix("_e4m3fn")
            for op in spec.ops if op.op.value in _ATTENTION))
        if codec_changed or kv_changed or pruning:
            require(overlay.precision.mode != "exact_0ulp"
                    and (overlay.precision.max_kl_mbpb > 0 or overlay.precision.max_delta_mbpb > 0),
                    "expert pruning conflicts with precision budgets" if pruning else
                    "codec override conflicts with precision budgets")
            require(not isinstance(spec.contract, DraftKLNeutral),
                    "draft proposal law must be preserved")
    if not isinstance(concurrent_pairs, tuple) or any(
            not isinstance(pair, tuple) or len(pair) < 2 or
            not all(isinstance(name, str) and name for name in pair) for pair in concurrent_pairs):
        raise ValueError("Expected pairs of operation names")
    if any(s is not None and (type(s) is not int or s < 1)
           for s in (split_k_qkv, split_k_oproj, flash_splits, attn_tile_m, attn_splits)):
        raise ValueError("Expected positive integer split counts and attention tile sizes")
    if not 0 <= overlap_rho <= 1 or any(
            t is not None and (not isfinite(t) or t < 0) for t in (host_us, ple_overlap_us)):
        raise ValueError("Expected overlap in [0, 1] and finite nonnegative host times")
    # Load paths before caching so replacing an artifact at the same path takes effect.
    physical = _coerce_physical_overlay(physical_overlay, expected_sku)
    sim = _simulator(resolve_profile(profile), coeffs, prune_policy, physical, expected_sku)
    prof = sim.profile
    # Pairs are optional scheduling hints. Fall back before selecting a cost
    # path so unsupported overlap has exactly the serial schedule and price.
    sync = prof.knowledge.sync
    if concurrent_pairs and not (sync.effective_has_intra_encoder_concurrency or sync.has_graph_fork_join):
        concurrent_pairs = ()
    laws = arch_laws(prof)
    if weight_layout not in (None, "auto", "nt", "col_panel64", "mxu_tiled"):
        raise ValueError("Unsupported weight layout")
    if operand_staging not in (None, "auto", "direct_device", "direct_device_l1",
                                "threadgroup_sram", "cp_async_smem", "vmem_async_dma"):
        raise ValueError("Unsupported operand staging")
    if swizzle_2d is not None and type(swizzle_2d) is not bool:
        raise ValueError("Expected a boolean swizzle option")
    defaults = (weight_layout in (None, "auto") and operand_staging in (None, "auto")
                and swizzle_2d is None and simdgroups is None and accum_ilp == 1
                and not manual_k_loop and k_per_call == 256 and not dynamic_k_in_loop)
    if weight_layout in (None, "auto"):
        if prof.tpu:
            weight_layout = "mxu_tiled"
        elif prof.knowledge.memory.unified_host_memory and (not laws.direct_device_preferred or m < 4):
            weight_layout = "col_panel64"
        else:
            weight_layout = "nt"
    if operand_staging in (None, "auto"):
        operand_staging = laws.staging_policy
    if swizzle_2d is None:
        swizzle_2d = laws.swizzle_rows > 0 and m >= 64
    groups = 2 if simdgroups is None else simdgroups
    guards = check_arch_guardrails(prof, tile_m=matrix_tile_m(prof, m), simdgroups=groups,
                                   accum_ilp=accum_ilp, manual_k_loop=manual_k_loop,
                                   k_per_call=k_per_call, dynamic_k_in_loop=dynamic_k_in_loop)
    # Stating the existing single-stream geometry alone preserves the calibrated path.
    implicit = overlay is None or (overlay.batch is not None and streams == spec.max_batch == 1
                                   and overlay == DeploymentOverlay(batch=overlay.batch))
    summary = (_summary(spec, _summary_token) if implicit and streams == 1 else
               _deployed_summary(spec, overlay or DeploymentOverlay(), prof.knowledge, m, codec_override))
    calibrated = (implicit and defaults and prof.knowledge.memory.unified_host_memory
                  and backend_for_profile(prof) in ("metal4_nax", "metal3_simdgroup", "synthetic")
                  and use_calibrated_draft
                  and codec_override is None and kv_codec_override is None and not concurrent_pairs
                  and split_k_qkv is None and split_k_oproj is None
                  and attn_tile_m is None and attn_splits is None and _has_calibrated_geometry(summary))
    q = split_k_qkv or (4 if calibrated and m > 1 else 1)
    o = split_k_oproj or (12 if calibrated and m > 1 else 1)
    flash = attn_splits or flash_splits or (1 if prof.tpu else 20 if ctx <= 4096 else 32)
    if calibrated and flash_splits is None:
        # Below the global flash threshold the calibrated kernel uses two splits.
        flash = global_flash_splits(ctx) or 2
    if not calibrated and not prof.tpu:
        sim, policy = _gpu_policy(sim, laws, m, weight_layout, operand_staging, swizzle_2d,
                                  manual_k_loop, k_per_call, dynamic_k_in_loop, groups, accum_ilp)
    if runtime != "auto":
        # SelkieSim applies the runtime overlay atomically to both representations.
        sim = _derived_simulator(sim, sim.profile, runtime=runtime, metal4_overlay=metal4_overlay)
        prof = sim.profile
    if summary.custom_nodes:
        from copy import copy
        from .verifier_core import verify_model_spec
        verify_model_spec(spec, registry=registry)
        # A separate simulator identity isolates the cached bucket prices.
        sim = copy(sim)
        sim.custom_kernels = {
            node.op_id: sim.custom_op_spec(node, rows=m * summary.spec.max_batch,
                                          context=ctx, registry=registry)
            for node in summary.custom_nodes
        }
    sync_delta = sum(_sync_latency_delta(edge, sim.profile.knowledge) for edge in summary.sync_contracts)
    gpu = wall = None
    if calibrated:
        times, gpu, wall = _sparse_moe_ms(sim, m, ctx, e_l, flash_splits, eliminate_enc_switch)
    elif prof.tpu:
        us = _tpu_us(summary, sim, m, ctx, codec_override, kv_codec_override, q, o, ple_overlap_us, flash)
        times = tuple(t / 1000. for t in us)
        if coeffs is not None:
            times = tuple(t * sim._beta.get(fam, 1.) for fam, t in zip(OP_FAMILIES, times, strict=True))
    else:
        us = _gpu_us(summary, sim, m, ctx, codec_override, kv_codec_override, q, o, flash,
                     concurrent_pairs, overlap_rho, eliminate_enc_switch, policy,
                     attn_tile_m=attn_tile_m, attn_splits=attn_splits)
        times = tuple(t / 1000. for t in us)

    if sync_delta:
        times = (*times[:-1], max(0., times[-1] + sync_delta / 1000.))
    native, kv, q_width, o_width, partial, journal, live = _geometry(summary)
    device, host = _pack_bytes(summary, codec_override)
    state = _state_bytes(summary, ctx, kv_codec_override)
    batch = summary.spec.max_batch
    attention_bytes = 4 * batch * m * flash * partial
    if overlay and overlay.attention_tiles:
        attention_bytes = max(
            _tile_scratch(op.tile, op.attrs, m, batch) if op.tile else
            4 * batch * m * flash * op.attrs["H"] * (op.attrs["HD"] + 2)
            for _, ops in summary.sections for op in ops if op.kind in _ATTENTION)
        # The scalar report summarizes the largest explicitly requested fan-in.
        flash = max(t.kv_splits for t in overlay.attention_tiles)
    scratch = 4*batch*m*(spec.vocab + journal) + max(
        m * live, 4*batch*m*max(q*q_width, o*o_width), attention_bytes)
    peak = device + state + scratch
    if prof.knowledge.memory.unified_host_memory:
        peak += host
    budget = 9 * prof.ram_bytes // 10
    fits = peak <= budget and (prof.tpu is None or host <= 9 * prof.tpu.host_ram_bytes // 10)
    override_host = host_us is not None
    if sim._native is not None:
        clocks = sim._native_round(dict(zip(OP_FAMILIES, times)), m, "greedy", e_l)
        gpu, wall = clocks["gpu_ms_per_round"], clocks["wall_ms_per_round"]
        times = (*times[:-1], times[-1] + clocks["agx_minus_hw_us"] / 1000.)
        if host_us is None:
            host_us = clocks["host_us"]
    if gpu is None:
        gpu = sum(times)
    if host_us is None:
        host_us = sim._host.get("full", 0.)
        if calibrated:
            host_us = sim._host.get("greedy", host_us)
    if wall is None or override_host:
        wall = gpu + host_us / 1000.
    accepted = e_l * streams
    return ModelSimReport(
        spec.name, prof.key.sku, backend_for_profile(prof), m, ctx, e_l,
        codec_override or native, kv_codec_override or kv, *times,
        peak, device, host, state, scratch, budget, fits,
        gpu, wall, 1000.*accepted/wall, 1000.*accepted/gpu, tuple(zip(OP_FAMILIES, times)),
        q, o, flash, concurrent_pairs, host_us, calibrated, weight_layout, operand_staging,
        swizzle_2d, guards.checks[0][1], guards.checks[1][1], extrapolated, calibration_provenance)


# The composition root supplies the lowering pass. Model pricing stays independent
# of the higher-level solver, which also uses the byte accounting in this module.
_platform_partitioner = None


def _register_platform_partitioner(partition):
    global _platform_partitioner
    _platform_partitioner = partition


def simulate_platform(
    spec: ModelSpec, profile: HardwareProfile | str = "apple10_cpu_ane", *,
    phase: str = "decode", m: int = 1, ctx: int = 2048, e_l: float = 1.0,
    codec_override: str | None = None, allow_fp16_promotion: bool = True,
    allow_column_sharding: bool = True, allow_chunk_pipeline: bool = True,
) -> tuple["HeterogeneousPlan", PlatformReport]:
    """Partition and price one verification round or a prompt of m tokens.

    Prefill partitions the prompt into spatial tiles on the original graph.
    All prompt tokens count toward throughput. Only verification and decode
    use speculative acceptance and the graph's verification-width limit.
    """
    if not isinstance(spec, ModelSpec):
        raise TypeError("Expected a ModelSpec")
    if isinstance(profile, str):
        profile = load_hardware_profile(profile)
    if not isinstance(profile, HardwareProfile):
        raise TypeError("Expected a HardwareProfile or platform name")
    if phase not in ("decode", "verify", "prefill"):
        raise ValueError("Expected decode, verify or prefill")
    limit = spec.max_len if phase == "prefill" else spec.max_verify_m
    if type(m) is not int or not 1 <= m <= limit:
        raise ValueError(f"Expected {phase} width m in [1, {limit}]")
    if type(ctx) is not int or not 1 <= ctx <= spec.max_len:
        raise ValueError(f"Expected context length in [1, {spec.max_len}]")
    if type(e_l) not in (int, float) or not isfinite(e_l) or not 0 < e_l <= m:
        raise ValueError("Expected finite mean acceptance in (0, m]")
    if any(type(flag) is not bool for flag in (
            allow_fp16_promotion, allow_column_sharding, allow_chunk_pipeline)):
        raise ValueError("Expected boolean platform options")
    if _platform_partitioner is None:
        raise RuntimeError("Platform partitioning is unavailable")
    hw = profile.knowledge
    plan = _platform_partitioner(
        spec, engines=hw.engines, fabric=hw.fabric, links=hw.links, m=m, ctx=ctx,
        codec_override=codec_override, allow_fp16_promotion=allow_fp16_promotion,
        allow_column_sharding=allow_column_sharding, allow_chunk_pipeline=allow_chunk_pipeline)
    plan = plan.with_workload(hw, e_l=float(m) if phase == "prefill" else float(e_l),
                              extrapolated=m > spec.max_verify_m or ctx > spec.max_len)
    report = SelkieSim.simulate_heterogeneous(plan.program, hw, platform_id=profile.platform_id)
    return plan, report


@dataclass(frozen=True, slots=True)
class CausalSliceCostSummary:
    """Logical materialized schedule. Expert scans assume maximal route diversity.

    A scan reads each active panel once per dispatch across streams. The
    row-stream alternative fetches the active parameters anew for every row.
    Neither quantity estimates cache misses or measures physical bandwidth.
    """
    visit_windows: tuple
    dense_flops: int
    active_flops: int
    dense_backward_flops: int
    active_backward_flops: int
    visit_flops_saved: tuple
    native_visit_ops_saved: int
    channel_first_scan_bytes: int
    row_first_scan_bytes: int
    weight_row_stream_bytes: int
    kv_bytes: int
    conv_bytes: int
    other_state_bytes: int
    scratch_pool_bytes: int
    scratch_peak_bytes: int
    activation_read_bytes: int
    activation_write_bytes: int
    state_read_bytes: int
    publish_bytes: int
    unfused_transfer_bytes: int

    @property
    def flops_saved(self):
        return self.dense_flops - self.active_flops

    @property
    def training_flops_saved(self):
        return self.flops_saved + self.dense_backward_flops - self.active_backward_flops


def _causal_runs(mask, contract):
    """Half-open absolute intervals, counting sibling queries separately."""
    if contract.parents:
        positions = []
        for i, parent in enumerate(contract.parents):
            pos = contract.prefix if parent < 0 else positions[parent] + 1
            positions.append(pos)
            if mask & (1 << i):
                yield pos, pos + 1
        return
    while mask:
        lo = (mask & -mask).bit_length() - 1
        end = mask | (mask - 1)
        hi = ((end + 1) & ~end).bit_length() - 1
        yield contract.prefix + lo, contract.prefix + hi
        mask &= -1 << hi


def _causal_contractions(op, masks, work, shapes, contract, inputs=None):
    from .autodiff import _matmul_flops
    from .ops import OpKind as K

    if not work:
        return 0
    if op.op is K.Linear:
        return 2 * shapes[op.weights[0]][1] * sum(
            m.bit_count() * t.shape[-1] for m, t in zip(masks, op.outputs, strict=True))
    if op.op in (K.GQAAttention, K.SparseIndexerAttention):
        query = masks[0] if op.op is K.SparseIndexerAttention else work
        cost = sum(_matmul_flops(op, shapes, 1, hi) - _matmul_flops(op, shapes, 1, lo)
                   for lo, hi in _causal_runs(query, contract))
        return cost
    return _matmul_flops(op, shapes, 1, work.bit_count())


def _dispatch_count(mask):
    """One launch per contiguous run, including disjoint runs of the same panel."""
    return (mask & ~(mask << 1)).bit_count()


def _projection_scans(op, masks, rows, ws, panels, split_mode):
    # A separate backing starts a new alignment domain. In a fused backing
    # use prefix differences so adjacent segments share padded code panels.
    attrs = dict(op.attrs)
    widths = attrs["segments"]
    if len(masks) == 1:
        masks = masks * len(widths)
    common = masks[0]
    union = 0
    for mask in masks:
        common &= mask
        union |= mask
    streams = rows // union.bit_count()
    bias_index = next((i for i, w in enumerate(ws) if len(w.shape) == 1), len(ws))
    matrices = ws[:bias_index]
    bias_bytes = weight_nbytes(ws[bias_index]) // sum(widths) if bias_index < len(ws) else 0
    # The byte-feature transform, when present, follows the vocabulary bias.
    extra = sum(weight_nbytes(w) for w in ws[bias_index + 1:])
    channel = row = extra * _dispatch_count(union)
    streamed = extra * rows
    common_scans = _dispatch_count(common)
    prefix = {0: 0}
    offset = previous = 0
    for i, (mask, width) in enumerate(zip(masks, widths, strict=True)):
        offset += width
        if len(matrices) > 1:
            size = weight_nbytes(matrices[i])
        else:
            w = matrices[0]
            stop = codec_weight_nbytes((offset, w.shape[1]), w.codec, w.scale_dtype)
            size = stop - previous
            previous = stop
        size += width * bias_bytes
        prefix[offset] = prefix[offset - width] + size
        channel += size * _dispatch_count(mask)
        row += size * (common_scans + _dispatch_count(mask & ~common))
        streamed += size * streams * mask.bit_count()
    # Adjacent row ranges in distinct certified rectangles scan separately.
    # Only the alternative schedule is estimated from the segment masks.
    actual = sum((prefix[p.col_off + p.col_w] - prefix[p.col_off] + extra)
                 * _dispatch_count(p.mask) for p in panels)
    return (actual, row, streamed) if split_mode == "channel_first" else (channel, actual, streamed)


def _causal_weight_bytes(op, masks, rows, weights, panels, split_mode):
    from .ops import OpKind as K

    if not rows or not op.weights:
        return 0, 0, 0
    ws = [weights[name] for name in op.weights]
    ws = [weights[w.tied_to] if w.tied_to else w for w in ws]
    if op.op is K.Linear:
        return _projection_scans(op, masks, rows, ws, panels, split_mode)
    total = sum(weight_nbytes(w) for w in ws)
    first = ws[0]
    work = 0
    for mask in masks:
        work |= mask
    runs = _dispatch_count(work)
    if op.op is K.GroupedMoE:
        a = dict(op.attrs)
        calls = a["K"] * rows
        expert = total // a["E"]
        per_row = calls // work.bit_count()
        scan = 0
        while work:
            start = work & -work
            end = (work + start) & -(work + start)
            length = end.bit_length() - start.bit_length()
            scan += min(length * per_row, a["E"]) * expert
            work ^= end - start
        return scan, scan, calls * expert
    if op.op is K.EmbeddingLookup:
        table = weight_nbytes(first)
        cost = runs * (total - table) + rows * (table // first.shape[0])
        return cost, cost, cost
    return runs * total, runs * total, rows * total


def price_causal_slice(spec: ModelSpec, sliced_plan: CausalSlicePlan) -> CausalSliceCostSummary:
    """Compare against all-row forward work, with the same logical time base.

    Native visit counts exclude readout and clamp relative projection to the
    visible history. Scratch uses last-reader release, with no in-place reuse
    between inputs and outputs of the same operation. History reads charge
    each referenced snapshot once per consumer, up to its physical capacity.
    """
    from .autodiff import TrainingOp, _matmul_flops, build_training_graph
    from .ops import OpKind as K
    from .verifier import verify_causal_slice_soundness

    c, cert = sliced_plan.contract, sliced_plan.certificate
    verify_causal_slice_soundness(spec, sliced_plan, c, cert)
    batch = c.streams
    ops = spec.ops
    live_vjp = set(cert.live_vjp)
    dense_backward = active_backward = 0
    if cert.forward_edges:
        ops = build_training_graph(spec, batch_size=batch, seq_len=c.n).forward_ops
    weights = {w.name: w for pack in spec.weight_packs for w in pack.weights}
    shapes = {name: w.shape for name, w in weights.items()}
    rows, work = dict(cert.rows), dict(cert.effects)
    input_masks = dict(cert.reads)
    visit = {op.op_id: v.visit_id for v in spec.visits for op in v.ops}
    windows = {w.op_id: w for w in sliced_plan.windows}
    panels = {}
    for rect in sliced_plan.rectangles:
        panels.setdefault(rect.op_id, []).append(rect)
    per_visit = tuple((v.visit_id, tuple(windows[o.op_id] for o in v.ops if o.op_id in windows))
                      for v in spec.visits)
    saved = Counter()
    dense = active = native = channel = row = streamed = 0
    tensors = {t.name: t for op in ops for t in op.outputs}
    born = {t.name: i for i, op in enumerate(ops) for t in op.outputs}
    last = born.copy()
    costs = {}
    reads = 0
    # A zero-row reduction still publishes the scalar loss (possibly auxiliary).
    writes = _tensor_bytes(tensors["loss"]) if cert.forward_edges and not c.active else 0
    for name, t in tensors.items():
        # A non-sequence output (e.g. a fixed feature table) has one extent.
        if len(t.shape) >= 2 and t.shape[:2] in ((spec.max_batch, spec.max_verify_m), (batch, c.n)):
            costs[name] = _tensor_bytes(t) // prod(t.shape[:2]) * batch
        else:
            costs[name] = None

    def amount(name, mask):
        if not mask:
            return 0
        per = costs[name]
        return _tensor_bytes(tensors[name]) if per is None else per * mask.bit_count()

    edges = dict(sliced_plan.transfers)
    for i, op in enumerate(ops):
        key = op.op_id
        masks = tuple(rows.get(t.name, 0) for t in op.outputs)
        mask = work.get(key, 0)
        if cert.forward_edges:
            # Preserve full-domain auxiliary objectives and detached features.
            # Only the vocabulary dot has an ignore-index proof in the CE op.
            full = _matmul_flops(op, shapes, batch, c.n)
            backward = _matmul_flops(op, shapes, batch, c.n, backward=True)
            dense_backward += backward
            used = full
            if op.op is TrainingOp.FusedLinearCrossEntropy:
                # Auxiliary objectives can remain active with no CE rows.
                # At zero length only the fixed vocabulary transform remains.
                mask = c.active
                masks = (mask,)
                projections = op.weights[:-1] if "byte_features" in op.inputs else op.weights
                unit = 2 * batch * sum(prod(shapes[w]) for w in projections if len(shapes[w]) == 2)
                unused = unit * (c.n - mask.bit_count())
                used -= unused
                if not mask:
                    used -= _matmul_flops(op, shapes, batch, 0)
                    backward -= _matmul_flops(op, shapes, batch, 0, backward=True)
                if live_vjp == {key} and set(cert.grad_weights) <= set(op.weights[:2]):
                    backward = 2 * unit * mask.bit_count()
                else:
                    backward -= 3 * unused
            elif key not in live_vjp and any(m != c.all for m in masks):
                used = batch * _causal_contractions(op, masks, mask, shapes, c, input_masks[key])
            if key in live_vjp:
                active_backward += backward
        else:
            full = batch * _causal_contractions(op, (c.all,) * len(masks), c.all, shapes, c)
            used = batch * _causal_contractions(op, masks, mask, shapes, c, input_masks[key])
        dense += full
        active += used
        if key in visit:
            cut = full - used
            saved[visit[key]] += cut
            if dict(op.attrs).get("mode") == "rel_proj":
                width = shapes[op.weights[0]][0]
                unit = full // (c.n * width)
                def padded(n):
                    k = min(n, width)
                    return k * width - k * (k + 1) // 2
                cut -= unit * sum(padded(hi) - padded(lo) for lo, hi in _causal_runs(c.all ^ mask, c))
            native += cut
        a, b, d = _causal_weight_bytes(op, masks, batch * mask.bit_count(), weights,
                                       panels.get(key, ()), sliced_plan.split_mode)
        channel += a
        row += b
        streamed += d
        for j, name in enumerate(op.inputs):
            if name in tensors and (key, j) in edges:
                last[name] = i
                reads += amount(name, edges[key, j])
    index = {o.op_id: i for i, o in enumerate(ops)}
    for (key, j), mask in edges.items():
        if isinstance(j, str) and j in tensors:
            last[j] = max(last[j], index[key])
            reads += amount(j, mask)
    delta = [0] * (len(ops) + 1)
    saves = dict(cert.saved)
    allocations = dict(sliced_plan.allocations)
    pool = 0
    for name, start in born.items():
        size = allocations.get("ssa:" + name, 0)
        writes += amount(name, rows.get(name, 0))
        pool += size
        delta[start] += size
        delta[last[name] + 1] -= size - amount(name, saves.get(name, 0))
    peak = live = 0
    for step in delta:
        live += step
        peak = max(peak, live)
    slots = {s.name: s for s in spec.state_slots}
    commits = dict(cert.commits)
    kv = conv = other = temp = history = publish = 0
    for name, s in slots.items():
        capacity = allocations.get("state:" + name, 0)
        size = s.nbytes // s.shape[0] * batch
        count = commits.get(name, 0).bit_count()
        if s.lifetime == "round_temp":
            temp += capacity
        elif s.kind.startswith("kv_"):
            kv += capacity
            publish += size // s.shape[2] * count
            continue
        elif s.kind == "conv_hist":
            conv += capacity
        else:
            other += capacity
        if count:
            publish += size // s.shape[1] * count if s.kind in ("token_hist", "ring_fifo") else size
    for _, name in sliced_plan.state_reads:
        s = slots[name]
        size = s.nbytes // s.shape[0] * batch
        if s.kind.startswith("kv_"):
            size = size // s.shape[2] * min(c.prefix, s.shape[2])
        history += size
    scan = channel if sliced_plan.split_mode == "channel_first" else row
    return CausalSliceCostSummary(per_visit, dense, active, dense_backward, active_backward,
                                  tuple(saved.items()), native,
                                  channel, row, streamed, kv, conv, other, pool + temp, peak + temp,
                                  reads, writes, history, publish, scan + reads + writes + history + publish)


@dataclass(frozen=True, slots=True)
class Rank1Plane:
    """One episode slot and its immutable, packed prefix journal.

    Slot IDs are indices in ModelSpec.state_slots. Head ranges exclude the
    upper endpoint and are relative to the start of this single-stream slot.
    """
    slot_id: int
    slot: str
    journal: str
    heads: int
    keys: int
    dv: int
    dk: int
    nbytes: int

    def validate(self):
        require(type(self.slot_id) is int and self.slot_id >= 0
                and all(type(s) is str and s for s in (self.slot, self.journal))
                and self.slot != self.journal, "invalid rank-one storage")
        require(all(type(n) is int and n > 0 for n in
                    (self.heads, self.keys, self.dv, self.dk, self.nbytes))
                and self.heads % self.keys == 0
                and self.nbytes == 4 * self.heads * self.dv * self.dk, "invalid rank-one geometry")
        return self

    def head_slice(self, head):
        require(type(head) is int and 0 <= head < self.heads, "head outside rank-one plane")
        size = self.dv * self.dk
        return head * size, (head + 1) * size

    def head_byte_slice(self, head):
        lo, hi = self.head_slice(head)
        return 4 * lo, 4 * hi


def _validate_planes(planes):
    for plane in planes:
        plane.validate()
    require(len({p.slot_id for p in planes}) == len(planes)
            and len({s for p in planes for s in (p.slot, p.journal)}) == 2 * len(planes),
            "aliased rank-one slots or journals")


def extract_rank1_planes(spec: ModelSpec) -> tuple[Rank1Plane, ...]:
    """Resolve each rank-one commit binding back to a unique tree producer."""
    slots = {s.name for s in spec.state_slots}
    bindings = {b.slot: b for b in spec.commit_bindings}
    require(len(slots) == len(spec.state_slots) and len(bindings) == len(spec.commit_bindings),
            "duplicate state slot or commit binding")
    nodes = spec.ops
    producers = {t.name: op for op in nodes for t in op.outputs}
    counts = Counter(t.name for op in nodes for t in op.outputs)
    producer_ids = Counter(op.op_id for op in nodes)
    aliases = {s.alias_group for s in spec.state_slots if s.alias_group}
    weight_names = {w.name for pack in spec.weight_packs for w in pack.weights}
    planes = []
    for slot_id, slot in enumerate(spec.state_slots):
        binding = bindings.get(slot.name)
        if slot.kind != "delta_state":
            require(slot.commit_rule != "delta_rank1_prefix"
                    and not (binding and binding.rule == "delta_rank1_prefix"),
                    "rank-one binding requires delta state")
            continue
        require(slot.lifetime == "episode" and slot.commit_rule == "delta_rank1_prefix"
                and slot.dtype == "f32" and not slot.alias_group
                and slot.name not in aliases and slot.name not in producers
                and slot.name not in weight_names
                and binding and binding.rule == slot.commit_rule and len(binding.values) == 1,
                "invalid delta state or commit binding")
        journal, = binding.values
        op = producers.get(journal)
        require(op is not None and journal not in slots and journal not in aliases
                and journal not in weight_names and counts[journal] == 1
                and op.op_id == binding.producer and producer_ids[op.op_id] == 1
                and op.op.value == "GatedDeltaNet" and len(op.outputs) == 2
                and op.state_reads == (slot.name,) and not op.state_writes
                and op.outputs[-1].name == journal, "invalid journal producer")
        a = dict(op.attrs)
        require(a.get("tree") is True and len(slot.shape) == 4 and slot.shape[0] == 1
                and all(type(n) is int and n > 0 for n in slot.shape)
                and slot.shape[1:] == (a.get("H_v"), a.get("D_v"), a.get("D_k")),
                "expected a single-stream tree producer with matching state")
        plane = Rank1Plane(slot_id, slot.name, journal, a["H_v"], a.get("H_k"),
                           a["D_v"], a["D_k"], slot.nbytes).validate()
        width = plane.keys * plane.dk + plane.heads * (plane.dv + 1)
        t = op.outputs[-1]
        require(t.dtype == "f32" and t.layout == "row_major"
                and t.shape == (1, spec.max_verify_m, width)
                and t.strides == (spec.max_verify_m * width, width, 1),
                "invalid journal dtype, shape or stride")
        planes.append(plane)
    _validate_planes(planes)
    return tuple(planes)


@dataclass(frozen=True, slots=True)
class CommitDispatch:
    groups: int
    read_bytes: int
    write_bytes: int
    issued_bytes: int
    alu_ops: int
    scratch_rw_bytes: int = 0
    launches: int = 1
    barriers: int = 1

    def validate(self):
        require(all(type(n) is int and n >= 0 for n in
                    (self.groups, self.read_bytes, self.write_bytes, self.issued_bytes,
                     self.alu_ops, self.scratch_rw_bytes, self.launches, self.barriers))
                and self.groups > 0 and self.issued_bytes == self.read_bytes + self.write_bytes
                and self.launches == self.barriers == 1, "invalid dispatch accounting")


def _check_replay_ownership(planes, proofs, capacities, line_bytes, prior_op_ids):
    import sys

    require(proofs, "missing partition proofs")
    # A live PartitionProof already has a loaded execution ABI. Resolve its
    # verifier only on demand, without importing the lowering layer into L2.
    abi = sys.modules.get("selkie.lower.execution_plan")
    require(abi is not None, "partition verifier unavailable")
    remaining = {p.slot_id: p for p in planes}
    if capacities is None:
        capacities = {p.slot_id: p.nbytes for p in planes}
    require(isinstance(capacities, Mapping) and all(type(k) is int and k >= 0 for k in capacities),
            "expected replay slot capacities with integer keys")
    seen_names: set[str] = set()
    for proof in proofs:
        require(type(proof) is abi.PartitionProof and type(proof.slot_id) is int,
                "invalid replay partition proof")
        plane = remaining.pop(proof.slot_id, None)
        require(plane is not None, "unknown or duplicate replay slot")
        slot = capacities.get(plane.slot_id)
        if type(slot) is int:
            slot = abi.BufferSlot(plane.slot_id, plane.slot, abi.StorageClass.SCRATCH_TEMP, slot)
        else:
            require(type(slot) is abi.BufferSlot and type(slot.slot_id) is int
                    and slot.slot_id == plane.slot_id and slot.name == plane.slot
                    and slot.storage is not abi.StorageClass.WEIGHT_RO
                    and type(slot.align) is int and slot.align > 0 and slot.align % line_bytes == 0,
                    f"invalid replay buffer metadata for {plane.slot}")
        require(slot.name not in seen_names, "duplicate replay buffer name")
        seen_names.add(slot.name)
        abi.verify_partition_proof(proof, slot, line_bytes=line_bytes, prior_op_ids=prior_op_ids)
        # The execution verifier checks alignment, IDs and producer order.
        # Replay additionally needs a bijection from whole heads to owners.
        require(proof.cutoff is None and proof.base_offset == 0 and proof.nbytes == plane.nbytes
                and proof.grain_bytes == 4 * plane.dv * plane.dk
                and len(proof.partition_ids) == len(proof.element_owners) == plane.heads
                and set(proof.element_owners) == set(proof.partition_ids),
                f"incomplete head partition for {plane.slot}")
    require(not remaining, "missing replay slot proof")


@dataclass(frozen=True, slots=True)
class CommitDomainPlan:
    payload: CommitDispatch
    residue: CommitDispatch
    replay: CommitDispatch
    serial_replay: CommitDispatch
    planes: tuple[Rank1Plane, ...]
    rows: int
    updates_bytes: int
    scratch_bytes: int
    proof_verified: bool
    proof_reason: str
    unproven_parallel_credit_us: float = 0.0
    # Keep the witness so replacing a flag or widening a grid cannot certify a plan.
    _proofs: tuple = ()
    _line_bytes: int = 128
    _prior_op_ids: frozenset[str] = frozenset()
    _required_payload_read: int | None = None
    _required_payload_write: int | None = None
    _required_updates_bytes: int | None = None

    @property
    def journal_bytes(self):
        # Every value head reloads its key, including heads sharing a key row.
        return 4 * self.rows * sum(p.heads * (p.dk + p.dv + 1) for p in self.planes)

    def validate(self):
        require(type(self.rows) is int and self.rows > 0 and self.planes
                and type(self.updates_bytes) is int and type(self.scratch_bytes) is int
                and type(self.proof_verified) is bool and self.proof_reason
                and self.unproven_parallel_credit_us == 0.0, "invalid commit domain")
        _validate_planes(self.planes)
        for phase in (self.payload, self.residue, self.replay, self.serial_replay):
            phase.validate()
        state = sum(p.nbytes for p in self.planes)
        if self._required_updates_bytes is not None:
            require(self.updates_bytes >= self._required_updates_bytes,
                    "updates_bytes below required episode updates")
        other = self.updates_bytes - state
        require(other >= 0, "insufficient state update bytes")
        if self._required_payload_read is not None:
            require(self.payload.read_bytes == self._required_payload_read,
                    "payload read_bytes conservation mismatch")
        if self._required_payload_write is not None:
            require(self.payload.write_bytes == self._required_payload_write,
                    "payload write_bytes conservation mismatch")
        require(self.payload.groups == 1 and self.payload.alu_ops == 4 * self.payload.issued_bytes
                and self.payload.scratch_rw_bytes == 0
                and self.residue == CommitDispatch(1, other, other, 2 * other, 0),
                "invalid payload or residual update")
        if self.proof_verified:
            _check_replay_ownership(self.planes, self._proofs, None, self._line_bytes, self._prior_op_ids)
        groups = sum(p.heads for p in self.planes) if self.proof_verified else 1
        journal = self.journal_bytes
        require(self.replay.groups == groups and self.replay.read_bytes == state + journal
                and self.replay.write_bytes == state and self.replay.alu_ops == 3 * (state // 4) * self.rows
                and self.replay.scratch_rw_bytes == 2 * journal + 3 * state * self.rows
                and self.scratch_bytes == 4 * self.rows * max(p.dk + p.dv + 1 for p in self.planes)
                and self.serial_replay == replace(self.replay, groups=1), "invalid replay accounting")
        return self


def _episode_update_bytes(slot, rows):
    # Append-only buffers update one row per candidate. Other episode state
    # (including control state) is reserved in full for the round.
    # Note: index_blocks conservatively reserves one block per candidate row.
    if slot.kind in ("kv_linear", "kv_ring"):
        return rows * (slot.nbytes // slot.shape[2])
    if slot.kind in ("index_blocks", "token_hist"):
        return rows * (slot.nbytes // slot.shape[1])
    return slot.nbytes


def plan_disjoint_commit(spec, m, *, updates_bytes=None, partition_proofs=(), slot_capacities=None,
                         prior_op_ids=frozenset(), line_bytes=128, scratch_budget_bytes=None,
                         require_partition_proofs=True) -> CommitDomainPlan:
    """Split the serial path walk from ordered, independently owned head replay.

    Omitted capacities use the model's slot sizes. Disabling proof verification
    forces serial replay. It cannot authorize a parallel dispatch.
    """
    from .verifier_core import verify_model_spec

    require(type(m) is int and 1 <= m <= spec.max_verify_m and spec.max_batch == 1 and spec.post_ops
            and spec.post_ops[-1].op.value == "TreeVerifyCommit", "expected single-stream tree commit")
    verify_model_spec(spec)
    op = spec.post_ops[-1]
    planes = extract_rank1_planes(spec)
    writes = set(op.state_writes)
    inputs = Counter(op.inputs)
    require(planes and not op.weights and len(op.outputs) == 1 and len(writes) == len(op.state_writes)
            and writes.issubset(s.name for s in spec.state_slots)
            and all(p.slot in writes and inputs[p.journal] == 1 for p in planes),
            "invalid state ownership or missing journal input")
    state = sum(p.nbytes for p in planes)
    required_updates = sum(_episode_update_bytes(s, m) for s in spec.state_slots if s.lifetime == "episode")
    if updates_bytes is None:
        updates_bytes = required_updates
    require(type(updates_bytes) is int and updates_bytes >= required_updates and updates_bytes >= state,
            "insufficient state update bytes")
    other = updates_bytes - state
    tensors = {t.name: t for node in spec.ops for t in node.outputs}
    read = m * (sum(_tensor_bytes(tensors[n]) for n in op.inputs if n in tensors) // spec.max_verify_m)
    write = m * (sum(map(_tensor_bytes, op.outputs)) // spec.max_verify_m)
    payload = CommitDispatch(1, read, write, read + write, 4 * (read + write))
    residue = CommitDispatch(1, other, other, 2 * other, 0)
    scratch = 4 * m * max(p.dk + p.dv + 1 for p in planes)
    journal = 4 * m * sum(p.heads * (p.dk + p.dv + 1) for p in planes)
    serial = CommitDispatch(1, state + journal, state, 2 * state + journal,
                            3 * (state // 4) * m, 2 * journal + 3 * state * m)
    conservation = dict(_required_payload_read=read, _required_payload_write=write,
                        _required_updates_bytes=required_updates)
    try:
        require(require_partition_proofs is True, "partition verification disabled")
        require(scratch_budget_bytes is None or
                (type(scratch_budget_bytes) is int and scratch <= scratch_budget_bytes),
                "replay exceeds scratch budget")
        proofs = tuple(partition_proofs)
        _check_replay_ownership(planes, proofs, slot_capacities, line_bytes, prior_op_ids)
    except (ValueError, TypeError) as exc:
        return CommitDomainPlan(payload, residue, serial, serial, planes, m, updates_bytes,
                                scratch, False, str(exc), **conservation).validate()
    replay = replace(serial, groups=sum(p.heads for p in planes))
    return CommitDomainPlan(payload, residue, replay, serial, planes, m, updates_bytes,
                            scratch, True, "verified", _proofs=proofs, _line_bytes=line_bytes,
                            _prior_op_ids=frozenset(prior_op_ids or ()), **conservation).validate()


@dataclass(frozen=True, slots=True)
class CommitPriceReport:
    payload_us: float
    residue_us: float
    replay_us: float
    serial_replay_us: float
    extra_launch_us: float
    total_us: float
    serial_total_us: float
    dram_bytes: int
    scratch_per_group_bytes: int
    replay_groups: int
    proof_verified: bool
    unproven_parallel_credit_us: float = 0.0


def _dispatch_body_us(phase, sim, hits=0):
    """Price a phase without issue. The composite owns its internal launches."""
    cost = sim.op_cost(OpSpec("norm_act", phase.groups, phase.read_bytes, phase.write_bytes,
                              reusable_bytes=hits, alu_ops=phase.alu_ops))
    require(cost.l2_bytes == hits, "profile cannot serve the specified cache hits")
    body = cost.us - sim.profile.issue_us
    if phase.scratch_rw_bytes:
        # OpSpec has no local port. Apply the aggregate scratch bandwidth
        # floor within this dispatch, keeping local traffic out of DRAM.
        scratch = sim.profile.knowledge.memory.scratchpad()
        require(scratch and scratch.rw_gbs > 0, "missing local bandwidth for replay")
        body = max(body, phase.scratch_rw_bytes / (1000 * scratch.rw_gbs))
    return body


def price_disjoint_commit(plan, sim, *, payload_hit_bytes=0) -> CommitPriceReport:
    """Sequential phases, excluding the enclosing operation's own launch."""
    plan.validate()
    require(type(payload_hit_bytes) is int and 0 <= payload_hit_bytes <= plan.payload.read_bytes,
            "invalid payload hit bytes")
    payload = _dispatch_body_us(plan.payload, sim, payload_hit_bytes)
    residue = _dispatch_body_us(plan.residue, sim)
    replay = _dispatch_body_us(plan.replay, sim)
    serial = _dispatch_body_us(plan.serial_replay, sim)
    extra = 2 * (sim.profile.issue_us + sim.profile.serial_drain_us)
    dram = plan.payload.issued_bytes - payload_hit_bytes + plan.residue.issued_bytes + plan.replay.issued_bytes
    return CommitPriceReport(payload, residue, replay, serial, extra,
                             payload + residue + replay + extra, payload + residue + serial + extra,
                             dram, plan.scratch_bytes, plan.replay.groups, plan.proof_verified)


@dataclass(frozen=True, slots=True)
class RouterDomainPlan:
    scores: CommitDispatch
    select: CommitDispatch
    experts: int
    width: int
    top_k: int
    rows: int
    norm: str
    source_bytes: int
    weight_bytes: int
    scratch_bytes: int
    max_score_bytes: int = 16 * 64 * 4

    def validate(self):
        self.scores.validate()
        self.select.validate()
        e, n, k, m = self.experts, self.width, self.top_k, self.rows
        require(all(type(x) is int and x > 0 for x in
                    (e, n, k, m, self.source_bytes, self.weight_bytes, self.scratch_bytes,
                     self.max_score_bytes)) and self.scratch_bytes <= self.max_score_bytes
                and k <= e and self.norm in ("softmax_topk", "softmax"), "invalid router geometry")
        require(self.scores.groups == e and self.select.groups == 1
                and self.scores.read_bytes == self.weight_bytes + e * self.source_bytes
                and self.scores.write_bytes == self.select.read_bytes == self.scratch_bytes == 4 * e * m
                and self.select.write_bytes == 8 * k * m
                and self.scores.scratch_rw_bytes == self.select.scratch_rw_bytes == 0
                and self.scores.alu_ops == m * e * (2 * n + (n + 255) // 256)
                and self.select.alu_ops == m * (e * (k + 1) + 6 * (k if self.norm == "softmax_topk" else e)),
                "invalid ordered router dispatch")
        return self


@dataclass(frozen=True, slots=True)
class RouterPriceReport:
    scores_us: float
    select_us: float
    extra_launch_us: float
    total_us: float
    dram_bytes: int
    scratch_bytes: int


def plan_ordered_router(op, spec, m, *, weight_bytes=None, source_bytes=None,
                        max_score_bytes=16 * 64 * 4) -> RouterDomainPlan | None:
    """One reduction per expert followed by stable selection in expert order."""
    if (op.op.value != "TopKRouter" or len(op.weights) != 1 or len(op.inputs) != 1
            or tuple(t.dtype for t in op.outputs) != ("i32", "f32")):
        return None
    a = dict(op.attrs)
    e, k, norm = a.get("E"), a.get("K"), a.get("norm")
    if (not all(type(x) is int and x > 0 for x in (e, k, m, max_score_bytes))
            or k > e or 4 * m * e > max_score_bytes or a.get("lpt")
            or norm not in ("softmax_topk", "softmax")):
        return None
    w = next((w for pack in spec.weight_packs for w in pack.weights if w.name == op.weights[0]), None)
    if w is None or len(w.shape) != 2 or w.shape[0] != e:
        return None
    n = w.shape[1]
    source = next((t for node in spec.ops for t in node.outputs if t.name == op.inputs[0]), None)
    if (type(n) is not int or n <= 0 or source is None or source.shape != (1, spec.max_verify_m, n)
            or any(t.shape != (1, spec.max_verify_m, k) for t in op.outputs)):
        return None
    if weight_bytes is None:
        weight_bytes = weight_nbytes(w)
    if source_bytes is None:
        source_bytes = m * (_tensor_bytes(source) // spec.max_verify_m)
    if not all(type(x) is int and x > 0 for x in (weight_bytes, source_bytes)):
        return None
    size = 4 * m * e
    read = weight_bytes + e * source_bytes
    scores = CommitDispatch(e, read, size, read + size, m * e * (2 * n + (n + 255) // 256))
    select = CommitDispatch(1, size, 8 * k * m, size + 8 * k * m,
                            m * (e * (k + 1) + 6 * (k if norm == "softmax_topk" else e)))
    return RouterDomainPlan(scores, select, e, n, k, m, norm, source_bytes, weight_bytes,
                            size, max_score_bytes).validate()


def price_ordered_router(plan, sim, *, hit_bytes=0) -> RouterPriceReport:
    plan.validate()
    require(type(hit_bytes) is int and 0 <= hit_bytes <= plan.source_bytes + plan.weight_bytes,
            "invalid router hit bytes")
    scores = _dispatch_body_us(plan.scores, sim, hit_bytes)
    select = _dispatch_body_us(plan.select, sim)
    extra = sim.profile.issue_us + sim.profile.serial_drain_us
    dram = plan.scores.issued_bytes - hit_bytes + plan.select.issued_bytes
    return RouterPriceReport(scores, select, extra, scores + select + extra, dram, plan.scratch_bytes)
