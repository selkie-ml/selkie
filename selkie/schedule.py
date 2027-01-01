"""Finite Apple and NVIDIA overlays. The first legal pair is the model's incumbent."""
from copy import deepcopy
from dataclasses import dataclass
from functools import cache, partial
from importlib.resources import files
import json
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from ._schedule import Schedule
from .algebraic_proof import EliminationPolicy, RewriteCertificate, verify_certificate_integrity
from .contracts import OrderPolicy, require


def is_gpu_backend(name: str) -> bool:
    """Recognize graphics backends when binding engines to runtime drivers."""
    return name.strip().casefold().startswith(("metal", "cuda", "rocm", "gpu", "vulkan"))


@dataclass(frozen=True, slots=True)
class ReductionPlan:
    value: str
    mode: str
    partition: str
    levels: tuple[int, ...]
    placement: str
    numeric: OrderPolicy

    def __post_init__(self):
        if self.mode not in ("EagerProducerCollapse", "DeferredConsumerFold",
                              "ProducerLTWJoin", "MultiLevelTree"):
            raise ValueError("Unsupported reduction mode")
        if self.partition not in ("contiguous", "head", "kv_head", "strided_256",
                                  "vocab_tile", "attention_split"):
            raise ValueError("Unsupported reduction partition")
        if self.placement not in ("register", "threadgroup", "device", "device_slc_preferred"):
            raise ValueError("Unsupported reduction placement")
        if not isinstance(self.value, str) or not self.value or not isinstance(self.numeric, OrderPolicy):
            raise ValueError("Expected a named value and a numeric policy")
        if (type(self.levels) is not tuple or not self.levels or self.levels[-1] != 1
                or any(type(n) is not int or n <= 0 for n in self.levels)
                or any(a <= b for a, b in zip(self.levels, self.levels[1:]))):
            raise ValueError("Reduction levels must decrease to one")
        if self.mode == "DeferredConsumerFold" and self.levels[0] > 32:
            raise ValueError("Single-SIMD fold width exceeds 32")
        if self.mode == "MultiLevelTree" and any(
            a > 32 * b for a, b in zip(self.levels, self.levels[1:])
        ):
            raise ValueError("Single-SIMD reduction fan-in exceeds 32")


@dataclass(frozen=True, slots=True)
class CarrierSchedule:
    reductions: tuple[ReductionPlan, ...]
    reads: tuple[object, ...] = ()
    stage_channels: int = 0

    def __post_init__(self):
        if type(self.reductions) is not tuple or type(self.reads) is not tuple:
            raise ValueError("Expected immutable carrier reductions and reads")
        if (any(not isinstance(r, ReductionPlan) for r in self.reductions)
                or len({r.value for r in self.reductions}) != len(self.reductions)):
            raise ValueError("Expected distinct reduction plans")
        if type(self.stage_channels) is not int or self.stage_channels < 0:
            raise ValueError("Invalid carrier stage width")


@dataclass(frozen=True, slots=True)
class ProjectionPair:
    proj6: Schedule
    o_proj: Schedule


@dataclass(frozen=True, slots=True)
class ScheduleTable:
    sku: str
    model_name: str
    choices: tuple[ProjectionPair, ...]
    flash_splits: int
    long_flash_splits: int
    ram_gib: float
    proj6_splits: tuple[int, ...]
    o_proj_splits: tuple[int, ...]
    matmul_engine: str
    max_vgprs: int
    k_drain: int | None
    version: int = 4

    @property
    def incumbent(self):
        return self.choices[0]


# Reduction dimensions for input and output projections, respectively.
PROJECTION_WIDTHS = {
    "sparse_moe_decode": (2304, 3072),
    "draft": (2304, 3072),
    "llama3_8b": (4096, 4096),
    "qwen3_30b_a3b": (2048, 4096),
    "qwen4_35b_a3b": (2048, 4096),
}
PROJ6_SPLITS = (1, 2, 3, 4, 6)
O_PROJ_SPLITS = (1, 2, 3, 4, 6, 8, 12)
NVIDIA_ARCHES = ("sm75", "sm80", "sm89", "sm90", "sm100", "sm103")
SM103_SKU_ALIASES = MappingProxyType({
    "b300_sm103": "b300_mig1g_sm103",
    "b300_full_sm103": "b300_288gb_sm103",
})
TPU_MXU_DIMS = {"v5e": 128, "v6e": 256}
TPU_MAX_VMEM_BYTES = {"v5e": 16 << 20, "v6e": 48 << 20}
TPU_STAGE_GUARD = "G5_TPU"
Runtime = Literal["auto", "m4_direct", "direct_m4", "hybrid_icb4"]


def reference_builders(*, integrated, legacy, discrete, matrix128, matrix256):
    """Bind public fixture names to numeric constructors without loading a runtime."""
    return {
        "m5_ultra_80c": partial(integrated, accelerated=True),
        "m4_max_40c": partial(integrated, accelerated=False),
        "tesla_t4_sm75": legacy,
        "a100_sm80": partial(discrete, "a100_sm80"),
        "l4_sm89": partial(discrete, "l4_24gb_sm89"),
        "h100_sm90": partial(discrete, "h100_80gb_sm90"),
        "b200_sm100": partial(discrete, "b200_180gb_sm100"),
        "tpu_v5e_1": matrix128,
        "tpu_v6e_1": matrix256,
    }


def load_metal4_overlay(path=None) -> dict:
    """Read an independent copy of the native runtime calibration."""
    if path is None:
        path = files("selkie").joinpath("tables", "m5_ultra_metal4_v1.json")
    else:
        path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def native_runtime(runtime):
    if runtime == "direct_m4":
        return "m4_direct"
    if runtime not in ("m4_direct", "hybrid_icb4"):
        raise ValueError(f"unknown runtime {runtime!r}")
    return runtime


def validate_runtime_overlay(profile):
    arch = schedule_arch(profile)
    if (arch not in ("apple9", "apple10") or profile.schedule_arch not in (None, arch)
            or profile.tpu is not None or profile.warp_size != 32 or profile.max_bindings > 32
            or profile.has_pdl or profile.key.backend in ("cpu_sme", "apple_ane")):
        raise ValueError("Metal 4 runtime overlay requires an Apple Metal profile")


def validate_tpu_receipt(metadata, mxu_dim):
    """Cross-check the schedule and platform, leaving geometry to the numeric measurements."""
    if "platform" in metadata and metadata["platform"].lower() != "tpu":
        raise ValueError("expected TPU platform in Stage-1 receipt")
    arch = metadata.get("arch")
    if is_schedule_arch(arch) and TPU_MXU_DIMS.get(arch) != mxu_dim:
        raise ValueError("conflicting Stage-1 target metadata for mxu_dim")


def is_schedule_arch(arch) -> bool:
    return isinstance(arch, str) and (arch in ("apple9", "apple10", "gfx942") or arch in TPU_MXU_DIMS
                                     or (arch.startswith("sm") and arch[2:].isdigit()))


def schedule_arch(profile) -> str:
    """Preserve the instruction set across opaque identity changes."""
    arch = profile.key.arch
    if is_schedule_arch(arch):
        return arch
    if profile.schedule_arch:
        return profile.schedule_arch
    # Old records can lack a schedule architecture. A runtime overlay may
    # change graph and encoder costs without changing the native matrix unit.
    if profile.tpu is not None:
        return next(family for family, dim in TPU_MXU_DIMS.items() if dim == profile.tpu.mxu_dim)
    hw = profile.knowledge
    limits = hw.execution
    if limits.warp_size == 32 and limits.max_bindings > 32 and hw.sync.has_atomic_ltw:
        # Match native precision support, never measured throughput or the
        # display name. Incomplete or ambiguous observations grant no overlay.
        native = {a.a_dtype for a in hw.atoms if not a.is_emulated and a.atom_k > 1}
        capabilities = {f"{dtype}_tensor_cores": dtype in native for dtype in ("bf16", "fp8", "fp4")}
        capabilities["has_pdl"] = hw.sync.has_pdl
        matches = [family for family in NVIDIA_ARCHES
                   if all(load_nvidia_table(family)[k] == v for k, v in capabilities.items())]
        if len(matches) > 1:
            # Identical precision flags can describe different partitions. An
            # anonymous legacy profile needs an exact geometry match as well.
            geometry = (limits.cores, limits.dies, profile.key.partition)
            matches = [family for family in matches if any(
                (row["cores"], row.get("dies", 1), row.get("partition", "full")) == geometry
                for row in load_nvidia_table(family)["profiles"].values())]
        if len(matches) == 1 and {"s8", "fp16"} <= native:
            return matches[0]
    if limits.warp_size == 32 and limits.max_bindings <= 32 and hw.sync.has_atomic_ltw:
        tiles = {(a.atom_m, a.atom_n, a.atom_k) for a in hw.atoms if not a.is_emulated}
        if (16, 16, 16) in tiles:
            return "apple10"
        if (8, 8, 8) in tiles:
            return "apple9"
    return arch


def schedule_backend(profile) -> str | None:
    """Recognize the backend separately from availability of a native overlay."""
    # A host or neural-engine probe can share the GPU's SoC architecture tag.
    if profile.key.backend in ("cpu_sme", "apple_ane"):
        return profile.key.backend
    arch = schedule_arch(profile)
    if arch in (*NVIDIA_ARCHES, "sm120"):
        return "cuda_cute"
    if arch == "gfx942":
        return "rocm_hip"
    if arch in ("apple9", "apple10"):
        return "metal4_nax" if arch == "apple10" else "metal3_simdgroup"
    if arch in TPU_MXU_DIMS:
        return "tpu_pallas"
    hw = profile.knowledge
    limits, sync = hw.execution, hw.sync
    if limits.requires_explicit_staging and any(
            law.mode == "vmem_dma_double_buf" for law in limits.staging_laws):
        return "tpu_pallas"
    if (limits.warp_size == 32 and limits.max_bindings > 32 and sync.has_atomic_ltw
            and (sync.has_pdl or (sync.has_graph and not sync.enc_switch_us))):
        return "cuda_cute"
    return None


def load_nvidia_table(arch: str) -> dict:
    """Return a caller-owned copy, including the nested schedule lists."""
    return deepcopy(_nvidia_table(arch))


@cache
def _nvidia_table(arch: str) -> dict:
    """Read the packaged architecture overlay without loading a GPU runtime."""
    require(arch in NVIDIA_ARCHES, f"Unsupported NVIDIA architecture {arch!r}")
    suffix = "_mig1g" if arch == "sm103" else ""
    path = files("selkie").joinpath("tables", f"nvidia_{arch}{suffix}.json")
    table = json.loads(path.read_text("utf-8"))
    require(table.get("version") == 4 and table.get("arch") == arch,
            f"Invalid NVIDIA v4 overlay for {arch}")
    require(table.get("has_pdl") is (arch in ("sm90", "sm100", "sm103")),
            f"Inconsistent PDL capability for {arch}")
    return table


def canonical_model_name(name):
    if not isinstance(name, str):
        raise ValueError("Expected a model name")
    name = name.lower().replace("-", "_")
    name = {"llama_3_8b": "llama3_8b"}.get(name, name)
    if name not in PROJECTION_WIDTHS:
        raise ValueError("No v4 overlay for this model")
    return name


def _dense(split, engine):
    return Schedule(split_k=split, layout="col_panel64", matmul_engine=engine,
                    simdgroups=8, sync_mode="none" if split == 1 else "ltw_slab")


def _splits(values, allowed):
    if (not values or any(type(s) is not int or s not in allowed for s in values)
            or len(set(values)) != len(values)):
        raise ValueError("Invalid projection split set")
    return tuple(values)


def _sm103_sku(sku, cores, partition):
    """A partition can only use an overlay with its exact scheduling geometry."""
    profiles = _nvidia_table("sm103")["profiles"]
    sku = SM103_SKU_ALIASES.get(sku, sku)
    if sku in profiles:
        row = profiles[sku]
        if cores is None or (cores, partition) == (row["cores"], row["partition"]):
            return sku
    else:
        matches = [name for name, row in profiles.items()
                   if (cores, partition) == (row["cores"], row["partition"])]
        if len(matches) == 1:
            return matches[0]
    raise ValueError("Profile core count or partition disagrees with sm103 overlay")


@cache
def _table(arch, sku, cores, model_name, partition=None):
    if arch in NVIDIA_ARCHES:
        data = _nvidia_table(arch)
        profiles = data["profiles"]
        if arch == "sm103":
            sku = _sm103_sku(sku, cores, partition)
        elif sku not in profiles:
            if cores is None:
                raise ValueError(f"No {arch} v4 overlay for {sku}")
            sku = min(profiles, key=lambda key: abs(profiles[key]["cores"] - cores))
        row = profiles[sku]
        if row.get("partition") and cores not in (None, row["cores"]):
            raise ValueError("Profile core count disagrees with partition overlay")
        engine, vgprs, drain = "cuda_mma", data["max_vgprs"], None
    else:
        data = json.loads(files("selkie").joinpath("tables", arch + ".json").read_text("utf-8"))
        profiles = data["profiles"]
        if sku not in profiles and cores is not None:
            matches = [name for name, row in profiles.items() if row["cores"] == cores]
            if matches and all(profiles[name] == profiles[matches[0]] for name in matches):
                sku = matches[0]
        if data["version"] != 4 or sku not in profiles:
            raise ValueError(f"No {arch} v4 overlay for {sku}")
        row = data["profiles"][sku]
        if cores is not None and cores != row["cores"]:
            raise ValueError("Profile core count disagrees with Apple overlay")
        engine = row.get("matmul_engine", "nax")
        vgprs = row.get("max_vgprs", 96)
        drain = row.get("k_drain")
        if arch == "apple9" and (engine != "simdgroup" or not 0 < vgprs <= 80 or drain not in (256, 512)):
            raise ValueError("Invalid Apple9 matrix engine or resource bound")
    short, long = row["flash_splits"]
    if any(type(s) is not int or not 1 <= s <= 32 for s in (short, long)):
        raise ValueError("Invalid flash splits")
    q_splits = _splits(row["proj6_splits"], PROJ6_SPLITS)
    o_splits = _splits(row["o_proj_splits"], O_PROJ_SPLITS)
    pairs = tuple(map(tuple, row["projection_splits"]))
    if (not 1 <= len(pairs) <= 512 or len(set(pairs)) != len(pairs)
            or any(type(q) is not int or type(o) is not int or q not in q_splits or o not in o_splits
                   for q, o in pairs)):
        raise ValueError("Invalid or duplicate schedule choices")
    # A 3-way split legal at K=2304 is illegal at K=2048. Never round the piece size.
    q_width, o_width = PROJECTION_WIDTHS[model_name]
    q_splits = tuple(q for q in q_splits if q_width % (32 * q) == 0)
    o_splits = tuple(o for o in o_splits if o_width % (32 * o) == 0)
    if model_name not in row["model_defaults"]:
        raise ValueError(f"No {arch} schedule for {model_name}")
    default = tuple(row["model_defaults"][model_name])
    if default not in pairs or default[0] not in q_splits or default[1] not in o_splits:
        raise ValueError("Invalid default projection schedule")
    pairs = (default,) + tuple(pair for pair in pairs if pair != default)
    choices = tuple(ProjectionPair(_dense(q, engine), _dense(o, engine))
                    for q, o in pairs if q in q_splits and o in o_splits)
    return ScheduleTable(sku, model_name, choices, short, long, row["ram_gib"],
                         q_splits, o_splits, engine, vgprs, drain)


def load_v4(profile, model_name="sparse_moe_decode") -> ScheduleTable:
    """Resolve an immutable overlay by profile or explicit SKU, without loading a backend."""
    model_name = canonical_model_name(model_name)
    if isinstance(profile, str):
        arch = profile.rsplit("_", 1)[-1]
        if arch not in NVIDIA_ARCHES:
            arch = "apple10" if profile.startswith("m5_") else "apple9"
        return _table(arch, profile, None, model_name)
    arch = schedule_arch(profile)
    if arch not in ("apple9", "apple10", *NVIDIA_ARCHES) or profile.warp_size != 32:
        raise ValueError("Expected an Apple or NVIDIA profile with 32-lane groups")
    return _table(arch, profile.key.sku, profile.key.cores, model_name, profile.key.partition)


def enumerate_schedules(profile, model_name="sparse_moe_decode"):
    return load_v4(profile, model_name).choices


def _mla_geometry(*dims):
    require(all(type(n) is int and n > 0 for n in dims), "expected positive MLA dimensions")


def mla_flop_crossover(S: int, dc: int, dn: int, dv: int) -> float:
    """Number of queries at which expansion from a shared latent cache breaks even."""
    _mla_geometry(S, dc, dn, dv)
    projection = dc * (dn + dv)
    denominator = projection + S * (2 * dc - dn - dv)
    return S * projection / denominator if denominator > 0 else float("inf")


def mla_hbm_ratio(dc: int, dn: int, dv: int, dr: int, num_heads: int) -> float:
    _mla_geometry(dc, dn, dv, dr, num_heads)
    return (num_heads * (dn + dv) + dr) / (dc + dr)


def select_mla_schedule(S: int, q: int, dc: int, dn: int, dv: int, dr: int, num_heads: int,
                        *, cache: str = "latent", shared_prefix_streams: int = 1) -> str:
    """FLOP preference only. A target can separately price already expanded caches."""
    _mla_geometry(S, q, dc, dn, dv, dr, num_heads, shared_prefix_streams)
    require(cache in ("latent", "both", "expanded"), "unknown MLA cache layout")
    if cache != "latent":
        return "expanded"
    return "absorb" if shared_prefix_streams * q <= mla_flop_crossover(S, dc, dn, dv) else "expand_latent"


def select_elimination(candidates: tuple[RewriteCertificate, ...], *, allow_bounded: bool = False,
                       max_kl_mbpb: float = 0.1, max_ulp: int = 2) -> tuple[RewriteCertificate, ...]:
    policy = EliminationPolicy(allow_bounded, max_kl_mbpb, max_ulp)
    accepted = []
    for cert in candidates:
        try:
            verify_certificate_integrity(cert)
        except ValueError:
            continue
        if policy.admits(cert):
            accepted.append(cert)
    return tuple(sorted(accepted, key=lambda c: (
        c.tier != "exact", -c.flops_eliminated, -c.io_bytes_eliminated, c.rule, c.source_ids)))
