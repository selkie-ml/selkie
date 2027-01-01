"""Finite TPU schedule overlays. Rates belong to the device profile."""
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
import json
from math import ceil, isfinite, prod

from ..algebra.layout import tpu_dense_vmem_bytes
from ..contracts import require
from ..schedule import TPU_MXU_DIMS, schedule_arch
from ..target import TargetProfile


@dataclass(frozen=True, slots=True)
class TpuSchedule:
    kernel: str
    tile_m: int
    tile_n: int
    tile_k: int
    buffers: int
    split_k: int
    vmem_limit_bytes: int
    accumulate_dtype: str
    reduction: str
    phases: tuple[str, ...]
    dma_slots: int | None = None
    implementation_id: str = "legacy"

    def __post_init__(self):
        require(self.dma_slots is None or type(self.dma_slots) is int and self.dma_slots in (1, 2, 4),
                "invalid TPU DMA depth")
        require(isinstance(self.implementation_id, str) and self.implementation_id.strip(),
                "missing TPU implementation")
        require(all(type(i) is int and i > 0 for i in (
            self.tile_m, self.tile_n, self.tile_k, self.buffers, self.split_k, self.vmem_limit_bytes))
            and self.tile_m % 8 == self.tile_n % 128 == self.tile_k % 128 == 0
            and self.vmem_limit_bytes <= 48 << 20, "invalid TPU launch geometry")
        require(self.buffers in (1, 2) and self.accumulate_dtype in ("int32", "float32")
                and self.reduction in ("ordered", "vmem_fuse", "two_stage")
                and type(self.phases) is tuple and self.phases, "invalid TPU reduction or pipeline")


def dma_dense_vmem_bytes(tm, tn, tk, buffers, slots, *, fp32_activations=False):
    """BF16 input rings, two output blocks, FP32 accumulator and DMA semaphores."""
    live = 2 * tk * (buffers * tm + slots * tn) + 8 * tm * tn + 4 * (buffers + slots)
    # Serving preserves RMSNorm's FP32 input, output and promoted RHS tile.
    if fp32_activations:
        live += 2*buffers*tm*tk + 4*tm*tn + 4*tn*tk
    return live


def dma_dense_candidates(profile):
    table = load_tpu_v1(profile)
    if table.arch != "v6e":
        return ()
    return tuple(TpuSchedule("dense", tm, tn, tk, buffers, 1, profile.tpu.mosaic_limit_bytes,
                             "float32", "ordered", ("tpu_pipeline", "dma_dense"), slots, "dma_dense")
                 for tm, tn, tk in sorted(table.dense_tiles) for buffers in reversed(table.buffers)
                 for slots in (2, 4))


@dataclass(frozen=True, slots=True)
class TpuScheduleTable:
    version: int
    arch: str
    mxu_dim: int
    ltw_enabled: bool
    default_vmem_limit_bytes: int
    max_vmem_limit_bytes: int
    dense_tiles: tuple[tuple[int, int, int], ...]
    flash_tiles: tuple[tuple[int, int], ...]
    moe_tiles: tuple[tuple[int, int, int], ...]
    delta_chunks: tuple[int, ...]
    index_tiles: tuple[int, ...]
    buffers: tuple[int, ...]
    split_k: tuple[int, ...]


@cache
def _table(arch):
    require(arch in TPU_MXU_DIMS, "unknown TPU architecture")
    raw = json.loads(files("selkie").joinpath("tables", f"tpu_{arch}.json").read_text("utf-8"))
    for key in ("dense_tiles", "flash_tiles", "moe_tiles"):
        raw[key] = tuple(map(tuple, raw[key]))
    for key in ("delta_chunks", "index_tiles", "buffers", "split_k"):
        raw[key] = tuple(raw[key])
    table = TpuScheduleTable(**raw)
    require(table.version == 1 and table.arch == arch and table.ltw_enabled is False
            and table.mxu_dim == TPU_MXU_DIMS[arch]
            and table.default_vmem_limit_bytes == 16 << 20
            and table.max_vmem_limit_bytes == (48 if arch == "v6e" else 16) << 20,
            "invalid TPU schedule overlay")
    for m, *widths in table.dense_tiles + table.moe_tiles + table.flash_tiles:
        require(m > 0 and m % 8 == 0 and all(n > 0 and n % 128 == 0 for n in widths),
                "unaligned TPU tile")
    return table


def fused_w8a8_rows(m, k, tn, tk, table, reservation=None, split_k=1):
    """Leave a quarter of default VMEM for Mosaic temporaries, honor smaller reservations."""
    if k > 8192:
        raise ValueError("fused quantization needs floating rows <=8192")
    budget = table.default_vmem_limit_bytes * 3 // 4
    if reservation is not None:
        require(type(reservation) is int and reservation > 0, "invalid VMEM reservation")
        budget = min(budget, reservation)
    for rows in (256, 128, 64, 32, 16, 8):
        if rows <= m + (-m % 8) and (table.arch == "v6e" or rows == 8):
            live = tpu_dense_vmem_bytes(rows, tn, tk, k, split_k, scaled=True, fused=True)
            if live <= budget:
                return rows
    raise ValueError("no fused INT8 row tile fits VMEM")


def moe_panel_tiles(arch, codec, n, k, full, tile_n=None, tile_k=None):
    """Shared gate/up and down layout. Keep fused and explicitly tuned layouts stable."""
    limit = 512 if arch == "v5e" or (full and n//2 <= 512) else 1024
    bn = min(1024, max(256 if full else 128, n + (-n % 128))) if tile_n is None else tile_n
    bk = min(limit, k + (-k % 128)) if tile_k is None else tile_k
    if any(type(v) is not int or v < 128 or v % 128 for v in (bn, bk)):
        raise ValueError("tile_n and tile_k must be positive multiples of 128")
    # Qwen3 Q4 on v6e ran faster with six 1024-wide panels. The smaller
    # ten-panel layout remains available via tile_n=512 for capacity savings.
    return bn, bk


def packed_panel_rows(codec, bk):
    return bk if codec == "bf16" else bk//8 + ceil(bk/512)*8


def resident_moe_buffers(m, e, k, bn, bk, codec):
    """Exact persistent SwiGLU scratch shapes in input, route, weight, output order."""
    mp = m + (-m % 8)
    kt, nt = ceil(k/bk), ceil(k/bn)
    if mp > 64 or e > 64 or kt*bk > 4096 or (kt + nt) % 2:
        return None
    return ((mp, kt*bk), (e, mp, 128), (2, packed_panel_rows(codec, bk), bn), (mp, nt*bn))


def resident_moe_bytes(buffers, codec):
    sizes = (2, 4, 2 if codec == "bf16" else 4, 4)
    return sum(prod(shape) * size for shape, size in zip(buffers, sizes, strict=True))


def load_tpu_v1(profile_or_arch: TargetProfile | str) -> TpuScheduleTable:
    if isinstance(profile_or_arch, str):
        return _table(profile_or_arch.removeprefix("tpu_"))
    caps = profile_or_arch.tpu
    table = _table(schedule_arch(profile_or_arch))
    require(caps is not None and caps.mxu_dim == table.mxu_dim
            and caps.mosaic_limit_bytes <= table.max_vmem_limit_bytes,
            "TPU profile disagrees with overlay")
    return table


def resolve_vmem_limit(target: TargetProfile | str = "v6e", override_bytes: int | None = None) -> int:
    """Resolve the exclusive Mosaic limit independently of any kernel reservation."""
    if isinstance(target, str):
        arch = target.removeprefix("tpu_")
        family, sep, count = arch.rpartition("_")
        if sep and count.isdecimal() and int(count) > 0:
            arch = family
        table = _table(arch)
        cap = table.max_vmem_limit_bytes
    else:
        if not isinstance(target, TargetProfile) or target.tpu is None:
            raise ValueError("expected a TPU target")
        table = _table(schedule_arch(target))
        cap = min(table.max_vmem_limit_bytes, target.tpu.mosaic_limit_bytes)
    if override_bytes is None:
        return min(table.default_vmem_limit_bytes, cap)
    if type(override_bytes) is not int or not 0 < override_bytes <= cap:
        raise ValueError(f"VMEM limit must be a positive integer <= {cap} bytes")
    return override_bytes


LOGO_PROVENANCE = "tpu.unprofiled.logo.v2"


def diagnostic_evidence(row):
    for source in (row, row.get("static_attrs"), row.get("metadata")):
        if not isinstance(source, Mapping):
            continue
        provenance = str(source.get("provenance", "")).lower().replace("-", "_")
        if (source.get("diagnostic_only") or source.get("tier") == "tier1_diagnostic"
                or str(source.get("capture_source", "")).lower() == "xprof"
                or source.get("synthetic_sync")
                or any(tag in provenance for tag in ("diagnostic", "synthetic_sync", "xprof"))):
            return True
    return False


def ranking_enabled(calibration, family):
    """Only a paired, held-out operational fit may change the incumbent."""
    if not isinstance(calibration, Mapping):
        return False
    families, folds = calibration.get("families"), calibration.get("folds")
    physical = calibration.get("physical")
    if (not isinstance(families, Mapping) or not isinstance(folds, Mapping)
            or not isinstance(physical, Mapping) or diagnostic_evidence(physical)):
        return False
    local = families.get(family)
    for result in (calibration, local):
        if (not isinstance(result, Mapping) or result.get("decision") != "enabled"
                or result.get("ranking") != "enabled" or result.get("provenance") != LOGO_PROVENANCE
                or diagnostic_evidence(result)):
            return False
    count, ids = local.get("competing_groups"), local.get("competing_group_ids")
    if (type(count) is not int or count < 4 or not isinstance(ids, (list, tuple))
            or not all(isinstance(g, str) and g for g in ids)
            or not count == len(ids) == len(set(ids))):
        return False
    for group in ids:
        fold = folds.get(group)
        if (not isinstance(fold, Mapping) or fold.get("provenance") != LOGO_PROVENANCE
                or diagnostic_evidence(fold) or fold.get("held_out_group") != group
                or fold.get("held_out_family") != family or fold.get("all_legal") is not True
                or type(fold.get("legal_schedules")) is not int or fold["legal_schedules"] < 2):
            return False
    return True


def dense_work(s, m, n, k, *, fp32_activations=False):
    """Padded operands are read once per output tile, partials written and reread."""
    tm, tn, tk = s.tile_m, s.tile_n, s.tile_k
    rows, cols = ceil(m/tm), ceil(n/tn)
    inner = ceil(k/(tk*s.split_k))*s.split_k
    size = 1 if s.accumulate_dtype == "int32" else 2
    tiles = rows*cols*inner
    reads = tiles * tk * ((4 if fp32_activations else size)*tm + size*tn)
    partials = rows*cols*tm*tn*4*s.split_k if s.split_k > 1 else 0
    output = rows*cols*tm*tn*(4 if fp32_activations else 2)
    return reads + partials, output + partials, 2*tiles*tm*tn*tk, tiles


def _stage_work(s, workload):
    stage = workload.get("stages", {}).get(s)
    if stage is not None:
        read, write, ops, tiles = stage.read_bytes, stage.write_bytes, stage.matrix_ops, stage.tiles
        if stage.logical_m:
            m, n, k = stage.logical_m, stage.logical_n, stage.logical_k
            r, w, ops, tiles = dense_work(s, m, n, k)
            if s.implementation_id == "dma_dense":
                return r, w, ops, tiles
            # Preserve scales, carrier traffic and extra intermediates in the descriptor.
            size = 1 if s.accumulate_dtype == "int32" else 2
            partials = m*n*4*s.split_k if s.split_k > 1 else 0
            read = r + max(0, read - size*(m+n)*k - partials)
            write = w + max(0, write - 2*m*n - partials)
        return read, write, ops, tiles
    if all(key in workload for key in ("m", "n", "k")):
        return dense_work(s, workload["m"], workload["n"], workload["k"],
                          fp32_activations=workload.get("fp32_activations", False))
    return (workload["read_bytes"], workload.get("write_bytes", 0),
            workload.get("matrix_ops", workload.get("flops", 0)), workload.get("tiles", 1))


def pricing_terms(s, *, profile, calibration, workload):
    """Static coefficients shared by the operational fit and executable selector."""
    read, write, ops, tiles = _stage_work(s, workload)
    require(all(isfinite(v) and v >= 0 for v in (read, write, ops)) and tiles > 0,
            "invalid TPU workload")
    write_bw = calibration.get("hbm_write_gbs", profile.dram_write_gbs)
    mixed = calibration.get("hbm_rw_gbs")
    overlap = calibration.get("dma_overlap_eff", profile.tpu.dma_overlap_eff)
    require(all(isfinite(v) and v > 0 for v in (write_bw, mixed if mixed is not None else 1.))
            and 0 <= overlap <= 1, "invalid TPU rates")
    paired = min(read, write) if mixed else 0
    fixed_memory = ((write-paired)/write_bw + 2*paired/(mixed or 1.))/1000
    vmem = (read+write)/(1000*profile.tpu.vmem_gbs)
    overlap = overlap * (1 - 1/tiles) if s.buffers > 1 else 0.
    reduction = (s.split_k-1)*write/(4*s.split_k*1e6*dict(profile.tpu.vpu_tops)["f32"])
    return (read-paired)/1000, fixed_memory, ops/1e6, vmem, overlap, reduction


def score_tpu_schedule(schedule, *, profile, calibration, workload):
    """Predict microseconds. Work factors and overlap affect only service time."""
    s = schedule
    precision = "int8" if s.accumulate_dtype == "int32" else "bf16"
    depth = str(s.dma_slots or "legacy")
    family = calibration.get("families", {}).get(s.kernel, {})
    local = family.get("regimes", {}).get(f"{depth}/{precision}", family)
    dma = calibration.get("dma_read_gbs", {})
    read_bw = (dma.get(depth, dma.get(s.dma_slots, profile.dram_read_gbs)) if s.dma_slots
               else calibration.get("hbm_read_gbs", profile.dram_read_gbs))
    bandwidth = local.get("effective_hbm_gbs", read_bw)
    peak_key = "mxu_int8_tops" if precision == "int8" else "mxu_bf16_tflops"
    basis = "s8" if precision == "int8" else "bf16"
    d = profile.tpu.mxu_dim
    peak = local.get("effective_mxu_tflops", calibration.get(peak_key))
    if peak is None:
        peak = profile.matrix_rate_exact(f"{basis}_issued_{d}x{d}x{d}")
    launch = local.get("launch_overhead_us", calibration.get(
        "step_overhead_us", calibration.get("dispatch_us", profile.issue_us)))
    variant = f"dma{s.dma_slots}" if s.dma_slots else s.implementation_id
    factor = local.get("variant_work_factors", {}).get(variant, 1.)
    require(all(isfinite(v) and v > 0 for v in (bandwidth, peak, launch, factor)), "invalid TPU rates")
    read, fixed, ops, vmem, overlap, reduction = pricing_terms(
        s, profile=profile, calibration=calibration, workload=workload)
    memory = read/bandwidth + fixed
    compute = max(ops/peak, vmem)
    overlap_us = overlap * min(memory, compute)
    return launch + factor * (memory + compute - overlap_us + reduction)


def winning_schedule_index(candidates, scores, uncertainty, incumbent=None):
    """Apply the same tie and incumbent rules in held-out folds and deployment."""
    require(isfinite(uncertainty) and uncertainty >= 0, "invalid TPU timing uncertainty")
    if incumbent not in candidates:
        incumbent = next((s for s in candidates if s.implementation_id == "legacy"), candidates[0])
    current = candidates.index(incumbent)
    def order(i):
        s = candidates[i]
        return (scores[i], s.implementation_id, s.dma_slots or 0, s.split_k,
                s.tile_m, s.tile_n, s.tile_k, s.buffers)
    best = min(range(len(scores)), key=order)
    improvement = scores[current] - scores[best]
    return current if improvement <= uncertainty*scores[current] else best


def legal_tpu_schedule(s, *, profile, workload):
    """Check the same implementation and capacity constraints in LOGO and lowering."""
    table = load_tpu_v1(profile)
    limit = min(s.vmem_limit_bytes, profile.tpu.mosaic_limit_bytes,
                workload.get("vmem_limit_bytes", s.vmem_limit_bytes))
    stage = workload.get("stages", {}).get(s)
    if (s.split_k not in table.split_k or profile.key.cores == 1 and s.split_k > 1
            or workload.get("vmem_live_bytes", 0) >= limit
            or stage is not None and stage.vmem_live_bytes >= limit):
        return False
    if s.implementation_id == "legacy":
        if s.dma_slots is not None:
            return False
        allowed_tiles = (table.dense_tiles if s.kernel == "dense" else
                         table.moe_tiles if s.kernel == "moe" else ())
        if allowed_tiles and (s.tile_m, s.tile_n, s.tile_k) not in allowed_tiles:
            return False
        legacy_vmem = (s.buffers * 2 * (s.tile_m * s.tile_k + s.tile_k * s.tile_n)
                       + 4 * s.tile_m * s.tile_n)
        return legacy_vmem < limit
    return (s.implementation_id == "dma_dense" and s.kernel == "dense" and s.split_k == 1
            and table.arch == "v6e" and s.dma_slots in (2, 4)
            and (s.tile_m, s.tile_n, s.tile_k) in table.dense_tiles
            and s.accumulate_dtype == "float32"
            and workload.get("k", 256) % 256 == workload.get("n", 256) % 256 == 0
            and dma_dense_vmem_bytes(s.tile_m, s.tile_n, s.tile_k, s.buffers, s.dma_slots,
                fp32_activations=workload.get("fp32_activations", False)) < limit)


def select_tpu_schedule(candidates, *, profile, calibration, workload):
    """Select from executable candidates, keeping legacy as the default incumbent."""
    legal = [s for s in candidates if legal_tpu_schedule(s, profile=profile, workload=workload)]
    require(legal, "no legal TPU schedule within VMEM budget")
    incumbent = workload.get("incumbent")
    if incumbent not in legal:
        incumbent = next((s for s in legal if s.implementation_id == "legacy"), legal[0])
    if not ranking_enabled(calibration, incumbent.kernel):
        return incumbent
    scores = [score_tpu_schedule(s, profile=profile, calibration=calibration, workload=workload)
              for s in legal]
    return legal[winning_schedule_index(legal, scores, calibration.get("uncertainty", .01), incumbent)]
