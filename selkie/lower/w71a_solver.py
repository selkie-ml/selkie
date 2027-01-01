"""Wave-quantized offline launch search. All service times are in microseconds."""
from dataclasses import dataclass, replace
from math import ceil
from typing import Literal

from ..hw_knowledge import _flags, _ints, _numbers
from ..insights_contracts import RobustInsightBank
from ..model_sim import codec_bytes_per_elem
from ..representation_contracts import (
    CachePolicy, ContractValidationError, Q4LaunchV1, Q4_TILES, canonical_q4_launch, digest_json,
)
from .physical_pricing import evaluate_split_k_cost
from .launch_geometry import LaunchGeometryV1, validate_launch_geometry
from .w71a_insights import (
    WAVE71_FALSIFIER_PROVENANCE_DIGEST, chiplet_topology_for_target,
    default_wave71_insight_bank, resolve_target_hardware,
)


@dataclass(frozen=True, slots=True)
class LaunchSolveQuery:
    """M counts routed rows for grouped GEMM. A histogram overrides balanced routing."""
    op_kind: Literal["dense_gemm", "moe_grouped_gemm", "flash_decode"]
    M: int | None = None
    N: int | None = None
    K: int | None = None
    batch: int | None = None
    op_role: str = ""
    atom_kind: str | None = None
    h_q: int = 32
    h_kv: int = 8
    head_dim: int = 128
    seq_len: int = 1024
    is_moe: bool = False
    expert_count: int = 0
    expert_counts: tuple[int, ...] = ()
    quant_codec: str = "q4_g64"
    q4_launch: Q4LaunchV1 | None = None
    link_q4_launch: bool = False
    bindings_digest: str | None = None
    finite_certified: bool = False
    r_intra: int = 1
    occ_per_cu: int = 1
    max_split_k: int = 8
    max_split_kv: int = 16
    allow_non_pow2: bool = True
    extra_splits: tuple[int, ...] = ()
    alpha_drain: float = 1.0
    serial_drain_us: float | None = None
    issue_us: float | None = None
    canonical_rho0: str | None = None

    def __post_init__(self):
        if self.op_kind not in ("dense_gemm", "moe_grouped_gemm", "flash_decode"):
            raise ValueError("unknown launch operation")
        _ints(self.occ_per_cu, self.r_intra, self.max_split_k, self.max_split_kv,
              self.h_q, self.h_kv, self.head_dim, self.seq_len)
        _ints(self.expert_count, *self.expert_counts, minimum=0)
        _flags(self.link_q4_launch, self.is_moe, self.allow_non_pow2, self.finite_certified)
        _numbers(self.alpha_drain, *(v for v in (self.serial_drain_us, self.issue_us) if v is not None))
        launch = self.q4_launch
        if self.op_kind == "flash_decode":
            if launch or self.link_q4_launch or self.h_q % self.h_kv:
                raise ContractValidationError("decode requires integral GQA and no Q4 launch")
        else:
            # Validate weight codec against the canonical codec registry.
            codec_bytes_per_elem(self.quant_codec)
            if (launch or self.link_q4_launch) and self.quant_codec != "q4_g64":
                raise ContractValidationError("Q4 linkage requires q4_g64")
            for key in ("M", "N", "K"):
                value = getattr(self, key)
                if value is None and launch:
                    value = getattr(launch, key.lower())
                if key == "M" and value is None:
                    value = sum(self.expert_counts) if self.expert_counts else self.batch
                _ints(value)
                object.__setattr__(self, key, value)
            if self.expert_counts and (sum(self.expert_counts) != self.M or
                                       self.expert_count not in (0, len(self.expert_counts))):
                raise ValueError("inconsistent expert histogram")
        if self.batch is None:
            object.__setattr__(self, "batch", self.M or 1)
        _ints(self.batch)


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    geometry: LaunchGeometryV1
    candidate_id: str
    estimated_us: float
    memory_us: float
    compute_us: float
    join_us: float
    workspace_bytes: int
    grid: int
    waves: int
    cu_fill_fraction: float
    q4_launch: Q4LaunchV1 | None
    eta_mem: float = 1.0
    observed: bool = False
    uncertainty_us: float = 0.0

    @property
    def conservative_us(self) -> float:
        return self.estimated_us + self.uncertainty_us


def enumerate_wave_aligned_splits(base_grid, cus, occ, max_split, *, allow_non_pow2=True,
                                  required_divisor_k=None, k=None, extra_splits=()) -> tuple[int, ...]:
    """Include both neighbors of each reachable full wave, using integer arithmetic."""
    _ints(base_grid, cus, occ, max_split)
    _flags(allow_non_pow2)
    if required_divisor_k is not None:
        _ints(required_divisor_k)
    if k is not None or required_divisor_k is not None:
        _ints(k)
    capacity = cus * occ
    splits = {1 << i for i in range(max_split.bit_length())}
    splits.update(s for s in extra_splits if type(s) is int and 0 < s <= max_split)
    if allow_non_pow2:
        if base_grid >= capacity:
            # Every unit interval contains at least one wave boundary.
            splits.update(range(1, max_split + 1))
        else:
            for wave in range(1, (max_split * base_grid + capacity - 1) // capacity + 1):
                lower, rem = divmod(wave * capacity, base_grid)
                splits.update((lower, lower + bool(rem)))
    return tuple(sorted(s for s in splits if 0 < s <= max_split
                        and (allow_non_pow2 or not s & (s - 1))
                        and (k is None or k % (s * (required_divisor_k or 1)) == 0)))


def _q4_tiles(q, hw):
    grouped = q.op_kind == "moe_grouped_gemm"
    launch = q.q4_launch
    experts = q.expert_count or len(q.expert_counts)
    effective_max_split = q.max_split_k if hw.supports_split_k else 1
    if launch:
        if (launch.m, launch.n, launch.k) != (q.M, q.N, q.K) or (
                experts and experts != launch.expert_count) or (
                q.bindings_digest is not None and launch.bindings_digest != q.bindings_digest):
            raise ContractValidationError("Q4 workload mismatch")
        try:
            expected = canonical_q4_launch(
                m=q.M, n=q.N, k=q.K, bindings_digest=launch.bindings_digest,
                tile_hint=launch.tile_hint, split_k=launch.split_k, expert_count=launch.expert_count,
                grouped=launch.grouped, weight_layout=launch.weight_layout)
        except ValueError as exc:
            raise ContractValidationError("invalid Q4 launch") from exc
        if expected != launch or grouped != bool(launch.expert_count) or launch.split_k > effective_max_split:
            raise ContractValidationError("Q4 launch key or geometry mismatch")
        yield launch
        return
    if grouped != bool(experts):
        raise ContractValidationError("grouped Q4 requires an expert count")
    binding = q.bindings_digest or digest_json((q.op_kind, q.op_role, q.M, q.N, q.K, experts))
    allowed_splits = (1,) if grouped or not hw.supports_split_k else (1, 2, 4, 8)
    for hint in ((0,) if grouped else Q4_TILES):
        for split in allowed_splits:
            if split <= effective_max_split and q.K % (64 * split) == 0:
                yield canonical_q4_launch(m=q.M, n=q.N, k=q.K, bindings_digest=binding,
                                          tile_hint=hint, split_k=split, expert_count=experts,
                                          grouped=grouped)


def _rows(q, bm):
    """Return M tiles, active weight matrices and maximal reuse within a matrix."""
    if q.op_kind == "dense_gemm":
        count = ceil(q.M / bm)
        return count, 1, count
    if q.expert_counts:
        tiles = [ceil(c / bm) for c in q.expert_counts if c]
        return sum(tiles), len(tiles), max(tiles)
    experts = q.expert_count or (q.q4_launch.expert_count if q.q4_launch else 1)
    active = min(q.M, experts)
    rows, tail = divmod(q.M, active)
    small, large = ceil(rows / bm), ceil((rows + bool(tail)) / bm)
    return (active - tail) * small + tail * large, active, large


def _tiles(q, hw, atom):
    if q.op_kind == "flash_decode":
        ratio = q.h_q // q.h_kv
        # Executable CTA head width divides GQA ratio (gqa_cta_split<4,8> uses 4 heads/CTA).
        cta_heads = 4 if ratio % 4 == 0 else (2 if ratio % 2 == 0 else 1)
        yield cta_heads, 1, q.head_dim, 1, None
        split_widths = tuple(h for h in (4, 2, 1) if h <= ratio and ratio % h == 0)
        if len(split_widths) > 1 and 1 in split_widths:
            split_widths = tuple(h for h in split_widths if h > 1)
        for heads in split_widths:
            base = q.batch * q.h_kv * (ratio // heads)
            splits = enumerate_wave_aligned_splits(
                base, hw.cores, q.occ_per_cu, min(q.seq_len, q.max_split_kv),
                allow_non_pow2=q.allow_non_pow2 and hw.arch != "gfx942", extra_splits=q.extra_splits)
            for s in splits:
                if s > 1:
                    yield heads, ceil(q.seq_len / s), q.head_dim, s, None
    elif q.q4_launch or q.link_q4_launch:
        for launch in _q4_tiles(q, hw):
            yield launch.bm, launch.bn, launch.bk, launch.split_k, launch
    else:
        quantum = 64 if q.quant_codec == "q4_g64" else 1 if atom == "gemv" else 16
        effective_max_split = q.max_split_k if hw.supports_split_k else 1
        for bm in ((q.M,) if atom == "gemv" else (16, 32, 64)):
            for bn in (16, 32, 64):
                base = _rows(q, bm)[0] * ceil(q.N / bn)
                splits = enumerate_wave_aligned_splits(
                    base, hw.cores, q.occ_per_cu, effective_max_split,
                    allow_non_pow2=q.allow_non_pow2,
                    required_divisor_k=quantum, k=q.K, extra_splits=q.extra_splits)
                for s in splits:
                    yield bm, bn, quantum, s, None


def _bank_has_receipt_evidence(bank: RobustInsightBank) -> bool:
    return any(
        entry.provenance_digest == WAVE71_FALSIFIER_PROVENANCE_DIGEST
        for entry in (*bank.priors, *bank.pruners, *bank.certificates)
    )


def _receipt_us(q, candidate) -> tuple[float, bool] | None:
    """Exact F3 measured per-layer times, strictly for matching measured candidates.

    Unmeasured variants return None (never substituted with a control fallback).
    Return (per_layer_us, includes_split_join) or None.
    """
    if (q.op_kind == "dense_gemm" and q.op_role == "o_proj" and q.M == q.batch == 64
            and q.K == 4096 and q.N in (2048, 4096) and q.quant_codec == "q4_g64"):
        qwen = q.N == 2048
        times = {
            "64x16_s1_xcd": 2456.58 if qwen else 1654.56,
            "64x16_s1_linear": 2759.49 if qwen else 1860.89,
            "64x32_s4_xcd": 1027.55 if qwen else 924.94,
            "32x16_s1_128t_xcd": 2028.53 if qwen else 1783.47,
            "32x16_s1_128t_linear": 2421.06 if qwen else 1812.04,
        }
        if candidate not in times:
            return None
        return times[candidate] / (48 if qwen else 32), candidate == "64x32_s4_xcd"
    if (q.op_kind == "flash_decode" and q.seq_len == 1024 and q.head_dim == 128
            and q.h_q == 32 and q.h_kv in (4, 8)):
        qwen = q.h_kv == 4
        layers = 48 if qwen else 32
        if q.batch == 16:
            times = {
                "v2h4_s4": 2611.59 if qwen else 1883.44,
                "v2h4_s8": 1938.72 if qwen else 1347.04,
                "v2h2_s4": 2281.50 if qwen else 1647.46,
                "v2h2_s8": 2026.60 if qwen else 1442.88,
                "cta0_s1": 2427.21 if qwen else 1691.38,
                "cta1_s1": 2409.81 if qwen else 1744.76,
            }
            if candidate not in times:
                return None
            return times[candidate] / layers, candidate.startswith("v2h")
        if q.batch == 64:
            times = {
                "v2h4_s4": 7588.24 if qwen else 5358.73,
                "v2h4_s8": 5363.43 if qwen else 4090.11,
                "v2h2_s4": 6425.27 if qwen else 4420.92,
                "v2h2_s8": 6750.53 if qwen else 4554.50,
                "cta0_s1": 5174.11 if qwen else 3926.80,
                "cta1_s1": 4844.62 if qwen else 3943.71,
            }
            if candidate not in times:
                return None
            return times[candidate] / layers, candidate.startswith("v2h")
    return None


def _evaluate(q, hw, topology, atom, tile, swizzle, policy, reuse, *, use_receipts: bool):
    bm, bn, bk, split, launch = tile
    flash = q.op_kind == "flash_decode"
    capacity = hw.cores * q.occ_per_cu
    if flash:
        name = f"cta{int(swizzle)}_s1" if split == 1 else f"v2h{bm}_s{split}"
        repetitions = (q.h_q // q.h_kv) // bm
        base = q.batch * q.h_kv * repetitions
        strip = 4 * ceil(q.seq_len / split) * q.head_dim
        m, n = q.batch * q.h_q, q.head_dim + (4 if hw.arch == "gfx942" else 2)
        reads = 4 * q.seq_len * q.head_dim * base + 2 * m * q.head_dim * split
        writes = 2 * m * q.head_dim
        tile_ops = 4 * bm * ceil(q.seq_len / split) * q.head_dim
        rate = hw.vector_tops
    else:
        suffix = "xcd" if swizzle else "linear"
        threads = "_128t" if (bm, bn) == (32, 16) else ""
        name = f"{bm}x{bn}_s{split}{threads}_{suffix}"
        if policy == CachePolicy.STREAM_CS_NT:
            name += "_nt"
        rows, active, _ = _rows(q, bm)
        panels = ceil(q.N / bn)
        base = rows * panels
        m, n = q.M, q.N
        # Bound the entire active strip, including co-resident K partitions.
        strip = 2 * bm * q.K
        weight_bytes = codec_bytes_per_elem(q.quant_codec)
        reads = q.N * q.K * weight_bytes * active
        writes = 2 * q.M * q.N
        tile_ops = 2 * bm * bn * (q.K // split)
        rate = hw.vector_tops if atom in ("gemv", "simt") else hw.matrix_tops
    group = max(1, min(16, topology.domain_l2_bytes // strip))
    if not flash:
        # Each K partition loads a slice. A panel can share its LHS only
        # within one cache domain, even when the shared last level is large.
        span = min(group, panels)
        if not swizzle:
            span = max(1, span // topology.n_cache_domains)
        reads += 2 * q.M * q.K * ceil(panels / span)
    drain = max(0., hw.serial_drain_us) if q.serial_drain_us is None else q.serial_drain_us
    issue = hw.issue_us if q.issue_us is None else q.issue_us
    cost = evaluate_split_k_cost(
        grid=base, cores=capacity, split_k=split, m=m, n=n,
        weight_bytes=reads, output_bytes=writes, dram_read_gbs=hw.dram_read_gbs,
        dram_write_gbs=hw.dram_write_gbs, coherent_1tg_gbs=hw.coherent_1tg_gbs,
        t_tile_us=tile_ops * capacity / (rate * 1e6),
        alu_tops=hw.vector_tops, serial_drain_us=drain * q.alpha_drain, issue_us=issue)
    compute = cost.compute_us
    observed = False
    receipt = (_receipt_us(q, name) if use_receipts and topology.supports_domain_swizzle
               and (flash or atom == "mfma_16x16x16") else None)
    if receipt is not None:
        observed = True
        measured, includes_join = receipt
        # Remove the reference join once, then reprice the requested exposure.
        # Preserve the measured tail at one resident group per CU.
        if includes_join:
            ref = resolve_target_hardware("mi300x_gfx942")
            workspace = cost.workspace_bytes * (1 / ref.dram_write_gbs + 1 / ref.dram_read_gbs) / 1000
            reduction = m * n * (split - 1) / (1e6 * ref.vector_tops)
            measured -= max(0., ref.serial_drain_us) + ref.issue_us + workspace + reduction
        grid = base * split
        ref_fill = grid / (hw.cores * ceil(grid / hw.cores))
        compute = max(compute, max(0., measured) * ref_fill / cost.eta_wave)
    geometry = LaunchGeometryV1(
        op_kind=q.op_kind, bm=bm, bn=bn, bk=bk, split_k=1 if flash else split,
        split_kv=split if flash else 1, waves=cost.waves, cu_fill_fraction=cost.eta_wave,
        domain_swizzle=swizzle, swizzle_group=group, cache_policy=policy,
        finite_certified=q.finite_certified, provenance_digest=WAVE71_FALSIFIER_PROVENANCE_DIGEST,
        q4_launch_key=launch.cache_key() if launch else None, batch=q.batch,
        r_intra=reuse, atom_kind=atom, arch=hw.arch)
    validate_launch_geometry(geometry, topology=topology)
    if launch:
        geometry.validate_q4_launch_match(launch)
    return CandidateEvaluation(geometry, name, max(cost.memory_us, compute) + cost.join_us,
                               cost.memory_us, compute, cost.join_us,
                               launch.workspace_bytes if launch else cost.workspace_bytes,
                               base * split, cost.waves, cost.eta_wave, launch,
                               eta_mem=cost.eta_mem, observed=observed)


def _attach_unmeasured_uncertainty(
    candidates: dict[str, CandidateEvaluation],
) -> dict[str, CandidateEvaluation]:
    """Attach conservative calibration uncertainty to unmeasured candidates on receipt shapes.

    Measured candidates keep uncertainty_us=0.0; unmeasured candidates keep their exact
    pure analytical estimated_us while carrying the shape's observed-to-analytical upper
    bound in uncertainty_us so uncalibrated rooflines cannot undercut verified silicon.
    """
    ratios = []
    for item in candidates.values():
        if item.observed:
            analytical_body = max(item.memory_us, 1e-9)
            observed_body = max(item.memory_us, item.compute_us)
            ratios.append(observed_body / analytical_body)
    if not ratios or all(item.observed for item in candidates.values()):
        return candidates
    max_scale = max(1.0, max(ratios))
    updated = {}
    for name, item in candidates.items():
        if item.observed:
            updated[name] = item
        else:
            analytical_body = max(item.memory_us, item.compute_us)
            uncertainty = max(0.0, (max_scale - 1.0) * analytical_body)
            updated[name] = replace(item, uncertainty_us=uncertainty)
    return updated


def solve_launch_geometry_detailed(
    query: LaunchSolveQuery, target, insights: RobustInsightBank | None = None,
) -> tuple[CandidateEvaluation, tuple[CandidateEvaluation, ...]]:
    """Price every surviving launch. Non-binding priors only break cost ties."""
    q = query
    bank = default_wave71_insight_bank() if insights is None else insights
    use_receipts = _bank_has_receipt_evidence(bank)
    hw = resolve_target_hardware(target)
    topology = chiplet_topology_for_target(hw)
    flash = q.op_kind == "flash_decode"
    atom = q.atom_kind
    if atom is None:
        if flash:
            atom = "simt"
        elif q.op_kind == "dense_gemm" and q.M <= 4 and not (q.link_q4_launch or q.q4_launch):
            atom = "gemv"
        elif hw.arch == "gfx942":
            atom = "mfma_16x16x16"
        else:
            atom = "mma" if hw.arch.startswith("sm") else "generic"
    context = dict(arch=hw.arch, atom_kind=atom, op_kind=q.op_kind, batch=q.batch)
    motif = q.op_kind
    if flash and q.batch == 64 and (q.is_moe or q.h_kv == 4):
        motif += ":moe"
    elif not flash and q.op_role:
        motif += ":" + q.op_role
    motif = f"{hw.arch}:{motif}:b{q.batch}"

    # 1. Enumerate all hardware-legal candidates BEFORE applying optional pruners,
    # so canonical_rho0 can never be dropped prematurely.
    legal_swizzles = (
        (False, True) if topology.supports_domain_swizzle and not (atom == "gemv" and q.batch <= 4)
        else (False,)
    )
    swizzle_kept = set(bank.evaluate_pruners(context, ("domain_swizzle_off", "domain_swizzle_on"),
                                             "domain_swizzle_off"))
    candidates: dict[str, CandidateEvaluation] = {}
    pruned_by_feature: set[str] = set()
    for tile in _tiles(q, hw, atom):
        bm, _, _, split, _ = tile
        reuse = max(q.r_intra, 1 if flash else _rows(q, bm)[2])
        legal_policies = ("default",)
        if not flash and reuse == 1 and not (hw.arch == "gfx942" and (atom == "mfma_16x16x16" or q.batch >= 16)):
            legal_policies = ("default", "stream_cs_nt")
            if atom == "gemv":
                legal_policies = bank.evaluate_priors(f"{hw.arch}:gemv:b{q.batch}", legal_policies, "default")
        policy_kept = set(bank.evaluate_pruners(dict(context, r_intra=reuse), legal_policies, "default"))
        tile_swizzles = legal_swizzles if (not flash or split == 1) else (False,)
        for swizzle in tile_swizzles:
            swizzle_tag = "domain_swizzle_on" if swizzle else "domain_swizzle_off"
            for policy in legal_policies:
                item = _evaluate(q, hw, topology, atom, tile, swizzle, CachePolicy(policy), reuse,
                                 use_receipts=use_receipts)
                candidates[item.candidate_id] = item
                if swizzle_tag not in swizzle_kept or policy not in policy_kept:
                    pruned_by_feature.add(item.candidate_id)
    if not candidates:
        raise ContractValidationError("no legal launch geometry")

    # 2. Identify canonical_rho0 from the full legal pool before any optional pruning.
    rho0 = q.canonical_rho0 or next(name for name, item in candidates.items()
                                    if item.geometry.cache_policy == CachePolicy.DEFAULT)
    if rho0 not in candidates:
        raise ContractValidationError("canonical_rho0 is not a legal launch")

    # 3. Apply feature-level and candidate-level pruners while always protecting rho0.
    surviving = tuple(name for name in candidates if name == rho0 or name not in pruned_by_feature)
    kept = bank.evaluate_pruners(context, surviving, rho0)
    ordered = bank.evaluate_priors(motif, kept, rho0)
    scored = _attach_unmeasured_uncertainty({name: candidates[name] for name in ordered})
    ranked = tuple(sorted((scored[name] for name in ordered), key=lambda item: item.conservative_us))
    return ranked[0], ranked


def solve_launch_geometry(query: LaunchSolveQuery, target,
                          insights: RobustInsightBank | None = None) -> LaunchGeometryV1:
    return solve_launch_geometry_detailed(query, target, insights)[0].geometry
