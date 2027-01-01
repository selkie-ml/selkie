"""Portable deployment contracts with static, hardware-independent checks."""
from dataclasses import dataclass, replace
from enum import Enum
from hashlib import sha256
from itertools import accumulate, combinations
from math import ceil, isfinite, prod
from types import MappingProxyType
from typing import Literal, get_args

from .algebra.fidelity import CausalSliceWitness, FidelityTier, ObserverKind
from .autodiff import TrainingGraph
from .contracts import CanonicalTarget, DraftKLNeutral, OrderPolicy, require
from .ir import Allocation, DTYPE_BYTES, ModelSpec, OpNode, WeightSpec, WipeSpan, block_scale_dtype
from .ops import OpKind
from .regions import View
from .verifier_core import _check_pure_descriptor


def _name(value):
    return type(value) is str and value.isprintable() and bool(value.strip())


def _uint(value):
    return type(value) is int and value >= 0


def _positive(value):
    return type(value) is int and value > 0


def _nonnegative(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0


def _records(items, cls):
    return type(items) is tuple and all(type(x) is cls for x in items)


def _shape(shape):
    require(type(shape) is tuple and shape and all(map(_positive, shape)), "invalid weight shape")


# Bits, group size (0 for scalar or per-row), default scale/bias bytes,
# panel height, signed codes, physical layout.
_LAYOUTS = {
    "bf16": (16, 0, 0, 0, 1, True, "dense"),
    "fp16": (16, 0, 0, 0, 1, True, "dense"),
    "f32": (32, 0, 0, 0, 1, True, "dense"),
    "fp8_e4m3fn": (8, 0, 0, 0, 1, True, "dense"),
    "w8a8": (8, 0, 4, 0, 64, True, "col_panel64"),
    "w4a8": (4, 16, 1, 0, 1, True, "signed_int4"),
    "q4_g64": (4, 64, 4, 4, 1, False, "affine_uint4"),
    "nvfp4": (4, 16, 1, 0, 1, True, "e2m1"),
    "mxfp8": (8, 32, 1, 0, 1, True, "e4m3"),
}


@dataclass(frozen=True, slots=True)
class CodecLayoutSpec:
    name: str
    bits: int
    group_size: int
    scale_bytes: int
    bias_bytes: int
    row_align: int
    signed: bool
    layout_tag: str

    def __post_init__(self):
        fields = self.bits, self.group_size, self.scale_bytes, self.bias_bytes, self.row_align
        require(_name(self.name) and all(map(_uint, fields)) and type(self.signed) is bool
                and _name(self.layout_tag)
                and (*fields, self.signed, self.layout_tag) == _LAYOUTS.get(self.name),
                "noncanonical codec layout")


CODEC_REGISTRY = MappingProxyType({k: CodecLayoutSpec(k, *v) for k, v in _LAYOUTS.items()})


def _layout(codec, scale_dtype):
    require(type(codec) is str and codec in CODEC_REGISTRY, "unknown weight codec")
    if codec in ("nvfp4", "mxfp8"):
        block_scale_dtype(codec, scale_dtype)
    else:
        require(type(scale_dtype) is str and scale_dtype in (
            "float16", "fp16", "float32", "f32", "bf16", "bfloat16", "fp8_e4m3fn"), "invalid scale dtype")
    layout = CODEC_REGISTRY[codec]
    if layout.bias_bytes:
        require(scale_dtype in ("float16", "fp16", "bf16", "bfloat16", "float32", "f32"),
                "invalid affine scale dtype")
    return layout


def codec_weight_nbytes(shape, codec, scale_dtype="float32", *, aligned_nvfp4=True,
                        nvfp4_global_scales=False, scale_only=False) -> int:
    """Include packed codes, aligned panels and metadata for real rows.

    Only affine groups have variable-width metadata. Block floats and signed
    integers have a fixed scale format in the declared physical layout.
    Separate NVFP4 code and scale planes need no interleaved row padding.
    NVFP4 expert shards can additionally store one FP32 gain per expert.
    """
    _shape(shape)
    layout = _layout(codec, scale_dtype)
    require(type(nvfp4_global_scales) is bool and
            (not nvfp4_global_scales or codec == "nvfp4" and len(shape) == 3),
            "global scales require NVFP4 expert weights")
    rows, k = prod(shape[:-1]), shape[-1]
    group = layout.group_size or k
    require(k % group == 0, "weight width is not divisible by codec group size")
    padded = (rows + layout.row_align - 1) // layout.row_align * layout.row_align
    code_bytes = padded * ((k * layout.bits + 7) // 8)
    require(type(scale_only) is bool and (not scale_only or codec == "q4_g64"),
            "scale-only metadata requires Q4")
    meta = layout.scale_bytes + layout.bias_bytes
    if codec == "q4_g64":
        meta = DTYPE_BYTES[scale_dtype] * (1 if scale_only else 2)
    # A final NVFP4 half block has 64 code bytes and 8 scales in an
    # 80-byte aligned record. Full 256-channel records already align.
    tail = 8 if aligned_nvfp4 and codec == "nvfp4" and k % 256 == 128 else 0
    gains = 4 * shape[0] if nvfp4_global_scales else 0
    return code_bytes + rows * ((k // group) * meta + tail) + gains


@dataclass(frozen=True, slots=True)
class PrecisionContract:
    mode: Literal["exact_0ulp", "opt_in_quality_gated"] = "exact_0ulp"
    row_invariant: bool = True
    allow_emulated: bool = False
    max_kl_mbpb: float = 0.0
    max_delta_mbpb: float = 0.0
    weight_transform: Literal["none", "rmsnorm_plus1_fold", "hadamard_128", "channel_smooth"] = "none"
    # An omitted overlay policy inherits the model's existing physical formats.
    inherit_model_codecs: bool = False

    def __post_init__(self):
        require(_name(self.mode) and self.mode in ("exact_0ulp", "opt_in_quality_gated")
                and type(self.row_invariant) is bool and type(self.allow_emulated) is bool
                and type(self.inherit_model_codecs) is bool,
                "invalid precision contract")
        require(not self.inherit_model_codecs or (self.mode == "exact_0ulp" and not self.allow_emulated),
                "inherited codecs cannot override the precision policy")
        require(_nonnegative(self.max_kl_mbpb) and _nonnegative(self.max_delta_mbpb),
                "invalid precision budget")
        require(_name(self.weight_transform) and self.weight_transform in (
            "none", "rmsnorm_plus1_fold", "hadamard_128", "channel_smooth"), "unknown weight transform")
        if self.mode == "exact_0ulp":
            require(self.row_invariant and self.weight_transform == "none"
                    and self.max_kl_mbpb == self.max_delta_mbpb == 0,
                    "exact precision requires invariant rows, unchanged weights and zero budgets")


@dataclass(frozen=True, slots=True)
class StratifiedPartition:
    """Consecutive half-open spans. Each span packs its own aligned panels."""
    weight_name: str
    axis: Literal["rows", "experts", "visits"]
    spans: tuple[tuple[int, int, str, str], ...]

    def __post_init__(self):
        require(_name(self.weight_name) and _name(self.axis) and self.axis in ("rows", "experts", "visits")
                and _records(self.spans, tuple) and self.spans, "invalid weight partition")
        cursor = 0
        for span in self.spans:
            require(len(span) == 4, "invalid partition span")
            start, stop, codec, dtype = span
            require(_uint(start) and _positive(stop) and cursor == start < stop,
                    "partition gap, overlap or empty span")
            _layout(codec, dtype)
            cursor = stop

    @property
    def total_extent(self):
        return self.spans[-1][1]

    def partition_weight_nbytes(self, shape) -> int:
        _shape(shape)
        require(len(shape) >= (2 if self.axis == "rows" else 3), "missing partition axis")
        axis = len(shape) - 2 if self.axis == "rows" else 0
        require(shape[axis] == self.total_extent, "partition does not cover the weight")
        # Stratified projections store codes and scales in independent planes.
        return sum(codec_weight_nbytes((*shape[:axis], hi - lo, *shape[axis + 1:]), codec, dtype,
                                        aligned_nvfp4=False)
                   for lo, hi, codec, dtype in self.spans)


@dataclass(frozen=True, slots=True)
class SyncContract:
    edge_id: str
    kind: Literal["barrier_device", "barrier_war", "concurrent_region", "sram_chain",
                  "ltw_continuation", "pdl_overlap"]
    producers: tuple[str, ...]
    consumers: tuple[str, ...]
    fan_in: int = 1
    n_winners: int = 1
    state_bytes: int = 0
    est_bw_gbs: float = 0.0
    views: tuple[View, ...] = ()

    def __post_init__(self):
        require(_name(self.edge_id) and _name(self.kind) and self.kind in (
            "barrier_device", "barrier_war", "concurrent_region", "sram_chain",
            "ltw_continuation", "pdl_overlap"), "invalid synchronization edge")
        require(type(self.producers) is tuple and self.producers
                and type(self.consumers) is tuple and self.consumers, "missing sync endpoint")
        nodes = self.producers + self.consumers
        require(all(map(_name, nodes)) and len(set(nodes)) == len(nodes),
                "invalid or duplicate sync endpoint")
        require(_positive(self.fan_in) and _positive(self.n_winners) and _uint(self.state_bytes)
                and _nonnegative(self.est_bw_gbs) and _records(self.views, View),
                "invalid synchronization cost, multiplicity or views")


@dataclass(frozen=True, slots=True)
class MoeRoutingContract:
    op_id: str
    experts: int
    top_k: int
    score_fn: Literal["softmax", "sigmoid_bias", "softmax_topk"] = "softmax"
    renormalize: bool = True
    prune_taus: tuple[float, ...] = ()
    k_min: int = 1
    root_protected: bool = True
    causal_prefix_only: bool = True

    def __post_init__(self):
        require(_name(self.op_id) and _positive(self.experts) and _positive(self.top_k)
                and _positive(self.k_min) and self.k_min <= self.top_k <= self.experts,
                "invalid expert count or routing bounds")
        require(_name(self.score_fn) and self.score_fn in ("softmax", "sigmoid_bias", "softmax_topk")
                and type(self.renormalize) is bool, "invalid routing score or normalization")
        require(type(self.prune_taus) is tuple
                and all(_nonnegative(t) and 0 < t <= 1 for t in self.prune_taus),
                "invalid pruning probability")
        require(self.root_protected is True and self.causal_prefix_only is True,
                "routing must protect roots and count only active ancestors and self")


@dataclass(frozen=True, slots=True)
class ExpertLoadStats:
    """Active rows are tokens. Run lengths and tiles count routed assignments."""
    active_rows: int
    unique_experts: float
    mean_run_len: float
    max_run_len: int
    expert_weight_bytes: int
    rounded_run_tiles: int

    def __post_init__(self):
        require(_uint(self.active_rows) and _nonnegative(self.unique_experts)
                and _nonnegative(self.mean_run_len) and _uint(self.max_run_len)
                and _uint(self.expert_weight_bytes) and _uint(self.rounded_run_tiles),
                "invalid expert load")
        if self.unique_experts:
            require(1 <= self.mean_run_len <= self.max_run_len <= self.active_rows
                    and self.rounded_run_tiles >= self.unique_experts,
                    "inconsistent expert runs or tiles")
        else:
            require(not any((self.mean_run_len, self.max_run_len, self.expert_weight_bytes,
                             self.rounded_run_tiles)), "empty expert load must have zero traffic")


def estimate_unique_experts(experts, top_k, active_rows, *, alpha=0.58, expert_counts=(),
                            expert_weight_bytes=0, prune_survival=1.0, tile_rows=4) -> ExpertLoadStats:
    """Price observed post-prune runs or estimate occupancy from a power law.

    The input byte cost is per expert. The returned byte cost is for all
    occupied experts. An observed histogram supersedes modeled survival.
    """
    require(_positive(experts) and _positive(top_k) and top_k <= experts
            and _uint(active_rows) and _uint(expert_weight_bytes) and _positive(tile_rows)
            and _nonnegative(alpha) and alpha <= 1
            and _nonnegative(prune_survival) and prune_survival <= 1,
            "invalid expert load parameters")
    require(type(expert_counts) is tuple and (not expert_counts or len(expert_counts) == experts)
            and all(_uint(n) and n <= active_rows for n in expert_counts)
            and sum(expert_counts) <= active_rows * top_k, "invalid expert histogram")
    if expert_counts:
        unique = sum(n > 0 for n in expert_counts)
        mean = sum(expert_counts) / unique if unique else 0.0
        maximum = max(expert_counts)
        tiles = sum((n + tile_rows - 1) // tile_rows for n in expert_counts)
    elif active_rows and prune_survival:
        k = top_k * prune_survival
        unique = min(experts, k * active_rows**alpha)
        mean = min(active_rows, max(1.0, active_rows * k / unique))
        maximum = ceil(mean)
        tiles = ceil(unique) * ceil(maximum / tile_rows)
    else:
        unique = mean = maximum = tiles = 0
    return ExpertLoadStats(active_rows, unique, mean, maximum, ceil(unique * expert_weight_bytes), tiles)


def validate_parents_per_stream(parents_per_stream, max_streams, verify_width_per_stream):
    """Each optional tree is local to its stream and rooted at lane zero."""
    require(_positive(max_streams) and max_streams <= 32
            and _positive(verify_width_per_stream) and verify_width_per_stream <= 16,
            "batch must be in [1, 32] and verification width in [1, 16]")
    require(_records(parents_per_stream, tuple)
            and (not parents_per_stream or len(parents_per_stream) == max_streams),
            "expected one tree per stream")
    total_rows = 0
    for tree in parents_per_stream:
        require(1 <= len(tree) <= verify_width_per_stream and type(tree[0]) is int and tree[0] == -1
                and all(_uint(parent) and parent < row for row, parent in enumerate(tree[1:], 1)),
                "tree requires one root and earlier, stream-local parents")
        total_rows += len(tree)
    require(total_rows <= 128, "total speculative rows across streams cannot exceed 128")


@dataclass(frozen=True, slots=True)
class BatchTopology:
    max_streams: int = 1
    verify_width_per_stream: int = 1
    prefix_mode: Literal["none", "shared_prefix_ro"] = "none"
    stream_isolation: Literal["stream_isolated_rw"] = "stream_isolated_rw"
    heterogeneous_pos: bool = False
    parents_per_stream: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self):
        validate_parents_per_stream(self.parents_per_stream, self.max_streams, self.verify_width_per_stream)
        require(_name(self.prefix_mode) and self.prefix_mode in ("none", "shared_prefix_ro")
                and _name(self.stream_isolation) and self.stream_isolation == "stream_isolated_rw"
                and type(self.heterogeneous_pos) is bool, "invalid stream isolation or position mode")


@dataclass(frozen=True, slots=True)
class BatchIsolationProof:
    """Each stream owns one equal, contiguous slice of every episode slot."""
    stream_wipes: tuple[tuple[WipeSpan, ...], ...]
    episode_wipe: tuple[WipeSpan, ...]
    shared_prefix_bytes: int = 0

    def __post_init__(self):
        require(_uint(self.shared_prefix_bytes) and _records(self.stream_wipes, tuple)
                and 1 <= len(self.stream_wipes) <= 32 and _records(self.episode_wipe, WipeSpan),
                "invalid batch wipe manifest")
        streams = len(self.stream_wipes)
        names = set()
        for slot in self.episode_wipe:
            require(_name(slot.allocation) and slot.allocation != "SHARED_PREFIX_RO"
                    and slot.allocation not in names and _uint(slot.start) and slot.start == 0
                    and _positive(slot.stop) and slot.stop % streams == 0, "invalid episode wipe")
            names.add(slot.allocation)
        for b, spans in enumerate(self.stream_wipes):
            require(_records(spans, WipeSpan) and len(spans) == len(self.episode_wipe),
                    "incomplete stream wipe")
            for span, slot in zip(spans, self.episode_wipe, strict=True):
                stride = slot.stop // streams
                require(_name(span.allocation) and span.allocation == slot.allocation
                        and _uint(span.start) and _positive(span.stop)
                        and (span.start, span.stop) == (b * stride, (b + 1) * stride),
                        "incorrect per-slot stream wipe")


@dataclass(frozen=True, slots=True)
class LoopTopology:
    shared_pack_ids: tuple[int, ...]

    def __post_init__(self):
        require(type(self.shared_pack_ids) is tuple and all(map(_uint, self.shared_pack_ids)),
                "invalid shared pack identifiers")

    @property
    def unique_pack_ids(self):
        return tuple(dict.fromkeys(self.shared_pack_ids))

    @property
    def reuse_distances(self):
        """Visit distance to the previous use of each shared pack, zero on first use."""
        previous, distances = {}, []
        for visit, pack in enumerate(self.shared_pack_ids):
            distances.append(visit - previous.get(pack, visit))
            previous[pack] = visit
        return tuple(distances)


def derive_loop_topology(spec: ModelSpec) -> LoopTopology:
    require(type(spec) is ModelSpec, "expected a logical model")
    return LoopTopology(tuple(v.shared_pack_id for v in spec.visits))


@dataclass(frozen=True, slots=True)
class ProjectionSplitContract:
    source_op: str
    total_width: int
    channel_align: int
    slices: tuple[tuple[str, int, int], ...]

    def __post_init__(self):
        require(_name(self.source_op) and _positive(self.total_width) and _positive(self.channel_align)
                and _records(self.slices, tuple) and len(self.slices) >= 2, "invalid projection split")
        names, cursor = set(), 0
        for part in self.slices:
            require(len(part) == 3, "malformed projection slice")
            name, offset, width = part
            require(_name(name) and name not in names and _uint(offset) and offset == cursor
                    and _positive(width) and width % self.channel_align == 0,
                    "duplicate, misaligned or noncontiguous projection slice")
            names.add(name)
            cursor += width
        require(cursor == self.total_width, "incomplete projection split")


@dataclass(frozen=True, slots=True)
class AttentionTileContract:
    op_id: str
    tile_m: int
    kv_splits: int
    shared_kv_across_m: bool = True
    sram_alias_kv: bool = False
    sram_bytes: int = 0

    def __post_init__(self):
        require(_name(self.op_id) and _positive(self.tile_m) and _positive(self.kv_splits)
                and self.kv_splits <= 32 and type(self.shared_kv_across_m) is bool
                and type(self.sram_alias_kv) is bool and _uint(self.sram_bytes) and self.sram_bytes % 16 == 0
                and (not self.sram_alias_kv or self.sram_bytes > 0), "invalid attention tile or SRAM alias")


@dataclass(frozen=True, slots=True)
class ProposerTier:
    tier_id: int
    kind: Literal["lookup", "ngram", "neural"]
    max_width: int
    latency_us: float = 0.0
    model_name: str = ""

    def __post_init__(self):
        require(_uint(self.tier_id) and _name(self.kind) and self.kind in ("lookup", "ngram", "neural")
                and _positive(self.max_width) and _nonnegative(self.latency_us)
                and type(self.model_name) is str
                and (not self.model_name or self.kind == "neural" and _name(self.model_name)),
                "invalid proposer tier")


@dataclass(frozen=True, slots=True)
class SpeculationTopology:
    """Depth counts proposed tokens after the guaranteed root."""
    tree_kind: Literal["chain", "hybrid", "star", "custom"]
    max_verify_m: int
    depth: int
    verify_mode: Literal["greedy", "coupled", "rejection"]
    tiers: tuple[ProposerTier, ...]
    accept_rates_by_depth: tuple[float, ...]
    expected_active_m: float = 0.0

    def __post_init__(self):
        require(_name(self.tree_kind) and self.tree_kind in ("chain", "hybrid", "star", "custom")
                and _name(self.verify_mode) and self.verify_mode in ("greedy", "coupled", "rejection"),
                "invalid speculation tree or verification mode")
        require(_positive(self.max_verify_m) and _positive(self.depth)
                and self.depth < self.max_verify_m <= 16 and (self.tree_kind != "star" or self.depth == 1),
                "invalid speculation depth or width")
        require(_records(self.tiers, ProposerTier) and self.tiers
                and len({t.tier_id for t in self.tiers}) == len(self.tiers)
                and all(t.max_width <= self.max_verify_m for t in self.tiers), "invalid proposer tiers")
        require(type(self.accept_rates_by_depth) is tuple and len(self.accept_rates_by_depth) == self.depth
                and all(_nonnegative(rate) and rate <= 1 for rate in self.accept_rates_by_depth),
                "invalid conditional acceptance probabilities")
        require(_nonnegative(self.expected_active_m)
                and (self.expected_active_m == 0 or self.expected_accept_len <= self.expected_active_m
                     <= self.max_verify_m), "invalid expected active rows")

    @property
    def expected_accept_len(self) -> float:
        """One root plus the survival probability of each proposed prefix."""
        total = survival = 1.0
        for rate in self.accept_rates_by_depth:
            survival *= rate
            total += survival
        return total


class ExecutionMode(str, Enum):
    PREFILL_FOR_DECODE = "prefill_for_decode"
    DECODE_STEP = "decode_step"
    SPECULATIVE_VERIFY_TREE = "speculative_verify_tree"
    SINGLE_SHOT_EVAL_NO_KV = "single_shot_eval_no_kv"
    PREFILL_CHUNK = "prefill_chunk"
    TRAIN_FWD_BWD = "train_fwd_bwd"
    EVAL_LOSS_ONLY = "eval_loss_only"


@dataclass(frozen=True, slots=True)
class SeqSpan:
    """Half-open local interval. Bit i of a mask always refers to original row i."""
    lo: int
    hi: int

    def __post_init__(self):
        require(_uint(self.lo) and _uint(self.hi) and self.lo <= self.hi, "invalid row span")

    @property
    def mask(self):
        return (1 << self.hi) - (1 << self.lo)


@dataclass(frozen=True, slots=True)
class SegmentDemand:
    segment: str
    mask: int

    def __post_init__(self):
        require(_name(self.segment) and _uint(self.mask), "invalid segment demand")


@dataclass(frozen=True, slots=True)
class AxisDemand:
    """One homogeneous stream cohort. Joins preserve segment/row correlations."""
    segments: tuple[SegmentDemand, ...] = ()
    streams: int = 1
    route_guard: int = 0
    history_view: str = ""
    usage: Literal["value", "gradient", "saved"] = "value"

    def __post_init__(self):
        require(_records(self.segments, SegmentDemand)
                and len({x.segment for x in self.segments}) == len(self.segments)
                and _positive(self.streams) and _uint(self.route_guard)
                and type(self.history_view) is str and _name(self.usage)
                and self.usage in ("value", "gradient", "saved"), "invalid axis demand")
        # Absence is bottom. Canonical order keeps joins independent of edge order.
        cells = sorted((x for x in self.segments if x.mask), key=lambda x: x.segment)
        object.__setattr__(self, "segments", tuple(cells))

    def _cells(self, other):
        require(type(other) is AxisDemand and self.streams == other.streams
                and self.route_guard == other.route_guard and self.history_view == other.history_view
                and self.usage == other.usage, "mismatched demand coordinates")
        return {x.segment: x.mask for x in other.segments}

    def __le__(self, other):
        cells = self._cells(other)
        return all(not x.mask & ~cells.get(x.segment, 0) for x in self.segments)

    def join(self, other):
        cells = self._cells(other)
        for x in self.segments:
            cells[x.segment] = cells.get(x.segment, 0) | x.mask
        return AxisDemand(tuple(SegmentDemand(*item) for item in cells.items()), self.streams,
                          self.route_guard, self.history_view, self.usage)

    def meet(self, other):
        cells = self._cells(other)
        common = tuple(SegmentDemand(x.segment, x.mask & cells.get(x.segment, 0))
                       for x in self.segments)
        return AxisDemand(common, self.streams, self.route_guard, self.history_view, self.usage)

    def widen(self, candidate, top, visits, budget=3):
        """Rolled-loop guard. Explicitly unrolled graphs need only ordinary joins."""
        require(_uint(visits) and _uint(budget) and self <= top and candidate <= top,
                "invalid widening domain")
        return top if visits >= budget and not candidate <= self else self.join(candidate)


@dataclass(frozen=True, slots=True)
class WorkWindow:
    """Dispatch hull and exact lane predicate, preserving original positions."""
    op_id: str
    lo: int
    hi: int
    mask: int
    pos_base: int = 0
    expert_mask: int | None = None
    parents: tuple[int, ...] = ()

    def __post_init__(self):
        require(_name(self.op_id) and _uint(self.mask) and _uint(self.pos_base)
                and (self.expert_mask is None or _uint(self.expert_mask))
                and _uint(self.lo) and _uint(self.hi) and self.lo <= self.hi
                and self.mask.bit_length() <= self.hi
                and (not self.mask or (self.mask & -self.mask).bit_length() > self.lo),
                "invalid work window")
        if self.parents:
            validate_parents_per_stream((self.parents,), 1, len(self.parents))
            require(self.hi <= len(self.parents), "window outside tree")
        else:
            require(self.parents == (), "invalid window tree")

    def ring_index(self, row, ring_cap):
        require(_uint(row) and self.mask >> row & 1 and _positive(ring_cap), "invalid ring row")
        if self.parents:
            depth = 0
            while row:
                row = self.parents[row]
                depth += 1
            row = depth
        return (self.pos_base + row) % ring_cap


@dataclass(frozen=True, slots=True)
class HistoryView:
    """Per-slot snapshot and disjoint mutable stream rings, in time coordinates."""
    slot: str
    prefix: int
    cap: int
    shared_length: int
    private_length: int
    streams: int
    read_only: bool = True

    def __post_init__(self):
        require(_name(self.slot) and _positive(self.prefix) and _positive(self.cap)
                and self.prefix < self.cap and _positive(self.shared_length)
                and self.shared_length <= self.prefix and _positive(self.private_length)
                and _positive(self.streams) and self.read_only is True, "invalid history view")

    def locate(self, stream, t, write=False):
        require(_uint(stream) and stream < self.streams and _uint(t) and t < self.cap
                and type(write) is bool, "history address out of range")
        if t < self.prefix:
            require(not write and t >= self.prefix - self.shared_length, "immutable or evicted prefix")
            return ("shared", t % self.shared_length)
        return ("private", stream, (t - self.prefix) % self.private_length)


@dataclass(frozen=True, slots=True)
class ProjectionRectangle:
    op_id: str
    mask: int
    col_off: int
    col_w: int

    def __post_init__(self):
        require(_name(self.op_id) and _positive(self.mask) and _uint(self.col_off)
                and _positive(self.col_w), "invalid projection rectangle")

    @property
    def lo(self):
        return (self.mask & -self.mask).bit_length() - 1

    @property
    def hi(self):
        return self.mask.bit_length()


_Masks = tuple[tuple[str, int], ...]
_Edge = tuple[str, int | str]


@dataclass(frozen=True, slots=True)
class ObservableContract:
    """Trusted observation scope, specialized once per homogeneous stream cohort.

    A declared finite scope preserves all supplied safety checks at their
    original producer. An unspecified scope observes every floating result.
    The scalar loss uses mask 1 by default. Any nonempty explicit mask
    observes the same scalar once, even when all labels are ignored.
    Its certificate row mask tracks only the active cross-entropy rows.
    The host binds the declared topology and active rows at execution.
    Possible tips are hints only. Every node can terminate an accepted
    path, including the root. A local scan request alone supplies no
    evidence permitting reassociation of an inclusive prefix.
    """
    mode: ExecutionMode
    n: int
    prefix: int = 0
    last: int = 1
    final: bool = True
    parents: tuple[int, ...] = ()
    possible_tips: int | None = None
    labels: int | None = None
    safety: _Masks = ()
    values: _Masks = ()
    diagnostics: _Masks = ()
    aliases: _Masks = ()
    prefix_ro: bool = False
    compact: bool = False
    full: bool = False
    local_scan: bool = False
    coupled: tuple[str, ...] = ()
    unproved_panels: bool = False
    channel_align: int = 1
    max_lags: _Masks = ()
    trainable: tuple[str, ...] | None = None
    streams: int = 1
    finite_scope: Literal["all", "declared"] = "all"

    def __post_init__(self):
        require(type(self.mode) in (str, ExecutionMode), "invalid execution mode")
        object.__setattr__(self, "mode", ExecutionMode(self.mode))
        require(_positive(self.n) and _uint(self.prefix) and _uint(self.last)
                and self.last <= self.n and _positive(self.streams) and _positive(self.channel_align)
                and _name(self.finite_scope) and self.finite_scope in ("all", "declared")
                and all(type(flag) is bool for flag in (self.final, self.prefix_ro, self.compact,
                        self.full, self.local_scan, self.unproved_panels)), "invalid observation domain")
        require(_records(self.parents, int) and _records(self.coupled, str)
                and (self.trainable is None or _records(self.trainable, str)), "invalid observation keys")
        for group in (self.safety, self.values, self.diagnostics, self.aliases, self.max_lags):
            require(_records(group, tuple) and all(len(x) == 2 and _name(x[0]) and _uint(x[1])
                    for x in group), "invalid observation entry")
        require(all(m is None or _uint(m) and m.bit_length() <= self.n
                    for m in (self.labels, self.possible_tips, *(m for _, m in self.roots))),
                "observation outside row domain")
        require(self.possible_tips is None or self.possible_tips & 1,
                "possible tips must include the root")

    @property
    def roots(self):
        return self.safety + self.values + self.diagnostics + self.aliases

    @property
    def all(self):
        return (1 << self.n) - 1

    @property
    def active(self):
        return self.all if self.labels is None else self.labels

    def tail(self, count):
        return SeqSpan(max(0, self.n - count), self.n).mask


@dataclass(frozen=True, slots=True)
class DemandCertificate:
    """Immutable association lists keyed by original SSA, slot or operation ID."""
    rows: _Masks
    reads: tuple[tuple[str, tuple[int, ...]], ...]
    commits: _Masks
    hidden: tuple[tuple[tuple[str, str], int], ...]
    effects: _Masks
    checks: _Masks
    saved: _Masks = ()
    live_vjp: tuple[str, ...] = ()
    grad_weights: tuple[str, ...] = ()
    forward_edges: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = ()
    training_fingerprint: str = ""
    zero_grad_weights: tuple[str, ...] = ()
    zero_loss: bool = False

    def __post_init__(self):
        require(all(_records(group, tuple) for group in (self.rows, self.reads, self.commits,
                    self.hidden, self.effects, self.checks, self.saved, self.forward_edges))
                and all(_records(group, str) for group in (self.live_vjp, self.grad_weights,
                                                          self.zero_grad_weights))
                and type(self.training_fingerprint) is str and type(self.zero_loss) is bool,
                "invalid causal certificate descriptor")


@dataclass(frozen=True, slots=True)
class CausalOpRecipe:
    """One original ordered op, one masked read per operand, one input per projection.

    All output panels of this op share the same full input row, rotation
    and quantization. Expert reductions visit ranks in the listed order.
    Native kernels need separate evidence that they implement this recipe.
    """
    source: OpNode
    read_masks: tuple[int, ...]
    expert_order: tuple[int, ...]
    quant_input: str
    matrix_widths: tuple[int, ...] = ()

    def __post_init__(self):
        require(type(self.source) is OpNode and type(self.quant_input) is str
                and _records(self.read_masks, int) and _records(self.expert_order, int)
                and _records(self.matrix_widths, int), "invalid arithmetic recipe descriptor")

    def load_or_zero(self, values, operand, row):
        mask = self.read_masks[operand]
        if 0 <= row < mask.bit_length() and mask >> row & 1:
            return values[row]
        return 0


_OP_REPR = OpNode.__repr__


def causal_recipe_id(recipes, windows, rectangles):
    """Bind the logical recipe to its original operands, schedule and panel partition."""
    digest = sha256(b"selkie/guarded-ordered-rows/v1")
    # Preserve the v1 dataclass representation byte for byte. Large decoders
    # repeat the same two enum fields across thousands of distinct sources.
    enums = {}
    for recipe, window in zip(recipes, windows, strict=True):
        op = recipe.source
        if (type(op) is OpNode and OpNode.__repr__ is _OP_REPR
                and type(op.op) is OpKind and type(op.order) is OrderPolicy):
            kind, order = id(op.op), id(op.order)
            if kind not in enums:
                enums[kind] = repr(op.op)
            if order not in enums:
                enums[order] = repr(op.order)
            source = (f"OpNode(op_id={op.op_id!r}, op={enums[kind]}, inputs={op.inputs!r}, outputs={op.outputs!r}, "
                      f"weights={op.weights!r}, state_reads={op.state_reads!r}, state_writes={op.state_writes!r}, "
                      f"order={enums[order]}, attrs={op.attrs!r})")
        else:
            source = repr(op)
        masks = tuple(map(hex, recipe.read_masks))
        digest.update((f"({source}, {masks!r}, {recipe.expert_order!r}, {recipe.quant_input!r}, "
                       f"{recipe.matrix_widths!r}, {window.op_id!r}, {hex(window.mask)!r}, "
                       f"{window.pos_base!r}, {window.parents!r})").encode())
    for panel in rectangles:
        digest.update(repr((panel.op_id, hex(panel.mask), panel.col_off, panel.col_w)).encode())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class CausalSlicePlan:
    contract: ObservableContract
    certificate: DemandCertificate
    windows: tuple[WorkWindow, ...]
    rectangles: tuple[ProjectionRectangle, ...]
    transfers: tuple[tuple[_Edge, int], ...]
    barriers: tuple[_Edge, ...]
    state_reads: tuple[tuple[str, str], ...]
    weight_transfers: tuple[tuple[str, str], ...]
    allocations: _Masks
    round_wipe: tuple[WipeSpan, ...]
    episode_wipe: tuple[WipeSpan, ...]
    zero_verify: tuple[WipeSpan, ...]
    history: tuple[HistoryView, ...]
    split_mode: Literal["channel_first", "row_first"]
    witness: CausalSliceWitness = CausalSliceWitness()
    recipes: tuple[CausalOpRecipe, ...] = ()
    training_graph: TrainingGraph | None = None

    def __post_init__(self):
        require(type(self.contract) is ObservableContract and type(self.certificate) is DemandCertificate
                and type(self.witness) is CausalSliceWitness
                and (self.training_graph is None or type(self.training_graph) is TrainingGraph)
                and _name(self.split_mode) and self.split_mode in ("channel_first", "row_first")
                and _records(self.windows, WorkWindow) and _records(self.rectangles, ProjectionRectangle)
                and _records(self.recipes, CausalOpRecipe) and _records(self.history, HistoryView)
                and all(_records(group, tuple) for group in (self.transfers, self.barriers,
                    self.state_reads, self.weight_transfers, self.allocations))
                and all(_records(group, WipeSpan) for group in (self.round_wipe, self.episode_wipe,
                                                               self.zero_verify)),
                "invalid causal plan descriptor")


@dataclass(frozen=True, slots=True)
class CodecProvenanceReceipt:
    """Bind one slot's three lowering stages to its coordinate frame."""
    slot_id: int
    l1_h: str
    l2_h: str
    l3_h: str
    coord_frame: str
    shared_prefix_ro: bool = False
    codec_name: str = ""

    def __post_init__(self):
        require(_uint(self.slot_id), "invalid slot_id")
        for field in ("l1_h", "l2_h", "l3_h", "coord_frame"):
            require(_name(getattr(self, field)), f"invalid {field}")
        require(type(self.shared_prefix_ro) is bool, "invalid shared_prefix_ro")
        require(type(self.codec_name) is str and (not self.codec_name or _name(self.codec_name)),
                "invalid codec_name")


@dataclass(frozen=True, slots=True)
class ProvenanceTag:
    """Track the original weight format and ordered repacks before execution."""
    origin_dtype: str
    prior_codec: str = "none"
    repack_chain: tuple[str, ...] = ()
    calibration_digest: str = ""
    allow_lossy_repack: bool = False

    def __post_init__(self):
        require(_name(self.origin_dtype) and _name(self.prior_codec)
                and _records(self.repack_chain, str) and all(map(_name, self.repack_chain))
                and type(self.calibration_digest) is str
                and (not self.calibration_digest or _name(self.calibration_digest))
                and type(self.allow_lossy_repack) is bool, "invalid codec provenance")


@dataclass(frozen=True, slots=True)
class PiecePack:
    """Describe the packed pieces, execution geometry and repack error budget."""
    piece_names: tuple[str, ...]
    bits_per_weight: float
    lut_bytes: int = 0
    is_lossless_repack: bool = False
    tile_m_min: int = 1
    tile_k_multiple: int = 1
    max_kl_mbpb: float = 0.0

    def __post_init__(self):
        require(_records(self.piece_names, str) and self.piece_names and all(map(_name, self.piece_names))
                and len(set(self.piece_names)) == len(self.piece_names), "invalid or duplicate piece names")
        require(_nonnegative(self.bits_per_weight) and self.bits_per_weight > 0 and _uint(self.lut_bytes)
                and _positive(self.tile_m_min) and _positive(self.tile_k_multiple), "invalid piece pack geometry")
        require(type(self.is_lossless_repack) is bool and _nonnegative(self.max_kl_mbpb)
                and (not self.is_lossless_repack or self.max_kl_mbpb == 0), "invalid repack error budget")


@dataclass(frozen=True, slots=True)
class ExecutionCodecLowering:
    lowering_id: str
    target_family: str
    piece_pack: PiecePack
    provenance: ProvenanceTag
    exec_dtype: Literal["int8_mma", "bf16_mma", "fp16_mma", "scalar"]
    exactness_tier: FidelityTier = FidelityTier.EXACT_0ULP
    # Independent lineage supplied by the lowering for the slots it owns.
    expected_codec_receipts: tuple[CodecProvenanceReceipt, ...] = ()

    def __post_init__(self):
        require(_name(self.lowering_id) and _name(self.target_family)
                and type(self.piece_pack) is PiecePack and type(self.provenance) is ProvenanceTag
                and _name(self.exec_dtype) and self.exec_dtype in ("int8_mma", "bf16_mma", "fp16_mma", "scalar"),
                "invalid execution codec lowering")
        require(type(self.exactness_tier) is FidelityTier and self.exactness_tier in (
            FidelityTier.EXACT_0ULP, FidelityTier.REAL_EXACT_BOUNDED_FP, FidelityTier.BOUNDED_METRIC),
            "invalid execution codec fidelity tier")
        require(_records(self.expected_codec_receipts, CodecProvenanceReceipt)
                and len({r.slot_id for r in self.expected_codec_receipts}) == len(self.expected_codec_receipts),
                "invalid or duplicate lowering receipt")
        for receipt in self.expected_codec_receipts:
            replace(receipt)


@dataclass(frozen=True, slots=True)
class VisitBinding:
    """Select a lowering for a half-open span of visits."""
    visit_span: tuple[int, int]
    target_family: str
    lowering_id: str
    prefix_class: Literal["any", "shared_prefix", "private_stream"] = "any"
    role: str = "default"

    def __post_init__(self):
        require(type(self.visit_span) is tuple and len(self.visit_span) == 2, "invalid visit span")
        start, stop = self.visit_span
        require(_uint(start) and _positive(stop) and start < stop, "invalid visit span")
        require(_name(self.target_family) and _name(self.lowering_id) and _name(self.role)
                and _name(self.prefix_class) and self.prefix_class in ("any", "shared_prefix", "private_stream"),
                "invalid visit binding")


@dataclass(frozen=True, slots=True)
class SharedPrefixAttnTile:
    """Hardware-agnostic shared-prefix attention contract.

    Cross-platform lowering contract for ``suffix_mode == "stream_grouped_cascade"``:
      - ``metal4``: Pass 1 tiles flattened queries (Q_MACRO in {16, 32}) across
        canonical Split-K chunks over ``[canon_lo, prefix)`` into FP32 partials
        at the tail of Slot 6 (``Arena``); Pass 2 runs stream-grouped suffix +
        speculative tree edges with mass-guarded FP32 merge.
      - ``tpu_pallas``: Pass 1 packs Q_MACRO=128 (32 rows x 4 heads) onto full
        128x128 MXU tiles over VMEM ``SHARED_PREFIX_RO`` with grid
        ``(KV, SK, ceil(G*R/128))``; Pass 2 launches ``(KV, max_batch)``
        stream-isolated programs with FP32 mass-guarded merge.
      - ``cuda_cute``: Pass 1 uses Q_MACRO=64/128 WGMMA/tcgen05 + TMA into
        L2-persisting FP32 partials; Pass 2 fuses SK merge + sink + private
        suffix + 16x16 tree mask per ``(kv, stream)`` CTA.
    """
    op_id: str
    shared_only: bool = True
    kv_tile: int = 32
    q_rows_per_tile: int = 16
    require_positive_prefix_span: bool = True
    fallback_kernel_family: str = "ordered_scalar"
    prefix_kv_splits: int = 1
    suffix_mode: Literal["fallback", "stream_grouped_cascade"] = "fallback"
    partial_accum_dtype: Literal["f32"] = "f32"

    def __post_init__(self):
        require(_name(self.op_id) and type(self.shared_only) is bool
                and _positive(self.kv_tile) and _positive(self.q_rows_per_tile)
                and type(self.require_positive_prefix_span) is bool and _name(self.fallback_kernel_family)
                and _positive(self.prefix_kv_splits) and self.prefix_kv_splits <= 32
                and _name(self.suffix_mode) and self.suffix_mode in ("fallback", "stream_grouped_cascade")
                and _name(self.partial_accum_dtype) and self.partial_accum_dtype == "f32",
                "invalid shared prefix attention tile")
        if self.suffix_mode == "stream_grouped_cascade":
            require(not self.shared_only and self.require_positive_prefix_span is True,
                    "stream_grouped_cascade requires shared_only=False and require_positive_prefix_span=True")


@dataclass(frozen=True, slots=True)
class DeploymentOverlay:
    precision: PrecisionContract = PrecisionContract(inherit_model_codecs=True)
    sync_contracts: tuple[SyncContract, ...] = ()
    partitions: tuple[StratifiedPartition, ...] = ()
    moe_routing: tuple[MoeRoutingContract, ...] = ()
    batch: BatchTopology | None = None
    projection_splits: tuple[ProjectionSplitContract, ...] = ()
    attention_tiles: tuple[AttentionTileContract, ...] = ()
    speculation: SpeculationTopology | None = None
    observable_contract: ObservableContract | None = None
    codec_lowerings: tuple[ExecutionCodecLowering, ...] = ()
    visit_bindings: tuple[VisitBinding, ...] = ()
    shared_prefix_attn_tiles: tuple[SharedPrefixAttnTile, ...] = ()
    codec_receipts: tuple[CodecProvenanceReceipt, ...] = ()

    def __post_init__(self):
        require(type(self.precision) is PrecisionContract
                and (self.observable_contract is None or type(self.observable_contract) is ObservableContract)
                and (self.batch is None or type(self.batch) is BatchTopology)
                and (self.speculation is None or type(self.speculation) is SpeculationTopology),
                "invalid deployment policy")
        for items, cls, key in (
            (self.sync_contracts, SyncContract, "edge_id"),
            (self.partitions, StratifiedPartition, "weight_name"),
            (self.moe_routing, MoeRoutingContract, "op_id"),
            (self.projection_splits, ProjectionSplitContract, "source_op"),
            (self.attention_tiles, AttentionTileContract, "op_id"),
            (self.codec_lowerings, ExecutionCodecLowering, "lowering_id"),
            (self.codec_receipts, CodecProvenanceReceipt, "slot_id"),
            (self.shared_prefix_attn_tiles, SharedPrefixAttnTile, "op_id"),
        ):
            require(_records(items, cls) and len({getattr(x, key) for x in items}) == len(items),
                    f"invalid or duplicate {cls.__name__}")
        require(_records(self.visit_bindings, VisitBinding)
                and len(set(self.visit_bindings)) == len(self.visit_bindings), "invalid or duplicate VisitBinding")
        by_slot = {receipt.slot_id: receipt for receipt in self.codec_receipts}
        for lowering in self.codec_lowerings:
            for expected in lowering.expected_codec_receipts:
                require(by_slot.get(expected.slot_id) == expected, "lowering codec provenance mismatch")


def _check_views(contract):
    if contract.kind == "ltw_continuation":
        require(2 <= contract.fan_in and contract.n_winners <= contract.fan_in
                and contract.state_bytes > 0, "invalid LTW geometry")
    elif contract.kind == "sram_chain":
        require(contract.state_bytes > 0, "missing SRAM reservation")
    elif contract.kind == "concurrent_region":
        require(len(contract.views) >= len(contract.producers) + len(contract.consumers)
                and all(not v.dynamic for v in contract.views)
                and not any(a.overlaps(b) for a, b in combinations(contract.views, 2)),
                "concurrent siblings require disjoint static views")


def _tensor_bytes(t):
    return prod(t.shape) * DTYPE_BYTES[t.dtype]


def _projection_views(model, split):
    require(type(split) is ProjectionSplitContract, "expected projection split")
    op = next((op for op in model.ops if op.op_id == split.source_op), None)
    require(op is not None and op.op is OpKind.Linear, "split requires a linear projection")
    segments = dict(op.attrs)["segments"]
    ends = tuple(accumulate(segments))
    require(ends[-1] == split.total_width and all(off + width in ends
            for _, off, width in split.slices), "split must follow linear segment boundaries")
    first = op.outputs[0]
    require(all(t.dtype == first.dtype and t.shape[:-1] == first.shape[:-1]
                for t in op.outputs), "inconsistent projection outputs")
    unit = _tensor_bytes(first) // prod(first.shape)
    rows = prod(first.shape) // segments[0]
    return tuple(View(op.op_id, offset * unit, width * unit, rows, split.total_width * unit)
                 for _, offset, width in split.slices)


def _slice_outputs(op, split):
    ends = tuple(accumulate(dict(op.attrs)["segments"]))
    for label, start, size in split.slices:
        yield label, tuple(t.name for t, end in zip(op.outputs, ends, strict=True)
                           if start < end <= start + size)


def _verify_dependencies(model, overlay):
    """Compute transitive dependencies with a bit per physical producer."""
    splits = {s.source_op: s for s in overlay.projection_splits}
    concurrent = {k for e in overlay.sync_contracts if e.kind == "concurrent_region"
                  for k in e.producers + e.consumers}
    aliases = {s.name: s.alias_group or s.name for s in model.state_slots}
    writers, readers, ancestors, bits, allocations = {}, {}, {}, {}, {}
    nodes = {op.op_id: op for op in model.ops}

    def dependencies(names):
        mask = 0
        for name in names:
            mask |= writers.get(name, 0)
        return mask

    for op in model.ops:
        key = op.op_id
        outputs = tuple(t.name for t in op.outputs)
        targets = _slice_outputs(op, splits[key]) if key in splits else ((key, outputs),)
        # For an overlapped projection the output gate is read only by the
        # separate merge. Keep its dependency on the merged output downstream.
        gated = key in concurrent and op.op is OpKind.GQAAttention and dict(op.attrs).get("o_gate")
        inputs = op.inputs[:-1] if gated else op.inputs
        reads = inputs + tuple(aliases[k] for k in op.state_reads)
        stores = tuple(aliases[k] for k in op.state_writes)
        for label, produced in targets:
            bit = 1 << len(bits)
            bits[label] = bit
            raw = dependencies(reads + stores)
            war = 0
            for name in stores:
                war |= readers.pop(name, 0)
            ancestors[label] = raw, war
            allocations[label] = {label, key, *produced, *op.state_reads, *op.state_writes,
                                  *stores, *(aliases[k] for k in op.state_reads)}
            for name in reads:
                readers[name] = readers.get(name, 0) | raw | war | bit
            for name in produced + stores:
                writers[name] = raw | war | bit | (dependencies(op.inputs[-1:]) if gated else 0)
        if key in splits:
            bits[key] = sum(bits[label] for label, _, _ in splits[key].slices)
            ancestors[key] = raw, war
            allocations[key] = {key, *outputs}

    concurrent_bits = 0
    for edge in overlay.sync_contracts:
        names = edge.producers + edge.consumers
        related = set().union(*(allocations[k] for k in names))
        require(all(v.tensor in related and v.allocation in related for v in edge.views),
                "view does not refer to a synchronization endpoint")
        if edge.kind == "concurrent_region":
            # A whole projection reserves all its slices. Each dispatch may
            # contribute to the overlap savings of at most one region.
            for name in names:
                require(not concurrent_bits & bits[name], "overlapping concurrent region endpoints")
                concurrent_bits |= bits[name]
            for a, b in combinations(names, 2):
                require(not (bits[a] & (bits[b] | ancestors[b][0] | ancestors[b][1])
                             or bits[b] & (ancestors[a][0] | ancestors[a][1])),
                        "concurrent endpoints have a dependency")
        elif edge.kind == "barrier_war":
            require(not any(bits[a] & ancestors[b][0] for a in edge.producers for b in edge.consumers),
                    "barrier_war cannot order a RAW or WAW dependency")
        elif edge.kind == "sram_chain":
            used = {name for k in names for name in nodes[k].inputs}
            need = sum(_tensor_bytes(t) for k in names for t in nodes[k].outputs if t.name in used)
            require(0 < need <= edge.state_bytes and edge.state_bytes % 16 == 0,
                    "SRAM chain requires aligned storage for internal intermediates")


def _route_pair(nodes, route):
    node = nodes.get(route.op_id)
    require(node is not None and node.op in (OpKind.GroupedMoE, OpKind.TopKRouter),
            "unknown MoE or router")
    routers = {op.outputs[0].name: op for op in nodes.values() if op.op is OpKind.TopKRouter}
    pairs = [(routers[op.inputs[1]], op) for op in nodes.values()
             if op.op is OpKind.GroupedMoE and op.inputs[1] in routers
             and (op == node or routers[op.inputs[1]] == node)]
    require(len(pairs) == 1, "ambiguous or unmatched router")
    router, expert = pairs[0]
    require(all((dict(op.attrs)["E"], dict(op.attrs)["K"]) == (route.experts, route.top_k)
                for op in (router, expert)) and dict(router.attrs)["norm"] == route.score_fn,
            "router geometry or score function mismatch")
    return router, expert


def _verify_precision(model, overlay, width):
    policy = overlay.precision
    if isinstance(model.contract, CanonicalTarget):
        require(policy.max_kl_mbpb <= model.contract.max_kl_mbpb, "target KL budget exceeded")
    if policy.weight_transform == "hadamard_128":
        require(model.d_model % 128 == 0, "Hadamard requires whole 128-channel groups")
    if policy.weight_transform == "rmsnorm_plus1_fold":
        require(any(op.op is OpKind.RMSNorm and op.weights for op in model.ops),
                "fold requires RMSNorm weights")
    if policy.weight_transform == "channel_smooth":
        require(any(op.op is OpKind.Linear for op in model.ops), "smoothing requires a linear layer")
    require(width == 1 or policy.row_invariant, "verification requires row invariance")
    changed = policy.weight_transform != "none"
    weights = {w.name: w for pack in model.weight_packs for w in pack.weights}
    tied = {w.tied_to for w in weights.values() if w.tied_to}
    expert_weights = {w for op in model.ops if op.op is OpKind.GroupedMoE for w in op.weights}
    for part in overlay.partitions:
        w = weights.get(part.weight_name)
        require(w is not None and not w.tied_to and w.name not in tied,
                "partition requires an independent model weight")
        if part.axis == "experts":
            require(w.name in expert_weights, "expert partition requires MoE weights")
        if part.axis == "visits":
            require(w.name not in expert_weights and part.total_extent == len(model.visits),
                    "visit partition requires a visit axis")
        part.partition_weight_nbytes(w.shape)
        changed |= any(codec != w.codec or dtype != w.scale_dtype for _, _, codec, dtype in part.spans)
    changed |= any(r.prune_taus or not r.renormalize for r in overlay.moe_routing)
    for lowering in overlay.codec_lowerings:
        if isinstance(model.contract, CanonicalTarget):
            require(lowering.piece_pack.max_kl_mbpb <= model.contract.max_kl_mbpb,
                    "target KL budget exceeded")
        changed |= not lowering.piece_pack.is_lossless_repack
    if changed:
        require(policy.mode != "exact_0ulp" and (policy.max_kl_mbpb > 0 or policy.max_delta_mbpb > 0),
                "precision change requires explicit quality budgets")
        require(not isinstance(model.contract, DraftKLNeutral), "draft proposal law must be preserved")


def _check_speculation(model, topology, batch, *, allow_extrapolation=False):
    require(type(topology) is SpeculationTopology
            and (allow_extrapolation or topology.max_verify_m <= model.max_verify_m)
            and (batch is None or topology.max_verify_m <= batch.verify_width_per_stream),
            "speculation exceeds verify bounds")
    if isinstance(model.contract, DraftKLNeutral):
        model.contract.validate()
        require(topology.verify_mode != "greedy", "draft requires a coupled or rejection verifier")
    if topology.tree_kind == "custom":
        require(batch is not None and batch.parents_per_stream, "custom tree needs explicit parents")
    if batch:
        for parents in batch.parents_per_stream:
            depths = [0]
            for i, parent in enumerate(parents[1:topology.max_verify_m], 1):
                depths.append(depths[parent] + 1)
                require(topology.tree_kind != "star" or parent == 0, "expected a star")
                require(topology.tree_kind != "chain" or parent == i - 1, "expected a chain")
            require(topology.depth <= max(depths), "speculation depth exceeds parent tree")


def verify_overlay_structure(model, overlay, *, allow_extrapolation=False):
    """Validate model-relative geometry and precision before simulation or lowering."""
    require(type(model) is ModelSpec and type(overlay) is DeploymentOverlay
            and type(allow_extrapolation) is bool, "expected a model and deployment overlay")
    _check_pure_descriptor(overlay)
    if overlay.codec_receipts or overlay.codec_lowerings:
        for lowering in overlay.codec_lowerings:
            replace(lowering)
        replace(overlay)
        for receipt in overlay.codec_receipts:
            replace(receipt)
    batch = overlay.batch
    if batch is not None:
        replace(batch)
    width = batch.verify_width_per_stream if batch else model.max_verify_m
    require(not batch or allow_extrapolation or
            (batch.max_streams <= model.max_batch and width <= model.max_verify_m),
            "batch exceeds model bounds (pass allow_extrapolation=True for simulation)")
    _verify_precision(model, overlay, width)
    if overlay.speculation:
        _check_speculation(model, overlay.speculation, batch, allow_extrapolation=allow_extrapolation)
    nodes = {op.op_id: op for op in model.ops}
    routes = set()
    for route in overlay.moe_routing:
        router, expert = _route_pair(nodes, route)
        if overlay.observable_contract is not None and route.prune_taus:
            require({router.op_id, expert.op_id} <= set(overlay.observable_contract.coupled),
                    "pruned routes require whole coupled execution groups")
        require(expert.op_id not in routes and route.causal_prefix_only and
                (width == 1 or route.root_protected), "duplicate or noncausal expert routing")
        routes.add(expert.op_id)
    slices = {}
    for split in overlay.projection_splits:
        views = _projection_views(model, split)
        for name, _, _ in split.slices:
            require(name not in nodes and name not in slices, "ambiguous projection slice")
            slices[name] = views
    positions = {key: i for i, key in enumerate(nodes)}
    seen_edges = set()
    for edge in overlay.sync_contracts:
        _check_views(edge)
        key = frozenset(edge.producers), frozenset(edge.consumers)
        require(key not in seen_edges, "duplicate synchronization edge endpoints")
        seen_edges.add(key)
        for name in edge.producers + edge.consumers:
            require(name in nodes or name in slices, "unknown synchronization endpoint")
            if name in slices:
                require(edge.kind == "concurrent_region" and edge.views == slices[name],
                        "projection edge views disagree with split")
        if edge.kind != "concurrent_region":
            require(max(positions[k] for k in edge.producers) < min(positions[k] for k in edge.consumers),
                    "synchronization endpoints out of order")
    if overlay.sync_contracts:
        _verify_dependencies(model, overlay)
    for tile in overlay.attention_tiles:
        op = nodes.get(tile.op_id)
        require(op is not None and op.op in (OpKind.GQAAttention, OpKind.SparseIndexerAttention)
                and tile.tile_m <= width, "invalid attention geometry")
        if tile.sram_alias_kv:
            attrs = dict(op.attrs)
            element_bytes = 1 if attrs.get("kv_codec") in ("fp8", "fp8_e4m3fn") else 2
            require(tile.shared_kv_across_m and tile.sram_bytes >= 2 * attrs["HD"] * element_bytes * tile.tile_m,
                    "aliased SRAM cannot hold a tile of shared keys and values")


__all__ = (
    "AlgebraicRuleId", "STAGE1_ALGEBRAIC_RULES", "STAGE2_ALGEBRAIC_RULES",
    "STAGE3_DEFERRED_ALGEBRAIC_RULES", "AlgebraicCostDelta", "SiliconCostProfile",
    "SiliconCostGateReceipt", "AlgebraicExposurePolicy", "AlgebraicRewriteWitness",
    "AlgebraicExposureCertificate", "algebraic_certificate_digest", "GeneratorBank",
    "ArithmeticSite", "weight_spec_nbytes",
    "ExecutionMode", "SeqSpan", "SegmentDemand", "AxisDemand", "WorkWindow", "HistoryView",
    "ProjectionRectangle", "ObservableContract", "DemandCertificate", "CausalOpRecipe", "CausalSlicePlan",
    "CodecLayoutSpec", "CODEC_REGISTRY", "codec_weight_nbytes", "PrecisionContract",
    "CodecProvenanceReceipt", "ProvenanceTag", "PiecePack", "ExecutionCodecLowering",
    "VisitBinding", "SharedPrefixAttnTile",
    "StratifiedPartition", "SyncContract", "MoeRoutingContract", "ExpertLoadStats",
    "estimate_unique_experts", "BatchTopology", "BatchIsolationProof", "validate_parents_per_stream",
    "LoopTopology", "derive_loop_topology", "ProjectionSplitContract", "AttentionTileContract",
    "ProposerTier", "SpeculationTopology", "DeploymentOverlay", "verify_overlay_structure",
)


def weight_spec_nbytes(w: WeightSpec) -> int:
    """Physical bytes owned by this weight under its declared codec."""
    if w.tied_to is not None:
        return 0
    gains = (w.codec == "nvfp4" and len(w.shape) == 3
             and w.repack_role in ("moe_nvfp4_gu", "moe_nvfp4_down"))
    return codec_weight_nbytes(w.shape, "fp8_e4m3fn" if w.codec == "fp8" else w.codec,
                               w.scale_dtype, nvfp4_global_scales=gains, scale_only=w.repack_role == "scale_only")


class AlgebraicRuleId(str, Enum):
    SHORTLIST_DOT = "A.shortlist_dot"
    MATRIX_CHAIN = "A.chain"
    BROADCAST_VIEW = "B.broadcast"
    ORDERED_GENERATORS = "B.ordered_generators"
    PENDING_VIEW = "C.pending_view"
    WINDOW_RING = "C.window_ring"
    FINAL_STATE = "C.final_state"
    STORAGE_TAIL = "C.storage_tail"
    RELATIVE_LAGS = "D.relative_lags"
    SOFTMAX_SHIFT = "D.softmax_shift"
    GREEDY_AFFINE = "D.greedy_affine"
    DIAGONAL_SCALE = "E.diagonal"
    INVERSE_FRAME = "E.inverse_pair"
    MASKED_DW = "F.masked_dot"
    INDEX_BUDGET = "G.index_budget"
    INDEX_VIEW = "G.index_view"


STAGE1_ALGEBRAIC_RULES = frozenset((
    AlgebraicRuleId.PENDING_VIEW, AlgebraicRuleId.BROADCAST_VIEW, AlgebraicRuleId.INDEX_VIEW,
    AlgebraicRuleId.WINDOW_RING, AlgebraicRuleId.FINAL_STATE, AlgebraicRuleId.ORDERED_GENERATORS,
    AlgebraicRuleId.STORAGE_TAIL,
))
STAGE2_ALGEBRAIC_RULES = frozenset((
    AlgebraicRuleId.INDEX_BUDGET, AlgebraicRuleId.SHORTLIST_DOT, AlgebraicRuleId.RELATIVE_LAGS,
))
STAGE3_DEFERRED_ALGEBRAIC_RULES = frozenset((
    AlgebraicRuleId.MASKED_DW, AlgebraicRuleId.MATRIX_CHAIN, AlgebraicRuleId.SOFTMAX_SHIFT,
    AlgebraicRuleId.GREEDY_AFFINE, AlgebraicRuleId.DIAGONAL_SCALE, AlgebraicRuleId.INVERSE_FRAME,
))


@dataclass(frozen=True, slots=True)
class AlgebraicCostDelta:
    flops: int = 0
    intermediate_bytes: int = 0
    persistent_bytes: int = 0
    weight_traffic_bytes: int = 0

    def __post_init__(self):
        require(all(type(x) is int for x in self.values()), "expected integer costs")

    def values(self):
        return self.flops, self.intermediate_bytes, self.persistent_bytes, self.weight_traffic_bytes

    def to_dict(self):
        return dict(zip(self.__slots__, self.values(), strict=True))

    def __add__(self, other):
        if type(other) is not AlgebraicCostDelta:
            return NotImplemented
        return AlgebraicCostDelta(*(a + b for a, b in zip(self.values(), other.values())))

    def __sub__(self, other):
        if type(other) is not AlgebraicCostDelta:
            return NotImplemented
        return AlgebraicCostDelta(*(a - b for a, b in zip(self.values(), other.values())))

    def __mul__(self, count):
        require(type(count) is int, "expected integer multiplicity")
        return AlgebraicCostDelta(*(x * count for x in self.values()))

    __rmul__ = __mul__


def _finite_number(x):
    return type(x) in (int, float) and isfinite(x)


@dataclass(frozen=True, slots=True)
class SiliconCostGateReceipt:
    rule_id: AlgebraicRuleId
    operand: str
    delta: AlgebraicCostDelta
    io_saved_bytes: int
    extra_bytes: int
    extra_alu_ops: int
    issues: int
    drains: int
    penalty_ns: float
    net_traffic_bytes: int
    estimated_ns_saved: float
    aligned: bool
    admitted: bool

    def __post_init__(self):
        require(type(self.rule_id) is AlgebraicRuleId and _name(self.operand)
                and type(self.delta) is AlgebraicCostDelta
                and all(map(_uint, (self.io_saved_bytes, self.extra_bytes, self.extra_alu_ops,
                                    self.issues, self.drains)))
                and _nonnegative(self.penalty_ns) and type(self.net_traffic_bytes) is int
                and _finite_number(self.estimated_ns_saved)
                and type(self.aligned) is bool and type(self.admitted) is bool, "invalid cost receipt")


@dataclass(frozen=True, slots=True)
class SiliconCostProfile:
    sku: str = "generic_target"
    dram_rw_gbs: float = 1049.77  # W32-S1B mixed stream. Keep the DSL independent of target.
    min_matrix_tops: float = 18.0
    alu_f32_tops: float = 26.0
    issue_us: float = 0.43
    serial_drain_us: float = 6.5

    def __post_init__(self):
        require(_name(self.sku) and all(_finite_number(x) and x > 0 for x in (
            self.dram_rw_gbs, self.min_matrix_tops, self.alu_f32_tops))
            and _nonnegative(self.issue_us) and _nonnegative(self.serial_drain_us),
            "invalid silicon cost profile")

    def evaluate_gate(self, rule_id, operand, delta, *, aligned=True, io_saved=0, extra_bytes=0,
                      extra_alu=0, issues=0, drains=0, penalty_ns=0.0) -> SiliconCostGateReceipt:
        """Model additive service time. Freed capacity alone earns no traffic credit."""
        require(type(delta) is AlgebraicCostDelta and type(aligned) is bool
                and all(map(_uint, (io_saved, extra_bytes, extra_alu, issues, drains)))
                and _nonnegative(penalty_ns), "invalid cost parameters")
        traffic = delta.weight_traffic_bytes + io_saved - extra_bytes
        ns = (traffic / self.dram_rw_gbs + delta.flops / (1000 * self.min_matrix_tops)
              - extra_alu / (1000 * self.alu_f32_tops)
              - 1000 * (issues * self.issue_us + drains * self.serial_drain_us) - penalty_ns)
        admitted = (aligned and traffic >= 0 and ns >= 0
                    and min(delta.values()) >= 0 and any(delta.values()))
        return SiliconCostGateReceipt(rule_id, operand, delta, io_saved, extra_bytes, extra_alu,
                                      issues, drains, penalty_ns, traffic, ns, aligned, admitted)


@dataclass(frozen=True, slots=True)
class AlgebraicExposurePolicy:
    stage: int = 1
    max_fidelity: FidelityTier = FidelityTier.EXACT_0ULP
    observe: ObserverKind = "values"
    fp32_dot_limit: float = 0.0
    canonical_kernel: bool = True
    finite_vjp: bool = False
    chain_only: bool = False
    indexed_loads: bool = False
    tile: int = 64
    gather_penalty: int = 1

    def __post_init__(self):
        require(type(self.stage) is int and self.stage in (0, 1, 2), "invalid stage, stage 3 deferred")
        require(type(self.max_fidelity) is FidelityTier and type(self.observe) is str
                and self.observe in get_args(ObserverKind)
                and _nonnegative(self.fp32_dot_limit) and self.fp32_dot_limit < 1
                and all(type(x) is bool for x in (self.canonical_kernel, self.finite_vjp,
                                                   self.chain_only, self.indexed_loads))
                and _positive(self.tile) and _positive(self.gather_penalty),
                "invalid algebraic exposure policy")


def _dimension(x):
    return type(x) in (str, int) or type(x) is tuple and all(map(_dimension, x))


@dataclass(frozen=True, slots=True)
class AlgebraicRewriteWitness:
    rule_id: AlgebraicRuleId
    before_ops: tuple[str, ...]
    after_ops: tuple[str, ...]
    operand: str
    dimensions: tuple
    fidelity: FidelityTier = FidelityTier.EXACT_0ULP
    envelope: float = 0.0
    slot: str = ""
    capacity: int = 0
    cost_gate: SiliconCostGateReceipt | None = None

    def __post_init__(self):
        require(type(self.rule_id) is AlgebraicRuleId and _name(self.operand)
                and all(_records(ids, str) and ids and all(map(_name, ids))
                        for ids in (self.before_ops, self.after_ops))
                and type(self.dimensions) is tuple and _dimension(self.dimensions)
                and type(self.fidelity) is FidelityTier and _nonnegative(self.envelope)
                and type(self.slot) is str and _uint(self.capacity)
                and (self.cost_gate is None or type(self.cost_gate) is SiliconCostGateReceipt),
                "invalid algebraic rewrite witness")


@dataclass(frozen=True, slots=True)
class AlgebraicExposureCertificate:
    rewrites: tuple[AlgebraicRewriteWitness, ...]
    checks: tuple[tuple[str, int], ...]
    allocations: tuple[Allocation, ...]
    round_wipe: tuple[WipeSpan, ...]
    episode_wipe: tuple[WipeSpan, ...]
    zero_verify: tuple[WipeSpan, ...]
    policy: AlgebraicExposurePolicy
    cost_profile: SiliconCostProfile
    verified: bool = False
    witness_digest: str = ""

    def __post_init__(self):
        require(_records(self.rewrites, AlgebraicRewriteWitness)
                and _records(self.checks, tuple)
                and all(len(c) == 2 and _name(c[0]) and _uint(c[1]) for c in self.checks)
                and _records(self.allocations, Allocation)
                and all(_records(x, WipeSpan) for x in (
                    self.round_wipe, self.episode_wipe, self.zero_verify))
                and type(self.policy) is AlgebraicExposurePolicy
                and type(self.cost_profile) is SiliconCostProfile
                and type(self.verified) is bool and type(self.witness_digest) is str,
                "invalid algebraic exposure certificate")


def algebraic_certificate_digest(cert: AlgebraicExposureCertificate) -> str:
    """Encode integer masks in hex so long contexts avoid decimal conversion limits."""
    def encode(value):
        if type(value) is int:
            return hex(value).encode("ascii")
        if type(value) is tuple:
            return tuple(map(encode, value))
        return value

    rewrites = tuple((w.rule_id, w.before_ops, w.after_ops, w.operand, encode(w.dimensions),
                      w.fidelity, w.envelope, w.slot, w.capacity, w.cost_gate) for w in cert.rewrites)
    payload = (rewrites, encode(cert.checks), cert.allocations, cert.round_wipe,
               cert.episode_wipe, cert.zero_verify, cert.policy, cert.cost_profile)
    return sha256(repr(payload).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class GeneratorBank:
    messages: tuple[OpNode, ...]
    rows: int
    width: int
    stable: bool = True
    ordered: bool = True
    required_materializations: tuple[str, ...] = ()

    def __post_init__(self):
        require(_records(self.messages, OpNode) and _positive(self.rows) and _positive(self.width)
                and type(self.stable) is bool and type(self.ordered) is bool
                and _records(self.required_materializations, str), "invalid generator bank")


@dataclass(frozen=True, slots=True)
class ArithmeticSite:
    op: AlgebraicRuleId
    codec: str = "f32"
    observed_intermediate: bool = False
    frozen: bool = True
    frames: tuple[str, ...] = ()
    permutation: tuple[int, ...] = ()
    scale: float = 1.0
    shift: float = 0.0
    width: int = 0

    def __post_init__(self):
        require(type(self.op) is AlgebraicRuleId and _name(self.codec)
                and type(self.observed_intermediate) is bool and type(self.frozen) is bool
                and _records(self.frames, str) and _records(self.permutation, int)
                and _finite_number(self.scale) and _finite_number(self.shift)
                and _uint(self.width), "invalid arithmetic site")
