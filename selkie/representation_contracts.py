"""Wave 69 external realization plans, post-admission telemetry and tape ABI.

These records never participate in CoreIR or stock profile hashing. Validation
runs at wire boundaries and through the public validators. Graph equivalence,
binding verification and admission remain responsibilities of the caller.
"""
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, fields
from enum import IntEnum, StrEnum, auto
import hashlib
import json
import math
import struct
from types import UnionType
from typing import Any, Literal, Protocol, Self, get_args, get_origin, runtime_checkable

REPRESENTATION_SCHEMA = "selkie.representation.v1"
TRANSLATION_SIDECAR_SCHEMA = "selkie.translation.v1"
Q4_LAUNCH_SCHEMA = "selkie.q4_launch.v1"
TAPE_ABI_VERSION = 1
TAPE_MAX_OPS = 64
TAPE_OP_BYTES = 64
TAPE_MAX_BYTES = 4096
PROBE_MAX_BUDGET_MS = 49.0
SJ_GATHER_MAX_L1I_FRACTION = 0.5
FNV1A_64_OFFSET_BASIS = 14695981039346656037
FNV1A_64_PRIME = 1099511628211


class ContractValidationError(ValueError):
    """Invalid wire data or inconsistent contract fields."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractValidationError(message)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("ascii")).hexdigest()


def strict_loads_json(text: str) -> Any:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, f"duplicate key {key!r}")
            result[key] = value
        return result

    def finite(token):
        number = float(token)
        _require(math.isfinite(number), f"nonfinite number {token}")
        return number

    return json.loads(text, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def _convert(kind, value, name, *, reading):
    """Closed v1 field grammar. Only nullable unions and typed tuples occur."""
    origin = get_origin(kind)
    args = get_args(kind)
    if origin is UnionType:
        if value is None:
            return None
        return _convert(args[0], value, name, reading=reading)
    if origin is Literal:
        _require(value in args and type(value) is type(args[0]), f"invalid {name}")
    elif origin is tuple:
        _require(type(value) is (list if reading else tuple), f"expected array for {name}")
        if args[-1] is Ellipsis:
            args = (args[0],) * len(value)
        _require(len(args) == len(value), f"wrong length for {name}")
        return (tuple if reading else list)(
            _convert(t, v, name, reading=reading) for t, v in zip(args, value)
        )
    elif issubclass(kind, _Record):
        if reading:
            return kind.from_dict(value)
        _require(type(value) is kind, f"expected {kind.__name__} for {name}")
        return value.to_dict()
    elif issubclass(kind, StrEnum):
        if reading:
            _require(type(value) is str and value in kind.__members__, f"invalid {name}")
            return kind[value]
        _require(type(value) is kind, f"invalid {name}")
        return value.name
    elif kind is float:
        _require(type(value) in (float, int), f"expected number for {name}")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ContractValidationError(f"overflow in {name}") from exc
        _require(math.isfinite(value), f"nonfinite {name}")
    elif kind is int:
        if name == "code" and isinstance(value, TapeOpcode):
            value = int(value)
        _require(type(value) is int, f"expected int for {name}")
        _require(0 <= value < 2**64, f"out of range {name}")
        return int(value)
    else:
        _require(type(value) is kind, f"invalid {name}")
    return value


class _Record:
    __slots__ = ()

    def _validate(self) -> None:
        pass

    def to_dict(self) -> dict[str, Any]:
        obj = {f.name: _convert(f.type, getattr(self, f.name), f.name, reading=False)
               for f in fields(self)}
        self._validate()
        return obj

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> Self:
        _require(type(obj) is dict, f"expected object for {cls.__name__}")
        specs = {f.name: f.type for f in fields(cls)}
        _require(obj.keys() == specs.keys(), f"missing or unknown fields in {cls.__name__}")
        record = cls(**{k: _convert(t, obj[k], k, reading=True) for k, t in specs.items()})
        record._validate()
        return record

    def canonical_digest(self) -> str:
        return digest_json(self.to_dict())


class BindingTime(StrEnum):
    DYN_TENSOR = auto()
    CONST_TAPE = auto()
    STENCIL_IMM = auto()


class ControlCarrier(StrEnum):
    HOST_LOOP = auto()
    COND_GRAPH = auto()
    CTA_TAPE_GLOBAL = auto()
    CTA_TAPE_CONST = auto()
    COOP_TAPE = auto()


class MapRealization(StrEnum):
    ALU_EXACT = auto()
    ALU_POLY = auto()
    INREG_LUT = auto()
    MEM_TABLE = auto()


class StorageLayout(StrEnum):
    NATIVE = auto()
    SLAB = auto()
    PAGED_KV = auto()


class CachePolicy(StrEnum):
    DEFAULT = auto()
    STREAM_CS_NT = auto()
    SUPERPAGE_ARENA = auto()


def resolve_cache_policy(policy, backend):
    """Map a solver policy to a backend kernel variant, rejecting foreign hints."""
    if policy == "default":
        return "default"
    if policy == "superpage_arena":
        return "superpage_arena"
    variants = {"cuda": ("stream_cs", "stream_cs_nc"), "cpu": ("stream_nt",)}
    engine = {"cuda_cute": "cuda", "cpu_sme": "cpu", "host_cpu": "cpu"}.get(backend, backend)
    supported = variants.get(engine, ())
    if supported and policy == CachePolicy.STREAM_CS_NT:
        return supported[0]
    if policy in supported:
        return policy
    raise ValueError(f"incompatible cache policy {policy!r} for {backend}")


def valid_cta_tape(choice):
    return choice.grid_ctas == 1 and choice.cta_threads == 256 and choice.tape_bytes == TAPE_MAX_BYTES


ExactnessClass = Literal["bit_exact", "bounded_approx"]


@dataclass(frozen=True, slots=True)
class RepresentationRegime(_Record):
    learn_key_digest: str
    physical_regime_digest: str
    capability_digest: str
    graph_digest: str
    bindings_digest: str
    phase: Literal["prefill", "decode", "verify"]
    batch: int
    seq_len: int
    capacity: int
    active_m: int
    draft_m: int
    burst_k: int
    kv_codec: str
    cache_state: str
    contention_class: str
    pattern_digest: str | None = None
    expected_reuse: int | None = None

    def _validate(self):
        _require(self.batch > 0 and self.active_m > 0 and self.seq_len <= self.capacity,
                 "invalid regime dimensions")


@dataclass(frozen=True, slots=True)
class RepresentationChoice(_Record):
    binding_time: BindingTime
    control_carrier: ControlCarrier
    map_realization: MapRealization
    storage_layout: StorageLayout
    cache_policy: CachePolicy
    exactness: ExactnessClass
    max_error_bound: float
    is_canonical_baseline: bool
    kernel_key: str
    hardware_digest: str | None = None
    payload_digest: str | None = None
    code_bytes: int = 0
    tape_bytes: int = 0
    table_bytes: int = 0
    workspace_bytes: int = 0
    grid_ctas: int = 0
    cta_threads: int = 0

    def _validate(self):
        _require(self.max_error_bound >= 0 and
                 (self.exactness != "bit_exact" or self.max_error_bound == 0),
                 "invalid exactness/error bound")


@dataclass(frozen=True, slots=True, kw_only=True)
class RepresentationPlan(_Record):
    schema: str = REPRESENTATION_SCHEMA
    regime: RepresentationRegime
    refinement_digest: str
    backend: str
    implementation_digest: str
    choices: tuple[RepresentationChoice, ...]
    selected_index: int
    peak_device_bytes: int = 0
    peak_host_bytes: int = 0
    required_features: tuple[str, ...] = ()

    def _validate(self):
        _require(self.schema == REPRESENTATION_SCHEMA, "invalid plan schema")
        _require(self.selected_index < len(self.choices), "missing or invalid selection")
        _require(any(c.is_canonical_baseline for c in self.choices), "missing baseline")


def validate_representation_plan(plan: RepresentationPlan) -> None:
    _require(isinstance(plan, RepresentationPlan), "expected representation plan")
    plan.to_dict()


@dataclass(frozen=True, slots=True)
class PricedLowering(_Record):
    representation: RepresentationPlan
    estimated_us: float
    uncertainty_us: float
    components_us: tuple[tuple[str, float], ...]
    guardrails: tuple[tuple[str, bool], ...]
    evidence_digest: str
    executable: bool

    def _validate(self):
        _require(min(self.estimated_us, self.uncertainty_us) >= 0, "negative price or uncertainty")


@dataclass(frozen=True, slots=True, kw_only=True)
class RepresentationFit(_Record):
    schema: str = REPRESENTATION_SCHEMA
    regime_digest: str
    implementation_digest: str
    evidence_digest: str
    params: tuple[tuple[str, float], ...]
    uncertainty_us: float
    train_groups: int
    holdout_groups: int
    generation: int
    expires_ns: int
    decision: Literal["enabled", "prediction_only", "diagnostic"]

    def _validate(self):
        _require(self.schema == REPRESENTATION_SCHEMA, "invalid fit schema")
        _require(self.uncertainty_us >= 0, "negative uncertainty")
        physical = {"bw", "graphed_issue", "direct_launch", "drain"}
        _require(not any(k in physical for k, _ in self.params), "physical calibration channel")


@dataclass(frozen=True, slots=True, kw_only=True)
class Q4LaunchV1(_Record):
    schema: str = Q4_LAUNCH_SCHEMA
    abi_version: int = 1
    op: str
    kernel_key: str
    m: int
    n: int
    k: int
    bm: int
    bn: int
    bk: int
    tile_hint: int
    split_k: int
    workspace_bytes: int
    weight_layout: str
    bindings_digest: str
    quant_codec: str
    expert_count: int = 0
    grouped: bool = False

    def _validate(self):
        _require(self.schema == Q4_LAUNCH_SCHEMA and self.abi_version == 1, "invalid Q4 version")
        _require(min(self.m, self.n, self.k, self.bm, self.bn, self.bk, self.split_k) > 0,
                 "invalid Q4 geometry")

    def cache_key(self) -> str:
        return self.canonical_digest()


# Explicit native MFMA hint -> (BM, BN). K metadata groups are 64 elements.
Q4_TILES = {16: (16, 16), 32: (16, 32), 64: (64, 16), 6432: (64, 32),
             6464: (64, 64), 128: (64, 128)}
Q4_VEC_TILES = {1: (1, 8), 2: (2, 8), 4: (4, 8), 8: (8, 8)}
Q4_ALL_TILES = {**Q4_VEC_TILES, **Q4_TILES}


def moe_group_workspace_bytes(routes: int, experts: int) -> int:
    """HIP counts, offsets, route order and four-word tile descriptors, aligned to 16 bytes."""
    if type(routes) is not int or type(experts) is not int or routes < 1 or not 1 <= experts <= 128:
        raise ValueError("invalid MoE grouping shape")
    max_tiles = min(routes, experts + 1 + routes // 16)
    arrays = sum((size + 3) & ~3 for size in (experts + 1, experts + 2, routes))
    return 4 * (arrays + 4 + 4 * max_tiles)


def q4_binding_digest(op, *, variant, top=1):
    """Keep the layer and phase in the binding, independent of dispatch choice."""
    return digest_json(("gfx942", variant, op, top))


def q4_default_hint(m, n):
    if m <= 16:
        return 16 if n <= 4096 else 32
    if m >= 128 and n >= 128:
        return 128
    return 6464 if n >= 16384 else 6432 if n > 4096 else 64


def canonical_q4_launch(*, m, n, k, bindings_digest, tile_hint=0, split_k=1, expert_count=0,
                        grouped=False, weight_layout="interleaved_fp16"):
    """M counts routed rows for experts. Zero hints select the native default."""
    if weight_layout == "interleaved":
        weight_layout = "interleaved_fp16"
    if weight_layout not in ("interleaved_fp16", "row_major", "packed"):
        raise ValueError("unsupported Q4 layout")
    if (split_k not in (1, 2, 4, 8) or k % (64 * split_k) or expert_count < 0
            or split_k > 1 and (expert_count or weight_layout != "interleaved_fp16")
            or grouped and (not expert_count or weight_layout != "interleaved_fp16")):
        raise ValueError("invalid Q4 launch")
    hint = tile_hint or q4_default_hint(m, n)
    if expert_count:
        hint = (16 if n % 32 else 32) if grouped else 16
    if hint not in Q4_ALL_TILES:
        raise ValueError("invalid Q4 tile")
    bm, bn = Q4_ALL_TILES[hint]
    bk = (((512 if bn == 16 else 256) if bm == 16 else (32 if bn == 128 else 64))
          if (not expert_count or grouped) else 64)
    workspace = 4*m*n*split_k if split_k > 1 else 0
    if grouped:
        workspace = moe_group_workspace_bytes(m, expert_count)
    kernel = ("moe_bf16_grouped" if grouped else "moe_bf16_decode" if expert_count else
              "q4_g64_mfma_split" if split_k > 1 else "q4_g64_mfma_gemm")
    if hint in Q4_VEC_TILES:
        if m != bm:
            raise ValueError("vector Q4 launch requires exact row count m == bm")
        if split_k > 1 and (bm != 4 or n > 4096 or split_k not in (2, 4)):
            raise ValueError("split vector Q4 launch requires m=bm=4, n<=4096, split_k in (2, 4)")
        bk = 64
        kernel = "q4_g64_gemv_m4_split" if split_k > 1 else "q4_g64_gemv_bf16"
    launch = Q4LaunchV1(op="GroupedMoE" if expert_count else "Linear", kernel_key=kernel,
                        m=m, n=n, k=k, bm=bm, bn=bn, bk=bk, tile_hint=hint, split_k=split_k,
                        workspace_bytes=workspace, weight_layout=weight_layout,
                        bindings_digest=bindings_digest, quant_codec="q4_g64",
                        expert_count=expert_count, grouped=grouped)
    launch.to_dict()
    return launch


@dataclass(frozen=True, slots=True)
class RepresentationDemand(_Record):
    key_digest: str
    op_digest: str
    shape: tuple[int, ...]
    expected_reuse: int
    working_set_bytes: int
    code_bytes: int
    max_iters: int
    order_policy: str
    contention_class: str


@dataclass(frozen=True, slots=True)
class LayoutOffer(_Record):
    layout_id: str
    binding_digest: str
    setup_ns: int
    extra_bytes: int
    evidence_digest: str


@dataclass(frozen=True, slots=True)
class ExecOffer(_Record):
    executor_id: str
    binding_digest: str
    setup_ns: int
    execution_ns: int
    code_bytes: int
    max_iters: int
    evidence_digest: str


def _confidence(value):
    _require(value is None or 0 <= value <= 1, "invalid confidence")


@dataclass(frozen=True, slots=True)
class WalkerKnee(_Record):
    axis: Literal["mlp", "threads", "warps", "blocks"]
    mode: Literal["solo", "normal", "cs", "ldnp", "movnt"]
    stride_bytes: int
    span_bytes: int
    active_lanes: int
    levels: tuple[int, ...]
    per_chain_ns: tuple[float, ...]
    knee: int | None = None
    censored: bool = False
    cliff_detected: bool = False
    cliff_level: int | None = None
    safe_max_level: int | None = None
    capacity_walks_per_ns: float | None = None
    service_ns: float | None = None
    confidence: float | None = None

    def _validate(self):
        _confidence(self.confidence)
        _require(min(self.stride_bytes, self.span_bytes, self.active_lanes) > 0,
                 "invalid walker geometry")
        _require(self.levels and len(self.levels) == len(self.per_chain_ns)
                 and self.levels[0] > 0 and min(self.per_chain_ns) >= 0
                 and all(a < b for a, b in zip(self.levels, self.levels[1:])),
                 "invalid walker sweep")
        _require(self.knee is None or self.knee in self.levels, "unmeasured knee")
        if self.censored:
            _require(self.knee in (None, self.levels[-1]), "censored knee must be an endpoint")
        if self.capacity_walks_per_ns is not None:
            _require(self.knee is not None and not self.censored, "unconfirmed walker capacity")
        for rate in (self.capacity_walks_per_ns, self.service_ns):
            _require(rate is None or rate > 0, "invalid walker rate or service")
        if self.cliff_detected:
            _require(self.cliff_level in self.levels and self.safe_max_level in self.levels
                     and self.safe_max_level < self.cliff_level, "invalid cliff guard")
        else:
            _require(self.cliff_level is None and self.safe_max_level is None, "unexpected cliff guard")


@dataclass(frozen=True, slots=True)
class StreamProtection(_Record):
    hint: Literal["cs", "ldnp", "movnt", "hip_nt", "none"]
    direction: Literal["read", "write"]
    stride_bytes: int
    span_bytes: int
    stream_bytes: int
    solo_ns: float
    normal_ns: float
    hinted_ns: float
    normal_gbs: float
    hinted_gbs: float
    repeats: int
    delta_mad_ns: float
    overlap_ok: bool
    bw_matched: bool
    eviction_ns: float
    protection_ns: float
    floor_ns: float
    recovery_raw: float | None = None
    eta_nt: float | None = None
    backend: str = ""
    confidence: float | None = None

    def _validate(self):
        _confidence(self.confidence)
        _require(min(self.stride_bytes, self.span_bytes, self.stream_bytes, self.repeats) > 0,
                 "invalid stream geometry or repeat count")
        _require(min(self.solo_ns, self.normal_ns, self.hinted_ns, self.normal_gbs,
                     self.hinted_gbs, self.delta_mad_ns, self.floor_ns) >= 0,
                 "negative stream measurement")
        if self.eta_nt is not None:
            _require(0 <= self.eta_nt <= 1 and self.overlap_ok and self.bw_matched
                     and self.eviction_ns > self.floor_ns and self.hint != "none"
                     and not self.backend.lower().startswith("metal"), "invalid eta_nt")


@dataclass(frozen=True, slots=True, kw_only=True)
class TranslationHierarchy(_Record):
    schema: str = TRANSLATION_SIDECAR_SCHEMA
    key_digest: str
    source: Literal["live", "fixture", "unknown"] = "unknown"
    engine: Literal["cpu", "cuda", "rocm", "metal", "tpu", "unknown"] = "unknown"
    l1i_bytes: int | None = None
    l1d_bytes: int | None = None
    l2_bytes: int | None = None
    page_bytes: int | None = None
    superpage_bytes: int | None = None
    tlb_l1_entries: int | None = None
    tlb_l2_entries: int | None = None
    os_page_bytes: int | None = None
    walk_hit_ns: float | None = None
    walk_miss_ns: float | None = None
    cache_domain: str | None = None
    tlb_domain: str | None = None
    walker_domain: str | None = None
    ifetch_shares_cache: bool | None = None
    pte_shares_cache: bool | None = None
    va_preserves_superpage: bool | None = None
    supports_cuda_cs: bool | None = None
    supports_arm_ldnp: bool | None = None
    walker_knees: tuple[WalkerKnee, ...] = ()
    stream_protection: tuple[StreamProtection, ...] = ()
    probe_budget_ms: float = 0.0
    evidence_digest: str = ""
    rejected: tuple[str, ...] = ()

    @property
    def l1_tlb_reach_bytes(self) -> int | None:
        if self.page_bytes is not None and self.tlb_l1_entries is not None:
            return self.page_bytes * self.tlb_l1_entries
        return None

    @property
    def l2_tlb_reach_bytes(self) -> int | None:
        if self.page_bytes is not None and self.tlb_l2_entries is not None:
            return self.page_bytes * self.tlb_l2_entries
        return None

    def _validate(self):
        _require(self.schema == TRANSLATION_SIDECAR_SCHEMA, "invalid translation schema")
        _require(0 <= self.probe_budget_ms <= PROBE_MAX_BUDGET_MS, "invalid probe budget")
        for size in (self.page_bytes, self.superpage_bytes, self.os_page_bytes):
            _require(size is None or (size > 0 and size.bit_count() == 1), "invalid page size")
        for size in (self.l1i_bytes, self.l1d_bytes, self.l2_bytes,
                     self.tlb_l1_entries, self.tlb_l2_entries):
            _require(size is None or size > 0, "invalid cache size or TLB entries")
        for timing in (self.walk_hit_ns, self.walk_miss_ns):
            _require(timing is None or timing >= 0, "negative walk timing")
        knees = {(k.axis, k.mode, k.stride_bytes, k.span_bytes, k.active_lanes)
                 for k in self.walker_knees}
        streams = {(s.hint, s.direction, s.stride_bytes, s.span_bytes, s.stream_bytes)
                   for s in self.stream_protection}
        _require(len(knees) == len(self.walker_knees), "duplicate walker key")
        _require(len(streams) == len(self.stream_protection), "duplicate protection key")
        if self.engine == "metal":
            _require(all(s.eta_nt is None for s in self.stream_protection), "Metal eta_nt unavailable")


def validate_translation_hierarchy(hier: TranslationHierarchy) -> None:
    _require(isinstance(hier, TranslationHierarchy), "expected translation hierarchy")
    hier.to_dict()


@runtime_checkable
class TranslationProbeProvider(Protocol):
    def probe_translation(self, key_digest: str, *, deadline_ns: int,
                          cache_only: bool = False) -> TranslationHierarchy | None: ...


LayoutOffers = Callable[[RepresentationDemand, TranslationHierarchy | None], tuple[LayoutOffer, ...]]
ExecutionOffers = Callable[[RepresentationDemand, LayoutOffer], tuple[ExecOffer, ...]]
SolveRepresentation = Callable[
    [RepresentationDemand, tuple[LayoutOffer, ...], tuple[ExecOffer, ...]], RepresentationPlan
]


class TapeOpcode(IntEnum):
    NOOP = 0
    GEMV = 1
    NORM = 2
    SKIP_IF = 3
    RESCUE = 4
    BRANCH_BACK = 5
    HALT = 6
    JUMP = 7
    BR_TRUE = 8
    EXIT_IF = 9
    BARRIER = 10
    RUN = 11
    PROPOSE = 12
    VERIFY = 13
    COMMIT = 14
    REPAIR = 15


TAPE_OP_STRUCT = struct.Struct("<16I")


@dataclass(frozen=True, slots=True)
class TapeOp(_Record):
    code: int
    target: int = 0
    limit: int = 0
    pred: int = 0
    phase: int = 0
    reserved: tuple[int, ...] = (0,) * 11

    def _validate(self):
        _require(self.code in range(16), "invalid opcode")
        _require(max(self.target, self.limit, self.pred, self.phase) <= 0xFFFFFFFF,
                 "tape word exceeds uint32")
        _require(self.reserved == (0,) * 11, "invalid reserved words")


def pack_tape_op(op: TapeOp) -> bytes:
    _require(isinstance(op, TapeOp), "expected TapeOp")
    op.to_dict()
    return TAPE_OP_STRUCT.pack(op.code, op.target, op.limit, op.pred, op.phase, *op.reserved)


def unpack_tape_op(buf: bytes) -> TapeOp:
    _require(len(buf) == TAPE_OP_BYTES, "invalid tape record size")
    words = TAPE_OP_STRUCT.unpack(buf)
    op = TapeOp(*words[:5], reserved=words[5:])
    op._validate()
    return op


def pack_flat_tape(ops: Sequence[TapeOp]) -> bytes:
    _require(1 <= len(ops) <= TAPE_MAX_OPS, "invalid tape length")
    return b"".join(map(pack_tape_op, ops)).ljust(TAPE_MAX_BYTES, b"\0")


def unpack_flat_tape(buf: bytes, *, n_ops: int | None = None) -> tuple[TapeOp, ...]:
    """Without a header count, trim zero padding. Supply n_ops to retain final NOOPs."""
    _require(len(buf) == TAPE_MAX_BYTES, "invalid flat tape size")
    if n_ops is None:
        n_ops = max(1, (len(buf.rstrip(b"\0")) + TAPE_OP_BYTES - 1) // TAPE_OP_BYTES)
    _require(type(n_ops) is int and 1 <= n_ops <= TAPE_MAX_OPS, "invalid tape length")
    end = n_ops * TAPE_OP_BYTES
    _require(not any(buf[end:]), "nonzero inactive records")
    return tuple(unpack_tape_op(buf[i:i + TAPE_OP_BYTES]) for i in range(0, end, TAPE_OP_BYTES))


def validate_tape_program(ops: Sequence[TapeOp], *, max_iters: int | None = None) -> None:
    _require(1 <= len(ops) <= TAPE_MAX_OPS, "invalid program length")
    _require(max_iters is None or (type(max_iters) is int and max_iters > 0), "invalid max_iters")
    forward = {TapeOpcode.SKIP_IF, TapeOpcode.JUMP, TapeOpcode.BR_TRUE, TapeOpcode.EXIT_IF}
    halts = back_edges = 0
    for pc, op in enumerate(ops):
        _require(isinstance(op, TapeOp), "expected TapeOp")
        op.to_dict()
        if op.code == TapeOpcode.HALT:
            halts += 1
        elif op.code == TapeOpcode.BRANCH_BACK:
            back_edges += 1
            _require(back_edges == 1 and op.target <= pc, "invalid backward edge")
            _require(op.limit > 0 and (max_iters is None or op.limit <= max_iters), "invalid limit")
        elif op.code in forward:
            _require(pc < op.target < len(ops), "invalid forward target")
    _require(halts == 1, "expected one HALT")

    # Explore both outcomes of predicates, including the bounded latch.
    pending = [0]
    seen = set()
    while pending:
        pc = pending.pop()
        _require(pc < len(ops), "reachable fallthrough past tape")
        if pc in seen:
            continue
        seen.add(pc)
        op = ops[pc]
        if op.code in forward or op.code == TapeOpcode.BRANCH_BACK:
            pending.append(op.target)
        if op.code not in (TapeOpcode.HALT, TapeOpcode.JUMP):
            pending.append(pc + 1)


def fnv1a_u32_words(words: Iterable[int]) -> int:
    h = FNV1A_64_OFFSET_BASIS
    for word in words:
        h = (h ^ (word & 0xFFFFFFFF)) * FNV1A_64_PRIME & 0xFFFFFFFFFFFFFFFF
    return h


def f1b_tape_checksum(state_words: Sequence[int], iters: int, taken: int) -> int:
    return fnv1a_u32_words((*state_words, iters, taken))


ARM_MIN_REUSE_TOKENS = 160


def gather_image_bytes(count):
    _require(type(count) is int and count > 0, "invalid gather count")
    return 48 + 76 * count


@dataclass(frozen=True, slots=True)
class SjGatherPlanSpec(_Record):
    op_digest: str
    pattern_digest: str
    max_code_bytes: int
    min_reuse_tokens: int
    emitted_code_bytes: int | None = None
    require_l1i_known: bool = True
    source_blocks: int = 0
    block_bytes: int = 128
    contention_class: str = "unknown"
    fallback_id: str = "data_prefetched"
    l1i_bytes: int | None = None

    def _validate(self):
        _require(self.min_reuse_tokens >= ARM_MIN_REUSE_TOKENS and self.block_bytes > 0, "invalid reuse or block size")
        _require(self.emitted_code_bytes is None or self.emitted_code_bytes <= self.max_code_bytes,
                 "emission exceeded code budget")


def validate_sj_gather_plan_spec(spec: SjGatherPlanSpec, *, l1i_bytes: int | None = None,
                                 expected_reuse_tokens: int | None = None, cyclic_layers=1,
                                 other_code_bytes=0) -> None:
    _require(isinstance(spec, SjGatherPlanSpec), "expected gather spec")
    spec.to_dict()
    image = spec.emitted_code_bytes if spec.emitted_code_bytes is not None else spec.max_code_bytes
    _require(spec.block_bytes == 128 and image > 48 and (image-48) % 76 == 0,
             "unsupported gather image or block size")
    _require(type(cyclic_layers) is int and cyclic_layers > 0
             and type(other_code_bytes) is int and other_code_bytes >= 0, "invalid cyclic footprint")
    if spec.l1i_bytes is not None:
        l1i_bytes = spec.l1i_bytes if l1i_bytes is None else min(l1i_bytes, spec.l1i_bytes)
    _require(type(l1i_bytes) is int and 2 * (spec.max_code_bytes * cyclic_layers + other_code_bytes) <= l1i_bytes,
             "unknown or insufficient L1I")
    if expected_reuse_tokens is not None:
        _require(type(expected_reuse_tokens) is int and expected_reuse_tokens >= spec.min_reuse_tokens,
                 "insufficient reuse")
