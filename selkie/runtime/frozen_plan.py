"""Versioned serving contract. All directory offsets are absolute, little endian."""
from dataclasses import asdict, dataclass, fields, replace
from enum import IntFlag
from hashlib import sha256
import json
from struct import Struct

from .whole_chip_conc import EngineClass, WholeChipFabric

ABI_VERSION = 1
OPTIONAL_BIT = 1
_HEADER = Struct("<4sIQI32s")
_ENTRY = Struct("<4sIII")


class PlanCapabilities(IntFlag):
    TIER0_SPEC = 1 << 0
    KKT_RAGGED = 1 << 1
    WHOLE_CHIP_CONC = 1 << 2
    DIRECT_VTABLE = 1 << 3
    PREFIX_SHARED_KV = 1 << 4
    MAP162_PACK = 1 << 5
    CAUSAL_SLICE_SCHED = 1 << 6


@dataclass(frozen=True, slots=True)
class FrozenEngineSpec:
    engine_id: str
    engine_class: EngineClass
    unit_cap: int
    port_bw_gbs: float
    lat_sens_sigma: float
    req_weight_theta: float
    has_core_partitioning: bool = False
    slip_units: float = 10.
    staging_cap_bytes: int = 0


@dataclass(frozen=True, slots=True)
class FrozenKktConfig:
    max_nodes_per_stream: int = 16
    max_path_len: int = 8
    allow_branching: bool = True
    branching_factor: int = 2
    sibling_share: float = .25
    lut_bins: int = 101
    row_budgets: tuple[int, ...] = (16, 32, 64)


@dataclass(frozen=True, slots=True)
class FrozenTier0Config:
    max_tokens: int = 8192
    max_pages: int = 16
    max_page_len: int = 64
    max_vec_dim: int = 256
    idf_anchor_threshold: float = 3.5
    anchor_best_min: float = .62
    anchor_margin_min: float = .12
    prior_miss_sampled: bool = False
    vocab_size: int = 0


@dataclass(frozen=True, slots=True)
class FrozenSlaCaps:
    max_primary_stretch: float = 1.08
    ram_budget_bytes: int = 0
    accel_min_chunk_units: int = 256
    max_unsatisfied_gpu_waits: int = 1
    tick_timeout_ms: float = 30000.


def _json(value):
    return json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False).encode(value)


def _pairs(value):
    if isinstance(value, dict):
        value = value.items()
    pairs = tuple(sorted((k, v if isinstance(v, str) else _json(v)) for k, v in value))
    if any(type(k) is not str for k, _ in pairs) or len(dict(pairs)) != len(pairs):
        raise ValueError("invalid extensions")
    return pairs


@dataclass(frozen=True, slots=True)
class FrozenServingPlan:
    abi_version: int
    capabilities: PlanCapabilities
    chip_bw_gbs: float
    handoff_spatial_us: float
    handoff_timeslice_us: float
    requires_explicit_staging: bool
    primary_engine_id: str
    engines: tuple[FrozenEngineSpec, ...]
    kkt: FrozenKktConfig
    tier0: FrozenTier0Config
    sla: FrozenSlaCaps
    extensions: tuple[tuple[str, str], ...] = ()
    payload_sha256: str = ""

    def to_canonical_json(self) -> str:
        _validate(self)
        body = asdict(self)
        del body["payload_sha256"]
        body["payload_sha256"] = sha256(_json(body).encode()).hexdigest()
        return _json(body)

    def to_binary(self) -> bytes:
        core = self.to_canonical_json().encode()
        body = _ENTRY.pack(b"CORE", 0, _HEADER.size + _ENTRY.size, len(core)) + core
        return _HEADER.pack(b"SRTP", self.abi_version, self.capabilities, 1, sha256(body).digest()) + body


def _int(n, lo=0, hi=2**31-1):
    if type(n) is not int or not lo <= n <= hi:
        raise ValueError("integer outside bounds")


def _num(v, lo=0., hi=1e100):
    if type(v) not in (int, float) or not lo <= v <= hi:
        raise ValueError("number outside bounds")


def _validate(p):
    _int(p.abi_version, ABI_VERSION, ABI_VERSION)
    _int(p.capabilities.value if isinstance(p.capabilities, PlanCapabilities) else p.capabilities,
         0, 2**64-1)
    _num(p.chip_bw_gbs, 1e-100)
    _num(p.handoff_spatial_us)
    _num(p.handoff_timeslice_us)
    _int(len(p.engines), 1, 16)
    ids = set()
    for e in p.engines:
        if (type(e.engine_id) is not str or not 0 < len(e.engine_id.encode()) <= 63
                or "\0" in e.engine_id or e.engine_id in ids or type(e.has_core_partitioning) is not bool):
            raise ValueError("invalid engine")
        ids.add(e.engine_id)
        EngineClass(e.engine_class)
        _int(e.unit_cap, 1)
        _num(e.port_bw_gbs, 1e-100)
        _num(e.lat_sens_sigma)
        _num(e.req_weight_theta)
        _num(e.slip_units)
        _int(e.staging_cap_bytes, 0, 2**63-1)
    if p.primary_engine_id not in ids:
        raise ValueError("missing primary")
    k, t, s = p.kkt, p.tier0, p.sla
    if not all(type(x) is bool for x in (p.requires_explicit_staging, k.allow_branching,
                                        t.prior_miss_sampled)):
        raise ValueError("invalid switch")
    _int(k.max_nodes_per_stream, 1, 16)
    _int(k.max_path_len, 1, 8)
    _int(k.branching_factor, 1)
    _num(k.sibling_share, 0, 1)
    _int(k.lut_bins, 2, 128)
    _int(len(k.row_budgets), 1)
    for n in k.row_budgets:
        _int(n, 1)
    _int(t.max_tokens, 1, 1 << 20)
    _int(t.max_pages, 0, 256)
    _int(t.max_page_len, 1, 64)
    _int(t.max_vec_dim, 1, 4096)
    _int(t.vocab_size)
    _num(t.idf_anchor_threshold)
    _num(t.anchor_best_min, 0, 1)
    _num(t.anchor_margin_min, 0, 2)
    _num(s.max_primary_stretch, 1)
    _int(s.ram_budget_bytes, 0, 2**63-1)
    _int(s.accel_min_chunk_units)
    _int(s.max_unsatisfied_gpu_waits, 1, 1)
    _num(s.tick_timeout_ms, 1e-9, 1e12)
    _pairs(p.extensions)


def frozen_plan_from_fabric(fabric: WholeChipFabric, *, primary_engine_id=None,
                            kkt=FrozenKktConfig(), tier0=FrozenTier0Config(), sla=FrozenSlaCaps(),
                            capabilities=PlanCapabilities(15), extensions=None) -> FrozenServingPlan:
    _engine_fields = {f.name for f in fields(FrozenEngineSpec)}
    engines = tuple(FrozenEngineSpec(**{k: v for k, v in asdict(e).items() if k in _engine_fields})
                    for e in fabric.engines)
    p = FrozenServingPlan(ABI_VERSION, capabilities, fabric.chip_bw_gbs, fabric.handoff_spatial_us,
                          fabric.handoff_timeslice_us, fabric.requires_explicit_staging,
                          engines[0].engine_id if primary_engine_id is None else primary_engine_id,
                          engines, kkt, tier0, sla, _pairs(extensions or ()))
    return replace(p, payload_sha256=json.loads(p.to_canonical_json())["payload_sha256"])


def _core(data):
    if len(data) < _HEADER.size:
        raise ValueError("short header")
    magic, version, caps, n, digest = _HEADER.unpack_from(data)
    end = _HEADER.size + n * _ENTRY.size
    if (magic != b"SRTP" or version != ABI_VERSION or end > len(data)
            or sha256(data[_HEADER.size:]).digest() != digest):
        raise ValueError("invalid binary header or digest")
    core = None
    ranges = []
    for tag, flags, start, size in _ENTRY.iter_unpack(data[_HEADER.size:end]):
        ranges.append((start, start + size))
        if tag == b"CORE":
            if core is not None or flags:
                raise ValueError("invalid core")
            core = data[start:start+size]
        elif not flags & OPTIONAL_BIT:
            raise ValueError("required section unknown")
    for start, stop in sorted(ranges):
        if start != end or stop > len(data):
            raise ValueError("bad section range")
        end = stop
    if not core or end != len(data):
        raise ValueError("incomplete directory")
    return core.decode(), caps


def _unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate key")
    return dict(items)


def verify_and_load_frozen_plan(data: bytes | str) -> FrozenServingPlan:
    try:
        raw, caps = _core(data) if isinstance(data, bytes) else (data, None)
        body = json.loads(raw, object_pairs_hook=_unique)
        digest = body.pop("payload_sha256")
        if sha256(_json(body).encode()).hexdigest() != digest:
            raise ValueError("bad payload digest")
        body.pop("extras", None)
        if caps is not None and caps != body["capabilities"]:
            raise ValueError("inconsistent capabilities")
        _int(body["capabilities"], 0, 2**64-1)
        body["capabilities"] = PlanCapabilities(body["capabilities"])
        body["extensions"] = _pairs(body.get("extensions", ()))
        body["engines"] = tuple(FrozenEngineSpec(**dict(e, engine_class=EngineClass(e["engine_class"])))
                                for e in body["engines"])
        k = body["kkt"]
        k["row_budgets"] = tuple(k["row_budgets"])
        body.update(kkt=FrozenKktConfig(**k), tier0=FrozenTier0Config(**body["tier0"]),
                    sla=FrozenSlaCaps(**body["sla"]))
        p = FrozenServingPlan(**body, payload_sha256=digest)
        _validate(p)
        return p
    except (TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid plan") from exc
