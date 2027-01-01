"""Wave 71 launch, fusion and dequantization contracts external to CoreIR."""
from array import array
from dataclasses import dataclass, fields
import re
import sys
from typing import Literal, Self

from selkie.representation_contracts import (
    CachePolicy, ContractValidationError, Q4LaunchV1, _convert, _require,
    canonical_json, digest_json, strict_loads_json,
)

LAUNCH_GEOMETRY_SCHEMA = "selkie.launch_geometry.v1"
LAUNCH_GEOMETRY_ABI_VERSION = 1
SUBBYTE_FINITE_ENDPOINT_LIMIT = 32768.0


def packed_metadata_bytes(scales, biases) -> bytes:
    """Canonical proof bytes are row-major little-endian float64 (scale, bias) pairs."""
    buf = array("d")
    for s, b in zip(scales, biases, strict=True):
        buf.append(float(s))
        buf.append(float(b))
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


def _wire_value(field, value, *, reading):
    # Wave 69 integers are unsigned. A register delta can also be negative.
    if field.name == "delta_vgpr":
        _require(type(value) is int, "expected int for delta_vgpr")
        return value
    return _convert(field.type, value, field.name, reading=reading)


class _Companion:
    __slots__ = ()

    def __post_init__(self):
        self.to_dict()

    def to_dict(self) -> dict:
        obj = {f.name: _wire_value(f, getattr(self, f.name), reading=False)
               for f in fields(self)}
        self._validate()
        return obj

    @classmethod
    def from_dict(cls, obj: dict) -> Self:
        specs = fields(cls)
        _require(type(obj) is dict and obj.keys() == {f.name for f in specs},
                 f"expected exact fields for {cls.__name__}")
        return cls(**{f.name: _wire_value(f, obj[f.name], reading=True) for f in specs})

    def canonical_digest(self) -> str:
        return digest_json(self.to_dict())


def _provenance(value):
    _require(re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", value), "invalid provenance_digest")


@dataclass(frozen=True, slots=True)
class ChipletTopology(_Companion):
    n_cache_domains: int
    domain_l2_bytes: int
    slc_bytes: int
    wg_dispatch_chunk: int = 1
    supports_domain_swizzle: bool = False

    def _validate(self):
        _require(min(self.n_cache_domains, self.domain_l2_bytes, self.wg_dispatch_chunk) >= 1,
                 "expected positive domain count, L2 capacity and dispatch chunk")
        _require(not self.supports_domain_swizzle or self.n_cache_domains >= 2,
                 "domain swizzle requires multiple cache domains")


def xcd_swizzle_index(wg_id: int, grid_size: int, topology: ChipletTopology) -> int:
    """Compact round-robin dispatch chunks into contiguous per-domain runs."""
    _require(type(wg_id) is int and type(grid_size) is int and 0 <= wg_id < grid_size,
             "workgroup outside grid")
    _require(isinstance(topology, ChipletTopology), "invalid topology")
    if not topology.supports_domain_swizzle or topology.n_cache_domains == 1:
        return wg_id
    chunk = topology.wg_dispatch_chunk
    stride = chunk * topology.n_cache_domains
    rounds, tail = divmod(grid_size, stride)
    round_id, within_round = divmod(wg_id, stride)
    domain, lane = divmod(within_round, chunk)
    # Earlier domains own full chunks plus their share of the partial round.
    start = domain * rounds * chunk + min(domain * chunk, tail)
    return start + round_id * chunk + lane


@dataclass(frozen=True, slots=True, kw_only=True)
class LaunchGeometryV1(_Companion):
    schema: str = LAUNCH_GEOMETRY_SCHEMA
    abi_version: int = LAUNCH_GEOMETRY_ABI_VERSION
    op_kind: Literal["dense_gemm", "moe_grouped_gemm", "flash_decode"]
    bm: int
    bn: int
    bk: int
    split_k: int
    split_kv: int
    waves: int
    cu_fill_fraction: float
    domain_swizzle: bool
    swizzle_group: int
    cache_policy: CachePolicy
    finite_certified: bool
    provenance_digest: str
    q4_launch_key: str | None = None
    batch: int = 1
    r_intra: int = 1
    atom_kind: Literal["mfma_16x16x16", "gemv", "simt", "mma", "generic"] = "generic"
    arch: str = "generic"

    def _validate(self):
        _require(self.schema == LAUNCH_GEOMETRY_SCHEMA and
                 self.abi_version == LAUNCH_GEOMETRY_ABI_VERSION, "invalid geometry version")
        _require(min(self.bm, self.bn, self.bk, self.split_k, self.split_kv, self.waves,
                     self.swizzle_group, self.batch, self.r_intra) >= 1, "invalid geometry")
        _require(0 < self.cu_fill_fraction <= 1, "invalid cu_fill_fraction")
        _require(self.arch and self.arch == self.arch.strip(), "invalid arch")
        _provenance(self.provenance_digest)
        if self.q4_launch_key is not None:
            _require(re.fullmatch(r"[0-9a-f]{64}", self.q4_launch_key), "invalid q4_launch_key")

        mfma = self.atom_kind == "mfma_16x16x16"
        if self.op_kind == "moe_grouped_gemm" and mfma:
            _require(self.bm >= 16, "F1b: MoE MFMA requires bm >= 16")
        if self.cache_policy == CachePolicy.STREAM_CS_NT:
            _require(self.r_intra == 1, "F2: streaming loads defeat intra-kernel reuse")
            _require(not (self.arch == "gfx942" and (mfma or self.batch >= 16)),
                     "F2: streaming loads forbidden on gfx942 MFMA or batch >= 16")
        if self.op_kind == "flash_decode":
            _require(self.q4_launch_key is None, "flash_decode cannot link a Q4 launch")
            _require(self.split_k == 1, "flash_decode requires split_k == 1")
            if self.arch == "gfx942":
                _require(self.split_kv & (self.split_kv - 1) == 0,
                         "F3b: gfx942 requires power-of-two split_kv")
        else:
            _require(self.split_kv == 1, "GEMM requires split_kv == 1")
        if self.atom_kind == "gemv" and self.batch <= 4:
            _require(not self.domain_swizzle, "F3d: no domain swizzle for small-batch GEMV")

    def to_q4_launch_key_match(self, q4_launch: Q4LaunchV1) -> bool:
        moe = q4_launch.grouped or q4_launch.expert_count > 0
        return (self.q4_launch_key == q4_launch.cache_key()
                and self.bm == q4_launch.bm and self.bn == q4_launch.bn
                and self.bk == q4_launch.bk and self.split_k == q4_launch.split_k
                and self.split_kv == 1
                and self.op_kind == ("moe_grouped_gemm" if moe else "dense_gemm"))

    def validate_q4_launch_match(self, q4_launch: Q4LaunchV1) -> None:
        _require(self.to_q4_launch_key_match(q4_launch), "Q4 launch key or geometry mismatch")


def validate_launch_geometry(geom: LaunchGeometryV1, *,
                             topology: ChipletTopology | None = None) -> None:
    _require(isinstance(geom, LaunchGeometryV1), "invalid launch geometry")
    geom.to_dict()
    if topology is not None:
        _require(isinstance(topology, ChipletTopology), "invalid topology")
        topology.to_dict()
        _require(not geom.domain_swizzle or topology.supports_domain_swizzle,
                 "topology does not support domain swizzle")


@dataclass(frozen=True, slots=True, kw_only=True)
class FusionDecisionV1(_Companion):
    fusion_id: str
    order_policy: Literal["EXACT", "BOUNDED"]
    serial_drain_us: float
    alpha_drain: float
    intermediate_bytes: int
    dram_bw_gbs: float
    reg_pressure_cost_us: float
    delta_vgpr: int = 0
    uses_fp32_atomic_add: bool = False
    provenance_digest: str

    def _validate(self):
        _provenance(self.provenance_digest)
        _require(self.fusion_id.strip(), "empty fusion_id")
        _require(min(self.serial_drain_us, self.alpha_drain, self.reg_pressure_cost_us) >= 0,
                 "negative fusion cost or coefficient")
        _require(self.dram_bw_gbs > 0, "expected positive dram_bw_gbs")
        _require(self.order_policy != "EXACT" or not self.uses_fp32_atomic_add,
                 "EXACT forbids FP32 atomicAdd")

    @property
    def drain_savings_us(self) -> float:
        return self.serial_drain_us * self.alpha_drain

    @property
    def traffic_savings_us(self) -> float:
        return self.intermediate_bytes / (self.dram_bw_gbs * 1000.0)

    @property
    def gross_savings_us(self) -> float:
        return self.drain_savings_us + self.traffic_savings_us

    @property
    def net_savings_us(self) -> float:
        return self.gross_savings_us - self.reg_pressure_cost_us

    def should_fuse(self, min_margin_us: float = 0.5) -> bool:
        return self.net_savings_us > min_margin_us


def max_endpoint_magnitude(bias_f16: float, scale_f16: float, q_max: int = 15) -> float:
    bias = _convert(float, bias_f16, "bias_f16", reading=False)
    scale = _convert(float, scale_f16, "scale_f16", reading=False)
    _convert(int, q_max, "q_max", reading=False)
    return max(abs(bias), abs(bias + q_max * scale))


def _validate_limit(limit):
    _convert(float, limit, "endpoint_limit", reading=False)
    _require(0 < limit <= SUBBYTE_FINITE_ENDPOINT_LIMIT, "invalid endpoint_limit")


def is_branchless_finite_admitted(bias_f16: float, scale_f16: float, *, q_max: int = 15,
                                  limit: float = SUBBYTE_FINITE_ENDPOINT_LIMIT) -> bool:
    _validate_limit(limit)
    return max_endpoint_magnitude(bias_f16, scale_f16, q_max) <= limit


@dataclass(frozen=True, slots=True, kw_only=True)
class SubbyteDequantContractV1(_Companion):
    quant_codec: str
    bits: int = 4
    q_max: int = 15
    bias_f16: float
    scale_f16: float
    endpoint_limit: float = SUBBYTE_FINITE_ENDPOINT_LIMIT
    extraction_kind: Literal["native_cvt", "magic_bias"] = "native_cvt"
    admit_branchless_finite: bool = True
    provenance_digest: str
    arch: str = "gfx942"

    def _validate(self):
        _provenance(self.provenance_digest)
        _require(self.quant_codec.strip(), "empty quant_codec")
        _require(self.arch and self.arch == self.arch.strip(), "invalid arch")
        _require(1 <= self.bits <= 8 and self.q_max == (1 << self.bits) - 1,
                 "invalid unsigned subbyte range")
        _validate_limit(self.endpoint_limit)
        magnitude = max_endpoint_magnitude(self.bias_f16, self.scale_f16, self.q_max)
        _require(not self.admit_branchless_finite or magnitude <= self.endpoint_limit,
                 "branchless finite dequant exceeds endpoint_limit")
        _require(self.arch != "gfx942" or self.extraction_kind != "magic_bias",
                 "F3c: gfx942 requires native_cvt")
