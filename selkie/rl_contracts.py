"""Closed, stdlib-only wire contracts for offline rollouts and compiled weights."""

from dataclasses import dataclass, fields
import hashlib
import json
import math
import re
import struct
import sys
from types import UnionType
from typing import Literal, get_args, get_origin


ROLLOUT_SCHEMA = "selkie.rollout.v1"
COMPILED_BUNDLE_SCHEMA = "selkie.compiled_bundle.v1"
COLD_MOE_SCHEMA = "selkie.cold_moe.v1"
SANDBOX_ATTESTATION_V1 = "ephemeral_ram_passive_logits_v1"
ROLLOUT_HEADER_BYTES = 4096
ROLLOUT_RECORD_BYTES = 64
BPB_PER_NAT = 0.37270415
FP16_ENDPOINT_MAX = 32768.0
FLAG_DETERMINISTIC = 1
FLAG_EOS = 2
FLAG_DFA_ACTIVE = 4
KNOWN_FLAGS_MASK = FLAG_DETERMINISTIC | FLAG_EOS | FLAG_DFA_ACTIVE
SUPPORTED_TERMINAL_STATUSES = ("length", "eos")
SUPPORTED_BUNDLE_CODECS = (
    "dense",
    "q3_g64_row_slab",
    "q4_g64_row_slab",
    "q3_g64_bitplanar",
    "q4_g64_packed",
)
_DTYPE_SIZES = {
    "|b1": 1, "|i1": 1, "|u1": 1,
    "<i2": 2, ">i2": 2, "<u2": 2, ">u2": 2, "<f2": 2, ">f2": 2,
    "<i4": 4, ">i4": 4, "<u4": 4, ">u4": 4, "<f4": 4, ">f4": 4,
    "<i8": 8, ">i8": 8, "<u8": 8, ">u8": 8, "<f8": 8, ">f8": 8,
    "<c8": 8, ">c8": 8, "<c16": 16, ">c16": 16,
}


class ContractValidationError(ValueError):
    """Malformed or inconsistent v1 data."""


def _require(ok, message):
    if not ok:
        raise ContractValidationError(message)


def canonical_json(value) -> str:
    """Serialize compact, sorted, ASCII JSON with finite numbers only."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ContractValidationError(str(exc)) from exc


def digest_json(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("ascii")).hexdigest()


def _finite(value):
    _require(type(value) in (int, float), "expected a number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ContractValidationError("numeric overflow") from exc
    _require(math.isfinite(value), "nonfinite number")
    return value


def strict_loads_json(text):
    """Reject duplicate keys, non-standard constants and overflowing exponents."""
    def unique(pairs):
        result = {}
        for name, value in pairs:
            _require(name not in result, f"duplicate key {name}")
            result[name] = value
        return result

    def number(token):
        return _finite(float(token))

    try:
        return json.loads(text, object_pairs_hook=unique, parse_float=number, parse_constant=number)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ContractValidationError(str(exc)) from exc


def _convert(kind, value, reading=False):
    """Check native fields, or reconstruct immutable tuples and records from JSON."""
    args = get_args(kind)
    origin = get_origin(kind)
    if origin is UnionType:
        return None if value is None else _convert(args[0], value, reading)
    if origin is Literal:
        _require(type(value) is type(args[0]) and value in args, "invalid literal")
    elif origin is tuple:
        _require(type(value) is (list if reading else tuple), "invalid array")
        if args[-1] is Ellipsis:
            return tuple(_convert(args[0], x, reading) for x in value)
        _require(len(value) == len(args), "wrong tuple length")
        return tuple(_convert(t, x, reading) for t, x in zip(args, value))
    elif kind is float:
        return _finite(value)
    elif reading and issubclass(kind, _Record):
        return kind.from_dict(value)
    else:
        _require(type(value) is kind, f"expected {kind.__name__}")
        if kind is int:
            _require(0 <= value < 2**64, "out of unsigned 64-bit range")
        if kind is str:
            _require(value.strip() == value and "\x00" not in value, "invalid string")
    return value


def _wire(value):
    if isinstance(value, _Record):
        return value.to_dict()
    if type(value) is tuple:
        return [_wire(x) for x in value]
    return value


class _Record:
    __slots__ = ()

    def __post_init__(self):
        for f in fields(self):
            object.__setattr__(self, f.name, _convert(f.type, getattr(self, f.name)))
        self._validate()

    def to_dict(self):
        return {f.name: _wire(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data):
        _require(type(data) is dict and data.keys() == {f.name for f in fields(cls)},
                 f"missing or unexpected fields for {cls.__name__}")
        return cls(**{f.name: _convert(f.type, data[f.name], True) for f in fields(cls)})

    def canonical_digest(self):
        return digest_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class RolloutKernelReceipt(_Record):
    """Execution identity shared by serving and independent teacher-forced replay."""

    plan_digest: str
    choice_digest: str
    launch_digests: tuple[str, ...]
    weights_snapshot_digest: str
    sampler_digest: str
    schema: str = ROLLOUT_SCHEMA
    exactness: str = "bit_exact"
    max_error_bound: float = 0.0
    split_k: int = 1
    attn_reduction_spec: str = "fp32_page128"
    dfa_digest: str = ""
    sandbox_attestation: str = SANDBOX_ATTESTATION_V1

    def _validate(self):
        _require(self.schema == ROLLOUT_SCHEMA and self.sandbox_attestation == SANDBOX_ATTESTATION_V1,
                 "invalid rollout schema or attestation")
        _require(self.exactness == "bit_exact" and self.max_error_bound == 0,
                 "rollout must be bit exact")
        _require(self.split_k == 1 and self.attn_reduction_spec == "fp32_page128",
                 "invalid reduction geometry")
        _require(self.launch_digests and all((self.plan_digest, self.choice_digest,
                                             self.weights_snapshot_digest, self.sampler_digest,
                                             *self.launch_digests)), "missing execution identity")


_TOKEN = struct.Struct("<QIIIIQffffIIII")
_F32 = struct.Struct("<f")
_POS_ZERO_F32 = _F32.pack(0.0)
_LPS = ("lp_raw", "lp_temp", "lp_dfa_legal", "lp_behavior")


@dataclass(frozen=True, slots=True)
class RolloutTokenRecord(_Record):
    """One draw. Normalize probabilities to the wire precision on construction."""

    seq_id: int
    branch_id: int
    position: int
    token_id: int
    flags: int
    rng_counter: int
    lp_raw: float
    lp_temp: float
    lp_dfa_legal: float
    lp_behavior: float
    dfa_state_before: int
    dfa_state_after: int
    support_index: int
    step_index: int

    def _validate(self):
        _require(max(self.branch_id, self.position, self.token_id, self.flags, self.dfa_state_before,
                     self.dfa_state_after, self.support_index, self.step_index) < 2**32, "u32 overflow")
        _require((self.flags & ~KNOWN_FLAGS_MASK) == 0, "unknown token flags")
        for name in _LPS:
            value = getattr(self, name)
            _require(-3.4028234663852886e38 <= value <= 0, "invalid FP32 log probability")
            packed = _F32.pack(value)
            object.__setattr__(self, name, _F32.unpack(packed)[0])
        if self.flags & FLAG_DETERMINISTIC:
            _require(_F32.pack(self.lp_behavior) == _POS_ZERO_F32,
                     "deterministic draw must have exact +0.0 behavior log probability")
        if not (self.flags & FLAG_DFA_ACTIVE):
            _require(self.dfa_state_before == 0 and self.dfa_state_after == 0,
                     "non-DFA record must have zero DFA states")

    def pack(self) -> bytes:
        return _TOKEN.pack(*self.to_dict().values())

    @classmethod
    def unpack(cls, data):
        _require(len(data) == ROLLOUT_RECORD_BYTES, "invalid record length")
        return cls(*_TOKEN.unpack(data))


@dataclass(frozen=True, slots=True)
class RolloutSequenceEntry(_Record):
    """A prompt and a contiguous range of records, in token units."""

    seq_id: int
    branch_id: int
    parent_branch_id: int | None
    prompt_tokens: tuple[int, ...]
    token_offset: int
    token_count: int
    terminal_status: str
    seed: int
    temperature: float
    top_k: int
    top_p: float
    wipe_verified: bool
    max_new_tokens: int = 1
    eos_token_id: int | None = None
    selection_score: float | None = None

    def _validate(self):
        _require(bool(self.prompt_tokens), "empty prompt")
        _require(max(self.branch_id, self.parent_branch_id or 0, self.eos_token_id or 0,
                     *self.prompt_tokens) < 2**32, "u32 overflow")
        _require(self.terminal_status in SUPPORTED_TERMINAL_STATUSES, "unsupported terminal status")
        _require(self.wipe_verified, "unsealed episode")
        _require(self.max_new_tokens >= 1 and 1 <= self.token_count <= self.max_new_tokens,
                 "invalid sequence token count or budget")
        if self.terminal_status == "length":
            _require(self.token_count == self.max_new_tokens, "truncated length-terminated sequence")
        elif self.terminal_status == "eos":
            _require(self.eos_token_id is not None, "eos termination requires eos_token_id")
        _require(self.temperature >= 0 and 0 < self.top_p <= 1, "invalid sampler parameters")


@dataclass(frozen=True, slots=True)
class RolloutArtifact(_Record):
    receipt: RolloutKernelReceipt
    sequences: tuple[RolloutSequenceEntry, ...]
    records: tuple[RolloutTokenRecord, ...]
    support_hashes: tuple[str, ...] = ()

    def _validate(self):
        seen = set()
        offset = 0
        _require(all(re.fullmatch("[a-f0-9]{64}", h) for h in self.support_hashes),
                 "invalid support hash")
        has_dfa_record = False
        for seq in self.sequences:
            key = seq.seq_id, seq.branch_id
            _require(key not in seen and seq.token_offset == offset, "invalid sequence directory")
            seen.add(key)
            end = offset + seq.token_count
            _require(end <= len(self.records), "sequence overruns records")
            base_pos = len(seq.prompt_tokens)
            block = self.records[offset:end]
            for i, r in enumerate(block):
                _require((r.seq_id, r.branch_id) == key
                         and r.position == base_pos + i
                         and r.step_index == i
                         and r.rng_counter == i, "inconsistent token order")
                # Index zero denotes implicit full support when the table is absent.
                _require(r.support_index < max(1, len(self.support_hashes)), "invalid support index")
                if r.flags & FLAG_DFA_ACTIVE:
                    has_dfa_record = True
                    _require(bool(self.receipt.dfa_digest), "DFA record missing receipt dfa_digest")
                is_last = i == len(block) - 1
                is_eos_flag = bool(r.flags & FLAG_EOS)
                if seq.terminal_status == "eos":
                    if is_last:
                        _require(is_eos_flag and r.token_id == seq.eos_token_id,
                                 "eos sequence must end on eos_token_id with FLAG_EOS")
                    else:
                        _require(not is_eos_flag and r.token_id != seq.eos_token_id,
                                 "premature eos in sequence")
                else:
                    _require(not is_eos_flag and (seq.eos_token_id is None or r.token_id != seq.eos_token_id),
                             "length sequence cannot contain eos")
            offset = end
        _require(offset == len(self.records), "unowned records")
        if self.receipt.dfa_digest and self.records:
            _require(has_dfa_record, "receipt dfa_digest requires DFA-active records")


# Eleven u64 fields hold the total, counts and four contiguous offset/length pairs.
_HEADER = struct.Struct("<8sHHI11Q32s")
_MAGIC = (b"SLKRL001", 1, 0, 0x01020304)


def encode_rollout_v1(artifact: RolloutArtifact) -> bytes:
    """Seal the canonical directory, fixed-stride records and support table."""
    sections = (canonical_json(artifact.receipt.to_dict()).encode(),
                canonical_json(_wire(artifact.sequences)).encode(),
                b"".join(r.pack() for r in artifact.records),
                canonical_json(artifact.support_hashes).encode())
    cursor = ROLLOUT_HEADER_BYTES
    bounds = []
    for section in sections:
        bounds.extend((cursor, len(section)))
        cursor += len(section)
    payload = b"".join(sections)
    prefix = _HEADER.pack(*_MAGIC, cursor, len(artifact.sequences), len(artifact.records),
                          *bounds, hashlib.sha256(payload).digest())
    return (prefix + hashlib.sha256(prefix).digest()).ljust(ROLLOUT_HEADER_BYTES, b"\0") + payload


def decode_rollout_v1(data: bytes) -> RolloutArtifact:
    """Validate both hashes and all section boundaries before interpreting payloads."""
    _require(len(data) >= ROLLOUT_HEADER_BYTES, "short rollout")
    head = _HEADER.unpack_from(data)
    _require(head[:4] == _MAGIC and head[4] == len(data), "invalid rollout header")
    size = _HEADER.size
    _require(data[size:size+32] == hashlib.sha256(data[:size]).digest()
             and not any(data[size+32:ROLLOUT_HEADER_BYTES]), "invalid header hash or padding")
    cursor = ROLLOUT_HEADER_BYTES
    _require(hashlib.sha256(memoryview(data)[cursor:]).digest() == head[-1], "payload hash mismatch")
    sections = []
    for start, length in zip(head[7:15:2], head[8:15:2]):
        _require(start == cursor and length <= len(data) - start, "invalid section bounds")
        cursor += length
        sections.append(data[start:cursor])
    receipt, directory, records, supports = sections
    _require(cursor == len(data) and len(records) == head[6] * ROLLOUT_RECORD_BYTES,
             "incorrect payload length")
    entries, hashes = strict_loads_json(directory), strict_loads_json(supports)
    _require(type(entries) is list and len(entries) == head[5] and type(hashes) is list,
             "invalid directory or support table")
    return RolloutArtifact(RolloutKernelReceipt.from_dict(strict_loads_json(receipt)),
                           tuple(RolloutSequenceEntry.from_dict(s) for s in entries),
                           tuple(RolloutTokenRecord(*r) for r in _TOKEN.iter_unpack(records)),
                           tuple(hashes))


@dataclass(frozen=True, slots=True)
class ReplayDriftReport:
    receipt_match: bool
    token_id_mismatches: int
    raw_bit_mismatches: int
    temp_bit_mismatches: int
    dfa_bit_mismatches: int
    behavior_bit_mismatches: int
    token_max_abs_r_minus_1: float
    token_ppo_clip_frac: float
    mean_abs_log_ratio_mbpb: float
    seq_geomean_max_abs_r_minus_1: float
    seq_geomean_clip_frac: float
    traj_sum_max_abs_r_minus_1: float
    traj_sum_clip_frac: float
    zero_drift_ok: bool
    sequence_mismatches: int
    support_mismatches: int


def _ratios(deltas, clip_eps):
    differences = [abs(math.expm1(min(d, math.log(sys.float_info.max)))) for d in deltas]
    return max(differences, default=0.), sum(d > clip_eps for d in differences) / max(1, len(differences))


def _resolved_support(artifact: RolloutArtifact, rec: RolloutTokenRecord) -> str | None:
    if not artifact.support_hashes:
        return None
    return artifact.support_hashes[rec.support_index]


def verify_rollout_replay_zero_drift(serve: RolloutArtifact, replay: RolloutArtifact, *,
                                     clip_eps: float = 0.2, strict: bool = False,
                                     full_support_hash: str | None = None) -> ReplayDriftReport:
    """Compare FP32 bits separately from token, geometric and trajectory ratios."""
    _require(_finite(clip_eps) >= 0, "negative clip epsilon")
    match = serve.receipt.canonical_digest() == replay.receipt.canonical_digest()
    sequences = abs(len(serve.sequences) - len(replay.sequences))
    sequences += sum(a != b for a, b in zip(serve.sequences, replay.sequences))
    tokens = abs(len(serve.records) - len(replay.records))
    support = 0
    mismatches = [0] * 4
    deltas = []
    for a, b in zip(serve.records, replay.records):
        tokens += (a.seq_id, a.branch_id, a.position, a.token_id, a.step_index) != (
            b.seq_id, b.branch_id, b.position, b.token_id, b.step_index)
        sa = _resolved_support(serve, a)
        sb = _resolved_support(replay, b)
        if sa is None and full_support_hash is not None:
            sa = full_support_hash
        if sb is None and full_support_hash is not None:
            sb = full_support_hash
        support += (a.flags, a.rng_counter, a.dfa_state_before, a.dfa_state_after, sa) != (
            b.flags, b.rng_counter, b.dfa_state_before, b.dfa_state_after, sb)
        for i, name in enumerate(_LPS):
            mismatches[i] += _F32.pack(getattr(a, name)) != _F32.pack(getattr(b, name))
        deltas.append(b.lp_behavior - a.lp_behavior)
    means, totals = [], []
    for seq in serve.sequences:
        block = deltas[seq.token_offset:seq.token_offset + seq.token_count]
        if block:
            totals.append(math.fsum(block))
            means.append(totals[-1] / len(block))
    per_token = _ratios(deltas, clip_eps)
    geo, traj = _ratios(means, clip_eps), _ratios(totals, clip_eps)
    mbpb = BPB_PER_NAT * 1000 * math.fsum(map(abs, deltas)) / max(1, len(deltas))
    ok = (match and bool(serve.records) and bool(replay.records)
          and not any((sequences, tokens, support, *mismatches, *per_token, *geo, *traj)))
    report = ReplayDriftReport(match, tokens, *mismatches, *per_token, mbpb, *geo, *traj,
                               ok, sequences, support)
    if strict and not ok:
        raise ContractValidationError(f"rollout drift: {report}")
    return report


def verify_fp16_endpoint_certificate(b0_min: float, b0_max: float, s_max: float, q_max: int) -> float:
    """Bound every affine dequantization endpoint with the stored scale and bias."""
    lo, hi, scale = map(_finite, (b0_min, b0_max, s_max))
    _require(lo <= hi and scale >= 0 and type(q_max) is int and q_max > 0, "invalid affine range")
    span = _finite(q_max) * scale
    endpoint = max(abs(lo), abs(hi), abs(lo + span), abs(hi + span))
    _require(endpoint <= FP16_ENDPOINT_MAX, "unsafe FP16 endpoint")
    return endpoint


@dataclass(frozen=True, slots=True)
class FisherRowSlabSpec(_Record):
    total_rows: int
    protected_rows: int
    cols: int
    bits: Literal[3, 4] = 3
    rotation_kind: Literal["none", "fwht_b64"] = "fwht_b64"
    b0_min: float = 0.
    b0_max: float = 0.
    s_max: float = 0.
    align_multiple: int = 64
    group_size: int = 64
    protected_dtype: Literal["bf16", "fp16"] = "bf16"

    @property
    def q_max(self):
        return (1 << self.bits) - 1

    def _validate(self):
        _require(self.align_multiple == self.group_size == 64 and self.total_rows > 0
                 and self.cols > 0 and self.protected_rows <= self.total_rows
                 and not (self.total_rows % 64 or self.protected_rows % 64 or self.cols % 64),
                 "invalid slab geometry")
        verify_fp16_endpoint_certificate(self.b0_min, self.b0_max, self.s_max, self.q_max)

    def protected_fraction(self):
        return self.protected_rows / self.total_rows

    def payload_bytes(self):
        groups = (self.total_rows - self.protected_rows) * (self.cols // 64)
        return self.protected_rows * self.cols * 2 + groups * (8 * self.bits + 4)

    def effective_bpw(self):
        return self.payload_bytes() * 8 / (self.total_rows * self.cols)


@dataclass(frozen=True, slots=True)
class BundleTensorEntry(_Record):
    name: str
    rel_path: str
    logical_shape: tuple[int, ...]
    physical_shape: tuple[int, ...]
    codec: str
    dtype: str
    byte_length: int
    sha256: str
    slab_spec: FisherRowSlabSpec | None = None

    def _validate(self):
        _require(self.name and self.codec in SUPPORTED_BUNDLE_CODECS and self.dtype in _DTYPE_SIZES
                 and self.logical_shape and self.physical_shape
                 and self.byte_length and all(self.logical_shape + self.physical_shape),
                 "invalid tensor metadata or unsupported codec")
        expected_phys_bytes = math.prod(self.physical_shape) * _DTYPE_SIZES[self.dtype]
        _require(expected_phys_bytes == self.byte_length, "physical shape/dtype byte_length mismatch")
        if self.codec in ("q3_g64_row_slab", "q4_g64_row_slab"):
            expected_bits = 3 if self.codec == "q3_g64_row_slab" else 4
            _require(self.slab_spec is not None and self.slab_spec.bits == expected_bits,
                     "row slab codec requires matching FisherRowSlabSpec")
            _require(self.logical_shape == (self.slab_spec.total_rows, self.slab_spec.cols),
                     "slab logical_shape mismatch")
            _require(self.byte_length == self.slab_spec.payload_bytes(),
                     "slab payload byte_length mismatch")
        else:
            _require(self.slab_spec is None, "non-slab codec cannot carry slab_spec")
            if self.codec == "dense":
                _require(self.logical_shape == self.physical_shape,
                         "dense tensor must have matching logical and physical shapes")
            elif self.codec in ("q3_g64_bitplanar", "q4_g64_packed"):
                bits = 3 if self.codec == "q3_g64_bitplanar" else 4
                _require(len(self.logical_shape) >= 1 and self.logical_shape[-1] % 64 == 0,
                         "quantized codec requires cols multiple of 64")
                groups = math.prod(self.logical_shape[:-1]) * (self.logical_shape[-1] // 64)
                _require(self.byte_length == groups * (8 * bits + 4),
                         "quantized codec payload byte_length mismatch")
        _require(re.fullmatch("[0-9a-f]{64}", self.sha256), "invalid tensor SHA-256")
        _require("\\" not in self.rel_path and ":" not in self.rel_path
                 and all(s not in ("", ".", "..") for s in self.rel_path.split("/")),
                 "unsafe tensor path")


@dataclass(frozen=True, slots=True)
class CompiledBundleV1(_Record):
    bundle_id: str
    model_digest: str
    tokenizer_digest: str
    plan_digest: str
    launch_geometry_digest: str
    tensors: tuple[BundleTensorEntry, ...]
    metadata: tuple[tuple[str, str], ...] = ()
    schema: str = COMPILED_BUNDLE_SCHEMA
    sandbox_attestation: str = SANDBOX_ATTESTATION_V1
    read_only: bool = True

    def _validate(self):
        _require(self.schema == COMPILED_BUNDLE_SCHEMA and self.read_only
                 and self.sandbox_attestation == SANDBOX_ATTESTATION_V1, "invalid bundle seal")
        _require(all((self.bundle_id, self.model_digest, self.tokenizer_digest, self.plan_digest,
                      self.launch_geometry_digest, self.tensors)), "incomplete bundle")
        for key in ("name", "rel_path"):
            _require(len({getattr(t, key) for t in self.tensors}) == len(self.tensors),
                     f"duplicate tensor {key}")
        _require(len(dict(self.metadata)) == len(self.metadata), "duplicate metadata key")


@dataclass(frozen=True, slots=True)
class ColdMoETierSpec(_Record):
    schema: str = COLD_MOE_SCHEMA
    total_experts_per_layer: int = 128
    hot_experts_per_layer: int = 64
    session_lru_slots_per_layer: int = 12
    wipe_per_episode: bool = True
    cold_backing_tier: Literal["host_ram_cpu_cold", "uma_shared_ram"] = "host_ram_cpu_cold"
    quant_codec: Literal["q4_g128"] = "q4_g128"
    pcie_gen: Literal[4, 5] = 5
    measured_cpu_gbs: float = 0.
    ban_unconditional_ridge_prefetch: bool = True
    ban_cold_dropping: bool = True
    expert_bytes: int = 2_433_024

    def _validate(self):
        _require(self.schema == COLD_MOE_SCHEMA and self.wipe_per_episode
                 and self.ban_cold_dropping and self.ban_unconditional_ridge_prefetch,
                 "unsafe cold MoE policy")
        _require(self.total_experts_per_layer > 0 and self.expert_bytes > 0
                 and self.hot_experts_per_layer + self.session_lru_slots_per_layer
                 <= self.total_experts_per_layer and self.measured_cpu_gbs >= 0, "invalid MoE geometry")

    def min_cpu_gbs_threshold(self) -> float:
        return 50. if self.pcie_gen == 5 else 23.

    def cpu_cold_admitted(self) -> bool:
        return self.cold_backing_tier == "uma_shared_ram" or self.measured_cpu_gbs >= self.min_cpu_gbs_threshold()

    def execution_mode(self) -> str:
        if self.cold_backing_tier == "uma_shared_ram":
            return "uma_gpu_direct"
        return "host_ram_cpu_cold" if self.cpu_cold_admitted() else "pinned_dma_fallback"
