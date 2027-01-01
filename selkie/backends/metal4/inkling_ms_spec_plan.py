"""Direct Metal 4 verification tapes. Physical streams own committed state.

A round describes an unordered forest of candidate rows. Only an explicit
commit of a validated root-to-node path may advance the corresponding stream.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, fsum, isfinite, isnan, log, prod
from operator import index
import struct
from time import perf_counter
from typing import Mapping

import numpy as np

from ...lower.execution_plan import (
    AccessMode, BarrierKind, BufferBinding, BufferEffects, BufferSlot, ByteSpan, EpochStep,
    ExecutionPlan, GridPolicy, KernelArtifactRef, LaunchNode, PartitionProof, StorageClass,
    build_execution_plan, make_rcb, verify_partition_proof,
)
from ...runtime.frozen_bma import FrozenBMAConfig, validate_single_point_temperature
from ...sim import OpSpec, SelkieSim
from ...target import M5U_REALIZED_BW_GBS, REFERENCE_TARGET_PROFILES, replace_profile_consistent
from .inkling_ms_kernels import _validate_mix_up_row_batch
from .inkling_ms_fused_epochs import small_m_epochs
from .inkling_ms_plan import (
    InklingMSConfig, _slots, _visit_table, weight_specs,
)
from .inkling_ms_spec_cascade_attn import (
    cascade_attn_launches, cascade_split_launch_specs, choose_attention_strategy,
    effective_prefix_span, small_m_strategy,
)
from .inkling_ms_spec_gemv_sk import (
    assert_nonzero_grids, generate_gemv_sk_nvfp4_msl,
    logical_bucket_for_live_rows, partial_workspace_bytes,
    repack_panel64_to_row_major, select_dense_and_nvfp4_policy, sub16_panel_tiles,
    validate_sub16_spec_ctrl,
)
from .inkling_ms_spec_glue_fuse import build_glue_fusion_plan_specs, glue_fuse_source
from .inkling_ms_spec_unified_gqa import unified_gqa_launch_specs, unified_gqa_msl, unified_partial_bytes
from .inkling_ms_spec_kernels import (
    BMA_TILES, MOE_MODES, PRIV_NAX_SPLIT_K, R_MAX, SPEC_BUCKETS, build_map162_tables,
    b1_completion_msl, b1_proj_post_msl,
    resolve_logit_temperature, resolve_max_rows, resolve_unpadded_vocab_size, spec_private_attn_row_tile,
    small_m_scratch, spec_arena_offsets, spec_private_attn_tiles, spec_run_cap, spec_source, spec_sources_count,
)
from .inkling_ms_spec_mix_nax import b1_dense_msl, mix_up_nax_grid, use_mix_up_nax
from .inkling_ms_spec_moe_hybrid import (
    SPEC_WIPE_STRUCT, b1_nvfp4_msl, moe_hybrid_kernel_name, moe_hybrid_policy, slots_to_dst_mask,
    validate_moe_hybrid_launch, validate_prefix_copy_dst_mask,
)
from .runner import Metal4Runner

_STREAMS = 32
_HEADER = struct.Struct("<48I")
_COUNTS = struct.Struct("<32I")
_IDS = struct.Struct("<16B")
_ROW = struct.Struct("<IiIIiiiifIII16B")
_OUTPUT = struct.Struct("<ifI")
_COUNTS_OFFSET = _HEADER.size
_IDS_OFFSET = _COUNTS_OFFSET + _COUNTS.size
_ROWS_OFFSET = _IDS_OFFSET + _STREAMS * _IDS.size
SPEC_CTRL_BYTES = _ROWS_OFFSET + R_MAX * _ROW.size
CHUNK_PREFILL_FLAG = 4
_ZERO = (0,) * _STREAMS
_EMPTY_PATH = (0,) * 16
_PAIR_BYTES = 16256
_SMALL_BUCKETS = (1, 2, 4, 8)


def _slot(s, limit=_STREAMS):
    s = index(s)
    if not 0 <= s < limit:
        raise ValueError("invalid physical slot")
    return s


def _encode(fmt, *values):
    try:
        return fmt.pack(*values)
    except (OverflowError, TypeError, struct.error) as exc:
        raise ValueError("unrepresentable speculative control field") from exc


@dataclass(frozen=True)
class SpecWipeCtrl:
    wipe_mask: int = 0
    wipe_prefix_flag: int = 0
    wipe_seq: int = 0
    wipe_nonzero_u64: int = 0
    verified_seq: int = 0
    op_code: int = 0  # 0 wipe, 1 promote, 2 clone convolution history
    src_slot: int = 0
    dst_slot: int = 0
    prefix_len: int = 0
    dst_mask: int = 0

    def pack(self):
        if not 0 <= self.wipe_mask < 1 << _STREAMS or self.wipe_prefix_flag not in (0, 1):
            raise ValueError("invalid wipe selection")
        if self.op_code not in (0, 1, 2) or not 0 <= self.prefix_len <= 1 << 29:
            raise ValueError("invalid prefix operation")
        validate_prefix_copy_dst_mask(self.dst_mask, self.op_code, self.dst_slot, max_batch=_STREAMS)
        return _encode(SPEC_WIPE_STRUCT, self.wipe_mask, self.wipe_prefix_flag, self.wipe_seq,
                       self.wipe_nonzero_u64 & 0xffffffff, self.wipe_nonzero_u64 >> 32,
                       self.verified_seq, self.op_code, _slot(self.src_slot),
                       _slot(self.dst_slot), self.prefix_len, self.dst_mask)

    @classmethod
    def unpack(cls, data):
        if len(data) != SPEC_WIPE_STRUCT.size:
            raise ValueError("expected a 128-byte wipe control")
        mask, prefix, seq, lo, hi, verified, *op = SPEC_WIPE_STRUCT.unpack(data)
        ctrl = cls(mask, prefix, seq, lo | hi << 32, verified, *op)
        ctrl.pack()
        return ctrl


@dataclass(frozen=True)
class SpecRow:
    pos: int = 0
    token: int = -1
    stream: int = 0
    depth: int = 0
    p1: int = -1
    p2: int = -1
    p3: int = -1
    anc: tuple = ()
    anc_len: int | None = None
    out_token: int = -1
    out_score: float = 0.
    nonfinite: int = 0
    pad: int = 0

    def __post_init__(self):
        path = tuple(self.anc)
        if self.anc_len is None:
            object.__setattr__(self, "anc_len", len(path))
        object.__setattr__(self, "anc", path + _EMPTY_PATH[len(path):])

    def pack(self):
        # Tree constraints depend on liveness and are checked by SpecCtrl.
        return _encode(_ROW, self.pos, self.token, self.stream, self.depth, self.p1,
                       self.p2, self.p3, self.out_token, self.out_score, self.nonfinite,
                       self.anc_len, self.pad, *self.anc)

    @classmethod
    def unpack(cls, data):
        if len(data) != _ROW.size:
            raise ValueError("expected a 64-byte speculative row")
        f = _ROW.unpack(data)
        return cls(*f[:7], f[12:], f[10], *f[7:10], f[11])


@dataclass(frozen=True)
class SpecCtrl:
    """n_streams is the physical slot extent. Holes have count zero.

    Beyond this extent even the counts are ignored. Within each live stream
    only stream_rows[s][:stream_count[s]] participates in the partition.
    Linear prefill has implicit row IDs and leaves both tree tables empty.
    """
    bucket_rows: int = 16
    live_rows: int = 0
    n_streams: int = 0
    stream_base_pos: tuple = _ZERO
    stream_count: tuple = _ZERO
    stream_rows: tuple = (_EMPTY_PATH,) * _STREAMS
    rows: tuple = (SpecRow(),) * R_MAX
    mode_flags: int = 0
    prefix_len: int = 0
    round_seq: int = 1
    max_ctx: int = 4096
    save_for_commit: bool = False
    abi_version: int = 1

    @property
    def chunk_prefill(self):
        return bool(self.mode_flags & CHUNK_PREFILL_FLAG)

    def _validate(self):
        if (self.abi_version != 1 or self.bucket_rows not in SPEC_BUCKETS + _SMALL_BUCKETS
                or not 0 <= self.live_rows <= self.bucket_rows or not 0 <= self.n_streams <= _STREAMS
                or self.mode_flags not in (0, 1, CHUNK_PREFILL_FLAG, CHUNK_PREFILL_FLAG | 1)
                or self.save_for_commit not in (0, 1)
                or bool(self.prefix_len) != bool(self.mode_flags & 1)
                or not 0 <= self.prefix_len < self.max_ctx):
            raise ValueError("invalid speculative control header")
        if (len(self.rows) != R_MAX or any(type(row) is not SpecRow for row in self.rows)
                or len(self.stream_rows) != _STREAMS
                or any(len(ids) != 16 for ids in self.stream_rows)
                or len(self.stream_count) != _STREAMS or len(self.stream_base_pos) != _STREAMS):
            raise ValueError("expected 32 physical streams and 128 speculative rows")
        if self.bucket_rows in _SMALL_BUCKETS:
            if self.chunk_prefill or not self.prefix_len:
                raise ValueError("small logical buckets require shared tree decode")
            validate_sub16_spec_ctrl(self)
        if self.chunk_prefill:
            base = self.stream_base_pos[0]
            if (self.n_streams != 1 or not self.live_rows or self.stream_count[0] != self.live_rows
                    or base < self.prefix_len or self.stream_rows[0] != _EMPTY_PATH):
                raise ValueError("expected one contiguous prefill stream")
            for r, row in enumerate(self.rows[:self.live_rows]):
                if (row.stream != 0 or row.depth != r or not row.pos == base + r < self.max_ctx
                        or row.pad or row.anc_len != 0 or row.anc != _EMPTY_PATH
                        or isinstance(row.token, (bool, np.bool_)) or row.token < 0
                        or (row.p1, row.p2, row.p3) != _linear_parents(r)):
                    raise ValueError("invalid linear prefill row")
            return
        seen = set()
        for s in range(self.n_streams):
            count = self.stream_count[s]
            if not count:
                continue
            base = self.stream_base_pos[s]
            if not 1 <= count <= 16 or not self.prefix_len <= base < self.max_ctx:
                raise ValueError("invalid active stream count or base position")
            roots = 0
            for r in self.stream_rows[s][:count]:
                if not 0 <= r < self.live_rows or r in seen:
                    raise ValueError("duplicate or invalid live row")
                seen.add(r)
                row = self.rows[r]
                d = row.depth
                if (row.stream != s or row.pad or not 0 <= d < count
                        or not row.pos == base + d < self.max_ctx
                        or isinstance(row.token, (bool, np.bool_)) or row.token < 0
                        or row.anc_len != d + 1 or row.anc[d] != r):
                    raise ValueError("invalid speculative row")
                roots += d == 0
                path = row.anc[:d]
                expected = tuple(path[-lag] if lag <= d else -1 for lag in (1, 2, 3))
                if (row.p1, row.p2, row.p3) != expected:
                    raise ValueError("convolution parents disagree with ancestry")
                if d:
                    if not 0 <= row.p1 < self.live_rows:
                        raise ValueError("invalid parent row")
                    parent = self.rows[row.p1]
                    if parent.stream != s or parent.depth != d - 1 or parent.anc[:d] != path:
                        raise ValueError("inconsistent parent ancestry")
            if roots != 1:
                raise ValueError("each live stream needs one root")
        if len(seen) != self.live_rows:
            raise ValueError("stream rows must partition all live rows")

    def pack(self):
        try:
            self._validate()
            flags = self.mode_flags | (self.save_for_commit << 1)
            header = _encode(_HEADER, self.abi_version, self.bucket_rows, self.live_rows,
                             self.n_streams, flags, self.prefix_len, self.round_seq,
                             self.max_ctx, *_ZERO[:8], *self.stream_base_pos)
            return (header + _encode(_COUNTS, *self.stream_count)
                    + b"".join(_encode(_IDS, *ids) for ids in self.stream_rows)
                    + b"".join(row.pack() for row in self.rows))
        except (AttributeError, IndexError, TypeError, OverflowError) as exc:
            raise ValueError("invalid speculative control") from exc

    @classmethod
    def unpack(cls, data):
        if len(data) != SPEC_CTRL_BYTES:
            raise ValueError(f"expected {SPEC_CTRL_BYTES} bytes")
        h = _HEADER.unpack_from(data)
        if any(h[8:16]) or h[4] & ~7:
            raise ValueError("invalid speculative flags or reserved words")
        ids = tuple(_IDS.iter_unpack(data[_IDS_OFFSET:_ROWS_OFFSET]))
        rows = tuple(SpecRow.unpack(data[k:k+64]) for k in range(_ROWS_OFFSET, SPEC_CTRL_BYTES, 64))
        ctrl = cls(*h[1:4], h[16:], _COUNTS.unpack_from(data, _COUNTS_OFFSET), ids, rows,
                   h[4] & (1 | CHUNK_PREFILL_FLAG), *h[5:8], bool(h[4] & 2), h[0])
        ctrl._validate()
        return ctrl


@dataclass(frozen=True)
class SpecOut:
    """Outputs in physical row order, including the inactive tail."""
    out_token: tuple = (-1,) * R_MAX
    out_score: tuple = (0.,) * R_MAX
    nonfinite: tuple = (0,) * R_MAX

    def _validate(self, live_rows=None, vocab_size=1 << 31):
        fields = self.out_token, self.out_score, self.nonfinite
        if any(len(f) != R_MAX for f in fields):
            raise ValueError("expected 128 output rows")
        for r, (token, score, bad) in enumerate(zip(*fields)):
            active = (token != -1 or bad != 0) if live_rows is None else r < live_rows
            if active:
                valid = ((bad == 0 and 0 <= token < vocab_size and isfinite(score))
                         or (bad == 1 and token == -1))
            else:
                valid = token == -1 and bad == 0 and score == 0
            if not valid:
                raise ValueError("invalid speculative output row")

    def pack(self):
        self._validate()
        return b"".join(_encode(_OUTPUT, *row) for row in
                        zip(self.out_token, self.out_score, self.nonfinite))

    @classmethod
    def unpack(cls, data):
        if len(data) != R_MAX * _OUTPUT.size:
            raise ValueError("expected 128 output triples")
        out = cls(*zip(*_OUTPUT.iter_unpack(data)))
        out._validate()
        return out


_BMA_GROUP = struct.Struct("<4I32I32f")
_BMA_HEADER = struct.Struct("<8I")
_BMA_OUTPUT = struct.Struct("<iffI")
_LSE = struct.Struct("<128f")
BMA_GROUP_BYTES = _BMA_GROUP.size
BMA_CTRL_BYTES = _BMA_HEADER.size + R_MAX * BMA_GROUP_BYTES + 96
BMA_OUT_BYTES = R_MAX * _BMA_OUTPUT.size


@dataclass(frozen=True)
class BMAGroup:
    """Physical row IDs and normalized log probabilities for one mixture."""
    row_ids: tuple
    log_weights: tuple

    def __post_init__(self):
        object.__setattr__(self, "row_ids", tuple(self.row_ids))
        object.__setattr__(self, "log_weights", tuple(self.log_weights))

    @property
    def n_members(self):
        return len(self.row_ids)

    def pack(self):
        n = self.n_members
        if not 1 <= n <= _STREAMS or len(self.log_weights) != n:
            raise ValueError("expected 1–32 row IDs and matching log weights")
        if (any(isinstance(r, (bool, np.bool_)) or not isinstance(r, (int, np.integer))
                or not 0 <= r < R_MAX for r in self.row_ids) or len(set(self.row_ids)) != n):
            raise ValueError("expected distinct physical row IDs")
        if any(isinstance(w, (bool, np.bool_)) for w in self.log_weights):
            raise ValueError("expected numeric log weights")
        tail = _ZERO[n:]
        data = _encode(_BMA_GROUP, n, 0, 0, 0, *self.row_ids, *tail, *self.log_weights, *tail)
        # Validate the exact float32 values that will reach Metal.
        weights = _BMA_GROUP.unpack(data)[36:36+n]
        peak = max(weights)
        if (not isfinite(peak) or any(isnan(w) for w in weights)
                or abs(peak + log(fsum(exp(w - peak) for w in weights))) > 1e-5):
            raise ValueError("expected normalized log weights, finite or negative infinity")
        return data

    @classmethod
    def unpack(cls, data):
        if len(data) != BMA_GROUP_BYTES:
            raise ValueError("expected a 272-byte mixture group")
        fields = _BMA_GROUP.unpack(data)
        n = fields[0]
        group = cls(fields[4:4+n], fields[36:36+n])
        if group.pack() != data:
            raise ValueError("nonzero mixture group padding")
        return group


@dataclass(frozen=True)
class BMACtrl:
    groups: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "groups", tuple(self.groups))

    @property
    def n_groups(self):
        return len(self.groups)

    def pack(self):
        if self.n_groups > R_MAX or any(type(group) is not BMAGroup for group in self.groups):
            raise ValueError("expected at most 128 mixture groups")
        header = _BMA_HEADER.pack(1, self.n_groups, 0, 0, 0, 0, 0, 0)
        return (header + b"".join(group.pack() for group in self.groups)).ljust(BMA_CTRL_BYTES, b"\0")

    @classmethod
    def unpack(cls, data):
        if len(data) != BMA_CTRL_BYTES:
            raise ValueError(f"expected {BMA_CTRL_BYTES} mixture control bytes")
        version, count, *reserved = _BMA_HEADER.unpack_from(data)
        end = _BMA_HEADER.size + count * BMA_GROUP_BYTES
        if version != 1 or count > R_MAX or any(reserved) or any(data[end:]):
            raise ValueError("invalid mixture control header or inactive tail")
        return cls(tuple(BMAGroup.unpack(data[i:i+BMA_GROUP_BYTES])
                         for i in range(_BMA_HEADER.size, end, BMA_GROUP_BYTES)))


def build_bma_ctrl(groups) -> BMACtrl:
    """Build validated groups from BMAGroup instances, dictionaries or pairs."""
    def group(item):
        if isinstance(item, BMAGroup):
            return item
        return BMAGroup(**item) if isinstance(item, Mapping) else BMAGroup(*item)

    try:
        ctrl = BMACtrl(tuple(map(group, groups)))
        ctrl.pack()
        return ctrl
    except TypeError as exc:
        raise ValueError("invalid mixture group") from exc


@dataclass(frozen=True)
class BMAOut:
    """One output per group followed by canonical inactive rows."""
    out_token: tuple = (-1,) * R_MAX
    out_log_prob: tuple = (0.,) * R_MAX
    out_mix_lse: tuple = (0.,) * R_MAX
    nonfinite: tuple = (0,) * R_MAX

    def __post_init__(self):
        for name in ("out_token", "out_log_prob", "out_mix_lse", "nonfinite"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    def _validate(self, n_groups=None, unpadded_vocab_size=1 << 31):
        fields = self.out_token, self.out_log_prob, self.out_mix_lse, self.nonfinite
        if any(len(f) != R_MAX for f in fields) or n_groups is not None and not 0 <= n_groups <= R_MAX:
            raise ValueError("expected 128 mixture outputs")
        for i, (token, score, lse, bad) in enumerate(zip(*fields)):
            if n_groups is None and token == -1 and bad == 0:
                n_groups = i
            if n_groups is not None and i >= n_groups:
                valid = token == -1 and score == lse == 0 and bad == 0
            elif bad == 1:
                valid = token == -1 and isnan(score) and isnan(lse)
            else:
                valid = (bad == 0 and 0 <= token < unpadded_vocab_size
                         and isfinite(score) and isfinite(lse)
                         and score <= 1e-4 and abs(lse) <= 1e-4)
            if not valid:
                raise ValueError("invalid mixture output row")

    def pack(self):
        self._validate()
        return b"".join(_encode(_BMA_OUTPUT, *row) for row in
                        zip(self.out_token, self.out_log_prob, self.out_mix_lse, self.nonfinite))

    @classmethod
    def unpack(cls, data):
        if len(data) != BMA_OUT_BYTES:
            raise ValueError(f"expected {BMA_OUT_BYTES} mixture output bytes")
        out = cls(*zip(*_BMA_OUTPUT.iter_unpack(data)))
        out._validate()
        return out


def _linear_parents(r):
    return r - 1, max(-1, r - 2), max(-1, r - 3)


def build_chunk_prefill_ctrl(bucket_rows, base_pos, tokens, *, shared_prefix=0, round_seq=1,
                             max_ctx=4096, save_for_commit=True) -> SpecCtrl:
    """Build one teacher-forced chunk. Only the supplied tokens are live."""
    resolve_max_rows(1, bucket_rows, chunk_prefill=True)
    rows = tuple(SpecRow(base_pos + r, token, 0, r, *_linear_parents(r))
                 for r, token in enumerate(tokens))
    ctrl = SpecCtrl(
        bucket_rows, len(rows), 1, (base_pos, *_ZERO[1:]), (len(rows), *_ZERO[1:]),
        rows=rows + (SpecRow(),) * (R_MAX - len(rows)),
        mode_flags=CHUNK_PREFILL_FLAG | int(bool(shared_prefix)), prefix_len=shared_prefix,
        round_seq=round_seq, max_ctx=max_ctx, save_for_commit=save_for_commit)
    ctrl.pack()
    return ctrl


def chunk_prefill_tokens(episode, tokens, *, profile=False):
    """Verify and commit a fixed token sequence on admitted slot zero.

    Keep the same bucket for a partial final chunk so the projection policy
    stays independent of the number of remaining tokens.
    """
    engine = episode.engine
    if not (engine.chunk_prefill and engine.include_commit_buf and episode.active_mask == 1):
        raise ValueError("prefill requires an admitted chunk engine with commit storage")
    tokens = tuple(tokens)
    end = engine.max_ctx
    if engine.suffix_kv:
        end -= engine.shared_prefix_cap - episode.prefix_len
    if episode.positions[0] + len(tokens) > end:
        raise ValueError("prefill exceeds the episode's remaining context")
    outputs = []
    width = engine.max_rows
    for start in range(0, len(tokens), width):
        ctrl = build_chunk_prefill_ctrl(
            width, episode.positions[0], tokens[start:start + width],
            shared_prefix=episode.prefix_len, max_ctx=engine.max_ctx, round_seq=len(outputs) + 1)
        outputs.append(episode.verify_step(ctrl, profile=profile))
        episode.commit_accepted({0: range(ctrl.live_rows)})
    return tuple(outputs)


def build_spec_ctrl(bucket_rows, stream_base_pos, rows, *, shared_prefix=0, round_seq=1,
                    max_ctx=4096, save_for_commit=False, poison_inactive=None) -> SpecCtrl:
    """Build a validated forest from SpecRows or dictionaries and slot-indexed bases."""
    bases = dict(stream_base_pos if isinstance(stream_base_pos, Mapping)
                 else enumerate(stream_base_pos))
    extent = max((_slot(s) for s in bases), default=-1) + 1
    live = tuple(row if isinstance(row, SpecRow) else SpecRow(**row) for row in rows)
    grouped = [[] for _ in range(_STREAMS)]
    for r, row in enumerate(live):
        if _slot(row.stream) not in bases:
            raise ValueError("missing base position for active stream")
        grouped[row.stream].append(r)
    poison = 0 if poison_inactive is None else 255
    if poison_inactive is None:
        tail = SpecRow()
    elif isinstance(poison_inactive, SpecRow):
        tail = poison_inactive
    elif isinstance(poison_inactive, Mapping):
        tail = SpecRow(**poison_inactive)
    else:
        value = index(poison_inactive) & 0xffffffff
        tail = SpecRow(value, value if value < 2**31 else value - 2**32,
                       value, value, anc=(poison,) * 16)
    ctrl = SpecCtrl(
        bucket_rows, len(live), extent,
        tuple(bases.get(s, tail.pos) for s in range(_STREAMS)),
        tuple(map(len, grouped)),
        tuple(tuple(ids) + (poison,) * (16 - len(ids)) for ids in grouped),
        live + (tail,) * (R_MAX - len(live)), int(bool(shared_prefix)), shared_prefix,
        round_seq, max_ctx, save_for_commit,
    )
    ctrl.pack()
    return ctrl


def _map_stages(c):
    """Pack each physical NVFP4 weight once, even when its layer is revisited."""
    for i in range(min(c.n_layers, c.mxfp8_start_layer)):
        for stage, n, k in (("gate", 2*c.expert_dim, c.d_model), ("down", c.d_model, c.expert_dim)):
            yield f"{i}.{stage}_", stage, c.n_experts*n, k


def _classified_hidden(slot, offset, routes, width, cutoff, producer):
    """Prove complementary predicates for arbitrary runs, including split expert tails.

    router_top8 bins routes into contiguous non-overlapping runs. classify_runs
    puts a run in small iff length <= cutoff and sets is_nax on its physical
    rows iff length > cutoff. No assumption about the atomic order within bins.
    """
    proof = PartitionProof(
        "hidden", slot.slot_id, offset, routes * width, width, (0, 1), (),
        source_op_id=producer, cutoff=cutoff,
        run_length_owners=tuple(int(n > cutoff) for n in range(1, routes + 1)))
    verify_partition_proof(proof, slot, prior_op_ids={producer})
    return proof


def _price_effects(op, slots):
    effects = BufferEffects()
    for b in op.bindings:
        effects.add_binding(slots[b.slot_id], b)
    reads = sum(hi - lo for spans in effects.reads.values() for lo, hi in spans)
    writes = sum(hi - lo for spans in effects.writes.values() for lo, hi in spans)
    # Arena inputs are hot from the previous stage. Charge the complete
    # bound weight panels as streaming traffic even on a sparse route.
    hot = sum(hi - lo for lo, hi in effects.reads.get(6, ()))
    return effects, OpSpec(op.kernel_id, prod(op.grid), reads, writes, reusable_bytes=hot)


def _small_weight_slots(c, slots):
    for i in range(c.n_layers):
        for bank, n, k in (("q", 273*c.n_heads, c.d_model), ("k", c.kv_width, c.d_model),
                           ("v", c.kv_width, c.d_model), ("o", c.d_model, c.n_heads*c.head_dim)):
            slots.append(BufferSlot(len(slots), f"{i}.{bank}_row", StorageClass.WEIGHT_RO,
                                    n*k, 16, "int8", (n, k), False))
    for sk in (1, 8):
        slots.append(BufferSlot(len(slots), f"oproj_sk{sk}", StorageClass.WEIGHT_RO,
                                16, 16, "uint32", (4,), False))


def build_inkling_ms_spec_plans(config: InklingMSConfig, *, max_ctx=4096, shared_prefix_cap=0,
                                max_batch=32, max_rows: int | None = None, suffix_kv=None,
                                two_src_msg=None, nax_mxfp8=False,
                                nax_attn=False, moe_mode="scalar", include_commit_buf=False,
                                mix_up_row_batch: int = 4, export_lse=False, bma_head=False,
                                unpadded_vocab_size=None, logit_temperature=None,
                                bma_config: FrozenBMAConfig | None = None,
                                bma_groups: int | None = None, target_cores=80,
                                mix_up_nax: bool | None = None, use_unified_attn=True,
                                attn_suffix_min=0, attn_suffix_max=None, attn_stream_counts=None,
                                certify_moe_partition=False, chunk_prefill: bool = False,
                                prefill_moe_tile: int | None = None, use_w32_small_m: bool = True,
                                use_b1_pass2: bool = True, b1_router_mode: str = "atomic_last_tg",
                                b1_fuse_mix_norm: bool = False, b1_nvfp4_variant: str = "m1_w16",
                                b1_dag_sched: bool = True, b1_fast_mix_down: bool = True,
                                b1_fuse_qkv: bool = True, b1_fuse_oproj: bool = True,
                                b1_fuse_moe_conv: bool = True,
                                ) -> dict[str, tuple[ExecutionPlan, ...]]:
    """Build and verify direct tapes sharing a single, episode-local slot layout.

    use_b1_pass2=False retains the original W32 small-row policy. For the
    Mini scalar-MXFP8 path, select atomic_last_tg, one_tg or stock routing.
    Atomic routing falls back to stock for eight rows. The m1_* expert
    variants use row-bounded device loads for M=2/4 and W32 for M=8.
    Set b1_fuse_moe_conv=False to compare unfused down projections.
    """
    c = config
    if bma_groups is not None and (not bma_head or type(bma_groups) is not int
                                   or not 0 <= bma_groups <= R_MAX):
        raise ValueError("bma_groups requires bma_head and a capacity in [0, 128]")
    if type(target_cores) is not int or target_cores < 1:
        raise ValueError("expected positive target_cores")
    if (mix_up_nax is not None and type(mix_up_nax) is not bool
            or type(use_unified_attn) is not bool or type(certify_moe_partition) is not bool
            or any(type(x) is not bool for x in (use_w32_small_m, use_b1_pass2, b1_fuse_mix_norm,
                   b1_dag_sched, b1_fast_mix_down, b1_fuse_qkv, b1_fuse_oproj, b1_fuse_moe_conv))):
        raise ValueError("expected boolean plan options")
    if b1_router_mode not in ("atomic_last_tg", "one_tg", "stock"):
        raise ValueError("invalid b1_router_mode")
    if b1_nvfp4_variant not in ("m1_dev", "m1_w16", "m1_w32", "m1_tgx", "w32"):
        raise ValueError("invalid b1_nvfp4_variant")
    temp = resolve_logit_temperature(c, logit_temperature)
    if bma_config is not None:
        if not isinstance(bma_config, FrozenBMAConfig):
            raise ValueError("bma_config must be a FrozenBMAConfig")
        validate_single_point_temperature(temp, bma_config.logit_temperature, pre_scaled=False)
        if bma_head and temp == 1.0 and bma_config.logit_temperature != 1.0:
            raise ValueError(
                "GPU bma_head applies scalar temperature in ms_head_kt2; set "
                "logit_temperature on InklingMSConfig or the engine instead of FrozenBMAConfig"
            )
        if not (export_lse or bma_head) and bma_config.logit_temperature != 1.0:
            raise ValueError(
                "bma_config with non-1.0 logit_temperature requires export_lse=True or "
                "bma_head=True; greedy-only plans do not export logits for mixture scaling"
            )
    unpadded_vocab_size = resolve_unpadded_vocab_size(
        c, unpadded_vocab_size, require_explicit_padded=bool(export_lse or bma_head))
    want_lse = export_lse or bma_head
    head_vocab = unpadded_vocab_size
    head_options = dict(export_lse=export_lse, bma_head=bma_head,
                        unpadded_vocab_size=unpadded_vocab_size)
    suffix_kv = bool(shared_prefix_cap) if suffix_kv is None else suffix_kv
    nax_private_splitk = bool(nax_attn and not suffix_kv)
    two_src_msg = max_batch == 32 if two_src_msg is None else two_src_msg
    if moe_mode not in MOE_MODES:
        raise ValueError("invalid speculative MoE mode")
    max_rows = resolve_max_rows(max_batch, max_rows, chunk_prefill=chunk_prefill)
    if prefill_moe_tile is not None and (
            not chunk_prefill or moe_mode != "map162" or max_rows != 128
            or type(prefill_moe_tile) is not int or prefill_moe_tile not in (16, 32)):
        raise ValueError("prefill_moe_tile requires 128-row Map162 prefill and tile 16 or 32")
    # The largest panel covers half of K. Activations clamp at ±127, weights can be -128.
    # The shader combines the signed int32 partials in a signed 64-bit accumulator.
    if (c.n_heads * c.head_dim // 2) * 127 * 128 >= 1 << 31:
        raise ValueError("output projection panel exceeds signed int32 accumulator range")
    if max_rows * c.top_k * c.expert_dim > 1 << 32:
        raise ValueError("speculative expert activation index exceeds uint32")
    if not 0 <= shared_prefix_cap <= max_ctx or not 0 < max_ctx <= 1 << 29:
        raise ValueError("invalid context capacity")
    _validate_mix_up_row_batch(mix_up_row_batch)
    if suffix_kv and not 0 < shared_prefix_cap < max_ctx:
        raise ValueError("suffix KV requires a nonempty prefix and room for a suffix")
    if nax_attn and c.n_heads > 4 * c.kv_heads:
        raise ValueError("NAX attention requires at most four query heads per KV head")
    if attn_suffix_max is None:
        attn_suffix_max = max_ctx - shared_prefix_cap
    if (type(attn_suffix_min) is not int or type(attn_suffix_max) is not int
            or not 0 <= attn_suffix_min <= attn_suffix_max <= max_ctx):
        raise ValueError("invalid attention suffix bounds")
    if attn_stream_counts is not None:
        attn_stream_counts = tuple(attn_stream_counts)
        stream_limit = max_rows if chunk_prefill else 16
        if (len(attn_stream_counts) > max_batch
                or any(type(n) is not int or not 0 <= n <= stream_limit for n in attn_stream_counts)
                or not 0 < sum(attn_stream_counts) <= max_rows):
            raise ValueError("invalid attention stream counts")
    buckets = tuple(b for b in SPEC_BUCKETS if b <= max_rows)
    strategies = {}
    if (use_w32_small_m and nax_attn and use_unified_attn and shared_prefix_cap and not chunk_prefill
            and (c.d_model, c.n_heads, c.kv_heads) == (2304, 24, 8)
            and c.loop_start % c.n_layers_per_attn_res_block == 0):
        strategies = {m: small_m_strategy(m, shared_prefix_cap, attn_suffix_max,
                                          target_cores, M5U_REALIZED_BW_GBS[2])
                      for m in _SMALL_BUCKETS}
    mix_buckets = {b for b in buckets if mix_up_nax is True or (
        mix_up_nax is None and use_mix_up_nax(
            b, target_cores, d_model=c.d_model, sources=spec_sources_count(c),
            two_src_msg=two_src_msg))}
    profile = REFERENCE_TARGET_PROFILES["m5_ultra_80c"]
    sim = SelkieSim(replace_profile_consistent(profile, key=replace(profile.key, cores=target_cores)),
                    runtime="direct_m4")
    slots = list(_slots(c, max_ctx, shared_prefix_cap))
    for i in (3, 4, 5):
        shape = [max_batch, *slots[i].shape[1:]]
        if suffix_kv and i != 5:
            shape[-2] = min(shape[-2], max_ctx - shared_prefix_cap)
        slots[i] = replace(slots[i], shape=tuple(shape), nbytes=prod(shape)*(4 if i == 5 else 1))
    offsets, size = spec_arena_offsets(c, max_batch=max_batch, max_rows=max_rows,
                                 chunk_prefill=chunk_prefill,
                                 nax_cascade=bool(nax_attn and shared_prefix_cap > 0),
                                 include_commit_buf=include_commit_buf,
                                 two_src_msg=two_src_msg, moe_mode=moe_mode,
                                 nax_private_splitk=nax_private_splitk, **head_options)
    # The separate NAX MXFP8 activation tape borrows projected as a gate
    # workspace. Keep that existing policy and its launch ABI intact.
    pass2 = bool(strategies and use_b1_pass2 and not nax_mxfp8 and c.expert_dim == 1152)
    arena_size = size
    extension = ""
    views, scratch = {}, (size + 127) & ~127
    if strategies:
        proj_width = 273*c.n_heads + 2*c.kv_width
        parts = max(unified_partial_bytes(m, c.n_heads, s.sk) for m, s in strategies.items())
        views, scratch = small_m_scratch(c, max_rows, size, parts,
                                         partial_workspace_bytes(max_rows, proj_width, c.d_model))
        extension = unified_gqa_msl(
            use_external_parts=True, write_attn=False,
            variants=tuple(s.variant for s in strategies.values()),
            sk_values=tuple(s.sk for s in strategies.values()), merge_threads=(768,))
        glue_source = glue_fuse_source(c, standalone=False, external_oproj=True,
                                       read_threads=1024, row_batch=mix_up_row_batch,
                                       two_src_msg=two_src_msg, include_commit_buf=include_commit_buf)
        extension += glue_source + generate_gemv_sk_nvfp4_msl()
        if pass2:
            extension += b1_dense_msl()
            if b1_nvfp4_variant != "w32":
                extension += b1_nvfp4_msl()
            if b1_router_mode == "atomic_last_tg" or b1_fuse_mix_norm or b1_fuse_qkv:
                # Separate counter and payload lines. Producers overwrite every
                # active payload element and the winning group resets its count.
                counters = c.n_heads + 2*c.kv_heads if b1_fuse_qkv else 24 if b1_fuse_mix_norm else 1
                words = {"b1_atomic_cnt": counters}
                if b1_router_mode == "atomic_last_tg":
                    words["coh_logits"] = 8 * c.n_experts
                if b1_fuse_qkv:
                    words["coh_proj"] = proj_width
                if b1_fuse_mix_norm:
                    words["coh_mix"] = 24 * (c.d_model + c.d_model//8)
                for field, count in words.items():
                    views[field] = (scratch, count*4)
                    scratch = (scratch + count*4 + 127) & ~127
                extension += b1_completion_msl(glue_source)
                if b1_fuse_qkv:
                    extension += b1_proj_post_msl()
    slots[1] = replace(slots[1], name="inkling_ms_spec_ctrl", nbytes=SPEC_CTRL_BYTES,
                       shape=(SPEC_CTRL_BYTES,))
    slots[6] = replace(slots[6], nbytes=scratch, shape=(scratch,))
    use_map162 = _uses_map162(moe_mode, max_rows)
    if use_map162:
        slots.append(BufferSlot(len(slots), "map162_pairs", StorageClass.WEIGHT_RO, _PAIR_BYTES,
                                4, "uint8", (_PAIR_BYTES,), False))
        for base, _, count, k in _map_stages(c):
            size = count*k//16
            slots.append(BufferSlot(len(slots), base+"idx", StorageClass.EPISODE_RW, size,
                                    shape=(size,)))
            slots.append(BufferSlot(len(slots), base+"beta", StorageClass.EPISODE_RW, count*4,
                                    dtype="float32", shape=(count,)))
    extra_start = len(slots)
    if want_lse:
        slots.append(BufferSlot(len(slots), "lse_out", StorageClass.CTRL_IO, _LSE.size,
                                dtype="float32", shape=(R_MAX,)))
    if bma_head:
        for name, size in (("bma_ctrl", BMA_CTRL_BYTES), ("bma_out", BMA_OUT_BYTES)):
            slots.append(BufferSlot(len(slots), name, StorageClass.CTRL_IO, size, shape=(size,)))
    extra_slots = tuple(range(extra_start, len(slots)))
    if strategies:
        # Append immutable extensions last, preserving all stock binding indices.
        _small_weight_slots(c, slots)
    slots = tuple(slots)
    ids = {s.name: s.slot_id for s in slots}
    source = spec_source(c, max_ctx, shared_prefix_cap, slots, max_batch=max_batch, max_rows=max_rows,
                         chunk_prefill=chunk_prefill,
                         suffix_kv=suffix_kv, two_src_msg=two_src_msg, nax_mxfp8=nax_mxfp8,
                         nax_attn=nax_attn, moe_mode=moe_mode, include_commit_buf=include_commit_buf,
                         mix_up_row_batch=mix_up_row_batch, nax_private_splitk=nax_private_splitk,
                         logit_temperature=temp, mix_up_nax=bool(mix_buckets),
                         small_m_source=extension, **head_options)

    def span(field, size, access=AccessMode.READ):
        # Scalar metadata may share lines. Cover precisely the cache lines
        # touched, including the boundary lines of sub-word arrays.
        lo = offsets[field]
        return ByteSpan(lo & ~127, (lo + size + 127) & ~127, access)

    def tape(rows_cap=0, shared=False, *, maintenance=None):
        kernels, epochs = {}, []
        optimized = pass2 and rows_cap in strategies
        glue_effects = {}
        fuse_oproj = optimized and b1_fuse_oproj and rows_cap == 1
        atomic_router = optimized and rows_cap <= 4 and b1_router_mode == "atomic_last_tg"
        fuse_down = (optimized and b1_fuse_moe_conv and rows_cap == 1
                     and b1_nvfp4_variant in ("m1_dev", "m1_w16", "m1_w32"))
        wide = ({"m1_w16": 16, "m1_w32": 32}.get(b1_nvfp4_variant)
                if optimized and rows_cap == 1 else None)
        v = 0
        common = (1, 6, "visits")
        previous_eligible = False

        def launch(name, grid, threads, *args, writes=(6,), label=None, spans=(),
                   grid_policy=GridPolicy.DEFAULT, proof=None, attention_group=None,
                   classify_cutoff=None, run_owner=None, serial=False):
            nonlocal previous_eligible
            entry = name if name.startswith(("w32_", "ms_")) else "ms_" + name
            dims = (threads, 1, 1)
            kernels[entry] = KernelArtifactRef(entry, entry, entry, source, False, dims,
                                               classify_cutoff=classify_cutoff, run_owner=run_owner)
            bindings = []
            for arg, key in enumerate(args):
                if key in views:
                    offset, length = views[key]
                    access = AccessMode.WRITE if key in writes else AccessMode.READ
                    bindings.append(BufferBinding(arg, 6, offset, access, nbytes=length))
                    continue
                slot = ids[key] if isinstance(key, str) else key
                access = AccessMode.WRITE if slot in writes else AccessMode.READ
                bindings.append(BufferBinding(arg, slot, v * 128 if key == "visits" else 0, access,
                                              spans=spans if slot == 6 else ()))
            if "b1_atomic_cnt" in args:
                # Completion totals assume every producer group is dispatched.
                grid_policy = GridPolicy.FIXED
            op = LaunchNode(label or f"v{v}_{entry}", entry, grid + (1,) * (3-len(grid)),
                            dims, 0, tuple(bindings), uses_rcb=False, grid_policy=grid_policy)
            assert_nonzero_grids({entry: op.grid})
            epochs.append(EpochStep(len(epochs), False, BarrierKind.NONE, (), (op,)))
            eligible = bool(spans) and not serial and attention_group in (None, 0)
            if eligible and previous_eligible:
                join_ready(proof=proof, priced=attention_group is not None)
            previous_eligible = eligible and not epochs[-1].concurrent
            return op

        def join_ready(*, proof=None, priced=False):
            # Only adjacent ready operations participate. Unannotated weight
            # streams retain their whole-Arena dependency. The plan verifier
            # independently checks every binding, proof and cache line.
            first, second = epochs[-2:]
            a, b = first.ops[0], second.ops[0]
            left, x = _price_effects(a, slots)
            right, y = _price_effects(b, slots)
            if proof is None and any(right.hazards(left)):
                return
            if not priced and sim.epoch_net_delta_us((x, y), 1.) >= 0:
                return
            if proof:
                def partition(op):
                    owner = kernels[op.kernel_id].run_owner
                    bindings = tuple(replace(binding, spans=tuple(
                        replace(s, partition=(proof.domain, owner))
                        if s.lo == proof.base_offset and s.access is AccessMode.WRITE else s
                        for s in binding.spans)) if binding.slot_id == 6 else binding
                        for binding in op.bindings)
                    return replace(op, bindings=bindings)
                a, b = partition(a), partition(b)
            epochs[-2:] = [replace(first, concurrent=True, ops=(a, b),
                                   partition_proofs=(proof,) if proof else ())]

        def prepare(stage, count):
            launch(stage+"_read", (count, rows_cap), 256, *common, p+stage+"_query")
            if mix:
                for part, tiles in (("down", 8), ("up", d//8)):
                    if part == "up" and rows_cap in mix_buckets:
                        launch(f"mix_up_nax_{stage}{count}", mix_up_nax_grid(rows_cap, d),
                               256, *common, p+"mix_up", label=f"v{v}_{stage}_mix_up")
                        continue
                    rows_grid = (rows_cap+mix_up_row_batch-1)//mix_up_row_batch if part == "up" else rows_cap
                    launch("mix_"+part, (tiles, rows_grid, count), 256, *common, p+"mix_"+part,
                           label=f"v{v}_{stage}_mix_{part}")
            launch(stage+"_norm", (count, rows_cap), 256, *common, p+stage+"_norm")

        def shared_attention(args):
            tile = spec_private_attn_row_tile(c)
            tiles = spec_private_attn_tiles(rows_cap, max_batch, tile)
            rows = rows_cap
            if attn_stream_counts and sum(attn_stream_counts) <= rows_cap:
                rows = sum(attn_stream_counts)
                tiles = sum((n + tile - 1) // tile for n in attn_stream_counts)
            prefix = effective_prefix_span(
                shared_prefix_cap, shared_prefix_cap + attn_suffix_min,
                shared_prefix_cap + attn_suffix_max, sliding=sliding, window=c.sliding_window)
            # The private scan includes the linear chunk itself, up to the
            # physical suffix capacity. Decode folds its short tree separately.
            s_min, s_max = attn_suffix_min, attn_suffix_max
            if chunk_prefill:
                s_max = min(max_ctx - shared_prefix_cap, s_max + rows)
                s_min = min(s_max, s_min + rows)
            strategy = choose_attention_strategy(
                prefix, s_min, s_max, tiles, kv, target_cores,
                group=h // kv, q_rows=rows)
            for spec in cascade_split_launch_specs(
                    c, rows_cap, max_batch, strategy, max_rows=max_rows,
                    cascade_partial_offset=offsets["cascade_partial"], require_aligned_128=True):
                spans = (span("proj", rows_cap * (273*h + 2*c.kv_width) * 2), *spec.partial_spans)
                if spec.stage in ("priv" if chunk_prefill else "merge", "single", "p2"):
                    spans += (span("spec_k", rows_cap*c.kv_width), span("spec_v", rows_cap*c.kv_width))
                if spec.stage in ("merge", "single", "p2"):
                    spans += (span("attn", rows_cap*h*128*2, AccessMode.WRITE),)
                launch(spec.kernel_suffix, spec.grid, spec.threads, *args,
                       spans=spans, attention_group=spec.concurrent_group)

        def run_inputs():
            return (span("n_runs", 4), span("run_start", runs*4), span("run_len", runs*4))

        def classify():
            # Preserve the run boundaries and both predicate outputs through
            # the intervening large-expert projection.
            writes = (span("ns", 8, AccessMode.WRITE), span("small", runs*4, AccessMode.WRITE),
                      span("large", runs*4, AccessMode.WRITE),
                      span("is_nax", routes*4, AccessMode.WRITE))
            if mapped:
                outputs = (("bad", rows_cap), ("probs", routes), ("lhs", routes), ("inv", routes),
                           ("n_runs", 1), ("run_start", runs), ("run_len", runs), ("run_expert", runs))
                writes += tuple(span(key, count*4, AccessMode.WRITE) for key, count in outputs)
                return launch(f"router_top8_t{tile}_classify_l{l_cut}", (1,), 512, *common, p+"bias",
                              spans=(span("logits", rows_cap*c.n_experts*4), *writes),
                              serial=True, classify_cutoff=l_cut)
            return launch(f"classify_runs_l{l_cut}", (1,), 256, 1, 6, serial=True,
                          spans=run_inputs()+writes, classify_cutoff=l_cut)

        def large_gate_spans():
            inputs = ((span("moe_q", rows_cap*d), span("moe_sx", rows_cap*4))
                      if mapped else (span("features", rows_cap*d*2),))
            return (*run_inputs(), span("run_expert", runs*4), span("lhs", routes*4),
                    span("nl", 4), span("large", runs*4), *inputs,
                    span("gu", routes*2*f*2, AccessMode.WRITE))

        def small_experts(part, n, args):
            # Scalar runs use the sorted position directly on down. Only
            # gate dereferences lhs to recover the unsorted source row.
            spans = (span("ns", 4), span("small", runs*4), *run_inputs(), span("run_expert", runs*4))
            gate = part == "gate"
            rows, width = (rows_cap, d) if gate else (routes, f)
            if gate:
                spans += (span("lhs", routes*4),)
            spans += ((span("moe_q", rows*width), span("moe_sx", rows*4)) if mapped else
                      (span("features" if gate else "hidden", rows*width*2),))
            spans += (span("hidden" if gate else "projected", routes*(f if gate else d)*2, AccessMode.WRITE),)
            launch("nvfp4_bucket_"+part, (n//16, runs), 128, *args, spans=spans,
                   run_owner=0 if part == "gate" else None)

        def quantize(part, field, rows, width):
            launch("q_map_a8_"+part, (1, rows), 256, 1, 6, spans=(
                span(field, rows*width*2), span("moe_q", rows*width, AccessMode.WRITE),
                span("moe_sx", rows*4, AccessMode.WRITE)))

        def post_qkv(cache):
            launch("post_qkv", (h+2*kv, rows_cap), 32, *common, 5, cache, p+"q_gain",
                   p+"rel_gain", p+"taps", p+"conv_bias",
                   p+("dyn_proj" if i in c.dynamic_conv_layers else "attn_norm"))

        def small_projections():
            proj, out = dense.proj6, dense.oproj
            # Preserve the two-row panel/combine control of the compact Arena.
            fused = optimized and b1_fuse_qkv and (rows_cap, max_rows) != (2, 16)
            post = (5, p+"q_gain", p+"rel_gain", p+"taps", p+"conv_bias",
                    p+("dyn_proj" if i in c.dynamic_conv_layers else "attn_norm"))
            if proj.uses_row_major:
                extra = (*post, "coh_proj", "b1_atomic_cnt") if fused else ()
                launch("ms_b1_proj6_gemv_post_qkv" if fused else "w32_proj6_"+proj.name,
                       ((proj_width+proj.cols-1)//proj.cols, rows_cap),
                       proj.threads, *common, p+"q_row", p+"q_scale", p+"k_row", p+"k_scale",
                       p+"v_row", p+"v_scale", *extra,
                       writes=(6, "coh_proj", "b1_atomic_cnt"))
            else:
                launch(f"w32_proj6_panel_sk{proj.sk}", ((273*h+63)//64 + 4*kv, proj.sk, tiles),
                       proj.threads, *common, p+"q", p+"k", p+"v", "proj_partial",
                       writes=("proj_partial",))
                scales = (p+"q_scale", p+"k_scale", p+"v_scale", "proj_partial")
                if fused:
                    launch("ms_b1_combine_post_qkv_sk2", (h+2*kv, rows_cap), 32, *common, *scales, *post)
                else:
                    launch(f"w32_combine_proj6_sk{proj.sk}", ((proj_width+255)//256, rows_cap), 256,
                           *common, *scales)
            cache = 3 if sliding else 4
            if not fused:
                post_qkv(cache)
            for spec in attention:
                launch(spec.kernel, spec.grid, spec.threads, *common, cache, cache+4, p+"rel_proj",
                       "parts", writes=("parts",) if spec.stage == "scan" else (6,))
            if fuse_oproj:
                launch("ms_b1_oproj_gemv_conv", (d//4, 1), 256, *common, p+"o_row", p+"o_scale",
                       5, p+"taps", p+"conv_bias")
            elif out.uses_row_major:
                launch("w32_oproj_"+out.name, (d//out.cols, rows_cap), out.threads,
                       1, 6, p+"o_row", p+"o_scale")
            else:
                launch(f"w32_oproj_panel_sk{out.sk}", (d//out.cols, out.sk, tiles), out.threads,
                       1, 6, p+"o", "proj_partial", writes=("proj_partial",))

        def small_expert_pair():
            nv = i < c.mxfp8_start_layer
            for part, n, variant in (("gate", 2*f, dense.gate), ("down", d, dense.down)):
                base = p+part
                args = (*common, base+"_w", base+"_s", base+"_g" if nv else p+"bias")
                if nv:
                    if part == "down" and fuse_down:
                        cols = 64//wide if wide else 8
                        launch("ms_b1_nvfp4_down_conv_"+b1_nvfp4_variant, (d//cols,), 512, *args,
                               5, p+"taps", p+"conv_bias")
                        continue
                    tag = "gate_t64_col8" if part == "gate" else "down_tight_t128"
                    if optimized and b1_nvfp4_variant != "w32" and rows_cap <= 4:
                        suffix = b1_nvfp4_variant if rows_cap == 1 else f"m{rows_cap}_dev"
                        tag = f"{part}_{suffix}"
                    # n includes both halves of the gate/up matrix.
                    cols, threads = (128//wide, 128) if wide else (variant.cols, variant.threads)
                    launch("w32_nvfp4_"+tag, (n//cols, dense.nvfp4_y_cap), threads, *args)
                elif nax_mxfp8:
                    launch(f"mxfp8_{part}_k128", (n//64, routes), 256, *args)
                    if part == "gate":
                        launch("activate_gu", ((f+255)//256, routes), 256, *common)
                else:
                    launch(f"mxfp8_{part}_t8", (n//(8 if part == "gate" else 4), routes), 128, *args)

        def small_visit():
            # Glue specs describe both reads in order, including the direct-pre
            # boundaries. Insert the producers immediately before each consumer.
            for spec in glue[v]:
                name = spec.kernel_name
                reads, written = spec.reads, spec.writes
                grid, threads = spec.grid, spec.threads
                aliases = {"ctl": 1, "arena": 6, "visit": "visits", "history": 5,
                           "sk": f"oproj_sk{spec.sk}"}
                args = tuple(aliases.get(b, b) for b in spec.bindings)
                outputs = (6, "sq_part") if "sq_part" in written else (6,)
                if name == "ms_glue_oproj_raw_conv_res":
                    small_projections()
                    if fuse_oproj:
                        continue
                elif name == "ms_glue_moe_raw_conv_res":
                    small_expert_pair()
                    if fuse_down and i < c.mxfp8_start_layer:
                        continue
                elif name == "ms_glue_router_split_e":
                    if not atomic_router:
                        launch("router_gemv", ((c.n_experts+3)//4, rows_cap), 128, 1, 6, p+"router")
                    continue
                elif atomic_router and name == "ms_glue_router_top8_t8":
                    name, grid, threads = "ms_b1_router_gemv_top8_t8", (64, rows_cap, 1), 256
                    args = (*common, p+"router", p+"bias", "coh_logits", "b1_atomic_cnt")
                    reads, written = ("features",), ("logits", *written)
                    outputs = (6, "coh_logits", "b1_atomic_cnt")
                elif optimized and b1_fast_mix_down and name == "ms_mix_down":
                    name, grid, threads = "ms_b1_mix_down", (64, rows_cap, grid[2]), 256
                elif optimized and b1_fuse_mix_norm and name == "ms_glue_mix_up_sqpart":
                    continue
                elif optimized and b1_fuse_mix_norm and name == "ms_glue_norm_from_sqpart_t1024":
                    name, grid, threads = "ms_b1_mix_up_norm_t256", (d//8, rows_cap, grid[0]), 256
                    args = (*common, p+"mix_up", args[3], "coh_mix", "b1_atomic_cnt")
                    reads = ("low", "raw", "msg_src", "msg_prob") if two_src_msg else ("low", "raw", "msg")
                    written = ("raw", *written)
                    outputs = (6, "coh_mix", "b1_atomic_cnt")
                op = launch(name, grid, threads, *args, label=f"v{v}_{name}_{spec.barrier_group}",
                            writes=outputs)
                if optimized:
                    glue_effects[op.op_id] = (" ".join(reads), " ".join(written))

        if maintenance == "pack_map162":
            for base, stage, count, _ in _map_stages(c):
                idx, beta = ids[base+"idx"], ids[base+"beta"]
                launch("pack_map162_"+stage, (count, 1), 32, base+"s", base+"g", "map162_pairs",
                       idx, beta, writes=(idx, beta), label="pack_"+base[:-1])
        elif maintenance == "prefix_copy":
            launch("prefix_copy", (256,), 256, 2, 3, 4, 5, 7, 8, 9, writes=(5, 7, 8, 9))
        elif maintenance == "wipe":
            args = (2, 3, 4, 5, 6) + ((7, 8, 9) if shared_prefix_cap else ()) + extra_slots
            largest = max(slots[i].nbytes // (max_batch if i < 6 else 1) for i in args[1:])
            wipe_rows = max_batch + (4 if shared_prefix_cap else 1) + len(extra_slots)
            grid = (min(256, (largest + 2047)//2048), wipe_rows)
            launch("wipe_slot_zero", grid, 256, *args, writes=args[1:])
            launch("wipe_slot_verify", grid, 256, *args, writes=(2,))
        elif maintenance == "commit":
            launch("commit_spec", (max_batch, len(c.visits)), 256, *common, 3, 4, 5,
                   writes=(3, 4, 5))
        else:
            d, h, kv, f = c.d_model, c.n_heads, c.kv_heads, c.expert_dim
            routes = rows_cap * c.top_k
            kt, splits = (1, 4) if rows_cap == 16 else (2, 2)
            tiles = sub16_panel_tiles(rows_cap, kt)
            vec = ((d+255)//256, rows_cap)
            if rows_cap in strategies:
                policy = strategies[rows_cap]
                dense = select_dense_and_nvfp4_policy(rows_cap, rows_cap=max_rows,
                                                       proj_width=proj_width, d_model=d)
                attention = unified_gqa_launch_specs(
                    rows_cap, policy.sk, variant=policy.variant, parallel_merge=policy.parallel_merge,
                    max_rows=max_rows, use_external_parts=True, partial_bytes=views["parts"][1])
                glue = [[] for _ in c.visits]
                for spec in build_glue_fusion_plan_specs(
                        c, max_rows=max_rows, active_m=rows_cap, read_threads=1024, sk=dense.oproj.sk,
                        external_oproj=True,
                        row_batch=mix_up_row_batch, mix_mode="read_pair_wide", sliding_cse=False,
                        one_tg_router=optimized and b1_router_mode == "one_tg",
                        fused_read_router=False, two_src_msg=two_src_msg,
                        include_commit_buf=include_commit_buf):
                    glue[spec.visit].append(spec)
            launch("embed", (rows_cap,), 256, 1, 6, "embedding", "embed_norm")
            for v, i in enumerate(c.visits):
                p = f"{i}."
                sliding = c.sliding(i)
                if rows_cap in strategies:
                    small_visit()
                    continue
                mix = c.loop_start <= i < c.loop_end and v >= c.loop_end
                if i == c.loop_start:
                    if mix:
                        launch("messages", (4*(c.loop_end-c.loop_start), rows_cap), 256,
                               1, 6, "message_query")
                    launch("restore" if mix else "save", (rows_cap,), 256, 1, 6)
                prepare("attn", 1 if sliding and not mix else 3)
                launch(f"proj6_kt{kt}", ((273*h+63)//64 + 4*kv, tiles), 256, *common,
                       p+"q", p+"q_scale", p+"k", p+"k_scale", p+"v", p+"v_scale")
                cache = 3 if sliding else 4
                post_qkv(cache)
                args = (*common, cache, cache+4 if shared else cache, p+"rel_proj")
                if nax_attn and shared and use_unified_attn:
                    shared_attention(args)
                elif nax_attn and shared:
                    for name, grid, threads in cascade_attn_launches(c, rows_cap, max_batch, sliding):
                        launch(name, grid, threads, *args)
                elif nax_attn:
                    y = spec_private_attn_tiles(rows_cap, max_batch, spec_private_attn_row_tile(c))
                    if rows_cap == 16:
                        launch("nax_attn_priv_sk", (kv, y, PRIV_NAX_SPLIT_K), 128, *args)
                        launch("nax_attn_priv_merge", (kv, y), 128, *args)
                    else:
                        launch("nax_attn_private", (kv, y), 128, *args)
                else:
                    launch("sliding_spec" if sliding else "glob_spec", (kv, rows_cap), 512, *args)
                launch("rot128_quant_i8", (rows_cap,), 256, 1, 6)
                launch(f"oproj_kt{kt}", (d//64, splits, tiles), 256, 1, 6, p+"o")
                launch("oproj_raw", vec, 256, 1, 6, p+"o_scale")
                launch("oproj_conv_res", vec, 256, *common, 5, p+"taps", p+"conv_bias")
                prepare("mlp", 1)
                nv = i < c.mxfp8_start_layer
                codec = "nvfp4" if nv else "mxfp8"
                tile, hybrid, l_cut, variant = moe_hybrid_policy(
                    rows_cap, shared, moe_mode, nv, nax_mxfp8)
                if chunk_prefill and hybrid:
                    # A future route crossing the small-run cutoff must never
                    # change an earlier row's quantization. The chunk router
                    # places every run in the same accelerated bucket.
                    hybrid = False
                    if moe_mode == "map162" and rows_cap == 128:
                        # Routing averages eight rows per expert. Avoid a second
                        # padded accumulator on every run, even with a prefix.
                        tile = prefill_moe_tile or 16
                        variant = "bkt_m32" if tile == 32 else "bkt"
                runs = spec_run_cap(rows_cap, tile)
                mapped = nv and tile != 8 and moe_mode == "map162"
                launch("router_gemv", ((c.n_experts+3)//4, rows_cap), 128, 1, 6, p+"router",
                       spans=(span("features", rows_cap*d*2),
                              span("logits", rows_cap*c.n_experts*4, AccessMode.WRITE)))
                if mapped:
                    quantize("gate", "features", rows_cap, d)
                if not (hybrid and mapped):
                    launch(f"router_top8_t{tile}", (1,), 512, *common, p+"bias")
                proof = None
                if hybrid:
                    validate_moe_hybrid_launch(moe_mode, tile, hybrid=hybrid,
                                               l_cut=l_cut, variant=variant)
                    classifier = classify()
                    if certify_moe_partition:
                        proof = _classified_hidden(slots[6], offsets["hidden"], routes,
                                                   2*f, l_cut, classifier.op_id)
                for part, n in (("gate", 2*f), ("down", d)):
                    base = p+part
                    args = (*common, base+"_w", base+"_s", base+"_g" if nv else p+"bias")
                    if tile == 8:
                        width = 16 if nv else (8 if part == "gate" else 4)
                        launch(f"{codec}_{part}_t8", (n//width, runs), 128, *args)
                        continue
                    if mapped:
                        if part == "down":
                            quantize(part, "hidden", routes, f)
                        args = (*common, base+"_w", base+"_idx", base+"_beta")
                    delayed = proof is not None and part == "gate"
                    if hybrid and not delayed:
                        small_experts(part, n, args)
                    if nv:
                        launch(moe_hybrid_kernel_name(moe_mode, variant, part),
                               (n//64, runs), 256, *args, serial=True,
                               spans=large_gate_spans() if delayed else ())
                    else:
                        launch(f"mxfp8_{part}_k128", (n//64, runs), 256, *args)
                    if part == "gate":
                        grid = ((f+255)//256, rows_cap*8)
                        if hybrid:
                            if delayed:
                                small_experts(part, n, args)
                            launch("activate_gu_masked", grid, 256, 1, 6, proof=proof, run_owner=1, spans=(
                                span("is_nax", routes*4), span("gu", routes*2*f*2),
                                span("hidden", routes*f*2, AccessMode.WRITE)))
                        elif nv:
                            launch("activate_gu_interleaved", grid, 256, 1, 6)
                        else:
                            launch("activate_gu", grid, 256, *common)
                launch("moe_raw", vec, 256, 1, 6)
                launch("moe_conv_res", vec, 256, *common, 5, p+"taps", p+"conv_bias")
            launch("final_read", (rows_cap,), 256, 1, 6, "final_query", "final_norm")
            launch("head_kt2", ((head_vocab+63)//64, sub16_panel_tiles(rows_cap, 2)), 256,
                   1, 6, "head", "head_scale")
            lse = (ids["lse_out"],) if want_lse else ()
            # Inactive output sentinels and mixture groups span the fixed ABI.
            # Only live row IDs may index row-sized Arena fields.
            launch("pack", (R_MAX,), 256, 1, 6, *lse, writes=(1, *lse))
            if bma_head:
                mix_args = (1, 6, "bma_ctrl", "lse_out")
                if bma_groups != 0:
                    launch("bma_mix_stage1", (BMA_TILES, R_MAX if bma_groups is None else bma_groups),
                           256, *mix_args, grid_policy=GridPolicy.BOUNDED_BMA_GROUPS_Y)
                # Inactive groups still need their output sentinels.
                launch("bma_mix_reduce", (R_MAX,), 256, *mix_args, "bma_out",
                       writes=(ids["bma_out"],), grid_policy=GridPolicy.FIXED)

        if optimized:
            epochs = small_m_epochs(epochs, slots, kernels, offsets, arena_size, _visit_table(c).tolist(),
                                    glue_effects, schedule=b1_dag_sched)
        # build_execution_plan invokes verify_execution_plan after deriving barriers.
        return (build_execution_plan(1, slots, epochs, kernels.values(), rcb_slot=0,
                                     out_slot=1, force_direct=True, cache_line_bytes=128),)

    plans = {} if suffix_kv else {f"spec_r{b}": tape(b) for b in buckets}
    if shared_prefix_cap:
        plans.update({f"spec_r{b}_shared": tape(b, True) for b in buckets})
        plans.update({f"spec_r{b}_shared": tape(b, True) for b in strategies})
        plans["spec_prefix_copy"] = tape(maintenance="prefix_copy")
    if use_map162 and c.mxfp8_start_layer > 0:
        plans["spec_pack_map162"] = tape(maintenance="pack_map162")
    plans["spec_wipe_slot"] = tape(maintenance="wipe")
    if include_commit_buf:
        plans["spec_commit"] = tape(maintenance="commit")
    return plans


def _uses_map162(moe_mode, max_rows):
    """Tapes capped at 16 or 32 only need scalar NVFP4 weights."""
    return moe_mode == "map162" and max_rows >= 64


_SCALAR_EXPERTS = frozenset(
    f"ms_{codec}_{part}_t8" for codec in ("nvfp4", "mxfp8") for part in ("gate", "down"))


def _scalar_run_overrides(plans, moe_mode):
    """Each nonempty run needs at least one of the eight routes per live row."""
    overrides = {}
    for rows in SPEC_BUCKETS:
        if moe_mode != "scalar" and rows > 32:
            continue  # Classified tapes have independent small and large run lists.
        cap = spec_run_cap(rows)
        for shared in (False, True):
            name = f"spec_r{rows}" + ("_shared" if shared else "")
            if name not in plans:
                continue
            plan, = plans[name]
            experts = [op for epoch in plan.epochs for op in epoch.ops
                       if op.kernel_id in _SCALAR_EXPERTS and op.grid[1] == cap
                       and op.grid_policy is GridPolicy.DEFAULT]
            # Zero-live and saturated grids retain the physical dispatch.
            for live in range(1, (cap + 7)//8):
                overrides[rows, shared, live] = {
                    op.op_id: (op.grid[0], 8*live, op.grid[2]) for op in experts}
    return overrides


class InklingMSpecEngine:
    """Immutable weight bindings and unbound named programs."""

    def __init__(self, weights, *, max_ctx=4096, shared_prefix_cap=0, max_batch=32,
                 max_rows: int | None = None, suffix_kv=None, two_src_msg=None,
                 nax_mxfp8=False, nax_attn=False,
                 moe_mode="scalar", include_commit_buf=False, mix_up_row_batch: int = 4,
                 export_lse=False, bma_head=False, unpadded_vocab_size=None,
                 logit_temperature=None, bma_config: FrozenBMAConfig | None = None, runner=None,
                 bma_groups=None, target_cores=80, mix_up_nax=None, use_unified_attn=True,
                 attn_suffix_min=0, attn_suffix_max=None, attn_stream_counts=None,
                 certify_moe_partition=False, chunk_prefill: bool = False,
                 prefill_moe_tile: int | None = None, use_w32_small_m: bool = True,
                 use_b1_pass2: bool = True, b1_router_mode: str = "atomic_last_tg",
                 b1_fuse_mix_norm: bool = False, b1_nvfp4_variant: str = "m1_w16",
                 b1_dag_sched: bool = True, b1_fast_mix_down: bool = True,
                 b1_fuse_qkv: bool = True, b1_fuse_oproj: bool = True,
                 b1_fuse_moe_conv: bool = True):
        self.config = weights.config
        self.max_ctx = max_ctx
        self.shared_prefix_cap = shared_prefix_cap
        self.max_batch = max_batch
        self.chunk_prefill = chunk_prefill
        self.max_rows = resolve_max_rows(max_batch, max_rows, chunk_prefill=chunk_prefill)
        self.suffix_kv = bool(shared_prefix_cap) if suffix_kv is None else suffix_kv
        self.two_src_msg = max_batch == 32 if two_src_msg is None else two_src_msg
        self.nax_mxfp8 = nax_mxfp8
        self.nax_attn = nax_attn
        self.moe_mode = moe_mode
        self.include_commit_buf = include_commit_buf
        self.mix_up_row_batch = _validate_mix_up_row_batch(mix_up_row_batch)
        self.export_lse = export_lse
        self.bma_head = bma_head
        self.bma_groups = R_MAX if bma_groups is None else bma_groups
        self.attn_suffix_min = attn_suffix_min if nax_attn and use_unified_attn else 0
        self.want_lse = export_lse or bma_head
        self.logit_temperature = resolve_logit_temperature(self.config, logit_temperature)
        self.logits_pre_scaled = self.logit_temperature != 1.0
        self.unpadded_vocab_size = resolve_unpadded_vocab_size(
            self.config, unpadded_vocab_size, require_explicit_padded=self.want_lse)
        plans = build_inkling_ms_spec_plans(
            self.config, max_ctx=max_ctx, shared_prefix_cap=shared_prefix_cap,
            max_batch=max_batch, max_rows=self.max_rows, suffix_kv=self.suffix_kv,
            chunk_prefill=chunk_prefill, prefill_moe_tile=prefill_moe_tile,
            two_src_msg=self.two_src_msg,
            nax_mxfp8=nax_mxfp8, nax_attn=nax_attn, moe_mode=moe_mode,
            include_commit_buf=include_commit_buf, mix_up_row_batch=mix_up_row_batch,
            export_lse=export_lse, bma_head=bma_head, unpadded_vocab_size=self.unpadded_vocab_size,
            logit_temperature=self.logit_temperature, bma_config=bma_config, bma_groups=bma_groups,
            target_cores=target_cores, mix_up_nax=mix_up_nax, use_unified_attn=use_unified_attn,
            use_w32_small_m=use_w32_small_m,
            use_b1_pass2=use_b1_pass2, b1_router_mode=b1_router_mode, b1_fuse_mix_norm=b1_fuse_mix_norm,
            b1_nvfp4_variant=b1_nvfp4_variant, b1_dag_sched=b1_dag_sched, b1_fast_mix_down=b1_fast_mix_down,
            b1_fuse_qkv=b1_fuse_qkv, b1_fuse_oproj=b1_fuse_oproj, b1_fuse_moe_conv=b1_fuse_moe_conv,
            attn_suffix_min=attn_suffix_min, attn_suffix_max=attn_suffix_max,
            attn_stream_counts=attn_stream_counts, certify_moe_partition=certify_moe_partition)
        self.use_w32_small_m = "spec_r1_shared" in plans
        self.use_b1_pass2 = bool(self.use_w32_small_m and use_b1_pass2 and not nax_mxfp8
                                 and self.config.expert_dim == 1152)
        # Only expert run grids depend on a partially filled logical bucket.
        # Keep the scan split count, merge geometry and fixed ABI pack intact.
        self._run_overrides = _scalar_run_overrides(plans, moe_mode)
        if self.use_w32_small_m:
            for m in _SMALL_BUCKETS:
                plan, = plans[f"spec_r{m}_shared"]
                for live in range(1, m):
                    self._run_overrides[m, live] = {
                        op.op_id: (op.grid[0], 8*live, 1)
                        for epoch in plan.epochs for op in epoch.ops
                        if op.kernel_id.startswith(("w32_nvfp4_", "ms_mxfp8_"))}
        self.runner = runner or Metal4Runner()
        self.compiled = self.runner.compile_buckets((), mode="direct_m4", named_plans=plans)
        self.slots = self.compiled.plans[0].slots
        self.rcb = make_rcb(pos=0, active_M=1, bucket_M=1, tokens=(0,),
                            max_ctx=max_ctx, flash_splits=16).pack()
        tensors = {name: weights.tensors[name] for name in weight_specs(self.config)}
        tensors["visits"] = _visit_table(self.config)
        if _uses_map162(moe_mode, self.max_rows):
            pairs = build_map162_tables()[1].ravel()
            tensors["map162_pairs"] = np.pad(pairs, (0, _PAIR_BYTES-pairs.size))
        self.bindings = {}
        for slot in self.slots:
            if slot.storage is not StorageClass.WEIGHT_RO:
                self.bindings[slot.slot_id] = ("owned", "shared", None)
                continue
            if slot.name.endswith("_row"):
                panel = tensors[slot.name.removesuffix("_row")]
                if not isinstance(panel, np.ndarray) and not hasattr(panel, "dtype"):
                    panel = np.frombuffer(panel, dtype=np.int8)
                x = repack_panel64_to_row_major(panel, *slot.shape)
            elif slot.name.startswith("oproj_sk"):
                x = np.array([int(slot.name.removeprefix("oproj_sk")), 0, 0, 0], np.uint32)
            else:
                x = tensors[slot.name]
            if isinstance(x, np.ndarray):
                buf = self.runner.ext.alloc_weight_buffer(slot.nbytes)
                try:
                    with memoryview(buf) as dst:
                        dst[:] = memoryview(np.ascontiguousarray(x)).cast("B")
                finally:
                    if slot.name.endswith("_row"):
                        x.fill(0)
                buf.seal()
                x = buf
            if not hasattr(x, "__dlpack__"):
                x = ("weight_buf", x, None)
            self.bindings[slot.slot_id] = x

    def open_episode(self):
        return InklingMSpecEpisode(self)


class InklingMSpecEpisode:
    """Single-owner synchronous episode with at most one pending verification."""

    def __init__(self, engine):
        self.engine = engine
        self.slots = engine.slots
        self._io = {s.name: s.slot_id for s in self.slots if s.storage is StorageClass.CTRL_IO}
        self.positions = [0] * engine.max_batch
        self.chunk_prefill = getattr(engine, "chunk_prefill", False)
        self.max_rows = resolve_max_rows(engine.max_batch, getattr(engine, "max_rows", None),
                                         chunk_prefill=self.chunk_prefill)
        self._all_slots = (1 << engine.max_batch) - 1
        self.pack_map162_ms = 0.
        self.active_mask = self.prefix_len = self.wipe_seq = 0
        self._pending = self.last_receipt = self.wipe_receipt = None
        self._lease = engine.runner.open_episode(engine.compiled, engine.bindings)
        self.session = self._lease.__enter__()
        try:
            self._wipe(self._all_slots, bool(engine.shared_prefix_cap))
            if _uses_map162(engine.moe_mode, self.max_rows) and engine.config.mxfp8_start_layer > 0:
                start = perf_counter()
                self._dispatch("pack_map162")
                self.pack_map162_ms = 1000 * (perf_counter() - start)
        except BaseException:
            self._release()
            raise

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, *exc):
        self.close()

    def _live(self):
        if self.session.closed:
            raise RuntimeError("episode is closed")

    @property
    def external_queue_crossings(self):
        return self.session.external_queue_crossings

    def _dispatch(self, kind, *, profile=False, grid_overrides=None):
        options = {"grid_overrides": grid_overrides} if grid_overrides else {}
        ticket = self.session.submit(1, self.engine.rcb, plan_kind="spec_"+kind,
                                     sync=True, profile=profile, **options)
        if ticket is not None:
            self.session.wait(ticket)

    def _wipe(self, mask, prefix=False):
        self._pending = None
        self.last_lse = self.last_bma_out = None
        self.wipe_seq += 1
        req = SpecWipeCtrl(mask, int(prefix), self.wipe_seq)
        try:
            self.session.write_slot_bytes(2, req.pack())
            self._dispatch("wipe_slot")
            ack = SpecWipeCtrl.unpack(self.session.read_slot_bytes(2))
            if ack != replace(req, verified_seq=self.wipe_seq):
                raise RuntimeError("GPU slot wipe failed verification")
            return ack
        finally:
            # A partial retirement also clears scratch and the entire forest.
            self.session.write_slot_bytes(1, bytes(SPEC_CTRL_BYTES))

    def _prefix_copy(self, req):
        self.session.write_slot_bytes(2, req.pack())
        self._dispatch("prefix_copy")

    def admit_slot(self, s, pos=0):
        self._live()
        s, pos = _slot(s, self.engine.max_batch), index(pos)
        if self.engine.suffix_kv and not self.prefix_len:
            raise ValueError("suffix KV requires set_shared_prefix before admission")
        if self.active_mask >> s & 1 or not 0 <= pos < self.engine.max_ctx:
            raise ValueError("admission requires a free slot and valid position")
        if self.prefix_len and pos not in (0, self.prefix_len):
            raise ValueError("shared streams must start at the end of the prefix")
        try:
            if self.prefix_len:
                pos = self.prefix_len
                self._prefix_copy(SpecWipeCtrl(op_code=2, dst_slot=s, prefix_len=pos))
            self.positions[s] = pos
            self.active_mask |= 1 << s
        except BaseException:
            self.close()
            raise

    def retire_slot(self, s):
        self._live()
        s = _slot(s, self.engine.max_batch)
        if not self.active_mask >> s & 1:
            raise ValueError("slot is not admitted")
        try:
            ack = self._wipe(1 << s)
            self.positions[s] = 0
            self.active_mask &= ~(1 << s)
            return ack
        except BaseException:
            self.close()
            raise

    def _prefix_mask(self, slots, length):
        if (self.prefix_len or not 0 < length <= self.engine.shared_prefix_cap
                or length >= self.engine.max_ctx):
            raise ValueError("expected a valid shared prefix")
        return slots_to_dst_mask(slots, max_batch=self.engine.max_batch)

    def _admit_shared_slots(self, slots, length):
        self._live()
        length = index(length)
        mask = self._prefix_mask(slots, length)
        if self.active_mask & mask:
            raise ValueError("shared admission requires free slots")
        try:
            self._prefix_copy(SpecWipeCtrl(op_code=2, prefix_len=length, dst_mask=mask))
            self.prefix_len = length
            for s in range(self.engine.max_batch):
                if mask & (1 << s):
                    self.positions[s] = length
            self.active_mask |= mask
        except BaseException:
            # An interrupt can arrive after the GPU copy, midway through slot updates.
            self.prefix_len = self.active_mask = 0
            self.positions = [0] * self.engine.max_batch
            self.close()
            raise

    def set_shared_prefix(self, prefix_len, dst_slots):
        """Admit streams after the caller has populated shared slots 7, 8 and 9."""
        self._live()
        if not self.engine.suffix_kv or self.active_mask:
            raise ValueError("direct prefix installation requires an empty suffix KV episode")
        self._admit_shared_slots(dst_slots, prefix_len)

    def install_shared_prefix(self, source_slot, prefix_len, dst_slots):
        self._live()
        if self.engine.suffix_kv:
            raise ValueError("suffix KV requires direct staging and set_shared_prefix")
        src = _slot(source_slot, self.engine.max_batch)
        length, slots = index(prefix_len), tuple(dst_slots)
        # Reject invalid targets before promotion. The source can be reused after retirement.
        self._prefix_mask(slots, length)
        if self.active_mask != 1 << src or self.positions[src] != length:
            raise ValueError("expected a single private prefix")
        try:
            self._prefix_copy(SpecWipeCtrl(op_code=1, src_slot=src, prefix_len=length))
            self.retire_slot(src)
            self._admit_shared_slots(slots, length)
        except BaseException:
            self.close()
            raise

    def _validate_output(self, ctrl, data, *, submitted=None):
        try:
            # Compare against the validated snapshot, allowing writes only to
            # the three output fields. Inactive poison can include NaNs.
            data = bytes(data)
            if submitted is None:
                submitted = ctrl.pack()
            if (len(data) != SPEC_CTRL_BYTES
                    or data[:_ROWS_OFFSET] != submitted[:_ROWS_OFFSET]):
                raise ValueError("control metadata changed")
            outputs = []
            for start in range(_ROWS_OFFSET, SPEC_CTRL_BYTES, _ROW.size):
                end = start + _ROW.size
                if (data[start:start+28] != submitted[start:start+28]
                        or data[start+40:end] != submitted[start+40:end]):
                    raise ValueError("row metadata changed")
                outputs.append(_OUTPUT.unpack_from(data, start+28))
            out = SpecOut(*zip(*outputs))
            vocab = getattr(self.engine, "unpadded_vocab_size", self.engine.config.vocab_size)
            out._validate(ctrl.live_rows, vocab)
            return out
        except (ValueError, TypeError, struct.error) as exc:
            raise RuntimeError("Invalid native speculative output") from exc

    def read_lse(self) -> tuple:
        self._live()
        if self.last_lse is None:
            raise RuntimeError("no log normalizers available")
        return self.last_lse

    def read_bma_out(self) -> BMAOut:
        self._live()
        if self.last_bma_out is None:
            raise RuntimeError("no mixture outputs available")
        return self.last_bma_out

    def _read_head_outputs(self, live_rows, out, bma_ctrl):
        vocab = self.engine.unpadded_vocab_size
        lse = mixture = raw = None
        ok = False
        try:
            if any(token >= vocab for token in out.out_token[:live_rows]):
                raise ValueError("speculative output points into vocabulary padding")
            raw = self.session.read_slot_bytes(self._io["lse_out"])
            lse = _LSE.unpack(raw)
            raw = None
            for r, value in enumerate(lse):
                if r >= live_rows:
                    valid = value == 0
                else:
                    valid = isnan(value) if out.nonfinite[r] else isfinite(value)
                if not valid:
                    raise ValueError("invalid row log normalizer")
            if bma_ctrl is not None:
                raw = self.session.read_slot_bytes(self._io["bma_out"])
                mixture = BMAOut.unpack(raw)
                raw = None
                mixture._validate(bma_ctrl.n_groups, vocab)
                self.last_bma_out = mixture
            self.last_lse = lse
            ok = True
        except (ValueError, TypeError, struct.error):
            ok = False
        finally:
            raw = lse = mixture = None
        if not ok:
            raise RuntimeError("Invalid native speculative head output") from None

    def verify_step(self, ctrl: SpecCtrl, *, bma_ctrl: BMACtrl | None = None,
                    profile=False) -> SpecOut:
        self._live()
        data = packed = out = None
        try:
            # Keep an immutable snapshot even when a caller supplied mutable sequences.
            data = ctrl.pack()
            ctrl = SpecCtrl.unpack(data)
            if (ctrl.max_ctx != self.engine.max_ctx or ctrl.prefix_len != self.prefix_len
                    or ctrl.chunk_prefill != self.chunk_prefill
                    or ctrl.n_streams > self.engine.max_batch
                    or ctrl.bucket_rows > self.max_rows
                    or self.engine.suffix_kv and not self.prefix_len
                    or ctrl.save_for_commit and not self.engine.include_commit_buf):
                raise ValueError("control disagrees with the episode")
            c = self.engine.config
            end = self.engine.max_ctx
            if self.engine.suffix_kv:
                end -= self.engine.shared_prefix_cap - self.prefix_len
            if self.prefix_len and any(
                    ctrl.stream_count[s] and ctrl.stream_base_pos[s] - self.prefix_len
                    < getattr(self.engine, "attn_suffix_min", 0) for s in range(ctrl.n_streams)):
                raise ValueError("live stream violates attention suffix minimum")
            for row in ctrl.rows[:ctrl.live_rows]:
                s = row.stream
                if (not self.active_mask >> s & 1 or self.positions[s] != ctrl.stream_base_pos[s]
                        or row.pos >= end
                        or row.token >= c.vocab_size or row.token in c.terminal_tokens
                        or row.out_token != -1 or row.nonfinite):
                    raise ValueError("invalid token, output sentinel or stream state")
            if "bma_ctrl" in self._io:
                if bma_ctrl is None:
                    bma_ctrl = BMACtrl()
                if type(bma_ctrl) is not BMACtrl:
                    raise ValueError("expected a mixture control")
                if bma_ctrl.n_groups > getattr(self.engine, "bma_groups", R_MAX):
                    raise ValueError("mixture exceeds compiled group capacity")
                packed = bma_ctrl.pack()
                if any(r >= ctrl.live_rows for group in bma_ctrl.groups for r in group.row_ids):
                    raise ValueError("mixture refers to an inactive row")
                self.session.write_slot_bytes(self._io["bma_ctrl"], packed)
                packed = None
            elif bma_ctrl is not None:
                raise ValueError("mixture head is disabled")
            bucket = ctrl.bucket_rows
            small = getattr(self.engine, "use_w32_small_m", False)
            if (small and self.prefix_len and bucket == 16 and 0 < ctrl.live_rows <= 8
                    and all(ctrl.stream_count[:ctrl.n_streams])):
                # Existing callers still describe the physical 16-row panel.
                bucket = logical_bucket_for_live_rows(ctrl.live_rows)
                ctrl = replace(ctrl, bucket_rows=bucket)
                data = ctrl.pack()
            overrides = None
            if bucket in _SMALL_BUCKETS:
                if not small:
                    raise ValueError("small shared tape is unavailable")
                validate_sub16_spec_ctrl(ctrl, physical_rows_cap=self.max_rows)
                overrides = self.engine._run_overrides.get((bucket, ctrl.live_rows))
            else:
                overrides = getattr(self.engine, "_run_overrides", {}).get(
                    (bucket, bool(self.prefix_len), ctrl.live_rows))
            self.session.write_slot_bytes(1, data)
            self._dispatch(f"r{bucket}" + ("_shared" if self.prefix_len else ""),
                           profile=profile, grid_overrides=overrides)
            out = self._validate_output(ctrl, self.session.read_output(), submitted=data)
            data = None
            if "lse_out" in self._io:
                self._read_head_outputs(ctrl.live_rows, out, bma_ctrl)
            self.last_receipt = self.session.last_receipt
            self._pending = (ctrl, out) if ctrl.save_for_commit else None
            return out
        except BaseException:
            data = packed = out = ctrl = bma_ctrl = None
            self.close()
            raise

    def commit_accepted(self, accepted_chain_by_slot, *, profile=False):
        """Consume one saved round. Each chain contains physical row IDs, root first."""
        self._live()
        if self._pending is None:
            raise RuntimeError("commit requires a saved verification")
        ctrl, out = self._pending
        if ctrl.chunk_prefill and set(accepted_chain_by_slot) != {0}:
            raise ValueError("prefill must commit the entire stream")
        counts = list(_ZERO)
        ids = [_EMPTY_PATH] * _STREAMS
        for slot, values in accepted_chain_by_slot.items():
            s = _slot(slot, self.engine.max_batch)
            chain = tuple(map(index, values))
            if ctrl.chunk_prefill and chain != tuple(range(ctrl.live_rows)):
                raise ValueError("prefill must commit all rows in order")
            if not chain:
                continue
            if (not self.active_mask >> s & 1
                    or self.positions[s] != ctrl.stream_base_pos[s]
                    or any(not 0 <= r < ctrl.live_rows or out.nonfinite[r] for r in chain)):
                raise ValueError("invalid or stale accepted rows")
            if not ctrl.chunk_prefill:
                last = ctrl.rows[chain[-1]]
                if len(chain) > 16 or last.stream != s or last.anc[:last.anc_len] != chain:
                    raise ValueError("accepted rows must form one complete same-slot path")
                ids[s] = chain + _EMPTY_PATH[len(chain):]
            counts[s] = len(chain)

        # The commit kernel reads a subset of the original forest. Do not
        # compact the rows: the saved scratch arrays are indexed by original ID.
        self._pending = None
        if not any(counts):
            return
        data = bytearray(ctrl.pack())
        try:
            _COUNTS.pack_into(data, _COUNTS_OFFSET, *counts)
            for s, chain in enumerate(ids):
                _IDS.pack_into(data, _IDS_OFFSET + _IDS.size*s, *chain)
            self.session.write_slot_bytes(1, bytes(data))
            self._dispatch("commit", profile=profile)
            for s, count in enumerate(counts):
                if count:
                    self.positions[s] += count
        except BaseException:
            self.close()
            raise
        finally:
            data[:] = bytes(len(data))

    def _release(self):
        self._lease.__exit__(None, None, None)
        self.wipe_receipt = self.session.wipe_receipt
        self._check_receipt()

    def _check_receipt(self):
        receipt = self.wipe_receipt
        expected = {s.slot_id for s in self.slots if s.storage is not StorageClass.WEIGHT_RO}
        expected_bytes = sum(s.nbytes for s in self.slots if s.slot_id in expected)
        if not (receipt and receipt.verified_zero and receipt.residency_detached
                and set(receipt.wiped_slots) == expected and receipt.wiped_bytes >= expected_bytes
                and receipt.verify_zero_status == receipt.allocation_count == 0
                and not receipt.quarantine_triggered):
            raise RuntimeError("episode teardown failed verification")
        return receipt

    def close(self):
        self._pending = self.last_lse = self.last_bma_out = None
        if not self.session.closed:
            # Native close retires work, wipes and verifies every mutable slot
            # and the RCB ring, then detaches residency or pins failed leases.
            self._release()
            return self.wipe_receipt
        return self._check_receipt()
