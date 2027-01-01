"""Native Inkling decoding. The runner's M stays at one. Only the separate
640-byte control block describes the compact batch of physical streams.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, prod
from numbers import Real
from operator import index
import struct
from typing import Mapping

import numpy as np

from ...lower.execution_plan import (
    AccessMode, BarrierKind, BufferBinding, BufferSlot, EpochStep, KernelArtifactRef,
    LaunchNode, StorageClass, build_execution_plan, make_rcb,
)
from . import inkling_ms_kernels as msl
from .inkling_ms_hf import is_inkling_checkpoint, load_snapshot, rot128_pack_col_panel_i8
from .runner import Metal4Runner

BUCKETS = (1, 3, 4, 8, 16)
_ZERO = (0,) * 16
_EMPTY = (-1,) * 16
_HEADER = struct.Struct("<32I")
_RECORD = struct.Struct("<IiIIIifI")
_WIPE = struct.Struct("<10I88x")


@dataclass(frozen=True)
class InklingMSConfig:
    d_model: int = 2304
    vocab_size: int = 200058
    n_layers: int = 24
    loop_start: int = 6
    loop_end: int = 18
    loop_passes: int = 3
    n_heads: int = 24
    kv_heads: int = 8
    head_dim: int = 128
    sliding_window: int = 1024
    n_experts: int = 128
    top_k: int = 8
    expert_dim: int = 1152
    n_layers_per_attn_res_block: int = 6
    rms_norm_eps: float = 1.e-6
    gate_softcap: float = 7.
    up_softcap: float = 7.
    final_logit_softcap: float = 30.
    route_scale: float = 2.5
    qk_l2_clip_threshold: float = 8.
    rel_l2_clip_threshold: float = 3.
    log_scaling_n_floor: float = 128.
    log_scaling_alpha: float = .2
    layer_types: tuple[str, ...] = ()
    mxfp8_start_layer: int = 20
    has_conv_bias: bool = True
    dynamic_conv_layers: tuple[int, ...] | None = None
    rel_extents: tuple[int, ...] = ()
    fast_scale_safe: tuple[tuple[bool, bool], ...] = ()
    terminal_tokens: tuple[int, ...] | None = None
    logit_temperature: float = 1.0

    def __post_init__(self):
        n = self.n_layers
        if not (0 < self.loop_start < self.loop_end <= n and self.loop_passes >= 1
                and self.n_layers_per_attn_res_block > 0 and self.n_blocks < 32
                and self.head_dim == 128 and 0 < self.kv_heads <= self.n_heads
                and self.n_heads % self.kv_heads == 0 and self.n_heads // self.kv_heads <= 3
                and 256 <= self.d_model <= 4096 and self.d_model % 128 == 0
                and self.expert_dim > 0 and self.expert_dim % 128 == 0 and 0 < self.vocab_size <= 1 << 31
                and 8 == self.top_k <= self.n_experts <= 128
                and self.sliding_window > 0 and not self.sliding_window & (self.sliding_window - 1)):
            raise ValueError("unsupported Inkling geometry")
        # Expert weight offsets are wide, but the row and routed activation indices are uint.
        if self.expert_dim * max(2 * self.n_experts, 16 * self.top_k) > 1 << 32:
            raise ValueError("expert row or activation index exceeds uint32")
        if not all(isfinite(v) and v > 0 for v in (
            self.rms_norm_eps, self.gate_softcap, self.up_softcap, self.final_logit_softcap,
            self.route_scale, self.qk_l2_clip_threshold, self.rel_l2_clip_threshold,
            self.log_scaling_n_floor,
        )) or not isfinite(self.log_scaling_alpha):
            raise ValueError("invalid normalization constants")
        if (isinstance(self.logit_temperature, (bool, np.bool_, np.timedelta64))
                or not isinstance(self.logit_temperature, Real)):
            raise ValueError("logit_temperature must be a finite positive real number")
        temp = float(self.logit_temperature)
        if not isfinite(temp) or temp <= 0.0:
            raise ValueError("logit_temperature must be a finite positive real number")
        tiny = float(np.finfo(np.float32).tiny)
        with np.errstate(over="ignore", under="ignore"):
            temp_f32 = float(np.float32(temp))
            inv_f32 = float(np.float32(1.0 / temp))
            soft_out = float(np.float32(self.final_logit_softcap / temp))
            quad = float(np.float32(4.0 * soft_out))
        if not (isfinite(temp_f32) and temp_f32 >= tiny
                and isfinite(inv_f32) and inv_f32 >= tiny
                and isfinite(soft_out) and soft_out >= tiny and isfinite(quad)):
            raise ValueError("logit_temperature overflows or underflows float32 softcap")
        object.__setattr__(self, "logit_temperature", temp)
        terminals = self.terminal_tokens
        if terminals is None:
            terminals = (199998, 199999, 200006) if self.vocab_size > 200006 else ()
        if not isinstance(terminals, tuple) or any(
                type(t) is not int or not 0 <= t < self.vocab_size for t in terminals):
            raise ValueError("invalid terminal tokens")
        object.__setattr__(self, "terminal_tokens", terminals)
        kinds = self.layer_types or tuple("hybrid" if (i+1) % 6 == 0 or i == n-1
                                          else "hybrid_sliding" for i in range(n))
        dynamic = self.dynamic_conv_layers
        if dynamic is None:
            dynamic = tuple(i for i, k in enumerate(kinds) if k != "hybrid_sliding")
        extents = self.rel_extents or (self.sliding_window,) * n
        flags = self.fast_scale_safe or ((False, False),) * n
        if (len(kinds) != n or len(extents) != n or len(flags) != n or min(extents) < 1
                or any(i not in range(n) for i in dynamic) or any(len(p) != 2 for p in flags)):
            raise ValueError("invalid physical layer metadata")
        for name, value in (("layer_types", kinds), ("rel_extents", extents),
                            ("fast_scale_safe", flags), ("dynamic_conv_layers", dynamic)):
            object.__setattr__(self, name, tuple(value))

    @property
    def n_blocks(self):
        return (self.n_layers - 1) // self.n_layers_per_attn_res_block + 1

    @property
    def visits(self):
        return (tuple(range(self.loop_start)) +
                tuple(range(self.loop_start, self.loop_end)) * self.loop_passes +
                tuple(range(self.loop_end, self.n_layers)))

    def sliding(self, i):
        return self.layer_types[i] == "hybrid_sliding"

    @property
    def n_slid_visits(self):
        return sum(map(self.sliding, self.visits))

    @property
    def kv_width(self):
        return self.kv_heads * 128

    @property
    def conv_width(self):
        return 2 * (self.kv_width + self.d_model)


@dataclass(frozen=True)
class InklingMSCtrl:
    B_bucket: int = 1
    active_mask: int = 1
    pos: tuple = _ZERO
    token: tuple = _EMPTY
    mode_flags: int = 0
    prefix_len: int = 0
    round_seq: int = 0
    max_ctx: int = 4096
    seed_lo: tuple = _ZERO
    seed_hi: tuple = _ZERO
    sampler_step: tuple = _ZERO
    out_token: tuple = _EMPTY
    out_score: tuple = (0.,) * 16
    nonfinite: tuple = _ZERO
    abi_version: int = 1

    @property
    def active_count(self):
        return self.active_mask.bit_count()

    @property
    def compact_to_slot(self):
        return tuple(i for i in range(16) if self.active_mask >> i & 1) + _ZERO[self.active_count:]

    def pack(self):
        if (self.abi_version != 1 or self.B_bucket not in BUCKETS
                or not 0 < self.active_mask < 65536 or self.active_count > self.B_bucket
                or self.mode_flags not in (0, 1) or bool(self.prefix_len) != bool(self.mode_flags)
                or not 0 <= self.prefix_len < self.max_ctx):
            raise ValueError("invalid stream control header")
        fields = (self.pos, self.token, self.seed_lo, self.seed_hi, self.sampler_step,
                  self.out_token, self.out_score, self.nonfinite)
        if any(len(f) != 16 for f in fields):
            raise ValueError("expected sixteen physical records")
        data = bytearray(640)
        _HEADER.pack_into(data, 0, self.abi_version, self.B_bucket, self.active_count,
                          self.active_mask, self.mode_flags, self.prefix_len, self.round_seq,
                          self.max_ctx, *_ZERO[:8], *self.compact_to_slot)
        for s, record in enumerate(zip(*fields)):
            _RECORD.pack_into(data, 128 + 32*s, *record)
        return bytes(data)

    @classmethod
    def unpack(cls, data):
        if len(data) != 640:
            raise ValueError("expected 640 bytes")
        h = _HEADER.unpack_from(data)
        p, t, *extra = zip(*_RECORD.iter_unpack(data[128:]))
        ctrl = cls(h[1], h[3], p, t, *h[4:8], *extra, h[0])
        if (h[2] != ctrl.active_count or any(h[8:16]) or h[16:] != ctrl.compact_to_slot
                or h[0] != 1 or h[1] not in BUCKETS or h[2] > h[1] or not 0 < h[3] < 65536
                or h[4] != int(bool(h[5])) or h[5] >= h[7]):
            raise ValueError("corrupt compact mapping")
        return ctrl


@dataclass(frozen=True)
class InklingMSWipeCtrl:
    wipe_mask: int = 0
    wipe_prefix_flag: int = 0
    wipe_seq: int = 0
    wipe_nonzero_u64: int = 0
    verified_seq: int = 0
    op_code: int = 0  # 0 wipe, 1 promote, 2 clone convolution history
    src_slot: int = 0
    dst_slot: int = 0
    prefix_len: int = 0

    def pack(self):
        if not 0 <= self.wipe_mask < 65536 or self.wipe_prefix_flag not in (0, 1):
            raise ValueError("invalid wipe selection")
        if (self.op_code not in (0, 1, 2) or not 0 <= self.src_slot < 16
                or not 0 <= self.dst_slot < 16 or not 0 <= self.prefix_len <= 1 << 29):
            raise ValueError("invalid prefix operation")
        return _WIPE.pack(self.wipe_mask, self.wipe_prefix_flag, self.wipe_seq,
                          self.wipe_nonzero_u64 & 0xffffffff, self.wipe_nonzero_u64 >> 32,
                          self.verified_seq, self.op_code, self.src_slot, self.dst_slot, self.prefix_len)

    @classmethod
    def unpack(cls, data):
        mask, prefix, seq, lo, hi, verified, *op = _WIPE.unpack(data)
        return cls(mask, prefix, seq, lo | hi << 32, verified, *op)


@dataclass(frozen=True)
class InklingMSOut:
    out_token: tuple = _EMPTY
    out_score: tuple = (0.,) * 16
    nonfinite: tuple = _ZERO


def _visit_table(c):
    """One aligned read-only descriptor per visit, shared by all bucket widths."""
    visits = np.zeros((len(c.visits), 32), np.uint32)
    counts = [0, 0]
    for v, i in enumerate(c.visits):
        sliding = c.sliding(i)
        iteration = ((v - c.loop_start) // (c.loop_end - c.loop_start)
                     if c.loop_start <= i < c.loop_end else 0)
        blocks, remainder = divmod(i, c.n_layers_per_attn_res_block)
        visits[v, :12] = (v, i, counts[sliding], sliding, iteration > 0,
                          i in c.dynamic_conv_layers, blocks + bool(remainder), not remainder,
                          4 * max(0, i - c.loop_start), c.rel_extents[i], *c.fast_scale_safe[i])
        counts[sliding] += 1
    return visits


def weight_specs(c):
    """Logical shapes and storage dtypes. BF16 is represented by uint16 on CPU."""
    d, h, f, e, kv = c.d_model, c.n_heads, c.expert_dim, c.n_experts, c.kv_width
    specs = {}

    def add(name, dtype, *shape):
        specs[name] = (dtype, shape)

    def panel(name, n, k):
        add(name, "int8", (n+63)//64, k, 64)
        add(name+"_scale", "float32", n)

    add("embedding", "bfloat16", c.vocab_size, d)
    add("embed_norm", "bfloat16", d)
    add("final_norm", "bfloat16", d)
    add("message_query", "float32", 4*(c.loop_end-c.loop_start), d)
    add("final_query", "float32", d)
    panel("head", c.vocab_size, d)
    for i in range(c.n_layers):
        p = f"{i}."
        planes = 1 if c.sliding(i) else 3
        panel(p+"q", h*273, d)
        panel(p+"k", kv, d)
        panel(p+"v", kv, d)
        panel(p+"o", d, h*128)
        add(p+"q_gain", "float32", h, 128)
        add(p+"rel_gain", "float32", h, 16)
        add(p+"rel_proj", "bfloat16", c.rel_extents[i], 16)
        add(p+"attn_query", "float32", planes, d)
        add(p+"attn_norm", "bfloat16", planes, d)
        add(p+"mlp_query", "float32", d)
        add(p+"mlp_norm", "bfloat16", d)
        add(p+"taps", "float32", 4, c.conv_width)
        add(p+"conv_bias", "float32", c.conv_width)
        if i in c.dynamic_conv_layers:
            add(p+"dyn_proj", "bfloat16", 2, c.kv_heads*4, d)
        if c.loop_start <= i < c.loop_end:
            add(p+"mix_down", "bfloat16", 4, 64, 2*d)
            add(p+"mix_up", "bfloat16", 4, 2*d, 64)
        add(p+"router", "bfloat16", e, d)
        add(p+"bias", "float32", e)
        nv = i < c.mxfp8_start_layer
        for name, n, k in (("gate", 2*f, d), ("down", d, f)):
            add(p+name+"_w", "uint32", e, n, k//(8 if nv else 4))
            add(p+name+"_s", "uint8", e, n, k//(16 if nv else 32))
            if nv:
                add(p+name+"_g", "float32", e)
    return specs


def _size(dtype):
    return 2 if dtype == "bfloat16" else np.dtype(dtype).itemsize


@dataclass(frozen=True)
class InklingMSWeights:
    config: InklingMSConfig
    tensors: Mapping

    def __post_init__(self):
        for key, (dtype, shape) in weight_specs(self.config).items():
            x = self.tensors[key]
            if getattr(x, "nbytes", None) != _size(dtype)*prod(shape):
                raise ValueError(f"wrong weight size for {key}, expected {dtype} {shape}")
            if hasattr(x, "dtype"):
                actual = str(x.dtype).split(".")[-1]
                if actual != dtype and not (dtype == "bfloat16" and actual == "uint16"):
                    raise ValueError(f"wrong weight dtype for {key}: {actual}")
                if tuple(k for k in x.shape if k != 1) != tuple(k for k in shape if k != 1):
                    raise ValueError(f"wrong weight geometry for {key}: {x.shape}, expected {shape}")

    @classmethod
    def from_hf_dir(cls, model_dir, *, ext=None) -> InklingMSWeights:
        """Load text weights into sealed Metal buffers or owned NumPy arrays."""
        return cls(*load_snapshot(model_dir, ext, InklingMSConfig))

    @classmethod
    def synthetic(cls, config, seed=1, force_routes=False):
        specs = weight_specs(config)
        if sum(_size(dt)*prod(sh) for dt, sh in specs.values()) > 128 << 20:
            raise ValueError("synthetic weights are limited to small test configurations")
        rng = np.random.default_rng(seed)
        tensors = {}
        for name, (dtype, shape) in specs.items():
            key = name.split(".")[-1]
            if dtype == "bfloat16":
                a = rng.standard_normal(shape, dtype=np.float32)
                a *= .025 if key != "embedding" else .5
                if key.endswith("norm"):
                    a += 1
                if key == "router" and force_routes:
                    a.fill(0)
                a = (a.view(np.uint32) >> 16).astype(np.uint16)
            elif dtype == "float32":
                a = rng.standard_normal(shape, dtype=np.float32) * .04
                if key.endswith("_scale"):
                    a.fill(.002)
                elif key.endswith("_gain"):
                    a.fill(1.)
                elif key.endswith("_g"):
                    a.fill(12.)
                elif key == "bias" and force_routes:
                    a.fill(0)
            elif dtype == "uint32":
                a = rng.integers(0, 2**32, shape, dtype=np.uint32)
                if int(name.split(".")[0]) >= config.mxfp8_start_layer:
                    a &= np.uint32(0xbfbfbfbf)
            elif dtype == "uint8":
                nv = int(name.split(".")[0]) < config.mxfp8_start_layer
                a = rng.integers(48 if nv else 120, 60 if nv else 124, shape, dtype=np.uint8)
            else:
                a = rng.integers(-24, 25, shape, dtype=np.int8)
            tensors[name] = a
        return cls(config, tensors)


def _slots(c, ctx, cap):
    slots = []
    storage = StorageClass

    def add(name, shape, dtype="uint8", kind=storage.EPISODE_RW):
        slots.append(BufferSlot(len(slots), name, kind, prod(shape)*_size(dtype),
                                4 if kind is storage.WEIGHT_RO else 128, dtype, shape,
                                kind is not storage.WEIGHT_RO))

    def kv(name, sliding, shared=False):
        n = c.n_slid_visits if sliding else len(c.visits) - c.n_slid_visits
        width = c.sliding_window if sliding else (cap if shared else ctx)
        add(name, (() if shared else (16,)) + (max(n, 1), 2, c.kv_heads, width, 128))

    for name, size in (("rcb", 256), ("inkling_ms_ctrl", 640), ("inkling_ms_wipe_ctrl", 128)):
        add(name, (size,), kind=storage.CTRL_IO)
    kv("kv_slid", True)
    kv("kv_glob", False)
    add("conv_hist", (16, len(c.visits), 3, c.conv_width), "float32")
    add("scratch", (msl.scratch_bytes(c),), kind=storage.SCRATCH_TEMP)
    if cap:
        kv("shared_kv_slid", True, True)
        kv("shared_kv_glob", False, True)
        add("shared_conv_hist", (len(c.visits), 3, c.conv_width), "float32")
    add("visits", (len(c.visits), 32), "uint32", storage.WEIGHT_RO)
    for name, (dtype, shape) in weight_specs(c).items():
        add(name, shape, dtype, storage.WEIGHT_RO)
    return tuple(slots)


def _split_k(c, b):
    target = {1: 6, 3: 4, 4: 4, 8: 4, 16: 2}[b]
    return max(n for n in range(1, target+1) if c.n_heads*4 % n == 0)


def build_inkling_ms_plans(config, *, max_ctx=4096, shared_prefix_cap=0, mix_up_row_batch: int = 4):
    """Build all direct tapes without allocating weights or accessing a device."""
    c = config
    if c.logit_temperature != 1.0:
        raise ValueError(
            "non-1.0 logit_temperature is only supported on speculative plans "
            "(build_inkling_ms_spec_plans)"
        )
    if c.n_heads * c.head_dim > 65536:
        raise ValueError("stock output projection K exceeds Metal dynamic_length_v limit of 65536")
    if not 0 <= shared_prefix_cap <= max_ctx or not 0 < max_ctx <= 1 << 29:
        raise ValueError("invalid context capacity")
    msl._validate_mix_up_row_batch(mix_up_row_batch)
    slots = _slots(c, max_ctx, shared_prefix_cap)
    ids = {s.name: s.slot_id for s in slots}
    source = msl.source(c, max_ctx, shared_prefix_cap, slots, mix_up_row_batch=mix_up_row_batch)
    read, write = AccessMode.READ, AccessMode.WRITE

    def tape(b, shared=False, *, prefix_copy=False):
        epochs, kernels = [], {}
        v = 0

        def launch(name, grid, threads, *args, label=None):
            entry = "ms_" + name
            dims = (threads, 1, 1)
            kernels[entry] = KernelArtifactRef(entry, entry, entry, source, False, dims)
            bindings = []
            for arg, key in enumerate(args):
                slot = ids[key] if isinstance(key, str) else key
                access = write if slot in (2, 6) or (slot == 1 and name == "pack") else read
                if prefix_copy:
                    access = write if slot in (5, 7, 8, 9) else read
                elif (not b and name.endswith("zero")) or (
                    slot in (3, 4, 5) and name in ("post_qkv", "oproj_reduce_conv_res",
                                                    "moe_reduce_conv_res")):
                    access = write
                bindings.append(BufferBinding(arg, slot, v*128 if key == "visits" else 0, access))
            op = LaunchNode(label or f"v{v}_{entry}", entry, grid + (1,)*(3-len(grid)),
                            dims, 0, tuple(bindings), uses_rcb=False)
            epochs.append(EpochStep(len(epochs), False, BarrierKind.NONE, (), (op,)))

        if prefix_copy:
            launch("prefix_copy", (256,), 256, 2, 3, 4, 5, 7, 8, 9)
        elif not b:
            args = (2, 3, 4, 5, 6) + ((7, 8, 9) if shared_prefix_cap else ())
            largest = max(slots[i].nbytes // (16 if i < 6 else 1) for i in args[1:])
            groups = min(256, (largest+2047)//2048)
            for phase in ("zero", "verify"):
                launch("wipe_slot_"+phase, (groups, 20 if shared_prefix_cap else 17), 256, *args)
        else:
            d, h, kv = c.d_model, c.n_heads, c.kv_heads
            sg = 4 if b in (3, 8) else 8
            sk = _split_k(c, b)
            common = (1, 6, "visits")
            launch("embed", (b,), 256, 1, 6, "embedding", "embed_norm")
            for v, i in enumerate(c.visits):
                p = f"{i}."
                sliding = c.sliding(i)
                mix = c.loop_start <= i < c.loop_end and v >= c.loop_end
                planes = 1 if sliding and not mix else 3

                def prepare(stage, count):
                    launch(stage+"_read", (count, b), 256, *common, p+stage+"_query")
                    if mix:
                        for part, tiles in (("down", 8), ("up", (d+7)//8)):
                            rows_grid = (b+mix_up_row_batch-1)//mix_up_row_batch if part == "up" else b
                            launch("mix_"+part, (tiles, rows_grid, count), 256, *common, p+"mix_"+part,
                                   label=f"v{v}_{stage}_mix_{part}")
                    launch(stage+"_norm", (count, 16), 256, *common, p+stage+"_norm")

                if i == c.loop_start:
                    if mix:
                        launch("messages", (4*(c.loop_end-c.loop_start), b), 256,
                               1, 6, "message_query")
                    launch("restore" if mix else "save", (b,), 256, 1, 6)
                prepare("attn", planes)
                launch(f"proj6_sg{sg}", ((273*h+63)//64 + 4*kv,), sg*32, *common,
                       p+"q", p+"q_scale", p+"k", p+"k_scale", p+"v", p+"v_scale")
                cache = 3 if sliding else 4
                launch("post_qkv", (h+2*kv, b), 32, *common, 5, cache, p+"q_gain",
                       p+"rel_gain", p+"taps", p+"conv_bias",
                       p+("dyn_proj" if i in c.dynamic_conv_layers else "attn_norm"))
                args = (*common, cache, cache+4 if shared else cache, p+"rel_proj")
                if sliding:
                    launch("sliding", (kv, b), 512, *args)
                else:
                    launch("glob_splits", (kv, b, 16), 32, *args)
                    launch("glob_fold", (h, b), 32, 1, 6)
                launch("rot128_quant_i8", (b,), 256, 1, 6)
                launch(f"oproj_sg{sg}", (d//64, sk), sg*32, 1, 6, p+"o")
                launch("oproj_reduce_conv_res", ((d+255)//256, b), 256, *common, 5,
                       p+"o_scale", p+"taps", p+"conv_bias")
                prepare("mlp", 1)
                launch("router_gemv", ((c.n_experts+3)//4, b), 128, 1, 6, p+"router")
                launch("router_top8_sort", (1,), 512, 1, 6, p+"bias")
                codec = "nvfp4" if i < c.mxfp8_start_layer else "mxfp8"
                for part, n in (("gate", c.expert_dim), ("down", d)):
                    base = p+part
                    tiles = n // (8 if part == "gate" else 16) if codec == "nvfp4" else n//4
                    launch(f"{codec}_{part}", (tiles, b*8), 128, *common, base+"_w",
                           base+"_s", base+"_g" if codec == "nvfp4" else p+"bias")
                launch("moe_reduce_conv_res", ((d+255)//256, b), 256, *common, 5,
                       p+"taps", p+"conv_bias")
            launch("final_read", (16,), 256, 1, 6, "final_query", "final_norm")
            launch(f"head_sg{sg}", ((c.vocab_size+63)//64,), sg*32, 1, 6, "head", "head_scale")
            launch("pack", (b,), 256, 1, 6)
        return (build_execution_plan(1, slots, epochs, kernels.values(), rcb_slot=0,
                                     out_slot=1, force_direct=True),)

    plans = {f"inkling_ms_b{b}": tape(b) for b in BUCKETS}
    if shared_prefix_cap:
        plans.update({f"inkling_ms_b{b}_shared": tape(b, True) for b in BUCKETS})
        plans["inkling_ms_prefix_copy"] = tape(0, prefix_copy=True)
    plans["inkling_ms_wipe_slot"] = tape(0)
    return plans


class InklingMultiStreamEngine:
    """Unbound program and immutable weights. All mutable storage is episode-local."""

    def __init__(self, weights, *, max_ctx, shared_prefix_cap=0, runner=None, mix_up_row_batch: int = 4):
        self.config = weights.config
        self.max_ctx = max_ctx
        self.shared_prefix_cap = shared_prefix_cap
        self.mix_up_row_batch = msl._validate_mix_up_row_batch(mix_up_row_batch)
        self.runner = runner or Metal4Runner()
        plans = build_inkling_ms_plans(self.config, max_ctx=max_ctx, shared_prefix_cap=shared_prefix_cap,
                                       mix_up_row_batch=mix_up_row_batch)
        self.compiled = self.runner.compile_buckets((), mode="direct_m4", named_plans=plans)
        self.slots = self.compiled.plans[0].slots
        self.rcb = make_rcb(pos=0, active_M=1, bucket_M=1, tokens=(0,),
                            max_ctx=max_ctx, flash_splits=16).pack()
        self.bindings = {}
        for slot in self.slots:
            if slot.storage is not StorageClass.WEIGHT_RO:
                self.bindings[slot.slot_id] = ("owned", "shared", None)
                continue
            x = _visit_table(self.config) if slot.name == "visits" else weights.tensors[slot.name]
            if isinstance(x, np.ndarray):
                buf = self.runner.ext.alloc_weight_buffer(slot.nbytes)
                with memoryview(buf) as dst:
                    dst[:] = memoryview(np.ascontiguousarray(x)).cast("B")
                buf.seal()
                x = buf
            if not hasattr(x, "__dlpack__"):
                x = ("weight_buf", x, None)
            self.bindings[slot.slot_id] = x

    def open_episode(self):
        return InklingMultiStreamEpisode(self)


def _slot(s):
    s = index(s)
    if not 0 <= s < 16:
        raise ValueError("invalid physical slot")
    return s


class InklingMultiStreamEpisode:
    """Single-owner synchronous session. A failed dispatch invalidates the episode."""

    def __init__(self, engine):
        self.engine = engine
        self.slots = engine.slots
        self.positions = list(_ZERO)
        self.last_receipt = None
        self.seq = self.wipe_seq = self.active_mask = self.prefix_len = 0
        self._lease = engine.runner.open_episode(engine.compiled, engine.bindings)
        self.session = self._lease.__enter__()
        self.wipe_receipt = None
        self._wipe(0xffff, bool(engine.shared_prefix_cap))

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

    def _dispatch(self, kind, *, profile=False):
        ticket = self.session.submit(1, self.engine.rcb, plan_kind="inkling_ms_"+kind,
                                     sync=True, profile=profile)
        if ticket is not None:
            self.session.wait(ticket)

    def _prefix_copy(self, req):
        self.session.write_slot_bytes(2, req.pack())
        self._dispatch("prefix_copy")

    def _wipe(self, mask, prefix=False):
        self.wipe_seq += 1
        req = InklingMSWipeCtrl(mask, int(prefix), self.wipe_seq)
        try:
            self.session.write_slot_bytes(2, req.pack())
            self._dispatch("wipe_slot")
            ack = InklingMSWipeCtrl.unpack(self.session.read_slot_bytes(2))
            if (ack.wipe_nonzero_u64 or ack.verified_seq != req.wipe_seq
                    or ack.wipe_seq != req.wipe_seq or ack.wipe_mask != mask
                    or ack.wipe_prefix_flag != req.wipe_prefix_flag):
                raise RuntimeError("GPU slot wipe failed verification")
            return ack
        except BaseException:
            self.close()
            raise

    def admit_slot(self, s, pos=0):
        self._live()
        s, pos = _slot(s), index(pos)
        if self.active_mask >> s & 1 or not 0 <= pos < self.engine.max_ctx:
            raise ValueError("admission requires a free slot and valid position")
        if self.prefix_len:
            if pos not in (0, self.prefix_len):
                raise ValueError("shared streams must start at the end of the prefix")
            pos = self.prefix_len
        try:
            if self.prefix_len:
                self._prefix_copy(InklingMSWipeCtrl(op_code=2, dst_slot=s, prefix_len=pos))
            self.positions[s] = pos
            self.active_mask |= 1 << s
        except BaseException:
            self.close()
            raise

    def retire_slot(self, s):
        self._live()
        s = _slot(s)
        if not self.active_mask >> s & 1:
            raise ValueError("slot is not admitted")
        try:
            ack = self._wipe(1 << s)
            self.session.write_slot_range(1, 128+32*s, bytes(32))
            self.positions[s] = 0
            self.active_mask &= ~(1 << s)
            return ack
        except BaseException:
            self.close()
            raise

    def clear_prefix(self):
        self._live()
        if self.active_mask or not self.prefix_len:
            raise ValueError("retire all shared streams before clearing their prefix")
        ack = self._wipe(0, True)
        self.prefix_len = 0
        return ack

    def read_state(self, s):
        """Diagnostic readback. Slots are returned in sliding, global, history order."""
        s = _slot(s)
        return tuple(self.session.read_slot_range(i, s*size, size)
                     for i in (3, 4, 5) for size in (self.slots[i].nbytes//16,))

    def route_runs(self):
        data = self.session.read_slot_range(6, 0, 4*(1+3*128))
        count, *runs = struct.unpack("<385I", data)
        if count > 128:
            raise RuntimeError("invalid route count")
        return tuple(zip(runs[:count], runs[128:128+count], runs[256:256+count]))

    def install_shared_prefix(self, source_slot, prefix_len, slots):
        """Promote one private prefill. Only live global rows enter shared storage."""
        self._live()
        src, length = _slot(source_slot), index(prefix_len)
        slots = tuple(map(_slot, slots))
        cap, ctx = self.engine.shared_prefix_cap, self.engine.max_ctx
        if (self.prefix_len or self.active_mask != 1 << src or self.positions[src] != length
                or not 0 < length <= cap or length >= ctx or not slots or len(set(slots)) != len(slots)):
            raise ValueError("expected a single private prefix and distinct destination slots")
        try:
            self._prefix_copy(InklingMSWipeCtrl(op_code=1, src_slot=src, prefix_len=length))
            self.retire_slot(src)
            self.prefix_len = length
            for s in slots:
                self.admit_slot(s, length)
        except BaseException:
            self.close()
            raise

    def _validate_output(self, ctrl, data):
        try:
            result = InklingMSCtrl.unpack(data)
        except (ValueError, TypeError, struct.error) as exc:
            raise RuntimeError("Invalid native step output") from exc
        if (result.round_seq != ctrl.round_seq or result.B_bucket != ctrl.B_bucket
                or result.active_mask != ctrl.active_mask or result.compact_to_slot != ctrl.compact_to_slot
                or result.pos != ctrl.pos):
            raise RuntimeError("Invalid native step output")
        for s, (token, score, flag) in enumerate(zip(result.out_token, result.out_score, result.nonfinite)):
            if ctrl.active_mask >> s & 1:
                valid = ((flag == 0 and 0 <= token < self.engine.config.vocab_size and isfinite(score))
                         or (flag == 1 and token == -1))
            else:
                valid = token == -1 and flag == 0 and score == 0
            if not valid:
                raise RuntimeError("Invalid native step output")
        return result

    def step(self, tokens, *, active_mask=None, bucket=None, positions=None, profile: bool | str = False):
        self._live()
        mask = self.active_mask if active_mask is None else index(active_mask)
        if not mask:
            return InklingMSOut()
        if mask & ~self.active_mask:
            raise ValueError("active mask includes an unadmitted slot")
        if bucket is None:
            bucket = next(b for b in BUCKETS if b >= mask.bit_count())
        ids, pos = list(_EMPTY), self.positions.copy()

        def supplied(values, s):
            return s in values if isinstance(values, Mapping) else s < len(values)

        for s in range(16):
            if mask >> s & 1:
                token = tokens[s]
                if isinstance(token, (bool, np.bool_)):
                    raise ValueError("boolean tokens are invalid")
                ids[s] = index(token)
                if positions is not None:
                    pos[s] = index(positions[s])
                if (not 0 <= ids[s] < self.engine.config.vocab_size
                        or ids[s] in self.engine.config.terminal_tokens
                        or not self.prefix_len <= pos[s] < self.engine.max_ctx
                        or pos[s] != self.positions[s]):
                    raise ValueError("invalid token or inconsistent stream position")
            else:
                # Keep representable poison values in inactive records for guard tests.
                if supplied(tokens, s):
                    ids[s] = index(tokens[s])
                if positions is not None and supplied(positions, s):
                    pos[s] = index(positions[s])
        ctrl = InklingMSCtrl(index(bucket), mask, tuple(pos), tuple(ids), int(bool(self.prefix_len)),
                             self.prefix_len, self.seq+1, self.engine.max_ctx)
        data = ctrl.pack()
        try:
            self.session.write_slot_bytes(1, data)
            self._dispatch(f"b{bucket}" + ("_shared" if self.prefix_len else ""), profile=profile)
            result = self._validate_output(ctrl, self.session.read_output())
            self.last_receipt = self.session.last_receipt
        except BaseException:
            self.close()
            raise
        self.seq += 1
        for s in ctrl.compact_to_slot[:ctrl.active_count]:
            self.positions[s] += 1
        return InklingMSOut(result.out_token, result.out_score, result.nonfinite)

    def close(self):
        if self.wipe_receipt is None:
            self._lease.__exit__(None, None, None)
            self.wipe_receipt = self.session.wipe_receipt
        receipt = self.wipe_receipt
        expected = set(self.engine.compiled.plans[0].wipe_slots)
        expected_bytes = sum(s.nbytes for s in self.slots if s.slot_id in expected)
        if not (receipt and receipt.verified_zero and receipt.residency_detached
                and set(receipt.wiped_slots) == expected and receipt.wiped_bytes >= expected_bytes
                and receipt.verify_zero_status == receipt.allocation_count == 0
                and not receipt.quarantine_triggered):
            raise RuntimeError("episode teardown failed verification")
        return receipt
