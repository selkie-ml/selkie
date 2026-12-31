"""Direct Metal 4.1 training tapes for the dense, recurrent Lane 2 block."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ...autodiff import (
    _PE6_COEFFS, MuonPE6ScheduleSpec, ProtectedRematPlan, RematPlan, TrainingGraph,
    VTiledLinearCESpec, _verify_protected_remat_descriptor, verify_muon_pe6_schedule,
    verify_protected_remat_plan, verify_training_graph, verify_vtiled_linear_ce_spec,
)
from ...contracts import require
from ...ir import AccessMode
from ...lower.execution_plan import (
    BarrierKind, BufferBinding, BufferSlot, EpochStep, ExecutionPlan, GridPolicy,
    KernelArtifactRef, LaunchNode, StorageClass, build_execution_plan, order_concurrent_ops,
    verify_execution_plan,
)


@dataclass(frozen=True, slots=True)
class Metal4TrainConfig:
    n_layers: int = 2
    loop_passes: int = 2
    d_model: int = 512
    n_heads: int = 8
    head_dim: int = 64
    ffn_dim: int = 2048
    vocab_size: int = 32768
    batch_size: int = 4
    seq_len: int = 512
    local_window: int = 128
    softcap: float = 0.
    ce_chunk: int = 512
    ce_v_tile: int = 4096
    activation_checkpointing: bool = False
    optimizer: str = "adamw"
    pe6_steps: int = 6
    concurrent_dx_dw: bool = True
    kv_groups: int | None = None
    null_sink: bool = True
    beta1: float = .9
    beta2: float = .95
    beta_muon: float = .95
    eps: float = 1e-8
    ema_poles: int = 2
    base_lr: float = .003
    ignore_index: int = -100
    max_norm: float | None = None

    def __post_init__(self):
        if self.kv_groups is None:
            object.__setattr__(self, "kv_groups", self.n_heads)
        dims = (self.n_layers, self.loop_passes, self.d_model, self.n_heads, self.head_dim,
                self.kv_groups, self.ffn_dim, self.vocab_size, self.batch_size, self.seq_len,
                self.local_window, self.ce_chunk, self.ce_v_tile)
        require(all(type(v) is int and 0 < v < 2**31 for v in dims), "invalid training dimensions")
        require(all(type(v) is bool for v in (self.null_sink,
                self.activation_checkpointing, self.concurrent_dx_dw)),
                "expected boolean training switches")
        # Document starts and MPP tensor dimensions/strides use signed int.
        # Large matrices are valid when each dimension fits separately.
        require(self.batch_size * self.seq_len < 2**31 and self.qkv_width < 2**31
                and 2 * self.ffn_dim < 2**31, "Metal training dimensions exceed int32")
        require(type(self.ignore_index) is int and -2**31 <= self.ignore_index < 2**31,
                "expected an int32 ignored label")
        require(self.n_heads % self.kv_groups == 0, "KV groups must divide query heads")
        require(self.optimizer in ("adamw", "muon_pe6", "hybrid_muon"), "unknown optimizer")
        require(type(self.pe6_steps) is int and 1 <= self.pe6_steps <= 6
                and type(self.ema_poles) is int and self.ema_poles in (0, 1, 2),
                "invalid PE6 or EMA schedule")
        require(all(0 <= x < 1 and np.float32(x) < 1 for x in (self.beta1, self.beta2, self.beta_muon)),
                "optimizer betas must be in [0, 1) after FP32 rounding")
        require(self.eps > 0 and self.base_lr >= 0 and self.softcap >= 0
                and all(math.isfinite(x) for x in (self.softcap, self.eps, self.base_lr)),
                "invalid training scalars")
        require(self.max_norm is None or 0 < self.max_norm <= 3.4028234663852886e38,
                "max_norm must be positive and fit FP32")

    @property
    def lanes(self):
        return 1

    @property
    def qkv_width(self):
        return (self.n_heads + 2 * self.kv_groups) * self.head_dim


@dataclass(frozen=True, slots=True)
class Metal4TrainTape:
    config: Metal4TrainConfig
    plan: ExecutionPlan
    backward_plan: ExecutionPlan
    param_shapes: Mapping[str, tuple[int, ...]]
    slots: Mapping[str, int]
    flops: int
    ce_only: bool
    pe6: Mapping[str, tuple[str, int]]
    strict_labels: bool = False


_HEADER = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct TrainCtrl {
    uint step;
    float lr, wd, b1, b2, bc1, bc2;
    uint valid_tokens;
};
inline bool finite_f32(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}
inline void flag_nonfinite(device float* loss) {
    device atomic_uint* flag = reinterpret_cast<device atomic_uint*>(loss + 1);
    atomic_store_explicit(flag, as_type<uint>(1.f), memory_order_relaxed);
}
inline float reduce_sum(float value, threadgroup float* buf, uint sg, uint lane) {
    float sub = simd_sum(value);
    if (lane == 0) buf[sg] = sub;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane < 8 ? buf[lane] : 0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}
"""
# Kernel argument types, their strides and the corresponding plan storage.
_LAYOUT = {
    "float": (4, "float32", ()), "float2": (8, "float32", (2,)),
    "bfloat": (2, "bf16", ()), "uint": (4, "uint32", ()), "int": (4, "int32", ()),
    "TrainCtrl": (32, "uint8", (32,)), "uchar": (1, "uint8", ()),
}


def _ceil(n, d):
    return (n + d - 1) // d


def _float(x):
    return f"{float(x)!r}f"


def _grid(n):
    return (_ceil(n, 256), 1, 1)


class _Builder:
    def __init__(self, cfg, ce_only=False):
        self.cfg, self.ce_only = cfg, ce_only
        self.n = cfg.batch_size * cfg.seq_len
        self.buffers, self.epochs = [], []
        self.launch_count = 0
        self.slots, self.params, self.kernels, self.pe6 = {}, {}, {}, {}
        self.written = set()
        self.flops = 0
        io = StorageClass.CTRL_IO
        self.slot("rcb", (256,), "uchar", io)
        self.slot("loss", (2,), "float", io)
        self.slot("ctrl", (1,), "TrainCtrl", io)
        self.slot("targets", (self.n,), "int", io)
        self.slot("x", (self.n, cfg.d_model), "bfloat", io)
        self.slot("dx", (self.n, cfg.d_model))
        self.param("lm_head", (cfg.vocab_size, cfg.d_model))

    def slot(self, name, shape, dtype="float", storage=StorageClass.SCRATCH_TEMP):
        i = self.slots.setdefault(name, len(self.buffers))
        nbytes = math.prod(shape) * _LAYOUT[dtype][0]
        require(nbytes < 2**63, f"Metal buffer byte range exceeds int64 for {name}")
        slot = BufferSlot(i, name, storage, nbytes, dtype=dtype, shape=shape)
        if i == len(self.buffers):
            self.buffers.append(slot)
        else:
            require(self.buffers[i] == slot, f"incompatible reuse of {name}")
        return name

    def param(self, name, shape):
        self.params[name] = shape
        self.slot("live." + name, shape, "bfloat", StorageClass.EPISODE_RW)
        self.slot("master." + name, shape, "float", StorageClass.EPISODE_RW)
        self.slot("grad." + name, shape)

    def launch(self, tag, args, body, grid, threads=256):
        require(all(0 < v < 2**32 for v in grid), f"Metal grid exceeds uint3 for {tag}")
        declarations, bindings = [], []
        for i, (var, ref, mode) in enumerate(args):
            # Slices use elements of the kernel argument type, including vector lanes.
            if isinstance(ref, str):
                name, offset, length = ref, 0, 0
            else:
                name, offset, length = (*ref, 0) if len(ref) == 2 else ref
            slot = self.buffers[self.slots[name]]
            stride = _LAYOUT[slot.dtype][0]
            const = "const " if mode == "r" else ""
            declarations.append(f"device {const}{slot.dtype}* {var} [[buffer({i})]]")
            access = AccessMode.READ if mode == "r" else AccessMode.WRITE
            bindings.append(BufferBinding(i, slot.slot_id, offset * stride, access, length * stride))
        signature = ",\n    ".join(declarations)
        source = f"""(
    {signature},
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
    ulong gid = ulong(group.x) * {threads}ul + tid;
    {body}
}}
"""
        dims = (threads, 1, 1)
        if source not in self.kernels:
            key = f"train_{tag}_{len(self.kernels)}"
            self.kernels[source] = KernelArtifactRef(
                key, key, key, _HEADER + "kernel void " + key + source, False, dims, 30)
        idx = len(self.epochs)
        # Grouping reuses epoch indices. Keep launch IDs unique and their lexical
        # tie-break order stable when verifying a separately rebuilt suffix.
        op = LaunchNode(f"{self.launch_count:010d}_{tag}", self.kernels[source].kernel_id, grid, dims, 0,
                        tuple(bindings), uses_rcb=False, grid_policy=GridPolicy.FIXED)
        self.launch_count += 1
        self.epochs.append(EpochStep(idx, False, BarrierKind.NONE, (), (op,)))

    def group_last(self, count):
        if self.cfg.concurrent_dx_dw and count > 1:
            epochs = self.epochs[-count:]
            ops = tuple(op for epoch in epochs for op in epoch.ops)
            self.epochs[-count:] = [replace(epochs[0], concurrent=True, ops=ops)]

    def gemm(self, tag, x, w, y, m, n, k, *, ta=False, tb=False, acc=False, batch=1,
             stride_a=None, stride_b=None, stride_c=None):
        """Direct-global A @ B, with tile coordinates in logical output order."""
        tm, tn = (128, 64) if ta else (64, 128)
        sa, sb, sc = stride_a or (m if ta else k), stride_b or (k if tb else n), stride_c or n
        require(max(m, n, k, sa, sb, sc) < 2**31, "MPP tensor dimensions and strides must fit int32")
        ao, ae = ("row", "rows, K") if ta else ("ulong(row) * SA", "K, rows")
        bo, be = ("ulong(col) * SB", "K, cols") if tb else ("col", "cols, K")
        if acc:
            epilogue = """
    auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, acc);
    #pragma unroll
    for (int j = 0; j < acc.get_capacity(); ++j) {
        if (acc.is_valid_element(j)) {
            auto idx = acc.get_multidimensional_index(j);
            int r = row + int(idx[1]), cl = col + int(idx[0]);
            if (r < M && cl < N) dst[ulong(r) * SC + cl] += acc[j];
        }
    }"""
        else:
            epilogue = """
    auto c = tensor(dst + ulong(row) * SC + col,
                    dextents<int, 2>{cols, rows}, array<int, 2>{1, SC});
    op.run(a, b, c);"""
        self.launch(tag, [("x", x, "r"), ("w", w, "r"), ("dst", y, "rw" if acc else "w")], f"""
    constexpr int M = {m}, N = {n}, K = {k}, SA = {sa}, SB = {sb}, SC = {sc};
    int row = int(group.y) * {tm}, col = int(group.x) * {tn};
    if (row >= M || col >= N) return;
    int rows = min({tm}, M - row), cols = min({tn}, N - col);
    ulong z = group.z;
    auto a = tensor(const_cast<device bfloat*>(x) + z * {k if ta else m} * SA + {ao},
                    dextents<int, 2>{{{ae}}}, array<int, 2>{{1, SA}});
    auto b = tensor(const_cast<device bfloat*>(w) + z * {n if tb else k} * SB + {bo},
                    dextents<int, 2>{{{be}}}, array<int, 2>{{1, SB}});
    dst += z * M * SC;
    constexpr auto desc = matmul2d_descriptor({tm}, {tn}, dynamic_length_v<int>,
                                               {str(ta).lower()}, {str(tb).lower()}, false);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<8>> op;
    {epilogue}
""", (_ceil(n, tn), _ceil(m, tm), batch))
        self.flops += 2 * m * n * k * batch

    def linear(self, name, x, out, tag="fwd"):
        n, k = self.params[name]
        self.slot(out, (self.n, n), "bfloat")
        self.gemm(tag, x, "live." + name, out, self.n, n, k, tb=True)
        return out

    def linear_vjp(self, name, x, dy, dx):
        n, k = self.params[name]
        self.slot(dx, (self.n, k), "bfloat")
        self.gemm("dx", dy, "live." + name, dx, self.n, k, n)
        acc = name in self.written
        self.gemm("dw_acc" if acc else "dw", dy, x, "grad." + name, n, k, self.n, ta=True, acc=acc)
        self.written.add(name)
        self.group_last(2)
        return dx

    def finish(self, *, strict_labels=False):
        _check_gradient(self, "dx")
        if self.ce_only:
            _check_gradient(self, "grad.lm_head")
        split = len(self.epochs)
        training_flops = self.flops
        if not self.ce_only:
            _optimizer(self)

        # Export canonical scalar dtypes, including the lanes of each vector
        # and the full byte width of the mixed-type control record.
        buffers = []
        for slot in self.buffers:
            _, dtype, suffix = _LAYOUT[slot.dtype]
            buffers.append(replace(slot, dtype=dtype, shape=slot.shape + suffix))

        def build(epochs):
            used = {op.kernel_id for e in epochs for op in e.ops}
            kernels = tuple(k for k in self.kernels.values() if k.kernel_id in used)
            return build_execution_plan(1, buffers, epochs, kernels, rcb_slot=self.slots["rcb"],
                                        out_slot=self.slots["loss"], force_direct=True, cache_line_bytes=128)

        plan = build(self.epochs)
        backward = plan if self.ce_only else build(self.epochs[:split])
        return Metal4TrainTape(self.cfg, plan, backward, MappingProxyType(self.params),
                               MappingProxyType(self.slots), training_flops, self.ce_only,
                               MappingProxyType(self.pe6), strict_labels=strict_labels)


def _weight_update(b, commits, name, *, decay, muon_args=(), muon_direction=None):
    """Stage FP32 candidates. No persistent writes until all candidates pass."""
    shape = b.params[name]
    count = math.prod(shape)
    candidate = b.slot("candidate." + name, shape)
    args = [("ctrl", "ctrl", "r"), ("g", "grad." + name, "r"),
            ("m", "m." + name, "r"), ("master", "master." + name, "r")]
    # Recompute cheap moments at commit to avoid a second copy of Adam state.
    if muon_direction is None:
        algo = "adamw"
        args.append(("v", b.slot("v." + name, shape, storage=StorageClass.EPISODE_RW), "r"))
        moments = """
    float grad = g[gid];
    float mt = ctrl->b1 * m[gid] + (1.f - ctrl->b1) * grad;
    float vt = ctrl->b2 * v[gid] + (1.f - ctrl->b2) * grad * grad;
"""
        direction = f"(mt / ctrl->bc1) / (sqrt(vt / ctrl->bc2) + {_float(b.cfg.eps)})"
        checks = ["finite_f32(vt)"]
        stores = ["v[gid] = vt;"]
    else:
        algo = "muon"
        moments = f"float mt = {_float(b.cfg.beta_muon)} * m[gid] + g[gid];"
        direction = muon_direction
        checks, stores = [], []
    checks.extend(("finite_f32(mt)", "finite_f32(w)", "finite_f32(float(bfloat(w)))"))
    ema = ""
    if b.cfg.ema_poles:
        ema = f"""
    float ratio = clamp({_float(b.cfg.base_lr)} / max(ctrl->lr, 1.e-8f), 1.f, 10.f);
    float alpha = 5.f * sqrt(ratio) / (float(ctrl->step) + 11.f);
"""
    for i in range(b.cfg.ema_poles):
        pole = f"ema{i}"
        slot = b.slot(f"{pole}.{name}", shape, storage=StorageClass.EPISODE_RW)
        args.append((pole, slot, "r"))
        ema += f"""
    float next_{pole} = {pole}[gid] + min(1.f, alpha / {1 + 2 * i}.f) * (w - {pole}[gid]);
"""
        checks.append(f"finite_f32(next_{pole})")
        stores.append(f"{pole}[gid] = next_{pole};")
    wd = "ctrl->wd" if decay else "0.f"
    b.launch(algo + "_candidate", [
        *args, *muon_args, ("candidate", candidate, "w"), ("loss", "loss", "rw"),
    ], f"""
    if (gid >= {count}ul) return;
    {moments}
    float direction = {direction};
    float w = master[gid] * (1.f - ctrl->lr * {wd}) - ctrl->lr * direction;
    {ema}
    candidate[gid] = w;
    if (!({" && ".join(checks)})) flag_nonfinite(loss);
    """, _grid(count))
    commit_args = [(var, slot, "r" if var in ("ctrl", "g") else "rw") for var, slot, _ in args]
    commits.append((algo + "_commit", [
        *commit_args, ("candidate", candidate, "r"), ("live", "live." + name, "w"),
        ("loss", "loss", "r"),
    ], f"""
    if (gid >= {count}ul || loss[1] != 0.f) return;
    {moments}
    float w = candidate[gid];
    {ema}
    master[gid] = w;
    live[gid] = bfloat(w);
    m[gid] = mt;
    {" ".join(stores)}
    """, _grid(count)))


def _pe6(b, prefix, shape, x, high, low):
    """Carry X in FP32 and use BF16 NAX with first-order rounding corrections.

    For A = H + L, keep HHᵀ + HLᵀ + LHᵀ in the Gram. A single cross
    product supplies both symmetric terms. Rounding X at each iteration
    would amplify spurious singular values in low-rank gradients.
    """
    batch, short, long = shape
    square = (batch, short, short)
    gram = b.slot(prefix + ".gram", square)
    cross = b.slot(prefix + ".cross", square)
    gram2 = b.slot(prefix + ".gram2", square)
    hi = b.slot(prefix + ".poly_hi", square, "bfloat")
    lo = b.slot(prefix + ".poly_lo", square, "bfloat")
    product = b.slot(prefix + ".product", shape)
    square_grid = (_ceil(short * short, 256), 1, batch)
    sym = f"""
    if (gid >= {short*short}ul) return;
    ulong base = ulong(group.z) * {short*short}ul;
    ulong i = base + gid;
    ulong j = base + (gid % {short}ul) * {short}ul + gid / {short}ul;
    float corrected = raw[i] + (term[i] + term[j]);
    """
    for a, beta, c in _PE6_COEFFS[:b.cfg.pe6_steps]:
        b.gemm("pe6_gram", high, high, gram, short, short, long, tb=True, batch=batch)
        b.gemm("pe6_gram_cross", high, low, cross, short, short, long, tb=True, batch=batch)
        b.launch("pe6_split_gram", [
            ("raw", gram, "rw"), ("term", cross, "r"), ("hi", hi, "w"), ("lo", lo, "w"),
        ], sym + """
    raw[i] = corrected;
    hi[i] = bfloat(corrected);
    lo[i] = bfloat(corrected - float(bfloat(corrected)));
    """, square_grid)
        b.gemm("pe6_gram2", hi, hi, gram2, short, short, short, batch=batch)
        b.gemm("pe6_gram2_cross", hi, lo, cross, short, short, short, batch=batch)
        b.launch("pe6_polynomial", [
            ("raw", gram2, "r"), ("term", cross, "r"), ("gram", gram, "r"),
            ("hi", hi, "w"), ("lo", lo, "w"),
        ], sym + f"""
    float p = {_float(beta)} * gram[i] + {_float(c)} * corrected;
    hi[i] = bfloat(p);
    lo[i] = bfloat(p - float(bfloat(p)));
    """, square_grid)
        b.gemm("pe6_product", hi, high, product, short, long, short, batch=batch)
        b.gemm("pe6_product_lo", hi, low, product, short, long, short, batch=batch, acc=True)
        b.gemm("pe6_product_cross", lo, high, product, short, long, short, batch=batch, acc=True)
        b.launch("pe6_iterate", [
            ("x", x, "rw"), ("product", product, "r"), ("hi", high, "w"), ("lo", low, "w"),
        ], f"""
    if (gid >= {short*long}ul) return;
    ulong i = ulong(group.z) * {short*long}ul + gid;
    float next_x = {_float(a)} * x[i] + product[i];
    x[i] = next_x;
    hi[i] = bfloat(next_x);
    lo[i] = bfloat(next_x - float(bfloat(next_x)));
    """, (_ceil(short * long, 256), 1, batch))


def _muon(b, commits, names, partials, offset, stride):
    rows, cols = b.params[names[0]]
    batch = len(names)
    short, long = sorted((rows, cols))
    count = rows * cols
    shape = (batch, short, long)
    prefix = f"pe6.{rows}x{cols}"
    scale = b.slot(prefix + ".scale", (batch,))
    x = b.slot(prefix + ".x", shape)
    high = b.slot(prefix + ".hi", shape, "bfloat")
    low = b.slot(prefix + ".lo", shape, "bfloat")
    parts = (partials, offset, batch * stride)
    b.launch("muon_frobenius", [("parts", parts, "r"), ("scale", scale, "w"),
                               ("loss", "loss", "rw")], f"""
    threadgroup float buf[8];
    float sum = 0.f;
    for (ulong k = tid; k < {stride}ul; k += 256)
        sum += parts[group.z * {stride}ul + k];
    float norm = sqrt(reduce_sum(sum, buf, sg, lane));
    if (tid == 0 && !finite_f32(norm)) flag_nonfinite(loss);
    if (tid == 0) scale[group.z] = 1.f / (1.01f * norm + 1.e-7f);
    """, (1, 1, batch))
    # Pack during the momentum update so all subsequent matrix products
    # can use grid.z despite each weight having separate storage.
    layout = f"(gid % {cols}ul) * {rows}ul + gid / {cols}ul" if rows > cols else "gid"
    beta = _float(b.cfg.beta_muon)
    grid = _grid(count)
    for k, name in enumerate(names):
        b.pe6[name] = (high, k)
        start = k * count
        b.launch("muon_momentum", [
            ("g", "grad." + name, "r"), ("m", "m." + name, "r"), ("scale", (scale, k, 1), "r"),
            ("loss", "loss", "r"), ("x", (x, start, count), "w"),
            ("hi", (high, start, count), "w"), ("lo", (low, start, count), "w"),
        ], f"""
    if (gid >= {count}ul) return;
    ulong i = {layout};
    float value = 0.f;
    if (loss[1] == 0.f) {{
        float mt = {beta} * m[gid] + g[gid];
        value = (g[gid] + {beta} * mt) * scale[0];
    }}
    x[i] = value;
    hi[i] = bfloat(value);
    lo[i] = bfloat(value - float(bfloat(value)));
    """, grid)
    # The BF16 outputs need 64 elements per 128-byte line (FP32 needs 32).
    if count % 64 == 0:
        b.group_last(batch)
    _pe6(b, prefix, shape, x, high, low)

    # Row moments on square and tall matrices, column moments on wide
    # matrices. A tall matrix is already transposed in X.
    variance = b.slot(f"v.{rows}x{cols}", (batch, long), storage=StorageClass.EPISODE_RW)
    next_v = b.slot(prefix + ".next_v", (batch, long))
    inv = b.slot(prefix + ".inv", (batch, long))
    sums = b.slot(prefix + ".sums", (batch, long))
    element = f"group.x * {short}ul + k" if rows == cols else f"k * {long}ul + group.x"
    eps = _float(b.cfg.eps)
    b.launch("muon_variance", [
        ("x", x, "r"), ("v", variance, "r"), ("inv", inv, "w"), ("sums", sums, "w"),
        ("next_v", next_v, "w"), ("loss", "loss", "rw"),
    ], f"""
    threadgroup float buf[8];
    float sum = 0.f;
    for (ulong k = tid; k < {short}ul; k += 256) {{
        float t = x[ulong(group.z) * {count}ul + {element}];
        sum += t * t;
    }}
    sum = reduce_sum(sum, buf, sg, lane);
    if (tid == 0) {{
        ulong j = group.z * {long}ul + group.x;
        float vt = .95f * v[j] + .05f * (sum / {short}.f);
        next_v[j] = vt;
        if (!finite_f32(vt)) flag_nonfinite(loss);
        float r = 1.f / (sqrt(vt) + {eps});
        inv[j] = r;
        sums[j] = sum * r * r;
    }}
    """, (long, 1, batch))
    commits.append(("muon_variance_commit", [
        ("v", variance, "w"), ("next_v", next_v, "r"), ("loss", "loss", "r"),
    ], f"""
    if (gid < {batch*long}ul && loss[1] == 0.f) v[gid] = next_v[gid];
    """, _grid(batch * long)))
    b.launch("muon_scale", [("sums", sums, "r"), ("scale", scale, "w")], f"""
    threadgroup float buf[8];
    float sum = 0.f;
    for (ulong j = tid; j < {long}ul; j += 256)
        sum += sums[group.z * {long}ul + j];
    float norm = sqrt(reduce_sum(sum, buf, sg, lane));
    if (tid == 0) scale[group.z] = sqrt({rows}.f) / max(norm, {eps});
    """, (1, 1, batch))
    axis = f"gid / {cols}ul" if rows >= cols else f"gid % {cols}ul"
    for k, name in enumerate(names):
        args = [("x", (x, k * count, count), "r"), ("inv", (inv, k * long, long), "r"),
                ("scale", (scale, k, 1), "r")]
        direction = f"x[{layout}] * inv[{axis}] * scale[0]"
        _weight_update(b, commits, name, decay=True, muon_args=args, muon_direction=direction)


def _optimizer(b: _Builder) -> None:
    matrices = ("W_qkv", "W_o", "W_gu", "W_dn")
    adam, batches = [], {}
    for name, shape in b.params.items():
        b.slot("m." + name, shape, storage=StorageClass.EPISODE_RW)
        if b.cfg.optimizer != "adamw" and name.rsplit(".", 1)[-1] in matrices:
            batches.setdefault(shape, []).append(name)
        else:
            adam.append(name)

    groups = {n: min(4096, _ceil(math.prod(s), 1024)) for n, s in b.params.items()}
    # Each writer owns whole 128-byte lines. Zero the tail in the first
    # threadgroup so both reductions can read the entire padded range.
    strides = {n: 32 * _ceil(g, 32) for n, g in groups.items()}
    total = sum(strides.values())
    parts = b.slot("optimizer.partial_norms", (total,))
    offsets = {}
    offset = 0
    for names in (adam, *batches.values()):
        for name in names:
            offsets[name] = offset
            offset += strides[name]

    def partial_norm(name, nesterov=False):
        count = math.prod(b.params[name])
        segment = (parts, offsets[name], strides[name])
        args = [("g", "grad." + name, "r"), ("parts", segment, "w")]
        padding = strides[name] - groups[name]
        clear = (f"if (group.x == 0 && tid < {padding}u) parts[{groups[name]}u + tid] = 0.f;"
                 if padding else "")
        value = "g[i]"
        if nesterov:
            beta = _float(b.cfg.beta_muon)
            args.append(("m", "m." + name, "r"))
            value = f"g[i] + {beta} * ({beta} * m[i] + g[i])"
        b.launch("optimizer_partial_norm", args, f"""
    threadgroup float buf[8];
    float sum = 0.f;
    for (ulong i = gid; i < {count}ul; i += {256*groups[name]}ul) {{
        float t = {value};
        sum += t * t;
    }}
    sum = reduce_sum(sum, buf, sg, lane);
    if (tid == 0) parts[group.x] = sum;
    {clear}
    """, (groups[name], 1, 1))

    # Check the raw gradient norm before clipping. Muon needs the norm of
    # its Nesterov direction, computed separately after clipping below.
    for name in b.params:
        partial_norm(name)
    b.group_last(len(b.params))
    args = [("parts", (parts, 0, total), "r"), ("loss", "loss", "rw")]
    clip = ""
    if b.cfg.max_norm is not None:
        scale = b.slot("optimizer.clip", (1,))
        args.append(("scale", scale, "w"))
        clip = f"scale[0] = min(1.f, {_float(b.cfg.max_norm)} / max(sqrt(sum), 1.e-6f));"
    b.launch("optimizer_finite", args, f"""
    threadgroup float buf[8];
    float sum = 0.f;
    for (ulong j = tid; j < {total}ul; j += 256) sum += parts[j];
    sum = reduce_sum(sum, buf, sg, lane);
    if (tid == 0) {{
        if (!finite_f32(sum)) loss[1] = 1.f;
        {clip}
    }}
    """, (1, 1, 1))
    if clip:
        for name, shape in b.params.items():
            count = math.prod(shape)
            b.launch("optimizer_clip", [("g", "grad." + name, "rw"), ("scale", scale, "r")],
                     f"if (gid < {count}ul) g[gid] *= scale[0];", _grid(count))
    commits = []
    for name in adam:
        _weight_update(b, commits, name, decay=name.rsplit(".", 1)[-1] in matrices)
    for names in batches.values():
        for name in names:
            partial_norm(name, nesterov=True)
        b.group_last(len(names))
        _muon(b, commits, names, parts, offsets[names[0]], strides[names[0]])
    for commit in commits:
        b.launch(*commit)


def _check_gradient(b, slot):
    count = math.prod(b.buffers[b.slots[slot]].shape)
    b.launch("gradient_finite", [("g", slot, "r"), ("loss", "loss", "rw")], f"""
    if (gid < {count}ul && !finite_f32(g[gid])) flag_nonfinite(loss);
    """, _grid(count))


def _ce_softmax(b, z, start, rows, tile, width, stride, stage, *, force_v_tiled=False):
    """One threadgroup per row. Merge statistics across vocabulary tiles."""
    c = b.cfg
    cap = _float(c.softcap)
    score = f"{cap} * tanh(raw / {cap})" if c.softcap else "raw"
    mask = f"tgt < 0 || tgt >= {c.vocab_size} || tgt == {c.ignore_index}"
    args = [("z", z, "rw"), ("targets", ("targets", start), "r"),
            ("base", ("ce.offset", tile), "r"), ("ctrl", "ctrl", "r"),
            ("lse", ("ce.lse", start), "r" if stage == "dz" else "rw")]
    body = f"""
    constexpr ulong W = {width};
    ulong r = group.x;
    device bfloat* row = z + r * {stride}ul;
    device bfloat4* vec = reinterpret_cast<device bfloat4*>(row);
    int tgt = targets[r];
    bool ignored = {mask};
    int gold = ignored ? -1 : tgt - int(base[0]);
"""
    if force_v_tiled:
        vectors = width // 4 if stride % 4 == 0 else 0
        vec_limit = f"{vectors}ul"
        lse_tail = f"    for (ulong tail = {4*vectors}ul + tid; tail < W; tail += 256) {{"
        dz_tail = f"    for (ulong col = {4*vectors}ul + tid; col < W; col += 256) {{"
    else:
        vec_limit = "W / 4"
        lse_tail = "    ulong tail = W / 4 * 4 + tid;\n    if (tail < W) {"
        dz_tail = "    ulong col = W / 4 * 4 + tid;\n    if (col < W) {"
    if stage != "dz":
        args += [("losses", ("ce.losses", start), "rw")]
        # Fold in earlier tiles once. A large peak can absorb the entire
        # log-mass in FP32, so keep them separate until after centering.
        body += f"""
    threadgroup float2 partial[8];
    float peak = -FLT_MAX, mass = 0.f;
    if (tid == 0 && base[0] != 0) {{
        peak = lse[r].x;
        mass = exp(lse[r].y);
    }}
    for (ulong j = tid; j < {vec_limit}; j += 256) {{
        float4 raw = float4(vec[j]);
        float4 val = {score};
        float hi = max(peak, max(max(val.x, val.y), max(val.z, val.w)));
        mass = mass * exp(peak - hi) + dot(exp(val - hi), float4(1.f));
        peak = hi;
    }}
{lse_tail}
        float raw = float(row[tail]);
        float val = {score}, hi = max(peak, val);
        mass = mass * exp(peak - hi) + exp(val - hi);
        peak = hi;
    }}
    float m = simd_max(peak);
    float s = simd_sum(mass * exp(peak - m));
    if (lane == 0) partial[sg] = float2(m, s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 p = lane < 8 ? partial[lane] : float2(-FLT_MAX, 0.f);
    float gmax = simd_max(p.x);
    float log_mass = log(simd_sum(p.y * exp(p.x - gmax)));
    if (tid == 0) {{
        lse[r] = float2(gmax, log_mass);
        float loss = base[0] == 0 ? 0.f : losses[r];
        if (gold >= 0 && gold < int(W)) {{
            float raw = float(row[gold]);
            loss = -({score});
        }}
        if (base[0] + W == {c.vocab_size}ul) loss = (loss + gmax) + log_mass;
        losses[r] = ignored ? 0.f : loss;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
"""
    else:
        body += "    float gmax = lse[r].x, log_mass = lse[r].y;\n"
    if stage != "lse":
        derivative = f"tanh(raw / {cap})"
        body += f"""
    float inv = 1.f / float(max(1u, ctrl->valid_tokens));
    for (ulong j = tid; j < {vec_limit}; j += 256) {{
        float4 raw = float4(vec[j]);
        float4 t = {derivative if c.softcap else "float4(0.f)"};
        float4 prob = exp(({"t * " + cap if c.softcap else "raw"}) - gmax - log_mass);
        long k = long(gold) - long(4 * j);
        if (k >= 0 && k < 4) prob[uint(k)] -= 1.f;
        float4 dz = ignored ? float4(0.f) : prob * inv * (1.f - t * t);
        vec[j] = bfloat4(dz);
    }}
{dz_tail}
        float raw = float(row[col]);
        float t = {derivative if c.softcap else "0.f"};
        float prob = exp(({score}) - gmax - log_mass);
        float dz = (prob - float(int(col) == gold)) * inv * (1.f - t * t);
        row[col] = bfloat(ignored ? 0.f : dz);
    }}
"""
    b.launch("ce_" + stage, args, body, (rows, 1, 1))


def _cross_entropy(b, hidden, dh, *, force_v_tiled=False):
    c, n = b.cfg, b.n
    v, d, chunk = c.vocab_size, c.d_model, min(n, c.ce_chunk)
    large = v > 65536 or force_v_tiled
    tile = min(c.ce_v_tile, v) if large else v
    stride = tile if force_v_tiled else 4 * _ceil(tile, 4)
    tiles = _ceil(v, tile)
    b.slot("ce.offset", (tiles,), "uint")
    b.slot("ce.lse", (n,), "float2")
    b.slot("ce.losses", (n,))
    b.slot("ce.z", (n if large and not force_v_tiled else chunk, stride), "bfloat")
    if force_v_tiled:
        b.slot("ce.hidden", (chunk, d), "bfloat")
    b.launch("ce_count", [("targets", "targets", "r"), ("ctrl", "ctrl", "rw"),
                          ("offsets", "ce.offset", "w")], f"""
    for (ulong i = tid; i < {tiles}ul; i += 256) offsets[i] = uint(i * {tile}ul);
    uint count = 0;
    for (ulong i = tid; i < {n}ul; i += 256) {{
        int tgt = targets[i];
        count += uint(tgt >= 0 && tgt < {v} && tgt != {c.ignore_index});
    }}
    threadgroup uint sums[8];
    uint sub = simd_sum(count);
    if (lane == 0) sums[sg] = sub;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = simd_sum(lane < 8 ? sums[lane] : 0u);
    if (tid == 0) ctrl->valid_tokens = total;
""", (1, 1, 1))

    def sanitize_chunk(i, rows):
        # Zero ignored hidden rows before contraction so 0 * NaN cannot poison dW.
        b.launch("ce_sanitize_hidden", [
            ("src", (hidden, i * d), "r"), ("targets", ("targets", i), "r"),
            ("dst", "ce.hidden", "w"),
        ], f"""
    ulong r = group.x;
    int tgt = targets[r];
    bool ignored = tgt < 0 || tgt >= {v} || tgt == {c.ignore_index};
    for (ulong col = tid; col < {d}ul; col += 256) {{
        dst[r * {d}ul + col] = ignored ? bfloat(0.f) : src[r * {d}ul + col];
    }}
""", (rows, 1, 1))

    def stripe(i, j, stage):
        rows, width = min(chunk, n - i), min(tile, v - j)
        z = ("ce.z", i * stride if stage == "dz" and not force_v_tiled else 0)
        src = "ce.hidden" if force_v_tiled else (hidden, i * d)
        b.gemm("ce_fwd", src, ("live.lm_head", j * d), z,
               rows, width, d, tb=True, stride_c=stride)
        _ce_softmax(b, z, i, rows, j // tile, width, stride, stage, force_v_tiled=force_v_tiled)

    def gradients(i, j, rows):
        width = min(tile, v - j)
        src = "ce.hidden" if force_v_tiled else (hidden, i * d)
        b.gemm("ce_dh", "ce.z", ("live.lm_head", j * d), (dh, i * d),
               rows, d, width, stride_a=stride, acc=j > 0)
        b.gemm("ce_dw_acc" if i else "ce_dw", "ce.z", src, ("grad.lm_head", j * d),
               width, d, rows, ta=True, stride_a=stride, acc=i > 0)
        b.group_last(2)

    for i in range(0, n, chunk):
        rows = min(chunk, n - i)
        if force_v_tiled:
            sanitize_chunk(i, rows)
        for j in range(0, v, tile):
            stripe(i, j, "lse" if large else "softmax")
        if force_v_tiled:
            # Each stripe reuses the same scratch. Accumulate dH across
            # vocabulary tiles and dW across token chunks before reusing it.
            for j in range(0, v, tile):
                stripe(i, j, "dz")
                gradients(i, j, rows)
        elif not large:
            gradients(i, 0, rows)
    if large and not force_v_tiled:
        # Contract the entire N axis once per tile. Only dH needs accumulation.
        for j in range(0, v, tile):
            for i in range(0, n, chunk):
                stripe(i, j, "dz")
            gradients(0, j, n)
    b.launch("ce_loss", [("losses", "ce.losses", "r"), ("ctrl", "ctrl", "r"),
                         ("result", "loss", "w")], f"""
    threadgroup float buf[8];
    float value = 0.f;
    for (ulong i = tid; i < {n}ul; i += 256) value += losses[i];
    float mean = reduce_sum(value, buf, sg, lane) / float(max(1u, ctrl->valid_tokens));
    if (tid == 0) {{
        result[0] = mean;
        result[1] = finite_f32(mean) ? 0.f : 1.f;
    }}
""", (1, 1, 1))


def emit_chunked_ce_v2_tape(N, D, V, chunk=512, softcap=0., v_tile=4096, *,
                            concurrent_dx_dw=True):
    """Standalone CE benchmark with x[N,D], lm_head[V,D] and signed targets[N]."""
    cfg = Metal4TrainConfig(batch_size=1, seq_len=N, d_model=D, vocab_size=V,
                            ce_chunk=chunk, softcap=softcap, ce_v_tile=v_tile,
                            concurrent_dx_dw=concurrent_dx_dw)
    b = _Builder(cfg, ce_only=True)
    _cross_entropy(b, "x", "dx")
    return b.finish()


def _attention(b, c, visit, layer, qkv, dy=None):
    """Sliding-window grouped attention with a key-owned gather for shared K/V."""
    n = b.n
    heads, kv, hd = c.n_heads, c.kv_groups, c.head_dim
    win = min(c.local_window, c.seq_len)
    wh = heads * hd
    out = b.slot(visit + ".attention", (n, wh), "bfloat")
    exact = b.slot(visit + ".attention_fp32", (n, wh))
    lse = b.slot(visit + ".lse", (n, heads), "float2")
    start = "doc_start"
    dims = f"""
    constexpr ulong H = {heads}, KV = {kv}, D = {hd}, T = {c.seq_len}, W = {win};
    constexpr ulong Q = H * D, V = KV * D, P = {c.qkv_width}, J = {_ceil(hd, 32)};
    constexpr float scale = {_float(hd ** -.5)};
"""
    query = dims + """
    ulong u = group.x, h = group.y, kh = h / (H / KV);
    ulong i = u * H + h, q = u * P + h * D, o = i * D;
    ulong first = max(ulong(doc[u]), u + 1ul - min(W, u + 1ul));
    float accum[J] = {};
"""
    inputs = [("packed", qkv, "r"), ("doc", start, "r")]
    score = """
        --t;
        ulong k = t * P + Q + kh * D;
        float score = 0.f;
        for (ulong j = lane; j < D; j += 32)
            score += float(packed[q+j]) * float(packed[k+j]);
        score = simd_sum(score) * scale;
"""
    if dy is None:
        b.launch("attention_fwd", inputs + [("y", out, "w"), ("lse", lse, "w"),
                                      ("saved", exact, "w")], query + f"""
    float peak = {"0.f" if c.null_sink else "-FLT_MAX"};
    float total = {"1.f" if c.null_sink else "0.f"};
    for (ulong t = u + 1; t > first; ) {{
        {score}
        float hi = max(peak, score);
        float a = exp(peak - hi), p = exp(score - hi);
        total = total * a + p;
        peak = hi;
        for (ulong j = lane; j < D; j += 32)
            accum[j/32] = accum[j/32] * a + p * float(packed[k+V+j]);
    }}
    if (lane == 0) lse[i] = float2(peak, log(total));
    for (ulong j = lane; j < D; j += 32) {{
        float value = accum[j/32] / total;
        saved[o+j] = value;
        y[o+j] = bfloat(value);
    }}
""", (n, heads, 1), 32)
        b.flops += 12 * c.batch_size * heads * hd * win * (2 * c.seq_len - win + 1) // 2
        return out

    band = b.slot(f"attention.band.{win}", (n, heads, win, 2))
    dqkv = b.slot("attention.dqkv", (n, c.qkv_width), "bfloat")
    b.launch("attention_dq", inputs + [("y", exact, "r"), ("dy", dy, "r"), ("lse", lse, "r"),
                                 ("band", band, "w"), ("dst", dqkv, "w")],
             query + f"""
    float delta = 0.f;
    for (ulong j = lane; j < D; j += 32)
        delta += float(dy[o+j]) * float(y[o+j]);
    delta = simd_sum(delta);
    for (ulong t = u + 1; t > first; ) {{
        {score}
        float prob = exp(score - lse[i].x - lse[i].y);
        float dv = 0.f;
        for (ulong j = lane; j < D; j += 32)
            dv += float(dy[o+j]) * float(packed[k+V+j]);
        float ds = prob * (simd_sum(dv) - delta);
        if (lane == 0) {{
            ulong a = (i*W + (u-t))*2;
            band[a] = prob;
            band[a+1] = ds;
        }}
        for (ulong j = lane; j < D; j += 32)
            accum[j/32] += ds * float(packed[k+j]);
    }}
    for (ulong j = lane; j < D; j += 32) dst[q+j] = bfloat(accum[j/32] * scale);
""", (n, heads, 1), 32)
    b.launch("attention_dkv", [("packed", qkv, "r"), ("doc", start, "r"), ("dy", dy, "r"),
                         ("band", band, "r"), ("dst", dqkv, "rw")], dims + """
    ulong t = group.x, kh = group.y;
    ulong last = min((t/T + 1)*T, t+W);
    float dk[J] = {}, dv[J] = {};
    for (ulong h = kh*(H/KV); h < (kh+1)*(H/KV); ++h) {
        for (ulong u = t; u < last && doc[u] == doc[t]; ++u) {
            ulong i = u*H+h;
            ulong a = (i*W + (u-t))*2;
            float p = band[a], ds = band[a+1];
            for (ulong j = lane; j < D; j += 32) {
                dk[j/32] += ds * float(packed[u*P+h*D+j]);
                dv[j/32] += p * float(dy[i*D+j]);
            }
        }
    }
    for (ulong j = lane; j < D; j += 32) {
        ulong k = t*P + Q + kh*D + j;
        dst[k] = bfloat(dk[j/32] * scale);
        dst[k+V] = bfloat(dv[j/32]);
    }
""", (n, kv, 1), 32)
    return dqkv


def _reduce_parameter(b, name, source):
    """Sum per-token contributions and accumulate across visits to the owner."""
    width, = b.params[name]
    op = "+=" if name in b.written else "="
    b.written.add(name)
    b.launch("grad_reduce", [("partial", source, "r"), ("grad", "grad." + name, "w")], f"""
    threadgroup float buf[8];
    float s = 0.f;
    for (ulong r = tid; r < {b.n}ul; r += 256) s += partial[r * {width}ul + group.x];
    float total = reduce_sum(s, buf, sg, lane);
    if (tid == 0) grad[group.x] {op} total;
""", (width, 1, 1))


def _read(b, visit, branch, state, dy=None):
    """Weighted RMSNorm on the residual stream."""
    d, lanes = b.cfg.d_model, b.cfg.lanes
    norm = branch + "_norm"
    mix = "float mixed = v[base+j];"
    dims = f"""
    constexpr ulong L = {lanes}, D = {d};
    ulong r = group.x, base = r * L * D;
    threadgroup float buf[8];
"""
    args = [("v", state, "r"), ("gamma", "live." + norm, "r")]
    x = b.slot(visit + ".input", (b.n, d), "bfloat")
    inv = b.slot(visit + ".inv", (b.n,))
    if dy is None:
        b.launch("mean_rms",
                 args + [("x", x, "w"), ("inv", inv, "w")], dims + f"""
    float sum = 0.f;
    for (ulong j = tid; j < D; j += 256) {{
        {mix}
        sum += mixed * mixed;
    }}
    float a = rsqrt(reduce_sum(sum, buf, sg, lane) / float(D) + 1.e-6f);
    if (tid == 0) inv[r] = a;
    for (ulong j = tid; j < D; j += 256) {{
        {mix}
        x[r*D+j] = bfloat(mixed * a * float(gamma[j]));
    }}
""", (b.n, 1, 1))
        return x

    part = b.slot("partial.norm", (b.n, d))
    args += [("dy", dy, "r"), ("inv", inv, "r"), ("dg", part, "w"),
             ("dv", "dlanes", "w" if branch == "final" else "rw")]
    op = "=" if branch == "final" else "+="
    b.launch("read_rms_bwd", args, dims + f"""
    float a = inv[r], proj = 0.f;
    for (ulong j = tid; j < D; j += 256) {{
        {mix}
        float g = float(dy[r*D+j]) * mixed * a;
        dg[r*D+j] = g;
        proj += g * float(gamma[j]);
    }}
    proj = reduce_sum(proj, buf, sg, lane) / float(D);
    for (ulong j = tid; j < D; j += 256) {{
        {mix}
        float dm = a * (float(dy[r*D+j]) * float(gamma[j]) - mixed * a * proj);
        dv[base+j] {op} dm;
    }}
""", (b.n, 1, 1))
    _reduce_parameter(b, norm, part)


def _write(b, visit, branch, state, delta, backward=False):
    """Add the block output to its residual stream."""
    d = b.cfg.d_model
    if backward:
        dd = b.slot("ddelta", (b.n, d), "bfloat")
        b.launch("residual_bwd", [("dv", "dlanes", "r"), ("dd", dd, "w")], f"""
    if (gid < {b.n*d}ul) dd[gid] = bfloat(dv[gid]);
""", _grid(b.n*d))
        return dd
    output = b.slot(visit + ".residual", (b.n, 1, d))
    b.launch("residual_add", [("delta", delta, "r"), ("v", state, "r"), ("y", output, "w")], f"""
    if (gid < {b.n*d}ul) y[gid] = v[gid] + float(delta[gid]);
""", _grid(b.n*d))
    return output


def _swiglu(b, pair, act, f, *, recompute=False, backward=False):
    body = f"""
    if (gid >= {b.n*f}ul) return;
    ulong j = (gid / {f}ul) * {2*f}ul + gid % {f}ul;
    float g = float(pair[j]), u = float(pair[j+{f}ul]);
    float s = 1.f / (1.f + exp(-g));
"""
    args = [("pair", pair, "r")]
    if backward:
        dp = b.slot(f"dpair.{f}", (b.n, 2*f), "bfloat")
        b.launch("swiglu_bwd", args + [("dy", f"dact.{f}", "r"), ("dp", dp, "w")], body + f"""
    float ds = float(dy[gid]) * s;
    dp[j] = bfloat(ds * u * (1.f + g * (1.f - s)));
    dp[j+{f}ul] = bfloat(ds * g);
""", _grid(b.n*f))
        return dp
    b.slot(act, (b.n, f), "bfloat")
    b.launch("recompute_swiglu" if recompute else "swiglu", args + [("y", act, "w")],
             body + "    y[gid] = bfloat(g * s * u);", _grid(b.n*f))
    return act


def _lift(b):
    c, n = b.cfg, b.n
    d, lanes = c.d_model, c.lanes
    b.param("embedding", (c.vocab_size, d))
    b.slot("tokens", (n,), "int", StorageClass.CTRL_IO)
    b.slot("use_x", (1,), "uint", StorageClass.CTRL_IO)
    b.slot("doc_start", (n,), "int")
    b.slot("dlanes", (n, lanes, d))
    state = b.slot("lift", (n, lanes, d))
    b.launch("lift", [("tokens", "tokens", "r"), ("emb", "live.embedding", "r"),
                      ("use_x", "use_x", "r"), ("x", "x", "r"), ("v", state, "w"),
                      ("doc", "doc_start", "w")], f"""
    constexpr ulong D = {d}, L = {lanes}, T = {c.seq_len};
    ulong r = group.x;
    if (tid == 0 && r % T == 0) {{
        ulong start = r;
        for (ulong u = r; u < r+T; ++u) {{
            doc[u] = int(start);
            if (!use_x[0] && tokens[u] == 1) start = u+1;
        }}
    }}
    for (ulong j = tid; j < D; j += 256) {{
        float value = use_x[0] ? float(x[r*D+j]) : float(emb[ulong(tokens[r])*D+j]);
        for (ulong l = 0; l < L; ++l) v[(r*L+l)*D+j] = value;
    }}
""", (n, 1, 1))
    return state


def _lift_vjp(b):
    c, n = b.cfg, b.n
    d, lanes = c.d_model, c.lanes
    count = c.vocab_size * d
    b.launch("clear_embedding_grad", [("g", "grad.embedding", "w")],
             f"if (gid < {count}ul) g[gid] = 0.f;", _grid(count))
    b.launch("lift_bwd", [("dv", "dlanes", "r"), ("tokens", "tokens", "r"),
                          ("use_x", "use_x", "r"), ("dx", "dx", "w"),
                          ("grad", "grad.embedding", "rw")], f"""
    constexpr ulong D = {d}, L = {lanes};
    if (gid >= {n*d}ul) return;
    ulong r = gid / D, j = gid % D;
    float value = 0.f;
    for (ulong l = 0; l < L; ++l) value += dv[(r*L+l)*D+j];
    dx[gid] = value;
    if (!use_x[0]) {{
        device atomic_float* g = reinterpret_cast<device atomic_float*>(grad);
        atomic_fetch_add_explicit(g + ulong(tokens[r])*D + j, value, memory_order_relaxed);
    }}
""", _grid(n*d))


def _layer_params(b, layer, f):
    c = b.cfg
    d = c.d_model
    b.param(layer + "W_qkv", (c.qkv_width, d))
    b.param(layer + "W_o", (d, c.n_heads * c.head_dim))
    b.param(layer + "W_gu", (2*f, d))
    b.param(layer + "W_dn", (d, f))
    for branch in ("attn", "ffn"):
        b.param(layer + branch + "_norm", (d,))


def _block(b, cfg, visit, layer, branch, state, backward=False):
    name = layer + branch
    delta = visit + ".delta"
    if backward:
        dd = _write(b, visit, name, state, delta, backward=True)
        x = visit + ".input"
    else:
        x = _read(b, visit, name, state)
    if branch == "attn":
        qkv = visit + ".qkv"
        out = visit + ".attention"
        if backward:
            do = b.linear_vjp(layer + "W_o", out, dd, "dattn")
            dqkv = _attention(b, cfg, visit, layer, qkv, do)
            dy = b.linear_vjp(layer + "W_qkv", x, dqkv, "dinput")
        else:
            b.linear(layer + "W_qkv", x, qkv)
            _attention(b, cfg, visit, layer, qkv)
            b.linear(layer + "W_o", out, delta)
    else:
        f = cfg.ffn_dim
        checkpoint = cfg.activation_checkpointing
        workspace = "remat" if f == b.cfg.ffn_dim else f"remat.{f}"
        tmp = workspace if checkpoint else visit
        pair, act = tmp + ".pair", tmp + ".act"
        if not backward or checkpoint:
            b.linear(layer + "W_gu", x, pair, "recompute_gu" if backward else "gu")
            _swiglu(b, pair, act, f, recompute=backward)
        if backward:
            b.linear_vjp(layer + "W_dn", act, dd, f"dact.{f}")
            dp = _swiglu(b, pair, act, f, backward=True)
            dy = b.linear_vjp(layer + "W_gu", x, dp, "dinput")
        else:
            b.linear(layer + "W_dn", act, delta)
    if backward:
        _read(b, visit, name, state, dy)
    else:
        return _write(b, visit, name, state, delta)


def _from_graph(graph):
    """Extract Lane 2 geometry and preserve the visit order and shared owners."""
    verify_training_graph(graph)
    spec, opt, loss = graph.spec, graph.opt, graph.loss
    require(opt.kind in ("adamw", "muon_pe6"),
            "Metal dense training supports AdamW and Muon PE6 only, without FourClock")
    require(opt.param_dtype == opt.pe6_dtype == "bf16",
            "Metal dense training requires BF16 parameters and PE6 operands")
    require(opt.emb_lr_scale == 1., "Metal dense training requires emb_lr_scale=1")
    require(not opt.mup_width_scale, "Metal dense training requires mup_width_scale=False")
    owners = tuple(v.shared_pack_id for v in spec.visits) or (0,)
    indices = {k: i for i, k in enumerate(dict.fromkeys(owners))}
    visits = tuple(indices[k] for k in owners)
    attrs = [dict(op.attrs) for op in graph.forward_ops]
    heads = next((a for a in attrs if all(k in a for k in ("H", "HD", "KV"))), {})
    window = next((a["window"] for a in attrs if a.get("window")), graph.seq_len)
    f = max((op.outputs[0].shape[-1] for op in graph.forward_ops
             if dict(op.attrs).get("op") == "swiglu"), default=4 * spec.d_model)
    cfg = Metal4TrainConfig(
        n_layers=len(indices), loop_passes=max(visits.count(i) for i in indices.values()),
        batch_size=graph.batch_size, seq_len=graph.seq_len, vocab_size=spec.vocab,
        d_model=spec.d_model, ffn_dim=f, n_heads=heads.get("H", 1),
        kv_groups=heads.get("KV", 1), head_dim=heads.get("HD", spec.d_model),
        local_window=window, null_sink=any(a.get("sinks") for a in attrs),
        ce_chunk=loss.chunk_size, ce_v_tile=loss.v_tile, softcap=loss.softcap,
        ignore_index=loss.ignore_index, beta1=opt.beta1, beta2=opt.beta2, beta_muon=opt.beta_muon,
        eps=opt.eps, ema_poles=opt.ema_poles, base_lr=opt.lr,
        optimizer=opt.kind, pe6_steps=opt.pe6_steps, max_norm=opt.max_norm)
    return cfg, visits


def _visit_config(cfg, visit, remat, overrides):
    """Use local attention and dense trunk attributes before global defaults."""
    options = {}
    for op in visit.ops:
        attrs = dict(op.attrs)
        if attrs.get("op") == "swiglu":
            options.setdefault("ffn_dim", op.outputs[0].shape[-1])
        if op.op.value == "GQAAttention":
            options["null_sink"] = bool(attrs.get("sinks"))
            options["local_window"] = attrs.get("window") or cfg.seq_len
    if remat is not None:
        options["activation_checkpointing"] = any(
            op.op_id in remat.recompute_op_ids for op in visit.ops)
    return replace(cfg, **{k: v for k, v in options.items() if k not in overrides})


def _verify_training_specs(cfg, pe6_spec, ce_spec, graph=None):
    if pe6_spec is not None:
        verify_muon_pe6_schedule(pe6_spec, graph=graph)
        require(pe6_spec.operand_dtype == "bf16_split_fp32", "Metal requires bf16_split_fp32 PE6 operands")
        require(cfg.optimizer in ("muon_pe6", "hybrid_muon") and cfg.pe6_steps == pe6_spec.steps,
                "Metal PE6 optimizer or step count mismatch")
    if ce_spec is not None:
        verify_vtiled_linear_ce_spec(ce_spec, graph=graph)
        require(ce_spec.lse_accum_dtype == "f32", "Metal requires FP32 CE LSE accumulation")
        require((ce_spec.batch_tokens, ce_spec.d_model, ce_spec.vocab_size, ce_spec.chunk_size,
                 ce_spec.v_tile, ce_spec.softcap, ce_spec.ignore_index) == (
                     cfg.batch_size * cfg.seq_len, cfg.d_model, cfg.vocab_size, cfg.ce_chunk,
                     cfg.ce_v_tile, cfg.softcap, cfg.ignore_index), "Metal tiled CE configuration mismatch")


def _protected_visit_recompute_flags(graph, protected_remat):
    """Derive exact per-visit Metal FFN replay flags and reject protected or non-FFN replay."""
    replay = set(protected_remat.remat.recompute_op_ids)
    protected = set(protected_remat.protected_op_ids)
    visit_flags = []
    for visit in graph.spec.visits:
        by_out = {t.name: op for op in visit.ops for t in op.outputs}
        swiglu_ops = [op for op in visit.ops if dict(op.attrs).get("op") == "swiglu"]
        allowed_ffn = set()
        ffn_pairs = []
        for sw in swiglu_ops:
            pair = (sw.op_id, *(by_out[arg].op_id for arg in sw.inputs
                                if arg in by_out and by_out[arg].op.value == "Linear"))
            allowed_ffn.update(pair)
            ffn_pairs.append(pair)
        requested = [op.op_id for op in visit.ops if op.op_id in replay]
        if requested:
            require(set(requested) <= allowed_ffn,
                    "Metal dense replay only supports FFN up-projection and SwiGLU ops")
            # Metal replays the visit's FFN up-projection + SwiGLU as a coupled unit.
            for pair in ffn_pairs:
                if any(op_id in replay for op_id in pair):
                    require(protected.isdisjoint(pair),
                            "Metal FFN replay would recompute a protected operation")
            visit_flags.append(True)
        else:
            visit_flags.append(False)
    return tuple(visit_flags)


def emit_metal4_training_tape(graph: TrainingGraph | Metal4TrainConfig | None = None,
                             remat: RematPlan | None = None, *,
                             config: Metal4TrainConfig | None = None,
                             pe6_spec: MuonPE6ScheduleSpec | None = None,
                             ce_spec: VTiledLinearCESpec | None = None,
                             protected_remat: ProtectedRematPlan | None = None,
                             allow_dense_projection: bool = False, **overrides) -> Metal4TrainTape:
    """Emit the dense Lane 2 training block from a configuration or graph.

    Graphs require allow_dense_projection=True. This emitter has no exact
    graph lowering or graph-to-tape parameter mapping. The projection uses
    graph geometry, shared visits, CE and supported optimizer options.
    Graph labels must be vocabulary indices or the graph's ignored label.
    Config-only and standalone CE tapes mask all out-of-range labels.
    The caller supplies the step learning rate and decay. Numerical parity is
    scoped to the dense block defined by tape.param_shapes. It uses sliding
    causal attention with an optional constant zero sink. Routed page masks,
    RoPE, Q/K normalization, learned sinks, lexical bias, experts and auxiliary
    branches are outside this projection.
    """
    require(graph is None or config is None, "provide either graph or config")
    require(type(allow_dense_projection) is bool, "allow_dense_projection must be a boolean")
    visits = None
    if isinstance(graph, TrainingGraph):
        cfg, visits = _from_graph(graph)
        require(allow_dense_projection,
                "Metal training cannot faithfully lower this graph's operators, attributes and "
                "parameters. Set allow_dense_projection=True to train the fixed dense block only.")
    else:
        cfg = graph if graph is not None else config or Metal4TrainConfig()
    require(isinstance(cfg, Metal4TrainConfig), "expected TrainingGraph or Metal4TrainConfig")
    training_graph = graph if isinstance(graph, TrainingGraph) else None
    if protected_remat is not None:
        require(remat is None, "provide either remat or protected_remat")
        if training_graph is not None:
            verify_protected_remat_plan(training_graph, protected_remat)
            _protected_visit_recompute_flags(training_graph, protected_remat)
        else:
            _verify_protected_remat_descriptor(protected_remat)
        remat = protected_remat.remat
        checkpoint = bool(remat.recompute_op_ids)
        require(overrides.pop("activation_checkpointing", checkpoint) is checkpoint,
                "activation_checkpointing conflicts with protected remat")
    explicit = set(overrides)
    if remat is not None:
        require(isinstance(remat, RematPlan), "expected a RematPlan")
        require(not remat.revolve_actions, "Metal training does not support Revolve schedules")
        overrides.setdefault("activation_checkpointing", bool(remat.recompute_op_ids))
    if overrides:
        cfg = replace(cfg, **overrides)
    _verify_training_specs(cfg, pe6_spec, ce_spec, training_graph)
    if visits is None:
        visits = tuple(range(cfg.n_layers)) * cfg.loop_passes
        schedules = (cfg,) * len(visits)
    else:
        require(not explicit.intersection(("n_layers", "loop_passes")),
                "a training graph owns its visit schedule")
        require(cfg.ignore_index == graph.loss.ignore_index and cfg.vocab_size == graph.spec.vocab,
                "a training graph owns its vocabulary and ignore_index")
        schedules = tuple(_visit_config(cfg, v, remat, explicit) for v in graph.spec.visits) or (cfg,)
    b = _Builder(cfg)
    state = _lift(b)
    for i, local in zip(visits, schedules, strict=True):
        _layer_params(b, f"layers.{i}.", local.ffn_dim)
    b.param("final_norm", (cfg.d_model,))
    saved = []
    for i, owner in enumerate(visits):
        for branch in ("attn", "ffn"):
            block = (schedules[i], f"visit{i}.{branch}", f"layers.{owner}.", branch, state)
            saved.append(block)
            state = _block(b, *block)
    hidden = _read(b, "final", "final", state)
    dh = b.slot("dh", (b.n, cfg.d_model))
    _cross_entropy(b, hidden, dh, force_v_tiled=ce_spec is not None and ce_spec.forbid_full_logit_materialization)
    _read(b, "final", "final", state, dh)
    for block in reversed(saved):
        _block(b, *block, backward=True)
    _lift_vjp(b)
    return b.finish(strict_labels=isinstance(graph, TrainingGraph))


def _compare_normalized_epochs(tape, actual_epochs, expected_builder, sources, error_label):
    kernels = {k.kernel_id: k.msl_source for k in expected_builder.kernels.values()}
    require(len(actual_epochs) == len(expected_builder.epochs), f"{error_label} epoch count mismatch")
    for actual, reference in zip(actual_epochs, expected_builder.epochs, strict=True):
        require(actual.concurrent is reference.concurrent and len(actual.ops) == len(reference.ops),
                f"{error_label} epoch structure mismatch")
        ref_ops = order_concurrent_ops(reference.ops) if reference.concurrent else reference.ops
        for op, ref in zip(actual.ops, ref_ops, strict=True):
            require(type(op) is LaunchNode and op.op_id.partition("_")[2] == ref.op_id.partition("_")[2],
                    f"{error_label} launch tag mismatch")
            expected_source = kernels[ref.kernel_id].replace("kernel void " + ref.kernel_id,
                                                             "kernel void " + op.kernel_id)
            require(sources[op.kernel_id] == expected_source, f"{error_label} kernel source mismatch")
            bindings = tuple(replace(b, slot_id=tape.slots[expected_builder.buffers[b.slot_id].name])
                             for b in ref.bindings)
            expected_op = replace(ref, op_id=op.op_id, kernel_id=op.kernel_id, bindings=bindings)
            require(op == expected_op, f"{error_label} launch descriptor mismatch")


def _verify_optimizer_suffix(tape, sources):
    """Rebuild just the optimizer and compare the complete transaction.

    The dense projection may vary by visit. Its launch numbers and storage
    indices are immaterial to the optimizer, so compare by bound slot name,
    full launch descriptor and kernel body.
    """
    masters = {slot.name.removeprefix("master."): slot.shape for slot in tape.plan.slots
               if slot.name.startswith("master.")}
    require(tape.param_shapes == masters and masters.get("lm_head") == (
        tape.config.vocab_size, tape.config.d_model), "Metal parameter inventory mismatch")
    expected = _Builder(tape.config)
    for name, shape in tape.param_shapes.items():
        require(len(shape) in (1, 2) and (".W_" not in name or len(shape) == 2),
                "invalid Metal parameter shape")
        expected.param(name, shape)
    _optimizer(expected)
    require(expected.pe6 == tape.pe6, "Metal PE6 batch inventory mismatch")
    for slot in expected.buffers:
        require(slot.name in tape.slots, "missing Metal optimizer buffer")
        actual = tape.plan.slots[tape.slots[slot.name]]
        _, dtype, suffix = _LAYOUT[slot.dtype]
        require(actual.storage is slot.storage and actual.dtype == dtype and actual.shape == slot.shape + suffix
                and actual.nbytes == slot.nbytes, "invalid Metal optimizer buffer")
    prefix = len(tape.backward_plan.epochs)
    _compare_normalized_epochs(tape, tape.plan.epochs[prefix:], expected, sources,
                               "Metal PE6 or optimizer transaction")


def _verify_ce_segment(tape, ce_spec, sources):
    """Independently reconstruct and authenticate every CE buffer, kernel and launch."""
    expected = _Builder(tape.config, ce_only=tape.ce_only)
    if tape.ce_only:
        hidden, dh = "x", "dx"
    else:
        hidden = expected.slot("final.input", (expected.n, tape.config.d_model), "bfloat")
        dh = expected.slot("dh", (expected.n, tape.config.d_model))
    force_v_tiled = ce_spec.forbid_full_logit_materialization
    _cross_entropy(expected, hidden, dh, force_v_tiled=force_v_tiled)
    if tape.ce_only:
        _check_gradient(expected, "dx")
        _check_gradient(expected, "grad.lm_head")
    for slot in expected.buffers:
        require(slot.name in tape.slots, "missing Metal CE buffer")
        actual = tape.plan.slots[tape.slots[slot.name]]
        _, dtype, suffix = _LAYOUT[slot.dtype]
        require(actual.storage is slot.storage and actual.dtype == dtype and actual.shape == slot.shape + suffix
                and actual.nbytes == slot.nbytes, "invalid Metal CE buffer")
    epochs = tape.backward_plan.epochs
    starts = [i for i, epoch in enumerate(epochs)
              if any(type(op) is LaunchNode and op.op_id.partition("_")[2] == "ce_count" for op in epoch.ops)]
    require(len(starts) == 1, "expected a unique Metal CE segment")
    start = starts[0]
    segment = epochs[start:start + len(expected.epochs)]
    if tape.ce_only:
        require(start == 0 and len(segment) == len(epochs), "unexpected extra epochs in standalone CE tape")
    _compare_normalized_epochs(tape, segment, expected, sources, "Metal CE")


def verify_metal4_rank8_tape(tape: Metal4TrainTape, *, pe6_spec: MuonPE6ScheduleSpec | None = None,
                             ce_spec: VTiledLinearCESpec | None = None,
                             protected_remat: ProtectedRematPlan | None = None,
                             graph: TrainingGraph | None = None) -> None:
    """Verify bounded CE scratch, PE6 polynomial launches and transactional updates."""
    require(type(tape) is Metal4TrainTape and type(tape.config) is Metal4TrainConfig,
            "expected Metal4TrainTape")
    _verify_training_specs(tape.config, pe6_spec, ce_spec, graph)
    if protected_remat is not None:
        if graph is not None:
            verify_protected_remat_plan(graph, protected_remat)
        else:
            _verify_protected_remat_descriptor(protected_remat)
        require(not protected_remat.remat.revolve_actions, "Metal training does not support Revolve schedules")
        require(tape.config.activation_checkpointing is bool(protected_remat.remat.recompute_op_ids),
                "protected remat schedule drift")
    plan, backward = tape.plan, tape.backward_plan
    verify_execution_plan(plan)
    verify_execution_plan(backward)
    require(tape.slots == {s.name: s.slot_id for s in plan.slots} and backward.slots == plan.slots,
            "Metal training slot mismatch")
    require(plan.epochs[:len(backward.epochs)] == backward.epochs
            and set(backward.kernels) <= set(plan.kernels), "Metal backward tape mismatch")
    launches = [op for epoch in backward.epochs for op in epoch.ops]
    require(all(type(op) is LaunchNode and all(
        b.access is AccessMode.READ or plan.slots[b.slot_id].storage is not StorageClass.EPISODE_RW
        for b in op.bindings) for op in launches), "persistent write before optimizer commit barrier")
    sources = {k.kernel_id: k.msl_source for k in plan.kernels}
    if pe6_spec is not None or protected_remat is not None:
        require(not tape.ce_only, "missing Metal optimizer transaction")
        if pe6_spec is not None:
            require(bool(tape.pe6) and all(
                f"layers.{i}.{name}" in tape.pe6 for i in range(tape.config.n_layers)
                for name in ("W_qkv", "W_o", "W_gu", "W_dn")), "missing Metal PE6 matrix batch")
        _verify_optimizer_suffix(tape, sources)
    if protected_remat is not None:
        visit_indices = sorted({int(name.split(".")[0].removeprefix("visit"))
                                for name in tape.slots
                                if name.startswith("visit") and name.endswith(".ffn.input")})
        actual_flags = tuple(f"visit{i}.ffn.pair" not in tape.slots for i in visit_indices)
        recompute_gu = sum(op.op_id.partition("_")[2] == "recompute_gu" for op in launches)
        recompute_sw = sum(op.op_id.partition("_")[2] == "recompute_swiglu" for op in launches)
        require(recompute_gu == recompute_sw == sum(actual_flags),
                "Metal recompute launches disagree with visit checkpoint slots")
        if graph is not None:
            expected_flags = _protected_visit_recompute_flags(graph, protected_remat)
            require(actual_flags == expected_flags,
                    "Metal per-visit recompute schedule disagrees with protected remat plan")
        else:
            require(any(actual_flags) is bool(protected_remat.remat.recompute_op_ids),
                    "Metal recompute presence disagrees with protected remat plan")
    if ce_spec is not None:
        require("ce.lse" in tape.slots and "ce.z" in tape.slots, "missing CE buffers")
        lse = plan.slots[tape.slots["ce.lse"]]
        require(lse.dtype == "float32" and lse.shape == (ce_spec.batch_tokens, 2)
                and lse.nbytes == 8 * ce_spec.batch_tokens,
                "expected FP32 CE peak and log mass")
        if ce_spec.forbid_full_logit_materialization:
            z = plan.slots[tape.slots["ce.z"]]
            require(z.dtype == "bf16" and z.shape == (ce_spec.effective_chunk, ce_spec.effective_v_tile)
                    and z.nbytes == 2 * ce_spec.max_tile_logit_elements < 2 * ce_spec.full_logit_elements,
                    "full CE logit materialization")
        _verify_ce_segment(tape, ce_spec, sources)
