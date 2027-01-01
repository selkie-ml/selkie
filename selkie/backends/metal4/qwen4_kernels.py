"""MSL 4.1 source generation and launch descriptions for the Qwen4 decode tapes."""
from __future__ import annotations

from hashlib import sha256

from ...ir import AccessMode
from ...lower.execution_plan import (
    BarrierKind, BufferBinding, EpochStep, KernelArtifactRef, LaunchNode,
)


LM_PANEL_ROWS = 32


_HEADER = """
#include <metal_stdlib>
using namespace metal;
struct alignas(128) RoundControlBlock {
    ulong pos, seed, ltw_epoch;
    uint active_M, bucket_M, tree_depth, conv_cursor, ring_cursor, kv_span;
    uint flash_splits, flags, max_ctx, _rsv0;
    int tokens[8], anc[8];
    uint row_pos[8];
    ushort tree_mask[8];
    uint _pad[20];
};
struct alignas(128) Qwen4Ctrl {
    uint accepted_len;
    int accept_path[8], emitted_tokens[8], bonus_token;
    float target_p_top1;
    int mtp_top2_id[8];
    float mtp_top2_p[8];
    uint fifo_len, mtp_wave_b, mtp_wave_depth, mtp_wave_src[4];
    int verify_preds[8];
    float verify_probs[8];
    uint ctrl_flags, _pad[5];
};
static_assert(sizeof(RoundControlBlock)==256, "RoundControlBlock ABI");
static_assert(sizeof(Qwen4Ctrl)==256, "Qwen4Ctrl ABI");

inline bool fits_context(constant RoundControlBlock &rcb, uint count, uint allocated) {
    return count && count <= rcb.active_M && count <= 8u && rcb.pos <= rcb.max_ctx
        && rcb.pos + count <= rcb.max_ctx && rcb.pos + count <= allocated;
}
"""

_CTRL_HEADER = _HEADER.replace("uint ctrl_flags, _pad[5];",
                               "uint ctrl_flags, emit_limit_plus_one, eos_plus_one[4];")


class Tape:
    """Describe dataflow before assigning offsets in the shared temporary arena."""

    def __init__(self, layout, bucket, mode):
        self.c, self.bucket, self.mode = layout.c, bucket, mode
        self.nd, self.nq = layout.nd, layout.nq
        self.ple = getattr(layout, "ple", None)
        self.batched = False
        self.guarded = False
        self.has_draft = layout.draft
        self.max_len = layout.max_len
        self.valid_vocab_size = getattr(layout, "valid_vocab_size", getattr(layout.c, "vocab", None))
        self.shortlist_size, self.fifo_cap = layout.shortlist_size, layout.fifo_cap
        self.ids = layout.ids
        self.ops, self.artifacts, self.sizes = [], {}, {}
        self.concurrent = {}
        self.aliases = {}

    @property
    def tile(self):
        return min(self.bucket, 8 if self.batched else 2)

    def state_op(self, function, *args):
        function(self, *args)

    def q4(self, key):
        return key + ".words" in self.ids

    def temp(self, name, nbytes):
        self.sizes[name] = max(self.sizes.get(name, 0), (nbytes + 127) & ~127)

    @staticmethod
    def scratch_slot(name):
        # Hazards are tracked by slot, so separate the independent embedding
        # projection and MTP hidden publication from the main scratch arena.
        return "draft_scratch" if name in ("input_e", "fc_e", "h") else "scratch"

    def emit(self, name, grid, threads, args, body, helpers="", writable_ctrl=False):
        signature, bindings = [], []
        if self.guarded:
            args = [*args, ("working", "RoundControlBlock", "loop_rcb")]
        if self.batched:
            args = [*args, ("batch", "Qwen4BatchCtrl", "ctrl")]
        for i, arg in enumerate([*args, ("ctrl", "Qwen4Ctrl", "qwen4_ctrl", writable_ctrl)]):
            var, dtype, key, *write = arg
            access = AccessMode.WRITE if write and write[0] else AccessMode.READ
            const = "" if access is AccessMode.WRITE else "const "
            signature.append(f"device {const}{dtype} *{var} [[buffer({i})]]")
            slot, offset = key if isinstance(key, tuple) else (key, 0)
            slot = self.aliases.get(slot, slot)
            if slot not in self.ids and slot not in self.sizes:
                raise KeyError(f"{name} requires {slot}")
            bindings.append((slot, offset, access))

        rows = {"repair": "(ctrl->ctrl_flags & 8u) ? ctrl->accepted_len : 0u",
                "wave": "ctrl->mtp_wave_b"}.get(self.mode, "rcb.active_M")
        # AR updates state in place. Repair kernels publish the shifted draft
        # prefix. Neither may execute even partially on a rejected count.
        guard = (f"if (!fits_context(rcb, M, {self.max_len}u)) return;"
                 if self.mode in ("ar", "repair") else "")
        header = (_CTRL_HEADER if (self.guarded or "emit_limit_plus_one" in body or "eos_plus_one" in body)
                  else _HEADER)
        prologue, control, group = "", "rcb", "tg"
        if self.guarded:
            control = "seed"
            prologue = "device const RoundControlBlock &rcb = *working;\n    "
            header = header.replace("constant RoundControlBlock &", "device const RoundControlBlock &")
            helpers = helpers.replace("constant RoundControlBlock &", "device const RoundControlBlock &")
        if self.batched:
            grid, prologue, rows = self.batch_launch(grid, args)
            prologue += "\n    "
            header = _BATCH_HEADER
            helpers = helpers.replace("constant RoundControlBlock &", "thread const RoundControlBlock &")
            control, group, guard = "runner_rcb", "group_id", ""
        source = header + helpers + f"""
kernel void {name}({', '.join(signature)},
    constant RoundControlBlock &{control} [[buffer(30)]],
    uint3 {group} [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint li [[thread_index_in_threadgroup]]) {{
    {prologue}const uint M = {rows};
    if (M == 0u || M > {self.bucket}u) return;
    {guard}
    {body}
}}
"""
        digest = sha256((source + str(threads)).encode()).hexdigest()
        kid = name + "_" + digest[:16]
        self.artifacts.setdefault(kid, KernelArtifactRef(kid, name, digest, source, False, threads))
        self.ops.append((name, kid, grid, threads, bindings))

    def _epoch_ranges(self):
        start = 0
        while start < len(self.ops):
            stop = self.concurrent.get(start, start + 1)
            if not start < stop <= len(self.ops):
                raise ValueError(f"invalid epoch range [{start}, {stop})")
            if any(k in self.concurrent for k in range(start + 1, stop)):
                raise ValueError(f"overlapping epoch range [{start}, {stop})")
            yield range(start, stop)
            start = stop

    def allocate(self):
        """First fit with inclusive epoch lifetimes so siblings cannot reuse scratch."""
        spans = {}
        for epoch in self._epoch_ranges():
            for i in epoch:
                *_, bindings = self.ops[i]
                for key, _, _ in bindings:
                    if key in self.sizes:
                        spans.setdefault(key, [epoch.start, epoch.start])[1] = epoch.start
        self.offsets = {}
        allocations = {"scratch": [], "draft_scratch": []}
        peak = dict.fromkeys(allocations, 0)
        for key, (first, last) in spans.items():
            slot = self.scratch_slot(key)
            live = sorted(r for r in allocations[slot] if r[2] >= first)
            size = self.sizes[key]
            start = 0
            for lo, hi, _ in live:
                if start + size <= lo:
                    break
                start = hi
            self.offsets[key] = start
            live.append((start, start + size, last))
            allocations[slot] = live
            peak[slot] = max(peak[slot], start + size)
        self.draft_bytes = peak["draft_scratch"]
        return peak["scratch"]

    def epochs(self):
        for epoch in self._epoch_ranges():
            launches = []
            for j in epoch:
                name, kid, grid, threads, bindings = self.ops[j]
                args = []
                for arg, (key, off, access) in enumerate(bindings):
                    nbytes = 0
                    if key in self.offsets:
                        size = self.sizes[key]
                        if not 0 <= off < size:
                            raise ValueError(f"invalid scratch offset {off} for {key} ({size} bytes)")
                        nbytes = size - off
                        off += self.offsets[key]
                        key = self.scratch_slot(key)
                    args.append(BufferBinding(arg, self.ids[key], off, access, nbytes))
                launches.append(LaunchNode(f"{name}_{j}", kid, grid, threads, 0, tuple(args)))
            yield EpochStep(epoch.start, len(launches) > 1, BarrierKind.NONE, (), tuple(launches))


def _q4_unpack(word, scale, bias, q0="q0", q1="q1"):
    """Dequantize eight weights once, before looping over activation rows."""
    return f"""
            float4 {q0}, {q1};
            {{
                ushort lo = ushort({word}), hi = ushort(({word}) >> 16);
                constexpr ushort4 shifts = ushort4(0,4,8,12);
                ushort4 low = (ushort4(lo) >> shifts) & ushort4(15);
                ushort4 high = (ushort4(hi) >> shifts) & ushort4(15);
                {q0} = fma(float4({scale}), float4(low), float4({bias}));
                {q1} = fma(float4({scale}), float4(high), float4({bias}));
            }}"""


def _matrix(t, key, tag, k, *, dense="bfloat", input_type="bfloat",
            lane_start="lane", lane_stride="32", count_expr="count", row_expr="r",
            cap=None, paired=False, scalar=False, cached=False):
    """One SIMD dot per row, optionally sharing inputs with a second dot at wr+N."""
    cap = "CAP" if cap is None else cap
    index = "" if scalar else "[r]"
    acc = "acc" + index
    up = "up_acc" + index

    def rows(body):
        if scalar:
            return body
        return f"""
            #pragma unroll
            for (uint r=0; r<{cap}; ++r) if (r<{count_expr}) {{
                {body}
            }}"""

    # Vary only the row loop across bucket sizes and expert counts. Each
    # lane walks the same packets, words and ordered pair of float4 dots.
    if t.q4(key):
        if k % 64:
            raise ValueError("Q4 projection width must be divisible by 64")
        args = [(tag, "uint", key+".words"), (tag+"S", "half", key+".scales"),
                (tag+"B", "half", key+".biases")]
        words = 4 if k % 1024 == 0 else 2 if k % 512 == 0 else 1
        width = words*8
        dtype = "uint" if words == 1 else f"uint{words}"
        weights_ptr = tag if words == 1 else f"reinterpret_cast<device const {dtype} *>({tag})"
        shift = {4: 1, 2: 2, 1: 3}[words]
        sub = "" if words == 1 else "[w]"
        weights = f"""
        {dtype} packet = {weights_ptr}[ulong(wr)*{k//width}+j];
        ulong group = ulong(wr)*{k//64} + (j >> {shift});
        float scale = float({tag}S[group]), bias = float({tag}B[group]);"""
        decode = _q4_unpack("packet"+sub, "scale", "bias")
        offset = "2*j" if words == 1 else f"2*(j*{words}+w)"
        mac = f"""
                uint i = ({row_expr})*{k//4} + {offset};
                auto v = reinterpret_cast<device const {input_type}4 *>(src);
                float4 a = float4(v[i]), b = float4(v[i+1]);
                {acc} += dot(a,q0) + dot(b,q1);"""
        if paired:
            weights += f"""
        {dtype} up_packet = {weights_ptr}[ulong(wr+N)*{k//width}+j];
        ulong up_group = group + N*{k//64};
        float up_scale = float({tag}S[up_group]), up_bias = float({tag}B[up_group]);"""
            decode += _q4_unpack("up_packet"+sub, "up_scale", "up_bias", "up_q0", "up_q1")
            mac += f"""
                {up} += dot(a,up_q0) + dot(b,up_q1);"""
        work = decode + rows(mac)
        if words > 1:
            unroll_w = "#pragma unroll\n        " if scalar or cap in (1, 2) else ""
            work = f"""
        {unroll_w}for (uint w=0; w<{words}; ++w) {{
            {work}
        }}"""
    else:
        args = [(tag, dense, key)]
        if k % 4 == 0:
            width = 4
            ptr = f"reinterpret_cast<device const {dense}4 *>({tag})"
            row = "row_cache[sg][j]" if cached else f"{ptr}[ulong(wr)*{k//4}+j]"
            weights = f"float4 w = float4({row});"
            mac = f"""
                float4 a = float4(reinterpret_cast<device const {input_type}4 *>(src)[({row_expr})*{k//4}+j]);
                {acc} += dot(a,w);"""
            if paired:
                up_row = f"row_cache[sg][{k//4}+j]" if cached else f"{ptr}[ulong(wr+N)*{k//4}+j]"
                weights += f"\n        float4 up_w = float4({up_row});"
                mac += f"\n                {up} += dot(a,up_w);"
        else:
            width = 1
            weights = f"float w = float({tag}[ulong(wr)*{k}+j]);"
            mac = f"float a = float(src[({row_expr})*{k}+j]);\n                {acc} = fma(a,w,{acc});"
            if paired:
                weights += f"\n        float up_w = float({tag}[ulong(wr+N)*{k}+j]);"
                mac += f"\n                {up} = fma(a,up_w,{up});"
        work = rows(mac)
    reduce = f"{acc} = simd_sum({acc});"
    if paired:
        reduce += f"\n                {up} = simd_sum({up});"
    return args, f"""
    for (uint j={lane_start}; j<{k//width}; j+={lane_stride}) {{
        {weights}
        {work}
    }}
    {rows(reduce)}
    """


def _dense(t, name, n, args, body, rows=1):
    groups = 4 if n >= 512 or name == "q4_moe_router_shared_gate" else 2
    tile = t.tile
    t.emit(name, ((n+groups-1)//groups, (t.bucket+tile-1)//tile, rows), (32, groups, 1), args, f"""
    constexpr uint CAP = {tile};
    uint col = tg.x*{groups} + sg, r0 = tg.y*CAP;
    if (col >= {n} || r0 >= M) return;
    uint count = min(CAP, M-r0), wr = col;
    float acc[CAP] = {{}};
    {body}
    """)


def linear(t, key, src, dst, n, k, *, name="q4_linear", rows=1):
    row = "r0+r" if rows == 1 else f"(r0+r)*{rows}+tg.z"
    weights, dot = _matrix(t, key, "wgt", k, row_expr=row, cap=t.tile)
    _dense(t, name, n, [("src", "bfloat", src), *weights, ("out", "bfloat", dst, True)],
           dot + f"""
    if (!lane) for (uint r=0; r<count; ++r) out[({row})*{n}+col] = bfloat(acc[r]);
    """, rows)


def qkvz_ab(t, p):
    c = t.c
    v = c.H_v*c.D_v
    qkv = 2*c.H_k*c.D_k + v
    tile = t.tile
    qz, qdot = _matrix(t, p+"qkvz", "qz", c.d_model, row_expr="r0+r", cap=tile)
    ab, adot = _matrix(t, p+"ab", "ab", c.d_model, row_expr="r0+r", cap=tile)
    _dense(t, "q4_qkvz_ab", qkv+v+2*c.H_v, [
        ("src", "bfloat", "x"), *qz, *ab, ("qkv", "bfloat", "qkv", True),
        ("z", "bfloat", "z", True), ("a", "bfloat", "a", True), ("b", "bfloat", "b", True)],
        f"""
    if (col < {qkv+v}) {{
        {qdot}
        if (!lane) for (uint r=0; r<count; ++r) {{
            if (col < {qkv}) qkv[(r0+r)*{qkv}+col] = bfloat(acc[r]);
            else z[(r0+r)*{v}+col-{qkv}] = bfloat(acc[r]);
        }}
    }} else {{
        wr -= {qkv+v};
        {adot}
        if (!lane) for (uint r=0; r<count; ++r) {{
            if (wr < {c.H_v}) a[(r0+r)*{c.H_v}+wr] = bfloat(acc[r]);
            else b[(r0+r)*{c.H_v}+wr-{c.H_v}] = bfloat(acc[r]);
        }}
    }}
    """)


def _hc_norm(t, p, *, inject=False, reduce_moe=False):
    """Normalize the stored BF16 stream values, accumulating squares in FP32."""
    c = t.c
    d, streams, top = c.d_model, c.streams, c.top_k
    vector = d % 4 == 0
    width, fp, bf = (d//4, "float4", "bfloat4") if vector else (d, "float", "bfloat")
    threads = min(256, (width+31)//32*32)
    args = [("h", bf, "h", inject)]
    name = "q4_hc_norm"
    setup = update = ""
    if inject:
        args.append(("alpha", "bfloat", "alpha"))
        name = "q4_hc_inject_norm"
        setup = "float gain = float(alpha[m*C+s]);"
        if reduce_moe:
            name = "q4_moe_reduce_hc_inject" + ("_norm" if p is not None else "")
            args.extend([("values", fp, "moe.values"), ("prob", "float", "moe.prob"),
                         ("gate", "float", "moe.gate")])
            setup += f"""
    constexpr uint K = {top};
    float shared_gate = gate[m];"""
            value = f"""
        {fp} weighted = {fp}(0.f);
        #pragma unroll
        for (uint j=0; j<K; ++j)
            weighted = fma({fp}(prob[m*K+j]), values[({t.bucket}+m*K+j)*W+i], weighted);
        {fp} v_shared = values[m*W+i];
        {fp} branch = {fp}({bf}(fma({fp}(shared_gate), v_shared, {fp}({bf}(weighted)))));"""
        else:
            args.append(("y", bf, "y"))
            value = f"{fp} branch = {fp}(y[m*W+i]);"
        update = value + f"""
        val = fma({fp}(gain), branch, val);
        {bf} stored = {bf}(val);
        h[base+i] = stored;
        val = {fp}(stored);"""
    normalize = ""
    if p is not None:
        args.extend([("scale", fp, p+"hc_norm.weight"), ("norm", bf, "norm", True)])
        normalize = f"""
    threadgroup float partial[T/32];
    float part = simd_sum(ss);
    if (!lane) partial[sg] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane<T/32 ? partial[lane] : 0.f)/float(D) + 1.e-6f);
    for (uint i=li; i<W; i+=T)
        norm[base+i] = {bf}(live[i/T]*inv*scale[s*W+i]);
    """
    squares = ("fma(val.x,val.x,fma(val.y,val.y,fma(val.z,val.z,fma(val.w,val.w,ss))))"
               if vector else "fma(val,val,ss)")
    t.emit(name, (streams, t.bucket, 1), (threads, 1, 1), args, f"""
    constexpr uint D = {d}, W = {width}, C = {streams}, T = {threads};
    uint m = tg.y, s = tg.x, base = (m*C+s)*W;
    if (m >= M) return;
    {setup}
    {fp} live[(W+T-1)/T];
    float ss = 0.f;
    for (uint i=li; i<W; i+=T) {{
        {fp} val = {fp}(h[base+i]);
        {update}
        live[i/T] = val;
        ss = {squares};
    }}
    {normalize}
    """)


def hc(t, p, *, inject=False, normalize=False, mixer=False):
    if inject or normalize:
        _hc_norm(t, p, inject=inject)
    c = t.c
    d, streams, rank = c.d_model, c.streams, c.hc_rank
    wide = d*streams
    # Dense projections return BF16. Q4 projections return FP32, with
    # the rank activation rounded to FP16 on entry to the up projection.
    low_type = "half" if t.q4(p+"up") else "bfloat"
    down_result = "acc[r]" if t.q4(p+"down") else "float(bfloat(acc[r]))"
    up_result = "acc[r]" if t.q4(p+"up") else "float(bfloat(acc[r]))"
    t.temp("hc.low", t.bucket*rank*2)
    tile = t.tile
    split = wide >= 1024
    lanes = dict(lane_start="sg*32u + lane", lane_stride="128u") if split else {}
    down, ddot = _matrix(t, p+"down", "down", wide, row_expr="r0+r", cap=tile, **lanes)
    args = [("src", "bfloat", "norm"), *down, ("low", low_type, "hc.low", True)]
    block_dot = block_write = ""
    if not mixer:
        block, bdot = _matrix(t, p+"block_inject", "block", wide, row_expr="r0+r", cap=tile, **lanes)
        args.extend([*block, ("alpha", "bfloat", "alpha", True)])
        block_dot = f"""else {{
        wr -= {rank};
        {bdot}
    }}"""
        block_write = f"""else {{
            alpha[(r0+r)*{streams}+wr] = bfloat(2.f/(1.f+exp(-float(bfloat(acc[r]))/{streams}.f)));
        }}"""
    # The wide dot splits K across four SIMD groups. Each group's partial
    # covers the same lanes for every row, independent of the active count.
    reduce = """
    threadgroup float partial[4][CAP];
    if (!lane) for (uint r=0; r<count; ++r) partial[sg][r] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!li) for (uint r=0; r<count; ++r) {
        acc[r] = partial[0][r] + partial[1][r] + partial[2][r] + partial[3][r];
    """ if split else "if (!lane) for (uint r=0; r<count; ++r) {"
    body = f"""
    if (col < {rank}) {{
        {ddot}
    }} {block_dot}
    {reduce}
        if (col < {rank}) {{
            float x = {down_result}/{streams}.f;
            low[(r0+r)*{rank}+col] = {low_type}(x/(1.f+exp(-x)));
        }} {block_write}
    }}
    """
    n = rank + (0 if mixer else streams)
    if split:
        t.emit("q4_hc_down_silu_alpha", (n, (t.bucket+tile-1)//tile, 1), (32, 4, 1), args, f"""
    constexpr uint CAP = {tile};
    uint col = tg.x, r0 = tg.y*CAP;
    if (r0 >= M) return;
    uint count = min(CAP, M-r0), wr = col;
    float acc[CAP] = {{}};
    {body}
    """)
    else:
        _dense(t, "q4_hc_down_silu_alpha", n, args, body)
    up, udot = _matrix(t, p+"up", "up", rank, input_type=low_type, row_expr="r0+r", cap=tile)
    args = [("src", low_type, "hc.low"), *up, ("norm", "bfloat", "norm"), ("x", "bfloat", "x", True)]
    if rank == 256 and t.q4(p+"up") and not t.batched:
        # One Q4 word per lane. Reuse the two FP16 vectors across streams.
        args[0] = ("src", "half4", "hc.low")
        t.emit("q4_hc_up_sigmoid_mean", ((d+3)//4, (t.bucket+1)//2, 1), (32, 4, 1), args, f"""
    constexpr uint TILE = {t.tile};
    uint col = tg.x*4 + sg, r0 = tg.y*TILE;
    if (col >= {d} || r0 >= M) return;
    uint tile_n = min(TILE, M-r0);
    half4 x0[TILE], x1[TILE];
    float mix[TILE] = {{}};
    #pragma unroll
    for (uint tr=0; tr<TILE; ++tr) if (tr<tile_n) {{
        uint i = (r0+tr)*64 + 2*lane;
        x0[tr] = src[i];
        x1[tr] = src[i+1];
    }}
    for (uint s=0; s<{streams}; ++s) {{
        uint wr = s*{d}+col;
        uint word = up[wr*32+lane], group = wr*4+(lane>>3);
        float scale = float(upS[group]), bias = float(upB[group]);
        {_q4_unpack("word", "scale", "bias")}
        #pragma unroll
        for (uint tr=0; tr<TILE; ++tr) if (tr<tile_n) {{
            float val = simd_sum(dot(float4(x0[tr]),q0) + dot(float4(x1[tr]),q1));
            if (!lane) mix[tr] += float(norm[(r0+tr)*{wide}+wr])/(1.f+exp(-val));
        }}
    }}
    if (!lane) for (uint tr=0; tr<tile_n; ++tr)
        x[(r0+tr)*{d}+col] = bfloat(mix[tr]/{streams}.f);
    """)
        return
    _dense(t, "q4_hc_up_sigmoid_mean", d, args, f"""
    float mix[CAP] = {{}};
    for (uint s=0; s<{streams}; ++s) {{
        wr = s*{d}+col;
        for (uint r=0; r<CAP; ++r) acc[r] = 0.f;
        {udot}
        if (!lane) for (uint r=0; r<count; ++r)
            mix[r] += float(norm[(r0+r)*{wide}+wr])/(1.f+exp(-{up_result}));
    }}
    if (!lane) for (uint r=0; r<count; ++r)
        x[(r0+r)*{d}+col] = bfloat(mix[r]/{streams}.f);
    """)


def _moe_projection(t, p, gu):
    """Slot zero is the shared expert. Other slots consume compacted pair lists."""
    c = t.c
    if gu:
        n, k = c.expert_dim, c.d_model
        src, dst = "x", "moe.active"
        common, routed = "shared_gu", "experts.gate_up_proj"
        name = "q4_moe_gu_swiglu_combined"
    else:
        n, k = c.d_model, c.expert_dim
        src, dst = "moe.active", "moe.values"
        common, routed = "down_proj.weight", "experts.down_proj"
        name = "q4_moe_down_combined"
    tile = t.tile if t.batched else (2 if gu else 4)

    # Multiple eight-row tiles of a hot expert reuse a single BF16 load per
    # column. Each SIMD lane owns its K coordinates throughout the launch.
    plane = k*(2 if gu else 1)
    cached = (t.batched and t.bucket > tile and k % 4 == 0 and plane <= 4096
              and not t.q4(p+common) and not t.q4(p+routed))
    columns = min(4, 8192//plane) if cached else 4
    preload = ""
    if cached:
        up_load = f"row_cache[sg][{k//4}+j] = matrix[ulong(wr+N)*{k//4}+j];" if gu else ""
        preload = f"""
    threadgroup bfloat4 row_cache[{columns}][{plane//4}];
    auto matrix = reinterpret_cast<device const bfloat4 *>(tg.y ? expert_w : shared_w);
    for (uint j=lane; j<{k//4}; j+=32) {{
        row_cache[sg][j] = matrix[ulong(wr)*{k//4}+j];
        {up_load}
    }}
    """

    def fence(value):
        # Shared projections return BF16. Quantized routed projections
        # return FP16. Do SwiGLU and the subsequent weighted sum in FP32.
        bf = f"float(bfloat({value}))"
        return f"tg.y ? float(half({value})) : {bf}" if t.q4(p+routed) else bf

    def project(single):
        options = dict(paired=gu, scalar=single, cap=tile, count_expr="active", cached=cached,
                       row_expr="tg_row[0]" if single else "tg_row[r0+r]")
        shared, sdot = _matrix(t, p+common, "shared_w", k, **options)
        experts, edot = _matrix(t, p+routed, "expert_w", k, **options)
        init = " = 0.f" if single else f"[{tile}] = {{}}"
        idx = "" if single else "[r]"
        out = "0" if single else "r0+r"
        write = f"float value = {fence('acc'+idx)};"
        if gu:
            write += f"""
                float up = {fence('up_acc'+idx)};
                dst[tg_outrow[{out}]*N+col] = bfloat(value/(1.f+exp(-value))*up);"""
        else:
            write += f"""
                dst[tg_outrow[{out}]*N+col] = value;"""
        if not single:
            write = f"""
            #pragma unroll
            for (uint r=0; r<{tile}; ++r) if (r<active) {{
                {write}
            }}"""
        dot = sdot if cached else f"if (!tg.y) {{ {sdot} }} else {{ {edot} }}"
        body = f"""
        float acc{init};
        {"float up_acc"+init+";" if gu else ""}
        {dot}
        if (!lane) {{
            {write}
        }}"""
        return shared, experts, body

    shared, experts, multi = project(False)
    singleton = ""
    if not t.batched:
        _, _, single = project(True)
        singleton = f"if (count==1) {{ {single} return; }}"
    routes = min(t.bucket*c.top_k, c.experts) if t.batched else t.bucket*c.top_k
    t.emit(name, ((n+columns-1)//columns, routes+1, 1), (32, columns, 1), [
        ("src", "bfloat", src), ("groups", "uint", "moe.groups"), *shared, *experts,
        ("dst", "bfloat" if gu else "float", dst, True)], f"""
    constexpr uint CAP = {t.bucket}, K = {c.top_k}, N = {n};
    if (tg.y>groups[0]) return;
    const uint base = tg.y ? 1+(tg.y-1)*(CAP+2) : 0u;
    const uint count = tg.y ? groups[base+1] : M;
    const uint expert = tg.y ? groups[base] : 0u;
    threadgroup uint tg_row[CAP], tg_outrow[CAP];
    if (li<count) {{
        uint pair = tg.y ? groups[base+2+li] : li;
        uint outrow = tg.y ? CAP+pair : li;
        tg_row[li] = {"tg.y ? pair/K : li" if gu else "outrow"};
        tg_outrow[li] = outrow;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col = tg.x*{columns}+sg;
    if (col>=N) return;
    uint wr = expert*{2 if gu else 1}*N+col;
    {preload}
    {singleton}
    for (uint r0=0; r0<count; r0+={tile}) {{
        uint active = min({tile}u, count-r0);
        {multi}
    }}
    """)


def moe(t, p, next_hc):
    c = t.c
    e, k, d = c.experts, c.top_k, c.d_model
    cap = max(8, t.bucket)
    t.temp("moe.scores", cap*e*4)
    t.temp("moe.gate", cap*4)
    t.temp("moe.prob", cap*k*4)
    t.temp("moe.groups", (1+cap*k*(cap+2))*4)
    t.temp("moe.active", cap*(k+1)*c.expert_dim*2)
    t.temp("moe.values", t.bucket*(k+1)*d*4)
    tile = t.tile
    router, rdot = _matrix(t, p+"router.weight", "router", d, dense="float", row_expr="r0+r", cap=tile)
    gate, gdot = _matrix(t, p+"shared_expert_gate.weight", "shared_w", d, dense="float", row_expr="r0+r", cap=tile)
    _dense(t, "q4_moe_router_shared_gate", e+1, [
        ("src", "bfloat", "x"), *router, *gate,
        ("scores", "float", "moe.scores", True), ("gate", "float", "moe.gate", True)], f"""
    if (col<{e}) {{
        {rdot}
        if (!lane) for (uint r=0; r<count; ++r) scores[(r0+r)*{e}+col] = acc[r];
    }} else {{
        wr = 0;
        {gdot}
        if (!lane) for (uint r=0; r<count; ++r) gate[r0+r] = acc[r];
    }}
    """)
    # Keep probability slots in top-k order. Only the dispatch table is sorted.
    threads = 32*min(t.bucket, 16)
    t.emit("q4_moe_topk8_compact", (1, 1, 1), (threads, 1, 1), [
        ("scores", "float", "moe.scores"), ("prob", "float", "moe.prob", True),
        ("groups", "uint", "moe.groups", True), ("gate", "float", "moe.gate", True)], f"""
    constexpr uint CAP = {t.bucket}, K = {k}, E = {e}, L = (E+31)/32;
    threadgroup uint ids[CAP*K], seen[L], prefix[L], counts[E], rank[CAP*K];
    for (uint row=sg; row<M; row+={threads//32}) {{
        if (!lane) gate[row] = 1.f/(1.f+exp(-gate[row]));
        float scores_local[L], mass[K], peak = 0.f, total = 0.f;
        bool bad = false;
        for (uint j=0; j<L; ++j) {{
            uint i = lane+j*32;
            float v = i<E ? scores[row*E+i] : -INFINITY;
            if (i<E && !isfinite(v)) {{ bad = true; v = 0.f; }}
            scores_local[j] = v;
        }}
        bad = simd_any(bad);
        for (uint a=0; a<K; ++a) {{
            float best = -INFINITY;
            uint id = E;
            for (uint j=0; j<L; ++j) if (scores_local[j]>best) {{
                best = scores_local[j];
                id = j*32+lane;
            }}
            float v = simd_max(best);
            uint chosen = simd_min(best==v ? id : E);
            if (id==chosen) scores_local[id/32] = -INFINITY;
            if (!lane) ids[row*K+a] = chosen;
            if (a==0) peak = v;
            mass[a] = exp(v-peak);
            total += mass[a];
        }}
        for (uint a=lane; a<K; a+=32)
            prob[row*K+a] = bad ? NAN : mass[a]/(total+1.e-20f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pairs = M*K;
    // At most 512 pairs. A single ordered pass avoids atomic races and
    // assigns stable per-expert ranks without scanning preceding pairs.
    if (!li) {{
        for (uint w=0; w<L; ++w) seen[w] = 0;
        for (uint j=0; j<pairs; ++j) {{
            uint id = ids[j], bit = 1u << (id & 31u);
            if (!(seen[id>>5] & bit)) counts[id] = 0;
            seen[id>>5] |= bit;
            rank[j] = counts[id]++;
        }}
        uint total = 0;
        for (uint w=0; w<L; ++w) {{
            prefix[w] = total;
            total += popcount(seen[w]);
        }}
        groups[0] = total;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li<pairs) {{
        uint id = ids[li], word = id>>5, bit = 1u << (id & 31u);
        uint idx = prefix[word] + popcount(seen[word] & (bit-1u));
        uint base = 1+idx*(CAP+2);
        if (!rank[li]) {{
            groups[base] = id;
            groups[base+1] = counts[id];
        }}
        groups[base+2+rank[li]] = li;
    }}
    """)
    _moe_projection(t, p, True)
    _moe_projection(t, p, False)
    _hc_norm(t, next_hc, inject=True, reduce_moe=True)


_LM_HELPERS = """
struct Qwen4Top2 {
    float a, b, mass;
    int first, second;
};

inline Qwen4Top2 q4_empty() {
    return Qwen4Top2{-INFINITY, -INFINITY, 0.f, 0x7fffffff, 0x7fffffff};
}

inline void q4_offer(thread Qwen4Top2 &p, float value, int id) {
    if ((as_type<uint>(value)&0x7fffffffu)>=0x7f800000u) return;
    if (value>p.a || (value==p.a && id<p.first)) {
        p.b = p.a;
        p.second = p.first;
        p.a = value;
        p.first = id;
    } else if (id!=p.first && (value>p.b || (value==p.b && id<p.second))) {
        p.b = value;
        p.second = id;
    }
}

// Each nonempty input stores sum(exp(logit - a)). Rescale before combining.
inline Qwen4Top2 q4_simd_top2(Qwen4Top2 p) {
    Qwen4Top2 q;
    q.a = simd_max(p.a);
    q.first = simd_min(p.a==q.a ? p.first : 0x7fffffff);
    float v = p.first==q.first ? p.b : p.a;
    int id = p.first==q.first ? p.second : p.first;
    q.b = simd_max(v);
    q.second = simd_min(v==q.b ? id : 0x7fffffff);
    q.mass = simd_sum(p.mass==0.f ? 0.f : p.mass*exp(p.a-q.a));
    return q;
}
"""


def lm_head(t):
    """Score one vocabulary row per SIMD lane in the panel reduction."""
    c = t.c
    draft = t.mode in ("wave", "repair")
    repair = t.mode == "repair"
    cap = 1 if repair else t.bucket
    panels = (c.vocab+LM_PANEL_ROWS-1)//LM_PANEL_ROWS
    t.temp("lm.panels", cap*panels*20)  # Three floats and two int IDs per panel
    w, dot = _matrix(t, "lm_head", "head", c.d_model, row_expr="M-1" if repair else "r", cap=cap)
    args = [("src", "bfloat", "x"), *w, ("panels", "Qwen4Top2", "lm.panels", True)]
    shape = f"""
    constexpr uint CAP = {cap}, P = {panels}, V = {c.vocab}, PANEL = {LM_PANEL_ROWS};
    constexpr uint V_VALID = {t.valid_vocab_size};
    constexpr bool target = {"false" if draft else "true"};
    uint count = {"1u" if repair else "M"};
    uint length = V_VALID;"""
    gather = "uint wr = index;"
    score = "float(bfloat(acc[r]))"
    debug = ""
    if draft:
        prefix = "q4_draft_lm_head"
        panel_name = prefix+"_shortlist_panel_top2"
        if t.shortlist_size:
            args.extend([("fixed_ids", "int", "shortlist_ids"), ("fifo", "int", "draft_fifo_ids")])
            shape += f"""
    constexpr uint S = {t.shortlist_size};
    bool shortlist = (ctrl->ctrl_flags & 1u) != 0;
    if (shortlist) length = min(V_VALID,S+min(ctrl->fifo_len,{t.fifo_cap}u));"""
            gather = """
        uint wr = shortlist ? uint(index<S ? fixed_ids[index] : fifo[index-S]) : index;"""
            if t.q4("lm_head"):
                score = "shortlist ? acc[r] : float(bfloat(acc[r]))"
        publish = """
        ctrl->mtp_top2_id[2*m] = p.first;
        ctrl->mtp_top2_p[2*m] = 1.f/p.mass;
        ctrl->mtp_top2_id[2*m+1] = length>1 ? p.second : p.first;
        ctrl->mtp_top2_p[2*m+1] = length>1 ? exp(p.b-p.a)/p.mass : 0.f;
        """
    else:
        prefix = "q4_lm_head"
        panel_name = prefix+"_panel_top2"
        args.append(("debug", "bfloat", "debug_logits", True))
        debug = "if (ctrl->ctrl_flags & 4u) debug[r*V+wr] = bfloat(logit);"
        publish = """
        ctrl->verify_preds[m] = !poisoned && p.first < int(V_VALID) && p.mass>0.f ? p.first : -1;
        ctrl->verify_probs[m] = poisoned ? NAN : (p.mass>0.f ? 1.f/p.mass : 0.f);
        """
        if t.mode == "ar":
            publish += """
        ctrl->accepted_len = uint(ctrl->verify_preds[0]>=0);
        ctrl->bonus_token = ctrl->verify_preds[0];
        ctrl->target_p_top1 = ctrl->verify_probs[0];
        ctrl->accept_path[0] = 0;
        ctrl->emitted_tokens[0] = ctrl->bonus_token;
        """
    t.emit(panel_name, (panels, 1, 1), (32, 4, 1), args, shape + f"""
    uint begin = tg.x*PANEL;
    // Debug capture retains the physical row stride, including padding.
    uint scored = target && (ctrl->ctrl_flags & 4u) ? V : length;
    if (begin>=scored) return;
    threadgroup float values[CAP][PANEL];
    threadgroup int ids[PANEL];
    for (uint i=sg; i<PANEL; i+=4) {{
        uint index = begin+i;
        if (index>=scored) break;
        {gather}
        float acc[CAP] = {{}};
        {dot}
        if (!lane) {{
            ids[i] = int(wr);
            for (uint r=0; r<count; ++r) {{
                float logit = {score};
                values[r][i] = logit;
                {debug}
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r=sg; r<count; r+=4) {{
        Qwen4Top2 p = q4_empty();
        bool valid = begin+lane < length;
        bool bad = valid && (as_type<uint>(values[r][lane]) & 0x7fffffffu) >= 0x7f800000u;
        if (valid) q4_offer(p,values[r][lane],ids[lane]);
        p = q4_simd_top2(p);
        float mass = valid && !bad ? exp(values[r][lane]-p.a) : 0.f;
        p.mass = simd_sum(mass);
        if (target && simd_any(bad)) p.mass = -1.f;
        if (!lane) panels[r*P+tg.x] = p;
    }}
    """, helpers=_LM_HELPERS)
    t.emit(prefix+"_global_reduce", (cap, 1, 1), (256, 1, 1),
           [("panels", "Qwen4Top2", "lm.panels")], shape + f"""
    uint m = tg.x, end = (length+PANEL-1)/PANEL;
    if (m>=count) return;
    Qwen4Top2 p = q4_empty();
    bool poisoned = false;
    for (uint i=li; i<end; i+=256) {{
        Qwen4Top2 q = panels[m*P+i];
        if (target && q.mass < 0.f) {{ poisoned = true; continue; }}
        if (q.mass==0.f) continue;
        float prev = p.a;
        q4_offer(p,q.a,q.first);
        q4_offer(p,q.b,q.second);
        p.mass = p.mass*exp(prev-p.a) + q.mass*exp(q.a-p.a);
    }}
    threadgroup Qwen4Top2 partial[8];
    p = q4_simd_top2(p);
    if (target && simd_any(poisoned)) p.mass = -1.f;
    if (!lane) partial[sg] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    if (target) poisoned = simd_any(lane < 8 && partial[lane].mass < 0.f);
    p = q4_empty();
    if (lane<8 && !poisoned) p = partial[lane];
    p = q4_simd_top2(p);
    if (!lane) {{
        {publish}
    }}
    """, helpers=_LM_HELPERS, writable_ctrl=True)


# Negative indices address the suffix of committed history. For nonnegative
# indices walk parent links, so sibling rows never contribute to a convolution.
_HISTORY = """
inline int previous(constant RoundControlBlock &rcb, int node) {
    return node < 0 ? node - 1 : rcb.anc[node];
}
"""


def ple_block(t, p):
    """Compute the two independent projections, then one gate per residual stream."""
    c = t.c
    d, wide = c.d_model, c.d_model*c.streams
    p += "ple."
    for key, width in (("ple.k", wide), ("ple.v", d), ("ple.gated_v", wide), ("ple.gated_v_norm", wide)):
        t.temp(key, t.bucket*width*2)
    t.concurrent[len(t.ops)] = len(t.ops)+2
    linear(t, p+"key_proj.weight", "ple_embed_in", "ple.k", wide, c.ple_dim, name="q4_ple_key_proj")
    linear(t, p+"value_proj.weight", "ple_embed_in", "ple.v", d, c.ple_dim, name="q4_ple_value_proj")
    # Each SIMD group owns a full stream. All gains were folded in FP32 at load.
    t.emit("q4_ple_gate_norm", (c.streams, t.bucket, 1), (32, 1, 1), [
        ("key", "bfloat", "ple.k"), ("value", "bfloat", "ple.v"), ("h", "bfloat", "h"),
        ("kg", "float", p+"norm_key.weight"), ("qg", "float", p+"norm_query.weight"),
        ("cg", "float", p+"norm_conv.weight"), ("skip", "bfloat", "ple.gated_v", True),
        ("rows", "bfloat", "ple.gated_v_norm", True)], f"""
    constexpr uint D = {d}, W = {wide};
    """ + """
    uint m = tg.y, s = tg.x*D, base = m*W+s;
    if (m >= M) return;
    float kk = 0.f, qq = 0.f;
    for (uint j=lane; j<D; j+=32) {
        float k = float(key[base+j]), q = float(h[base+j]);
        kk = fma(k,k,kk);
        qq = fma(q,q,qq);
    }
    float ik = rsqrt(simd_sum(kk)/float(D)+1.e-6f);
    float iq = rsqrt(simd_sum(qq)/float(D)+1.e-6f);
    float g = 0.f;
    for (uint j=lane; j<D; j+=32) {
        float k = float(bfloat(float(key[base+j])*ik*kg[s+j]));
        float q = float(bfloat(float(h[base+j])*iq*qg[s+j]));
        g += float(bfloat(k*q));
    }
    g = float(bfloat(simd_sum(g)));
    g = float(bfloat(g/sqrt(float(D))));
    g = float(bfloat(sign(g)*sqrt(max(abs(g),1.e-6f))));
    float gate = float(bfloat(1.f/(1.f+exp(-g)))), vv = 0.f;
    for (uint j=lane; j<D; j+=32) {
        bfloat v = bfloat(gate*float(value[m*D+j]));
        skip[base+j] = v;
        vv = fma(float(v),float(v),vv);
    }
    float iv = rsqrt(simd_sum(vv)/float(D)+1.e-6f);
    for (uint j=lane; j<D; j+=32)
        rows[base+j] = bfloat(float(skip[base+j])*iv*cg[s+j]);
    """)
    t.state_op(_ple_conv, p, wide)


def _ple_conv(t, p, wide):
    ar = t.mode == "ar"
    args = [("x", "bfloat", "ple.gated_v_norm"), ("skip", "bfloat", "ple.gated_v"),
            ("w", "bfloat", p+"conv1d.weight"), ("hist", "bfloat", "ple_conv_hist", ar),
            ("h", "bfloat", "h", True)]
    if not ar:
        args.append(("rows", "bfloat", "ple_conv_pending", True))
    t.emit("q4_ple_conv_silu_add", ((wide+127)//128, t.bucket, 1), (128, 1, 1), args, f"""
    constexpr uint W = {wide};
    """ + """
    uint j = tg.x*128+li, m = tg.y, i = m*W+j;
    if (m>=M || j>=W) return;
    int node = int(m), taps[4];
    for (int k=3; k>=0; --k) {
        taps[k] = node;
        for (uint a=0; a<3; ++a) node = previous(rcb,node);
    }
    float acc = 0.f;
    for (uint k=0; k<4; ++k) {
        int at = taps[k];
        float sample = at < 0 ? float(hist[(9+at)*W+j]) : float(x[at*W+j]);
        acc = fma(sample,float(w[j*4+k]),acc);
    }
    float conv_acc = float(bfloat(acc));
    bfloat conv = bfloat(conv_acc/(1.f+exp(-conv_acc)));
    bfloat branch = bfloat(float(skip[i])+float(conv));
    h[i] = bfloat(float(h[i])+float(branch));
    """ + ("""
    for (uint k=1; k<9; ++k) hist[(k-1)*W+j] = hist[k*W+j];
    hist[8*W+j] = x[i];
    """ if ar else "rows[i] = x[i];"), helpers=_HISTORY)


def _causal_conv(t, p, kind, width, dilation, source, history, pending, output):
    update = t.mode == "ar"
    args = [("x", "bfloat", source), ("w", "bfloat", p + kind + "_conv.weight"),
            ("hist", "bfloat", history, update), ("out", "float", output, True)]
    if not update:
        args.append(("rows", "bfloat", pending, True))
    # One SIMD group per head. Round the SiLU once, then keep Q and K
    # in registers through the reduction. Value heads own their gates.
    c = t.c
    name, groups, threads = "q4_delta_conv_silu", 2*c.H_k+c.H_v, 32
    t.temp(output, t.bucket*width*4)
    t.temp("delta_coeff", t.bucket*c.H_v*2*4)
    args.extend([("a", "bfloat", "a"), ("b", "bfloat", "b"),
                 ("alog", "float", p+"A_log"), ("bias", "float", p+"dt_bias"),
                 ("coeff", "float", "delta_coeff", True)])
    setup = _delta_dims(c) + """
    bool is_v = tg.x >= 2*Hk;
    uint start = is_v ? 2*K+(tg.x-2*Hk)*Dv : tg.x*Dk;
    uint size = is_v ? Dv : Dk;
    float vals[stripes], ss = 0.f;"""
    result = """
        if (is_v) out[i] = float(y);
        else {
            vals[u/32] = float(y);
            ss = fma(float(y), float(y), ss);
        }"""
    finish = """
    if (!is_v) {
        float scale = rsqrt(simd_sum(ss)+1.e-6f);
        if (tg.x < Hk) scale *= rsqrt(float(Dk));
        for (uint u=lane; u<Dk; u+=32)
            out[m*W+start+u] = vals[u/32]*scale;
    } else if (!lane) {
        uint vh = tg.x-2*Hk, head = m*Hv + vh;
        float dt = float(a[head])+bias[vh];
        float tail = exp(-abs(dt));
        float sp = max(dt, 0.f) + (tail < .001f ? tail*(1.f-.5f*tail) : log(1.f+tail));
        coeff[2*head] = exp(-exp(alog[vh])*sp);
        coeff[2*head+1] = 1.f/(1.f + exp(-float(b[head])));
    }"""
    t.emit(name, (groups, t.bucket, 1), (threads, 1, 1), args, setup + f"""
    constexpr uint dilation = {dilation}, past = 3*dilation, T = {threads};
    """ + """
    uint m = tg.y;
    if (m >= M) return;
    int node = int(m);
    int taps[4];
    for (int tap = 3; tap >= 0; --tap) {
        taps[tap] = node;
        for (uint d = 0; d < dilation; ++d) node = previous(rcb, node);
    }
    for (uint u=li; u<size; u+=T) {
        uint j = start+u, i = m*W+j;
        float acc = 0.f;
        for (uint k = 0; k < 4; ++k) {
            int r = taps[k];
            float v = r < 0 ? float(hist[(int(past)+r)*W+j]) : float(x[r*W+j]);
            acc = fma(v, float(w[j*4+k]), acc);
        }
        bfloat y = bfloat(acc / (1.f + exp(-acc)));
    """ + result + ("""
        for (uint k = 1; k < past; ++k) hist[(k-1)*W+j] = hist[k*W+j];
        hist[(past-1)*W+j] = x[i];
    """ if update else "rows[i] = x[i];") + """
    }
    """ + finish, helpers=_HISTORY)


def _delta_dims(c):
    return f"""
    constexpr uint Hk = {c.H_k}, Hv = {c.H_v}, Dk = {c.D_k}, Dv = {c.D_v};
    constexpr uint K = Hk*Dk, V = Hv*Dv, W = 2*K + V, stripes = (Dk + 31)/32;
    """


_DELTA_UPDATE4 = "fma(float4(u), k_hat, gamma*prev)"


def _delta_scan4(t, ar, groups):
    # A lane owns the same four coordinates throughout the tree. No other
    # lane reads its candidate entries, even when multiple nodes share a parent.
    candidates = "" if ar else f"""
    constexpr uint nodes = {t.bucket};
    threadgroup float4 tg_cand[2][nodes][32];
    """
    source = "state[row]" if ar else "rcb.anc[m] < 0 ? initial : tg_cand[sg][rcb.anc[m]][lane]"
    publish = "state[row] = next;" if ar else """
        tg_cand[sg][m][lane] = next;
        if (dv == 0 && vh % (Hv/Hk) == 0)
            keys[(m*Hk+kh)*32+lane] = k_hat;
        if (!lane) {
            updates[vi] = u;
            if (!dv) gammas[head] = gamma;
        }
    """
    # A fixture with an odd value width can have unaligned convolution rows.
    vector = "float4" if t.c.H_v*t.c.D_v % 4 == 0 else "packed_float4"
    return _delta_dims(t.c) + candidates + f"""
    uint dv = {groups}*tg.x + sg, vh = tg.y, kh = vh / (Hv/Hk);
    if (dv >= Dv) return;
    uint row = (vh*Dv + dv)*32 + lane;
    {"" if ar else "float4 initial = state[row];"}
    for (uint m = 0; m < M; ++m) {{
        uint head = m*Hv + vh, vi = head*Dv + dv, qi = m*W + kh*Dk;
        float gamma = coeff[2*head], beta = coeff[2*head+1];
        auto qk = reinterpret_cast<device const {vector} *>(conv + qi);
        float4 q4 = qk[lane], k_hat = qk[K/4+lane];
        float4 prev = {source};
        float4 prior = gamma*prev;
        float pred = dot(prior, k_hat);
        float u = beta*(conv[m*W + 2*K + vh*Dv + dv]-simd_sum(pred));
        float4 next = {_DELTA_UPDATE4};
        float dotq = dot(next, q4);
        float value = simd_sum(dotq);
        if (!lane) values[vi] = value;
        {publish}
    }}
    """


def delta(t, p, i):
    c, ar = t.c, t.mode == "ar"
    k, v = c.H_k * c.D_k, c.H_v * c.D_v
    width = 2*k + v
    _causal_conv(t, p, "delta", width, 1, "qkv", ("delta_conv_hists", i*3*width*2),
                 ("delta_conv_pending", i*8*width*2), "delta_conv")
    t.temp("delta_values", t.bucket * v * 4)
    vector = c.D_k == 128
    dtype = "float4" if vector else "float"
    groups = 2 if vector and not ar else 4
    args = [
        ("conv", "float", "delta_conv"), ("coeff", "float", "delta_coeff"),
        ("state", dtype, ("delta_states", i*v*c.D_k*4), ar),
        ("values", "float", "delta_values", True),
    ]
    if not ar:
        args.extend([
            ("keys", dtype, ("delta_journal_k", i*8*k*4), True),
            ("updates", "float", ("delta_journal_u", i*8*v*4), True),
            ("gammas" if vector else "gamma", "float", ("delta_journal_g", i*8*c.H_v*4), True),
        ])
    # A SIMD group holds one value row of each candidate privately. Store
    # only the per-node rank-one update for subsequent accepted-path replay.
    scan = _delta_scan4(t, ar, groups) if vector else _delta_dims(c) + f"""
    constexpr uint nodes = {t.bucket};
    """ + """
    uint dv = 4*tg.x + sg, vh = tg.y, kh = vh / (Hv/Hk);
    if (dv >= Dv) return;
    uint row = (vh*Dv + dv)*Dk;
    float candidates[nodes][stripes];
    for (uint m = 0; m < M; ++m) {
        uint head = m*Hv + vh, vi = head*Dv + dv, qi = m*W + kh*Dk;
        float decay = coeff[2*head], beta = coeff[2*head+1];
        float k_hat[stripes], prior[stripes], pred = 0.f;
        int parent = rcb.anc[m];
        for (uint j = lane; j < Dk; j += 32) {
            uint r = j/32;
            k_hat[r] = conv[qi+K+j];
            float prev = parent < 0 ? state[row+j] : candidates[parent][r];
            prior[r] = decay*prev;
            pred = fma(prior[r], k_hat[r], pred);
        }
        float u = beta*(float(conv[m*W + 2*K + vh*Dv + dv])-simd_sum(pred));
        float dotq = 0.f;
        for (uint j = lane; j < Dk; j += 32) {
            uint r = j/32;
            float next = fma(u, k_hat[r], prior[r]);
            dotq = fma(next, conv[qi+j], dotq);
            candidates[m][r] = next;
    """ + ("state[row+j] = next;" if ar else """
            if (dv == 0 && vh % (Hv/Hk) == 0)
                keys[m*K + kh*Dk + j] = k_hat[r];
    """) + """
        }
        float value = simd_sum(dotq);
        if (!lane) {
            values[vi] = value;
    """ + ("" if ar else """
            updates[vi] = u;
            if (!dv) gamma[head] = decay;
    """) + """
        }
    }
    """
    t.emit("q4_delta_scan_ar" if ar else "q4_delta_verify",
           ((c.D_v+groups-1)//groups, c.H_v, 1), (32, groups, 1), args, scan)
    t.emit("q4_delta_gated_rmsnorm", (c.H_v, t.bucket, 1), (32, 1, 1), [
        ("y", "float", "delta_values"), ("z", "bfloat", "z"),
        ("w", "bfloat", p + "delta_norm.weight"), ("out", "bfloat", "attn", True),
    ], _delta_dims(c) + """
    uint base = tg.y*V + tg.x*Dv;
    if (tg.y >= M) return;
    float ss = 0.f;
    for (uint j = lane; j < Dv; j += 32) ss = fma(y[base+j], y[base+j], ss);
    float scale = rsqrt(simd_sum(ss)/float(Dv)+1.e-6f);
    for (uint j = lane; j < Dv; j += 32) {
        float a = float(bfloat(y[base+j]*scale));
        float b = float(bfloat(a*float(w[j])));
        out[base+j] = bfloat(b/(1.f + exp(-float(z[base+j]))));
    }
    """)


def _qsa_dims(t):
    c = t.c
    return f"""
    constexpr uint H = {c.n_heads}, KV = {c.kv_heads}, D = {c.head_dim};
    constexpr uint IH = {c.index_heads}, R = {c.index_dim}, rope = {c.rope_dim};
    constexpr uint L = {t.max_len}, B = {c.budget}, N = KV*D, G = 2*H*D;
    constexpr uint W = G + 2*N + (IH+1)*R;
    """


def _qsa_paths(t):
    # Rows 8 and 9 denote the saved first-wave branches.
    if t.mode == "wave":
        parent = "return lag ? 8u + uint(ctrl->mtp_wave_src[m]) : m;"
        position = "return uint(rcb.pos) + uint(ctrl->mtp_wave_depth);"
    elif t.mode in ("ar", "repair"):
        parent = "return m-lag;"
        position = "return uint(rcb.pos) + m;"
    else:
        parent = "for (uint i = 0; i < lag; ++i) m = uint(rcb.anc[m]); return m;"
        position = "return rcb.row_pos[m];"
    return f"""
inline uint path_row(constant RoundControlBlock &rcb, device const Qwen4Ctrl *ctrl,
                     uint m, uint lag) {{ {parent} }}
inline uint time_at(constant RoundControlBlock &rcb, device const Qwen4Ctrl *ctrl,
                    uint m) {{ {position} }}
"""


def _sdpa_stripes(d):
    # Both split and single-pass attention visit the same coordinates in a
    # lane, independent of the number of active rows.
    if d % 128 == 0:
        init = """
    constexpr uint D4 = D/4, stripes4 = D4/32;
    threadgroup float4 acc[4][D4];
    float4 qreg[stripes4], y[stripes4];
    auto query4 = reinterpret_cast<device const bfloat4 *>(q+qbase);
    #pragma unroll
    for (uint u = 0; u < stripes4; ++u) {
        qreg[u] = float4(query4[lane+32*u]);
        y[u] = float4(0.f);
    }
    """
        score = """
        auto key4 = reinterpret_cast<device const bfloat4 *>(key);
        #pragma unroll
        for (uint u = 0; u < stripes4; ++u)
            s += dot(qreg[u], float4(key4[lane+32*u]));
        """
        update = """
        auto val4 = reinterpret_cast<device const bfloat4 *>(key+stride);
        #pragma unroll
        for (uint u = 0; u < stripes4; ++u)
            y[u] = fma(float4(prob), float4(val4[lane+32*u]), y[u]*scale);
        """
        stage = """
    #pragma unroll
    for (uint u = 0; u < stripes4; ++u) acc[sg][lane+32*u] = y[u];
    """
        return init, score, update, stage, "acc[k][j/4][j%4]"
    init = """
    constexpr uint stripes = (D+31)/32;
    threadgroup float acc[4][D];
    float qreg[stripes], y[stripes];
    for (uint j = lane; j < D; j += 32) {
        qreg[j/32] = float(q[qbase+j]);
        y[j/32] = 0.f;
    }
    """
    score = """
        for (uint j = lane; j < D; j += 32)
            s = fma(qreg[j/32], float(key[j]), s);
    """
    update = """
        for (uint j = lane; j < D; j += 32)
            y[j/32] = fma(prob, float(key[stride+j]), y[j/32]*scale);
    """
    stage = "for (uint j = lane; j < D; j += 32) acc[sg][j] = y[j/32];"
    return init, score, update, stage, "acc[k][j]"


def qsa(t, p, i):
    c, m = t.c, t.bucket
    h, d, n = c.n_heads, c.head_dim, c.kv_heads * c.head_dim
    # Four accumulation rows plus one peak and sum per SIMD group.
    if (4*d + 8)*4 > 32768:
        raise ValueError("Qwen4 attention exceeds static threadgroup memory")
    ih, r, keep = c.index_heads, c.index_dim, c.budget//4
    wave = t.mode == "wave"
    ar = t.mode == "ar"
    scope = "mtp_" if t.mode in ("wave", "repair") else "qsa_"
    dims, paths = _qsa_dims(t), _qsa_paths(t)

    def slot(name, size):
        return scope + name, i*size*2

    kv = slot("kv", 2*t.max_len*n)
    blocks = slot("index_blocks", ((t.max_len+3)//4)*r)
    tail = slot("index_raw_tail", 3*r)
    pending = slot("pending_kv", 2*8*n)
    raw = slot("pending_raw", 8*r)
    pooled = slot("pending_blocks", 8*r)
    selected = slot("selected_blocks", 8*keep*2)
    t.temp("qsa_queries", m*h*d*2)
    t.temp("qsa_index_queries", m*ih*r*2)
    # One SIMD group per Q/K or index head. A completed block pools raw
    # keys first, then uses RMS and RoPE at the block's starting position.
    t.emit("q4_qsa_prep", (h+c.kv_heads+ih+1, m, 1), (32, 1, 1), [
        ("x", "bfloat", "qkv_idx"), ("qw", "float", p + "q_norm.weight"),
        ("kw", "float", p + "k_norm.weight"), ("iw", "float", p + "index_q_norm.weight"),
        ("bw", "float", p + "index_k_norm.weight"), ("tail", "bfloat", tail, ar),
        ("query", "bfloat", "qsa_queries", True), ("iq", "bfloat", "qsa_index_queries", True),
        ("kv", "bfloat", kv if ar else pending, True),
        ("pooled", "bfloat", blocks if ar else pooled, True),
    ] + ([] if ar else [("raw", "bfloat", raw, True)])
      + ([("wraw", "bfloat", "mtp_w1_raw")] if wave else []), dims + f"""
    constexpr bool direct = {"true" if ar else "false"};
    """ + """
    uint m = tg.y, h = tg.x;
    if (m >= M) return;
    uint pos = time_at(rcb, ctrl, m), base = m*W;
    bool is_q = h < H, is_k = h >= H && h < H+KV;
    bool pool = h == H+KV+IH;
    uint width = h < H+KV ? D : R;
    device const float *gain = is_q ? qw : is_k ? kw : pool ? bw : iw;
    device bfloat *out = is_q ? query + (m*H+h)*D :
                         is_k ? kv + (direct ? pos : m)*N + (h-H)*D :
                         pool ? pooled + (direct ? pos/4 : m)*R : iq + (m*IH+h-H-KV)*R;
    uint src = base + (is_q ? h*2*D : is_k ? G+(h-H)*D : G+2*N+(h-H-KV)*R);
    threadgroup bfloat buf[D > R ? D : R];
    float ss = 0.f;
    for (uint j = lane; j < width; j += 32) {
        float v = float(x[src+j]);
        if (is_k) kv[(direct ? L+pos : 8+m)*N+(h-H)*D+j] = x[src+N+j];
        if (pool) {
    """ + ("" if ar else "raw[m*R+j] = x[src+j];") + """
            if ((pos & 3u) != 3u) {
    """ + ("tail[(pos%4)*R+j] = x[src+j];" if ar else "out[j] = bfloat(0.f);") + """
                continue;
            }
            float sum = 0.f;
            for (uint u = 0; u < 4; ++u) {
                uint at = pos-3+u;
                if (at < uint(rcb.pos)) sum += float(tail[(at%4)*R+j]);
                else {
                    uint row = path_row(rcb, ctrl, m, pos-at);
    """ + ("if (row >= 8) sum += float(wraw[(row-8)*R+j]); else " if wave else "") + """
                    sum += float(x[(row+1)*W-R+j]);
                }
            }
            v = float(bfloat(sum*.25f));
    """ + ("for (uint a=0; a<3; ++a) tail[a*R+j]=bfloat(0.f);" if ar else "") + """
        }
        buf[j] = bfloat(v);
        ss = fma(v, v, ss);
    }
    if (pool && (pos & 3u) != 3u) return;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(ss)/float(width)+1.e-6f);
    for (uint j = lane; j < rope/2; j += 32) {
        uint k = j + rope/2;
        float a = float(bfloat(float(buf[j])*inv*gain[j]));
        float b = float(bfloat(float(buf[k])*inv*gain[k]));
        float phase = float(pool ? pos-3 : pos)*pow(1.e7f, -2.f*float(j)/float(rope ? rope : 1));
        float co = cos(phase), si = sin(phase);
        out[j] = bfloat(a*co-b*si);
        out[k] = bfloat(a*si+b*co);
    }
    for (uint j = rope+lane; j < width; j += 32)
        out[j] = bfloat(float(buf[j])*inv*gain[j]);
    """, helpers=paths)

    if t.max_len > 4096:
        raise ValueError("Qwen4 block selection supports at most 4096 positions")
    threads = 512 if c.budget >= 2048 else 256
    # Each lane reuses the same key vector for all index heads. Keep a
    # scalar fallback for fixtures whose head stride is not vector-aligned.
    dot_index = """
        for (uint j = lane; j < R/4; j += 32) {
            float4 k = float4(reinterpret_cast<device const bfloat4 *>(key)[j]);
            #pragma unroll
            for (uint head = 0; head < IH; ++head) {
                auto src = reinterpret_cast<device const bfloat4 *>(iq+(m*IH+head)*R);
                dots[head] += dot(float4(src[j]), k);
            }
        }
    """ if r % 4 == 0 else """
        for (uint j = lane; j < R; j += 32)
            for (uint head = 0; head < IH; ++head)
                dots[head] = fma(float(iq[(m*IH+head)*R+j]), float(key[j]), dots[head]);
    """
    t.emit("q4_qsa_index_select", (1, m, 1), (threads, 1, 1), [
        ("iq", "bfloat", "qsa_index_queries"), ("blocks", "bfloat", blocks),
        ("fresh", "bfloat", pooled), ("selected", "int", selected, True),
    ] + ([("wblock", "bfloat", "mtp_w1_block")] if wave else []), dims + f"""
    constexpr uint T = {threads};
    constexpr bool direct = {"true" if ar else "false"};
    """ + """
    uint m = tg.y;
    if (m >= M) return;
    uint pos = time_at(rcb, ctrl, m), length = pos + 1, count = length/4;
    if (length <= B) {
        for (uint b = li; b < B/4; b += T)
            selected[m*(B/4)+b] = b < count ? int(b) : -1;
        return;
    }
    threadgroup ulong order[1024];
    uint span = 1;
    while (span < count) span *= 2;
    for (uint b = sg; b < span; b += T/32) {
        if (b >= count) {
            if (!lane) order[b] = ~0ul;
            continue;
        }
        device const bfloat *key;
        if (direct || b < uint(rcb.pos)/4) key = blocks + b*R;
        else {
            uint row = path_row(rcb, ctrl, m, pos-(4*b+3));
    """ + ("if (row >= 8) key = wblock+(row-8)*R; else " if wave else "") + """
            key = fresh + row*R;
        }
        float dots[IH] = {};
    """ + dot_index + """
        float score = 0.f;
        #pragma unroll
        for (uint head = 0; head < IH; ++head)
            score += max(0.f, simd_sum(dots[head]));
        score *= rsqrt(float(R));
        // Ascending keys encode descending scores and ascending block IDs.
        if (!lane) {
            uint bits = as_type<uint>(score) & 0x7fffffffu;
            uint rank = bits < 0x7f800000u ? 0x7f800000u - bits : 0xffffffffu;
            order[b] = (ulong(rank) << 16) | ulong(b);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint size = 2; size <= span; size *= 2) {
        for (uint gap = size/2; gap; gap /= 2) {
            for (uint j = li; j < span/2; j += T) {
                uint a = 2*j - (j & (gap-1)), b = a + gap;
                ulong u = order[a], v = order[b];
                if ((u > v) != ((a & size) != 0)) {
                    order[a] = v;
                    order[b] = u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint b = li; b < B/4; b += T)
        selected[m*(B/4)+b] = int(order[b] & 65535ul);
    """, helpers=paths)

    split = t.max_len > 128
    if split:
        t.temp("qsa_sdpa_partials", m*h*4*(d+2)*4)
    init, score, update, stage, read_acc = _sdpa_stripes(d)
    gate = """
        float attn_val = v/denom;
        float gate = float(x[m*W+(2*h+1)*D+j]);
        out[qbase+j] = bfloat(float(bfloat(attn_val)) * (1.f/(1.f+exp(-gate))));
    """
    sdpa_args = [
        ("x", "bfloat", "qkv_idx"), ("q", "bfloat", "qsa_queries"),
        ("cache", "bfloat", kv), ("pending", "bfloat", pending),
        ("selected", "int", selected),
        ("partials", "float", "qsa_sdpa_partials", True) if split else ("out", "bfloat", "attn", True),
    ] + ([("wkv", "bfloat", "mtp_w1_kv")] if wave else [])
    t.emit("q4_qsa_sdpa_split" if split else "q4_qsa_sdpa_ogate",
           (h, 4, m) if split else (h, m, 1), (32, 4, 1), sdpa_args, dims + f"""
    constexpr bool direct = {"true" if ar else "false"};
    constexpr uint splits = {4 if split else 1};
    uint m = {"tg.z" if split else "tg.y"}, h = tg.x, part = {"tg.y" if split else "0u"};
    """ + """
    if (m >= M) return;
    uint pos = time_at(rcb, ctrl, m), length = pos+1;
    uint total = length <= B ? length : B+length%4;
    uint qbase = (m*H+h)*D, kvbase = (h/(H/KV))*D;
    threadgroup float peaks[4], sums[4];
    """ + init + """
    float peak = -INFINITY, sum = 0.f;
    uint stripe = part*4+sg;
    for (uint i = total*stripe/(4*splits); i < total*(stripe+1)/(4*splits); ++i) {
        uint at = i;
        if (length > B)
            at = i < B ? uint(selected[m*(B/4)+i/4])*4 + i%4 : length/4*4 + i-B;
        device const bfloat *key;
        uint stride;
        if (direct || at < uint(rcb.pos)) {
            key = cache + at*N;
            stride = L*N;
        } else {
            uint row = path_row(rcb, ctrl, m, pos-at);
    """ + ("""
            if (row >= 8) {
                key = wkv + (row-8)*N;
                stride = 2*N;
            } else
    """ if wave else "") + """
            {
                key = pending + row*N;
                stride = 8*N;
            }
        }
        key += kvbase;
        float s = 0.f;
    """ + score + """
        s = simd_sum(s)*rsqrt(float(D));
        float next = max(peak, s), scale = exp(peak-next), prob = exp(s-next);
    """ + update + """
        sum = sum*scale + prob;
        peak = next;
    }
    if (!lane) {
        peaks[sg] = peak;
        sums[sg] = sum;
    }
    """ + stage + """
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
    float scale[4], denom = 0.f;
    for (uint k = 0; k < 4; ++k) {
        // A partially filled context may leave this entire split empty.
        scale[k] = sums[k] == 0.f ? 0.f : exp(peaks[k]-top);
        denom += sums[k]*scale[k];
    }
    """ + ("""
    uint base = ((m*H+h)*splits+part)*(D+2);
    if (!li) {
        partials[base] = top;
        partials[base+1] = denom;
    }
    """ if split else "") + """
    for (uint j = li; j < D; j += 128) {
        float v = 0.f;
        for (uint k = 0; k < 4; ++k) v += """ + read_acc + """*scale[k];
    """ + ("partials[base+2+j] = v;" if split else gate) + """
    }
    """, helpers=paths)
    if split:
        t.emit("q4_qsa_sdpa_merge_ogate", (h, m, 1), (32, 4, 1), [
            ("x", "bfloat", "qkv_idx"), ("partials", "float", "qsa_sdpa_partials"),
            ("out", "bfloat", "attn", True),
        ], dims + """
    uint m = tg.y, h = tg.x, qbase = (m*H+h)*D;
    if (m >= M) return;
    uint base = (m*H+h)*4*(D+2);
    float top = -INFINITY, scale[4], denom = 0.f;
    for (uint s = 0; s < 4; ++s)
        top = max(top, partials[base+s*(D+2)]);
    for (uint s = 0; s < 4; ++s) {
        uint offset = base+s*(D+2);
        float mass = partials[offset+1];
        scale[s] = mass == 0.f ? 0.f : exp(partials[offset]-top);
        denom += mass*scale[s];
    }
    for (uint j = li; j < D; j += 128) {
        float v = 0.f;
        for (uint s = 0; s < 4; ++s)
            v += partials[base+s*(D+2)+2+j]*scale[s];
    """ + gate + """
    }
    """)
    if wave:
        t.emit("q4_mtp_save_wave", ((max(n, r)+127)//128, 2, 1), (128, 1, 1), [
            ("kv", "bfloat", pending), ("blocks", "bfloat", pooled), ("raw", "bfloat", raw),
            ("wkv", "bfloat", "mtp_w1_kv", True), ("wblock", "bfloat", "mtp_w1_block", True),
            ("wraw", "bfloat", "mtp_w1_raw", True),
        ], dims + """
        uint j = tg.x*128+li, m = tg.y;
        if (ctrl->mtp_wave_depth || m >= M) return;
        if (j < N) {
            wkv[m*N+j] = kv[m*N+j];
            wkv[(2+m)*N+j] = kv[(8+m)*N+j];
        }
        if (j < R) {
            wblock[m*R+j] = blocks[m*R+j];
            wraw[m*R+j] = raw[m*R+j];
        }
        """)
    elif t.mode == "repair":
        _qsa_commit(t, scope, i, 1, False)


def _qsa_commit(t, scope, i, layers, accepted):
    c = t.c
    n, r = c.kv_heads*c.head_dim, c.index_dim
    name = "q4_qsa_commit_10l" if accepted else "q4_qsa_publish"
    t.emit(name, ((max(n, r)+127)//128, layers, 1), (128, 1, 1), [
        ("kv", "bfloat", scope+"kv", True), ("blocks", "bfloat", scope+"index_blocks", True),
        ("tail", "bfloat", scope+"index_raw_tail", True), ("pending", "bfloat", scope+"pending_kv"),
        ("fresh", "bfloat", scope+"pending_blocks"), ("raw", "bfloat", scope+"pending_raw"),
    ], _qsa_dims(t) + f"""
    uint layer = tg.y + {i}, count = {"ctrl->accepted_len" if accepted else "M"};
    if (!fits_context(rcb, count, L)) return;
    uint j = tg.x*128+li;
    for (uint step = 0; step < count; ++step) {{
        uint m = {"uint(ctrl->accept_path[step])" if accepted else "step"};
    """ + """
        uint pos = uint(rcb.pos)+step;
        if (j < N) {
            uint src = (layer*16+m)*N+j, dst = (layer*2*L+pos)*N+j;
            kv[dst] = pending[src];
            kv[dst+L*N] = pending[src+8*N];
        }
        if (j < R) {
            uint src = (layer*8+m)*R+j, dst = layer*3*R+j;
            if (pos%4 == 3) {
                blocks[(layer*((L+3)/4)+pos/4)*R+j] = fresh[src];
                for (uint k = 0; k < 3; ++k) tail[dst+k*R] = bfloat(0.f);
            } else tail[dst+(pos%4)*R] = raw[src];
        }
    }
    """)


def commits(t):
    c = t.c
    if t.ple is not None:
        wide = c.streams*c.d_model
        t.emit("q4_ple_conv_commit", ((wide+127)//128, 1, 1), (128, 1, 1), [
            ("hist", "bfloat", "ple_conv_hist", True), ("rows", "bfloat", "ple_conv_pending")], f"""
        constexpr uint W = {wide};
        uint j = tg.x*128+li, count = ctrl->accepted_len;
        if (j>=W || !fits_context(rcb, count, {t.max_len}u)) return;
        for (uint k=0; k<9; ++k) {{
            uint src = count+k;
            hist[k*W+j] = src<9 ? hist[src*W+j] : rows[uint(ctrl->accept_path[src-9])*W+j];
        }}
        """)
    if t.nd:
        vector = c.D_k == 128
        dtype = "float4" if vector else "float"
        replay = f"""
        uint base = (tg.z*V+vh*Dv+dv)*32+lane;
        float4 prev = state[base];
        for (uint k = 0; k < ctrl->accepted_len; ++k) {{
            uint row = tg.z*8+uint(ctrl->accept_path[k]), head = row*Hv+vh;
            float4 k_hat = keys[(row*Hk+kh)*32+lane];
            float gamma = gammas[head], u = updates[head*Dv+dv];
            prev = {_DELTA_UPDATE4};
        }}
        state[base] = prev;
        """ if vector else f"""
        uint base = (tg.z*V+vh*Dv+dv)*Dk;
        for (uint j = lane; j < Dk; j += 32) {{
            float x = state[base+j];
            for (uint k = 0; k < ctrl->accepted_len; ++k) {{
                uint row = tg.z*8+uint(ctrl->accept_path[k]), head = row*Hv+vh;
                x = fma(updates[head*Dv+dv], keys[row*K+kh*Dk+j], gamma[head]*x);
            }}
            state[base+j] = x;
        }}
        """
        t.emit("q4_delta_commit_30l", ((c.D_v+3)//4, c.H_v, t.nd), (32, 4, 1), [
            ("state", dtype, "delta_states", True), ("keys", dtype, "delta_journal_k"),
            ("updates", "float", "delta_journal_u"),
            ("gammas" if vector else "gamma", "float", "delta_journal_g"),
        ], _delta_dims(c) + f"""
        uint dv = 4*tg.x+sg, vh = tg.y, kh = vh/(Hv/Hk);
        if (dv >= Dv || !fits_context(rcb, ctrl->accepted_len, {t.max_len}u)) return;
        """ + replay)
        width = 2*c.H_k*c.D_k+c.H_v*c.D_v
        t.emit("q4_delta_conv_commit_30l", ((width+127)//128, t.nd, 1), (128, 1, 1), [
            ("hist", "bfloat", "delta_conv_hists", True), ("rows", "bfloat", "delta_conv_pending"),
        ], _delta_dims(c) + f"""
        uint j = tg.x*128+li, count = ctrl->accepted_len;
        if (j >= W || !fits_context(rcb, count, {t.max_len}u)) return;
        uint base = tg.y*3*W+j;
        for (uint k = 0; k < 3; ++k) {{
            uint src = count+k;
            hist[base+k*W] = src < 3 ? hist[base+src*W]
                : rows[(tg.y*8+uint(ctrl->accept_path[src-3]))*W+j];
        }}
        """)
    if t.nq:
        _qsa_commit(t, "qsa_", 0, t.nq, True)



def _prediction_guard(t):
    prob_check = " || !isfinite(ctrl->verify_probs[i])" if (t.guarded or t.has_draft) else ""
    return f"""
        for (uint i=0; i<M; ++i) {{
            if (uint(ctrl->verify_preds[i]) >= {t.valid_vocab_size}u{prob_check}) {{
                ctrl->accepted_len=0;
                ctrl->bonus_token=-1;
                ctrl->target_p_top1=NAN;
                return;
            }}
        }}
    """


def _validate_commit(t):
    """Recheck the companion control before publishing a split verification."""
    t.emit("q4_validate_commit", (1, 1, 1), (1, 1, 1), [], _prediction_guard(t) + f"""
        uint n=ctrl->accepted_len;
        if (!fits_context(rcb,n,{t.max_len}u)) {{
            ctrl->accepted_len=0;
            return;
        }}
        int parent=-1;
        for (uint i=0; i<n; ++i) {{
            int row=ctrl->accept_path[i];
            if (uint(row)>=M || rcb.anc[row]!=parent) {{
                ctrl->accepted_len=0;
                return;
            }}
            parent=row;
        }}
    """, writable_ctrl=True)


def _publish_fifo(t):
    # A separate ordered phase follows target publication. The lookahead
    # belongs to the next prompt chunk and is inserted only when committed.
    args = [("fixed", "uint", "shortlist_bitmap"), ("seen", "uint", "draft_fifo_bitmap", True),
            ("ids", "int", "draft_fifo_ids", True), ("cursor", "uint", "draft_fifo_cursor", True)]
    t.emit("q4_fifo_commit", (1, 1, 1), (1, 1, 1), args, f"""
        constexpr uint capacity = {t.fifo_cap}, vocab = {t.c.vocab};
        uint n = ctrl->accepted_len;
        if (!fits_context(rcb, n, {t.max_len}u) || ctrl->fifo_len > capacity ||
            *cursor >= capacity) return;
        bool prompt = (ctrl->ctrl_flags & 2u) != 0;
        uint count = n + uint(prompt && ctrl->emit_limit_plus_one != 1u);
        int values[9];
        for (uint j=0; j<count; ++j) {{
            int v = prompt ? (j<n ? rcb.tokens[j] : ctrl->bonus_token) : ctrl->emitted_tokens[j];
            if (v < 0 || uint(v) >= vocab) return;
            values[j] = v;
        }}
        for (uint j=0; j<count; ++j) {{
            uint v = uint(values[j]), b = v>>5, bit = 1u << (v&31);
            if ((fixed[b] | seen[b]) & bit) continue;
            uint slot = ctrl->fifo_len;
            if (slot == capacity) {{
                slot = *cursor;
                uint old = uint(ids[slot]);
                if (old >= vocab) return;
                seen[old>>5] &= ~(1u << (old&31));
                *cursor = (slot+1)%capacity;
            }} else ctrl->fifo_len++;
            ids[slot] = int(v);
            seen[b] |= bit;
        }}
    """, writable_ctrl=True)


def _accept(t):
    # Before a forced chunk the host can supply the next prompt token in the
    # otherwise output-only bonus field. This shifts across chunk boundaries.
    clip = """
        if (!prompt) {
            if (ctrl->emit_limit_plus_one) n = min(n, ctrl->emit_limit_plus_one - 1u);
            for (uint j=0; j<n; ++j) {
                int v = ctrl->verify_preds[ctrl->accept_path[j]];
                for (uint e=0; e<4; ++e)
                    if (uint(v)+1u == ctrl->eos_plus_one[e]) n = j+1;
            }
            if (n) last = uint(ctrl->accept_path[n-1]);
        }""" if (t.guarded or t.has_draft) else ""
    t.emit("q4_accept_resolve", (1, 1, 1), (32, 1, 1), [], f"""
        if (li) return;
        {_prediction_guard(t)}
        bool prompt = (ctrl->ctrl_flags & 2u) != 0;
        int lookahead = ctrl->bonus_token;
        uint n=1, last=0;
        ctrl->accept_path[0]=0;
        for (uint i=1; i<M; ++i) {{
            if (prompt || (rcb.anc[i]==int(last) && rcb.tokens[i]==ctrl->verify_preds[last])) {{
                ctrl->accept_path[n++] = int(i);
                last=i;
            }}
        }}{clip}
        if (!fits_context(rcb, n, {t.max_len}u)) {{
            ctrl->accepted_len=0;
            return;
        }}
        ctrl->accepted_len=n;
        ctrl->bonus_token=ctrl->verify_preds[last];
        ctrl->target_p_top1=ctrl->verify_probs[last];
        for (uint j=0; j<n; ++j)
            ctrl->emitted_tokens[j] = j+1<n ? rcb.tokens[ctrl->accept_path[j+1]]
                : (prompt && lookahead>=0 ? lookahead : ctrl->bonus_token);
    """, writable_ctrl=True)


def _commit_all(t):
    first = len(t.ops)
    commits(t)
    args = [("hidden", "bfloat", "target_pending_hidden"),
            ("last", "bfloat", "target_wide_hidden", True),
            ("lengths", "int", "target_lengths", True)]
    body = ""
    wide = t.c.d_model*t.c.streams
    t.emit("q4_misc_commit", ((wide+127)//128, 1, 1), (128, 1, 1), args, f"""
        constexpr uint W = {wide};
        uint i=tg.x*128+li, n=ctrl->accepted_len;
        if (i>=W || !fits_context(rcb, n, {t.max_len}u)) return;
        last[i]=hidden[ctrl->accept_path[n-1]*W+i];
        if (!i) lengths[0]=int(rcb.pos)+int(n);
    """ + body)
    t.concurrent[first] = len(t.ops)


def _draft_input(t):
    d, c = t.c.d_model, t.c.streams
    wide = d*c
    for key, width in (("input_e", d), ("input_h", wide), ("fc_e", d), ("fc_h", wide)):
        t.temp(key, 2*t.bucket*width)
    wave = t.mode == "wave"
    args = [("embed", "bfloat", "embed_tokens"),
            ("gain_e", "float", "mtp.pre_fc_norm_embedding.weight"),
            ("gain_h", "float", "mtp.pre_fc_norm_hidden.weight"),
            ("e", "bfloat", "input_e", True), ("h", "bfloat", "input_h", True)]
    if wave:
        args += [("last", "bfloat", "draft_wide_hidden"), ("w1", "bfloat", "mtp_w1_hidden")]
        source = "ctrl->mtp_wave_depth ? w1+ctrl->mtp_wave_src[m]*W : last"
    else:
        args += [("pending", "bfloat", "target_pending_hidden")]
        source = "pending + ctrl->accept_path[m]*W"
    t.emit("q4_mtp_input_norm", (2, t.bucket, 1), (256, 1, 1), args, f"""
        constexpr uint D={d}, W={wide};
        uint m=tg.y;
        if (m>=M) return;
        int token={"rcb.tokens[m]" if wave else "ctrl->emitted_tokens[m]"};
        device const bfloat *src = tg.x ? ({source}) : embed+ulong(token)*D;
        device const float *gain = tg.x ? gain_h : gain_e;
        device bfloat *dst = tg.x ? h+m*W : e+m*D;
        uint width = tg.x ? W : D;
        threadgroup float partial[8];
        float ss=0.f;
        for (uint j=li; j<width; j+=256) ss=fma(float(src[j]),float(src[j]),ss);
        ss=simd_sum(ss);
        if (!lane) partial[sg]=ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv=rsqrt(simd_sum(lane<8 ? partial[lane] : 0.f)/float(width)+1.e-6f);
        for (uint j=li; j<width; j+=256) dst[j]=bfloat(float(src[j])*inv*gain[j]);
    """)
    first = len(t.ops)
    linear(t, "mtp.fc_embedding.weight", "input_e", "fc_e", d, d)
    linear(t, "mtp.fc_hidden.weight", "input_h", "fc_h", d, d, rows=c)
    t.concurrent[first] = len(t.ops)
    t.emit("q4_mtp_input_add", ((wide+127)//128, t.bucket, 1), (128, 1, 1),
           [("e", "bfloat", "fc_e"), ("f", "bfloat", "fc_h"), ("h", "bfloat", "h", True)], f"""
        uint m=tg.y, i=tg.x*128+li, j=m*{wide}+i;
        if (m<M && i<{wide}) h[j]=bfloat(float(e[m*{d}+i%{d}])+float(f[j]));
    """)


def _decoder(t, kinds):
    c = t.c
    d, wide, v = c.d_model, c.d_model*c.streams, c.H_v*c.D_v
    qrows = 2*(c.n_heads+c.kv_heads)*c.head_dim + (c.index_heads+1)*c.index_dim
    for key, width in (("norm", wide), ("alpha", c.streams), ("x", d), ("y", d),
                       ("qkv", 2*c.H_k*c.D_k+v), ("z", v), ("a", c.H_v), ("b", c.H_v),
                       ("qkv_idx", qrows), ("attn", max(v, c.n_heads*c.head_dim))):
        t.temp(key, t.bucket*width*2)
    draft = t.mode in ("repair", "wave")
    scope = "mtp." if draft else ""
    if draft:
        t.aliases.pop("h", None)
        t.temp("h", t.bucket*wide*2)
        _draft_input(t)
    else:
        t.aliases["h"] = "target_wide_hidden" if t.mode == "ar" else "target_pending_hidden"
        args = [("table", "bfloat", "embed_tokens"), ("h", "bfloat", "h", True)]
        ar = t.mode == "ar" and not t.batched
        token = "batch->tokens[m]" if t.batched else "rcb.tokens[m]"
        if ar:
            args.append(("lengths", "int", "target_lengths", True))
        t.emit("q4_embed_init_h", ((wide+127)//128, t.bucket, 1), (128, 1, 1), args, f"""
            uint m=tg.y, i=tg.x*128+li;
            if (m>=M || i>={wide}) return;
            h[m*{wide}+i]=table[ulong({token})*{d}+i%{d}];
        """ + ("if (!i) lengths[0]=int(rcb.pos)+1;" if ar else ""))
    di = qi = 0
    for j, kind in enumerate(kinds):
        p = scope + f"l{j}."
        inject_ple = not draft and j == t.ple
        if inject_ple:
            ple_block(t, p)
        hc(t, p+"attn_hc.", normalize=j == 0 or inject_ple)
        if kind == "linear_attention":
            qkvz_ab(t, p)
            t.state_op(delta, p, di)
            di += 1
            width = v
        else:
            linear(t, p+"qkv_idx", "x", "qkv_idx", qrows, d, name="q4_qkv_idx")
            t.state_op(qsa, p, qi)
            qi += 1
            width = c.n_heads*c.head_dim
        if draft:
            # Save/publish the pending QSA rows alongside the output projection.
            t.concurrent[len(t.ops)-1] = len(t.ops)+1
        linear(t, p+"o_proj.weight", "attn", "y", d, width, name="q4_o_proj")
        hc(t, p+"mlp_hc.", inject=True)
        nxt = scope+"mixer." if j+1 == len(kinds) else f"l{j+1}.attn_hc."
        moe(t, p, None if not draft and j+1 == t.ple else nxt)
    if draft:
        wave = t.mode == "wave"
        args = [("h", "bfloat", "h"), ("dest", "bfloat",
                "mtp_w1_hidden" if wave else "draft_wide_hidden", True)]
        if not wave:
            args.append(("lengths", "int", "target_lengths", True))
        # Publication reads h, while the mixer's down projection consumes norm.
        t.concurrent[len(t.ops)] = len(t.ops)+2
        t.emit("q4_mtp_publish_hidden", ((wide+127)//128, 2 if wave else 1, 1),
               (128, 1, 1), args, f"""
            uint i=tg.x*128+li;
            if (i>={wide}) return;
        """ + (f"""
            if (tg.y<M && !ctrl->mtp_wave_depth) dest[tg.y*{wide}+i]=h[tg.y*{wide}+i];
        """ if wave else f"""
            dest[i]=h[(M-1)*{wide}+i];
            if (!i) lengths[1]=int(rcb.pos)+int(M);
        """))
    hc(t, scope+"mixer.", mixer=True)
    if t.batched:
        _batch_head(t)
    else:
        lm_head(t)


def make_tape(layout, kind, bucket):
    # Live weights require transactional AR. The unbound throughput model
    # retains its in-place topology for comparison.
    journal_ar = kind == "loop_body" or (kind == "target_ar" and not layout.shape_only)
    t = Tape(layout, bucket, "ar" if kind == "target_ar" and not journal_ar else "verify")
    if kind in ("loop_init", "loop_advance"):
        args = [("state", "uint", "loop_state", True),
                ("next", "RoundControlBlock", "loop_rcb", True)]
        # state = requested steps, 4 encoded EOS IDs, count, error, reserved, 16 tokens.
        if kind == "loop_init":
            t.emit("q4_loop_init", (1, 1, 1), (1, 1, 1), args, f"""
                state[5] = state[6] = 0;
                ctrl->accepted_len = ctrl->ctrl_flags = ctrl->emit_limit_plus_one = 0;
                for (uint i=0; i<4; ++i) ctrl->eos_plus_one[i]=0;
                for (uint i=0; i<64; ++i)
                    ((device uint *)next)[i] = ((constant uint *)&rcb)[i];
                if (!state[0] || state[0]>16 || uint(rcb.tokens[0])>={t.c.vocab}u ||
                    !fits_context(rcb, 1, {t.max_len}u)) {{
                    next->active_M = 0;
                    state[6] = 1;
                }}
            """, writable_ctrl=True)
        else:
            t.emit("q4_loop_advance", (1, 1, 1), (1, 1, 1), args, f"""
                if (!next->active_M) return;
                uint v = uint(ctrl->bonus_token), n = state[5];
                if (ctrl->accepted_len != 1 || v >= {t.valid_vocab_size}u || n >= 16) {{
                    state[6] = 1;
                    next->active_M = 0;
                    return;
                }}
                state[8+n] = v;
                state[5] = n+1;
                next->pos++;
                next->tokens[0] = int(v);
                next->row_pos[0] = uint(next->pos);
                next->ring_cursor = uint(next->pos) & 1023u;
                next->kv_span = uint(next->pos)+1;
                bool hit_eos = false;
                for (uint e=0; e<4; ++e)
                    if (v+1 == state[1+e]) hit_eos = true;
                if (hit_eos || n+1 >= state[0] || next->pos >= next->max_ctx ||
                    next->pos >= {t.max_len}u) next->active_M = 0;
            """)
        return t
    t.guarded = kind == "loop_body"
    if kind not in ("target_commit", "mtp_wave"):
        _decoder(t, layout.kinds)
    if kind == "target_commit":
        _validate_commit(t)
    if kind == "target_vacr" or journal_ar:
        if journal_ar:
            t.has_draft = False
        _accept(t)
    if kind in ("target_commit", "target_vacr") or journal_ar:
        _commit_all(t)
        if kind == "target_vacr" and layout.draft:
            _publish_fifo(t)
    if kind == "mtp_wave" or (layout.draft and kind == "target_vacr"):
        t.mode = "wave" if kind == "mtp_wave" else "repair"
        _decoder(t, ("full_attention",))
    return t


_BATCH_HEADER = _CTRL_HEADER.replace("constant RoundControlBlock &", "thread const RoundControlBlock &") + """
struct Qwen4BatchCtrl {
    uint active_batch, batch_size, batch_idx, start_pos, seq_len, max_len, flags, _pad;
    int tokens[64];
    uint pos[64];
};
static_assert(sizeof(Qwen4BatchCtrl)==544, "Qwen4BatchCtrl ABI");
"""


class BatchTape(Tape):
    """Run dense work across rows. Lift recurrent kernels over slots on grid Z."""

    def __init__(self, layout, width, prefill):
        super().__init__(layout, width, "verify" if prefill else "ar")
        self.batched = True
        self.prefill = prefill
        self.width = width
        self.max_batch = layout.max_batch
        self.state_strides = layout.state_strides
        self.row_bytes = {}
        self.per_row = False

    def temp(self, name, nbytes):
        if self.per_row:
            nbytes *= self.width
        self.row_bytes[name] = nbytes//self.width
        super().temp(name, nbytes)

    def state_op(self, function, *args):
        if not self.prefill:
            self.per_row = True
            self.bucket = 1
            c = self.c
            # The two projections read packed rows of different widths.
            if function is delta:
                self.row_bytes["attn"] = 2*c.H_v*c.D_v
            elif function is qsa:
                self.row_bytes["attn"] = 2*c.n_heads*c.head_dim
        function(self, *args)
        self.bucket = self.width
        self.per_row = False

    def batch_launch(self, grid, args):
        """Use byte strides for state and tightly packed scratch strides for activations."""
        rows = "batch->seq_len" if self.prefill else "batch->active_batch"
        setup = ["uint3 tg = group_id;"]
        if self.per_row:
            if grid[2] != 1:
                raise ValueError("Expected a single decode row before batch expansion")
            grid = (*grid[:2], self.width)
            setup += ["uint slot = group_id.z;", "tg.z = 0;",
                      "if (slot >= batch->active_batch) return;"]
            rows = "1u"
        else:
            setup.append("uint slot = batch->batch_idx;")
        setup.append(f"if (slot >= {self.max_batch}u) return;")
        if self.per_row or self.prefill:
            pos = "batch->start_pos" if self.prefill else "batch->pos[slot]"
            setup += ["RoundControlBlock rcb = {};", f"rcb.pos = {pos};",
                      f"rcb.active_M = {rows};", "rcb.max_ctx = batch->max_len;",
                      f"if (rcb.pos + rcb.active_M > {self.max_len}u) return;",
                      "for (uint a=0; a<8; ++a) { rcb.anc[a]=int(a)-1; rcb.row_pos[a]=uint(rcb.pos)+a; }"]
            for var, dtype, key, *_ in args:
                name = key[0] if isinstance(key, tuple) else key
                if name in self.state_strides:
                    stride = self.state_strides[name]
                elif self.per_row and name in self.row_bytes:
                    stride = self.row_bytes[name]
                elif self.per_row and name == "h":
                    stride = 2*self.c.d_model*self.c.streams
                else:
                    continue
                setup.append(f"{var} += ulong(slot)*{stride}ul/sizeof({dtype});")
        return grid, "\n    ".join(setup), rows


def _batch_head(t):
    """Use the same SIMD reduction for every batch width, including a single row."""
    c = t.c
    linear(t, "lm_head", "x", "logits", c.vocab, c.d_model, name="q4_batch_lm_head")
    t.emit("q4_batch_argmax", (t.bucket, 1, 1), (256, 1, 1), [
        ("scores", "bfloat", "logits"), ("out", "int", "out", True)], f"""
    constexpr uint V = {c.vocab};
    """ + """
    if (tg.x >= M) return;
    float best = -INFINITY;
    uint id = V;
    bool has_nonfinite = false;
    for (uint j=li; j<V; j+=256) {
        float v = float(scores[tg.x*V+j]);
        // Check the exponent bits even under Metal fast math.
        has_nonfinite |= (as_type<uint>(v) & 0x7f800000u) == 0x7f800000u;
        if (v > best) { best = v; id = j; }
    }
    threadgroup float peaks[8];
    threadgroup uint ids[8], invalid[8];
    float peak = simd_max(best);
    uint winner = simd_min(best==peak ? id : V);
    has_nonfinite = simd_any(has_nonfinite);
    if (!lane) { peaks[sg] = peak; ids[sg] = winner; invalid[sg] = uint(has_nonfinite); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    best = lane<8 ? peaks[lane] : -INFINITY;
    id = lane<8 ? ids[lane] : V;
    peak = simd_max(best);
    winner = simd_min(best==peak ? id : V);
    has_nonfinite = simd_any(lane<8 && invalid[lane]!=0u);
    if (!lane) out[tg.x] = has_nonfinite ? -1 : int(winner);
    """)


def make_batch_tape(layout, width, prefill=False):
    t = BatchTape(layout, width, prefill)
    _decoder(t, layout.kinds)
    if prefill:
        commits(t)
        wide = t.c.streams*t.c.d_model
        t.emit("q4_batch_publish_hidden", ((wide+127)//128, 1, 1), (128, 1, 1), [
            ("rows", "bfloat", "target_pending_hidden"),
            ("last", "bfloat", "target_wide_hidden", True)], f"""
        uint j = tg.x*128+li;
        if (j < {wide}) last[j] = rows[(M-1)*{wide}+j];
        """)
    return t


def make_batch_reset(layout):
    t = BatchTape(layout, 1, False)
    for key, stride in t.state_strides.items():
        t.emit("q4_reset_"+key, ((stride+1023)//1024, 1, 1), (256, 1, 1),
               [("state", "uchar", key, True)], f"""
        ulong at = ulong(tg.x*256+li)*4;
        for (uint k=0; k<4 && at+k<{stride}ul; ++k)
            state[ulong(slot)*{stride}ul+at+k] = 0;
        """)
    return t
