"""Windowed production projections and separate synthetic Metal diagnostics."""
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import accumulate

from ...contracts import require
from ...dsl import CausalSlicePlan, HistoryView, ObservableContract, WorkWindow
from ...ir import AccessMode, ModelSpec, OpNode, TensorSpec, WeightPack, WeightSpec
from ...lower.execution_plan import (
    BarrierKind, BufferBinding, BufferSlot, EpochStep, ExecutionPlan, GridPolicy,
    KernelArtifactRef, LaunchNode, StorageClass, apply_causal_slice_to_plan,
    build_execution_plan, make_rcb,
)
from ...ops import OpKind


@dataclass(frozen=True, slots=True)
class MetalDispatch:
    window: WorkWindow
    grid: tuple[int, int, int]
    col_off: int = 0
    col_w: int = 0
    matrix_index: int = 0

    def panel_offsets(self, input_width: int, panel: int = 64):
        """Byte offsets into the separate W8 code and FP32 scale planes."""
        # A separate backing begins at column zero in both planes even
        # when the corresponding logical output starts at an odd column.
        start = 0 if self.matrix_index else self.col_off
        require(input_width > 0 and panel > 0 and self.col_w and start % panel == 0,
                "unaligned packed panel")
        return start * input_width, start * 4

    def panel_ranges(self, input_width: int, panel: int = 64):
        """Return (offset, length) for packed codes and unpadded FP32 scales."""
        code, scale = self.panel_offsets(input_width, panel)
        padded = (self.col_w + panel - 1) // panel * panel
        return (code, padded * input_width), (scale, self.col_w * 4)


@dataclass(frozen=True, slots=True)
class MetalSlice:
    dispatches: tuple[MetalDispatch, ...]
    history: tuple[HistoryView, ...]
    tape: ExecutionPlan | None


def lower_metal4_work_window(window: WorkWindow, *, col_off=0, col_w=0, tile_n=64):
    """Split masks into contiguous runs. Keep the final partial panel predicated."""
    require(tile_n > 0 and col_off >= 0 and col_w >= 0, "invalid dispatch geometry")
    result = []
    mask = window.mask
    while mask:
        lo = (mask & -mask).bit_length() - 1
        end = mask + (1 << lo)
        hi = (end & -end).bit_length() - 1
        run = (1 << hi) - (1 << lo)
        grid = (max(1, (col_w + tile_n - 1) // tile_n), hi - lo, 1)
        result.append(MetalDispatch(replace(window, lo=lo, hi=hi, mask=run), grid, col_off, col_w))
        mask ^= run
    return tuple(result)


def build_metal4_projection_plan(model: ModelSpec, *, window: WorkWindow | None = None):
    """Emit a standalone row-local Linear with the decoder's production registry.

    Input storage keeps the original rows. A rebased pointer makes the kernel's
    local row zero the first retained row. The fixed grid bounds the row reads,
    the registry's column predicate guards the final tile, and the output has
    exactly the compact shape. Neither the dot product nor its tiling changes.
    """
    from ...lower.fusion import fuse_model
    from ...lower.plan import lower
    from .compile_model import _Layout, _add
    from .registry import DEFAULT_REGISTRY, EmitContext, TapeView

    physical = lower(model)
    m = model.max_verify_m
    require(model.max_batch == 1 and m in (1, 4, 8) and not model.state_slots
            and len(model.ops) == 1, "unsupported Metal causal model")
    op, = model.ops
    weights = tuple(w for pack in model.weight_packs for w in pack.weights)
    require(op.op is OpKind.Linear and len(op.outputs) == len(weights) == 1
            and op.inputs == ("x",) and op.weights == (weights[0].name,),
            "unsupported Metal causal projection")
    out, weight = op.outputs[0], weights[0]
    n, k = weight.shape
    attrs = dict(op.attrs)
    require(weight.codec == "f32" and weight.tied_to is None and not weight.alias_group
            and attrs["segments"] == (n,) and not attrs["bias"] and not attrs["rot128"]
            and not attrs["softcap"] and k == model.d_model and n % 16 == 0
            and m * max(k, n) < 2**32 and out == TensorSpec(out.name, "f32", (1, m, n)),
            "unsupported Metal projection layout or arithmetic")
    window = window or WorkWindow(op.op_id, 0, m, (1 << m) - 1)
    lo, hi = window.lo, window.hi
    require(0 <= lo < hi <= m and window == WorkWindow(op.op_id, lo, hi, (1 << hi) - (1 << lo)),
            "Metal projection requires one contiguous, unshifted row window")
    rows = hi - lo
    graph = fuse_model(model)
    tensors = {"x": TensorSpec("x", "f32", (1, m, k)), out.name: out}
    layout = _Layout(graph, None, model.max_len, tensors, False)
    src = _add(layout, "x", (m, k), "f32", StorageClass.EPISODE_RW)
    dst = _add(layout, out.name, (rows, n), "f32", StorageClass.CTRL_IO)
    tape = TapeView(layout, m, "target_verify")
    ctx = EmitContext(graph, layout, tape, "target_verify", False, tensors, {}, debug_logits=False)
    region, = graph.ops
    DEFAULT_REGISTRY.resolve(region, ctx).emitter(region, ctx)
    tape.allocate()
    epoch, = tape.epochs()
    launch, = epoch.ops
    require(launch.grid == ((n + 63) // 64, m, 1) and launch.threads == (64, 1, 1)
            and tuple(b.slot_id for b in launch.bindings) ==
            (src, layout.ids[weight.name], dst, layout.ids["qwen4_ctrl"])
            and all(b.byte_offset == 0 for b in launch.bindings), "unexpected Metal Linear ABI")
    bindings = tuple(replace(b, byte_offset=lo * k * 4, nbytes=rows * k * 4)
                     if b.slot_id == src else replace(b, nbytes=layout.slots[b.slot_id].nbytes)
                     for b in launch.bindings)
    launch = replace(launch, op_id=op.op_id, grid=(launch.grid[0], rows, 1), bindings=bindings,
                     grid_policy=GridPolicy.FIXED, work_window=window)
    return build_execution_plan(m, layout.slots, (replace(epoch, ops=(launch,)),),
                                tape.artifacts.values(), rcb_slot=layout.ids["rcb"],
                                out_slot=dst, physical=physical, force_direct=True)


def reconstruct_metal4_projection(model, sliced_plan):
    """Rebuild both tapes from the verified source, never from caller launch metadata."""
    require(len(sliced_plan.windows) == 1 and len(sliced_plan.rectangles) == 1
            and sliced_plan.contract.n == model.max_verify_m, "unsupported Metal causal schedule")
    return (build_metal4_projection_plan(model),
            build_metal4_projection_plan(model, window=sliced_plan.windows[0]))


def lower_metal4_causal_slice(sliced_plan: CausalSlicePlan, plan: ExecutionPlan | None = None):
    """Bind logical panels, compact history strides and optional tape pruning."""
    parts = defaultdict(list)
    for rect in sliced_plan.rectangles:
        parts[rect.op_id].append(rect)
    matrices = {r.source.op_id: r.matrix_widths for r in sliced_plan.recipes if len(r.matrix_widths) > 1}
    dispatches = []
    for w in sliced_plan.windows:
        if w.op_id not in parts:
            dispatches.extend(lower_metal4_work_window(w))
            continue
        widths = matrices.get(w.op_id)
        if widths:
            stops = tuple(accumulate(widths, initial=0))
            at = {x: i for i, x in enumerate(stops)}
        for part in parts.get(w.op_id, ()):
            require(not part.mask & ~w.mask, "panel outside work window")
            window = replace(w, mask=part.mask)
            if widths:
                for i in range(at[part.col_off], at[part.col_off + part.col_w]):
                    runs = lower_metal4_work_window(window, col_off=stops[i], col_w=widths[i])
                    dispatches.extend(replace(d, matrix_index=i) for d in runs)
            else:
                dispatches.extend(lower_metal4_work_window(
                    window, col_off=part.col_off, col_w=part.col_w))
    tape = (apply_causal_slice_to_plan(plan, sliced_plan, _reconstruct=reconstruct_metal4_projection)
            if plan is not None else None)
    return MetalSlice(tuple(dispatches), sliced_plan.history, tape)


class _Probe:
    """One direct tape. Each output is a fresh compact slot, addressed by local row."""

    def __init__(self):
        self.slots = [BufferSlot(0, "round", StorageClass.CTRL_IO, 256)]
        self.kernels = []
        self.epochs = []
        self.out = None

    def slot(self, name, size, storage=StorageClass.SCRATCH_TEMP):
        i = len(self.slots)
        self.slots.append(BufferSlot(i, name, storage, size,
                                     wipe_on_exit=storage is not StorageClass.WEIGHT_RO))
        if storage is StorageClass.CTRL_IO:
            self.out = i
        return i

    def launch(self, name, window, width, inputs, output, body, *, threads=64):
        # The grid counts threads. No over-fetch on a short final panel.
        decls, bindings = [], []
        for i, (kind, slot, off, *extent) in enumerate(inputs):
            decls.append(f"device const {kind}* x{i} [[buffer({i})]]")
            bindings.append(BufferBinding(i, slot, off, AccessMode.READ,
                                          extent[0] if extent else self.slots[slot].nbytes - off))
        i = len(inputs)
        decls.append(f"device float* y [[buffer({i})]]")
        bindings.append(BufferBinding(i, output, 0, AccessMode.WRITE, self.slots[output].nbytes))
        decls.append("uint2 gid [[thread_position_in_grid]]")
        source = ("#include <metal_stdlib>\nusing namespace metal;\n"
                  f"kernel void {name}(" + ", ".join(decls) + ") {\n"
                  f"    uint t = gid.y + {window.lo}u, c = gid.x;\n" + body + "\n}\n")
        dims = (threads, 1, 1)
        self.kernels.append(KernelArtifactRef(name, name, name, source, False, dims))
        op = LaunchNode(name, name, (width, window.hi - window.lo, 1), dims, 0,
                        tuple(bindings), uses_rcb=False, dispatch_threads=True,
                        grid_policy=GridPolicy.FIXED)
        self.epochs.append(EpochStep(len(self.epochs), False, BarrierKind.NONE, (), (op,)))

    def build(self):
        return build_execution_plan(1, self.slots, self.epochs, self.kernels, rcb_slot=0,
                                    out_slot=self.out, force_direct=True)


def _tail_tape(panels, attention, moe, final):
    """Full 2304 x 8600 packed integer projection followed by a synthetic GQA block.

    Inputs are shared, already quantized. Use a constant scale, an identity
    output projection, eight fixed routes with structured diagonal expert
    weights and two ordered four-tap causal convolutions.
    """
    p = _Probe()
    ro = StorageClass.WEIGHT_RO
    x = p.slot("activations", 2048 * 2304, ro)
    codes = 8640 * 2304
    w = p.slot("panels", codes + 8600 * 4, ro)
    for i, panel in enumerate(panels):
        window, width = panel.window, panel.col_w
        (code, code_len), (scale, scale_len) = panel.panel_ranges(2304)
        dst = p.slot(f"panel{i}", 4 * width * panel.grid[1])
        p.launch(f"project{i}", window, width,
                 (("char4", x, window.lo * 2304, panel.grid[1] * 2304),
                  ("char4", w, code, code_len), ("float", w, codes + scale, scale_len)),
                 dst, f"""
    int4 acc = 0;
    for (uint k = 0; k < 576; ++k)
        acc += int4(x0[gid.y*576+k]) * int4(x1[((c/64)*576+k)*64+(c%64)]);
    y[gid.y*{width}+c] = float(acc.x + acc.y + acc.z + acc.w) * x2[c];
""")
    # Each SIMD group owns one query head. All lanes see the same key
    # interval and update one ordered online softmax, including a sink.
    a = p.slot("context", 4 * (attention.hi - attention.lo) * 3072)
    p.launch("context", attention, 24 * 32,
             (("float4", 3, 0), ("float4", 4, 0), ("float", 5, 0)), a, """
    uint h = c / 32, lane = c % 32, group = (h/3)*32 + lane;
    uint side = gid.y*3480;
    float4 q = x0[gid.y*768+c];
    float4 z = 0.0f;
    float m = x2[side+384+h], norm = 1.0f;
    for (uint j = 0; j <= t; ++j) {
        float s = simd_sum(dot(q, x1[j*512+group])) * 0.08838835f
                  + x2[side+16*h+(t-j)%16];
        float next = max(m, s), r = exp(m-next), b = exp(s-next);
        z = z*r + x1[j*512+256+group]*b;
        norm = norm*r + b;
        m = next;
    }
    for (uint k = 0; k < 4; ++k)
        y[(gid.y*768+c)*4+k] = z[k] / (norm*(1.0f + exp(-x2[side+408+c*4+k])));
""", threads=32)
    e = p.slot("experts", 4 * (moe.hi - moe.lo) * 2304)
    p.launch("conv_experts", moe, 2304, (("float", a, 0),), e, f"""
    float u = 0, v = 0;
    for (uint j = 0; j <= min(t, 3u); ++j) {{
        uint base = (t-j-{attention.lo}u)*3072+c%1152;
        u += x0[base] / float(j+1);
        v += x0[base+1152] / float(j+1);
    }}
    float z = 0;
    for (uint k = 0; k < 8; ++k) {{
        float expert = float((t*7+k*13)%128 + 1)/128.0f;
        float gate = expert*u;
        z += gate/(1.0f + exp(-gate))*v*(expert + float(c/1152));
    }}
    y[gid.y*2304+c] = z * 0.125f;
""")
    out = p.slot("result", 4 * (final.hi - final.lo) * 2304, StorageClass.CTRL_IO)
    p.launch("conv_result", final, 2304, (("float", e, 0),), out, f"""
    float z = 0;
    for (uint j = 0; j <= min(t, 3u); ++j)
        z += x0[(t-j-{moe.lo}u)*2304+c] / float(j+1);
    y[gid.y*2304+c] = z;
""")
    return p.build()


def _kv_tape(view: HistoryView):
    """Two independent planes. Store a distinct integer at every logical word."""
    p = _Probe()
    b, cap, prefix = view.streams, view.cap, view.prefix
    stride = view.private_length
    n = cap - prefix
    shared = p.slot("prefix", prefix*2048, StorageClass.WEIGHT_RO)
    private = p.slot("suffix", b*stride*2048, StorageClass.EPISODE_RW)
    out = p.slot("result", b*(n+1)*2048, StorageClass.CTRL_IO)
    # Visit the last immutable prefix row and every mutable row in every plane.
    p.launch("store_suffix", WorkWindow("store", 0, n, (1 << n) - 1, prefix),
             b*512, (), private, f"""
    uint plane = c/256, word = c%256;
    y[(plane*{stride}+t%{stride})*256+word] = float((plane*{n}+t)*256+word+1);
""")
    p.launch("read_suffix", WorkWindow("load", 0, n+1, (1 << (n+1)) - 1, prefix-1),
             b*512, (("float", shared, 0), ("float", private, 0)), out, f"""
    uint plane = c/256, word = c%256, pos = t+{prefix-1};
    y[(plane*{n+1}+t)*256+word] = pos < {prefix}
        ? x0[((plane%2)*{prefix}+pos)*256+word]
        : x1[(plane*{stride}+(pos-{prefix})%{stride})*256+word];
""")
    return p.build()


def _multilayer_tape(windows):
    """Local causal attention with uniform scores and no persistent state."""
    p = _Probe()
    src = p.slot("features", 2048*128*4, StorageClass.WEIGHT_RO)
    base = 0
    for i, window in enumerate(windows):
        storage = StorageClass.CTRL_IO if i == len(windows)-1 else StorageClass.SCRATCH_TEMP
        dst = p.slot(f"layer{i}", (window.hi-window.lo)*128*4, storage)
        require(base <= max(0, window.lo-1023), "missing input to local attention")
        p.launch(f"attention{i}", window, 128, (("float", src, 0),), dst, f"""
    float z = 0;
    for (uint k = 0; k <= min(t, 1023u); ++k)
        z += x0[(t-k-{base}u)*128+c];
    y[gid.y*128+c] = z / float(min(t+1, 1024u));
""")
        base, src = window.lo, dst
    return p.build()


def _projection_case():
    """A final-row readout, with an incomplete final 64-column tile."""
    from ...lower.causal_slice import specialize_causal_slice

    m, n, k = 8, 16400, 512
    output = TensorSpec("y", "f32", (1, m, n))
    projection = OpNode("readout", OpKind.Linear, ("x",), (output,), ("w",),
                        attrs=(("bias", False), ("codec", "f32"), ("rot128", False),
                               ("segments", (n,)), ("softcap", 0.)))
    pack = WeightPack(0, "head_embed", (WeightSpec("w", (n, k), "f32"),))
    model = ModelSpec("projection", n, k, 1, m, m, (pack,), (), (), (), (projection,))
    contract = ObservableContract("single_shot_eval_no_kv", m, last=0,
                                  values=(("y", 1 << (m - 1)),), finite_scope="declared")
    return build_metal4_projection_plan(model), specialize_causal_slice(model, contract)


def _certification_pairs():
    """Build both arms without SDK access so the dispatch ABI can be checked on CPU."""
    from ...lower.causal_slice import specialize_causal_slice
    from ...models.llama import decoder_fixture

    baseline, sliced = _projection_case()
    yield "production_projection", baseline, lower_metal4_causal_slice(sliced, baseline).tape

    def schedule(spec, mode, n=2048, **kwargs):
        c = ObservableContract(mode, n, finite_scope="declared", **kwargs)
        return lower_metal4_causal_slice(specialize_causal_slice(spec, c))

    def dense(window):
        return replace(window, lo=0, hi=2048, mask=(1 << 2048)-1)

    # Two four-tap convolutions expand final-row demand by six rows.
    def suffix(name, rows):
        return WorkWindow(name, 2048-rows, 2048, ((1 << rows)-1) << (2048-rows))

    attn, experts, result = suffix("attention", 7), suffix("experts", 4), suffix("result", 1)
    parts = [MetalDispatch(suffix("projection", rows), ((width+63)//64, rows, 1), off, width)
             for off, width, rows in ((0, 3072, 7), (3072, 2048, 2048), (5120, 3480, 7))]
    full = [replace(d, window=dense(d.window), grid=(d.grid[0], 2048, 1)) for d in parts]
    yield ("prefill", _tail_tape(full, dense(attn), dense(experts), dense(result)),
           _tail_tape(parts, attn, experts, result))

    batch = decoder_fixture(max_batch=16, max_len=2112)
    kv = schedule(batch, "prefill_for_decode", n=152, prefix=1960, streams=16,
                  prefix_ro=True, compact=True)
    view = next(v for v in kv.history if v.shared_length == 1960)
    require(view.private_length == 152 and view.streams == 16, "unexpected compact cache")
    yield "suffix_kv", _kv_tape(replace(view, private_length=2112)), _kv_tape(view)

    layers = [suffix("local0", 1024), suffix("local1", 1)]
    yield "single_shot", _multilayer_tape(list(map(dense, layers))), _multilayer_tape(layers)


def _check_outputs(np, case, plans, sessions):
    """Compare retained ranges and count nonfinites in both arms.

    The production check scans both complete outputs. Synthetic diagnostics
    scan only the retained ranges of the compared intermediates and outputs.
    """
    left, right = plans
    baseline, candidate = sessions
    maximum = nonfinite = 0
    checked = (right.out_slot,) if case == "production_projection" else right.wipe_slots
    for i in checked:
        if i == right.rcb_slot or right.slots[i].storage is StorageClass.EPISODE_RW:
            continue
        length = right.slots[i].nbytes
        if case == "production_projection":
            full = np.frombuffer(baseline.read_slot_bytes(i), dtype=np.float32)
            window = right.epochs[0].ops[0].work_window
            dense = full.reshape(left.bucket_m, -1)[window.lo:window.hi].ravel()
            nonfinite += int((~np.isfinite(full)).sum())
        else:
            dense = np.frombuffer(baseline.read_slot_range(i, left.slots[i].nbytes-length, length),
                                  dtype=np.float32)
            nonfinite += int((~np.isfinite(dense)).sum())
        actual = np.frombuffer(candidate.read_slot_bytes(i), dtype=np.float32)
        nonfinite += int((~np.isfinite(actual)).sum())
        if not np.array_equal(dense.view(np.uint32), actual.view(np.uint32)):
            # Monotone float ordering with distinct signed zeros.
            def ordered(x):
                u = x.view(np.uint32)
                return np.where(u >> 31, ~u, u ^ 0x80000000).astype(np.int64)
            maximum = max(maximum, int(np.max(np.abs(ordered(dense)-ordered(actual)))))
        require(np.any(actual), "empty GPU result")
        if case == "suffix_kv":
            words = np.arange(1, 32*152*256+1, dtype=np.float32).reshape(32, 152, 256)
            planes = actual.reshape(32, 153, 256)
            require(np.array_equal(planes[:, 1:], words), "incorrect logical suffix addresses")
            prefix = np.arange(2*1960*256, dtype=np.float32).reshape(2, 1960, 256)
            require(np.array_equal(planes[:, 0], prefix[np.arange(32)%2, -1]), "prefix mapping")
            for session in sessions:
                raw = np.frombuffer(session.read_slot_bytes(2), dtype=np.float32)
                require(np.array_equal(raw.reshape(32, -1, 256)[:, :152], words), "KV plane stride")
    require(not maximum and not nonfinite,
            f"{case} failed, max_ulp={maximum}, nonfinite={nonfinite}")
    return maximum, nonfinite


def _projection_evidence(dense, sliced):
    """Check the actual dictionaries used by the direct Metal encoder."""
    from .runner import plan_to_ext_specs

    kernels, full = plan_to_ext_specs((dense,))
    artifacts, compact = plan_to_ext_specs((sliced,))
    before = full[dense.bucket_m]["epochs"][0]["ops"][0]
    after = compact[sliced.bucket_m]["epochs"][0]["ops"][0]
    window = sliced.epochs[0].ops[0].work_window
    offset = after["bindings"][0]["byte_offset"]
    require(kernels == artifacts and compact[sliced.bucket_m]["fixed_rows"]
            and before["grid"][1] == dense.bucket_m
            and after["grid"][1] == window.hi - window.lo < dense.bucket_m
            and offset == 4 * dense.physical.model.d_model * window.lo > 0
            and after["bindings"][1:] == before["bindings"][1:],
            "native projection must narrow rows and rebase the input")
    return dict(dense_grid=before["grid"], sliced_grid=after["grid"], input_byte_offset=offset)


def certify_metal4_causal_slice(*, blocks: int = 2):
    """Require a live production win. Report separate synthetic probes as diagnostics.

    Allocation deltas measure the episode's owned Metal buffers. Process and
    system RAM usage are outside the measurement.
    """
    import platform
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("live Metal 4 certification requires Apple Silicon and macOS")
    from contextlib import ExitStack
    import numpy as np
    from .runner import Metal4Runner

    runner = Metal4Runner()
    measurements = {}
    for case, left, right in _certification_pairs():
        production = case == "production_projection"
        geometry = _projection_evidence(left, right) if production else {}
        m = left.bucket_m
        control = make_rcb(active_M=m, bucket_M=m)
        rng = np.random.default_rng(19)
        bindings = {}
        for slot in left.slots:
            if slot.storage is StorageClass.WEIGHT_RO or (production and slot.name == "x"):
                if case == "prefill":
                    data = rng.integers(-12, 13, slot.nbytes, dtype=np.int8)
                    if slot.name == "panels":
                        data[-8600 * 4:].view(np.float32).fill(1.0 / 32768)
                elif case == "suffix_kv":
                    data = np.arange(slot.nbytes//4, dtype=np.float32)
                else:
                    data = rng.uniform(-1, 1, slot.nbytes//4).astype(np.float32)
                bindings[slot.slot_id] = ("owned", "private", data.tobytes())
        plans = (left, right)
        with ExitStack() as stack:
            sessions = [stack.enter_context(runner.open_episode(runner.compile_buckets((plan,)), bindings))
                        for plan in plans]
            for session in sessions:
                session.wait(session.submit(m, control))
            times = runner.benchmark_abba(*((s, m, control) for s in sessions), blocks=blocks)
            require(min(times) > 0, "missing live timestamp")
            sizes = [s.stats()["owned_buffer_bytes"] for s in sessions]
            maximum, nonfinite = _check_outputs(np, case, plans, sessions)
        for session, plan in zip(sessions, plans):
            receipt = session.wipe_receipt
            require(receipt.verified_zero and receipt.verify_zero_status == 0
                    and receipt.residency_detached and receipt.allocation_count == 0
                    and not receipt.quarantine_triggered
                    and receipt.wiped_slots == plan.wipe_slots
                    and receipt.wiped_bytes >= sum(plan.slots[i].nbytes for i in plan.wipe_slots),
                    "incomplete GPU teardown")
        if production:
            require(times[1] < times[0] and 0 < sizes[1] < sizes[0],
                    f"no production win: dense/sliced GPU ms={times}, owned Metal buffer bytes={sizes}")
        measurements[case] = dict(**geometry, production=production, max_ulp=maximum, nonfinite=nonfinite,
                                  nonfinite_scope="full_outputs" if production else "retained_ranges",
                                  allocation_scope="owned_metal_buffers",
                                  verify_zero_u64=max(s.wipe_receipt.verify_zero_status for s in sessions),
                                  dense_gpu_ms=times[0], sliced_gpu_ms=times[1],
                                  speedup=times[0]/times[1], dense_allocated_bytes=sizes[0],
                                  sliced_allocated_bytes=sizes[1], allocated_bytes_saved=sizes[0]-sizes[1])
    return measurements
