"""Single-context open model CUDA comparisons."""

import ctypes as ct
import json
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
from statistics import median, quantiles
from types import SimpleNamespace

from selkie.models import llama3_8b, qwen3_30b_a3b, qwen4_35b_a3b, qwen4_mtp

from . import b300_open_cert as cert
from . import sm103_kernels as sm103
from .graph_runner import _ChildLaunch, build_cuda_graph_plan, graph_topology
from .real_cuda import episode, profile_call, timed

HBM = 800.7453474311588


def resources(kernels):
    """Driver attributes on the same architecture used by the graph compiler."""
    result = {}
    for m in (1, 4):
        for n, k in ((4096, 4096), (14336, 4096), (4096, 14336)):
            i, hint, warps = kernels.panel_config(m, n, k)
            if (
                kernels is sm103
                and (plan := kernels.panel_plan(m, n, k))[0] != "stream"
            ):
                src = kernels.factored_panel_source(
                    m, i, hint, plan[3], plan[5] > 1, plan[0] == "tf32x2"
                )
            else:
                src = kernels.panel_source(m, i, hint)
            result[f"panel/{m}/{n}/{k}"] = attributes(src, "panel", warps)
        for e, f in ((256, 512), (128, 768)):
            hint, warps = kernels.expert_config(m, f)
            src = kernels.q4_expert_source(e, 8, 2048, f, 0.0, 0.0, hint=hint)
            for name in ("gate_up", "down"):
                result[f"{name}/{m}/{f}"] = attributes(src, name, warps)
    return result


def attributes(src, name, warps):
    lib = cert.Module(cert.nvrtc(src))
    try:
        fn, val = ct.c_void_p(), ct.c_int()
        lib.cu.cuModuleGetFunction(
            ct.byref(fn), lib.handle, ("selkie_q4_" + name).encode()
        )
        info = {}
        for attr, field in ((3, "local_bytes"), (4, "registers")):
            lib.cu.cuFuncGetAttribute(ct.byref(val), attr, fn)
            info[field] = val.value
        lib.cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ct.byref(val), fn, 32 * warps, 0
        )
        info["active_warps_per_sm"] = warps * val.value
        return info
    finally:
        lib.close()


def split_probe(x, w, ref):
    # Identify the baseline split by comparing raw FP32 outputs, including
    # the ragged last partition. This runs only in the diagnostic mode.
    src = r"""
extern "C" __global__ void splits(const float* x,const float* w,float* out,int n,int k) {
    int chunk=8*(blockIdx.x+1), col=threadIdx.x, row=blockIdx.y;
    float total=0;
    for(int begin=0;begin<k;begin+=chunk) {
        float s=0;
        for(int t=begin;t<min(k,begin+chunk);++t)
            s=fmaf(x[row*k+t],w[col*k+t],s);
        total+=s;
    }
    out[(blockIdx.x*4+row)*blockDim.x+col]=total;
}
"""
    n, k = w.shape
    cols = min(n, 16)
    out = x.new_empty(k // 8, 4, cols)
    with ExitStack() as stack:
        module(stack, src)("splits", (k // 8, 4, 1), cols, x, w, out, n, k)()
        err = (out - ref[:, :cols]).abs().amax((1, 2))
        return int(err.argmin() + 1) * 8, float(err.min())


def diagnose(row, pool, probe):
    import torch
    from . import open_decode as cand
    from .paired_base import base, old

    row["base"] = resources(old)
    row["cand"] = resources(sm103)
    shapes = row["shapes"] = {}
    for spec in (qwen4_35b_a3b(), qwen3_30b_a3b(), qwen4_mtp()):
        weights = {w.name: w for p in spec.weight_packs for w in p.weights}
        counts = Counter(
            (op.op.value, *weights[key].shape)
            for op in spec.ops
            if op.op.value
            in ("TopKRouter", "HyperConnection", "Linear", "PositionalEncode")
            for key in op.weights
            if key in weights
            and weights[key].codec == "bf16"
            and len(weights[key].shape) == 2
        )
        for (kind, n, k), count in counts.items():
            key = f"{spec.name}/{kind}/4/{n}/{k}"
            info = shapes[key] = {"count": count, "cupti_requested": True}
            x = torch.randn(4, k, device="cuda")
            w = torch.randn(n, k, device="cuda").bfloat16().float()
            ref = base.linear(x, (w,), "bf16")
            if probe and n > 1:
                info["split"] = split_probe(x, w, ref)
            profile_call(info, partial(base.linear, x, (w,), "bf16"))
            if not info.get("cupti_gpu_us"):
                raise ValueError("missing shape profile")
            packed = cand.pack_router(w) if kind == "TopKRouter" else w
            z = cand.linear(x, (packed,), "bf16")
            info["max_abs"] = float((z - ref).abs().max())
            candidate = info["candidate"] = {"cupti_requested": True}
            profile_call(candidate, partial(cand.linear, x, (packed,), "bf16"))
            if not candidate.get("cupti_gpu_us") or any(
                "simt_sgemm" in name for name in candidate["cupti_gpu_us"]
            ):
                raise ValueError("missing candidate profile or residual SIMT SGEMM")
            compare(row, z, ref, key, tol=0)


def graphs(report, profile):
    import torch
    from .paired_base import base

    cases = [
        (llama3_8b(codec="q4_g64", max_len=4100), 0),
        (qwen4_35b_a3b(), 0),
        (qwen3_30b_a3b(), 0),
    ]
    if not profile:
        cases.extend([(qwen4_mtp(), 0), (cases[0][0], 4096)])
    for spec, prefix in cases:
        for m in [4] if prefix else [1, 4]:
            key = f"{spec.name} m={m} P={prefix}"
            row = report[key] = dict(
                base.inventory(spec), m=m, prefix=prefix, cupti_requested=profile
            )
            print(key, file=sys.stderr, flush=True)
            torch.manual_seed(42)
            torch.cuda.empty_cache()
            if (
                row["weight_bytes_full_native"] + prefix * 32 * 4096 + (4 << 30)
                > torch.cuda.mem_get_info()[0]
            ):
                raise RuntimeError("insufficient free memory")
            with torch.cuda.stream(torch.cuda.Stream()):
                if profile:
                    episode(row, base.benchmark, spec, 3, capture=True)
                    print(
                        [
                            (k[:85], v)
                            for k, v in list(row.get("cupti_gpu_us", {}).items())[:6]
                        ],
                        file=sys.stderr,
                        flush=True,
                    )
                    if not row.get("cupti_gpu_us"):
                        raise RuntimeError(
                            row.get("cupti_error", "missing CUPTI activities")
                        )
                else:
                    episode(row, serve, spec, capture=True)
                    row["recaptures"] = sum(
                        row[k + "_recaptures"] for k in ("base", "cand", "serial")
                    )
            row["verdict"] = "✓"


def main(mode):
    import torch

    torch.manual_seed(53)
    report = {"hardware": cert.hardware()}
    try:
        if mode not in ("profile", "pilot"):
            micros(report, mode)
        if mode in ("profile", "pilot", "abba"):
            graphs(report, mode == "profile")
        report["verdict"] = (
            "✗"
            if any(
                isinstance(r, dict) and r.get("verdict") == "✗" for r in report.values()
            )
            else "✓"
        )
    except Exception:  # noqa: BLE001 - preserve failed runs in the receipt
        import traceback

        report.update(verdict="✗", error=traceback.format_exc())
        print(report["error"][-2000:], file=sys.stderr)
    print(json.dumps(report, allow_nan=False))


def abba(row, a, b):
    blocks = [[fn() for fn in (a, b, b, a)] for _ in range(12)]
    row["blocks_us"] = blocks
    for arm, idx in (("base", 0), ("cand", 1)):
        samples = [(block[idx] + block[3 - idx]) / 2 for block in blocks]
        q1, mid, q3 = quantiles(samples, n=4, method="inclusive")
        row[arm + "_us"] = mid
        row[arm + "_iqr_us"] = q3 - q1
    row["delta_us"] = row["cand_us"] - row["base_us"]
    row["speedup"] = row["base_us"] / row["cand_us"]
    row["paired_speedup"] = median((a + d) / (b + c) for a, b, c, d in blocks)


def compare(row, y, ref, label="max_abs_base", tol=1e-4):
    import torch

    error = (y.double() - ref.double()).abs()
    nf = int((~error.isfinite()).sum())
    row[label] = None if nf else float(error.max())
    row["nonfinite_count"] = row.get("nonfinite_count", 0) + nf
    torch.testing.assert_close(y.double(), ref.double(), atol=tol, rtol=tol)


def check_logits(row, y, ref):
    """The serving budget is absolute, including for logits larger than one."""
    compare(row, y, ref)
    if row["max_abs_base"] > 1e-4:
        raise ValueError("absolute logit error exceeds 1e-4")


def baseline_graph(aux, aux_pool, pool, row, spec, weights, state, other):
    import torch
    from .paired_base import base

    with replay(base, row, pool, aux_pool, spec, weights, state) as captured:
        a, x, eager, _, session, _ = captured
        with torch.cuda.use_mem_pool(pool):
            a()
            compare(row, x, eager, "base_max_abs_eager")
        scratch = row["candidate_pool"] = {}
        episode(scratch, compare_graphs, row, spec, weights, other, a, x, capture=True)
        with torch.cuda.use_mem_pool(pool):
            compare(row, x, eager, "base_max_abs_eager")
        row["base_recaptures"] = session.recaptures
        aux["nonfinite_count"] = row["nonfinite_count"]
    check_wipe(row, "base", session)


def serve(row, pool, spec):
    import torch
    from .paired_base import Cascade, base

    with torch.cuda.use_mem_pool(pool):
        weights, state = base.prepare(spec, row["m"])
        row["weight_bytes_executed"] = sum(
            t.nbytes for parts in weights.values() for t in parts
        )
        row["scope"] = (
            "fixed causal chain, synthetic device weights and host lookup values"
        )
        if row["prefix"]:
            state["cascade"] = Cascade(
                4, 4096, [o.op_id for o in spec.ops if o.op.value == "GQAAttention"]
            )
            state["pos"] += 4096
        other = state.copy()
        if row["prefix"]:
            # Match the reduction order for end-to-end logits. Sweep splits independently.
            other["cascade"] = cert.Cascade(4, 4096, [], splits=8)
            other["cascade"].cache = state["cascade"].cache
            row["serving_prefix_splits"] = 8
    # Interleaved captures cannot reuse one another's temporary allocator blocks.
    aux = row["baseline_auxiliary_pool"] = {}
    episode(aux, baseline_graph, pool, row, spec, weights, state, other, capture=True)


def child_plan(spec, m, explicit=True):
    """Keep attention state on lane zero. Only pure branches use lane one."""
    epochs, ops = [], []
    for op in spec.ops:
        if op.op.value == "StochasticSelect":
            if op.inputs[0] != ops[-1][0].outputs[0].name:
                raise ValueError("unexpected logits boundary")
            break
        if op.state_writes:
            raise ValueError("mutable history in decode")
        lane = int(
            op.op_id.endswith(
                (
                    ".k_proj",
                    ".k_rope",
                    ".k_norm",
                    ".v_proj",
                    ".up_proj",
                    ".pending_k",
                    ".z",
                    ".index_q",
                )
            )
        )
        outputs = tuple(t.name for t in op.outputs)
        launch = _ChildLaunch(op.op_id, op.inputs, (*outputs, f"scratch_{lane}"))
        epochs.append(SimpleNamespace(ops=(launch,), concurrent=False))
        ops.append((op, lane))
    else:
        raise ValueError("missing logits boundary")
    model = SimpleNamespace(slots=(), wipe_slots=(), bucket_m=m, epochs=epochs)
    return build_cuda_graph_plan(model, arch="sm103", explicit_dag=explicit), ops


def capture_children(arm, stack, ops, pools, streams, weights, state):
    import torch

    # Retain every output until both sessions close, including views of splits.
    values, children = dict(state), {}
    for op, lane in ops:
        args = [values[k] for k in op.inputs if k in values]
        params = [weights[k] for k in op.weights if k in weights]
        child = children[op.op_id] = torch.cuda.CUDAGraph(keep_graph=True)
        stack.callback(child.reset)
        with torch.cuda.stream(streams[lane]):
            child.capture_begin(pool=pools[lane].id)
            try:
                out = arm.dispatch(op, args, params, state)
            finally:
                child.capture_end()
        tensors = out if isinstance(out, tuple) else (out,)
        for desc, tensor in zip(op.outputs, tensors, strict=True):
            values[desc.name] = tensor
    return children, values


def compare_graphs(scratch, pool, row, spec, weights, other, a, x):
    aux = row["auxiliary_pool"] = {}
    episode(aux, dag_replay, pool, row, spec, weights, other, a, x, capture=True)
    scratch["nonfinite_count"] = aux["nonfinite_count"]


@contextmanager
def replay(arm, row, pool, aux_pool, spec, weights, state):
    import torch
    from . import open_decode as cand
    from .paired_base import base

    m = row["m"]
    prefix = "base_" if arm is base else ""
    state = dict(state, fixed_angles={})
    dag, ops = child_plan(spec, m)
    serial, _ = child_plan(spec, m, False)
    streams = (torch.cuda.current_stream(), torch.cuda.Stream())
    with torch.cuda.use_mem_pool(pool):
        # Immutable BF16 parameters are promoted once per episode. Keep
        # router inputs and accumulation FP32 to preserve the top-k boundary.
        weights = {
            k: (v[0].float(),) if len(v) == 1 and v[0].dtype == torch.bfloat16 else v
            for k, v in weights.items()
        }
        row[prefix + "promoted_weight_bytes"] = sum(
            v[0].nbytes
            for v in weights.values()
            if len(v) == 1 and v[0].dtype == torch.float32
        )
        weights = arm.prepare_panels(spec, weights, m)
        row[prefix + "packed_weight_bytes"] = sum(
            t.nbytes for v in weights.values() if len(v) == 2 for t in v
        )
        eager = arm.decode(spec, weights, state)
        torch.cuda.synchronize()
    with torch.cuda.stream(streams[1]), torch.cuda.use_mem_pool(aux_pool):
        arm.decode(spec, weights, state)
        torch.cuda.synchronize()
    rcb = arm.controls(m)
    with ExitStack() as stack:
        children, values = capture_children(
            arm, stack, ops, (pool, aux_pool), streams, weights, state
        )
        y = values[ops[-1][0].outputs[0].name]

        def session(plan):
            bindings = {
                n.op_id: cand.CudaKernelBinding(
                    n.grid,
                    n.threads,
                    0,
                    lambda node, ptr: children[node.op_id],
                    lambda node, ctx: torch.allclose(y, eager, atol=1e-4, rtol=1e-4),
                    resource_plan_digest=plan.plan_digest,
                )
                for n in plan.nodes
                if n.op_id in children
            }
            return stack.enter_context(
                cand.CudaGraphSession(
                    plan, driver=cand.ChildDriver(arch="sm103"), kernel_bindings=bindings
                )
            )

        control = session(serial) if arm is cand else None
        candidate = session(dag)
        topology = graph_topology(candidate.plan)
        row[prefix + "topology"] = topology
        row[prefix + "explicit_dag"] = bool(
            topology["removed_join_edges"]
            and topology["max_width"] > 1
            and candidate.plan.edges == dag.edges
        )
        if not row[prefix + "explicit_dag"]:
            raise ValueError("serialized graph binding")

        def run():
            return candidate.launch_round(rcb).gpu_us

        yield run, y, eager, values, candidate, control


def activity_intervals(intervals):
    """Union GPU time so overlapping graph lanes do not hide idle intervals."""
    events = sorted(intervals)
    first = end = events[0][0]
    gaps = []
    for start, stop in events:
        if start > end:
            gaps.append(start - end)
        end = max(end, stop)
    span = end - first
    return {
        "activity_count": len(events),
        "span_us": span,
        "active_us": span - sum(gaps),
        "gap_count": len(gaps),
        "internal_gap_us": sum(gaps),
        "sub_us_gap_us": sum(g for g in gaps if g < 1),
        "max_gap_us": max(gaps, default=0),
    }


def profile_graph(run):
    """Count SGEMM across every activity, including kernels below the top 15."""
    import torch

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        elapsed = timed(run)
    kernels = Counter()
    intervals = []
    simt = 0
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            intervals.append((event.time_range.start, event.time_range.end))
            kernels[event.name] += event.device_time_total
            simt += "simt_sgemm" in event.name
    total = sum(kernels.values())
    if not total:
        raise RuntimeError("missing CUPTI activities")
    return {
        "cupti_requested": True,
        "intervals": activity_intervals(intervals),
        "cupti_gpu_us": dict(kernels.most_common(15)),
        "cupti_total_gpu_us": total,
        "simt_sgemm_count": simt,
        "profile_elapsed_ms": elapsed,
        "profile_gap_pct_of_gpu": 100 * (1000 * elapsed / total - 1),
    }


def dag_replay(aux, aux_pool, pool, row, spec, weights, state, a, x):
    import torch
    from . import open_decode as cand

    m = row["m"]
    with replay(cand, row, pool, aux_pool, spec, weights, state) as captured:
        b, y, eager, values, candidate, control = captured
        rcb = cand.controls(m)

        def serial_run():
            return control.launch_round(rcb).gpu_us

        with torch.cuda.use_mem_pool(pool):
            for name, run in (("serial", serial_run), ("cand", b)):
                y.fill_(float("nan"))
                torch.cuda.synchronize()
                run()
                compare(row, y, eager, name + "_max_abs_eager")
            check_logits(row, y, x)
            ids = [
                values[op.inputs[1]].tolist()
                for op in spec.ops
                if op.op.value == "GroupedMoE"
            ]
            if ids:
                unique = [
                    len({slot for token in layer for slot in token}) for layer in ids
                ]
                row["routes"] = {
                    "ids": ids,
                    "unique_per_layer": unique,
                    "repeated_slots": len(ids) * m * row["top_k"] - sum(unique),
                }
        abba(row, a, b)
        abba(row.setdefault("serial_vs_dag", {}), serial_run, b)
        for _ in range(52):
            b()
        row.update(base_replays=24, cand_replays=100, serial_replays=24)
        for key, run in (("base", a), ("cand", b)):
            info = row[key + "_profile"] = profile_graph(run)
            if key == "cand" and info["simt_sgemm_count"]:
                raise ValueError("residual SIMT SGEMM in graph")
            row[key + "_cupti_gpu_us"] = info["cupti_gpu_us"]
            row[key + "_cupti_total_gpu_us"] = info["cupti_total_gpu_us"]
            bw = row["logical_weight_read_bytes"] / row[key + "_us"] / 1000
            row[key + "_bw_gbs"] = bw
            row[key + "_bw_pct_hbm"] = 100 * bw / HBM
            row[key + "_tok_per_s"] = m * 1e6 / row[key + "_us"]
        with torch.cuda.use_mem_pool(pool):
            check_logits(row, y, x)
            compare(row, y, eager, "max_abs_eager")
        row.update(
            tok_per_s=row["cand_tok_per_s"],
            max_abs_fp64=None,
            cand_recaptures=candidate.recaptures,
            serial_recaptures=control.recaptures,
        )
        aux["nonfinite_count"] = row["nonfinite_count"]
    check_wipe(row, "cand", candidate)
    check_wipe(row, "serial", control)
    print(row["speedup"], row["max_abs_base"], file=sys.stderr, flush=True)


def check_wipe(row, key, graph):
    wipe = graph.wipe_receipt
    row[key + "_graph_verify_zero_u64"] = wipe.verify_zero_status
    row[key + "_graph_leaked_bytes"] = wipe.leaked_bytes
    if (
        graph.recaptures
        or wipe.leaked_bytes
        or wipe.verify_zero_status
        or not wipe.passed
    ):
        raise ValueError("graph wipe or recapture failure")


def measure_pair(row, a, b, repeats=4):
    import torch

    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def sample(fn):
        def run():
            torch.cuda._sleep(1800000)
            start.record()
            for _ in range(repeats):
                fn()
            end.record()
            end.synchronize()
            return 1000 * start.elapsed_time(end) / repeats

        return run

    a()
    b()
    abba(row, sample(a), sample(b))
    row.update(repeats=repeats, timing="uncaptured CUDA events")


def module(stack, source):
    lib = cert.Module(cert.nvrtc(source, "sm_103a"))
    stack.callback(lib.close)
    return lib.kernel


def tma_run(lib, codec, args, y, n, config):
    """Build maps once. The timed callable repacks both scale inputs on every call."""
    import torch

    stages, width, depth, blocks, group, early, direct = config
    if blocks % group or n % (group * 128) or n % width:
        raise ValueError("incomplete TMA tile or cluster")
    packed = [torch.empty_like(t) for t in args[2:]]
    project = lib(
        "selkie_tc_tma",
        (blocks, 1, 1),
        64 + (width if early else 128),
        *args[:2],
        *packed,
        y,
        n,
        shared=sm103.tma_smem(codec, stages, width, depth, group, early, direct),
        map_tile=(depth * 64, width // group),
    )
    if not packed:
        return project, project, None

    pack = lib(
        "selkie_pack_scales",
        (n // 128, (n + 2047) // 2048, 2),
        256,
        *args[2:],
        *packed,
        n,
    )

    def run():
        pack()
        project()

    return run, project, pack


def tune_tensor(row, pool, codec, sms):
    """Sweep TMA rings and tile shapes with prepacked and end-to-end timing."""
    import torch

    row["nonfinite_count"] = 0
    with ExitStack() as stack:
        configs = [
            (s, w, d, group, early, direct)
            for group in (1, 2)
            for s in (3, 4)
            for w in ((128, 256) if group == 1 else (256,))
            for d in ((1, 2) if group == 1 else (2,))
            for early, direct in (
                ((False, False), (False, True), (True, False), (True, True))
                if d == 2
                else ((False, codec == "nvfp4" and w == 256),)
            )
            if sm103.tma_smem(codec, s, w, d, group, early, direct) + 1024 <= 232448
        ]
        kernels = {}
        for config in configs:
            try:
                src = sm103.tma_source(codec, *config)
                kernels[config] = module(stack, src)
            except RuntimeError as exc:
                row[str(config)] = {"verdict": "✗", "error": str(exc)}
        for n in (512, 2048, 4096):
            args, a, b = cert.operands(codec, n)
            ref = a.double() @ b.double().T
            y = torch.empty_like(a)
            obs = row[str(n)] = {}
            for (s, w, d, group, early, direct), lib in kernels.items():
                shared = sm103.tma_smem(codec, s, w, d, group, early, direct)
                tiles = (n // 128) * (n // w)
                for blocks in sorted(
                    {
                        min(tiles, (sms // group) * group * mult)
                        for mult in (1, 2)
                        if sms >= group
                        and (
                            mult == 1
                            or (
                                codec != "nvfp4"
                                and w == 128
                                and shared * mult <= 232448
                            )
                        )
                    }
                ):
                    key = f"{s}/{w}/{d}/{blocks}/{group}/{int(early)}/{int(direct)}"
                    trial = obs[key] = {
                        "shared": shared,
                        "cta_group": group,
                        "early_release": early,
                        "direct_store": direct,
                        "verdict": "✗",
                    }
                    try:
                        fn, project, pack = tma_run(
                            lib,
                            codec,
                            args,
                            y,
                            n,
                            (s, w, d, blocks, group, early, direct),
                        )
                        y.fill_(float("nan"))
                        fn()
                        compare(trial, y, ref, "max_abs_fp64", 0)
                        trial["us"] = cert.measure(fn, 2)
                        if pack:
                            trial["packed_us"] = cert.measure(project, 2)
                        compare(trial, y, ref, "post_timing_max_abs_fp64", 0)
                        trial["tops"] = 2 * n**3 / trial["us"] / 1e6
                        trial["verdict"] = "✓"
                    except (
                        AssertionError,
                        RuntimeError,
                        AttributeError,
                        ValueError,
                    ) as exc:
                        trial["error"] = str(exc)
                        print(
                            codec,
                            n,
                            key,
                            trial["error"][:160],
                            file=sys.stderr,
                            flush=True,
                        )
            best = max(
                ((v["tops"], key) for key, v in obs.items() if v["verdict"] == "✓"),
                default=None,
            )
            if not best:
                raise RuntimeError(f"No passing TMA configuration for {codec} n={n}")
            print(codec, n, best, file=sys.stderr, flush=True)


def gemm(row, pool, codec, sms, n=512):
    import torch
    from .paired_base import base, old

    torch.manual_seed(53)
    dtype = torch.int32 if codec == "w8a8" else torch.float32
    x, y = [torch.empty(n, n, device="cuda", dtype=dtype) for _ in range(2)]
    work = 2 * n**3 / 1e6
    row["n"] = n
    with ExitStack() as stack:
        if codec == "q4_g64":
            a = torch.randn(n, n, device="cuda")
            b = torch.randint(256, (n, n // 2), device="cuda", dtype=torch.uint8)
            sc, bi = [
                torch.randn(n, n // 64, device="cuda", dtype=torch.float16) / 32
                for _ in range(2)
            ]
            decoded = torch.stack((b & 15, b >> 4), -1).reshape(n, n)
            ref = (
                a.double()
                @ (
                    decoded.double() * sc.double().repeat_interleave(64, 1)
                    + bi.double().repeat_interleave(64, 1)
                ).T
            )
            cols, warps = base.emit.q4_decode_tile(4, n, sms)
            first = module(stack, base.emit.emit_q4_decode_tile("sm103", 4, cols))(
                "selkie_q4_decode_tile",
                ((n + cols * warps - 1) // (cols * warps), n // 4, 1),
                32 * warps,
                a,
                b,
                sc,
                bi,
                x,
                n,
                n,
            )
            packed = torch.empty_like(a)
            l, i, h, w, s = sm103.q4_config(8, n, n)
            lib = module(
                stack,
                sm103.q4_dense_source(
                    8, l, i, h, aligned=n % (l * i * 32 * s) == 0, split=s > 1
                ),
            )
            raw = dense_run(lib, a, packed, (b, sc, bi), y, 8, l, w, s)
            row["row_major_us"] = cert.measure(raw, 4)
            compare(row, y, ref, "row_major_max_abs_fp64")
            panel = sm103.pack_panel((b, sc, bi))
            ilp, hint, warps = sm103.panel_config(8, n, n)
            second = module(stack, sm103.panel_source(8, ilp, hint))(
                "selkie_q4_panel",
                (n // (4 * warps), n // 8, 1),
                32 * warps,
                a,
                *panel,
                y,
                n,
                n,
            )
            measure_pair(row, first, second, 1)
            compare(row, y, ref, "max_abs_fp64")
            if row["max_abs_fp64"] > 5e-6:
                raise ValueError("Q4 exceeded absolute FP64 error budget")
        else:
            args, u, v = cert.operands(codec, n)
            ref = u.double() @ v.double().T
            if codec != "w8a8":
                s, w, d, grid = old.tensor_config(codec, n)
                first = module(stack, old.tensor_source(codec, s, w, d))(
                    "selkie_tc_pipe",
                    (grid, 1, 1),
                    128,
                    *args,
                    x,
                    n,
                    shared=old.tensor_smem(codec, s, w, d),
                )
                row["base_config"] = [s, w, d, grid]
            else:
                first = module(stack, base.emit.emit_tiled_gemm("sm103", codec))(
                    "selkie_dense_" + codec + "_tiled",
                    (n // 128, n // 64, 1),
                    128,
                    *args,
                    x,
                    n,
                    n,
                    n * args[0].element_size(),
                )
            first()
            compare(row, x, ref, "base_max_abs_fp64", 0)
            reference = cert.reference(codec, args)
            alt = reference()
            compare(row, x.to(alt.dtype), alt, "max_abs_torch_output_dtype", 0.02)
            row["torch_us"] = cert.measure(reference, 16)
            row["torch_tops"] = work / row["torch_us"]
            if codec == "w8a8":
                measure_pair(row, first, reference)
                y.copy_(alt)
                compare(row, y, ref, "max_abs_fp64", 0)
            else:
                stages, width, depth, blocks = sm103.tma_config(codec, n, sms)
                variant = sm103.tma_variant(codec, n)
                group, early, direct = variant
                blocks -= blocks % group
                config = (stages, width, depth, blocks, *variant)
                source = sm103.tma_source(codec, stages, width, depth, *variant)
                shared = sm103.tma_smem(codec, stages, width, depth, *variant)
                trial = row["tcgen05"] = {
                    "compiled": False,
                    "ran": False,
                    "verdict": "✗",
                }
                trial.update(
                    stages=stages,
                    width=width,
                    depth=depth,
                    blocks=blocks,
                    shared_bytes=shared,
                    implementation="warp-specialized TMA",
                    threads=64 + (width if early else 128),
                    cta_group=group,
                    early_release=early,
                    direct_store=direct,
                    timed_scale_packing=codec == "nvfp4",
                )
                try:
                    pipe = module(stack, source)
                    trial["compiled"] = True
                    second, project, pack = tma_run(pipe, codec, args, y, n, config)
                    y.fill_(float("nan"))
                    second()
                    trial["ran"] = True
                    compare(trial, y, ref, "max_abs_fp64", 0)
                    if pack:
                        trial["scale_pack_us"] = cert.measure(pack, 4)
                        trial["packed_us"] = cert.measure(project, 4)
                        trial["packed_tops"] = work / trial["packed_us"]
                    other, left, right = cert.operands(codec, n)
                    fresh, _, _ = tma_run(pipe, codec, other, y, n, config)
                    y.fill_(float("nan"))
                    fresh()
                    compare(
                        trial,
                        y,
                        left.double() @ right.double().T,
                        "second_max_abs_fp64",
                        0,
                    )
                    trial["verdict"] = "✓"
                except (
                    AssertionError,
                    RuntimeError,
                    AttributeError,
                    ValueError,
                ) as exc:
                    trial["error"] = str(exc)
                    print(trial["error"], file=sys.stderr, flush=True)
                    second = first
                measure_pair(row, first, second)
                if trial["verdict"] == "✓":
                    trial.update(
                        us=row["cand_us"],
                        tops=work / row["cand_us"],
                        pct_torch=100 * row["torch_us"] / row["cand_us"],
                    )
                else:
                    y.copy_(x)
                row["selected"] = (
                    "tcgen05_tma"
                    if trial["verdict"] == "✓" and row["cand_us"] < row["base_us"]
                    else "tcgen05_pipe"
                )
                compare(row, y, ref, "max_abs_fp64", 0)
        if codec in ("w8a8", "q4_g64") or row["tcgen05"]["verdict"] == "✓":
            second = reference if codec == "w8a8" else second
            first()
            second()
            if codec == "w8a8":
                y.copy_(alt)
            compare(row, y, x)
        row.update(base_tops=work / row["base_us"], cand_tops=work / row["cand_us"])


def route_controls(row, pool):
    """Exercise both extremes with nonuniform metadata, active caps and 64 routes."""
    import torch
    from . import open_decode as cand
    from .paired_base import base

    e, k, m, d, f = 64, 8, 8, 512, 512
    attrs = {
        "E": e,
        "K": k,
        "f": f,
        "codec": "q4_g64",
        "gate_cap": 0.75,
        "up_cap": 1.25,
    }
    x = torch.randn(m, d, device="cuda")
    scores = torch.randn(m, k, device="cuda").softmax(1)

    def bank(n, width):
        codes = torch.randint(256, (e, n, width // 2), dtype=torch.uint8, device="cuda")
        scale = torch.rand(e, n, width // 64, device="cuda", dtype=torch.float16) / 64
        return codes, scale, -7.5 * scale

    weights = (bank(2 * f, d), bank(d, f))
    ids = torch.arange(m * k, dtype=torch.int32, device="cuda").view(m, k)
    for name, routes in (("shared", ids % k), ("disjoint", ids), ("mixed", ids % 13)):
        ref = base.grouped(x, routes, scores, weights, attrs)
        got = cand.grouped(x, routes, scores, weights, attrs)
        compare(row, got, ref, name + "_max_abs_base")


def dense_run(lib, x, packed, weights, y, rows, lanes, warps, splits):
    m, k = x.shape
    n = y.shape[1]
    grid = sm103.q4_grid(m, n, rows, lanes, warps, splits)
    pack = lib("selkie_pack_x", ((x.numel() + 511) // 512, 1, 1), 128, x, packed, k, m)
    project = lib("selkie_q4_dense", (*grid, 1), 32 * warps, packed, *weights, y, n, k)

    def run():
        pack()
        project()

    return run


def dense_sweep(row, pool, sms, tune=False):
    """Measure packing plus projection. The oracle includes both nibbles."""
    import torch
    from . import open_decode as cand
    from .paired_base import base

    row["nonfinite_count"] = 0
    for m in (1, 4, 8):
        shapes = (
            ((4096, 4096), (256, 8192), (2048, 2048), (8192, 256))
            if tune
            else (
                (1024, 4096),
                (4096, 4096),
                (14336, 4096),
                (4096, 14336),
                (128256, 4096),
                (256, 8192),
                (8192, 256),
                (2048, 2048),
            )
        )
        with ExitStack() as stack:
            cache = {}
            for n, k in shapes:
                obs = row[f"{m}x{n}x{k}"] = {}
                a = torch.randn(m, k, device="cuda")
                packed = torch.empty_like(a)
                codes = torch.randint(
                    256, (n, k // 2), dtype=torch.uint8, device="cuda"
                )
                scale = torch.full(
                    (n, k // 64), 0.08 / k**0.5, dtype=torch.float16, device="cuda"
                )
                weights = codes, scale, -7.5 * scale
                ref = base.linear(a, weights, "q4_g64")
                y = torch.empty_like(ref)
                pieces = []
                for start in range(0, n, 4096):
                    c = codes[start : start + 4096]
                    q = (
                        torch.stack((c & 15, c >> 4), -1)
                        .reshape(len(c), k // 64, 64)
                        .double()
                    )
                    w = (
                        q * scale[start : start + 4096, :, None]
                        + weights[2][start : start + 4096, :, None]
                    )
                    pieces.append(a.double() @ w.reshape(len(c), k).T)
                oracle = torch.cat(pieces, 1)
                if not tune:
                    panel = sm103.pack_panel(weights)
                    y_panel = cand.linear(a, panel, "q4_g64")
                    compare(row, y_panel, ref, f"{m}x{n}x{k}_panel_max_abs_base")
                    compare(row, y_panel, oracle, f"{m}x{n}x{k}_panel_max_abs_fp64")
                    if row[f"{m}x{n}x{k}_panel_max_abs_fp64"] > 5e-6:
                        raise ValueError("packed projection FP64 budget")
                opts = [sm103.q4_config(m, n, k)]
                if tune:
                    opts = [
                        (l, i, h, w, s)
                        for l in (8, 16, 32)
                        for i in (2, 4)
                        for h in ("plain", "cs", "evict")
                        for w in (2, 4, 8)
                        for s in (
                            (1, w) if n == 256 and h == "plain" and i == 2 else (1,)
                        )
                    ]
                for l, i, h, w, s in opts:
                    full = k % (l * 32 * i * s) == 0 and n % (32 // l) == 0
                    key = l, i, h, full, s > 1
                    if key not in cache:
                        cache[key] = module(
                            stack,
                            sm103.q4_dense_source(
                                m, l, i, h, aligned=full, split=s > 1
                            ),
                        )
                    run = dense_run(cache[key], a, packed, weights, y, m, l, w, s)
                    run()
                    err = float((y.double() - oracle).abs().max())
                    diff = float((y - ref).abs().max())
                    info = obs[f"{l}/{i}/{h}/{w}/{s}"] = {
                        "max_abs_fp64": err,
                        "max_abs_base": diff,
                    }
                    info["us"] = cert.measure(run, 2)
                    info["logical_gbs"] = (
                        sum(t.nbytes for t in weights) / info["us"] / 1000
                    )
                    info["verdict"] = "✓" if err <= 5e-6 and diff <= 1e-4 else "✗"
                    if not tune:
                        compare(row, y, ref, f"{m}x{n}x{k}_max_abs_base")
                        if err > 5e-6:
                            raise ValueError("dense FP64 budget")
                print(
                    m,
                    n,
                    k,
                    min(
                        (v["us"], key) for key, v in obs.items() if v["verdict"] == "✓"
                    ),
                    file=sys.stderr,
                    flush=True,
                )


def expert_sweep(row, pool):
    import torch
    from .paired_base import base

    row["nonfinite_count"] = 0
    e, k, d = 32, 8, 2048
    for f in (512, 768):

        def bank(n, width):
            codes = torch.randint(
                256, (e, n, width // 2), device="cuda", dtype=torch.uint8
            )
            scale = torch.full(
                (e, n, width // 64),
                0.08 / width**0.5,
                device="cuda",
                dtype=torch.float16,
            )
            return codes, scale, -7.5 * scale

        up, down = bank(f * 2, d), bank(d, f)
        with ExitStack() as stack:
            libs = {
                (columns, h): module(
                    stack,
                    sm103.q4_expert_source(
                        e, k, d, f, 0.0, 0.0, columns=columns, hint=h
                    ),
                )
                for columns in (8, 16)
                for h in ("plain", "cs", "evict")
            }
            for m, count in ((1, 8), (4, 12 if f == 768 else 28), (4, 32), (4, 8)):
                obs = row[f"{f}/{m}/{count}"] = {}
                a = torch.randn(m, d, device="cuda")
                ids = (
                    torch.arange(m * k, dtype=torch.int32, device="cuda")
                    .remainder(count)
                    .view(m, k)
                )
                scores = torch.randn(m, k, device="cuda").softmax(1)
                tiles = ids.new_empty(m * k, 9)
                packed = a.bfloat16()
                mid = packed.new_empty(m * k, f)
                projected = packed.new_empty(m * k, d)
                y = torch.empty_like(a)
                attrs = {
                    "E": e,
                    "K": k,
                    "f": f,
                    "codec": "q4_g64",
                    "gate_cap": 0.0,
                    "up_cap": 0.0,
                }
                ref = base.grouped(a, ids, scores, (up, down), attrs)
                for (columns, h), lib in libs.items():
                    for w in (2, 4, 8):
                        cols = w * columns
                        calls = [
                            lib(
                                "selkie_q4_compact",
                                (m * d // 256, 1, 1),
                                64,
                                ids,
                                tiles,
                                m * k,
                                a,
                                packed,
                            ),
                            lib(
                                "selkie_q4_gate_up",
                                (f // cols, m * k, 1),
                                32 * w,
                                packed,
                                *up,
                                tiles,
                                mid,
                            ),
                            lib(
                                "selkie_q4_down",
                                (d // cols, m * k, 1),
                                32 * w,
                                mid,
                                *down,
                                tiles,
                                projected,
                            ),
                            lib(
                                "selkie_q4_reduce",
                                (d // 128, m, 1),
                                128,
                                projected,
                                scores,
                                y,
                            ),
                        ]

                        def run(calls=calls):
                            for fn in calls:
                                fn()

                        run()
                        err = float((ref - y).abs().max())
                        compare(row, y, ref, "max_abs_base", 0)
                        obs[f"{columns}/{h}/{w}"] = {
                            "max_abs_base": err,
                            "us": cert.measure(run, 3),
                            "verdict": "✓" if err == 0 else "✗",
                        }
                print(
                    f,
                    m,
                    count,
                    min(
                        (v["us"], key) for key, v in obs.items() if v["verdict"] == "✓"
                    ),
                    file=sys.stderr,
                    flush=True,
                )


def panel_sweep(row, pool, selected=False):
    """Time the incumbent and factored projections using identical affine weights."""
    import torch
    from .paired_base import base, old

    rng = torch.Generator(device="cuda").manual_seed(103)
    row["nonfinite_count"] = 0
    for m in (1, 4):
        with ExitStack() as stack:
            # Compile each tile once. Split-K uses all warps in the CTA.
            libs = {}

            def candidates(n, k, m=m):
                if selected:
                    yield sm103.panel_plan(m, n, k)
                    return
                i, h, w = old.panel_config(m, n, k)
                yield "exact", i, h, 4, w, 1
                i, h, w = sm103.stream_config(m, n, k)
                yield "stream", i, h, 4, w, 1
                for c in (2, 4, 8, 16) if m == 4 else (2, 4, 8):
                    kind = "tf32x2" if c == 16 else "fp32"
                    for i in (1, 2, 4):
                        if i == 4 and c == 8:
                            continue
                        for h in ("plain", "cs", "evict"):
                            if c in (2, 8) and i != 2 and h != "plain":
                                continue
                            for w in (2, 4, 8):
                                yield kind, i, h, c, w, 1
                                if i == 2 and h == "cs" and n <= 4096:
                                    yield kind, i, h, c, w, w

            for n, k in (
                (1024, 4096),
                (4096, 4096),
                (14336, 4096),
                (4096, 14336),
                (128256, 4096),
            ):
                x = torch.randn(m, k, device="cuda", generator=rng)
                codes = torch.randint(
                    256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=rng
                )
                scale = (
                    torch.empty(n, k // 64, device="cuda")
                    .uniform_(0.04, 0.12, generator=rng)
                    .div_(k**0.5)
                    .half()
                )
                bias = torch.empty_like(scale).uniform_(-9, -6, generator=rng) * scale
                weights = codes, scale, bias
                packed = sm103.pack_panel(weights)
                if m == 4 and (
                    not selected or sm103.panel_plan(m, n, k)[0] == "tf32x2"
                ):
                    mma_weights = sm103.pack_mma_panel(weights)
                    mma_x = x.new_empty(8 * k + k // 16)
                ref = base.linear(x, old.pack_panel(weights), "q4_g64")
                oracle = torch.empty(m, n, dtype=torch.float64, device="cuda")
                for start in range(0, n, 2048):
                    sl = slice(start, start + 2048)
                    a = codes[sl]
                    q = torch.stack((a & 15, a >> 4), -1).reshape(len(a), k // 64, 64)
                    mat = q.double().mul_(scale[sl, :, None]).add_(bias[sl, :, None])
                    oracle[:, sl] = x.double() @ mat.reshape(len(a), k).T
                    del mat, q, a
                out = torch.empty_like(ref)
                obs = row[f"{m}/{n}/{k}"] = {}
                for kind, i, h, c, w, s in candidates(n, k):
                    if k % ((64 if c == 16 else 256) * i * s):
                        continue
                    key = kind, i, h, c, s > 1
                    if key not in libs:
                        src = (
                            old.panel_source(m, i, h)
                            if kind == "exact"
                            else sm103.panel_source(m, i, h)
                            if kind == "stream"
                            else sm103.factored_panel_source(m, i, h, c, s > 1, c == 16)
                        )
                        lib = cert.Module(cert.nvrtc(src, "sm_103a"))
                        stack.callback(lib.close)
                        fn, val = ct.c_void_p(), ct.c_int()
                        lib.cu.cuModuleGetFunction(
                            ct.byref(fn), lib.handle, b"selkie_q4_panel"
                        )
                        attrs = {}
                        for attr, field in ((3, "local_bytes"), (4, "registers")):
                            lib.cu.cuFuncGetAttribute(ct.byref(val), attr, fn)
                            attrs[field] = val.value
                        libs[key] = lib, fn, attrs
                    lib, fn, attrs = libs[key]
                    lib.cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                        ct.byref(val), fn, 32 * w, 0
                    )
                    if not val.value:
                        continue
                    panels = w // s
                    project = lib.kernel(
                        "selkie_q4_panel",
                        ((n // c + panels - 1) // panels, 1, 1),
                        32 * w,
                        mma_x if c == 16 else x,
                        *(mma_weights if c == 16 else packed),
                        out,
                        n,
                        k,
                    )
                    if c == 16:
                        pack = lib.kernel(
                            "selkie_pack_tf32", (k // 64, 1, 1), 32, x, mma_x, k
                        )

                        def run(pack=pack, project=project):
                            pack()
                            project()
                    else:
                        run = project
                    out.fill_(float("nan"))
                    run()
                    delta = (out.double() - oracle).abs()
                    nf = int((~delta.isfinite()).sum())
                    row["nonfinite_count"] += nf
                    err = None if nf else float(delta.max())
                    diff = (
                        None if nf else float((out.double() - ref.double()).abs().max())
                    )
                    us = cert.measure(run, 2)
                    passed = not nf and err <= 5e-6 and diff <= 1e-4
                    obs[f"{kind}/{i}/{h}/{c}/{w}/{s}"] = dict(
                        attrs,
                        active_warps_per_sm=w * val.value,
                        us=us,
                        logical_gbs=sum(t.nbytes for t in weights) / us / 1000,
                        max_abs_fp64=err,
                        max_abs_base=diff,
                        nonfinite_count=nf,
                        verdict="✓" if passed else "✗",
                    )
                valid = [
                    (v["us"], key) for key, v in obs.items() if v["verdict"] == "✓"
                ]
                if not valid:
                    raise RuntimeError(f"no accurate panel for {m}/{n}/{k}")
                print(
                    m,
                    n,
                    k,
                    min(valid),
                    file=sys.stderr,
                    flush=True,
                )


def cluster_probe(row, pool):
    """Test two-CTA scheduling separately from the single-CTA MMA ABI."""
    import torch

    with ExitStack() as stack:
        out = torch.zeros(2, dtype=torch.int32, device="cuda")
        fn = module(stack, sm103.CLUSTER_PROBE)("probe_pair", (2, 1, 1), 32, out)
        fn()
        row["ranks"] = out.tolist()
        compare(row, out, torch.tensor([1, 2], device="cuda"), "max_abs", 0)


def int8(row, pool):
    import torch
    from .real_cuda import profile_call

    n = 4096
    (a, b), _, _ = cert.operands("w8a8", n)
    ref = torch._int_mm(a, b.T)
    for name, rhs in (("transposed", b.T), ("contiguous", b.T.contiguous())):

        def run(rhs=rhs):
            return torch._int_mm(a, rhs)

        compare(row, run(), ref, name + "_max_abs", 0)
        info = row[name] = {
            "cupti_requested": True,
            "tops": 2 * n**3 / cert.measure(run, 8) / 1e6,
        }
        profile_call(info, run)


def flash(row, pool, sms, l2):
    import torch
    from . import open_decode as cand
    from .paired_base import base

    length = 4096
    q = torch.randn(32, 128, device="cuda")
    k, v = [
        (torch.randn(length, 8, 128, device="cuda") * 16).to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    logits = torch.einsum(
        "hd,thd->ht", q.double(), k.double().repeat_interleave(4, 1)
    ) / (16 * 128**0.5)
    ref = (
        torch.einsum(
            "ht,thd->hd", logits.softmax(-1), v.double().repeat_interleave(4, 1)
        )
        / 32
    )
    x, y = torch.empty_like(q), torch.empty_like(q)
    with ExitStack() as stack:
        lib = module(stack, base.emit._source("sm103", False, base.emit._flash()))
        sizes = cand.emit.kv_split_options(length, 8, sms, l2, 2 * 8 * 128)
        scratch = torch.empty(32, max(sizes + [16]), 130, device="cuda")

        def launch(s, out):
            decode = lib(
                "selkie_flash_decode_gqa_fp8_d128",
                (8, s, 1),
                128,
                q,
                k,
                v,
                scratch,
                length,
                32,
                8,
                s,
            )
            merge = lib("selkie_flash_merge_128", (32, 1, 1), 128, scratch, out, 128, s)

            def both():
                decode()
                merge()

            return both

        times = {s: cert.measure(launch(s, y)) for s in sizes}
        best = min(times, key=times.get)
        row.update(sweep_us=times, base_splits=16, cand_splits=best)
        measure_pair(row, launch(16, x), launch(best, y))
        compare(row, y, ref, "max_abs_fp64")
        compare(row, y, x)


def delta(row, pool, sms):
    import torch
    from . import open_decode as cand
    from .paired_base import base

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    m, hk, hv, d = 4, 16, 32, 128
    state = rand(hv, d, d)
    path = torch.arange(m, device="cuda", dtype=torch.int32)
    parents = path - 1
    active = path.new_full((1,), m)
    inputs = (
        state,
        rand(m, hk, d),
        rand(m, hk, d),
        rand(m, hv, d),
        rand(m, hv),
        rand(m, hv),
        rand(hv),
        rand(hv),
        parents,
        active,
    )
    sizes = m, hk, hv, d
    with ExitStack() as stack:

        def launch(arm, warps):
            lib = module(stack, arm.emit.emit_qwen4_kernels("sm103"))
            outputs = [
                torch.empty_like(t)
                for t in (inputs[3], inputs[2], inputs[3], inputs[4], state)
            ]
            grid = (hv * d // warps, 1, 1)
            verify = lib(
                "selkie_delta_verify_dk128",
                grid,
                32 * warps,
                *inputs,
                *outputs[:4],
                *sizes,
            )
            commit = lib(
                "selkie_delta_commit_dk128",
                grid,
                32 * warps,
                state,
                *outputs[1:4],
                parents,
                active,
                path,
                outputs[-1],
                *sizes,
            )

            def run():
                verify()
                commit()

            return run, outputs

        a, x = launch(base, 1)
        options = {
            w: launch(cand, w) for w in (1, 2, 4, 8) if w == 1 or hv * d >= w * sms
        }
        times = {w: cert.measure(fn) for w, (fn, _) in options.items()}
        best = min(times, key=times.get)
        b, y = options[best]
        row.update(sweep_us=times, cand_warps=best)
        measure_pair(row, a, b)
        from selkie.numpy_ref import (
            ref_gated_deltanet_commit_journal,
            ref_gated_deltanet_verify_journal,
        )

        cpu = [t.cpu().numpy() for t in inputs[:8]]
        initial = cpu[0][None].astype("float64")
        out, journal = ref_gated_deltanet_verify_journal(
            initial, *(t[None] for t in cpu[1:6]), *cpu[6:]
        )
        committed = ref_gated_deltanet_commit_journal(initial, journal, [range(m)])
        refs = out, journal["k_hat"], journal["u"], journal["gamma"], committed
        for name, u, v, ref in zip(
            ("y", "keys", "updates", "gamma", "committed"), y, x, refs, strict=True
        ):
            compare(row, u, v, "max_abs_" + name)
            compare(row, u, torch.from_numpy(ref[0]).cuda(), name + "_max_abs_fp64")


def cascade(row, pool, sms, l2):
    import torch
    from . import open_decode as cand
    from .paired_base import Cascade

    orig = Cascade(4, 4096, [0])
    q, k, v = [
        torch.randn(4, h, 128, device="cuda", dtype=torch.bfloat16) for h in (32, 8, 8)
    ]
    keys, values = [
        torch.cat((a, b)).double().repeat_interleave(4, dim=1)
        for a, b in zip(orig.cache[0], (k, v))
    ]
    logits = torch.einsum("mhd,thd->mht", q.double(), keys) / 128**0.5
    mask = (
        torch.arange(4100, device="cuda")[None, :]
        > 4096 + torch.arange(4, device="cuda")[:, None]
    )
    ref = torch.einsum(
        "mht,thd->mhd",
        logits.masked_fill(mask[:, None], -torch.inf).softmax(-1),
        values,
    )
    variants = {}
    for s in cand.emit.kv_split_options(4096, 8, sms, l2, 4 * 8 * 128):
        if s > 32:
            continue
        c = cert.Cascade(4, 4096, [], splits=s)
        c.cache = orig.cache
        variants[s] = c
    times = {s: cert.measure(lambda c=c: c(0, q, k, v), 3) for s, c in variants.items()}
    best = min(times, key=times.get)
    row.update(sweep_us=times, base_splits=8, cand_splits=best)

    def a():
        return orig(0, q, k, v)

    def b():
        return variants[best](0, q, k, v)

    measure_pair(row, a, b)
    compare(row, b(), a())
    compare(row, b(), ref, "max_abs_fp64")


def read_ceiling(row, pool, sms):
    """Ten seconds of whole-model reads on high-entropy data, no dequantization."""
    import torch
    from .paired_base import base

    nbytes = base.inventory(llama3_8b(codec="q4_g64", max_len=4100))[
        "logical_weight_read_bytes"
    ]
    assert nbytes % 16 == 0
    src = r"""
extern "C" __global__ void stream_xor(const uint4* data, unsigned* out, int count) {
    int t=threadIdx.x+blockDim.x*blockIdx.x;
    unsigned v=0;
    #pragma unroll 8
    for(int i=t;i<count;i+=gridDim.x*blockDim.x) {
        uint4 a=data[i];
        v^=(a.x^a.y)^(a.z^a.w);
    }
    out[t]=v;
}
"""
    x = torch.randint(256, (nbytes,), dtype=torch.uint8, device="cuda")
    blocks = sms * 32
    sink = torch.empty(blocks * 256, dtype=torch.int32, device="cuda")
    samples = []
    with ExitStack() as stack:
        fn = module(stack, src)(
            "stream_xor", (blocks, 1, 1), 256, x, sink, nbytes // 16
        )
        fn()
        ref = sink.clone()
        if not ref.any():
            raise RuntimeError("empty XOR sink")
        start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        elapsed = 0.0
        while elapsed < 10000:
            start.record()
            for _ in range(32):
                fn()
            stop.record()
            stop.synchronize()
            ms = start.elapsed_time(stop)
            samples.append(ms / 32)
            elapsed += ms
        compare(row, sink, ref, "sink_max_abs", 0)
    row.update(
        bytes=nbytes,
        elapsed_ms=elapsed,
        samples_ms=samples,
        reads=32 * len(samples),
        median_ms=median(samples),
        read_gbs=nbytes / median(samples) / 1e6,
        peak_gbs=nbytes / min(samples) / 1e6,
    )


def micros(report, mode):
    import torch

    device = report["hardware"]
    sms = device["sm_count"]
    l2 = device["attributes"]["l2CacheSize"]

    def test(name, fn, *args):
        print(name, file=sys.stderr, flush=True)
        item = report[name] = {"verdict": "✗"}
        try:
            with torch.cuda.stream(torch.cuda.Stream()):
                episode(item, fn, *args)
            item["verdict"] = item.get("tcgen05", {}).get("verdict", "✓")
        except RuntimeError as exc:
            item.setdefault("error", str(exc))
            print(item["error"][-1200:], file=sys.stderr, flush=True)

    if mode in ("ceiling", "abba"):
        test("read_ceiling", read_ceiling, sms)
        if mode == "ceiling":
            return
    if mode == "panels":
        test("panels", panel_sweep)
        return
    if mode == "experts":
        test("expert", expert_sweep)
        return
    if mode in ("diagnose", "abba"):
        test("diagnostics", diagnose, mode == "diagnose")
        if mode == "diagnose":
            return
    if mode == "tune":
        test("dense", dense_sweep, sms, True)
        test("expert", expert_sweep)
        return
    test("cluster_2", cluster_probe)
    for codec in ("bf16", "fp8", "nvfp4"):
        if mode == "tensor":
            test(codec, tune_tensor, codec, sms)
            continue
        for n in (512, 2048, 4096):
            test(f"{codec}_{n}", gemm, codec, sms, n)
    if mode == "tensor":
        return
    if mode == "abba":
        test("route_controls", route_controls)
        test("selected_panels", panel_sweep, True)
    else:
        for codec in ("w8a8", "q4_g64"):
            test(codec, gemm, codec, sms)
        test("route_controls", route_controls)
        test("dense_sweep", dense_sweep, sms)
        test("int8_layout", int8)
        test("flash", flash, sms, l2)
        test("delta", delta, sms)
        test("cascade", cascade, sms, l2)


if __name__ == "__main__":
    main(sys.argv[1])
