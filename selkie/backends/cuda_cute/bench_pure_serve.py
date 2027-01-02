"""Measure graph decode and compare greedy trajectories using one loaded CUDA model.

Run with --out-json reference.json --no-fast --batches 1 to save a reference.
The JSON includes the first prompt's prefill, first and last decode logits. A plain
object with greedy_16 and optional step0_logits is also accepted as a baseline.
GPU times cover graph replay alone. Wall times include both transfers and sync.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from selkie.backends.cuda_cute import pure_decode, pure_moe, pure_wave48, serve_adapter
from selkie.backends.cuda_cute.pure_serve_engine import _check

ROOF_GBS = 800.75


def _prompts(engine, filename):
    if filename:
        raw = filename.read_text()
        try:
            prompts = json.loads(raw)
        except json.JSONDecodeError:
            prompts = [json.loads(line) if line.startswith(("[", '"')) else line
                       for line in map(str.strip, raw.splitlines()) if line]
        if isinstance(prompts, dict):
            prompts = prompts["prompts"]
        if isinstance(prompts, str) or (prompts and isinstance(prompts[0], int)):
            prompts = [prompts]
    else:
        first = 151644 if engine._decoder.group_size else 128000
        prompts = [[first, 9906, 1917, 11, 1246, 525, 498, 30]
                   if first < engine.info.vocab_size else "Hello, how are you?",
                   "The capital of France is Paris. The capital of Japan is",
                   "Explain why the sky appears blue in two sentences.",
                   "Write a Python function to sum a list of integers.\n\ndef total(values):"]
    ids = [engine.tokenizer.encode(p) if isinstance(p, str) else p for p in prompts]
    if not ids or any(not p for p in ids):
        raise ValueError("expected nonempty prompts")
    return ids


def _bytes(cfg, vocab, *, batch=1, positions=None, expert_counts=None):
    # Compulsory matrix bytes, independent of the number of activation tiles.
    if getattr(cfg, "moe_experts", 0):
        return pure_moe.byte_counts(cfg, vocab, batch=batch, positions=positions,
                                    expert_counts=expert_counts)["active_bytes_per_step"]
    n = cfg.layers*cfg.width*(2*(cfg.heads+cfg.kv_heads)*cfg.head_dim + 3*cfg.ffn)
    weight = n//2 + 5*n//(2*cfg.group_size) if cfg.group_size else 2*n
    return weight + 2*vocab*cfg.width


def _errors(ref, actual):
    ref, actual = (np.asarray(x, np.float64) for x in (ref, actual))
    if ref.shape != actual.shape:
        raise ValueError("mismatched vocabulary")
    if not (np.isfinite(ref).all() and np.isfinite(actual).all()):
        # Keep a sweep going if a half-precision accumulator overflows.
        return dict(max_abs=None, kl_mbits=None, nonfinite=True)

    def log_probs(x):
        x = x - x.max()
        return x - np.log(np.exp(x).sum())

    p, q = log_probs(ref), log_probs(actual)
    return dict(max_abs=float(np.max(np.abs(ref-actual))),
                kl_mbits=max(0., float(np.exp(p) @ (p-q))*1000/np.log(2.)))


def _logits(ep):
    return ep._read_logits()


def _generate(ep, prompts, count):
    tokens = ep.prefill(prompts, greedy=True)
    initial = _logits(ep)
    ids = [tokens]
    positions = list(map(len, prompts))
    for i in range(max(1, count-1)):
        tokens = ep.step(tokens, [p+i for p in positions])
        if not i:
            decode = _logits(ep)
        ids.append(tokens)
    last = _logits(ep) if count > 2 else decode
    return [(row.tolist(), a, b, c) for row, a, b, c in zip(np.stack(ids[:count], axis=1), initial, decode, last)]


def _baseline(path, prompt, reference):
    ids, initial, decode, *later = reference
    if path:
        doc = json.loads(path.read_text())
        if "results" in doc:
            doc = doc["results"][0]
        if doc.get("prompt_ids", prompt) != prompt:
            raise ValueError("baseline prompt differs from benchmark prompt")
        ids = doc["greedy_16"]
        initial = doc.get("step0_logits", doc.get("logits", initial))
        decode = doc.get("decode0_logits", decode)
        if "decode_last_logits" in doc and doc.get("decode_last_step") == len(reference[0])-2:
            later = [doc["decode_last_logits"]]
    return ids, initial, decode, *later


def _compare(reference, trajectory, *, count=16):
    ids, initial, decode, *later = trajectory
    expected, ref_initial, ref_decode, *ref_later = reference
    tokens = ids[:16]
    prefill, first = _errors(ref_initial, initial), _errors(ref_decode, decode)
    extra = {"decode_last": _errors(ref_later[0], later[0])} if later and ref_later else {}
    metrics = (prefill, first, *extra.values())
    finite = all(m["max_abs"] is not None for m in metrics)
    numerical = finite and all(m["max_abs"] <= .01 and m["kl_mbits"] < .1 for m in metrics)
    greedy = len(tokens) == min(16, count) and tokens == expected[:len(tokens)]
    return dict(greedy_16=tokens, greedy_16_ok=greedy and len(tokens) == 16, finite=finite,
                parity_ok=numerical and greedy, **prefill, decode0=first, **extra)


def _profile(ep, enabled, telemetry=False):
    """Trace launch arguments without running. Time an eager replay using preallocated events."""
    driver, calls = ep.driver, []
    launch, gemm = driver.launch, ep._gemm
    has_grid = hasattr(driver, "launch_grid")
    launch_grid = getattr(driver, "launch_grid", None)

    def trace_gemm(matrix, x, y, t, n, k, fp32=False, beta_one=False):
        if not ep.blas_shapes.get((t, n, k, fp32, beta_one)):
            return False
        name = "lt_gemm_logits" if fp32 else ("lt_gemm_beta1" if beta_one else "lt_gemm")
        calls.append((name, (n, k), gemm, (matrix, x, y, t, n, k, fp32, beta_one), 0))
        return True

    def trace_launch_grid(name, grid, block, pointers, dims=(), dynamic_smem=0):
        blocks = grid[0] * (grid[1] if len(grid) > 1 else 1) * (grid[2] if len(grid) > 2 else 1)
        threads = block[0] * (block[1] if len(block) > 1 else 1) * (block[2] if len(block) > 2 else 1)
        calls.append((name, dims, launch_grid, (name, grid, block, pointers, dims, dynamic_smem),
                      (threads, dynamic_smem)))

    try:
        driver.launch = lambda name, blocks, threads, pointers, dims=(): calls.append(
            (name, dims, launch, (name, blocks, threads, pointers, dims), (threads, 0)))
        if has_grid:
            driver.launch_grid = trace_launch_grid
        ep._gemm = trace_gemm
        ep._record()
    finally:
        driver.launch = launch
        if has_grid:
            driver.launch_grid = launch_grid
        ep._gemm = gemm
    result = dict(total_ops=len(calls))
    if enabled or telemetry:
        device = getattr(driver, "device_telemetry", None)
        attributes = getattr(driver, "kernel_attributes", None)
        result["device_telemetry"] = device() if device else {}
        # Lt calls are opaque. Only driver launches have CUfunction handles.
        kernels = {}
        if ep.cfg.moe_experts:
            kernels.update({name: {(threads, 0)} for name, threads in pure_moe.KERNELS.items()})
        for name, _, fn, args, meta in calls:
            if fn is launch or (has_grid and fn is launch_grid):
                kernels.setdefault(name, set()).add(meta)
        result["kernel_attributes"] = {
            name if len(specs) == 1 else f"{name}_{threads}":
                (attributes(name, threads, dyn) if dyn else attributes(name, threads))
                if attributes else dict(block_threads=threads, dynamic_smem_bytes=dyn)
            for name, specs in kernels.items() for threads, dyn in sorted(specs)
        }
        local = [v.get("local_bytes") for v in result["kernel_attributes"].values()]
        result["non_zero_local_bytes"] = None if None in local else sum(n != 0 for n in local)
    if not enabled:
        return result
    with ExitStack() as stack:
        events = [driver.event(stack) for _ in range(len(calls)+1)]
        record = driver.lib.cuEventRecord
        _check(record, events[0], driver.stream)
        for event, (_, _, fn, args, _) in zip(events[1:], calls):
            fn(*args)
            _check(record, event, driver.stream)
        driver.sync()
        by_op = {}
        for (name, dims, _, _, _), start, end in zip(calls, events, events[1:]):
            if "gemv" in name or "gemm" in name or name.startswith("tmma_"):
                name += f"_{dims[0]}x{dims[1]}"
            op = by_op.setdefault(name, dict(calls=0, gpu_ms=0.))
            op["calls"] += 1
            op["gpu_ms"] += driver.elapsed_ms(start, end)
        total = sum(op["gpu_ms"] for op in by_op.values())
        for op in by_op.values():
            op["mean_us"] = 1000*op["gpu_ms"]/op["calls"]
            op["pct_total_op_ms"] = 100*op["gpu_ms"]/total if total else 0.
        result["profile_ops"] = by_op
    return result


def _time(ep, prompts, trajectories, args, *, expert_counts=None):
    d = ep.driver
    positions = list(map(len, prompts))
    tokens = [t[0][0] for t in trajectories]
    if args.ctx is not None:
        # The captured graph reads positions from the slot, so changing the
        # position needs no recapture. KV was zeroed before prompt generation.
        positions = [args.ctx-1]*ep.batch_size
        ep.lengths = positions.copy()
        ep.step(tokens, positions)
    # Overwrite the same valid KV position. No uninitialized gap or advancing
    # context length between samples. Graph construction already ran in _generate.
    for _ in range(args.warmup):
        ep.step(tokens, positions)
    wall = []
    for _ in range(args.iters):
        start = perf_counter_ns()
        ep.step(tokens, positions)
        wall.append((perf_counter_ns()-start)/1e6)
    with ExitStack() as stack:
        events = [d.event(stack) for _ in range(args.iters+1)]
        record = d.lib.cuEventRecord
        _check(record, events[0], d.stream)
        for end in events[1:]:
            d.replay(ep.graph)
            _check(record, end, d.stream)
        d.sync()
        gpu = median(d.elapsed_ms(a, b) for a, b in zip(events, events[1:]))
    profile = _profile(ep, args.profile_ops, args.telemetry)
    if ep.cfg.moe_experts:
        traffic = pure_moe.byte_counts(ep.cfg, ep.vocab, batch=ep.batch_size, positions=positions,
                                       expert_counts=expert_counts)
        profile.update(traffic, moe_b4_mode=ep.moe_b4_mode, moe_regime_mode=getattr(ep, "moe_regime_mode", None))
        size = traffic["total_bytes"]
    else:
        size = _bytes(ep.cfg, ep.vocab)
    gbs = size/1e6/gpu
    if args.ctx is not None:
        profile["ctx"] = args.ctx
    device_roof = profile.get("device_telemetry", {}).get("theoretical_dram_gbs")
    if device_roof:
        profile["pct_roof_device"] = 100*gbs/device_roof
    return dict(graph_gpu_ms_med=gpu, graph_wall_ms_med=median(wall),
                tok_s_gpu=1000*ep.batch_size/gpu, tok_s_gpu_per_seq=1000/gpu,
                achieved_gbs_gpu=gbs, pct_roof_800=100*gbs/ROOF_GBS, bytes_per_step=size,
                roof_gbs=args.roof_gbs, pct_roof=100*gbs/args.roof_gbs, **profile)


def benchmark(engine, args):
    prompts = _prompts(engine, args.prompts_file)
    capacity = max(map(len, prompts)) + args.max_new
    if args.ctx is not None:
        capacity = max(capacity, args.ctx)
    if engine.info.quant == "q4_g64":
        raise ValueError("benchmark requires dense or AWQ weights")
    if args.sweep_awq and not engine._decoder.group_size:
        raise ValueError("--sweep-awq requires an AWQ checkpoint")
    half_awq = engine._decoder.group_size == 128 and not engine._driver.bf16
    modes = [args.awq_mode]
    if args.sweep_awq:
        modes = ["baseline", "fp32_hoist"]
        if half_awq:
            modes.extend(("h2_w", "h2"))

    def episode(batch, fast, mode):
        return engine.episode(max(map(len, prompts)), capacity, batch_size=batch,
                              fast_path=fast, awq_mode=mode, kv_splits=args.kv_splits,
                              moe_b4_mode=args.moe_b4_mode)

    def single(prompt, fast, mode):
        with episode(1, fast, mode) as ep:
            return _generate(ep, [prompt], args.max_new)[0]

    base = _baseline(args.baseline_json, prompts[0], single(prompts[0], False, "baseline"))
    results = []
    for mode in modes:
        refs = {}
        # Include a richer independent trajectory even in a B=1-only run.
        for prompt in prompts:
            if tuple(prompt) not in refs:
                refs[tuple(prompt)] = single(prompt, args.fast, mode)
        for batch in args.batches:
            inputs = [prompts[i % len(prompts)] for i in range(batch)]
            with episode(batch, args.fast, mode) as ep:
                if args.ctx is not None and args.ctx > min(map(len, inputs)):
                    ep.driver.wipe(ep.buf["cache"], 2*ep.cfg.layers*ep.stride*batch)
                trajectory = _generate(ep, inputs, args.max_new)
                checks = [_compare(refs[tuple(p)], t, count=args.max_new) for p, t in zip(inputs, trajectory)]
                effective = ep.awq_mode if ep.fast_path or not ep.cfg.group_size else "baseline"
                row = dict(batch=batch, kernel_profile=ep.kernel_profile, awq_mode=effective,
                           fast=ep.fast_path, vocab_pad=ep.vocab_pad,
                           kv_splits=ep.kv_splits, prompt_ids=inputs[0],
                           attention_splits=ep.attention_splits if ep.dispatch else None,
                           **_compare(base, trajectory[0], count=args.max_new), **_time(ep, inputs, trajectory, args),
                           sequences=checks, torch_in_sys_modules="torch" in sys.modules)
                row["batch_parity_ok"] = all(c["parity_ok"] for c in checks)
                row["parity_ok"] &= row["batch_parity_ok"]
                if batch == 1:
                    row["prompt_greedy"] = [refs[tuple(p)][0][:16] for p in prompts]
                    if args.ctx is not None or ep.cfg.moe_experts:
                        row["prompt_greedy_text"] = [engine.tokenizer.decode(ids) for ids in row["prompt_greedy"]]
                print(json.dumps(row, allow_nan=False), flush=True)
                if args.out_json and not results and all(np.isfinite(x).all() for x in trajectory[0][1:]):
                    row["step0_logits"] = trajectory[0][1].tolist()
                    row["decode0_logits"] = trajectory[0][2].tolist()
                    if args.max_new > 2:
                        row["decode_last_logits"] = trajectory[0][3].tolist()
                        row["decode_last_step"] = args.max_new-2
                results.append(row)
    report = dict(quant=engine.info.quant, vocab=engine.info.vocab_size, results=results,
                  torch_in_sys_modules="torch" in sys.modules)
    if args.telemetry or args.profile_ops:
        report["device_telemetry"] = results[0]["device_telemetry"]
    return report


def main(argv=None):
    assert "torch" not in sys.modules and "mlx" not in sys.modules
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--quant", default="auto",
                        choices=("auto", "bf16", "fp16", "awq", "compressed_tensors", "gptq"))
    parser.add_argument("--ctx", type=int, help="time decode at this KV length after normal prompt parity")
    parser.add_argument("--moe-b4-mode", choices=("auto", "mma", "gemv"), default="auto")
    parser.add_argument("--batches", default="1,4,16", type=lambda s: list(map(int, s.split(","))))
    parser.add_argument("--kernel-profile", choices=pure_decode.PROFILES,
                        help="force a decode profile, otherwise select by device and checkpoint layout")
    parser.add_argument("--attn-splits", type=int, choices=pure_wave48.ATTENTION_SPLITS,
                        help="override Wave 48 attention splits at the requested batch sizes")
    parser.add_argument("--awq-mode", choices=pure_decode.AWQ_MODES,
                        help="FP16 G128 defaults to batched mma on SM80+, otherwise h2_w. Other AWQ uses fp32_hoist")
    parser.add_argument("--sweep-awq", action="store_true")
    parser.add_argument("--fast", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kv-splits", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--baseline-json", type=Path)
    parser.add_argument("--profile-ops", action="store_true")
    parser.add_argument("--telemetry", action="store_true", help="include device and kernel attributes (implied by --profile-ops)")
    parser.add_argument("--roof-gbs", type=float, default=ROOF_GBS, help="bandwidth for pct_roof (GB/s)")
    parser.add_argument("--max-new", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args(argv)
    if args.ctx is not None and args.ctx < 1:
        parser.error("expected a positive --ctx")
    if args.warmup < 0 or min(args.max_new, args.iters) < 1 or set(args.batches).difference(pure_wave48.EXTENDED_BATCHES):
        parser.error(f"expected batches in {pure_wave48.EXTENDED_BATCHES}, positive --max-new and --iters, "
                     "and nonnegative --warmup")
    if not np.isfinite(args.roof_gbs) or args.roof_gbs <= 0:
        parser.error("expected a positive finite --roof-gbs")
    if args.sweep_awq and not args.fast:
        parser.error("--sweep-awq needs the fast projection kernels")
    overrides = dict.fromkeys(args.batches, args.attn_splits) if args.attn_splits else None
    with closing(serve_adapter.create_serve_engine(args.model, quant=args.quant, kernel_profile=args.kernel_profile,
                                                  attn_splits_override=overrides)) as engine:
        report = benchmark(engine, args)
    assert "torch" not in sys.modules and "mlx" not in sys.modules
    if args.out_json:
        args.out_json.write_text(json.dumps(report, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
