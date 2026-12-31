"""Measure graph decode and compare greedy trajectories using one loaded CUDA model.

Run with --out-json reference.json --no-fast --batches 1 to save a reference.
The JSON includes the first prompt's prefill and first decode logits. A plain
object with greedy_16 and optional step0_logits is also accepted as a baseline.
GPU times cover graph replay alone. Wall times include both transfers and sync.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import ctypes as ct
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from selkie.backends.cuda_cute import pure_decode, serve_adapter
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


def _bytes(cfg, vocab):
    # Compulsory matrix bytes, independent of the number of activation tiles.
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
    n = ep.batch_size*ep.vocab
    ep.driver.read(ep.host, ep.buf["logits"], 4*n)
    return np.ctypeslib.as_array((ct.c_float*n).from_address(ep.host)).reshape(ep.batch_size, -1).copy()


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
    return [(row.tolist(), a, b) for row, a, b in zip(np.stack(ids[:count], axis=1), initial, decode)]


def _baseline(path, prompt, reference):
    ids, initial, decode = reference
    if path:
        doc = json.loads(path.read_text())
        if "results" in doc:
            doc = doc["results"][0]
        if doc.get("prompt_ids", prompt) != prompt:
            raise ValueError("baseline prompt differs from benchmark prompt")
        ids = doc["greedy_16"]
        initial = doc.get("step0_logits", doc.get("logits", initial))
        decode = doc.get("decode0_logits", decode)
    return ids, initial, decode


def _compare(reference, trajectory):
    ids, initial, decode = trajectory
    expected, ref_initial, ref_decode = reference
    tokens = ids[:16]
    prefill, first = _errors(ref_initial, initial), _errors(ref_decode, decode)
    finite = prefill["max_abs"] is not None and first["max_abs"] is not None
    return dict(greedy_16=tokens, parity_ok=finite and tokens == expected[:len(tokens)],
                **prefill, decode0=first)


def _profile(ep, enabled):
    """Trace launch arguments without running. Time an eager replay using preallocated events."""
    driver, calls = ep.driver, []
    launch, gemm = driver.launch, ep._gemm

    def trace_gemm(matrix, x, y, t, n, k, fp32=False):
        if not ep.blas_shapes.get((t, n, k, fp32)):
            return False
        name = "lt_gemm_logits" if fp32 else "lt_gemm"
        calls.append((name, (n, k), gemm, (matrix, x, y, t, n, k, fp32)))
        return True

    try:
        driver.launch = lambda name, blocks, threads, pointers, dims=(): calls.append(
            (name, dims, launch, (name, blocks, threads, pointers, dims)))
        ep._gemm = trace_gemm
        ep._record()
    finally:
        driver.launch = launch
        ep._gemm = gemm
    result = dict(total_ops=len(calls))
    if not enabled:
        return result
    with ExitStack() as stack:
        events = [driver.event(stack) for _ in range(len(calls)+1)]
        record = driver.lib.cuEventRecord
        _check(record, events[0], driver.stream)
        for event, (_, _, fn, args) in zip(events[1:], calls):
            fn(*args)
            _check(record, event, driver.stream)
        driver.sync()
        by_op = {}
        for (name, dims, _, _), start, end in zip(calls, events, events[1:]):
            if "gemv" in name or "gemm" in name:
                name += f"_{dims[0]}x{dims[1]}"
            op = by_op.setdefault(name, dict(calls=0, gpu_ms=0.))
            op["calls"] += 1
            op["gpu_ms"] += driver.elapsed_ms(start, end)
        for op in by_op.values():
            op["mean_us"] = 1000*op["gpu_ms"]/op["calls"]
        result["profile_ops"] = by_op
    return result


def _time(ep, prompts, trajectories, args):
    d = ep.driver
    positions = list(map(len, prompts))
    tokens = [t[0][0] for t in trajectories]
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
    size = _bytes(ep.cfg, ep.vocab)
    gbs = size/1e6/gpu
    return dict(graph_gpu_ms_med=gpu, graph_wall_ms_med=median(wall),
                tok_s_gpu=1000*ep.batch_size/gpu, tok_s_gpu_per_seq=1000/gpu,
                achieved_gbs_gpu=gbs, pct_roof_800=100*gbs/ROOF_GBS, bytes_per_step=size,
                **_profile(ep, args.profile_ops))


def benchmark(engine, args):
    prompts = _prompts(engine, args.prompts_file)
    capacity = max(map(len, prompts)) + args.max_new
    if engine.info.quant == "q4_g64":
        raise ValueError("benchmark requires dense or AWQ weights")
    if args.sweep_awq and not engine._decoder.group_size:
        raise ValueError("--sweep-awq requires an AWQ checkpoint")
    half_awq = engine._decoder.group_size == 128 and not engine._driver.bf16
    modes = [args.awq_mode or ("h2_w" if half_awq else None)]
    if args.sweep_awq:
        modes = ["baseline", "fp32_hoist"]
        if half_awq:
            modes.extend(("h2_w", "h2"))

    def episode(batch, fast, mode):
        return engine.episode(max(map(len, prompts)), capacity, batch_size=batch,
                              fast_path=fast, awq_mode=mode, kv_splits=args.kv_splits)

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
                trajectory = _generate(ep, inputs, args.max_new)
                checks = [_compare(refs[tuple(p)], t) for p, t in zip(inputs, trajectory)]
                effective = ep.awq_mode if ep.fast_path or not ep.cfg.group_size else "baseline"
                row = dict(batch=batch, awq_mode=effective, fast=ep.fast_path,
                           kv_splits=ep.kv_splits, prompt_ids=inputs[0],
                           **_compare(base, trajectory[0]), **_time(ep, inputs, trajectory, args),
                           sequences=checks, torch_in_sys_modules="torch" in sys.modules)
                row["batch_parity_ok"] = all(c["parity_ok"] for c in checks)
                row["parity_ok"] &= row["batch_parity_ok"]
                if batch == 1:
                    row["prompt_greedy"] = [refs[tuple(p)][0][:16] for p in prompts]
                print(json.dumps(row, allow_nan=False), flush=True)
                if args.out_json and not results and all(np.isfinite(x).all() for x in trajectory[0][1:]):
                    row["step0_logits"] = trajectory[0][1].tolist()
                    row["decode0_logits"] = trajectory[0][2].tolist()
                results.append(row)
    return dict(quant=engine.info.quant, vocab=engine.info.vocab_size, results=results,
                torch_in_sys_modules="torch" in sys.modules)


def main(argv=None):
    assert "torch" not in sys.modules
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--quant", default="auto", choices=("auto", "bf16", "fp16", "awq"))
    parser.add_argument("--batches", default="1,4,16", type=lambda s: list(map(int, s.split(","))))
    parser.add_argument("--awq-mode", choices=pure_decode.AWQ_MODES,
                        help="defaults to h2_w for FP16 G128 and fp32_hoist for other AWQ layouts")
    parser.add_argument("--sweep-awq", action="store_true")
    parser.add_argument("--fast", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kv-splits", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--baseline-json", type=Path)
    parser.add_argument("--profile-ops", action="store_true")
    parser.add_argument("--max-new", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args(argv)
    if args.warmup < 0 or min(args.max_new, args.iters) < 1 or set(args.batches)-{1, 4, 16}:
        parser.error("expected B=1,4,16, positive --max-new and --iters, and nonnegative --warmup")
    if args.sweep_awq and not args.fast:
        parser.error("--sweep-awq needs the fast projection kernels")
    with closing(serve_adapter.create_serve_engine(args.model, quant=args.quant)) as engine:
        report = benchmark(engine, args)
    assert "torch" not in sys.modules
    if args.out_json:
        args.out_json.write_text(json.dumps(report, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
