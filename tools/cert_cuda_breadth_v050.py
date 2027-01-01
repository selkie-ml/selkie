#!/usr/bin/env python3
"""Run CUDA serving quality checks and time captured lockstep decode.

An external reference follows quality_sanity.build_reference_receipt. The
optional local CoreIR oracle materializes the dequantized checkpoint in host
RAM. Use an external receipt on machines without enough RAM for that copy.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selkie.backends.cuda_cute import pure_batch, serve_adapter
from selkie.backends.cuda_cute.bench_pure_serve import _bytes
from selkie.core_ir import run_graph
from selkie.frontend import lower_hf_config_to_coreir
from selkie.serve import load_hf_model, quality_sanity as quality


class NativeTarget(quality.EngineTarget):
    """Keep a single batch episode alive for the entire greedy trace, including B=1."""
    def __init__(self, engine, config):
        super().__init__(engine, batch_logits_fn=self._next)
        self.snippets = {}
        self.config = config
        self.episode = None

    def _next(self, contexts):
        return self.episode.step([row[-1] for row in contexts], [len(row)-1 for row in contexts], greedy=False)

    def run(self, prompts, limit, *, scores=True):
        if not len(prompts) or not all(len(p) for p in prompts):
            raise ValueError("expected at least one nonempty prompt per batch row")
        length = max(map(len, prompts))
        limit = min(limit, self.info.max_model_len-length)
        if limit <= 0:
            raise ValueError(f"no reply space within max_model_len={self.info.max_model_len}")
        with self.engine.episode(length, length+limit, batch_size=len(prompts)) as ep:
            self.episode = ep
            try:
                # The last prompt token is also scored by a real lockstep step.
                if length > 1:
                    # Single-token rows replay slot zero in the first step.
                    ep.prefill([row[:max(1, len(row)-1)] for row in prompts], greedy=True)
                replies = self._decode(prompts, limit, self.batch_logits_fn, scores)
            finally:
                self.episode = None
        if not scores and len(prompts) == 1 and length < 1024:
            instruct = quality._is_instruct(self.tokenizer, self.config)
            for name, (text, _) in quality._SMOKE.items():
                ids = quality._prompt_ids(self.tokenizer, text, is_instruct=instruct, base_mode=name)
                if list(prompts[0]) == list(ids):
                    self.snippets[name] = replies[0].text[:256]
        return replies


def fp32_reference(engine, config):
    """Independent dequantization and interpreter. Never call the engine for reference logits."""
    with load_hf_model(engine.info.model_path, "cuda_cute", strict_backend=False,
                       tokenizer=engine.tokenizer, max_model_len=engine.info.max_model_len) as loaded:
        weights = loaded.bind_weights(dtype=np.float32)
        hf = loaded.hf_config

    @lru_cache(maxsize=4)
    def graph(length):
        return lower_hf_config_to_coreir(hf, seq=length, mla_absorb=False).expand()

    @lru_cache(maxsize=128)
    def logits(ids):
        result = run_graph(graph(len(ids)), dict(weights, tokens=np.array([ids])), verify=False)
        return result.outputs[0][0, -1, :engine.info.vocab_size].astype(np.float32, copy=True)

    target = quality.CallableLogitsTarget(lambda ids: logits(tuple(ids)), tokenizer=engine.tokenizer,
                                          vocab_size=engine.info.vocab_size, quant=engine.info.quant,
                                          max_model_len=engine.info.max_model_len,
                                          eos_token_ids=engine.info.eos_token_ids)
    try:
        return quality.build_reference_receipt(target, config=config)
    finally:
        logits.cache_clear()
        graph.cache_clear()
        weights.clear()


def benchmark(engine, batch, pos, steps, peak):
    d, c = engine._driver, engine._decoder
    if min(batch, pos, steps) < 1 or pos+steps > engine.info.max_model_len:
        raise ValueError(f"invalid batch or benchmark range for max_model_len={engine.info.max_model_len}")
    vocab = engine.info.vocab_size
    prompts = np.random.default_rng(503).integers(vocab, size=(batch, pos)).tolist()
    # Include resident weights and transient autotuning scratch, excluding
    # other processes and previous episodes. Graph replay uses fixed buffers.
    if hasattr(d, "allocated_bytes"):
        d.peak_allocated_bytes = d.allocated_bytes

    def device_used():
        free, total = d.memory()
        return total-free

    with engine.episode(pos, pos+steps, batch_size=batch) as ep:
        used = device_used()
        tokens = ep.prefill(prompts, greedy=True)
        used = max(used, device_used())
        # Warm up layouts, capture and launch, then overwrite the same slot
        # with the same input on the first timed iteration.
        ep.step(tokens, [pos]*batch)
        used = max(used, device_used())
        start = d.event(ep.owner)
        for i in range(steps):
            tokens = ep.step(tokens, [pos+i]*batch)
        end = d.event(ep.owner)
        ms = d.elapsed_ms(start, end)/steps
        used = max(used, device_used())
    counts = pure_batch.byte_counts if isinstance(c, pure_batch.Decoder) else None
    traffic = []
    for i in range(steps):
        inputs = dict(batch=batch, positions=[pos+i]*batch)
        traffic.append(counts(c, vocab, **inputs)["active_bytes_per_step"] if counts
                       else _bytes(c, vocab, **inputs))
    active = sum(traffic)/steps
    bw = active/(ms*1e6)
    return dict(batch=batch, pos=pos, steps=steps, tok_s=batch*1000/ms, ms_per_step=ms,
                active_bytes_per_step=active, achieved_bw_gbs=bw, peak_bw_pct=100*bw/peak,
                peak_vram_gib=getattr(d, "peak_allocated_bytes", used)/2**30,
                sampled_device_used_gib=used/2**30)


def _batches(value):
    values = [int(v) for v in value.split(",")]
    if min(values) < 1:
        raise argparse.ArgumentTypeError("expected positive batch sizes")
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--out", required=True, type=Path)
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument("--reference-json", type=Path)
    refs.add_argument("--self-fp32-reference", action="store_true")
    parser.add_argument("--batches", type=_batches, default="1,4,16,64")
    parser.add_argument("--pos", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--max-wall-s", type=float, default=quality.QualitySanityConfig().max_wall_s)
    parser.add_argument("--is-instruct", choices=("auto", "true", "false"), default="auto")
    args = parser.parse_args(argv)
    if min(args.pos, args.steps) < 1:
        parser.error("pos and steps must be positive")
    report = dict(schema="selkie.cuda_breadth.v050", model=args.model_label, path=str(args.model_path),
                  reference="external" if args.reference_json else "coreir_fp32" if args.self_fp32_reference
                  else "solo_vs_batched", speed=[], passed=False,
                  bandwidth_basis="estimated compulsory bytes, uniform independent expert selection",
                  vram_basis="peak live CUDA driver allocations for weights, episode and scratch",
                  sampled_device_basis="whole device after allocation, prefill, warmup and timed decode")
    try:
        with closing(serve_adapter.create_serve_engine(
                args.model_path, max_model_len=max(4096, args.pos+args.steps),
                served_model_name=args.model_label)) as engine:
            is_instruct = None if args.is_instruct == "auto" else (args.is_instruct == "true")
            if is_instruct is None and getattr(engine.tokenizer, "chat_template", None):
                try:
                    engine.tokenizer.apply_chat_template([{"role": "user", "content": "hi"}],
                                                         add_generation_prompt=True)
                except Exception:
                    is_instruct = False
            config = quality.QualitySanityConfig(max_wall_s=args.max_wall_s, is_instruct=is_instruct)
            report["device"] = engine._driver.device_telemetry()
            peak = report["device"].get("theoretical_dram_gbs") or 300.
            report.update(peak_bw_gbs=peak, quant=engine.info.quant)
            reference = None
            if args.reference_json:
                reference = json.loads(args.reference_json.read_text())
            elif args.self_fp32_reference:
                reference = fp32_reference(engine, config)
            target = NativeTarget(engine, config)
            print(f"Running quality checks for {args.model_label}", file=sys.stderr, flush=True)
            receipt = quality.run_quality_sanity(target, reference=reference, config=config)
            report.update(quality=receipt, snippets=target.snippets,
                          needle_4k_passed=receipt["summary"]["needle_4k_passed"])
            del reference
            for batch in args.batches:
                print(f"Benchmarking B={batch} at pos={args.pos} for {args.steps} steps",
                      file=sys.stderr, flush=True)
                try:
                    row = benchmark(engine, batch, args.pos, args.steps, peak)
                except Exception as exc:
                    row = dict(batch=batch, error=f"{type(exc).__name__}: {exc}")
                report["speed"].append(row)
        report["passed"] = receipt["release_gate_passed"] and all("error" not in row for row in report["speed"])
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(dict(model=args.model_label, passed=report["passed"], out=str(args.out),
                          error=report.get("error"), failed_checks=report.get("quality", {}).get("failed_checks"),
                          needle_4k=report.get("needle_4k_passed"), snippets=report.get("snippets"),
                          tok_s={r["batch"]: r.get("tok_s") for r in report["speed"]})))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
