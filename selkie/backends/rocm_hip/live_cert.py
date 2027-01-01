"""RAM-resident calibration, numerical checks and fixed-window decode graphs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import traceback
from dataclasses import asdict
from functools import partial
from math import isfinite, prod
from pathlib import Path
from statistics import median

import numpy as np

from selkie.ops import rope_spec_from_node

from . import graph_runner as hip
from .kernels import DEFAULT_MODES as _MODES
from .kernels import (
    add_options,
    benchmark,
    benchmark_variants,
    cascade_splits,
    errors,
    paired_abba,
    unpack_q4_g64,
)
from .numcheck import run_numcheck

_TABLE = Path(__file__).resolve().parents[2] / "tables" / "amd_gfx942_mi300x.json"
_MIB = 1 << 20


def workloads():
    from selkie.models.llama import llama3_8b
    from selkie.models.qwen3 import qwen3_30b_a3b
    from selkie.models.qwen4 import qwen4_35b_a3b, qwen4_mtp

    for label, factory in (
        ("llama3_8b_q4", llama3_8b),
        ("qwen4_mtp", qwen4_mtp),
        ("qwen3_30b_a3b", qwen3_30b_a3b),
        ("qwen4_35b_a3b", qwen4_35b_a3b),
    ):
        for m in (1, 4):
            yield f"{label}_m{m}", factory(codec="q4_g64", max_verify_m=m), 0
    yield "llama3_8b_q4_cascade_p4096", llama3_8b(codec="q4_g64", max_verify_m=4, max_len=4100), 4096


class Decode:
    """Lower a single full verification window with immutable episode inputs.

    Every replay starts at the same prefix. KV and recurrent commits have
    disjoint destinations so that replay never consumes an earlier episode.
    """

    def __init__(self, driver, spec, prefix, variant):
        self.driver, self.spec, self.prefix, self.variant = driver, spec, prefix, variant
        self.q4_layout = 2 if variant == 2 else 1
        self.m, self.d = spec.max_verify_m, spec.d_model
        self.seed = 71
        self.calls: list[partial] = []
        self.weight_bytes = self.compulsory = 0
        self.routes = []
        self.rope_specs: list[dict] = []
        self.delta_commits = []
        self.free_bytes = self.cursor = 0
        self.widths = {out.name: out.shape[-1] for op in spec.ops for out in op.outputs}
        self.weights = {w.name: w for pack in spec.weight_packs for w in pack.weights}
        self.tokens = np.arange(1, self.m + 1, dtype=np.int32)
        self.buffers = {"tokens": driver.upload(self.tokens)}
        if any("features" in op.inputs for op in spec.pre_ops):
            self.buffers["features"] = self.random(self.m * self.d * 4)
        for op in spec.ops:
            self.lower(op)
        self.flag = self.allocate(4)
        driver.fill(self.flag, 4)
        self.native("check_finite", [self.buffers["logits"], self.flag], [self.m * spec.vocab])

    def allocate(self, size):
        # Monotonic suballocation preserves all captured addresses, including
        # small intermediates, without a hipMalloc for every operator.
        aligned = (size + 255) & ~255
        if aligned >= 64 * _MIB:
            return self.driver.alloc(aligned)
        if aligned > self.free_bytes:
            self.free_bytes = 64 * _MIB
            self.cursor = self.driver.alloc(self.free_bytes)
        addr = self.cursor
        self.cursor += aligned
        self.free_bytes -= aligned
        return addr

    def floats(self, count):
        return self.allocate(4 * count)

    def next_seed(self):
        self.seed += 104729
        return self.seed

    def random(self, count, amp=0.25):
        ptr = self.floats(count)
        self.driver.launch("init_float", [ptr], [count, self.next_seed()], [amp])
        return ptr

    def native(self, name, ptrs, dims, params=()):
        self.calls.append(partial(self.driver.launch, name, ptrs, dims, params, self.variant))

    def aux(self, op, count, ptrs, dims, params=()):
        self.calls.append(partial(self.driver.serve_op, op, count, ptrs, dims, params))

    def execute(self):
        for call in self.calls:
            call()

    def quantized(self, name, *, sparse=False, embedding=False):
        shape = self.weights[name].shape
        size, k = prod(shape), shape[-1]
        w = self.allocate(size // 2)
        # The embedding helper always consumes separate half arrays.
        layout = 1 if embedding else self.q4_layout
        s = self.allocate(layout * (size // 32))
        z = 0 if layout == 2 else self.allocate(size // 32)
        self.driver.launch(
            "init_q4_g64_weights",
            [w, s, z],
            [size // k, k, layout, self.next_seed()],
            [0.125 if embedding else 0.16 * k**-0.5],
            self.variant,
        )
        self.weight_bytes += 36 * (size // 64)
        if not sparse:
            self.compulsory += 36 * ((self.m * k if embedding else size) // 64)
        return w, s, z

    def small_weight(self, name, amplitude):
        count = prod(self.weights[name].shape)
        self.compulsory += count * 4
        self.weight_bytes += count * 4
        return self.random(count, amplitude)

    def project(self, name, x, y, rows):
        weight = self.weights[name]
        n, k = weight.shape
        if weight.codec == "q4_g64":
            packed = self.quantized(name)
            self.native("q4_g64_gemm", [x, *packed, y], [rows, n, k, self.q4_layout])
            if name == "lm_head":
                self.head = (x, *packed)
        else:
            w = self.small_weight(name, k**-0.5)
            self.aux("dense", rows * n, [x, w, y], [rows, n, k], [1.0])

    def split(self, source, widths, outputs):
        start = 0
        for width, dest in zip(widths, outputs, strict=True):
            self.aux("split", self.m * width, [source, 0, dest], [width, sum(widths), start])
            start += width

    def attend(self, q, k, v, y, attrs):
        h, kv, d = (attrs[key] for key in ("H", "KV", "HD"))
        p, m = self.prefix, self.m
        splits = cascade_splits(p, self.variant)
        history = []
        for src in (k, v):
            if p:
                span = self.random((p + m) * kv * d)
                self.aux("copy", m * kv * d, [src, 0, span + p * kv * d * 4], [kv * d])
                self.compulsory += p * kv * d * 4
                history.append(span)
            else:
                history.append(src)
        tmp = self.floats(m * h * splits * (d + 2))
        self.native("cascade", [q, *history, tmp, y], [m, h, kv, d, p, splits])

    def sparse_attention(self, inputs, outputs, attrs):
        # At most four tokens and no history. Every visible block is below
        # the index budget, but the index projections and pooled keys are live.
        m, a = self.m, attrs
        if self.prefix or m > a["budget"]:
            raise ValueError("expected short index window")
        paired, keys, values, iq, raw = inputs
        y, k, v, block, tail = outputs
        h, kv, d, r = a["H"], a["KV"], a["HD"], a["index_dim"]
        q = self.floats(m * h * d)
        self.aux("unpair", m * h * d, [paired, 0, q], [d])
        self.aux("pool", m * r, [raw, 0, block], [r, a["block_size"]])
        for src, dst, heads, dim in (
            (q, q, h, d),
            (keys, k, kv, d),
            (iq, iq, a["index_heads"], r),
            (block, block, 1, r),
        ):
            self.native("rmsnorm", [src, 0, dst], [m * heads, dim], [a["eps"]])
            pos = 1 - a["block_size"] if dst == block else 0
            self.native("rope", [dst, dst], [m, heads, dim, a["rope_dim"], pos], [a["theta"]])
        self.aux("copy", m * kv * d, [values, 0, v], [kv * d])
        self.aux("copy", m * r, [raw, 0, tail], [r])
        self.attend(q, k, v, y, a)
        self.aux("gate", m * h * d, [y, paired, y], [d, 2])

    def delta(self, inputs, outputs, a, weights):
        m = self.m
        hv, hk, dv, dk = (a[key] for key in ("H_v", "H_k", "D_v", "D_k"))
        state_size = hv * dv * dk
        state, committed = self.random(state_size, 0.01), self.floats(state_size)
        self.compulsory += 8 * state_size
        y, journal = outputs
        k = journal
        u = k + 4 * m * hk * dk
        gamma = u + 4 * m * hv * dv
        q, v = self.floats(m * hk * dk), self.floats(m * hv * dv)
        self.split(inputs[0], [hk * dk, hk * dk, hv * dv], [q, k, v])
        for buf, factor in ((q, 1 / dk), (k, dk**-0.5)):
            self.native("rmsnorm", [buf, 0, buf], [m * hk, dk], [a["eps"] / dk])
            self.aux("scale", m * hk * dk, [buf, 0, buf], [dk], [factor])
        log_a, bias = (self.small_weight(name, 0.125) for name in weights)
        beta = self.floats(m * hv)
        self.aux("sigmoid", m * hv, [inputs[2], 0, beta], [hv])
        self.aux("decay", m * hv, [inputs[1], log_a, gamma, bias], [hv])
        dims = [m, hv, hk, dv, dk]
        self.native("deltanet_verify", [state, q, k, v, beta, gamma, y, u], dims)
        self.delta_commits.append(([state, k, u, gamma, committed], dims))

    def commit(self, predictions, output):
        self.accepted = self.allocate(4)
        self.aux("accept", 1, [predictions, self.buffers["tokens"], output, self.accepted], [self.m])
        for ptrs, dims in self.delta_commits:
            self.native("deltanet_commit_prefix", [*ptrs, self.accepted], dims)
        slots = {s.name: s for s in self.spec.state_slots}
        for binding in self.spec.commit_bindings:
            slot = slots[binding.slot]
            kind, shape = slot.kind, slot.shape
            if kind == "delta_state":
                continue
            if kind == "kv_linear":
                width, rows, mode = prod(shape[3:]), self.m, 0
            elif kind == "conv_hist":
                width, rows, mode = shape[-1], shape[1], 1
            elif kind == "recurrent":
                width, rows, mode = prod(shape[1:]), 1, 2
            elif kind == "index_blocks":
                width, rows, mode = shape[-1], 1, 3
            elif kind == "index_raw":
                width, rows, mode = shape[-1], shape[1], 4
            elif kind == "sequence_length":
                width, rows, mode = 1, 1, 5
            elif kind == "ngram_hist":
                width, rows, mode = 1, shape[1], 6
            else:
                raise ValueError(kind)
            for key in binding.values or ("tokens",):
                count = rows * width
                dst = self.allocate(count * (8 if mode >= 5 else 4))
                self.aux(
                    "commit",
                    count,
                    [self.buffers[key], self.accepted, dst],
                    [width, rows, mode, self.eos if mode == 6 else self.prefix],
                )

    def lookup(self, weights, y, attrs):
        # The synthetic table is in HBM so the graph never reaches out to host
        # memory. Precompute addresses for this immutable sequence and history.
        rows = []
        history = [attrs["eos"]] * 2
        for token in self.tokens.tolist():
            a, b, c = (
                v * mul
                for v, mul in zip((token, history[-1], history[-2]), attrs["multipliers"], strict=True)
            )
            for i, (prime, offset) in enumerate(zip(attrs["primes"], attrs["offsets"], strict=True)):
                key = a ^ b if i < len(attrs["primes"]) // 2 else a ^ b ^ c
                rows.append(key % prime + offset)
            history.append(token)
        indices = self.driver.upload(np.array(rows, np.int32))
        shard = self.weights[weights[0]].shape
        stride = prod(shard)
        table = self.allocate(len(weights) * stride * 2)
        for i in range(len(weights)):
            self.driver.serve_op("table", stride, [table + 2 * stride * i], [self.next_seed()])
        self.weight_bytes += len(weights) * stride * 2
        self.compulsory += 2 * len(set(rows)) * shard[1]
        self.aux("lookup", self.m * self.d, [table, indices, y], [shard[1]])

    def lower(self, op):
        a, mode, w = dict(op.attrs), op.op.value, op.weights
        m, d = self.m, self.d
        outputs = []
        for out in op.outputs:
            ptr = self.floats(prod(out.shape))
            self.buffers[out.name] = ptr
            outputs.append(ptr)
        args = [self.buffers[name] for name in op.inputs if name in self.buffers]
        x, y = args[0], outputs[0]
        width = self.widths[op.outputs[0].name]
        count = m * width
        if mode == "EmbeddingLookup":
            words, s, z = self.quantized(w[0], embedding=True)
            self.aux("embed", count, [words, s, y, z, x], [d])
        elif mode == "Linear":
            n = self.weights[w[0]].shape[0]
            dst = y if len(outputs) == 1 else self.floats(m * n)
            self.project(w[0], x, dst, m * (width // n if len(outputs) == 1 else 1))
            if len(outputs) > 1:
                self.split(dst, a["segments"], outputs)
        elif mode == "RMSNorm":
            # Synthetic unit gains, including the offset in the four-stream model.
            size = a["group_size"] or a["dim"]
            self.native("rmsnorm", [x, 0, y], [count // size, size], [a["eps"]])
            if len(args) == 2:
                self.aux("gate", count, [y, args[1], y], [width, 1])
        elif mode == "PositionalEncode":
            spec = rope_spec_from_node(op, default_layout="neox")
            q_scale = a.get("q_scale", 1.0)
            if type(q_scale) not in (int, float) or not isfinite(q_scale) or q_scale <= 0:
                raise ValueError("q_scale must be a finite positive number")
            if spec.layout != "neox":
                raise ValueError(f"HIP requires neox RoPE layout, got {spec.layout}")
            dim, kind = spec.head_dim, spec.schedule_kind
            if width % dim or self.widths.get(op.inputs[0], width) != width:
                raise ValueError("HIP RoPE requires matching rows of whole heads")
            if spec.trig_mode != "inline_f32" or spec.attention_factor not in (None, 1.):
                raise ValueError("HIP requires inline RoPE with unit attention_factor")
            if kind == "base":
                route = "rope"
                self.native(route, [x, y], [m, width // dim, dim, spec.rotary_dim, self.prefix], [spec.theta])
            elif kind in ("llama3", "linear"):
                if spec.rotary_dim != dim:
                    raise ValueError(f"HIP {kind} requires full rotary_dim == head_dim")
                if kind == "llama3":
                    factor, low, high, context = spec.schedule_params
                    if not context.is_integer() or context > 2**31 - 1:
                        raise ValueError("HIP llama3 context must fit a positive int32")
                else:
                    if spec.theta < 1.0:
                        raise ValueError("HIP linear RoPE requires theta >= 1")
                    # freq <= 1 makes context * freq / (2*pi) < low, hence smooth == 0.
                    factor, low, high, context = spec.schedule_params[0], 1., 2., 1
                route = "rotary"
                self.aux(route, count, [x, 0, y], [dim, width // dim, self.prefix, int(context)],
                         [spec.theta, factor, low, high])
            else:
                raise ValueError(f"unsupported HIP RoPE schedule {kind!r}")
            if q_scale != 1.0:
                self.aux("scale", count, [y, 0, y], [dim], [float(q_scale)])
            self.rope_specs.append(dict(
                name=op.outputs[0].name, op_id=op.op_id, spec=spec, digest=spec.digest(),
                layout=spec.layout, head_dim=dim, rotary_dim=spec.rotary_dim, theta=spec.theta,
                schedule_kind=kind, schedule_params=spec.schedule_params, q_scale=float(q_scale),
                position=self.prefix, route=route,
            ))
        elif mode == "KVQuantCommit":
            for src, dst in zip(args[:2], outputs, strict=True):
                self.aux("copy", count, [src, 0, dst], [width])
        elif mode == "GQAAttention":
            self.attend(*args[:3], y, a)
        elif mode == "SparseIndexerAttention":
            self.sparse_attention(args[:5], outputs, a)
        elif mode == "CausalConv":
            taps = self.small_weight(w[0], 0.5)
            self.aux("conv", count, [x, taps, y], [width, a["dilation"]])
        elif mode == "GatedDeltaNet":
            self.delta(args, outputs, a, w)
        elif mode == "HyperConnection":
            streams, rank = a["C"], a["rank"]
            if a["mode"] == "init":
                self.aux("tile", count, [x, 0, y], [width, d])
            elif a["mode"] == "inject":
                self.aux("inject", count, [x, args[1], y, args[2]], [width, d])
            else:
                low, high = self.floats(m * rank), self.floats(m * streams * d)
                self.project(w[0], x, low, m)
                self.aux("low", m * rank, [low, 0, low], [rank, streams])
                self.project(w[1], low, high, m)
                self.aux("mix", count, [x, high, y], [d, streams])
                if len(outputs) > 1:
                    self.project(w[2], x, outputs[1], m)
                    self.aux("alpha", m * streams, [outputs[1], 0, outputs[1]], [streams, streams])
        elif mode == "TopKRouter":
            logits = self.floats(m * a["E"])
            self.project(w[0], x, logits, m)
            self.aux("select", m, [logits, *outputs], [m, a["E"], a["K"]])
        elif mode == "GroupedMoE":
            e, top, f = a["E"], a["K"], a["f"]
            gu, down = (self.quantized(name, sparse=True) for name in w)
            active, partials = self.floats(m * top * f), self.floats(m * top * d)
            self.native(
                "moe_q4_g64_decode",
                [*args, *gu, *down, active, partials, y],
                [m, e, top, d, f, self.q4_layout],
            )
            self.routes.append((args[1], top, 3 * d * f // 64 * 36))
        elif mode == "ElementwiseAct":
            act = a["op"]
            if act == "add":
                self.native("vec_add", [*args, y], [count])
            elif self.variant == 2 and act == "swiglu":
                self.native("silu_mul_bf16", [*args, y], [count, 1, 1])
            elif act == "mul":
                self.aux(
                    act, count, [*args, y], [width, self.widths[op.inputs[0]], self.widths[op.inputs[1]]]
                )
            else:
                self.aux(act, count, [x, args[1] if len(args) > 1 else 0, y], [width])
        elif mode == "RowReduce":
            k = self.widths[op.inputs[0]] // width
            self.aux("dot", count, [*args, y], [m, width, k], [k**-0.5])
        elif mode == "StochasticSelect":
            if self.variant == 2:
                tmp = self.allocate(12 * m * ((self.spec.vocab + 1023) // 1024))
                self.native("argmax_advance", [x, y, 0, 0, 0, tmp], [m, self.spec.vocab])
            else:
                self.aux("select", m, [x, y, 0], [m, self.spec.vocab, 1])
        elif mode == "TreeVerifyCommit":
            self.commit(x, y)
        elif "primes" in a:
            self.eos = a["eos"]
            self.lookup(w, y, a)
        else:
            raise ValueError(mode)

    def parity(self, eager):
        """Compare every graph logit to eager HIP and 64 head rows to FP64."""
        driver = self.driver
        x, words, scales, zeros = self.head
        n, d = 64, self.d
        got = driver.download(self.buffers["logits"], eager.shape)
        packed = driver.download(words, (n, d // 8), np.uint32)
        if self.q4_layout == 2:
            pairs = driver.download(scales, (n, d // 64, 2), np.float16)
            s, z = pairs[..., 0], pairs[..., 1]
        else:
            s = driver.download(scales, (n, d // 64), np.float16)
            z = driver.download(zeros, (n, d // 64), np.float16)
        w = unpack_q4_g64(packed, s, z).astype(np.float64)
        expected = driver.download(x, (self.m, d)).astype(np.float64) @ w.T
        ids = driver.download(self.buffers["output_ids"], self.m, np.int32)
        greedy = got.argmax(-1)
        length = 1
        while length < self.m and self.tokens[length] == greedy[length - 1]:
            length += 1
        greedy[length:] = -1
        accepted = int(driver.download(self.accepted, 1, np.int32)[0])
        return {
            "all_logits_vs_eager": errors(got, eager.astype(np.float64)),
            "head_64_vs_fp64": errors(got[:, :n], expected),
            "accepted": accepted,
            "greedy_match": bool(accepted == length and np.array_equal(ids, greedy)),
            "nonzero": bool(np.any(got)),
        }

    def bytes_per_round(self):
        # Count each physically distinct expert matrix once across the window.
        total = self.compulsory
        for ptr, top, nbytes in self.routes:
            ids = self.driver.download(ptr, self.m * top, np.int32)
            total += len(np.unique(ids)) * nbytes
        return total


def _serve_arm(name, plan, eager, samples, rounds, ceiling):
    d, spec = plan.driver, plan.spec
    ms = median(samples)
    parity = plan.parity(eager)
    compulsory = plan.bytes_per_round()
    bandwidth = compulsory / (ms * 1e6)
    # Audit intermediate activations after timing. The sticky logits flag
    # also covers every individual replay in the event interval.
    for op in spec.ops:
        for out in op.outputs:
            if out.dtype in ("bf16", "f32"):
                d.launch("check_finite", [plan.buffers[out.name], plan.flag], [prod(out.shape)])
    nonfinite = int(d.download(plan.flag, 1, np.uint32)[0])
    return {
        "name": name,
        "ok": not nonfinite
        and parity["all_logits_vs_eager"]["passed"]
        and parity["head_64_vs_fp64"]["passed"]
        and parity["greedy_match"]
        and parity["nonzero"],
        "variant": plan.variant,
        "layers": len(spec.visits),
        "prefix": plan.prefix,
        "rows": plan.m,
        "rounds": rounds,
        "ms_per_round": ms,
        "samples_ms": samples,
        "ms_per_tok": ms / plan.m,
        "tok_s": 1000 * plan.m / ms,
        "accepted_tok_s": 1000 * parity["accepted"] / ms,
        "compulsory_bytes": compulsory,
        "resident_weight_bytes": plan.weight_bytes,
        "gb_s": bandwidth,
        "hbm_read_gbs": ceiling,
        "hbm_ceiling_pct": 100 * bandwidth / ceiling,
        "nonfinite_count": nonfinite,
        "parity": parity,
    }


def _serve_one(name, spec, prefix, variants, ceiling):
    if len(variants) > 1 and name.startswith("qwen4_35b_a3b"):
        # Each single-arm call verifies the wipe and releases its driver before the next allocation.
        arms = [_serve_resident(name, spec, prefix, (variant,), ceiling) for variant in variants]
        return {
            "name": name,
            "ok": all(arm["ok"] for arm in arms),
            "arms": arms,
            "paired_mode": "sequential_vram_guard",
            "ratio_a_over_b": arms[0]["ms_per_round"] / arms[1]["ms_per_round"],
        }
    return _serve_resident(name, spec, prefix, variants, ceiling)


def _serve_resident(name, spec, prefix, variants, ceiling):
    # Identical seeds, independent state and outputs, one timed stream.
    with hip.LiveHipGraphDriver() as d:
        plans, references, graphs = [], [], []
        for variant in variants:
            plan = Decode(d, spec, prefix, variant)
            plan.execute()
            eager = d.download(plan.buffers["logits"], (plan.m, spec.vocab))
            d.fill(plan.buffers["logits"], eager.nbytes, 255)
            plans.append(plan)
            references.append(eager)
            graphs.append(d.capture(plan.execute))
        if len(variants) == 1:
            graph = graphs[0]
            graph.replay(3)
            d.sync()
            timings = [[d.time_ms(lambda: graph.replay(10), 1) / 10 for _ in range(10)]]
            rounds = graph.launches - 3
        else:
            samples = paired_abba(d, *(g.replay for g in graphs))
            timings = [samples[:, cols].mean(axis=1).tolist() for cols in ((0, 3), (1, 2))]
            rounds = len(samples) * 2 * 10
        arms = [
            _serve_arm(name, plan, eager, times, rounds, ceiling)
            for plan, eager, times in zip(plans, references, timings, strict=True)
        ]
        for graph in graphs:
            graph.close()
        # Single sticky flag for the entire residency, including alignment gaps.
        spans = tuple(d.allocations.items())
        flag = d.alloc(4)
        d.fill(flag, 4)
        for ptr, nbytes in spans:
            d.fill(ptr, nbytes)
            for start in range(0, nbytes, 1 << 30):
                d.launch("verify_zero_u64", [ptr + start, flag], [min(nbytes - start, 1 << 30)])
        dirty = int(d.download(flag, 1, np.uint32)[0])
    for arm in arms:
        arm.update(
            ok=arm["ok"] and not dirty and d.residency_detached and d.captures == len(variants),
            recaptures=d.captures - len(variants),
            leaked_bytes=d.leaked_bytes,
            residency_detached=d.residency_detached,
            verify_zero_u64=dirty,
        )
    if len(arms) == 1:
        return arms[0]
    return {
        "name": name,
        "ok": all(arm["ok"] for arm in arms),
        "arms": arms,
        "abba_ms": samples.tolist(),
        "ratio_a_over_b": float(np.median(np.divide(*timings))),
    }


def _ceilings():
    """Time warm 4096-square vendor GEMMs in isolated hipBLASLt clients."""
    from shutil import which

    bench = which("hipblaslt-bench") or "/opt/rocm/bin/hipblaslt-bench"
    size = 4096

    def sample(inputs, output, compute):
        cmd = [
            bench, "-m", str(size), "-n", str(size), "-k", str(size),
            "--transA", "T", "--transB", "N", "--a_type", inputs, "--b_type", inputs,
            "--c_type", output, "--d_type", output, "--compute_type", compute,
            "--cold_iters", "4", "--iters", "10",
        ]
        rows = subprocess.check_output(cmd, text=True).splitlines()
        # The positions of throughput and timing columns vary by client version.
        for header, row in zip(rows, rows[1:]):
            fields = [s.strip() for s in header.split(",")]
            if "us" in fields and "hipblaslt-Gflops" in fields:
                us = float(row.split(",")[fields.index("us")])
                if isfinite(us) and us > 0:
                    return us / 1000
        raise ValueError("hipblaslt-bench returned no positive GEMM time")

    rates = {}
    for name, inputs, output, compute in (
        ("bfloat16", "bf16_r", "bf16_r", "f32_r"),
        ("float16", "f16_r", "f16_r", "f32_r"),
        ("float8_e4m3fnuz", "f8_fnuz_r", "f16_r", "f32_r"),
        ("float8_e5m2fnuz", "bf8_fnuz_r", "f16_r", "f32_r"),
        ("int8", "i8_r", "i32_r", "i32_r"),
        ("float32", "f32_r", "f32_r", "f32_r"),
    ):
        try:
            ms = median(sample(inputs, output, compute) for _ in range(7))
            rates[name] = {"status": "ok", "ms": ms, "tops": 2 * size**3 / (1e9 * ms)}
        except (OSError, subprocess.CalledProcessError, ValueError, IndexError) as error:
            rates[name] = {"status": "error", "error": f"{type(error).__name__}: {error}"}
    return rates


def _cold_reference():
    # Keep vendor calibration and its subprocesses outside the native graph process.
    child = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "from selkie.backends.rocm_hip.live_cert import _ceilings; "
                "import json; print(json.dumps(_ceilings(), allow_nan=False))"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return json.loads(child.stdout.splitlines()[-1])


def _save(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _update_table(data, path):
    table = json.loads(_TABLE.read_text())
    row = table["profiles"]["mi300x_gfx942"]
    # The original 512 MiB stage cannot refresh the separately measured large
    # vectors and cache working sets. Keep their source and values together.
    separate = table["calibration"].get("measurements_comp_bench", {})
    row.update({key: data[key] for key in row if key in data and key not in separate})
    row.update(
        cores=data["device"]["multiProcessorCount"], ram_gib=data["device"]["totalGlobalMem"] / 2**30
    )
    rates = data["reference"]
    keys = {
        "s8": "int8",
        "bf16": "bfloat16",
        "fp16": "float16",
        "fp8_e4m3": "float8_e4m3fnuz",
        "fp8_e5m2": "float8_e5m2fnuz",
    }
    for tag, dtype in keys.items():
        key = tag + "_" + "x".join(map(str, table["mma_shapes"][tag]))
        row["matrix_tops"][key] = rates[dtype].get("tops")
    row["alu_f32_tops"] = rates["float32"].get("tops")
    row["status"] = "calibrated" if all("tops" in r for r in rates.values()) else "partial"
    table["calibration"].update(status=row["status"], measurements=data)
    _save(path, table)


def _failure():
    return {"ok": False, "exit_code": 4, "error": traceback.format_exc()}


def _run(mode, args, report):
    out = args.out_dir
    save = partial(_save, out / (mode + ".json"))
    if mode == "stage1":
        data = hip.calibrate()
        save(data)
        try:
            data["reference"] = _cold_reference()
        except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
            data.update(_failure())
            return data
        save(data)
        if data["ok"]:
            _update_table(data, args.write_table or out / _TABLE.name)
        return data
    if mode == "kernels":
        return benchmark(variant=args.variant, abba=args.abba, abba_pair=args.abba_pair)
    if mode == "real-models":
        from .real_model import run_real_models

        return run_real_models(args.models, args.codecs, args.variant)
    if mode == "pass4-cert":
        from .real_model import run_pass4_cert

        return run_pass4_cert(lm_head_bf16=args.lm_head_bf16, include_8k1k=args.include_8k1k,
                              w71_reference=args.w71_reference)
    if mode == "numcheck":
        return run_numcheck(variant=args.variant)
    if mode == "graph-soak":
        return hip.soak()
    if mode == "serve":
        variants = benchmark_variants(args.variant, args.abba, args.abba_pair)
        calibration = report.get("stage1") or hip.calibrate(read_only=True)
        if not calibration["ok"]:
            return {"ok": False, "calibration": calibration}
        result = {
            "ok": False,
            "workloads": [],
            "variants": variants,
            "scope": "Fixed synthetic inputs and immutable prefixes. "
            "FP32 activations, unit normalization gains, full Q4 projections and experts. "
            "Rates use all candidate rows. Compulsory traffic counts unique active weights, "
            "prefix reads and recurrent state input/output.",
        }
        for name, spec, prefix in workloads():
            try:
                row = _serve_one(name, spec, prefix, variants, calibration["dram_read_gbs"])
            except Exception:  # noqa: BLE001 - persist the failing workload and finish the suite
                row = dict(name=name, **_failure())
            result["workloads"].append(row)
            save(result)
        result["ok"] = all(r["ok"] for r in result["workloads"])
        return result
    from .counter_capture import run_rocprof_capture

    bench = hip.build("rocm_prof_bench")
    captures = {}
    targets = ("bf16_gemm", "fp8_gemm", "i8_gemm", "q4_m1", "q4_m4", "cascade", "deltanet", "moe")
    if args.variant == 2:
        from .kernels import PASS4_TARGETS, PASS5_TARGETS

        targets += ("bf16_gemv_m1", "bf16_gemv_m4", "cascade_prefetch", *PASS4_TARGETS, *PASS5_TARGETS[2:])
    for name in targets:
        try:
            records = run_rocprof_capture(bench, name, out / name, variant=args.variant)
            captures[name] = {"ok": bool(records), "records": [asdict(r) for r in records]}
        except Exception:  # noqa: BLE001 - retain independent counter results
            captures[name] = _failure()
        save({"ok": False, "variant": args.variant, "captures": captures})
    return {"ok": all(r["ok"] for r in captures.values()), "variant": args.variant, "captures": captures}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--write-table", type=Path)
    args = parser.parse_args(argv)
    report = {}
    code = 0
    for mode in _MODES if args.mode == "all" else (args.mode,):
        try:
            data = _run(mode, args, report)
            data["verdict"] = data.get("verdict", "✓" if data["ok"] else "✗")
            _save(args.out_dir / (mode + ".json"), data)
        except Exception:  # noqa: BLE001 - CLI error boundary always writes a traceback
            data = dict(verdict="✗", **_failure())
            _save(args.out_dir / (mode + ".json"), data)
        report[mode] = data
        code = max(code, data.get("exit_code", int(not data["ok"])))
        print(mode, data["verdict"], data.get("error") or "", flush=True)
        if args.mode == "all":
            _save(
                args.out_dir / "all.json",
                {"ok": not code and len(report) == len(_MODES), "exit_code": code, "results": report},
            )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
