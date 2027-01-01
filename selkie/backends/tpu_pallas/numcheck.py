"""Numerical checks for TPU Pallas kernels and training pullbacks."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Callable

import numpy as np

from selkie.numcheck.bank import ALL_LANES, lane_values, make_two_pass_inputs, project_interior
from selkie.numcheck.budget import BudgetGovernor, TIER_BUDGETS
from selkie.numcheck.oracle import compare_tensors
from selkie.numcheck.registry import NumcheckRegistry, default_registry
from selkie.numcheck.report import dumps, format_report, json_safe, resolve_exit_code
from selkie.numcheck.runner import run_suite
from selkie.numcheck.types import AtomicPolicy, CaseSpec, CheckRecord, ExitCode, NumcheckReport, Tier

from . import _require_platform


@dataclass(frozen=True)
class _Case:
    inputs: dict
    inactive: dict
    candidate: Callable
    reference: Callable
    probes: Callable | None = None
    atol: float = 1e-4


# Inference fixtures


def _inference_case(name, arch, interpret, seed, lanes, variant):
    from .emit import emit

    rng = np.random.default_rng(seed)
    bind = partial(emit, arch=arch, interpret=interpret)

    def bank(shape, scale):
        # Keep normal controls even when shrinking to a subnormal lane.
        return (lane_values(seed, shape, (0, 1, 2, *lanes)) * scale).astype(np.float32)

    if name == "tpu_guarded_dma":
        return _dma_case(arch, interpret, bank)
    kernel = bind(name.removeprefix("tpu_"))
    if name == "tpu_w8a8_dense":
        return _dense_case(kernel, rng, bank, variant)
    if name == "tpu_flash_attn_fp8_kv":
        return _flash_case(kernel, rng, bank)
    if name == "tpu_shortlist_w8a8":
        return _shortlist_case(kernel, rng, bank)
    if name == "tpu_ragged_gmm_moe":
        return _expert_case(kernel, arch, rng, bank, variant)
    if name == "tpu_chunked_gated_deltanet":
        return _delta_case(kernel, bind, rng, bank)
    if name == "tpu_sparse_indexer_attn":
        return _index_case(kernel, bind, rng, bank)
    raise ValueError(f"unknown inference case {name}")


def _inference_probe(name, actual, expected, *, atol=0., **controls):
    a, b = np.asarray(actual), np.asarray(expected)
    result = compare_tensors(a, b, atol=atol, bit_exact=not atol)
    passed = result["passed"] and all(controls.values())
    record = CheckRecord(name, float(not passed), 0., bool(passed), result["max_abs"],
                         "atol" if atol else "byte_exact", tuple(controls.items()))
    return record, a, b


def _dense_case(kernel, rng, bank, variant):
    split = variant == "split_k"
    k = 1061 if split else 1031
    codes = np.rint(bank((k,), 32)).clip(-128, 127).astype(np.int8)
    weights = rng.integers(-128, 128, (131, k), np.int8)
    codes[0] = weights[0] = -128
    codes[0, -1] = weights[0, -1] = -127
    inputs = dict(x=codes, weight=weights, padding=np.ones((1, k), np.float32))

    def candidate(a):
        import jax.numpy as jnp
        # Floating host poison has no portable cast to int8. Drive the
        # physical padded tile with alternating extrema on replay.
        pad = jnp.where(jnp.isfinite(a["padding"]), a["padding"],
                        jnp.where(jnp.arange(k) % 2, -128, 127))
        x = jnp.concatenate((a["x"], pad.astype(jnp.int8)))
        out = kernel(x, a["weight"], tile_m=8, split_k=2 if split else 1)
        return dict(acc=out[:-1])

    def reference(a):
        return dict(acc=a["x"].astype(np.int32) @ a["weight"].astype(np.int32).T)

    def probes(op, a, got, ref, tier, checks):
        if "metamorphic" in checks:
            x = a["x"].copy()
            x[:, -1] = 0
            diff = got["acc"] - op(dict(a, x=x))["acc"]
            tail = a["x"][:, -1:].astype(np.int32) * a["weight"][:, -1]
            high = int(got["acc"][0, 0])
            yield _inference_probe("prime_k_tail", diff, tail, odd_above_fp32=high > 2**24 and high % 2 == 1)

    return _Case(inputs, dict(padding=True), candidate, reference, probes)


def _masked_attention(q, k, v, mask):
    repeat = q.shape[2] // k.shape[2]
    k, v = (np.repeat(x.astype(np.float64), repeat, axis=2) for x in (k, v))
    scores = np.einsum("bmhd,bshd->bmhs", q, k) / np.sqrt(q.shape[-1])
    scores = np.where(mask[:, :, None], scores, -np.inf)
    peak = scores.max(axis=-1, keepdims=True)
    p = np.exp(scores - np.where(np.isfinite(peak), peak, 0.))
    p /= np.maximum(p.sum(axis=-1, keepdims=True), 1.)
    return np.einsum("bmhs,bshd->bmhd", p, v).astype(np.float32)


def _flash_case(kernel, rng, bank):
    from ...numeric import bf16_fence_np, swar_e4m3fn_pack, swar_e4m3fn_unpack

    q = bank((2, 128), .25)[None]
    m, s = q.shape[1], 263
    k, v = (rng.normal(0, .25, (1, s, 1, 128)).astype(np.float32) for _ in range(2))
    age = s - m + np.arange(m)[:, None] - np.arange(s)
    visible = (age >= 0) & (age < 17) & (age % 3 != 2)
    visible[0] = False
    inputs = dict(q=q, k=k, v=v, mask=visible[None],
                  keys=swar_e4m3fn_pack(k * 16), values=swar_e4m3fn_pack(v * 32))
    unused = ~visible.any(0)[None, :, None, None]

    def candidate(a):
        import jax.numpy as jnp
        bf = kernel(a["q"], a["k"].astype(jnp.bfloat16), a["v"].astype(jnp.bfloat16), a["mask"])
        # The bank poisons float storage. Materialize the corresponding
        # E4M3FN NaN bytes in the very same invocation as the BF16 replay.
        keys = jnp.where(jnp.isfinite(a["k"]), a["keys"], jnp.uint8(0x7f))
        values = jnp.where(jnp.isfinite(a["v"]), a["values"], jnp.uint8(0xff))
        fp = kernel(a["q"], keys, values, a["mask"])
        return dict(bf16=bf, fp8=fp)

    def reference(a):
        bf = _masked_attention(a["q"], bf16_fence_np(a["k"]), bf16_fence_np(a["v"]), a["mask"])
        fp = _masked_attention(a["q"], swar_e4m3fn_unpack(a["keys"]) / 16,
                               swar_e4m3fn_unpack(a["values"]) / 32, a["mask"])
        return dict(bf16=bf, fp8=fp)

    def probes(op, a, got, ref, tier, checks):
        if "metamorphic" not in checks:
            return
        changed = {key: value.copy() for key, value in a.items()}
        pos = s - m + 2
        changed["v"][:, pos] += 2
        changed["values"][:, pos] = swar_e4m3fn_pack(changed["v"][:, pos] * 32)
        future = op(changed)
        poisoned = op(dict(a, **{key: np.where(unused, np.uint8(127), a[key])
                                 for key in ("keys", "values")}))
        yield _inference_probe("masked_fp8_nan", poisoned["fp8"], got["fp8"])
        for key in ("bf16", "fp8"):
            live = np.asarray(future[key])[:, 2]
            control = np.isfinite(live).all() and not np.array_equal(live, got[key][:, 2])
            yield _inference_probe(f"causality_{key}", future[key][:, :2], got[key][:, :2],
                                   positive_control=bool(control), empty_row=not np.any(got[key][:, 0]))

    return _Case(inputs, dict(k=unused, v=unused), candidate, reference, probes)


def _shortlist_case(kernel, rng, bank):
    from ...numeric import bf16_fence_np
    from ...numpy_ref import quantize_int8

    # Keep the host bucket wide for the bank's INT64_MAX pad sentinel.
    ids = np.full(64, -1, np.int64)
    ids[:7] = [7, 3, 7, -1, 17, 5, 9]
    inputs = dict(x=bank((128,), .25), codes=rng.integers(-128, 128, (17, 128), np.int8),
                  scales=rng.uniform(.001, .004, 17).astype(np.float32),
                  ids=ids, count=np.array(6, np.int32))

    def candidate(a):
        import jax.numpy as jnp
        scores, ordered = kernel(a["x"], a["codes"], a["scales"], a["ids"].astype(jnp.int32),
                                 count=a["count"], return_bucket=True)
        invalid = jnp.isneginf(scores)
        return dict(scores=jnp.where(invalid, 0., scores), invalid=invalid, ids=ordered)

    def reference(a):
        ids = a["ids"]
        valid = (np.arange(len(ids)) < a["count"]) & (ids >= 0) & (ids < len(a["codes"]))
        q, scale = quantize_int8(a["x"])
        scores = np.zeros((len(q), len(ids)), np.float32)
        acc = q.astype(np.int32) @ a["codes"][ids[valid]].astype(np.int32).T
        scores[:, valid] = bf16_fence_np(acc.astype(np.float32) * (scale[:, None] * a["scales"][ids[valid]]))
        return dict(scores=scores, invalid=np.broadcast_to(~valid, scores.shape),
                    ids=np.where(valid, ids, -1).astype(np.int32))

    def probes(op, a, got, ref, tier, checks):
        if "metamorphic" in checks:
            # Invalid lanes gather at address zero before masking. Perturb
            # both the integer panel and its scale at that address.
            codes, scales = a["codes"].copy(), a["scales"].copy()
            codes[0], scales[0] = -128, np.nan
            changed = op(dict(a, codes=codes, scales=scales))
            yield _inference_probe("row_zero_poison", changed["scores"], got["scores"])
            for count in (0, 7):
                updated = dict(a, count=np.array(count, np.int32))
                actual, expected = op(updated), reference(updated)
                for key in expected:
                    yield _inference_probe(f"dynamic_count_{count}_{key}", actual[key], expected[key],
                                           atol=1e-4 if key == "scores" else 0.)

    inactive = dict(scales=np.arange(17) == 0, ids=np.arange(64) >= inputs["count"])
    return _Case(inputs, inactive, candidate, reference, probes)


def _expert_case(kernel, arch, rng, bank, variant):
    from ...numeric import bf16_fence_np as bf
    from ...numpy_ref import _weight, quantize_int8
    from ...pack import pack_q4_g64
    from .kernels.ragged_gmm_moe import pack_moe_weights_tpu

    x = np.pad(bf(np.clip(bank((256,), .5), -2, 2)), ((0, 1), (0, 0)))
    ids = np.resize(np.array([[0, 2], [3, 0], [2, 3]], np.int32), (len(x), 2))
    mix = rng.uniform(.1, .9, ids.shape).astype(np.float32)
    mix /= mix.sum(1, keepdims=True)
    inputs = dict(x=x, ids=ids, mix=mix)
    packed = variant == "default"
    codec = "nvfp4" if "nvfp4" in variant else "q4_g64"
    mode = "w4a8" if variant.endswith("w4a8") else "w4a16"
    if packed:
        gu = pack_q4_g64(rng.normal(0, .04, (4, 256, 256)).astype(np.float32))
        down = pack_q4_g64(rng.normal(0, .05, (4, 256, 128)).astype(np.float32))
        panels = pack_moe_weights_tpu(gu, down, arch=arch)
        inputs["panels"] = panels.fused_panels
        layout = replace(panels, fused_panels=None)
        decoded, output = bf(_weight(gu, codec)), bf(_weight(down, codec))
    else:
        if codec == "nvfp4":
            weights = (rng.integers(0, 2**32, (4, 17, 32), np.uint32),
                       rng.integers(36, 72, (4, 17, 16), np.uint8),
                       rng.uniform(20, 42, 4).astype(np.float32))
        else:
            weights = pack_q4_g64(rng.normal(0, .045, (4, 17, 256)).astype(np.float32))
        inputs["words"], inputs["scales"], inputs["extra"] = weights
        decoded = _weight(weights, codec)
        if mode == "w4a16":
            decoded = bf(decoded)

    def candidate(a):
        w = replace(layout, fused_panels=a["panels"]) if packed else (a["words"], a["scales"], a["extra"])
        values = kernel(a["x"], w, a["ids"], a["mix"], codec=codec, mode=mode)
        return dict(y=values[:-1])

    def reference(a):
        rows, ids, mix = (a[key][:-1] for key in ("x", "ids", "mix"))
        if mode == "w4a8":
            codes, sx = quantize_int8(rows)
            rows = codes * sx[:, None]
        values = np.einsum("md,mrnd->mrn", rows, decoded[ids])
        if packed:
            gate, up = np.split(values, 2, axis=-1)
            hidden = bf(gate * up / (1 + np.exp(-gate)))
            values = np.einsum("mrf,mrdf->mrd", hidden, output[ids])
        return dict(y=np.einsum("mr,mrn->mn", mix, values))

    def probes(op, a, got, ref, tier, checks):
        if "metamorphic" in checks:
            ids = a["ids"].copy()
            ids[0, 0] = 1  # Activate an empty expert for only one token.
            changed = op(dict(a, ids=ids))["y"]
            live = np.isfinite(changed[0]).all() and not np.array_equal(changed[0], got["y"][0])
            yield _inference_probe("routing_isolation", changed[1:], got["y"][1:], positive_control=bool(live))

    return _Case(inputs, dict(x=np.arange(len(x))[:, None] == len(x)-1),
                 candidate, reference, probes, atol=.01 if packed else 1e-4)


def _delta_case(kernel, bind, rng, bank):
    parents = (-1, 0, 0, 2)
    verify, commit = (bind(name, parents=parents) for name in ("verify_delta", "commit_delta"))
    q = np.resize(bank((1, 16), .2), (1, 67, 1, 16))
    inputs = dict(state=rng.normal(0, .25, (1, 2, 12, 16)).astype(np.float32), q=q,
                  k=rng.normal(0, .15, q.shape).astype(np.float32),
                  v=rng.normal(0, .3, (1, 67, 2, 12)).astype(np.float32),
                  decay=rng.uniform(-.2, 0, (1, 67, 2)).astype(np.float32),
                  beta=rng.uniform(.15, .8, (1, 67, 2)).astype(np.float32),
                  path=np.array([[0, 2, 3, -1]], np.int32), rejected=np.zeros((1, 2, 12), np.float32))

    def candidate(a):
        args = tuple(a[key] for key in ("q", "k", "v", "decay", "beta"))
        y, final = kernel(a["state"], *args)
        _, only = kernel(a["state"], *args, final_state_only=True)
        tree, (k, u, gamma) = verify(a["state"], *(x[:, :4] for x in args))
        journal = k, u.at[:, 1].add(a["rejected"]), gamma
        committed = commit(a["state"], journal, a["path"])
        return dict(y=y, final=final, only=only, tree=tree, committed=committed)

    def reference(a):
        def recurrence(links):
            states = {-1: a["state"].astype(np.float64)}
            outputs = []
            for i, parent in enumerate(links):
                prior = states[parent] * np.exp(a["decay"][:, i, :, None, None].astype(np.float64))
                key = a["k"][:, i, :, :, None]
                u = a["beta"][:, i, :, None] * (a["v"][:, i] - (prior @ key)[..., 0])
                states[i] = prior + u[..., None] * key.swapaxes(-1, -2)
                outputs.append((states[i] @ a["q"][:, i, :, :, None])[..., 0])
            return np.stack(outputs, 1).astype(np.float32), states[i].astype(np.float32)

        y, final = recurrence(range(-1, 66))
        tree, committed = recurrence(parents)
        return dict(y=y, final=final, only=final, tree=tree, committed=committed)

    def probes(op, a, got, ref, tier, checks):
        if "metamorphic" in checks:
            yield _inference_probe("final_state_only", got["only"], got["final"], atol=1e-4)
            changed = op(dict(a, rejected=np.full_like(a["rejected"], np.nan)))
            yield _inference_probe("rejected_branch", changed["committed"], got["committed"])

    return _Case(inputs, dict(rejected=True), candidate, reference, probes)


def _index_case(kernel, bind, rng, bank):
    from ...numeric import bf16_fence_np
    from ...numpy_ref import ref_sparse_indexer_indices

    score = bind("sparse_indexer_scores")
    qg = bank((1, 512), .25)[None]
    lengths = np.full(qg.shape[:2], 23, np.int32)
    lengths[0, :2] = [7, 16]
    iq = np.ones((*lengths.shape, 4, 128), np.float32)
    iq[:, 1] = 0  # Four tied blocks compete for two slots.
    ik = np.broadcast_to(np.arange(1, 6, dtype=np.float32)[None, :, None], (1, 5, 128)).copy()
    k, v = (rng.normal(0, .3, (1, 23, 1, 256)).astype(np.float32) for _ in range(2))
    inputs = dict(qg=qg, iq=iq, ik=ik, lengths=lengths, k=k, v=v, dense_k=k.copy(), dense_v=v.copy())
    # Tied scores keep blocks 0,1. Increasing scores keep 4,3 plus the partial tail.
    unused = np.isin(np.arange(23), np.arange(8, 12))[None, :, None, None]

    def candidate(a):
        import jax.numpy as jnp
        args = a["iq"], a["ik"].astype(jnp.bfloat16), a["lengths"]
        raw = score(*args)
        out = dict(scores=jnp.where(jnp.isneginf(raw), 0., raw), incomplete=jnp.isneginf(raw))
        for prefix, budget in (("", 8), ("dense_", 24)):
            kv = (a[prefix + key].astype(jnp.bfloat16) for key in ("k", "v"))
            out[prefix + "y"], out[prefix + "ids"] = kernel(a["qg"], *kv, *args, budget=budget)
        return out

    def reference(a):
        dots = np.einsum("bmhd,bsd->bmhs", a["iq"], bf16_fence_np(a["ik"]))
        scores = np.maximum(dots, 0.).sum(2) * np.float32(128 ** -.5)
        incomplete = np.arange(5) >= a["lengths"][..., None] // 4
        out = dict(scores=np.where(incomplete, 0., scores), incomplete=incomplete)
        q, gate = np.split(a["qg"], 2, axis=-1)
        for prefix, budget in (("", 8), ("dense_", 24)):
            ids = np.full((*lengths.shape, budget + 4), -1, np.int32)
            for i, n in enumerate(a["lengths"][0]):
                _, tokens = ref_sparse_indexer_indices(scores[0, i, :n//4], n, budget=budget)
                ids[0, i, :len(tokens)] = tokens
            mask = (ids[..., None] == np.arange(23)).any(axis=-2)
            kv = (bf16_fence_np(a[prefix + key]) for key in ("k", "v"))
            out[prefix + "y"] = _masked_attention(q, *kv, mask) / (1 + np.exp(-gate))
            out[prefix + "ids"] = ids
        return out

    def probes(op, a, got, ref, tier, checks):
        if "metamorphic" in checks:
            yield _inference_probe("earlier_ties", got["ids"][0, 1, :8], np.arange(8, dtype=np.int32))
            yield _inference_probe("dense_before_eviction", got["y"][:, 0], got["dense_y"][:, 0],
                                   atol=1e-4, evicted=not np.array_equal(got["y"][:, 1], got["dense_y"][:, 1]))

    return _Case(inputs, dict(k=unused, v=unused), candidate, reference, probes)


def _dma_case(arch, interpret, bank):
    from ...dsl import WorkWindow
    from .causal_slice_lower import guarded_copy, lower_pallas_work_window

    selected = (2, 3, 15, 48, 56, 63)
    window = lower_pallas_work_window(
        WorkWindow("copy", 2, 64, sum(1 << i for i in selected)),
        arch=arch, bucket_m=96, tile_m=24, experts=2, expert_mask=1)
    src = np.resize(bank((8,), 1.), (*window.grid, 24, 128))
    active = np.zeros((*src.shape[:-1], 1), bool)
    for row in selected:
        active[row // 24, 0, row % 24] = True

    def candidate(a):
        import jax.numpy as jnp
        out = guarded_copy(window, a["meta"], a["src"], interpret=interpret)
        return dict(bits=out.view(jnp.uint32))

    def reference(a):
        return dict(bits=np.where(active, a["src"], np.float32(0)).view(np.uint32))

    def probes(op, a, got, ref, tier, checks):
        if "metamorphic" in checks:
            live = np.broadcast_to(active, src.shape)
            yield _inference_probe("active_dma_bits", got["bits"][live], a["src"].view(np.uint32)[live])
            yield _inference_probe("holes_and_skipped_tiles", got["bits"][~live],
                                   np.zeros((~live).sum(), np.uint32))

    return _Case(dict(src=src, meta=window.scalar_operand()), dict(src=~active), candidate, reference, probes)


# Training fixtures


def _pullback_case(params, inactive, dy, kernel, oracle, *, dfinal=None, metadata=None,
                   support=(), cell=None):
    """Keep discrete operands out of the tangent space and test every continuous input."""
    import jax
    from selkie.numcheck.adjoint import check_anchored_adjoint, check_surrogate_fd
    from selkie.numcheck.invariants import check_backward_support

    keys = tuple(params)
    grads = tuple("d_" + k for k in keys)
    data = dict(params, dy=dy, **(metadata or {}))
    if dfinal is not None:
        data["dfinal"] = dfinal

    def candidate(inputs):
        args = tuple(inputs[k] for k in keys)
        y, back, aux = jax.vjp(partial(kernel, inputs), *args, has_aux=True)
        cotangent = inputs["dy"]
        if dfinal is not None:
            y, aux["final"] = y
            cotangent = (cotangent, inputs["dfinal"])
        return dict(zip(grads, back(cotangent), strict=True), out=y, **aux)

    def probes(op, inputs, got, ref, tier, checks):
        if "adjoint" not in checks:
            return

        def flat(xs):
            return np.concatenate([np.asarray(x, np.float64).ravel() for x in xs])

        # custom_vjp kernels don't support forward AD. Use the tangent of
        # the independent continuous formula, and anchor the full pullback.
        xs = tuple(inputs[k] for k in keys)
        rng = np.random.default_rng(17)
        vs = tuple(rng.choice([-1., 1.], size=x.shape) for x in xs)
        x, v = flat(xs), flat(vs)
        u = flat([inputs["dy"]] + ([] if dfinal is None else [inputs["dfinal"]]))
        actual, expected = (flat(result[k] for k in grads) for result in (got, ref))
        tangent = flat(oracle(inputs, vs))
        record = check_anchored_adjoint(
            lambda z, d: tangent, lambda z, c: actual, x, v, u,
            ref_vjp=lambda z, c: expected, atol=1e-5, rtol=1e-5)
        yield record, actual, expected
        if cell is not None:
            ste = flat([got["synthetic_surrogate_vjp"]])
            record = check_surrogate_fd(lambda z: z, lambda z, c: ste, x, v, u, cell=cell)
            yield replace(record, details=record.details + (("provenance", "synthetic_surrogate"),)), ste, u
        if support:
            # Probe all time-dependent inputs at once. A final-state
            # cotangent would legitimately propagate through the suffix.
            def sequence(result, prefix):
                return np.concatenate([result[prefix + k].reshape(*dy.shape[:2], -1)
                                       for k in support], axis=-1)

            def backward(z, prefix):
                values = dict(inputs, dy=prefix)
                if dfinal is not None:
                    values["dfinal"] = np.zeros_like(dfinal)
                return sequence(op(values), "d_")

            record = check_backward_support(backward, sequence(inputs, ""), inputs["dy"],
                                            dy.shape[1] // 2, axis=1)
            yield record, np.asarray(record.metric), np.asarray(0.)
        if "tokens" in inputs:
            tokens = inputs["tokens"].copy()
            tokens[:, :4] = 6
            changed = op(dict(inputs, tokens=tokens))
            for key in ("rows", "out"):
                before, after = got[key], changed[key]
                control = not np.array_equal(changed["rows"][:, :4], got["rows"][:, :4])
                ok = control and np.array_equal(before[:, 4:], after[:, 4:])
                record = CheckRecord("eos_isolation_" + key, float(not ok), 0., ok,
                                     details=(("positive_control", control),))
                yield record, after[:, 4:], before[:, 4:]

    return _Case(data, inactive, candidate, oracle, probes)


def _continuous_case(params, inactive, dy, kernel, reference, *, dfinal=None, support=(),
                     auxiliary=None):
    """Differentiate a separate dense or sequential FP64 implementation on CPU."""
    import jax

    def run(inputs, *args):
        y = kernel(*args)
        return (y, {}) if auxiliary is None else y

    def oracle(inputs, tangent=None):
        with jax.default_device(jax.devices("cpu")[0]), jax.enable_x64():
            xs = tuple(np.asarray(inputs[k], np.float64) for k in params)
            if tangent is not None:
                jvp = jax.jit(lambda x, v: jax.jvp(reference, x, v)[1])
                return jax.tree.leaves(jax.device_get(jvp(xs, tangent)))

            def pullback(x, u):
                y, vjp = jax.vjp(reference, *x)
                return y, vjp(u)

            u = np.asarray(inputs["dy"], np.float64)
            if dfinal is not None:
                u = (u, np.asarray(inputs["dfinal"], np.float64))
            y, grad = jax.device_get(jax.jit(pullback)(xs, u))
            result = {"d_" + k: g for k, g in zip(params, grad, strict=True)}
            if dfinal is not None:
                y, result["final"] = y
            return dict(result, out=y, **(auxiliary or {}))

    return _pullback_case(params, inactive, dy, run, oracle, dfinal=dfinal, support=support)


def _row_isolation(case, kernel, params, key, *, sequence=False):
    """Check an additional physical row in both the primal and the input VJP.

    These operators have no row mask. Their parameter gradients reduce all
    rows, so only the independent row outputs and input gradients have an
    isolation contract. Keep the full parameter anchor on the logical batch.
    """
    import jax
    import jax.numpy as jnp

    def candidate(inputs):
        def padded(x):
            args = [x if k == key else inputs[k] for k in params]
            if sequence:
                args = [a if k == key else jnp.concatenate((a, a[:1]))
                        for k, a in zip(params, args)]
            return kernel(*args)

        x = jnp.concatenate((inputs[key], inputs["inactive_row"]))
        y, back = jax.vjp(padded, x)
        dy = jnp.concatenate((inputs["dy"], inputs["dy"][:1]))
        if sequence:
            y, _ = y
            ds = inputs["dfinal"]
            dy = (dy, jnp.concatenate((ds, ds[:1])))
        return dict(case.candidate(inputs), live_rows=y[:-1], live_dx=back(dy)[0][:-1])

    def reference(inputs):
        ref = case.reference(inputs)
        return dict(ref, live_rows=ref["out"], live_dx=ref["d_" + key])

    return replace(case, inputs=dict(case.inputs, inactive_row=params[key][:1].copy()),
                   inactive={"inactive_row": True}, candidate=candidate, reference=reference)


def _training_case(name, arch, interpret, seed, lanes, variant):
    import jax
    import jax.numpy as jnp
    from . import cert_cases as refs, train_emit as train

    rng = np.random.default_rng(seed)
    b = len(lanes)

    def sample(*shape):
        return np.asarray(rng.normal(0., .3, shape), np.float32)

    def bank(*shape):
        return np.asarray(.35 * np.tanh(lane_values(seed, shape, lanes)), np.float32)

    if name == "tpu_rms_projection_vjp":
        params = dict(x=bank(8), norm=sample(8), proj=sample(6, 8))
        params["x"][:, 0] = 1.
        kernel = partial(train.rms_projection_vjp, interpret=interpret)
        case = _continuous_case(params, {}, sample(b, 6), kernel, refs._rms_reference)
        return _row_isolation(case, kernel, params, "x")

    if name == "tpu_ragged_moe_vjp":
        x = bank(8)
        x[:, :4] = project_interior(.5 * x[:, :4], margin=.04)
        params = dict(x=x, gu=sample(4, 10, 8), down=sample(4, 8, 5),
                      router=np.eye(4, 8, dtype=np.float32))

        kernel = partial(train.ragged_moe_ffn_vjp, top_k=2, interpret=interpret)
        case = _continuous_case(params, {}, sample(b, 8), kernel, partial(refs._moe_reference, top_k=2))
        return _row_isolation(case, kernel, params, "x")

    if name == "tpu_deltanet_vjp":
        t = 17 if variant == "long" else 7
        params = dict(state=sample(b, 2, 5, 3), q=bank(t, 1, 5), k=sample(b, t, 1, 5),
                      v=sample(b, t, 2, 3), decay=-abs(sample(b, t, 2)),
                      beta=rng.uniform(.2, .8, (b, t, 2)).astype(np.float32))
        kernel = partial(train.gated_deltanet_vjp, chunk_c=3, interpret=interpret)
        case = _continuous_case(params, {}, sample(b, t, 2, 3), kernel, refs._delta_reference,
                                dfinal=sample(b, 2, 5, 3), support=("q", "k", "v", "decay", "beta"))
        return _row_isolation(case, kernel, params, "q", sequence=True)

    if name == "tpu_tiled_ce_vjp":
        labels = np.array([0, 12, 7, -100, -100, -100, 5], np.int32)
        targets = np.tile(labels, b)
        params = dict(h=bank(7, 8).reshape(-1, 8), w=sample(13, 8))

        def kernel(h, w):
            return train.tiled_linear_ce_vjp(h, w, targets=np.tile(labels, len(h) // len(labels)),
                                              softcap=.7, chunk_size=3, v_tile=5, interpret=interpret)

        reference = partial(refs._ce_reference, targets=targets, softcap=.7)
        return _continuous_case(params, {"h": targets[:, None] == -100}, np.array(1., np.float32),
                                kernel, reference)

    if name == "tpu_kv_quant_commit_vjp":
        from selkie.numeric import swar_e4m3fn_pack, swar_e4m3fn_unpack
        from .kernels.primitives import swar_e4m3fn_decode_jax

        scale = np.array([16., 32.], np.float32)[None, :, None, None]
        levels = np.unique(swar_e4m3fn_unpack(np.arange(256, dtype=np.uint8)))
        levels = levels[np.isfinite(levels)]
        edges = (levels[:-1] + levels[1:]) / 2
        shape = (b, 2, 3, 8)
        kv = project_interior(lane_values(seed, shape[1:], lanes), scale=1 / scale,
                              levels=levels).astype(np.float32)
        # Training forwards both live tensors and ignores the inference slots.
        # Use the training driver's shapes. The bank writes INT64_MAX and
        # the int32 boundary converts that inactive sentinel to -1.
        slots = dict(position=np.zeros(b, np.int64),
                     ancestors=np.broadcast_to(np.arange(3, dtype=np.int64) - 1, (b, 3)),
                     active_M=np.full(b, 3, np.int64))
        inactive = {key: True for key in slots}

        def synthetic_surrogate(x):
            codes = jnp.clip(x * scale, -448., 448.).astype(jnp.float8_e4m3fn).view(jnp.uint8)
            decoded = swar_e4m3fn_decode_jax(codes) / scale
            return x + jax.lax.stop_gradient(decoded - x), codes

        def commit(data, kv):
            xs = (kv[:, 0], kv[:, 1], *(data[key].astype(jnp.int32) for key in slots))
            attrs = dict(codec="fp8", ring_cap=0, tree_path=True)
            pair = train._run_op("KVQuantCommit", attrs, (), (), interpret, xs, ())
            # The FP8 straight-through estimator is a separate synthetic diagnostic.
            value, back, codes = jax.vjp(synthetic_surrogate, kv, has_aux=True)
            return jnp.stack(pair, axis=1), dict(synthetic_surrogate_codes=codes,
                                                  synthetic_surrogate_out=value,
                                                  synthetic_surrogate_vjp=back(data["dy"])[0])

        def oracle(data, tangent=None):
            if tangent is not None:
                return tangent
            codes = swar_e4m3fn_pack(data["kv"] * scale)
            return dict(out=data["kv"].astype(np.float64), d_kv=data["dy"].astype(np.float64),
                        synthetic_surrogate_codes=codes,
                        synthetic_surrogate_out=swar_e4m3fn_unpack(codes).astype(np.float64) / scale,
                        synthetic_surrogate_vjp=data["dy"].astype(np.float64))

        def cell(z):
            return np.searchsorted(edges, z.reshape(shape) * scale)

        return _pullback_case(dict(kv=kv), inactive, sample(*shape), commit, oracle,
                              metadata=slots, cell=cell)

    if name == "tpu_sparse_indexer_vjp":
        t, h, d, r = 9, 2, 12, 4
        attrs = dict(H=h, KV=1, HD=d, index_dim=r, block_size=2, budget=2,
                     rope_dim=2, theta=10000., eps=1e-6, o_gate=True)
        pos = np.arange(t, dtype=np.int32)

        def unrotate(x, time):
            # Invert the first rotary pair so that projected block keys
            # are orthogonal and query coordinates determine the ranking.
            a, c = x[:, 0], x[:, 1]
            y = x.copy()
            y[:, 0] = a * np.cos(time) + c * np.sin(time)
            y[:, 1] = c * np.cos(time) - a * np.sin(time)
            return np.broadcast_to(y, (b, *y.shape)).astype(np.float32)

        scores = 1. + project_interior(((np.arange(r) + pos[:, None]) % r) * .25, margin=.04)
        index = unrotate(scores, pos)
        raw = sample(b, t, r)
        raw[:, :-1] = unrotate(np.eye(r), pos[:-1:2]).repeat(2, axis=1)
        q = bank(t, h, d)
        q[..., 0] = 1.  # Bound the RMS pullback even in subnormal lanes.
        v = sample(b, t, d)
        v[..., :t] = np.eye(t)  # Positive weights expose the actual selected IDs.
        params = dict(q=q, k=sample(b, t, d), v=v, gate=sample(b, t, h, d),
                      index=index, raw=raw, q_norm=sample(d), k_norm=sample(d),
                      index_norm=np.zeros(r, np.float32), block_norm=np.zeros(r, np.float32))
        inactive = {"raw": (pos == t - 1)[:, None]}

        def attend(q, k, v, gate, index, raw, *weights):
            paired = jnp.concatenate((q, gate), axis=-1).reshape(len(q), t, -1)
            out, *_ = train._hybrid_op("SparseIndexerAttention", attrs,
                                       (paired, k, v, index, raw), weights, interpret)
            return out, dict(selected_ids=jnp.where(out[..., :t] > 0, pos, -1))

        # RMS scales the scores by a positive common factor. Hold the
        # interior winner fixed for the independent continuous pullback.
        complete = (pos[:, None] + 1) // 2
        winner = np.argmax(np.where(np.arange(r) < complete, scores, -np.inf), axis=-1)
        selected = (pos <= pos[:, None]) & ((pos // 2 == winner[:, None]) | (pos // 2 >= complete))
        ids = np.broadcast_to(np.where(selected, pos, -1), (b, t, t))

        def dense(q, k, v, gate, index, raw, q_norm, k_norm, index_norm, block_norm):
            def project(x, weight):
                x = (1. + weight) * x / jnp.sqrt(jnp.mean(x**2, -1, keepdims=True) + 1e-6)
                c, s = np.cos(pos)[:, None], np.sin(pos)[:, None]
                a, z = x[..., 0], x[..., 1]
                pair = jnp.stack((a*c - z*s, a*s + z*c), -1)
                return jnp.concatenate((pair, x[..., 2:]), -1)

            query = project(q, q_norm)
            key = project(k[:, :, None], k_norm)[:, :, 0]
            logits = jnp.einsum("bthd,bsd->bths", query, key) / np.sqrt(d)
            weights = jnp.where(selected[:, None], jnp.exp(logits), 0.)
            probs = weights / weights.sum(-1, keepdims=True)
            y = jnp.einsum("bths,bsd->bthd", probs, v) / (1 + jnp.exp(-gate))
            return y.reshape(b, t, -1)

        return _continuous_case(params, inactive, sample(b, t, h*d), attend, dense,
                                support=("q", "k", "v", "gate", "index", "raw"),
                                auxiliary=dict(selected_ids=ids))

    raise ValueError(f"unknown training fixture {name}")


# Episode isolation


def verify_episode_wipe(*, interpret=None) -> dict:
    """Poison an owner, verify teardown, then compare it with a fresh owner."""
    _require_platform()
    import jax
    from .wipe import TpuEpisodeWiper, verify_zero_u64

    device = jax.devices("cpu" if interpret else "tpu")[0]
    pinned = any(m.kind == "pinned_host" for m in device.addressable_memories())

    @jax.jit
    def step(state):
        return state + jax.numpy.arange(state.size, dtype=state.dtype) + 1

    owner = TpuEpisodeWiper()
    with owner:
        host = owner.own_host([np.tile(np.array([np.nan, -0., np.inf, -np.inf], np.float32), 8),
                               np.array([-128, 127], np.int8)])
        destinations = [device]
        if pinned:
            destinations.append(jax.sharding.make_single_device_sharding(
                device, memory_kind="pinned_host"))
        dirty = [owner.own(jax.numpy.array(a, device=dst, copy=True))
                 for dst in destinations for a in host]
        if pinned and not all(x.sharding.memory_kind == "pinned_host" for x in dirty[2:]):
            raise RuntimeError("pinned scratch allocated in the wrong memory space")
        dirty.append(owner.own(step(dirty[0])))
        # This mutable scratch is the next episode's incoming state. A missed
        # host reset feeds nonfinite values straight into the next step.
        np.copyto(host[0], np.asarray(dirty[-1]))
        poisoned = bool(np.any(~np.isfinite(host[0])))
        owner.wipe()
    receipt = owner.last_wipe_receipt
    deleted = all(a.is_deleted() for a in dirty)
    host_clean = all(verify_zero_u64(a) == 0 for a in host)

    def clean(executor, scratch):
        with executor:
            executor.own_host(scratch)
            x = executor.own(jax.numpy.array(scratch, device=device, copy=True))
            y = executor.own(step(x))
            return np.array(y, copy=True)

    with TpuEpisodeWiper() as snapshots:
        reused = snapshots.own_host(clean(owner, host[0]))
        fresh = snapshots.own_host(clean(TpuEpisodeWiper(), np.zeros_like(host[0])))
        parity = reused.tobytes() == fresh.tobytes() and bool(np.isfinite(reused).all())

    def fault():
        raise RuntimeError("injected fence fault")

    failed = TpuEpisodeWiper(fence=fault)
    try:
        failed.wipe()
    except RuntimeError as exc:
        if str(exc) != "injected fence fault":
            raise
    try:
        failed.own_host(host)
    except RuntimeError:
        quarantined = failed.quarantined and not failed.last_wipe_receipt["passed"]
    else:
        quarantined = False
    passed = (receipt["passed"] and receipt["verify_zero_u64"] == 0 and deleted
              and poisoned and host_clean and parity and quarantined)
    return dict(receipt, passed=passed, pinned_host=pinned, deleted=deleted,
                state_poisoned=poisoned, donation_verified=deleted and receipt["pointer_verified"],
                host_clean=host_clean, clean_parity=parity, fault_quarantined=quarantined)


def _episode_case(interpret):
    def probe(op, inputs, got, ref, tier, checks):
        if "episode" in checks:
            try:
                result = verify_episode_wipe(interpret=interpret)
            except Exception as exc:
                details = (("error", f"{type(exc).__name__}: {exc}"),)
                yield (CheckRecord("episode_wipe", 1., 0., False, details=details),
                       np.array(False), np.array(True))
                return
            ok = result["passed"]
            yield (CheckRecord("episode_wipe", float(not ok), 0., ok, details=tuple(result.items())),
                   np.array(ok), np.array(True))

    return _Case({"state": np.arange(8, dtype=np.float32)}, {"state": np.arange(8) >= 4},
                 lambda x: {"out": 2 * x["state"][:4] + 1},
                 lambda x: {"out": np.arange(1, 9, 2, dtype=np.float32)}, probe)


# Backend and registry


_TARGETS = ("v5e", "v6e")
_BACKENDS = ("tpu", "tpu_pallas")
_INFERENCE = ("tpu_w8a8_dense", "tpu_flash_attn_fp8_kv", "tpu_shortlist_w8a8",
              "tpu_ragged_gmm_moe", "tpu_chunked_gated_deltanet",
              "tpu_sparse_indexer_attn", "tpu_guarded_dma")
_PALLAS_VJPS = ("tpu_rms_projection_vjp", "tpu_ragged_moe_vjp",
                "tpu_tiled_ce_vjp")
_JAX_VJPS = ("tpu_deltanet_vjp", "tpu_kv_quant_commit_vjp",
             "tpu_sparse_indexer_vjp")
_STANDARD = (*_INFERENCE, *_PALLAS_VJPS, *_JAX_VJPS, "tpu_episode_wipe")
_QUICK = (*_INFERENCE, "tpu_rms_projection_vjp", "tpu_deltanet_vjp", "tpu_episode_wipe")
_EXTRA = (("tpu_w8a8_dense", "split_k"), ("tpu_deltanet_vjp", "long"),
          ("tpu_ragged_gmm_moe", "unpacked_q4_w4a8"),
          ("tpu_ragged_gmm_moe", "unpacked_nvfp4_w4a16"),
          ("tpu_ragged_gmm_moe", "unpacked_nvfp4_w4a8"))


def _device(arch, interpret):
    _require_platform()
    import jax
    if interpret:
        return jax.devices("cpu")[0], "v6e" if arch == "auto" else arch
    from .probe_driver import _device_arch
    devices = jax.devices("tpu")
    if not devices:
        raise RuntimeError("no TPU available")
    device = devices[0]
    actual = _device_arch(device.device_kind)
    if not actual or arch not in ("auto", actual):
        raise ValueError(f"unsupported or mismatched TPU {device.device_kind} for {arch}")
    return device, actual


def _fixture(name, arch, interpret, seed=30017, lanes=ALL_LANES, variant="default"):
    if name == "tpu_episode_wipe":
        return _episode_case(interpret)
    factory = _inference_case if name in _INFERENCE else _training_case
    return factory(name, arch, interpret, seed, lanes, variant)


class _Inputs(dict):
    """Bind the oracle and probes to this sample without mutable registry state."""
    def __init__(self, case):
        super().__init__(case.inputs)
        self.case = case


def _probes(op, inputs, got, ref, tier, checks):
    case = inputs.case
    # The generic forward check uses one fixed FP32 tolerance. Mixed precision
    # needs a per-kernel allowance, while indices and accumulators stay exact.
    if "accuracy" in checks:
        for key, a in got.items():
            b = ref[key]
            discrete = b.dtype.kind in "iub"
            atol = 0. if discrete else case.atol
            m = compare_tensors(a, b, atol=atol)
            yield (CheckRecord("forward." + key, m["ratio"], 1., m["passed"], m["max_abs"],
                               "exact" if discrete else "atol", (("atol", atol),)), a, b)
    # Yield all accuracy observations before a replay can time out or fail.
    if "replay" in checks:
        _, poisoned = make_two_pass_inputs(inputs, case.inactive)
        compiled, captured = op.compile_count, op.graph_recaptures
        other = op(poisoned)
        dc, dr = op.compile_count - compiled, op.graph_recaptures - captured
        yield (CheckRecord("poison_replay_counters", dc + dr, 0., dc == dr == 0,
                           details=(("delta_compiles", dc), ("delta_recaptures", dr))),
               np.array([dc, dr]), np.zeros(2, dtype=int))
        if other.keys() != got.keys():
            raise ValueError("changed output names on replay")
        for name, a in other.items():
            b = got[name]
            same = (a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
                    and bool(np.isfinite(a).all()))
            yield (CheckRecord("padding_isolation", float(not same), 0., same,
                               tol_class="byte_exact", details=(("output", name),)), a, b)
    if case.probes:
        yield from case.probes(op, inputs, got, ref, tier, checks)
    counts = np.array([op.compile_count, op.trace_count])
    error = int(np.abs(counts - 1).sum())
    yield (CheckRecord("single_compile_gate", error, 0., error == 0,
                       details=(("compile_count", op.compile_count), ("trace_count", op.trace_count))),
           counts, np.ones(2, dtype=int))


def _spec(name, arch, interpret, variant="default"):
    provenance = "live_pallas" if name in (*_INFERENCE, *_PALLAS_VJPS) else "pure_jax"
    metadata = dict(provenance=provenance, variant=variant,
                    implementation_kind="pallas_mosaic" if provenance == "live_pallas" else "pure_jax")
    if name == "tpu_kv_quant_commit_vjp":
        metadata.update(production_operator="train_emit._run_op(KVQuantCommit)",
                        production_scope="pass_through", fp8_ste="synthetic_surrogate")
    elif name == "tpu_sparse_indexer_vjp":
        metadata.update(production_operator="train_emit._hybrid_op(SparseIndexerAttention)")
    special = ("episode" if name == "tpu_episode_wipe" else
               "metamorphic" if name in _INFERENCE else "adjoint")

    def sample(seed, shape, lanes):
        target = _device(arch, interpret)[1] if arch == "auto" else arch
        case = _fixture(name, target, interpret, seed, lanes, variant)
        return _Inputs(case), case.inactive

    def candidate():
        return _fixture(name, _device(arch, interpret)[1], interpret, variant=variant).candidate

    return CaseSpec(name if variant == "default" else f"{name}_{variant}", name,
                    AtomicPolicy.DETERMINISTIC, ("accuracy", "replay", special), (),
                    sample, candidate, lambda: lambda inputs: inputs.case.reference(inputs),
                    metadata=tuple(metadata.items()), probes=_probes)


class _Prepared:
    """One static executable. A new signature is an error, never a retrace."""

    @property
    def graph_recaptures(self):
        return max(0, self.trace_count - 1)

    def __init__(self, adapter, spec):
        from .wipe import TpuEpisodeWiper
        self.owner = TpuEpisodeWiper()
        self.adapter = adapter
        self.spec = spec
        self.executable = None
        self.trace_count = 0
        self.compile_count = 0
        self.compile_ms = self.upload_ms = self.download_ms = self.stage_s = 0.
        self.times = []

    def _compile(self, args):
        import jax
        from .kernels.primitives import audit_mosaic_jaxpr
        start = time.perf_counter()
        metadata = dict(self.spec.metadata)
        factory = partial(_fixture, self.spec.family, self.adapter.arch, variant=metadata["variant"])
        if metadata["provenance"] == "live_pallas":
            audit_mosaic_jaxpr(factory(False).candidate, args)
        candidate = factory(self.adapter.interpret).candidate

        def traced(values):
            self.trace_count += 1
            return candidate(values)

        self.stage_s += time.perf_counter() - start
        start = time.perf_counter()
        self.compile_count += 1
        self.adapter.compile_count += 1
        try:
            self.executable = jax.jit(traced).lower(args).compile()
        finally:
            self.compile_ms += (time.perf_counter() - start) * 1000

    def __call__(self, inputs):
        import jax
        with jax.default_device(self.adapter.device), jax.default_matmul_precision("highest"), \
                jax.enable_x64(False):
            start = time.perf_counter()
            # CPU device_put can borrow aligned host storage even with may_alias=False.
            args = {k: self.owner.own(jax.numpy.array(v, device=self.adapter.device, copy=True))
                    for k, v in inputs.items()}
            jax.block_until_ready(args)
            self.upload_ms += (time.perf_counter() - start) * 1000
            if self.executable is None:
                self._compile(args)
            start = time.perf_counter()
            result = jax.block_until_ready(self.executable(args))
            self.times.append((time.perf_counter() - start) * 1000)
            self.owner.own(result)
            start = time.perf_counter()
            snapshot = {k: np.array(v, copy=True) for k, v in result.items()}
            self.download_ms += (time.perf_counter() - start) * 1000
            return self.owner.own_host(snapshot)

    def wipe(self):
        self.owner.wipe()
        return self.owner.last_wipe_receipt["passed"]


class TpuNumcheckAdapter:
    """Device discovery is deferred until availability or execution is requested."""

    @property
    def graph_recaptures(self):
        return sum(op.graph_recaptures for op in self.prepared)

    def __init__(self, name="tpu", *, arch="auto", interpret=None):
        if arch not in ("auto", *_TARGETS):
            raise ValueError(f"unknown TPU architecture {arch}")
        self.name, self.arch = name, arch
        self.interpret = interpret is True
        self.device = None
        self.compile_count = 0
        self.prepared = []

    def available(self):
        try:
            self.device, self.arch = _device(self.arch, self.interpret)
        except (ImportError, RuntimeError, ValueError):
            return False
        return True

    def info(self):
        mode = "cpu_interpret" if self.interpret else "live_tpu"
        return dict(needs_compile=False, compile_count=self.compile_count,
                    compile_s=sum(op.compile_ms for op in self.prepared) / 1000,
                    compile_budget_owner="run_tpu_numcheck", compilation="lazy_per_static_case",
                    graph_recaptures=self.graph_recaptures, graph_recaptures_mode="jax_retraces",
                    synchronization="block_until_ready", timing_quality="exact",
                    provenance=mode, execution_mode=mode, arch=self.arch)

    def run_case(self, spec: CaseSpec, *, shape: dict, arch: str | None, cold: bool):
        if spec.family not in _STANDARD or shape != dict(spec.default_shape):
            raise ValueError(f"unsupported TPU case or shape for {spec.name}")
        if self.device is None:
            self.device, self.arch = _device(arch or self.arch, self.interpret)
        if arch not in (None, "auto", self.arch):
            raise ValueError(f"expected {self.arch}, got {arch}")
        op = _Prepared(self, spec)
        self.prepared.append(op)
        return op


def make_adapter(name="tpu", *, arch="auto", interpret=None):
    return TpuNumcheckAdapter(name, arch=arch, interpret=interpret)


def register_tpu_backend(registry, *, name="tpu", arch="auto", interpret=None):
    for alias in _BACKENDS if name in _BACKENDS else (name,):
        registry = registry.register_backend(
            alias, partial(make_adapter, alias, arch=arch, interpret=interpret))
    return registry


def build_tpu_registry(base=None, *, arch="auto", interpret=None, include_builtin=False):
    registry = (base or default_registry()).clone()
    if not include_builtin:
        builtin = default_registry().list_cases()
        registry = replace(registry, cases=tuple(s for s in registry.cases if s.name not in builtin))
    registry = register_tpu_backend(registry, arch=arch, interpret=interpret)
    for name in _STANDARD:
        registry = registry.register_case(_spec(name, arch, interpret is True))
    return registry


def _names(values):
    if isinstance(values, str):
        values = [values]
    return tuple(dict.fromkeys(v.strip() for group in values for v in group.split(",")))


def _select(tier, ops, arch, interpret):
    registry = build_tpu_registry(arch=arch, interpret=interpret)
    if tier == Tier.EXHAUSTIVE:
        for family, variant in _EXTRA:
            registry = registry.register_case(_spec(family, arch, interpret, variant))
    names = _QUICK if tier == Tier.QUICK else registry.list_cases()
    if ops is not None:
        names = tuple(n if n.startswith("tpu_") else "tpu_" + n for n in _names(ops))
    if not names:
        raise ValueError("expected at least one case")
    return tuple(registry.get_case(n) for n in dict.fromkeys(names))


def _export(spec, arch):
    import jax
    from jax import export
    from .kernels.primitives import audit_mosaic_jaxpr, lower_to_tpu_mlir

    metadata = dict(spec.metadata)
    row = dict(provenance=metadata["provenance"], passed=False, launches=0,
               implementation_kind=metadata["implementation_kind"],
               export_scope=("generic_tpu_stablehlo" if metadata["provenance"] == "pure_jax"
                             else "architecture_specific_mosaic"),
               vmem_bytes=0, tpu_custom_calls=0)
    try:
        case = _fixture(spec.family, arch, False, variant=metadata["variant"])
        fn, args = case.candidate, case.inputs
        if row["provenance"] == "live_pallas":
            audit = audit_mosaic_jaxpr(fn, args)
            row.update(launches=audit["launches"], vmem_bytes=audit["vmem_bytes"])
            module = lower_to_tpu_mlir(fn, args, tpu_arch=arch)
        else:
            module = export.export(jax.jit(fn), platforms=("tpu",))(args).mlir_module()
        calls = module.count("@tpu_custom_call")
        row["tpu_custom_calls"] = calls
        if calls < row["launches"] or (not row["launches"] and calls):
            raise ValueError("exported TPU custom calls disagree with traced provenance")
        row["passed"] = True
    except TimeoutError:
        raise
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def verify_mlir_exports(targets=_TARGETS, ops=None, tier=Tier.QUICK, *, deadline=None) -> dict:
    """Offline checks only. Export the production path, including custom pullbacks."""
    _require_platform()
    import jax
    targets = _names(targets)
    if not targets or set(targets) - set(_TARGETS):
        raise ValueError("expected v5e or v6e MLIR targets")
    specs = _select(Tier(tier), ops, "auto", False)
    results = {}
    with jax.default_device(jax.devices("cpu")[0]), jax.enable_x64(False), \
            jax.default_matmul_precision("highest"):
        for arch in targets:
            rows, skipped = {}, []
            elapsed = 0.
            for spec in specs:
                if spec.name == "tpu_episode_wipe":
                    continue  # Host lifecycle checks have no TPU module.
                if deadline is not None and time.perf_counter() >= deadline:
                    skipped.append(spec.name)
                    continue
                start = time.perf_counter()
                try:
                    rows[spec.name] = _export(spec, arch)
                except TimeoutError:
                    skipped.append(spec.name)
                except Exception as exc:
                    rows[spec.name] = dict(passed=False, error=f"{type(exc).__name__}: {exc}",
                                           provenance=dict(spec.metadata)["provenance"])
                finally:
                    elapsed += 1000 * (time.perf_counter() - start)
            if rows or skipped:
                results[arch] = dict(passed=not skipped and all(row["passed"] for row in rows.values()),
                                     vmem_bytes=max((row.get("vmem_bytes", 0) for row in rows.values()), default=0),
                                     tpu_custom_calls=sum(row.get("tpu_custom_calls", 0) for row in rows.values()),
                                     cases=rows, skipped=skipped, export_ms=elapsed)
    return results


def _receipt(reports, prepared, start, cold):
    # The shared runner correctly counts lazy compiles, but includes them and
    # both transfers in first_exec_ms. Replace those phases with fenced samples.
    warm = [ms for op in prepared for ms in op.times[1:]]
    totals = {key: sum(getattr(report.cost, key) for report in reports)
              for key in ("reference_ms", "comparison_ms", "wipe_ms", "launches",
                          "packed_cases", "compile_count", "graph_recaptures")}
    stage = sum(r.cost.stage_s for r in reports) + sum(op.stage_s for op in prepared)
    return replace(reports[0].cost, **totals, stage_s=stage,
                   cold_vs_warm="cold" if cold and totals["compile_count"] else "unknown",
                   compile_ms=sum(op.compile_ms for op in prepared),
                   upload_ms=sum(op.upload_ms for op in prepared),
                   download_ms=sum(op.download_ms for op in prepared),
                   first_exec_ms=sum(op.times[0] for op in prepared if op.times),
                   warm_exec_ms=float(np.median(warm)) if warm else 0.,
                   warm_exec_p95_ms=float(np.percentile(warm, 95)) if warm else 0.,
                   warm_exec_total_ms=sum(warm), wall_ms=1000 * (time.perf_counter() - start))


def run_tpu_numcheck(*, tier=Tier.QUICK, backend="tpu", arch="auto", interpret=None,
                     ops=None, checks=None, seed=30017, budget_s=None, cold=False,
                     compile_s=None, max_new_compiles=None,
                     mlir_targets=_TARGETS, skip_mlir=False) -> tuple[dict, NumcheckReport]:
    """Return a JSON-ready certificate and its typed numerical report.

    Compilation counters measure candidate executables only. Reference AD,
    teardown helpers and offline exports are separate from candidate timing.
    """
    _require_platform()
    start = time.perf_counter()
    tier = Tier(tier)
    if backend not in _BACKENDS:
        raise ValueError(f"unknown TPU backend {backend}")
    if not skip_mlir:
        mlir_targets = _names(mlir_targets)
        if not mlir_targets or set(mlir_targets) - set(_TARGETS):
            raise ValueError("expected v5e or v6e MLIR targets")
    specs = _select(tier, ops, arch, interpret is True)
    if checks is not None:
        aliases = {"forward": "accuracy", "poison": "replay"}
        checks = {aliases.get(k, k) for k in _names(checks)}
        if not checks or checks - {k for spec in specs for k in spec.check_kinds}:
            raise ValueError("unknown or unavailable check group")
        specs = tuple(s for s in specs if checks.intersection(s.check_kinds))
    budget = TIER_BUDGETS[tier]
    if compile_s is not None:
        if not np.isfinite(compile_s) or compile_s < 0:
            raise ValueError("invalid compilation time limit")
        budget = replace(budget, compile_s=min(budget.compile_s, compile_s))
    if max_new_compiles is None:
        max_new_compiles = len(specs)
    if type(max_new_compiles) is not int or max_new_compiles < 0:
        raise ValueError("invalid compilation count limit")
    governor = BudgetGovernor(budget, clock=time.perf_counter, wall_override_s=budget_s,
                              max_new_compiles_override=min(len(specs), max_new_compiles))
    governor.start = start
    governor.deadline = start + (budget.wall_s if budget_s is None else budget_s)
    adapter = make_adapter(backend, arch=arch, interpret=interpret)
    registry = NumcheckRegistry(specs).register_backend(backend, lambda: adapter)
    if cold and adapter.available():
        import jax
        jax.clear_caches()
        # clear_caches only resets in-process caches.
        cold = not (jax.config.jax_enable_compilation_cache and jax.config.jax_compilation_cache_dir)
    # The shared runner counts lazy compiles but cannot time them. Admit one
    # bucket at a time and charge lowering + compilation before the next one.
    reports = []
    for index, spec in enumerate(specs):
        admitted = governor.can_start_check(needs_compile=True)
        if not admitted:
            governor.mark_skipped("compile budget exhausted" if governor.remaining_for_checks_s()
                                  else "wall deadline")
            governor.skipped.extend(s.name for s in specs[index:])
            if reports:
                break
        before = len(adapter.prepared)
        report = run_suite(tier=tier, backend=backend, registry=registry, arch=arch,
                           ops=(spec.name,), seed=seed, checks=checks and checks.intersection(spec.check_kinds),
                           budget_s=governor.remaining_s() if admitted else 0., cold=cold,
                           max_new_compiles=min(1, governor.max_new_compiles - governor.compile_count),
                           shrink=False)
        reports.append(report)
        for op in adapter.prepared[before:]:
            if op.compile_count:
                governor.record_compile(op.compile_ms / 1000, count=op.compile_count)
        if not admitted or adapter.device is None:
            break
    mode = adapter.info()["execution_mode"]
    metadata = {s.name: dict(s.metadata) for s in specs}
    provenance = {name: meta["provenance"] for name, meta in metadata.items()}
    prepared = {op.spec.name: op for op in adapter.prepared}
    cases = tuple(dict(c, **metadata[c["name"]], execution_mode=mode,
                       trace_count=prepared[c["name"]].trace_count if c["name"] in prepared else 0,
                       compile_count=prepared[c["name"]].compile_count if c["name"] in prepared else 0)
                  for r in reports for c in r.cases)
    exports = {}
    errors = [error for r in reports for error in r.checks_summary["errors"]
              if not (r.exit_code == ExitCode.UNRESOLVED_ENV and "UNRESOLVED_ENV" in error)]
    skipped = list(dict.fromkeys([*governor.skipped, *(s for r in reports for s in r.skipped)]))
    export_ms = 0.
    if not skip_mlir and not errors and not skipped:
        export_start = time.perf_counter()
        try:
            exports = verify_mlir_exports(mlir_targets, tuple(provenance), tier, deadline=governor.deadline)
            for target, result in exports.items():
                skipped.extend(f"{target} {name} MLIR" for name in result["skipped"])
                errors.extend(f"{target} {name} {row['error']}" for name, row in result["cases"].items()
                              if not row["passed"])
        except TimeoutError as exc:
            skipped.append(str(exc))
        except Exception as exc:
            errors.append(f"MLIR export: {exc}")
        finally:
            export_ms = (time.perf_counter() - export_start) * 1000
    if not governor.remaining_s() and not skipped:
        skipped.append("wall deadline")
    evidence = {key: tuple(x for r in reports for x in getattr(r, key))
                for key in ("failures", "autopsies", "repros")}
    unresolved = any(r.exit_code == ExitCode.UNRESOLVED_ENV for r in reports)
    code = resolve_exit_code(evidence["failures"], errors, skipped)
    if unresolved and not evidence["failures"] and not errors:
        code = ExitCode.UNRESOLVED_ENV
    status = {ExitCode.PASS: "pass", ExitCode.NUMERICAL_FAIL: "fail",
              ExitCode.INFRA_ERROR: "infra_error", ExitCode.INCOMPLETE_BUDGET: "skipped_due_to_budget",
              ExitCode.UNRESOLVED_ENV: "UNRESOLVED_ENV"}[code]
    verdict = "✓" if code == ExitCode.PASS else "⊘" if code == ExitCode.INCOMPLETE_BUDGET else "✗"
    totals = {key: sum(r.checks_summary.get(key, 0) for r in reports)
              for key in ("total", "passed", "tier_a_bypasses", "numerical_calls")}
    report = replace(reports[0], cost=_receipt(reports, adapter.prepared, start, cold), cases=cases, **evidence,
                     ok=code == ExitCode.PASS, status=status, exit_code=code, skipped=tuple(skipped),
                     checks_summary=dict(reports[0].checks_summary, **totals, errors=tuple(errors), verdict=verdict))
    summary = dict(json_safe(report), verdict=verdict, arch=adapter.arch, execution_mode=mode,
                   implementation_kind={n: m["implementation_kind"] for n, m in metadata.items()},
                   case_metadata=metadata, graph_recaptures_mode="jax_retraces",
                   compile_budget=dict(owner="run_tpu_numcheck", compile_s=governor.compile_s,
                                       limit_s=budget.compile_s, max_new_compiles=governor.max_new_compiles,
                                       compile_count=governor.compile_count),
                   provenance=provenance, mlir_exports=exports, mlir_export_ms=export_ms)
    return summary, report


def _human(summary, report):
    lines = format_report(report).splitlines()
    lines.pop()  # Print the overall verdict after the export checks.
    counts = list(summary["implementation_kind"].values())
    lines.extend([f"compile_count {report.cost.compile_count}  graph_recaptures {report.cost.graph_recaptures}",
                  f"execution_mode {summary['execution_mode']}  arch {summary['arch']}",
                  f"implementation_kind  pallas_mosaic {counts.count('pallas_mosaic')}  pure_jax {counts.count('pure_jax')}"])
    for target, result in summary["mlir_exports"].items():
        mark = "✓" if result["passed"] else "✗"
        lines.append(f"{mark} {target} MLIR  tpu_custom_calls {result['tpu_custom_calls']}  "
                     f"vmem_bytes {result['vmem_bytes']}")
    lines.append(f"{summary['verdict']} Overall {report.status}")
    return "\n".join(lines)


def _ram_environment(stack):
    """Set up scratch space before JAX discovery and restore the caller's state on exit."""
    from .ram_paths import RAM, check_xla_flags

    check_xla_flags()
    scratch = stack.enter_context(tempfile.TemporaryDirectory(dir=RAM))
    overrides = dict(TMPDIR=scratch, TPU_LOG_DIR="disabled", JAX_ENABLE_COMPILATION_CACHE="false",
                     XLA_CACHE_DIR=scratch)
    for key in overrides:
        if key in os.environ:
            stack.callback(os.environ.__setitem__, key, os.environ[key])
        else:
            stack.callback(os.environ.pop, key, None)
    stack.callback(setattr, tempfile, "tempdir", tempfile.tempdir)
    os.environ.update(overrides)
    tempfile.tempdir = scratch


def _json_writer(stack, value, allow_non_ram):
    """Pin the output directory before any checks and publish within that directory."""
    import secrets
    import stat

    from .ram_paths import RAM, ram_path

    path = Path(value)
    if not allow_non_ram and ram_path(path, "--json") != path:
        raise ValueError("--json must not traverse symlinks")
    if not path.name or ".." in path.parts or value.endswith(("/", "/.")):
        raise ValueError("--json requires a file name without parent traversal")
    path = path.absolute()
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(path.anchor, directory)
    stack.callback(os.close, parent)
    for part in path.parent.parts[1:]:
        parent = os.open(part, directory, dir_fd=parent)
        stack.callback(os.close, parent)
    if not allow_non_ram and os.fstat(parent).st_dev != RAM.stat().st_dev:
        raise ValueError("--json leaves the /dev/shm filesystem")

    def check_target():
        try:
            info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("--json must be a regular file")

    check_target()
    tmp = f".numcheck-{secrets.token_hex(16)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(tmp, flags, 0o600, dir_fd=parent)
    stack.callback(os.close, fd)
    original = os.fstat(fd)

    def is_original():
        try:
            current = os.stat(tmp, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return False
        return os.path.samestat(original, current)

    def cleanup():
        if is_original():
            os.unlink(tmp, dir_fd=parent)

    stack.callback(cleanup)

    def publish(result):
        with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as stream:
            stream.write(dumps(result) + "\n")
        check_target()
        if not is_original():
            raise OSError("temporary JSON file changed before publication")
        os.replace(tmp, path.name, src_dir_fd=parent, dst_dir_fd=parent)

    return publish


def main(argv=None):
    _require_platform()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=[t.value for t in Tier], default="quick")
    parser.add_argument("--backend", choices=_BACKENDS, default="tpu")
    parser.add_argument("--arch", choices=("auto", *_TARGETS), default="auto")
    parser.add_argument("--interpret", action="store_true", help="explicitly interpret on CPU")
    parser.add_argument("--ops", action="append", help="case names, repeated or comma-separated")
    parser.add_argument("--checks", action="append", help="forward, poison, metamorphic, adjoint, episode")
    parser.add_argument("--seed", type=int, default=30017)
    parser.add_argument("--budget-s", type=float)
    parser.add_argument("--compile-s", type=float)
    parser.add_argument("--max-new-compiles", type=int)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--mlir-targets", default="v5e,v6e")
    parser.add_argument("--skip-mlir", action="store_true")
    parser.add_argument("--json", nargs="?", const="-", metavar="FILE",
                        help="write JSON to stdout (-) or a file under /dev/shm")
    parser.add_argument("--allow-non-ram-out", action="store_true",
                        help="allow a disk receipt for an interpret-only test")
    parser.add_argument("--list", action="store_true")
    options = vars(parser.parse_args(argv))
    path = options.pop("json")
    allow_non_ram = options.pop("allow_non_ram_out")
    if allow_non_ram and not options["interpret"]:
        parser.error("--allow-non-ram-out requires --interpret")
    stack = ExitStack()
    try:
        if path not in (None, "-"):
            try:
                publish = _json_writer(stack, path, allow_non_ram)
            except (ValueError, OSError, RuntimeError) as exc:
                parser.error(f"invalid --json destination: {exc}")
        if options.pop("list"):
            specs = _select(Tier.EXHAUSTIVE, None, options["arch"], options["interpret"])
            metadata = {s.name: dict(s.metadata) for s in specs}
            result = dict(backends=_BACKENDS, cases=list(metadata), case_metadata=metadata,
                          implementation_kind={n: m["implementation_kind"] for n, m in metadata.items()},
                          provenance={n: m["provenance"] for n, m in metadata.items()})
            human = "\n".join(f"{k}  {v}" for k, v in result["implementation_kind"].items())
            code = ExitCode.PASS
        else:
            result, report = run_tpu_numcheck(**options)
            human, code = _human(result, report), report.exit_code
        if path == "-":
            print(dumps(result))
        elif path:
            publish(result)
        else:
            print(human)
        return int(code)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        code = ExitCode.INFRA_ERROR if isinstance(exc, OSError) else ExitCode.INVALID_CLI
        if path:
            print(dumps(dict(ok=False, error=str(exc), exit_code=code)))
        else:
            print(f"numcheck failed — {exc}", file=sys.stderr)
        return int(code)
    finally:
        stack.close()


if __name__ == "__main__":
    with ExitStack() as stack:
        _ram_environment(stack)
        raise SystemExit(main())

