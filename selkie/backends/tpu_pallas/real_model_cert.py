"""Fenced single-chip benchmarks using synthetic tensors at real model dimensions."""
import argparse
from dataclasses import dataclass, field
from functools import partial
import json
import os
from pathlib import Path
import re
import time

import numpy as np

from .live_cert import _errors, _failure, _publish, _ram_environment, _target
from .ram_paths import RAM, ram_path


@dataclass
class _Run:
    arch: str
    device: object
    interpret: bool
    quick: bool
    iters: int
    warmup: int
    skip_xprof: bool
    traces: list = field(default_factory=list)


def _bytes(tree):
    import jax

    return sum(x.nbytes for x in jax.tree.leaves(tree))


def _memory(ctx):
    try:
        return dict(ctx.device.memory_stats() or {})
    except (NotImplementedError, RuntimeError, AttributeError):
        return {}


def _timed(fn, owner=None):
    import jax

    start = time.perf_counter_ns()
    outputs = fn()
    try:
        jax.block_until_ready(outputs)
        return (time.perf_counter_ns() - start) / 1e6
    finally:
        # Pin the complete return tree across the fence, even on failure.
        # Registration and verified donation are outside the measured interval.
        if owner is not None:
            owner.own(outputs)
            owner.wipe()


def _abba(ctx, a, b, *, owner=None):
    """Use cert_perf's paired means for speedup and within-block drift per arm."""
    timed = partial(_timed, owner=owner)
    for _ in range(ctx.warmup):
        timed(a)
        timed(b)
    blocks = np.array([[timed(fn) for fn in (a, b, b, a)] for _ in range(ctx.iters)])
    pairs = np.stack((blocks[:, (0, 3)], blocks[:, (1, 2)]))
    means = pairs.mean(axis=2)
    ratio = float(np.median(means[0] / means[1]))
    drift = 100 * (np.median(pairs[:, :, 1] / pairs[:, :, 0], axis=1) - 1)
    return dict(abba_ms=blocks.tolist(), a_ms=float(np.median(pairs[0])),
                b_ms=float(np.median(pairs[1])), ratio_a_over_b=ratio,
                speedup_b_over_a=1 / ratio, a_drift_pct=float(drift[0]),
                b_drift_pct=float(drift[1]), drift_pct=float(np.max(np.abs(drift))))


def _op_times(records, iters):
    """Link copy definitions to the second dense operand independently of event order."""
    copies, aliases, weights = {}, {}, set()
    custom_us, dispatches = 0., 0
    # HLO operands may carry a type, shape and tiled layout, each with commas.
    operand = r"\s*(?:\w+\[[^\]]*\](?:\{[^}]*\})?\s+)?%?([\w.-]+)\s*"
    for row in records:
        op = row["op_name"].lower().strip().removeprefix("root ")
        lhs, _, rhs = op.partition("=")
        name = lhs.strip().removeprefix("%")
        if name.startswith("jit_"):
            continue
        if re.fullmatch(r"copy(?:\.\d+)?", name):
            copies[name] = copies.get(name, 0.) + row["gpu_us"]
            continue
        call = re.search(r"(?:^|\s)(bitcast|reshape|tpu_custom_call|custom-call)\s*\(", rhs)
        if call and call[1] in ("bitcast", "reshape"):
            arg = re.match(operand + r"\)", rhs[call.end():])
            aliases.setdefault(name, set()).add(arg[1] if arg else None)
            continue
        if not (re.fullmatch(r"(?:w8a8_dense(?:_split_k)?|tpu_custom_call)(?:\.\d+)?", name)
                or call and (call[1] == "tpu_custom_call"
                             or re.search(r'\bcustom_call_target\s*=\s*"tpu_custom_call"', rhs))):
            continue
        custom_us += row["gpu_us"]  # Already aggregated over occurrences.
        dispatches += row.get("dispatch_count", 1)
        args = call and re.match(operand + "," + operand + r"(?=[,)])", rhs[call.end():])
        weights.add(args[2] if args else None)
    def source(name):
        seen = set()
        while name in aliases:
            if name in seen or len(aliases[name]) != 1:
                return None
            seen.add(name)
            name, = aliases[name]
        if name and re.fullmatch(r"(?:bitcast|reshape|copy)(?:\.\d+)?", name) and name not in copies:
            return None  # Missing definition. Do not claim that this arm eliminated a copy.
        return name

    sources = {source(w) for w in weights}
    copy_us = sum(copies.values())
    weight_us = sum(copies.get(w, 0.) for w in sources)
    return dict(copy_us_per_iter=copy_us / iters, weight_copy_us_per_iter=weight_us / iters,
                other_copy_us_per_iter=(copy_us - weight_us) / iters,
                weight_operand_identified=bool(sources) and None not in sources,
                custom_call_us_per_iter=custom_us / iters, custom_call_dispatch_count=dispatches)


def _profile(ctx, name, fn, report):
    from .counter_capture import capture_live_xprof_trace

    if ctx.skip_xprof:
        return []
    training = name == "training"
    iters = 1 if ctx.quick or training else 3
    mode = "in_situ_whole_graph" if training else "hot_isolated_invalid"
    trace = dict(trace_dir_wiped=False, profile_iters=iters, capture_mode=mode)
    ctx.traces.append(trace)
    report.setdefault("xprof", {})[name] = trace
    try:
        data = capture_live_xprof_trace(fn, op_name=name, capture_mode=mode,
                                        warmup_iters=0, profile_iters=iters)
        records = data.pop("records")
        trace.update(data)
        rows = [r.to_dict() for r in records]
        if training:
            trace["tpu_events_count"] = report["tpu_events_count"] = len(rows)
            if not ctx.interpret and not rows:
                raise RuntimeError("training XProf captured no TPU events")
        top = sorted(rows, key=lambda r: r["gpu_us"], reverse=True)[:20]
        trace.update(_op_times(rows, iters), total_records=len(rows),
                     records=[dict(op_name=r["op_name"][:240], gpu_us=r["gpu_us"]) for r in top])
        if not (trace["trace_dir_wiped"] and trace["xplane_files"] and trace["xplane_bytes"]
                and trace["planes"] and (ctx.interpret or trace["tpu_plane_found"])):
            raise RuntimeError("incomplete XProf trace or cleanup")
        if not ctx.interpret and not training and trace["custom_call_dispatch_count"] != iters:
            raise RuntimeError(f"expected {iters} dense dispatches, got {trace['custom_call_dispatch_count']}")
        trace["verdict"] = "✓"
        return rows
    except Exception as exc:
        trace.update(_failure(exc))
        raise


def _tile():
    from ...dsl import SharedPrefixAttnTile
    from .kernels.cascade_attn import validate_shared_prefix_tile

    tile = SharedPrefixAttnTile(
        "shared_prefix_verify", shared_only=False, kv_tile=128, q_rows_per_tile=16,
        require_positive_prefix_span=True, prefix_kv_splits=4,
        suffix_mode="stream_grouped_cascade", partial_accum_dtype="f32")
    validate_shared_prefix_tile(tile, prefix_len=1)
    return tile


def _tree_mask(s):
    # The last four tokens have parents (-1, 0, 0, 2).
    mask = np.ones((4, s), bool)
    mask[:, -4:] = ((1, 0, 0, 0), (1, 1, 0, 0), (1, 0, 1, 0), (1, 0, 1, 1))
    return mask


def _training_program(ctx):
    """Return abstract FP32 master/state inputs so full TPU exports need no device allocations."""
    import jax
    import jax.numpy as jnp
    from selkie import train_sim
    from selkie.autodiff import OptimizerSpec, _register_remat_verifier, build_training_graph
    from selkie.lower.checkpointing import _verify_remat_accounting, solve_remat
    from selkie.lower.sharding import default_interconnect, solve_sharding, valid
    from selkie.models.llama import decoder_fixture
    from selkie.target import TPU_HARDWARE_PROFILES
    from .train_emit import build_jax_training_step, hybrid_optimizer_step_jax

    # The remote TPU-only package omits the top-level catalog initialization.
    _register_remat_verifier(_verify_remat_accounting)
    train_sim._register_remat_solver(solve_remat)
    train_sim._register_sharding_solver(solve_sharding, default_interconnect, valid)
    small = ctx.arch == "v5e"
    config = spec = decoder_fixture(
        width=64 if ctx.quick else (384 if small else 512),
        vocab=256 if ctx.quick else 8192, max_len=64 if ctx.quick else (1024 if small else 2048))
    cfg = train_sim.TrainingConfig(batch_size=1, seq_len=config.max_len,
                                   opt=OptimizerSpec(param_dtype="f32", pe6_dtype="f32"))
    graph = build_training_graph(spec, batch_size=cfg.batch_size, seq_len=cfg.seq_len,
                                 loss=cfg.loss, opt=cfg.opt)
    profile = TPU_HARDWARE_PROFILES[f"tpu_{ctx.arch}_1"]
    sim = train_sim.simulate_training(spec, profile, cfg)
    differentiate = build_jax_training_step(graph, sim.remat_plan, sim.sharding_plan,
                                             arch=ctx.arch, interpret=ctx.interpret, return_counts=True)

    def update(params, grads, state, counts, loss):
        return hybrid_optimizer_step_jax(params, grads, state, graph.opt, counts,
                                           graph=graph, loss=loss)

    def train_step(params, state, tokens, labels):
        loss, grads, counts = differentiate(params, tokens, labels)
        updated, state, metrics = update(params, grads, state, counts, loss)
        return updated, state, loss, metrics

    params = {w.name: jax.ShapeDtypeStruct(w.shape, jnp.float32) for w in graph.canonical_weights}
    tokens = jax.ShapeDtypeStruct((cfg.batch_size, cfg.seq_len), jnp.int32)
    counts = {k: jax.ShapeDtypeStruct((params[k].shape[0],), jnp.float32)
              for g in graph.optimizer_groups if g.bucket == "split256_banks" for k in g.weights}
    _, state, _ = jax.eval_shape(update, params, params, None, counts, 0.)
    return config, graph, cfg, profile, sim, train_step, (params, state, tokens, tokens)


def _training_inputs(ctx, config, args):
    import jax

    rng = np.random.default_rng(73)
    weights, state, tokens, _ = args

    def put(x):
        return jax.device_put(x, ctx.device, may_alias=False)

    def init(name, shape):
        if name.endswith("norm.weight"):
            return np.ones(shape, np.float32)
        if len(shape) == 1:
            return np.zeros(shape, np.float32)
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(.5 / np.sqrt(shape[-1]))

    params = {k: put(init(k, w.shape)) for k, w in weights.items()}
    # Each donated leaf needs its own buffer, including the initial EMA snapshots.
    opt = jax.tree.map(lambda w: put(np.zeros(w.shape, w.dtype)), dict(state, ema=()))
    opt["ema"] = tuple(jax.tree.map(put, params) for _ in state["ema"])
    ids = rng.integers(2, config.vocab, (tokens.shape[0], tokens.shape[1] + 1), dtype=np.int32)
    return jax.block_until_ready((params, opt, put(ids[:, :-1]), put(ids[:, 1:])))


def _training_family(name):
    """Map specific training scopes before generic fused arithmetic names."""
    # Operand names on the RHS can refer to a different kernel family.
    name = name.lower().split("(", 1)[0].strip()
    if name.startswith(("jit_", "%jit_")):
        return None
    # Named train_emit panels take precedence over any enclosing scope.
    for panel, family in (
        ("swiglu_vjp", "vector_norm_act"),
        ("signed_rms_vjp", "vector_norm_act"),
        ("online_ce_vjp", "ce_loss"),
    ):
        if panel in name:
            return family
    for family, pattern in (
        ("opt_pe6_adam", r"pe6|adam|(?<![a-z])opt(?:imizer)?(?![a-z])"),
        ("ce_loss", r"cross_?entropy|softmax|(?<![a-z])ce(?![a-z])"),
        ("moe_gemm", r"moe|ragged"),
        ("attention", r"attn|attention"),
        ("dense_gemm", r"dense|dot|matmul|gemm"),
        ("vector_norm_act", r"norm|silu|swiglu|(?<![a-z])add(?![a-z])"),
    ):
        if re.search(pattern, name):
            return family
    return None


def _training_calibration(rows, profile, spec, cfg, result):
    from selkie.counters import KernelCounterRecord, ResidualCalibrator, validate_counter_records
    from selkie.train_sim import simulate_training

    records = []
    for row in rows:
        family = _training_family(row["op_name"])
        if family:
            records.append(KernelCounterRecord.from_dict(dict(row, kernel_family=family)))
    total_us = sum(row["gpu_us"] for row in rows)
    matched_us = sum(record.gpu_us for record in records)
    coverage = matched_us / total_us if total_us else 0.
    result.update(matched_time_us=matched_us, total_device_time_us=total_us,
                  attribution_coverage=coverage, tpu_events_count=len(rows),
                  matched_records=len(records), unmatched_records=len(rows) - len(records),
                  total_records=len(rows), calibration_status="no_matched_family_records",
                  calibrated_accepted=False, rejection_reason="no_matched_family_records", before_mape_pct=None,
                  after_mape_pct=None, family_scales={}, calibrated_step_ms=None)
    if not records:
        return
    if coverage < .50:
        result.update(calibration_status="insufficient_attribution_coverage",
                      rejection_reason="insufficient_attribution_coverage")
        return
    accepted, rejected = validate_counter_records(records, profile)
    result.update(validated_records=len(accepted), rejected_records=len(rejected))
    if not accepted:
        result.update(calibration_status="validation_rejected",
                      rejection_reason=sorted({why for _, check in rejected for why in check.reasons}))
        return
    fit = ResidualCalibrator(profile).fit_training_overlay(accepted, spec, cfg)
    replay = simulate_training(spec, profile, cfg, coeffs=fit.updated_coeffs)
    result.update(calibration_status="accepted" if fit.accepted else "rejected",
                  calibrated_accepted=fit.accepted, rejection_reason=fit.rejection_reason,
                  before_mape_pct=fit.before_mape_pct, after_mape_pct=fit.after_mape_pct,
                  family_scales=fit.family_scales, calibrated_step_ms=replay.step_ms)


def _train_steps(ctx, result):
    import jax
    from dataclasses import asdict

    config, graph, cfg, profile, sim, step, args = _training_program(ctx)
    result.update(
        config={k: v for k, v in asdict(config).items() if not k.startswith("_")},
        batch_size=cfg.batch_size, seq_len=cfg.seq_len, param_count=graph.total_params,
        param_dtype="float32", simulator_param_dtype=cfg.opt.param_dtype,
        gradient_bytes=sim.grad_bytes, simulated_activation_peak_bytes=sim.act_peak_bytes,
        simulated_peak_bytes=sim.peak_mem_bytes, raw_step_ms=sim.step_ms,
        raw_breakdown_ms=dict(sim.breakdown_ms), logical_train_sim_flops=sim.total_flops,
        achieved_mxu_tflops_basis="logical_train_sim_flops_per_fenced_s")
    start = time.perf_counter()
    executable = jax.jit(step, donate_argnums=(0, 1)).lower(*args).compile()
    result["compile_ms"] = 1000 * (time.perf_counter() - start)
    try:
        buffers = executable.memory_analysis()
    except (AttributeError, NotImplementedError):
        buffers = None
    if buffers is not None:
        result.update(compiled_argument_bytes=buffers.argument_size_in_bytes,
                      compiled_output_bytes=buffers.output_size_in_bytes,
                      compiled_temp_bytes=buffers.temp_size_in_bytes,
                      compiled_alias_bytes=buffers.alias_size_in_bytes)
        result["compiled_buffer_bytes"] = (buffers.argument_size_in_bytes + buffers.output_size_in_bytes
                                           + buffers.temp_size_in_bytes - buffers.alias_size_in_bytes)
        guard_gib = 8 if ctx.arch == "v5e" else 16
        if not ctx.interpret and result["compiled_buffer_bytes"] >= guard_gib << 30:
            raise MemoryError(f"compiled training footprint exceeds the {guard_gib} GiB guard")
    params, opt, tokens, labels = _training_inputs(ctx, config, args)

    result.update(param_bytes=_bytes(params), optimizer_bytes=_bytes(opt),
                  input_bytes=_bytes((tokens, labels)))

    def run():
        nonlocal params, opt
        params, opt, loss, metrics = executable(params, opt, tokens, labels)
        return params, opt, loss, metrics

    losses, finite, timings = [], [], []
    for i in range(ctx.warmup + ctx.iters):
        start = time.perf_counter()
        loss, metrics = jax.block_until_ready(run())[2:]
        elapsed = 1000 * (time.perf_counter() - start)
        if i >= ctx.warmup:
            timings.append(elapsed)
        losses.append(loss)
        finite.append(metrics["finite"])
    step_ms = float(np.median(timings))
    losses, finite = jax.device_get((losses, finite))
    result.update(finite=bool(np.all(finite) and np.isfinite(losses).all()),
                  step_ms=step_ms, step_samples_ms=timings, tok_s=cfg.batch_size*cfg.seq_len*1000/step_ms,
                  achieved_mxu_tflops=sim.total_flops/(1e9*step_ms), memory_stats=_memory(ctx),
                  raw_error_pct=100*(sim.step_ms/step_ms - 1), raw_mape_pct=100*abs(sim.step_ms/step_ms - 1))
    if not result["finite"]:
        raise FloatingPointError("nonfinite training loss, gradient or optimizer state")
    result.update(loss_initial=float(losses[0]), loss_final=float(losses[-1]),
                  loss_initial_bpb=float(losses[0])*.37270415, loss_final_bpb=float(losses[-1])*.37270415)
    profiled = []

    def profile_step():
        outputs = run()
        profiled.append((outputs[2], outputs[3]["finite"]))
        return outputs

    records = _profile(ctx, "training", profile_step, result)
    for value, valid in jax.device_get(profiled):
        if not valid or not np.isfinite(value):
            result["finite"] = False
            raise FloatingPointError("nonfinite profiled training step")
        result["profiled_loss_bpb"] = float(value) * .37270415
    _training_calibration(records, profile, graph.spec, cfg, result)
    if ctx.skip_xprof:
        result.update(calibration_status="skipped", rejection_reason="--skip-xprof")


def _training(ctx, report):
    from ...target import TPU_HARDWARE_PROFILES

    # Keep the independent coda certificate available even on a failed training compile.
    try:
        _train_steps(ctx, report)
    finally:
        _masked_dw(ctx, TPU_HARDWARE_PROFILES[f"tpu_{ctx.arch}_1"], report)


def _masked_dw_certificate(ctx, profile):
    """Verify the half-prompt slice independently of the timed weight products."""
    from selkie.algebra.fidelity import FidelityTier
    from selkie.dsl import AlgebraicExposurePolicy, AlgebraicRuleId, ObservableContract
    from selkie.lower import algebraic_exposure as exposure
    from selkie.lower.causal_slice import specialize_causal_slice
    from selkie.models.llama import decoder_fixture
    from selkie.verifier import verify_algebraic_exposure_soundness

    b, t, d = (1, 128, 128) if ctx.quick else (8, 1024, 512)
    spec = decoder_fixture(width=d, max_batch=b, max_len=t+1)
    contract = ObservableContract("train_fwd_bwd", t, streams=b, finite_scope="declared",
                                  labels=(1 << t) - (1 << (t // 2)),
                                  safety=((spec.ops[0].outputs[0].name, (1 << t) - 1),))
    plan = specialize_causal_slice(spec, contract)
    tier = FidelityTier.REAL_EXACT_BOUNDED_FP
    policy = AlgebraicExposurePolicy(2, tier, "gradients", .02, finite_vjp=True)
    cert = exposure.expose_algebraic_dead_work(
        spec, plan, policy, cost_profile=exposure.cost_profile_from_target(profile),
        allow_real_exact_bounded_fp=True)
    credits = verify_algebraic_exposure_soundness(
        spec, plan, contract, cert, allow_real_exact_bounded_fp=True)
    dims = {w.operand: w.dimensions[1] for w, _ in credits}
    expected = {f"l1.{name}_proj": shape for name, shape in (
        ("gate", (4*d, d)), ("up", (4*d, d)), ("down", (d, 4*d)), ("o", (d, d)))}
    if (not cert.verified or dims != expected or
            any(w.rule_id is not AlgebraicRuleId.MASKED_DW or w.fidelity is not tier
                or w.dimensions[0] != contract.labels for w, _ in credits)):
        raise ValueError("expected certified half-prompt decoder weight products")
    rows = b * t
    flops = sum(2*rows*n*k for n, k in dims.values())
    if sum(delta.flops for _, delta in credits) != flops // 2:
        raise ValueError("masked dW timing geometry disagrees with verified FLOPs")
    return dims, dict(
        batch_size=b, seq_len=t, rows=rows, live_rows=rows//2, d=d, f_trunk=4*d, f_dense=4*d,
        operands=list(dims), verified=True, fidelity="RealExactBoundedFP",
        envelope=max(w.envelope for w, _ in credits), x_dtype="bf16", dy_dtype="fp32",
        accum_dtype="fp32", flops_dense=flops, flops_compact=flops//2,
        avoided_input_bytes=exposure.masked_dw_avoided_input_bytes(cert, plan))


def _masked_dw(ctx, profile, report):
    """Time identical BF16 activations and FP32 cotangents on both paths."""
    import jax
    import jax.numpy as jnp

    dims, receipt = _masked_dw_certificate(ctx, profile)
    rows, half = receipt["rows"], receipt["live_rows"]
    rng = np.random.default_rng(74)

    def operands(n, k):
        # Flatten time first, keeping the live suffix of all streams contiguous.
        dy = rng.standard_normal((rows, n), dtype=np.float32) * .05
        dy[:half] = 0
        x = rng.standard_normal((rows, k), dtype=np.float32) * .05
        return jax.device_put((dy, x.astype(jnp.bfloat16)), ctx.device)

    pairs = tuple(operands(n, k) for n, k in dims.values())
    input_bytes = _bytes(pairs)
    if input_bytes // 2 != receipt["avoided_input_bytes"]:
        raise ValueError("masked dW operands disagree with verified input traffic")

    def products(start, pairs):
        return tuple(jnp.matmul(dy[start:].T, x[start:], preferred_element_type=jnp.float32)
                     for dy, x in pairs)

    execute = jax.jit(products, static_argnums=0)

    def dense():
        return execute(0, pairs)

    def compact():
        return execute(half, pairs)

    reference, actual = jax.device_get((dense(), compact()))
    errors = _errors(actual, reference)
    if errors["max_abs_err"] > 1e-4:
        raise ValueError(f"masked dW parity failed {errors}")
    report["masked_dw"] = dict(
        **receipt, **errors, input_bytes=input_bytes, output_bytes=_bytes(actual),
        a="masked_dw_compact", b="dense_dw_full", **_abba(ctx, compact, dense),
        memory_stats=_memory(ctx))


def _compiled(fn, *args, **kwargs):
    import jax

    args, kwargs = jax.block_until_ready(jax.device_put((args, kwargs)))
    compiled = jax.jit(fn).lower(*args, **kwargs).compile()
    return partial(compiled, *args, **kwargs)


def _compare(ctx, row, a, b, tol):
    # First invocation and the host comparison are outside both timing windows.
    row.update(_errors(a(), b()), tol_abs=tol)
    if row["max_abs_err"] > tol:
        raise ValueError(f"maximum absolute error exceeds {tol}")
    row.update(_abba(ctx, a, b), memory_stats=_memory(ctx))


def _sanitize(receipt):
    """Retain usable metrics even when the backend reports a nonfinite scalar."""
    warnings = []

    def visit(value, path):
        if isinstance(value, dict):
            return {k: visit(v, f"{path}.{k}") for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [visit(v, f"{path}[{i}]") for i, v in enumerate(value)]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            warnings.append(f"Replaced nonfinite {path} with null")
            return None
        return value

    clean = visit(receipt, "receipt")
    if warnings:
        clean.setdefault("warnings", []).extend(warnings)
    return clean, warnings


def _attempt(report, key, fn):
    row = report[key] = {}
    try:
        fn(row)
        row["verdict"] = "✓"
    except Exception as exc:
        row.update(_failure(exc))
    # A bad third-party metric must never prevent atomic publication of the
    # remaining receipts, even if it came from an already failed benchmark.
    try:
        row, warnings = _sanitize(row)
        if warnings and row["verdict"] == "✓":
            row.update(_failure(ValueError(warnings[0])))
        json.dumps(row, allow_nan=False)
        report[key] = row
    except (TypeError, ValueError) as exc:
        report[key] = _failure(exc)
    return report[key]["verdict"] == "✓"


def _dense_pair(ctx, row, m, split, fused):
    import jax
    from .kernels.w8a8_dense import pack_w8a8_weight, w8a8_dense

    k = n = 256 if ctx.quick else 4096
    rng = np.random.default_rng(917)
    x = (rng.standard_normal((m, k), dtype=np.float32) if fused
         else rng.integers(-128, 128, (m, k), dtype=np.int8))
    scale = rng.uniform(.001, .01, n).astype(np.float32) if fused else None
    w = jax.device_put(rng.integers(-128, 128, (n, k), dtype=np.int8))
    packed = pack_w8a8_weight(w, arch=ctx.arch, m_hint=m, split_k=split, fused=fused)
    dense = partial(w8a8_dense, arch=ctx.arch, interpret=ctx.interpret, split_k=split)
    a = _compiled(dense, x, packed, weight_scale=scale)
    b = _compiled(dense, x, w, weight_scale=scale)
    row.update(shape=[m, n, k], split_k=split, fused=fused, a="prepacked", b="raw",
               raw_weight_bytes=w.nbytes, packed_weight_bytes=_bytes(packed),
               activation_bytes=x.nbytes, weight_scale_bytes=_bytes(scale))
    _compare(ctx, row, a, b, 1e-4 if fused else 0.)
    if not ctx.skip_xprof:
        failures = []
        for name, fn in (("raw", b), ("prepacked", a)):
            try:
                _profile(ctx, name, fn, row)
            except Exception as exc:
                failures.append(str(exc))
        if failures:
            raise RuntimeError(", ".join(failures))
        traces = row["xprof"]
        raw, pre = (traces[name]["weight_copy_us_per_iter"] for name in ("raw", "prepacked"))
        known = all(t["weight_operand_identified"] for t in traces.values())
        row["copy_eliminated_pct"] = 100 * (1 - pre / raw) if known and raw else None


def _dense(ctx, report):
    pairs = report["pairs"] = {}
    for m, suffix, split, fused in ((512, "", 1, False), (128, "_sk2", 2, False),
                                    (8, "_fused", 1, True)):
        name = f"w8a8_dense_{m}x4096x4096{suffix}_prepacked_vs_raw"
        rows = min(16, m) if ctx.quick else m
        _attempt(pairs, name, partial(_dense_pair, ctx, m=rows, split=split, fused=fused))
    if any(row["verdict"] == "✗" for row in pairs.values()):
        raise RuntimeError("one or more dense pairs failed")


def _cascade_pair(ctx, row, shape, fp8, tree):
    import jax.numpy as jnp
    from .kernels.cascade_attn import lower_shared_prefix_attn_tile
    from .kernels.flash_attn_fp8_kv import flash_attn_fp8_kv

    batch, m, heads, kv, d, p, s = shape
    rng = np.random.default_rng(453)

    def cache(scale, *dims):
        data = rng.standard_normal((*dims, kv, d), dtype=np.float32)
        if fp8:
            return (data * scale).astype(jnp.float8_e4m3fn).view(np.uint8)
        return data.astype(jnp.bfloat16)

    q = rng.standard_normal((batch, m, heads, d), dtype=np.float32)
    pk, pv = cache(16, p), cache(32, p)
    sk, sv = cache(16, batch, s), cache(32, batch, s)
    pm = np.arange(p) < p - 7 if tree else None
    suffix = _tree_mask(s) if tree else np.arange(s) <= s - m + np.arange(m)[:, None]
    sm = np.broadcast_to(suffix, (batch, m, s))
    shared = np.broadcast_to(True if pm is None else pm, (batch, m, p))
    mask = np.concatenate((shared, sm), axis=2)

    def stock(prefix, private):
        return np.concatenate((np.broadcast_to(prefix, (batch, *prefix.shape)), private), axis=1)

    opts = dict(arch=ctx.arch, interpret=ctx.interpret)
    cascade = lower_shared_prefix_attn_tile(_tile(), **opts)
    a = _compiled(cascade, q, pk, pv, sk, sv, prefix_mask=pm, suffix_mask=sm)
    b = _compiled(partial(flash_attn_fp8_kv, **opts), q, stock(pk, sk), stock(pv, sv), mask)
    row.update(shape=dict(B=batch, M=m, H=heads, KV=kv, D=d, P=p, S=s),
               a="cascade", b="flash_attn_fp8_kv", prefix_kv_splits=4,
               dtype="uint8_e4m3fn" if fp8 else "bfloat16", tree=tree, prefix_masked=pm is not None,
               prefix_kv_bytes_cascade=pk.nbytes + pv.nbytes,
               prefix_kv_bytes_stock=batch * (pk.nbytes + pv.nbytes),
               suffix_kv_bytes=sk.nbytes + sv.nbytes, query_bytes=q.nbytes,
               mask_bytes_cascade=_bytes(pm) + sm.nbytes, mask_bytes_stock=mask.nbytes)
    _compare(ctx, row, a, b, 1e-4)


def _cascade(ctx, report):
    pairs = report["pairs"] = {}
    for name, batch, p, s, fp8, tree in (
        ("cascade_b32_m4_p4096_s256_u8", 32, 4096, 256, True, False),
        ("cascade_b16_m4_p4096_s256_bf16", 16, 4096, 256, False, False),
        ("cascade_ragged_tree_b16_m4_p1025_s137_bf16", 16, 1025, 137, False, True),
    ):
        shape = (batch, 4, 16, 4, 128, p, s)
        if ctx.quick:
            shape = (2, 4, 4, 2, 128, 137, 73) if tree else (4, 4, 8, 2, 128, 256, 64)
        _attempt(pairs, name, partial(_cascade_pair, ctx, shape=shape, fp8=fp8, tree=tree))
    if any(row["verdict"] == "✗" for row in pairs.values()):
        raise RuntimeError("one or more cascade pairs failed")


_VERIFY_PARENTS = (-1, 0, 0, 2)
_ACCEPT_PATH = (0, 2, 3, -1)


def _serving_step(ctx, cascade, x, weights, cache, mask, states=()):
    """A stack of residual verification blocks with independent layer weights and caches."""
    import jax
    import jax.numpy as jnp
    from .kernels.cascade_attn import cascade_prefix_attn_pass1, cascade_prefix_attn_pass2
    from .kernels.chunked_gated_deltanet import commit_delta, verify_delta
    from .kernels.flash_attn_fp8_kv import flash_attn_fp8_kv
    from .kernels.ragged_gmm_moe import ragged_gmm_moe
    from .kernels.w8a8_dense import w8a8_dense

    opts = dict(arch=ctx.arch, interpret=ctx.interpret)
    b, m, d = x.shape
    kv = cache[0][-1].shape[-2]
    tile = _tile()
    partials, delta, moe = [], [], []

    def project(a, operands):
        w, scale = operands
        return w8a8_dense(a.reshape(b*m, -1), w, weight_scale=scale, **opts)

    def append(plane, new, scale):
        codes = (new * scale).astype(jnp.float8_e4m3fn).view(jnp.uint8)
        return jnp.concatenate((plane[:, :-m], codes), axis=1)

    for i, (dense, experts) in enumerate(weights):
        q, k, v = (project(x, w).reshape(b, m, -1, 128) for w in dense[:3])
        sk, sv = cache[i][-2:]
        sk, sv = append(sk, k, 16), append(sv, v, 32)
        if cascade:
            # Expose both passes of cascade_prefix_attn for verified partial-buffer teardown.
            pk, pv = cache[i][:2]
            splits = cascade_prefix_attn_pass1(
                q, pk, pv, prefix_kv_splits=tile.prefix_kv_splits, **opts)
            partials.append(splits)
            attention = cascade_prefix_attn_pass2(q, splits, sk, sv, mask, **opts)
        else:
            attention = flash_attn_fp8_kv(q, sk, sv, mask, **opts)
        if experts:
            # Reuse grouped projections for the recurrent branch. Normalize before repeat.
            group = q.shape[2] // kv
            query = q.reshape(b, m, kv, group, 128).mean(axis=3)
            gates = jnp.full(q.shape[:3], .5, jnp.float32)
            inputs = (_unit_rows(query), _unit_rows(k), jnp.repeat(v, group, axis=2),
                      -.1 * gates, gates)
            y, journal = verify_delta(states[i], *inputs, parents=_VERIFY_PARENTS, **opts)
            committed = commit_delta(states[i], journal, _ACCEPT_PATH, parents=_VERIFY_PARENTS, **opts)
            delta.append((inputs, y, journal[1:], committed))
            attention = attention + y
        x = x + project(attention, dense[3]).reshape(b, m, d)
        if experts:
            router, panels = experts
            rows = x.reshape(b*m, d)
            logits, ids = jax.lax.top_k(rows @ router, 2)
            routed = ragged_gmm_moe(rows, panels, ids, jax.nn.softmax(logits), **opts)
            moe.append(routed)
            x = x + routed.reshape(b, m, d)
    return x, tuple(partials), tuple(delta), tuple(moe)


def _unit_rows(x):
    import jax
    import jax.numpy as jnp
    return x * jax.lax.rsqrt(jnp.sum(x*x, axis=-1, keepdims=True) + 1e-8)


def _check_serving_delta(ctx, state, results):
    """Independent dense recurrence for every node, plus a poisoned rejected sibling."""
    import jax.numpy as jnp
    from .kernels.chunked_gated_deltanet import commit_delta

    (q, k, v, decay, beta), y, (u, gamma), committed = results
    group = v.shape[2] // k.shape[2]
    states = {-1: state}
    outputs = []
    for i, parent in enumerate(_VERIFY_PARENTS):
        prior = states[parent] * jnp.exp(decay[:, i, :, None, None])
        key = jnp.repeat(k[:, i], group, axis=1)[:, :, None, :]
        query = jnp.repeat(q[:, i], group, axis=1)[:, :, None, :]
        innovation = beta[:, i, :, None] * (v[:, i] - jnp.sum(prior*key, axis=-1))
        states[i] = prior + innovation[..., None]*key
        outputs.append(jnp.sum(states[i]*query, axis=-1))
    poisoned = tuple(a.at[:, 1].set(jnp.nan) for a in (k, u, gamma))
    rejected = commit_delta(state, poisoned, _ACCEPT_PATH, parents=_VERIFY_PARENTS,
                            arch=ctx.arch, interpret=ctx.interpret)
    return (jnp.max(jnp.abs(y - jnp.stack(outputs, axis=1))),
            jnp.max(jnp.abs(committed - states[3])),
            jnp.max(jnp.abs(rejected - committed)))


def _serving_time(ctx, run, owner):
    for _ in range(max(ctx.warmup, 1)):
        _timed(run, owner)
    return sum(_timed(run, owner) for _ in range(ctx.iters)) / ctx.iters


def _serving_owner(receipts):
    """Collect evidence for every donation, including both canary episodes."""
    import jax
    from .wipe import TpuEpisodeWiper

    class ServingOwner(TpuEpisodeWiper):
        def __init__(self):
            super().__init__()
            self.arrays = {}

        def own(self, tree):
            super().own(tree)
            for x in jax.tree.leaves(tree):
                if isinstance(x, jax.Array):
                    self.arrays[id(x)] = x
            return tree

        def wipe(self):
            try:
                super().wipe()
            finally:
                receipt = self.last_wipe_receipt
                receipt.update(buffers_registered=len(self.arrays),
                               all_deleted=all(x.is_deleted() for x in self.arrays.values()))
                receipts.append(receipt)
            self.arrays.clear()
            # A setup failure may have left only host storage. Preserve that
            # exception and let the aggregate gate reject absent device evidence.
            if receipt["buffers_registered"] and not (
                    receipt["passed"] and receipt["pointer_verified"] and receipt["all_deleted"]
                    and receipt["buffers_registered"] == receipt["buffers_wiped"]
                    and receipt["verify_zero_u64"] == 0):
                receipt["passed"] = False
                self.quarantined = True
                raise RuntimeError("serving buffer wipe verification failed")

    return ServingOwner()


def _episode_put(ctx, x):
    import jax
    import jax.numpy as jnp

    value = jax.device_put(x, ctx.device, may_alias=False)
    # CPU transfers can borrow aligned NumPy storage, defeating wipe donation.
    return jax.tree.map(jnp.copy, value) if ctx.interpret else value


def _serving_model(ctx, hybrid, episode, safety, result):
    import jax
    import jax.numpy as jnp
    from ml_dtypes import float8_e4m3fn
    from .kernels.chunked_gated_deltanet import chunked_gated_deltanet
    from .kernels.ragged_gmm_moe import pack_moe_weights_tpu
    from .kernels.w8a8_dense import pack_w8a8_weight

    layers, b, p, s = (2, 2, 256, 64) if ctx.quick else (4, 16, 4096, 256)
    m, width = 4, 128
    d, h, kv, f = (2048, 16, 4, 512) if hybrid else (4096, 32, 8, 14336)
    if ctx.quick:
        d, h, kv, f = 256, 4, 2, 128
    e = 4 if ctx.quick else 16
    geometry = dict(L=layers, B=b, M=m, P=p, S=s, d=d, H=h, KV=kv, D=width, F=f)
    if hybrid:
        geometry.update(E=e, top_k=2)
    rng = np.random.default_rng(947 + int(hybrid))
    transient = _serving_owner(safety["wipes"])

    put = partial(_episode_put, ctx)

    def normal(*shape):
        return put(rng.standard_normal(shape, dtype=np.float32))

    def q4(n, k):
        # Sample valid affine Q4 codes directly, avoiding an FP32 expert bank.
        words = rng.integers(2**32, size=(e, n, k//8), dtype=np.uint32)
        scale = np.full((e, n, k//64), .15 / k**.5, np.float16)
        return words, scale, -7.5 * scale

    def experts():
        panels = pack_moe_weights_tpu(q4(2*f, d), q4(d, f), arch=ctx.arch)
        return normal(d, e) / d**.5, put(panels)

    def cache_pair(*dims):
        shape = (*dims, kv, width)
        return tuple(episode.own(put((rng.standard_normal(shape, dtype=np.float32) * scale)
                                   .astype(float8_e4m3fn).view(np.uint8))) for scale in (16, 32))

    def raw(n, k):
        weight = put(rng.integers(-127, 128, size=(n, k), dtype=np.int8))
        return weight, jnp.full((n,), 1 / (74 * k**.5), jnp.float32)

    def packed(w, scale):
        return pack_w8a8_weight(w, arch=ctx.arch, fused=True, m_hint=b*m), scale

    dims = ((h*width, d), (kv*width, d), (kv*width, d), (d, h*width))
    raw_layers, packed_layers = [], []
    for _ in range(layers):
        dense = tuple(raw(*shape) for shape in dims)
        if not hybrid:
            raw_layers.append((dense, ()))
        packed_layers.append((tuple(packed(*w) for w in dense), experts() if hybrid else ()))
    cache = tuple((*cache_pair(p), *cache_pair(b, s)) for _ in range(layers))
    x = episode.own(normal(b, m, d))
    mask = episode.own(put(np.broadcast_to(_tree_mask(s), (b, m, s))))
    result.update(geometry=geometry, parameter_bytes=_bytes(packed_layers), kv_cache_bytes=_bytes(cache),
                  qkvo_int8_bytes=_bytes([w.data for dense, _ in packed_layers for w, _ in dense]))
    result["parameter_and_kv_bytes"] = result["parameter_bytes"] + result["kv_cache_bytes"]
    states = ()
    if hybrid:
        # Time S tokens of prefill per layer separately. Each verify starts from its own final state.
        result["scope"] = "Q/K/V/O + cascade + grouped DeltaNet + packed Q4 SwiGLU MoE"
        inputs = tuple(
            (episode.own(jnp.zeros((b, h, width, width), jnp.float32)),
             episode.own(_unit_rows(normal(b, s, kv, width))),
             episode.own(_unit_rows(normal(b, s, kv, width))),
             episode.own(normal(b, s, h, width)),
             episode.own(jnp.full((b, s, h), -.05)), episode.own(jnp.full((b, s, h), .5)))
            for _ in range(layers))

        @jax.jit
        def prefill(args):
            return tuple(chunked_gated_deltanet(*a, arch=ctx.arch, interpret=ctx.interpret)
                         for a in args)

        states = tuple(state for _, state in episode.own(prefill(inputs)))
        result["deltanet_state_bytes"] = _bytes(states)
        result["prefill_deltanet_ms"] = _serving_time(ctx, lambda: prefill(inputs), transient)

    # Bind only immutable weights. The canary and benchmark use the same executable.
    weights = tuple(packed_layers)
    args = (x, cache, mask, states)
    jax.block_until_ready((args, weights))
    executor = jax.jit(partial(_serving_step, ctx, True)).lower(
        x, weights, cache, mask, states).compile()

    def step(inputs):
        tokens, kv_cache, tree_mask, recurrent = inputs
        return executor(tokens, weights, kv_cache, tree_mask, recurrent)

    candidate = partial(step, args)
    y, partials, delta, moe = episode.own(candidate())
    safety["canary"] = transient.run_two_episode_canary(step, lambda: jax.tree.map(jnp.copy, args))
    if hybrid:
        ms = _serving_time(ctx, candidate, transient)
        check = jax.jit(lambda state, outputs: _check_serving_delta(ctx, state, outputs))
        errors = np.asarray([check(st, out) for st, out in zip(states, delta, strict=True)])
        verify, commit, poison = map(float, errors.max(axis=0))
        finite = all(bool(jnp.all(jnp.isfinite(a))) for a in (*moe, y))
        result.update(verify_delta_max_abs_err=verify if np.isfinite(verify) else None,
                      commit_delta_max_abs_err=commit if np.isfinite(commit) else None,
                      commit_delta_nan_rejected_max_abs_err=poison if np.isfinite(poison) else None,
                      commit_delta_nan_rejected_pass=poison <= 1e-4, moe_output_finite=finite)
        if not finite or not np.all(errors <= 1e-4):
            raise ValueError("hybrid serving parity or finiteness check failed")
    else:
        # Give FlashAttention an already materialized private KV cache for every request.
        def expand(pk, pv, sk, sv):
            return tuple(episode.own(jnp.concatenate((jnp.broadcast_to(a, (b, *a.shape)), z), axis=1))
                         for a, z in ((pk, sk), (pv, sv)))

        full = tuple(expand(*layer) for layer in cache)
        full_mask = episode.own(jnp.pad(mask, ((0, 0), (0, 0), (p, 0)), constant_values=True))
        baseline = _compiled(partial(_serving_step, ctx, False), x, tuple(raw_layers), full, full_mask)

        expected = episode.own(baseline())[0]
        err = float(jnp.max(jnp.abs(expected - y)))
        if not err <= .005:
            raise ValueError(f"raw Flash vs packed cascade max_abs_err={err}")
        paired = _abba(ctx, candidate, baseline, owner=transient)
        ms = paired["a_ms"]
        result.update(paired, max_abs_err=err, tol_abs=.005, baseline_kv_cache_bytes=_bytes(full),
                      baseline_parameter_bytes=_bytes(raw_layers),
                      scope="representative Q/K/V/O attention stack, excludes MLP",
                      a="prepacked W8A8 + cascade", b="raw W8A8 + FlashAttention",
                      baseline_tok_s=b*m*1000 / paired["b_ms"])
    result.update(ms_per_step=ms, tok_s=b*m*1000 / ms, memory_stats=_memory(ctx),
                  episode_bytes=_bytes(tuple(episode.arrays.values())), cascade_partial_bytes=_bytes(partials))


def _serving(ctx, report, buffers):
    from .wipe import verify_zero_u64

    def run(hybrid, safety, result):
        episode = _serving_owner(safety["wipes"])
        host = episode.own_host(np.array([1., -0., np.nan], np.float32))
        try:
            _serving_model(ctx, hybrid, episode, safety, result)
        finally:
            try:
                episode.wipe()
            finally:
                safety["host_verify_zero_u64"] = verify_zero_u64(host)

    success = True
    for name, hybrid in (("llama3_8b", False), ("hybrid_moe_deltanet", True)):
        safety = buffers[name] = dict(wipes=[])
        success &= _attempt(report, name, partial(run, hybrid, safety))
    if not success:
        raise RuntimeError("one or more serving stacks failed")


def _algebraic_dead_work(ctx, report):
    """Compare full and compact launches, including output traffic in both arms."""
    import jax
    import jax.numpy as jnp
    from ...lower.execution_plan import select_shortlist_bucket
    from .emit import emit
    from .kernels.shortlist_w8a8 import pack_shortlist_ids_strict
    from .kernels.w8a8_dense import quantize_int8, w8a8_dense

    rng = np.random.default_rng(2812)
    options = dict(arch=ctx.arch, interpret=ctx.interpret)
    bind = partial(emit, **options)

    def normal(*shape):
        return rng.standard_normal(shape, dtype=np.float32) * .05

    def pair(name, full, compact, args, *, poisoned=None, expected_ids=None):
        row = report[name] = dict(a="full", b="compact")
        wipes = row["wipes"] = []
        with _serving_owner(wipes) as episode:
            episode.own_host((args, poisoned))

            def put(inputs):
                return episode.own(_episode_put(ctx, inputs))

            inputs = put(args)
            baseline_fn, compact_fn = (jax.jit(fn).lower(*inputs).compile() for fn in (full, compact))
            a, b = partial(baseline_fn, *inputs), partial(compact_fn, *inputs)
            baseline, result = episode.own(a()), episode.own(b())
            if name == "final_state":
                if result[0] is not None:
                    raise ValueError("unexpected DeltaNet history")
                baseline, result = baseline[1], result[1]
            if expected_ids is not None:
                valid = expected_ids >= 0

                def check(output):
                    scores, ids = episode.own_host(jax.tree.map(np.array, output))
                    np.testing.assert_array_equal(ids, expected_ids)
                    if not np.isneginf(scores[:, ~valid]).all():
                        raise ValueError("invalid shortlist score sentinel")
                    return episode.own_host(scores[:, valid])

                baseline, result = check(baseline), check(result)
                probe = check(episode.own(compact_fn(*put(poisoned))))
                row["poison_leaks"] = int(np.count_nonzero(probe != result))
                if row["poison_leaks"]:
                    raise ValueError("non-shortlist weight leaked")
            # _errors checks integer IDs exactly and rejects nonfinite values.
            row.update(_errors(result, baseline), tol_abs=1e-4)
            if row["max_abs_err"] > row["tol_abs"]:
                raise ValueError(f"{name} parity failure")
            row.update(_abba(ctx, a, b, owner=_serving_owner(wipes)))
        row["verdict"] = "✓"

    m, h, d = (65, 1, 16) if ctx.quick else (512, 8, 128)
    delta = (normal(1, h, d, d), *(normal(1, m, h, d) for _ in range(3)),
             -np.abs(normal(1, m, h)), np.full((1, m, h), .5, np.float32))
    pair("final_state", bind("chunked_gated_deltanet"),
         bind("chunked_gated_deltanet", final_state_only=True), delta)

    budget, m = (8, 8) if ctx.quick else (2048, 32)
    prefix = budget - m // 2
    s = prefix + m
    lengths = np.arange(prefix + 1, s + 1, dtype=np.int32)[None, :]
    lengths[0, -1] = 0
    attention = (normal(1, m, 2, 512), normal(1, s, 1, 256), normal(1, s, 1, 256),
                 normal(1, m, 4, 128), normal(1, s // 4, 128), lengths)
    pair("index_budget", bind("sparse_indexer_attn", budget=budget),
         bind("sparse_indexer_attn", budget=budget, prefix=prefix), attention)

    vocab, k, n = (256, 128, 5) if ctx.quick else (32768, 2048, 512)
    static = rng.integers(1, vocab, size=n, dtype=np.int32)
    fifo = np.array([0, static[0]+1, vocab+1], np.int32)
    count = n + len(fifo)
    ids = pack_shortlist_ids_strict(static, fifo, vocab, select_shortlist_bucket(count))
    x = normal(4, k)
    codes = rng.integers(-127, 128, (vocab, k), dtype=np.int8)
    scales = rng.uniform(.001, .01, vocab).astype(np.float32)
    dead = np.ones(vocab, bool)
    dead[static] = False
    bad_codes, bad_scales = codes.copy(), scales.copy()
    bad_codes[dead], bad_scales[dead] = -128, np.nan
    bad_scales[0] = np.inf

    def full_head(x, w, sw, packed):
        q, sx = quantize_int8(x)
        dense = w8a8_dense(q, w, sx, sw, **options).astype(jnp.bfloat16).astype(jnp.float32)
        logical = packed[:count]
        return jnp.where(logical >= 0, dense[:, jnp.maximum(logical, 0)], -jnp.inf), logical

    pair("shortlist_dot", full_head, bind("shortlist_w8a8", count=count),
         (x, codes, scales, ids), poisoned=(x, bad_codes, bad_scales, ids),
         expected_ids=ids[:count])


def _teardown(ctx, report, buffers, *, algebraic=None):
    """Combine serving and algebraic wipes while keeping the two serving canaries separate."""
    report.update(all_xprof_trace_dirs_wiped=all(t["trace_dir_wiped"] for t in ctx.traces),
                  xprof_captures=len(ctx.traces), serving_buffers=list(buffers))
    rows = [row for stack in buffers.values() for row in stack["wipes"]]
    groups = [] if algebraic is None else [
        algebraic.get(name, {}).get("wipes", ())
        for name in ("final_state", "index_budget", "shortlist_dot")
    ]
    rows.extend(row for group in groups for row in group)
    wipe = report["wipe"] = dict(wipe_count=len(rows), algebraic_wipe_count=sum(map(len, groups)),
                                 verify_zero_u64=0, host_verify_zero_u64=0)
    for key in ("buffers_registered", "buffers_wiped", "bytes_wiped", "host_buffers_wiped", "host_bytes_wiped"):
        wipe[key] = sum(row[key] for row in rows)
    for key in ("passed", "pointer_verified", "all_deleted"):
        wipe[key] = bool(rows) and all(row[key] for row in rows)
    for row in rows:
        wipe["verify_zero_u64"] |= row["verify_zero_u64"]
    for stack in buffers.values():
        wipe["host_verify_zero_u64"] |= stack.get("host_verify_zero_u64", 1)
    wipe["passed"] &= (all(groups) and wipe["buffers_registered"] == wipe["buffers_wiped"] > 0
                       and wipe["pointer_verified"] and wipe["all_deleted"]
                       and wipe["verify_zero_u64"] == wipe["host_verify_zero_u64"] == 0)
    models = {name: stack["canary"] for name, stack in buffers.items() if "canary" in stack}
    canary = report["canary"] = dict(
        models=models, passed=len(models) == 2 and all(c["passed"] for c in models.values()),
        exact=len(models) == 2 and all(c["exact"] for c in models.values()),
        leak_bytes=sum(c["leak_bytes"] for c in models.values()))
    if not (wipe["passed"] and canary["passed"] and canary["exact"]
            and canary["leak_bytes"] == 0 and report["all_xprof_trace_dirs_wiped"]):
        raise RuntimeError("episode teardown, trace cleanup or two-episode canary failed")


def _publish_summary(args, report, *, in_progress=False):
    if not args.allow_non_ram_out:
        ram_path(args.out, "--out")
    snapshot, _ = _sanitize(report)
    if in_progress:
        snapshot.update(partial_certification=True, in_progress=True, verdict="✗")
    _publish(args.out, snapshot)


def _run(args, report):
    interpret = args.mode == "interpret"
    _ram_environment()
    if interpret:
        os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    from ...lower.tpu_schedule import load_tpu_v1
    from ...target import TPU_HARDWARE_PROFILES

    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_enable_compilation_cache", False)
    report["x64_enabled"] = jax.config.x64_enabled
    target = report["target"] = _target(args.arch, interpret)
    arch = target["arch"]
    target["vmem_bytes"] = TPU_HARDWARE_PROFILES[f"tpu_{arch}_1"].tpu.vmem_bytes
    target["max_vmem_limit_bytes"] = load_tpu_v1(arch).max_vmem_limit_bytes
    device = jax.devices("cpu" if interpret else "tpu")[0]
    ctx = _Run(arch, device, interpret, args.quick, args.abba_iters, args.abba_warmup, args.skip_xprof)
    buffers = {}

    def section(key, fn):
        if not _attempt(report, key, partial(fn, ctx)):
            report["failure_reasons"].append(f"{key} - {report[key]['error']}")
        _publish_summary(args, report, in_progress=True)

    with jax.default_device(device), jax.default_matmul_precision("highest"):
        section("w8a8_prepacked_abba", _dense)
        section("cascade_attn_abba", _cascade)
        section("decoder_training", _training)
        try:
            section("algebraic_dead_work", _algebraic_dead_work)
            section("serving_multilayer_cert", partial(_serving, buffers=buffers))
        finally:
            section("static_isolation", partial(_teardown, buffers=buffers,
                                             algebraic=report.get("algebraic_dead_work")))
        report["memory_stats"] = _memory(ctx)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("interpret", "live"))
    parser.add_argument("--arch", choices=("auto", "v5e", "v6e"), default="auto")
    parser.add_argument("--out", type=Path, default=RAM / "selkie_tpu_real_models" / "summary.json")
    parser.add_argument("--allow-non-ram-out", action="store_true")
    parser.add_argument("--abba-iters", type=int, default=12)
    parser.add_argument("--abba-warmup", type=int, default=3)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-xprof", action="store_true")
    args = parser.parse_args(argv)
    if args.allow_non_ram_out and args.mode != "interpret":
        parser.error("--allow-non-ram-out requires --mode interpret")
    if not args.allow_non_ram_out:
        try:
            args.out = ram_path(args.out, "--out")
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
    report = dict(mode=args.mode, synthetic=args.mode == "interpret", quick=args.quick,
                  abba_iters=args.abba_iters, abba_warmup=args.abba_warmup, skip_xprof=args.skip_xprof,
                  partial_certification=args.skip_xprof or args.quick or args.mode == "interpret",
                  failure_reasons=[])
    try:
        if args.abba_iters < 1 or args.abba_warmup < 0:
            raise ValueError("expected positive ABBA iterations and nonnegative warmup")
        _run(args, report)
    except Exception as exc:
        report["partial_certification"] = True
        report["failure_reasons"].append(_failure(exc)["error"])
    report["verdict"] = "✗" if report["failure_reasons"] else "✓"
    _publish_summary(args, report)
    for reason in report["failure_reasons"]:
        print(f"✗ {reason}")
    print(f"{report['verdict']} Real-model certification ({args.mode})")
    return int(bool(report["failure_reasons"]))


if __name__ == "__main__":
    raise SystemExit(main())
