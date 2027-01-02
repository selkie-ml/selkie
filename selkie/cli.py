"""Command-line inspection, simulation and schedule search for Selkie."""
import argparse
import ast
import csv
import graphlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

from ._audit import reserved_identifier, reserved_in_batch
from ._platform import configure_utf8_stdio
from .registry import DEFAULT_REGISTRY
from .contracts import VerificationError
from .models import build_model_spec, qwen4_speculative_pair
from .target import SkuFingerprintMismatch, apply_tier_b_overlay, load_physical_overlay
from .verifier import verify_static_isolation, verify_speculative_pair


_MODELS = DEFAULT_REGISTRY.list_models()
_GIB = 1 << 30


def _json(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))


class _ArgumentParser(argparse.ArgumentParser):
    def __init__(self, *args, json_errors=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.json_errors = json_errors

    def error(self, message):
        if self.json_errors:
            _json({"error": message})
            raise SystemExit(2)
        super().error(message)


def _table(headers, rows):
    lines = [headers, *(tuple(map(str, row)) for row in rows)]
    widths = [max(map(len, col)) for col in zip(*lines, strict=True)]
    lines.insert(1, ["-" * width for width in widths])
    for first, *rest in lines:
        print("  ".join([first.ljust(widths[0]), *(s.rjust(w) for s, w in zip(rest, widths[1:]))]))


def _model_info(name):
    from .model_sim import weight_pack_bytes

    spec = build_model_spec(name)
    proof = verify_static_isolation(spec)
    params = {"device": 0, "host_ram": 0}
    for pack in spec.weight_packs:
        for weight in pack.weights:
            if weight.tied_to is None:
                params[weight.placement] += int(np.prod(weight.shape, dtype=object))
    device, host = weight_pack_bytes(spec)
    return dict(model=name, d_model=spec.d_model, vocab=spec.vocab, visits=len(spec.visits),
                ops=len(spec.ops), default_max_m=spec.max_verify_m, schema_version=spec.schema_version,
                dev_params=params["device"], host_params=params["host_ram"],
                dev_weight_bytes=device, host_weight_bytes=host, episode_slots=len(proof.wipe_manifest),
                episode_slot_bytes=proof.episode_slot_bytes, static_isolation="✓")


def _models(args):
    rows = [_model_info(name) for name in _MODELS]
    if args.json:
        return _json(rows)
    _table(("Model", "Width", "Vocab", "Visits", "Ops", "Max M", "Schema", "Static isolation"),
           ((r["model"], r["d_model"], r["vocab"], r["visits"], r["ops"], r["default_max_m"],
             r["schema_version"], r["static_isolation"]) for r in rows))
    print()
    _table(("Model", "Device params", "Host params", "Device bytes", "Host bytes", "Slots", "Episode bytes"),
           ((r["model"], r["dev_params"], r["host_params"], r["dev_weight_bytes"], r["host_weight_bytes"],
             r["episode_slots"], r["episode_slot_bytes"]) for r in rows))


def _run_numcheck(args):
    from .numcheck.command import run_numcheck

    dispatch = getattr(sys.modules.get("selkie"), "_dispatch_numcheck_backend", None)
    registry = args.registry
    if args.plugins:
        registry = (DEFAULT_REGISTRY if registry is None else registry).load_entry_point_plugins()
    return run_numcheck(args, backend_dispatch=dispatch, registry=registry)


def _serving_engine(args):
    from .serve.hf_loader import _ALIASES

    resolver = getattr(sys.modules.get("selkie"), "_resolve_serve_engine", None)
    if not callable(resolver):
        raise RuntimeError("Serving requires the selkie package entry point")
    options = dict(backend=_ALIASES.get(args.backend, args.backend), quant=args.quant,
                   max_model_len=args.max_model_len, served_model_name=args.served_model_name)
    if getattr(args, "execution_policy", None) is not None:
        from .lower.execution_policy import policy_config_from_args
        options["execution_policy"] = policy_config_from_args(args).policy.value
    return resolver(args.model, **options)


def _serve(args):
    from .serve.server import run_server

    if not 0 <= args.port <= 65535:
        raise ValueError("--port must be between 0 and 65535")
    engine = _serving_engine(args)
    return run_server(engine, host=args.host, port=args.port, api_key=args.api_key,
                      json_output=args.json, cors_origin=args.cors_origin)


def _run(args):
    from contextlib import closing
    from .serve.engine import GenerationRequest

    with closing(_serving_engine(args)) as engine:
        request = GenerationRequest(engine.tokenizer.encode(args.prompt), args.max_tokens, args.temperature)
        pieces = []
        for event in engine.generate(request):
            pieces.append(event.text_delta)
        if not pieces:
            raise RuntimeError("Generation ended without a completion event")
        text = "".join(pieces)
        if args.json:
            _json(dict(model=engine.info.model_name, backend=engine.info.backend, prompt=args.prompt,
                       text=text, prompt_tokens=event.prompt_tokens, completion_tokens=event.completion_tokens,
                       finish_reason=event.finish_reason))
        else:
            print(text)
    return 0


def _probe_fn():
    # Only the public entry point knows how to lazily register live drivers.
    pkg = sys.modules.get("selkie")
    driver = getattr(pkg, "probe", None)
    if callable(driver):
        return driver
    from .probe import probe
    return probe


def _model_spec(args):
    """Expand the graph and verify bounds; allow extrapolation only on explicit opt-in."""
    spec = build_model_spec(args.model)
    width = max(spec.max_verify_m, args.m or 0)
    length = max(spec.max_len, args.ctx or 0)
    if width == spec.max_verify_m and length == spec.max_len:
        return spec, False
    if getattr(args, "allow_extrapolation", False):
        return spec, True
    try:
        expanded = build_model_spec(args.model, max_verify_m=width, max_len=length)
        verify_static_isolation(expanded)
        return expanded, False
    except (VerificationError, ValueError) as error:
        raise ValueError(
            f"Cannot verify {spec.name} with maximum width {width} and context length {length} — {error}"
        ) from error


def _offline_profile(target, sku=None):
    """Resolve catalog targets without falling through to a probe driver."""
    from .model_sim import EXTENDED_HARDWARE_PROFILES, resolve_profile
    from .target import NVIDIA_SKU_ALIASES

    def unknown(name):
        raise ValueError(f"unknown offline target {name!r}")

    if target == "auto":
        if sku is None:
            raise ValueError("a sample SKU or an explicit --target is required")
        target = sku.norm_device_name
        if target not in EXTENDED_HARDWARE_PROFILES:
            # Live names can differ from catalog labels. Require unique geometry
            # after deduplicating documented aliases.
            matches = []
            for name, profile in EXTENDED_HARDWARE_PROFILES.items():
                if name in NVIDIA_SKU_ALIASES:
                    continue
                try:
                    sku.verify_profile(profile)
                except SkuFingerprintMismatch:
                    continue
                matches.append(name)
            if len(matches) != 1:
                raise SkuFingerprintMismatch("cannot infer a unique offline profile, specify --target")
            target = matches[0]
    profile = resolve_profile(target, probe_fn=unknown)
    if sku is not None:
        sku.verify_profile(profile)
        name = sku.norm_device_name
        if (name in EXTENDED_HARDWARE_PROFILES and
                NVIDIA_SKU_ALIASES.get(name, name) != NVIDIA_SKU_ALIASES.get(profile.key.sku, profile.key.sku)):
            raise SkuFingerprintMismatch("requested target differs from the catalog SKU")
    return profile


def _calibration_input(path, *, json_lines):
    from .target import _reject_constant, _unique_object

    text = path.expanduser().read_text(encoding="utf-8")

    def parse(data):
        return json.loads(data, object_pairs_hook=_unique_object, parse_constant=_reject_constant)

    try:
        return parse(text)
    except json.JSONDecodeError:
        if not json_lines:
            raise
        return [parse(line) for line in text.splitlines() if line.strip()]


def _calibrate(args):
    from .calibrate import PhysicalCalibrator
    from .target import CounterSample, PhysicalCalibrationOverlay, SkuFingerprint, save_physical_overlay

    if not args.validate_only and args.out is None:
        raise ValueError("--out is required unless --validate-only is set")
    if args.from_counters and not args.require_measured_perturbation:
        raise ValueError("--allow-unmeasured-perturbation requires --from-receipts")
    data = _calibration_input(args.from_counters or args.from_receipts, json_lines=bool(args.from_counters))
    if (args.from_receipts and isinstance(data, dict)
            and data.get("schema") == "selkie.physical_calibration.v1"):
        overlay = PhysicalCalibrationOverlay.from_dict(data)
        if args.target != "auto":
            _offline_profile(args.target, overlay.sku)
    else:
        batch_sku = None
        if isinstance(data, dict):
            if data.get("schema") == "selkie.counter_sample.v1":
                data = [data]
            elif "samples" in data and "schema" not in data:
                if (data.get("diagnostic_only", False) is not False
                        or data.get("tier", "tier0_calibration") != "tier0_calibration"):
                    raise ValueError("diagnostic batch cannot be calibrated")
                if "sku" in data:
                    batch_sku = SkuFingerprint.from_dict(data["sku"])
                data = data["samples"]
            else:
                raise ValueError("unrecognized calibration input schema")
        if not isinstance(data, list) or not data or not all(isinstance(row, dict) for row in data):
            raise ValueError("expected a nonempty batch of counter samples")
        if any("sku" not in row for row in data):
            if batch_sku is None:
                if args.target == "auto" or any("sku" in row for row in data):
                    raise ValueError("samples need a consistent SKU or an explicit --target")
                batch_sku = SkuFingerprint.from_target_profile(
                    _offline_profile(args.target), driver_major=args.driver_major or 0)
            data = [{"sku": batch_sku.to_dict(), **row} for row in data]
        samples = [CounterSample.from_dict(row) for row in data]
        sku = batch_sku or samples[0].sku
        profile = _offline_profile(args.target, sku)
        overlay = PhysicalCalibrator().fit(
            samples, sku, profile, require_measured_perturbation=args.require_measured_perturbation)
    if args.driver_major is not None and args.driver_major != overlay.sku.driver_major:
        raise SkuFingerprintMismatch("driver major mismatch")
    if overlay.accepted and not args.validate_only:
        save_physical_overlay(overlay, args.out)
    if args.json:
        _json(overlay.to_dict())
    elif overlay.accepted:
        print(f"Accepted {overlay.sku.sku_id}  SHA-256 {overlay.payload_sha256}")
    else:
        print("Rejected " + ", ".join(overlay.rejection_reasons))
    return 0 if overlay.accepted else 1


def _simulation_target(args):
    from .model_sim import resolve_profile

    if args.physical_overlay is None:
        return resolve_profile(args.target, probe_fn=_probe_fn()), None
    overlay = load_physical_overlay(args.physical_overlay)
    return _offline_profile(args.target, overlay.sku), overlay


def _simulate(args):
    from .model_sim import OP_FAMILIES, simulate_model

    learn = getattr(args, "learn", False)
    if learn and args.physical_overlay is not None:
        raise ValueError("--learn cannot be combined with --physical-overlay")
    if learn and args.platform is not None:
        raise ValueError("--learn cannot be combined with --platform")
    if args.command == "sim":
        if args.platform:
            if args.physical_overlay is not None:
                raise ValueError("--platform cannot be combined with --physical-overlay")
            return _simulate_platform(args)
        if args.phase == "prefill" or args.promotion is not None:
            raise ValueError("Prefill and FP16 promotion require --platform")
    spec, extrapolate = _model_spec(args)
    if not learn:
        profile, physical = _simulation_target(args)
    options = dict(m=args.m, ctx=args.ctx, e_l=args.el, codec_override=args.codec,
                   kv_codec_override=args.kv_codec)
    if args.command == "sensitivity":
        if physical is not None:
            profile = apply_tier_b_overlay(profile, physical, expected_sku=physical.sku)
        return _sensitivity(args, spec, profile, options)
    start = time.perf_counter_ns()
    if learn:
        with sys.modules["selkie"].open_learning(args.target) as session:
            learning = session.simulate(spec, allow_extrapolation=extrapolate, **options)
        report = learning.sim_report
        if report is None:
            if args.json:
                _json(dict(model=args.model, target=args.target, learning=learning.to_learning_dict()))
            else:
                _learning_summary(learning)
            return 1
    else:
        report = simulate_model(spec, profile, allow_extrapolation=extrapolate, physical_overlay=physical,
                                expected_sku=physical.sku if physical else None, **options)
    elapsed_us = (time.perf_counter_ns() - start) / 1000
    if args.json:
        if learn:
            return _json(dict(report.to_dict(), learning=learning.to_learning_dict()))
        return _json(report.to_dict())
    sku = report.target_sku if learn else profile.key.sku
    print(f"{spec.name} on {sku}   M={args.m}   context={args.ctx}   E[L]={args.el:g}")
    times = dict(report.breakdown)
    gpu = report.gpu_ms_per_round
    _table(("Operation", "ms/round", "% of GPU"),
           ((f, f"{times[f]:.6f}", f"{100 * times[f] / gpu:.2f}%") for f in OP_FAMILIES))
    print(f"GPU {gpu:.5f} ms/round   Wall {report.wall_ms_per_round:.5f} ms/round   "
          f"{report.tok_per_s:.2f} tok/s")
    print(f"Peak RAM {report.peak_ram_bytes / _GIB:.3f} / {report.ram_budget_bytes / _GIB:.3f} GiB   "
          f"Fits RAM {'✓' if report.fits_ram else '✗'}   Simulation {elapsed_us:.1f} us")
    if hasattr(report, "weight_layout"):
        g_ok = "✓" if (getattr(report, "g9_passed", True) and getattr(report, "g10_passed", True)) else "✗"
        print(f"Layout {report.weight_layout}   Staging {report.operand_staging}   "
              f"Swizzle2D {'on' if report.swizzle_2d else 'off'}   G9/G10 {g_ok}")
    if learn:
        _learning_summary(learning)


def _training_config(args):
    from .train_sim import TrainingConfig

    if args.chips is not None and args.chips < 1:
        raise ValueError("--chips must be positive")
    return TrainingConfig(batch_size=args.batch_size, seq_len=args.seq_len,
                          micro_batches=args.micro_batches, remat_policy=args.remat or "none")


def _train_sim(args):
    from .autodiff import build_training_graph
    from .lower.sharding import default_interconnect, solve_sharding
    from .target import CalibrationCoeffs
    from .train_sim import auto_tune_training, simulate_training

    cfg = _training_config(args)
    coeffs = None
    if args.coeffs is not None:
        payload = json.loads(args.coeffs.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "calibration" in payload:
            cal_box = payload["calibration"]
            if not isinstance(cal_box, dict):
                raise ValueError("invalid calibration overlay payload")
            if cal_box.get("accepted") is not True:
                reason = cal_box.get("rejection_reason") or "overlay was not accepted"
                raise ValueError(f"calibration overlay was rejected: {reason}")
            if "updated_coeffs" not in cal_box:
                raise ValueError("missing updated_coeffs in calibration overlay")
            payload = cal_box["updated_coeffs"]
        coeffs = CalibrationCoeffs.from_dict(payload)
    spec = build_model_spec(args.model)
    profile, physical = _simulation_target(args)
    link = default_interconnect(profile, args.chips)
    calibration = dict(physical_overlay=physical, expected_sku=physical.sku) if physical else {}
    if args.auto_tune:
        options = {"remat_policies": (args.remat,)} if args.remat else {}
        reports = auto_tune_training(spec, profile, cfg, interconnect=link, coeffs=coeffs,
                                     **calibration, **options)
    elif link.chips > 1 and coeffs is None and physical is None:
        graph = build_training_graph(spec, batch_size=cfg.batch_size, seq_len=cfg.seq_len,
                                     loss=cfg.loss, opt=cfg.opt)
        reports = solve_sharding(graph, profile, cfg, link, top_k=1, remat_policy=cfg.remat_policy)
    else:
        reports = (simulate_training(spec, profile, cfg, interconnect=link, coeffs=coeffs, **calibration),)
    if not reports:
        raise ValueError("No training plan fits the memory budget for this chip count")
    if args.json:
        if args.auto_tune:
            return _json(dict(best=reports[0].to_dict(), pareto_frontier=[r.to_dict() for r in reports]))
        return _json(reports[0].to_dict())
    print(f"{spec.name} on {reports[0].chips} × {profile.key.sku}   Batch {cfg.batch_size}   Sequence {cfg.seq_len}")
    _table(("Remat", "Microbatches", "ms/step", "tok/s", "Peak GiB", "Budget GiB", "Fits"),
           ((r.remat_plan.policy, r.micro_batches, f"{r.step_ms:.3f}", f"{r.tok_per_s:.1f}",
             f"{r.peak_mem_bytes / _GIB:.3f}", f"{r.mem_budget_bytes / _GIB:.3f}",
             "✓" if r.fits_mem else "✗") for r in reports))


def _simulate_platform(args):
    from .model_sim import simulate_platform

    if args.kv_codec or args.allow_extrapolation:
        raise ValueError("Platform simulation uses the model's KV codec and verified bounds")
    # A prompt is tiled inside the partitioner. Expanding max_verify_m here
    # would instead construct an oversized speculative verification graph.
    spec = build_model_spec(args.model)
    plan, report = simulate_platform(
        spec, args.platform, phase=args.phase, m=args.m, ctx=args.ctx, e_l=args.el,
        codec_override=args.codec, allow_fp16_promotion=args.promotion is not False)
    if args.json:
        return _json(dict(report.to_dict(), phase=args.phase,
                          guardrails=dict(plan.guardrails.checks)))
    gpu_label = "GPU active" if report.gpu_used else "0% GPU"
    print(f"{spec.name} on {report.platform_id}   {args.phase}   M={report.m}   "
          f"context={report.ctx}   {gpu_label}")
    print(f"CPU {report.cpu_busy_ms:.4f} ms   Accelerator {report.accel_busy_ms:.4f} ms   "
          f"Overlap {report.overlap_ms:.4f} ms   Boundaries {report.boundary_ms:.4f} ms")
    print(f"Wall {report.wall_ms:.4f} ms   {report.tok_per_s:.2f} tok/s   "
          f"{report.speedup_vs_host:.3f}× CPU throughput")
    print(f"Peak RAM {report.peak_ram_bytes / _GIB:.3f} / {report.ram_budget_bytes / _GIB:.3f} GiB   "
          f"Guardrails {'✓' if plan.guardrails.passed else '✗'}")


def _sensitivity(args, spec, profile, options):
    from .model_sim import ALL_PROJECTION_CHIPS, DEFAULT_PROJECTION_CHIPS
    from .sensitivity import analyze_sensitivity, cross_chip_projection

    report = analyze_sensitivity(spec, profile, **options)
    matrix = None
    if args.matrix:
        chips = ALL_PROJECTION_CHIPS if args.all_chips else DEFAULT_PROJECTION_CHIPS
        matrix = cross_chip_projection(chips=chips, **options)
    if args.json:
        data = report.to_dict()
        if matrix is not None:
            data["matrix"] = matrix.to_dict()
        return _json(data)
    print(report.format_table())
    if matrix is not None:
        print()
        print(matrix.format_table())


def _candidate(c, default_m):
    qkv, oproj = c.split_k_qkv, c.split_k_oproj
    if not c.speculative_m and c.choices:
        # The original Sparse MoE search stores one projection pair per visit class.
        pairs = [(p.proj6.split_k, p.o_proj.split_k) for p in c.choices]
        qkv, oproj = pairs[0] if len(set(pairs)) == 1 else tuple(zip(*pairs))
    return dict(backend=c.backend, codec=c.codec, kv_codec=c.kv_codec, split_k_qkv=qkv,
                split_k_oproj=oproj, flash_splits=c.flash_splits, speculative_m=c.speculative_m or default_m,
                concurrent_pairs=c.concurrent_pairs, gpu_ms_per_round=c.gpu_ms_per_round,
                gpu_ms_per_tok=c.gpu_ms_per_tok, tok_per_s=1000 / c.gpu_ms_per_tok,
                peak_ram_bytes=c.peak_ram_bytes, peak_ram_gib=c.peak_ram_bytes / _GIB,
                numeric_tier=c.numeric_tier, executable=getattr(c, "executable", True),
                weight_layout=getattr(c, "weight_layout", "auto"),
                operand_staging=getattr(c, "operand_staging", "auto"),
                swizzle_2d=getattr(c, "swizzle_2d", False),
                simdgroups=getattr(c, "simdgroups", 0),
                g9_passed=getattr(c, "g9_passed", True),
                g10_passed=getattr(c, "g10_passed", True),
                arch_notes=getattr(c, "arch_notes", ()),
                breakdown=dict(c.breakdown))


def _split_label(candidate):
    qkv, oproj = candidate["split_k_qkv"], candidate["split_k_oproj"]
    if isinstance(qkv, tuple):
        return ", ".join(f"{q}/{o}" for q, o in zip(qkv, oproj, strict=True))
    return f"{qkv}/{oproj}"


def _optimize(args):
    learn = getattr(args, "learn", False)
    if learn and args.physical_overlay is not None:
        raise ValueError("--learn cannot be combined with --physical-overlay")
    from .lower.execution_policy import ExecutionPolicy, policy_config_from_args

    policy_cfg = policy_config_from_args(args)
    if policy_cfg.forbid_fp_reassociation and args.allow_bounded:
        raise ValueError("--execution-policy exact forbids --allow-bounded reassociation")
    allow_bounded = args.allow_bounded or policy_cfg.policy is ExecutionPolicy.FAST
    pkg = sys.modules.get("selkie")
    opt_fn = getattr(pkg, "optimize", None)
    if not callable(opt_fn):
        from .optimize import optimize as opt_fn
    spec, _ = _model_spec(args)
    cap = None if args.max_ram_gib is None else int(round(args.max_ram_gib * _GIB))
    target = args.target
    if args.physical_overlay is not None:
        profile, physical = _simulation_target(args)
        target = apply_tier_b_overlay(profile, physical, expected_sku=physical.sku)
    if learn:
        with pkg.open_learning(target) as session:
            learning = session.optimize(spec, max_ram_bytes=cap, allow_bounded_reassoc=allow_bounded,
                                        top_k=args.top_k, m=args.m, ctx=args.ctx, e_l=args.el,
                                        allow_codec_search=not args.no_codec_search)
        result = learning.optimize_result
        if result is None:
            if args.json:
                payload = dict(model=args.model, target=target, learning=learning.to_learning_dict())
                if args.execution_policy is not None:
                    payload["execution_policy"] = policy_cfg.policy.value
                _json(payload)
            else:
                _learning_summary(learning)
            return 1
    else:
        result = opt_fn(spec, target, max_ram_bytes=cap, allow_bounded_reassoc=allow_bounded,
                        top_k=args.top_k, m=args.m, ctx=args.ctx, e_l=args.el,
                        allow_codec_search=not args.no_codec_search)
    default_m = args.m or spec.max_verify_m
    incumbent, best = _candidate(result.incumbent, default_m), _candidate(result.best, default_m)
    frontier = [dict(rank=i, **_candidate(c, default_m)) for i, c in enumerate(result.pareto_frontier, 1)]
    if args.json:
        payload = dict(model=args.model, target=result.profile.key.sku, incumbent=incumbent,
                       best=best, pareto_frontier=frontier, search_ms=result.search_ms)
        if args.execution_policy is not None:
            payload["execution_policy"] = policy_cfg.policy.value
        if learn:
            payload["learning"] = learning.to_learning_dict()
        return _json(payload)
    print(f"{spec.name} on {result.profile.key.sku}   Pareto frontier   Search {result.search_ms:.2f} ms")
    rows = [("Incumbent", incumbent), ("Best", best), *((c["rank"], c) for c in frontier)]
    _table(("Rank", "Codec", "Layout", "Split K (QKV/O)", "Flash splits", "M", "Overlap", "GPU ms/round",
            "ms/tok", "tok/s", "Peak GiB", "Tier", "Exec"),
           ((label, c["codec"], c["weight_layout"], _split_label(c), c["flash_splits"],
             c["speculative_m"], "yes" if c["concurrent_pairs"] else "no",
             f"{c['gpu_ms_per_round']:.4f}", f"{c['gpu_ms_per_tok']:.4f}", f"{c['tok_per_s']:.2f}",
             f"{c['peak_ram_gib']:.3f}", c["numeric_tier"], "yes" if c["executable"] else "pred")
            for label, c in rows))
    if best["arch_notes"]:
        print("Arch notes: " + " | ".join(best["arch_notes"]))
    if learn:
        _learning_summary(learning)


def _probe(args):
    from .model_sim import EXTENDED_HARDWARE_PROFILES, resolve_profile
    from .probe import _DRIVERS

    if args.platform:
        from .target import load_hardware_profile

        if args.force or args.cache_dir or args.list_targets:
            raise ValueError("Platform profiles are offline. Omit --force, --cache-dir and --list-targets")
        profile = load_hardware_profile(args.platform)
        if args.json:
            return _json(profile.to_dict())
        hw = profile.knowledge
        gpu_label = "GPU active" if profile.gpu_used else "0% GPU"
        print(f"{profile.platform_id}   {hw.fabric.ram_bytes / _GIB:g} GiB shared RAM   {gpu_label}")
        _table(("Backend", "Instances", "Cores each", "Placement"),
               ((binding.backend, engine.instances, engine.cores_each, binding.placement)
                for binding, engine in zip(profile.bindings, hw.engines, strict=True)))
        return
    profiles = EXTENDED_HARDWARE_PROFILES
    if args.list_targets:
        print_title = "Synthetic hardware profiles"
    else:
        probe_fn = _probe_fn()

        def measure(target):
            return probe_fn(target, cache_dir=args.cache_dir, force=args.force)

        if args.force and args.target in _DRIVERS:
            profile = measure(args.target)
        else:
            profile = resolve_profile(args.target, probe_fn=measure)
        if args.json:
            return _json(profile.to_dict())
        print_title = f"Hardware ceilings ({profile.key.backend})"
        profiles = {profile.key.sku: profile}
    rows = [dict(sku=sku, arch=p.key.arch, cores=p.key.cores, ram_gib=p.ram_bytes / _GIB,
                 dram_read_gbs=p.dram_read_gbs, matrix_tops=max((rate for _, rate in p.matrix_tops), default=0.))
            for sku, p in profiles.items()]
    if args.json:
        return _json(rows)
    print(print_title)
    _table(("Target", "Arch", "Cores", "RAM GiB", "DRAM read GB/s", "Matrix TOP/s"),
           ((r["sku"], r["arch"], r["cores"], f"{r['ram_gib']:g}", f"{r['dram_read_gbs']:g}",
             f"{r['matrix_tops']:g}") for r in rows))


def _learning_trace_identity(args):
    """Read optional batch or per-record SKU metadata before vendor normalization."""
    from .target import SkuFingerprint

    if args.trace.suffix.lower() in (".csv", ".xml") or not args.trace.is_file():
        return None, None
    raw = _calibration_input(args.trace, json_lines=False)
    rows = raw.get("records", [raw]) if isinstance(raw, dict) else raw
    batch = SkuFingerprint.from_dict(raw["sku"]) if isinstance(raw, dict) and "sku" in raw else None
    if not isinstance(rows, list) or not any(isinstance(r, dict) and "sku" in r for r in rows):
        return batch, None
    skus = {SkuFingerprint.from_dict(row["sku"]) if isinstance(row, dict) and "sku" in row else batch
            for row in rows}
    if batch is not None:
        skus.add(batch)
    if len(skus) != 1 or None in skus:
        raise ValueError("trace must contain a single consistent SKU")
    if args.backend in ("auto", "records") and all(isinstance(row, dict) and "counters" not in row and
            {"op_name", "kernel_family", "capture_mode", "gpu_us"} <= row.keys() for row in rows):
        return skus.pop(), [{k: v for k, v in row.items() if k != "sku"} for row in rows]
    return skus.pop(), None


def _learning_profile(target, sku):
    from .model_sim import backend_for_profile
    from .target import SkuFingerprint

    if sku is not None and type(sku) is not SkuFingerprint:
        raise ValueError("expected a validated trace SKU")
    aliases = ("cuda_cute", "metal4", "metal4_nax", "metal3_simdgroup", "tpu_pallas")
    if target == "auto" or target in aliases:
        if sku is None:
            raise ValueError("supply a validated trace SKU or a catalog --target such as b200_sm100 or m5u")
        profile = _offline_profile("auto", sku)
        backend = backend_for_profile(profile)
        if target not in ("auto", backend) and not (target == "metal4" and backend.startswith("metal")):
            raise ValueError("trace SKU conflicts with requested backend")
        return profile
    return _offline_profile(target, sku)


def _profile_records(args, profile, *, canonical=None):
    from .counters import KernelCounterRecord

    pkg = sys.modules.get("selkie")
    loader = getattr(pkg, "load_counter_trace", None)
    if canonical is not None:
        records = tuple(KernelCounterRecord.from_dict(row) for row in canonical)
    elif callable(loader):
        options = {} if args.capture_mode is None else {"capture_mode": args.capture_mode}
        try:
            records = tuple(loader(args.trace, backend=args.backend, hw_or_profile=profile, **options))
        except (AttributeError, IndexError) as error:
            # Vendor decoders may access mappings or positional fields directly.
            raise ValueError("invalid counter trace record or counter mapping") from error
    else:
        raw = json.loads(Path(args.trace).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and {"op_name", "kernel_family", "capture_mode", "gpu_us"} <= raw.keys():
            items = [raw]
        else:
            items = raw.get("records", raw) if isinstance(raw, dict) else raw
        records = tuple(KernelCounterRecord.from_dict(item) for item in items)
    if not records:
        raise ValueError("trace contained no counter records")
    if args.capture_mode is not None and any(r.capture_mode != args.capture_mode for r in records):
        raise ValueError("--capture-mode conflicts with the trace's capture provenance")
    return records


def _check_single_rank_trace_file(path: Path):
    """Reject multi-device raw traces before flattening into per-rank training budgets."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        text = path.read_text(encoding="utf-8").lstrip("\ufeff")
        header = None
        devices, scopes = set(), set()
        for cells in csv.reader(text.splitlines(), skipinitialspace=True):
            if not cells or cells[0].startswith("=="):
                continue
            if any(k in cells for k in ("Kernel Name", "kernel_name", "Metric Name", "Kernel")):
                header = [c.strip().partition(" [")[0] for c in cells]
                continue
            if not header or len(cells) != len(header):
                continue
            row = dict(zip(header, cells))
            if not any(row.get(k) for k in ("Kernel Name", "kernel_name", "Kernel", "Metric Name")):
                continue
            for dk in ("Device", "device", "device_id", "deviceId"):
                val = (row.get(dk) or "").strip()
                if val:
                    devices.add(val)
            pid = (row.get("Process ID") or row.get("process_id") or "").strip()
            ctx = (row.get("Context") or row.get("context_id") or "").strip()
            if pid or ctx:
                scopes.add((pid, ctx))
        if len(devices) > 1 or len(scopes) > 1:
            raise ValueError("multi-device CSV trace requires a single-rank capture for per-rank training attribution")
        return
    if suffix != ".json":
        return
    raw = json.loads(path.read_text(encoding="utf-8"))

    def _plane_has_timed_events(plane):
        for line in plane.get("lines", [plane]):
            if not isinstance(line, dict):
                continue
            for ev in line.get("events", ()):
                if not isinstance(ev, dict):
                    continue
                for k in ("duration_ps", "durationPs", "duration_ns", "durationNs",
                          "self_time_us", "selfTimeUs", "total_time_us", "totalTimeUs",
                          "duration_us", "gpu_us"):
                    val = ev.get(k)
                    if val is not None:
                        try:
                            if float(str(val).strip().replace(",", "")) > 0:
                                return True
                        except ValueError:
                            pass
        return False

    def _walk_planes(node):
        if isinstance(node, list):
            for item in node:
                yield from _walk_planes(item)
        elif isinstance(node, dict):
            if "xspace" in node:
                yield from _walk_planes(node["xspace"])
            elif "planes" in node:
                yield from _walk_planes(node["planes"])
            elif "by_program" in node:
                nested = node["by_program"]
                yield from _walk_planes(list(nested.values()) if isinstance(nested, dict) else nested)
            elif "op_profile" in node:
                yield from _walk_planes(node["op_profile"])
            elif "lines" in node or "events" in node:
                name = str(node.get("name", ""))
                if not name.lower().startswith(("/host:", "/device:cpu")) and _plane_has_timed_events(node):
                    yield name or "<device>"

    device_planes = list(_walk_planes(raw))
    if len(device_planes) > 1:
        raise ValueError("multi-device XSpace trace requires a single-rank capture for per-rank training attribution")

    def _check_rows(items):
        if not isinstance(items, list):
            return
        devices, scopes = set(), set()
        for row in items:
            if not isinstance(row, dict):
                continue
            for dk in ("device_id", "deviceId", "device", "Device", "rank", "chip_id", "tpu_core_id"):
                if dk in row and row[dk] not in (None, ""):
                    devices.add(str(row[dk]))
            pid = row.get("Process ID", row.get("process_id", row.get("processId")))
            ctx = row.get("Context", row.get("context_id", row.get("contextId")))
            if pid not in (None, "") or ctx not in (None, ""):
                scopes.add((str(pid or ""), str(ctx or "")))
        if len(devices) > 1 or len(scopes) > 1:
            raise ValueError("multi-device counter trace requires a single-rank capture for per-rank training attribution")

    if isinstance(raw, list):
        _check_rows(raw)
    elif isinstance(raw, dict):
        for container in ("activities", "kernels", "records", "rows", "results", "ops", "hlo_ops"):
            _check_rows(raw.get(container))


def _profile(args):
    from .counters import PredictedPhysics, ResidualCalibrator, validate_counter_records
    from .lower.counter_guided import diagnose_rewrites
    from .model_sim import resolve_profile, simulate_model
    from .schedule import validate_runtime_overlay

    learn = getattr(args, "learn", False)
    if learn and args.training:
        raise ValueError("--learn cannot be combined with --training")
    if args.training:
        if not args.model:
            raise ValueError("--training requires --model")
        cfg = _training_config(args)
        _check_single_rank_trace_file(args.trace)

    # Only cold NCU captures need target cache geometry during normalization.
    # In particular, validate XML and its sample window before any live probe.
    cold = (args.capture_mode == "cold_flushed_micro" and args.backend in ("auto", "cuda_cute")
            and args.trace.suffix.lower() != ".xml")
    if learn:
        sku, canonical = _learning_trace_identity(args)
        profile = _learning_profile(args.target, sku) if cold or sku else None
        records = (_profile_records(args, profile, canonical=canonical) if canonical is not None
                   else _profile_records(args, profile))
        identities = [getattr(r, "sku", None) or sku for r in records]
        if any(identity != (sku or identities[0]) for identity in identities):
            raise ValueError("trace must contain a single consistent SKU")
        profile = _learning_profile(args.target, identities[0])
    else:
        profile = resolve_profile(args.target, probe_fn=_probe_fn()) if cold else None
        records = _profile_records(args, profile)
        if profile is None:
            profile = resolve_profile(args.target, probe_fn=_probe_fn())

    try:
        validate_runtime_overlay(profile)
        supports_m4 = True
    except ValueError:
        supports_m4 = False
    runtime = "m4_direct" if args.runtime == "auto" and supports_m4 else args.runtime
    if runtime != "auto" and not supports_m4:
        validate_runtime_overlay(profile)
    calibrator = ResidualCalibrator(profile, runtime=runtime)
    predictions = None
    sim_evaluator = None
    if args.training:
        from .lower.sharding import default_interconnect

        spec = build_model_spec(args.model)
        link = default_interconnect(profile, args.chips)
        report = calibrator.attribute_training(records, spec, cfg, interconnect=link)
    elif args.multistream:
        from .sim import MultiStreamSpec
        predictions = MultiStreamSpec(args.m, ctx=args.ctx, max_ctx=max(args.ctx, 2048))
    elif args.model:
        spec, extrapolate = _model_spec(args)

        def _eval_model(coeffs_arg):
            sim_report = simulate_model(
                spec, profile, m=args.m, ctx=args.ctx, coeffs=coeffs_arg,
                runtime=runtime, allow_extrapolation=extrapolate,
            )
            return {
                fam: PredictedPhysics(1000.0 * float(ms))
                for fam, ms in sim_report.breakdown if ms > 0
            }

        predictions = _eval_model(None)
        sim_evaluator = _eval_model
    if not args.training:
        report = calibrator.attribute(records, predictions)
    proposals = () if args.no_diagnose else diagnose_rewrites(
        report, profile, max_proposals=args.max_proposals)
    overlay = None
    rejected_count = 0
    if args.calibrate:
        if not args.training and predictions is None:
            raise ValueError("--calibrate requires --model to supply physics predictions")
        accepted, rejected = validate_counter_records(records, profile)
        rejected_count = len(rejected)
        excluded = {r.kernel_family for r, _ in rejected}
        if args.training:
            overlay = calibrator.fit_training_overlay(accepted, spec, cfg, interconnect=link,
                                                     excluded_families=excluded)
        else:
            overlay = calibrator.fit_overlay(accepted, predictions, excluded_families=excluded,
                                            sim_evaluator=sim_evaluator)

    if learn:
        with sys.modules["selkie"].open_learning(profile.key.sku) as session:
            learning = session.ingest_profile(records, spec=spec if args.model else None,
                                              m=args.m, ctx=args.ctx, runtime=runtime)
    if args.json:
        payload = dict(
            report=report.to_dict(),
            proposals=[dict(
                rule_id=p.rule_id.value, priority=p.priority, op_name=p.op_name,
                kernel_family=p.kernel_family, rationale=p.rationale,
                normalized_metrics=dict(p.normalized_metrics),
                recommended_params=dict(p.recommended_params),
                expected_counter_target=p.expected_counter_target,
                guardrail_checks=list(p.guardrail_checks),
            ) for p in proposals],
        )
        if overlay is not None:
            payload["calibration"] = overlay.to_dict()
            payload["mirage_rejected_for_calibration"] = rejected_count
        if learn:
            payload["learning"] = learning.to_learning_dict()
        return _json(payload)

    print(f"Counter attribution on {report.target_sku}   obs={report.total_obs_us / 1000:.3f} ms   "
          f"pred={report.total_pred_us / 1000:.3f} ms   MAPE={report.mape_pct:.2f}%   "
          f"family MAPE={report.per_family_mape_pct:.2f}%   mirage={report.mirage_rejected_count}")
    _table(
        ("Op", "Family", "Obs ms", "Pred ms", "Class", "Flags"),
        ((r.op_name, r.kernel_family, f"{r.obs_us / 1000:.3f}", f"{r.pred_us / 1000:.3f}",
          r.classification, ",".join(r.pathology_flags) or "-") for r in report.residuals),
    )
    if proposals:
        print()
        _table(
            ("Priority", "Rule", "Op", "Target", "Action"),
            ((f"{p.priority:.3f}", p.rule_id.value, p.op_name, p.expected_counter_target,
              str(p.recommended_params.get("action", ""))) for p in proposals),
        )
    if overlay is not None:
        print()
        verdict = "✓ accepted" if overlay.accepted else f"✗ rejected ({overlay.rejection_reason})"
        print(f"Calibration overlay: {verdict}   clean MAPE {overlay.before_mape_pct:.2f}% -> "
              f"{overlay.after_mape_pct:.2f}%")
    if learn:
        _learning_summary(learning)


_L2 = {"target", "schedule", "probe", "sim", "calibrate", "hw_knowledge", "model_sim",
       "hw_catalog", "hw_detect", "hw_bayes", "hw_characterize",
       "sensitivity", "train_sim", "counters"}
_GPU = {"mlx", "torch", "cuda", "cupy", "triton", "jax", "jaxlib"}
_BACKEND_FORBIDDEN = {
    "selkie.backends.cpu_sme": _GPU,
    "selkie.backends.apple_ane": _GPU,
    "selkie.backends.metal": _GPU,
    "selkie.backends.tpu": {"mlx", "torch", "cuda", "cupy", "triton"},
    "selkie.backends.cuda": {"torch", "mlx", "jax", "jaxlib"},
}


_ALGEBRA_LAYERS = {"fidelity": 1, "resource_fabric": 2, "timeline": 3, "verify": 3}


def _layer(name):
    parts = name.split(".")
    family = parts[1]
    if family == "algebra":
        return 1 if len(parts) == 2 else _ALGEBRA_LAYERS.get(parts[2], 3)
    if family in {"tests", "backends"}:
        return 4
    if family in {"lower", "codegen", "optimize", "runtime", "cli", "__main__", "numcheck", "serve", "jit"}:
        return 3
    return 2 if family in _L2 else 1


def _imports(tree, package):
    # Collect aliases before matching calls, including inside function bodies.
    functions = {"importlib": "import_module", "builtins": "__import__"}
    loaders = set(functions.values())
    candidates = []
    relevant = (ast.Import, ast.ImportFrom, ast.Call)
    for node in ast.walk(tree):
        if not isinstance(node, relevant):
            continue
        candidates.append(node)
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in functions:
            loaders.update(alias.asname for alias in node.names
                           if alias.name == functions[node.module] and alias.asname)
    for node in candidates:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield node.lineno, base + "." + alias.name
        elif isinstance(node, ast.Call) and (getattr(node.func, "id", "") in loaders
                                             or getattr(node.func, "attr", "") in functions.values()):
            arg = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg == "name"), None)
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                yield node.lineno, importlib.util.resolve_name(arg.value, package)


_BINARY_MEDIA_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico", ".woff", ".woff2",
    ".safetensors", ".gguf", ".pt", ".pth", ".bin", ".onnx", ".npz", ".npy",
    ".so", ".dylib", ".dll", ".cubin", ".hsaco", ".metallib",
})


def _source_imports(item):
    name, (path, raw) = item
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    return tuple(_imports(ast.parse(raw, filename=str(path)), package))


def _source_checks(root):
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import nullcontext
    from multiprocessing import current_process

    paths = {}
    files = []
    # Include packaging, documentation and other top-level files in a checkout.
    # A wheel shares its parent directory with unrelated distributions.
    checkout = root.parent
    scope = checkout if (checkout / "pyproject.toml").is_file() and (checkout / ".git").exists() else root
    ignored = {".venv", "venv", ".git", "node_modules", "__pycache__",
               ".pytest_cache", ".mypy_cache", ".ruff_cache"}
    for directory, dirs, names in os.walk(scope):
        dirs[:] = sorted(d for d in dirs if d not in ignored)
        for name in sorted(dirs + names):
            if name == ".git":
                continue
            path = Path(directory) / name
            relative = path.relative_to(scope)
            raw = None
            if (path.suffix.lower() not in _BINARY_MEDIA_SUFFIXES
                    and path.is_file() and path.stat().st_size <= 2 << 20):
                raw = path.read_bytes()
            files.append((relative, relative.as_posix().encode(), raw))
            if raw is None or not path.is_relative_to(root) or path.suffix != ".py":
                continue
            parts = path.relative_to(root.parent).with_suffix("").parts
            paths[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path, raw
    # Parse large checkouts alongside the byte scan. Ordered results retain
    # the same diagnostics and graph insertion order as a serial walk.
    parallel = len(paths) >= 100 and not current_process().daemon
    with ProcessPoolExecutor(max_workers=3) if parallel else nullcontext() as pool:
        imports = (pool.map(_source_imports, paths.items(), chunksize=16) if pool else
                   map(_source_imports, paths.items()))
        # Resolve any batch hits individually in traversal order.
        identifiers = []
        for start in range(0, len(files), 64):
            batch = files[start:start + 64]
            if reserved_in_batch(part for _, name, raw in batch for part in (name, raw) if part):
                identifiers.extend(str(path) for path, name, raw in batch
                                   if reserved_identifier(name) or raw is not None and reserved_identifier(raw))
        imports = list(imports)
    graph = graphlib.TopologicalSorter()
    external, sdk, backends, layers, cycles = [], [], [], [], []
    standard = sys.stdlib_module_names | {"selkie", "numpy"}
    for (name, (path, _)), targets in zip(paths.items(), imports, strict=True):
        relative = path.relative_to(root)
        layer = _layer(name) if name != "selkie" else None
        allowed = standard
        if name.startswith("selkie.tests."):
            allowed |= (_GPU - {"torch", "mlx"}) | {"pytest", "ml_dtypes"}
        elif name.startswith("selkie.backends.tpu_pallas."):
            allowed |= {"jax", "jaxlib", "ml_dtypes"}
        for line, target in targets:
            module = target.partition(".")[0]
            detail = f"{relative}:{line} imports {target}"
            if module not in allowed:
                external.append(detail)
            if name == "selkie":
                continue  # The composition root owns lazy backend registration.
            if layer <= 3:
                if module in _GPU:
                    sdk.append(detail)
                elif module not in standard:
                    layers.append(detail)
            if any(name.startswith(prefix) and module in forbidden
                   for prefix, forbidden in _BACKEND_FORBIDDEN.items()):
                backends.append(detail)
            if module != "selkie":
                continue
            while target and target not in paths:
                target = target.rpartition(".")[0]
            if target == "selkie" and name.startswith("selkie.tests."):
                continue
            if not target or target == "selkie" or _layer(target) > layer:
                layers.append(detail)
            if name.startswith("selkie.backends.") and target.startswith("selkie.backends."):
                source, dest = name.split(".")[2], target.split(".")[2]
                if source != dest and dest != "base" and not (
                        dest == "metal_common" and source.startswith("metal")):
                    backends.append(detail)
            if target:
                graph.add(name, target)
    try:
        tuple(graph.static_order())
    except graphlib.CycleError as error:
        cycles.append(" -> ".join(error.args[1]))
    return {"Only declared imports": external, "No reserved identifiers": identifiers,
            "No accelerator SDK imports in layers 1–3": sdk,
            "Backend SDK and module isolation": backends,
            "Four-layer import order": layers, "Acyclic imports": cycles}


def _import_hf(args):
    from .core_ir import export_hf_via_subprocess, import_wire_ir_file, load_selkie_ir_artifact, save_selkie_ir

    exporter_options = args.exporter_python is not None or args.exporter_script is not None
    if args.verify:
        if args.out or args.compress or exporter_options:
            raise ValueError("--verify cannot be used with --out, --compress, --exporter-python or --exporter-script")
        artifact = load_selkie_ir_artifact(args.verify)
        digest = artifact.digest
    elif not args.out:
        raise ValueError("--out is required for import")
    elif args.wire:
        if exporter_options:
            raise ValueError("--wire cannot be used with --exporter-python or --exporter-script")
        digest = save_selkie_ir(import_wire_ir_file(args.wire), args.out, compress=args.compress, verify=False)
    else:
        digest = export_hf_via_subprocess(args.out, exporter_python=args.exporter_python or sys.executable,
                                         exporter_script=args.exporter_script,
                                         builtin=args.builtin, hf_model=args.hf_model, compress=args.compress)
    path = args.verify or args.out
    if args.json:
        _json(dict(path=str(path), graph_digest=digest, verified=True))
    else:
        print(f"{digest}  {path}")


def _doctor(args):
    checks = {}

    def record(label, ok=True, detail=""):
        checks[label] = dict(ok=ok, verdict="✓" if ok else "✗", detail=detail)

    record("Python", sys.version_info >= (3, 11), platform.python_version())
    record("OS and architecture", detail=f"{platform.system()} {platform.release()} {platform.machine()}")
    record("NumPy", detail=np.__version__)
    optional = sys.modules["selkie"]._optional_sdks()
    record("Optional SDK discovery", detail=", ".join(
        f"{name} {'available' if present else 'absent'}" for name, present in optional.items()))
    try:
        for label, errors in _source_checks(Path(__file__).resolve().parent).items():
            record(label, not errors, ", ".join(errors))
    except (SyntaxError, OSError, ImportError, ValueError) as error:
        record("Source inspection", False, str(error))
    label = "Heterogeneous platform apple10_cpu_ane"
    try:
        from .target import load_hardware_profile
        load_hardware_profile("apple10_cpu_ane")
        record(label)
    except (ImportError, OSError, TypeError, ValueError) as error:
        record(label, False, str(error))
    for name in _MODELS:
        label = f"Static isolation {name}"
        try:
            verify_static_isolation(build_model_spec(name))
            record(label)
        except Exception as error:
            record(label, False, str(error))
    try:
        verify_speculative_pair(qwen4_speculative_pair())
        record("Qwen4 speculative pair")
    except Exception as error:
        record("Qwen4 speculative pair", False, str(error))
    loaded = {name.partition(".")[0] for name in sys.modules.copy()}
    prohibited = sorted({"torch", "mlx"} & loaded)
    record("Framework isolation", not prohibited, ", ".join(prohibited))
    ok = all(check["ok"] for check in checks.values())
    verdict = "✓" if ok else "✗"
    if args.json:
        _json(dict(ok=ok, verdict=verdict, checks=checks, optional_sdks=optional))
    else:
        for label, check in checks.items():
            print(f"{check['verdict']} {label}  {check['detail']}".rstrip())
        print(f"{verdict} Overall")
    return 0 if ok else 1


def _hw_detect(args):
    from .hw_bayes import resolve_hardware
    from .hw_characterize import auto_characterize

    result = resolve_hardware(probe_fn=auto_characterize if args.probe else None,
                              force_characterize=args.characterize, use_cache=not args.no_cache)
    if args.json:
        _json(result.to_dict())
        return
    print(f"Detected  {result.probe.raw_name or 'unknown device'}")
    if result.match:
        print(f"Catalog   {result.match.prior.display_name} ({result.match.match_kind})")
    print(f"Source    {result.provenance}")
    if result.characterization:
        print(f"Measured  {result.characterization.backend}")
    if result.fallback_reason:
        print(f"Fallback  {result.fallback_reason}")
    _table(("Metric", "Median", "90% interval"), [
        (name, f"{p.median:.4g}", f"{p.ci90[0]:.4g} – {p.ci90[1]:.4g}")
        for name, p in result.posterior.params.items()])


def _wants_learn(argv: list[str]) -> bool:
    for token in argv:
        if token == "--":
            break
        if token == "--learn":
            return True
    return False


def _wants_tune(argv: list[str]) -> bool:
    for token in argv:
        if token == "--":
            break
        if not token.startswith("-"):
            return token == "tune"
    return False


def _learning_summary(result):
    print(f"Learning   {result.status}   {result.selection}   {result.wall_s:.3f} s")


def _tune(args):
    import math

    def integers(value, option):
        items = value.split(",")
        if not all(item.isascii() and item.isdecimal() for item in items):
            raise ValueError(f"{option} requires comma-separated integers")
        return tuple(map(int, items))

    cap = None
    if args.max_ram_gib is not None:
        if not math.isfinite(args.max_ram_gib) or args.max_ram_gib <= 0:
            raise ValueError("--max-ram-gib must be positive and finite")
        cap = round(args.max_ram_gib * _GIB)
    report = sys.modules["selkie"].tune(
        build_model_spec(args.model), args.target, batch_sizes=integers(args.batch_sizes, "--batch-sizes"),
        tune_batch=args.tune_batch, draft_ms=integers(args.draft_m, "--draft-m"),
        burst_ks=integers(args.burst_k, "--burst-k"),
        kv_dtypes=None if args.kv_dtypes is None else tuple(args.kv_dtypes.split(",")),
        allow_kv_quant=args.allow_kv_quant, max_kl=args.max_kl, sla_ms=args.sla_ms, ctx=args.ctx,
        budget_s=args.budget_s, max_ram_bytes=cap)
    if args.json:
        _json(report.to_dict())
    else:
        print(f"Learning   {report.status}   {report.selection}   {report.elapsed_s:.3f} s")
        _table(("Batch", "Draft M", "Verify M", "KV", "K", "Status", "Reasons"),
               ((c.batch_size, c.draft_m, c.verify_m, c.kv_dtype, c.burst_k, c.status,
                 ", ".join(c.reasons)) for c in report.cells))
    return 0 if report.status in ("completed", "budget_exhausted") and any(
        c.executable and c.status in ("prediction_only", "measured", "promoted") for c in report.cells) else 1


def main(argv: list[str] | None = None, *, registry=None) -> int:
    configure_utf8_stdio()

    from importlib.metadata import PackageNotFoundError, version as _pkg_version
    from .lower.execution_policy import register_execution_policy_args
    from .numcheck.command import register_subparser
    from .serve.engine import BackendUnavailableError

    argv = sys.argv[1:] if argv is None else argv
    learn_opt_in = _wants_learn(argv)
    tune_opt_in = _wants_tune(argv)
    json_errors = "--json" in argv
    parser = _ArgumentParser(prog="python -m selkie", description=__doc__, json_errors=json_errors)
    selkie_version = getattr(sys.modules.get("selkie"), "__version__", None)
    if not selkie_version:
        try:
            selkie_version = _pkg_version("selkie-ml")
        except PackageNotFoundError:
            selkie_version = "0.5.2"
    parser.add_argument("--version", action="version", version=selkie_version)
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser("import-hf", help="Import a static trace or verify portable CoreIR",
                                   json_errors=json_errors, allow_abbrev=False)
    importer.set_defaults(run=_import_hf)
    source = importer.add_mutually_exclusive_group(required=True)
    source.add_argument("--wire", type=Path)
    source.add_argument("--verify", type=Path)
    source.add_argument("--builtin", choices=("llama_mini", "qwen4_ple_hash"))
    source.add_argument("--hf-model")
    importer.add_argument("--exporter-python")
    importer.add_argument("--exporter-script", type=Path, help="Path to an external aot_export_hf.py")
    importer.add_argument("--out", type=Path)
    importer.add_argument("--compress", action="store_true")
    importer.add_argument("--json", action="store_true")
    numerical = register_subparser(commands, json_errors=json_errors)
    numerical.add_argument("--plugins", action="store_true", help="Load installed selkie.plugins entry points")
    numerical.set_defaults(run=_run_numcheck, registry=registry)
    if tune_opt_in:
        tune = commands.add_parser("tune", help="Tune a verified workload within a time budget",
                                   json_errors=json_errors, allow_abbrev=False)
        tune.set_defaults(run=_tune)
        tune.add_argument("model")
        tune.add_argument("--target", default="auto")
        tune.add_argument("--budget-s", required=True, type=float)
        tune.add_argument("--batch-sizes", default="1")
        tune.add_argument("--tune-batch", action="store_true")
        tune.add_argument("--draft-m", default="0,1,2,3")
        tune.add_argument("--burst-k", default="1")
        tune.add_argument("--kv-dtypes")
        tune.add_argument("--allow-kv-quant", action="store_true")
        tune.add_argument("--max-kl", type=float)
        tune.add_argument("--sla-ms", type=float)
        tune.add_argument("--ctx", type=int, default=2048)
        tune.add_argument("--max-ram-gib", type=float)
        tune.add_argument("--json", action="store_true")
    for name, handler, help_text in (
        ("models", _models, "List built-in models, storage and safety checks"),
        ("sim", _simulate, "Estimate round latency, throughput and memory use"),
        ("train-sim", _train_sim, "Estimate training step time and peak memory"),
        ("sensitivity", _simulate, "Compare hardware and model changes"),
        ("optimize", _optimize, "Search schedules and report the Pareto frontier"),
        ("calibrate", _calibrate, "Fit or validate a physical calibration overlay offline"),
        ("probe", _probe, "Inspect a device or list synthetic hardware profiles"),
        ("hw-detect", _hw_detect, "Detect hardware and estimate sustained performance"),
        ("profile", _profile, "Attribute hardware counters, calibrate physics residuals and diagnose rewrites"),
        ("doctor", _doctor, "Check the environment, import graph and model specifications"),
        ("serve", _serve, "Serve a model with the OpenAI HTTP API"),
        ("run", _run, "Generate a completion for one prompt"),
    ):
        cmd = commands.add_parser(name, help=help_text, description=help_text, json_errors=json_errors)
        cmd.set_defaults(run=handler)
        if learn_opt_in and name in {"optimize", "sim", "profile"}:
            cmd.add_argument("--learn", action="store_true", default=False, help="Enable local learning")
        cmd.add_argument("--json", action="store_true", help="Write machine-readable JSON")
        if name in {"serve", "optimize"}:
            register_execution_policy_args(cmd)
        if name in {"models", "doctor"}:
            continue
        if name in ("serve", "run"):
            cmd.add_argument("model", help="Local directory, GGUF file, Hub org/repo, or echo model name")
            cmd.add_argument("--backend", choices=("auto", "rocm_hip", "cuda_cute", "metal4",
                                                   "cpu_sme", "tpu_pallas", "echo",
                                                   "cuda", "metal", "rocm", "hip", "cpu", "tpu"),
                             default="auto", help="Use echo only for testing")
            cmd.add_argument("--quant", choices=("auto", "bf16", "fp16", "f32", "q4", "q4_g64", "q4_g128",
                                                 "q8", "fp8", "fp8_e4m3fn", "mxfp4", "nvfp4", "gguf",
                                                 "awq", "gptq", "compressed_tensors"),
                             default="auto")
            cmd.add_argument("--max-model-len", type=int, default=4096)
            cmd.add_argument("--served-model-name")
            if name == "run":
                cmd.add_argument("prompt")
                cmd.add_argument("--max-tokens", type=int, default=128)
                cmd.add_argument("--temperature", type=float, default=0.)
            else:
                cmd.add_argument("--host", default="127.0.0.1")
                cmd.add_argument("--port", type=int, default=8000)
                cmd.add_argument("--api-key", help="Require a Bearer token on /v1/*")
                cmd.add_argument("--cors-origin", help="Allow browser requests from this origin (or * for all)")
            continue
        if name == "hw-detect":
            cmd.add_argument("--probe", action="store_true", help="Check estimates against a live sample")
            cmd.add_argument("--characterize", action="store_true", help="Use fresh measurements alone")
            cmd.add_argument("--no-cache", action="store_true", help="Disable profile cache reads and writes")
            continue
        device = cmd.add_mutually_exclusive_group()
        device.add_argument("--target", default="auto",
                            help="Offline hardware profile (default infer from samples)" if name == "calibrate"
                            else "Hardware profile or probe driver (default auto)")
        if name == "calibrate":
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--from-counters", type=Path, help="CounterSample JSON or JSONL")
            source.add_argument("--from-receipts", type=Path, help="Physical overlay or sample batch JSON")
            cmd.add_argument("--out", type=Path, help="Destination for accepted overlays")
            cmd.add_argument("--validate-only", action="store_true", help="Report without writing a file")
            cmd.add_argument("--driver-major", type=int, help="Require this driver or supply it for missing SKUs")
            perturbation = cmd.add_mutually_exclusive_group()
            perturbation.add_argument("--require-measured-perturbation", action="store_true", default=True)
            perturbation.add_argument("--allow-unmeasured-perturbation", action="store_false",
                                      dest="require_measured_perturbation", help="Receipt replay only")
            continue
        if name in {"sim", "train-sim", "sensitivity", "optimize"}:
            cmd.add_argument("--physical-overlay", type=Path, help="Accepted SKU-specific calibration JSON")
        if name in {"probe", "sim"}:
            device.add_argument("--platform", help="Offline heterogeneous profile, e.g. apple10_cpu_ane")
        if name == "sim":
            cmd.add_argument("--phase", choices=("decode", "prefill"), default="decode",
                             help="Platform workload. For prefill, --m gives the prompt length")
            precision = cmd.add_mutually_exclusive_group()
            precision.add_argument("--allow-fp16-promotion", dest="promotion", action="store_true",
                                   default=None, help="Allow eligible dense FP16 projections (default)")
            precision.add_argument("--no-fp16-promotion", dest="promotion", action="store_false",
                                   help="Retain the original host precision")
        if name == "probe":
            cmd.add_argument("--cache-dir", type=Path, help="Directory for measured profiles")
            cmd.add_argument("--force", action="store_true", help="Refresh a driver measurement")
            cmd.add_argument("--list-targets", action="store_true", help="List all synthetic profiles")
            continue
        if name in {"train-sim", "profile"}:
            cmd.add_argument("--batch-size", type=int, default=1, help="Global batch size")
            cmd.add_argument("--seq-len", type=int, default=2048, help="Tokens per sequence")
            cmd.add_argument("--micro-batches", type=int, default=1, help="Microbatches per training step")
            cmd.add_argument("--chips", type=int, help="Number of accelerators (default profile mesh)")
            cmd.add_argument("--remat", choices=("none", "selective", "selective_attn", "selective_moe", "loop_boundary",
                                                  "per_layer", "auto"), help="Activation checkpointing policy")
        if name == "profile":
            cmd.add_argument("--training", action="store_true", help="Compare counters with a training step")
            cmd.add_argument("trace", type=Path, help="Counter trace file (JSON, XML or CSV)")
            cmd.add_argument("--backend", choices=("auto", "records", "metal4", "cuda_cute", "tpu_pallas"),
                             default="auto", help="Counter trace format (default auto)")
            cmd.add_argument("--capture-mode",
                             choices=("in_situ_whole_graph", "cold_flushed_micro", "hot_isolated_invalid"),
                             help="Require this capture mode, otherwise use trace provenance")
            comparison = cmd.add_mutually_exclusive_group()
            comparison.add_argument("--multistream", action="store_true", help="Compare with multistream physics")
            comparison.add_argument("--model", help="Optional built-in model name for physics residual comparison")
            cmd.add_argument("--m", type=int, default=16, help="Active streams / tokens per round (default 16)")
            cmd.add_argument("--ctx", type=int, default=2048, help="Context length (default 2048)")
            cmd.add_argument("--runtime", choices=("auto", "m4_direct"), default="auto",
                             help="Simulator runtime model (default auto)")
            cmd.add_argument("--allow-extrapolation", action="store_true",
                             help="Allow diagnostic simulation beyond verified model M/context limits")
            cmd.add_argument("--calibrate", action="store_true", help="Fit bounded ResidualCalibrator overlay")
            cmd.add_argument("--no-diagnose", action="store_true", help="Skip counter-guided rewrite proposals")
            cmd.add_argument("--max-proposals", type=int, default=8, help="Maximum rewrite proposals")
            continue
        search = name == "optimize"
        cmd.add_argument("model", help="Model name from the models command")
        if name == "train-sim":
            cmd.add_argument("--coeffs", type=Path, help="CalibrationCoeffs JSON or profile --calibrate JSON")
            cmd.add_argument("--auto-tune", action="store_true", help="Search for time and memory tradeoffs")
            continue
        cmd.add_argument("--m", type=int, default=None if search else 1, help="Tokens per verification round")
        cmd.add_argument("--ctx", type=int, default=None if search else 2048, help="Context length")
        cmd.add_argument("--el", type=float, default=None if search else 1.,
                         help="Expected tokens accepted per stream per round. Throughput sums all streams.")
        if search:
            cmd.add_argument("--max-ram-gib", type=float, metavar="GIB", help="Peak RAM limit")
            cmd.add_argument("--top-k", type=int, default=4, help="Number of candidates to retain")
            cmd.add_argument("--allow-bounded", action="store_true", help="Allow bounded reassociation")
            cmd.add_argument("--no-codec-search", action="store_true", help="Keep the model codecs")
        else:
            cmd.add_argument("--codec", help="Override the weight codec")
            cmd.add_argument("--kv-codec", metavar="KV", help="Override the key/value cache codec")
            cmd.add_argument("--allow-extrapolation", action="store_true",
                             help="Allow diagnostic simulation beyond verified model M/context limits")
        if name == "sensitivity":
            cmd.add_argument("--matrix", action="store_true", help="Include a cross-chip projection")
            cmd.add_argument("--all-chips", action="store_true", help="Include every chip in the matrix")
    args = parser.parse_args(argv)
    try:
        return args.run(args) or 0
    except BackendUnavailableError as error:
        if args.json:
            _json({"error": error.to_dict()})
        else:
            print(f"{parser.prog} {args.command} failed — {error.format_user_message()}", file=sys.stderr)
        return 1
    except (ValueError, TypeError, KeyError, PermissionError, OSError, ImportError,
            RuntimeError, OverflowError, ET.ParseError, json.JSONDecodeError) as error:
        message = f"SkuFingerprintMismatch: {error}" if isinstance(error, SkuFingerprintMismatch) else str(error)
        if args.json:
            details = {"error": message}
            if args.command == "import-hf":
                from .core_ir import AotImportError
                if isinstance(error, AotImportError):
                    details.update(category=error.category, node_index=error.node_index, op=error.op)
            _json(details)
        else:
            print(f"{parser.prog} {args.command} failed — {message}", file=sys.stderr)
        return 1
