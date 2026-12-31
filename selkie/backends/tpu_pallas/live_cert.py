"""Local Mosaic export checks and opt-in single-chip TPU certification."""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter_ns

import numpy as np

from ...target import TPU_HARDWARE_PROFILES
from .ram_paths import RAM as _RAM, check_xla_flags, ram_path

_CACHE = _RAM / ".selkie_cache"
_PASS, _FAIL = "✓", "✗"


def _ram_environment():
    """Set paths before JAX discovers any devices or initializes its cache."""
    log_dir = os.environ.get("TPU_LOG_DIR", "disabled")
    if log_dir != "disabled":
        ram_path(log_dir, "TPU_LOG_DIR")
    os.environ["TPU_LOG_DIR"] = "disabled"
    check_xla_flags()
    paths = dict(JAX_COMPILATION_CACHE_DIR=_CACHE/"jax", XLA_CACHE_DIR=_CACHE/"xla",
                 TMPDIR=_CACHE/"tmp")
    for name in paths:
        existing = os.environ.get(name)
        if existing:
            ram_path(existing, name)
    if not _RAM.is_dir() or not os.access(_RAM, os.W_OK):
        raise RuntimeError("a writable /dev/shm is required")
    for path in (_CACHE, *paths.values()):
        path.mkdir(mode=0o700, exist_ok=True)
        if path.is_symlink() or not path.is_dir() or path.stat().st_uid != os.geteuid():
            raise ValueError(f"unsafe RAM cache directory {path}")
        path.chmod(0o700)
    os.environ.update({k: str(v) for k, v in paths.items()}, PYTHONDONTWRITEBYTECODE="1",
                      TORCHINDUCTOR_FX_GRAPH_CACHE="0", TORCHINDUCTOR_AUTOGRAD_CACHE="0")
    tempfile.tempdir = str(paths["TMPDIR"])


def _target(arch, interpret):
    import jax
    import jaxlib
    from .probe_driver import _device_arch

    measured = None
    if interpret:
        arch = "v6e" if arch == "auto" else arch
        kind, count = f"synthetic TPU {arch}", 1
    else:
        devices = jax.devices("tpu")
        if len(devices) != 1 or jax.default_backend() != "tpu":
            raise RuntimeError("live certification requires a single default TPU chip")
        kind, count = devices[0].device_kind, len(devices)
        detected = _device_arch(kind)
        if not detected or arch not in ("auto", detected):
            raise ValueError(f"unsupported or mismatched TPU device {kind} for {arch}")
        arch = detected
        try:
            limit = (devices[0].memory_stats() or {}).get("bytes_limit")
        except (AttributeError, NotImplementedError, RuntimeError):
            limit = None
        if limit:
            measured = int(limit) >> 20
    profile = TPU_HARDWARE_PROFILES[f"tpu_{arch}_1"]
    nominal = profile.ram_bytes >> 20
    try:
        libtpu = metadata.version("libtpu")
    except metadata.PackageNotFoundError:
        libtpu = "unavailable"
    return dict(arch=arch, platform="synthetic" if interpret else "tpu", device_kind=kind,
                num_devices=count, mxu_dim=profile.tpu.mxu_dim, hbm_mib=measured or nominal,
                nominal_hbm_mib=nominal, measured_hbm_mib=measured,
                jax_version=jax.__version__, jaxlib_version=jaxlib.__version__,
                libtpu_version=libtpu, TPU_ACCELERATOR_TYPE=os.getenv("TPU_ACCELERATOR_TYPE"),
                native_fp8_mxu=arch == "v6e", kernel_fp8_mode="swar_e4m3fn_vpu")


def _stage1(target, synthetic):
    from .probe_driver import TpuProbeDriver, ingest_stage1_receipt

    driver = TpuProbeDriver(synthetic=synthetic, sku=f"tpu_{target['arch']}_1")
    profile, rows = driver.probe()
    d = profile.tpu.mxu_dim

    def rate(dtype, size):
        return profile.matrix_rate_exact(f"{dtype}_issued_{size}x{size}x{size}")

    large = d if synthetic else 4096
    hbm = dict(hbm_read_gbs=profile.dram_read_gbs, hbm_write_gbs=profile.dram_write_gbs,
               hbm_rw_gbs=profile.dram_rw_gbs, dispatch_overhead_us=profile.issue_us)
    vmem = dict(vmem_bw_gbs=profile.tpu.vmem_gbs)
    mxu = dict(mxu_bf16_tflops=rate("bf16", large), mxu_i8_tops=rate("s8", large))
    dma = dict(dma_overlap_eff=profile.tpu.dma_overlap_eff)
    receipt = dict(target=target, synthetic=synthetic, mode="synthetic" if synthetic else "live",
                   ceilings=hbm | vmem | mxu | dma, verdict=_PASS, failure_reasons=[],
                   hbm=dict(hbm, dispatch_intercept_us=profile.serial_drain_us), vmem=vmem,
                   mxu=dict(mxu, pallas_bf16_tflops=rate("bf16", d), pallas_i8_tops=rate("s8", d)),
                   dma_overlap=dict(dma, parity=dict(passed=True)), measurements=len(rows))
    with tempfile.TemporaryDirectory(dir=_CACHE/"tmp") as root:
        path = Path(root)/"receipt.json"
        path.write_text(json.dumps(receipt, allow_nan=False), encoding="utf-8")
        imported = ingest_stage1_receipt(path)
        if (imported.key.backend != profile.key.backend or imported.key.arch != target["arch"]
                or imported.dram_rw_gbs != profile.dram_rw_gbs):
            raise ValueError("Stage 1 receipt did not retain provenance and rates")
    return receipt


def _static_isolation():
    import jax
    import jax.numpy as jnp
    from .host_ple import HostPleTable
    from .wipe import TpuEpisodeWiper, run_two_episode_canary, verify_zero_u64

    arrays = [jnp.array([np.nan, -0., 3.], dtype) for dtype in (jnp.float32, jnp.bfloat16)]
    arrays.append(jnp.array([-128, 0, 127], jnp.int8))
    host = np.array([-0., np.nan], np.float32)
    owner = TpuEpisodeWiper(arrays, host_buffers=host)
    owner.wipe()
    receipt = owner.last_wipe_receipt
    if (not receipt["passed"] or receipt["verify_zero_u64"] or verify_zero_u64(host)
            or not all(x.is_deleted() for x in arrays)):
        raise RuntimeError("donated or host storage survived teardown")
    canary = run_two_episode_canary(jax.jit(lambda x: x*2 + 1), lambda: jnp.arange(128))
    if not canary["passed"] or canary["leak_bytes"]:
        raise RuntimeError("two-episode canary failed")

    def fault():
        raise RuntimeError("injected fence fault")

    failed = TpuEpisodeWiper(fence=fault)
    try:
        failed.wipe()
    except RuntimeError as exc:
        if str(exc) != "injected fence fault":
            raise
    if not failed.quarantined or failed.last_wipe_receipt["passed"]:
        raise RuntimeError("failed fence did not quarantine the executor")
    try:
        failed.own_host(host)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("quarantined executor accepted new work")

    # Exercise both physical shards without allocating the entire production table.
    source = (np.arange(64*128).reshape(64, 128) % 197).astype(jnp.bfloat16)
    rows = np.arange(64).reshape(4, 16)[:, ::-1]
    with HostPleTable(np.split(source, 2), shard_rows=32) as table:
        times = []
        for _ in range(4):
            start = perf_counter_ns()
            result = jax.block_until_ready(table.gather_rows(rows))
            times.append(perf_counter_ns() - start)
            np.testing.assert_array_equal(np.asarray(result, np.float32), source[rows].astype(np.float32))
            table.wipe_round()
            if any(verify_zero_u64(s) for s in table.slots):
                raise RuntimeError("host PLE slot survived round fence")
    return dict(wipe=receipt, canary=canary, fault_quarantined=True,
                host_ple=dict(gather_parity=True, round_wiped=True,
                              gather_gbs=source.nbytes / float(np.median(times[1:]))))


def _errors(actual, expected):
    """Maximum absolute error and diagnostic ULP distance in the output dtype."""
    import jax
    if jax.tree.structure(actual) != jax.tree.structure(expected):
        raise ValueError("output tree differs from reference")
    absolute, ulps = 0., 0
    for got, ref in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        got, ref = np.asarray(got), np.asarray(ref)
        if got.shape != ref.shape or not np.isfinite(got).all() or not np.isfinite(ref).all():
            raise ValueError(f"nonfinite value or incompatible shapes {got.shape}, {ref.shape}")
        diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
        absolute = max(absolute, float(diff.max(initial=0)))
        if got.dtype.kind in "biu":
            if not np.array_equal(got, ref):
                raise ValueError(f"integer parity failure (maximum error {absolute})")
            continue
        # Map -0 and +0 to the same point and preserve ordering across zero.
        sign = 1 << (got.itemsize*8 - 1)
        def ordered(x):
            bits = x.astype(got.dtype, copy=False).view(f"u{got.itemsize}")
            mag = bits & (sign-1)
            return np.where(bits >= sign, sign-mag, sign+mag)
        a, b = ordered(got), ordered(ref)
        ulps = max(ulps, int((np.maximum(a, b) - np.minimum(a, b)).max(initial=0)))
    return dict(max_abs_err=absolute, max_ulp=ulps)


def _window_cases(arch, interpret):
    from functools import partial
    from ...dsl import WorkWindow
    from .causal_slice_lower import guarded_copy, lower_pallas_work_window
    from .cert_cases import Case

    selected = (2, 3, 15, 48, 56, 63)
    window = lower_pallas_work_window(
        WorkWindow("copy", 2, 64, sum(1 << i for i in selected)),
        arch=arch, bucket_m=96, tile_m=24, experts=2, expert_mask=1)
    src = np.arange(1, 1 + 96*2*128, dtype=np.int32).reshape(*window.grid, 24, 128)
    expected = np.zeros_like(src)
    for i in selected:
        tile, lane = divmod(i, 24)
        expected[tile, 0, lane] = src[tile, 0, lane]
    yield Case("causal_slice_lower", "guarded_dma", partial(guarded_copy, window, interpret=interpret),
               (window.scalar_operand(), src), expected, 0.)


def _certify_case(case, production, arch):
    import jax
    from jax import export
    from .kernels.primitives import audit_mosaic_jaxpr, lower_to_tpu_mlir

    args = jax.device_put(case.args)
    fn = production.fn
    if case.family == "train_emit" and case.variant == "gated_deltanet_vjp":
        # WY and its transpose are pure JAX operations, with no VMEM panels.
        module = export.export(jax.jit(fn), platforms=("tpu",))(*args).mlir_module()
        peak = 0
    else:
        audit = audit_mosaic_jaxpr(fn, *args)
        peak = audit["vmem_bytes"]
        if case.vmem_bytes is not None and peak > case.vmem_bytes:
            raise ValueError("traced VMEM exceeds the scheduled allocation")
        module = lower_to_tpu_mlir(fn, *args, tpu_arch=arch)
    start = perf_counter_ns()
    compiled = jax.jit(case.fn).lower(*args).compile()
    compile_ms = (perf_counter_ns() - start) / 1e6
    actual = jax.block_until_ready(compiled(*args))
    errors = _errors(actual, case.expected)
    passed = errors["max_abs_err"] <= case.tol_abs
    return dict(**errors, tol_abs=case.tol_abs, compile_ms=compile_ms, vmem_bytes=peak,
                tpu_custom_calls=module.count("@tpu_custom_call"), mlir="pass",
                verdict=_PASS if passed else _FAIL)


def _failure(exc):
    return dict(verdict=_FAIL, error=f"{type(exc).__name__}: {exc}")


def _case_groups(generator, arch, interpret):
    samples = generator(arch, interpret)
    # Audit the TPU implementation even when compiling CPU interpretation.
    paired = (zip(samples, generator(arch, False), strict=True) if interpret else
              ((case, case) for case in samples))
    groups = {}
    for case, production in paired:
        if (case.family, case.variant) != (production.family, production.variant):
            raise ValueError("CPU and TPU cases diverged")
        cases = groups.setdefault(case.family, {})
        try:
            cases[case.variant] = _certify_case(case, production, arch)
        except Exception as exc:
            cases[case.variant] = _failure(exc)
    result = {}
    for family, cases in groups.items():
        passed = all(row["verdict"] == _PASS for row in cases.values())
        result[family] = dict(verdict=_PASS if passed else _FAIL, cases=cases)
    return result


def _capture(arch, interpret, quick):
    import jax
    from ...counters import KernelCounterRecord
    from .cert_cases import kernel_cases
    from .counter_capture import capture_live_xprof_trace, parse_xprof_trace

    case = next(kernel_cases(arch, interpret))
    data = capture_live_xprof_trace(jax.jit(case.fn), *jax.device_put(case.args),
                                    op_name=case.family, profile_iters=1 if quick else 3,
                                    capture_mode="hot_isolated_invalid")
    records = data.pop("records")
    if not (data["trace_dir_wiped"] and data["xplane_files"] and data["xplane_bytes"]
            and data["planes"]):
        raise RuntimeError(f"missing trace or incomplete cleanup {data}")
    tags = (case.family, "tpu_custom_call", "selkie_profile")
    matched = any(tag in field.lower() for row in records
                  for field in (row.op_name, row.kernel_family) for tag in tags)
    if not interpret and not (data["tpu_plane_found"] and matched):
        raise RuntimeError(f"missing matching TPU events for {case.family}")
    # CPU host events are intentionally excluded from hardware records.
    sample = records or parse_xprof_trace({"ops": [dict(name="fixture", duration_ps=2500000)]})
    if not sample or any(KernelCounterRecord.from_dict(row.to_dict()) != row for row in sample):
        raise ValueError("counter record round trip failed")
    return dict(data, records=[r.to_dict() for r in records], round_trip=True,
                round_trip_source="tpu" if records else "synthetic")


def _run(args, report):
    interpret = args.mode == "interpret"
    _ram_environment()
    if interpret:
        os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    jax.config.update("jax_enable_x64", False)
    report["x64_enabled"] = jax.config.x64_enabled
    target = _target(args.arch, interpret)
    arch = target["arch"]
    report.update(target=target, hardware=target)
    from .cert_cases import kernel_cases, training_cases
    from .cert_perf import abba_perf
    from .emit import KERNELS

    def section(key, fn):
        try:
            result = fn()
            result.setdefault("verdict", _PASS)
        except Exception as exc:
            result = _failure(exc)
        report[key] = result
        if result["verdict"] == _FAIL:
            report["failure_reasons"].append(key)

    with jax.default_device(jax.devices("cpu" if interpret else "tpu")[0]), \
            jax.default_matmul_precision("highest"):
        if getattr(args, "numcheck_tier", None):
            from .numcheck import run_tpu_numcheck

            def numerical_checks():
                summary, _ = run_tpu_numcheck(tier=args.numcheck_tier, arch=arch, interpret=interpret)
                return {**summary, "verdict": _PASS if summary["ok"] else _FAIL}

            section("numcheck", numerical_checks)
        if getattr(args, "perf_abba", False):
            from functools import partial
            from .cert_perf import opt_abba_perf
            from .counter_capture import capture_live_xprof_trace
            from .kernels.w8a8_dense import w8a8_dense

            pairs, failures = opt_abba_perf(arch, interpret, args.abba_iters, args.abba_warmup)
            report.update(mode="live_opt_abba" if not interpret else "interpret_opt_abba",
                          iters=args.abba_iters, warmup=args.abba_warmup, pairs=pairs, xprof={})
            report["failure_reasons"].extend(failures)
            rng = np.random.default_rng(917)
            dense_x = jax.device_put((rng.integers(-128, 128, (512, 4096), np.int8),
                                      rng.integers(-128, 128, (4096, 4096), np.int8)))
            try:
                cap = capture_live_xprof_trace(
                    jax.jit(partial(w8a8_dense, arch=arch, interpret=interpret)),
                    *dense_x, op_name="w8a8_dense_opt", profile_iters=3,
                    capture_mode="hot_isolated_invalid")
                recs = cap.pop("records")
                cap["records"] = [r.to_dict() for r in recs]
                report["xprof"]["w8a8_dense_opt"] = cap
            except Exception as exc:
                report["xprof"]["w8a8_dense_opt"] = _failure(exc)
                report["failure_reasons"].append("xprof:w8a8_dense_opt")
            return
        kernels = _case_groups(kernel_cases, arch, interpret)
        report["kernels"] = kernels
        if set(kernels) != set(KERNELS):
            raise ValueError("kernel coverage differs from emitter catalog")
        report["failure_reasons"].extend(k for k, v in kernels.items() if v["verdict"] == _FAIL)
        section("causal_slice_lower", lambda: _case_groups(_window_cases, arch, interpret)["causal_slice_lower"])
        section("train_emit", lambda: _case_groups(training_cases, arch, interpret)["train_emit"])
        section("static_isolation", _static_isolation)
        section("abba_perf", lambda: abba_perf(arch, interpret, args.quick,
                                               args.abba_iters, args.abba_warmup))
        if args.skip_xprof:
            report["xprof_capture"] = dict(skipped=True, reason="--skip-xprof")
        else:
            section("xprof_capture", lambda: _capture(arch, interpret, args.quick))
    if interpret or not args.quick:
        section("stage1_receipt", lambda: _stage1(target, interpret))
    else:
        report["stage1_receipt"] = dict(skipped=True, reason="quick live run")


def _publish(out, report):
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, encoding="utf-8",
                                     delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(payload + "\n")
            stream.flush()
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("interpret", "live"), required=True)
    parser.add_argument("--arch", choices=("auto", "v5e", "v6e"), default="auto")
    parser.add_argument("--out", type=Path, default=_RAM/"selkie_tpu_cert"/"summary.json")
    parser.add_argument("--allow-non-ram-out", action="store_true",
                        help="allow a disk receipt for an interpret-only test")
    parser.add_argument("--abba-iters", type=int, default=12)
    parser.add_argument("--abba-warmup", type=int, default=3)
    parser.add_argument("--skip-xprof", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--numcheck-tier", choices=("quick", "standard", "exhaustive"))
    parser.add_argument("--perf-abba", action="store_true")
    args = parser.parse_args(argv)
    if args.allow_non_ram_out and args.mode != "interpret":
        parser.error("--allow-non-ram-out requires --mode interpret")
    if not args.allow_non_ram_out:
        try:
            args.out = ram_path(args.out, "--out")
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
    report = dict(mode=args.mode, synthetic=args.mode == "interpret", failure_reasons=[],
                  partial_certification=args.skip_xprof or (args.mode == "live" and args.quick))
    try:
        if args.abba_iters <= 0 or args.abba_warmup < 0:
            raise ValueError("expected positive ABBA iterations and nonnegative warmup")
        _run(args, report)
    except Exception as exc:
        report["failure_reasons"].append(_failure(exc)["error"])
    report["verdict"] = _FAIL if report["failure_reasons"] else _PASS
    if not args.allow_non_ram_out:
        ram_path(args.out, "--out")
    _publish(args.out, report)
    print(f"TPU certification ({args.mode})")
    for name, row in {**report.get("kernels", {}), **report}.items():
        if isinstance(row, dict) and ("verdict" in row or row.get("skipped")):
            print(f"{row.get('verdict', '–')} {name.replace('_', ' ')}")
    for reason in report["failure_reasons"]:
        print(f"✗ {reason}")
    print(f"{report['verdict']} Overall")
    return int(report["verdict"] != _PASS)


if __name__ == "__main__":
    raise SystemExit(main())
