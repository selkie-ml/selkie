"""Public compiler API. Device discovery is delayed until a live probe is requested."""
from functools import cache
from importlib import import_module
import sys
import time
from types import ModuleType
from typing import Literal

__version__ = "0.5.2"
__all__ = (
    "__version__", "Schedule", "InterconnectSpec", "LossSpec", "OptimizerSpec",
    "RematPlan", "ShardingPlan", "TrainingGraph", "build_training_graph",
    "verify_training_graph", "StaticIsolationProof", "StaticIsolationPolicy",
    "CanonicalTarget", "DraftKLNeutral", "OrderPolicy", "PrefixInvariant",
    "StructuralCertificate", "VerificationError", "Allocation", "CheckedPlan",
    "CommitBinding", "DeltaJournalLayout", "EpisodeStoragePlan", "KernelSpec",
    "LayerVisit", "ModelSpec", "OpNode", "SpeculativePair", "StateSlot",
    "TensorSpec", "TypedKernel", "WeightPack", "WeightSpec", "WipeSpan",
    "OpKind", "Qwen4Config", "build_model_spec", "llama3_8b", "qwen3_30b_a3b",
    "qwen4_35b_a3b", "qwen4_mtp", "qwen4_speculative_pair",
    "DEFAULT_MODEL_REGISTRY", "CustomOpCost", "CustomOpExtension",
    "ModelRegistry", "dispatch_custom_op_emitter", "emit_custom_op",
    "load_entry_point_plugins", "pack_q4_g64", "repack_weights", "unpack_q4_g64",
    "build_episode_storage_plan", "verify_static_isolation",
    "verify_execution_plan_static_isolation", "verify_episode_storage_plan",
    "verify_model_spec", "verify_speculative_pair", "eval_numpy",
    "eval_numpy_outputs", "lower_model", "verify_plan", "PhysicalPlan",
    "TrainingConfig", "TrainingSimReport", "auto_tune_training",
    "simulate_training", "default_interconnect", "solve_sharding", "solve_remat",
    "probe", "resolve_profile", "optimize", "open_learning", "tune",
    "simulate_model", "sensitivity", "load_counter_trace",
)

from ._schedule import Schedule
from .autodiff import (
    InterconnectSpec, LossSpec, OptimizerSpec, RematPlan, ShardingPlan,
    TrainingGraph, build_training_graph, verify_training_graph, _register_remat_verifier,
)
from .contracts import (
    StaticIsolationProof, StaticIsolationPolicy, CanonicalTarget, DraftKLNeutral, OrderPolicy, PrefixInvariant,
    StructuralCertificate, VerificationError,
)
from .ir import (
    Allocation, CheckedPlan, CommitBinding, DeltaJournalLayout, EpisodeStoragePlan,
    KernelSpec, LayerVisit, ModelSpec, OpNode, SpeculativePair, StateSlot, TensorSpec,
    TypedKernel, WeightPack, WeightSpec, WipeSpan,
)
from .ops import OpKind
from .models import (
    Qwen4Config, build_model_spec, llama3_8b,
    qwen3_30b_a3b, qwen4_35b_a3b, qwen4_mtp, qwen4_speculative_pair,
)
from .registry import (
    DEFAULT_REGISTRY as DEFAULT_MODEL_REGISTRY, CustomOpCost, CustomOpExtension,
    ModelRegistry, dispatch_custom_op_emitter, emit_custom_op, load_entry_point_plugins,
)
from .pack import pack_q4_g64, repack_weights, unpack_q4_g64
from .verifier import (
    build_episode_storage_plan, verify_static_isolation, verify_execution_plan_static_isolation, verify_episode_storage_plan,
    verify_model_spec, verify_speculative_pair,
)
from .numpy_ref import eval_numpy, eval_numpy_outputs
from .lower.plan import lower as lower_model, verify_plan
from .lower.physical_ir import PhysicalPlan

from .verifier_core import _register_default_registry

_register_default_registry(DEFAULT_MODEL_REGISTRY)

_NUMCHECK_BACKENDS = ("cuda", "cuda_cute", "tpu", "tpu_pallas", "metal4", "metal4_nax",
                      "cpu_sme", "apple_ane", "rocm_hip")


def _probe_backend_blocker(name, device):
    """Explain failed discovery without importing SDKs or initializing devices."""
    from pathlib import Path
    import platform
    from shutil import which

    missing = []
    if name == "metal4":
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            return "requires Apple Silicon and macOS 26+"
        major = platform.mac_ver()[0].partition(".")[0]
        if not major.isdigit() or int(major) < 26:
            missing.append("macOS 26+")
        if not which("xcrun"):
            missing.append("Xcode tools (xcrun)")
    elif name == "cuda_cute":
        if not which("nvidia-smi"):
            missing.append("nvidia-smi on PATH")
        elif device.platform != "nvidia_cuda":
            missing.append("an NVIDIA GPU visible to nvidia-smi")
    elif name == "rocm_hip":
        if platform.system() != "Linux":
            return "requires Linux and a gfx942 GPU"
        for path in ("/dev/kfd", "/usr/bin/hipcc"):
            if not Path(path).exists():
                missing.append(path)
        if device.platform == "amd_rocm" and device.arch and device.arch.split(":")[0] != "gfx942":
            missing.append(f"gfx942 GPU (found {device.arch})")
    if missing:
        return "requires " + ", ".join(missing)
    return "device detection failed, check the GPU and driver"


def _resolve_serve_engine(model, *, backend="auto", quant="auto", max_model_len=4096,
                          served_model_name=None, trust_model_dir=True, execution_policy=None, **kwargs):
    """Keep SDK imports behind explicit selection of a single local backend."""
    from pathlib import Path
    import platform

    from .serve.engine import BackendUnavailableError, EchoServeEngine
    from .serve.hf_loader import _ALIASES

    if type(max_model_len) is not int or max_model_len <= 0:
        raise ValueError("max_model_len must be a positive integer")
    options = dict(max_model_len=max_model_len, served_model_name=served_model_name)
    if execution_policy is not None:
        from .lower.execution_policy import parse_execution_policy
        execution_policy = parse_execution_policy(execution_policy, allow_fast_opt_in=True).value
    if backend == "echo":
        engine = EchoServeEngine(model, **options, **kwargs)
        if execution_policy is not None:
            engine.execution_policy = execution_policy
        return engine
    backend = _ALIASES.get(backend, backend)
    if backend not in ("auto", "metal4", "rocm_hip", "cuda_cute", "cpu_sme", "tpu_pallas"):
        raise BackendUnavailableError(
            f"Unknown serving backend {backend!r}", backend=backend,
            requirement="supported backend name (auto, metal4, cuda_cute, rocm_hip, cpu_sme, tpu_pallas, or echo)",
            hint="Use --backend cpu_sme for local CPU inference or --backend echo for smoke testing.")
    if not trust_model_dir:
        raise BackendUnavailableError(
            "Only trusted local model directories are supported", backend=backend,
            requirement="a trusted local model directory",
            hint="Select a checkpoint you trust or use --backend echo without weights.")
    detected = f"{platform.system()} {platform.machine()}"
    if isinstance(model, str) and not Path(model).exists():
        from .serve.hf_hub import is_hf_repo_id, resolve_or_download_hf_repo

        if is_hf_repo_id(model):
            options["served_model_name"] = served_model_name or model
            model = resolve_or_download_hf_repo(model)
    directory = Path(model)
    standalone_gguf = directory.is_file() and directory.suffix.lower() == ".gguf"
    if not directory.is_dir() and not standalone_gguf:
        reason = "is not a directory" if directory.exists() else "does not exist"
        raise BackendUnavailableError(
            f"Model path {model} {reason}. Use --backend echo for testing.", backend=backend,
            detected=detected, requirement=f"local model directory at {model}",
            hint="Pass a local Hugging Face checkpoint directory containing config.json, tokenizer.json, "
                 "and safetensors weights, or run `selkie serve demo --backend echo` to smoke-test "
                 "the OpenAI endpoint without weights.")
    if backend == "auto" and standalone_gguf:
        # The CPU adapter currently owns standalone GGUF execution.
        from .backends import cpu_sme
        if cpu_sme.available():
            backend = "cpu_sme"
    if backend == "auto":
        from .hw_detect import detect_hardware

        device = detect_hardware()
        name = getattr(device, "raw_name", "")
        if name and name != platform.machine():
            detected += f", {name}"
        if device.platform:
            detected += f", {device.platform}"
        backend = {"apple_silicon": "metal4", "amd_rocm": "rocm_hip",
                   "nvidia_cuda": "cuda_cute", "google_tpu": "tpu_pallas"}.get(device.platform)
        if backend is None or device.detection_failed:
            raise BackendUnavailableError(
                "No supported accelerator detected. Use --backend cpu_sme for CPU inference "
                "or --backend echo for smoke testing.",
                backend="auto", detected=detected,
                requirement="a supported local serving accelerator (metal4, cuda_cute, or rocm_hip)",
                details=[f"{name}: {_probe_backend_blocker(name, device)}"
                         for name in ("metal4", "cuda_cute", "rocm_hip")],
                hint="Run `selkie hw-detect` and `selkie doctor`.\n"
                     "  Test without weights with `selkie serve demo --backend echo`.")
    try:
        adapter = import_module(f".backends.{backend}.serve_adapter", __name__)
        if execution_policy is not None:
            from inspect import Parameter, signature
            params = signature(adapter.create_serve_engine).parameters
            if "execution_policy" in params or any(p.kind == Parameter.VAR_KEYWORD for p in params.values()):
                options["execution_policy"] = execution_policy
        engine = adapter.create_serve_engine(model, quant=quant, **options, **kwargs)
        if execution_policy is not None and getattr(engine, "execution_policy", None) is None:
            engine.execution_policy = execution_policy
        return engine
    except BackendUnavailableError:
        raise
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise BackendUnavailableError(
            f"Could not start {backend}", backend=backend, detected=detected,
            requirement=f"working {backend} runtime and compatible local checkpoint",
            details=(" ".join(str(exc).split())[:512],),
            hint="Run `selkie hw-detect` and `selkie doctor`, then check the checkpoint files.") from exc


def _dispatch_numcheck_backend(backend, *, args, names, output, repro_text=None):
    if backend not in _NUMCHECK_BACKENDS:
        return None

    from dataclasses import replace
    from .numcheck.registry import NumcheckRegistry, default_registry
    from .numcheck.report import format_report, json_safe
    from .numcheck.runner import run_suite
    from .numcheck.shrink import read_recipe
    from .numcheck.types import ExitCode, Tier

    if repro_text is not None and (args.ops or args.checks):
        raise ValueError("replay selects its own cases and checks")
    module = {"cuda": "cuda_cute", "tpu": "tpu_pallas", "metal4_nax": "metal4"}.get(backend, backend)
    try:
        adapter = import_module(f".backends.{module}.numcheck", __name__)
        if module == "tpu_pallas":
            if output.path is not None:
                try:
                    output.publish = adapter._json_writer(output.stack, output.path, allow_non_ram=False)
                except (ValueError, OSError, RuntimeError) as exc:
                    raise ValueError(f"invalid --json destination: {exc}") from exc
            if not args.list:
                adapter._ram_environment(output.stack)
    except (ImportError, OSError, RuntimeError) as exc:
        if module == "tpu_pallas" and output.path is not None and output.publish is None:
            raise ValueError("TPU JSON destination requires the RAM-only writer") from exc
        error = f"{backend} unavailable_on_host: {exc}"
        code = ExitCode.INFRA_ERROR
        return dict(backend=backend, ok=False, error=error, exit_code=code), f"✗  {error}", code

    arch = args.arch
    registry = None
    if module == "tpu_pallas":
        arch = arch or "auto"
        if args.list or repro_text is not None:
            specs = adapter._select(Tier.EXHAUSTIVE, None, arch, False)
            if args.list:
                result = dict(backends=("tpu", "tpu_pallas"), cases=[s.name for s in specs])
            else:
                registry = adapter.register_tpu_backend(NumcheckRegistry(specs), arch=arch, interpret=None)
    elif module == "cuda_cute":
        if args.list:
            result = dict(backends=("cuda", "cuda_cute"),
                          cases=[s.name for s in adapter.cuda_cases(Tier.EXHAUSTIVE)])
        elif repro_text is not None:
            registry = replace(adapter.default_cuda_registry(),
                               cases=default_registry().cases + adapter.cuda_cases(Tier.EXHAUSTIVE))
    elif module == "rocm_hip":
        registry = adapter.registry()
        if args.list:
            result = dict(backends=registry.list_backends(), cases=registry.list_cases())
    else:
        if backend == "metal4_nax":
            specs, factory = adapter.metal4_nax_cases(), adapter.make_nax_adapter
        elif backend == "metal4":
            specs, factory = adapter.metal4_cases(), adapter.make_adapter
        else:
            specs, factory = adapter.cases(), adapter.make_adapter
        registry = NumcheckRegistry(tuple(specs)).register_backend(backend, factory)
        if args.list:
            result = dict(backends=registry.list_backends(), cases=registry.list_cases())

    if args.list:
        human = "\n".join(f"{k}  {', '.join(v)}" for k, v in result.items())
        return result, human, ExitCode.PASS

    recipe = read_recipe(repro_text, registry) if repro_text is not None else None
    if recipe and recipe.backend != backend:
        raise ValueError("replay backend does not match requested backend")
    options = dict(backend=backend, tier=args.tier, arch=arch, cold=args.cold, seed=args.seed,
                   ops=names(args.ops), checks=names(args.checks), budget_s=args.budget_s,
                   max_new_compiles=args.max_new_compiles)
    if module == "cuda_cute":
        report = adapter.run_suite(**options, repro=recipe)
        result = json_safe(report)
        result["cuda_numcheck"] = result["checks_summary"]
        return result, format_report(report), report.exit_code

    if module == "tpu_pallas":
        if recipe:
            from .numcheck.bank import ALL_LANES
            if recipe.mutation is not None or recipe.lanes != ALL_LANES:
                raise ValueError("TPU replay requires all lanes and no mutation")
            options.update(tier=recipe.tier, arch=recipe.arch or arch, seed=recipe.seed,
                           ops=(recipe.op_name,), checks=recipe.checks or None)
        result, report = adapter.run_tpu_numcheck(**options, interpret=None)
    else:
        report = run_suite(**options, registry=registry, repro=recipe)

    errors = report.checks_summary["errors"]
    if report.exit_code == ExitCode.INFRA_ERROR and errors:
        errors = tuple(f"unavailable_on_host: {error}"
                       if "unavailable_on_host" not in error and
                       ("unavailable" in error.lower() or "no tpu available" in error.lower())
                       else error for error in errors)
        report = replace(report, checks_summary=dict(report.checks_summary, errors=errors))
    if module == "tpu_pallas":
        result["checks_summary"] = json_safe(report.checks_summary)
        return result, adapter._human(result, report), report.exit_code
    return json_safe(report), format_report(report), report.exit_code


def _optional(name):
    try:
        return import_module("." + name, __name__)
    except ModuleNotFoundError as exc:
        if not exc.name.startswith("selkie."):
            raise
        return None


def _partition_platform(*args, **kwargs):
    from .lower.hw_solver import partition_heterogeneous
    return partition_heterogeneous(*args, **kwargs)


def _register_training(module):
    # Either solver can be the importer of train_sim. In that case wait
    # for importlib to publish the completed solver before binding it.
    lower = sys.modules[__name__ + ".lower"]
    for name in ("sharding", "checkpointing"):
        if __name__ + ".lower." + name in sys.modules and name not in vars(lower):
            class PendingSolver(ModuleType):
                def __setattr__(self, attr, value):
                    super().__setattr__(attr, value)
                    if attr == name:
                        self.__class__ = ModuleType
                        _register_training(module)

            lower.__class__ = PendingSolver
            return
    from .lower import sharding
    from .lower.checkpointing import _verify_remat_accounting, solve_remat

    _register_remat_verifier(_verify_remat_accounting)
    module._register_remat_solver(solve_remat)
    module._register_sharding_solver(sharding.solve_sharding, sharding.default_interconnect, sharding.valid)
    module._register_auto_tuner(sharding.auto_tune_training)


class _Package(ModuleType):
    """Wire portable services on first import, including direct submodule imports."""
    def __setattr__(self, name, value):
        if isinstance(value, ModuleType) and value.__name__ == __name__ + "." + name:
            # Preserve the public functions that share a submodule name.
            if name == "optimize":
                value._resolve_calibration = _resolve_calibration
                return
            if name in ("probe", "sensitivity"):
                return
            if name == "model_sim":
                value._register_platform_partitioner(_partition_platform)
            elif name == "train_sim":
                _register_training(value)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Package


@cache
def _register_metal():
    import sys
    if sys.platform != "darwin":
        return
    try:
        from .backends.metal_common.probe_driver import MetalProbeDriver, available
    except (ImportError, OSError, RuntimeError):
        return
    _optional("probe").register_probe_driver("metal4_nax", MetalProbeDriver, available=available)
    try:
        from .backends.metal3_simdgroup.probe import Metal3ProbeDriver
        _optional("probe").register_probe_driver("metal3_simdgroup", Metal3ProbeDriver, available=available)
    except (ImportError, OSError, RuntimeError):
        pass


def _cuda_available():
    try:
        from .backends.cuda_cute.counter_driver import cuda_driver_available
        return cuda_driver_available()
    except (ImportError, OSError, RuntimeError):
        return False


def _register_cuda():
    if not _cuda_available():
        return False
    from .backends.cuda_cute import CudaProbeDriver

    _optional("probe").register_probe_driver("cuda_cute", CudaProbeDriver, available=_cuda_available)
    return True


def _optional_sdks():
    tpu = _optional("backends.tpu_pallas")
    return {} if tpu is None else tpu.optional_sdks()


@cache
def _register_tpu():
    # The live probe module initializes JAX at import time.
    def driver():
        from .backends.tpu_pallas.probe_driver import TpuProbeDriver
        return TpuProbeDriver()

    def available():
        from .backends.tpu_pallas.probe_driver import available as tpu_available
        return tpu_available()

    _optional("probe").register_probe_driver("tpu_pallas", driver, available=available)


def _register_target(target):
    if not isinstance(target, str):
        return
    _hardware = _optional("probe")
    if _hardware is not None and target in _hardware.EXPLICIT_PROBE_TARGETS:
        try:
            if target == "cpu_sme":
                from .backends.cpu_sme import CpuSmeProbeDriver as driver, available
            else:
                from .backends.apple_ane import AppleAneProbeDriver as driver, available
            _hardware.register_probe_driver(target, driver, available=available)
        except (ImportError, OSError, RuntimeError):
            pass
        return
    if target in ("auto", "metal4_nax", "metal3_simdgroup"):
        _register_metal()
    if target in ("auto", "cuda_cute") and _register_cuda():
        return
    if target in ("auto", "tpu_pallas"):
        _register_tpu()


_register_drivers = _register_target


def probe(target="auto", *, cache_dir=None, force=False):
    _hardware = _optional("probe")
    if _hardware is None:
        raise ImportError("Selkie hardware probing is unavailable")
    _register_drivers(target)
    return _hardware.probe(target, cache_dir=cache_dir, force=force)


def resolve_profile(target="auto", *, probe_fn=None):
    """Resolve static profiles locally and register live drivers only on demand."""
    _model_sim = _optional("model_sim")
    if _model_sim is None:
        raise ImportError("Selkie model simulation is unavailable")
    if probe_fn is None:
        probe_fn = probe  # The public probe performs its own lazy registration.
    else:
        _register_drivers(target)
    return _model_sim.resolve_profile(target, probe_fn=probe_fn)


def _resolve_calibration(target, learning_mode, strict_calibration):
    """Composition hook shared by the public and direct optimizer entry points."""
    provenance = None
    live = target if isinstance(target, str) else getattr(getattr(target, "key", None), "backend", None)
    if strict_calibration or learning_mode == "auto" and live in (
            "auto", "cuda_cute", "rocm_hip", "metal4", "metal4_nax", "metal3_simdgroup",
            "tpu_pallas", "cpu_sme", "host_cpu"):
        with open_learning(target, learning_mode=learning_mode, strict_calibration=strict_calibration) as session:
            session.calibrate()
            provenance = session.calibration_provenance
            if session.backend is not None:
                target = session._profile()
    if learning_mode == "auto" and isinstance(target, str) and target != "auto":
        _register_drivers(target)
    return target, provenance


def optimize(model_spec, target="auto", *, learning_mode: Literal["auto", "prediction_only"] = "auto",
             strict_calibration: bool = False, **options):
    _search = _optional("optimize")
    if _search is None:
        raise ImportError("Selkie schedule optimization is unavailable")
    return _search.optimize(model_spec, target, learning_mode=learning_mode,
                            strict_calibration=strict_calibration, **options)


def open_learning(target="auto", *, root=None, kink_record=None, backend=None, evidence=None,
                  promotion=None, scheduler=None, clock_ns=None,
                  learning_mode: Literal["auto", "prediction_only"] = "auto",
                  strict_calibration: bool = False, budget_s=None):
    """Open a synchronous learning session. Catalog profiles remain offline."""
    clock = clock_ns or time.monotonic_ns
    start = clock()
    from .runtime.learn_registry import resolve_learning_backend
    from .runtime.learn_session import LearningSession, PASSIVE_DEADLINE_S

    if backend is None:
        budget = PASSIVE_DEADLINE_S if budget_s is None else budget_s
        backend = resolve_learning_backend(target, learning_mode=learning_mode, clock_ns=clock_ns,
                                           deadline_ns=start + round(budget * 1e9))
    session = LearningSession(target, root=root, kink_record=kink_record, backend=backend, evidence=evidence,
                              promotion=promotion, scheduler=scheduler, clock_ns=clock_ns,
                              learning_mode=learning_mode, strict_calibration=strict_calibration)
    session._discovery_ns = max(0, clock() - start)
    return session


def tune(model_spec, target="auto", *, batch_sizes=(1,), tune_batch=False, draft_ms=(0, 1, 2, 3),
         burst_ks=(1,), kv_dtypes=None, allow_kv_quant=False, max_kl=None, sla_ms=None, ctx=2048,
         budget_s: float, max_ram_bytes=None, root=None, kink_record=None, backend=None,
         evidence=None, promotion=None, scheduler=None, clock_ns=None,
         learning_mode: Literal["auto", "prediction_only"] = "auto",
         strict_calibration: bool = False):
    """Validate the sweep before opening any backend or persistent namespace."""
    from .runtime.learn_session import TuneConfig

    config = TuneConfig(batch_sizes=batch_sizes, tune_batch=tune_batch, draft_ms=draft_ms,
                        burst_ks=burst_ks, kv_dtypes=kv_dtypes, allow_kv_quant=allow_kv_quant,
                        max_kl=max_kl, sla_ms=sla_ms, ctx=ctx, budget_s=budget_s, max_ram_bytes=max_ram_bytes)
    with open_learning(target, root=root, kink_record=kink_record, backend=backend, evidence=evidence, budget_s=budget_s,
                       promotion=promotion, scheduler=scheduler, clock_ns=clock_ns,
                       learning_mode=learning_mode, strict_calibration=strict_calibration) as session:
        return session.tune(model_spec, config)


def simulate_model(spec, target="auto", **options):
    """Simulate a model on a named target or a supplied hardware profile."""
    _model_sim = _optional("model_sim")
    if _model_sim is None:
        raise ImportError("Selkie model simulation is unavailable")
    profile = resolve_profile(target)
    return _model_sim.simulate_model(spec, profile, **options)


def sensitivity(model_spec, target="auto", **options):
    """Estimate how changes to hardware and model settings affect performance."""
    _sensitivity = _optional("sensitivity")
    if _sensitivity is None:
        raise ImportError("Selkie sensitivity analysis is unavailable")
    _register_drivers(target)
    return _sensitivity.analyze_sensitivity(model_spec, target, **options)


def load_counter_trace(path, *, backend="auto", capture_mode="in_situ_whole_graph",
                       hw_or_profile=None, **options):
    """Load hardware counter traces across Metal 4, CUDA NCU/CUPTI, TPU XProf, or canonical JSON."""
    import json
    from pathlib import Path

    from .counters import KernelCounterRecord

    trace_path = Path(path)
    text = trace_path.read_text(encoding="utf-8")
    suffix = trace_path.suffix.lower()

    def _is_canonical_record(obj):
        return (isinstance(obj, dict) and "counters" not in obj
                and {"op_name", "kernel_family", "capture_mode", "gpu_us"} <= obj.keys())

    parsed = None
    if suffix != ".xml" and suffix != ".csv":
        parsed = json.loads(text)

    if backend == "auto":
        if suffix == ".xml":
            backend = "metal4"
        elif suffix == ".csv":
            backend = "cuda_cute"
        else:
            if isinstance(parsed, dict) and "counters" in parsed:
                backend = "metal4"
            elif isinstance(parsed, list) and parsed and isinstance(parsed[0], dict) and "counters" in parsed[0]:
                backend = "metal4"
            elif _is_canonical_record(parsed):
                backend = "records"
            elif isinstance(parsed, dict) and "records" in parsed and isinstance(parsed["records"], list):
                items = parsed["records"]
                if not items or _is_canonical_record(items[0]):
                    backend = "records"
                else:
                    backend = "cuda_cute"
            elif isinstance(parsed, list) and parsed and _is_canonical_record(parsed[0]):
                backend = "records"
            elif isinstance(parsed, dict) and any(
                k in parsed for k in ("ops", "hlo_ops", "op_profile", "xspace", "planes", "by_program")
            ):
                backend = "tpu_pallas"
            else:
                backend = "cuda_cute"

    if backend == "records":
        raw = parsed if parsed is not None else json.loads(text)
        items = [raw] if _is_canonical_record(raw) else raw
        if isinstance(items, dict):
            items = items.get("records")
        if not isinstance(items, list):
            raise ValueError("canonical records payload must be a record object or list")

        return [KernelCounterRecord.from_dict(item) for item in items]

    if backend == "metal4":
        from .backends.metal4.counter_capture import (
            normalize_xctrace_summary, parse_xctrace_gpu_counters_xml,
        )
        if suffix == ".xml":
            xml_parsed = parse_xctrace_gpu_counters_xml(text)
            if (xml_parsed["sample_count"] <= 0 or xml_parsed["start_ns"] is None
                    or xml_parsed["end_ns"] is None or xml_parsed["end_ns"] <= xml_parsed["start_ns"]):
                raise ValueError("XML trace contains no active GPU counter samples")
            gpu_us = xml_parsed["active_span_ns"] / 1000.0
            scope = xml_parsed["duration_scope"]
            return [normalize_xctrace_summary(
                xml_parsed["counters"], op_name=trace_path.stem, kernel_family=trace_path.stem,
                gpu_us=gpu_us, capture_mode=capture_mode,
                granularity="family" if scope == "active_window" else "whole_graph",
                sample_count=xml_parsed["sample_count"],
                counter_units=xml_parsed["counter_units"], **options,
            )]
        raw = parsed if parsed is not None else json.loads(text)
        meta_keys = (
            "granularity", "op_ids", "dispatch_count", "grid", "threads", "perturbation_pct",
            "sample_count", "flush_bytes", "per_iter_flush", "working_set_bytes",
            "graph_working_set_bytes", "compulsory_read_bytes", "compulsory_write_bytes",
            "expected_ops", "partials_bytes", "empty_tg_fraction", "has_loop_carried_accum",
        )

        def _norm_metal_item(item, default_name):
            if "gpu_us" in item and item["gpu_us"] is not None:
                gpu_us = float(item["gpu_us"])
            elif (item.get("start_ns") is not None and item.get("end_ns") is not None
                  and item["end_ns"] > item["start_ns"]):
                gpu_us = (item["end_ns"] - item["start_ns"]) / 1000.0
            else:
                raise ValueError("metal4 counter JSON requires positive gpu_us or start_ns/end_ns")
            kwargs = {k: item[k] for k in meta_keys if k in item and item[k] is not None}
            kwargs.update(options)
            return normalize_xctrace_summary(
                item["counters"],
                op_name=item.get("op_name", default_name),
                kernel_family=item.get("kernel_family", item.get("op_name", default_name)),
                gpu_us=gpu_us,
                capture_mode=item.get("capture_mode", capture_mode),
                counter_units=item.get("counter_units"),
                **kwargs,
            )

        if isinstance(raw, dict) and "counters" in raw:
            return [_norm_metal_item(raw, trace_path.stem)]
        if isinstance(raw, list) and all(isinstance(it, dict) and "counters" in it for it in raw):
            return [_norm_metal_item(it, f"{trace_path.stem}_{idx}") for idx, it in enumerate(raw)]
        raise ValueError("unsupported metal4 counter JSON layout")

    if backend == "cuda_cute":
        from .backends.cuda_cute.counter_capture import (
            _boolean, parse_cupti_records, parse_ncu_csv, parse_ncu_json,
        )
        if suffix == ".csv":
            cache_ctrl = _boolean(options.pop("cache_control_all", False))
            return parse_ncu_csv(text, capture_mode=capture_mode, cache_control_all=cache_ctrl,
                                 hw_or_profile=hw_or_profile, **options)
        raw = parsed if parsed is not None else json.loads(text)
        if isinstance(raw, dict) and "activities" in raw and not any(
                k in raw for k in ("kernels", "records", "results", "rows")):
            return parse_cupti_records(raw, capture_mode=capture_mode, hw_or_profile=hw_or_profile, **options)
        cache_ctrl = _boolean(options.pop(
            "cache_control_all",
            isinstance(raw, dict) and str(raw.get("cache_control", "")).lower() == "all",
        ))
        return parse_ncu_json(raw, capture_mode=capture_mode, cache_control_all=cache_ctrl,
                              hw_or_profile=hw_or_profile, **options)

    if backend == "tpu_pallas":
        from .backends.tpu_pallas.counter_capture import parse_xprof_trace
        return parse_xprof_trace(text, capture_mode=capture_mode, **options)
    raise ValueError(f"unknown counter backend {backend!r}")


def __getattr__(name):
    portable = {"_hardware": "probe", "_search": "optimize", "_model_sim": "model_sim",
                "_sensitivity": "sensitivity"}
    if name in portable:
        return _optional(portable[name])
    if name in ("TrainingConfig", "TrainingSimReport", "auto_tune_training", "simulate_training"):
        return getattr(_optional("train_sim"), name)
    if name in ("default_interconnect", "solve_sharding", "solve_remat"):
        return getattr(_optional("lower.checkpointing" if name == "solve_remat" else "lower.sharding"), name)
    if name in ("fuse_model", "verify_fused_graph", "FusedGraph", "FusedOp", "FusionRule",
                "WeightTransformSpec", "StateLayoutGroup", "DEFAULT_FUSION_RULES",
                "CachePressureReport", "CachePressureCost", "estimate_model_cache_pressure",
                "price_fusion_candidate", "select_model_split_factor"):
        return getattr(import_module(".lower.fusion", __name__), name)
    if name in ("compile_model_metal4", "CompiledMetal4Model", "Metal4ModelRunner",
                "EmitterRegistry", "EmitterEntry", "DEFAULT_REGISTRY", "register_emitter",
                "register_epoch_pass", "materialize_model_metal4_plan"):
        return getattr(import_module(".backends.metal4", __name__), name)
    exports = {"GridPolicy": "lower.execution_plan",
               "detect_hardware": "hw_detect", "HardwareCatalog": "hw_catalog",
               "resolve_hardware": "hw_bayes", "BayesianHardwareModel": "hw_bayes",
               "target_from_resolved_profile": "hw_bayes",
               "algebra": "algebra",
               "sim": "sim", "speculate": "speculate",
               "TargetProfile": "target", "TpuCapabilities": "target",
               "HardwareProfile": "target", "PlatformKnowledge": "target",
               "load_hardware_profile": "target", "HETEROGENEOUS_PROFILES": "target",
               "MultiStreamSpec": "sim", "MultiStreamReport": "sim",
               "HeteroOp": "sim", "HeteroRegion": "sim", "HeteroBoundary": "sim",
               "HeteroProgram": "sim", "PlatformReport": "sim", "evaluate_platform_mape": "sim",
               "HeterogeneousPlan": "lower.hw_solver", "partition_heterogeneous": "lower.hw_solver",
               "extract_hetero_ops": "lower.hw_solver", "simulate_platform": "model_sim",
               "REFERENCE_TARGET_PROFILES": "target", "HardwareKnowledge": "hw_knowledge",
               "hw_from_tpu_stage1_receipt": "hw_knowledge",
               "WorkloadQuery": "lower.hw_solver", "HardwareLoweringPlan": "lower.hw_solver",
               "MoeDispatchPlan": "lower.hw_solver", "select_moe_dispatch": "lower.hw_solver",
               "SyncStrategy": "lower.hw_solver", "SyncEdgeQuery": "lower.hw_solver",
               "SyncStrategyDecision": "lower.hw_solver", "select_sync_strategy": "lower.hw_solver",
               "CommandBufferModePlan": "lower.hw_solver", "select_command_buffer_mode": "lower.hw_solver",
               "solve_hardware_plan": "lower.hw_solver", "plan_general_execution": "lower.sku_planner",
               "plan_for_target": "optimize",
               "TransformerLayerSpec": "sim", "TransformerLayerCost": "sim",
               "TPU_HARDWARE_PROFILES": "target", "SelkieSim": "sim", "TpuStage": "sim",
               "MoePrunePolicy": "sim", "MOE_PRUNE_PRESETS": "sim",
               "resolve_moe_prune_policy": "sim", "expected_unique_experts": "sim",
               "CounterAllocator": "lower.counters", "CounterReservation": "lower.counters",
               "DeferredCarrier": "carriers", "RegionSpec": "regions",
               "specialize_carrier_pair": "lower.carriers", "lower_region": "lower.regions",
               "ModelSimReport": "model_sim", "EXTENDED_HARDWARE_PROFILES": "model_sim",
               "DEFAULT_PROJECTION_CHIPS": "model_sim", "ALL_PROJECTION_CHIPS": "model_sim",
               "ArchLaws": "model_sim",
               "ArchGuardrailReport": "model_sim", "arch_laws": "model_sim",
               "check_arch_guardrails": "model_sim", "dtype_pair_tops": "model_sim",
               "dtype_pair_tiers": "model_sim", "SensitivityReport": "sensitivity",
               "LeverSensitivity": "sensitivity", "BuyTwentyItem": "sensitivity",
               "CrossChipMatrix": "sensitivity", "cross_chip_projection": "sensitivity",
               "GIB_TO_GB": "counters", "CAPTURE_MODES": "counters", "GRANULARITIES": "counters",
               "KernelCounterRecord": "counters", "MirageCheckResult": "counters",
               "ValidatedCounterRecord": "counters", "PredictedPhysics": "counters",
               "PhysicsGapAlert": "counters", "PhysicsResidual": "counters",
               "CounterAttributionReport": "counters", "CalibrationOverlayUpdate": "counters",
               "ResidualCalibrator": "counters", "extract_hw_knowledge": "counters",
               "detect_hot_cache_mirage": "counters", "validate_counter_record": "counters",
               "validate_counter_records": "counters", "pathology_flags": "counters",
               "RewriteRuleId": "lower.counter_guided", "RewriteProposal": "lower.counter_guided",
               "VerificationOutcome": "lower.counter_guided",
               "GuidedRewriteStep": "lower.counter_guided",
               "GuidedRewriteResult": "lower.counter_guided",
               "diagnose_rewrites": "lower.counter_guided",
               "verify_and_accept_rewrite": "lower.counter_guided",
               "CounterGuidedRewriteLoop": "lower.counter_guided"}
    if name not in exports:
        # Each deployment module owns its public inventory.
        if not name.startswith("_"):
            for path in ("dsl", "lower.dsl", "lower.stagger", "runtime"):
                module = _optional(path)
                if module is not None and name in module.__all__:
                    return getattr(module, name)
        raise AttributeError(name)
    module = _optional(exports[name])
    if module is None:
        raise AttributeError(name)
    return module if name in {"algebra", "sim", "speculate"} else getattr(module, name)
