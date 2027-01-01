"""Structural admission followed by differential and adversarial evidence."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import isfinite
import signal
import threading
import time
from typing import Literal

import numpy as np

from selkie.contracts import CanonicalTarget, DraftKLNeutral, VerificationError, require
from selkie.dsl import ObservableContract, PrecisionContract
from selkie.ir import KernelSpec, TypedKernel
from selkie.lower.check import verify_draft_kernel, verify_typed_kernel
from selkie.lower.execution_plan import (
    ExecutionPlan, apply_algebraic_exposure_to_plan, apply_causal_slice_to_plan,
    verify_execution_plan,
)
from selkie.numeric import (
    EnvResolution, FPEnv, IEEE_F32, UNRESOLVED_ENV_STATUS, swar_e4m3fn_pack, swar_e4m3fn_unpack,
    swar_e4m3fnuz_pack, swar_e4m3fnuz_unpack, validate_env,
)
from selkie.verifier import verify_model_spec
from selkie.verifier_core import numeric_storage

from .bank import CliffTrap, numeric_env_cliff_basis, select_traps, synthesize_witnesses
from .budget import TIER_BUDGETS
from .invariants import wipe_succeeded
from .registry import CPUAdapter, NumcheckRegistry
from .runner import run_suite
from .types import CaseSpec, CheckRecord, Tier


@dataclass(frozen=True, slots=True)
class TranslationResult:
    status: Literal["pass", "fail", "unverified"]
    tiers: dict
    reasons: tuple[str, ...]
    elapsed_s: float
    env: FPEnv


class _MissingEvidence(Exception):
    pass


@contextmanager
def _time_limit(deadline):
    """Interrupt blocking Python callbacks where a private alarm is available.

    Never take over a caller's alarm. Always check elapsed monotonic time,
    including when native work delays delivery or a callback catches timeout.
    """
    def expire(*_):
        raise TimeoutError

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    alarm = (threading.current_thread() is threading.main_thread()
             and hasattr(signal, "setitimer")
             and signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
             and signal.getitimer(signal.ITIMER_REAL) == (0., 0.))
    if alarm:
        signal.signal(signal.SIGALRM, expire)
    try:
        if alarm:
            signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        if alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
        if time.monotonic() >= deadline:
            raise TimeoutError


def _rebuild(reconstruct, *args):
    result = reconstruct(*args)
    if result is None or result is NotImplemented:
        raise _MissingEvidence("unsupported reconstruction")
    return result


def _structure(source, emitted, contract, reconstruct, env):
    validate_env(env)
    require(not env.fused and (env.rsqrt_mode != "ftz" or env.input_ftz),
            "unsupported numeric contract")
    if not callable(reconstruct):
        raise _MissingEvidence("missing reconstruction")
    if type(contract) in (CanonicalTarget, DraftKLNeutral):
        contract.validate()
    elif type(contract) in (ObservableContract, PrecisionContract):
        replace(contract)
    else:
        raise _MissingEvidence("unsupported translation contract")

    if type(source) in (TypedKernel, KernelSpec):
        require(type(emitted) is TypedKernel and emitted.contract == contract,
                "kernel or target contract mismatch")
        spec = source.spec if type(source) is TypedKernel else source
        require(spec == emitted.spec, "changed kernel specification")
        if type(source) is TypedKernel:
            require(source == emitted, "changed typed kernel")
        verify = verify_draft_kernel if type(contract) is DraftKLNeutral else verify_typed_kernel
        verify(emitted, build_typed_kernel=lambda s, schedule: _rebuild(reconstruct, s, schedule))
        outputs = emitted.spec.outputs
    else:
        if type(source) is ExecutionPlan:
            verify_execution_plan(source)
            if type(contract) is ObservableContract:
                raise _MissingEvidence("observation contract requires a slice certificate")
            if source.physical is not None:
                verify_model_spec(source.physical.model)
                if type(contract) in (CanonicalTarget, DraftKLNeutral):
                    require(contract == source.physical.model.contract, "changed model contract")
            rebuilt = _rebuild(reconstruct, source)
            if type(rebuilt) is tuple and len(rebuilt) == 2:
                dense, rebuilt = rebuilt
                require(dense == source, "reconstructed source differs")
            if type(rebuilt) is not ExecutionPlan:
                raise _MissingEvidence("unsupported reconstructed tape")
            require(type(emitted) is ExecutionPlan and emitted.bucket_m == source.bucket_m
                    and emitted.physical == source.physical, "changed physical plan or bucket")
            require(emitted.slots[emitted.out_slot] == source.slots[source.out_slot],
                    "changed output storage")
        elif type(source) is tuple and len(source) in (2, 3) and type(source[0]) is ExecutionPlan:
            # Both admission functions bind the tapes to the model, recheck
            # the certificate and independently compare physical accesses.
            require(type(contract) is ObservableContract and source[1].contract == contract,
                    "observation contract mismatch")
            apply = apply_causal_slice_to_plan if len(source) == 2 else apply_algebraic_exposure_to_plan
            rebuilt = apply(*source, _reconstruct=lambda *args: _rebuild(reconstruct, *args))
        else:
            raise _MissingEvidence("unsupported source")
        verify_execution_plan(emitted)
        require(emitted == rebuilt, "emission differs from trusted reconstruction")
        outputs = (emitted.slots[emitted.out_slot],)

    formats = {numeric_storage(out.dtype) for out in outputs}
    floating = formats & {"f32", "f16", "bf16", "e4m3fn", "e4m3fnuz"}
    require(not floating or floating == {env.storage}, "output precision mismatch")


def _trap_inputs(spec, trap, env, seed, shape, lanes):
    inputs, inactive = spec.make_inputs(seed, shape, lanes)
    # The runner does the nonfinite replay on precisely the declared masks.
    if trap.id == "tail":
        masks = {key: mask for key, mask in inactive.items()
                 if np.broadcast_to(mask, np.shape(inputs[key])).any()}
        return inputs, masks
    keys = [key for key, x in inputs.items() if np.asarray(x).dtype.kind == "f"]
    fp8 = env.storage in ("e4m3fn", "e4m3fnuz")
    if fp8:
        keys = [key for key, x in inputs.items() if np.asarray(x).dtype == np.uint8] + keys
    meta = dict(spec.metadata)
    key = meta.get("trap_input", next(iter(keys), None))
    if "joint" in trap.classes:
        # Interleave live coordinates across operands. Controls and masked
        # tails are never part of the witness vector.
        selected = meta.get("trap_inputs", (key,) if "trap_input" in meta else tuple(keys))
        if trap.id.startswith("fast_scale") and "scale_input" in meta:
            selected = (meta["scale_input"],)
        updated = dict(inputs)
        live = []
        for name in selected:
            x = updated[name] = np.copy(inputs[name])
            mask = np.broadcast_to(np.asarray(inactive.get(name, False), bool), x.shape)
            live.append((x, np.flatnonzero(~mask)))
        if not any(len(ids) for _, ids in live):
            raise _MissingEvidence("no live joint trap input")
        slots = ((x, ids[i]) for i in range(len(trap.values)) for x, ids in live if i < len(ids))
        for (x, i), value in zip(slots, trap.values):
            if x.dtype == np.uint8 and not trap.id.startswith("fast_scale"):
                pack = swar_e4m3fnuz_pack if env.storage == "e4m3fnuz" else swar_e4m3fn_pack
                value = pack(value)
            x.flat[i] = value
        return updated, inactive
    if key not in keys:
        raise _MissingEvidence("no numeric trap input")
    x = np.array(inputs[key], copy=True)
    active = ~np.broadcast_to(np.asarray(inactive.get(key, False), bool), x.shape)
    if not active.any():
        raise _MissingEvidence("no live trap input")
    values = np.asarray(trap.values)
    if fp8:
        pack, unpack = ((swar_e4m3fn_pack, swar_e4m3fn_unpack) if env.storage == "e4m3fn"
                        else (swar_e4m3fnuz_pack, swar_e4m3fnuz_unpack))
        if x.dtype == np.uint8:
            values = values.astype(np.uint8) if trap.id == "fp8" else pack(values)
        elif trap.id == "fp8":
            # Decoded operands cannot carry NaN in live lanes.
            values = unpack(values)
            values = values[np.isfinite(values)]
    # Perturb one short prefix, preserving the case's shapes, controls and tails.
    indices = np.flatnonzero(active)[:len(values)]
    x.flat[indices] = values[:len(indices)]
    return {**inputs, key: x}, inactive


def _case(spec, contract, env, trap=None):
    if not all(map(callable, (spec.make_inputs, spec.make_candidate, spec.make_reference))):
        raise _MissingEvidence("expected paired CaseSpec factories")
    if "forward" not in spec.check_kinds:
        raise _MissingEvidence(f"{spec.name} lacks forward checks")
    exact = type(contract) is DraftKLNeutral or (
        type(contract) is PrecisionContract and contract.mode == "exact_0ulp")
    reference_wipes = []

    def reference():
        operator = spec.make_reference()
        if not hasattr(operator, "wipe"):
            return operator

        def run(inputs):
            try:
                # A reference may return views into its own episode state.
                return {k: np.copy(v) for k, v in operator(inputs).items()}
            finally:
                reference_wipes.append(wipe_succeeded(operator.wipe))

        return run

    def probes(op, inputs, got, ref, tier, checks):
        if reference_wipes:
            failed = reference_wipes.count(False)
            yield CheckRecord("reference_wipe", failed, 0., not failed), np.array(failed), np.array(0)
        for name, value in got.items():
            if not value.size:
                raise _MissingEvidence("empty numerical result")
            if exact:
                ok = value.dtype == ref[name].dtype and value.tobytes() == ref[name].tobytes()
                yield CheckRecord("exact." + name, float(not ok), 0., ok), value, ref[name]
        if spec.probes:
            yield from spec.probes(op, inputs, got, ref, tier, checks)

    kinds = tuple(dict.fromkeys((*spec.check_kinds, "poison")))
    spec = replace(spec, metadata=tuple({**dict(spec.metadata), "env": env}.items()))
    if trap is None:
        return replace(spec, check_kinds=kinds, probes=probes, make_reference=reference)
    # The finite-difference anchor requires a smooth interior point. At
    # extrema even FP64 cannot represent the two sides of that perturbation.
    kinds = tuple(kind for kind in kinds if kind != "adjoint")
    return replace(spec, name=f"{spec.name}/{trap.id}", check_kinds=kinds, probes=probes,
                   make_reference=reference,
                   make_inputs=lambda *args: _trap_inputs(spec, trap, env, *args))


def _measure(specs, contract, deadline, *, adversarial):
    if not specs:
        raise _MissingEvidence("no numerical cases")
    registry = NumcheckRegistry(specs).register_backend("cpu", CPUAdapter)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    # run_suite subtracts its CLI reserves even with shrinking disabled.
    # Align its launch cutoff with our deadline, including for subsecond runs.
    quick = TIER_BUDGETS[Tier.QUICK]
    wall = remaining + quick.shrink_reserve_s + quick.report_reserve_s
    report = run_suite(registry=registry, shrink=False, budget_s=wall, clock=time.monotonic)
    if time.monotonic() >= deadline:
        raise TimeoutError
    if report.failures:
        first = report.failures[0]
        raise VerificationError(f"{first.op_name} failed {first.check_name}")
    if not report.ok or len(report.cases) != len(specs):
        errors = report.checks_summary["errors"]
        raise _MissingEvidence(next(iter(errors), "incomplete case budget"))
    measured = set()
    poisoned = False
    for spec, row in zip(specs, report.cases):
        names = {check.name for check in row["checks"]}
        measured.update(names)
        if spec.name.endswith("/tail") and "padding_isolation" in names:
            poisoned = True
        if not any(name.startswith("forward.") for name in names) or not (
                names & {"padding_isolation", "replay_identity"}):
            raise _MissingEvidence(f"{spec.name} missing comparison or replay")
        if spec.family in ("attention", "causal") and not names & {"causality", "future_isolation"}:
            raise _MissingEvidence(f"{spec.name} missing causal probe")
        if spec.family == "routing" and not names & {"stable_rank", "forward.ids"}:
            raise _MissingEvidence(f"{spec.name} missing routing probe")
        if (spec.family == "recurrence" or dict(spec.metadata).get("stateful")) and "wipe" not in names:
            raise _MissingEvidence(f"{spec.name} missing state teardown")
        for check in row["checks"]:
            if check.name in ("kl_mbpb", "delta_mbpb"):
                limit = getattr(contract, "max_" + check.name, None)
                if limit is not None:
                    require(isfinite(check.metric) and check.metric <= limit,
                            f"declared {check.name} budget exceeded")
    if adversarial and not poisoned:
        raise _MissingEvidence("no inactive storage for poisoned-tail replay")
    if type(contract) is PrecisionContract and contract.mode == "opt_in_quality_gated":
        for name, limit in (("kl_mbpb", contract.max_kl_mbpb), ("delta_mbpb", contract.max_delta_mbpb)):
            if limit > 0 and name not in measured:
                raise _MissingEvidence(f"missing quality evidence for {name}")
    return report.checks_summary["total"]


def validate_translation(source, emitted, *, contract, reconstruct=None, env=IEEE_F32,
                         cases=(), budget_s=45.0, tier_budgets=(5.0, 20.0, 20.0)):
    """Validate a tape, (tape, slice[, exposure]), or typed kernel recipe.

    Trusted reconstruction takes the source tape, the model and slice proof
    arguments, or (spec, schedule), respectively. Cases bind the reference
    and candidate factories to the translation. Optional metadata `trap_input`
    names the operand to perturb, `stateful` requires teardown evidence.
    At least one case must declare an inactive element for poisoned replay.
    """
    start = time.monotonic()
    tiers = {}
    status, reasons = "unverified", ()
    try:
        if len(tier_budgets) != 3 or not isfinite(budget_s) or budget_s <= 0:
            raise _MissingEvidence("invalid or exhausted time budget")
        end = start + min(budget_s, 45.)
        for name, limit, cap in zip(("structural", "differential", "adversarial"),
                                    tier_budgets, (5., 20., 20.)):
            before = time.monotonic()
            deadline = min(end, before + min(limit, cap)) if isfinite(limit) else before
            tier = tiers[name] = {"status": "unverified"}
            with _time_limit(deadline):
                if name == "structural":
                    if env.resolution is EnvResolution.UNRESOLVED_ENV:
                        raise _MissingEvidence(UNRESOLVED_ENV_STATUS)
                    _structure(source, emitted, contract, reconstruct, env)
                    cases = tuple(cases)
                    for case in cases:
                        if type(case) is not CaseSpec:
                            raise _MissingEvidence("expected paired CaseSpec")
                        require(dict(case.metadata).get("env", env) == env, "case precision mismatch")
                else:
                    if name == "differential":
                        specs = tuple(_case(case, contract, env) for case in cases)
                    else:
                        traps = select_traps(numeric_env_cliff_basis(env), k=12)
                        cancellation = synthesize_witnesses(None, [(-1., 1.)]*4, env, 0,
                                                            max_witnesses=1)[0]
                        traps += (
                            CliffTrap("joint_cancel", tuple(cancellation), ("joint",)),
                            CliffTrap("half_ulp", (1.,) + (2.**(-env.mbits-1),)*255, ("joint",)),
                            CliffTrap("q4_hoist", (1039., 1038., 1024., 1025.), ("joint",)),
                            CliffTrap("fast_scale", (8, 126, 7, 127, *range(256)), ("joint",)),
                            CliffTrap("top1", (1., 1., 1.+2.**-env.mbits), ("joint",)),
                        )
                        tier["traps"] = tuple(t.id for t in traps)
                        specs = [_case(case, contract, env, trap) for case in cases for trap in traps]
                        # A scalar scale operand cannot carry a vector sweep.
                        # Replay each code independently at its first live lane.
                        for case in cases:
                            if "scale_input" in dict(case.metadata):
                                for code in range(256):
                                    trap = CliffTrap(f"fast_scale_{code}", (code,), ("joint",))
                                    specs.append(_case(case, contract, env, trap))
                        specs = tuple(specs)
                    tier["checks"] = _measure(specs, contract, deadline, adversarial=name == "adversarial")
            tier.update(status="pass", elapsed_s=time.monotonic() - before)
        status = "pass"
    except (ValueError, AssertionError, IndexError, KeyError) as exc:
        status = "fail"
        if tiers:
            tier["status"] = status
        reasons = (str(exc) or type(exc).__name__,)
    except TimeoutError:
        reasons = ("translation time budget exhausted",)
    except Exception as exc:
        reasons = (str(exc) or type(exc).__name__,)
    if tiers and status != "pass":
        tier["elapsed_s"] = time.monotonic() - before
    return TranslationResult(status, tiers, reasons, time.monotonic() - start, env)


def refine_cegar(fn_or_pair, spec_or_domain, env=IEEE_F32, **limits):
    from .cegar import run_cegar
    return run_cegar(fn_or_pair, spec_or_domain, env, **limits)
