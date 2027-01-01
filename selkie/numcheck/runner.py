"""Run admitted cases, preserve original evidence, and reduce failing inputs."""
from contextlib import contextmanager
from dataclasses import replace
from statistics import median
import time

import numpy as np

from selkie.algebra.fidelity import gamma_rational
from selkie.contracts import CanonicalTarget
from selkie.numeric import (
    EnvResolution, IEEE_F32, UNRESOLVED_ENV_STATUS,
    precision_env_key, propagate, validate_env,
)

from .bank import ALL_LANES, make_two_pass_inputs
from .budget import BudgetGovernor, TIER_BUDGETS
from .diagnose import build_autopsy, classify_failure
from .invariants import execution_counts, wipe_succeeded
from .oracle import check_atomic_policy, compare_tensors, condition_bound, kl_metrics, storage_error
from .registry import default_registry
from .report import resolve_exit_code
from .shrink import shrink_recipe, with_command
from .types import AtomicPolicy, CheckRecord, CostReceipt, ExitCode, NumcheckReport, ReproRecipe, Tier


class _Costs:
    """Charge time to the innermost active phase only."""
    def __init__(self, clock):
        self.clock = clock
        self.phase = None
        self.last = clock()
        self.seconds = {}
        self.warm = []
        self.launches = 0
        self.packed = 0
        self.recaptures = self.updates = 0

    def switch(self, phase):
        now = self.clock()
        if self.phase:
            self.seconds[self.phase] = self.seconds.get(self.phase, 0.) + now - self.last
        self.last, self.phase = now, phase

    @contextmanager
    def charge(self, phase):
        prev = self.phase
        self.switch(phase)
        try:
            yield
        finally:
            self.switch(prev)

    def receipt(self, governor, cold, info):
        ms = {key + "_ms": elapsed * 1000 for key, elapsed in self.seconds.items()}
        return CostReceipt(stage_s=ms.pop("stage_ms", 0.) / 1000,
                           warm_exec_ms=median(self.warm) if self.warm else 0.,
                           warm_exec_p95_ms=float(np.percentile(self.warm, 95)) if self.warm else 0.,
                           compile_ms=governor.compile_s * 1000, compile_count=governor.compile_count,
                           launches=self.launches, packed_cases=self.packed,
                           graph_recaptures=self.recaptures, graph_exec_updates=self.updates,
                           wall_ms=(self.clock() - governor.start) * 1000,
                           cold_vs_warm="cold" if cold else "warm",
                           synchronization=info.get("synchronization", "synchronous"),
                           timing_quality=info.get("timing_quality", "exact"), **ms)


class _DeadlineReached(Exception):
    pass


def case_digest(spec, *, backend="cpu", arch=None):
    """Process-local commitment to the live descriptor, factories and target."""
    from selkie.algebraic_proof import digest_payload
    from .cegar import _program

    env = dict(spec.metadata).get("env", IEEE_F32)
    factories = (spec.make_inputs, spec.make_candidate, spec.make_reference,
                 spec.probes, spec.atomic_inputs, spec.surrogate_primal)
    return digest_payload("case.v1", spec, backend, arch, precision_env_key(env),
                          tuple((id(f), _program(f)) for f in factories if f is not None))


def _matches_case(spec, goal, build, backend, arch):
    """The trusted lowering must independently reconstruct the entire goal."""
    from .cegar import _resolved

    env = dict(spec.metadata).get("env", IEEE_F32)
    if not callable(build) or not _resolved(goal, env):
        return False
    # Tier-0 facts are JSON. Bind the full case (including the precision key)
    # in the opaque contract instead of putting binary data in those facts.
    commitment = goal.contract if goal.env in (b"f32", b"fp32") else goal.facts
    return (commitment == case_digest(spec, backend=backend, arch=arch)
            and goal == build(spec, backend=backend, arch=arch))


def bind_tier_a_case(spec, goal, proof, *, kernel=None, goal_for_case=None, backend="cpu", arch=None):
    """Supply a trusted case lowering separately when using a replay-only kernel."""
    if goal_for_case is None:
        goal_for_case = getattr(kernel, "goal_for_case", None)
    if not _matches_case(spec, goal, goal_for_case, backend, arch):
        return spec
    binding = (backend, arch, goal, proof, kernel, goal_for_case)
    return replace(spec, metadata=(*spec.metadata, ("tier_a", binding)))


def _exact_case(spec, env, backend, arch):
    from .cegar import verify_tier_a_bypass

    target, revision, goal, proof, kernel, build = dict(spec.metadata)["tier_a"]
    return ((backend, arch) == (target, revision)
            and spec.metadata[-1][0] == "tier_a"
            and _matches_case(replace(spec, metadata=spec.metadata[:-1]), goal, build, backend, arch)
            and verify_tier_a_bypass(goal, proof, kernel=kernel, env=env))


class _Measured:
    def __init__(self, operator, costs, deadline, governor, adapter_counts, prepared_counts):
        self.operator, self.costs, self.first = operator, costs, True
        self.deadline = deadline
        self.governor = governor
        self.adapter_counts = adapter_counts
        self.wipe_failures = 0
        self.compile_count = self.graph_recaptures = 0
        self.previous_op = execution_counts(operator)
        self.previous_adapter = prepared_counts

    def __getattr__(self, name):
        return getattr(self.operator, name)

    def wipe(self):
        # Latch immediately, including when a subsequent launch times out
        # before the enclosing probe can yield its own record.
        with self.costs.charge("wipe"):
            ok = wipe_succeeded(self.operator.wipe) if hasattr(self.operator, "wipe") else True
        if not ok:
            self.wipe_failures += 1
        return ok

    def record_work(self):
        # Probe helpers (e.g. enabling performance counters) can compile
        # between calls. Count overlapping operator and adapter events once.
        op, adapter = execution_counts(self.operator), self.adapter_counts()
        compiled = max(abs(op[0] - self.previous_op[0]), abs(adapter[0] - self.previous_adapter[0]))
        captured = max(abs(op[1] - self.previous_op[1]), abs(adapter[1] - self.previous_adapter[1]))
        if compiled:
            elapsed = max(0., adapter[2] - self.previous_adapter[2])
            self.governor.record_compile(elapsed, count=compiled)
        self.previous_op, self.previous_adapter = op, adapter
        self.compile_count += compiled
        self.graph_recaptures += captured
        self.costs.recaptures += captured

    def __call__(self, *args, **kwargs):
        c = self.costs
        if c.clock() >= self.deadline:
            raise _DeadlineReached
        first, self.first = self.first, False
        phase = "first_exec" if first else "warm_exec_total"
        before = c.seconds.get(phase, 0.)
        c.launches += 1
        try:
            with c.charge(phase):
                output = self.operator(*args, **kwargs)
        finally:
            self.record_work()
        if not first:
            c.warm.append(1000 * (c.seconds[phase] - before))
        # Output storage may be reused even by calls inside a single probe.
        return {name: np.copy(value) for name, value in output.items()}


def _attention_bound(arrays, window, name, bits):
    """Propagate cancellation in the two equivalent softmax pullback schedules.

    Both subtract a probability-weighted mean from each live u·v. Bound
    the two dots before subtracting, even when the resulting gradient is zero.
    """
    q, k, v, u = (arrays[key] for key in ("q", "k", "v", "u"))
    t, d = q.shape[-2:]
    scale = d**-.5
    lag = np.arange(t)[:, None] - np.arange(t)
    scores = (q @ k.swapaxes(-1, -2))*scale + arrays["mask"]
    scores = np.where((lag >= 0) & (lag < window), scores, -np.inf)
    exp = np.exp(scores - scores.max(-1, keepdims=True))
    prob = exp / exp.sum(-1, keepdims=True)
    if name == "y":
        return condition_bound(prob, v.swapaxes(-1, -2), bits=bits, split_k=2)
    mass = abs(u) @ abs(v).swapaxes(-1, -2)
    ds = prob * (mass + (prob*mass).sum(-1, keepdims=True))
    error = np.nextafter(ds * float(gamma_rational(2*d + t + 2, bits)), np.inf)
    if name == "dmask":
        return error
    if name == "dk":
        ds, error = ds.swapaxes(-1, -2), error.swapaxes(-1, -2)
    operand = q if name == "dk" else k
    return scale*condition_bound(ds, operand.swapaxes(-1, -2), bits=bits, e_a=error)


def probe_bound(spec, inputs, reference, inactive=None, *, output=None):
    """Use declared scalar stages or output-major dot operands when available.

    Otherwise compare a single floating boundary at the observed scale. This
    is a probe threshold, never a certificate for an opaque program.
    """
    meta = dict(spec.metadata)
    env = meta.get("env", IEEE_F32)
    validate_env(env)
    bits = env.accumulator_bits
    ref = np.abs(np.asarray(reference, np.float64))
    inactive = inactive or {}
    arrays = {k: np.where(inactive.get(k, False), 0., np.asarray(x, np.float64))
              for k, x in inputs.items()
              if np.asarray(x).dtype.kind == "f"}
    eta = 2.**env.emin if env.input_ftz or env.output_ftz else env.subnormal_quantum
    fence = np.asarray(meta.get("e_fence", 0.), float) + storage_error(ref, env)
    if env.machine and env.machine.G:
        lanes = [np.broadcast_to(x, ref.shape) for x in arrays.values()]
        errors = np.empty(ref.shape)
        for i in np.ndindex(ref.shape):
            box = [(x[i], x[i]) for x in lanes]
            bound = propagate(env.machine.G, box, env=env)
            if bound.status != "PROVED":
                raise ValueError(bound.reason)
            errors[i] = bound.error
        return errors + fence
    if (spec.family == "attention" and output in ("y", "dq", "dk", "dmask")
            and {"q", "k", "v", "u", "mask"} <= arrays.keys() and "window" in inputs):
        return _attention_bound(arrays, inputs["window"], output, bits) + eta + fence
    names = meta.get("dot_inputs")
    if names is None:
        names = next((pair for pair in (("a", "b"), ("x", "w"))
                      if all(k in arrays for k in pair)), None)
    if names:
        a, b = (arrays[k] for k in names)
        if a.ndim and b.ndim and b.shape[-1] == a.shape[-1]:
            k = a.shape[-1]
            daz = 2.**env.emin if env.input_ftz else 0.
            bound = condition_bound(a, b, bits=bits, split_k=meta.get("split_k"),
                                    eta_subnormal=(2*k+1)*eta,
                                    e_a=np.where(abs(a) < daz, abs(a), 0.),
                                    e_b=np.where(abs(b) < daz, abs(b), 0.))
            if bound.shape == ref.shape:
                return bound + fence
        if "dot_inputs" in meta:
            raise ValueError("invalid declared dot operands")
    if len(arrays) == 1:
        x = next(iter(arrays.values()))
        if x.ndim and x.shape[:-1] == ref.shape:
            k = x.shape[-1]
            return condition_bound(x, np.ones(k), bits=bits, eta_subnormal=k*eta, e_fence=fence)
    return condition_bound(ref[..., None], [1.], bits=bits, eta_subnormal=eta, e_fence=fence)


def _observations(spec, op, inputs, inactive, tier, checks, costs):
    with costs.charge("stage"):
        clean, poison = make_two_pass_inputs(inputs, inactive)
    with costs.charge("reference"):
        ref = {k: np.copy(v) for k, v in spec.make_reference()(inputs).items()}
        atomic = spec.atomic_inputs(inputs, ref) if spec.atomic_inputs else {}
    got = op(clean)
    if not got or got.keys() != ref.keys():
        raise ValueError("output names disagree with reference")
    policies = dict(spec.output_policies)
    if policies and policies.keys() != ref.keys():
        raise ValueError("declare one policy for each output")

    def compare(output, replay):
        for name, a in output.items():
            b = got[name] if replay else ref[name]
            policy = AtomicPolicy(policies.get(name, spec.atomic_policy))
            if a.shape != b.shape:
                raise ValueError(f"changed shape for {name}")
            if replay:
                label = "padding_isolation" if inactive else "replay_identity"
            else:
                label = "forward." + name
            if policy != AtomicPolicy.DETERMINISTIC:
                baseline = ref[name]
                record = check_atomic_policy([got[name], a] if replay else [a], policy,
                                             expected=baseline, partial=True, **atomic.get(name, {}))
                yield replace(record, name=label, details=(("output", name),)), a, baseline
            elif replay:
                same = a.dtype == b.dtype and a.tobytes() == b.tobytes() and np.isfinite(a).all()
                yield CheckRecord(label, float(not same), 0., bool(same),
                                  tol_class="byte_exact", details=(("output", name),)), a, b
            else:
                discrete = b.dtype.kind in "iub"
                limit = 0. if discrete else probe_bound(spec, inputs, b, inactive, output=name)
                m = compare_tensors(a, b, atol=limit)
                yield CheckRecord(label, m["ratio"], 1., m["passed"], m["max_abs"],
                                  "exact" if discrete else "condition_bound"), a, b
            if not replay and name == "logits":
                kl = kl_metrics(a, b)
                limit = CanonicalTarget().max_kl_mbpb
                yield CheckRecord("kl_mbpb", kl["kl_mbpb"], limit, kl["kl_mbpb"] <= limit,
                                  kl["max_abs"], "mBPB", tuple(kl.items())), a, b

    if "forward" in checks:
        yield from compare(got, False)
    # Backend-specific forward tolerances belong to the completed clean pass.
    clean_probes = "parity" in spec.check_kinds and "forward" not in checks
    if clean_probes and spec.probes:
        yield from spec.probes(op, inputs, got, ref, tier, checks)
    if "poison" in checks:
        compiled, captured = execution_counts(op)
        other = op(poison)
        dc, dr = op.compile_count - compiled, op.graph_recaptures - captured
        yield (CheckRecord("poison_replay_counters", dc + dr, 0., dc == dr == 0,
                           details=(("delta_compiles", dc), ("delta_recaptures", dr))),
               np.array([dc, dr]), np.zeros(2, dtype=int))
        if other.keys() != got.keys():
            raise ValueError("changed output names on replay")
        yield from compare(other, True)
    if spec.probes and not clean_probes:
        yield from spec.probes(op, inputs, got, ref, tier, checks)


def _autopsy(spec, observations, compile_key):
    failed = [item for item in observations if not item[0].passed]
    if not failed:
        return None
    records = tuple(item[0] for item in failed)
    predicted = classify_failure(records)
    # Preserve the original output order and full indices, even when a specialist
    # probe localized the error using a slice of the offending tensor.
    forward = [item for item in observations if item[0].name.startswith("forward.")]
    replay = [item for item in observations if item[0].name in ("padding_isolation", "replay_identity")]
    for group in (forward, replay):
        if any(not check.passed for check, *_ in group):
            _, got, ref = zip(*group)
            break
    else:
        _, got, ref = next(item for item in failed if classify_failure([item[0]]) == predicted)
    kl = next((c.metric for c, *_ in observations if c.name == "kl_mbpb"), None)
    return build_autopsy(spec.name, records, got, ref, compile_key=compile_key, kl_mbpb=kl)


def _select(registry, ops, checks):
    names = registry.list_cases() if ops is None else ops
    specs = [registry.get_case(name) for name in names]
    available = {kind for spec in specs for kind in spec.check_kinds}
    selected = available if checks is None else frozenset(checks)
    if not selected or selected - available:
        raise ValueError("select valid checks from " + ", ".join(sorted(available)))
    return [(s, frozenset(s.check_kinds).intersection(selected)) for s in specs
            if selected.intersection(s.check_kinds)]


def run_suite(*, tier=Tier.QUICK, backend="cpu", ops=None, checks=None, seed=30017,
              registry=None, budget_s=None, max_new_compiles=None, arch=None, cold=False,
              mutation=None, shrink=True, repro=None, clock=time.monotonic):
    """Run a registry selection. Fault injection is an explicit CPU test fixture."""
    registry = default_registry(registry)
    if repro is not None:
        tier, backend, seed, arch = repro.tier, repro.backend, repro.seed, repro.arch
        ops, mutation, shrink = (repro.op_name,), repro.mutation, False
        checks = repro.checks or None
    tier = Tier(tier)
    if backend not in registry.list_backends() or seed < 0:
        raise ValueError("invalid backend or seed")
    if mutation is not None:
        from .cases import MUTATIONS, make_case_operator
        if backend != "cpu" or mutation not in MUTATIONS:
            raise ValueError("unknown CPU mutation")
        if ops is None:
            ops = (MUTATIONS[mutation],)
        if tuple(ops) != (MUTATIONS[mutation],):
            raise ValueError("mutation does not apply to this case")
    selection = _select(registry, ops, checks)
    budget = TIER_BUDGETS[tier]
    governor = BudgetGovernor(budget, clock=clock, wall_override_s=budget_s,
                              max_new_compiles_override=max_new_compiles)
    costs = _Costs(clock)
    cases, errors, autopsies, repros = [], [], [], []
    bypasses = 0
    unresolved = False
    info = {}
    try:
        adapter = registry.resolve_backend(backend)
        if not adapter.available():
            raise RuntimeError(f"{backend} unavailable")
        info = dict(adapter.info())
    except Exception as exc:
        errors.append(str(exc))
        selection = []
    compile_key = f"{backend}/{arch or 'default'}"
    extra = info.get("extra_static", False)

    def adapter_counts():
        if "compile_count" in info or "graph_recaptures" in info:
            current = adapter.info()
            return (int(current.get("compile_count", getattr(adapter, "compile_count", 0))),
                    int(current.get("graph_recaptures", getattr(adapter, "graph_recaptures", 0))),
                    current.get("compile_ms", 0.) / 1000.)
        return (*execution_counts(adapter), 0.)

    checks_deadline = governor.deadline - budget.report_reserve_s - budget.shrink_reserve_s

    def evaluate(spec, kinds, shape, lanes, observations, *, needs_compile=False, shrink_deadline=None):
        reducing = shrink_deadline is not None
        stop = shrink_deadline if reducing else checks_deadline
        with costs.charge("stage"):
            inputs, inactive = spec.make_inputs(seed, dict(shape), lanes)
        if not reducing and not governor.can_start_check(needs_compile=needs_compile,
                                                        is_extra_static=extra):
            governor.mark_skipped(spec.name)
            return
        if mutation:
            name = spec.name
            spec = replace(spec, make_candidate=lambda: make_case_operator(name, mutation))
        before = adapter_counts()
        start = clock()
        try:
            operator = adapter.run_case(spec, shape=dict(shape), arch=arch, cold=cold)
        finally:
            after = adapter_counts()
            count = max(0, after[0] - before[0])
            if count:
                elapsed = after[2] - before[2] if "compile_ms" in info else clock() - start
                governor.record_compile(elapsed, count=count)
            elif needs_compile and "compile_count" not in info and not hasattr(adapter, "compile_count"):
                governor.record_compile(clock() - start)
        costs.packed += 1
        measured = _Measured(operator, costs, stop, governor, adapter_counts, after)
        try:
            with costs.charge("comparison"):
                # Deadline checks happen at launch boundaries. Consume every
                # measurement from a completed launch, even after an overrun.
                stream = _observations(spec, measured, inputs, inactive, tier, kinds, costs)
                for record, got, ref in stream:
                    if not record.passed:
                        got, ref = np.copy(got), np.copy(ref)
                    observations.append((record, got, ref))
        except _DeadlineReached:
            pass
        finally:
            if hasattr(operator, "wipe"):
                measured.wipe()
                failed = measured.wipe_failures
                observations.append((CheckRecord("wipe", failed, 0., failed == 0),
                                     np.array(failed), np.array(0)))
            measured.record_work()
            if not reducing and clock() >= stop:
                governor.mark_skipped(spec.name)
            costs.updates += getattr(operator, "graph_exec_updates", 0)
            if extra:
                governor.record_extra_static(clock() - start)

    for spec, kinds in selection:
        shape = repro.shape if repro else spec.default_shape
        lanes = repro.lanes if repro else ALL_LANES
        observations = []
        error = None
        try:
            meta = dict(spec.metadata)
            env = meta.get("env", IEEE_F32)
            validate_env(env)
            if env.resolution is EnvResolution.UNRESOLVED_ENV:
                unresolved = True
                raise ValueError(UNRESOLVED_ENV_STATUS)
            if (not mutation and not repro and "tier_a" in meta
                    and tuple(kinds) == ("forward",) and spec.probes is None
                    and spec.atomic_inputs is None and not spec.output_policies
                    and not meta.get("stateful") and not meta.get("requires_wipe")
                    and not meta.get("teardown")
                    and spec.atomic_policy is AtomicPolicy.DETERMINISTIC
                    and _exact_case(spec, env, backend, arch)):
                bypasses += 1
                record = CheckRecord("tier_a", 0., 0., True, tol_class="BIT")
                cases.append(dict(name=spec.name, shape=shape, lanes=lanes, checks=(record,),
                                  verdict="✓", error=None))
                continue
            current = adapter.info() if costs.packed else info
            needs_compile = current.get("needs_compile", False) or (
                cold and not costs.packed and current.get("has_compile_cache", False))
            if current.get("compile_blocked") or not governor.can_start_check(
                    current.get("estimate_s", 0.), needs_compile, extra):
                governor.mark_skipped(spec.name)
                continue
            evaluate(spec, kinds, shape, lanes, observations, needs_compile=needs_compile)
            if not observations and spec.name not in governor.skipped:
                raise RuntimeError("case produced no measurements")
        except Exception as exc:
            error = f"{spec.name} {type(exc).__name__} {exc}"
            errors.append(error)
        if (governor.compile_count > governor.max_new_compiles
                or governor.compile_s > budget.compile_s) and spec.name not in governor.skipped:
            governor.mark_skipped(spec.name)
        records = tuple(c for c, *_ in observations)
        try:
            failure = _autopsy(spec, observations, compile_key)
        except Exception as exc:
            # Malformed plugin evidence cannot turn a reported failure into a pass.
            errors.append(f"{spec.name} diagnosis failed: {exc}")
            failed = [record for record in records if not record.passed]
            failure = build_autopsy(spec.name, failed, np.asarray(failed[0].metric),
                                    np.asarray(failed[0].threshold), compile_key=compile_key)
        skipped = spec.name in governor.skipped
        verdict = "✗" if failure or error else ("⊘" if skipped else "✓")
        cases.append(dict(name=spec.name, shape=shape, lanes=lanes, checks=records,
                          verdict=verdict, error=error))
        if failure:
            autopsies.append(failure)
            key = failure.failure_key
            repros.append(ReproRecipe(1, backend, spec.name, tier, seed, shape, lanes,
                                       key.check_name, key, key.boundary_class, "", mutation, arch,
                                       tuple(sorted(kinds))))

    # All original failures have been recorded. Never spend a compile on a reduction.
    deadline = min(governor.deadline - budget.report_reserve_s, clock() + budget.shrink_cap_s)
    for i, recipe in enumerate(repros):
        spec = registry.get_case(recipe.op_name)
        meta = dict(spec.metadata)

        def reproduce(trial):
            evidence = []
            try:
                if adapter.info().get("needs_compile"):
                    return None
                evaluate(spec, frozenset(trial.checks), trial.shape, trial.lanes,
                         evidence, shrink_deadline=deadline)
                failure = _autopsy(spec, evidence, compile_key)
                return failure.failure_key if failure else None
            except Exception:
                # An invalid smaller input does not demonstrate the original failure.
                return None

        if shrink and not info.get("needs_compile") and not extra and not cold and clock() < deadline:
            repros[i] = shrink_recipe(recipe, reproduce, budget_trials=budget.shrink_trials,
                                      cap_s=deadline - clock(), clock=clock,
                                      minimum=meta.get("minimum", ()), alignment=meta.get("alignment", ()))
        else:
            repros[i] = with_command(recipe)

    if governor.remaining_s() == 0 and not governor.skipped:
        governor.mark_skipped("wall deadline")
    code = resolve_exit_code(autopsies, errors, governor.skipped)
    status, verdict = {ExitCode.PASS: ("pass", "✓"), ExitCode.NUMERICAL_FAIL: ("fail", "✗"),
                       ExitCode.INCOMPLETE_BUDGET: ("skipped_due_to_budget", "⊘"),
                       ExitCode.INFRA_ERROR: ("infra_error", "✗")}[code]
    if unresolved and not autopsies:
        status, code = UNRESOLVED_ENV_STATUS, ExitCode.UNRESOLVED_ENV
    records = [r for case in cases for r in case["checks"]]
    kl = max((r.metric for r in records if r.name == "kl_mbpb"), default=0.)
    summary = dict(verdict=verdict, total=len(records), passed=sum(bool(c.passed) for c in records),
                   kl_bpb=kl / 1000., kl_mbpb=kl, errors=tuple(errors),
                   tier_a_bypasses=bypasses, numerical_calls=costs.launches)
    return NumcheckReport(1, code == ExitCode.PASS, status, code, tier, backend, seed,
                          costs.receipt(governor, cold, info), tuple(cases),
                          tuple(a.failure_key for a in autopsies), tuple(autopsies),
                          tuple(repros), tuple(governor.skipped), summary)
