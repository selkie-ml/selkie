"""FP16 MIL checks with episode-scoped native program reuse."""
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import platform
import sys
from time import perf_counter

import numpy as np

from selkie.numcheck.bank import subnormal_fp16_values
from selkie.numcheck.invariants import execution_counts
from selkie.numcheck.oracle import compare_tensors, separate_codec_error
from selkie.numcheck.types import AtomicPolicy, CaseSpec, CheckRecord


_KINDS = ("forward", "poison", "replay", "accuracy", "perf_stats")
_LIVE = 29


def _inputs(name, seed, shape, lanes):
    rng = np.random.default_rng(seed)
    x = rng.integers(-16, 17, (1, 64, 1, 32)).astype(np.float16) / np.float16(32)
    if name == "ane_swiglu":
        x[:, :32] = np.where(x[:, :32] < 0, -1., 1.) / 8192
        x[:, 32:] = np.where(x[:, 32:] < 0, -1., 1.)
    return dict(x=x), dict(x=np.arange(32) >= _LIVE)


def _check_fp16_subnormals(actual, expected):
    """Accept exact FP16 IEEE, exact 2^-16 RNE subnormal rounding, or exact FTZ zero."""
    a = np.asarray(actual, dtype=np.float16)
    b = np.asarray(expected, dtype=np.float16)
    a_bits = a.view(np.uint16)
    b_bits = b.view(np.uint16)
    # Round-to-nearest-even to the 2^-16 grid observed on FP16 ANE conv1x1 units.
    mag = np.abs(b.astype(np.float64)) / (2. ** -16)
    q_rne = (np.rint(mag) * (2. ** -16) * np.where(np.signbit(b), -1., 1.)).astype(np.float16)
    q_bits = q_rne.view(np.uint16)
    is_ieee = a_bits == b_bits
    is_quantum = (a_bits == q_bits) | ((a == 0.) & (q_rne == 0.))
    is_ftz = a == 0.
    bad = ~(is_ieee | is_quantum | is_ftz)
    max_err = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    if bad.any():
        mode = "unexpected"
    elif is_ieee.all():
        mode = "ieee"
    elif is_quantum.all():
        mode = "subnormal_2e_minus16_rne"
    else:
        mode = "ftz"
    details = (
        ("mode", mode),
        ("ieee_count", int(is_ieee.sum())),
        ("quantum_2e_minus16_count", int((is_quantum & ~is_ieee).sum())),
        ("ftz_count", int((is_ftz & ~is_ieee & ~is_quantum).sum())),
        ("unexpected_count", int(bad.sum())),
    )
    return CheckRecord("fp16_subnormals", float(bad.sum()), 0., not bad.any(),
                       max_err, "ieee_or_2e16_rne_or_ftz", details)


def _artifacts(name, dual):
    from .mil_emit import emit_linear_chain, emit_sharded_pair, emit_swiglu_block

    w = np.eye(64, dtype=np.float16)
    if name == "ane_swiglu":
        return (emit_swiglu_block(w[:32], w[32:], w[:32, :32]),)
    weight = np.concatenate((w, np.roll(w, 1, 0) * np.float16(-.5)))
    if dual:
        return emit_sharded_pair([weight], spatial=32)
    return (emit_linear_chain([weight], spatial=32),)


def _math(name, inputs):
    x = inputs["x"][..., :_LIVE].astype(np.float64)
    if name == "ane_swiglu":
        gate, up = np.split(x, 2, axis=1)
        return gate * up / (1. + np.exp(-gate))
    return np.concatenate((x, -.5 * np.roll(x, 1, 1)), axis=1)


def _accuracy(name, y, inputs, label):
    ref = _math(name, inputs)
    # Half an FP16 ulp near zero, plus a relative allowance for the MIL chain.
    m = compare_tensors(y, ref, atol=2**-24, rtol=.005)
    e = separate_codec_error(y, ref.astype(np.float16), ref)
    return (CheckRecord(label, m["ratio"], 1., m["passed"], m["max_abs"], "fp16",
                        (("ulp", m["ulp"]), ("codec_max", e["representation_error"]["max_abs"]))),
            y, ref)


def _probes(op, inputs, got, ref, tier, checks):
    if "accuracy" in checks:
        yield _accuracy(op.name, got["y"], inputs, "fp16_accuracy")
        if op.name == "ane_swiglu":
            x = inputs["x"].copy()
            x[:, :32] *= np.linspace(8, 8192, 32, dtype=np.float16)
            x[:, 32:] *= np.float16(.25)
            yield _accuracy(op.name, op(dict(x=x))["y"], dict(x=x), "small_gate_tail")
        else:
            probe_x = inputs["x"].copy()
            subs = subnormal_fp16_values()
            probe_x[0, :16, 0, 0] = subs
            a = op(dict(x=probe_x))["y"][0, :16, 0, 0]
            yield _check_fp16_subnormals(a, subs), a, subs
    if "replay" in checks:
        before = execution_counts(op)
        op.reopen()
        y = op(inputs)["y"]
        dc, dr = np.subtract(execution_counts(op), before).tolist()
        ok = y.tobytes() == got["y"].tobytes() and dc == dr == 0
        yield (CheckRecord("replay", int(not ok), 0, ok, details=(
            ("delta_compiles", dc), ("delta_recaptures", dr))), y, got["y"])
    # The suite expands an unspecified selection to the full set.
    if op.mask or ("perf_stats" in checks and set(checks) != set(_KINDS)):
        if not op.mask:
            op.enable_counters()
            op(inputs)
        counters = op.stats.get("perf_counters", {})
        n = len(counters)
        ok = n == 25 and all(np.isfinite(v) for v in counters.values())
        yield CheckRecord("perf_stats", n, 25, ok), np.array(n), np.array(25)


def _case(name):
    return CaseSpec(name, "apple_ane", AtomicPolicy.DETERMINISTIC, _KINDS, (),
                    partial(_inputs, name),
                    lambda: make_adapter().run_case(_case(name)),
                    lambda: lambda d: dict(y=_math(name, d).astype(np.float16)), probes=_probes)


def apple_ane_cases():
    return tuple(map(_case, ("ane_conv_linear", "ane_swiglu", "ane_gpu_bridge")))


cases = apple_ane_cases


class _Operator:
    """Keep immutable programs through replay, release all models at final wipe."""

    def __init__(self, adapter, name, ext, cold):
        self.adapter, self.name, self.ext = adapter, name, ext
        self.bridge = name == "ane_gpu_bridge"
        dual = name == "ane_conv_linear" and ext.device_info().get("num_anes", 1) >= 2
        self.artifacts = _artifacts(name, dual)
        self.mask = adapter.perf_stats_mask
        self.cache, self.stats, self.outputs = {}, {}, []
        self.resources = ExitStack()
        self.session = self.result = None
        self.healthy = True
        self._open(cold)

    def _unload(self, program):
        r = self.ext.unload_program(program)
        if r and (r.get("temp_wipe_status") or r.get("quarantined")):
            self.healthy = False

    def _program(self, artifact, cold):
        from .mil_verify import verify_package

        verify_package(artifact)
        key = sha256(artifact.mil_text.encode() + artifact.weight_blob
                     + platform.mac_ver()[0].encode()).hexdigest()
        if cold or key not in self.cache:
            start = perf_counter()
            p = self.ext.compile_program(artifact.mil_text, artifact.weight_blob,
                                         artifact.input_shape, artifact.output_shape,
                                         perf_stats_mask=self.mask)
            self.resources.callback(self._unload, p)
            self.adapter.compile_ms += (perf_counter() - start) * 1000
            self.adapter.compile_count += 1
            self.cache[key] = p
        return self.cache[key]

    def _open(self, cold):
        try:
            if self.mask:
                self.adapter.support = self.ext.probe_perf_stats_support()
            programs = tuple(self._program(a, cold) for a in self.artifacts)
            if self.bridge:
                from .gpu_bridge import AneGpuBridge

                self.session = AneGpuBridge(programs, ext=self.ext)
            else:
                self.session = self.ext.open_episode(programs, depth=4, scrub=False)
        except BaseException:
            self.resources.close()
            self.cache.clear()
            raise

    def __call__(self, inputs):
        if self.session is None or not self.healthy:
            raise RuntimeError("closed ANE session")
        x = inputs["x"]
        if self.bridge:
            ticket = self.session.arm_single_shot(0, x.tobytes())
            raw = self.session.trigger_gpu_roundtrip(ticket)["output_bytes"]
            y = np.frombuffer(raw, np.float16).reshape(self.artifacts[0].output_shape)
        else:
            evaluate = self.ext.eval_dual_sharded if len(self.artifacts) == 2 else self.ext.eval_sync
            y = evaluate(self.session, x)
            self.outputs.append(y)
        if self.mask:
            self.stats = (self.session.last_perf_stats() if self.bridge else
                          self.ext.last_perf_stats(self.session))
        return dict(y=y[..., :_LIVE].copy())

    def _close(self):
        session, self.session = self.session, None
        try:
            r = (asdict(session.close()) if self.bridge else dict(self.ext.close_episode(session)))
        finally:
            for y in self.outputs:
                y.fill(0)
            self.outputs.clear()
        self.healthy &= (r["verified_zero"] is True and r["verify_zero_status"] == 0
                         and r["residency_detached"] and not r["quarantine_triggered"]
                         and r["temp_wipe_status"] == r["live_iosurfaces"] == 0
                         and r.get("live_events", 0) == 0 and r["live_models"] <= len(self.cache)
                         # Single-shot bridge close counts wiped allocations.
                         and (not self.bridge or r["allocation_count"] == r["wiped_allocation_count"]))
        self.adapter.receipts.append(r)
        if not self.healthy:
            self.adapter.quarantined = True
            raise RuntimeError("ANE episode wipe failed")
        return r

    def reopen(self):
        """Verify the in-process hit across independent surface allocations."""
        before = self.adapter.compile_count
        self._close()
        self._open(False)
        if self.adapter.compile_count != before:
            raise RuntimeError("ANE warm cache miss")
        self.adapter.warm_hits += 1

    def enable_counters(self):
        self._close()
        self.resources.close()
        self.cache.clear()
        self.mask = 0xffffffff
        self._open(True)

    def wipe(self):
        if self.result is not None:
            return self.result
        self.result = False
        try:
            try:
                if self.session is None:
                    return False
                receipt = self._close()
            finally:
                self.resources.close()
                self.cache.clear()
            d = self.ext.device_info()
            receipt["models_before_unload"] = receipt["live_models"]
            receipt.update(live_models=d["live_models"], live_iosurfaces=d["live_iosurfaces"],
                           live_events=d["live_events"] if self.bridge else d.get("live_events", 0),
                           temp_wipe_status=d["temp_wipe_status"])
            self.result = (self.healthy and not d["quarantined"] and not d.get("unsatisfied_gpu_waits")
                           and all(receipt[k] == 0 for k in ("live_models", "live_iosurfaces",
                                                             "live_events", "temp_wipe_status")))
        finally:
            self.adapter.quarantined |= not self.result
        return self.result


class _Adapter:
    name = "apple_ane"
    compile_count = warm_hits = 0
    compile_ms = 0.
    quarantined = False
    _primed = None

    def __init__(self, ext, runner, bridge_ext, inspect):
        self.ext, self.runner, self.bridge_ext = ext, runner, bridge_ext
        self.perf_stats_mask = 0xffffffff if inspect else 0
        self.receipts, self.support = [], {}

    def available(self):
        if sys.platform == "win32" or self.quarantined:
            return False
        try:
            if self.ext is None:
                if self.runner is not None:
                    self.ext = self.runner.ext
                elif sys.platform == "darwin":
                    from .build_ext import load_apple_ane_ext

                    self.ext = load_apple_ane_ext()
                else:
                    return False
            d = self.ext.device_info()
            return bool(d.get("has_ane") and d.get("num_anes", 1) > 0 and not d.get("quarantined"))
        except Exception:
            return False

    def info(self):
        if not self.available():
            return dict(available=False, reason="unavailable_on_host", quarantined=self.quarantined)
        return dict(self.ext.device_info(), available=True, needs_compile=self._primed is None,
                    has_compile_cache=True,
                    compile_count=self.compile_count, compile_ms=self.compile_ms, graph_recaptures=0,
                    perf_stats_mask=self.perf_stats_mask, warm_hits=self.warm_hits)

    @contextmanager
    def prime(self, spec, inputs):
        """Keep only this case's programs alive until the measured warm run."""
        op = self.run_case(spec)
        try:
            op(inputs)
            op._close()
            self._primed = op
            yield
        finally:
            self._primed = None
            if op.session is None and op.result is None:
                op.resources.close()
                op.cache.clear()
                if op.ext.device_info()["live_models"]:
                    self.quarantined = True
                    raise RuntimeError("ANE program unload failed")
            elif not op.wipe():
                raise RuntimeError("ANE warm wipe failed")

    def run_case(self, spec, *, shape=None, arch=None, cold=False):
        from .build_ext import _require_platform
        _require_platform()
        if not self.available():
            raise RuntimeError("apple_ane unavailable_on_host: native ANE required")
        if spec.name not in {s.name for s in cases()}:
            raise ValueError("unknown ANE case")
        if self._primed is not None:
            op = self._primed
            if op.name != spec.name or op.session is not None:
                raise RuntimeError("ANE cache in use")
            if cold:
                op.resources.close()
                op.cache.clear()
            op._open(cold)
            self._primed = None
            return op
        ext = self.ext
        if spec.name == "ane_gpu_bridge":
            if self.bridge_ext is None:
                from .gpu_bridge import ane_gpu_bridge_available, load_ane_gpu_bridge_ext

                if not ane_gpu_bridge_available():
                    raise RuntimeError("apple_ane unavailable_on_host: GPU bridge")
                self.bridge_ext = load_ane_gpu_bridge_ext()
            ext = self.bridge_ext
            if not ext.device_info().get("has_ane") or ext.device_info().get("quarantined"):
                raise RuntimeError("apple_ane unavailable_on_host: GPU bridge")
        return _Operator(self, spec.name, ext, cold)


def make_adapter(*, ext=None, runner=None, bridge_ext=None, inspect_perf_stats=False,
                 enable_perf_stats=False):
    return _Adapter(ext, runner, bridge_ext, inspect_perf_stats or enable_perf_stats)


def register_backend(registry):
    if "apple_ane" not in registry.list_backends():
        registry = registry.register_backend("apple_ane", make_adapter)
    for spec in cases():
        if spec.name not in registry.list_cases():
            registry = registry.register_case(spec)
    return registry
