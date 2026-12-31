"""Native SME2 numerical checks. Only explicit test doubles bypass host discovery."""
from dataclasses import asdict, is_dataclass
from functools import partial
import sys

import numpy as np

from selkie.numcheck.bank import subnormal_fp16_values, subnormal_fp32_values
from selkie.numcheck.invariants import execution_counts
from selkie.numcheck.oracle import compare_tensors, condition_bound, separate_codec_error
from selkie.numcheck.types import AtomicPolicy, CaseSpec, CheckRecord
from selkie.numeric import swar_e4m3fn_unpack


def bf16_scan_reference(bits):
    """The widening guard also covers normals whose products can underflow."""
    mag = bits & 0x7fff
    portable = (mag != 0) & (mag < ((127 - 56) << 7))
    # Multiplication by one followed by addition to +0 loses the negative zero.
    # NaN sign and payload are unspecified in the accumulator.
    widened = bits.astype(np.uint32) << 16
    widened[mag == 0] = 0
    widened[mag > 0x7f80] = 0x7fc00000
    return dict(portable=portable, widened=widened)


def _scan(runner, bits):
    panels = bits.reshape(-1, 1, 1, 1, 1)
    guard = runner.ext._bf16_requires_portable
    flags = np.fromiter(map(guard, panels), bool, count=len(bits))
    # Include the SIMD loop and the scalar tail in addition to singleton tests.
    for subset, expected in ((bits, flags.any()), (bits[~flags], False), (bits[flags], True)):
        if len(subset) and guard(subset.reshape(1, 1, 1, -1)) != expected:
            raise RuntimeError("inconsistent BF16 panel scan")
    out = runner.bf16_gemm(bits[:, None], np.ones((1, 1), np.float32)).ravel()
    raw = out.view(np.uint32).copy()
    raw[np.isnan(out)] = 0x7fc00000
    return dict(portable=flags, widened=raw)


def _inputs(kind, seed, shape, lanes):
    rng = np.random.default_rng(seed)
    if kind == "bf16_scan":
        return dict(bits=np.arange(65536, dtype=np.uint16)), {}
    if kind == "gemm":
        x = rng.integers(-511, 512, (18, 67)).astype(np.float32) / 512
        w = rng.integers(-127, 128, (67, 31)).astype(np.float32) / 128
        ix = rng.integers(-127, 128, x.shape, dtype=np.int64)
        iw = rng.integers(-127, 128, w.shape, dtype=np.int8)
        mask = np.arange(18)[:, None] == 17
        return dict(x=x, w=w, ix=ix, iw=iw), dict(x=mask, ix=mask)
    if kind == "vector":
        x = rng.uniform(-.5, .5, (6, 32)).astype(np.float32)
        x[0, 16:] = subnormal_fp32_values()
        x[1, 16:] = subnormal_fp16_values()
        return dict(x=x, up=np.flip(x, 1).copy(), freq=np.arange(1, 9, dtype=np.float32)/64,
                    pos=np.arange(1, 13, 2, dtype=np.float32)), dict(x=np.arange(6)[:, None] == 5)
    x = rng.integers(-127, 128, (3, 128)).astype(np.float32) / 128
    x[:, 0] = 127/128
    codes = rng.integers(0, 16, (4, 17, 128), dtype=np.uint32)
    shifts = np.arange(8, dtype=np.uint32) * 4
    words = np.bitwise_or.reduce(codes.reshape(4, 17, -1, 8) << shifts, axis=-1)
    qscale = rng.integers(1, 5, (4, 17, 2)).astype(np.float32)/32
    bias = rng.integers(-10, 0, qscale.shape).astype(np.float32)/16
    nvscale = rng.integers(48, 65, (4, 17, 8), dtype=np.uint8)
    w8 = rng.integers(-127, 128, codes.shape, dtype=np.int8)
    scale8 = rng.integers(1, 5, (4, 17)).astype(np.float32)/128
    unused = np.arange(4)[:, None] == 3
    return dict(x=x, ids=np.array([[2, 1], [0, 2], [1, 1]], np.int32), words=words,
                qscale=qscale, bias=bias, nvscale=nvscale, w8=w8, scale8=scale8,
                gain=np.array([84, 168, 336, 84], np.float32)), dict(
                    qscale=unused[..., None], scale8=unused, gain=unused[:, 0])


def _reference(kind, data):
    if kind == "bf16_scan":
        return bf16_scan_reference(data["bits"])
    x = data["x"].astype(np.float64)
    if kind == "gemm":
        from selkie.lower.algebraic_exposure import bf16_round_np

        w = data["w"]
        return dict(fp32=x[:-1] @ w, int8=data["ix"][:-1].astype(np.int32) @ data["iw"],
                    bf16=bf16_round_np(x[:-1].astype(np.float32)).astype(np.float64)
                    @ bf16_round_np(w))
    if kind == "vector":
        x = x[:-1]
        phase = data["pos"][:-1, None].astype(np.float64) * data["freq"]
        c, s = np.cos(phase), np.sin(phase)
        a, b = x[:, :8], x[:, 8:16]
        return dict(rms=x / np.sqrt((x*x).mean(1, keepdims=True) + 1e-6),
                    swiglu=x * data["up"][:-1] / (1 + np.exp(-x)),
                    rope=np.concatenate((a*c-b*s, a*s+b*c, x[:, 16:]), axis=1))
    ids = data["ids"]
    codes = ((data["words"][..., None] >> np.arange(0, 32, 4)) & 15).reshape(4, 17, 128)
    q4 = codes * data["qscale"].repeat(64, -1) + data["bias"].repeat(64, -1)
    levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
    nv = levels[codes & 7] * np.where(codes & 8, -1, 1)
    nv *= swar_e4m3fn_unpack(data["nvscale"]).repeat(16, -1)
    nv *= data["gain"][:, None, None].astype(np.float64) / 2688
    # The fixed row maximum 127/128 makes activation quantization exact.
    w8 = data["w8"] * data["scale8"][..., None]
    return {name: np.einsum("rk,rlnk->rln", x, weight[ids])
            for name, weight in (("q4", q4), ("nvfp4", nv), ("w8a8", w8))}


def _native(r, kind, d):
    if kind == "bf16_scan":
        return _scan(r, d["bits"])
    x = d["x"]
    if kind == "gemm":
        return dict(fp32=r.fp32_gemm(x, d["w"])[:-1], bf16=r.bf16_gemm(x, d["w"])[:-1],
                    int8=r.int8_gemm(d["ix"].astype(np.int8), d["iw"])[:-1])
    if kind == "vector":
        return dict(rms=r.rmsnorm(x)[:-1], swiglu=r.swiglu(x, d["up"])[:-1],
                    rope=r.rope(x, d["freq"], d["pos"], rotary_dim=16)[:-1])
    ids = d["ids"]
    return dict(q4=r.moe_gemv_q4_g64(x, ids, d["words"], d["qscale"], d["bias"]),
                nvfp4=r.moe_gemv_nvfp4(x, ids, d["words"], d["nvscale"], d["gain"]),
                w8a8=r.moe_gemv_w8a8(x, ids, d["w8"], d["scale8"]))


def _probes(op, inputs, got, ref, tier, checks):
    if "rope" in got:
        a, b = got["rope"][:2, 16:], inputs["x"][:2, 16:]
        ok = a.tobytes() == b.tobytes()
        yield CheckRecord("subnormal_tail", int(not ok), 0, ok), a, b
        a, b = got["rms"][:2, 16:], ref["rms"][:2, 16:]
        m = compare_tensors(a, b, atol=2**-149, rtol=1e-5)
        yield (CheckRecord("subnormal_rms", m["ratio"], 1., m["passed"], m["max_abs"]),
               a, b)
    if "bf16" in got:
        errors = separate_codec_error(got["bf16"], ref["bf16"], ref["fp32"])
        bound = condition_bound(inputs["x"][:-1], inputs["w"].T, c_arch=2)
        m = compare_tensors(got["bf16"], ref["bf16"], atol=bound)
        yield (CheckRecord("bf16_dot", m["ratio"], 1., m["passed"], m["max_abs"],
                           "condition_bound", (("ulp", m["ulp"]), ("codec_max",
                           errors["representation_error"]["max_abs"]))), got["bf16"], ref["bf16"])
    if "replay" in checks:
        before = execution_counts(op)
        again = op(inputs)
        dc, dr = np.subtract(execution_counts(op), before).tolist()
        for key, a in again.items():
            ok = a.tobytes() == got[key].tobytes() and dc == dr == 0
            yield (CheckRecord("replay." + key, int(not ok), 0, ok, details=(
                ("delta_compiles", dc), ("delta_recaptures", dr))), a, got[key])


def _case(kind):
    return CaseSpec("cpu_sme_" + kind, "cpu_sme", AtomicPolicy.DETERMINISTIC,
                    ("forward", "poison", "replay"), (),
                    partial(_inputs, kind),
                    lambda: make_adapter().run_case(_case(kind)),
                    lambda: lambda d: _reference(kind, d), probes=_probes)


def cpu_sme_cases():
    return tuple(map(_case, ("gemm", "moe", "vector", "bf16_scan")))


cases = cpu_sme_cases


class _Operator:
    def __init__(self, adapter, kind):
        self.adapter, self.kind = adapter, kind
        self.context = adapter.runner.open_episode()
        self.session = self.context.__enter__()
        self.result = None

    def __call__(self, inputs):
        if self.result is not None or self.adapter.runner.ext is None:
            raise RuntimeError("closed or unavailable CPU episode")
        return _native(self.adapter.runner, self.kind, inputs)

    def wipe(self):
        if self.result is not None:
            return self.result
        a = self.adapter
        self.result = False
        try:
            self.context.__exit__(None, None, None)
            raw = self.session.receipt
            r = asdict(raw) if is_dataclass(raw) else dict(raw)
            info = a.runner.device_info()
            r["live_resources"] = max(r.get("live_resources", 0), info.get("live_resources", 0),
                                      info.get("live_episodes", 0), len(self.session.slabs))
            self.result = (r["verified_zero"] is True and r["verify_zero_status"] == 0
                           and r["residency_detached"] and not r["quarantine_triggered"]
                           and not info.get("quarantined") and r["live_resources"] == 0)
            a.receipts.append(r)
        finally:
            a.quarantined |= not self.result
        return self.result


class _Adapter:
    name = "cpu_sme"
    quarantined = False

    def __init__(self, runner, ext):
        self.runner, self.ext, self.receipts = runner, ext, []

    def available(self):
        if self.quarantined:
            return False
        try:
            if self.runner is None:
                if sys.platform != "darwin" and self.ext is None:
                    return False
                from .runner import CpuSmeRunner

                self.runner = CpuSmeRunner()
                if self.ext is not None:
                    self.runner.ext = self.ext
            d = self.runner.device_info()
            return bool(self.runner.ext is not None and d.get("has_sme2")
                        and not d.get("portable_only") and not d.get("quarantined"))
        except Exception:
            return False

    def info(self):
        if not self.available():
            return dict(available=False, reason="unavailable_on_host", quarantined=self.quarantined)
        return dict(self.runner.device_info(), available=True, needs_compile=False,
                    compile_count=0, graph_recaptures=0)

    def run_case(self, spec, *, shape=None, arch=None, cold=False):
        if not self.available():
            raise RuntimeError("cpu_sme unavailable_on_host: native SME2 required")
        if spec.name not in {s.name for s in cases()}:
            raise ValueError("unknown CPU case")
        return _Operator(self, spec.name.removeprefix("cpu_sme_"))


def make_adapter(*, runner=None, ext=None):
    return _Adapter(runner, ext)


def register_backend(registry):
    if "cpu_sme" not in registry.list_backends():
        registry = registry.register_backend("cpu_sme", make_adapter)
    for spec in cases():
        if spec.name not in registry.list_cases():
            registry = registry.register_case(spec)
    return registry
