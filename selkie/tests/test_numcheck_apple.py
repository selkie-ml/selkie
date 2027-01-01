"""Hardware-independent checks of Apple adapters and their native call boundaries."""
import ast
from contextlib import contextmanager
import json
from pathlib import Path
import stat
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.apple_ane import numcheck as ane
from selkie.backends.apple_ane.mil_verify import eval_mil_numpy
from selkie.backends.cpu_sme import numcheck as sme
from selkie.backends.metal4 import numcheck as metal
from selkie.lower.algebraic_exposure import bf16_round_np
from selkie.lower.execution_plan import RoundControlBlock
from selkie.numcheck.bank import ALL_LANES
from selkie.numcheck.registry import NumcheckRegistry
from selkie.numcheck.runner import run_suite
from selkie.numcheck.types import ExitCode


_TARGETS = [(sme.make_adapter, sme.cases), (ane.make_adapter, ane.cases),
            (metal.make_adapter, metal.metal4_cases), (metal.make_nax_adapter, metal.metal4_nax_cases)]


def _suite(adapter, specs, **kwargs):
    reg = NumcheckRegistry(tuple(specs)).register_backend(adapter.name, lambda: adapter)
    return run_suite(registry=reg, backend=adapter.name, shrink=False, **kwargs)


def _receipt():
    return dict(verified_zero=True, verify_zero_status=0, quarantine_triggered=False,
                residency_detached=True, allocation_count=0, wiped_bytes=128, wiped_slots=(0,))


def test_lazy_registration():
    empty = NumcheckRegistry()
    reg = empty
    for module in (sme, ane, metal):
        reg = module.register_backend(reg)
        assert module.register_backend(reg) is reg
    assert len(reg.cases) == 15 and not empty.cases
    for factory, specs in _TARGETS:
        adapter = reg.resolve_backend(factory().name)
        assert adapter.ext is None and adapter.runner is None
        assert all(reg.get_case(s.name).family == adapter.name for s in specs())


@pytest.mark.parametrize("factory,specs", _TARGETS)
def test_unavailable(factory, specs):
    missing = SimpleNamespace(device_info=lambda: {})
    adapters = [factory(runner=SimpleNamespace(ext=missing, device_info=missing.device_info))]
    if sys.platform != "darwin":
        adapters.append(factory())
    for adapter in adapters:
        assert adapter.available() is False
        assert adapter.info()["reason"] == "unavailable_on_host"
        with pytest.raises(RuntimeError, match=adapter.name + " unavailable_on_host"):
            adapter.run_case(specs()[0])
        assert _suite(adapter, specs()).exit_code == ExitCode.INFRA_ERROR


def test_reject_portable_runner():
    runner = SimpleNamespace(ext=None, device_info=lambda: dict(has_sme2=True))
    assert not sme.make_adapter(runner=runner).available()


@pytest.mark.parametrize("native", [False, True])
def test_sme_discovery_off_darwin(monkeypatch, native):
    from selkie.backends.cpu_sme import runner

    monkeypatch.setattr(sys, "platform", "linux")
    ext = SimpleNamespace(worker_count=lambda *_: 1, is_quarantined=lambda: False,
                          device_info=lambda: dict(has_sme2=native, portable_only=not native))
    monkeypatch.setattr(runner, "load_cpu_sme_ext", lambda: ext)
    adapter = sme.make_adapter()
    assert adapter.available() is native
    assert adapter.runner.ext is ext


class _Cpu:
    def __init__(self, fail=False):
        self.ext = self
        self.fail = fail
        self.samples = 0

    def device_info(self):
        return dict(has_sme2=True, quarantined=False, live_episodes=0)

    @contextmanager
    def open_episode(self):
        session = SimpleNamespace(slabs=[])
        try:
            yield session
        finally:
            session.receipt = dict(_receipt(), verify_zero_status=int(self.fail))

    def _bf16_requires_portable(self, panel):
        assert panel.ndim == 4 and panel.dtype == np.uint16
        if panel.size == 1:
            self.samples += 1
            return 0 < (int(panel.item()) & 32767) < 9088
        mag = panel & 32767
        return bool(np.any((mag > 0) & (mag < 9088)))

    def bf16_gemm(self, a, b):
        if a.dtype == np.uint16:
            a = (a.astype(np.uint32) << 16).view(np.float32)
            with np.errstate(invalid="ignore"):
                return a * b + np.float32(0)
        with np.errstate(invalid="ignore"):
            return bf16_round_np(a) @ bf16_round_np(b)

    def fp32_gemm(self, a, b):
        with np.errstate(invalid="ignore"):
            return a @ b

    def int8_gemm(self, a, b):
        return a.astype(np.int32) @ b


def test_sme_scan_and_replay():
    bits = np.arange(65536, dtype=np.uint16)
    expected = sme.bf16_scan_reference(bits)
    assert expected["portable"].sum() == 2 * (9088-1)
    assert expected["widened"][[0, 32768, 1, 0x807f, 0x7f80, 0xffff]].tolist() == [
        0, 0, 65536, 0x807f0000, 0x7f800000, 0x7fc00000]
    runner = _Cpu()
    adapter = sme.make_adapter(runner=runner)
    report = _suite(adapter, (sme.cases()[0], sme.cases()[3]))
    assert report.ok, report.checks_summary
    assert runner.samples == 3 * 65536
    assert all(r["live_resources"] == 0 for r in adapter.receipts)
    assert report.cost.compile_count == report.cost.graph_recaptures == 0
    assert all(dict(c.details)["delta_compiles"] == 0 for row in report.cases
               for c in row["checks"] if c.name.startswith("replay."))


def test_cpu_failure_latches():
    adapter = sme.make_adapter(runner=_Cpu(True))
    report = _suite(adapter, sme.cases()[:1])
    assert report.exit_code == ExitCode.NUMERICAL_FAIL and adapter.quarantined
    assert not adapter.available()


def test_cpu_packed_moe_and_vector_oracles():
    from selkie.backends.cpu_sme.runner import CpuSmeRunner

    # Exercise the public portable arithmetic only as a separate oracle.
    r = object.__new__(CpuSmeRunner)
    from threading import RLock
    r.ext, r._episode, r._lock = None, None, RLock()
    for spec in sme.cases()[1:3]:
        d, _ = spec.make_inputs(9, {}, ALL_LANES)
        expected = spec.make_reference()(d)
        actual = sme._native(r, spec.name.removeprefix("cpu_sme_"), d)
        for k in expected:
            np.testing.assert_allclose(actual[k], expected[k], atol=1e-7, rtol=1e-5)


class _Ane:
    def __init__(self, leak=None, dual=False):
        self.models = 0
        self.dual = dual
        self.masks = []
        self.probes = 0
        self.leak = leak
        self.packages = {a.mil_text: a for spec in ane.cases()
                         for a in ane._artifacts(spec.name, dual and spec.name == "ane_conv_linear")}

    def device_info(self):
        d = dict(has_ane=True, num_anes=2 if self.dual else 1, live_models=self.models,
                 live_events=0, live_iosurfaces=0, quarantined=False, temp_wipe_status=0)
        if self.leak and self.masks and not self.models:
            d[self.leak] = 1
        return d

    def compile_program(self, text, blob, x, y, *, perf_stats_mask):
        pkg = self.packages[text]
        assert (blob, x, y) == (pkg.weight_blob, pkg.input_shape, pkg.output_shape)
        self.models += 1
        self.masks.append(perf_stats_mask)
        return pkg

    def unload_program(self, p):
        self.models -= 1
        return dict(temp_wipe_status=0)

    def open_episode(self, programs, *, depth, scrub):
        return programs

    def eval_sync(self, ep, x):
        # The MIL interpreter only accepts finite arrays. Spatial columns are independent.
        return np.concatenate([eval_mil_numpy(pkg, np.nan_to_num(x, posinf=1, neginf=-1))
                               for pkg in ep], axis=1)

    eval_dual_sharded = eval_sync

    def close_episode(self, ep):
        return dict(_receipt(), **self.device_info())

    def open_bridge(self, programs, **kwargs):
        return dict(programs=programs)

    def arm_single_shot(self, bridge, lane, data):
        bridge["x"] = np.frombuffer(data, np.float16).reshape(1, 64, 1, 32)
        return 1

    def trigger_gpu_roundtrip(self, bridge, ticket, **kwargs):
        return dict(output_bytes=self.eval_sync(bridge["programs"], bridge.pop("x")).tobytes())

    def close_bridge(self, ep):
        return dict(self.close_episode(ep), allocation_count=8, wiped_allocation_count=8)

    def probe_perf_stats_support(self):
        self.probes += 1
        return dict(performanceCounters=True)

    def last_perf_stats(self, ep):
        return dict(perf_counters=dict.fromkeys(range(25), 1))


def test_mil_cache_bridge_and_replay():
    native, bridge = _Ane(dual=True), _Ane()
    adapter = ane.make_adapter(ext=native, bridge_ext=bridge)
    # Two linear shards, one SwiGLU program and one bridge program.
    report = _suite(adapter, ane.cases(), cold=True, max_new_compiles=4)
    assert report.ok, report.checks_summary
    assert report.cost.compile_count == 4
    assert native.masks == [0, 0, 0] and bridge.masks == [0]
    assert native.probes == bridge.probes == native.models == bridge.models == 0
    assert adapter.warm_hits == 3
    spec = ane.cases()[1]
    with adapter.prime(spec, spec.make_inputs(7, {}, ALL_LANES)[0]):
        count = adapter.compile_count
        warm = _suite(adapter, [spec])
        assert warm.ok and warm.cost.compile_count == warm.cost.compile_ms == 0
        assert adapter.compile_count == count
    assert not native.models
    assert _suite(adapter, [spec], cold=True).ok and adapter.compile_count == count+1


@pytest.mark.parametrize("inspect", [True, False])
def test_perf_opt_in(inspect):
    ext = _Ane()
    a = ane.make_adapter(ext=ext, inspect_perf_stats=inspect)
    report = _suite(a, ane.cases()[:1], checks=None if inspect else ["perf_stats"])
    assert report.ok and ext.probes and ext.masks[-1] != 0


@pytest.mark.parametrize("dual, checks", [(True, ["forward"]), (False, ["perf_stats"])])
def test_ane_charges_each_shard_and_counter_recompile(dual, checks):
    ext = _Ane(dual=dual)
    adapter = ane.make_adapter(ext=ext)
    spec = ane.cases()[0]
    report = _suite(adapter, [spec], checks=checks, max_new_compiles=1)
    assert report.exit_code == ExitCode.INCOMPLETE_BUDGET and not report.ok
    assert report.status == "skipped_due_to_budget" and spec.name in report.skipped
    assert report.cost.compile_count == len(ext.masks) == 2
    assert report.cost.compile_ms == pytest.approx(adapter.compile_ms)
    assert ext.models == 0


@pytest.mark.parametrize("leak", ["live_models", "live_iosurfaces", "live_events", "temp_wipe_status"])
def test_ane_leak_latches(leak):
    a = ane.make_adapter(ext=_Ane(leak))
    assert _suite(a, ane.cases()[:1]).exit_code == ExitCode.NUMERICAL_FAIL
    assert a.quarantined


class _Metal:
    def __init__(self):
        self.compiles = self.opens = self.closes = 0
        self.corrupt = False
        self.failure = {}

    def device_info(self):
        return dict(name="test", registry_id=3, supports_metal4=True, supports_apple10=True)

    def compile_program(self, kernels, buckets, mode):
        self.compiles += 1
        assert len({v["source"] for v in kernels.values()}) == 1
        for key, v in kernels.items():
            assert "kernel void " + key + "(" in v["source"]
            assert buckets[key, 1]["rcb_slot"] == 9
        return object()

    def open_episode(self, program, bindings):
        self.opens += 1
        assert len(bindings) == 10
        return {}

    def write_slot_range(self, ep, slot, offset, data):
        assert offset == 0 and len(data) <= 16384
        ep[slot] = data

    def prepare_round(self, ep, ring, bucket, *, plan_kind):
        ep["plan"] = plan_kind

    def commit_prepared(self, ep, ring, ctrl, *, sync):
        self.submit(ep, 1, ctrl, sync=sync, plan_kind=ep["plan"])

    def submit(self, ep, bucket, ctrl, *, sync, plan_kind):
        assert bucket == 1 and sync
        seed = RoundControlBlock.unpack(ctrl).seed

        def read(slot, dtype=np.float32, k=64):
            return np.frombuffer(ep[slot], dtype).reshape(-1, k)

        def bf(slot):
            return (read(slot, np.uint16).astype(np.uint32) << 16).view(np.float32)

        if plan_kind == "nc_replay":
            y = read(0, k=80)[:, :64]*2 + seed
        elif plan_kind == "nc_nax_bf16_gemm":
            with np.errstate(invalid="ignore"):
                y = bf(0) @ bf(1)
        elif plan_kind == "nc_nax_w8a8_gemm":
            y = read(0, np.int8).astype(np.int32) @ read(1, np.int8)
        elif plan_kind.endswith("causal_attn"):
            get = bf if "nax" in plan_kind else read
            y = np.stack(list(metal._attention(get(0), get(1), read(2, k=8)).values())).astype(np.float32)
        elif plan_kind == "nc_shortlist_w8a8":
            ids = read(4, np.int32)[0]
            y = np.full((4, 64), -np.inf, np.float32)
            dots = read(0, np.int8).astype(np.int32) @ read(2, np.int8)[ids[ids >= 0]].T
            scales = read(1, k=1) * read(3, k=16)[:, ids[ids >= 0]]
            y[:, ids >= 0] = bf16_round_np(dots.astype(np.float32) * scales)
        elif plan_kind == "nc_norm_swiglu_rope":
            d = dict(x=read(0, k=32), up=read(1, k=32))
            y = np.stack(list(metal._reference("rope", d).values())).astype(np.float32)
        else:
            k = 64 if seed else 67
            if "w8a8" in plan_kind:
                x, w = (read(i, np.int8, 128).astype(np.int32) for i in (0, 1))
            else:
                x = read(0, k=128)
                if "q4" in plan_kind:
                    q = ((read(1, np.uint32, 16)[..., None] >> np.arange(0, 32, 4)) & 15)
                    w = (q.reshape(32, 128).astype(np.float32)*read(2, k=2).repeat(64, 1)
                         + read(3, k=2).repeat(64, 1))
                else:
                    w = read(1, k=128)
            y = x[:, :k] @ w[:, :k].T
        if self.corrupt:
            y.flat[0] += 8
        ep["output"] = y.tobytes()

    def read_output(self, ep):
        return ep["output"]

    def close_episode(self, ep):
        self.closes += 1
        return dict(_receipt(), wipe_verified=True) | self.failure


def test_metal_bundle_cache(tmp_path):
    ext = _Metal()
    src = metal.build_single_tu_msl()
    assert src.count("kernel void nc_") == 10
    assert src.count("execution_simdgroups<8>") == 3
    assert "get_destination_cooperative_tensor" in src
    d = ext.device_info()
    key = metal.single_tu_cache_key
    k = key(src, "direct_m4", d, "1")
    assert len(k) == 64 and key(src, "direct_m4", d, "1") == k
    assert all(other != k for other in (
        key(src+" ", "direct_m4", d, "1"), key(src, "hybrid_icb4", d, "1"),
        key(src, "direct_m4", d, "2"), key(src, "direct_m4", dict(d, name="other"), "1"),
        key(src, "direct_m4", dict(d, registry_id=4), "1")))
    cache = metal.MetalBundleCache(ext, tmp_path)
    cold = cache.get(cold=True)
    warm = metal.MetalBundleCache(ext, tmp_path).get()
    assert cold.compile_count == cold.library_compile_count == 1
    assert warm.compile_count == warm.library_compile_count == warm.compile_ms == 0
    assert cold.program is warm.program and cache.get(cold=True).program is not warm.program
    other = metal.MetalBundleCache(_Metal(), tmp_path)
    assert other.get().compile_count == 1 and other.metadata_hit
    assert stat.S_IMODE(tmp_path.stat().st_mode) == 0o700
    assert json.loads(next(tmp_path.glob("*.json")).read_text())["key"] == cold.key


@pytest.mark.parametrize("mode", ["direct_m4", "hybrid_icb4"])
def test_metal_dispatch_and_replay(mode, tmp_path):
    ext = _Metal()
    for factory, specs in _TARGETS[2:]:
        adapter = factory(ext=ext, mode=mode, cache_dir=tmp_path)
        report = _suite(adapter, specs(), cold=True)
        assert report.ok, report.checks_summary
        assert adapter.compile_count == adapter.library_compile_count == 1
        assert _suite(adapter, specs()).ok and adapter.compile_count == 1
    assert ext.compiles == 2 and ext.opens == ext.closes > 16


def test_metal_compile_admission_and_warm_hits(tmp_path):
    ext = _Metal()
    adapter = metal.make_adapter(ext=ext, cache_dir=tmp_path)
    specs = metal.metal4_cases()[:2]
    for cold in (False, True):
        denied = _suite(adapter, specs, cold=cold, max_new_compiles=0)
        assert denied.exit_code == ExitCode.INCOMPLETE_BUDGET
        assert not denied.ok and denied.status == "skipped_due_to_budget"
        assert ext.compiles == ext.opens == 0
    admitted = _suite(adapter, specs, cold=True, max_new_compiles=1)
    assert admitted.ok and admitted.cost.compile_count == ext.compiles == 1
    assert admitted.cost.compile_ms == pytest.approx(adapter.compile_ms)
    warm = metal.make_adapter(ext=ext, cache_dir=tmp_path)
    hit = _suite(warm, specs, max_new_compiles=0)
    assert hit.ok and hit.cost.compile_count == hit.cost.compile_ms == 0
    assert _suite(warm, specs, cold=True, max_new_compiles=0).exit_code == ExitCode.INCOMPLETE_BUDGET
    assert ext.compiles == 1


def test_metal_attention_kl_reaches_summary_and_autopsy(tmp_path):
    ext = _Metal()
    ext.corrupt = True
    adapter = metal.make_adapter(ext=ext, cache_dir=tmp_path)
    report = _suite(adapter, [metal.metal4_cases()[1]])
    kl, = [c for c in report.cases[0]["checks"] if c.name == "kl_mbpb"]
    assert not kl.passed and kl.metric > kl.threshold == 1e-5
    assert report.checks_summary["kl_mbpb"] == report.autopsies[0].kl_mbpb == kl.metric


@pytest.mark.parametrize("factory,specs", _TARGETS[2:])
def test_metal_corruption_and_wipe(factory, specs, tmp_path):
    ext = _Metal()
    adapter = factory(ext=ext, cache_dir=tmp_path)
    ext.corrupt = True
    report = _suite(adapter, specs()[:1])
    assert report.exit_code == ExitCode.NUMERICAL_FAIL
    assert any(not c.passed and c.name.startswith("forward.") for c in report.cases[0]["checks"])
    ext.corrupt = False
    ext.failure = dict(verify_zero_u64=1)
    report = _suite(adapter, specs()[:1])
    assert report.exit_code == ExitCode.NUMERICAL_FAIL and adapter.quarantined


def test_standalone_sources():
    forbidden = ("geo"+"meter", "frontier"+"_"+"4way", "ink"+"ling", "d"+"spark",
                 "lo"+"d_", "/Users/"+"smat", "/home/"+"lod")
    for module in (ane, sme, metal):
        source = Path(module.__file__).read_text()
        assert not any(word.lower() in source.lower() for word in forbidden)
        for node in ast.parse(source).body:
            if isinstance(node, (ast.ImportFrom, ast.Import)):
                names = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                assert not {name.split(".")[0] for name in names} & {
                    "torch", "mlx", "jax", "jaxlib", "Metal", "CoreML", "build_ext"}


@pytest.mark.skipif(sys.platform != "darwin", reason="live Apple hardware requires Darwin")
@pytest.mark.parametrize("factory,specs", _TARGETS)
def test_native_smoke(factory, specs, tmp_path):
    adapter = factory(cache_dir=tmp_path) if factory in (metal.make_adapter, metal.make_nax_adapter) else factory()
    if not adapter.available():
        pytest.skip(adapter.name + " unavailable_on_host")
    report = _suite(adapter, specs()[:1])
    assert report.ok, report.checks_summary


def test_ane_subnormal_envelope_rejects_bad_values():
    from selkie.numcheck.bank import subnormal_fp16_values

    subs = subnormal_fp16_values()
    # Exact IEEE passes.
    rec = ane._check_fp16_subnormals(subs, subs)
    assert rec.passed and dict(rec.details)["mode"] == "ieee"
    # Exact 2^-16 RNE quantum (as observed on Apple FP16 conv1x1 hardware) passes.
    q = (np.rint(np.abs(subs.astype(np.float64)) / (2. ** -16)) * (2. ** -16)
         * np.where(np.signbit(subs), -1., 1.)).astype(np.float16)
    rec = ane._check_fp16_subnormals(q, subs)
    assert rec.passed and dict(rec.details)["mode"] == "subnormal_2e_minus16_rne"
    # Wrong nonzero value fails immediately.
    bad = q.copy()
    bad[0] = np.float16(1.0)
    assert not ane._check_fp16_subnormals(bad, subs).passed
    # NaN fails immediately.
    nan = q.copy()
    nan[1] = np.float16("nan")
    assert not ane._check_fp16_subnormals(nan, subs).passed
