"""Wave 69 integration gates. Native CPU execution, no accelerator acquisition."""
from dataclasses import replace
import json
import os
import platform
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest

from selkie import representation_contracts as rc
from selkie.backends import w69b_translation as probes
from selkie.backends.cpu_sme import build_ext, cpu58_ops, learn as cpu
from selkie.backends.cuda_cute import graph_runner as cuda, pure_decode, pure_prefix, serve_adapter
from selkie.backends.metal4 import qwen4_plan as metal
from selkie.backends.rocm_hip import graph_runner as hip, real_model as real
from selkie.backends.w69b_translation import SidecarTranslationProbeProvider, _walker_reference
from selkie.hw_knowledge import graph_runtime_supported
from selkie.lower import hw_solver, learn_verify, w69a_representation as rep, w69c_tape as tape
from selkie.lower.execution_plan import with_cache_policy, verify_execution_plan
from selkie.runtime import whole_chip_conc as chip
from selkie.runtime.learn_fit import stock_digest
from selkie.runtime.learn_session import LearningSession
from selkie.runtime.learn_store import LearnStore
from selkie.runtime.w69b_translation_model import (
    TranslationDemand, detect_walker_knee, price_translation, unseal_translation,
)
from selkie.target import cuda_conditional_graph_supported, nvidia_profile_from_table, replace_profile_consistent
from selkie.tests import test_execution_plan as ir
from selkie.tests.test_rocm_hip import _one_layer_q4
from selkie.tests.test_w67a_registry import Provider
from selkie.tests.test_wave49_session_tune import _proof
from selkie.tests.test_w67c_cpu_probe import deterministic_cpu
from selkie.tests.test_w69a_representation import BASE, TAPE, B300, HIER, STREAM, SPEC, _solve


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    root = tmp_path_factory.mktemp("cpu")
    provider = cpu.discover_translation_provider()
    assert isinstance(provider, SidecarTranslationProbeProvider) and provider.cache_dir is None
    provider.prepare()
    # Use portable, repeatable bandwidth admission and selector diagnostics so
    # host contention cannot decide whether this test reaches native translation.
    with pytest.MonkeyPatch.context() as patch:
        backend, _, _ = deterministic_cpu(patch)
        identity = backend.identity()
        before = rc.canonical_json(identity.profile.to_dict()), stock_digest(identity.profile)
        with LearningSession(root=root, backend=backend) as session:
            assert session.acquire_physical(cache_only=True) is None and session.translation is None
            assert session.calibrate(budget_s=30).persistable
            for _ in range(3):
                if session.translation:
                    break
                session.calibrate()
            h = session.translation
            assert h and h.source == "live" and h.engine == "cpu"
            assert h.key_digest == identity.key.digest and 0 < h.probe_budget_ms <= 49
            assert not np.frombuffer(provider.backend.scratch, np.uint8).any()
            assert (rc.canonical_json(identity.profile.to_dict()), stock_digest(identity.profile)) == before
    with LearningSession(root=root, backend=cpu.CpuLearningBackend(identity=identity)) as restart:
        assert restart.acquire_physical(cache_only=True).channels and restart.translation == h
        assert (rc.canonical_json(identity.profile.to_dict()), stock_digest(identity.profile)) == before
        yield restart


def test_live_provider_sidecar_and_consumers(live, monkeypatch):
    h = live.translation
    path = live.root / h.key_digest / "translation.v1.json"
    obj, record = unseal_translation(path.read_text(), h.key_digest)
    assert obj["schema"] == "selkie.translation.v1" and record == h
    with LearnStore.open_physical(h.key_digest, root=live.root, readonly=True) as store:
        assert store.read_translation_sidecar() == h
        physical = store.read_physical().current
        assert obj["physical_generation"] == physical.generation
        assert obj["physical_regime"] == physical.fit.regime_digest
    cold = SidecarTranslationProbeProvider(path.parent)
    assert cold.probe_translation(h.key_digest, cache_only=True, deadline_ns=time.monotonic_ns()+10**9) == h
    seen = []
    price = hw_solver.price_coupled_epoch

    def capture(*args, **kwargs):
        seen.append(kwargs["translation"])
        return price(*args, **kwargs)

    monkeypatch.setattr(hw_solver, "price_coupled_epoch", capture)
    stock = live.solve_hardware_plan()
    assert not seen
    assert live.solve_hardware_plan(use_coupled_pricing=True).estimated_op_us <= stock.estimated_op_us
    assert seen and all(item == h for item in seen)
    fabric = live.whole_chip_fabric(translation_enabled=True)
    engine = fabric.engines[0]
    assert engine.translation == h and fabric.translation_enabled
    d = TranslationDemand(h.page_bytes, 2048, 4096, concurrency=2, stride_bytes=h.page_bytes,
                          span_bytes=h.page_bytes*2048)
    job = chip.WorkloadDemand("probe", engine.engine_id, 1., 1., memory_demand=d)
    solo, *_ = chip._memory_costs(fabric, [job], [engine])
    stream = rep.EpochStream(d.span_bytes, accesses=d.page_references, stride_bytes=h.page_bytes)
    cost = price(streams=(stream,), translation=h, m_flight=2)
    assert cost.pages == solo[0].unique_pages
    assert cost.pte_bytes == solo[0].pte_bytes == 0
    assert cost.cliff_guard == solo[0].cliff_violation
    assert cost.tlb_us * 1000 == pytest.approx(max(solo[0].dependent_ns,
        solo[0].walks * solo[0].walk_service_ns / (solo[0].walker_capacity or 2)))


class RetryBackend(Provider):
    failures = 0
    calls = 0

    def probe_translation(self, key_digest, *, deadline_ns, cache_only):
        assert not cache_only
        self.calls += 1
        if self.failures:
            self.failures -= 1
            if self.failures:
                raise TimeoutError
            return None
        return replace(HIER, key_digest=key_digest, evidence_digest=rc.digest_json(self.calls))


def test_probe_retry_restart_simulate_and_physical_refresh(tmp_path):
    backend = RetryBackend()
    backend.failures = 2
    identity = backend.identity()
    stock = stock_digest(identity.profile)
    with LearningSession(root=tmp_path, backend=backend) as s:
        for _ in range(2):
            assert s.calibrate().channels and s.translation is None
            assert s._translation_generation is None
        assert s.calibrate().channels and s.translation and backend.calls == 3
        record = s.translation
        assert s.calibrate().channels and backend.calls == 3
    with LearningSession(root=tmp_path, backend=backend) as restart:
        assert restart.simulate(SPEC).sim_report
        assert restart.translation == record and backend.calls == 3
        # A duplicate packet fails holdout improvement and leaves generation 1 intact.
        def shifted(rows):
            return tuple(replace(row, duration_us=row.duration_us*1.04,
                                 raw_us=tuple(v*1.04 for v in row.raw_us)) for row in rows)
        backend.packet = replace(backend.packet, training=shifted(backend.packet.training),
                                 validation=shifted(backend.packet.validation))
        assert restart.calibrate(refresh=True).channels and restart._generation == 2
        assert backend.calls == 4 and restart.translation != record
        assert stock_digest(identity.profile) == stock


@pytest.mark.parametrize("damage", ["expiry", "checksum", "namespace", "generation", "regime",
                                    "fit_digest", "evidence", "coverage", "bare", "malformed"])
def test_sidecar_refresh_preserves_physical(tmp_path, damage):
    backend = RetryBackend()
    with LearningSession(root=tmp_path, backend=backend) as s:
        assert s.calibrate().channels
        root = tmp_path / s.translation.key_digest
        physical = root / "physical.v2.json"
        before = physical.read_bytes()
        path = root / "translation.v1.json"
        obj = json.loads(path.read_text())
        obj.pop("payload_sha256")
        if damage == "expiry":
            obj.update(created_ns=1, expires_ns=2)
        elif damage == "namespace":
            obj["key_digest"] = obj["record"]["key_digest"] = "wrong"
        elif damage == "generation":
            obj["physical_generation"] += 1
        elif damage == "regime":
            obj["physical_regime"] = "wrong"
        elif damage == "fit_digest":
            obj["physical_fit_digest"] = "wrong"
        elif damage == "evidence":
            obj["evidence_digest"] = "wrong"
        elif damage == "coverage":
            obj["record"] = rc.TranslationHierarchy(key_digest=s.translation.key_digest,
                source="fixture", engine="cuda", evidence_digest=s.translation.evidence_digest).to_dict()
        obj["payload_sha256"] = "broken" if damage == "checksum" else rc.digest_json(obj)
        path.write_text("{" if damage == "malformed" else rc.canonical_json(
            obj["record"] if damage == "bare" else obj))
        assert s.acquire_physical(cache_only=True).channels and s.translation is None
        cold = SidecarTranslationProbeProvider(root)
        assert cold.probe_translation(root.name, deadline_ns=time.monotonic_ns()+10**9, cache_only=True) is None
        assert backend.calls == 1 and s.calibrate().channels and s.translation
        assert backend.calls == 2 and physical.read_bytes() == before
        assert cold.probe_translation(root.name, deadline_ns=time.monotonic_ns()+10**9,
                                      cache_only=True) == s.translation
        if damage == "expiry":
            assert json.loads(path.read_text())["generation"] == 2


def test_provider_can_appear_late(tmp_path, monkeypatch):
    from selkie.backends.cuda_cute import learn
    with LearningSession(root=tmp_path, backend=Provider()) as s:
        assert s.calibrate().channels and s.translation is None
        monkeypatch.setattr(learn, "discover_translation_provider", RetryBackend)
        assert s.calibrate().channels and s.translation


def test_measured_probe_fields_are_scoped_to_the_fit(monkeypatch):
    # Supply paired windows at equal bandwidth with a known 50% recovery.
    def measure(scratch, size, page, remaining, out):
        data = out._obj
        for row in data.spaced:
            row[:] = [0, 0, 2, 2, 2, 2, 2, 10]
        data.mlp[:] = [10, 10, 20, 40]
        for sample in data.samples:
            sample.solo = 10
            for window, ns in ((sample.normal, 30), (sample.hinted, 20)):
                for i in range(5):
                    window.times[i] = i * ns * 8192
                    window.chunks[i] = i * ns
        return True

    monkeypatch.setattr(probes, "build_native_probe", lambda: SimpleNamespace(w69b_probe=measure))
    monkeypatch.setattr(probes, "_geometry", lambda lib: ({}, ()))
    monkeypatch.setattr(probes.platform, "machine", lambda: "aarch64")
    page = os.sysconf("SC_PAGE_SIZE")
    fits = {("matched", "ldnp", page, 2048 * page, 4 << 20): .75}
    provider = SidecarTranslationProbeProvider().prepare(pressure_fits=fits)
    for key, expected in (("matched", .75), ("other", None)):
        h = provider.probe_translation(key, deadline_ns=time.monotonic_ns()+10**9, cache_only=False)
        knee, = h.walker_knees
        assert knee.service_ns == h.walk_miss_ns == 20
        assert knee.capacity_walks_per_ns == pytest.approx(.1)
        assert h.stream_protection[0].recovery_raw == .5
        assert h.stream_protection[0].eta_nt == expected


@pytest.mark.parametrize("axis,stride,span,lanes,mode,guard", [
    ("mlp", 4096, 65536, 1, "solo", False), ("threads", 4096, 65536, 1, "solo", True),
    ("threads", 128, 65536, 1, "solo", False), ("threads", 4096, 32768, 1, "solo", False),
    ("threads", 4096, 65536, 2, "solo", False), ("threads", 4096, 65536, 1, "normal", False)])
def test_same_missing_data_and_cliff(axis, stride, span, lanes, mode, guard):
    knee = detect_walker_knee((1, 2, 4), (9., 10., 99.), axis="threads", stride_bytes=4096, span_bytes=65536)
    h = rc.TranslationHierarchy(key_digest="cpu", engine="cpu", page_bytes=4096, walker_knees=(knee,))
    d = TranslationDemand(4096, span//4096, 1024, concurrency=4, axis=axis, active_lanes=lanes,
                          stride_bytes=stride, span_bytes=span, mode=mode)
    a = rep.price_coupled_epoch(translation=h, axis=axis, m_flight=4, active_lanes=lanes, mode=mode,
                               streams=(rep.EpochStream(span, stride_bytes=stride, accesses=1024),))
    b = price_translation(h, (d,), cache_bytes=0, cache_gbs=10, dram_read_gbs=10, dram_write_gbs=10)
    assert a.cliff_guard is b.cliff_violation is guard
    unknown = price_translation(replace(h, page_bytes=None), (d,), cache_bytes=0,
                                cache_gbs=10, dram_read_gbs=10, dram_write_gbs=10)
    assert not unknown.cliff_violation
    assert a.tlb_us == b.dependent_ns == a.pte_bytes == b.pte_bytes == 0
    assert a.pages == b.walks == span//4096
    assert _walker_reference([[0., 10.]]*3, [32]) == (None, None)
    assert _walker_reference([[0., 10.]]*3, [32, 1024]) == (.5, 20.)
    # Two matching streams at concurrency 2 against safe_max_level=2 must
    # aggregate to 4 > 2 identically in both pricing models.
    if (axis, stride, span, lanes, mode) == ("threads", 4096, 65536, 1, "solo"):
        d2 = replace(d, concurrency=2)
        s2 = rep.EpochStream(span, stride_bytes=stride, accesses=1024)
        a2 = rep.price_coupled_epoch(translation=h, axis=axis, m_flight=2, active_lanes=lanes, mode=mode,
                                     streams=(s2, s2))
        b2 = price_translation(h, (d2, d2), cache_bytes=0, cache_gbs=10, dram_read_gbs=10, dram_write_gbs=10)
        assert a2.cliff_guard is True and b2.cliff_violation is True


def _measured(engine="cuda"):
    cell = replace(STREAM, stride_bytes=4096, span_bytes=72 << 20, stream_bytes=72 << 20,
                   hint="cs" if engine == "cuda" else "ldnp", backend=engine)
    return replace(HIER, engine=engine, l2_bytes=16 << 20, va_preserves_superpage=False,
                   supports_cuda_cs=engine == "cuda", supports_arm_ldnp=engine == "cpu",
                   stream_protection=(cell,))


def test_complete_cost_and_engine_safety():
    query = hw_solver.WorkloadQuery(M=1, allowed_dtypes=("fp32",))
    h = _measured()
    opts = dict(working_set_bytes=8 << 20, use_coupled_pricing=True)
    stock = hw_solver.solve_hardware_plan(B300, query, **opts)
    for bad in (_measured("cpu"), replace(h, stream_protection=()),
                replace(h, stream_protection=(replace(h.stream_protection[0], eta_nt=None),))):
        assert hw_solver.solve_hardware_plan(B300, query, translation=bad, **opts) == stock
    plan = hw_solver.solve_hardware_plan(B300, query, translation=h, min_margin_us=.1, **opts)
    delta = stock.estimated_op_us - plan.estimated_op_us
    assert .1 <= delta <= (8 << 20) / (1000 * B300.knowledge.memory.main_level().read_gbs) + 1e-9
    assert plan.cache_policy == "stream_cs_nt"
    assert dict(plan.rationale)["coupled_savings_us"] == pytest.approx(delta)
    # Must never fabricate 4us savings from an 8 MiB working set on B300.
    assert hw_solver.solve_hardware_plan(B300, query, translation=h, min_margin_us=4.0, **opts) == stock
    for guard in (dict(min_margin_us=delta+.01), dict(uncertainty_us=delta)):
        assert hw_solver.solve_hardware_plan(B300, query, translation=h, **guard, **opts) == stock


def _loop(profile, *, writer=True):
    binding = ir.BufferBinding(0, ir.TEMP if writer else ir.WEIGHT, 0, ir.WRITE if writer else ir.READ)
    phase = ir._build(ir._epoch(0, ir._launch("step", binding)), profile=profile)
    base = cuda.build_cuda_graph_plan(phase, arch=profile.schedule_arch, profile=profile)
    ops = (rc.TapeOp(rc.TapeOpcode.RUN), rc.TapeOp(rc.TapeOpcode.BRANCH_BACK, limit=4),
           rc.TapeOp(rc.TapeOpcode.HALT))
    loop = tape.LoopPlan(rc.pack_flat_tape(ops), 3, (phase,), 0, 1, 4, ir.RING, ir.TEMP, ir.STATE,
                         base.plan_digest, step_outcome_producer="step")
    node = base.nodes[1]
    bindings = {"step": cuda.CudaKernelBinding(
        node.grid, node.threads, 0, lambda _, ptr: (1, [ptr(ir.TEMP)]), lambda *_: True,
        resource_plan_digest=base.plan_digest, step_outcome_arg=0)}
    return loop, bindings


@pytest.mark.parametrize("sku,minimum", [("l4_sm89", 4), ("h100_sm90", 4),
                                         ("b300_sm100", 8), ("b300_sm103", 9)])
@pytest.mark.parametrize("version,minor", [("fixture", -1), ("535.54.03", -1), ("12.3", 3), ("12040", 4),
                                           ("CUDA-12.4", 4), ("12.8", 8), ("12.9", 9), ("12.9.1", 9), ((12, 9), 9)])
def test_conditional_graph_matrix(sku, minimum, version, minor, monkeypatch):
    p = nvidia_profile_from_table(sku)
    override = None
    if isinstance(version, str):
        p = replace(p, key=replace(p.key, driver=version))
    else:
        override = version
    arch = p.schedule_arch
    expected = minor >= minimum
    assert graph_runtime_supported(p.knowledge, version, arch=arch) is expected
    assert cuda_conditional_graph_supported(p, driver_cuda_version=override) is expected
    base = learn_verify.VerificationOutcome(True, 0, True, 0., 2., 1., 50., None, (), True, ())
    monkeypatch.setattr(learn_verify.counter_guided, "verify_and_accept_rewrite", lambda *a, **kw: base)
    digest = rc.digest_json(sku)
    outcome = learn_verify.verify_learning_rewrite(None, None, None, p, proof=_proof(digest),
        expected_comparison_digest=digest, expected_context_digest=digest, checkpoint_digest=digest,
        dvfs_ok=True, control_carrier=rc.ControlCarrier.COND_GRAPH, driver_cuda_version=override)
    assert ("conditional_graph_unavailable" not in outcome.rejection_reasons) is expected
    assert cuda.supports_cuda_conditional_graph(arch, p, override) is expected
    cond = replace(BASE, is_canonical_baseline=False, control_carrier=rc.ControlCarrier.COND_GRAPH)
    plans = _solve(p, choices=(BASE, cond), driver_cuda_version=override)
    assert bool(plans[0].representation.selected_index) is expected
    loop, bindings = _loop(p)
    args = dict(arch=arch, profile=p, kernel_bindings=bindings, cuda_version=override)
    assert serve_adapter.build_opt_in_loop(loop, **args) is None
    assert (serve_adapter.build_opt_in_loop(loop, enabled=True, **args) is not None) is expected
    disabled = replace_profile_consistent(p, has_graph=False)
    assert not cuda.supports_cuda_conditional_graph(arch, disabled, (13, 0))
    assert serve_adapter.build_opt_in_loop(loop, enabled=True, **(args | {"profile": disabled})) is None


@pytest.mark.parametrize("m,n,k,split", [(16, 8192, 4096, 1), (16, 2048, 4096, 4),
                                         (64, 2048, 8192, 8), (128, 4096, 4096, 1)])
def test_q4_dense_native_arrays(m, n, k, split):
    q = real.build_q4_launch("decode.0.o" if split > 1 else "prefill.0.o", "q4_g64_mfma_gemm", m, n, k,
                             variant=2, model_dim=n, bindings_digest="weights")
    inventory = rep.enumerate_q4_launches(m=m, n=n, k=k, bindings_digest="weights")
    candidate = next(a for a in inventory if a.tile_hint == q.tile_hint and a.split_k == split)
    assert candidate == q and candidate.cache_key() == q.cache_key()
    assert q.workspace_bytes == (4*m*n*split if split > 1 else 0)
    if m == 16:
        assert q.bk == 256
    ptrs = [128, 256, 384, None, 512, None]
    dims = [m, n, k, 2, 1, 0, q.tile_hint if split > 1 else 0]
    if split > 1:
        ptrs.append(640)
        dims.append(split)
    hip.validate_q4_arguments(q, ptrs, dims, workspace_bytes=q.workspace_bytes)
    for i in (0, 1, 2, 3, 6, len(dims)-1):
        bad = dims.copy()
        bad[i] += 1
        with pytest.raises(ValueError):
            hip.validate_q4_arguments(q, ptrs, bad, workspace_bytes=q.workspace_bytes)


def test_q4_grouped_native_dispatch():
    weights = _one_layer_q4(2)
    weights.shape = replace(weights.shape, experts=128, top=8)
    weights.layers[0]["router"] = 128
    calls = []
    session = real.Session(SimpleNamespace(launch=lambda *args: calls.append(args)), int, weights, 64, 16)
    session.forward(False)
    q = session.q4_launches["decode.0.gate"]
    c = weights.shape
    launches = rep.enumerate_q4_launches(m=64*8, n=c.f, k=c.d, expert_count=128,
                                         bindings_digest=rc.q4_binding_digest("decode.0.gate", variant=2, top=8))
    candidate, = [a for a in launches if a.grouped]
    assert candidate == q and candidate.cache_key() == q.cache_key()
    assert candidate.bk == 256
    assert candidate.workspace_bytes == 5696 and session.moe_work_bytes >= 5696
    (_, ptrs, dims, *_), = [call for call in calls if call[0] == "moe_bf16_grouped"]
    assert dims == [64, 128, 8, c.d, c.f, 2, session.moe_work_bytes]
    assert ptrs[-1] == session.moe_work
    with pytest.raises(ValueError):
        hip.validate_q4_arguments(q, ptrs, dims, workspace_bytes=5695)
    with pytest.raises(ValueError):
        hip.validate_q4_arguments(q, ptrs, [64, 128, 7, *dims[3:]], workspace_bytes=session.moe_work_bytes)
    # Different (batch, top) with identical route count (128*4 == 64*8 == 512) must fail.
    with pytest.raises(ValueError):
        hip.validate_q4_arguments(q, ptrs, [128, 128, 4, *dims[3:]], workspace_bytes=session.moe_work_bytes,
                                  op="decode.0.gate", variant=2, top=8)


def test_live_gather_admission(live):
    h = live.translation
    ids = np.arange(64, dtype=np.uint32) % 4
    size = 48 + 76 * len(ids)
    opts = dict(source_blocks=4, expected_reuse=160, translation=h)
    x = np.ones((64, 32), np.float32)
    pool = np.arange(128, dtype=np.float32).reshape(4, 32)
    arm = platform.machine() in ("arm64", "aarch64")
    with cpu58_ops.compile_gather_reduce(ids, **opts, require_jit=arm) as plan:
        assert plan.spec.l1i_bytes == h.l1i_bytes
        if arm:
            assert plan.using_jit and plan.emitted_bytes == size
            rep.verify_sj_gather(plan.spec, expected_reuse_tokens=160)
        assert plan.run(x, pool)[0] == 16*pool.sum()
    spec = rc.SjGatherPlanSpec("op", "pattern", size, 160)
    for layers in (1, 3):
        limit = 2*size*layers
        rep.verify_sj_gather(spec, l1i_bytes=limit, cyclic_layers=layers, expected_reuse_tokens=160)
        with pytest.raises(ValueError):
            rep.verify_sj_gather(spec, l1i_bytes=limit-1, cyclic_layers=layers, expected_reuse_tokens=160)
        for budget in (limit, limit-1):
            with cpu58_ops.compile_gather_reduce(ids, **opts, l1i_bytes=budget, cyclic_layers=layers) as plan:
                assert plan.using_jit == (arm and budget == limit)
    for bad in (dict(min_reuse_tokens=159), dict(block_bytes=64), dict(max_code_bytes=size+1)):
        with pytest.raises(ValueError):
            rep.verify_sj_gather(replace(spec, **bad), l1i_bytes=2*size, expected_reuse_tokens=160)
    with pytest.raises(ValueError):
        cpu58_ops.compile_gather_reduce(ids, **opts, min_reuse_tokens=159)
    for bad in (dict(translation=replace(h, l1i_bytes=None)), dict(expected_reuse=159), dict(block_floats=16)):
        with cpu58_ops.compile_gather_reduce(ids, **(opts | bad)) as plan:
            assert not plan.using_jit and plan.emitted_bytes == 0


@pytest.mark.parametrize("backend,resolved", [("cuda_cute", "stream_cs"), ("cpu_sme", "stream_nt")])
def test_stream_policy_binding_and_numerics(backend, resolved, monkeypatch):
    query = hw_solver.WorkloadQuery(M=1, allowed_dtypes=("fp32",))
    if backend == "cuda_cute":
        target, h = B300, _measured()
    else:
        # Exercise a memory-bound CPU projection with matched LDNP evidence.
        target = replace_profile_consistent(cpu.CpuLearningBackend().identity().profile,
                                            dram_read_gbs=13.0, alu_f32_tops=1., cache_gbs=1000.)
        assert target.knowledge.memory.main_level().read_gbs == 13.0
        h = _measured("cpu")
    solver = hw_solver.solve_hardware_plan(target, query, working_set_bytes=8 << 20,
                                           use_coupled_pricing=True, translation=h)
    assert solver.cache_policy == rc.CachePolicy.STREAM_CS_NT
    choice = replace(BASE, cache_policy=rc.CachePolicy(solver.cache_policy), is_canonical_baseline=False)
    plan = replace(_solve()[0].representation, choices=(BASE, choice), backend=backend, selected_index=1)
    phase = ir._build(ir._epoch(0, ir._launch("read", ir.BufferBinding(0, ir.WEIGHT, 0, ir.READ))))
    ops = (rc.TapeOp(rc.TapeOpcode.RUN), rc.TapeOp(rc.TapeOpcode.HALT))
    loop = tape.LoopPlan(rc.pack_flat_tape(ops), 2, (phase,), -1, -1, 1, ir.RING, ir.TEMP, ir.STATE,
                         plan.regime.bindings_digest)
    device = tape.lower_schedule_tape(loop, representation=plan)
    default = tape.lower_schedule_tape(loop, representation=replace(plan, selected_index=0))
    assert device.cache_policy == resolved and device.plan_digest != default.plan_digest
    bound, = device.plan.phases
    verify_execution_plan(bound)
    assert bound == with_cache_policy(phase, solver.cache_policy, backend=backend)
    assert bound.kernel_cache_key("read") != phase.kernel_cache_key("read")
    assert bound.with_epochs(bound.epochs).cache_policy == resolved
    from selkie.lower.scratch_arena import ScratchArenaPlanner
    from selkie.lower.execution_plan import BufferSlot, StorageClass
    s_slots = (*bound.slots, BufferSlot(len(bound.slots), "tmp_a", StorageClass.SCRATCH_TEMP, 256, align=128),
               BufferSlot(len(bound.slots)+1, "tmp_b", StorageClass.SCRATCH_TEMP, 256, align=128))
    s_a, s_b, kid = len(bound.slots), len(bound.slots) + 1, bound.kernels[0].kernel_id
    s_plan = ir.build_execution_plan(
        bound.bucket_m, s_slots,
        (ir._epoch(0, replace(ir._launch("w0", ir.BufferBinding(0, s_a, 0, ir.WRITE)), kernel_id=kid)),
         ir._epoch(1, replace(ir._launch("r0", ir.BufferBinding(0, s_a, 0, ir.READ)), kernel_id=kid)),
         ir._epoch(2, replace(ir._launch("w1", ir.BufferBinding(0, s_b, 0, ir.WRITE)), kernel_id=kid)),
         ir._epoch(3, replace(ir._launch("r1", ir.BufferBinding(0, s_b, 0, ir.READ)), kernel_id=kid))),
        bound.kernels, rcb_slot=bound.rcb_slot, out_slot=bound.out_slot,
        cache_policy=resolved)
    compacted = ScratchArenaPlanner.plan(s_plan, max_extra_barriers=1)
    assert compacted.applied and compacted.plan.cache_policy == resolved
    assert compacted.plan.kernel_cache_key(kid) == s_plan.kernel_cache_key(kid)
    with pytest.raises(ValueError):
        rc.resolve_cache_policy(resolved, "cpu" if backend == "cuda_cute" else "cuda")
    if backend == "cpu_sme":
        for offset in (0, 1):
            src = np.arange(257, dtype=np.uint8)[offset:]
            assert np.array_equal(build_ext.w69b_stream_copy(src, stream_policy=solver.cache_policy), src)
            assert np.array_equal(build_ext.w69b_stream_copy(src, stream_policy=bound.cache_policy), src)
    else:
        source = pure_decode.source(True, cache_policy=solver.cache_policy)
        assert source == pure_decode.source(True, cache_policy=resolved)
        assert "load_streaming(keys+src)" in source and ".nc." not in source
        node = cuda.build_cuda_graph_plan(bound, arch="sm100", profile=target).nodes[1]
        binding = cuda.CudaKernelBinding(node.grid, node.threads, 0, lambda *_: None, lambda *_: True,
                                         cache_policy=resolved, kernel_cache_key=bound.kernel_cache_key("read"))
        cuda.validate_kernel_binding_geometry(node, binding)
        with pytest.raises(ValueError):
            cuda.validate_kernel_binding_geometry(node, replace(binding, cache_policy="default"))
        # Solver-selected streaming WHILE plan must carry updated binding_digest into CUDA loop build.
        p128 = replace(target, key=replace(target.key, driver="12080"))
        wloop, wbind = _loop(p128)
        wchoice = replace(BASE, control_carrier=rc.ControlCarrier.COND_GRAPH,
                          cache_policy=rc.CachePolicy(solver.cache_policy), is_canonical_baseline=False)
        wrep = replace(_solve(p128, choices=(BASE, wchoice))[0].representation,
                       choices=(BASE, wchoice), backend="cuda_cute", selected_index=1)
        wloop = replace(wloop, binding_digest=wrep.regime.bindings_digest)
        wdev = tape.lower_schedule_tape(wloop, profile=p128, representation=wrep)
        wphase, = wdev.plan.phases
        wcompiled = cuda.build_cuda_graph_plan(wphase, arch="sm100", profile=p128)
        wnode = wcompiled.nodes[1]
        wbind = {"step": replace(wbind["step"], resource_plan_digest=wcompiled.plan_digest,
                                 cache_policy=resolved, kernel_cache_key=wphase.kernel_cache_key("step"))}
        wgraph = cuda.build_cuda_loop_plan(wdev.plan, arch="sm100", profile=p128, kernel_bindings=wbind)
        assert wgraph.nodes[1].cache_policy == resolved and wgraph.nodes[1].kernel_cache_key == wnode.kernel_cache_key
        copies = []
        monkeypatch.setattr(pure_prefix, "_check", lambda *args: copies.append(args))
        driver = SimpleNamespace(lib=SimpleNamespace(cuMemcpyDtoDAsync_v2=1), stream=0)
        pure_prefix._copy(driver, 33, 64, 16, cache_policy=solver.cache_policy)
        assert len(copies) == 1


@pytest.mark.parametrize("change", [dict(control_carrier=rc.ControlCarrier.COOP_TAPE),
                                    dict(grid_ctas=2), dict(cta_threads=32), dict(tape_bytes=64),
                                    dict(tape_bytes=4160)])
def test_feasibility_matches_device_lowering(change):
    candidate = replace(TAPE, **change)
    result, = _solve(choices=(BASE, candidate), max_coop_ctas=8)
    assert result.representation.selected_index == 0
    invalid = replace(result.representation, selected_index=1)
    with pytest.raises(ValueError):
        tape.lower_schedule_tape(replace(tape.f1b_plan(4), binding_digest=invalid.regime.bindings_digest),
                                 representation=invalid)


def test_while_producer_and_wipe():
    p = replace(B300, key=replace(B300.key, driver="12080"))
    loop, bindings = _loop(p)
    opts = dict(arch=p.schedule_arch, profile=p, context_left=1, output_left=1)
    for invalid in (replace(loop, step_outcome_producer=None), _loop(p, writer=False)[0]):
        with pytest.raises(ValueError, match="StepOutcome"):
            tape.lower_schedule_tape(invalid, profile=p, representation=rc.ControlCarrier.COND_GRAPH)
        with pytest.raises(ValueError, match="StepOutcome"):
            cuda.build_cuda_loop_plan(invalid, kernel_bindings=bindings, **opts)
    bad = {"step": replace(bindings["step"], step_outcome_arg=None)}
    with pytest.raises(ValueError, match="StepOutcome"):
        cuda.build_cuda_loop_plan(loop, kernel_bindings=bad, **opts)
    graph = cuda.build_cuda_loop_plan(loop, kernel_bindings=bindings, **opts)
    buffers = {slot: np.full(size, 255, np.uint8) for slot, _, size in graph.wipe_spans}
    assert {loop.control_slot, loop.journal_slot, loop.result_slot} <= buffers.keys()
    session = cuda.CudaGraphSession(graph, driver=cuda.MockCudaGraphDriver(),
                                    episode_buffers=buffers, kernel_bindings=bindings)
    with pytest.raises(ValueError, match="mock CUDA"):
        session.open_episode()
    assert all(not data.any() for data in buffers.values())


def test_native_while_latch_on_cpu(tmp_path):
    # Compile the actual graph.cu preheader/latch with only CUDA builtins stubbed.
    source = cuda.graph_cuda_source()
    structs = source[source.index("struct LoopState"):source.index("struct alignas(16) TapeOp")]
    control = source[source.index('extern "C" __global__ void selkie_loop_control'):
                     source.index("// The compact classifier")]
    code = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#define __global__
struct { unsigned x; } blockIdx{}, threadIdx{};
using cudaGraphConditionalHandle = unsigned*;
void cudaGraphSetConditional(unsigned *flag, unsigned value) { *flag=value; }
""" + structs + control + r"""
int main() {
    LoopState state{}, result{};
    LoopConfig config{4, 4, 1, 1};
    unsigned journal[8]{}, seed[16]{}, again=99;
    seed[6]=seed[7]=1; seed[14]=16;
    auto call = [&](unsigned reset, unsigned c=0, unsigned e=0, unsigned done=0, unsigned status=0) {
        journal[0]=c; journal[1]=e; journal[2]=done; journal[3]=status;
        selkie_loop_control(&again, seed, &state, config, reset, journal, 8, &result);
        for (auto word : journal) assert(!word);
        assert(result.done == !again && state.done == result.done);
    };
    for (int replay=0; replay<3; ++replay) {
        journal[7]=87;
        call(1, 4, 4, 1, 55);
        assert(again && !result.iter && !result.committed && !result.emitted && !result.status);
        call(0, 1, 1);
        assert(!again && result.iter==1 && result.committed==1 && result.emitted==1 && !result.status);
    }
    for (int i=0;i<3;++i) {
        config={4, unsigned(i!=0), unsigned(i!=1), unsigned(i!=2)};
        call(1);
        assert(!again && !result.status && !result.iter);
    }
    config={4,4,3,3};
    for (int i=0;i<5;++i) {
        call(1); call(0, 1, 1); assert(again);
        if (i==0) call(0);
        if (i==1) call(0, 3, 1, 1);
        if (i==2) call(0, 1, 3);
        if (i==3) call(0, UINT32_MAX, UINT32_MAX);
        if (i==4) call(0, 2, 2, 0, 55);
        assert(!again && result.status && result.iter==1 && result.committed==1 && result.emitted==1);
    }
    call(1); call(0,0,0,1);
    assert(!again && !result.status && result.iter==1);
    seed[0]=15;
    call(1); call(0,2,1);
    assert(!again && result.status && !result.committed && !result.emitted);
    seed[0]=16;
    call(1); assert(!again && !result.iter);
}
"""
    exe = tmp_path / "latch"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-x", "c++", "-", "-o", exe],
                   input=code, text=True, check=True)
    subprocess.run([exe], check=True)


def test_serving_defaults_and_metal_commit_order():
    assert pure_decode.source(True) == pure_decode.source(True, cache_policy="default")
    assert pure_prefix.streaming_kv_copy_source(True) == pure_prefix.streaming_kv_copy_source(
        True, cache_policy="default")
    called = []
    hip_loop = hip.capture_guarded_loop(SimpleNamespace(capture=lambda fn: fn()),
                                        lambda: called.append(1), lambda: called.append(2), k=4)
    assert not hip_loop.guarded and called == [1]
    assert real.build_q4_launch("decode.0.o", "q4_g64_mfma_gemm", 64, 2048, 4096,
                                    variant=2, model_dim=2048, experts=128).split_k == 1
    with cpu58_ops.compile_gather_reduce([0], source_blocks=1, expected_reuse=160) as plan:
        assert not plan.using_jit and not plan.production_admitted
    c = metal.Qwen4Config.tiny()
    stock = metal.build_qwen4_execution_plans(c)
    explicit = metal.build_qwen4_execution_plans(c, guarded_burst=False)
    assert "loop_body" not in stock.named_plans
    assert {k: tuple(p.plan_digest for p in v) for k, v in stock.named_plans.items()} == {
        k: tuple(p.plan_digest for p in v) for k, v in explicit.named_plans.items()}
    burst = metal.build_qwen4_execution_plans(c, guarded_burst=True)
    ops = [op.op_id for e in burst.named_plans["target_vacr"][0].epochs for op in e.ops]
    order = [next(i for i, name in enumerate(ops) if name.startswith(prefix))
             for prefix in ("q4_accept_resolve", "q4_misc_commit", "q4_fifo_commit", "q4_mtp_input")]
    assert order == sorted(order)
    path, emitted, fifo = metal.accept_fifo_reference([1, 2, 3, 4], [2, 3, 4, 5], capacity=3,
                                                       vocab=10, eos_ids=(3,))
    assert path == (0, 1) and emitted == fifo.ids == (2, 3)
