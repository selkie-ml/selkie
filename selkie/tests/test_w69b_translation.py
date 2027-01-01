"""Wave 69B CPU-only evidence, scheduling, lowering, and ownership checks."""
from contextlib import closing, contextmanager
import copy
import ctypes as ct
from dataclasses import replace
from hashlib import sha256
import os
import platform
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends import w69b_translation as probe
from selkie.backends.cpu_sme import build_ext as cpu, probe_driver
from selkie.backends.cuda_cute import pure_decode, pure_prefix, tcgen05_w4a16
from selkie.backends.metal4 import superpage_arena as arena
from selkie.hw_knowledge import reference_hw_knowledge
from selkie.representation_contracts import (
    ContractValidationError, TranslationHierarchy, TranslationProbeProvider, canonical_json,
    digest_json, strict_loads_json, validate_translation_hierarchy,
)
from selkie.runtime import whole_chip_conc as conc
from selkie.runtime.w69b_translation_model import (
    TranslationDemand, detect_walker_knee, price_translation, stream_protection,
)


def test_linux_cache(tmp_path, monkeypatch):
    parse = probe_driver.parse_linux_cache_sysfs
    assert parse(tmp_path) == {}
    for i, (level, kind, size) in enumerate(((1, "Instruction", "192K"), (1, "Data", "128K"),
                                             (2, "Unified", "16M"), (3, "Unified", "1G"),
                                             (4, "Unified", None), (5, "Data", "?"))):
        p = tmp_path / f"index{i}"
        p.mkdir()
        for name, data in (("level", level), ("type", kind), ("size", size),
                           ("coherency_line_size", 128)):
            if data is not None:
                (p / name).write_text(str(data))
    detail = parse(tmp_path)
    assert detail == dict(l1i_bytes=192 << 10, l1d_bytes=128 << 10, l2_bytes=16 << 20,
                          l3_bytes=1 << 30, line_bytes=128)
    monkeypatch.setattr(probe_driver, "cache_geometry_detailed", lambda: detail)
    assert probe_driver.cache_geometry() == {1: 128 << 10, 2: 16 << 20, 3: 1 << 30}


def test_darwin_cache():
    parse = probe_driver.parse_darwin_cache_sysctl
    values = {"hw.l1icachesize": 192, "hw.perflevel0.l1dcachesize": 128,
              "hw.l2cachesize": 256, "hw.l3cachesize": 512, "hw.cachelinesize": 64}
    assert parse(values.__getitem__) == dict(l1i_bytes=192, l1d_bytes=128, l2_bytes=256,
                                             l3_bytes=512, line_bytes=64)
    values["hw.perflevel0.l1icachesize"] = 224
    assert parse(values.get)["l1i_bytes"] == 224
    assert parse({"hw.l1dcachesize": 128}.get) == {"l1d_bytes": 128}


def test_live_provider(tmp_path, monkeypatch):
    p = probe.SidecarTranslationProbeProvider(tmp_path)
    assert isinstance(p, TranslationProbeProvider)
    assert p.probe_translation("lod", deadline_ns=time.monotonic_ns()+49_000_000) is None
    p.prepare()
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("compiler inside probe"))
    start = time.monotonic_ns()
    record = p.probe_translation("lod", deadline_ns=start+49_000_000)
    elapsed = (time.monotonic_ns()-start)/1e6
    print(f"live translation probe {elapsed:.3f} ms")
    assert elapsed < 49
    validate_translation_hierarchy(record)
    assert record.os_page_bytes == os.sysconf("SC_PAGE_SIZE")
    if platform.machine() == "aarch64" and sys.platform == "linux":
        assert record.l1i_bytes and record.l1d_bytes and record.l2_bytes
        assert record.stream_protection[0].hint == "ldnp"
    assert record.source == "live" and record.engine == "cpu"
    assert 0 < record.probe_budget_ms <= 49
    assert {k.axis for k in record.walker_knees} == {"mlp", "threads"}
    cell, = record.stream_protection
    assert cell.normal_gbs > 0 and cell.hinted_gbs > 0
    if cell.bw_matched:
        assert abs(cell.normal_gbs-cell.hinted_gbs) <= .10*max(cell.normal_gbs, cell.hinted_gbs)
    assert cell.eta_nt is None  # The fast sweep does not calibrate a pressure curve.
    assert not np.frombuffer(p.backend.scratch, np.uint8).any()
    path = tmp_path / "translation.v1.json"
    saved = path.read_bytes()
    envelope = strict_loads_json(saved.decode())
    assert envelope["generation"] == 1 and envelope["evidence_digest"] == record.evidence_digest
    assert envelope.pop("payload_sha256") == digest_json(envelope)
    cold = probe.SidecarTranslationProbeProvider(tmp_path)
    assert cold.probe_translation("lod", deadline_ns=time.monotonic_ns()+49_000_000,
                                  cache_only=True) == record
    assert p.probe_translation("lod", deadline_ns=0) is None
    assert path.read_bytes() == saved


class FakeBackend:
    now = 1
    calls = 0
    delay = 0

    def ready(self):
        return True

    def measure(self, key_digest, *, deadline_ns):
        assert deadline_ns <= self.now + 49_000_000
        self.calls += 1
        self.now += self.delay
        return TranslationHierarchy(key_digest=key_digest, source="fixture", engine="cpu",
                                    page_bytes=4096, l1i_bytes=65536, l2_bytes=1 << 20,
                                    evidence_digest=digest_json("evidence"))


def test_deadline_and_cache_only(tmp_path):
    fake = FakeBackend()
    p = probe.SidecarTranslationProbeProvider(tmp_path, backend=fake, clock_ns=lambda: fake.now)
    assert p.probe_translation("a", deadline_ns=2) is None
    assert p.probe_translation("a", deadline_ns=10**10, cache_only=True) is None
    assert fake.calls == 0
    fake.delay = 49_000_000
    assert p.probe_translation("a", deadline_ns=10**10) is None
    assert fake.calls == 1 and not list(tmp_path.iterdir())


def test_elapsed_deadline_and_unknown_cannot_replace_evidence(tmp_path, monkeypatch):
    fake = FakeBackend()
    p = probe.SidecarTranslationProbeProvider(tmp_path, backend=fake, clock_ns=lambda: fake.now)
    old = p.probe_translation("a", deadline_ns=10**10)
    path = tmp_path / "translation.v1.json"
    saved = path.read_bytes()
    fake.delay = 50_000_000
    assert p.probe_translation("b", deadline_ns=10**10) is None
    for bad in (replace(old, source="unknown"), replace(old, evidence_digest=""),
                replace(old, probe_budget_ms=50.)):
        monkeypatch.setattr(fake, "measure", lambda key, **kw: replace(bad, key_digest=key))
        assert p.probe_translation("b", deadline_ns=10**10) is None
        assert path.read_bytes() == saved
    assert p.probe_translation("a", deadline_ns=10**10) == old


@pytest.mark.parametrize("bad", ["extra", "duplicate", "nan", "key", "digest", "expiry",
                                  "unknown", "bool_generation", "evidence"])
def test_sealed_sidecar(tmp_path, bad):
    fake = FakeBackend()
    p = probe.SidecarTranslationProbeProvider(tmp_path, backend=fake, clock_ns=lambda: fake.now)
    assert p.probe_translation("a", deadline_ns=10**10)
    path = tmp_path / "translation.v1.json"
    payload = strict_loads_json(path.read_text())
    payload.pop("payload_sha256")
    if bad == "extra":
        payload["extra"] = 0
    if bad == "key":
        payload["record"]["key_digest"] = "b"
    if bad == "expiry":
        payload["created_ns"], payload["expires_ns"] = 1, 2
    if bad == "unknown":
        payload["record"]["source"] = "unknown"
    if bad == "bool_generation":
        payload["generation"] = True
    if bad == "evidence":
        payload["evidence_digest"] = "changed"
    payload["payload_sha256"] = "bad" if bad == "digest" else digest_json(payload)
    raw = canonical_json(payload)
    if bad == "duplicate":
        raw = '{"generation":1,'+raw[1:]
    if bad == "nan":
        raw = raw.replace('"generation":1', '"generation":NaN')
    path.write_text(raw)
    assert p.probe_translation("a", deadline_ns=10**10, cache_only=True) is None
    assert path.read_text() == raw
    if bad == "expiry":
        assert p.probe_translation("a", deadline_ns=10**10)
        assert strict_loads_json(path.read_text())["generation"] == 2


def protection(s=100., n=200., h=100., **changes):
    args = dict(hint="cs", stride_bytes=4096, span_bytes=32 << 20, stream_bytes=1 << 20,
                backend="cuda", overlap_ok=True, normal_gbs=30., hinted_gbs=30.)
    args.update(changes)
    return stream_protection(*([x]*5 if isinstance(x, (float, int)) else x for x in (s,n,h)), **args)


@pytest.mark.parametrize("n,h", [(90, 219.119064), (100.1, 90.281), (105, 100)])
def test_singularities(n, h):
    cell = protection(n=n, h=h)
    assert cell.floor_ns == 5 and cell.recovery_raw is cell.eta_nt is None


def test_robust_floor_and_protection():
    noisy = protection(n=[110, 120, 130, 140, 150])
    assert noisy.floor_ns == pytest.approx(3*1.4826*10)
    assert noisy.eta_nt is None
    assert protection(s=1., n=3.).floor_ns == 2
    assert protection(overlap_ok=False).recovery_raw is None
    assert protection(h=[90, 100, 180, 220, 300]).eta_nt is None
    for changes in (dict(hint="none"), dict(backend="Metal4"), dict(engine="metal"),
                    dict(normal_gbs=0), dict(normal_gbs=29.70, hinted_gbs=62.07)):
        cell = protection(**changes, pressure_fit_eta=.75)
        assert cell.recovery_raw == 1 and cell.eta_nt is None
        if "normal_gbs" in changes:
            assert not cell.bw_matched
    assert protection(n=267.87, h=99.64, hinted_gbs=27, pressure_fit_eta=1.).eta_nt == 1
    assert protection(n=383., h=100.5).recovery_raw == pytest.approx(282.5/283)


def test_walker_receipts():
    levels = (1, 4, 16, 29)
    k = detect_walker_knee(levels, [100]*4, axis="warps", active_lanes=32,
                           stride_bytes=4096, span_bytes=32 << 20, miss_frac_ref=1.)
    assert k.censored and k.knee == 29 and k.capacity_walks_per_ns is None
    k = cliff()
    assert k.cliff_detected and (k.cliff_level, k.safe_max_level) == (16, 8)
    k.to_dict()
    args = dict(axis="warps", active_lanes=32, stride_bytes=4096, span_bytes=1 << 20)
    times = [100, 100, 400, 725]
    k = detect_walker_knee(levels, times, **args)
    assert not k.censored and k.knee == 4 and k.capacity_walks_per_ns is None
    assert detect_walker_knee(levels, times, miss_frac_ref=.5,
                              **args).capacity_walks_per_ns == .64


def cliff():
    return detect_walker_knee((1, 2, 4, 8, 16), (32., 32., 32., 8000/244.92, 16000/108.27),
                              axis="blocks", mode="normal", stride_bytes=2 << 20, span_bytes=1 << 30)


H = TranslationHierarchy(key_digest="fixture", source="fixture", engine="cuda", page_bytes=4096,
                         tlb_l1_entries=8, tlb_l2_entries=32, walk_hit_ns=5., walk_miss_ns=50.,
                         l1i_bytes=192 << 10, l1d_bytes=128 << 10, ifetch_shares_cache=True,
                         pte_shares_cache=True, cache_domain="outer", walker_domain="walk",
                         supports_cuda_cs=True)
D = TranslationDemand(4096, 64, 256, concurrency=8, stride_bytes=4096, span_bytes=1 << 20)


def price(d=D, h=H, **kw):
    args = dict(cache_bytes=1 << 20, cache_gbs=100., dram_read_gbs=20., dram_write_gbs=10.)
    args.update(kw)
    return price_translation(h, (d,) if isinstance(d, TranslationDemand) else d, **args)


def test_page_union_compulsory_and_pte():
    a = replace(D, page_runs=((0, 4), (2, 3)), mapping_id="a", page_references=10)
    b = replace(a, page_runs=((3, 4), (512, 1)))
    c = price((a,b), pt_levels=2, pte_cache_access_frac=(1., .5))
    assert c.unique_pages == c.walks == 8 and c.pte_bytes == 160
    assert price((a,replace(b, mapping_id="b"))).unique_pages == 10
    assert price((a,replace(a, page_bytes=2 << 20))).unique_pages == 10
    assert price(a).pte_bytes < price(replace(a, page_runs=((0,1),(512,1)))).pte_bytes
    assert price(h=replace(H, pte_shares_cache=None)).pte_bytes == 0
    assert price(h=replace(H, pte_shares_cache=None), pte_bytes=8).pte_bytes == 512
    c = price()
    assert c.tlb_miss_frac == .5 and c.l1_miss_frac == .875
    assert c.walks == 160 and c.l2_tlb_hits == 72
    assert price(replace(D, page_references=512)).memory_ns > c.memory_ns


def test_ifetch_stream_and_directional_service():
    hot = replace(D, sparse_resident_bytes=64 << 10, code_bytes=558 << 10, code_passes=4)
    sparse = replace(hot, sparse_resident_bytes=10 << 20)
    assert price(hot).ifetch_bytes == (558 + 3*(558-192)) << 10
    assert price(hot).cache_hit == 1 > price(sparse).cache_hit
    assert price(sparse).memory_ns > price(hot).memory_ns
    assert price(hot, replace(H, ifetch_shares_cache=False)).ifetch_bytes == 0
    assert price(hot).cache_port_bytes > price(replace(hot, code_bytes=192 << 10)).cache_port_bytes
    stream = replace(D, stream_read_bytes=1 << 20, stream_write_bytes=256, hint="cs", span_bytes=32 << 20)
    h = replace(H, stream_protection=(protection(pressure_fit_eta=1.),), pte_shares_cache=False)
    normal = price(replace(stream, hint="default"), h)
    protected = price(stream, h)
    assert normal.effective_stream_pressure_bytes == (1 << 20)+256
    assert protected.effective_stream_pressure_bytes == 256
    assert normal.dram_bytes == protected.dram_bytes == (1 << 20)+256
    assert normal.walks == protected.walks and protected.walks >= 257
    assert protected.directional_ns == pytest.approx((1 << 20)/20 + 256/10)
    assert price(stream, replace(h, stream_protection=(protection(hinted_gbs=10),))).eta_nt == 0
    assert price(replace(stream, stride_bytes=8192), h).eta_nt == 0


def test_metal_credit_and_va_gate():
    h = replace(H, engine="metal", superpage_bytes=2 << 20, va_preserves_superpage=False,
                stream_protection=(protection(backend="metal4"),))
    validate_translation_hierarchy(h)
    assert price(replace(D, stream_read_bytes=1 << 20, hint="cs"), h).eta_nt == 0
    with pytest.raises(ContractValidationError):
        validate_translation_hierarchy(replace(h, stream_protection=(protection(pressure_fit_eta=1.),)))
    layout = arena.ExpertLayoutDesc("pool", 8192, (("x","uint8",(128,)), ("y","uint8",(128,))))
    cuda = replace(H, superpage_bytes=2 << 20, va_preserves_superpage=True)
    select = arena.select_superpage_arena_for_translation
    receipt = arena.METAL_LIVE_NEGATIVE_RECEIPT
    assert receipt["mod2M"] == 524288
    for target in (h, replace(cuda, va_preserves_superpage=False),
                   replace(cuda, engine="metal"), replace(cuda, superpage_bytes=None), cuda):
        result = select(layout, translation=target, gpu_address=524288, force_enable=True)
        assert not result.supported and not result.enabled
        assert result.eta_nt_credit is None and result.fallback == "independent_16k_buffers"
        if target.superpage_bytes:
            assert result.va_remainder == 524288
    assert select(layout, translation=cuda, gpu_address=4 << 20).supported
    assert arena.plan_superpage_arena(layout, translation=cuda).enabled
    assert not arena.plan_superpage_arena(layout, translation=h, force_enable=True).enabled


def walker():
    return detect_walker_knee((1, 2, 4, 8), (5., 5., 10., 20.), axis="mlp",
                              stride_bytes=4096, span_bytes=1 << 20, service_ns=5., miss_frac_ref=1.)


def test_little_law():
    h = replace(H, walker_knees=(walker(),), pte_shares_cache=False)
    c = price(h=h)
    assert c.walker_capacity == 2 and c.walker_utilization == 4
    assert c.unqueued_ns == c.dependent_ns == 100
    assert c.queue_ns == 300 and c.queue_us == .3 and c.memory_ns == 400
    assert price(replace(D, concurrency=2), h).queue_ns == 0
    assert price(replace(D, axis="threads"), h).walker_capacity is None


def fabric(a, b, **kw):
    gpu = conc.EngineProfile("g", conc.EngineClass.SIMT_GPU, 64, 1000., 1., 1., translation=a,
                             cache_bytes=1 << 20, cache_bw_gbs=100.)
    cpu_engine = replace(gpu, engine_id="c", engine_class=conc.EngineClass.OOO_CPU, translation=b)
    return conc.WholeChipFabric(10., (gpu,cpu_engine), translation_enabled=True, **kw)


A = conc.WorkloadDemand("a", "g", .00064, 0., memory_demand=D)
B = replace(A, name="b", engine_id="c")


def test_walker_domains_headroom_and_fallback():
    h = replace(H, walker_knees=(walker(),), pte_shares_cache=False)
    f = fabric(h, replace(h, engine="cpu"))
    assert conc.predict_n_engine_rates(f, (A,)) == (1.,)
    r = conc.predict_joint_rates(f, A, B)
    assert (r.x, r.y, r.s_walker_a, r.s_cache_a) == (.8, .8, 1.25, 1.)
    separate = fabric(h, replace(h, walker_domain="cpu"))
    assert conc.predict_n_engine_rates(separate, (A,B)) == (1.,1.)
    assert conc.max_bg_units_for_walker_headroom(10., 4., 1., 1.5) == 2
    assert "headroom" in conc.admit_bg_engines(f, A, [B]).reason
    assert conc.admit_bg_engines(separate, A, [B]).bg_admitted == ("c",)
    baseline = conc.predict_joint_rates(replace(f, translation_enabled=False), A, B)
    assert conc.predict_joint_rates(fabric(h,None), A, B) == baseline
    assert conc.predict_joint_rates(f, A, replace(B,memory_demand=None)) == baseline
    hw = reference_hw_knowledge("m5_ultra_80c")
    primary = conc.fabric_from_hardware_knowledge(hw, translation=h).engines[0]
    assert primary.cache_bytes == hw.memory.outer_cache().full_hit_bytes
    assert primary.cache_bw_gbs == hw.memory.outer_cache().read_gbs


def test_shared_cache_traffic_and_port():
    d = replace(D, sparse_resident_bytes=900 << 10)
    a, b = replace(A,memory_demand=d,solo_ms=.1), replace(B,memory_demand=d,solo_ms=.1)
    r = conc.predict_joint_rates(fabric(H, replace(H, walker_domain="cpu")), a, b)
    assert r.s_cache_a > 1 and r.s_walker_a == 1 and r.s_dram_a > 1
    assert conc.predict_joint_rates(fabric(H, replace(H, cache_domain=None)), a, b).x == 1.
    d = replace(D, sparse_resident_bytes=512 << 10)
    a, b = replace(a,memory_demand=d,solo_ms=.005), replace(b,memory_demand=d,solo_ms=.005)
    r = conc.predict_joint_rates(fabric(H,H), a, b)
    assert r.s_cache_a > 1 and r.s_dram_a == 1 and r.x == 1/r.s_cache_a


def test_cliff_admission():
    h = replace(H, walker_knees=(cliff(),))
    d = replace(D, axis="blocks", stride_bytes=2 << 20, span_bytes=1 << 30, mode="normal")
    a, b = replace(A, memory_demand=d), replace(B, memory_demand=d)
    assert price(replace(d, concurrency=9), h).cliff_violation
    assert price(d,h).safe_max_concurrency == 8
    assert price(replace(d, stride_bytes=4096),h).safe_max_concurrency is None
    f = fabric(h,h)
    r = conc.predict_joint_rates(f,a,b)
    assert r.cliff_guarded and not r.spatial_wins and "cliff" in r.reason
    assert conc.admit_bg_engines(f,a,[b]).mode == "reject"
    unsafe = replace(a, memory_demand=replace(d, concurrency=9))
    assert conc.decide_whole_chip_schedule(f, unsafe, b).mode == "reject"
    victim = replace(a, memory_demand=replace(d, mode=None))
    stream = replace(b, memory_demand=replace(d, mode=None, stream_read_bytes=1 << 20))
    assert conc.predict_joint_rates(f,victim,stream).cliff_guarded
    assert not conc.predict_joint_rates(fabric(h,replace(h, walker_domain="other")),a,b).cliff_guarded


@pytest.mark.parametrize("fn,args,digest", [
    (pure_decode.source,(False,), "3f08e87eefc282f62bb3122bfd70fe4e14f66de6ad71019fed571c146857ba00"),
    (pure_decode.source,(True,True), "2e9fd50baf6e4f112f333195299d9e8ceb4fb9e0a0199ec7db62d3928df322e5"),
    (pure_decode.tc_gqa_source,(True,), "e4f1d202f921401291b1f472583a6b6b029c4c20c901b615b5eb68dd9752dbda"),
    (tcgen05_w4a16.source,(), "9f3e2a13d2c672bbca44c7888e942bb36c6fafdd1f4037a4cf2546384fcbde08"),
    (pure_prefix.streaming_kv_copy_source,(False,), None),
])
def test_policy_source(fn, args, digest):
    base = fn(*args)
    assert base == fn(*args, cache_policy="default")
    if digest:
        assert sha256(base.encode()).hexdigest() == digest
    else:
        assert ".cs" not in base
    code = fn(*args, cache_policy="stream_cs")
    assert "ld.global.cs.v4.u32" in code and "st.global.cs.v4.u32" in code
    assert ".nc." not in code and "cp.async.cs" not in code
    if fn is pure_decode.source:
        assert "ld.global.cs.u32" in code and "store_streaming(values+dst" in code
    if fn in (pure_decode.source, pure_decode.tc_gqa_source):
        assert "load_streaming(keys+src)" in code and "load_streaming(values+src)" in code
    assert "st.global.cs.nc" not in fn(*args, cache_policy="stream_cs_nc")
    with pytest.raises(ValueError):
        fn(*args, cache_policy="invalid")


def test_slab_owner_and_layout(monkeypatch):
    layout = cpu.KVBlockLayout(16, 64, 4096, 32768, 32768)
    assert layout.k_stride_bytes == layout.v_stride_bytes == 32768
    assert layout.v_offset_bytes == 2 << 20 and layout.total_bytes == 4 << 20
    assert layout.logical_bytes == layout.total_bytes and layout.padding_fraction == 0
    with pytest.raises(OverflowError):
        replace(layout, physical_blocks=1 << 60)
    with pytest.raises(ValueError):
        replace(layout, page_bytes=4095)
    with cpu.MonolithicSlabOwner((2 << 20)+129) as slab:
        assert slab.base_va % (2 << 20) == 0 and slab.verified_backing_bytes is None
        a = slab.allocate(17)
        b = slab.allocate(33, alignment=4096)
        assert a.offset+a.nbytes <= b.offset == 4096
        with pytest.raises(OverflowError):
            slab.allocate(1 << 64)
        with pytest.raises(MemoryError):
            slab.allocate(slab.nbytes)
        with pytest.raises(ValueError):
            slab.view(cpu.SlabSlice(slab.nbytes,1))
        with slab.view() as data:
            data[:] = b"x"*len(data)
            with pytest.raises(BufferError):
                slab.close()
        with slab.view(b) as view:
            assert bytes(view) == b"x"*33
    assert slab.wiped_bytes == slab.nbytes
    with pytest.raises(ValueError):
        slab.view()
    assert cpu.MonolithicSlabOwner.try_allocate(100, budget_bytes=99) is None
    monkeypatch.setattr(cpu._stream_lib(), "w69b_slab_alloc", lambda n: None)
    assert cpu.MonolithicSlabOwner.try_allocate(1024) is None


@pytest.mark.parametrize("k,v", [(513, 4099), (8192, 4112), (16, 31)])
def test_strided_gather(k,v):
    layout = cpu.KVBlockLayout(4, 5, 4096, k, v)
    ids = [3, 0, 2, 2, 4]
    with cpu.MonolithicSlabOwner(layout.total_bytes+4096) as owner, owner.view() as src:
        assert layout.v_offset_bytes % 4096 == 0
        expected = []
        for base, stride, width in ((0,layout.k_stride_bytes,k),
                                     (layout.v_offset_bytes,layout.v_stride_bytes,v)):
            blocks = np.random.default_rng(width).integers(0,256,(5,width),dtype=np.uint8)
            for j, block in enumerate(blocks):
                offset = base + stride*j
                src[offset:offset+width] = block.tobytes()
            expected.append(blocks[ids])
        for mode in ("default","stream_nt"):
            out = np.full(len(ids)*(k+v)+32, 127, np.uint8)
            actual = cpu.w69b_kv_gather_strided(src,layout,ids,out,stream_policy=mode)
            for target, got in zip(expected,actual):
                assert np.array_equal(target,got)
            assert (out[-32:] == 127).all()
        for bad in ([-1],[5],[1.5],[2**80]):
            with pytest.raises(ValueError):
                cpu.w69b_kv_gather_strided(src,layout,bad)
        for bad in (src[1:], src[:layout.total_bytes-1]):
            with pytest.raises(ValueError):
                cpu.w69b_kv_gather_strided(bad,layout,ids)
            bad.release()
        with pytest.raises(ValueError):
            cpu.w69b_kv_gather_strided(src,layout,ids,src)
        with pytest.raises(ValueError):
            cpu.w69b_kv_gather_strided(src,layout,ids,bytearray(16))


def test_streaming_parity():
    rng = np.random.default_rng(69)
    table = rng.integers(0,256,64,dtype=np.uint8)
    data = rng.integers(0,64,16387,dtype=np.uint8)
    for src in (data,data[1:],data[:7]):
        for mode in ("default","stream_nt"):
            assert np.array_equal(cpu.w69b_stream_copy(src,stream_policy=mode),src)
            assert np.array_equal(cpu.w69b_lut_stream(table,src,stream_policy=mode),table[src])
    with pytest.raises(ValueError):
        cpu.w69b_stream_copy(data[:-1],data[1:])
    with pytest.raises(ValueError):
        cpu.w69b_stream_copy(data,stream_policy="nt")
    with pytest.raises(ValueError):
        cpu.w69b_lut_stream(table,bytes([64]))
    with pytest.raises(ValueError):
        cpu.w69b_lut_stream(table,data,data)
    x, w = rng.normal(size=(2,4099)).astype(np.float32)
    w = w.copy()
    mask = rng.integers(0,2,len(x),dtype=np.uint8)
    assert w.ctypes.data % 16 == 0
    baseline = cpu.w69b_sparse_stream_dot(x,w,mask)
    assert baseline == pytest.approx(np.dot(x*mask,w),abs=1.e-3)
    assert cpu.w69b_sparse_stream_dot(x,w,mask,stream_policy="stream_nt") == baseline
    with pytest.raises(ValueError):
        cpu.w69b_sparse_stream_dot(x,w[:-1],mask)


def test_isolation():
    subprocess.run([sys.executable, "-c", """
import sys
from selkie.backends import w69b_translation
from selkie.backends.cpu_sme import build_ext, probe_driver
from selkie.backends.cuda_cute import pure_decode, pure_prefix, tcgen05_w4a16
from selkie.backends.metal4 import superpage_arena
from selkie.runtime import whole_chip_conc, w69b_translation_model
assert not {'torch', 'mlx'}.intersection(sys.modules)
"""], check=True)


def test_slab_single_owner_and_derived_exports(monkeypatch):
    """P0-1. A derived export pins the only owner until released."""
    backing = ct.create_string_buffer(128)
    frees = []
    lib = SimpleNamespace(w69b_slab_alloc=lambda n: ct.addressof(backing),
                          w69b_slab_wipe_free=lambda p, n: frees.append((p, n)))
    monkeypatch.setattr(cpu, "_stream_lib", lambda: lib)
    owner = cpu.MonolithicSlabOwner(128)
    for duplicate in (copy.copy, copy.deepcopy):
        with pytest.raises(TypeError):
            duplicate(owner)
    with owner.view() as exported:
        derived = exported[1:]
    with pytest.raises(BufferError):
        owner.close()
    assert not frees
    derived.release()
    owner.close()
    owner.close()
    assert frees == [(ct.addressof(backing), 128)]
    for access in (lambda: owner.base_va, owner.view, lambda: owner.allocate(1)):
        with pytest.raises(ValueError, match="closed"):
            access()


@pytest.mark.parametrize("same_cache", [True, False])
def test_all_peer_modes_guard_cliff_in_any_order(same_cache):
    """P0-2. A hinted stream cannot hide the normal-stream cliff."""
    h = replace(H, walker_knees=(cliff(), replace(cliff(), mode="cs", safe_max_level=4)))
    d = replace(D, axis="blocks", stride_bytes=2 << 20, span_bytes=1 << 30, concurrency=7)
    victim = replace(A, memory_demand=d)
    normal = replace(B, memory_demand=replace(d, stride_bytes=4096, concurrency=1, stream_read_bytes=4096))
    hinted = replace(normal, name="hinted", memory_demand=replace(normal.memory_demand, hint="cs"))
    peer = replace(H, cache_domain="outer" if same_cache else "different")
    # First reproduce the eight-block guard with only the normal cliff available.
    f = fabric(replace(h, walker_knees=(cliff(),)), peer)
    for order in ((normal, hinted), (hinted, normal)):
        assert conc.predict_n_engine_rates(f, (victim, *order)) == (0., 0., 0.)
        peers = [(peer, j.memory_demand) for j in order]
        assert price(d, h, cache_peers=peers).safe_max_concurrency == 4
    assert conc.predict_n_engine_rates(f, (victim, hinted))[0] > 0


def test_pair_and_background_share_headroom_admission():
    """P0-3. Diagnostic rates remain available when admission declines."""
    h = replace(H, walker_knees=(walker(),), pte_shares_cache=False)
    f = fabric(h, h)
    a, b = replace(A, solo_ms=.00084), replace(B, solo_ms=.00084)
    assert conc.predict_n_engine_rates(f, (a,b)) == (1., 1.)
    assert conc.predict_joint_rates(f, a, b).spatial_wins
    assert conc.max_bg_units_for_walker_headroom(2, 800/840, 0, 100/840) == 7
    for decision in (conc.admit_bg_engines(f, a, [b]), conc.decide_whole_chip_schedule(f, a, b)):
        assert decision.mode != "spatial" and not decision.bg_admitted
        assert "7 background units" in decision.reason
    assert conc.decide_whole_chip_schedule(replace(f, walker_headroom_gamma=1.), a, b).mode == "spatial"


def test_pressure_fit_required_and_independent_of_raw_recovery():
    """P0-4. Only stable repeated trials with a separately fitted eta get credit."""
    assert protection([100], [200], [100], pressure_fit_eta=.5).eta_nt is None
    stream = replace(D, hint="cs", stream_read_bytes=1 << 20, span_bytes=32 << 20)
    for fit, expected in ((None, 0.), (.37, .37)):
        cell = protection(pressure_fit_eta=fit)
        assert cell.recovery_raw == 1. and cell.eta_nt == fit
        cost = price(stream, replace(H, stream_protection=(cell,)))
        assert cost.eta_nt == expected
        assert cost.effective_stream_pressure_bytes == (1-expected)*(1 << 20)
    for unstable in ([80, 80, 100, 120, 120], [100, 100, 100, 100, 150]):
        assert protection(s=unstable, pressure_fit_eta=.5).eta_nt is None
    assert protection(h=[187, 191, 196, 199, 201], pressure_fit_eta=.5).eta_nt is None
    with pytest.raises(ValueError):
        protection(pressure_fit_eta=1.2)


@pytest.mark.parametrize("remaining", [0, 100_000])
def test_publication_expiry_before_rename(tmp_path, monkeypatch, remaining):
    """P0-5. A slow staging write cannot invalidate the incumbent."""
    fake = FakeBackend()
    p = probe.SidecarTranslationProbeProvider(tmp_path, backend=fake, clock_ns=lambda: fake.now)
    assert p.probe_translation("old", deadline_ns=10**10)
    path = tmp_path / "translation.v1.json"
    old = path.read_bytes()
    create = probe.tempfile.NamedTemporaryFile
    end = fake.now + 49_000_000

    @contextmanager
    def slow_write(**kwargs):
        with create(**kwargs) as f:
            yield f
        fake.now = end - remaining

    monkeypatch.setattr(probe.tempfile, "NamedTemporaryFile", slow_write)
    monkeypatch.setattr(probe.os, "replace", lambda *a: pytest.fail("late publication"))
    assert p.probe_translation("new", deadline_ns=end) is None
    assert fake.now == end - remaining
    assert path.read_bytes() == old and list(tmp_path.iterdir()) == [path]


def test_empty_or_degraded_evidence_preserves_prior_generation(tmp_path, monkeypatch):
    """P0-5. Compare the sealed incumbent even after expiry or identity change."""
    fake = FakeBackend()
    p = probe.SidecarTranslationProbeProvider(tmp_path, backend=fake, clock_ns=lambda: fake.now)
    old = p.probe_translation("prior", deadline_ns=10**10)
    path = tmp_path / "translation.v1.json"
    saved = path.read_bytes()
    for size in (None, 65536):
        reduced = replace(old, source="live", l1i_bytes=size, l2_bytes=None)
        monkeypatch.setattr(fake, "measure", lambda key, **kw: replace(reduced, key_digest=key))
        assert p.probe_translation("other", deadline_ns=10**10) is None
        assert path.read_bytes() == saved
    monkeypatch.setattr(probe.time, "time_ns", lambda: strict_loads_json(saved)["expires_ns"]+1)
    assert p.probe_translation("prior", deadline_ns=10**10) is None
    assert path.read_bytes() == saved


def test_disjoint_and_overlapping_mapping_ranges():
    """P0-6. Alias only known shared pages."""
    h = replace(H, pte_shares_cache=False, l1d_bytes=None)
    a = replace(D, sparse_resident_bytes=1 << 20, page_runs=((0, 256),), mapping_id="pool")
    for start, pages in ((256, 512), (128, 384), (0, 256)):
        b = replace(a, page_runs=((start, 256),))
        result = price((a,b), h)
        assert result.unique_pages == pages
        assert result.footprint_bytes == pages*4096
        assert result.dram_read_bytes == pytest.approx((pages-256)*4096)
    unknown = replace(a, page_runs=())
    assert price((unknown,unknown), h).footprint_bytes == 2 << 20
    assert price((a,replace(a, page_runs=((256, 256),))), H).cache_hit < 1


def test_native_receives_only_remaining_budget(monkeypatch):
    """P1-1. Native and Python epochs can differ by arbitrary suspend time."""
    observed = []
    lib = SimpleNamespace(w69b_probe=lambda *args: observed.append(args[3]) or 0)
    monkeypatch.setattr(probe, "build_native_probe", lambda: lib)
    monkeypatch.setattr(probe, "_geometry", lambda _: ({}, ()))
    epoch = 10**17
    backend = probe._NativeCPU(clock_ns=lambda: epoch)
    assert backend.measure("cpu", deadline_ns=epoch+7_000_000) is None
    assert backend.measure("cpu", deadline_ns=epoch-1) is None
    assert observed == [7_000_000]


def test_victim_window_progress_and_paired_bandwidth():
    """P1-2. Ignore pre-window bytes and reject bursts and median-only matches."""
    window = probe._Window()
    window.times[:] = [10_000, 20_000, 30_000, 40_000, 50_000]
    window.chunks[:] = [100, 105, 110, 115, 120]
    assert window.measurements() == (40_000/32768, 20*16384/40_000, True)
    window.chunks[:] = [100, 100, 100, 120, 120]
    assert not window.measurements()[2]
    window.chunks[:] = [100, 105, 110, 115, 120]
    window.times[:] = [10_000, 11_000, 12_000, 49_000, 50_000]
    assert not window.measurements()[2]
    cell = protection(normal_gbs=[8]*5, hinted_gbs=[8, 8, 8, 8, 12], pressure_fit_eta=.75)
    assert cell.normal_gbs == cell.hinted_gbs == 8
    assert not cell.bw_matched and cell.eta_nt is None and cell.recovery_raw == 1
    with pytest.raises(ValueError):
        protection(normal_gbs=[8]*4)


def test_exact_geometry_and_capability_required():
    """P1-3. Unknown geometry never selects a calibrated cell."""
    h = replace(H, stream_protection=(protection(pressure_fit_eta=.6),), walker_knees=(walker(),))
    stream = replace(D, hint="cs", stream_read_bytes=1 << 20, span_bytes=32 << 20)
    assert price(stream,h).eta_nt == .6 and price(D,h).walker_capacity == 2.
    for edit in (dict(stride_bytes=None), dict(span_bytes=None), dict(page_bytes=16384)):
        assert price(replace(stream,**edit),h).eta_nt == 0
        assert price(replace(D,**edit),h).walker_capacity is None
    for engine, flag in (("cuda",None), ("cuda",False), ("cpu",False), ("cpu",True)):
        assert price(stream,replace(h,engine=engine,supports_cuda_cs=flag)).eta_nt == 0
    arm = replace(h,engine="cpu",stream_protection=(protection(
        hint="ldnp",backend="cpu",pressure_fit_eta=.5),))
    assert price(replace(stream,hint="ldnp"),arm).eta_nt == 0
    assert price(replace(stream,hint="ldnp"),replace(arm,supports_arm_ldnp=True)).eta_nt == .5


@pytest.mark.parametrize("chip_bw,port_bw", [(10., 100.), (100., 10.)])
def test_solo_physical_dram_limits(chip_bw, port_bw):
    """P1-4. Single-job normalization cannot exceed either physical port."""
    f = fabric(H,H)
    f = replace(f, chip_bw_gbs=chip_bw, engines=(replace(f.engines[0], port_bw_gbs=port_bw),))
    jobs = (replace(A, dram_gbs=20.),)
    legacy = conc.predict_n_engine_rates(replace(f,translation_enabled=False), jobs)
    assert legacy[0] == pytest.approx(10/20/1.045)
    assert conc.predict_n_engine_rates(f, jobs) == legacy


@pytest.mark.parametrize("missing", ["hierarchy", "demand"])
def test_unknown_peer_preserves_known_job_limits(missing):
    """P1-4. Per-job cliff and service cap survive every scheduling path."""
    h = replace(H, walker_knees=(cliff(),walker()), pte_shares_cache=False)
    f = fabric(h, None if missing == "hierarchy" else H)
    b = replace(B, memory_demand=None) if missing == "demand" else B
    a = replace(A, memory_demand=replace(D, axis="blocks", concurrency=9, mode="normal",
                                         stride_bytes=2 << 20, span_bytes=1 << 30))
    for pair in ((a,b),(b,a)):
        assert conc.predict_n_engine_rates(f,pair) == (0.,0.)
        assert conc.predict_joint_rates(f,*pair).cliff_guarded
        assert conc.decide_whole_chip_schedule(f,*pair).mode == "reject"
        assert conc.admit_bg_engines(f,pair[0],[pair[1]]).mode == "reject"
        assert conc._completion_with_overlap(f,pair)[:2] == (float("inf"),)*2
    limited = replace(A,solo_ms=.0002)
    assert conc.predict_n_engine_rates(f,(limited,b)) == (.5,1.)


@pytest.mark.parametrize("policy", ["default", "stream_cs", "stream_cs_nc"])
def test_prefix_policy_routes_arena_and_episode_copies(policy, monkeypatch):
    """P1-5. Run both serving copy sites using the memory-backed test driver."""
    from selkie.tests.test_w51_prefix_serve import model, plan
    args = model()
    driver = args[0]
    launch = driver.launch
    name = "prefix_kv_copy_stream_cs"

    def emulate(kernel, blocks, threads, pointers, dims=()):
        launch(kernel, blocks, threads, pointers, dims)
        if kernel == name:
            src, dst = pointers
            assert blocks*threads*8 >= dims[0] and not ((src | dst | dims[0]*2) & 15)
            ct.memmove(dst, src, dims[0]*2)

    monkeypatch.setattr(driver, "launch", emulate)
    with closing(pure_prefix.PrefixArena(*args, cache_policy=policy)) as pool:
        parent = pool.build([1], namespace="a")
        children = tuple(pool.build([i], namespace="a", parent=parent) for i in (2,3))
        copies = [op for op in driver.ops if op[0] == name]
        assert bool(copies) == (policy != "default")
        spec = pure_prefix.PrefixSessionSpec(plan(), children, 8, 8)
        with closing(pure_prefix.PrefixEpisode(*args, pool, spec, cache_policy=policy)) as ep:
            assert ct.string_at(ep._prefix[0][0],512) == bytes([1])*256 + bytes([2])*256
            assert (sum(op[0] == name for op in driver.ops) > len(copies)) == (policy != "default")
        assert driver.events.count(("compile", (name,))) == int(policy != "default")
        assert any(e[0] == "copy" for e in driver.events) == (policy == "default")
        data = ct.create_string_buffer(64)
        ptr = ct.addressof(data)
        pure_prefix._copy(driver, ptr+33, ptr, 16, cache_policy=policy)
        pure_prefix._copy(driver, ptr+32, ptr, 15, cache_policy=policy)
        assert [e[0] for e in driver.events[-2:]] == ["copy","copy"]


def test_translation_keeps_superpage_solver_gates():
    """P1-6. Positive VA evidence is only one prerequisite."""
    h = replace(H,superpage_bytes=2 << 20,va_preserves_superpage=True)
    single = arena.ExpertLayoutDesc("single",1,(("x","uint8",(16,)),))
    small = replace(single,entries=single.entries+(("y","uint8",(16,)),))
    for layout in (single, small, replace(single,n_experts=1 << 17)):
        assert not arena.select_superpage_arena_for_translation(layout,translation=h).enabled
        assert not arena.plan_superpage_arena(layout,translation=h,force_enable=True).enabled
    large = replace(small,n_experts=1 << 16)
    hw = reference_hw_knowledge("h100_sm90")
    mem = replace(hw.memory, superpage_bytes=2 << 20, va_preserves_superpage=True,
                  mmu_tlb_sensitive=True)
    assert arena.plan_superpage_arena(large,replace(hw,memory=mem),translation=h).enabled
    for edit in (dict(mmu_tlb_sensitive=False),dict(va_preserves_superpage=False),
                 dict(superpage_bytes=1 << 20)):
        target = replace(hw,memory=replace(mem,**edit))
        assert not arena.plan_superpage_arena(large,target,translation=h,force_enable=True).enabled


@pytest.mark.parametrize("failure", ["validation", "native", None])
def test_gather_private_indices_wiped_on_all_exits(monkeypatch, failure):
    """P1-7. Observe the actual private snapshot while retaining the caller indices."""
    layout = cpu.KVBlockLayout(1, 3, 4096, 16, 16)
    original = np.array([2,1], dtype=np.uintp)
    snapshots = []
    make_array = np.array

    def retain(*args, **kwargs):
        result = make_array(*args, **kwargs)
        if kwargs.get("dtype") == np.uintp and kwargs.get("copy"):
            snapshots.append(result)
        return result

    with cpu.MonolithicSlabOwner(layout.total_bytes) as owner, owner.view() as src:
        monkeypatch.setattr(np,"array",retain)
        if failure == "native":
            monkeypatch.setattr(cpu._stream_lib(), "w69b_kv_gather_strided", lambda *args: -1)
        if failure:
            with pytest.raises(ValueError):
                cpu.w69b_kv_gather_strided(src,layout,original,bytearray(1) if failure == "validation" else None)
        else:
            cpu.w69b_kv_gather_strided(src,layout,original)
    assert len(snapshots) == 1 and not snapshots[0].any()
    assert list(original) == [2,1]
