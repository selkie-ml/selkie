"""Physical dispatch, lease lifetime and NAX mix-up regression checks."""
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from selkie import compile_model_metal4
from selkie.backends.metal4 import build_ext, inkling_ms_spec_plan as spec
from selkie.backends.metal4 import inkling_ms_spec_mix_nax as mix
from selkie.backends.metal4.runner import Metal4EpisodeSession, Metal4Runner, _close_single
from selkie.backends.metal4.runner_common import _managed_episode
from selkie.lower.execution_plan import GridPolicy, StorageClass
from selkie.tests.test_full_model_dsl_compile import _tiny_decoder
from selkie.tests.test_metal4_hf_q4_serve import _Weight
from selkie.tests.test_models_m2 import _fixture
from selkie.tests.test_qwen4_direct_m4 import _HostOracle
from selkie.tests.test_w32_stage4_integration import RecordingRunner


def test_run_overrides():
    def plan(rows):
        def op(name, policy=GridPolicy.DEFAULT):
            return SimpleNamespace(op_id=name+policy.name, kernel_id=name, grid_policy=policy,
                                   grid=(144, spec.spec_run_cap(rows), 1))
        ops = [op(f"ms_{codec}_{part}_t8") for codec in ("nvfp4", "mxfp8")
               for part in ("gate", "down")]
        ops += [op("ms_nvfp4_gate_t8", GridPolicy.FIXED), op("ms_nvfp4_gate_t8_small"),
                op("ms_router_top8_t8"), op("ms_mxfp8_gate_k128")]
        return (SimpleNamespace(epochs=[SimpleNamespace(ops=ops)]),)

    plans = {"spec_r16": plan(16), "spec_r64_shared": plan(64)}
    grids = spec._scalar_run_overrides(plans, "scalar")
    for live in (0, 1, 4, 16):
        changed = grids.get((16, False, live), {})
        assert len(changed) == (4 if live in (1, 4) else 0)
        assert all(k.endswith("_t8DEFAULT") and v == (144, 8*live, 1) for k, v in changed.items())
    assert (64, True, 21) in grids and (64, True, 22) not in grids
    for mode in ("map162", "bf16_nax"):
        assert (64, True, 1) not in spec._scalar_run_overrides(plans, mode)


def _spec_episode(monkeypatch, failure=None):
    class Runner(RecordingRunner):
        def compile_buckets(self, _, *, mode, named_plans):
            plan, = named_plans["spec_r16"]
            slots = tuple(s for s in plan.slots if s.storage is not StorageClass.WEIGHT_RO)
            return SimpleNamespace(plans=(replace(plan, slots=slots),))

        @contextmanager
        def open_episode(self, *args):
            with super().open_episode(*args) as session:
                yield session
            if failure:
                self.wipe_receipt = replace(self.wipe_receipt, **failure)

    monkeypatch.setattr(spec, "weight_specs", lambda c: {})
    engine = spec.InklingMSpecEngine(SimpleNamespace(config=spec.InklingMSConfig()),
                                    max_batch=1, runner=Runner())
    return engine.open_episode()


def test_private_dispatch_and_single_close(monkeypatch):
    ep = _spec_episode(monkeypatch)
    ep.admit_slot(0)
    ep.verify_step(spec.build_spec_ctrl(16, {0: 0}, [spec.SpecRow(token=1, anc=(0,))]))
    assert len(ep.session.overrides) == 96
    assert {g[1] for g in ep.session.overrides.values()} == {8}
    ack = ep.retire_slot(0)
    assert ack.verified_seq == ack.wipe_seq == 2 and not ack.wipe_nonzero_u64
    assert ep.close() is ep.close() is ep.session.wipe_receipt
    assert ep.session.calls == ["spec_wipe_slot", "spec_r16", "spec_wipe_slot"]


@pytest.mark.parametrize("failure", [dict(verify_zero_status=1), dict(verified_zero=False),
                                     dict(wiped_slots=()), dict(wiped_bytes=0),
                                     dict(residency_detached=False), dict(quarantine_triggered=True)])
def test_failed_close_stays_failed(monkeypatch, failure):
    ep = _spec_episode(monkeypatch, failure)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="teardown failed"):
            ep.close()
    assert ep.session.calls == ["spec_wipe_slot"]


@pytest.mark.parametrize("failure", ["GPU verification did not complete", "verify_zero_u64 failed"])
def test_native_close_exception_pins_claim(failure):
    calls = []

    def fail(capsule):
        calls.append(capsule)
        raise RuntimeError(failure)

    ext = SimpleNamespace(open_episode=lambda: 1, close_episode=fail)
    guard = {}
    ep = object.__new__(spec.InklingMSpecEpisode)
    ep._lease = _managed_episode(Metal4Runner(ext=ext), guard, (), Metal4EpisodeSession,
                                 None, _close_single)
    ep.session = ep._lease.__enter__()
    ep.slots, ep.wipe_receipt = (), None
    with pytest.raises(RuntimeError, match=failure):
        ep.close()
    with pytest.raises(RuntimeError, match="teardown failed"):
        ep.close()
    assert guard["pin"] and ep.session.closed and calls == [1]


def _mapped_model(ext):
    model = _tiny_decoder("llama")
    packs = tuple(replace(p, weights=tuple(replace(w, tied_to="embed_tokens") if w.name == "lm_head"
                                           else w for w in p.weights)) for p in model.weight_packs)
    model = replace(model, weight_packs=packs)
    return compile_model_metal4(model, weights=_fixture(model), ext=ext, buckets=(1,))


def test_sealed_weights_and_independent_leases():
    class Ext(_HostOracle):
        registry_id = 1
        alloc_weight_buffer = _Weight

        def device_info(self):
            return {"registry_id": self.registry_id}

        def open_episode(self, program, bindings):
            result = super().open_episode(program, bindings)
            result["bindings"] = bindings
            return result

    ext = Ext()
    model = _mapped_model(ext)
    assert not model._sealed
    assert model.weight_descs["lm_head"].slot_names == model.weight_descs["embed_tokens"].slot_names
    with model.open_episode() as a, model.open_episode() as b, model.runner().open_episode() as c:
        assert ext.programs == 2
        bindings = [ep.session.episode_capsule["bindings"] for ep in (a, b, c)]
        for s in model.slots:
            x, y, z = (d[s.slot_id] for d in bindings)
            if s.storage is StorageClass.WEIGHT_RO:
                assert x[0] == "weight_buf" and x[1] is y[1] is z[1] and x[1].sealed
                assert bytes(x[1]) == model.bindings[s.slot_id][2]
            else:
                assert x[0] == y[0] == z[0] == "owned"
        i = model.slot_ids["embed_tokens"]
        ext.registry_id = 2
        assert model._episode_bindings(ext)[i][1] is not bindings[0][i][1]
        assert model._episode_bindings(Ext())[i][1] is not bindings[0][i][1]
    assert all(ep.wipe_receipt.verified_zero for ep in (a, b, c))


def test_live_owned_bytes_and_state():
    if not build_ext.metal4_ext_available():
        pytest.skip("Metal device unavailable")
    ext = build_ext.load_metal4_ext()
    m = _mapped_model(ext)
    native = Metal4Runner(ext=ext)
    program = native.compile_buckets((), named_plans=m.named_plans)
    with native.open_episode(program, m.bindings) as baseline:
        original = baseline.stats()["owned_buffer_bytes"]
    size = sum(s.nbytes for s in m.slots if s.storage is StorageClass.WEIGHT_RO)
    with m.open_episode() as a, m.open_episode() as b:
        assert original - a.session.stats()["owned_buffer_bytes"] >= size
        key = "l0.kv"
        before = b.read_state(key)
        a.write_state(key, b"\x55"*len(before))
        assert a.read_state(key) != before and b.read_state(key) == before
    for ep in (a, b):
        assert ep.wipe_receipt.verified_zero and ep.wipe_receipt.residency_detached
        assert ep.wipe_receipt.verify_zero_status == ep.wipe_receipt.allocation_count == 0


def test_mix_footprint():
    sizes = mix.mix_up_nax_tg_bytes(2)
    assert tuple(sizes.values()) == (29440, 28928)
    assert "float message=t.msg[i]" in mix.mix_up_nax_msl(2)
    assert set(mix.mix_up_nax_tg_bytes(2, two_src_msg=False).values()) == {20480}
