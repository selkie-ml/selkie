"""Exact credit decisions and static contracts at the serving boundary."""
import ctypes
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from selkie import dsl
from selkie.algebra import fidelity as f
from selkie.algebra.verify import check_stochastic_dag
from selkie.backends.metal4.whole_m5u_serving import default_m5u_whole_chip_fabric
from selkie.backends.selkie_rt import build_ext, runtime
from selkie.backends.selkie_rt.build_ext import load_rcb
from selkie.contracts import VerificationError
from selkie.ir import ModelSpec, StateSlot
from selkie.lower import execution_plan as ep
from selkie.lower.plan import lower
from selkie.runtime import credit_kkt as credit, frozen_plan_from_fabric
from selkie.runtime.types import Job, SLAConfig, SpecCurve
from selkie.runtime.unified_serving import UnifiedWholeChipServer
from selkie.runtime.whole_chip_conc import EngineClass, EngineProfile, WholeChipFabric
from selkie.verifier import verify_codec_provenance_overlay, verify_codec_provenance_receipts


MAX = (1 << 64) - 1
Entry = credit.RealizedCreditEntry


def test_independent_native_cache_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(build_ext, "_HERE", tmp_path)
    monkeypatch.setattr(build_ext, "_load_rcb", lambda digest, pid: (digest, pid))
    names = ("rt_rcb.c", "rt_rcb.h", "rt_engine_vtable.h", "selkie_rt_ext.cpp")
    for name in names:
        (tmp_path / name).write_bytes(b"original")
    c_key, pid = load_rcb()
    cpp_key = build_ext._digest()
    assert pid == os.getpid()
    for name in names:
        (tmp_path / name).write_bytes(b"updated")
        assert (load_rcb()[0] != c_key) == (name != "selkie_rt_ext.cpp")
        assert (build_ext._digest() != cpp_key) == (name in names[2:])
        (tmp_path / name).write_bytes(b"original")


def test_native_cache_policy(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    monkeypatch.setattr(build_ext, "Path", lambda _: root)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("SELKIE_REQUIRE_SHM_CACHE", raising=False)
    mount = SimpleNamespace(f_flag=getattr(os, "ST_NOEXEC", 8))
    monkeypatch.setattr(os, "statvfs", lambda _: mount)
    assert build_ext._build_root() is None
    monkeypatch.setenv("SELKIE_REQUIRE_SHM_CACHE", "1")
    with pytest.raises(RuntimeError):
        build_ext._build_root()
    mount.f_flag = 0
    assert build_ext._build_root() == root
    monkeypatch.delenv("SELKIE_REQUIRE_SHM_CACHE")
    root.chmod(0o755)
    with pytest.raises(PermissionError):
        build_ext._build_root()
    root.chmod(0o700)
    monkeypatch.setattr(os, "getuid", lambda: root.stat().st_uid + 1)
    with pytest.raises(PermissionError):
        build_ext._build_root()


@pytest.fixture(scope="module")
def native():
    # The loader compiles with C11 and warnings as errors. Never accept a fallback here.
    library = load_rcb()
    assert library is not None
    header = Path(runtime.__file__).with_name("rt_rcb.h")
    subprocess.run(["g++", "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror",
                    "-x", "c++", "-fsyntax-only", str(header)], check=True)
    return library.selkie_rt_rcb_funded


@pytest.mark.parametrize("tokens,late,diagnostic,accepted", [
    (5, 0, "-6.94e-17", True),
    (1 << 34, 0, "+7.63e-08", True),
    (1 << 34, 1, "+7.63e-08", False),
])
def test_realized_credit_boundary(native, tokens, late, diagnostic, accepted):
    elapsed = tokens * 1_000_000 - 170_000 + late
    entry = Entry(tokens, 1000, elapsed, 90_000, 3, 10_000, 50_000, False)
    assert credit.is_credit_funded_exact(entry) is accepted
    assert runtime.is_credit_funded_native(entry) is accepted
    sla = SLAConfig("interactive", 1000, 1., 2. * tokens, max_credit_tokens=tokens)
    job = Job("client", "model", sla, SpecCurve(.8), 0., 8, 0, 8, tokens + 3)
    credit.update_realized_credit(job, 0., tokens)
    job.ctx_len += tokens
    before = replace(job)
    opts = dict(itl_margin_frac=1., jitter_ms=.05)
    slack = credit.realized_credit_slack_ms(job, elapsed / 1e6, **opts) - .12
    assert format(slack, "+.2e") == diagnostic
    assert bool(credit.admit_microburst_cohort([job], lambda _: .12, now_ns=elapsed,
                                              **opts)) is accepted
    # At this magnitude the tie and the debt share one binary64 timestamp.
    if tokens == 5 or late:
        assert bool(credit.admit_microburst_cohort([job], lambda _: .12, now_ms=elapsed / 1e6,
                                                  **opts)) is accepted
    assert job == before


@pytest.mark.parametrize("exact", [False, True])
def test_rounded_historical_receipt(exact):
    n = (1 << 34) * 1_000_000
    assert (n - 1) / 1e6 == n / 1e6
    job = Job("client", "model", SLAConfig("interactive", 1000., 10., 10.),
              SpecCurve(.5), 0., 8, 0, 8, 2)
    clocks = {} if exact else None
    stamp = dict(now_ns=n - 1) if exact else dict(now_ms=(n - 1) / 1e6)
    credit.update_realized_credit(job, accepted_emitted=1, credit_clocks=clocks, **stamp)
    opts = dict(jitter_ms=0., credit_clocks=clocks)
    assert not credit.admit_microburst_cohort([job], lambda _: .17, now_ns=n + 830_000, **opts)
    if exact:
        assert credit.admit_microburst_cohort([job], lambda _: .17, now_ns=n + 829_999, **opts) == (job,)


def test_credit_carries_and_validation(native):
    idle = Entry(1, 10**9, 0, 0, 0, MAX, 0, True, 1, 0)
    # 2**69 * 2**63 has 133 bits and its low 128 bits are all zero.
    wide = Entry(MAX, 1 << 63, 32, 0, 32, MAX, 0, False)
    tie = Entry(1 << 60, 10**9, (1 << 60) - 1, 1, 1, 0, 0, False)
    for entry, answer in (
        (idle, True), (replace(idle, switch_ns=1), False),
        (wide, False), (Entry(MAX, MAX, MAX, MAX, 32, MAX, MAX, False), False),
        (tie, True), (replace(tie, jitter_ns=1), False),
        (Entry(MAX, 1, MAX, MAX, 32, MAX, MAX, False), True),
        (replace(tie, width=33), False), (replace(tie, idle=True), False),
        (replace(idle, idle=False), False), (replace(idle, rate_tok_per_s=0), False),
        (replace(tie, elapsed_ns=-1), False), (replace(tie, elapsed_ns=MAX + 1), False),
        (replace(tie, width=True), False), (replace(tie, idle=0), False),
    ):
        assert credit.is_credit_funded_exact(entry) is answer
        assert runtime.is_credit_funded_native(entry) is answer
    assert not native(None)
    assert not native((ctypes.c_uint64 * 10)(1, 1, 0, 0, 0, 0, 0, 2, 0, 0))


def test_credit_native_parity(native):
    rng = Random(419)

    def word():
        return rng.choice((0, 1, 1 << 63, MAX, rng.getrandbits(64)))

    for width in range(33):
        for _ in range(64):
            entry = Entry(word(), word() or 1, word(), word(), width, word(), word(),
                          width == 0, word(), word())
            assert runtime.is_credit_funded_native(entry) == credit.is_credit_funded_exact(entry)
        for delta in (-1, 0, 1):
            elapsed = 10**9 - width * 7 - 5 - (11 if not width else 0) + delta
            entry = Entry(17, 17, elapsed, 2, width, 7, 3, not width, 4, 7)
            assert runtime.is_credit_funded_native(entry) == credit.is_credit_funded_exact(entry)
            assert credit.is_credit_funded_exact(entry) == (delta <= 0)


def test_float_ranking_and_exact_recovery():
    # Two almost equal curves compete for the same remaining row.
    plan = credit.allocate_ragged_trees((SpecCurve(.5), SpecCurve(.50000000001)), 3)
    assert plan.stream_widths == (1, 2)
    sla = SLAConfig("interactive", 1000., 10., 10.)
    job = Job("client", "model", sla, SpecCurve(.8), 0., 8, 0, 8, 4)
    credit.update_realized_credit(job, 0., 1)
    # The first step is funded in both cases. Only one more root is guaranteed.
    for recovery, funded in ((1.5, True), (1.500001, False)):
        def price(group):
            return .5 if group[0].generated == 1 else recovery

        assert bool(credit.admit_microburst_cohort([job], price, now_ns=0, jitter_ms=0.)) is funded
    assert job.generated == 1


def test_recheck_selected_price_draft_commit_and_switch():
    job = Job("stream", "model", SLAConfig("interactive", 1000., 10., 10.),
              SpecCurve(1., draft_ms_per_token=.1), 0., 8, 0, 8, 4)
    credit.update_realized_credit(job, 0., 1)
    price = credit.RaggedPricePoint("model", 1, 2, 128, False, .65, .65, 1., True)
    table = credit.RaggedPriceTable.from_points((price,))
    cohort, plan, point = credit.select_ragged_spec_plan([job], table, row_budgets=(2,))
    assert plan.m_eff == 2 and plan.draft_ms == pytest.approx(.1)
    opts = dict(now_ns=0, jitter_ms=0., previous_model="other", switch_ms=.15)
    assert credit.is_ragged_plan_funded([job], cohort, plan, point, table, commit_ms=.1, **opts)
    assert not credit.is_ragged_plan_funded([job], cohort, plan, point, table, commit_ms=.100001, **opts)
    for commit, width in ((.25, 2), (.250001, 1)):
        replay = credit.replay_credit_serving([job], table, policy="realized_credit_kkt",
                                              duration_ms=1.1, row_budgets=(2,), jitter_ms=0.,
                                              commit_ms=commit)
        assert replay.total_rounds == 1 and replay.mean_m_eff == width


def test_plan_tick_falls_back_to_funded_root_only():
    root = credit.RaggedPricePoint("model", 1, 1, 128, False, 4., 4., 1., True)
    wide = credit.RaggedPricePoint("model", 1, 16, 128, False, 6., 6., 1., True)
    table = credit.RaggedPriceTable.from_points((root, wide))
    server = UnifiedWholeChipServer(default_m5u_whole_chip_fabric(), ragged_table=table)
    # With 2 ms of jitter, only the root fits the first-token deadline.
    sla = SLAConfig("interactive", target_tok_s=50, ttft_cap_ms=7.)
    job = Job("stream", "model", sla, SpecCurve(1.), 0., 8, 0, 8, 64)
    server.register_job(job, 0.)
    jobs, tree, price = credit.select_ragged_spec_plan([job], table, allow_branching=False)
    assert price == wide and tree.m_eff > 1
    assert not credit.is_ragged_plan_funded([job], jobs, tree, price, table, now_ms=0.)

    primary = server.plan_tick(0., use_ragged_kkt=True, allow_branching=False).primary
    assert primary.mode == "ragged_spec" and primary.ragged_price == root
    assert primary.stream_widths == (1,)


def _session():
    device = EngineProfile("gpu", EngineClass.SIMT_GPU, 1, 100., 1., 1.)
    return runtime.SelkieRtSession(frozen_plan_from_fabric(WholeChipFabric(100., (device,))),
                                   tracked=True)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_forked_session_denied():
    # Isolate the deliberate fork of a threaded native session from the test runner.
    probe = f"from {__name__} import _check_fork\n_check_fork()"
    subprocess.run([sys.executable, "-B", "-c", probe], check=True, timeout=60,
                   cwd=Path(__file__).resolve().parents[2])


def _check_fork():
    with _session() as session:
        child = os.fork()
        if child == 0:
            signal.alarm(5)
            try:
                session.run_tick()
            except RuntimeError as exc:
                os._exit(0 if "inherited across fork" in str(exc) else 2)
            except BaseException:
                os._exit(3)
            os._exit(1)
        assert os.waitpid(child, 0)[1] == 0
        assert not session.is_closed()


def test_local_planner_without_cpu_admission():
    curves = (SpecCurve(.8), SpecCurve(.42))
    expected = credit.allocate_ragged_trees(curves, 8)
    with _session() as session:
        result = session.run_tick(now_ms=0., kkt_curves=curves, kkt_row_budget=8)
        assert result["cpu_result"] is None and "cpu" not in result["timings"]
        assert result["kkt_plan"]["stream_widths"] == expected.stream_widths
        assert result["kkt_plan"]["expected_tokens"] == pytest.approx(expected.expected_tokens)


def _lossy(kl):
    pack = dsl.PiecePack(("codes",), 4., max_kl_mbpb=kl)
    lowering = dsl.ExecutionCodecLowering("packed", "linear", pack, dsl.ProvenanceTag("bf16"),
                                           "int8_mma", f.FidelityTier.BOUNDED_METRIC)
    return dsl.DeploymentOverlay(codec_lowerings=(lowering,))


def test_policy_ceiling_and_local_limits():
    with pytest.raises(ValueError):
        f.Fidelity("A", 1.)
    assert f.Fidelity.approx(1.5).kind == "BOTTOM"
    high = dict(policy_ceiling_mbpb=2.)
    bound = f.Fidelity("A", 1.5, **high)
    half = f.Fidelity.approx(.75)
    assert f.join_parallel(half, half, **high) == bound
    assert f.compose_sequential(half, half, sensitivity_l=1., **high) == bound
    assert f.project_tier_to_fidelity(f.FidelityTier.BOUNDED_METRIC, kl_mbpb=1.5, **high) == bound
    assert f.Fidelity.approx(.75, policy_ceiling_mbpb=.75).kind == "BOTTOM"
    assert f.join_parallel(half, half, max_mbpb=1.5, **high).kind == "BOTTOM"
    nodes = (f.StochasticNode("output", fidelity=bound),)
    assert f.StochasticTransitionDAG(nodes, **high).aggregate_fidelity() == bound
    assert f.StochasticTransitionDAG(nodes).aggregate_fidelity().kind == "BOTTOM"
    verify_codec_provenance_overlay(_lossy(1.5), **high)
    verify_codec_provenance_overlay(_lossy(1.5), max_lossy_kl_mbpb=1.5, **high)
    for kl, policy in ((1., {}), (.5, {"policy_ceiling_mbpb": .5}),
                       (1.5, dict(high, max_lossy_kl_mbpb=1.4)), (.1, {"max_lossy_kl_mbpb": 2.})):
        with pytest.raises(VerificationError):
            verify_codec_provenance_overlay(_lossy(kl), **policy)


@pytest.mark.parametrize("invalid", [False, 0, -1, float("inf"), float("nan")])
def test_invalid_limits(invalid):
    with pytest.raises(ValueError):
        f.Fidelity("A", .1, policy_ceiling_mbpb=invalid)
    for key in ("max_lossy_kl_mbpb", "policy_ceiling_mbpb"):
        with pytest.raises(VerificationError):
            verify_codec_provenance_overlay(dsl.DeploymentOverlay(), **{key: invalid})


def test_observer_fidelity():
    exact, law, approx = f.Fidelity.exact(), f.Fidelity.distribution(), f.Fidelity.approx(.5)
    channels = dict(accept=law, state=exact, training_loss=exact, passive=approx)
    snapshot = f.ObserverFidelityMap(channels)
    channels["accept"] = exact
    assert snapshot["accept"] == law and snapshot["passive"] == approx
    for invalid in (dict(unknown=exact), dict(training_loss=law), dict(passive=exact), dict(passive=law)):
        with pytest.raises(ValueError):
            f.ObserverFidelityMap(dict(channels, **invalid))
    for name in ("accept", "state", "training_loss", "draw", "passive"):
        for invalid in (f.Fidelity.bottom(), approx):
            if name != "passive" or invalid.kind == "BOTTOM":
                with pytest.raises(ValueError):
                    f.ObserverFidelityMap(dict(channels, **{name: invalid}))
    for invalid in ((), (("accept", exact),), (*channels.items(), ("state", law))):
        with pytest.raises(ValueError):
            f.ObserverFidelityMap(invalid)
    with pytest.raises(ValueError):
        f.ObserverFidelityMap(channels, policy_ceiling_mbpb=.5)


@pytest.mark.parametrize("source", ["draw", "commit"])
@pytest.mark.parametrize("sink", ["draft", "offer", "peek"])
def test_post_draw_peek_across_visits(source, sink):
    start = f.StochasticNode("source", role=source)
    relay = f.StochasticNode("relay", ("source",), visit_id=1, detached=True)
    end = f.StochasticNode("proposal", ("relay",), visit_id=2, role=sink)
    dag = f.StochasticTransitionDAG((end, start, relay))
    assert ("proposal", "post_draw_peek") in dag.dependency_violations()
    assert any("post_draw_peek" in error.detail for error in check_stochastic_dag(dag))
    assert not check_stochastic_dag(replace(dag, nodes=(start, relay, replace(end, parents=()))))


@pytest.mark.parametrize("source,sink,code", [
    ("draw", "offer", "post_draw_peek"), ("stopgrad", "training_loss", "stopgrad_leak"),
])
def test_same_visit_memory_relay(source, sink, code):
    slot = f.SlotSlice(3, "scratch_temp", nbytes=8)
    writer = f.StochasticNode("source", role=source, state_writes=(slot,))
    reader = f.StochasticNode("relay", state_reads=(replace(slot, offset=7),))
    consumer = f.StochasticNode("next", ("relay",), role=sink, visit_id=1)
    dag = f.StochasticTransitionDAG((reader, consumer, writer))
    assert dag.dependency_violations() == (("next", code),)
    assert dag.aggregate_fidelity().kind == "BOTTOM"
    assert any(code in v.detail for v in check_stochastic_dag(dag))
    for safe in ((replace(reader, state_reads=(replace(slot, offset=8),)), consumer, writer),
                 (reader, consumer, replace(writer, parents=("relay",)))):
        assert not check_stochastic_dag(f.StochasticTransitionDAG(safe))


@pytest.mark.parametrize("role", ["adjoint", "training_loss"])
@pytest.mark.parametrize("indirect", [False, True])
def test_detach_at_gradient_consumer(role, indirect):
    path = (f.StochasticNode("cut", role="stopgrad"),)
    if indirect:
        path += (f.StochasticNode("relay", ("cut",)),)
    consumer = f.StochasticNode("sink", (path[-1].node_id,), role=role)
    assert f.StochasticTransitionDAG((*path, consumer)).dependency_violations() == (("sink", "stopgrad_leak"),)
    assert not check_stochastic_dag(f.StochasticTransitionDAG((*path, replace(consumer, detached=True))))
    with pytest.raises(ValueError):
        replace(consumer, is_draft_only=True)


def test_role_draft_independent_rng():
    draft = f.StochasticNode("draft", role="draft", rng_domain=f.RngDomain("proposal", "independent_prng"))
    target = f.StochasticNode("target", ("draft",), verify_mode="rejection",
                              rng_domain=f.RngDomain("target", "independent_prng"))
    dag = f.StochasticTransitionDAG((draft, target))
    assert not check_stochastic_dag(dag)
    assert dag.aggregate_fidelity().kind == "P"
    conflict = replace(target, rng_domain=draft.rng_domain)
    assert "rng_lineage_conflict" in f.StochasticTransitionDAG((draft, conflict)).aggregate_fidelity().reason
    seed = f.StochasticNode("seed", rng_domain=draft.rng_domain)
    proposal = replace(draft, parents=("seed",))
    assert not check_stochastic_dag(f.StochasticTransitionDAG((seed, proposal, target)))
    bypass = replace(target, parents=("draft", "seed"))
    assert "rng_lineage_conflict" in f.StochasticTransitionDAG((seed, proposal, bypass)).aggregate_fidelity().reason


def test_cross_visit_read_tracks_only_unreplaced_bytes():
    slot = f.SlotSlice(1, "scratch_temp", nbytes=8)
    draw = f.StochasticNode("sample", role="draw", state_writes=(slot,))
    partial = f.StochasticNode("overwrite", visit_id=1, state_writes=(replace(slot, nbytes=4),))
    offer = f.StochasticNode("draft", visit_id=2, is_draft_only=True, state_reads=(slot,))
    dag = f.StochasticTransitionDAG((offer, partial, draw))
    assert dag.dependency_violations() == (("draft", "post_draw_peek"),)
    clean = replace(offer, state_reads=(replace(slot, nbytes=4),))
    assert not check_stochastic_dag(replace(dag, nodes=(draw, partial, clean)))


@pytest.mark.parametrize("role,phase", [("adjoint", "backward"), ("read", "training")])
def test_stopgrad_leak_across_visits(role, phase):
    stop = f.StochasticNode("stop", role="stopgrad")
    relay = f.StochasticNode("relay", ("stop",), visit_id=1)
    end = f.StochasticNode("consumer", ("relay",), visit_id=2, role=role, phase=phase)
    dag = f.StochasticTransitionDAG((stop, relay, end))
    assert ("consumer", "stopgrad_leak") in dag.dependency_violations()
    assert any("stopgrad_leak" in error.detail for error in check_stochastic_dag(dag))
    assert not check_stochastic_dag(replace(dag, nodes=(stop, replace(relay, detached=True), end)))


@pytest.mark.parametrize("role", ["draw", "accept", "commit", "training_loss"])
def test_active_observer_rejects_upstream_approximation(role):
    source = f.StochasticNode("value", fidelity=f.Fidelity.approx(.1))
    sink = f.StochasticNode("observer", ("value",), role=role)
    assert f.StochasticTransitionDAG((source, sink)).aggregate_fidelity().kind == "BOTTOM"


PREFIX = dsl.CodecProvenanceReceipt(2, "source", "lowered", "packed", "rows", True)


@pytest.mark.parametrize("field", ["l1_h", "l2_h", "l3_h", "coord_frame"])
def test_receipt_lineage(field):
    with pytest.raises(VerificationError):
        replace(PREFIX, **{field: " "})
    with pytest.raises(VerificationError):
        verify_codec_provenance_receipts((replace(PREFIX, **{field: "other"}),), expected=(PREFIX,))
    forged = replace(PREFIX)
    object.__setattr__(forged, field, "")
    with pytest.raises(VerificationError):
        verify_codec_provenance_receipts((forged,))


def test_prefix_receipt_write_and_wipe_veto():
    for invalid in (dict(slot_id=-1), dict(slot_id=True), dict(shared_prefix_ro=1)):
        with pytest.raises(VerificationError):
            replace(PREFIX, **invalid)
    overlay = dsl.DeploymentOverlay(codec_receipts=(PREFIX,))
    verify_codec_provenance_overlay(overlay, write_slots=(1,), wipe_slots=(0, 1))
    assert verify_codec_provenance_receipts((PREFIX,), expected=(PREFIX,)) == {2}
    with pytest.raises(VerificationError):
        verify_codec_provenance_receipts((PREFIX, replace(PREFIX, shared_prefix_ro=False)))
    for action in ("write_slots", "wipe_slots"):
        with pytest.raises(VerificationError, match="shared_prefix_ro"):
            verify_codec_provenance_overlay(overlay, **{action: (2,)})


WIPE = ep.WipeContract(((0, 0, 256), (1, 0, 128)), True, True)


def _plan(output_bytes=128, **options):
    slots = (ep.BufferSlot(0, "control", ep.StorageClass.CTRL_IO, 256),
             ep.BufferSlot(1, "out", ep.StorageClass.CTRL_IO, output_bytes),
             ep.BufferSlot(2, "prefix", ep.StorageClass.WEIGHT_RO, 128, wipe_on_exit=False))
    op = ep.CopyNode("read", 2, 0, 1, 0, 128)
    epoch = ep.EpochStep(0, False, ep.BarrierKind.NONE, (), (op,))
    return ep.build_execution_plan(1, slots, (epoch,), (), rcb_slot=0, out_slot=1, **options)


def test_prefix_tape():
    plan = _plan()
    assert plan == _plan(codec_receipts=(PREFIX,), wipe_contract=WIPE) == _plan(shared_prefix_slots=(2,))
    ep.verify_execution_plan(plan, codec_receipts=(PREFIX,), wipe_contract=WIPE)
    with pytest.raises(VerificationError, match="shared_prefix_ro"):
        _plan(shared_prefix_slots=(1,))
    written = replace(plan.epochs[0], ops=(ep.FillNode("clear", 2, 0, 128),))
    for bad in (replace(plan, wipe_slots=(0, 1, 2)), replace(plan, epochs=(written,))):
        with pytest.raises(VerificationError, match="shared_prefix_ro"):
            ep.verify_shared_prefix_ro(bad, codec_receipts=(PREFIX,))
        with pytest.raises(VerificationError):
            ep.verify_execution_plan(replace(bad, plan_digest=ep.compute_plan_digest(bad)),
                                     shared_prefix_slots=(2,))


def test_strict_cleanup_matches_real_tape():
    plan = _plan()
    for opts in (dict(strict_wipes=True), dict(codec_receipts=(PREFIX,)),
                 dict(wipe_contract=replace(WIPE, mil_tmp_wiped=False)),
                 dict(wipe_contract=replace(WIPE, mil_unload_wiped=False)),
                 dict(wipe_contract=replace(WIPE, wipe_spans=((0, 0, 256),))),
                 dict(wipe_contract=replace(WIPE, wipe_spans=(*WIPE.wipe_spans, (2, 0, 128))))):
        with pytest.raises(VerificationError):
            _plan(**opts)
        with pytest.raises(VerificationError):
            ep.verify_execution_plan(plan, **opts)
    unpadded = _plan(output_bytes=129)
    for opts in (dict(strict_wipes=True), dict(wipe_contract=WIPE, codec_receipts=(PREFIX,))):
        with pytest.raises(VerificationError):
            _plan(output_bytes=129, **opts)
        with pytest.raises(VerificationError):
            ep.verify_execution_plan(unpadded, **opts)


def test_lowering_and_overlay_lineage():
    lowering = replace(_lossy(.1).codec_lowerings[0], expected_codec_receipts=(PREFIX,))
    overlay = dsl.DeploymentOverlay(codec_lowerings=(lowering,), codec_receipts=(PREFIX,))
    verify_codec_provenance_overlay(overlay, expected_codec_receipts=(PREFIX,))
    for change in (dict(l1_h="new"), dict(coord_frame="columns"), dict(codec_name="changed"),
                   dict(shared_prefix_ro=False), dict(slot_id=1)):
        forged = replace(PREFIX, **change)
        with pytest.raises(VerificationError):
            verify_codec_provenance_overlay(overlay, expected_codec_receipts=(forged,))
        with pytest.raises(VerificationError):
            replace(overlay, codec_receipts=(forged,))
        with pytest.raises(VerificationError):
            _plan(codec_receipts=(forged,), expected_codec_receipts=(PREFIX,), wipe_contract=WIPE)
    for action in ("write_slots", "wipe_slots"):
        with pytest.raises(VerificationError, match="shared_prefix_ro"):
            verify_codec_provenance_overlay(overlay, alias_sets=((2, 3), (3, 4)), **{action: (4,)})
    with pytest.raises(VerificationError, match="alias"):
        verify_codec_provenance_receipts((PREFIX, replace(PREFIX, slot_id=3, shared_prefix_ro=False)),
                                         alias_sets=((2, 3),))


def test_physical_alias_write_and_wipe_veto():
    state = StateSlot("out", (32,), "float32", "recurrent", "episode", "overwrite", "prefix")
    model = ModelSpec("test", 128, 64, 1, 4096, 8, (), (state,), (), (), ())
    physical = lower(model)
    with pytest.raises(VerificationError, match="read-only weight aliases writable storage"):
        _plan(physical=physical)
    # Forge the physical tie after construction to exercise the independent prefix checks.
    plan = replace(_plan(), physical=physical)
    with pytest.raises(VerificationError, match="shared_prefix_ro"):
        ep.verify_execution_plan(plan, codec_receipts=(PREFIX,), wipe_contract=WIPE)
    # Remove the wipe to exercise the alias write check independently.
    with pytest.raises(VerificationError, match="write"):
        ep.verify_shared_prefix_ro(replace(plan, wipe_slots=(0,)), shared_prefix_slots=(2,))
    marked = replace(state, alias_group="shared_prefix_ro")
    with pytest.raises(VerificationError, match="shared_prefix_ro"):
        _plan(physical=lower(replace(model, state_slots=(marked,))))


def test_legacy_digest():
    plan = _plan()
    legacy = dict(bucket_m=1, rcb_slot=0, out_slot=1, ltw_slab_slot=-1, wipe_slots=[0, 1],
                  kernels=[], segments=[dict(kind="blit", start_epoch=0, end_epoch=1)],
                  slots=[dict(slot_id=i, name=name, nbytes=size, align=128, storage=storage,
                              dtype="uint8", shape=[], wipe_on_exit=i != 2)
                         for i, name, size, storage in ((0, "control", 256, "CTRL_IO"),
                                                       (1, "out", 128, "CTRL_IO"),
                                                       (2, "prefix", 128, "WEIGHT_RO"))],
                  epochs=[dict(epoch_id=0, concurrent=False, pre_barrier="NONE", barrier_slots=[],
                               ops=[dict(op_id="read", src_slot=2, src_off=0, dst_slot=1,
                                         dst_off=0, nbytes=128)])])
    data = json.dumps(legacy, sort_keys=True, separators=(",", ":")).encode()
    assert plan.plan_digest == ep.compute_plan_digest(plan) == sha256(data).hexdigest()


def test_all_writable_bytes_and_both_cleanup_paths():
    sizes = {"scratch": 256, "control": 128, "bus": 128, "prefix": 128}
    spans = (("scratch", 0, 128), ("scratch", 128, 128), ("control", 0, 128), ("bus", 0, 128))
    flags = dict(mil_tmp_wiped=True, mil_unload_wiped=True, shared_prefix_slots=("prefix",))
    verify = ep.verify_full_slot_wipe_coverage
    verify(sizes, spans, **flags)
    for size, duplicate in ((128, ((0, 0, 128), (0, 0, 128))),
                            (256, ((0, 0, 256), (0, 128, 128)))):
        with pytest.raises(VerificationError, match="overlap"):
            verify({0: size}, duplicate, mil_tmp_wiped=True, mil_unload_wiped=True)
    for missing in ("mil_tmp_wiped", "mil_unload_wiped"):
        with pytest.raises(VerificationError):
            verify(sizes, spans, **{k: v for k, v in flags.items() if k != missing})
    for invalid in (spans[1:], spans[:-1], (*spans, ("prefix", 0, 128)),
                    (*spans, ("bus", 0, 127)), (*spans, ("scratch", 1, 128))):
        with pytest.raises(VerificationError):
            verify(sizes, invalid, **flags)
    with pytest.raises(VerificationError):
        verify(dict(sizes, bus=129), (*spans[:-1], ("bus", 0, 129)), **flags)
