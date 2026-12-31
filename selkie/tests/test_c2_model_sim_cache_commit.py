"""Deployment specialization and proof-gated dispatch pricing."""
import ast
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import pytest

from selkie import model_sim as ms
from selkie.algebra import timeline
from selkie.algebra.fidelity import SlotSlice
from selkie.contracts import VerificationError
from selkie.dsl import AttentionTileContract, DeploymentOverlay, PrecisionContract
from selkie.lower.execution_plan import BufferSlot, PartitionProof, StorageClass
from selkie.models import qwen4_35b_a3b
from selkie.sim import SelkieSim


@pytest.fixture(scope="module")
def spec():
    return qwen4_35b_a3b()


@pytest.fixture(scope="module")
def sim():
    return SelkieSim(ms.resolve_profile("m5_ultra_80c"))


@pytest.fixture
def cache():
    ms._deployed_by_value.cache_clear()
    yield ms._deployed_by_value
    ms._deployed_by_value.cache_clear()


def _report(spec, overlay):
    report = ms.simulate_model(spec, "m5_ultra_80c", m=4, ctx=2048, host_us=-0.0, overlay=overlay)
    return json.dumps(report.to_dict(), sort_keys=True, allow_nan=False)


def test_fresh_overlays_reuse_one_summary(spec, cache, monkeypatch):
    def sample():
        start = perf_counter()
        report = _report(spec, DeploymentOverlay(precision=PrecisionContract()))
        return report, perf_counter() - start

    initial = ms._state_bytes.cache_info().misses
    expected, _ = sample()
    assert '"host_us": -0.0' in expected
    warm = []
    for _ in range(400):
        actual, elapsed = sample()
        assert actual == expected
        warm.append(elapsed)
    assert (cache.cache_info().misses, cache.cache_info().hits) == (1, 400)
    assert ms._state_bytes.cache_info().misses - initial == 1
    with monkeypatch.context() as patch:
        patch.setattr(ms, "_deployed_by_value", cache.__wrapped__)
        cold = [sample() for _ in range(5)]
    assert all(report == expected for report, _ in cold)
    assert median(warm) < median(elapsed for _, elapsed in cold)


def test_implicit_summary_and_invalid_overlay_bypass_cache(spec, cache):
    implicit = _report(spec, None)
    invalid = DeploymentOverlay()
    object.__setattr__(invalid, "attention_tiles", [])
    with pytest.raises(VerificationError):
        _report(spec, invalid)
    assert cache.cache_info().misses == cache.cache_info().hits == 0
    assert _report(spec, DeploymentOverlay(precision=PrecisionContract())) == implicit


def _tiled(size):
    tile = AttentionTileContract("l3.attention", 4, 1, sram_bytes=size)
    return DeploymentOverlay(attention_tiles=(tile,))


def test_overlay_sweep_keeps_sixteen_configs_resident(spec, cache):
    assert cache.cache_parameters() == {"maxsize": 32, "typed": True}
    for _ in range(2):
        for i in range(1, 17):
            _report(spec, _tiled(128 * i))
    info = cache.cache_info()
    assert (info.currsize, info.hits, info.misses) == (16, 16, 16)


def test_structural_hash_collision_and_nested_mutation(spec, sim, cache):
    def summary(overlay):
        return ms._deployed_summary(spec, overlay, sim.profile.knowledge, 4, None)

    a, b = _tiled(128), _tiled(128 + sys.hash_info.modulus * 128)
    assert hash(a) == hash(b) and a != b
    first, second = summary(a), summary(b)
    assert first is not second
    assert summary(a) is first and summary(b) is second
    # Even forced mutation of a frozen nested descriptor must leave the key intact.
    object.__setattr__(a.attention_tiles[0], "sram_bytes", 256)
    assert summary(a) is not first
    assert summary(_tiled(128)) is first
    assert cache.cache_info().misses == 3


@pytest.fixture(scope="module")
def certified(spec):
    proofs, capacities = [], {}
    for p in ms.extract_rank1_planes(spec):
        owners = tuple(range(p.heads))
        proofs.append(PartitionProof("head", p.slot_id, 0, p.nbytes, 4*p.dk*p.dv, owners, owners))
        capacities[p.slot_id] = p.nbytes
    return dict(partition_proofs=tuple(proofs), slot_capacities=capacities)


def test_head_slices_cover_every_state_slot(spec):
    planes = ms.extract_rank1_planes(spec)
    assert len(planes) == len({p.slot_id for p in planes}) == len({p.journal for p in planes}) == 30
    assert sum(p.heads for p in planes) == 960
    assert sum(p.nbytes for p in planes) == 62_914_560
    for p in planes:
        p.validate()
        cursor = 0
        for h in range(p.heads):
            end = cursor + p.dv*p.dk
            assert p.head_slice(h) == (cursor, end)
            assert p.head_byte_slice(h) == (4*cursor, 4*end)
            assert (4*end) % 128 == 0
            cursor = end
        assert 4*cursor == p.nbytes == spec.state_slots[p.slot_id].nbytes
        for h in (-1, p.heads):
            with pytest.raises(ValueError):
                p.head_slice(h)


def _assert_serial(plan):
    plan.validate()
    assert plan.proof_verified is False and plan.proof_reason
    assert plan.replay == plan.serial_replay
    assert plan.payload.groups == plan.residue.groups == plan.replay.groups == 1
    assert plan.unproven_parallel_credit_us == 0.0


def test_missing_proofs_and_scratch_overflow(spec, sim, certified):
    plan = ms.plan_disjoint_commit(spec, 4)
    _assert_serial(plan)
    report = ms.price_disjoint_commit(plan, sim)
    assert report.total_us == report.serial_total_us
    assert report.unproven_parallel_credit_us == 0.0
    forged = replace(plan, proof_verified=True, replay=replace(plan.replay, groups=960))
    with pytest.raises(ValueError):
        ms.price_disjoint_commit(forged, sim)
    _assert_serial(ms.plan_disjoint_commit(spec, 4, require_partition_proofs=False))
    _assert_serial(ms.plan_disjoint_commit(spec, 4, **certified, scratch_budget_bytes=4096))
    _assert_serial(ms.plan_disjoint_commit(spec, 4, **certified, line_bytes=131_072))


def test_invalid_commit_proofs_never_widen_replay(spec, certified):
    p, *tail = certified["partition_proofs"]
    capacities = certified["slot_capacities"]
    owners = p.element_owners
    for invalid in (
        None, replace(p, slot_id=9999), replace(p, base_offset=1),
        replace(p, grain_bytes=p.grain_bytes - 1), replace(p, cutoff=2),
        replace(p, element_owners=(1, *owners[1:])),
        replace(p, element_owners=(-1, *owners[1:])),
        replace(p, partition_ids=(*owners, 99)),
        replace(p, nbytes=p.nbytes - p.grain_bytes, element_owners=owners[:-1],
                partition_ids=owners[:-1]),
        replace(p, source_op_id="producer"),
    ):
        _assert_serial(ms.plan_disjoint_commit(spec, 4, partition_proofs=(invalid, *tail),
                                               slot_capacities=capacities))
    for proofs in (tuple(tail), (p, p, *tail), (p, replace(p, domain="other"), *tail)):
        _assert_serial(ms.plan_disjoint_commit(spec, 4, partition_proofs=proofs,
                                               slot_capacities=capacities))
    valid = (replace(p, source_op_id="producer"), *tail)
    assert ms.plan_disjoint_commit(spec, 4, partition_proofs=valid, slot_capacities=capacities,
                                   prior_op_ids={"producer"}).proof_verified
    _assert_serial(ms.plan_disjoint_commit(spec, 4, partition_proofs=(p, *tail),
                                           slot_capacities={**capacities, p.slot_id: p.nbytes - 1}))
    # Reject bool keys masquerading as integer slot IDs and malformed BufferSlot metadata.
    planes = ms.extract_rank1_planes(spec)
    bool_caps = {True if k == 1 else k: v for k, v in capacities.items()}
    _assert_serial(ms.plan_disjoint_commit(spec, 4, partition_proofs=certified["partition_proofs"],
                                           slot_capacities=bool_caps))
    dup_bufs = {pl.slot_id: BufferSlot(pl.slot_id, "shared", StorageClass.SCRATCH_TEMP, pl.nbytes)
                for pl in planes}
    _assert_serial(ms.plan_disjoint_commit(spec, 4, partition_proofs=certified["partition_proofs"],
                                           slot_capacities=dup_bufs))
    bad_align = {pl.slot_id: BufferSlot(pl.slot_id, pl.slot, StorageClass.SCRATCH_TEMP, pl.nbytes, align=1)
                 for pl in planes}
    _assert_serial(ms.plan_disjoint_commit(spec, 4, partition_proofs=certified["partition_proofs"],
                                           slot_capacities=bad_align))
    ro_bufs = {pl.slot_id: BufferSlot(pl.slot_id, pl.slot, StorageClass.WEIGHT_RO, pl.nbytes)
               for pl in planes}
    _assert_serial(ms.plan_disjoint_commit(spec, 4, partition_proofs=certified["partition_proofs"],
                                           slot_capacities=ro_bufs))
    good_bufs = {pl.slot_id: BufferSlot(pl.slot_id, pl.slot, StorageClass.SCRATCH_TEMP, pl.nbytes)
                 for pl in planes}
    assert ms.plan_disjoint_commit(spec, 4, partition_proofs=certified["partition_proofs"],
                                   slot_capacities=good_bufs).proof_verified


def _with_attrs(op, **attrs):
    return replace(op, attrs=tuple((dict(op.attrs) | attrs).items()))


def test_rank1_requires_unique_dense_tree_journals(spec):
    i = next(i for i, s in enumerate(spec.state_slots) if s.kind == "delta_state")
    for change in (dict(alias_group="shared"), dict(dtype="bf16"), dict(lifetime="round"),
                   dict(commit_rule="overwrite"), dict(shape=(1, 32, 64, 128))):
        slots = list(spec.state_slots)
        slots[i] = replace(slots[i], **change)
        with pytest.raises(ValueError):
            ms.extract_rank1_planes(replace(spec, state_slots=tuple(slots)))
    visit = spec.visits[0]
    delta = next(o for o in visit.ops if o.op.value == "GatedDeltaNet")
    output, journal = delta.outputs
    for bad in (_with_attrs(delta, tree=False),
                replace(delta, outputs=(output, replace(journal, strides=(1, 1, 1)))),
                replace(delta, outputs=(output, replace(journal, dtype="bf16")))):
        ops = tuple(bad if op is delta else op for op in visit.ops)
        with pytest.raises(ValueError):
            ms.extract_rank1_planes(replace(spec, visits=(replace(visit, ops=ops), *spec.visits[1:])))


def test_commit_structure_and_accounting_guards(spec, certified):
    for m in (0, -1, True, 1.5, 5):
        with pytest.raises(ValueError):
            ms.plan_disjoint_commit(spec, m)
    with pytest.raises(ValueError):
        ms.plan_disjoint_commit(spec, 4, updates_bytes=62_914_559)
    with pytest.raises(ValueError):
        ms.plan_disjoint_commit(spec, 4, updates_bytes=62_914_560)
    # Reject weight aliasing a delta_state slot.
    delta_slot = next(s for s in spec.state_slots if s.kind == "delta_state")
    pack = spec.weight_packs[0]
    aliased_pack = replace(pack, weights=(replace(pack.weights[0], name=delta_slot.name), *pack.weights[1:]))
    with pytest.raises(ValueError):
        ms.plan_disjoint_commit(replace(spec, weight_packs=(aliased_pack, *spec.weight_packs[1:])), 4, **certified)
    commit = spec.post_ops[-1]
    for bad in (replace(commit, weights=("w",)), replace(commit, inputs=()),
                replace(commit, state_writes=commit.state_writes * 2), spec.post_ops[-2]):
        with pytest.raises(ValueError):
            ms.plan_disjoint_commit(replace(spec, post_ops=(*spec.post_ops[:-1], bad)), 4)
    plan = ms.plan_disjoint_commit(spec, 4, **certified)
    for bad in (replace(plan, payload=replace(plan.payload, groups=2)),
                replace(plan, payload=ms.CommitDispatch(1, 0, 0, 0, 0)),
                replace(plan, updates_bytes=62_914_560, residue=ms.CommitDispatch(1, 0, 0, 0, 0)),
                replace(plan, residue=replace(plan.residue, read_bytes=0)),
                replace(plan, replay=replace(plan.replay, alu_ops=0)),
                replace(plan, proof_verified=False), replace(plan, unproven_parallel_credit_us=1.)):
        with pytest.raises(ValueError):
            bad.validate()


def test_timeline_requires_certified_exclusive_writes():
    proof = PartitionProof("head", 1, 0, 384, 128, (0, 1, 2), (0, 1, 2))
    writes = tuple(SlotSlice(1, "episode_rw", 128*i, 128) for i in range(3))
    tags = tuple(("head", i) for i in range(3))
    node = timeline.TimelineNode("commit", 0, "gpu", "lane", "queue", "cb", 0,
                                 write_slices=writes, write_partitions=tags, partition_proofs=(proof,))
    kwargs = dict(slot_capacities={1: 384, 2: 384})
    assert timeline.verify_disjoint_owner_commit(node, **kwargs) == (True, "verified")
    assert timeline.commit_owner_groups(node, requested_owners=3, **kwargs) == 3
    assert timeline.commit_owner_groups(node, requested_owners=3, slot_capacities=((1, 384),)) == 3
    assert timeline.commit_owner_groups(node, requested_owners=3, slot_capacities=((1, 128), (1, 384))) == 1
    # Each full-slot claim includes grains assigned to other owners.
    wide = replace(node, write_slices=(replace(writes[0], nbytes=384),) * 3)
    assert timeline.commit_owner_groups(wide, requested_owners=3, **kwargs) == 1
    for count in (False, 0, 1.5):
        with pytest.raises(ValueError):
            timeline.commit_owner_groups(node, requested_owners=count, **kwargs)
    for bad in (
        wide,
        replace(node, partition_proofs=()), replace(node, partition_proofs=(proof, proof)),
        replace(node, write_slices=(), write_partitions=()), replace(node, write_partitions=()),
        replace(node, write_partitions=tags[::-1]),
        replace(node, write_slices=writes[:1]*2, write_partitions=tags[:1]*2),
        replace(node, write_slices=(replace(writes[0], offset=1), *writes[1:])),
        replace(node, partition_proofs=(replace(proof, element_owners=(0, 1, 1)),)),
        replace(node, partition_proofs=(replace(proof, slot_id=2),)),
        replace(node, partition_proofs=(replace(proof, source_op_id="late"),)),
        replace(node, slot_slices=(SlotSlice(1, "episode_rw", 0, 384),)),
        replace(node, slot_slices=(SlotSlice(1, "episode_rw", 0, 384),), slot_partitions=(("head", 0),)),
    ):
        ok, reason = timeline.verify_disjoint_owner_commit(bad, **kwargs)
        assert not ok and reason
        assert timeline.commit_owner_groups(bad, requested_owners=3, **kwargs) == 1
    # Reject bool capacity keys, unaligned BufferSlots, and more requested owners than proven writers.
    ok, _ = timeline.verify_disjoint_owner_commit(node, slot_capacities={True: 384})
    assert not ok
    ok, _ = timeline.verify_disjoint_owner_commit(
        node, slot_capacities={1: BufferSlot(1, "s", StorageClass.SCRATCH_TEMP, 384, align=1)})
    assert not ok
    assert timeline.commit_owner_groups(node, requested_owners=4, **kwargs) == 1
    one_write = replace(node, write_slices=writes[:1], write_partitions=tags[:1])
    assert timeline.commit_owner_groups(one_write, requested_owners=1, **kwargs) == 1
    assert timeline.commit_owner_groups(one_write, requested_owners=2, **kwargs) == 1


def test_ordered_router_shapes(spec, sim):
    op = next(o for o in spec.ops if o.op.value == "TopKRouter")
    plan = ms.plan_ordered_router(op, spec, 4)
    plan.validate()
    scores, select = plan.scores, plan.select
    assert (scores.groups, scores.read_bytes, scores.write_bytes) == (256, 1_048_576 + 256*16_384, 4096)
    assert (select.groups, select.read_bytes, select.write_bytes) == (1, 4096, 256)
    assert scores.alu_ops == 4*256*(2*2048 + 8)
    assert select.alu_ops == 4*(256*9 + 6*8)
    assert ms.plan_ordered_router(_with_attrs(op, norm="softmax"), spec, 4).select.alu_ops == 4*256*15
    for phase in (scores, select):
        assert phase.launches == phase.barriers == 1
    report = ms.price_ordered_router(plan, sim)
    assert report.extra_launch_us == sim.profile.issue_us + sim.profile.serial_drain_us
    assert report.total_us == pytest.approx(report.scores_us + report.select_us + report.extra_launch_us)
    assert report.dram_bytes == scores.issued_bytes + select.issued_bytes
    maximum = plan.source_bytes + plan.weight_bytes
    assert ms.price_ordered_router(plan, sim, hit_bytes=maximum).dram_bytes == report.dram_bytes - maximum
    for hit in (-1, maximum + 1):
        with pytest.raises(ValueError):
            ms.price_ordered_router(plan, sim, hit_bytes=hit)
    assert ms.plan_ordered_router(op, spec, 5) is None
    assert ms.plan_ordered_router(op, spec, 4, max_score_bytes=4095) is None
    with pytest.raises(ValueError):
        replace(plan, max_score_bytes=4095).validate()
    for bad in (_with_attrs(op, lpt=True), _with_attrs(op, norm="other"), _with_attrs(op, E=255),
                replace(op, inputs=op.inputs*2), replace(op, outputs=op.outputs[::-1])):
        assert ms.plan_ordered_router(bad, spec, 4) is None
    packs = tuple(replace(pack, weights=tuple(replace(w, shape=(256, 32, 64))
                                             if w.name in op.weights else w for w in pack.weights))
                  for pack in spec.weight_packs)
    assert ms.plan_ordered_router(op, replace(spec, weight_packs=packs), 4) is None


def test_commit_and_router_reconciliation(spec, sim, certified):
    plan = ms.plan_disjoint_commit(spec, 4, **certified, scratch_budget_bytes=4112)
    plan.validate()
    assert plan.proof_verified is True
    assert plan.payload.groups == plan.residue.groups == plan.serial_replay.groups == 1
    assert plan.replay.groups == 960 and plan.journal_bytes == 3_947_520
    assert (plan.payload.read_bytes, plan.payload.write_bytes) == (5_098_512, 16)
    assert plan.payload.alu_ops == 4*plan.payload.issued_bytes
    assert plan.updates_bytes == 64_505_364
    assert plan.residue.read_bytes == plan.residue.write_bytes == 1_590_804
    assert plan.replay.read_bytes == plan.replay.write_bytes + plan.journal_bytes == 66_862_080
    assert plan.replay.alu_ops == 3*(62_914_560 // 4)*4
    assert plan.replay.scratch_rw_bytes == 762_869_760
    cold = ms.price_disjoint_commit(plan, sim)
    price = ms.price_disjoint_commit(plan, sim, payload_hit_bytes=16)
    assert price.proof_verified and price.replay_groups == 960
    assert price.unproven_parallel_credit_us == 0.0
    assert price.dram_bytes == cold.dram_bytes - 16 == 138_056_760
    assert price.replay_us == cold.replay_us
    assert price.scratch_per_group_bytes == plan.scratch_bytes == 4112
    assert price.extra_launch_us == 2*(sim.profile.issue_us + sim.profile.serial_drain_us)
    shared = price.payload_us + price.residue_us + price.extra_launch_us
    assert price.total_us == pytest.approx(shared + price.replay_us)
    assert price.serial_total_us == pytest.approx(shared + price.serial_replay_us)
    assert price.serial_total_us > price.total_us
    for hit in (-1, plan.payload.read_bytes + 1):
        with pytest.raises(ValueError):
            ms.price_disjoint_commit(plan, sim, payload_hit_bytes=hit)
    routers = [ms.plan_ordered_router(o, spec, 4) for o in spec.ops if o.op.value == "TopKRouter"]
    assert len(routers) == 40
    cold_routers = [ms.price_ordered_router(r, sim) for r in routers]
    warm_routers = [ms.price_ordered_router(r, sim, hit_bytes=r.source_bytes) for r in routers]
    assert sum(r.dram_bytes for r in warm_routers) == 40 * (5_251_328 - 16_384)
    print(json.dumps(dict(payload_us=price.payload_us, residue_us=price.residue_us,
                          replay_us=price.replay_us, serial_replay_us=price.serial_replay_us,
                          extra_launch_us=price.extra_launch_us, commit_total_us=price.total_us,
                          commit_serial_total_us=price.serial_total_us, dram_bytes=price.dram_bytes,
                          router_40_total_us=sum(r.total_us for r in cold_routers),
                          router_40_source_hit_us=sum(r.total_us for r in warm_routers),
                          unproven_parallel_credit_us=price.unproven_parallel_credit_us), allow_nan=False))


def test_standalone_imports():
    root = Path(__file__).resolve().parents[1]
    forbidden = {"_".join(("exper", "iments")), "_".join(("tech", "tree", "transfers"))}
    for path in (root / "model_sim.py", root / "algebra/timeline.py", Path(__file__)):
        text = path.read_text()
        for word in forbidden:
            assert word not in text
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            assert all(module.split(".")[0] not in forbidden for module in modules)
