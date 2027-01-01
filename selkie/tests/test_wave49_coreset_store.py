"""Canonical reduction, untrusted storage boundaries and immutable export."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
import json
import os
import random
import stat
import sys

import numpy as np
import pytest

from selkie.learn_math import (Design, FamilySpec, Observation, RosterEntry, StratifiedBucketCoreset,
                               W_SCALE, Y_SCALE, canonical_json, digest_json, evidence_from_dict,
                               evidence_to_dict, eviction_bound, fit_affine, merge, quantize, split_mass,
                               summarize)
from selkie.runtime.learn_contracts import (Campaign, Control, DecisionRecord, GaussianBlock, LifetimeLedger,
                                           LocalPhysicsPosterior, MonitorRecord, Wave56Snapshot)
from selkie.runtime.learn_fit import fit_posterior
from selkie.runtime.learn_store import LearnStore
from selkie.target import LearnKey, SkuFingerprint, SYNTHETIC_M5U_PROFILE


K = LearnKey("0.3.0", "a"*64, "13.4.1", "b"*64)
D = Design((FamilySpec("gemm", ("x", "y"), (1., 1.)),), 2, key_digest=K.digest)
ID = digest_json


def row(group, design=(1., 0.), response=.1, weight=1.):
    return Observation("gemm", ID(group), ID(0), design, response, weight)


def encoded(evidence):
    return canonical_json(evidence_to_dict(evidence, K, design=D))


def test_key_geometry_and_abi():
    p = SYNTHETIC_M5U_PROFILE
    sku = SkuFingerprint.from_target_profile(p)
    assert tuple(f.name for f in fields(sku)) == (
        "vendor", "arch", "norm_device_name", "n_cores", "l2_bytes", "driver_major")
    assert SkuFingerprint.from_dict(sku.to_dict()) == sku
    dev = replace(p.key, backend="metal4")
    def live(device):
        return LearnKey.from_live(sku, device, selkie_version="0.3", driver_version="1.2",
                                  toolchain_digest=ID(1), ram_bytes=p.ram_bytes, topology_digest=ID(2))
    key = live(dev)
    assert key == LearnKey.from_dict(key.to_dict()) == live(replace(dev, device_uuid="new", os_build="other"))
    assert key.digest == digest_json(key.to_dict())
    assert key.compiler_hash == ID((dev.compiler, dev.runtime, dev.sdk, dev.flags, dev.abi,
                                    dev.probe_rev, ID(1), "", "wave49.v1"))
    assert key.sku_fingerprint == ID((sku.device_key_sha256, dev.backend, dev.dies, dev.partition,
                                      p.ram_bytes, ID(2)))
    assert live(replace(dev, flags=("-O2",))) != key
    with pytest.raises(ValueError):
        live(p.key)
    for extra in (dict(driver_version=" "), dict(selkie_version="x\n"), dict(sku_fingerprint="A"*64),
                  dict(compiler_hash="0"*63), dict(driver_version="é"*65), dict(uuid="abc")):
        with pytest.raises(ValueError):
            LearnKey.from_dict(key.to_dict() | extra)


def test_merges_across_shards_and_permutations():
    rng = random.Random(490101)
    rows = [row(i % 11, (i % 11 / 2, 1.), rng.choice([.012, 8., -.03, rng.uniform(-.1, .1)]),
                rng.uniform(.1, 10)) for i in range(350)]
    expected = summarize(rows, design=D)
    for seed in range(4901, 4921):
        random.Random(seed).shuffle(rows)
        assert encoded(summarize(rows, design=D)) == encoded(expected)
    parts = [summarize(rows[i::17], design=D) for i in range(17)]
    def combine(a, b):
        return merge(a, b, design=D)
    for _ in range(220):
        a, b, c = rng.sample(parts, 3)
        assert combine(a, b) == combine(b, a)
        assert combine(combine(a, b), c) == combine(a, combine(b, c))
        tree = parts.copy()
        while len(tree) > 1:
            i = rng.randrange(len(tree))
            x = tree.pop(i)
            j = rng.randrange(len(tree))
            tree[j] = combine(x, tree[j])
        assert tree[0] == expected


def test_four_anchors_and_partial_roster():
    rows = [row(name, v) for name, v in zip("ABCD", [(3, 3), (0, 4), (4, 1), (0, 5)])]
    for order in (rows, rows[::-1]):
        state = StratifiedBucketCoreset(D)
        for r in order:
            state.add(r)
        assert {b.group_id for b in state.to_evidence().buckets} == {ID("D"), ID("A")}
        assert state.evicted_mass("gemm") == 2*W_SCALE
    weak = replace(rows[0], schedule_id=ID(1), design=(.01, 0.))
    roster = tuple(RosterEntry(r.family, r.group_id, r.schedule_id, r.design) for r in (rows[0], weak))
    design = replace(D, roster=roster)
    a = summarize([weak, *rows[1:]], design=design)
    b = summarize([rows[0]], design=design)
    assert merge(a, b, design=design) == summarize(rows+[weak], design=design)
    assert len(a.buckets) == 2 and len(merge(a, b, design=design).buckets) == 3


def test_starvation_and_certificate():
    design = Design((FamilySpec("gather", precision=(1/.60**2,)), FamilySpec("stream", precision=(1/.15**2,))))
    rows = [Observation(f, ID(i), ID(0), (1.,), .05) for f, n in (("gather", 100), ("stream", 8))
            for i in range(n)]
    rows += [Observation("physical", ID(i), ID(0), tuple(np.eye(4)[i % 4]), .01) for i in range(8)]
    e = summarize(rows, design=design)
    assert e.evicted_mass("physical") == e.evicted_mass("stream") == 0
    assert e.evicted_mass("gather") == 36*W_SCALE
    fixtures = [row(i, (i, 1.), .01*i, .5) for i in range(6)] + [row(5, (5, 1.), .054)]
    small = summarize(fixtures, design=D)
    def solve(A, y, w):
        return fit_affine(A, y, w, [1., 1.], [-1.]*2, [1.]*2).u
    full = solve([r.design for r in fixtures], [r.response for r in fixtures], [r.weight for r in fixtures])
    cells = [(np.array(b.design_q)/Y_SCALE, c.moments.response, c.moments.W/W_SCALE)
             for b in small.buckets for c in b.cells]
    assert np.linalg.norm(solve(*zip(*cells))-full) <= eviction_bound(small, design=D)["gemm"] + 1e-10


def test_every_knot_and_outlier():
    assert [quantize(x/Y_SCALE) for x in (-1.5, -.5, .5, 1.5)] == [-2, 0, 0, 2]
    for i in range(129):
        for offset in (-1, 0, 1):
            y = -Y_SCALE + i*(Y_SCALE//64) + offset
            for w in (1, 3, W_SCALE, W_SCALE+7, Y_SCALE):
                pieces = split_mass(y, w)
                assert sum(v for _, v in pieces) == w
                assert all(0 <= j <= 129 and v > 0 for j, v in pieces)
                if 0 < i < 127 and w == Y_SCALE:
                    assert sum((j-1)*v for j, v in pieces) == (y+Y_SCALE)*64
    clean = summarize([row(0, response=.034)], design=D)
    dirty = summarize([row(0, response=.034), row(0, response=8.)], design=D)
    assert dirty.buckets[0].cells[:-1] == clean.buckets[0].cells
    tail = dirty.buckets[0].cells[-1]
    assert tail.bin_id == 129 and tail.moments.response == 8.
    for x in (float("nan"), float("inf"), 1e20):
        with pytest.raises(ValueError):
            summarize([row(1, response=x)], design=D)


def reseal(d):
    d["payload_sha256"] = ID({k: v for k, v in d.items() if k != "payload_sha256"})
    return d


def test_closed_evidence_and_privacy():
    e = summarize([row(0)], design=D)
    wire = encoded(e)
    assert evidence_from_dict(json.loads(wire), key=K, design=D) == e
    for field in ("prompt", "tokens", "model_name", "weights", "device_uuid", "static_attrs",
                  "record", "raw_us", "CounterSample", "exception"):
        for level in range(4):
            d = json.loads(wire)
            b = d["buckets"][0]
            [d, d["key"], b, b["cells"][0]][level][field] = {"private": 0}
            with pytest.raises(ValueError):
                evidence_from_dict(reseal(d), design=D)
    for patch in (dict(W="1"*257), dict(n=True), dict(bin_id=130), dict(W="0"), dict(Q="0"),
                  dict(W="01"), dict(M="-0"), dict(M="1"*254)):
        d = json.loads(wire)
        d["buckets"][0]["cells"][0].update(patch)
        with pytest.raises(ValueError):
            evidence_from_dict(reseal(d), design=D)
    for level in ("cells", "buckets", "total_weight"):
        d = json.loads(wire)
        (d["buckets"][0] if level == "cells" else d)[level] *= 2
        with pytest.raises(ValueError):
            evidence_from_dict(reseal(d), design=D)


def test_store_permissions_atomicity_and_lifetime(tmp_path, monkeypatch):
    root = tmp_path/"learn"
    with LearnStore.open(K, root=root, readonly=True) as reader:
        assert not reader.read_evidence().buckets and reader.read_control().generation == 0
        with pytest.raises(PermissionError):
            reader.reserve_comparison(ID(0))
    assert not root.exists()
    calls = []
    sync, publish = os.fsync, os.replace
    def trace(fd):
        calls.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        sync(fd)
    def move(*args, **kwargs):
        calls.append("rename")
        return publish(*args, **kwargs)
    monkeypatch.setattr(os, "fsync", trace)
    monkeypatch.setattr(os, "replace", move)
    e = summarize([row(0)], design=D)
    with LearnStore.open(K, root=root) as store:
        assert store.merge_evidence(e, design=D) == e
        if sys.platform != "win32":
            assert calls[-3:] == ["file", "rename", "dir"]
        else:
            assert calls[-2:] == ["file", "rename"]
        assert store.read_evidence() == e
        assert store.reserve_comparison(ID(0)) == 1
        assert store.compare_exchange_control(0, Control(K.digest, 1))
        assert not store.compare_exchange_control(0, Control(K.digest, 1))
        store.quarantine(ID(0), "SAFETY_FAILED")
        with pytest.raises(ValueError):
            store.quarantine(ID(1), "some private log")
        if sys.platform != "win32":
            for p in [root, *root.rglob("*")]:
                assert stat.S_IMODE(p.stat().st_mode) == (0o700 if p.is_dir() else 0o600)
        def fail(*args, **kw):
            raise OSError("interrupted")
        monkeypatch.setattr(os, "replace", fail)
        with pytest.raises(OSError):
            store.merge_evidence(e, design=D)
        assert store.read_evidence() == e and not list(root.rglob(".tmp-*"))
        monkeypatch.setattr(os, "replace", move)
    with LearnStore.open(replace(K, driver_version="2"), root=root) as other:
        assert other.reserve_comparison(ID(1)) == 2
        ledger = root/"lifetime.json"
        for bad in ("{}", "null", '{"last_reserved":-1}'):
            ledger.write_text(bad)
            with pytest.raises(ValueError):
                other.reserve_comparison(ID(1))
            assert ledger.read_text() == bad
        ledger.unlink()
    with LearnStore.open(K, root=root) as store:
        with pytest.raises(ValueError):
            store.reserve_comparison(ID(0))


def test_symlinks_and_table_guard(tmp_path, monkeypatch):
    tables = tmp_path/"selkie"/"tables"
    tables.mkdir(parents=True)
    link = tmp_path/"link"
    link.symlink_to(tables)
    for path in (tables, tables/"new", tmp_path/"x"/".."/"selkie"/"tables", link, link/"new"):
        with pytest.raises((OSError, ValueError)):
            LearnStore.open(K, root=path)
    monkeypatch.setenv("SELKIE_LEARN_DIR", "relative")
    with pytest.raises(ValueError):
        LearnStore.open(K)
    root = tmp_path/"learn"
    root.mkdir(mode=0o755)
    if sys.platform != "win32":
        root.chmod(0o755)
        with pytest.raises(PermissionError):
            LearnStore.open(K, root=root)
        root.chmod(0o700)
    with LearnStore.open(K, root=root) as store:
        ns = root/K.digest
        ns.rename(root/"old")
        ns.symlink_to(tables)
        with pytest.raises(OSError):
            store.merge_evidence(summarize([row(1)], design=D), design=D)
    assert not list(tables.iterdir())


def test_concurrent_writers_reread_and_caps(tmp_path):
    delta = summarize([row(0)], design=D)
    def update(i):
        with LearnStore.open(K, root=tmp_path) as store:
            store.merge_evidence(delta, design=D)
            return store.reserve_comparison(ID(i))

    with ThreadPoolExecutor(max_workers=4) as workers:
        assert sorted(workers.map(update, range(12))) == list(range(1, 13))
    with LearnStore.open(K, root=tmp_path) as store:
        assert store.read_evidence(design=D) == summarize([row(0)]*12, design=D)
        for name, limit, read in (("control", 1, store.read_control), ("evidence", 16, store.read_evidence)):
            path = tmp_path/K.digest/(name+".v1.json")
            with path.open("wb") as stream:
                stream.truncate(limit*1024**2+1)
            path.chmod(0o600)
            with pytest.raises(ValueError, match="too large"):
                read()


def test_malformed_files_fail_closed(tmp_path):
    with LearnStore.open(K, root=tmp_path) as store:
        e = summarize([row(0)], design=D)
        store.merge_evidence(e, design=D)
        path = tmp_path/K.digest/"evidence.v1.json"
        valid = json.loads(path.read_text())
        for bad in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":'+'1'*257+'}',
                    canonical_json(valid | dict(payload_sha256="a"*64)),
                    canonical_json(reseal(valid | dict(schema="selkie.learn.evidence.v2")))):
            path.write_text(bad)
            with pytest.raises(ValueError):
                store.merge_evidence(e, design=D)
            assert path.read_text() == bad
        for tomb in (path.parent/"quarantine").iterdir():
            assert set(json.loads(tomb.read_text())) == {"digest", "schema_rev", "reason"}


def test_control_and_export(tmp_path):
    campaign = Campaign(1, *[ID(i) for i in range(5)], .01, .25, 3, (0., -.2, 1., 2.), "pending")
    monitor = MonitorRecord(ID(0), ID(1), ID(2), .01, .01, .002, .1, 0., 3, "active")
    decision = DecisionRecord(1, ID(0), ID(1), None, 1., None, None, "unavailable", None, "pending", 1, .3)
    control = Control(K.digest, 1, (campaign,), (monitor,), ((ID(1), ID(2), "ROLLBACK", 1),), (decision,))
    assert Control.from_dict(control.to_dict()) == control
    assert LifetimeLedger.from_dict(LifetimeLedger(12).to_dict()) == LifetimeLedger(12)
    with LearnStore.open(K, root=tmp_path) as store:
        assert store.compare_exchange_control(0, control)
        with pytest.raises(ValueError):
            store.compare_exchange_control(1, Control(K.digest, 2))
    with pytest.raises(ValueError):
        replace(control, campaigns=tuple(replace(campaign, comparison_index=i+1) for i in range(33)))
    with pytest.raises(ValueError):
        replace(control, decisions=tuple(replace(decision, index=i) for i in range(257)))
    posterior = fit_posterior(summarize([row(0)], design=D), key=K, design=D, profile=SYNTHETIC_M5U_PROFILE)
    snapshot = Wave56Snapshot.from_posterior(posterior, (decision,))
    assert Wave56Snapshot.from_dict(json.loads(canonical_json(snapshot.to_dict()))) == snapshot
    for cov in (((1., .1), (0., 1.)), ((1., 0.), (0., -1e-9)), ((1., 0.), (0., np.inf))):
        with pytest.raises(ValueError):
            GaussianBlock(("x", "y"), (0., 0.), cov)
    export = LocalPhysicsPosterior.from_posterior(posterior)
    assert export.posteriors["gemm"].u_cov_spd == posterior.families[0].marginal_covariance
    with pytest.raises(TypeError):
        export.posteriors["new"] = None
