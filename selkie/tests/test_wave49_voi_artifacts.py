"""Bundle lookahead, read-only kink weights and untrusted executable storage."""
from dataclasses import replace
from hashlib import sha256
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.learn_math import digest_json
from selkie.runtime.learn_artifacts import ArtifactCache, artifact_key, get_or_compile
from selkie.runtime.learn_contracts import (
    AcquisitionRequest, ArtifactManifest, CompileGroup, CompileRequest, Experiment, GaussianBlock, Posterior,
)
from selkie.runtime.learn_store import LearnStore
from selkie.runtime.learn_voi import (
    extract_kink_priorities, marginal_bundle_cost, phase1_info_gain, phase2_kg_gain,
    select_bundle, select_with_policy,
)
from selkie.target import LearnKey, SkuFingerprint, SYNTHETIC_M5U_PROFILE


D = "a"*64
KEY = LearnKey("0.3", D, "12", "b"*64)
POSTERIOR = Posterior(KEY, D, GaussianBlock(("r", "w", "l", "b"), (0.,)*4,
                                          tuple(map(tuple, np.eye(4).tolist()))), (), True, ())
REQUEST = CompileRequest(KEY, D, "c"*64, "d"*64, "cuda_cute")
PAYLOAD = b"compiled"


def exp(name, features=(1.,), executables=("shared",), **opts):
    return replace(Experiment(name, D, digest_json(name), "gemm", 1, executables, features,
                              1., 10., 1., 0., True), **opts)


def group(name="shared", price=1.):
    return CompileGroup(name, price, 0., False)


@pytest.mark.parametrize("n", [2, 3, 8, 32, 128])
def test_prefix_lookahead_beats_decoy(n):
    basis = np.eye(n + 1)
    shared = [exp(f"a{i:03}", tuple(basis[i])) for i in range(n)]
    decoy = exp("decoy", tuple(basis[n]), ("decoy",))
    groups = (group(price=n), group("decoy", n-1))
    items = [decoy, *shared]
    by_id = {g.digest: g for g in groups}
    costs = [marginal_bundle_cost([a], by_id, set())[1] for a in items]
    # Equal singleton gains. The cheaper decoy leaves too little for even one shared item.
    greedy = items[np.argmin(costs)]
    assert greedy is decoy and min(costs[1:]) > 2*n - costs[0]
    optimum = n*math.log(2)
    assert phase1_info_gain([greedy], basis)/optimum == pytest.approx(1/n)
    b = select_bundle(items, groups, POSTERIOR, remaining_s=2*n, completed=set(), phase="phase1")
    assert b.experiments == tuple(a.experiment_id for a in shared)
    assert b.predicted_cost_s == 2*n and b.expected_gain/optimum == pytest.approx(1.)


def test_overlap_budget_ties_and_policy():
    groups = (group("a", 5), CompileGroup("b", 10, 2, True), group("c", 3))
    exps = (exp("a", executables=("a", "b"), verification_cost_s=.5),
            exp("b", executables=("b", "c")))
    by_id = {g.digest: g for g in groups}
    assert marginal_bundle_cost(exps, by_id, {"a"}) == (("b", "c"), 7.5)
    assert marginal_bundle_cost(exps, by_id, set()) == (("a", "b", "c"), 12.5)
    request = AcquisitionRequest(exps, groups, POSTERIOR, 6., frozenset())
    choice = select_with_policy(request, backend_qualified=False)
    assert choice.policy_used == "random_fallback" and choice.bundle.experiments == ("b",)
    assert choice == select_with_policy(request, backend_qualified=False)
    assert select_with_policy(replace(request, remaining_s=5.), backend_qualified=True).bundle is None
    opened = replace(request, remaining_s=4., completed=frozenset({"a"}))
    assert select_with_policy(opened, backend_qualified=True).bundle.executables == ("c",)
    items = [exp("z"), exp("a"), exp("bad", legal=False), exp("missing", executables=("missing",))]
    b = select_bundle(items, [group()], POSTERIOR, completed=set(), remaining_s=2, phase="phase1")
    assert b.experiments == ("a",)


def test_stratum_anchor_and_kink_priorities():
    items = [exp("done"), exp("local", (100.,)), exp("new", (0.,), family="attn"),
             exp("expensive", family="attn", invocation_cost_s=2.)]
    b = select_bundle(items, [group()], POSTERIOR, remaining_s=3., completed={"done"})
    assert b.experiments == ("new",)
    record = SimpleNamespace(sku_id="sku", workload_digest=D, knobs_by_batch=(),
                             kink_report=SimpleNamespace(flagged_batches=(1,)),
                             excess_us_by_batch=((1, 10.), (2, 30.)))
    before = repr(record)
    weights, reasons = extract_kink_priorities(record, predicted_us_by_batch={1: 10.},
                                               expected_sku_id="sku", expected_workload_digest=D)
    assert weights == {1: .5} and not reasons and before == repr(record)
    for kwargs in (dict(expected_sku_id="other"), dict(expected_workload_digest="b"*64)):
        assert not extract_kink_priorities(record, **kwargs)[0]
    exps = [exp("a", batch=2), exp("b", (-1.,), batch=1)]
    def kg(weights):
        return phase2_kg_gain(exps, exps, POSTERIOR, kink_weights=weights, fantasies=128,
                              rng=np.random.default_rng(4904))
    assert kg(weights) > kg({}) > 0
    record.excess_us_by_batch = ((1, math.nan),)
    assert not extract_kink_priorities(record)[0]


def digest(req=REQUEST):
    return artifact_key(req.key, schedule_digest=req.schedule_digest, source_digest=req.source_digest,
                        abi_digest=req.abi_digest, backend=req.backend)


def manifest(key=KEY):
    return ArtifactManifest(key.digest, D, "c"*64, "d"*64, sha256(PAYLOAD).hexdigest(),
                            "cuda_cute", "cubin", len(PAYLOAD))


def test_key_invalidation_and_cache_integrity(tmp_path):
    cache = ArtifactCache(tmp_path / "cache")
    path = cache.put(manifest(), PAYLOAD, key_obj=KEY)
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600 and path.parent.stat().st_mode & 0o777 == 0o700
    assert cache.load(KEY, digest()) == (manifest(), PAYLOAD)
    with LearnStore.open(KEY, root=cache.root) as store:
        assert store.reserve_comparison(D) == 1
    for name in ("abi_digest", "schedule_digest", "source_digest", "backend"):
        value = "metal4" if name == "backend" else digest_json("dtype")
        assert cache.load(KEY, digest(replace(REQUEST, **{name: value}))) is None
    for field in ("driver_version", "compiler_hash", "sku_fingerprint"):
        key = replace(KEY, **{field: digest_json("changed")})
        assert cache.load(key, digest()) is None
    path.write_bytes(b"tampered")
    assert cache.load(KEY, digest()) is None
    cache.put(manifest(), PAYLOAD)
    meta = path.with_suffix(".json")
    data = json.loads(meta.read_bytes())
    data["extra"] = 1
    data["payload_sha256"] = digest_json({k: v for k, v in data.items() if k != "payload_sha256"})
    meta.write_text(json.dumps(data))
    assert cache.load(KEY, digest()) is None
    meta.write_text("{")
    assert cache.load(KEY, digest()) is None


def test_live_identity_includes_flags_topology_and_dtype(tmp_path):
    p = SYNTHETIC_M5U_PROFILE
    dev = replace(p.key, backend="cuda_cute")
    def live(device=dev, topology=D):
        return LearnKey.from_live(SkuFingerprint.from_target_profile(p), device, selkie_version="1",
                                  driver_version="12", toolchain_digest=D, ram_bytes=p.ram_bytes,
                                  topology_digest=topology)
    cache = ArtifactCache(tmp_path)
    cache.put(manifest(live()), PAYLOAD)
    for key in (live(replace(dev, flags=("-O2",))), live(topology=digest_json("mig")),
                live(replace(dev, abi=dev.abi+1)), live(replace(dev, flags=("-DTYPE=fp16",)))):
        assert cache.load(key, digest(replace(REQUEST, key=key))) is None


def test_unsafe_paths(tmp_path):
    for root in (tmp_path/"selkie"/"tables"/"bad", tmp_path/".."/"other", str(tmp_path) + "/\0"):
        with pytest.raises(ValueError):
            ArtifactCache(root)
    link = tmp_path/"link"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(OSError):
        ArtifactCache(link/"bad").put(manifest(), PAYLOAD)
    cache = ArtifactCache(tmp_path/"private")
    path = cache.put(manifest(), PAYLOAD)
    path.unlink()
    path.symlink_to(tmp_path/"other")
    assert cache.load(KEY, digest()) is None


def test_deadline_and_reverification(tmp_path):
    cache = ArtifactCache(tmp_path)
    calls = []
    def build(request, *, deadline_ns):
        calls.append("compile")
        return PAYLOAD, ()
    def verify(m, payload):
        calls.append("verify")
        return m == manifest() and payload == PAYLOAD
    opts = dict(cache=cache, compile_fn=build, format_name="cubin", verify_fn=verify, clock_ns=lambda: 1)
    with pytest.raises(TimeoutError, match="deadline_exceeded"):
        get_or_compile(REQUEST, deadline_ns=1, **opts)
    assert not calls
    assert not get_or_compile(REQUEST, deadline_ns=2, **opts).cached
    assert get_or_compile(REQUEST, deadline_ns=2, **opts).cached
    assert calls == ["compile", "verify", "verify"]
    results = iter((False, True))
    opts["verify_fn"] = lambda *_: next(results)
    assert not get_or_compile(REQUEST, deadline_ns=2, **opts).cached
    def reject(*args):
        raise ValueError("invalid binary")
    opts["verify_fn"] = reject
    with pytest.raises(ValueError, match="invalid binary"):
        get_or_compile(REQUEST, deadline_ns=2, **opts)
    assert calls.count("compile") == 3
    for payload in (b"", b"\x80\x04x", b"\x80\x05x", "bytes"):
        opts["compile_fn"] = lambda *a, **kw: (payload, ())
        with pytest.raises(ValueError):
            get_or_compile(replace(REQUEST, source_digest=D), deadline_ns=2, **opts)


@pytest.mark.parametrize("inventory", [False, True])
def test_cache_binding_inventory_is_authoritative(tmp_path, inventory):
    from selkie.runtime.learn_contracts import CandidateRef

    cache = ArtifactCache(tmp_path)
    experiment = exp("workload")
    request = replace(REQUEST, experiments=(experiment,))
    ref = CandidateRef(D, experiment.schedule_digest, digest(request), True)
    refs = (ref,) if inventory else ()
    builds = []
    def compile_fn(request, **kwargs):
        builds.append(request)
        return PAYLOAD, refs
    def fetch(req=request):
        return get_or_compile(req, cache=cache, deadline_ns=2, clock_ns=lambda: 1,
                              compile_fn=compile_fn, format_name="cubin",
                              verify_fn=None if inventory else lambda *args: True)

    assert fetch().candidates == refs
    assert fetch().cached and fetch().candidates == refs
    for other in (replace(experiment, legal=False), replace(experiment, context_digest=digest_json("elsewhere")),
                  replace(experiment, schedule_digest=digest_json("other"))):
        assert fetch(replace(request, experiments=(other,))).candidates == ()
    path = next(tmp_path.rglob("*.bindings.json"))
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600
    data = json.loads(path.read_bytes())
    data["candidates"] = [] if inventory else [dict(context_digest=D, schedule_digest=experiment.schedule_digest,
                                                  artifact_digest=digest(request), executable=True)]
    path.write_text(json.dumps(data))
    assert not fetch().candidates
    path.unlink()
    assert not fetch().candidates
    assert builds == [request]
