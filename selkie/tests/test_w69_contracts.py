"""Wave 69 A0 wire, ABI, import and ownership regression tests."""
import ast
from dataclasses import FrozenInstanceError, replace
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from selkie import representation_contracts as c


ROOT = Path(__file__).resolve().parents[2]
OWNER_SPEC = importlib.util.spec_from_file_location("w69_owners", ROOT / "tools/w69_owners.py")
owners = importlib.util.module_from_spec(OWNER_SPEC)
OWNER_SPEC.loader.exec_module(owners)
ERROR = c.ContractValidationError
OP = c.TapeOpcode
T = c.TapeOp
LOOP = (T(OP.GEMV), T(OP.NORM), T(OP.SKIP_IF, 4), T(OP.RESCUE),
        T(OP.BRANCH_BACK, 0, 4), T(OP.HALT))
REGIME = c.RepresentationRegime("learn", "physical", "cap", "graph", "bindings",
                                "decode", 1, 512, 1024, 1, 0, 1, "fp16", "warm", "solo")
BASE = c.RepresentationChoice(c.BindingTime.DYN_TENSOR, c.ControlCarrier.HOST_LOOP,
                              c.MapRealization.ALU_EXACT, c.StorageLayout.NATIVE,
                              c.CachePolicy.DEFAULT, "bit_exact", 0.0, True, "stock")
ALT = replace(BASE, binding_time=c.BindingTime.CONST_TAPE,
              control_carrier=c.ControlCarrier.CTA_TAPE_GLOBAL,
              map_realization=c.MapRealization.ALU_POLY, storage_layout=c.StorageLayout.SLAB,
              cache_policy=c.CachePolicy.STREAM_CS_NT, exactness="bounded_approx",
              max_error_bound=1e-6, is_canonical_baseline=False, kernel_key="alt", tape_bytes=4096)
PLAN = c.RepresentationPlan(regime=REGIME, refinement_digest="ref", backend="cuda",
                            implementation_digest="impl", choices=(BASE, ALT), selected_index=1,
                            required_features=("cs",))
FIT = c.RepresentationFit(regime_digest=REGIME.canonical_digest(), implementation_digest="impl",
                          evidence_digest="ev", params=(("setup", 3.2),), uncertainty_us=0.2,
                          train_groups=5, holdout_groups=2, generation=1, expires_ns=99,
                          decision="prediction_only")
PRICE = c.PricedLowering(PLAN, 3.2, 0.1, (("setup", 3.2),), (("ok", True),), "ev", True)
Q4 = c.Q4LaunchV1(op="gemm", kernel_key="q4", m=1, n=2048, k=512, bm=16, bn=64, bk=32,
                  tile_hint=16, split_k=1, workspace_bytes=0, weight_layout="packed",
                  bindings_digest="bindings", quant_codec="q4_g64")
KNEE = c.WalkerKnee("blocks", "normal", 4096, 2**25, 32, (4, 8, 16), (10., 11., 32.),
                    8, cliff_detected=True, cliff_level=16, safe_max_level=8)
STREAM = c.StreamProtection("cs", "read", 4096, 2**25, 2**27, 10., 40., 9., 80., 81., 6,
                            0.1, True, True, 30., 31., 2., 31/30, 1.)
HIER = c.TranslationHierarchy(key_digest="key", source="fixture", engine="cuda", page_bytes=4096,
                              tlb_l1_entries=256, tlb_l2_entries=1024, walker_knees=(KNEE,),
                              stream_protection=(STREAM,), probe_budget_ms=49.)
SPEC = c.SjGatherPlanSpec("op", "pattern", 69968, 160)


def run(*args):
    return subprocess.check_output([sys.executable, *args], cwd=ROOT, text=True)


def test_stdlib_ast():
    for module in (c, owners):
        tree = ast.parse(Path(module.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not node.level and node.module.split(".")[0] in sys.stdlib_module_names
            elif isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] in sys.stdlib_module_names for a in node.names)


def test_stdlib_fresh_process():
    # The existing composition root eagerly loads NumPy. Exercise both the
    # isolated child with no site packages and the actual package import delta.
    check = """
before = set(sys.modules)
import selkie.representation_contracts
added = set(sys.modules) - before
assert 'selkie.representation_contracts' in added
assert all(m == 'selkie.representation_contracts' or m.split('.')[0] in sys.stdlib_module_names
           for m in added), added
"""
    run("-S", "-c", """
import sys, types
sys.modules['selkie'] = types.ModuleType('selkie')
sys.modules['selkie'].__path__ = ['selkie']
""" + check + """
assert not {'numpy', 'torch', 'mlx'} & sys.modules.keys()
assert not any(m.startswith('selkie.') and m != 'selkie.representation_contracts'
               for m in sys.modules)
""")
    run("-c", "import sys, selkie\n" + check)


def test_canonical_json():
    data = {"z": [True, None], "a": "π"}
    expected = r'{"a":"\u03c0","z":[true,null]}'
    assert c.canonical_json(data) == expected
    assert c.digest_json(data) == hashlib.sha256(expected.encode("ascii")).hexdigest()
    for value in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            c.canonical_json(value)


@pytest.mark.parametrize("text", ['{"x":{"a":1,"a":2}}', "NaN", "Inf", "-Inf", "Infinity",
                                  "-Infinity", "[1e999]"])
def test_strict_loads(text):
    with pytest.raises(ValueError):
        c.strict_loads_json(text)


@pytest.mark.parametrize("record", [
    REGIME, BASE, PLAN, PRICE, FIT, Q4, KNEE, STREAM, HIER, SPEC, LOOP[4],
    c.RepresentationDemand("key", "op", (2, 3), 20, 512, 32, 4, "exact", "solo"),
    c.LayoutOffer("native", "bind", 2, 0, "ev"),
    c.ExecOffer("exec", "bind", 2, 4, 64, 5, "ev"),
], ids=lambda x: type(x).__name__)
def test_wire_round_trip(record):
    obj = record.to_dict()
    parsed = c.strict_loads_json(c.canonical_json(obj))
    rebuilt = type(record).from_dict(parsed)
    assert record == rebuilt and obj == parsed
    assert record.canonical_digest() == rebuilt.canonical_digest() == c.digest_json(parsed)
    with pytest.raises(FrozenInstanceError):
        setattr(record, next(iter(obj)), None)
    with pytest.raises(ERROR):
        type(record).from_dict(dict(obj, unknown=True))
    if "schema" in obj:
        with pytest.raises(ERROR):
            type(record).from_dict(dict(obj, schema="v0"))


def test_plan_and_evidence():
    c.validate_representation_plan(PLAN)
    c.validate_representation_plan(replace(PLAN, choices=(BASE, replace(ALT, max_error_bound=0))))
    obj = PLAN.to_dict()
    assert obj["choices"][0]["binding_time"] == "DYN_TENSOR"
    obj["choices"][0]["binding_time"] = "bad"
    with pytest.raises(ERROR):
        c.RepresentationPlan.from_dict(obj)
    assert replace(PRICE, estimated_us=4.).representation.canonical_digest() == PLAN.canonical_digest()
    for key in ("bw", "graphed_issue", "direct_launch", "drain"):
        with pytest.raises(ERROR):
            replace(FIT, params=((key, 1.),)).to_dict()


@pytest.mark.parametrize("updates", [
    dict(choices=()), dict(choices=(ALT,), selected_index=0), dict(selected_index=-1),
    dict(selected_index=True), dict(selected_index=2), dict(peak_host_bytes=-1),
    dict(regime=replace(REGIME, batch=0)), dict(regime=replace(REGIME, phase="train")),
    dict(choices=(replace(BASE, max_error_bound=0.1), ALT)),
    dict(choices=(BASE, replace(ALT, max_error_bound=-1.))),
    dict(choices=(BASE, replace(ALT, max_error_bound=float("nan")))),
    dict(choices=(BASE, replace(ALT, workspace_bytes=-1))),
])
def test_invalid_plan(updates):
    with pytest.raises(ERROR):
        c.validate_representation_plan(replace(PLAN, **updates))


@pytest.mark.parametrize("key", ["bm", "bn", "bk", "tile_hint", "split_k", "workspace_bytes",
                                 "kernel_key", "bindings_digest"])
def test_launch_identity(key):
    old = getattr(Q4, key)
    new = old + ("x" if isinstance(old, str) else 1)
    assert Q4.cache_key() == c.Q4LaunchV1.from_dict(Q4.to_dict()).cache_key()
    assert replace(Q4, **{key: new}).cache_key() != Q4.cache_key()


def test_tape_abi():
    names = "NOOP GEMV NORM SKIP_IF RESCUE BRANCH_BACK HALT JUMP BR_TRUE EXIT_IF BARRIER RUN PROPOSE VERIFY COMMIT REPAIR"
    assert {op.name: op.value for op in OP} == dict(zip(names.split(), range(16)))
    assert c.TAPE_ABI_VERSION == 1 and c.TAPE_OP_STRUCT.size == 64
    op = T(OP.RUN, 2, 3, 4, 0xFFFFFFFF)
    raw = struct.pack("<5I", 11, 2, 3, 4, 0xFFFFFFFF) + bytes(44)
    assert c.pack_tape_op(op) == raw and c.unpack_tape_op(raw) == op
    c.validate_tape_program(LOOP, max_iters=4)
    tape = c.pack_flat_tape(LOOP)
    assert len(tape) == 4096 and not any(tape[384:])
    assert c.unpack_flat_tape(tape) == c.unpack_flat_tape(tape, n_ops=6) == LOOP
    assert c.unpack_flat_tape(tape, n_ops=7) == LOOP + (T(0),)
    assert c.unpack_flat_tape(c.pack_flat_tape([T(0)])) == (T(0),)
    for buf in (raw[:-1], raw + b"x", raw[:-1] + b"x", bytes([16]) + raw[1:]):
        with pytest.raises(ERROR):
            c.unpack_tape_op(buf)
    for buf in (tape[:-1], tape + b"x", tape[:-64] + c.pack_tape_op(T(1))):
        with pytest.raises(ERROR):
            c.unpack_flat_tape(buf, n_ops=6)


@pytest.mark.parametrize("ops", [
    (), LOOP[:-1], LOOP * 2, (T(6), T(6)), (T(0), T(7, 0), T(6)),
    (T(3, 2), T(6)), (T(8), T(6)), (T(9), T(6)), (T(5), T(6)),
    (T(5, 1, 1), T(6)), (T(5, 0, 1), T(5, 0, 1), T(6)),
    (T(5, 0, 5), T(6)), (T(0),)*64 + (T(6),), (T(16), T(6)),
    (T(-1), T(6)), (T(6, pred=2**32),), (T(6, reserved=(1,)*11),),
    (T(7, 2), T(6), T(0)),
])
def test_bad_program(ops):
    with pytest.raises(ERROR):
        c.validate_tape_program(ops, max_iters=4)


def test_wordwise_checksum():
    assert c.fnv1a_u32_words([0, 1, -1, 0x112345678]) == 0xE77B33C886AED725
    state = list(range(256))
    h = 14695981039346656037
    for word in state + [4, 3]:
        h = ((h ^ word) * 1099511628211) % 2**64
    assert c.f1b_tape_checksum(state, 4, 3) == h


def test_sidecar():
    class Provider:
        def probe_translation(self, key_digest, *, deadline_ns, cache_only=False):
            return HIER if key_digest == HIER.key_digest else None

    provider = Provider()
    assert isinstance(provider, c.TranslationProbeProvider)
    assert provider.probe_translation("key", deadline_ns=1, cache_only=True) == HIER
    assert not isinstance(object(), c.TranslationProbeProvider)
    assert HIER.l1_tlb_reach_bytes == 2**20 and HIER.l2_tlb_reach_bytes == 2**22
    unknown = c.TranslationHierarchy(key_digest="key")
    assert unknown.l1_tlb_reach_bytes is unknown.l2_tlb_reach_bytes is None
    for engine, eta in (("metal", None), ("cuda", 0.0)):
        hier = replace(HIER, engine=engine, stream_protection=(replace(STREAM, eta_nt=eta),))
        c.validate_translation_hierarchy(hier)
        assert c.TranslationHierarchy.from_dict(hier.to_dict()).stream_protection[0].eta_nt == eta
    assert replace(STREAM, eta_nt=None).canonical_digest() != replace(STREAM, eta_nt=0.).canonical_digest()
    replace(KNEE, censored=True, knee=16).to_dict()


@pytest.mark.parametrize("updates", [
    dict(engine="metal"), dict(probe_budget_ms=49.001), dict(probe_budget_ms=-0.1),
    dict(probe_budget_ms=float("inf")), dict(page_bytes=3), dict(superpage_bytes=0),
    dict(l1i_bytes=-1), dict(tlb_l2_entries=0), dict(os_page_bytes=True),
    dict(walker_knees=(KNEE, replace(KNEE, confidence=0.5))),
    dict(stream_protection=(STREAM, replace(STREAM, eta_nt=0.))),
])
def test_invalid_sidecar(updates):
    with pytest.raises(ERROR):
        c.validate_translation_hierarchy(replace(HIER, **updates))


@pytest.mark.parametrize("updates", [
    dict(censored=True), dict(knee=10), dict(levels=(8, 4, 16)), dict(per_chain_ns=()),
    dict(cliff_detected=False), dict(cliff_level=None), dict(safe_max_level=16),
    dict(censored=True, knee=16, capacity_walks_per_ns=1.),
    dict(safe_max_level=3), dict(confidence=1.2),
])
def test_walker_guard(updates):
    with pytest.raises(ERROR):
        c.validate_translation_hierarchy(replace(HIER, walker_knees=(replace(KNEE, **updates),)))


@pytest.mark.parametrize("updates", [
    dict(overlap_ok=False), dict(bw_matched=False), dict(eviction_ns=2.), dict(eviction_ns=1.),
    dict(eta_nt=1.01), dict(eta_nt=-0.1), dict(backend="metal4"), dict(hint="none"),
])
def test_stream_guard(updates):
    with pytest.raises(ERROR):
        c.validate_translation_hierarchy(replace(HIER, stream_protection=(replace(STREAM, **updates),)))


def test_gather_budget():
    validate = c.validate_sj_gather_plan_spec
    validate(SPEC, l1i_bytes=196608, expected_reuse_tokens=160)
    validate(replace(SPEC, max_code_bytes=98304, emitted_code_bytes=69968), l1i_bytes=196608)
    with pytest.raises(ERROR):
        validate(replace(SPEC, require_l1i_known=False))
    for size in (None, 0, 131072, 139711):
        with pytest.raises(ERROR):
            validate(SPEC, l1i_bytes=size)
    for updates in (dict(max_code_bytes=98305), dict(emitted_code_bytes=69857),
                    dict(min_reuse_tokens=0)):
        with pytest.raises(ERROR):
            validate(replace(SPEC, **updates), l1i_bytes=196608)
    with pytest.raises(ERROR):
        validate(SPEC, l1i_bytes=196608, expected_reuse_tokens=159)


def test_ownership_manifest():
    summary = run("tools/w69_owners.py", "--check")
    counts = dict(item.split("=") for item in summary.split())
    assert counts["overlaps"] == counts["unmatched"] == "0"
    assert all(int(counts[k]) > 0 for k in ("69A", "69B", "69C", "frozen"))
    for path in owners.A0:
        assert owners.classify(path) == "frozen"
    for backend in ("cpu_sme", "cuda_cute", "metal4", "rocm_hip", "tpu_pallas"):
        assert owners.classify(f"selkie/backends/{backend}/learn.py") == "69A"
    assert owners.classify("selkie/backends/cuda_cute/learn_probes.cu") == "69A"
    assert owners.classify("selkie/runtime/w69b_translation.py") == "69B"
    assert owners.classify("selkie/speculate/w69c_loop.py") == "frozen"
    assert owners.classify("selkie/jit/w69b_test.py") == "69C"


@pytest.mark.parametrize("where,status,expected", [
    ("committed", ["M", "selkie/cli.py"], 0),
    ("committed", ["M", "selkie/runtime/whole_chip_conc.py"], 1),
    ("committed", ["R100", "selkie/cli.py", "selkie/w69b_new.py"], 1),
    ("staged", ["R089", "selkie/jit/runtime.py", "selkie/w69a_new.py"], 1),
    ("staged", ["A", "selkie/tests/test_w69a_x.py"], 0),
    ("unstaged", ["D", "selkie/representation_contracts.py"], 1),
    ("untracked", ["tools/w69a/sub/new file.py"], 0),
    ("untracked", ["tools/w69c/test.py"], 1),
    ("untracked", ["selkie/backends/new/learn.py"], 1),
])
def test_check_diff(monkeypatch, where, status, expected):
    # Simulate all four NUL-delimited Git streams without modifying the checkout.
    def fake_git(*args):
        if args[0] == "ls-files":
            stream = "untracked"
        elif "--cached" in args:
            stream = "staged"
        elif "base...HEAD" in args:
            stream = "committed"
        else:
            stream = "unstaged"
        assert "-z" in args
        return "\0".join(status) + "\0" if stream == where else ""

    monkeypatch.setattr(owners, "git", fake_git)
    monkeypatch.setattr(sys, "argv", ["w69_owners.py", "--check-diff", "69A", "base"])
    assert owners.main() == expected


def test_doctor():
    report = json.loads(run("-m", "selkie", "doctor", "--json"))
    checks = report["checks"]
    assert {"Four-layer import order", "Acyclic imports", "Framework isolation",
            "Backend SDK and module isolation"} <= checks.keys()
    assert report["ok"] and all(check["ok"] for check in checks.values())
