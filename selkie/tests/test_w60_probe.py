"""Contract, wire-format and native scalar probe regressions."""
import ast
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F
import itertools
import math
from pathlib import Path
import platform
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
from time import perf_counter_ns

import pytest

from selkie._audit import reserved_identifier
from selkie.speculative_contracts import (
    ABI, ALL_SAFETY_MASK9, FAULT_EMPTY, ZERO, BehaviorContract, CanaryPredicate, ClassTier,
    Decision, EpsilonCertRef, OrderPolicy, Packed, RaggedWorklist, SafetyMask9,
    SpeculativeFastPath, W60ProbeLib, clamp_interaction_q, fault_min_cas,
    fault_slot_commit_allowed, fault_slot_is_clear, kl_upper_mbpb, merge_fault_slot,
    pack_fault_word, propagate_epsilon_rel, stacked_kl_budget_ok, strict_outward_margin_pass,
    validate_bf16_words, validate_guard_flag, validate_int32_coord,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "backends/cpu_sme/w60_probe.c"
U8, U16, U32, I8, I64 = ct.c_uint8, ct.c_uint16, ct.c_uint32, ct.c_int8, ct.c_int64
Slot = U32 * 4
V = D = 256


def _probe_cflags():
    flags = ["-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-ffreestanding", "-fno-builtin"]
    if platform.machine().lower() in ("aarch64", "arm64"):
        flags += ["-mgeneral-regs-only", "-mno-outline-atomics"]
    return flags


@pytest.fixture
def probe(tmp_path):
    lib = tmp_path / "probe.so"
    subprocess.run(["cc", *_probe_cflags(), "-shared", "-fPIC", str(SOURCE), "-o", str(lib)],
                   check=True)
    return W60ProbeLib(lib)


def test_sources_and_abi(probe, tmp_path):
    assert probe.abi() == ABI == "w60.a0.v1"
    for path in (SOURCE, ROOT / "speculative_contracts.py", ROOT / "runtime/w60_controller.py",
                 Path(__file__), ROOT / "tests/test_w60_controller.py"):
        assert not reserved_identifier(path.relative_to(ROOT).as_posix().encode())
        assert not reserved_identifier(path.read_bytes()), path
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", SOURCE.read_text(), flags=re.S)
    assert not re.search(r"\b(float|double|malloc|calloc|free|atomic_flag)\b", code)
    # Verify generated assembly contains zero SIMD/FP ops and zero external libc/data globals.
    asm = tmp_path / "w60_probe.s"
    obj = tmp_path / "w60_probe.o"
    subprocess.run(["cc", *_probe_cflags(), "-fPIC", "-S", str(SOURCE), "-o", str(asm)], check=True)
    subprocess.run(["cc", *_probe_cflags(), "-fPIC", "-c", str(SOURCE), "-o", str(obj)], check=True)
    asm_text = asm.read_text()
    if platform.machine().lower() in ("aarch64", "arm64"):
        forbidden_insns = r"^\s*(fmov|uzp1|ld2|smull|saddw|addp|fmla|fadd|fmul|fcmp)\b"
        forbidden_regs = r"\b[vqds](?:[0-9]|[12][0-9]|3[01])(?:\.[0-9a-z]+)?\b"
        for line in asm_text.splitlines():
            stripped = line.split("//", 1)[0]
            if stripped.lstrip().startswith("."):
                continue
            assert not re.search(forbidden_insns, stripped), line
            # Skip label definitions and directives; check operands of real instructions.
            if "\t" in stripped and not stripped.endswith(":"):
                assert not re.search(forbidden_regs, stripped), line
    if shutil.which("nm"):
        undef = subprocess.check_output(["nm", "-u", str(obj)], text=True)
        for bad_sym in ("memset", "memcpy", "malloc", "calloc", "free", "__aarch64_"):
            assert bad_sym not in undef, undef
        syms = subprocess.check_output(["nm", str(obj)], text=True)
        for line in syms.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                assert parts[1] not in ("b", "B", "d", "D", "c", "C"), f"mutable global: {line}"


def test_stdlib_layer_imports():
    for filename, dependency in (("speculative_contracts.py", "selkie.contracts"),
                                 ("runtime/w60_controller.py", "selkie.speculative_contracts")):
        for node in ast.walk(ast.parse((ROOT / filename).read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not node.level
                assert node.module == dependency or node.module.split(".")[0] in sys.stdlib_module_names
            elif isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] in sys.stdlib_module_names for alias in node.names)


CERT = EpsilonCertRef(511, F(0), "ABS", F(1))
CANARY = CanaryPredicate("inline", "tile", "EXACT_BITMAP", "exact", F(0), F(1), True, "escape")
A = BehaviorContract("A", OrderPolicy.EXACT, CERT, True, False, False, bytes(32))
B = BehaviorContract(ClassTier.B, OrderPolicy.BOUNDED, replace(CERT, delta=F(1, 8), b=F(1)),
                     False, True, False, bytes(32), relation_tag="argmax")
WORK = RaggedWorklist(5, "ring", "retry_all", F(1), (0, 20), F(1, 2))
PATH = SpeculativeFastPath(0, 1, 2, CANARY, A, WORK)


def reject_fields(obj, **cases):
    for name, values in cases.items():
        for value in values:
            with pytest.raises(ValueError):
                replace(obj, **{name: value})


def test_frozen_contracts_and_digest():
    for obj in (Packed(False, bytes(18)), Decision(0, False), CERT, CANARY, A, WORK, PATH):
        assert not hasattr(obj, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(obj, next(iter(obj.__dataclass_fields__)), None)
    reject_fields(Packed(False, bytes(18)), escaped=[1, True], payload=[bytes(32), bytearray(18)])
    reject_fields(Packed(True, bytes(32)), payload=[bytes(18)])
    reject_fields(Decision(1, True), token_id=[-1, False, 1.0], certified=[0, 1])
    reject_fields(CERT, safety_mask=[-1, True, 512], mode=["bad", None],
                  delta=[F(-1), F(2), 0], lipschitz_a=[F(-1), 1.0], b=[0, F(-1)])
    assert not hasattr(CERT, "epsilon_kl")
    reject_fields(WORK, capacity_cap_r=[True, 0], transport=["other"], overflow_policy=["drop"],
                  barrier_budget_us=[0, F(-1)], abort_threshold=[F(-1), F(2), 1.0],
                  episode_arena_slice=[(0,), (0, 0), (True, 2), (-1, 1), [0, 2]])
    reject_fields(PATH, site_id=[True, -1], fast_ref=[2, -1], reference_ref=[False, -1],
                  canary=[None], behavior=[CANARY], worklist=[1], canary_trippable=[0], abi=["v0"])
    digest = PATH.abi_digest()
    assert re.fullmatch("[a-f0-9]{64}", digest)
    assert digest == replace(PATH, behavior=replace(A, class_tier=ClassTier.A)).abi_digest()
    for change in (dict(site_id=1), dict(behavior=B), dict(worklist=None),
                   dict(canary=replace(CANARY, cost_hint=F(1, 3))),
                   dict(behavior=replace(A, proof_witness_id=b"x" * 32))):
        assert replace(PATH, **change).abi_digest() != digest


def test_canary_and_behavior_firewalls():
    bad = ["sentinel_gap", "  SeNtInEl_GaP ", "other", None]
    reject_fields(CANARY, soundness_kind=bad, margin_formula=bad, smt_status=["UNKNOWN", "unsat"],
                  side_effect_free=[False, 1], allow_streaming_fp_guard=[True, 0],
                  writes_fault_slot=[True, 0], negated_nan_guard=[True, 0],
                  phase=["during"], granularity=["element"], streaming_safe_cpu=[0],
                  fallback_code=["fail"], outward_round_eps=[F(-1), 0], cost_hint=[F(-1), 0])
    for flag in ("SPEC_GUARD_OFF", " spec_guard_off ", "", " ", True):
        with pytest.raises(ValueError):
            validate_guard_flag(flag)
    assert validate_guard_flag("SPEC_ON") == "SPEC_ON"
    assert A.can_union_egraph() and not B.can_union_egraph()
    reject_fields(A, class_tier=["a", 1, "B"], order_policy=["exact"],
                  epsilon_cert=[None, replace(CERT, safety_mask=510), replace(CERT, delta=F(1)),
                                replace(CERT, b=F(1))],
                  approx_firewall=[1], opt_in_flag=[0], ad_vjp_safe=[1, True],
                  proof_witness_id=[bytes(31), bytearray(32)], bwd_proof_witness_id=[bytes(33)],
                  observer_tier=["unknown"], relation_tag=["unknown"])
    reject_fields(B, approx_firewall=[True], order_policy=[OrderPolicy.EXACT, OrderPolicy.ORDERED],
                  opt_in_flag=[False], ad_vjp_safe=[True], class_tier=["A"])
    for behavior in (A, B):
        assert replace(behavior, ad_vjp_safe=True, bwd_proof_witness_id=bytes(32)).ad_vjp_safe


def test_safety_and_error_propagation():
    names = ("NO_OVERFLOW NO_UNMODELED_FTZ SIGNED_ZERO_POLICY NAN_PAYLOAD_POLICY "
             "ZERO_MUL_NAN_GUARDED NO_INDETERMINATE_ARITH NO_CLAMP_SATURATION "
             "SINGLE_ROUNDING_FIDELITY PADDING_IDENTITY_EXACT").split()
    assert [(bit.name, bit.value) for bit in SafetyMask9] == [(n, 1 << i) for i, n in enumerate(names)]
    assert ALL_SAFETY_MASK9 == 511
    assert math.copysign(1, clamp_interaction_q(-0.0)) == 1
    assert clamp_interaction_q(-1) == 0 and clamp_interaction_q(0.25) == 0.25
    assert clamp_interaction_q(-1, canary_trippable=False) == -1
    pairs = {(1, 2): -0.25, (2, 3): 0.125}
    assert stacked_kl_budget_ok({1: 0.5, 2: 0.25}, pairs, 0.75) == (False, 0.875)
    assert stacked_kl_budget_ok([0.75], pairs, 0.875, {2}) == (True, 0.875)
    assert stacked_kl_budget_ok([0.75], pairs, 0.625, {3}) == (True, 0.625)
    # Exact rational sum catches tiny positive interactions lost in float64 rounding.
    ok, reported = stacked_kl_budget_ok([1.0], {(1, 2): 2.0**-54}, 1.0)
    assert ok is False and reported > 1.0
    assert propagate_epsilon_rel(F(1, 2), F(3), F(1, 4), F(1, 3)) == F(9, 4)
    assert kl_upper_mbpb(0.5) == pytest.approx(46.588)
    for v in (math.nan, math.inf, -math.inf, True):
        with pytest.raises(ValueError):
            clamp_interaction_q(v)
        with pytest.raises(ValueError):
            kl_upper_mbpb(v)
    with pytest.raises(ValueError):
        kl_upper_mbpb(-1)
    for v in (-1, F(-1), 0.0):
        with pytest.raises(ValueError):
            propagate_epsilon_rel(F(0), F(1), F(0), v)


def test_bf16_every_word_and_lane(probe):
    # Group consecutive words so every packable pattern takes the compressed path.
    for start in range(0, 65536, 16):
        words = tuple(range(start, start + 16))
        block = probe.encode(words)
        assert probe.decode(block) == words
        assert block.escaped == (((start >> 7) & 255) not in (127, 128))
        if block.escaped:
            assert block.payload == struct.pack("<16H", *words)
        else:
            codes = [((w >> 15) << 8) | ((w & 0x7fff) - 0x3f80) for w in words]
            assert block.payload == sum(c << (9*i) for i, c in enumerate(codes)).to_bytes(18, "little")
    misses = (0, 0x8000, 1, 0x807f, 0x7fc1, 0xffdf, 0x7f80, 0xff80, 0x3f7f, 0x4080)
    for lane, miss in itertools.product(range(16), misses):
        words = [0x3f80, 0xc07f] * 8
        words[lane] = miss
        block = probe.encode(words)
        assert block == Packed(True, struct.pack("<16H", *words))
        assert probe.decode(block) == tuple(words)
    for words in ([0] * 15, [False] * 16, [-1] * 16, [65536] * 16):
        with pytest.raises(ValueError):
            validate_bf16_words(words)
    dest = (U8 * 32)(*([255] * 32))
    words = (U16 * 16)(*([0xc07f] * 16))
    assert probe.encode_raw(words, dest, U32(), U8(), Slot()) == 0
    assert bytes(dest) == b"\xff" * 18 + bytes(14)
    for length, flag in ((32, 0), (18, 1), (32, 2), (17, 0)):
        assert probe.decode_raw(dest, length, flag, words) == 1
        assert list(words) == [0xc07f] * 16


def test_head_domain_and_deterministic_traces(probe):
    domain = list(itertools.product(range(-2, 3), range(-1, 2)))
    for x, y in domain + [(2, 3), (3, 0), (-3, -4), (-2**31, 2**31-1), (2**31-1, -2**31)]:
        assert probe.head_ref(x, y) == int(x < y)
        assert probe.head(x, y) == Decision(int(x < y), abs(x) == 2 and abs(y) <= 1)
    for value in (True, 1.0, -2**31-1, 2**31):
        with pytest.raises(ValueError):
            validate_int32_coord(value)
    t0 = [(2, 1), (-2, -1), (1, 1), (-1, -1)] * 2
    t1 = [(0, 1)] + t0[1:]
    certified = replayed = 0
    for trace, expected, escape in ((t0, [0, 1, 0, 0, 0, 1, 0, 0], False),
                                    (t1, [1, 1, 0, 0, 0, 1, 0, 0], True)):
        words = tuple(struct.unpack(">H", struct.pack(">f", v)[:2])[0]
                      for pair in trace for v in pair)
        block = probe.encode(words)
        assert block.escaped is escape and len(block.payload) == (32 if escape else 18)
        assert probe.decode(block) == words
        decisions = [probe.head(*pair) for pair in trace]
        assert [d.token_id for d in decisions] == expected == [probe.head_ref(*p) for p in trace]
        certified += sum(d.certified for d in decisions)
        replayed += sum(not d.certified for d in decisions)
    assert (certified, replayed) == (7, 9)


def test_fault_latch(probe):
    for first in (0, FAULT_EMPTY):
        slot = (first, 1, 2, 3)
        assert fault_slot_is_clear(slot) and fault_slot_commit_allowed(slot)
        assert fault_min_cas(first, 5) == 5
        for op, code, lane in ((10, 1, 9), (11, 1, 8), (9, 3, 7), (9, 3, 6), (9, 1, 5)):
            result = merge_fault_slot(slot, op, code, lane, lane + 1)
            assert result == probe.fault_min_cas_u32(slot, op, code, lane, lane + 1)
            slot = result
            assert not fault_slot_commit_allowed(slot)
        assert slot == (0x901, 5, 6, 0)
    for candidate in (-1, 0, FAULT_EMPTY, 2**32, True):
        with pytest.raises(ValueError):
            fault_min_cas(0, candidate)
    for slot in ((0, 0, 0), (0, -1, 0, 0), (0, 0, 0, 2**32), (0, True, 0, 0)):
        with pytest.raises(ValueError):
            fault_slot_is_clear(slot)
    for op, code in ((2**24, 1), (0, 0), (0, 256), (0xffffff, 255)):
        with pytest.raises(ValueError):
            pack_fault_word(op, code)
        assert probe.fault_min_cas_u32_raw(Slot(), op, code, 0, 0) == 1
    shared = Slot()
    with ThreadPoolExecutor(8) as pool:
        results = pool.map(lambda k: probe.fault_min_cas_u32_raw(shared, k, 5, k, k+1),
                           range(500, 0, -1))
        assert not any(results)
    assert tuple(shared) == (261, 1, 2, 0)


@pytest.mark.parametrize("empty", [0, FAULT_EMPTY])
def test_native_fault_suppression_and_invalid_arguments(probe, empty):
    slot = Slot(3, 4, 5, 6)
    words, payload, scores, ids = (U16 * 16)(), (U8 * 32)(), (I64 * 2)(), (U32 * 2)()
    token, cert, length, count, overflow = U32(), U8(), U32(), U32(), U8()
    x, w = (I8 * 1)(1), (I8 * 2)(1, 1)
    outputs = (payload, scores, ids, token, cert, length, count, overflow)
    for buf in outputs:
        ct.memset(ct.byref(buf), 0xa5, ct.sizeof(buf))
    decide = (x, w, w, 2, 1, 0, scores, ids, 2, count, overflow, token, cert, slot)
    calls = [(probe.encode_raw, (words, payload, length, cert, slot)),
             (probe.head_raw, (2, 3, token, cert, slot)),
             (probe.head_ref_raw, (1, 2, token, slot)),
             (probe.sdot6_vocab_decide_raw, decide),
             (probe.sdot6_vocab_ref_raw, (x, w, 2, 1, token, slot))]
    for fn, args in calls:
        assert fn(*args) == 1
        assert tuple(slot) == (3, 4, 5, 6)
        assert all(bytes(buf) == b"\xa5" * ct.sizeof(buf) for buf in outputs)
    with pytest.raises(ValueError):
        probe.head(2, 0, tuple(slot))
    slot[0] = empty
    for fn, args in calls:
        for i, arg in enumerate(args):
            if not isinstance(arg, int):
                assert fn(*args[:i], None, *args[i+1:]) == 1
        assert fn(*args) == 0
        assert tuple(slot) == (empty, 4, 5, 6)
    for i, invalid in ((3, 0), (4, 0), (5, -1)):
        assert probe.sdot6_vocab_decide_raw(*decide[:i], invalid, *decide[i+1:]) == 1
    assert probe.fault_min_cas_u32_raw(None, 0, 1, 0, 0) == 1


def test_outward_margin_extremes(probe):
    hi, lo = 2**63-1, -2**63
    for a, b, eps in ((hi, lo, hi), (hi, lo+1, hi), (0, lo, hi), (0, 0, 0),
                      (5, 1, 2), (6, 1, 2), (1, 2, 0), (1, 0, -1)):
        expected = eps >= 0 and a - b > 2*eps
        assert probe.check_margin_i64(a, b, eps) is expected
        out = U8(255)
        assert probe.check_margin_i64_raw(a, b, eps, out) == int(a < b or eps < 0)
        assert out.value == int(expected)
    assert strict_outward_margin_pass(5, 4)
    assert not strict_outward_margin_pass(4, 4)
    for v in (math.inf, -math.inf, math.nan):
        assert strict_outward_margin_pass(v, 0.0) is False
        assert strict_outward_margin_pass(1.0, v) is False


def _vocab(gap):
    x = bytes([1]) * D
    approx = bytearray(V * D)
    approx[3*D] = 12
    approx[7*D] = 12 + gap
    exact = approx.copy()
    exact[3*D] += 2
    exact[7*D] -= 2
    return x, approx, exact


def test_vocab_margin_replay_overflow_and_wipe(probe):
    for gap in (0, 4, 5):
        x, approx, exact = _vocab(gap)
        winner = 7 if gap > 4 else 3
        assert probe.sdot6_vocab_ref(x, exact, V, D) == winner
        for cap in (0, 1, 2, V):
            res = probe.sdot6_vocab_decide(x, approx, exact, V, D, 2, cap)
            assert res.decision == Decision(winner, gap > 4)
            assert res.staged_scores == tuple(approx[::D])
            band = (3, 7) if gap <= 4 else ()
            assert res.retry_ids == band[:cap]
            assert res.retry_count == len(band)
            assert res.retry_overflow == (len(band) > cap)
    # Exact winner can be outside the retained prefix, even on an all-way tie.
    exact = bytearray(V*D)
    exact[-1] = 1
    res = probe.sdot6_vocab_decide(x, bytes(V*D), exact, V, D, 1, 4)
    assert res.decision == Decision(V-1, False)
    assert res.retry_ids == (0, 1, 2, 3) and res.retry_count == V and res.retry_overflow
    single = probe.sdot6_vocab_decide([-128], [-128], [127], 1, 1, 0, 1)
    assert single.decision == Decision(0, False) and single.retry_ids == (0,)
    assert single.staged_scores == (16384,)
    for n in (8*V, 4*(V+1), 0):
        buf = bytearray(b"\xab" * n)
        raw = (U8 * n).from_buffer(buf)
        assert bool(probe.verify_zero_raw(raw, n)) == bool(n)
        assert probe.wipe_and_verify(buf)
        assert buf == bytes(n) and probe.verify_zero_raw(raw, n) == 0
    assert probe.wipe_zero_raw(None, 1) == 1
    assert probe.verify_zero_raw(None, 1) != 0


def test_checked_bindings_prevent_truncation(probe):
    for bad in (True, 128, -129, 1.5):
        with pytest.raises(ValueError):
            probe.sdot6_vocab_ref([bad], [1], 1, 1)
    for v, d in ((0, 1), (1, 0), (2**32, 1), (1, 2**32), (2, 1), (1, 2)):
        with pytest.raises(ValueError):
            probe.sdot6_vocab_decide([1], [1], [1], v, d, 0)
    with pytest.raises(ValueError):
        probe.check_margin_i64(2**63, 1, 1)
    with pytest.raises(ValueError):
        probe.fault_min_cas_u32(ZERO, 0, 1, 2**32)


def test_signed_vocab_against_python(probe):
    rng = random.Random(60)
    for v, d in ((2, 3), (11, 17), (9, 257), (V, D)):
        x = [rng.randrange(-128, 128) for _ in range(d)]
        q = [rng.randrange(-32, 32) for _ in range(v*d)]
        w = [rng.randrange(-128, 128) for _ in q]

        def scores(weights):
            return tuple(sum(a*b for a, b in zip(x, weights[k*d:(k+1)*d])) for k in range(v))

        fast, exact = scores(q), scores(w)
        eps = max(abs(a-b) for a, b in zip(fast, exact))
        winner = exact.index(max(exact))
        res = probe.sdot6_vocab_decide(x, q, w, v, d, eps, v)
        assert res.staged_scores == fast
        assert res.decision.token_id == probe.sdot6_vocab_ref(x, w, v, d) == winner
        band = tuple(i for i, s in enumerate(fast) if max(fast)-s <= 2*eps)
        assert res.retry_ids == (() if len(band) == 1 else band)


def test_warm_benchmark(probe):
    """Include the direct ctypes call overhead, excluding setup and conversions."""
    x, q, w = _vocab(5)
    x = (I8 * D).from_buffer_copy(x)
    q, w = (I8 * (V*D)).from_buffer(q), (I8 * (V*D)).from_buffer(w)
    scores, ids, slot = (I64 * V)(), (U32 * V)(), Slot()
    token, cert, count, overflow = map(ct.byref, (U32(), U8(), U32(), U8()))
    words, payload = (U16 * 16)(*([0x3f80, 0xc000] * 8)), (U8 * 32)()
    calls = [
        ("A encode", probe.encode_raw, (words, payload, count, cert, slot)),
        ("B head guarded", probe.head_raw, (2, 1, token, cert, slot)),
        ("B head ref", probe.head_ref_raw, (2, 1, token, slot)),
        ("B SDOT guarded", probe.sdot6_vocab_decide_raw,
         (x, q, w, V, D, 2, scores, ids, V, count, overflow, token, cert, slot)),
        ("B SDOT ref", probe.sdot6_vocab_ref_raw, (x, w, V, D, token, slot)),
    ]
    samples = {name: [] for name, _, _ in calls}
    for i in range(-50, 1000):
        for name, fn, args in calls:
            start = perf_counter_ns()
            status = fn(*args)
            elapsed = perf_counter_ns() - start
            assert status == 0
            if i >= 0:
                samples[name].append(elapsed)
        calls.reverse()
    for name, times in samples.items():
        print(f"{name} (n=1000) median={statistics.median(times):g} ns p99={sorted(times)[989]} ns")
