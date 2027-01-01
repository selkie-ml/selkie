"""Frozen CPU ABI, isolated discovery and calibrated dispatch."""
import ctypes as ct
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile

import pytest

from selkie.backends.cpu_sme import build_ext as build
from selkie.backends.cpu_sme.verify58 import _candidate, _fixture, _pick


@pytest.mark.parametrize("compiler,std,lang", [("cc", "c11", "c"), ("c++", "c++20", "c++")])
def test_frozen_header(compiler, std, lang):
    subprocess.run([compiler, "-std=" + std, "-Wall", "-Werror", "-fsyntax-only",
                    "-x", lang, build._ROOT / "cpu58_abi.h"], check=True)
    assert ct.sizeof(build.CpuIsaProfile) == 2936
    assert ct.sizeof(build.CpuCandidate) == 88
    assert build.CpuIsaProfile.sync_ns.offset == 2416


def test_live_probe():
    signals = tuple(getattr(signal, n) for n in ("SIGILL", "SIGBUS", "SIGSEGV", "SIGFPE")
                    if hasattr(signal, n))
    before = [signal.getsignal(sig) for sig in signals]
    result = build.probe_host()
    assert [signal.getsignal(sig) for sig in signals] == before
    p, probe = result["profile58"], result["probe58"]
    assert {"abi", "size", "arch", "tile", "built", "reported", "tested", "usable",
            "svl_bytes", "amx_tile_cfg_supported", "hard_affinity", "ncpu", "allowed",
            "fast_cap", "wide_cap", "scalar_fp_in_stream_penalty_x", "pair_ns", "zero_ns",
            "cross_ns", "tiers", "cpu_ids", "sync_ns"} <= p.keys()
    assert probe.keys() == {"status", "failed_mask", "permission_errno", "inspection_passed"}
    assert probe["status"] == 0
    assert probe["inspection_passed"] == result["inspect_probe_sme"]["passed"]
    assert (p["abi"], p["size"]) == (1, 2936)
    assert p["sync_ns"] == [None, 0.] + [None] * 63
    assert 1 <= p["allowed"] == len(set(p["cpu_ids"])) <= 512
    assert 1 <= p["fast_cap"] <= p["wide_cap"] == min(64, p["allowed"], max(1, p["ncpu"]-4))
    assert 1 <= len(p["tiers"]) <= 8
    assert sum(t["nids"] for t in p["tiers"]) == p["allowed"]
    if sys.platform == "linux":
        assert p["hard_affinity"] and set(p["cpu_ids"]) <= os.sched_getaffinity(0)
    assert 0 <= (p["reported"] | p["built"] | p["tested"] | p["usable"]) < 1 << 30
    assert not p["usable"] & ~(p["built"] & p["tested"])
    assert p["tested"] ^ probe["failed_mask"] == p["built"]
    if p["arch"] == 1:
        assert p["usable"] & 1
    if p["tile"] == 1:
        assert p["svl_bytes"] == 64 and p["usable"] & (1 << 5)
    if p["tile"] == 2:
        assert p["amx_tile_cfg_supported"] and p["usable"] & (1 << 23)


@pytest.mark.parametrize("exe", [b"/no/such/cpu58_probe", b"/bin/false", b"/bin/echo"])
def test_failed_helper(exe):
    fn = build._cpu58_lib().cpu58_profile
    p = build.CpuIsaProfile(usable=42, tile=2)
    assert fn(None, ct.sizeof(p), exe) == -1
    assert fn(ct.byref(p), ct.sizeof(p)-1, exe) == -6
    assert fn(ct.byref(p), ct.sizeof(p), exe) == -10
    assert p.abi == 1 and p.size == ct.sizeof(p) and p.allowed > 0
    assert p.usable == p.tested == p.tile == 0
    assert p.pair_ns == p.zero_ns == p.penalty == p.cross_ns == -1


def test_resolve_prerequisites_and_child_failures():
    source = r"""
#include "cpu58_internal.h"
#include <cassert>
#include <cstring>
#include <unistd.h>
#ifdef __x86_64__
uint64_t c58_reported() noexcept { return 0; }
bool c58_x86_request_amx_perm(int*) noexcept { return false; }
#endif
int main(int argc, char** argv) {
    if (argc > 1) {
        auto r = failed58({NEON, "NEON"});
        if (!strcmp(argv[2], "hang")) { close(1); sleep(3); }
        if (!strcmp(argv[2], "bad")) r.magic++;
        if (!strcmp(argv[2], "mask")) r.failed_mask = C58_DOT;
        if (!strcmp(argv[2], "extra")) write(1, &r, sizeof(r));
        write(1, &r, sizeof(r) - !strcmp(argv[2], "short"));
        return 2;
    }
    for (auto name : {"bad", "hang", "short", "extra", "mask", "fault"}) {
        LeafSpec58 leaf{NEON, name};
        ProbeRecord r{};
        assert(c58_spawn(argv[0], &leaf, &r, 1, 200) == !strcmp(name, "fault"));
    }
    CpuIsaProfile p{};
    p.svl_bytes = 64;
    p.built = p.tested = C58_SME_BASE | C58_SME2 | C58_LUTI2 | C58_LUTI4;
    c58_resolve(p, false);
    assert(p.tile == C58_SME && p.usable == p.built);
    p.tested &= ~C58_SME2;
    c58_resolve(p, false);
    assert(p.usable == C58_SME_BASE);
    p.tested = p.built |= C58_B16F32;
    p.svl_bytes = 32;
    c58_resolve(p, false);
    assert(!p.tile && p.usable == (C58_SME_BASE | C58_SME2));
    p.built = p.tested = C58_AVX2 | C58_AMX_TILE | C58_AMX_INT8 | C58_AMX_BF16;
    p.amx_tile_cfg_supported = 1;
    c58_resolve(p, true);
    assert(p.tile == C58_AMX && p.usable == p.built);
    c58_resolve(p, false);
    assert(!p.tile && !p.amx_tile_cfg_supported && p.usable == C58_AVX2);
    p.built = p.tested = C58_DOT | C58_I8MM | C58_AVX512VL | C58_VBMI | C58_AMX_INT8;
    c58_resolve(p, true);
    assert(!p.usable);
}
"""
    with tempfile.TemporaryDirectory(dir=build._exec_build_root()) as tmp:
        exe = Path(tmp, "check")
        subprocess.run(["c++", "-std=c++20", "-I", build._ROOT, "-include", "initializer_list",
                        build._ROOT / "cpu58_profile.cpp", "-x", "c++", "-", "-o", exe],
                       text=True, input=source, check=True)
        subprocess.run([exe], timeout=5, check=True)


@pytest.fixture
def pick():
    fn = build._cpu58_lib().cpu58_pick
    p = _fixture(36, 12, 32, usable=1)
    return p, lambda *rows, cap=32, contract=1: _pick(fn, p, rows, cap, contract)


def test_formula(pick):
    p, choose = pick
    row = _candidate(ops=200, ops_ns=10, traffic=240, bytes_ns=8, fixed_ns=3,
                     epi_ns=4, pairs=2, zeros=3)
    assert choose(row)[0] == -3
    p.pair_ns = 6
    assert choose(row)[0] == -3
    p.zero_ns = 2
    p.penalty = 72.7  # Diagnostic, never charged a second time.
    assert choose(row) == (0, 0, 55)
    row.workers = 12
    assert choose(row)[0] == -3
    row.regime = 2
    assert choose(row)[0] == -3
    p.sync_ns[12] = 10
    assert choose(row) == (0, 0, 65)
    row.regime, row.workers = 3, 24
    p.sync_ns[24] = 15
    assert choose(row) == (0, 0, 77)
    p.cross_ns = -1
    assert choose(row) == (0, 0, 70)
    row.traffic = 0
    assert choose(row) == (0, 0, 60)
    p.pair_ns = p.zero_ns = math.nan
    assert choose(row)[0] == -3
    row.pairs = row.zeros = 0
    assert choose(row) == (0, 0, 42)


def test_invalid_kernel_ids_rejected(pick):
    p, choose = pick
    bad_zero = _candidate(kernel=0, fixed_ns=1)
    bad_hi = _candidate(kernel=11, fixed_ns=1)
    good = _candidate(kernel=1, fixed_ns=1)
    assert choose(bad_zero, bad_hi)[0] == -3
    assert choose(bad_zero, good, bad_hi) == (0, 1, 1)


@pytest.mark.parametrize("key", ["ops_ns", "bytes_ns", "fixed_ns", "epi_ns", "pairs", "zeros"])
@pytest.mark.parametrize("value", [-1., math.nan, math.inf])
def test_bad_costs(pick, key, value):
    p, choose = pick
    p.pair_ns = p.zero_ns = 2
    row = _candidate(ops=1, traffic=1, ops_ns=1, bytes_ns=1)
    setattr(row, key, value)
    assert choose(row)[0] == -3


def test_filters_caps_and_ties(pick):
    p, choose = pick
    row = _candidate()
    assert choose()[0] == choose(row, cap=0)[0] == choose(row, contract=7)[0] == -1
    assert choose(row, contract=2)[0] == -3
    for invalid in (_candidate(0), _candidate(2), _candidate(1, 4), _candidate(needs=2),
                    _candidate(kernel=3), _candidate(ops=1), _candidate(traffic=1)):
        assert choose(invalid)[0] == -3
    p.sync_ns[32] = p.sync_ns[36] = 0
    wide, full = _candidate(32, 3, fixed_ns=1), _candidate(36, 3)
    assert choose(full, wide) == (0, 1, 8)
    assert choose(full, wide, cap=36) == (0, 0, 7)
    p.allowed = 32
    assert choose(full, cap=36)[0] == -3
    p.allowed = 100
    assert choose(_candidate(65, 3), cap=100)[0] == -3
    p.sync_ns[2] = 0
    assert choose(_candidate(2, 2), _candidate(kernel=2)) == (0, 1, 0)
    assert choose(_candidate(kernel=2), row, row) == (0, 1, 0)
    p.abi = 0
    assert choose(row)[0] == -2
    p.abi, p.size = 1, 2935
    assert choose(row)[0] == -2


def test_cli():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "summary.json")
        output = subprocess.check_output([
            sys.executable, "-m", "selkie.backends.cpu_sme.verify58", "--host", platform.node(),
            "--suite", "all", "--rounds", "1", "--workers", "1,65", "--benchmark-workers", "1",
            "--json-out", path], text=True, timeout=120)
        rows = [json.loads(line) for line in output.splitlines()]
        summary = json.loads(path.read_text())
    assert [r["event"] for r in rows] == ["probe", "pick"]
    assert summary["passed"] and all(r["passed"] for r in rows)
    assert summary["sweeps"][0]["skipped"] == [65]
    assert summary["sweeps"][1]["benchmark_full"]
