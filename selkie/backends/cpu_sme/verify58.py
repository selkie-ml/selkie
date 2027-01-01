"""Verify isolated CPU discovery and the dispatcher with synthetic calibration."""
import argparse
import ctypes as ct
import json
import math
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter_ns

from . import build_ext as build


def _pick(fn, p, candidates, cap, contract=1):
    array = (build.CpuCandidate * len(candidates))(*candidates)
    index, cost = ct.c_uint32(), ct.c_double()
    status = fn(ct.byref(p), array, len(array), contract, cap, ct.byref(index), ct.byref(cost))
    return status, index.value, cost.value


def _fixture(allowed, fast_cap, wide_cap, usable=0):
    p = build.CpuIsaProfile(abi=1, size=ct.sizeof(build.CpuIsaProfile), allowed=allowed,
                            fast_cap=fast_cap, wide_cap=wide_cap, usable=usable)
    p.pair_ns = p.zero_ns = p.penalty = -1
    p.sync_ns[:] = [-1, 0] + [-1] * 63
    p.cross_ns = 7
    return p


def _candidate(width=1, regime=1, kernel=1, **kwargs):
    return build.CpuCandidate(workers=width, regime=regime, kernel=kernel, contract=1, **kwargs)


def _checks(fn):
    p = _fixture(36, 12, 32)
    p.ncpu = 36
    local = _candidate(ops=64, ops_ns=2, traffic=64, bytes_ns=4)
    cluster = _candidate(12, 2, 2, fixed_ns=10)
    wide = _candidate(32, 3, 2, fixed_ns=2)
    full = _candidate(36, 3, 2)
    checks = {}

    def check(name, candidates, expected, cap=p.wide_cap):
        actual = _pick(fn, p, candidates, cap)
        checks[name] = actual == expected if isinstance(expected, tuple) else actual[0] == expected

    check("local", [local], (0, 0, 32))
    check("missing_sync", [cluster], -3)
    p.sync_ns[12] = p.sync_ns[32] = p.sync_ns[36] = 1
    check("cluster", [local, cluster], (0, 1, 11))
    check("production_32", [local, cluster, wide, full], (0, 2, 10))
    check("benchmark_36", [wide, full], (0, 1, 8), 36)
    check("ordered", [_candidate(kernel=3), local], (0, 1, 32))
    check("needs", [_candidate(needs=1)], -3)
    check("ties", [cluster, _candidate(kernel=2, fixed_ns=11),
                   _candidate(fixed_ns=11), _candidate(fixed_ns=11)], (0, 2, 11))
    return checks


def _sweep(fn, profile, widths, benchmark, rounds, rng):
    p = _fixture(profile["allowed"], profile["fast_cap"], profile["wide_cap"], profile["usable"])
    cap = min(64, p.allowed) if benchmark else p.wide_cap
    actual, skipped, samples = [], [], []
    passed, checksum = True, 0
    for width in widths:
        if width > cap:
            skipped.append(width)
            continue
        regime = 1 if width == 1 else 2 if width <= p.fast_cap else 3
        # Exercise the model only. The live profile stays uncalibrated until
        # the worker pool publishes measured synchronization costs.
        p.sync_ns[width] = width - 1
        for _ in range(rounds):
            ops = rng.randint(1, 4096) * width
            candidate = _candidate(width, regime, ops=ops, ops_ns=width)
            start = perf_counter_ns()
            status, idx, cost = _pick(fn, p, [candidate], cap)
            samples.append(perf_counter_ns() - start)
            expected = ops // width + width - 1 + (7 if regime == 3 else 0)
            if (status, idx, cost) != (0, 0, expected):
                passed = False
                break
            checksum += int(cost)
        else:
            actual.append(width)
    samples.sort()
    stats = None
    if samples:
        stats = dict(median=median(samples), p95=samples[math.ceil(.95*len(samples))-1],
                     p99=samples[math.ceil(.99*len(samples))-1])
    return dict(benchmark_full=benchmark, cap=cap, requested=widths, selected=actual,
                skipped=skipped, checksum=checksum, picker_wall_ns=stats, passed=passed)


def _widths(value):
    widths = [int(item) for item in value.split(",")]
    if min(widths) < 1:
        raise argparse.ArgumentTypeError("worker counts must be positive")
    return widths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=platform.node())
    parser.add_argument("--suite", choices=("all", "probe", "pick"), default="all")
    parser.add_argument("--workers", type=_widths, default=[1, 2, 4])
    parser.add_argument("--benchmark-workers", type=_widths, default=[])
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--seed", type=int, default=58)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    data = build.probe_host()
    p, probe = data["profile58"], data["probe58"]
    ok = (probe["status"] == 0 and p["abi"] == 1 and p["size"] == 2936
          and p["sync_ns"][1] == 0 and 1 <= p["fast_cap"] <= p["wide_cap"]
          and p["wide_cap"] == min(64, p["allowed"], max(1, p["ncpu"]-4))
          and not p["usable"] & ~(p["built"] & p["tested"])
          and not probe["failed_mask"] & p["tested"])
    summary = dict(host=args.host, suite=args.suite, rounds=args.rounds, seed=args.seed, **data)

    def emit(event, **fields):
        print(json.dumps(dict(host=args.host, event=event, **fields), separators=(",", ":"),
                         allow_nan=False), flush=True)

    if args.suite != "pick":
        emit("probe", **data, passed=ok)
    if args.suite != "probe":
        fn = build._cpu58_lib().cpu58_pick
        rng = random.Random(args.seed)
        checks = _checks(fn)
        sweeps = [_sweep(fn, p, args.workers, False, args.rounds, rng)]
        if args.benchmark_workers:
            sweeps.append(_sweep(fn, p, args.benchmark_workers, True, args.rounds, rng))
        ok = ok and all(checks.values()) and all(row["passed"] for row in sweeps)
        summary.update(checks=checks, sweeps=sweeps)
        emit("pick", checks=checks, synthetic_calibration=True, sweeps=sweeps, passed=ok)
    summary["passed"] = ok
    if args.json_out:
        args.json_out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
