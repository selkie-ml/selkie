"""Build and measure Package B in a disposable directory, then validate its receipt."""
import argparse
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import tempfile
import time

from selkie.jit import policy
from . import regen, spec

REUSE = {"dfa": 2, "telemetry": 1, "fused": 1, "sparse_dot": 160, "sparse_matvec": 160}


def harness_digest():
    return spec.digest(*(spec.HERE / name for name in (
        "bench.cpp", "mock_abi.h", "mock_runtime.cpp", "spec.py", "regen.py", "stencils.cpp", "cert.py")))


def validate_receipt(r, *, target=None):
    try:
        target = target or spec.host_target()
        if not policy.validate_receipt(r, target=target, op="dfa", shape=(12, 151936)):
            return False
        p, h = r["probe"], r["host"]
        if (r["runtime_mode"] != "mock_runtime_standalone" or r["harness_sha256"] != harness_digest()
                or h["flags"] != spec.FLAGS or h["os"] != platform.platform()
                or h["python"] != platform.python_version()
                or p["method"] != ("mock_memfd_bench" if p["available"] else "mock_aot")
                or (p["available"] and (p["stage"] != "EXECUTE" or p["errno"] or p["signal"]))):
            return False
        measurement = r["measurement"]
        if (measurement["suite"] not in ("bench", "negative", "all")
                or not all(type(measurement[k]) is int and measurement[k] >= minimum
                           for k, minimum in (("warmup", 0), ("seed", 0), ("rounds", 1), ("batch", 1)))
                or type(r["checksum"]) is not int or not r["checksum"]
                or not all(r["build"][k] > 0 for k in ("library_bytes", "cold_ms", "probe_ms"))
                or not all(r["stress"][k] > 0 for k in ("calls", "readers", "swaps"))):
            return False
        if measurement["suite"] != "bench" and r["negative"] != {"forced_aot": True, "rejected": 6}:
            return False
        t = r["telemetry"]
        if (t["injected_hits"] != 3 or t["stripped_ratio"] > 1.03
                or not 0 <= t["meter_bytes"] <= 2048 or bool(t["meter_bytes"]) != p["available"]):
            return False
        for c in r["cases"]:
            op = c["op"]
            enabled = p["available"] and policy.eligible(c, target, REUSE[op])
            if c["selected"] != ("jit" if enabled else "aot") or c["expected_reuse"] != REUSE[op]:
                return False
            if not 0 <= c["fresh_ns"] or bool(c["fresh_ns"]) != p["available"]:
                return False
            if op == "telemetry":
                b = c["baselines_ns"]
                if (t["stripped_ratio"] != b["stripped"]/b["plain"]
                        or t["tax_pct"] != 100*(b["instrumented"]/b["stripped"]-1)):
                    return False
        return True
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OSError):
        return False


def build(tmp, target):
    darwin = target == "macos_arm64"
    compiler = "clang++" if darwin else "g++"
    env = dict(os.environ, TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE="1")

    def compile_unit(*args):
        subprocess.run([compiler, *spec.FLAGS, *args], cwd=tmp, env=env, check=True)

    start = time.monotonic_ns()
    objects = []
    for source in (spec.JIT/"aot.cpp", spec.JIT/"kernels.cpp", spec.HERE/"mock_runtime.cpp"):
        objects.append(source.stem + ".o")
        compile_unit("-c", source, "-o", objects[-1])
    library = tmp / ("mock.dylib" if darwin else "mock.so")
    compile_unit("-dynamiclib" if darwin else "-shared", *objects, "-o", library)
    stats = {"cold_ms": (time.monotonic_ns()-start)/1e6, "library_bytes": library.stat().st_size}
    compile_unit(spec.HERE/"bench.cpp", *objects, "-o", "bench")
    return stats


def negatives():
    for size, holes in ((0, 0), (2049, 0), (128, 17)):
        try:
            spec.check_limits(size, holes)
        except ValueError:
            continue
        raise ValueError("accepted malformed stencil size")
    for words in ("5f2403d500000000", "00000000c0035fd6", "5f2403d501208b52c0035fd6"):
        try:
            regen.markers(bytes.fromhex(words), 1 if len(words) > 16 else 0)
        except ValueError:
            continue
        raise ValueError("accepted malformed stencil")
    return 6


def run(args):
    target, cpu, features, compiler = policy.host_identity()
    if args.target not in ("auto", target):
        raise ValueError("certification must run on the target host")
    header = spec.JIT / "generated" / f"{target}_stencils_gen.hpp"
    if header.read_bytes() != regen.generate(target):
        raise ValueError("stale generated header")
    source, stencil = policy.digests(target)
    with tempfile.TemporaryDirectory() as tmp:
        stats = build(Path(tmp), target)
        cmd = [str(Path(tmp)/"bench"), str(args.seed), str(args.warmup), str(args.rounds), str(args.batch)]
        negative = args.suite in ("all", "negative")
        if negative:
            rejected = negatives()
            fallback = json.loads(subprocess.check_output([cmd[0], str(args.seed), "1", "3", "4", "--aot"]))
            if fallback["probe"]["available"] or any(c["mismatches"] for c in fallback["cases"]):
                raise ValueError("forced AOT check failed")
        result = subprocess.run(cmd, stdout=subprocess.PIPE, timeout=300)
        if result.returncode == -signal.SIGSYS:
            r = json.loads(subprocess.check_output([*cmd, "--aot"], timeout=300))
            r["probe"].update(signal=signal.SIGSYS, stage="SYSCALL", errno=0)
        else:
            result.check_returncode()
            r = json.loads(result.stdout)
    stats["probe_ms"] = r.pop("probe_ms")
    if negative:
        r["negative"] = {"rejected": rejected, "forced_aot": True}
    host = dict(cpu=cpu, features=features, os=platform.platform(), page_size=os.sysconf("SC_PAGE_SIZE"),
                compiler=compiler, flags=spec.FLAGS, python=platform.python_version())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=spec.ROOT, text=True).strip()
    r.update(schema="selkie.wave59.v1", commit=commit, target=target, host=host,
             source_sha256=source, stencil_sha256=stencil, harness_sha256=harness_digest(),
             build=stats, verdict="PASS", failures=[],
             measurement=dict(suite=args.suite, seed=args.seed, warmup=args.warmup, rounds=args.rounds,
                              batch=args.batch, dfa_output="compact_scores", dfa_timed_state=11,
                              publication="single_thread_stitch", mprotect="rw_r_rw",
                              stress="mock_telemetry_unsanitized", selection="candidate_at_expected_reuse"))
    for case in r["cases"]:
        reuse = REUSE[case["op"]]
        case["expected_reuse"] = reuse
        enabled = r["probe"]["available"] and policy.eligible(case, target, reuse)
        case["selected"] = "jit" if enabled else "aot"
        if case["mismatches"]:
            r["failures"].append(case["op"] + " mismatch")
    if r["telemetry"]["stripped_ratio"] > 1.03:
        r["failures"].append("stripped exceeds 1.03x plain")
    if not validate_receipt(r, target=target):
        r["verdict"] = "FAIL"
        if not r["failures"]:
            r["failures"].append("invalid measurements or identity")
    return r


def summary(r):
    print(r["schema"], r["target"], r["runtime_mode"], r["probe"]["method"], r["verdict"])
    print("case              bytes miss  jit_ns  baselines ns / speedup / N* build:precomputed  selected")
    for c in r["cases"]:
        name = c["regime"] if c["op"] == "dfa" else c["op"]
        parts = []
        for key in policy.BASES[c["op"]]:
            stars = c["n_star"]
            parts.append(f"{key} {c['baselines_ns'][key]:.2f}/{c['speedups'][key]:.3f}x/"
                         f"{stars[key] or '-'}:{stars[key+'_precomputed'] or '-'}")
        print(f"{name:16} {c['code_bytes']:5} {c['mismatches']:4} {c['jit_ns']:8.2f}  "
              + "  ".join(parts) + "  " + c["selected"])
        if c["op"] == "fused":
            print(f"  best {c['speedups']['best']:.4f}x paired_p5 {c['speedups']['paired_p5']:.4f}x")
        if c["op"].startswith("sparse"):
            print(f"  max_abs_err {c['max_abs_err']:.8g}")
    t = r["telemetry"]
    print(f"stripped/plain {t['stripped_ratio']:.4f}x tax {t['tax_pct']:.2f}% "
          f"hits {t['observed_hits']}/{t['injected_hits']} post_switch {t['post_switch_increments']}")
    for failure in r["failures"]:
        print(failure)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=("auto", *spec.TARGETS), default="auto")
    p.add_argument("--suite", choices=("all", "bench", "negative"), default="all")
    for key, value in dict(seed=59003, warmup=20, rounds=31, batch=128).items():
        p.add_argument("--" + key, type=int, default=value)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.warmup < 0 or args.rounds < 1 or args.batch < 1 or not 0 <= args.seed < 2**32:
        p.error("invalid measurement settings")
    r = run(args)
    args.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    summary(r)
    if r["verdict"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
