"""Build and measure the integrated runtime in a disposable directory, then validate its receipt."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import plistlib
import subprocess
import tempfile
import time

from selkie.jit import policy
from . import extract, regen, spec

REUSE = {"dfa": 2, "telemetry": 1, "fused": 1, "sparse_dot": 160, "sparse_matvec": 160}


def harness_digest():
    return spec.digest(*(spec.HERE / name for name in (
        "bench.cpp", "mock_abi.h", "spec.py", "regen.py", "stencils.cpp", "cert.py",
        "stencils_x86_64.cpp", "stencils_macos_arm64.cpp", "stress.cpp", "hardened.cpp", "extract.py")))


def validate_receipt(r, *, target=None):
    try:
        target = target or spec.host_target()
        if not policy.validate_receipt(r, target=target, op="dfa", shape=(12, 151936)):
            return False
        p, h = r["probe"], r["host"]
        if (r["runtime_mode"] != "real_runtime" or r["harness_sha256"] != harness_digest()
                or h["flags"] != spec.FLAGS or h["os"] != platform.platform()
                or h["python"] != platform.python_version()
                or p["method"] not in ("memfd", "map_jit", "none")
                or (p["available"] and (p["stage"] != "EXECUTE" or p["errno"] or p["signal"]))):
            return False
        measurement = r["measurement"]
        if (measurement["suite"] not in ("bench", "negative", "all")
                or not all(type(measurement[k]) is int and measurement[k] >= minimum
                           for k, minimum in (("warmup", 0), ("seed", 0), ("rounds", 1), ("batch", 1)))
                or type(r["checksum"]) is not int or not r["checksum"]
                or not all(r["build"][k] > 0 for k in ("library_bytes", "cold_ms", "probe_ms"))
                or not valid_stress(r["stress"], "release", measurement)):
            return False
        if measurement["sanitizers"]:
            if set(r["sanitizers"]) != {"asan_ubsan", "tsan"} or not all(
                    valid_stress(data, mode, measurement) for mode, data in r["sanitizers"].items()):
                return False
        if measurement["hardened_runtime"]:
            tests = r["hardened_runtime"]
            if (target != "macos_arm64" or tests["with_entitlement"]["method"] != 2
                    or tests["with_entitlement"]["status"] != 0 or tests["with_entitlement"]["supported"] != 1
                    or tests["without_entitlement"]["status"] != 1 or tests["without_entitlement"]["supported"]):
                return False
        if any(type(measurement[k]) is not bool or measurement[k] != (k in r)
               for k in ("sanitizers", "hardened_runtime")):
            return False
        if measurement["suite"] != "bench" and r["negative"] != {"forced_aot": True, "rejected": 12}:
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
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError, OSError):
        return False


def valid_stress(data, mode, measurement):
    return (data["mode"] == mode
            and all(type(data[k]) in (int, float) and math.isfinite(data[k])
                    for k in ("p50_us", "p95_us", "max_us"))
            and 0 <= data["p50_us"] <= data["p95_us"] <= data["max_us"]
            and all(type(data[k]) is int and data[k] == measurement["stress_" + k] > 0
                    for k in ("calls", "swaps", "readers")) and data["readers"] <= 62)


def compile_unit(tmp, *args):
    env = dict(os.environ, TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([*regen.compiler(spec.host_target()), *spec.FLAGS, *args], cwd=tmp, env=env, check=True)


def build(tmp, target):
    darwin = target == "macos_arm64"
    start = time.monotonic_ns()
    objects = []
    for name in ("probe", "runtime", "kernels", "aot"):
        objects.append(name + ".o")
        compile_unit(tmp, "-c", spec.JIT / (name + ".cpp"), "-o", objects[-1])
    library = tmp / ("sj.dylib" if darwin else "sj.so")
    compile_unit(tmp, "-dynamiclib" if darwin else "-shared", *objects, "-o", library)
    stats = {"cold_ms": (time.monotonic_ns()-start)/1e6, "library_bytes": library.stat().st_size}
    compile_unit(tmp, spec.HERE/"bench.cpp", *objects, "-o", "bench")
    return stats


def stress(tmp, args, mode, available):
    flags = {"release": [], "asan_ubsan": ["-fsanitize=address,undefined"],
             "tsan": ["-fsanitize=thread"]}[mode]
    if flags:
        flags.extend(["-O1", "-g", "-fno-omit-frame-pointer", "-fno-sanitize-recover=all"])
    if mode == "tsan" and spec.host_target() == "linux_aarch64":
        flags.append("-no-pie")
    exe = tmp / ("stress-" + mode)
    compile_unit(tmp, "-DSJ_ENABLE_TEST_HOOKS", *flags, spec.HERE/"stress.cpp",
                 spec.JIT/"probe.cpp", spec.JIT/"runtime.cpp", "-o", exe)
    cmd = [exe, "--mode", mode, "--calls", str(args.stress_calls), "--swaps", str(args.stress_swaps),
           "--readers", str(args.stress_readers)]
    if not available:
        cmd.append("--aot")
    env = os.environ.copy()
    # LeakSanitizer needs access to other threads' /proc entries. Keep this
    # run scoped to ASan and UBSan unless the caller explicitly opts in.
    env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
    for key in ("ASAN_OPTIONS", "UBSAN_OPTIONS", "TSAN_OPTIONS"):
        env[key] = env.get(key, "") + ":halt_on_error=1"
    # Linux ASLR can place the loader in GCC TSan's shadow range before main.
    # Retry only this startup failure. Never retry a diagnostic from the test.
    for attempt in range(32):
        result = subprocess.run(cmd, env=env, capture_output=True, timeout=900)
        if (mode == "tsan" and attempt < 31 and result.returncode == 66 and not result.stdout
                and result.stderr.startswith(b"FATAL: ThreadSanitizer: unexpected memory mapping ")
                and len(result.stderr.splitlines()) == 1):
            continue
        if result.returncode or result.stderr:
            raise RuntimeError(f"{mode} stress failed ({result.returncode}): "
                               + result.stderr.decode(errors="replace"))
        return json.loads(result.stdout)


def hardened(tmp):
    plist = tmp / "allow-jit.plist"
    plist.write_bytes(plistlib.dumps({"com.apple.security.cs.allow-jit": True}))
    results = {}
    for name, expectation, options in (("with_entitlement", "--expect-map-jit", ["--entitlements", plist]),
                                       ("without_entitlement", "--expect-fallback", [])):
        exe = tmp / name
        compile_unit(tmp, spec.HERE/"hardened.cpp", "probe.o", "runtime.o", "-o", exe)
        subprocess.run(["codesign", "--force", "--sign", "-", "--options", "runtime", *options, exe],
                       check=True)
        results[name] = json.loads(subprocess.check_output([exe, expectation], timeout=30,
                                   env=dict(os.environ, SJ_PROBE_SELF_EXEC="1")))
    return results


def negatives(tmp, target):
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
    # Exercise the host object parser on real relocatable objects.
    pad, branch = ("endbr64", "jmp") if target == "linux_x86_64" else ("hint #34", "b")
    for body in ("nop", pad + "\n.space 2048", pad + "\n" + branch + " external_symbol"):
        source = tmp / "invalid.s"
        source.write_text(".text\n" + body + "\nret\n")
        obj = tmp / "invalid.o"
        subprocess.run([*regen.compiler(target), "-c", source, "-o", obj], check=True)
        try:
            extract.extract(obj.read_bytes(), require_landing_pad=True)
        except ValueError:
            continue
        raise ValueError("accepted malformed object")
    subprocess.run([tmp/"bench", "--negative-stitch"], check=True)
    return 12


def run(args):
    target, cpu, features, compiler = policy.host_identity()
    if args.target not in ("auto", target):
        raise ValueError("certification must run on the target host")
    if args.hardened_runtime and target != "macos_arm64":
        raise ValueError("--hardened-runtime requires macos_arm64")
    header = spec.JIT / "generated" / f"{target}_stencils_gen.hpp"
    if header.read_bytes() != regen.generate(target):
        raise ValueError("stale generated header")
    source, stencil = policy.digests(target)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stats = build(tmp, target)
        cmd = [str(tmp/"bench"), str(args.seed), str(args.warmup), str(args.rounds), str(args.batch)]
        negative = args.suite in ("all", "negative")
        if negative:
            rejected = negatives(tmp, target)
            fallback = json.loads(subprocess.check_output([cmd[0], str(args.seed), "1", "3", "4", "--aot"]))
            if (fallback["probe"]["available"] or len(fallback["cases"]) != len(policy.CASES)
                    or any(c["mismatches"] or c["code_bytes"] or c["jit_ns"] for c in fallback["cases"])):
                raise ValueError("forced AOT check failed")
        r = json.loads(subprocess.check_output(cmd, timeout=300))
        available = r["probe"]["available"]
        rel = stress(tmp, args, "release", available)
        for k in ("torn", "uaf", "sanitizer_errors"):
            rel[k] = max(rel[k], r["stress"][k])
        r["stress"].update(rel)
        if args.sanitizers:
            r["sanitizers"] = {mode: stress(tmp, args, mode, available) for mode in ("asan_ubsan", "tsan")}
        if args.hardened_runtime:
            r["hardened_runtime"] = hardened(tmp)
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
                              publication="sj_publish", mprotect="rw_r_rw",
                              stress_calls=args.stress_calls, stress_swaps=args.stress_swaps,
                              stress_readers=args.stress_readers, sanitizers=args.sanitizers,
                              hardened_runtime=args.hardened_runtime, selection="candidate_at_expected_reuse"))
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
    p.add_argument("--stress-calls", type=int, default=40000000)
    p.add_argument("--stress-swaps", type=int, default=100000)
    p.add_argument("--stress-readers", type=int, default=6)
    p.add_argument("--sanitizers", action="store_true")
    p.add_argument("--hardened-runtime", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.warmup < 0 or args.rounds < 1 or args.batch < 1 or not 0 <= args.seed < 2**32:
        p.error("invalid measurement settings")
    if not (0 < args.stress_calls < 2**32 and 0 < args.stress_swaps < 2**32
            and 1 <= args.stress_readers <= 62):
        p.error("invalid stress settings")
    r = run(args)
    os.makedirs(args.output.parent, exist_ok=True)
    args.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    summary(r)
    if r["verdict"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
