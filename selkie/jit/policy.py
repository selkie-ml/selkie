"""Admission uses measurements only. Executable descriptors live in compiled headers."""
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess

TARGETS = ("linux_aarch64", "linux_x86_64", "macos_arm64")
REGIMES = {"clustered": (64, 6144), "dense": (64, 16384), "sparse": (128, 128)}
CASES = {**{("dfa", r): [12, 151936] for r in REGIMES},
         ("telemetry", "toggle"): [4096], ("fused", "fixed"): [4096],
         ("sparse_dot", "csr"): [4096], ("sparse_matvec", "csr"): [32, 1024]}
REUSE = {"dfa": 2, "telemetry": 1, "fused": 1, "sparse_dot": 160, "sparse_matvec": 160}
BASES = {"dfa": ("table", "bitmask", "ranges"), "telemetry": ("plain", "instrumented"),
         "fused": ("unrestricted", "restricted", "fixed"),
         "sparse_dot": ("dense", "list", "packed"), "sparse_matvec": ("dense", "list", "packed")}


def compute_n_star(setup_jit_ns, setup_base_ns, exec_jit_ns, exec_base_ns) -> int | None:
    gain = exec_base_ns - exec_jit_ns
    if gain <= 0:
        return None
    if all(type(x) is int for x in (setup_jit_ns, setup_base_ns, exec_jit_ns, exec_base_ns)):
        return max(0, setup_jit_ns - setup_base_ns) // gain + 1
    return math.floor(max(0., setup_jit_ns - setup_base_ns) / gain) + 1


def select_dfa_backend(*, certified=False, expected_reuse=2, n_star=None,
                       native=True, oversized=False, bitmask=False):
    if oversized:
        return "table"
    if not native:
        return "numpy"
    if certified and n_star is not None and expected_reuse >= n_star > 0:
        return "jit"
    return "bitmask" if bitmask else "ranges"


def should_enable_fused(median_speedup, paired_p5_speedup):
    return (_number(median_speedup) and _number(paired_p5_speedup)
            and median_speedup >= 1.05 and paired_p5_speedup > 1.0)


def should_enable_sparse(*, target, expected_reuse, n_star_vs_best_aot=None,
                         n_star_vs_dense=None, n_star_vs_packed=None):
    def beats(n):
        return type(n) is int and n > 0 and expected_reuse is not None and expected_reuse >= n

    if target in ("linux_aarch64", "macos_arm64"):
        return beats(n_star_vs_best_aot) and expected_reuse >= 160
    return target == "linux_x86_64" and beats(n_star_vs_dense) and beats(n_star_vs_packed)


def threshold(case):
    stars = [case["n_star"][name] for name in BASES[case["op"]] if name != "unrestricted"]
    return None if None in stars else max(stars)


def eligible(case, target, reuse):
    op = case["op"]
    n = threshold(case)
    if op == "fused":
        return (should_enable_fused(case["speedups"]["best"], case["speedups"]["paired_p5"])
                and n is not None and reuse >= n)
    if op.startswith("sparse"):
        return should_enable_sparse(target=target, expected_reuse=reuse, n_star_vs_best_aot=n,
                                    n_star_vs_dense=case["n_star"]["dense"],
                                    n_star_vs_packed=case["n_star"]["packed"])
    if op == "telemetry":
        return case["jit_ns"] <= 1.03 * case["baselines_ns"]["plain"]
    return select_dfa_backend(certified=True, expected_reuse=reuse, n_star=n) == "jit"


def digests(target):
    root = Path(__file__).resolve().parent
    h = sha256()
    for name in ("kernels.cpp", "aot.cpp", "_native.py", "policy.py", "dfa_filter.py",
                 "micro_ops.py", "telemetry.py", "../serve/dfa_sampling.py",
                 "abi.h", "runtime.cpp", "stitch.hpp",
                 "arena.hpp", "slot.hpp", "probe.cpp", "build_ext.py"):
        path = root / name
        if path.exists():
            data = path.read_bytes()
            h.update(len(data).to_bytes(8, "little"))
            h.update(data)
    header = root / "generated" / f"{target}_stencils_gen.hpp"
    return h.hexdigest(), sha256(header.read_bytes()).hexdigest()


def host_identity():
    target = ("macos" if platform.system() == "Darwin" else platform.system().lower())
    target += "_" + platform.machine().lower()
    if target not in TARGETS:
        raise ValueError("unsupported target")
    if target == "macos_arm64":
        features = subprocess.check_output(["sysctl", "-n", "machdep.cpu.features"], text=True).strip()
        if not features:
            raw = subprocess.check_output(["sysctl", "hw.optional.arm"], text=True)
            features = " ".join(
                line.split(":", 1)[0].removeprefix("hw.optional.arm.")
                for line in raw.splitlines()
                if line.endswith(": 1")
            )
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    else:
        first = Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0]
        info = dict(line.split(":", 1) for line in first.splitlines() if ":" in line)
        info = {k.strip(): v.strip() for k, v in info.items()}
        features = info.get("Features", info.get("flags", ""))
        cpu = info.get("model name") or " ".join(info[k] for k in ("CPU implementer", "CPU part"))
    compiler = "clang++" if target == "macos_arm64" else "g++"
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    return target, cpu, sorted(features.split()), version


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _finite(obj, key=None):
    if isinstance(obj, dict):
        return all((key == "n_star" and v is None) or _finite(v, k) for k, v in obj.items())
    if isinstance(obj, list):
        return all(_finite(v) for v in obj)
    return obj is not None and (not isinstance(obj, float) or math.isfinite(obj))


def _metrics(d, names):
    return all(_number(d[k]) and d[k] >= 0 for k in names)


def _valid_case(c, available):
    op = c["op"]
    if c["shape"] != CASES[op, c["regime"]] or c["mismatches"] != 0:
        return False
    if not _metrics(c, ("emit_ns", "setup_ns", "jit_ns", "max_abs_err", "mismatches")):
        return False
    if type(c["code_bytes"]) is not int or not 0 <= c["code_bytes"] <= 2048:
        return False
    if c["selected"] not in ("jit", "aot") or (not available and c["selected"] != "aot"):
        return False
    if available and (not c["code_bytes"] or not c["jit_ns"] or not c["emit_ns"]):
        return False
    if not available and any(c[k] for k in ("code_bytes", "jit_ns", "emit_ns")):
        return False
    bases, speeds, stars = c["baselines_ns"], c["speedups"], c["n_star"]
    if not isinstance(bases, dict) or not set(BASES[op]).issubset(bases):
        return False
    if set(c["baseline_setup_ns"]) != set(bases) or set(stars) != (
            set(bases) | {k + "_precomputed" for k in bases}):
        return False
    if not isinstance(speeds, dict) or not _metrics(speeds, speeds) or c["setup_ns"] < c["emit_ns"]:
        return False
    for name in bases:
        t = bases[name]
        if not _number(t) or t <= 0 or not _metrics(speeds, [name]):
            return False
        if speeds[name] != (t / c["jit_ns"] if available else 0):
            return False
        for key, setup, base in ((name, c["setup_ns"], c["baseline_setup_ns"][name]),
                                 (name + "_precomputed", c["emit_ns"], 0)):
            if not _number(base) or base < 0:
                return False
            expected = compute_n_star(setup, base, c["jit_ns"], t) if available else None
            if stars[key] != expected or (expected is not None and type(stars[key]) is not int):
                return False
    if op == "fused":
        return (c["max_abs_err"] == 0 and _metrics(speeds, ("best", "paired_p5"))
                and speeds["best"] == min(speeds["fixed"], speeds["restricted"]))
    return op.startswith("sparse") or c["max_abs_err"] == 0


def _valid_stress(data, mode, measurement):
    return (isinstance(data, dict) and data["mode"] == mode
            and all(_number(data[k]) for k in ("p50_us", "p95_us", "max_us"))
            and 0 <= data["p50_us"] <= data["p95_us"] <= data["max_us"]
            and all(type(data[k]) is int and data[k] == measurement["stress_" + k] > 0
                    for k in ("calls", "swaps", "readers")) and data["readers"] <= 62
            and not any(data[k] for k in ("torn", "uaf", "sanitizer_errors")))


def validate_receipt(receipt, *, target, op, shape, regime=None, features=None, compiler=None,
                     source_sha256=None, stencil_sha256=None) -> bool:
    """Validate the full receipt before accepting an individual workload."""
    try:
        r = receipt
        if (target not in TARGETS or r["target"] != target or r["schema"] != "selkie.wave59.v1"
                or r["runtime_mode"] != "real_runtime"
                or not re.fullmatch("[0-9a-f]{40}", r["commit"]) or not _finite(r)
                or not re.fullmatch("[0-9a-f]{64}", r["harness_sha256"])
                or r["verdict"] != "PASS" or r["failures"] != []):
            return False
        if source_sha256 is None or stencil_sha256 is None:
            source, stencil = digests(target)
            source_sha256 = source if source_sha256 is None else source_sha256
            stencil_sha256 = stencil if stencil_sha256 is None else stencil_sha256
        for key, expected in (("source_sha256", source_sha256), ("stencil_sha256", stencil_sha256)):
            if r[key] != expected or not re.fullmatch("[0-9a-f]{64}", expected):
                return False
        h, p = r["host"], r["probe"]
        if compiler is None or features is None:
            local, cpu, flags, version = host_identity()
            if local != target or h["cpu"] != cpu or h["page_size"] != os.sysconf("SC_PAGE_SIZE"):
                return False
            compiler = version if compiler is None else compiler
            features = flags if features is None else features
        method = "map_jit" if target == "macos_arm64" else "memfd"
        measurement = r["measurement"]
        if (not all(isinstance(h[k], str) and h[k] for k in ("os", "python", "cpu", "compiler"))
                or not isinstance(h["flags"], list) or not h["features"] or h["compiler"] != compiler
                or not {"-fno-fast-math", "-ffp-contract=off", "-fno-lto"}.issubset(h["flags"])
                or h["features"] != list(features) or not h["page_size"] > 0
                or type(p["available"]) is not bool
                or p["method"] != (method if p["available"] else "none")
                or p["page_size"] != h["page_size"] or type(p["features"]) is not int or p["features"] < 0
                or not isinstance(p["stage"], str) or not p["stage"]
                or (p["available"] and (p["stage"] != "EXECUTE" or p["errno"] or p["signal"]
                                        or p["kern_return"]))
                or not _metrics(p, ("errno", "kern_return", "signal"))
                or not all(_number(r["build"][k]) and r["build"][k] > 0
                           for k in ("cold_ms", "library_bytes", "probe_ms"))
                or measurement["suite"] not in ("bench", "negative", "all")
                or not all(type(measurement[k]) is int and measurement[k] >= minimum
                           for k, minimum in (("warmup", 0), ("seed", 0), ("rounds", 1), ("batch", 1)))
                or type(r["checksum"]) is not int or not r["checksum"]
                or not _valid_stress(r["stress"], "release", measurement)):
            return False
        if any(type(measurement[k]) is not bool or measurement[k] != (k in r)
               for k in ("sanitizers", "hardened_runtime")):
            return False
        if measurement["sanitizers"]:
            if set(r["sanitizers"]) != {"asan_ubsan", "tsan"} or not all(
                    _valid_stress(data, mode, measurement) for mode, data in r["sanitizers"].items()):
                return False
        if measurement["hardened_runtime"]:
            tests = r["hardened_runtime"]
            if (target != "macos_arm64" or tests["with_entitlement"]["method"] != 2
                    or tests["with_entitlement"]["status"] != 0 or tests["with_entitlement"]["supported"] != 1
                    or tests["without_entitlement"]["status"] != 1 or tests["without_entitlement"]["supported"]):
                return False
        if measurement["suite"] != "bench" and r["negative"] != {"forced_aot": True, "rejected": 12}:
            return False
        for lat, keys in ((r["latency_us"]["jit"], ("p50", "p95", "max")),
                          (r["latency_us"]["mprotect"], ("p50", "p95", "max"))):
            if not _metrics(lat, keys) or not lat[keys[0]] <= lat[keys[1]] <= lat[keys[2]]:
                return False
        if bool(r["latency_us"]["jit"]["p50"]) != p["available"]:
            return False
        t = r["telemetry"]
        if (not _metrics(t, ("injected_hits", "observed_hits", "post_switch_increments"))
                or not _number(t["tax_pct"]) or t["injected_hits"] != 3
                or t["observed_hits"] != t["injected_hits"] or t["post_switch_increments"]
                or not _number(t["stripped_ratio"]) or t["stripped_ratio"] > 1.03
                or not 0 <= t["meter_bytes"] <= 2048 or bool(t["meter_bytes"]) != p["available"]):
            return False
        cases = r["cases"]
        if len(cases) != len(CASES) or {(c["op"], c["regime"]) for c in cases} != set(CASES):
            return False
        for c in cases:
            if not _valid_case(c, p["available"]):
                return False
            cop = c["op"]
            enabled = p["available"] and eligible(c, target, REUSE[cop])
            if (c["selected"] != ("jit" if enabled else "aot")
                    or c["expected_reuse"] != REUSE[cop]
                    or not _number(c["fresh_ns"]) or c["fresh_ns"] < 0
                    or bool(c["fresh_ns"]) != p["available"]):
                return False
            if cop == "telemetry":
                b = c["baselines_ns"]
                if (t["stripped_ratio"] != b["stripped"] / b["plain"]
                        or t["tax_pct"] != 100 * (b["instrumented"] / b["stripped"] - 1)):
                    return False
        return any(c["op"] == op and c["shape"] == list(shape)
                   and (regime is None or c["regime"] == regime) for c in cases)
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError, OSError,
            subprocess.SubprocessError, AttributeError, RecursionError):
        return False


@lru_cache(maxsize=4)
def _read(path, stamp, pid):
    receipt = json.loads(Path(path).read_text())
    if not isinstance(receipt, dict):
        return None
    if validate_receipt(receipt, target=receipt.get("target"), op="dfa", shape=(12, 151936)):
        return receipt
    return None


def certified(op, shape, reuse, regime=None):
    """Only an integrated host receipt can enable executable publication."""
    path = os.getenv("SELKIE_W59_RECEIPT")
    if not path:
        return False
    try:
        r = _read(path, os.stat(path).st_mtime_ns, os.getpid())
        if not r or not r["probe"]["available"] or r["probe"]["method"] not in ("memfd", "map_jit"):
            return False
        from .build_ext import jit_probe_all
        if not jit_probe_all().available:
            return False
        return any(c["op"] == op and c["shape"] == list(shape)
                   and (regime is None or c["regime"] == regime)
                   and eligible(c, r["target"], reuse) for c in r["cases"])
    except (KeyError, ValueError, OSError, TypeError):
        return False
