"""Check Wave 71 package ownership and protect the frozen A0 contracts."""
import argparse
from collections import Counter
from pathlib import PurePosixPath
import subprocess
import sys


MANIFEST = {
    "71A": (
        "selkie/lower/hw_solver.py",
        "selkie/lower/physical_pricing.py",
        "selkie/lower/fusion_cost.py",
        "selkie/lower/contraction_schedule.py",
        "selkie/lower/contraction_ir.py",
        "selkie/lower/gqa_flash_decode.py",
        "selkie/hw_knowledge.py",
        "selkie/weight_residency.py",
        "selkie/runtime/learn_*.py",
        "selkie/backends/*/learn.py",
        "selkie/tests/test_physical_calibration.py",
        "selkie/tests/test_physical_overlay.py",
        "selkie/tests/test_physical_wiring.py",
    ),
    "71B": (
        "selkie/backends/rocm_hip/gfx942_kernels.hip",
        "selkie/backends/rocm_hip/transformer.hip",
        "selkie/backends/rocm_hip/learn_probes.py",
        "selkie/backends/cuda_cute/pure_decode.py",
        "selkie/backends/cuda_cute/tcgen05_w4a16.py",
        "selkie/backends/cuda_cute/pure_moe.py",
        "selkie/backends/metal4/hf_q4_kernels.py",
        "selkie/backends/metal4/hf_q4_moe_kernels.py",
        "selkie/backends/tpu_pallas/q4_decode.py",
        "selkie/backends/tpu_pallas/kernels/flash_attn_fp8_kv.py",
        "selkie/backends/tpu_pallas/kernels/ragged_gmm_moe.py",
        "selkie/backends/cpu_sme/portable_kernels.cpp",
        "selkie/backends/cpu_sme/neon_moe_kernels.cpp",
        "selkie/backends/cpu_sme/cpu58_kv.cpp",
    ),
    "71C": (
        "selkie/lower/execution_ir.py",
        "selkie/lower/execution_plan.py",
        "selkie/backends/rocm_hip/real_model.py",
        "selkie/backends/rocm_hip/graph_runner.py",
        "selkie/backends/rocm_hip/hip_graph.cpp",
        "selkie/backends/rocm_hip/kernels.py",
        "selkie/backends/rocm_hip/serve_adapter.py",
        "selkie/backends/rocm_hip/stage_open.py",
        "selkie/backends/rocm_hip/live_cert.py",
        "selkie/backends/cuda_cute/pure_serve_engine.py",
        "selkie/backends/cuda_cute/graph_runner.py",
        "selkie/backends/metal4/runner.py",
        "selkie/backends/metal4/runner.cpp",
        "selkie/backends/cpu_sme/runner.py",
        "selkie/serve/quality_sanity.py",
        "selkie/tests/test_rocm_hip.py",
        "selkie/tests/test_wave66a_rocm_kinks.py",
    ),
}
A0 = {
    "selkie/representation_contracts.py",
    "selkie/insights_contracts.py",
    "selkie/core_ir/ir.py",
    "selkie/tests/test_w69_contracts.py",
    "tools/w69_owners.py",
    "selkie/lower/launch_geometry.py",
    "selkie/tests/test_w71_contracts.py",
    "tools/w71_owners.py",
}


def matches(path, pattern):
    # PurePath.match alone also matches suffixes below unrelated directories.
    return path.count("/") == pattern.count("/") and PurePosixPath(path).match(pattern)


def new_owner(path):
    if path in A0 or path.startswith("selkie/tables/"):
        return "frozen"
    for pkg in MANIFEST:
        tag = "w" + pkg.lower()
        if (path.startswith(f"tools/{tag}/") or
                path.startswith("selkie/") and PurePosixPath(path).name.startswith(tag + "_") or
                matches(path, f"selkie/tests/test_{tag}_*")):
            return pkg
    return "frozen"


def owners(path):
    result = {pkg for pkg, patterns in MANIFEST.items()
              if any(matches(path, pattern) for pattern in patterns)}
    namespace = new_owner(path)
    if namespace != "frozen" or path in A0:
        result.add(namespace)
    return result or {"frozen"}


def classify(path):
    found = owners(path)
    return next(iter(found)) if len(found) == 1 else "overlap"


def git(*args):
    return subprocess.check_output(["git", *args]).decode(errors="surrogateescape")


def paths(*args):
    return git(*args, "-z").split("\0")[:-1]


def check():
    tracked = paths("ls-files")
    counts = Counter()
    for path in tracked:
        owner = classify(path)
        counts[owner] += 1
        if owner == "overlap":
            print(f"overlap {path}", file=sys.stderr)
    unmatched = [pattern for patterns in MANIFEST.values() for pattern in patterns
                 if not any(matches(path, pattern) for path in tracked)]
    for pattern in unmatched:
        print(f"unmatched pattern {pattern}", file=sys.stderr)
    print(*(f"{pkg}={counts[pkg]}" for pkg in (*MANIFEST, "frozen")),
          f"overlaps={counts['overlap']}", f"unmatched={len(unmatched)}")
    return int(bool(counts["overlap"] or unmatched))


def changes(base):
    for revisions in [(f"{base}...HEAD",), ("--cached", "HEAD"), ()]:
        items = iter(paths("diff", "--name-status", "-M", *revisions))
        for status in items:
            source = next(items)
            if status[0] in "RC":
                yield source, False
                yield next(items), True
            else:
                yield source, status == "A"
    for path in paths("ls-files", "--others", "--exclude-standard"):
        yield path, True


def check_diff(pkg, base):
    failed = False
    for path, added in changes(base):
        owner = new_owner(path) if added else classify(path)
        if owner != pkg:
            print(f"{pkg} cannot change {path} ({owner})", file=sys.stderr)
            failed = True
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--check-diff", nargs=2, metavar=("PKG", "BASE"))
    args = parser.parse_args()
    if args.check:
        return check()
    pkg, base = args.check_diff
    if pkg not in MANIFEST or base.startswith("-"):
        parser.error("expected 71A, 71B or 71C and a base revision")
    return check_diff(pkg, base)


if __name__ == "__main__":
    sys.exit(main())
