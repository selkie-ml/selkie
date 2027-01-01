"""Check Wave 69 ownership against the Slice 3 section 3.3 manifest."""
import argparse
from collections import Counter
from pathlib import PurePosixPath
import subprocess
import sys


MANIFEST = {
    "69A": (
        "pyproject.toml",
        "MANIFEST.in",
        "selkie/target.py",
        "selkie/probe.py",
        "selkie/calibrate.py",
        "selkie/hw_knowledge.py",
        "selkie/hw_characterize.py",
        "selkie/hw_detect.py",
        "selkie/hw_catalog.py",
        "selkie/hw_bayes.py",
        "selkie/learn_math.py",
        "selkie/schedule.py",
        "selkie/_schedule.py",
        "selkie/sim.py",
        "selkie/model_sim.py",
        "selkie/weight_residency.py",
        "selkie/weight_stream.py",
        "selkie/rope.py",
        "selkie/cli.py",
        "selkie/__init__.py",
        "selkie/lower/hw_solver.py",
        "selkie/lower/sku_planner.py",
        "selkie/lower/physical_pricing.py",
        "selkie/lower/joint_selection.py",
        "selkie/lower/fusion_cost.py",
        "selkie/lower/counter_guided.py",
        "selkie/lower/learn_verify.py",
        "selkie/lower/dsl.py",
        "selkie/lower/contraction_schedule.py",
        "selkie/runtime/learn_*.py",
        "selkie/backends/*/learn.py",
        "selkie/backends/*/learn_probes.*",
        "selkie/tests/test_dag_acyclic.py",
        "selkie/tests/test_physical_calibration.py",
        "selkie/tests/test_physical_overlay.py",
        "selkie/tests/test_physical_wiring.py",
    ),
    "69B": (
        "selkie/algebra/resource_fabric.py",
        "selkie/algebra/timeline.py",
        "selkie/runtime/whole_chip_conc.py",
        "selkie/runtime/unified_serving.py",
        "selkie/runtime/frozen_plan.py",
        "selkie/backends/selkie_rt/rt_kkt_conc.h",
        "selkie/backends/apple_ane/gpu_bridge.py",
        "selkie/backends/cuda_cute/pure_decode.py",
        "selkie/backends/cuda_cute/pure_prefix.py",
        "selkie/backends/cuda_cute/tcgen05_w4a16.py",
        "selkie/backends/cuda_cute/probe.cu",
        "selkie/backends/metal4/superpage_arena.py",
        "selkie/backends/metal4/inkling_ms_fused_epochs.py",
        "selkie/backends/metal4/whole_m5u_serving.py",
        "selkie/backends/cpu_sme/probe_driver.py",
        "selkie/backends/cpu_sme/build_ext.py",
        "selkie/backends/cpu_sme/cpu58_kv.cpp",
        "selkie/backends/cpu_sme/cpu58_sparse.cpp",
        "selkie/backends/cpu_sme/cpu58_lut.cpp",
        "selkie/tests/test_superpage_arena.py",
        "selkie/tests/test_whole_chip_conc.py",
        "selkie/tests/test_cpu58_kv.py",
        "selkie/tests/test_cpu58_sparse.py",
    ),
    "69C": (
        "selkie/jit/**",
        "tools/w59/**",
        "selkie/lower/execution_ir.py",
        "selkie/lower/execution_plan.py",
        "selkie/lower/dag_scheduler.py",
        "selkie/lower/barrier_coalesce.py",
        "selkie/lower/bytespan_annotator.py",
        "selkie/lower/scratch_arena.py",
        "selkie/lower/compact_tiles.py",
        "selkie/backends/cuda_cute/graph_runner.py",
        "selkie/backends/cuda_cute/graph.cu",
        "selkie/backends/cuda_cute/graph_planning.py",
        "selkie/backends/cuda_cute/compact_moe.py",
        "selkie/backends/cuda_cute/emit.py",
        "selkie/backends/cuda_cute/ops_cuh.py",
        "selkie/backends/cuda_cute/pure_serve_engine.py",
        "selkie/backends/cuda_cute/serve_adapter.py",
        "selkie/backends/cuda_cute/decode_helpers.py",
        "selkie/backends/metal4/qwen4_plan.py",
        "selkie/backends/metal4/qwen4_kernels.py",
        "selkie/backends/metal4/runner.py",
        "selkie/backends/metal4/runner.cpp",
        "selkie/backends/metal4/inkling_ms_plan.py",
        "selkie/backends/metal4/inkling_ms_spec_plan.py",
        "selkie/backends/metal4/inkling_ms_spec_kernels.py",
        "selkie/backends/metal4/serve_adapter.py",
        "selkie/backends/rocm_hip/graph_runner.py",
        "selkie/backends/rocm_hip/hip_graph.cpp",
        "selkie/backends/rocm_hip/transformer.hip",
        "selkie/backends/rocm_hip/gfx942_kernels.hip",
        "selkie/backends/rocm_hip/real_model.py",
        "selkie/backends/rocm_hip/serve_adapter.py",
        "selkie/backends/rocm_hip/kernels.py",
        "selkie/backends/cpu_sme/cpu58_ops.py",
        "selkie/backends/cpu_sme/runner.py",
        "selkie/backends/cpu_sme/serve_adapter.py",
        "selkie/serve/engine.py",
        "selkie/tests/test_w59_*.py",
        "selkie/tests/test_w31_b300_core_ir.py",
        "selkie/tests/test_device_plans.py",
        "selkie/tests/test_compact_tiles.py",
        "selkie/tests/test_qwen4_direct_m4.py",
        "selkie/tests/test_metal4_runner.py",
        "selkie/tests/test_inkling_ms.py",
        "selkie/tests/test_rocm_hip.py",
        "selkie/tests/test_wave66a_rocm_kinks.py",
    ),
}
A0 = {"selkie/representation_contracts.py", "selkie/tests/test_w69_contracts.py",
      "tools/w69_owners.py"}


def matches(path, pattern):
    if pattern.endswith("/**"):
        return path.startswith(pattern[:-2])
    # PurePath.match alone also matches suffixes below unrelated directories.
    return path.count("/") == pattern.count("/") and PurePosixPath(path).match(pattern)


def new_owner(path):
    if path.startswith(("selkie/jit/", "tools/w59/")):
        return "69C"
    if path.startswith("selkie/speculate/"):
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
        parser.error("expected 69A, 69B or 69C and a base revision")
    return check_diff(pkg, base)


if __name__ == "__main__":
    sys.exit(main())
