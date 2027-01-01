"""Ownership, integrated receipts and static wheel contents."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from . import cert, spec


def paths(prefix, names):
    return {prefix + name for name in names.split()}


A = (paths("selkie/jit/", "__init__.py abi.h build_ext.py arena.hpp slot.hpp stitch.hpp probe.cpp runtime.cpp")
     | paths("tools/w59/", "extract.py stress.cpp hardened.cpp")
     | paths("selkie/tests/", "test_w59_runtime.py test_w59_extract.py test_w59_fallback.py test_dag_acyclic.py")
     | {"selkie/cli.py"})
HEADERS = {f"selkie/jit/generated/{target}_stencils_gen.hpp" for target in spec.TARGETS}
B = (paths("selkie/jit/", "_native.py policy.py dfa_filter.py telemetry.py micro_ops.py kernels.cpp aot.cpp")
     | HEADERS | {"selkie/serve/dfa_sampling.py"}
     | paths("tools/w59/", "mock_abi.h mock_runtime.cpp stencils.cpp spec.py regen.py bench.cpp cert.py check.py "
                           "stencils_x86_64.cpp stencils_macos_arm64.cpp")
     | paths("selkie/tests/", "test_w59_dfa_filter.py test_w59_telemetry.py test_w59_micro_ops.py test_w59_cert.py"))


def check_wheel(directory):
    wheels = list(directory.glob("*.whl"))
    if not wheels:
        raise ValueError("no wheels")
    required = HEADERS | {p for p in A | B if p.startswith("selkie/jit/")}
    for path in wheels:
        with ZipFile(path) as wheel:
            names = set(wheel.namelist())
            bad = {p for p in names if p.endswith((".so", ".dylib", ".o", ".bc", ".ll"))}
            missing = required - names
            if missing or bad:
                raise ValueError(f"{path.name} missing {sorted(missing)}, forbidden {sorted(bad)}")
            for name in HEADERS:
                if wheel.read(name) != (spec.ROOT / name).read_bytes():
                    raise ValueError(f"stale {name}")
        print(path.name, "static contents OK")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("paths").add_argument("--owner", required=True, choices=("a", "b", "merged"))
    sub.add_parser("receipts").add_argument("files", nargs="+", type=Path)
    sub.add_parser("wheel").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "paths":
        allowed = {"a": A, "b": B, "merged": A | B}[args.owner]
        actual = set(sys.stdin.read().splitlines())
        unknown = actual - allowed
        if unknown:
            raise SystemExit("unexpected paths: " + ", ".join(sorted(unknown)))
        print(f"owner={args.owner} paths={len(actual)} OK")
    elif args.action == "receipts":
        for path in args.files:
            receipt = json.loads(path.read_bytes())
            if not cert.validate_receipt(receipt):
                raise SystemExit(f"invalid receipt {path}")
            print(path, "OK")
    else:
        check_wheel(args.directory)


if __name__ == "__main__":
    main()
