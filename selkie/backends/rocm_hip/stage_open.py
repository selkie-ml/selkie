"""Local-only, audited tmpfs transport for open-model HIP certification."""

import argparse
import io
import json
import os
import re
import secrets
import shlex
import subprocess
import tarfile
from pathlib import Path

if not __package__:
    # Direct script invocation also needs the shared algebra package.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from selkie.backends.rocm_hip.kernels import (
    CODECS,
    MODELS,
    MODES,
    add_options,
    benchmark_variants,
    selections,
)

ROOT = Path(__file__).resolve().parents[2]
BACKEND = "backends/rocm_hip/"
TABLE = "amd_gfx942_mi300x.json"
RUNTIME = (
    "__init__.py",
    "hip_graph.cpp",
    "graph_runner.py",
    "gfx942_kernels.hip",
    "transformer.hip",
    "real_model.py",
    "w71c_cert.py",
    "kernels.py",
    "counter_capture.py",
    "numcheck.py",
    "live_cert.py",
)
CORE = (
    "_schedule.py",
    "algebra/__init__.py",
    "algebra/fidelity.py",
    "algebra/layout.py",
    "algebra/ring.py",
    "contracts.py",
    "ops.py",
    "rope.py",
    "ir.py",
    "lower/gqa_flash_decode.py",
    "representation_contracts.py",
    "lower/launch_geometry.py",
    "lower/w71c_binding.py",
    "numeric.py",
    "weight_residency.py",
    "models/llama.py",
    "models/qwen3.py",
    "models/qwen4.py",
    "numcheck/__init__.py",
    "numcheck/oracle.py",
    "numcheck/types.py",
    "numcheck/registry.py",
    "numcheck/bank.py",
)
GENERATED = ("__init__.py", "backends/__init__.py", "models/__init__.py", "verifier_core.py", "counters.py")
ALLOW = frozenset(
    "selkie/" + name
    for name in (*CORE, *GENERATED, "tables/" + TABLE, *(BACKEND + name for name in RUNTIME))
)
from selkie._audit import reserved_identifier

LOOKUP = "Ngram" + "PLE"
DENIED = (
    "geo" + "meter",
    "frontier" + "_4way",
    "geo" + "meter_frontier",
    "lex" + "_slots",
    "meso" + "_cues",
    "role" + "_binder",
    "lbf" + "_gate",
    "Lane" + "Carrier",
    "fox" + "_attn",
    "Mass" + "Router",
    "Partition" + "Merge",
    LOOKUP,
    "Brain" + "-in-a-Box",
    "verify_brain_" + "in_a_box",
    "wsd" + "_remat",
    "/Users/" + "smat",
    "/home/" + "lod",
)
DENIED_TOKENS = ("l" + "cs",)


def _has_denied(text):
    lowered = text.casefold()
    if reserved_identifier(text.encode()):
        return True
    if any(term.casefold() in lowered for term in DENIED):
        return True
    return any(re.search(rf"\b{re.escape(tok.casefold())}\b", lowered) for tok in DENIED_TOKENS)


def source(name):
    path = ROOT / name
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"missing or linked source {name}")
    return path.read_text()


def _cut(body, start, stop, replacement=""):
    i = body.index(start)
    return body[:i] + replacement + body[body.index(stop, i + len(start)) :]


def _bindings_module(body):
    # Keep only the open decoders' commit provenance checks.
    aliases = body[body.index("_ALIASES =") : body.index("def numeric_storage(")]
    fn = body[body.index("def _bindings(") : body.index("_default_registry = None")]
    return (
        """from math import prod
from .contracts import require, VerificationError
from .ir import CommitBinding
from .ops import OpKind
"""
        + aliases
        + fn
        + """
def derive_commit_bindings(spec):
    commit = spec.post_ops[-1]
    require(commit.op is OpKind.TreeVerifyCommit, "missing final commit")
    slots = {slot.name: slot for slot in spec.state_slots}
    sources = {out.name: (op, out) for op in spec.ops for out in op.outputs}
    return _bindings(spec, commit, slots, sources)
"""
    )


def manifest(read=source):
    files = {name: read(name) for name in (*CORE, "tables/" + TABLE, *(BACKEND + name for name in RUNTIME))}
    files["__init__.py"] = files["backends/__init__.py"] = ""
    files["models/__init__.py"] = """from .llama import llama3_8b
from .qwen3 import qwen3_30b_a3b
from .qwen4 import qwen4_35b_a3b, qwen4_mtp
"""
    files["verifier_core.py"] = _bindings_module(read("verifier_core.py"))
    # Only the immutable record and validation helpers are needed during capture.
    records = read("counters.py")
    files["counters.py"] = _cut(
        records[: records.index("def _bank_counts")], "from .hw_knowledge", "GIB_TO_GB ="
    )
    return {"selkie/" + name: body.encode() for name, body in files.items()}


def gate(files):
    if files.keys() != ALLOW:
        raise ValueError("unexpected or missing stage entry")
    for name, data in files.items():
        content = name + "\n" + data.decode()
        if "\0" in content or _has_denied(content):
            raise ValueError(f"excluded material in {name}")
        if name.endswith(".py"):
            compile(data, name, "exec")
        if name.endswith(".json"):
            json.loads(data)
    return {"files": sorted(files), "hits": 0}


def build(read=source):
    """Audit exactly the bytes that will be streamed. Never walk a directory."""
    for local in (BACKEND + "stage_open.py", "tests/test_rocm_hip.py"):
        if _has_denied(source(local)):
            raise ValueError(f"excluded material in {local}")
    files = manifest(read)
    audit = gate(files)
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as archive:
        for name, data in sorted(files.items()):
            entry = tarfile.TarInfo(name)
            entry.mode, entry.size = 0o600, len(data)
            archive.addfile(entry, io.BytesIO(data))
    return audit, out.getvalue()


def script(
    tag, mode, variant=0, abba=False, write_table=False, *, abba_pair=None, models=MODELS, codecs=CODECS,
    lm_head_bf16=False, include_8k1k=False, w71_reference=None,
):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tag) or mode not in MODES:
        raise ValueError("invalid remote parameters")
    variants = benchmark_variants(variant, abba, abba_pair)
    models, codecs = selections(models, MODELS), selections(codecs, CODECS)
    args = ["--out-dir", "receipts", "--mode", mode, "--variant", str(variant)]
    if abba:
        args.append("--abba")
    if abba_pair is not None:
        args += ["--abba-pair", ",".join(map(str, variants))]
    if mode == "real-models":
        args += ["--models", ",".join(models), "--codecs", ",".join(codecs)]
    if mode == "pass4-cert":
        if lm_head_bf16:
            args.append("--lm-head-bf16")
        if include_8k1k:
            args.append("--include-8k1k")
        if w71_reference:
            args.extend(("--w71-reference", str(w71_reference)))
    if write_table:
        args += ["--write-table", "receipts/" + TABLE]
    settings = []
    for name in ("SELKIE_W71_BINDING", "W71B_ATTN_MFMA", "SELKIE_W71_FUSED_ROUTER"):
        value = os.getenv(name, "0")
        if value not in ("0", "1"):
            raise ValueError(f"{name} must be 0 or 1")
        settings.append(f"{name}={value}")
    return r"""
set -euo pipefail
test "$(df -T /dev/shm | awk 'NR==2{print $2}')" = tmpfs
umask 077
ulimit -c 0
STAGE_DIR=/dev/shm/selkie_rocm_TAG
mkdir -m 0700 "$STAGE_DIR"
trap 'rm -rf "$STAGE_DIR"' EXIT
trap 'exit 92' HUP TERM INT
cd "$STAGE_DIR"
export HOME=/dev/shm/.selkie_cache PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export W71_SETTINGS
export TMPDIR=/dev/shm/.selkie_cache/tmp ROCM_CACHE_DIR=/dev/shm/.selkie_cache/rocm
export MIOPEN_USER_DB_PATH=/dev/shm/.selkie_cache/miopen MIOPEN_CUSTOM_CACHE_DIR=/dev/shm/.selkie_cache/miopen
export HIP_CACHE_DIR=/dev/shm/.selkie_cache/hip XDG_CACHE_HOME=$HOME/cache
for dir in "$HOME" "$HOME"/{tmp,rocm,miopen,hip,cache}; do
    mkdir -p -m 0700 "$dir"
    test ! -L "$dir" && test -O "$dir" && test "$(stat -c %a "$dir")" = 700 || exit 93
done
mkdir -m 0700 receipts
echo READY
tar -xf - --no-same-owner
rc=0
/home/hotaisle/rocm-venv/bin/python3 -B -m selkie.backends.rocm_hip.live_cert ARGS >&2 || rc=$?
cd receipts
find . -type f \( -name '*.json' -o -name '*.csv' \) -print0 | tar -cf - --null -T -
exit "$rc"
""".replace("_TAG\n", "_" + tag + "\n").replace(" ARGS ", " " + shlex.join(args) + " ").replace(
        "export W71_SETTINGS", "export " + " ".join(settings))


def _ssh(host, body):
    if not host or host.startswith("-") or not re.fullmatch(r"[\w@.:-]+", host):
        raise ValueError("invalid host")
    return [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oStrictHostKeyChecking=yes",
        "-oConnectTimeout=15",
        host,
        "bash --noprofile --norc -c " + shlex.quote(body),
    ]


def verify_clean(host):
    command = """set -eu
if compgen -G '/dev/shm/selkie_rocm_*' >/dev/null; then exit 90; fi
PYTHONDONTWRITEBYTECODE=1 amd-smi process --json
"""
    result = json.loads(subprocess.check_output(_ssh(host, command)))
    rows = result if isinstance(result, list) else [result]
    for row in rows:
        fields = {k.lower(): v for k, v in row.items()}
        processes = fields.get("process_list", fields.get("processes"))
        if isinstance(processes, str):
            processes = processes.strip().rstrip(".").casefold()
        elif isinstance(processes, list) and processes and all(
            isinstance(item, dict)
            and str(item.get("process_info", "")).strip().rstrip(".").casefold()
            in ("no running processes detected", "no running processes")
            for item in processes
        ):
            processes = []
        if processes not in ([], "no running processes detected", "no running processes"):
            raise RuntimeError("GPU busy or unrecognized process report")
    return result


def _receive(data, out_dir):
    receipts = []
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for item in archive:
            name = Path(item.name)
            target = out_dir / name
            if (
                not item.isfile()
                or name.is_absolute()
                or ".." in name.parts
                or name.suffix not in (".json", ".csv")
                or target.resolve() != target
            ):
                raise ValueError("invalid receipt path")
            target.parent.mkdir(parents=True, exist_ok=True)
            # Preserve raw profiler output even if a failed run left truncated JSON.
            target.write_bytes(archive.extractfile(item).read())
            receipts.append(name.as_posix())
    return receipts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host")
    parser.add_argument("--out-dir", type=Path)
    add_options(parser)
    parser.add_argument("--tag", default=secrets.token_hex(6))
    parser.add_argument("--write-table", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-clean", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run and not args.host:
        parser.error("--host is required for remote commands")
    if args.verify_clean and not args.dry_run:
        print(json.dumps(verify_clean(args.host)))
        return
    audit, payload = build()
    body = script(
        args.tag, args.mode, args.variant, args.abba, bool(args.write_table),
        abba_pair=args.abba_pair, models=args.models, codecs=args.codecs,
        lm_head_bf16=args.lm_head_bf16, include_8k1k=args.include_8k1k, w71_reference=args.w71_reference,
    )
    if args.dry_run:
        print(json.dumps(audit))
        return
    if not args.out_dir:
        parser.error("--out-dir is required for capture")
    out = args.out_dir.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (
        (out / (args.mode + ".log")).open("wb") as log,
        subprocess.Popen(
            _ssh(args.host, body),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
        ) as remote,
    ):
        ready = remote.stdout.readline() == b"READY\n"
        data, _ = remote.communicate(input=payload if ready else b"")
    audit.update(tmpfs_verified=ready, ssh_rc=remote.returncode)
    try:
        names = _receive(data, out) if data else []
        audit["receipts"] = names
        if not ready or remote.returncode or args.mode + ".json" not in names:
            raise SystemExit(remote.returncode or 1)
        json.loads((out / (args.mode + ".json")).read_bytes())
        if args.write_table:
            if TABLE not in names:
                raise RuntimeError("missing calibration table")
            table = (out / TABLE).read_bytes()
            profile = json.loads(table)
            if profile.get("arch") != "gfx942" or "mi300x_gfx942" not in profile.get("profiles", {}):
                raise RuntimeError("invalid calibration table")
            args.write_table.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            args.write_table.write_bytes(table)
    finally:
        (out / (args.mode + "_stage.json")).write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit))


if __name__ == "__main__":
    main()
