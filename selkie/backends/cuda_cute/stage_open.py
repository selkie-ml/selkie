"""Local-only, default-deny builder and single-use B300 tmpfs transport."""

import argparse
import ast
import hashlib
import io
import json
import os
import re
import secrets
import shlex
import subprocess
import tarfile
from functools import partial
from pathlib import Path
from selkie._audit import reserved_identifier

ROOT = Path(__file__).resolve().parents[2]

WORK = Path(os.environ.get("SELKIE_STAGE_DIR", "selkie_stage"))
BASE_REVISION = "160ca3fa1f5bfa18956f89642beb356b28fc3d3f"
CUDA = "backends/cuda_cute/"
EXTRA = r"experiments/|metal4/|apple_ane/|cpu_sme/|tpu_pallas/|reviews/|workers/|results/|\.md\b|_results\.json"
_LAYOUT_LEAVES = ("algebra/layout", "algebra/ring")
_OPTIONAL_LEAVES = (*_LAYOUT_LEAVES, "rope")
CORE = (
    "_platform",
    "_schedule",
    "algebraic_proof",
    "contracts",
    "epsilon",
    "ops",
    "ir",
    "numeric",
    "proof_kernel",
    "regions",
    "scan_accounting",
    "verifier_core",
    "w53_api",
    "weight_residency",
    "algebra/fidelity",
    *_OPTIONAL_LEAVES,
    "lower/counters",
    "lower/gqa_flash_decode",
    "lower/plan",
    "lower/physical_ir",
    "models/llama",
    "models/qwen3",
    "models/qwen4",
)
GENERIC = (
    "cuda_libs",
    "cascade_attn",
    "causal_slice_lower",
    "emit",
    "graph_runner",
    "ops_cuh",
    "kernel_utils",
    "graph_planning",
    "sm103_kernels",
)
NUMCHECK = (
    "__init__", "adjoint", "bank", "budget", "cases", "cegar", "command", "diagnose",
    "invariants", "oracle", "registry", "report", "runner", "shrink", "translation", "types",
)
MODELS = """from .llama import llama3_8b
from .qwen3 import qwen3_30b_a3b
from .qwen4 import qwen4_35b_a3b, qwen4_mtp
"""


def source(path):
    file = ROOT / path
    if file.resolve() != file or not file.is_file():
        raise ValueError(f"unsafe or missing source {path}")
    return file.read_text()


def select(path, names, *, read=source):
    """Take only named top-level definitions or single-name assignments."""
    body = read(path + ".py")
    nodes = {}
    for node in ast.parse(body).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            nodes[node.name] = node
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name)):
            nodes[node.targets[0].id] = node
    lines = body.splitlines(True)
    return "\n".join(
        "".join(lines[(getattr(n, "decorator_list", None) or [n])[0].lineno - 1 : n.end_lineno])
        for n in (nodes[k] for k in names.split())
    )


def cut(body, start, end):
    i = body.index(start)
    return body[:i] + body[body.index(end, i + len(start)) :]


def _add_numcheck(files, source, extract):
    # Only include the extension API. The standalone archive doesn't need
    # model builders or the built-in model catalog.
    registry = source("registry.py").split("DEFAULT_REGISTRY =", 1)[0]
    files["registry.py"] = "".join(
        line for line in registry.splitlines(True) if not line.startswith("from .models.")
    ) + "DEFAULT_REGISTRY = ModelRegistry()\n"
    for name in NUMCHECK:
        path = f"numcheck/{name}.py"
        files[path] = source(path)
    for name in ("check", "regions", "signatures"):
        path = f"lower/{name}.py"
        files[path] = source(path)
    files["schedule.py"] += extract("schedule", "O_PROJ_SPLITS PROJ6_SPLITS")
    files[CUDA + "numcheck.py"] = source(CUDA + "numcheck.py")
    # Only the device sources, without training plans or model registries.
    files[CUDA + "train_emit.py"] = extract(
        CUDA + "train_emit",
        "_ASYNC_MMA _SCALAR_FALLBACK _SCALAR_MMA _STORE_TILE _TILE _TILE_STATE "
        "_GEMM _BACKWARD_PREFIX _REMAT_KERNELS _BACKWARD _OPTIMIZER",
    )

    # The portable registry also supplies the CPU references for standalone checks.
    imports = "import numpy as np\nfrom .contracts import require\n"
    files["carriers.py"] = imports + extract("carriers", "fold_peaks")
    files["pack.py"] = imports + extract(
        "pack", "_SHIFTS _quantize _recover_half_grid pack_q4_g64 unpack_q4_g64"
    )
    files["numpy_ref.py"] += (
        "\nfrom .carriers import fold_peaks\n"
        "from .numeric import bf16_fence_np as _bf, swar_e4m3fn_unpack\n"
        + extract(
            "numpy_ref",
            "max_abs_bits quantize_int8 merge_softmax _weight ref_gated_deltanet_step "
            "ref_gated_deltanet_chunked ref_sparse_indexer_indices",
        )
    )
    # Restrict the gradient oracle's dispatcher to the three registry operations.
    oracle = extract(
        "autodiff",
        "_sum_to _adjoint _masked_matmul _softplus_np _Var _var _where _cat _stack "
        "_rms _tuple_result _backward vjp_numpy _rope _weighted_values "
        "_attention _index_attention _kernel kernel_numpy",
    )
    oracle = cut(oracle, "    if kind is OpKind.EmbeddingLookup:", "    if kind is OpKind.KVQuantCommit:")
    oracle = cut(oracle, "    if kind is OpKind.GQAAttention:", "    if kind is OpKind.SparseIndexerAttention:")
    oracle = cut(oracle, "    if kind is OpKind.RowReduce", '    raise ValueError(f"Unsupported training operator')
    files["autodiff.py"] = "import math\nimport numpy as np\nfrom .ops import OpKind\n" + oracle


def manifest(source=source, *, numcheck=True, include_layout=True, base_leaves=None):
    extract = partial(select, read=source)
    core = CORE if include_layout else tuple(name for name in CORE if name not in _LAYOUT_LEAVES)
    if base_leaves is not None:
        core = tuple(name for name in core if name not in _OPTIONAL_LEAVES
                     or f"selkie/{name}.py" in base_leaves)
    files = {
        x + ".py": source(x + ".py") for x in (*core, *(CUDA + k for k in GENERIC))
    }
    for package in ("", "lower/", "algebra/", "backends/", CUDA):
        files[package + "__init__.py"] = ""
    files["models/__init__.py"] = files["models/spec.py"] = MODELS
    files["dsl.py"] = source("dsl.py").replace(
        "from .autodiff import TrainingGraph", "TrainingGraph = type(None)"
    )
    files["verifier.py"] = cut(
        source("verifier.py"), "from .autodiff import", "from .dsl import"
    )
    files["lower/execution_plan.py"] = source("lower/execution_plan.py")
    if "from .execution_ir import" in files["lower/execution_plan.py"]:
        files["lower/execution_ir.py"] = source("lower/execution_ir.py")
    # Exclude training and deployment report construction from the serving-only package.
    files["lower/dsl.py"] = (
        "class TargetLoweringReport:\n    def __init__(self):\n        raise TypeError\n"
    )
    files["schedule.py"] = (
        "from .contracts import require\n"
        + next(
            line
            for line in source("schedule.py").splitlines()
            if line.startswith("NVIDIA_ARCHES =")
        )
        + "\n"
        + "def schedule_arch(profile):\n    return profile.key.arch\n"
        "def schedule_backend(profile):\n    return 'cuda_cute' if profile.key.arch == 'sm103' else None\n"
        + extract("schedule", "load_nvidia_table _nvidia_table")
    )
    files["schedule.py"] = (
        "from functools import cache\nfrom copy import deepcopy\n"
        "from importlib.resources import files\nimport json\n" + files["schedule.py"]
    )
    files["tables/nvidia_sm103_mig1g.json"] = source("tables/nvidia_sm103_mig1g.json")
    files["numpy_ref.py"] = (
        "import numpy as np\n"
        + extract(
            "numpy_ref",
            "_sigmoid _paths _delta_inputs _rank_one _delta_update "
            "_delta_replay ref_gated_deltanet_verify_journal "
            "ref_gated_deltanet_commit_journal",
        )
    )
    files[CUDA + "graph.cu"] = source(CUDA + "graph.cu")
    files[CUDA + "kernel_utils.py"] = files[CUDA + "kernel_utils.py"].replace(
        'DEFAULT_ARCH = "sm89"', 'DEFAULT_ARCH = "sm103"')
    decode = source(CUDA + "decode_helpers.py")
    decode = cut(decode, "from selkie.models.llama", "from selkie.dsl")
    decode = cut(decode, "def models():", "def _bytes")
    files[CUDA + "open_decode.py"] = decode.replace("19 << 30", "28 << 30")
    files[CUDA + "cert_parity.py"] = source(CUDA + "cert_parity.py").split("_TRAIN =")[
        0
    ]
    nv = source(CUDA + "nvcc_probe.py")
    files[CUDA + "nvcc_probe.py"] = (
        nv[: nv.index("from ...probe")]
        + "from selkie.schedule import NVIDIA_ARCHES as _ARCHES\n_library_fd_lock = Lock()\n_next_library_fd = 3\n"
        + extract(
            CUDA + "nvcc_probe",
            "_windows_cache_root _cleanup_dll unload_ram_cdll ram_cache_root ram_cuda_env arch_capabilities nvcc_path nvcc_version "
            "_nvcc_output _release _checked_toolchain _device_arch cuda_available load_ram_cdll _check_toolkit",
        )
    )
    files[CUDA + "cuda_driver.py"] = (
        "from .nvcc_probe import _check_toolkit, load_ram_cdll, cuda_available, nvcc_path, nvcc_version\n"
    )
    files[CUDA + "open_causal.py"] = (
        "import ctypes as ct\nimport numpy as np\nfrom selkie.dsl import WorkWindow\n"
        "from .causal_slice_lower import emit_causal_zero_fill_kernels\n"
        "from .graph_runner import (CudaGraphSession, CudaKernelBinding, LiveCudaGraphDriver, MockCudaGraphDriver, "
        "build_causal_zero_fill_plan, compile_cuda_library)\nfrom .nvcc_probe import arch_capabilities\n"
        "from .ops_cuh import pack_round_control_block\n"
        + extract(CUDA + "certification", "_ARCHES _check _controls _causal_binding _causal")
    )
    if numcheck:
        _add_numcheck(files, source, extract)
    return {"selkie/" + path: body.encode() for path, body in files.items()}


def gate(stage):
    stage = Path(stage).absolute()
    if stage.resolve() != stage or not stage.is_dir():
        raise ValueError("invalid stage")
    receipt = {label: {"rc": 1, "hits": 0} for label in ("contents", "paths")}
    for path in stage.rglob("*"):
        if path.is_symlink() or reserved_identifier(path.relative_to(stage).as_posix().encode()):
            raise ValueError("unsafe stage path")
        if path.is_file() and reserved_identifier(path.read_bytes()):
            raise ValueError("unsafe stage contents")
    return receipt


def base_manifest():
    """Read only the builder's allowlist from the pinned unified trunk."""

    def read(path):
        # Compare only the open GPU implementations. Both sides use the
        # standalone graph, verification and staging dependencies.
        if path not in (CUDA + "sm103_kernels.py",
                        "tables/nvidia_sm103_mig1g.json"):
            return source(path)
        pinned = subprocess.check_output(
            ["git", "show", f"{BASE_REVISION}:selkie/{path}"], cwd=ROOT
        ).decode()
        if path == CUDA + "sm103_kernels.py":
            # The frozen GPU sources use the current host packing ABI.
            host = source(path)
            packed = "_numpy_weights _panel_words pack_panel pack_mma_panel pack_expert_lanes"
            nodes = ast.parse(pinned).body
            lines = pinned.splitlines(keepends=True)
            for node in nodes:
                if isinstance(node, ast.FunctionDef) and node.name in packed.split() + ["_packed_like"]:
                    lines[node.lineno-1:node.end_lineno] = [""] * (node.end_lineno-node.lineno+1)
            return ("import numpy as np\n" + "".join(lines) + "\n"
                    + select(CUDA + "sm103_kernels", packed, read=lambda _: host))
        return pinned

    # A frozen snapshot may predate layout or RoPE. Wave 53 leaves are mandatory.
    paths = ["selkie/" + name + ".py" for name in _OPTIONAL_LEAVES]
    present = subprocess.check_output(
        ["git", "ls-tree", "--full-tree", "--name-only", BASE_REVISION, "--", *paths], cwd=ROOT, text=True
    ).splitlines()
    return manifest(read, numcheck=False, base_leaves=present)


def snapshot(work):
    root = work / "base_open"
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    files = base_manifest()
    audit, _ = _archive(root, files)
    with (work / "base_manifest.json").open("x") as f:
        json.dump(
            {
                path: hashlib.sha256((root / path).read_bytes()).hexdigest()
                for path in files
            },
            f,
            indent=2,
        )
    return audit


def frozen(work, allowed):
    root = work / "base_open"
    audit = gate(root)
    hashes = json.loads((work / "base_manifest.json").read_text())
    expected = {k: hashlib.sha256(v).hexdigest() for k, v in base_manifest().items()}
    leaves = {"selkie/" + name + ".py" for name in _OPTIONAL_LEAVES}
    if hashes != expected or (set(hashes) | leaves) != set(allowed):
        raise ValueError("baseline manifest mismatch")
    for path in leaves - hashes.keys():
        if allowed[path] != source(path.removeprefix("selkie/")).encode():
            raise ValueError("candidate dependency changed")
    files = {}
    for path in hashes:
        src = root / path
        if src.is_symlink() or src.resolve() != src:
            raise ValueError("unsafe baseline")
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[path]:
            raise ValueError("baseline changed")
        if path.startswith("selkie/" + CUDA):
            files[path.replace("/cuda_cute/", "/baseline/")] = data
        elif path == "selkie/tables/nvidia_sm103_mig1g.json":
            # Pin both arms to the same original calibration during replay.
            # Updated measurements are outputs of this comparison.
            files[path] = data
        elif data != allowed[path]:
            raise ValueError("shared baseline dependency changed")
    return files, audit


def build(stage, *, paired=False):
    # Paired comparisons retain exactly the original serving-only dependency set.
    return _archive(stage, manifest(numcheck=not paired), paired=paired)


def _archive(stage, files, *, paired=False):
    stage = Path(stage).absolute()
    if stage != stage.resolve():
        raise ValueError("symlinked stage")
    if paired:
        extra, base_gate = frozen(stage.parent, files)
        files.update(extra)

    stage.mkdir(mode=0o700, parents=True, exist_ok=True)
    stage.chmod(0o700)
    for path in stage.rglob("*"):
        if path.is_symlink() or not (
            path.is_dir()
            or path.is_file()
            and path.relative_to(stage).as_posix() in files
            and path.stat().st_nlink == 1
        ):
            raise ValueError("unexpected stage entry")
    for name, data in files.items():
        if b"\0" in data or re.search(
            EXTRA, name + "\n" + data.decode(), re.IGNORECASE
        ):
            raise ValueError(f"excluded material in {name}")
        if name.endswith(".py"):
            compile(data, name, "exec")
        path = stage / name
        path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
        path.write_bytes(data)
    receipt = gate(stage)
    # Archive the immutable, allowlisted bytes only, never walk the disk for tar.
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, data in sorted(files.items()):
            if (stage / name).read_bytes() != data or reserved_identifier(name.encode() + b"\n" + data):
                raise ValueError("stage changed or failed byte audit")
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode = len(data), 0o600
            tar.addfile(entry, io.BytesIO(data))
    if paired:
        receipt = {"base": base_gate, "combined": receipt}
    return receipt, out.getvalue()


def script(tag, mode):
    if not re.fullmatch("[a-z0-9_]{1,32}", tag) or mode not in (
        "all",
        "probe",
        "kernels",
        "serving",
    ):
        raise ValueError("invalid remote parameters")
    return (
        r"""
set -euo pipefail
test "$(df -T /dev/shm | awk 'NR==2{print $2}')" = tmpfs
test -z "$(ls -A /dev/shm)"
umask 077
ulimit -c 0
workspace=$(find /workspace /root -iname "*selkie*" -print)
test -z "$workspace"
trap 'rm -rf /dev/shm/selkie_b300_TAG /dev/shm/.selkie_cache; ls -la /dev/shm >&2; test -z "$(ls -A /dev/shm)" || exit 91; files=$(find /workspace /root -iname "*selkie*" -print) || exit 93; test -z "$files" || exit 93; echo WORKSPACE_CLEAR REMOTE_CLEAN >&2' EXIT
trap 'exit 92' HUP TERM INT
export HOME=/dev/shm/.selkie_cache PYTHONDONTWRITEBYTECODE=1
mkdir -m 700 /dev/shm/selkie_b300_TAG "$HOME"
cd /dev/shm/selkie_b300_TAG
export TMPDIR=$HOME/tmp TMP=$HOME/tmp TEMP=$HOME/tmp CUDA_CACHE_PATH=$HOME/nv
export XDG_CACHE_HOME=$HOME/cache XDG_CONFIG_HOME=$HOME/config CUPTI_CACHE_DIR=$HOME/cupti
export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin" PYTHONPATH="$PWD"
mkdir -m 700 "$HOME"/{tmp,nv,cache,config,cupti}
echo READY
tar -xzf - --no-same-owner
python3 -B -c 'import json, sys; from selkie.backends.cuda_cute import cert_parity, nvcc_probe, open_causal, open_decode; m = sys.argv[1]; a = nvcc_probe._device_arch(); assert a == "sm103" and nvcc_probe.cuda_available(); r = dict(arch=a, toolkit=nvcc_probe.nvcc_version(), verdict="\u2713"); (r.update(kernels=cert_parity.bundle_parity(a)) if m in ("all", "kernels") else None); (r.update(causal=open_causal._causal(a, True), graph_arch=open_decode.graph_plan(4, arch=a).arch) if m in ("all", "serving") else None); print(json.dumps(r, allow_nan=False))' MODE
"""
        .replace("TAG", tag)
        .replace("MODE", mode)
    )


def run(mode, work=WORK, *, transport=()):
    if mode == "snapshot":
        print(snapshot(work))
        return
    gate_result, data = build(work / "stage_open")
    (work / "gate.json").write_text(json.dumps(gate_result, indent=2) + "\n")
    result = {"gate": gate_result, "mode": mode, "verdict": "✗", "cleanup_verified": False}
    print(gate_result, flush=True)
    if mode == "dry":
        return
    if not transport:
        raise ValueError("supply a remote command prefix with --transport")
    cmd = [*transport, "bash --noprofile --norc -c " + shlex.quote(script(secrets.token_hex(6), mode))]
    dest = work / ("pass1_summary.json" if mode == "all" else mode + ".json")
    with (
        (work / (mode + ".log")).open("wb") as log,
        subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log
        ) as remote,
    ):
        ready = remote.stdout.readline() == b"READY\n"
        result["tmpfs_verified"] = ready
        output, _ = remote.communicate(input=data if ready else b"")
    err = (work / (mode + ".log")).read_text(errors="replace")
    result.update(
        remote_rc=remote.returncode,
        cleanup_verified=err.rstrip().endswith("WORKSPACE_CLEAR REMOTE_CLEAN"),
        log_tail=err[-2000:],
    )
    try:
        result["pass1"] = json.loads(output)
        if ready and not remote.returncode and result["cleanup_verified"]:
            result["verdict"] = result["pass1"]["verdict"]
    except (json.JSONDecodeError, KeyError):
        result["error"] = "missing or invalid remote receipt"
    finally:
        dest.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        print(err[-1400:], result["verdict"])
    if result["verdict"] != "✓":
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=["snapshot", "dry", "all", "probe", "kernels", "serving"],
    )
    parser.add_argument("--transport", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    run(args.mode, transport=args.transport)
