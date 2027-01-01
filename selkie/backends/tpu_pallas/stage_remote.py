"""Build a deterministic Selkie package and run live certification in remote RAM.

The staging CLI is standalone and requires only the Python standard library.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys
import tarfile
import uuid


_ROOT = Path(__file__).resolve().parents[3]
# Standalone import closure. Adding a sibling module must never export it.
_EXPLICIT_ALLOWLIST: tuple[str, ...] = (
    "selkie/_platform.py",
    "selkie/_schedule.py",
    "selkie/algebra/__init__.py",
    "selkie/algebra/fidelity.py",
    "selkie/algebra/layout.py",
    "selkie/algebra/ring.py",
    "selkie/algebraic_proof.py",
    "selkie/autodiff.py",
    "selkie/backends/__init__.py",
    "selkie/backends/tpu_pallas/__init__.py",
    "selkie/backends/tpu_pallas/algebraic_lower.py",
    "selkie/backends/tpu_pallas/causal_slice_lower.py",
    "selkie/backends/tpu_pallas/cert_cases.py",
    "selkie/backends/tpu_pallas/cert_perf.py",
    "selkie/backends/tpu_pallas/counter_capture.py",
    "selkie/backends/tpu_pallas/emit.py",
    "selkie/backends/tpu_pallas/host_ple.py",
    "selkie/backends/tpu_pallas/kernels/__init__.py",
    "selkie/backends/tpu_pallas/kernels/cascade_attn.py",
    "selkie/backends/tpu_pallas/kernels/chunked_gated_deltanet.py",
    "selkie/backends/tpu_pallas/kernels/flash_attn_fp8_kv.py",
    "selkie/backends/tpu_pallas/kernels/flash_attn_train.py",
    "selkie/backends/tpu_pallas/kernels/post_qkv_rope.py",
    "selkie/backends/tpu_pallas/kernels/primitives.py",
    "selkie/backends/tpu_pallas/kernels/ragged_gmm_moe.py",
    "selkie/backends/tpu_pallas/kernels/repack_q4.py",
    "selkie/backends/tpu_pallas/kernels/shortlist_w8a8.py",
    "selkie/backends/tpu_pallas/kernels/sparse_indexer_attn.py",
    "selkie/backends/tpu_pallas/kernels/w8a8_dense.py",
    "selkie/backends/tpu_pallas/live_cert.py",
    "selkie/backends/tpu_pallas/numcheck.py",
    "selkie/backends/tpu_pallas/probe_driver.py",
    "selkie/backends/tpu_pallas/ram_paths.py",
    "selkie/backends/tpu_pallas/real_model_cert.py",
    "selkie/backends/tpu_pallas/runtime.py",
    "selkie/backends/tpu_pallas/standalone/selkie/__init__.py",
    "selkie/backends/tpu_pallas/train_emit.py",
    "selkie/backends/tpu_pallas/wipe.py",
    "selkie/carriers.py",
    "selkie/codegen/rope_mxu.py",
    "selkie/contracts.py",
    "selkie/counters.py",
    "selkie/dsl.py",
    "selkie/epsilon.py",
    "selkie/hw_knowledge.py",
    "selkie/ir.py",
    "selkie/learn_math.py",
    "selkie/lower/__init__.py",
    "selkie/lower/algebraic_exposure.py",
    "selkie/lower/causal_slice.py",
    "selkie/lower/check.py",
    "selkie/lower/checkpointing.py",
    "selkie/lower/codec_catalog.py",
    "selkie/lower/contraction_ir.py",
    "selkie/lower/counters.py",
    "selkie/lower/execution_ir.py",
    "selkie/lower/execution_plan.py",
    "selkie/lower/gqa_flash_decode.py",
    "selkie/lower/hw_solver.py",
    "selkie/lower/io_floor.py",
    "selkie/lower/physical_ir.py",
    "selkie/lower/physical_pricing.py",
    "selkie/lower/prefusion.py",
    "selkie/lower/regions.py",
    "selkie/lower/rewrite_search.py",
    "selkie/lower/sharding.py",
    "selkie/lower/signatures.py",
    "selkie/lower/subgraph_ir.py",
    "selkie/lower/tpu_ir.py",
    "selkie/lower/tpu_plan.py",
    "selkie/lower/tpu_schedule.py",
    "selkie/model_sim.py",
    "selkie/models/__init__.py",
    "selkie/models/dspark.py",
    "selkie/models/inkling.py",
    "selkie/models/llama.py",
    "selkie/models/qwen3.py",
    "selkie/models/qwen4.py",
    "selkie/models/synthetic.py",
    "selkie/numcheck/__init__.py",
    "selkie/numcheck/adjoint.py",
    "selkie/numcheck/bank.py",
    "selkie/numcheck/budget.py",
    "selkie/numcheck/cases.py",
    "selkie/numcheck/cegar.py",
    "selkie/numcheck/command.py",
    "selkie/numcheck/diagnose.py",
    "selkie/numcheck/invariants.py",
    "selkie/numcheck/oracle.py",
    "selkie/numcheck/registry.py",
    "selkie/numcheck/report.py",
    "selkie/numcheck/runner.py",
    "selkie/numcheck/shrink.py",
    "selkie/numcheck/translation.py",
    "selkie/numcheck/types.py",
    "selkie/numeric.py",
    "selkie/numpy_ref.py",
    "selkie/ops.py",
    "selkie/pack.py",
    "selkie/probe.py",
    "selkie/proof_kernel.py",
    "selkie/regions.py",
    "selkie/registry.py",
    "selkie/rope.py",
    "selkie/scan_accounting.py",
    "selkie/schedule.py",
    "selkie/segmented_work.py",
    "selkie/sim.py",
    # Importing selkie.target from the archive root initializes these profiles.
    "selkie/tables/apple10_cpu_ane.json",
    "selkie/tables/apple9.json",
    "selkie/tables/nvidia_sm100.json",
    "selkie/tables/nvidia_sm103_mig1g.json",
    "selkie/tables/nvidia_sm75.json",
    "selkie/tables/nvidia_sm80.json",
    "selkie/tables/nvidia_sm89.json",
    "selkie/tables/nvidia_sm90.json",
    "selkie/tables/tpu_v5e.json",
    "selkie/tables/tpu_v6e.json",
    "selkie/target.py",
    "selkie/train_sim.py",
    "selkie/verifier.py",
    "selkie/verifier_core.py",
    "selkie/w53_api.py",
)


def _allowlisted(repo_root, extra_plugins=()):
    """Open every component without following links, including parent directories."""
    if sys.platform == "win32":
        if __package__:
            from . import _require_platform
            _require_platform()
        raise ValueError("TPU staging requires POSIX directory descriptors")
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root = os.open(repo_root, directory)
    try:
        extras = tuple(extra_plugins)
        if any(not re.fullmatch(r"selkie/plugins/[A-Za-z_]\w*\.py", item) for item in extras):
            raise ValueError("Plugin paths must be Python files directly under selkie/plugins")
        for name in (*_EXPLICIT_ALLOWLIST, *dict.fromkeys(extras)):
            *parents, leaf = name.split("/")
            if parents[:1] != ["selkie"] or any(not x or x.startswith(".") for x in (*parents, leaf)):
                raise ValueError(f"invalid manifest path {name}")
            fd = os.dup(root)
            try:
                for component in parents:
                    child = os.open(component, directory, dir_fd=fd)
                    os.close(fd)
                    fd = child
                flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                with os.fdopen(os.open(leaf, flags, dir_fd=fd), "rb") as source:
                    info = os.fstat(source.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise ValueError(f"expected a single-link regular file at {name}")
                    yield name, source, info
            except OSError as exc:
                raise ValueError(f"cannot stage {name}: {exc}") from exc
            finally:
                os.close(fd)
    finally:
        os.close(root)


def collect_selkie_allowlist(repo_root: Path) -> list[str]:
    return sorted(path for path, _, _ in _allowlisted(repo_root))


def pack_selkie_tarball_bytes(repo_root: Path, *, extra_plugins=()) -> tuple[list[str], bytes]:
    contents = {name: source.read() for name, source, _ in _allowlisted(repo_root, extra_plugins)}
    paths = sorted(contents)
    output = io.BytesIO()
    with gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as archive:
            for path in paths:
                member = tarfile.TarInfo(path)
                member.uid = member.gid = member.mtime = 0
                member.mode = 0o600
                member.size = len(contents[path])
                archive.addfile(member, io.BytesIO(contents[path]))
    return paths, output.getvalue()


_RAM_CHECK = """set -euo pipefail
umask 077
test "$(realpath /dev/shm)" = /dev/shm
test "$(stat -f -c %T /dev/shm)" = tmpfs
"""

_ENV = """if [[ -f /dev/shm/.colab_tpu.env ]]; then
    test ! -L /dev/shm/.colab_tpu.env
    test -O /dev/shm/.colab_tpu.env
    source /dev/shm/.colab_tpu.env
fi
umask 077
for d in /dev/shm/.selkie_cache /dev/shm/.selkie_cache/{jax,xla,tmp}; do
    test ! -L "$d"
    mkdir -p -m 0700 "$d"
    test -O "$d"
    test "$(stat -f -c %T "$d")" = tmpfs
    chmod 0700 "$d"
done
export PYTHONDONTWRITEBYTECODE=1
export TPU_LOG_DIR=disabled
export JAX_COMPILATION_CACHE_DIR=/dev/shm/.selkie_cache/jax
export XLA_CACHE_DIR=/dev/shm/.selkie_cache/xla
export TMPDIR=/dev/shm/.selkie_cache/tmp
if [[ -n "${XLA_FLAGS:-}" ]]; then
    python3 -B ../ram_paths.py
fi
"""


def _commands(args, local, digest, token):
    host = args.session_or_host
    upload = f"/dev/shm/.selkie_upload_{token}"
    archive = f"{upload}/selkie.tgz"
    dest = f"/dev/shm/selkie_tpu_{args.tag}"
    summary = f"{dest}/summary.json"
    colab = args.transport == "colab"

    def shell(script, timeout=60):
        if colab:
            # The notebook sees generic orchestration only. No payload or secrets.
            code = f"import subprocess\nsubprocess.run(['bash', '-c', {script!r}], check=True)\n"
            return ["colab", "exec", "-s", host, "--timeout", str(timeout)], code
        return [os.environ["SELKIE_REMOTE_SHELL"], host, "bash", "-s"], script

    prepare = shell(_RAM_CHECK + f"mkdir -m 0700 {upload}\n")
    send = (["colab", "upload", "-s", host, str(local), archive] if colab else
            ["scp", "-o", "BatchMode=yes", str(local), f"{host}:{archive}"])
    real_quick = getattr(args, "real_models_quick", False)
    real_models = getattr(args, "real_models", False) or real_quick
    module = ("selkie.backends.tpu_pallas.real_model_cert" if real_models
              else "selkie.backends.tpu_pallas.live_cert")
    flags = ["--mode", "live", "--arch", args.arch, "--out", summary]
    if getattr(args, "perf_abba", False):
        flags.append("--perf-abba")
    elif args.quick or real_quick:
        flags.append("--quick")
    if args.abba_iters is not None:
        flags.extend(["--abba-iters", str(args.abba_iters)])

    # A private marker prevents deleting another run on tag collision. The
    # archive digest binds extraction to the locally generated regular files.
    marker = f".owner_{token}"
    remove_dest = f"""if [[ ! -L {dest} && -O {dest} && -f {dest}/{marker} ]]; then
    rm -rf -- {dest}
fi"""
    runner = shell(_RAM_CHECK + f"""test ! -L {upload}
test -O {upload}
preserve=0
child=
cleanup() {{
    rm -rf -- {upload}
    if [[ $preserve == 0 ]]; then
        {remove_dest}
    fi
}}
abort() {{
    trap '' INT TERM HUP
    preserve=0
    if [[ -n "$child" ]]; then
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" || true
    fi
    exit 1
}}
trap cleanup EXIT
trap abort INT TERM HUP
test ! -e {dest} && test ! -L {dest} || exit 1
test ! -L {archive}
echo '{digest}  {archive}' | sha256sum --check --status
mkdir -m 0700 {upload}/stage
tar --no-same-owner --no-same-permissions -xzf {archive} -C {upload}/stage
unlink {archive}
touch {upload}/stage/{marker}
mv -Tn {upload}/stage {dest}
test ! -e {upload}/stage
cd {dest}/selkie/backends/tpu_pallas/standalone
""" + _ENV + f"""timeout --signal=TERM --kill-after=30 {args.wall_timeout} python3 -B -m {module} {shlex.join(flags)} &
child=$!
status=0
wait "$child" || status=$?
child=
if [[ {int(args.out_local is not None)} == 1 && -f {summary} && ! -L {summary} ]]; then
    preserve=1
fi
exit "$status"
""", timeout=args.wall_timeout + 90)
    verify, fetch = (None, None), None
    if args.out_local is not None:
        output = str(args.out_local.absolute())
        verify = shell(_RAM_CHECK + f"""test ! -L {dest}
test -O {dest}
test -f {dest}/{marker}
test ! -L {summary}
test -f {summary}
""")
        fetch = (["colab", "download", "-s", host, summary, output] if colab else
                 ["scp", "-o", "BatchMode=yes", f"{host}:{summary}", output])
    cleanup = shell(_RAM_CHECK + f"""{remove_dest}
rm -rf -- {upload}
""")
    return prepare, (send, None), runner, verify, (fetch, None), cleanup


def _run(args, data):
    token = uuid.uuid4().hex
    local = Path("/dev/shm") / f".selkie_pack_{token}" / "selkie.tgz"
    commands = _commands(args, local, hashlib.sha256(data).hexdigest(), token)
    if args.dry_run:
        for command, script in commands:
            if command:
                print(shlex.join(command), end="" if script else "\n")
                if script:
                    print(" <<'SELKIE_EOF'\n" + script + "SELKIE_EOF")
        return

    def execute(command, script):
        subprocess.run(command, text=True, input=script, check=True)

    prepare, send, runner, verify, fetch, cleanup = commands
    if args.out_local:
        args.out_local.parent.mkdir(parents=True, exist_ok=True)
    local.parent.mkdir(mode=0o700)
    try:
        local.write_bytes(data)
        execute(*prepare)
        try:
            execute(*send)
            try:
                execute(*runner)
            finally:
                # A failing certificate can still leave a useful receipt.
                # Check ownership first in case a different run holds this tag.
                if fetch[0]:
                    execute(*verify)
                    execute(*fetch)
        finally:
            execute(*cleanup)
    finally:
        local.unlink(missing_ok=True)
        local.parent.rmdir()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    sub.add_parser("pack").add_argument("--out", type=Path, required=True)
    run = sub.add_parser("run")
    run.add_argument("session_or_host")
    run.add_argument("--tag", required=True)
    run.add_argument("--transport", choices=("colab", "remote"), default="colab")
    run.add_argument("--arch", choices=("auto", "v5e", "v6e"), default="auto")
    run.add_argument("--out-local", type=Path)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--quick", action="store_true")
    run.add_argument("--perf-abba", action="store_true")
    run.add_argument("--real-models", action="store_true", help="run the real-model certificate")
    run.add_argument("--real-models-quick", action="store_true",
                     help="run the real-model certificate with small shapes")
    run.add_argument("--abba-iters", type=int)
    run.add_argument("--wall-timeout", type=int, default=5400)
    for command in sub.choices.values():
        command.add_argument("--extra-plugin", action="append", default=[],
                             help="Include a module under selkie/plugins (repeatable)")
    args = parser.parse_args(argv)
    if args.command == "list":
        manifest = sorted((name, info.st_size) for name, _, info in _allowlisted(_ROOT, args.extra_plugin))
        for path, size in manifest:
            print(f"{size:>10}  {path}")
        print(f"files={len(manifest)} bytes={sum(size for _, size in manifest)}")
        return
    if args.command == "run":
        if args.perf_abba and (args.real_models or args.real_models_quick):
            parser.error("--perf-abba is only available for live_cert")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.tag) or ".." in args.tag:
            parser.error("invalid tag")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", args.session_or_host):
            parser.error("invalid session or host")
        if args.abba_iters is not None and args.abba_iters < 1:
            parser.error("--abba-iters must be positive")
        if args.wall_timeout <= 0:
            parser.error("--wall-timeout must be positive")
    files, data = pack_selkie_tarball_bytes(_ROOT, extra_plugins=args.extra_plugin)
    print(f"files={len(files)} archive_bytes={len(data)}")
    if args.command == "pack":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(data)
    else:
        _run(args, data)


if __name__ == "__main__":
    main()
