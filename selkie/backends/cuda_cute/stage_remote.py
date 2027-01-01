"""Build a minimal CUDA source archive and stage it in private remote tmpfs.

The shared target module also loads a CPU profile at import time.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import gzip
import io
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys
import tarfile
import tempfile
from typing import BinaryIO


_ROOT = Path(__file__).resolve().parents[3]
_PY_TREES = ("algebra", "lower", "numcheck", "runtime", "speculate")
_CUDA_EXTS = {".py", ".cu", ".cuh"}
_EXTRA_EXTS = _CUDA_EXTS | {".h", ".json"}
_EXCLUDED = {"tests", "reviews", "workers", "results", "__pycache__", "apple10.json"}
_CACHE = "/dev/shm/.selkie_cache"
_DEST_PATTERN = r"/dev/shm/selkie_cuda_[A-Za-z0-9._-]{1,64}"


def _safe_part(part: str) -> bool:
    name = part.casefold()
    return (
        bool(name) and name.isprintable() and not name.startswith(".")
        and "\\" not in name and ":" not in name and name not in _EXCLUDED
        and "theory" not in name and not name.endswith((".md", "_results.json"))
    )


def assert_allowlist_safe(files: Sequence[str]) -> None:
    """Check archive names independently of the source tree and selection rules."""
    for name in files:
        if (not name.startswith("selkie/") or not all(map(_safe_part, name.split("/")))
                or Path(name).suffix not in _EXTRA_EXTS):
            raise ValueError(f"Unsafe staging path: {name!r}")


def _check_links(root: Path, relative: str) -> Path:
    path = root
    for part in Path(relative).parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"Symlinks cannot be staged: {relative!r}")
    return path


def collect_selkie_cuda_allowlist(
    repo_root: Path = _ROOT, *, extras: Sequence[str] = (),
) -> list[str]:
    """Select the shared runtime, CUDA sources and their required tables."""
    root = Path(repo_root).resolve(strict=True)
    selected: set[str] = set()
    trees = {
        "selkie": {"*.py"},
        **{f"selkie/{name}": {"**/*.py"} for name in _PY_TREES},
        # The package initializer imports the entire model catalog.
        "selkie/models": {"*.py"},
        "selkie/backends": {"__init__.py", "base.py"},
        "selkie/backends/cuda_cute": {f"**/*{ext}" for ext in _CUDA_EXTS},
        "selkie/tables": {"apple9.json", "apple10_cpu_ane.json", "nvidia_sm103_mig1g.json",
                          *(f"nvidia_sm{sm}.json" for sm in (75, 80, 89, 90, 100))},
    }
    for directory, patterns in trees.items():
        base = _check_links(root, directory)
        for pattern in patterns:
            for path in base.glob(pattern):
                relative = path.relative_to(root)
                if all(map(_safe_part, relative.parts)) and not path.is_symlink() and path.is_file():
                    selected.add(relative.as_posix())

    for extra in extras:
        name = str(extra)
        assert_allowlist_safe([name])
        source = _check_links(root, name)
        if not stat.S_ISREG(source.stat().st_mode):
            raise ValueError(f"--extra must be a regular file: {name!r}")
        selected.add(name)

    files = sorted(selected)
    assert_allowlist_safe(files)
    return files


def _open_source(root: Path, name: str) -> BinaryIO:
    """Pin each directory while opening the next component without following links."""
    if sys.platform == "win32":
        path = _check_links(root, name)
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"Unsafe staging path: {name!r}")
        return path.open("rb")
    parts = name.split("/")
    flags = os.O_RDONLY | os.O_NOFOLLOW
    parent = os.open(root, flags | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            child = os.open(part, flags | os.O_DIRECTORY, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=parent)
    finally:
        os.close(parent)
    return os.fdopen(fd, "rb")


def pack_tarball_bytes(
    repo_root: Path = _ROOT, *, extras: Sequence[str] = (), prefix: str = "",
) -> tuple[list[str], bytes]:
    """Return the unprefixed manifest and a reproducible gzip-compressed tar stream."""
    root = Path(repo_root).resolve(strict=True)
    files = collect_selkie_cuda_allowlist(root, extras=extras)
    start = prefix.rstrip("/") + "/" if prefix else ""
    if start and not all(map(_safe_part, start[:-1].split("/"))):
        raise ValueError(f"Unsafe archive prefix: {prefix!r}")
    buffer = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        for name in files:
            with _open_source(root, name) as source:
                info = os.fstat(source.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"Expected a regular file: {name!r}")
                member = tarfile.TarInfo(start + name)
                member.mtime = member.uid = member.gid = 0
                member.mode = 0o600
                member.size = info.st_size
                archive.addfile(member, source)
    return files, buffer.getvalue()


def remote_dest_for_tag(tag: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", tag):
        raise ValueError(f"Invalid staging tag: {tag!r}")
    return f"/dev/shm/selkie_cuda_{tag}"


def _ram_path(path: str) -> str:
    if not re.fullmatch(r"/dev/shm(?:/[A-Za-z0-9_-][A-Za-z0-9._-]*)+", path):
        raise ValueError(f"Expected a private path under /dev/shm/: {path!r}")
    return path


def _stage_dest(path: str) -> str:
    if not re.fullmatch(_DEST_PATTERN, path):
        raise ValueError("invalid CUDA staging destination")
    return path


def build_remote_exec_script(
    dest: str, *, mode: str = "live", out_path: str | None = None,
    extra_args: Sequence[str] = (), cleanup_stage: bool = False,
) -> str:
    """Render a Bash script. Keep the default receipt outside the disposable stage."""
    dest = _stage_dest(dest)
    out = _ram_path(out_path if out_path is not None else f"{dest}.json")
    if cleanup_stage and Path(out).is_relative_to(dest):
        raise ValueError("receipt would be deleted during cleanup")
    if mode not in ("live", "dry_run") or any(
            arg.partition("=")[0] in ("--mode", "--out") for arg in extra_args):
        raise ValueError("Specify mode and output only through the named parameters")
    cache_dirs = {
        "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp", "CUDA_CACHE_PATH": "cuda",
        "CUPTI_CACHE_DIR": "cupti",
    }
    paths = {key: f"{_CACHE}/{leaf}" for key, leaf in cache_dirs.items()}
    dirs = " ".join(dict.fromkeys([_CACHE, *paths.values()]))
    exports = "\n".join(f"export {key}={value}" for key, value in paths.items())
    command = shlex.join([
        "python3", "-B", "-m", "selkie.backends.cuda_cute.certification",
        "--mode", mode, "--out", out, *extra_args,
    ])
    return f"""#!/usr/bin/env bash
set -euo pipefail
umask 077
for path in {dest} {out} {dirs}; do
    [[ ! -L "$path" && "$(realpath -m -- "$path")" == "$path" ]]
    while [[ ! -e "$path" ]]; do path=$(dirname -- "$path"); done
    [[ "$(df -T "$path" | awk 'NR == 2 {{print $2}}')" == tmpfs ]]
done
cd -- {dest}
[[ -O . && ! -L {dest} ]]
[[ -f .selkie_cuda_stage_marker && -O .selkie_cuda_stage_marker && ! -L .selkie_cuda_stage_marker ]]
[[ "$(cat .selkie_cuda_stage_marker)" == selkie_cuda_cute_stage_v1 ]]
cleanup() {{ {'[[ . -ef ' + dest + ' ]] && rm -rf -- ' + dest if cleanup_stage else ':'}; }}
trap cleanup EXIT
mkdir -p {dirs}
for path in {dirs}; do
    [[ -O "$path" && -d "$path" && ! -L "$path" ]]
done
chmod 700 {dirs}
export PYTHONDONTWRITEBYTECODE=1
export SELKIE_CUDA_CACHE_ROOT={_CACHE}
{exports}
export PYTHONPATH={dest}
{command}
"""


# Generic transport helpers only. Run in an isolated interpreter even in a notebook.
_CHECK_RAM = """\
import os, subprocess
from pathlib import Path

os.umask(0o077)
def require_tmpfs(path):
    row = subprocess.check_output(["df", "-T", str(path)], text=True).splitlines()[-1]
    if row.split()[1] != "tmpfs" or path.resolve() != path:
        raise ValueError(f"Expected tmpfs without symlinks: {path}")

require_tmpfs(Path("/dev/shm"))
"""

_EXTRACT = _CHECK_RAM + f"pattern = {_DEST_PATTERN!r}\n" + """\
import ctypes, json, re, shutil, stat, sys, tarfile, tempfile

dest = Path(sys.argv[1])
if not re.fullmatch(pattern, sys.argv[1]) or dest.is_symlink() or dest.resolve() != dest:
    raise ValueError("Unsafe destination")
expected_manifest = set(json.loads(sys.argv[2]))
marker = ".selkie_cuda_stage_marker"
token = b"selkie_cuda_cute_stage_v1\\n"

with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".selkie_stage_") as work:
    target = Path(work) / "code"
    target.mkdir(mode=0o700)
    (target / marker).write_bytes(token)
    (target / marker).chmod(0o600)
    if len(sys.argv) == 3:
        source = sys.stdin.buffer
    else:
        source = os.fdopen(os.open(sys.argv[3], os.O_RDONLY | os.O_NOFOLLOW), "rb")
    with source, tarfile.open(fileobj=source, mode="r|gz") as archive:
        for member in archive:
            path = Path(member.name)
            if (member.name not in expected_manifest or not member.isfile()
                    or not member.name.startswith("selkie/") or ".." in path.parts):
                raise ValueError("Invalid archive member")
            output = target / path
            output.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, output.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    actual = {p.relative_to(target).as_posix() for p in target.rglob("*") if not p.is_dir()}
    if actual != expected_manifest | {marker}:
        raise ValueError("Stage does not match expected manifest")
    flags = 1  # RENAME_NOREPLACE
    if dest.exists():
        require_tmpfs(dest)
        old = dest / marker
        if (not dest.is_dir() or dest.stat().st_uid != os.geteuid()
                or not old.is_file() or old.is_symlink() or old.stat().st_uid != os.geteuid()
                or old.read_bytes() != token):
            raise ValueError("Refusing to replace unmarked or foreign stage")
        flags = 2  # RENAME_EXCHANGE
    if sys.platform == "win32":
        os.replace(target, dest)
    else:
        rename = ctypes.CDLL(None, use_errno=True).renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        if rename(-100, os.fsencode(target), -100, os.fsencode(dest), flags):
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
"""


def _stage_command(tag: str, dest: str | None, clean: bool, require_tmpfs: bool) -> list[str]:
    default = remote_dest_for_tag(tag)
    if not require_tmpfs:
        raise ValueError("Remote staging requires tmpfs")
    if clean is not True:
        raise ValueError("certification requires a clean stage")
    path = _stage_dest(default if dest is None else dest)
    return ["python3", "-I", "-S", "-B", "-c", _EXTRACT, path]


def stream_remote(
    host: str, *, tag: str, repo_root: Path = _ROOT, dest: str | None = None,
    extras: Sequence[str] = (), clean: bool = True, require_tmpfs: bool = True,
) -> tuple[list[str], int]:
    command = _stage_command(tag, dest, clean, require_tmpfs)
    files, data = pack_tarball_bytes(repo_root, extras=extras)
    command.append(json.dumps(files))
    subprocess.run([os.environ["SELKIE_REMOTE_SHELL"], "--", host, shlex.join(command)],
                   input=data, check=True)
    return files, len(data)


def stream_colab(
    session: str, *, tag: str, repo_root: Path = _ROOT, dest: str | None = None,
    extras: Sequence[str] = (), clean: bool = True, require_tmpfs: bool = True,
) -> tuple[list[str], int]:
    command = _stage_command(tag, dest, clean, require_tmpfs)
    files, data = pack_tarball_bytes(repo_root, extras=extras)
    remote = f"/dev/shm/.selkie_stage_{os.getpid()}.tgz"
    execute = ["colab", "exec", "-s", session]

    def run_python(args: list[str]) -> None:
        code = f"import subprocess\nsubprocess.run({args!r}, check=True)\n"
        subprocess.run(execute, input=code, text=True, check=True)

    reserve = _CHECK_RAM + f"Path({remote!r}).touch(mode=0o600, exist_ok=False)\n"
    run_python(["python3", "-I", "-S", "-B", "-c", reserve])
    try:
        # The upload CLI requires a local filename.
        if sys.platform == "win32":
            if not __package__:
                sys.path.insert(0, str(_ROOT))
            from selkie.backends.cuda_cute.nvcc_probe import ram_cache_root
            with tempfile.TemporaryDirectory(dir=ram_cache_root("uploads")) as tmp:
                # Close the archive before another Windows process opens it.
                path = Path(tmp, "stage.tgz")
                path.write_bytes(data)
                subprocess.run(["colab", "upload", "-s", session, str(path), remote], check=True)
        else:
            with tempfile.NamedTemporaryFile(dir="/dev/shm", suffix=".tgz") as archive:
                archive.write(data)
                archive.flush()
                subprocess.run(["colab", "upload", "-s", session, archive.name, remote], check=True)
        run_python([*command, json.dumps(files), remote])
    finally:
        unlink = f"from pathlib import Path\nPath({remote!r}).unlink(missing_ok=True)\n"
        subprocess.run(execute, input=unlink, text=True, check=True)
    return files, len(data)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    sources = argparse.ArgumentParser(add_help=False)
    sources.add_argument("--repo-root", type=Path, default=_ROOT)
    sources.add_argument("--extra", action="append", default=[],
                         help="Additional allowlisted source below selkie/")
    commands.add_parser("list", parents=[sources])
    pack = commands.add_parser("pack", parents=[sources])
    pack.add_argument("--out", type=Path, required=True)
    pack.add_argument("--prefix", default="")
    stream = commands.add_parser("stream", parents=[sources])
    stream.add_argument("host", help="remote shell host or Colab session name")
    stream.add_argument("--colab-session", action="store_true")
    stream.add_argument("--tag", required=True)
    stream.add_argument("--dest")
    stream.add_argument("--clean", action=argparse.BooleanOptionalAction, default=True)
    script = commands.add_parser("exec-cmd", help="Print the Bash invocation without running it")
    location = script.add_mutually_exclusive_group(required=True)
    location.add_argument("--tag")
    location.add_argument("--dest")
    script.add_argument("--mode", default="live")
    script.add_argument("--out")
    script.add_argument("--cleanup-stage", action="store_true")
    script.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    if args.cmd == "exec-cmd":
        dest = remote_dest_for_tag(args.tag) if args.tag is not None else args.dest
        rest = args.args[1:] if args.args[:1] == ["--"] else args.args
        print(build_remote_exec_script(dest, mode=args.mode, out_path=args.out,
                                       extra_args=rest, cleanup_stage=args.cleanup_stage), end="")
    elif args.cmd == "list":
        for name in collect_selkie_cuda_allowlist(args.repo_root, extras=args.extra):
            print(name)
    elif args.cmd == "pack":
        _, data = pack_tarball_bytes(args.repo_root, extras=args.extra, prefix=args.prefix)
        args.out.write_bytes(data)
    else:
        send = stream_colab if args.colab_session else stream_remote
        files, size = send(args.host, tag=args.tag, repo_root=args.repo_root, dest=args.dest,
                           extras=args.extra, clean=args.clean)
        print(f"Staged {len(files)} files ({size} compressed bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
