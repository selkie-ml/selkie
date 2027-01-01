"""Windows build support local to this backend. No native code at import time."""
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile


def compiler():
    override = os.environ.get("SELKIE_CXX") or os.environ.get("CXX")
    llvm = Path(os.environ.get("ProgramFiles", r"C:\Program Files"), "LLVM", "bin", "clang++.exe")
    for name in ([override] if override else ["clang++", str(llvm), "g++"]):
        if path := shutil.which(name):
            return str(Path(path).absolute())
    raise FileNotFoundError(override or "Windows clang++ or g++ required")


@lru_cache(None)
def target(exe):
    return subprocess.check_output([exe, "-dumpmachine"], timeout=10, text=True).strip().lower()


def link_flags(exe):
    # Both targets use Win32 threads. Statically link the MinGW C++ runtime,
    # unwind support and any thread support required by its standard library.
    return ["-Xlinker", "kernel32.lib"] if "msvc" in target(exe) else ["-static"]


def python_link(exe):
    name = f"python{sys.version_info.major}{sys.version_info.minor}.lib"
    for root in (Path(sys.base_prefix) / "libs", Path(sys.prefix) / "libs",
                 sysconfig.get_config_var("LIBDIR")):
        if root and (lib := Path(root) / name).is_file():
            # MSVC's Python.h can additionally emit a /DEFAULTLIB directive.
            search = ["-Xlinker", "/LIBPATH:" + str(lib.parent)] if "msvc" in target(exe) else []
            return [*search, str(lib)]
    raise FileNotFoundError(f"CPython import library {name} missing")


def dll_search(exe):
    directory = Path(exe).parent
    if hasattr(os, "add_dll_directory") and directory.is_dir():
        return os.add_dll_directory(str(directory))
    return nullcontext()


def cache(exe, *inputs):
    version = subprocess.check_output([exe, "--version"], timeout=10)
    # Inherit the user's private profile ACL. Never follow a junction or
    # symbolic link in the cache tree when loading executable code.
    root = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()).absolute()
    key = (root, exe, target(exe), version, sys.version, sysconfig.get_config_var("EXT_SUFFIX"),
           Path(__file__).read_bytes(), inputs)
    digest = hashlib.sha256(repr(key).encode()).hexdigest()
    check_chain(root)
    for part in ("selkie", "cache", "ext"):
        root /= part
        root.mkdir(mode=0o700, exist_ok=True)
        check_directory(root)
    result = root / digest
    try:
        check_directory(result)
    except FileNotFoundError:
        pass
    return result


def check_directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise PermissionError(f"Unsafe build directory {path}")


def check_chain(path: Path) -> None:
    for directory in (*reversed(path.parents), path):
        check_directory(directory)


def check_file(path: Path, *, allow_empty=False) -> None:
    check_directory(path.parent)
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise PermissionError(f"Unsafe build file {path}")
    if not allow_empty and info.st_size <= 0:
        raise ValueError(f"Empty build file {path}")


def validate_cache(dest: Path, expected_names: tuple[str, ...]) -> bool:
    try:
        check_chain(dest)
        # Only the published binaries belong here. An extra DLL could be
        # selected by the Windows loader when resolving dependencies.
        entries = {path.name for path in dest.iterdir()}
        if entries.difference(expected_names):
            raise PermissionError(f"Unexpected build cache entries in {dest}")
        complete = entries == set(expected_names)
        for name in entries:
            try:
                check_file(dest / name)
            except ValueError:
                complete = False
        return complete
    except FileNotFoundError:
        return False


@contextmanager
def _publication_lock(dest):
    # Keep the lock outside the replaceable directory. Closing the descriptor
    # releases the lock even if a builder exits during recovery.
    path = dest.with_name(f".{dest.name}.lock")
    try:
        check_file(path, allow_empty=True)
    except FileNotFoundError:
        pass
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def publish(dest, *files):
    # Rename a complete directory on the same volume. A competing process
    # may already have loaded the winner, so never replace existing files.
    check_chain(dest.parent)
    expected = tuple(path.name for path in files)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        ready = Path(tmp, "ready")
        ready.mkdir()
        for path in files:
            check_file(path)
            shutil.copyfile(path, ready / path.name)
        if not validate_cache(ready, expected):
            raise PermissionError(f"Incomplete staged build {ready}")
        stale = None
        try:
            with _publication_lock(dest):
                # Serialize validation and eviction so a competing publisher
                # cannot install a valid winner between the two operations.
                if validate_cache(dest, expected):
                    return
                if os.path.lexists(dest):
                    check_directory(dest)
                    stale = dest.rename(dest.with_name(".stale-" + os.urandom(16).hex()))
                try:
                    ready.rename(dest)
                except OSError:
                    if not validate_cache(dest, expected):
                        raise
                else:
                    if not validate_cache(dest, expected):
                        raise PermissionError(f"Incomplete build cache {dest}")
        finally:
            if stale is not None:
                shutil.rmtree(stale, ignore_errors=True)
