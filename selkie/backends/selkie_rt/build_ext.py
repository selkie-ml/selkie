"""Local C11 and C++20 builds, cached per user on Windows."""
from contextlib import nullcontext
import ctypes
from functools import lru_cache
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading

if __package__:
    from . import _winbuild
elif sys.platform == "win32":
    # Also support running this build script directly outside the package.
    _spec = importlib.util.spec_from_file_location("_winbuild", Path(__file__).with_name("_winbuild.py"))
    _winbuild = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_winbuild)

_HERE = Path(__file__).resolve().parent
_LOCK = threading.Lock()


def _build_root():
    """Prefer private executable shared memory, else use the system temp directory.

    The fallback can be disk-backed, including on noexec hosts. Set
    SELKIE_REQUIRE_SHM_CACHE=1 to forbid the fallback for native builds.
    """
    if sys.platform not in ("darwin", "win32"):
        root = Path("/dev/shm/.selkie_cache")
        noexec = getattr(os, "ST_NOEXEC", 8)
        try:
            if not os.statvfs(root.parent).f_flag & noexec:
                root.mkdir(mode=0o700, exist_ok=True)
            info = root.lstat()
        except FileNotFoundError:
            pass
        else:
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) != 0o700 or not os.access(root, os.W_OK)):
                raise PermissionError("insecure or unwritable shared-memory build directory")
            if not os.statvfs(root).f_flag & noexec:
                return root
    if os.environ.get("SELKIE_REQUIRE_SHM_CACHE") == "1":
        raise RuntimeError("executable shared-memory build directory required")
    return None


def _digest():
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(_HERE.iterdir())
                                   if p.suffix in {".h", ".cpp", ".py"} and p.name != "rt_rcb.h")).hexdigest()


def _rcb_digest():
    digest = hashlib.sha256()
    for name in ("rt_rcb.c", "rt_rcb.h", "rt_engine_vtable.h"):
        digest.update(hashlib.sha256((_HERE / name).read_bytes()).digest())
    return digest.hexdigest()


@lru_cache(None)
def _load_rcb(digest, pid):
    win = sys.platform == "win32"
    if win:
        try:
            compiler = _winbuild.compiler()
        except FileNotFoundError:
            if os.environ.get("SELKIE_CXX") or os.environ.get("CXX"):
                raise
            compiler = shutil.which("clang") or shutil.which("gcc")
    else:
        compiler = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if compiler is None:
        return None
    with tempfile.TemporaryDirectory(prefix=f"rt-{pid}-rcb-{digest[:8]}-", dir=_build_root()) as tmp:
        output = Path(tmp) / ("rt_rcb.dll" if win else "rt_rcb.so")
        flags = ["-x", "c", *_winbuild.link_flags(compiler)] if win else ["-fPIC"]
        cmd = [compiler, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", *flags,
               "-shared", str(_HERE / "rt_rcb.c")]
        path = _compile(cmd, output, digest, "rcb", tmp)
        with _winbuild.dll_search(compiler) if win else nullcontext():
            lib = ctypes.CDLL(str(path))
        lib.selkie_rt_rcb_funded.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        lib.selkie_rt_rcb_funded.restype = ctypes.c_int
        return lib


def load_rcb():
    """Build once per process. Only a missing C compiler allows the Python fallback."""
    return _load_rcb(_rcb_digest(), os.getpid())


def _compile(cmd, output, digest, mode, tmp):
    win = sys.platform == "win32"
    cache = _winbuild.cache(cmd[0], mode, digest, cmd) if win and output.suffix != ".exe" else None
    if cache is None or not _winbuild.validate_cache(cache, (output.name,)):
        subprocess.run([*cmd, "-o", str(output)], cwd=tmp if win else None,
                       env=dict(os.environ, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1"), check=True)
        if cache is not None:
            _winbuild.publish(cache, output)
    return cache / output.name if cache is not None else output


@lru_cache(None)
def _build(mode, digest, pid):
    mac = sys.platform == "darwin"
    win = sys.platform == "win32"
    ext = mode in ("regular", "tracked")
    compiler = [_winbuild.compiler()] if win else ["xcrun", "clang++"] if mac else ["g++"]
    flags = ["-D_CRT_SECURE_NO_WARNINGS", "-DNOMINMAX", "-DWIN32_LEAN_AND_MEAN",
             *_winbuild.link_flags(compiler[0])] if win else ["-pthread"]
    cmd = compiler + [
        "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror", *flags, "-ffp-contract=off",
        "-D__STDC_WANT_LIB_EXT1__=1"]
    if sys.version_info >= (3, 12):
        cmd += ["-DSELKIE_RT_COMPENSATED_SUM"]
    if ext:
        cmd += (["-shared", "-isystem", sysconfig.get_path("include")] if win else
                ["-fPIC", "-shared", "-I" + sysconfig.get_path("include")])
        if mac:
            cmd += ["-undefined", "dynamic_lookup"]
        if mode == "tracked":
            cmd += ["-DSELKIE_RT_COUNT_ALLOCS"]
            if not mac and not win:
                cmd += ["-Wl,-Bsymbolic-functions"]
        cmd += [str(_HERE / "selkie_rt_ext.cpp")]
        if win:
            cmd += _winbuild.python_link(compiler[0])
    else:
        san = {"asan_ubsan": "address,undefined", "tsan": "thread"}[mode]
        cmd += ["-fsanitize=" + san, "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-g",
                str(_HERE / "rt_sanitizer_test.cpp")]
        if not mac and not win:
            cmd += ["-no-pie"]
    with tempfile.TemporaryDirectory(prefix=f"rt-{pid}-{mode}-{digest[:8]}-", dir=_build_root()) as tmp:
        suffix = (sysconfig.get_config_var("EXT_SUFFIX") or ".pyd") if win else ".so"
        output = Path(tmp) / ("_selkie_rt" + suffix if ext else "stress.exe" if win else "stress")
        path = _compile(cmd, output, digest, mode, tmp)
        if not ext:
            env = dict(os.environ, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1")
            env.update(ASAN_OPTIONS="detect_leaks=1:halt_on_error=1", TSAN_OPTIONS="halt_on_error=1")
            # Some Linux ASLR layouts collide with GCC TSan's shadow range
            # before main. Only retry this specific loader diagnostic.
            for _ in range(64):
                proc = subprocess.run([str(path)], env=env, capture_output=True, text=True, timeout=90)
                if not (mode == "tsan" and proc.returncode == 66 and
                        proc.stderr.startswith("FATAL: ThreadSanitizer: unexpected memory mapping")):
                    break
            sys.stderr.write(proc.stderr)
            sys.stdout.write(proc.stdout)
            proc.check_returncode()
            return proc
        spec = importlib.util.spec_from_file_location("_selkie_rt", path)
        with _winbuild.dll_search(cmd[0]) if win else nullcontext():
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        return module


def build_ext(tracked=False):
    with _LOCK:
        return _build("tracked" if tracked else "regular", _digest(), os.getpid())


def build_tracked_ext():
    return build_ext(True)


def build_and_run_sanitizer_test(mode):
    if mode not in ("asan_ubsan", "tsan"):
        raise ValueError("unsupported sanitizer")
    return _build(mode, _digest(), os.getpid())
