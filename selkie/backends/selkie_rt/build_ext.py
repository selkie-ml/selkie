"""Local, process-private C11 and C++20 builds. No package installation required."""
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

_HERE = Path(__file__).resolve().parent
_LOCK = threading.Lock()


def _build_root():
    """Prefer private executable shared memory, else use the system temp directory.

    The fallback can be disk-backed, including on noexec hosts. Set
    SELKIE_REQUIRE_SHM_CACHE=1 to forbid the fallback for native builds.
    """
    if sys.platform != "darwin":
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
    compiler = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if compiler is None:
        return None
    with tempfile.TemporaryDirectory(prefix=f"rt-{pid}-rcb-{digest[:8]}-", dir=_build_root()) as tmp:
        path = Path(tmp) / "rt_rcb.so"
        cmd = [compiler, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC",
               "-shared", str(_HERE / "rt_rcb.c"), "-o", str(path)]
        subprocess.run(cmd, env=dict(os.environ, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1"),
                       check=True)
        lib = ctypes.CDLL(str(path))
        lib.selkie_rt_rcb_funded.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        lib.selkie_rt_rcb_funded.restype = ctypes.c_int
        return lib


def load_rcb():
    """Build once per process. Only a missing C compiler allows the Python fallback."""
    return _load_rcb(_rcb_digest(), os.getpid())


@lru_cache(None)
def _build(mode, digest, pid):
    mac = sys.platform == "darwin"
    ext = mode in ("regular", "tracked")
    cmd = (["xcrun", "clang++"] if mac else ["g++"]) + [
        "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror", "-pthread", "-ffp-contract=off",
        "-D__STDC_WANT_LIB_EXT1__=1"]
    if sys.version_info >= (3, 12):
        cmd += ["-DSELKIE_RT_COMPENSATED_SUM"]
    if ext:
        cmd += ["-fPIC", "-shared", "-I" + sysconfig.get_path("include")]
        if mac:
            cmd += ["-undefined", "dynamic_lookup"]
        if mode == "tracked":
            cmd += ["-DSELKIE_RT_COUNT_ALLOCS"]
            if not mac:
                cmd += ["-Wl,-Bsymbolic-functions"]
        cmd += [str(_HERE / "selkie_rt_ext.cpp")]
    else:
        san = {"asan_ubsan": "address,undefined", "tsan": "thread"}[mode]
        cmd += ["-fsanitize=" + san, "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-g",
                str(_HERE / "rt_sanitizer_test.cpp")]
        if not mac:
            cmd += ["-no-pie"]
    with tempfile.TemporaryDirectory(prefix=f"rt-{pid}-{mode}-{digest[:8]}-", dir=_build_root()) as tmp:
        path = Path(tmp) / ("_selkie_rt.so" if ext else "stress")
        env = dict(os.environ, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(cmd + ["-o", str(path)], env=env, check=True)
        if not ext:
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
