"""Lazy, process-private builds and isolated execution preflight."""
import ctypes
from dataclasses import dataclass
import errno
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time

_HERE = Path(__file__).resolve().parent
_SHM = Path("/dev/shm/.selkie_cache")
_FLAGS = ("-std=c++20", "-O3", "-DNDEBUG", "-fPIC", "-pthread", "-fno-fast-math",
          "-ffp-contract=off", "-fno-lto", "-Wall", "-Wextra", "-Werror")
_SHARED = "-dynamiclib" if sys.platform == "darwin" else "-shared"
_LOCK = threading.Lock()
_FORKED_STALE = False
_METHOD = ("none", "memfd", "map_jit", "mprotect_bench")
_STAGE = ("NONE", "BUILD", "LOAD", "CREATE", "TRUNCATE", "MAP_RW", "MAP_RX",
          "WRITE", "ICACHE", "EXECUTE", "PROTOCOL", "TIMEOUT")


@dataclass(frozen=True, slots=True)
class Probe:
    available: bool
    method: str
    reason: str
    errno: int
    kern_return: int
    signal: int
    page_size: int
    features: int


class _Frame(ctypes.Structure):
    _fields_ = ([(key, ctypes.c_uint32) for key in ("abi", "size", "method", "supported")]
                + [(key, ctypes.c_int32) for key in ("error_no", "kern_return", "signal_no", "stage")]
                + [(key, ctypes.c_uint64) for key in ("page_size", "features")])


def _failure(reason, error=0, sig=0):
    return Probe(False, "none", reason, error or 0, 0, sig, 0, 0)


def _executable(root):
    noexec = getattr(os, "ST_NOEXEC", 4 if sys.platform == "darwin" else 8)
    return (root.is_dir() and os.access(root, os.W_OK | os.X_OK)
            and not os.statvfs(root).f_flag & noexec)


def _roots():
    if sys.platform.startswith("linux"):
        try:
            if not os.statvfs(_SHM.parent).f_flag & getattr(os, "ST_NOEXEC", 8):
                _SHM.mkdir(mode=0o700, exist_ok=True)
                info = _SHM.lstat()
                if (stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
                        and stat.S_IMODE(info.st_mode) == 0o700 and _executable(_SHM)):
                    yield _SHM
        except OSError:
            pass
    if os.environ.get("SELKIE_REQUIRE_SHM_CACHE") == "1":
        return
    try:
        default = tempfile.gettempdir()
    except OSError:
        default = None
    seen = {_SHM}
    for candidate in (os.environ.get("TMPDIR"), default, "/tmp"):
        if candidate:
            try:
                root = Path(candidate).resolve()
                if root not in seen and _executable(root):
                    seen.add(root)
                    yield root
            except (OSError, RuntimeError):
                continue


def _build_root() -> Path | None:
    return next(_roots(), None)


def _compiler():
    if sys.platform == "darwin":
        return ("xcrun", "clang++")
    return (shutil.which("g++") or shutil.which("clang++") or "g++",)


def _sources():
    sources = [_HERE / "probe.cpp", _HERE / "runtime.cpp", _HERE / "gather_plan.cpp"]
    optional = [_HERE / "kernels.cpp", _HERE / "aot.cpp"]
    return sources + optional if all(p.is_file() for p in optional) else sources


def _env(tmp):
    return dict(os.environ, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1")


@lru_cache(maxsize=1)
def _identity(compiler, root, executable_stamp, developer_dir):
    with tempfile.TemporaryDirectory(prefix="sj-id-", dir=root) as tmp:
        os.chmod(tmp, 0o700)
        return subprocess.check_output([*compiler, "--version"], env=_env(tmp),
                                       stderr=subprocess.STDOUT, timeout=10)


def _digest(compiler, sources, root):
    info = os.stat(shutil.which(compiler[0]) or compiler[0])
    stamp = info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size
    identity = _identity(compiler, root, stamp, os.environ.get("DEVELOPER_DIR"))
    sha = hashlib.sha256()

    def add(data):
        sha.update(len(data).to_bytes(8, "little"))
        sha.update(data)

    add(identity)
    for item in (*compiler, *_FLAGS, _SHARED):
        add(item.encode())
    files = set(sources) | {Path(__file__).resolve()}
    files.update(p for p in _HERE.rglob("*") if p.suffix in {".h", ".hpp", ".inc", ".hh"})
    for path in sorted(files):
        add(path.relative_to(_HERE).as_posix().encode())
        add(path.read_bytes())
    return sha.hexdigest()


@dataclass
class _Build:
    lib: ctypes.CDLL
    image: bytes
    root: Path


_builds: dict[tuple[int, str], _Build] = {}


def _load():
    if _FORKED_STALE:
        return None, _failure("STALE")
    compiler, sources = _compiler(), _sources()
    failure = _failure("BUILD")
    for root in _roots():
        stage = "BUILD"
        try:
            key = os.getpid(), _digest(compiler, sources, root)
            if key in _builds:
                return key, None
            with tempfile.TemporaryDirectory(prefix="sj-lib-", dir=root) as tmp:
                os.chmod(tmp, 0o700)
                path = Path(tmp) / "sj.so"
                subprocess.run([*compiler, *_FLAGS, _SHARED, *sources, "-o", path],
                               env=_env(tmp), check=True, capture_output=True, timeout=120)
                stage = "LOAD"
                image = path.read_bytes()
                lib = ctypes.CDLL(str(path))
                lib.sj_abi_version.argtypes = []
                lib.sj_abi_version.restype = ctypes.c_uint32
                lib.sj_probe_all.argtypes = [ctypes.POINTER(_Frame)]
                lib.sj_probe_all.restype = ctypes.c_int32
                if lib.sj_abi_version() != 1:
                    return None, _failure("LOAD", errno.EPROTO)
                _builds[key] = _Build(lib, image, root)
                return key, None
        except (OSError, subprocess.SubprocessError, AttributeError) as exc:
            failure = _failure(stage, getattr(exc, "errno", 0))
    return None, failure


def load_native() -> ctypes.CDLL | None:
    with _LOCK:
        key, _ = _load()
        return _builds[key].lib if key else None


# No repository imports in the clean interpreter. Diagnostic output is a single
# native frame, including when the image or executable fails verification.
_BOOTSTRAP = """
import ctypes, hashlib, os, resource, struct, sys
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
fd, exe, dev, ino, path, digest = sys.argv[1:]
def failure(stage, error):
    return struct.pack('<4I4i2Q', 1, 48, 0, 0, error or 0, 0, 0, stage, 0, 0)
stage = 10
try:
    info = os.stat(sys.executable)
    if sys.executable != exe or (info.st_dev, info.st_ino) != (int(dev), int(ino)):
        raise ValueError()
    with open(path, 'rb') as stream:
        if hashlib.sha256(stream.read()).hexdigest() != digest:
            raise ValueError()
    stage = 2
    lib = ctypes.CDLL(path)
    lib.sj_probe_all.argtypes = [ctypes.c_void_p]
    lib.sj_probe_all.restype = ctypes.c_int32
    frame = ctypes.create_string_buffer(48)
    rc = lib.sj_probe_all(ctypes.byref(frame))
    data = frame.raw
    if (rc == 0) != (struct.unpack_from('<I', data, 12)[0] == 1):
        data = failure(10, 0)
except Exception as exc:
    data = failure(stage, getattr(exc, 'errno', 0))
while data:
    data = data[os.write(int(fd), data):]
"""


def _decode(data):
    if len(data) != ctypes.sizeof(_Frame):
        return _failure("PROTOCOL", errno.EPROTO)
    p = _Frame.from_buffer_copy(data)
    if (p.abi != 1 or p.size != len(data) or p.method >= len(_METHOD)
            or not 0 <= p.stage < len(_STAGE) or p.supported not in (0, 1)
            or bool(p.supported) != (p.stage == 0)
            or (p.supported and (p.method not in (1, 2) or not p.page_size
                                 or p.error_no or p.kern_return or p.signal_no))):
        return _failure("PROTOCOL", errno.EPROTO)
    return Probe(bool(p.supported), _METHOD[p.method], "OK" if p.supported else _STAGE[p.stage],
                 p.error_no, p.kern_return, p.signal_no, p.page_size, p.features)


def _supervise(path, digest):
    info = os.stat(sys.executable)
    read_fd, write_fd = os.pipe()  # CLOEXEC by default
    child_fd = next(fd for fd in (3, 4, 5) if fd not in (read_fd, write_fd))
    pid = None
    try:
        # Duplicate onto a distinct fd so FD_CLOEXEC is cleared on both Linux and macOS.
        args = [sys.executable, "-I", "-S", "-B", "-c", _BOOTSTRAP, str(child_fd),
                sys.executable, str(info.st_dev), str(info.st_ino), str(path), digest]
        pid = os.posix_spawn(sys.executable, args, _env(str(path.parent)),
                             file_actions=[(os.POSIX_SPAWN_DUP2, write_fd, child_fd)])
        os.close(write_fd)
        write_fd = -1
        deadline = time.monotonic() + 7  # includes native five-second trial
        data = bytearray()
        eof = False
        poller = select.poll()
        poller.register(read_fd, select.POLLIN)
        while (remaining := deadline - time.monotonic()) > 0:
            if eof:
                done, status = os.waitpid(pid, os.WNOHANG)
                if done:
                    pid = None
                    if os.WIFSIGNALED(status):
                        return _failure("EXECUTE", sig=os.WTERMSIG(status))
                    if not os.WIFEXITED(status) or os.WEXITSTATUS(status):
                        return _failure("PROTOCOL")
                    return _decode(data)
                time.sleep(0.001)
            elif poller.poll(int(remaining * 1000) + 1):
                chunk = os.read(read_fd, 49)
                eof = not chunk
                data.extend(chunk)
                if len(data) > 48:
                    return _failure("PROTOCOL")
        return _failure("TIMEOUT", errno.ETIMEDOUT)
    finally:
        os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)
        if pid is not None:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)


@lru_cache(maxsize=1)
def _probe(pid, digest):
    build = _builds[pid, digest]
    try:
        with tempfile.TemporaryDirectory(prefix="sj-probe-", dir=build.root) as tmp:
            os.chmod(tmp, 0o700)
            path = Path(tmp) / "sj.so"
            path.write_bytes(build.image)
            return _supervise(path, hashlib.sha256(build.image).hexdigest())
    except OSError as exc:
        return _failure("LOAD", exc.errno)


def jit_probe_all() -> Probe:
    with _LOCK:
        key, failure = _load()
        return failure or _probe(*key)


def _after_fork():
    global _LOCK, _FORKED_STALE, _builds
    _LOCK = threading.Lock()
    _FORKED_STALE = True
    _builds = {}
    _identity.cache_clear()
    _probe.cache_clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def build_and_run_sanitizer_test(mode: str) -> subprocess.CompletedProcess:
    if mode not in ("asan_ubsan", "tsan"):
        raise ValueError("unsupported sanitizer")
    root = _build_root()
    if root is None:
        raise OSError("no executable build directory")
    san = "thread" if mode == "tsan" else "address,undefined"
    flags = ["-fsanitize=" + san, "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-g",
             "-DSJ_ENABLE_TEST_HOOKS"]
    if sys.platform.startswith("linux"):
        flags.append("-no-pie")
    with tempfile.TemporaryDirectory(prefix="sj-test-", dir=root) as tmp:
        os.chmod(tmp, 0o700)
        path = Path(tmp) / "stress"
        env = _env(tmp)
        subprocess.run([*_compiler(), *_FLAGS, *flags, _HERE.parents[1] / "tools/w59/stress.cpp",
                        *_sources()[:2], "-o", path], check=True, env=env)
        env.update(ASAN_OPTIONS="detect_leaks=1:halt_on_error=1", TSAN_OPTIONS="halt_on_error=1")
        for _ in range(64):
            result = subprocess.run([path, "--mode", mode, "--calls", "2000000", "--swaps", "20000"],
                                    env=env, capture_output=True, text=True, timeout=120)
            if not (sys.platform.startswith("linux") and mode == "tsan" and result.returncode == 66
                    and result.stderr.startswith("FATAL: ThreadSanitizer: unexpected memory mapping")):
                break
        result.check_returncode()
        return result
