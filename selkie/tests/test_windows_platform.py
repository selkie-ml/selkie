"""Native OS checks plus deterministic simulations of Windows API calls."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import ctypes as ct
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, mock_open

import pytest

from selkie import _platform as plat, hw_detect, target, weight_stream
from selkie.numcheck import translation
from selkie.repack_cache import RepackCache, cache_key
from selkie.runtime import learn_store as store
from selkie.runtime.learn_artifacts import ArtifactCache
from selkie.runtime.learn_contracts import ArtifactManifest, Control
from selkie.serve.engine import BackendUnavailableError
from selkie.target import LearnKey


def test_windows_utf8_stdio(monkeypatch):
    monkeypatch.setattr(plat, "IS_WINDOWS", True)
    stdout, stderr = Mock(encoding="cp1252"), Mock(encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    plat.configure_utf8_stdio()
    for stream in (stdout, stderr):
        stream.reconfigure.assert_called_once_with(encoding="utf-8", errors="replace")


def test_windows_atomic_json(tmp_path, monkeypatch):
    monkeypatch.setattr(plat, "IS_WINDOWS", True)
    sync = Mock(wraps=plat.fsync_dir)
    monkeypatch.setattr(target, "fsync_dir", sync)
    original_open = os.open

    def open_file(path, *args, **kwargs):
        assert Path(path) != tmp_path
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_file)
    path = tmp_path / "profile.json"
    target._atomic_json(path, {"version": 1})
    sync.assert_called_once_with(tmp_path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"version": 1}


def test_file_locks(tmp_path):
    path = tmp_path / "lock"
    path.write_bytes(b"abc")
    with path.open("rb") as a, path.open("rb") as b, path.open("r+b") as writer:
        a.seek(2)
        plat.lock_file(a.fileno(), shared=True)
        plat.lock_file(b.fileno(), shared=True, nonblocking=True)
        assert a.tell() == 2
        for reader in (a, b):
            with pytest.raises(BlockingIOError):
                plat.lock_file(writer.fileno(), nonblocking=True)
            plat.unlock_file(reader.fileno())
        plat.lock_file(writer.fileno(), nonblocking=True)
        with pytest.raises(BlockingIOError):
            plat.lock_file(a.fileno(), shared=True, nonblocking=True)
        plat.unlock_file(writer.fileno())


@pytest.fixture
def kernel(monkeypatch):
    api = Mock()
    monkeypatch.setattr(plat, "IS_WINDOWS", True)
    monkeypatch.setattr(ct, "WinDLL", Mock(return_value=api), raising=False)
    plat._kernel32.cache_clear()
    try:
        yield api
    finally:
        plat._kernel32.cache_clear()


def test_win32_lock_signatures_and_errors(kernel, monkeypatch):
    handle = 0x123456789
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(get_osfhandle=lambda fd: handle))
    monkeypatch.setattr(ct, "FormatError", str, raising=False)
    for shared, flags in ((True, 1), (False, 3)):
        plat.lock_file(7, shared=shared, nonblocking=True)
        args = kernel.LockFileEx.call_args.args
        assert args[:5] == (handle, flags, 0, 1, 0)
        assert args[5]._obj.Offset == args[5]._obj.OffsetHigh == 0
        plat.unlock_file(7)
        assert kernel.UnlockFileEx.call_args.args[:4] == (handle, 0, 1, 0)
    for fn, count in ((kernel.LockFileEx, 4), (kernel.UnlockFileEx, 3)):
        assert fn.argtypes == [ct.c_void_p, *([ct.c_uint32] * count), ct.POINTER(plat._Overlapped)]
        assert fn.restype is ct.c_int
    kernel.LockFileEx.return_value = 0
    for code in (33, 997):
        monkeypatch.setattr(ct, "get_last_error", Mock(return_value=code), raising=False)
        with pytest.raises(BlockingIOError):
            plat.lock_file(7, nonblocking=True)


def test_free_library(kernel):
    handle = 0x123456789 if ct.sizeof(ct.c_void_p) == 8 else 42
    assert plat.free_library(SimpleNamespace(_handle=handle))
    assert kernel.FreeLibrary.argtypes == [ct.c_void_p]
    assert kernel.FreeLibrary.restype is ct.c_int
    assert kernel.FreeLibrary.call_args.args[0].value == handle


def test_win32_identity_api(kernel, monkeypatch, tmp_path):
    handle = 0x123456789
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(get_osfhandle=lambda fd: handle))
    kernel.CreateFileW.return_value = handle
    attrs = stat.FILE_ATTRIBUTE_DIRECTORY

    def fill(actual, ptr):
        assert actual == handle and ct.sizeof(ptr._obj) == 52
        info = ptr._obj
        info.dwFileAttributes, info.nNumberOfLinks = attrs, 1
        info.dwVolumeSerialNumber, info.nFileIndexHigh, info.nFileIndexLow = 9, 8, 7
        return 1

    kernel.GetFileInformationByHandle.side_effect = fill
    assert plat.win_open_dir_handle(tmp_path) == (handle, (9, 8, 7))
    kernel.CreateFileW.assert_called_once_with(str(tmp_path), 1, 3, None, 3, 0x02200000, None)
    assert kernel.CreateFileW.restype is ct.c_void_p
    plat.win_close_handle(handle)
    assert kernel.CloseHandle.argtypes == [ct.c_void_p] and kernel.CloseHandle.restype is ct.c_int
    kernel.CloseHandle.assert_called_once_with(handle)
    attrs = 0
    assert plat.win_fd_identity(5) == (0, 1, 9, 8, 7)
    with pytest.raises(PermissionError):
        plat.win_open_dir_handle(tmp_path)
    attrs = stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT
    with pytest.raises(PermissionError):
        plat.win_open_dir_handle(tmp_path)
    assert kernel.CloseHandle.call_count == 3


@pytest.mark.skipif(sys.platform != "win32", reason="requires Windows directory sharing")
def test_windows_directory_pin_blocks_rename(tmp_path):
    directory, moved = tmp_path / "directory", tmp_path / "moved"
    directory.mkdir()
    first, identity = plat.win_open_dir_handle(directory)
    try:
        second, current = plat.win_open_dir_handle(directory)
        try:
            assert current == identity
        finally:
            plat.win_close_handle(second)
        with pytest.raises(PermissionError):
            directory.rename(moved)
    finally:
        plat.win_close_handle(first)
    directory.rename(moved)
    assert moved.is_dir()


def test_replace_and_sync(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.write_bytes(b"a\nb")
    dst.write_bytes(b"old")
    plat.atomic_replace(src, dst, fsync_parent=True)
    assert dst.read_bytes() == b"a\nb" and not src.exists()
    plat.fsync_dir(str(tmp_path))
    if not plat.IS_WINDOWS:
        assert not plat.free_library(None)
        fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            plat.fsync_dir(fd)
            plat.atomic_replace("dst", "src", src_dir_fd=fd, dst_dir_fd=fd, fsync_parent=True)
            assert src.read_bytes() == b"a\nb"
        finally:
            os.close(fd)


@pytest.mark.parametrize("code,attempts", [(5, 5), (32, 5), (87, 1)])
def test_windows_replace_retry(monkeypatch, code, attempts):
    monkeypatch.setattr(plat, "IS_WINDOWS", True)
    monkeypatch.setattr(time, "sleep", Mock())
    exc = PermissionError()
    exc.winerror = code
    replace = Mock(side_effect=exc)
    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(PermissionError):
        plat.atomic_replace("a", "b")
    assert replace.call_count == attempts
    replace.side_effect = [exc, None] if attempts > 1 else [None]
    plat.atomic_replace("a", "b", src_dir_fd=-1, dst_dir_fd=-1, fsync_parent=True)
    replace.assert_called_with("a", "b")
    plat.fsync_dir(-1)


def test_cache_roots(tmp_path, monkeypatch):
    assert plat.default_cache_dir("a/b") == plat.default_cache_dir() / "a" / "b"
    for name in ("/abs", "C:/dir", "C:relative", "../out", "a/../b", r"a\..\b", r"\root"):
        with pytest.raises(ValueError):
            plat.default_cache_dir(name)
    monkeypatch.setattr(plat, "IS_WINDOWS", True)
    monkeypatch.setattr(store, "IS_WINDOWS", True)
    monkeypatch.delenv("SELKIE_LEARN_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert store._root_path(None) == tmp_path / "selkie" / "learn"
    assert plat.default_cache_dir() == tmp_path / "selkie" / "cache"
    monkeypatch.delenv("LOCALAPPDATA")
    assert plat.default_cache_dir() == Path(tempfile.gettempdir()) / "selkie_cache"


def test_madvise_guard(monkeypatch):
    weight_stream.madvise_dontneed(object(), 1, 9)
    mm = Mock()
    monkeypatch.setattr(plat, "IS_WINDOWS", False)
    monkeypatch.setattr(mmap, "MADV_DONTNEED", 42, raising=False)
    weight_stream.madvise_dontneed(mm, mmap.PAGESIZE + 3, 9)
    mm.madvise.assert_called_once_with(42, mmap.PAGESIZE, 12)
    monkeypatch.setattr(plat, "IS_WINDOWS", True)
    plat.madvise_dontneed(mm)
    monkeypatch.setattr(plat, "IS_WINDOWS", False)
    monkeypatch.delattr(mmap, "MADV_DONTNEED")
    plat.madvise_dontneed(mm)
    assert mm.madvise.call_count == 1


def test_native_hardware(monkeypatch):
    assert plat.logical_cpu_count() >= 1
    ram = plat.total_ram_bytes()
    assert ram is None or ram > 0
    if not plat.IS_WINDOWS:
        assert plat.windows_cpu_brand() is None
    cpu = hw_detect.detect_hardware("host_cpu", allow_subprocess=False)
    assert not cpu.detection_failed and cpu.raw_name
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert plat.logical_cpu_count() == 1


def test_posix_memory_sources(monkeypatch):
    monkeypatch.setattr(plat, "IS_WINDOWS", False)
    monkeypatch.setattr(os, "sysconf", {"SC_PHYS_PAGES": 100, "SC_PAGE_SIZE": 4096}.__getitem__,
                        raising=False)
    assert plat.total_ram_bytes() == 409600
    monkeypatch.setattr(os, "sysconf", Mock(side_effect=ValueError))
    monkeypatch.setattr("builtins.open", mock_open(read_data="MemTotal:  9876 kB\n"))
    assert plat.total_ram_bytes() == 9876 * 1024


def test_windows_hardware(kernel, monkeypatch):
    def memory(ptr):
        assert ptr._obj.dwLength == ct.sizeof(plat._MemoryStatus) == 64
        ptr._obj.ullTotalPhys = 64 << 30
        return 1

    kernel.GlobalMemoryStatusEx.side_effect = memory
    reg = Mock(HKEY_LOCAL_MACHINE=1)
    reg.OpenKey.return_value = nullcontext(7)
    reg.QueryValueEx.return_value = (" AMD Ryzen ", 1)
    monkeypatch.setitem(sys.modules, "winreg", reg)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(os, "sysconf", lambda *_: pytest.fail("sysconf"), raising=False)
    options = dict(machine="AMD64", environ={}, read_text=lambda p: pytest.fail(p),
                   glob_paths=lambda p: pytest.fail(p))
    cpu = hw_detect.detect_hardware(runner=Mock(side_effect=FileNotFoundError), **options)
    assert (cpu.raw_name, cpu.vendor, cpu.memory_gib, cpu.compute_units) == ("AMD Ryzen", "amd", 64, 12)
    reg.OpenKey.assert_called_once_with(1, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
    reg.QueryValueEx.assert_called_once_with(7, "ProcessorNameString")
    reg.OpenKey.side_effect = OSError
    monkeypatch.setattr(hw_detect.platform, "processor", lambda: "fallback")
    assert hw_detect.detect_hardware(allow_subprocess=False, **options).raw_name == "fallback"
    gpu = hw_detect.detect_hardware(runner=lambda argv: "NVIDIA RTX, 8.9, 24576, Disabled", **options)
    assert (gpu.platform, gpu.arch, gpu.memory_gib) == ("nvidia_cuda", "sm_89", 24)


def test_timeout_paths():
    class Expired(Exception):
        pass

    def exercise():
        assert plat.run_with_timeout(1, pow, 2, exp=3) == 8
        with pytest.raises(ZeroDivisionError):
            plat.run_with_timeout(1, lambda: 1 / 0)
        with pytest.raises(Expired):
            plat.run_with_timeout(.01, time.sleep, .1, timeout_exc=Expired)
        with pytest.raises(TimeoutError):
            plat.run_with_timeout(0, pytest.fail)

    exercise()
    with ThreadPoolExecutor(1) as pool:
        pool.submit(exercise).result()
        assert pool.submit(plat.run_with_timeout, 1, lambda: threading.current_thread().daemon).result()


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="POSIX alarms")
def test_alarm_restoration():
    previous = signal.getsignal(signal.SIGALRM)
    assert plat.run_with_timeout(1, threading.current_thread) is threading.main_thread()
    assert signal.getsignal(signal.SIGALRM) == previous
    if signal.getitimer(signal.ITIMER_REAL) == (0., 0.):
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        signal.setitimer(signal.ITIMER_REAL, 10)
        try:
            plat.run_with_timeout(1, lambda: None)
            assert signal.getsignal(signal.SIGALRM) == signal.SIG_IGN
            assert signal.getitimer(signal.ITIMER_REAL)[0] > 0
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="POSIX alarms")
def test_caller_alarm_still_enforces_timeout():
    def handler(*_):
        pass

    release = threading.Event()
    done = threading.Event()

    def wait():
        release.wait(1)
        done.set()

    previous = signal.signal(signal.SIGALRM, handler)
    timer = signal.setitimer(signal.ITIMER_REAL, 30, 10)
    try:
        with pytest.raises(TimeoutError):
            plat.run_with_timeout(.02, wait)
        assert not done.is_set()
        assert signal.getsignal(signal.SIGALRM) is handler
        remaining, interval = signal.getitimer(signal.ITIMER_REAL)
        assert remaining > 0 and interval == 10
    finally:
        release.set()
        signal.setitimer(signal.ITIMER_REAL, *timer)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.parametrize("force_worker", [False, True])
def test_translation_deadline(monkeypatch, force_worker):
    if force_worker:
        monkeypatch.setattr(plat, "IS_WINDOWS", True)
    monkeypatch.setattr(translation, "_structure", lambda *_: None)
    monkeypatch.setattr(translation, "_measure", lambda *a, **kw: 1)
    result = translation.validate_translation(None, None, contract=None)
    assert result.status == "pass"
    monkeypatch.setattr(translation, "_structure", lambda *_: time.sleep(.1))
    result = translation.validate_translation(None, None, contract=None, budget_s=.01)
    assert result.status == "unverified" and result.reasons == ("translation time budget exhausted",)


@pytest.fixture
def windows_storage(monkeypatch):
    """Use real Win32 on Windows and model its handle identities with POSIX fds elsewhere."""
    if plat.IS_WINDOWS:
        return
    monkeypatch.setattr(store, "IS_WINDOWS", True)

    def identity(fd):
        st = os.fstat(fd)
        attrs = stat.FILE_ATTRIBUTE_DIRECTORY if stat.S_ISDIR(st.st_mode) else 0
        return attrs, st.st_nlink, st.st_dev & 0xffffffff, st.st_ino >> 32, st.st_ino & 0xffffffff

    def open_dir(path):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        return fd, identity(fd)[2:]

    monkeypatch.setattr(plat, "win_open_dir_handle", open_dir)
    monkeypatch.setattr(plat, "win_close_handle", os.close)
    monkeypatch.setattr(plat, "win_fd_identity", identity)


def test_directory_identity(tmp_path, windows_storage):
    other = tmp_path / "other"
    other.mkdir()
    with ExitStack() as stack:
        pinned = store._walk(stack, tmp_path, False)
        plat.win_verify_dir_path(tmp_path, pinned.identity)
        with pytest.raises(PermissionError, match="replaced"):
            plat.win_verify_dir_path(other, pinned.identity)


def test_learning_file_swapped_during_open(tmp_path, windows_storage, monkeypatch):
    target = tmp_path / "control.v1.json"
    other = tmp_path / "other"
    target.write_bytes(b"original")
    other.write_bytes(b"substitute")
    original = os.open

    def swap(path, *args, **kwargs):
        if path == target:
            other.replace(target)
        return original(path, *args, **kwargs)

    with ExitStack() as stack:
        parent = store._walk(stack, tmp_path, False)
        monkeypatch.setattr(os, "open", swap)
        with pytest.raises(PermissionError, match="learning file replaced"):
            store._read(parent, target.name)
    assert target.read_bytes() == b"substitute"


@pytest.mark.parametrize("field", ["identity", "links", "reparse"])
def test_learning_fd_rejection(tmp_path, windows_storage, monkeypatch, field):
    path = tmp_path / ".lock"
    path.write_bytes(b"original")
    original = plat.win_fd_identity
    opened = []

    def mismatch(fd):
        opened.append(fd)
        attrs, links, volume, high, low = original(fd)
        if field == "identity":
            low ^= 1
        elif field == "links":
            links += 1
        else:
            attrs |= stat.FILE_ATTRIBUTE_REPARSE_POINT
        return attrs, links, volume, high, low

    monkeypatch.setattr(plat, "win_fd_identity", mismatch)
    with ExitStack() as stack:
        parent = store._walk(stack, tmp_path, False)
        with pytest.raises(PermissionError):
            store._open_file(parent, ".lock", os.O_RDWR)
        with pytest.raises(OSError):
            os.fstat(opened[0])
    assert path.read_bytes() == b"original"


def test_replace_rechecks_directory(tmp_path, windows_storage, monkeypatch):
    (tmp_path / "temp").write_bytes(b"pending")
    other = tmp_path / "other"
    other.mkdir()
    with ExitStack() as stack:
        parent = store._walk(stack, tmp_path, False)
        changed = store._walk(stack, other, False)
        verify = plat.win_verify_dir_path
        monkeypatch.setattr(plat, "IS_WINDOWS", True)

        def first_attempt(*args):
            monkeypatch.setattr(plat, "win_verify_dir_path", lambda path, ident: verify(changed.path, ident))
            error = PermissionError()
            error.winerror = 32
            raise error

        replace = Mock(side_effect=first_attempt)
        monkeypatch.setattr(os, "replace", replace)
        with pytest.raises(PermissionError, match="replaced"):
            store._replace(parent, "temp", parent, "record")
        replace.assert_called_once()


@pytest.mark.parametrize("path_based", [False, True])
def test_learning_round_trip(tmp_path, monkeypatch, path_based, request):
    if path_based:
        request.getfixturevalue("windows_storage")
    root = tmp_path / "learn"
    key = LearnKey("0.3.0", "a"*64, "1.0", "b"*64)
    with store.LearnStore.open(key, root=root) as db:
        assert db.reserve_comparison(key.digest) == 1
        assert db.compare_exchange_control(0, Control(key.digest, 1))
        assert db.read_control().generation == 1
        with (root / ".lock").open("r+b") as lock:
            plat.lock_file(lock.fileno())
            try:
                with pytest.raises(TimeoutError):
                    db.read_control(deadline_ns=time.monotonic_ns() + 30_000_000)
            finally:
                plat.unlock_file(lock.fileno())
        physical = root / key.digest / "physical.v2.json"
        physical.write_bytes(b"broken")
        if not store.IS_WINDOWS:
            physical.chmod(0o600)
        with pytest.raises(ValueError):
            db.read_physical()
        q = physical.parent / "quarantine"
        assert next(q.glob("*.bad")).read_bytes() == b"broken"
        assert next(q.glob("*.json")).is_file() and db.read_physical() is None
    cache = ArtifactCache(root)
    payload = b"\x00\n\r\n\x1a\xff"
    manifest = ArtifactManifest(key.digest, "c"*64, "d"*64, "e"*64, sha256(payload).hexdigest(),
                                "host_cpu", "shared_lib", len(payload))
    path = cache.put(manifest, payload)
    cache.put(manifest, payload)
    assert cache.load(key, path.stem) == (manifest, payload)
    with monkeypatch.context() as patch:
        patch.setattr(store, "atomic_replace", Mock(side_effect=PermissionError))
        with pytest.raises(PermissionError):
            cache.put(manifest, payload)
    assert cache.load(key, path.stem) == (manifest, payload)
    assert not list(root.rglob(".tmp-*"))
    if not store.IS_WINDOWS:
        for item in (root, *root.rglob("*")):
            assert stat.S_IMODE(item.stat().st_mode) == (0o700 if item.is_dir() else 0o600)


def test_reparse_points(tmp_path, monkeypatch, windows_storage):
    original = Path.lstat
    def reparse(path):
        if path == tmp_path:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return original(path)
    monkeypatch.setattr(Path, "lstat", reparse)
    with pytest.raises(PermissionError):
        store.LearnStore.open_physical("a"*64, root=tmp_path / "learn")
    assert not (tmp_path / "learn").exists()


def test_learning_rejects_links(tmp_path, windows_storage):
    root = tmp_path / "learn"
    root.mkdir()
    target = tmp_path / "outside"
    target.write_bytes(b"untouched")
    try:
        (root / ".lock").symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable on this host ({exc})")
    with pytest.raises(PermissionError):
        store.LearnStore.open_physical("a"*64, root=root)
    assert target.read_bytes() == b"untouched"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX flock inheritance")
def test_child_unpin_preserves_parent_flock(tmp_path):
    # Fork outside pytest's worker threads and any BLAS thread pool.
    probe = f"from {__name__} import _fork_pin\nimport sys\n_fork_pin(sys.argv[1])"
    subprocess.run([sys.executable, "-B", "-c", probe, str(tmp_path)], check=True, timeout=30,
                   cwd=Path(__file__).resolve().parents[2],
                   env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"))


def _fork_pin(tmp_path):
    cache = RepackCache(tmp_path)
    manifest = {"schema_version": 1}
    key = cache_key(manifest)
    cache.put(key, manifest, b"pinned")
    pid = None
    try:
        with cache.pin(key) as path:
            pid = os.fork()
            if pid:
                assert os.waitpid(pid, 0) == (pid, 0)
                # A separate open bypasses the cache's process-local pin count.
                with path.open("r+b") as contender, pytest.raises(BlockingIOError):
                    plat.lock_file(contender.fileno(), nonblocking=True)
    except BaseException:
        if pid == 0:
            os._exit(1)
        raise
    if pid == 0:
        os._exit(0)
    with path.open("r+b") as contender:
        plat.lock_file(contender.fileno(), nonblocking=True)


def test_repack_round_trip_and_pins(tmp_path, monkeypatch):
    cache = RepackCache(tmp_path, verify_payload_sha256=True)
    manifest = {"schema_version": 1}
    key = cache_key(manifest)
    cache.put(key, manifest, [b"a\n", b"b"])
    with cache.pin(key) as path:
        assert path.read_bytes() == cache.get(key) == b"a\nb"
        with pytest.raises(RuntimeError, match="pinned"):
            cache.put(key, manifest, b"new")
    with (tmp_path / (key + ".lock")).open("r+b") as handle:
        plat.lock_file(handle.fileno())
        try:
            with cache._locked(key, blocking=False) as acquired:
                assert not acquired
        finally:
            plat.unlock_file(handle.fileno())
    cache.put(key, manifest, b"new")
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", Mock(side_effect=PermissionError))
        with pytest.raises(PermissionError):
            cache.put(key, manifest, b"lost")
    assert cache.get(key) == b"new" and not list(tmp_path.glob(".tmp.*"))


def test_windows_backend_gates(monkeypatch):
    from selkie.backends import apple_ane, rocm_hip
    from selkie.backends.apple_ane import numcheck as ane_checks
    from selkie.backends.rocm_hip import learn as hip_learn, numcheck as hip_checks, serve_adapter as hip
    from selkie.backends.tpu_pallas import learn, numcheck, probe_driver, runtime, serve_adapter as tpu

    monkeypatch.setattr(sys, "platform", "win32")
    assert not apple_ane.available() and not ane_checks.make_adapter().available()
    assert not hip.available() and not hip_checks.HipAdapter().available()
    assert not rocm_hip.run_numcheck()["ok"]
    assert not tpu.available() and not probe_driver.available() and not numcheck.make_adapter().available()
    assert hip_learn.open_calibration_backend() is None
    assert learn.open_learning_backend("tpu_pallas") is learn.open_calibration_backend("auto") is None
    for entry in (apple_ane.AppleAneProbeDriver, apple_ane.load_apple_ane_ext,
                  lambda: apple_ane.wipe_staged("unused", 0, 0), lambda: apple_ane.AneLaneManager(None),
                  rocm_hip.LiveHipGraphDriver, lambda: hip.create_serve_engine("unused"),
                  probe_driver.TpuProbeDriver, lambda: runtime.TpuBackendRunner(None),
                  numcheck.run_tpu_numcheck, lambda: tpu.create_serve_engine("unused")):
        with pytest.raises(BackendUnavailableError):
            entry()
