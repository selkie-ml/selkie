"""Policy, crash isolation, cleanup and stale process checks."""
import ctypes
import errno
from hashlib import sha256
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from selkie.jit import build_ext as build


def test_import_is_inert():
    subprocess.run([sys.executable, "-B", "-c",
                    "import sys, selkie.jit; assert 'selkie.jit.build_ext' not in sys.modules"],
                   check=True)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="shared memory policy")
def test_root_policy(monkeypatch, tmp_path):
    shm = tmp_path / "shm"
    monkeypatch.setattr(build, "_SHM", shm)
    monkeypatch.setenv("SELKIE_REQUIRE_SHM_CACHE", "1")
    assert build._build_root() == shm and shm.stat().st_mode & 0o777 == 0o700
    shm.chmod(0o755)
    assert build._build_root() is None and build.load_native() is None
    assert build.jit_probe_all().reason == "BUILD"
    shm.rmdir()
    shm.symlink_to(tmp_path)
    assert build._build_root() is None
    monkeypatch.delenv("SELKIE_REQUIRE_SHM_CACHE")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    assert build._build_root() == tmp_path

    class NoExec:
        f_flag = getattr(os, "ST_NOEXEC", 8)

    monkeypatch.setattr(os, "statvfs", lambda _: NoExec())
    assert build._build_root() is None and build.load_native() is None


def test_build_load_failures_and_cleanup(monkeypatch, tmp_path):
    monkeypatch.setattr(build, "_builds", {})
    monkeypatch.setattr(build, "_roots", lambda: iter((tmp_path,)))
    with monkeypatch.context() as m:
        m.setattr(build, "_compiler", lambda: ("/nonexistent/sj-compiler",))
        assert build.jit_probe_all().reason == "BUILD"

    def deny(path):
        assert Path(path).parent.stat().st_mode & 0o777 == 0o700
        raise OSError(errno.EACCES, "loader denied")

    monkeypatch.setattr(ctypes, "CDLL", deny)
    p = build.jit_probe_all()
    assert not p.available and p.reason == "LOAD" and p.errno == errno.EACCES
    assert not list(tmp_path.iterdir())


def test_spawn_cache_and_identity(monkeypatch, tmp_path):
    lib = build.load_native()
    assert lib is not None and not Path(lib._name).exists()
    build._probe.cache_clear()
    p = build.jit_probe_all()
    assert p is build.jit_probe_all() and build.load_native() is lib
    assert p.page_size == os.sysconf("SC_PAGESIZE")
    if p.available:
        assert p.method == ("map_jit" if sys.platform == "darwin" else "memfd")
        assert not (p.errno or p.signal or p.kern_return)
    path = tmp_path / "sj.so"
    path.write_bytes(b"wrong image")
    assert build._supervise(path, sha256(b"").hexdigest()).reason == "PROTOCOL"
    assert build._supervise(path, sha256(path.read_bytes()).hexdigest()).reason == "LOAD"
    monkeypatch.setattr(build, "_BOOTSTRAP", "import os,signal;os.kill(os.getpid(),signal.SIGKILL)")
    assert build._supervise(path, "").signal == signal.SIGKILL
    monkeypatch.setattr(build, "_BOOTSTRAP", "pass")
    assert build._supervise(path, "").reason == "PROTOCOL"


def test_fork_drops_lock_and_rejects_native_state():
    lib = build.load_native()
    build.jit_probe_all()
    with build._LOCK:
        pid = os.fork()
        if not pid:
            try:
                signal.alarm(3)
                valid = (not build._LOCK.locked() and not build._builds and build.load_native() is None
                         and build.jit_probe_all().reason == "STALE" and lib.sj_abi_version() == 5
                         and lib.sj_probe_all(ctypes.byref(build._Frame())) == 5
                         and lib.sj_destroy(None) == 5)
                os._exit(0 if valid else 1)
            except BaseException:
                os._exit(2)
        assert os.waitpid(pid, 0) == (pid, 0)
    assert lib.sj_abi_version() == 1


@pytest.fixture(scope="module")
def injected(tmp_path_factory):
    root = tmp_path_factory.mktemp("injected")
    jit = Path(build.__file__).parent
    path = root / "trial.so"
    subprocess.run([*build._compiler(), *build._FLAGS, build._SHARED, "-DSJ_ENABLE_TEST_HOOKS",
                    "-DSJ_TEST_DENY_MEMFD", jit / "probe.cpp", jit / "runtime.cpp", "-o", path],
                   check=True, env=build._env(str(root)))
    return ctypes.CDLL(str(path))


@pytest.mark.parametrize("fault,stage", [(1, 9), (2, 11), (3, 10), (5, 10), (6, 10)])
def test_trial_failures(monkeypatch, injected, fault, stage):
    monkeypatch.setenv("SJ_TEST_TRIAL", str(fault))
    p = build._Frame()
    start = time.monotonic()
    assert injected.sj_probe_all(ctypes.byref(p)) == 1
    assert not p.supported and p.stage == stage and p.size == 48 and p.abi == 1
    if fault == 1:
        assert p.signal_no == signal.SIGKILL
    elif fault == 2:
        assert 4.9 <= time.monotonic() - start < 8
        assert p.error_no == errno.ETIMEDOUT
    else:
        assert p.error_no == errno.EPROTO


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="memfd policy")
def test_enforcing_policy_preserves_aot(injected, monkeypatch):
    from selkie.tests.test_w59_runtime import Args, Hole, Stencil, Variant, aot, invoke

    monkeypatch.setenv("SJ_TEST_TRIAL", "4")
    p = build._Frame()
    assert injected.sj_probe_all(ctypes.byref(p)) == 1
    assert p.stage == 3 and p.error_no == errno.EPERM
    s = ctypes.c_void_p()
    t, result = ctypes.c_uint64(), ctypes.c_uint64()
    assert injected.sj_create(1, 88, None, 0, ctypes.byref(s)) == 0
    try:
        v = Variant(aot=aot, invoke=invoke)
        assert injected.sj_publish(s, ctypes.byref(v), ctypes.byref(t)) == 0
        isa = 2 if os.uname().machine == "aarch64" else 1
        st = Stencil(None, ctypes.POINTER(Hole)(), 4, 0, isa, 1)
        v.stencil = ctypes.pointer(st)
        assert injected.sj_publish(s, ctypes.byref(v), ctypes.byref(t)) == 1
        args = Args(n=39)
        assert injected.sj_call(s, ctypes.byref(args), ctypes.byref(result), ctypes.byref(t)) == 0
        assert result.value == 42
    finally:
        assert injected.sj_destroy(s) == 0
