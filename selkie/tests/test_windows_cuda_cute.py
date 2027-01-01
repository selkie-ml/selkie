"""Offline CUDA loader, native ABI and Windows cache checks."""
import ast
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import gc
import os
from pathlib import Path
import stat
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import pytest

from selkie import _platform as plat
from selkie.backends.cuda_cute import cuda_libs as libs, nvcc_probe as probe


@pytest.fixture
def windows(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("CUDA_PATH") or name in ("CUDA_HOME", "SELKIE_CUDA_CACHE_ROOT"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(libs, "_registered", set())
    monkeypatch.setattr(libs, "_dll_handles", [])
    monkeypatch.setattr(os, "add_dll_directory", Mock(side_effect=lambda p: object()), raising=False)
    monkeypatch.setattr(libs, "sys", SimpleNamespace(
        platform="win32", path=[str(tmp_path / "site-packages")], prefix=sys.prefix))
    monkeypatch.setenv("ProgramW6432", str(tmp_path / "Program Files"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("PATH", str(tmp_path / "path"))
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "cuda"))
    return tmp_path


def _file(directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.touch()
    return path


@pytest.mark.parametrize("platform,suffix,driver", [
    ("linux", ".so", "libcuda.so.1"), ("win32", ".dll", "nvcuda.dll"),
])
def test_driver(monkeypatch, platform, suffix, driver):
    monkeypatch.setattr(sys, "platform", platform)
    load = Mock(return_value=object())
    monkeypatch.setattr(ct, "CDLL", load)
    assert libs.dll_suffix() == suffix
    assert libs.load_cuda_driver() is load.return_value
    load.assert_called_once_with(driver)


def test_posix(monkeypatch, tmp_path):
    monkeypatch.setattr(plat, "IS_WINDOWS", False)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert libs.dll_suffix() == ".dylib"
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    compiler = _file(tmp_path / "bin", "nvcc")
    compiler.chmod(0o700)
    (tmp_path / "lib64").mkdir()
    assert libs.cuda_bin_dirs()[0] == tmp_path / "lib64"
    assert libs.find_nvcc() == str(compiler)
    assert libs.register_cuda_dll_dirs() == []
    assert not libs.free_library(SimpleNamespace(_handle=1))
    load = Mock(return_value=object())
    monkeypatch.setattr(ct, "CDLL", load)
    for fn, name in [(libs.load_nvrtc, "libnvrtc.so.13"), (libs.load_nvml, "libnvidia-ml.so.1"),
                     (libs.load_cublaslt, "libcublasLt.so.13"), (libs.load_cupti, "libcupti.so.13")]:
        assert fn() is load.return_value
        load.assert_called_with(name)
    assert "-Xcompiler=-fPIC" in libs.shared_flags()
    assert "-rpath" in libs.shared_flags(str(compiler))


def test_nvrtc_registration_and_fallback(windows, monkeypatch):
    directory = windows / "cuda/bin"
    older = _file(directory, "nvrtc64_120_0.dll")
    newer = _file(directory, "nvrtc64_130_0.dll")
    load = Mock(side_effect=[OSError("missing dependency"), object()])
    monkeypatch.setattr(ct, "CDLL", load)
    libs.load_nvrtc()
    assert [c.args[0] for c in load.call_args_list] == [str(newer), str(older)]
    os.add_dll_directory.assert_any_call(str(directory))
    handles = libs.register_cuda_dll_dirs()
    assert handles and handles == libs.register_cuda_dll_dirs()
    assert sum(c.args == (str(directory),) for c in os.add_dll_directory.call_args_list) == 1
    preferred = _file(windows / "alt", "nvrtc64_112_0.dll")
    load.side_effect = None
    libs.load_nvrtc(preferred_dir=preferred.parent)
    load.assert_called_with(str(preferred))


@pytest.mark.parametrize("preferred", [False, True])
def test_nvrtc_prefers_standard_dll_and_excludes_alt(windows, monkeypatch, preferred):
    directory = windows / "cuda/bin"
    for name in ("nvrtc64_120_0.alt.dll", "nvrtc64_130_0.alt.dll", "nvrtc64_140_0.ALT.debug.dll",
                 "nvrtc64_120_0_extra.dll", "nvrtc64_130_0_extra.dll"):
        _file(directory, name)
    standard = _file(directory, "nvrtc64_120_0.dll")
    preferred_dir = directory if preferred else None
    load = Mock(return_value=object())
    monkeypatch.setattr(ct, "CDLL", load)
    libs.load_nvrtc(preferred_dir=preferred_dir)
    load.assert_called_once_with(str(standard))
    assert all(".alt." not in Path(p).name.lower() for p in libs._nvrtc_paths(preferred_dir))


def test_toolkits_wheels_and_nvcc(windows, monkeypatch):
    for version in ("12_9", "12_10"):
        monkeypatch.setenv("CUDA_PATH_V" + version, str(windows / version))
        _file(windows / version / "bin", "nvcc.exe")
    standard = windows / "Program Files/NVIDIA GPU Computing Toolkit/CUDA"
    _file(standard / "v12.9/bin", "nvcc.exe")
    newest = _file(standard / "v12.10/bin", "nvcc.exe")
    dirs = [windows / "site-packages/nvidia" / pkg / "bin"
            for pkg in ("cuda_nvrtc", "cublas", "cuda_runtime", "cuda_cupti")]
    for d in dirs:
        d.mkdir(parents=True)
    paths = libs.cuda_bin_dirs()
    assert paths[:3] == [windows / "12_10/bin", windows / "12_9/bin", newest.parent]
    assert set(dirs) <= set(paths)
    assert probe.nvcc_path() == str(windows / "12_10/bin/nvcc.exe")
    compiler = _file(windows / "cuda/bin", "nvcc.exe")
    assert libs.find_nvcc() == str(compiler)
    compiler.unlink()
    monkeypatch.delenv("CUDA_PATH_V12_10")
    monkeypatch.delenv("CUDA_PATH_V12_9")
    monkeypatch.setattr(libs.shutil, "which", lambda name: None)
    assert libs.find_nvcc() == str(newest)


def test_component_paths(windows, monkeypatch):
    load = Mock(return_value=object())
    monkeypatch.setattr(ct, "CDLL", load)
    for fn, base, prefix, versions in [
        (libs.load_nvrtc, "path", "nvrtc64_", ("140_1", "140_12")),
        (libs.load_cublaslt, "cuda/bin", "cublasLt64_", ("12", "13")),
        (libs.load_cupti, "cuda/extras/CUPTI/lib64", "cupti64_", ("9", "13")),
    ]:
        for version in versions:
            expected = _file(windows / base, prefix + version + ".dll")
        fn()
        load.assert_called_with(str(expected))
    load.side_effect = [OSError(), OSError(), object()]
    monkeypatch.setenv("SystemRoot", str(windows / "system"))
    libs.load_nvml()
    assert [c.args[0] for c in load.call_args_list[-3:]] == [
        "nvml.dll", str(windows / "Program Files/NVIDIA Corporation/NVSMI/nvml.dll"),
        str(windows / "system/System32/nvml.dll")]


@pytest.fixture
def release(windows, monkeypatch):
    free = Mock(return_value=1)
    monkeypatch.setattr(plat, "IS_WINDOWS", True)
    monkeypatch.setattr(ct, "WinDLL", Mock(return_value=Mock(FreeLibrary=free)), raising=False)
    plat._kernel32.cache_clear()
    try:
        yield free
    finally:
        plat._kernel32.cache_clear()


def test_free_library(release):
    handle = 0x12345678ABCDEF01
    lib = SimpleNamespace(_handle=handle)
    assert not libs.free_library(None)
    assert libs.free_library(lib)
    assert release.argtypes == [ct.c_void_p] and release.restype is ct.c_int
    arg, = release.call_args.args
    assert isinstance(arg, ct.c_void_p) and arg.value == handle
    assert not libs.free_library(lib)
    release.assert_called_once()


def test_shared_release_owner(release):
    owner = SimpleNamespace(_handle=123)
    lib = SimpleNamespace(_handle=123, _selkie_owner=owner)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda i: libs.free_library(lib) if i % 2 else plat.free_library(owner),
                                range(20)))
    assert sum(results) == 1 and not owner._handle
    release.assert_called_once()


@pytest.mark.parametrize("code,attempts", [(5, 5), (32, 5), (87, 1)])
def test_dll_cleanup_retry(release, monkeypatch, code, attempts):
    error = PermissionError()
    error.winerror = code
    monkeypatch.setattr(plat.time, "sleep", Mock())
    path = Mock()
    path.unlink.side_effect = [error, None] if attempts > 1 else error
    path.parent.rmdir.side_effect = error
    owner = SimpleNamespace(_handle=123)
    with pytest.raises(PermissionError):
        probe._cleanup_dll(owner, path)
    assert path.unlink.call_count == (2 if attempts > 1 else 1)
    assert path.parent.rmdir.call_count == (attempts if attempts > 1 else 0)
    release.assert_called_once()


@pytest.mark.parametrize("mode", ["explicit", "gc", "direct"])
def test_private_dll_lifetime(release, monkeypatch, mode):
    class Library:
        _handle = 2**45 + 1

    paths = []
    def load(name):
        path = Path(name)
        assert path.parent.parent == probe.ram_cache_root("dlls")
        assert path.suffix == ".dll" and path.read_bytes() == b"image"
        paths.append(path)
        return Library()

    def before_delete(handle):
        assert paths[0].is_file() and handle.value == Library._handle
        return 1

    release.side_effect = before_delete
    monkeypatch.setattr(ct, "CDLL", load)
    lib = probe.load_ram_cdll(b"image")
    ref = weakref.ref(lib)
    assert lib.unload.atexit
    if mode == "explicit":
        assert probe.unload_ram_cdll(lib)
        assert not lib.unload()
    elif mode == "direct":
        assert libs.free_library(lib)
        assert lib.unload()
    del lib
    gc.collect()
    assert ref() is None
    release.assert_called_once()
    assert not list(paths[0].parent.parent.iterdir())


def test_load_failure(windows, monkeypatch):
    monkeypatch.setattr(ct, "CDLL", Mock(side_effect=OSError("invalid image")))
    with pytest.raises(OSError, match="invalid image"):
        probe.load_ram_cdll(b"bad")
    assert not list(probe.ram_cache_root("dlls").iterdir())
    with pytest.raises(ValueError):
        probe.load_ram_cdll(b"bad", "../escape")


def test_windows_cache(windows, monkeypatch):
    assert probe.ram_cache_root("build") == windows / "local/selkie/cuda_cache/build"
    monkeypatch.delenv("LOCALAPPDATA")
    monkeypatch.setattr(probe.tempfile, "gettempdir", lambda: str(windows))
    assert probe.ram_cache_root() == windows / "selkie_cuda_cache"
    root = windows / "custom"
    monkeypatch.setenv("SELKIE_CUDA_CACHE_ROOT", str(root))
    assert probe.ram_cache_root() == root and root.is_dir()
    for subdir in ("../x", "/x", r"..\x", r"C:\x", "C:x"):
        with pytest.raises(ValueError):
            probe.ram_cache_root(subdir)
    try:
        (root / "alias").symlink_to(windows, target_is_directory=True)
    except OSError:
        pytest.skip("host cannot create directory symlinks")
    with pytest.raises(PermissionError):
        probe.ram_cache_root("alias/child")
    assert not (windows / "child").exists()


def test_windows_receipt(windows, monkeypatch):
    from selkie.backends.cuda_cute import certification as cert
    monkeypatch.setattr(cert.subprocess, "check_output", Mock(side_effect=AssertionError))
    out = cert._receipt_path(None, True)
    cert._write(out, {"mode": "live"})
    assert out.parent == probe.ram_cache_root("receipts") and out.is_file()
    with pytest.raises(ValueError):
        cert._receipt_path(windows / "outside", True)


def test_windows_cupti_stage(windows, monkeypatch):
    from selkie.backends.cuda_cute import overlap_bench as bench

    stage = probe.ram_cache_root("stage")
    marker = stage / ".selkie_cuda_stage_marker"
    marker.write_text("selkie_cuda_cute_stage_v1")
    monkeypatch.chdir(stage)
    monkeypatch.setattr(bench, "__file__", str(stage / "worker.py"))
    monkeypatch.setattr(os, "umask", Mock())
    monkeypatch.setenv("INCLUDE", "existing")
    compiler = _file(windows / "cuda/bin", "nvcc.exe")
    headers = compiler.parent.parent / "extras/CUPTI/include"
    headers.mkdir(parents=True)
    monkeypatch.setattr(bench, "_plan", lambda: None)
    monkeypatch.setattr(bench, "emit_cuda_training_source", lambda _: "")
    monkeypatch.setattr(bench, "compile_cuda_library", Mock(side_effect=RuntimeError("build requested")))
    with pytest.raises(RuntimeError, match="build requested"):
        bench._worker(True)
    assert os.environ["INCLUDE"] == str(headers) + os.pathsep + "existing"
    marker.write_text("untrusted")
    with pytest.raises(RuntimeError, match="private marked stage"):
        bench._worker(True)


def test_windows_build(windows, monkeypatch):
    from selkie.backends.cuda_cute import graph_runner as graph, cuda_driver
    assert libs.shared_flags() == ("--shared",)
    compiler = str(windows / "nvcc.exe")
    assert libs.shared_flags(compiler) == ("--shared", "--cudart=shared")
    assert "__attribute__" not in libs.shared_source(probe.probe_cuda_source())
    monkeypatch.setattr(cuda_driver, "nvcc_path", lambda: compiler)
    monkeypatch.setattr(cuda_driver, "load_ram_cdll", lambda image: image)

    def build(cmd, **kwargs):
        assert "--shared" in cmd and "-fPIC" not in cmd and "-rpath" not in cmd
        path = Path(cmd[-1])
        assert path.name == "graph.dll" and path.parent == Path(kwargs["cwd"])
        source = path.with_suffix(".cu").read_text()
        assert 'extern "C" __declspec(dllexport) int selkie_graph_session_create' in source
        assert '__declspec(dllexport) __global__' not in source
        path.write_bytes(b"graph")

    monkeypatch.setattr(graph.subprocess, "run", build)
    assert graph.compile_cuda_library(graph.graph_cuda_source(), "sm89") == b"graph"


def test_windows_probe_stage_and_numcheck(windows, monkeypatch):
    from selkie.backends.cuda_cute import core_ir_shadow, numcheck

    compiler = str(windows / "nvcc.exe")
    monkeypatch.setattr(probe, "nvcc_path", lambda: compiler)
    monkeypatch.setattr(probe, "_device_arch", lambda: "sm89")
    library = Mock()
    library.check.return_value = 0
    monkeypatch.setattr(probe, "load_ram_cdll", lambda image: library)
    targets = []

    def build(cmd, **kwargs):
        assert "--shared" in cmd and "-rpath" not in cmd and not any("fPIC" in arg for arg in cmd)
        path = Path(cmd[-1])
        assert path.parent.is_relative_to(probe.ram_cache_root())
        assert "__declspec(dllexport)" in path.with_suffix(".cu").read_text(encoding="utf-8")
        targets.append(path.name)
        path.write_bytes(b"library")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(probe.subprocess, "run", build)
    probe._build.__wrapped__(compiler, libs.shared_flags(), "release 13.0")
    assert core_ir_shadow.run_live_cuda_stage_check([1.0]) == ("", 0.0)
    adapter = numcheck.CudaNumcheckAdapter("sm89")
    adapter.compiler, adapter.nvcc_version = compiler, "13.0"
    adapter._prepare(cold=True)
    assert targets == ["probe.dll", "stage.dll", "check.dll"]
    cache, = probe.ram_cache_root("numcheck").glob("*.dll")
    assert cache.read_bytes() == b"library"
    adapter.lib = None
    load = Mock()
    monkeypatch.setattr(probe, "load_ram_cdll", load)
    original = Path.lstat
    for mode, attrs, size in ((stat.S_IFREG, stat.FILE_ATTRIBUTE_REPARSE_POINT, 7),
                              (stat.S_IFDIR, 0, 7), (stat.S_IFREG, 0, 0)):
        def lstat(path):
            if path == cache:
                return SimpleNamespace(st_mode=mode, st_file_attributes=attrs, st_size=size)
            return original(path)

        monkeypatch.setattr(Path, "lstat", lstat)
        with pytest.raises(PermissionError):
            adapter._prepare(cold=False)
    load.assert_not_called()


@pytest.mark.parametrize("with_flags", [True, False])
def test_graph_instantiate_abi(with_flags):
    from contextlib import ExitStack
    from selkie.backends.cuda_cute.pure_serve_engine import Driver

    driver = Driver.__new__(Driver)
    driver.stream = ct.c_void_p(1 << 45)
    driver._in_capture = False
    def set_graph(stream, out):
        out._obj.value = 1 << 46
        return 0

    instantiate = Mock(return_value=0)
    driver.lib = SimpleNamespace(cuStreamBeginCapture_v2=lambda *a: 0, cuStreamEndCapture=set_graph,
                                 cuGraphInstantiateWithFlags=instantiate if with_flags else None,
                                 cuGraphInstantiate_v2=instantiate, cuGraphDestroy=lambda graph: 0,
                                 cuGraphExecDestroy=lambda executable: 0)
    with ExitStack() as stack:
        driver.capture(lambda: None, stack)
    args = instantiate.call_args.args
    assert args[1].value == 1 << 46
    if with_flags:
        assert len(args) == 3 and isinstance(args[2], ct.c_uint64)
    else:
        assert args[2:] == (None, None, 0)


def test_native_widths(monkeypatch):
    from selkie.backends.cuda_cute import blackwell_driver as bw, overlap_bench, pure_serve_engine as engine
    from selkie.backends.cuda_cute.pure_wave50 import FunctorParamsC

    assert ct.sizeof(ct.c_size_t) == ct.sizeof(ct.c_void_p) == 8
    for struct, size in [(probe._Trial, 56), (probe._Device, 360), (bw.Config, 56),
                         (bw.Attribute, 72), (bw.TensorMap, 128), (FunctorParamsC, 32),
                         (engine._CublasLtMatmulAlgo, 64), (engine._CublasLtMatmulHeuristicResult, 96),
                         (overlap_bench._Interval, 40)]:
        assert ct.sizeof(struct) == size
    assert bw.Config.stream.offset == 32 and bw.Config.attrs.offset == 40
    assert ct.alignment(bw.Attribute) == 8 and bw.Attribute.dimensions.offset == 8
    assert engine._CublasLtMatmulHeuristicResult.workspaceSize.offset == 64
    high = (1 << 49) + 17
    received = []
    copy = ct.CFUNCTYPE(ct.c_int, ct.c_uint64, ct.c_void_p, ct.c_size_t, ct.c_void_p)(
        lambda *args: received.append(args) or 0)
    lib = SimpleNamespace(cuMemcpyHtoDAsync_v2=copy)
    monkeypatch.setattr(ct, "CDLL", lambda name: lib)
    assert libs.load_cuda_driver().cuMemcpyHtoDAsync_v2(high, high, high, high) == 0
    assert received == [(high,) * 4]
    assert libs._CUDA["cuMemAlloc_v2"] == (ct.POINTER(ct.c_uint64), ct.c_size_t)
    assert libs._NVRTC["nvrtcGetPTXSize"] == (ct.c_void_p, ct.POINTER(ct.c_size_t))
    assert libs._CUBLASLT["cublasLtMatrixLayoutCreate"][-3:] == (ct.c_uint64, ct.c_uint64, ct.c_int64)
    assert libs._CUBLASLT["cublasLtMatmul"][-2:] == (ct.c_size_t, ct.c_void_p)


def test_static_llp64_audit():
    forbidden = ("libcuda.so", "libnvrtc.so", "libcublasLt.so", "libnvidia-ml.so", "libcupti.so")
    errors = []
    for path in Path(libs.__file__).parent.rglob("*.py"):
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for n in ast.walk(tree):
            if isinstance(n, (ast.Name, ast.Attribute, ast.alias)):
                name = getattr(n, "attr", None) or getattr(n, "id", None) or n.name
                if name in ("c_long", "c_ulong"):
                    errors.append((path.name, n.lineno, name))
            if (path.name != "cuda_libs.py" and isinstance(n, ast.Constant) and
                    isinstance(n.value, str) and any(s in n.value for s in forbidden)):
                errors.append((path.name, n.lineno, n.value))
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for sub in ast.walk(n):
                if ((isinstance(sub, ast.alias) and sub.name in ("fcntl", "memfd_create"))
                        or (isinstance(sub, ast.ImportFrom) and sub.module == "fcntl")
                        or (isinstance(sub, ast.Attribute) and sub.attr == "memfd_create")):
                    errors.append((path.name, sub.lineno, "Linux-only module dependency"))
    assert not errors
