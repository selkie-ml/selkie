"""Native serving/CPU contracts and Windows build checks on any host."""
import ast
import ctypes as ct
import os
from pathlib import Path
import platform
import stat
import struct
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.cpu_sme import CpuSmeRunner, build_ext as cpu, counter_capture, cpu58_ops as ops
from selkie.backends.cpu_sme import numcheck, probe_driver
from selkie.backends.cpu_sme.verify58 import _checks
from selkie.backends.selkie_rt import SelkieRtSession, build_ext as rt
from selkie.numcheck.bank import ALL_LANES
from selkie.runtime import frozen_plan_from_fabric
from selkie.runtime.whole_chip_conc import EngineClass, EngineProfile, WholeChipFabric


def test_arena_and_credit():
    assert rt.build_ext().abi_info()["abi_version"] == 1
    tracked = rt.build_tracked_ext()
    assert tracked.abi_info()["allocation_probe"] == 1
    engine = EngineProfile("cpu", EngineClass.OOO_CPU, 4, 40., 1., 1.)
    plan = frozen_plan_from_fabric(WholeChipFabric(40., (engine,)))
    table = tracked.create_mock_engine_vtable("cpu", 0, 0)
    with SelkieRtSession(plan, tracked=True, cpu=table, arena_bytes=(16 << 20) - 1) as s:
        s.tier0_commit(17)
        result = s.run_ticks_batch(5)
        assert result["all_ok"] and result["heap_allocs_total"] == s.last_alloc_count() == 0
    report = s.close()
    arena = report["arena"]
    assert report["all_clean"] and arena["verified_zero"] and arena["clean"]
    assert arena["wiped_bytes"] == 16 << 20 and arena["wiped_allocation_count"] > 0
    assert arena["verify_zero_u64"] == arena["allocation_count"] == 0
    poisoned = SelkieRtSession(plan, tracked=True).open_episode()
    poisoned.inject_arena_fault(verify_nonzero=1 << 48)
    assert poisoned.close()["quarantined"]

    funded = rt.load_rcb().selkie_rt_rcb_funded
    words = (ct.c_uint64 * 10)(1 << 40, 10**9, 1 << 40, 0, 1, 0, 0, 0, 0, 0)
    assert funded(words) == 1
    words[2] += 1
    assert funded(words) == 0


def test_live_profile_and_exports():
    ext = cpu.load_cpu_sme_ext()
    info = cpu.device_info()
    assert not info["quarantined"] and info["probe58"]["status"] == 0
    result = cpu.probe_host()
    p, probe = result["profile58"], result["probe58"]
    assert probe["status"] == 0 and p["size"] == ct.sizeof(cpu.CpuIsaProfile) == 2936
    assert p["allowed"] == len(set(p["cpu_ids"])) > 0
    assert p["tested"] ^ probe["failed_mask"] == p["built"]
    assert not p["usable"] & ~(p["tested"] & p["built"])
    if sys.platform == "win32":
        path = Path(ext.__file__)
        assert path.suffix == ".pyd" and path.with_name("cpu58_probe.exe").is_file()
        machine = platform.machine().lower()
        if machine in ("amd64", "x86_64"):
            assert p["arch"] == 2 and p["built"] & (1 << 16)
            if not os.environ.get("SELKIE_CPU_SME_PORTABLE") and p["usable"] & (1 << 16):
                assert info["profile58"]["usable"] & (1 << 16), cpu.disassembly_check()
            features = ct.WinDLL("kernel32").GetEnabledXStateFeatures
            features.argtypes, features.restype = [], ct.c_uint64
            if features() & (3 << 17) != 3 << 17:
                assert p["tile"] != 2 and not p["usable"] & (7 << 23)
        elif machine in ("arm64", "aarch64"):
            assert p["arch"] == 1
    lib = cpu._cpu58_lib()
    _checks(lib.cpu58_pick)
    for name in ("size", "init", "work", "run"):
        assert getattr(lib, "cpu58_c_" + name)
    profile = cpu.CpuIsaProfile(usable=123)
    assert lib.cpu58_profile(ct.byref(profile), ct.sizeof(profile), b"no-such-probe.exe") == -10
    assert profile.usable == 0


def test_guarded_probe_fault_and_timeout(tmp_path):
    # Link a deterministic faulting leaf with the real guard and process
    # runner. No particular instruction set or unsupported opcode is needed.
    compiler, flags, family, _ = cpu._matrix()
    if family not in ("x86", "arm"):
        pytest.skip("requires an architecture with a leaf implementation")
    win = sys.platform == "win32"
    helper = tmp_path / ("probe with spaces.exe" if win else "probe with spaces")
    link = cpu._winbuild.link_flags(compiler[0]) if win else []
    stub = r"""
        #include "cpu58_internal.h"
        #ifdef _WIN32
        #include "cpu58_win.h"
        #else
        #include <signal.h>
        #endif
        #ifdef __x86_64__
        uint64_t c58_reported() noexcept { return 0; }
        bool c58_x86_request_amx_perm(int*) noexcept { return false; }
        #endif
        bool c58_run_leaf(ProbeRecord&) noexcept {
        #ifdef _WIN32
            RaiseException(EXCEPTION_ILLEGAL_INSTRUCTION, 0, 0, nullptr);
        #else
            raise(SIGILL);
        #endif
            return true;
        }
    """
    subprocess.run([*compiler, *flags, "-DCPU58_HAS_AVX2", "-I", cpu._ROOT,
                    cpu._ROOT / "cpu58_probe.cpp", cpu._ROOT / "cpu58_profile.cpp",
                    "-x", "c++", "-", *link, "-o", helper], cwd=tmp_path,
                   input=stub, text=True, check=True)
    leaf = subprocess.run([helper, "--leaf", "avx2"], capture_output=True, timeout=10)
    assert leaf.returncode == 2
    record = struct.unpack("=IIiIIIIiQQdddQ", leaf.stdout)
    assert record[:5] == (0x43353850, 1, -3, 16, 0) and record[9] == 1 << 16
    assert subprocess.check_output([helper, "--all"], timeout=10) == leaf.stdout

    hang = r"""
        #include <cstdio>
        #include <chrono>
        #include <thread>
        int main() {
            std::fclose(stdout);
            std::this_thread::sleep_for(std::chrono::seconds(10));
        }
    """
    subprocess.run([*compiler, *flags, "-x", "c++", "-", *link, "-o", helper],
                   cwd=tmp_path, input=hang, text=True, check=True)
    fn = cpu._cpu58_lib().cpu58_profile_timeout
    p = cpu.CpuIsaProfile(usable=42)
    start = monotonic()
    assert fn(ct.byref(p), ct.sizeof(p), os.fsencode(helper), None, 150) == -10
    assert p.usable == 0 and monotonic() - start < 5
    helper.unlink()  # The timed-out process must no longer hold an image lock.


@pytest.mark.parametrize("kind", ["bf16", "int8"])
def test_microkernels_and_wipe(kind):
    runner = CpuSmeRunner(workers=1)
    assert runner.ext is not None
    mask = runner.profile58["usable"]
    dtype = np.float32 if kind == "bf16" else np.int8
    a = ((np.arange(17 * 68).reshape(17, 68) % 7) - 3).astype(dtype)
    b = ((np.arange(68 * 35).reshape(68, 35) % 11) - 5).astype(dtype)
    expected = a.astype(np.int32) @ b.astype(np.int32)
    with runner.open_episode() as episode:
        for variant in ("scalar", "vector", "amx", "auto"):
            out = runner.micro58("gemm", a, b, kind=kind, variant=variant, inline=True)
            np.testing.assert_array_equal(out, expected)
            kernel = runner.device_info()["last58"]["kernel"]
            if variant == "scalar":
                assert kernel == 1
            if variant == "vector" and kind == "int8" and mask & (1 << 16):
                assert kernel == 2
            required = (1 << 23) | (1 << (24 if kind == "int8" else 25)) | (3 << 18) | (1 << 26)
            if variant == "amx" and mask & required == required:
                assert kernel == 4
    assert episode.receipt.verified_zero and not out.any()


def test_native_int32_buffer_formats():
    ext = cpu.load_cpu_sme_ext()
    x = np.ones((1, 64), np.float32)
    ids = np.zeros((1, 1), np.int32)
    words = np.full((1, 1, 8), 0x11111111, np.uint32)
    scales = np.ones((1, 1, 1), np.float32)
    out = np.empty((1, 1, 1), np.float32)

    # Routed Q4 checks signed expert IDs and unsigned packed words in View::get.
    ext.moe(0, x, ids, words, scales, None, None, out, 1)
    np.testing.assert_array_equal(out, 64.)
    with pytest.raises(ValueError, match="invalid routed operands"):
        ext.moe(0, x, ids.astype(np.int64), words, scales, None, None, out, 1)
    with pytest.raises(ValueError, match="invalid routed operands"):
        ext.moe(0, x, ids, words.astype(np.uint64), scales, None, None, out, 1)


def test_plan_int32_buffer_formats():
    # CPU58 plans parse buffers separately, including unsigned DFA offsets.
    ext = cpu.load_cpu_sme_ext()
    inputs = (np.ones(2, np.float32), np.array([0, 1], np.uint32),
              np.array([1], np.int32), np.array([0], np.int32))
    out = np.empty(2, np.int32)
    plan = ext.prepare58(ops.C58_DFA_GREEDY, ops.C58_FROZEN, (1, 2, 0), inputs, (out,), 1)
    ext.run58(plan, inputs, (out,), None)
    np.testing.assert_array_equal(out, [1, 0])


def test_lut_and_pool():
    ext = cpu.load_cpu_sme_ext()
    table = np.arange(64, dtype=np.uint8) * 3
    ids = np.arange(193, dtype=np.uint8) % 64
    for backend in ("scalar", "vpshufb", "vbmi"):
        if ext.lut58_info()[backend]:
            assert ext.lut58_apply("byte_lut64", table, ids, len(ids), backend) == table[ids].tobytes()
    # Exercise native worker parking even on VMs with <= 4 logical processors.
    runner = CpuSmeRunner(workers=4, fast_only=False, benchmark_full=True)
    with runner.open_episode():
        assert runner.barrier_us(repeats=50) >= 0
        np.testing.assert_array_equal(runner.bf16_gemm(np.ones((1, 64), np.float32),
                                                      np.ones((64, 65), np.float32)), 64.)
        assert runner.pool58["pin_errors"] == 0


def test_plan_dll():
    k = np.arange(27, dtype=np.float32).reshape(9, 3)
    ids = np.array([2, 0, 3], np.int32)
    a, b = ops.KvGatherPlan(2, ahead=1, workers=2).run(k, -k, ids)
    np.testing.assert_array_equal(a, k[[4, 5, 0, 1, 6, 7, 8]])
    np.testing.assert_array_equal(b, -a)
    if sys.platform == "win32":
        for lib in (rt.load_rcb(), ops._library()):
            assert Path(lib._name).suffix == ".dll" and Path(lib._name).is_file()


@pytest.mark.parametrize("case", numcheck.cases(), ids=lambda case: case.name)
def test_cpu_numcheck_oracles(case):
    # The public SME2 adapter requires streaming mode. Exercise the native
    # CPU operations against the same oracles on x86 and non-streaming ARM.
    runner = CpuSmeRunner(workers=1)
    assert runner.ext is not None
    inputs, _ = case.make_inputs(30017, {}, ALL_LANES)
    reference = case.make_reference()(inputs)
    with runner.open_episode() as episode:
        actual = numcheck._native(runner, case.name.removeprefix("cpu_sme_"), inputs)
        for key, expected in reference.items():
            if expected.dtype.kind == "f":
                np.testing.assert_allclose(actual[key], expected, rtol=1e-5, atol=1e-6)
            else:
                np.testing.assert_array_equal(actual[key], expected)
    assert episode.receipt.verified_zero


@pytest.mark.parametrize("win", [cpu._winbuild, rt._winbuild])
def test_compiler_priority(win, monkeypatch, tmp_path):
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    for key in ("SELKIE_CXX", "CXX"):
        monkeypatch.delenv(key, raising=False)
    installed = {"g++"}
    monkeypatch.setattr(win.shutil, "which", lambda name: str(tmp_path / name) if name in installed else None)
    for name, env in (("g++", None), (str(tmp_path / "LLVM/bin/clang++.exe"), None),
                      ("clang++", None), ("custom", "CXX"), ("preferred", "SELKIE_CXX")):
        installed.add(name)
        if env:
            monkeypatch.setenv(env, name)
        assert Path(win.compiler()) == tmp_path / name


@pytest.mark.parametrize("win", [cpu._winbuild, rt._winbuild])
def test_windows_cache_validation(win, tmp_path, monkeypatch):
    dest = tmp_path / "cache" / "entry"
    names = ("extension.pyd", "cpu58_probe.exe")
    assert not win.validate_cache(dest, names)
    dest.mkdir(parents=True)
    library, probe = (dest / name for name in names)
    library.write_bytes(b"library")
    assert not win.validate_cache(dest, names)
    probe.touch()
    assert not win.validate_cache(dest, names)
    probe.unlink()
    probe.mkdir()
    with pytest.raises(PermissionError):
        win.validate_cache(dest, names)
    probe.rmdir()
    probe.write_bytes(b"probe")
    assert win.validate_cache(dest, names)
    original = Path.lstat
    for unsafe in (dest.parent, dest, library, probe):
        def lstat(path):
            info = original(path)
            if path == unsafe:
                return SimpleNamespace(st_mode=info.st_mode, st_size=info.st_size,
                                       st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
            return info

        monkeypatch.setattr(Path, "lstat", lstat)
        with pytest.raises(PermissionError):
            win.validate_cache(dest, names)


@pytest.mark.parametrize("win", [cpu._winbuild, rt._winbuild])
def test_publish_recovers_incomplete_cache_and_preserves_winner(win, tmp_path, monkeypatch):
    source = tmp_path / "build.dll"
    source.write_bytes(b"new")
    dest = tmp_path / "entry"
    dest.mkdir()
    winner = dest / source.name
    winner.touch()
    original = Path.lstat

    def lstat(path):
        info = original(path)
        if path == dest:
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return info

    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", lstat)
        with pytest.raises(PermissionError, match="Unsafe build directory"):
            win.publish(dest, source)
    assert winner.read_bytes() == b""
    win.publish(dest, source)
    assert winner.read_bytes() == b"new"
    assert not list(tmp_path.glob(".stale-*"))
    winner.write_bytes(b"existing")
    win.publish(dest, source)
    assert winner.read_bytes() == b"existing"


@pytest.mark.parametrize("target", ["x86_64-pc-windows-msvc", "x86_64-w64-windows-gnu",
                                    "x86_64-w64-mingw32"])
def test_windows_build_and_cache(monkeypatch, tmp_path, target):
    prefix = tmp_path / "Python install"
    lib = prefix / "libs" / f"python{sys.version_info.major}{sys.version_info.minor}.lib"
    lib.parent.mkdir(parents=True)
    lib.touch()
    suffix = ".cp312-win_amd64.pyd"
    compiler = tmp_path / ("g++.exe" if "mingw32" in target else "clang++.exe")
    compiler.touch()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "base_prefix", str(prefix))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("SELKIE_REQUIRE_SHM_CACHE", raising=False)
    monkeypatch.setattr(cpu.sysconfig, "get_config_var", lambda k: suffix if k == "EXT_SUFFIX" else None)
    monkeypatch.setattr(cpu.sysconfig, "get_path", lambda k: str(prefix / "include"))
    monkeypatch.setattr(cpu.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(cpu.shutil, "which", lambda name: str(compiler))
    monkeypatch.setattr(subprocess, "check_output",
                        lambda cmd, **kw: target if "-dumpmachine" in cmd else b"test compiler")
    monkeypatch.setattr(ct, "CDLL", lambda path: Mock(_name=path))
    monkeypatch.setattr(cpu.importlib.util, "spec_from_file_location",
                        lambda name, path: SimpleNamespace(loader=Mock(), path=path))
    monkeypatch.setattr(cpu.importlib.util, "module_from_spec", lambda spec: SimpleNamespace(__file__=spec.path))
    calls = []

    def compile_command(cmd, **kwargs):
        calls.append(list(map(str, cmd)))
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"built")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", compile_command)
    monkeypatch.setattr(ops, "_cached", None)
    assert cpu._exec_build_root() is rt._build_root() is None
    for _ in range(2):
        ext, _ = cpu._build(True, cpu._digest(True))
        tracked = rt._build.__wrapped__("tracked", rt._digest(), os.getpid())
        rcb = rt._load_rcb.__wrapped__(rt._rcb_digest(), os.getpid())
        monkeypatch.setattr(ops, "_cached", None)
        plans = ops._library()
        for path in (ext.__file__, tracked.__file__, Path(rcb._name), Path(plans._name)):
            assert path.read_bytes() == b"built"
            assert path.parent.parent == tmp_path / "selkie/cache/ext"
            assert len(path.parent.name) == 64
        assert ext.__file__.name == "_selkie_cpu_sme" + suffix
        assert tracked.__file__.name == "_selkie_rt" + suffix
        assert Path(rcb._name).name == "rt_rcb.dll" and Path(plans._name).name == "plans.dll"
    links = [cmd for cmd in calls if "-c" not in cmd]
    assert len(links) == 5  # Four libraries and one persistent probe, each linked once.
    for cmd in calls:
        assert not {"-pthread", "-fPIC", "-no-pie", "-Wl,-Bsymbolic-functions", os.devnull} & set(cmd)
        if cmd in links:
            assert ("-static" in cmd) == ("msvc" not in target)
        if cmd[-1].endswith(".pyd"):
            assert str(lib) in cmd
    exe = ext.__file__.with_name("cpu58_probe.exe")
    assert exe.is_file()
    cpu_link = next(cmd for cmd in links if cmd[-1].endswith(ext.__file__.name))
    assert f'-DCPU58_EXE="{exe.as_posix()}"' in cpu_link
    assert "-DSELKIE_AMX" in cpu_link and "-DSELKIE_X86" in cpu_link
    assert any(cmd[-1].endswith("probe.o") for cmd in calls)
    assert all(not Path(cmd[-1]).exists() for cmd in calls)


def test_windows_memory_and_counters(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(counter_capture, "fcntl", None)
    result, sample = counter_capture.measure_with_perf(lambda: 13)
    assert result == 13 and not sample["available"] and sample["d_cycles"] is None
    with pytest.raises(RuntimeError, match="unavailable on Windows"):
        counter_capture.capture_xctrace_cpu_counters(["unused"])
    assert probe_driver.cpu_limit() >= 1 and probe_driver.memory_limit(123) == 123

    def memory(ptr):
        assert ptr._obj.length == 64
        ptr._obj.total = 32 << 30
        return 1

    def cache(relation, buf, size):
        assert relation == 2
        data = b"".join(struct.pack("<IIBBHII12x", 2, 32, level, 8, 64, capacity, kind)
                        for level, capacity, kind in ((1, 16384, 1), (1, 49152, 2), (2, 2 << 20, 0)))
        size._obj.value = len(data)
        if buf is not None:
            buf.raw = data
        return int(buf is not None)

    kernel = SimpleNamespace(GlobalMemoryStatusEx=memory, GetLogicalProcessorInformationEx=cache)
    monkeypatch.setattr(ct, "WinDLL", lambda *a, **kw: kernel, raising=False)
    assert probe_driver.physical_memory() == 32 << 30
    assert probe_driver.cache_geometry() == {1: 49152, 2: 2 << 20}


def test_llp64_ctypes_audit():
    assert [ct.sizeof(t) for t in (ops.CpuView, ops.CpuCall, ops.CpuHost, ops.PlanHeader58)] == [56, 104, 40, 256]
    assert ops.CpuHost.parallel.offset == 32 and ops.CpuView.dim.offset == 24
    for root in (cpu._ROOT, rt._HERE):
        for source in root.rglob("*.py"):
            tree = ast.parse(source.read_bytes())
            for node in ast.walk(tree):
                name = (node.attr if isinstance(node, ast.Attribute) else
                        node.name if isinstance(node, ast.alias) else None)
                if name not in {"c_long", "c_ulong"}:
                    continue
                assert source.name == "counter_capture.py"
                fn = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "_perf_event_open")
                assert fn.lineno < node.lineno <= fn.end_lineno
                assert any(isinstance(s, ast.If) and s.lineno < node.lineno and
                           "sys.platform != 'linux'" in ast.unparse(s.test) and
                           isinstance(s.body[0], ast.Raise) for s in fn.body)
