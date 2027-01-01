"""CPU build matrix, temporary artifacts and streaming-state inspection."""
import ast
import os
from pathlib import Path
import stat
import struct
import subprocess

import pytest

from selkie.backends.cpu_sme import build_ext as build


@pytest.mark.parametrize("system,machine,arch,baseline,mode", [
    ("darwin", "arm64", "arm", None, "NEON"),
    ("linux", "aarch64", "arm", "-march=armv8-a", "PORTABLE"),
    ("linux", "x86_64", "x86", "-march=x86-64", "PORTABLE"),
    ("linux", "ppc64le", None, None, "PORTABLE"),
])
def test_matrix(monkeypatch, system, machine, arch, baseline, mode):
    monkeypatch.setattr(build.sys, "platform", system)
    monkeypatch.setattr(build.platform, "machine", lambda: machine)
    compiler, flags, family, define = build._matrix()
    assert compiler == (("xcrun", "clang++") if system == "darwin" else ("c++",))
    assert family == arch and define == "-DSELKIE_" + mode
    assert build._matrix(False)[3] == "-DSELKIE_PORTABLE"
    assert [f for f in flags if f.startswith("-march=")] == ([baseline] if baseline else [])
    assert "-ffp-contract=off" in flags and "-fno-fast-math" in flags
    assert not {"-march=native", "-ffast-math", "-flto"} & set(flags)


def test_noexec_fallback(monkeypatch):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        monkeypatch.setattr(build, "_build_root", lambda: root)

        def denied(*args, **kwargs):
            raise PermissionError

        monkeypatch.setattr(build.subprocess, "run", denied)
        assert build._exec_build_root() is None
        assert not list(root.iterdir())


def test_probe_lifetime_and_records():
    with build.build_probe_exe() as path:
        assert os.access(path, os.X_OK)
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        raw = subprocess.check_output([path, "--all"], timeout=12)
        assert len(raw) % 80 == 0
        ids = set()
        for record in struct.iter_unpack("=IIiIIIIiQQdddQ", raw):
            magic, version, status, leaf, passed = record[:5]
            assert (magic, version) == (0x43353850, 1)
            assert leaf not in ids and leaf <= 31
            ids.add(leaf)
            assert status == 0 if passed else status in (-3, -11)
            if leaf < 30:
                assert record[8:10] == ((1 << leaf, 0) if passed else (0, 1 << leaf))
        if 0 in ids:
            r, w = os.pipe()
            try:
                subprocess.run([path, "--leaf", "NEON", "--fd", str(w)], pass_fds=[w],
                               timeout=5, check=True)
                assert len(os.read(r, 81)) == 80
            finally:
                os.close(r)
                os.close(w)
    assert not path.parent.exists()


def _asm(*ops, name="leaf"):
    return f"<{name}>:\n" + "".join(f" {4*i:x}: {op}\n" for i, op in enumerate(ops))


def _check(*ops, **kwargs):
    return build._inspect_sme(_asm(*ops), required=("leaf",), **kwargs)


_LUT = ("smstart sm", "smstart za", "ldr zt0, [x0]", "luti2 {z0.b-z3.b}, zt0, z4[0]",
        "luti4 {z0.b,z1.b}, zt0, z4[0]", "zero { zt0 }", "zero {za}", "smstop za",
        "smstop sm", "ret")


def test_luti_and_bracket():
    result = _check(*_LUT)
    assert result["checked"] and result["passed"]
    assert all(result[key] == 1 for key in ("luti2", "luti4", "ldr_zt0", "zero_zt0"))
    assert _check(*_LUT[:5], "smstop sm", "fadd s0, s1, s2", "smstart sm", *_LUT[5:])["passed"]
    assert not _check(*_LUT[:5], *_LUT[6:])["passed"]
    assert not _check(*_LUT[:5], "cbz w0, 0x1c", *_LUT[5:])["passed"]
    assert not _check(*_LUT[:3], "ret")["passed"]
    assert not _check("smstart", "zero {zt0}", "cbz w0, 0x14", "ldr zt0, [x0]",
                      "b 0x8", "smstop", "ret")["passed"]


@pytest.mark.parametrize("mode", ["sm", "za"])
@pytest.mark.parametrize("op", _LUT[2:6])
def test_zt0_requires_both_modes(mode, op):
    assert not _check("smstart " + mode, op, "smstart", "zero {zt0}", "smstop", "ret")["passed"]


@pytest.mark.parametrize("op", ["fcmp s0, s1", "fadd d31, d2, d3", "fmul h2, h1, h3",
                                "fcsel s3, s1, s2, ne", "fcvt s0, d0", "fcvtzs w2, s3",
                                "fmov x0, d2", "scvtf h5, w4"])
def test_diagnostic_scalar_exception(op):
    diag = "c58_sme_diag_sfp_in_sm"
    ops = ("smstart sm", op, "smstop sm", "ret")
    assert not _check(*ops, allow_diag_scalar_fp=True)["passed"]
    asm = _asm(*ops, name="_" + diag)
    assert not build._inspect_sme(asm, required=(diag,))["passed"]
    result = build._inspect_sme(asm, required=(diag,), allow_diag_scalar_fp=True)
    assert result["passed"] and result["scalar_fp_in_sm"] == 1
    assert _check("smstart", "fadd z0.s, p0/m, z0.s, z1.s", "smstop", "ret")["passed"]


@pytest.mark.parametrize("op", ["msr SVCR, x0", "msr s3_3_c4_c2_2, x0", "br x12", "blr x0",
                                "braa x0, x1", "smstart foo", "smstop foo", "<unknown>"])
def test_bad_control(op):
    assert not _check(op, "ret")["passed"]


def test_untrusted_call_relocation():
    from selkie.tests.test_cpu_sme import _SME_GEMM, _SME_ZERO

    asm = _SME_ZERO.replace("   8: smstart", "   4: ARM64_RELOC_BRANCH26 ___arm_tpidr2_save\n   8: smstart")
    assert build._inspect_sme(asm + _SME_GEMM)["passed"]
    assert not build._inspect_sme(asm.replace("___arm_tpidr2_save", "_other") + _SME_GEMM)["passed"]


def test_inspection_failure_is_fatal(monkeypatch):
    attempts = []

    def fail(neon, digest):
        attempts.append(neon)
        raise build._InspectionError("unsafe")

    monkeypatch.setattr(build, "_build", fail)
    with pytest.raises(RuntimeError, match="unsafe"):
        build._extension(True, "test_failure", os.getpid())
    assert attempts == [True]


def test_import_isolation():
    forbidden = {"torch", "mlx", "jax", "jaxlib", "metal", "coreml", "coremltools"}
    for filename in ("build_ext.py", "numcheck.py", "verify58.py"):
        for node in ast.walk(ast.parse((build._ROOT / filename).read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            assert not {name.split(".")[0].lower() for name in names} & forbidden


@pytest.mark.parametrize("op", [
    "ptrue p0.b", "ldr z0, [x0]", "pfalse p1.b", "whilelo p0.b, x0, x1", "addvl x0, x0, #1"
])
def test_nonstreaming_scalable_rejected(op):
    assert not _check(op, "ret")["passed"]


@pytest.mark.parametrize("op", ["ldr d2, [x0]", "stp d8, d9, [sp]", "mov d0, v1.d[1]"])
def test_streaming_scalar_and_advsimd_rejected(op):
    assert not _check("smstart sm", op, "smstop sm", "ret")["passed"]


def test_probe_required_op_coverage():
    # Empty stubs returning immediately must fail probe-object inspection.
    stubs = "".join(_asm("ret", name=s) for s in build._PROBE_SME)
    assert not build._inspect_sme(stubs, required=build._PROBE_SME,
                                  allow_diag_scalar_fp=True)["passed"]
    # Real probe file missing zero {zt0} from c58_sme_probe_sme2 must fail.
    sme2_no_zt0 = _asm("smstart sm", "smstart za", "zero {za}", "smstop za", "smstop sm", "ret",
                       name="c58_sme_probe_sme2")
    assert not build._inspect_sme(sme2_no_zt0, required=build._PROBE_SME,
                                  allow_diag_scalar_fp=True)["passed"]
