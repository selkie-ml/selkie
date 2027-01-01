"""Build on demand. Windows retains the loaded binary and matching probe."""
from contextlib import contextmanager, nullcontext
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.util
import mmap
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading
import weakref

if __package__:
    from . import _winbuild
elif sys.platform == "win32":
    # Also support running this build script directly outside the package.
    _spec = importlib.util.spec_from_file_location("_winbuild", Path(__file__).with_name("_winbuild.py"))
    _winbuild = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_winbuild)


_ROOT = Path(__file__).resolve().parent
_NAME = "_selkie_cpu_sme"
_BUILD_LOCK = threading.Lock()


def _after_fork():
    # The parent thread that owns the build lock may no longer exist.
    global _BUILD_LOCK
    _BUILD_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


_FLAGS = ("-std=c++20", "-O3", "-DNDEBUG", "-fno-fast-math", "-fPIC", "-pthread",
          "-Wall", "-Wextra", "-Werror")
_SME_ARCH = "-march=armv9.2-a+nosve+sme2+sme-f16f16+sme-b16b16"
_PROBE = """
#include <arm_sme.h>
__arm_locally_streaming __arm_new("za")
void probe(float* out) {
    auto pg = svptrue_b32();
    svzero_za();
    svmopa_za32_f32_m(0, pg, pg, svdup_f32(1), svdup_f32(1));
    svst1_hor_za32(0, 0, pg, out);
    svzero_za();
}
"""


def _build_root():
    if sys.platform in ("darwin", "win32"):
        return None  # per-user system temporary directory
    shm = Path("/dev/shm")
    if shm.is_dir():
        st_noexec = getattr(os, "ST_NOEXEC", 0x8)
        try:
            if not (os.statvfs(shm).f_flag & st_noexec):
                root = shm / ".selkie_cache"
                root.mkdir(mode=0o700, exist_ok=True)
                info = root.lstat()
                if (stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
                        and stat.S_IMODE(info.st_mode) == 0o700):
                    return root
        except OSError:
            pass
    return None  # fallback when /dev/shm is absent or mounted noexec


def _exec_build_root():
    root = _build_root()
    if root is not None:
        try:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                check = Path(tmp, "check")
                check.write_text("#!/bin/sh\nexit 0\n")
                check.chmod(0o700)
                with check.open("rb") as stream, mmap.mmap(
                        stream.fileno(), 0, flags=mmap.MAP_PRIVATE,
                        prot=mmap.PROT_READ | mmap.PROT_EXEC):
                    pass
                subprocess.run([check], check=True, timeout=3)
            return root
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def _has_sme2():
    if sys.platform == "win32":
        return False
    # Darwin may deny the sysctl command-line tool. Query just this bit via libc.
    value = ct.c_int()
    size = ct.c_size_t(ct.sizeof(value))
    rc = _sysctlbyname(b"hw.optional.arm.FEAT_SME2", ct.byref(value), ct.byref(size), None, 0)
    return rc == 0 and size.value == ct.sizeof(value) and value.value == 1


def _sysctlbyname(*args):
    fn = ct.CDLL(None).sysctlbyname
    fn.argtypes = [ct.c_char_p, ct.c_void_p, ct.POINTER(ct.c_size_t), ct.c_void_p, ct.c_size_t]
    fn.restype = ct.c_int
    return fn(*args)


def _sme_functions(assembly):
    # llvm-objdump --no-show-raw-insn. A symbol in a branch operand is
    # an annotation, not the beginning of a new function.
    functions = []
    for line in assembly.lower().splitlines():
        header = re.fullmatch(r"\s*(?:[0-9a-f]+\s+)?<(.+)>:\s*", line)
        if header:
            # Mach-O's local section label can alias the first global symbol.
            if re.fullmatch(r"ltmp\d+", header[1]) and functions and not functions[-1][1]:
                continue
            code = []
            functions.append((header[1], code))
            continue
        ins = re.match(r"\s*([0-9a-f]+):\s+(\S+)\s*(.*)", line)
        if ins and functions:
            args = re.split(r"//|;", ins[3], 1)[0].strip()
            # Unresolved BL instructions point back to their own PC. Only the
            # compiler's SME prologue helpers may have this relocation.
            if ins[2] in ("arm64_reloc_branch26", "r_aarch64_call26"):
                if (code and code[-1][:2] == (int(ins[1], 16), "bl")
                        and args.lstrip("_") in ("arm_get_current_vg", "arm_tpidr2_save")):
                    continue
            code.append((int(ins[1], 16), ins[2], args))
    return functions


_RETURNS = {"ret", "retaa", "retab"}
_PRODUCTS = {"bfmopa", "fmopa", "smopa"}
_ZA_OPERAND = re.compile(r"\bza(?:\d+[hv]?)?\b")


def _sme_blocks(code):
    """Split at branch destinations and after each transfer of control."""
    addresses = {pc: i for i, (pc, _, _) in enumerate(code)}
    leaders = {0, len(code)}
    edges = {}
    for i, (_, op, args) in enumerate(code):
        if op in _RETURNS:
            edges[i] = ()
        elif op in ("b", "bl", "cbz", "cbnz", "tbz", "tbnz") or op.startswith(("b.", "bc.")):
            # The target is the last operand, after any register and bit index.
            match = re.match(r"\s*(?:0x)?([0-9a-f]+)\b", args.rsplit(",", 1)[-1])
            target = addresses.get(int(match[1], 16)) if match else None
            # An external call can have an unresolved relocation. It returns
            # with the caller's mode preserved. Also follow any local target.
            edges[i] = () if op == "b" else (i + 1,)
            if target is not None or op != "bl":
                edges[i] += (target,)
            if target is not None:
                leaders.add(target)
        elif op in ("br", "blr", "braa", "brab", "braaz", "brabz",
                    "blraa", "blrab", "blraaz", "blrabz"):
            edges[i] = (None,)  # No indirect control transfers in this TU.
        else:
            continue
        leaders.add(i + 1)
    starts = sorted(leaders)
    return {start: (code[start:end], edges.get(end - 1, (end,)))
            for start, end in zip(starts, starts[1:])}


_SCALAR_REG = re.compile(r"\b[hsd](?:[12]?\d|3[01])\b")
_SCALABLE_REG = re.compile(r"\b[zp](?:[12]?\d|3[01])\b")
_ADVSIMD_REG = re.compile(r"\bv(?:[12]?\d|3[01])\.(?:[248]?[bhsd]|16b|1q)\b")
_SCALABLE_OPS = {"ptrue", "pfalse", "ptest", "whilelo", "whilelt", "rdvl", "addvl",
                 "incb", "inch", "incw", "incd", "decb", "dech", "decw", "decd"}
_SME_OPS = set("""
    add adds addvl adr adrp and ands asr b bfi bfxil bic bl bti cbnz cbz ccmp ccmn
    cinc cinv cneg cmp cmn cmpeq cmpge cmpgt cmphi cmphs cmplo cmplt cmpne cntb cntd
    cnth cntw csel cset csetm csinc csinv csneg decb dech decw decd dup eor extr
    incb inch incw incd index ld1b ld1h ld1w ld1d ldp ldr ldrb ldrh ldrsw ldur
    ldurb ldurh ldursw lsl lsr luti2 luti4 madd mneg mov mova movk movn movz mrs msr
    msub mul mvn neg nop orn orr paciasp pacibsp autiasp autibsp pfalse ptrue ptest
    rdsvl rdvl ror sbfx sdiv sel smaddl smstart smstop smull st1b st1h st1w st1d
    stp str strb strh stur sturb sturh sub subs sxtb sxth sxtw tbnz tbz tst ubfiz ubfx
    udiv umaddl umull umulh uunpkhi uunpklo uxtb uxth uxtw whilelo whilelt zero zip1 zip2
    frintn frintm fmaxnm fminnm movprfx fmad fmsb fscale uzp1 uzp2 rev rbit clz
    fadd fsub fmul fdiv fdivr fmadd fmsub fnmadd fnmsub fcmp fcmpe fcmge fcsel fcvt fcvtzs fcvtzu
    scvtf ucvtf fabs fneg fsqrt fmin fmax fmov fmla fmls prfm prfum sli
""".split()) | _PRODUCTS | _RETURNS
_PROBE_REQUIRED_OPS = {
    "c58_sme_svl_bytes": frozenset(("rdsvl",)),
    "c58_sme_probe_base": frozenset(("smstart", "smstop", "zero_za", "rdsvl")),
    "c58_sme_probe_sme2": frozenset(("smstart", "smstop", "zero_za", "zero_zt0")),
    "c58_sme_probe_bfmopa": frozenset(("smstart", "smstop", "zero_za", "bfmopa")),
    "c58_sme_probe_fmopa": frozenset(("smstart", "smstop", "zero_za", "fmopa")),
    "c58_sme_probe_smopa": frozenset(("smstart", "smstop", "zero_za", "smopa")),
    "c58_sme_probe_b16b16": frozenset(("smstart", "smstop", "zero_za", "bfmopa")),
    "c58_sme_probe_f16f16": frozenset(("smstart", "smstop", "zero_za", "fmopa")),
    "c58_sme_probe_luti2": frozenset(("smstart", "smstop", "ldr_zt0", "luti2", "zero_zt0", "zero_za")),
    "c58_sme_probe_luti4": frozenset(("smstart", "smstop", "ldr_zt0", "luti4", "zero_zt0", "zero_za")),
    "c58_sme_bench_pair": frozenset(("smstart", "smstop")),
    "c58_sme_bench_zero": frozenset(("smstart", "smstop", "zero_za")),
    "c58_sme_diag_sfp_in_sm": frozenset(("smstart", "smstop", "scalar_fp_in_sm")),
    "c58_sme_diag_sfp_outside": frozenset(("fadd",)),
}


_B_SME = {
    "c58_sme_micro": {"smstart", "smstop", "zero_za", "bfmopa", "smopa"},
    **{f"c58_luti{bits}": {"smstart", "smstop", "zero_za", "ldr_zt0", "zero_zt0", f"luti{bits}"}
       for bits in (2, 4)},
}


def _inspect_sme(assembly, *, required=None, allow_diag_scalar_fp=False):
    """Propagate all reachable streaming and ZA states, including loop backedges."""
    check_probe_ops = required is not None and set(required) == set(_PROBE_SME)
    required = set(("sme_zero", "sme_gemm") if required is None else required)
    counts = dict.fromkeys(("smstart", "smstop", "zero_za", "bfmopa", "fmopa", "smopa",
                            "nonstreaming_cntd_cntw", "streaming_ret", "luti2", "luti4",
                            "ldr_zt0", "zero_zt0", "scalar_fp_in_sm"), 0)
    functions = _sme_functions(assembly)
    passed = bool(functions)
    for symbol, code in functions:
        # C and Itanium C++ symbols, including the Mach-O leading underscore.
        match = re.fullmatch(r"_*(?:z8)?(sme_zero|sme_gemm)(?:pvii|\(.*\))?", symbol)
        kernel = match[1] if match else None
        name = kernel or symbol.removeprefix("_")
        if name in _B_SME:
            kernel = name
        required.discard(name)
        blocks = _sme_blocks(code)
        # Kernels must explicitly zero ZA even on empty paths. Helpers only
        # acquire that obligation when they write ZA, never on a read alone.
        lut_kernel = name in ("c58_luti2", "c58_luti4")
        pending = [(0, False, False, bool(kernel), lut_kernel)]
        seen, sites, seen_ops = set(), set(), set()
        returned = False
        while pending:
            state = pending.pop()
            if state in seen:
                continue
            seen.add(state)
            start, streaming, za, needs_clear, zt0_dirty = state
            if start not in blocks:
                passed = False  # Empty body, missing target or fallthrough.
                continue
            instructions, successors = blocks[start]
            for pc, op, args in instructions:
                seen_ops.add(op)
                if op not in _SME_OPS and not re.fullmatch(
                        r"bc?\.(?:eq|ne|hs|cs|lo|cc|mi|pl|vs|vc|hi|ls|ge|lt|gt|le)", op):
                    passed = False
                if op == "bl" and (za or not kernel or not re.match(
                        rf"(?:0x)?0*{pc:x}\b", args)):
                    passed = False
                if not streaming and (op in _SCALABLE_OPS or _SCALABLE_REG.search(args)):
                    passed = False  # No non-streaming SVE scalable ops/registers.
                if streaming and (_SCALAR_REG.search(args) or _ADVSIMD_REG.search(args)):
                    sites.add((pc, "scalar_fp_in_sm"))
                    if not (allow_diag_scalar_fp and name == "c58_sme_diag_sfp_in_sm"):
                        passed = False
                if op == "msr" and args.startswith(("svcr", "s3_3_c4_c2_2")):
                    passed = False  # No direct writes to streaming-mode control.
                elif op in ("smstart", "smstop") and args not in ("", "sm", "za"):
                    passed = False
                elif op == "smstart":
                    if (args != "za" and streaming) or (args != "sm" and za):
                        passed = False
                    if args != "za":
                        sites.add((pc, op))
                        streaming = True
                    if args != "sm":
                        za = True
                        if kernel:
                            needs_clear = True
                        if lut_kernel:
                            zt0_dirty = True
                elif op == "smstop":
                    if (args != "za" and not streaming) or (args != "sm" and not za):
                        passed = False
                    if args != "sm" and (needs_clear or zt0_dirty):
                        passed = False
                    if args != "za":
                        sites.add((pc, op))
                        streaming = False
                    if args != "sm":
                        za = False
                elif op in ("luti2", "luti4") or re.search(r"\bzt0\b", args):
                    if not (streaming and za):
                        passed = False
                    if op == "ldr" and re.match(r"zt0\s*,", args):
                        sites.add((pc, "ldr_zt0"))
                        zt0_dirty = True
                    elif op == "zero" and re.fullmatch(r"\{\s*zt0\s*\}", args):
                        sites.add((pc, "zero_zt0"))
                        zt0_dirty = False
                    elif op in ("luti2", "luti4") and re.search(r"\bzt0\b", args):
                        sites.add((pc, op))
                    else:
                        passed = False
                elif op == "zero" and re.fullmatch(r"\{\s*za\s*\}", args):
                    if streaming and za:
                        sites.add((pc, "zero_za"))
                        needs_clear = False
                    else:
                        passed = False
                elif op in _PRODUCTS or _ZA_OPERAND.search(args):
                    # Both modes are required even for a read-only ZA source.
                    if op in _PRODUCTS:
                        sites.add((pc, op))
                    if not streaming or not za:
                        passed = False
                    # Stores and moves out of ZA preserve a previous clear.
                    if op in _PRODUCTS or (not op.startswith("st")
                                           and re.match(r"\{?\s*za", args)):
                        needs_clear = True
                elif op in ("cntd", "cntw") and not streaming:
                    sites.add((pc, "nonstreaming_cntd_cntw"))
                elif op in _RETURNS:
                    returned = True
                    if streaming:
                        sites.add((pc, "streaming_ret"))
                    # Every function must return with both modes disabled.
                    if za or needs_clear or zt0_dirty:
                        passed = False
            pending.extend((s, streaming, za, needs_clear, zt0_dirty) for s in successors)
        site_ops = {op for _, op in sites}
        for _, op in sites:
            counts[op] += 1
        if not returned:
            passed = False
        if kernel == "sme_gemm" and not _PRODUCTS <= site_ops:
            passed = False
        if name in _B_SME and not _B_SME[name] <= site_ops:
            passed = False
        if check_probe_ops and name in _PROBE_REQUIRED_OPS:
            if not _PROBE_REQUIRED_OPS[name] <= (site_ops | seen_ops):
                passed = False
    passed = (passed and not required and not counts["nonstreaming_cntd_cntw"]
              and not counts["streaming_ret"])
    return dict(counts, checked=True, passed=passed)


_PROBE_SME = tuple("c58_sme_" + suffix for suffix in (
    "svl_bytes", "probe_base", "probe_sme2", "probe_bfmopa", "probe_fmopa", "probe_smopa",
    "probe_b16b16", "probe_f16f16", "probe_luti2", "probe_luti4", "bench_pair", "bench_zero",
    "diag_sfp_in_sm", "diag_sfp_outside"))
_ARM_FEATURES = ("NEON", "DOT", "I8MM", "ARM_BF16", "ARM_FP16")
_X86_FEATURES = ("AVX2", "FMA", "F16C", "AVX512F", "AVX512BW", "AVX512VL", "AVX512DQ",
                 "AVX512FP16", "VNNI", "X86_BF16", "VBMI", "AMX_TILE", "AMX_INT8", "AMX_BF16")
_INSPECTION_POLICY = 4
_SOURCES = ("build_ext.py", "hot_pool.h", "wipe.h", "cpu58_win.h", "ext.cpp", "portable_kernels.cpp",
            "../selkie_rt/rt_engine_vtable.h", "neon_moe_kernels.cpp", "sme2_kernels.cpp",
            "cpu58_core.h", "cpu58_lut.h", "cpu58_lut.cpp", "cpu58_ragged.cpp", "cpu58_ops.cpp",
            "cpu58_ordered_arm.cpp", "cpu58_ordered_x86.cpp", "cpu58_arm_dot.cpp",
            "cpu58_x86_dot.cpp", "cpu58_amx.cpp", "cpu58_sme_micro.cpp", "cpu58_sme_lut.S",
            "cpu58_abi.h", "cpu58_internal.h", "cpu58_profile.cpp", "cpu58_pick.cpp",
            "cpu58_probe.cpp", "cpu58_probe_arm.cpp", "cpu58_probe_sme.S", "cpu58_probe_x86.cpp",
            "cpu58_plans.h", "cpu58_plans.cpp", "cpu58_sparse.cpp", "cpu58_kv.cpp",
            "cpu58_dfa.cpp", "cpu58_dict.cpp", "w69b_stream.h", "w69b_stream.cpp")


def _matrix(neon=True):
    darwin = sys.platform == "darwin"
    machine = platform.machine().lower()
    compiler = ("xcrun", "clang++") if darwin else ("c++",)
    flags = (*_FLAGS, "-ffp-contract=off")
    if darwin:
        flags += ("-D__STDC_WANT_LIB_EXT1__=1",)
    if sys.platform == "win32":
        compiler = (_winbuild.compiler(),)
        flags = tuple(f for f in flags if f not in ("-pthread", "-fPIC"))
        flags += ("-D_CRT_SECURE_NO_WARNINGS", "-DNOMINMAX", "-DWIN32_LEAN_AND_MEAN")
    arch = None
    if machine in ("arm64", "aarch64"):
        arch = "arm"
        if not darwin:
            flags += ("-march=armv8-a",)
    elif machine in ("x86_64", "amd64"):
        arch = "x86"
        flags += ("-march=x86-64",)
    native = neon and darwin and arch == "arm"
    return compiler, flags, arch, "-DSELKIE_NEON" if native else "-DSELKIE_PORTABLE"


def _objdump():
    if sys.platform == "darwin":
        if subprocess.run(["xcrun", "--find", "llvm-objdump"], capture_output=True,
                          timeout=10).returncode == 0:
            return ("xcrun", "llvm-objdump")
    else:
        for name in ("llvm-objdump", *(f"llvm-objdump-{i}" for i in range(25, 15, -1))):
            path = shutil.which(name)
            if path:
                return (path,)
    return ()


def _run(args, tmp, *, probe=False, source=None):
    result = subprocess.run(args, cwd=tmp, capture_output=True, text=True,
                            input=source, timeout=15 if probe else 120,
                            env=dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp))
    if result.returncode and not probe:
        raise RuntimeError(f"CPU extension build failed\n{result.stderr[-8000:]}")
    return result


class _InspectionError(RuntimeError):
    pass


def _inspect_object(tool, obj, tmp, *, diagnostic=False):
    aliases = ["--show-all-symbols"] if sys.platform == "darwin" else []
    try:
        result = _run([*tool, "--disassemble", "--reloc", "--no-show-raw-insn", *aliases,
                       "--mattr=+sme2,+sme-f16f16,+sme-b16b16", obj], tmp)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise _InspectionError(f"Cannot inspect {obj.name}") from exc
    required = {"cpu58_sme_micro": ("c58_sme_micro",),
                "cpu58_sme_lut": ("c58_luti2", "c58_luti4")}.get(obj.stem)
    check = _inspect_sme(result.stdout, required=_PROBE_SME if diagnostic else required,
                         allow_diag_scalar_fp=diagnostic)
    if not check["passed"]:
        raise _InspectionError(f"Unsafe or unrecognized SME object {obj.name} {check}")
    return check


@lru_cache(maxsize=4)
def _features(common, arch, digest):
    # Compile the actual target-attributed leaf, down to machine code. Probe
    # AMX products with the TILE declarations they use.
    features = _ARM_FEATURES if arch == "arm" else _X86_FEATURES
    src = _ROOT / f"cpu58_probe_{arch}.cpp"
    result = []
    with tempfile.TemporaryDirectory(dir=_exec_build_root()) as tmp:
        for feature in features:
            flag = "-DCPU58_HAS_" + feature
            flags = [flag]
            if feature in ("AMX_INT8", "AMX_BF16"):
                if "-DCPU58_HAS_AMX_TILE" not in result:
                    continue
                flags.append("-DCPU58_HAS_AMX_TILE")
            out = Path(tmp, "probe.o") if sys.platform == "win32" else os.devnull
            if not _run([*common, *flags, "-c", src, "-o", out], tmp, probe=True).returncode:
                result.append(flag)
    return tuple(result)


def _compile_probe(tmp, digest):
    compiler, flags, arch, _ = _matrix()
    common = (*compiler, *flags)
    defs = list(_features(common, arch, digest)) if arch else []
    sources = [_ROOT / "cpu58_probe.cpp"]
    if arch:
        sources.append(_ROOT / f"cpu58_probe_{arch}.cpp")
    check = dict(checked=False, passed=False)
    asm = _ROOT / "cpu58_probe_sme.S"
    if arch == "arm" and asm.is_file() and (tool := _objdump()):
        obj = Path(tmp, "cpu58_probe_sme.o")
        result = _run([*compiler, _SME_ARCH, "-c", asm, "-o", obj], tmp, probe=True)
        if result.returncode and sys.platform == "linux":
            # GNU assemblers require positive extensions before any +no...
            # flags. This hand-written object uses no nonstreaming SVE.
            result = _run([*compiler, _SME_ARCH.replace("+nosve", ""), "-c", asm, "-o", obj],
                          tmp, probe=True)
        if not result.returncode:
            check = _inspect_object(tool, obj, tmp, diagnostic=True)
            defs.append("-DCPU58_HAS_SME2_ASM")
            sources.append(obj)
        else:
            check["reason"] = result.stderr[-1000:]
    profile = Path(tmp, "cpu58_profile.o")
    _run([*common, *defs, "-c", _ROOT / "cpu58_profile.cpp", "-o", profile], tmp)
    win = sys.platform == "win32"
    exe = Path(tmp, "cpu58_probe.exe" if win else "cpu58_probe")
    link = _winbuild.link_flags(compiler[0]) if win else []
    _run([*common, *defs, *sources, profile, *link, "-o", exe], tmp)
    if not win:
        exe.chmod(0o700)
    return exe, check, profile


@lru_cache(maxsize=4)
def _compiler_version(compiler):
    return subprocess.check_output([*compiler, "--version"], timeout=10)


def _digest(neon):
    matrix = _matrix(neon)
    h = hashlib.sha256(_compiler_version(matrix[0]))
    h.update(repr((matrix, _SME_ARCH, sys.platform, platform.machine(), _INSPECTION_POLICY)).encode())
    for name in _SOURCES:
        path = _ROOT / name
        # Older wheel manifests include C++ sources but omit assembler files.
        data = b"" if path.suffix == ".S" and not path.is_file() else path.read_bytes()
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
    return h.hexdigest() if sys.platform == "win32" else h.hexdigest()[:16]


@contextmanager
def build_probe_exe():
    """Provide an isolated, freshly linked helper for the duration of the context."""
    with tempfile.TemporaryDirectory(prefix="selkie_probe_", dir=_exec_build_root()) as tmp:
        if sys.platform != "win32":
            os.chmod(tmp, 0o700)
        exe, _, _ = _compile_probe(tmp, _digest(True))
        yield exe


def _build(neon, digest):
    compiler, flags, arch, mode = _matrix(neon)
    win = sys.platform == "win32"
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if win else ".so")
    include = sysconfig.get_path("include")
    libraries = _winbuild.python_link(compiler[0]) if win else []
    check = dict(checked=False, passed=False)
    if win:
        cache = _winbuild.cache(compiler[0], "cpu_sme", neon, digest, include, libraries)
        cached = cache / (_NAME + suffix)
        if _winbuild.validate_cache(cache, (cached.name, "cpu58_probe.exe")):
            return _import_extension(cached, compiler, check.copy()), check
    # _matrix describes the baseline. Enable optional code only after
    # the corresponding isolated compiler probes have succeeded.
    features = _features((*compiler, *flags), arch, digest) if neon and arch else ()
    if arch == "arm" and "-DCPU58_HAS_NEON" in features:
        mode = "-DSELKIE_NEON"
    elif arch == "x86" and "-DCPU58_HAS_AVX2" in features:
        mode = "-DSELKIE_X86"
    else:
        mode = "-DSELKIE_PORTABLE"
    common = [*compiler, *flags, mode, *features]
    link = ["-shared"]
    if sys.platform == "darwin":
        link.extend(("-undefined", "dynamic_lookup"))
    if win:
        link.extend(_winbuild.link_flags(compiler[0]))
    with tempfile.TemporaryDirectory(prefix=f"selkie_cpu_{digest[:16]}_", dir=_exec_build_root()) as tmp:
        if not win:
            os.chmod(tmp, 0o700)
        exe, probe_check, profile = _compile_probe(tmp, digest)
        probe_path = (cache / exe.name if win else exe).as_posix()
        common.append(f'-DCPU58_EXE="{probe_path}"' if mode != "-DSELKIE_PORTABLE" else "-DCPU58_EXE=nullptr")
        common.append("-DSELKIE_CPU58_PLANS")
        sources = [_ROOT / "ext.cpp", _ROOT / "portable_kernels.cpp", _ROOT / "cpu58_ops.cpp", profile,
                   _ROOT / "cpu58_pick.cpp", _ROOT / "cpu58_lut.cpp", _ROOT / "cpu58_ragged.cpp",
                   _ROOT / "cpu58_plans.cpp", _ROOT / "cpu58_sparse.cpp", _ROOT / "cpu58_kv.cpp",
                   _ROOT / "cpu58_dfa.cpp", _ROOT / "cpu58_dict.cpp", _ROOT / "w69b_stream.cpp"]
        if arch == "x86":
            common.append("-DCPU58_REPORT_ONLY")
            sources.append(_ROOT / "cpu58_probe_x86.cpp")
        if mode == "-DSELKIE_X86":
            sources.extend((_ROOT / "cpu58_ordered_x86.cpp", _ROOT / "cpu58_x86_dot.cpp"))
            if sys.platform in ("linux", "win32") and all("-DCPU58_HAS_" + f in features for f in
                    ("AMX_TILE", "AMX_INT8", "AMX_BF16", "AVX512F", "AVX512BW", "AVX512VL")):
                obj = Path(tmp, "cpu58_amx.o")
                amx = ["-DSELKIE_AMX", "-mamx-tile", "-mamx-bf16", "-mamx-int8",
                       "-mavx512f", "-mavx512bw", "-mavx512vl"]
                if not _run([*common, *amx, "-c", _ROOT / "cpu58_amx.cpp", "-o", obj],
                            tmp, probe=True).returncode:
                    common.append("-DSELKIE_AMX")
                    sources.append(obj)
        if mode == "-DSELKIE_NEON":
            sources.extend((_ROOT / "cpu58_ordered_arm.cpp", _ROOT / "cpu58_arm_dot.cpp"))
            if "-DCPU58_HAS_DOT" in features:
                obj = Path(tmp, "neon_moe_kernels.o")
                _run([*common, "-march=armv8-a+dotprod", "-c", _ROOT / "neon_moe_kernels.cpp", "-o", obj], tmp)
                sources.append(obj)
            if probe_check["passed"] and (tool := _objdump()):
                test = _run([*common, _SME_ARCH, "-x", "c++", "-c", "-", "-o", os.devnull],
                            tmp, probe=True, source=_PROBE)
                if not test.returncode:
                    common.append("-DSELKIE_SME2")
                    ver = _compiler_version(compiler).lower()
                    novec = (["-fno-tree-vectorize", "-fno-tree-slp-vectorize"]
                             if b"gcc" in ver or b"g++" in ver or b"free software foundation" in ver
                             else ["-fno-vectorize", "-fno-slp-vectorize"])
                    obj = Path(tmp, "sme2_kernels.o")
                    # Keep control flow direct and avoid scalar FP moves from
                    # auto-vectorized integer address calculations under SM.
                    _run([*common, _SME_ARCH, "-fno-jump-tables", *novec,
                          "-c", _ROOT / "sme2_kernels.cpp", "-o", obj], tmp)
                    check = _inspect_object(tool, obj, tmp)
                    sources.append(obj)
                    for name in ("cpu58_sme_micro.cpp", "cpu58_sme_lut.S"):
                        obj = Path(tmp, Path(name).stem + ".o")
                        args = common + ["-fno-jump-tables", *novec]
                        _run([*(compiler if name.endswith(".S") else args), _SME_ARCH,
                              "-c", _ROOT / name, "-o", obj], tmp)
                        check[obj.stem] = _inspect_object(tool, obj, tmp)
                        sources.append(obj)
                else:
                    check["reason"] = test.stderr[-1000:]
        output = Path(tmp, _NAME + suffix)
        headers = ["-isystem", include] if win else ["-I" + include]
        _run([*common, *link, *headers, *sources, *libraries, "-o", output], tmp)
        if win:
            _winbuild.publish(cache, exe, output)
            output = cached
        return _import_extension(output, compiler, probe_check), check


def _import_extension(output, compiler, probe_check):
    with _winbuild.dll_search(compiler[0]) if sys.platform == "win32" else nullcontext():
        spec = importlib.util.spec_from_file_location(_NAME, output)
        if spec is None or spec.loader is None:
            raise ImportError(f"No extension loader for {output}")
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        # Acquire a handle while the temporary shared object still has a name.
        ext._cpu58_lib = ct.CDLL(str(output))
        ext._inspect_probe_sme = probe_check
        return ext


@lru_cache(maxsize=2)
def _extension(neon, digest, pid):
    # A child cannot reuse pthreads from the parent process.
    try:
        return _build(neon, digest)
    except _InspectionError:
        raise
    except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        if not neon:
            raise
        ext, check = _build(False, digest)
        return ext, dict(check, reason=str(exc))


def _load():
    if sys.implementation.name != "cpython" or sys.platform not in ("darwin", "linux", "win32"):
        raise RuntimeError("CPU backend requires CPython on macOS, Linux or Windows")
    with _BUILD_LOCK:
        try:
            neon = _matrix()[2] is not None and os.environ.get("SELKIE_CPU_SME_PORTABLE") != "1"
            return _extension(neon, _digest(neon), os.getpid())
        except (ImportError, OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"CPU extension unavailable: {exc}") from exc


def load_cpu_sme_ext():
    """Load the CPU extension or raise RuntimeError with compiler diagnostics."""
    return _load()[0]


def available():
    try:
        load_cpu_sme_ext()
        return True
    except RuntimeError:
        return False


def device_info():
    return load_cpu_sme_ext().device_info()


def sme2_available():
    try:
        return bool(device_info()["has_sme2"])
    except RuntimeError:
        return False


def disassembly_check():
    """Return instruction counts from the linked SME object, if built."""
    return _load()[1].copy()


def _fields(dtype, names):
    return [(name, dtype) for name in names.split()]


class CpuTier(ct.Structure):
    _fields_ = _fields(ct.c_uint32, "tag cores per_cluster l1d_kib l2_kib id0 nids flags")


class CpuIsaProfile(ct.Structure):
    _fields_ = (_fields(ct.c_uint32, "abi size arch tile")
                + _fields(ct.c_uint64, "built reported tested usable")
                + _fields(ct.c_uint32, "svl_bytes amx_tile_cfg_supported hard_affinity "
                                        "ncpu allowed fast_cap wide_cap ntier")
                + _fields(ct.c_double, "penalty pair_ns zero_ns cross_ns")
                + [("tier", CpuTier * 8), ("cpu_ids", ct.c_int32 * 512),
                   ("sync_ns", ct.c_double * 65)])


class CpuCandidate(ct.Structure):
    _fields_ = (_fields(ct.c_uint64, "needs ops traffic")
                + _fields(ct.c_uint32, "kernel regime contract workers")
                + _fields(ct.c_double, "ops_ns bytes_ns fixed_ns epi_ns pairs zeros"))


class _ProbeInfo(ct.Structure):
    _fields_ = [("status", ct.c_int32), ("permission_errno", ct.c_int32),
                ("failed_mask", ct.c_uint64), ("inspection_passed", ct.c_uint32)]


def _cpu58_lib():
    lib = load_cpu_sme_ext()._cpu58_lib
    profile_args = [ct.POINTER(CpuIsaProfile), ct.c_uint32, ct.c_char_p]
    lib.cpu58_profile.argtypes = profile_args
    lib.cpu58_profile_detailed.argtypes = profile_args + [ct.POINTER(_ProbeInfo)]
    lib.cpu58_profile_timeout.argtypes = lib.cpu58_profile_detailed.argtypes + [ct.c_uint32]
    lib.cpu58_pick.argtypes = [ct.POINTER(CpuIsaProfile), ct.POINTER(CpuCandidate),
                               ct.c_uint32, ct.c_uint32, ct.c_uint32,
                               ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_double)]
    for fn in (lib.cpu58_profile, lib.cpu58_profile_detailed, lib.cpu58_profile_timeout, lib.cpu58_pick):
        fn.restype = ct.c_int32
    return lib


def _profile_dict(p):
    def known(ns):
        return None if ns < 0 else ns

    result = {k: getattr(p, k) for k, t in p._fields_ if t in (ct.c_uint32, ct.c_uint64)}
    result.update(scalar_fp_in_stream_penalty_x=known(p.penalty),
                  pair_ns=known(p.pair_ns), zero_ns=known(p.zero_ns), cross_ns=known(p.cross_ns),
                  tiers=[{k: getattr(t, k) for k, _ in t._fields_} for t in p.tier[:p.ntier]],
                  cpu_ids=p.cpu_ids[:p.allowed], sync_ns=[known(ns) for ns in p.sync_ns])
    return result


def probe_host(timeout_s=10):
    """Probe in fresh processes and resolve any AMX permission in this process."""
    if not 0 < timeout_s <= 4294967:
        raise ValueError("invalid probe timeout")
    lib = _cpu58_lib()
    p, info = CpuIsaProfile(), _ProbeInfo()
    with build_probe_exe() as exe:
        status = lib.cpu58_profile_timeout(ct.byref(p), ct.sizeof(p), os.fsencode(exe),
                                           ct.byref(info), max(1, int(timeout_s * 1000)))
    return dict(profile58=_profile_dict(p),
                probe58=dict(status=status, failed_mask=info.failed_mask,
                             permission_errno=info.permission_errno,
                             inspection_passed=bool(info.inspection_passed)),
                inspect_probe_sme=load_cpu_sme_ext()._inspect_probe_sme.copy())


_SUPERPAGE = 2 << 20


def _stream_lib():
    lib = load_cpu_sme_ext()._cpu58_lib
    p, n, b = ct.c_void_p, ct.c_size_t, ct.c_bool
    lib.w69b_slab_alloc.argtypes = [n]
    lib.w69b_slab_alloc.restype = p
    lib.w69b_slab_wipe_free.argtypes = [p, n]
    lib.w69b_stream_copy.argtypes = [p, p, n, b]
    lib.w69b_lut_stream.argtypes = [p, n, p, p, n, b]
    lib.w69b_sparse_stream_dot.argtypes = [p, p, p, n, p, b]
    lib.w69b_kv_gather_strided.argtypes = [p, n, p, p, n, p, n, b]
    return lib


def _size(n):
    if type(n) is not int or n < 0:
        raise ValueError("expected a nonnegative byte count")
    if n > sys.maxsize:
        raise OverflowError("byte extent exceeds ptrdiff_t")
    return n


def _align(n, alignment):
    if not _size(alignment) or alignment.bit_count() != 1:
        raise ValueError("alignment must be a power of two")
    return _size((_size(n)+alignment-1) & -alignment)


@dataclass(frozen=True, slots=True)
class KVBlockLayout:
    block_tokens: int
    physical_blocks: int
    page_bytes: int
    k_payload_bytes: int
    v_payload_bytes: int
    superpage_bytes: int | None = None
    verified_backing_bytes: int | None = None

    def __post_init__(self):
        if self.page_bytes < 16 or not all(map(_size, (self.block_tokens, self.physical_blocks,
                                                     self.k_payload_bytes, self.v_payload_bytes))):
            raise ValueError("invalid KV geometry")
        _size(self.total_bytes)

    @property
    def k_stride_bytes(self):
        return _align(self.k_payload_bytes, self.page_bytes)

    @property
    def v_stride_bytes(self):
        return _align(self.v_payload_bytes, self.page_bytes)

    @property
    def k_offset_bytes(self):
        return 0

    @property
    def v_offset_bytes(self):
        return self.physical_blocks*self.k_stride_bytes

    @property
    def total_bytes(self):
        return self.v_offset_bytes + self.physical_blocks*self.v_stride_bytes

    @property
    def logical_bytes(self):
        return self.physical_blocks*(self.k_payload_bytes+self.v_payload_bytes)

    @property
    def padding_fraction(self):
        return 1 - self.logical_bytes/self.total_bytes


@dataclass(frozen=True, slots=True)
class SlabSlice:
    offset: int
    nbytes: int


class MonolithicSlabOwner:
    """One 2 MiB-aligned reservation. All exported buffers pin the owner."""
    verified_backing_bytes = None

    def __copy__(self):
        raise TypeError("a native slab has a single owner")

    def __deepcopy__(self, memo):
        raise TypeError("a native slab has a single owner")

    def __init__(self, nbytes):
        if not _size(nbytes):
            raise ValueError("empty slab")
        self._nbytes = nbytes
        self._lib = _stream_lib()
        self._lock = threading.RLock()
        self._exports = []
        self._used = 0
        self.wiped_bytes = 0
        self._base = self._lib.w69b_slab_alloc(nbytes)
        if not self._base:
            raise MemoryError("aligned slab unavailable")

    @classmethod
    def try_allocate(cls, nbytes, *, budget_bytes=None):
        """None selects the caller's existing independent allocation path."""
        if budget_bytes is not None and _size(nbytes) > _size(budget_bytes):
            return None
        try:
            return cls(nbytes)
        except MemoryError:
            return None

    @property
    def nbytes(self):
        return self._nbytes

    @property
    def base_va(self):
        with self._lock:
            if not self._base:
                raise ValueError("slab closed")
            return self._base

    def allocate(self, nbytes, *, alignment=64):
        with self._lock:
            offset = _align(self._used, alignment)
            end = _size(offset+_size(nbytes))
            if not nbytes or self.base_va % alignment:
                raise ValueError("invalid slab slice or alignment")
            if end > self.nbytes:
                raise MemoryError("slab exhausted")
            self._used = end
            return SlabSlice(offset, nbytes)

    def view(self, part=None):
        """Return a byte memoryview. Release derived views before close()."""
        with self._lock:
            part = part or SlabSlice(0, self.nbytes)
            if _size(_size(part.offset)+_size(part.nbytes)) > self.nbytes:
                raise ValueError("slice outside slab")
            array = (ct.c_ubyte*part.nbytes).from_address(self.base_va+part.offset)
            array.owner = self
            self._exports = [ref for ref in self._exports if ref() is not None]
            self._exports.append(weakref.ref(array))
            return memoryview(array).cast("B")

    def close(self):
        with self._lock:
            if not self._base:
                return
            if any(ref() is not None for ref in self._exports):
                raise BufferError("outstanding slab exports")
            if self._lib.w69b_slab_wipe_free(self._base, self.nbytes):
                raise RuntimeError("slab wipe verification failed")
            self._base = None
            self.wiped_bytes = self.nbytes

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        if getattr(self, "_base", None):
            self.close()


def _buffer69(value, dtype="uint8"):
    import numpy as np
    view = memoryview(value)
    if not view.c_contiguous or "O" in view.format:
        raise ValueError("expected a contiguous buffer")
    return np.frombuffer(view, dtype=dtype)


def _destination(out, count):
    import numpy as np
    dst = np.empty(count, dtype=np.uint8) if out is None else _buffer69(out)
    if not dst.flags.writeable or dst.size < count:
        raise ValueError("output too short or read-only")
    return dst[:count]


def _nt(stream_policy):
    from ...representation_contracts import resolve_cache_policy
    stream_policy = resolve_cache_policy(stream_policy, "cpu")
    if stream_policy not in ("default", "stream_nt"):
        raise ValueError("unknown stream policy")
    return stream_policy == "stream_nt"


def w69b_stream_copy(src, out=None, *, stream_policy="default"):
    src = _buffer69(src)
    dst = _destination(out, src.size)
    if _stream_lib().w69b_stream_copy(src.ctypes.data, dst.ctypes.data, src.size, _nt(stream_policy)):
        raise ValueError("overlapping stream buffers")
    return dst


def w69b_lut_stream(table, indices, out=None, *, stream_policy="default"):
    table, src = _buffer69(table), _buffer69(indices)
    dst = _destination(out, src.size)
    if _stream_lib().w69b_lut_stream(table.ctypes.data, table.size, src.ctypes.data,
                                     dst.ctypes.data, src.size, _nt(stream_policy)):
        raise ValueError("invalid lookup or overlapping buffers")
    return dst


def w69b_sparse_stream_dot(x, weights, mask, *, stream_policy="default"):
    import numpy as np
    if any(memoryview(a).format != "f" for a in (x, weights)):
        raise ValueError("expected float32 operands")
    x, w = _buffer69(x, np.float32), _buffer69(weights, np.float32)
    mask = _buffer69(mask)
    result = ct.c_float()
    if (x.size != w.size or mask.size != x.size or
            _stream_lib().w69b_sparse_stream_dot(x.ctypes.data, w.ctypes.data, mask.ctypes.data,
                                                x.size, ct.byref(result), _nt(stream_policy))):
        raise ValueError("invalid sparse row")
    return result.value


def w69b_kv_gather_strided(src, layout: KVBlockLayout, block_ids, out=None, *, stream_policy="default"):
    """Gather physical block IDs into packed K and V byte matrices."""
    import numpy as np
    src = _buffer69(src)
    ids = np.asarray(block_ids)
    if (ids.ndim != 1 or (ids.size and (ids.dtype.kind not in "iu" or
            ids.min() < 0 or ids.max() >= layout.physical_blocks))):
        raise ValueError("invalid physical block IDs")
    if src.size < layout.total_bytes or src.ctypes.data % layout.page_bytes:
        raise ValueError("invalid KV source extent or alignment")
    if out is not None and np.shares_memory(ids, _buffer69(out)):
        raise ValueError("output aliases block IDs")
    ids_u = np.array(ids, dtype=np.uintp, copy=True)
    try:
        k, v = layout.k_payload_bytes, layout.v_payload_bytes
        spec = (ct.c_size_t*7)(layout.physical_blocks, layout.page_bytes, k, v,
                               layout.k_stride_bytes, layout.v_stride_bytes, layout.v_offset_bytes)
        count = ids_u.size
        dst = _destination(out, _size(count*(k+v)))
        if _stream_lib().w69b_kv_gather_strided(src.ctypes.data, src.size, spec, ids_u.ctypes.data,
                                                count, dst.ctypes.data, dst.size, _nt(stream_policy)):
            raise ValueError("invalid KV stride, alignment, bounds or overlap")
        return dst[:count*k].reshape(count, k), dst[count*k:].reshape(count, v)
    finally:
        ids_u.fill(0)
        if ids_u.any():
            raise RuntimeError("KV index wipe verification failed")


if __name__ == "__main__":
    extension, check = _load()
    if check.get("reason"):
        raise RuntimeError(check["reason"])
    print("CPU extension built", extension.device_info())
