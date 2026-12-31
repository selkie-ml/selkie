"""Build the CPU extension on demand. Only the loaded module survives the build."""
from functools import lru_cache
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading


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
    if sys.platform == "darwin":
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


def _has_sme2():
    # Darwin may deny the sysctl command-line tool. Query just this bit via libc.
    import ctypes as c

    value = c.c_int()
    size = c.c_size_t(c.sizeof(value))
    rc = c.CDLL(None).sysctlbyname(b"hw.optional.arm.FEAT_SME2", c.byref(value),
                                  c.byref(size), None, 0)
    return rc == 0 and size.value == c.sizeof(value) and value.value == 1


def _sme_functions(assembly):
    # llvm-objdump --no-show-raw-insn. A symbol in a branch operand is
    # an annotation, not the beginning of a new function.
    functions = []
    for line in assembly.lower().splitlines():
        header = re.fullmatch(r"\s*(?:[0-9a-f]+\s+)?<(.+)>:\s*", line)
        if header:
            code = []
            functions.append((header[1], code))
            continue
        ins = re.match(r"\s*([0-9a-f]+):\s+(\S+)\s*(.*)", line)
        if ins and functions:
            args = re.split(r"//|;", ins[3], 1)[0].strip()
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


def _inspect_sme(assembly):
    """Propagate all reachable streaming and ZA states, including loop backedges."""
    required = {"sme_zero", "sme_gemm"}
    counts = dict.fromkeys(("smstart", "smstop", "zero_za", "bfmopa", "fmopa", "smopa",
                            "nonstreaming_cntd_cntw", "streaming_ret"), 0)
    passed = True
    for symbol, code in _sme_functions(assembly):
        # C and Itanium C++ symbols, including the Mach-O leading underscore.
        match = re.fullmatch(r"_*(?:z8)?(sme_zero|sme_gemm)(?:pvii|\(.*\))?", symbol)
        kernel = match[1] if match else None
        required.discard(kernel)
        blocks = _sme_blocks(code)
        # Kernels must explicitly zero ZA even on empty paths. Helpers only
        # acquire that obligation when they write ZA, never on a read alone.
        pending = [(0, False, False, bool(kernel))]
        seen, sites = set(), set()
        returned = False
        while pending:
            state = pending.pop()
            if state in seen:
                continue
            seen.add(state)
            start, streaming, za, needs_clear = state
            if start not in blocks:
                passed = False  # Empty body, missing target or fallthrough.
                continue
            instructions, successors = blocks[start]
            for pc, op, args in instructions:
                if op == "msr" and args.startswith(("svcr", "s3_3_c4_c2_2")):
                    passed = False  # No direct writes to streaming-mode control.
                elif op in ("smstart", "smstop") and args not in ("", "sm", "za"):
                    passed = False
                elif op == "smstart":
                    if args != "za":
                        sites.add((pc, op))
                        streaming = True
                    if args != "sm":
                        za = True
                    if kernel:
                        needs_clear = True
                elif op == "smstop":
                    if (streaming or za) and needs_clear:
                        passed = False
                    if args != "za":
                        sites.add((pc, op))
                        streaming = False
                    if args != "sm":
                        za = False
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
                    if za or needs_clear:
                        passed = False
            pending.extend((s, streaming, za, needs_clear) for s in successors)
        for _, op in sites:
            counts[op] += 1
        if kernel and not returned:
            passed = False
        if kernel == "sme_gemm" and not _PRODUCTS <= {op for _, op in sites}:
            passed = False
    passed = (passed and not required and not counts["nonstreaming_cntd_cntw"]
              and not counts["streaming_ret"])
    return dict(counts, checked=True, passed=passed)


def _run(args, tmp, *, probe=False):
    result = subprocess.run(args, cwd=tmp, capture_output=True, text=True,
                            input=_PROBE if probe else None, timeout=15 if probe else 120,
                            env=dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp))
    if result.returncode and not probe:
        raise RuntimeError(f"CPU extension build failed\n{result.stderr[-8000:]}")
    return result


def _build(neon, digest):
    compiler = ["xcrun", "clang++"] if neon else ["c++"]
    common = [*compiler, *_FLAGS, "-DSELKIE_NEON" if neon else "-DSELKIE_PORTABLE"]
    sources = [_ROOT / "ext.cpp", _ROOT / "portable_kernels.cpp"]
    if neon:
        sources.append(_ROOT / "neon_moe_kernels.cpp")
    link = ["-shared"]
    if sys.platform == "darwin":
        link.extend(("-undefined", "dynamic_lookup"))
    check = dict(checked=False, passed=False)
    with tempfile.TemporaryDirectory(prefix=f"selkie_cpu_{digest}_", dir=_build_root()) as tmp:
        os.chmod(tmp, 0o700)
        if neon and _has_sme2():
            probe = _run([*common, _SME_ARCH, "-x", "c++", "-c", "-", "-o", os.devnull],
                         tmp, probe=True)
            if probe.returncode == 0:
                common.append("-DSELKIE_SME2")
                obj = Path(tmp, "sme2_kernels.o")
                # Keep the switch in sme_gemm inspectable as direct branches.
                _run([*common, _SME_ARCH, "-fno-jump-tables", "-c",
                      _ROOT / "sme2_kernels.cpp", "-o", obj], tmp)
                dis = _run(["xcrun", "llvm-objdump", "--disassemble", "--no-show-raw-insn",
                            "--mattr=+sme2,+sme-f16f16,+sme-b16b16", obj], tmp)
                check = _inspect_sme(dis.stdout)
                if not check["passed"]:
                    raise RuntimeError(f"Unsafe or unrecognized SME object: {check}")
                sources.append(obj)
            else:
                check["reason"] = probe.stderr[-1000:]
        output = Path(tmp, _NAME + sysconfig.get_config_var("EXT_SUFFIX"))
        _run([*common, *link, "-I" + sysconfig.get_path("include"), *sources, "-o", output], tmp)
        spec = importlib.util.spec_from_file_location(_NAME, output)
        if spec is None or spec.loader is None:
            raise ImportError(f"No extension loader for {output}")
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        return ext, check


@lru_cache(maxsize=2)
def _extension(neon, digest, pid):
    # A child cannot reuse pthreads from the parent process.
    try:
        return _build(neon, digest)
    except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        if not neon:
            raise
        ext, check = _build(False, digest)
        return ext, dict(check, reason=str(exc))


def _load():
    if sys.implementation.name != "cpython" or sys.platform not in ("darwin", "linux"):
        raise RuntimeError("CPU backend requires CPython on macOS or Linux")
    neon = (sys.platform == "darwin" and platform.machine() == "arm64"
            and os.environ.get("SELKIE_CPU_SME_PORTABLE") != "1")
    files = ["build_ext.py", "hot_pool.h", "wipe.h", "ext.cpp", "portable_kernels.cpp",
             "../selkie_rt/rt_engine_vtable.h"]
    if neon:
        files.extend(("neon_moe_kernels.cpp", "sme2_kernels.cpp"))
    with _BUILD_LOCK:
        try:
            digest = hashlib.sha256()
            for name in files:
                data = (_ROOT / name).read_bytes()
                digest.update(len(data).to_bytes(8, "little"))
                digest.update(data)
            return _extension(neon, digest.hexdigest()[:16], os.getpid())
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


if __name__ == "__main__":
    extension, check = _load()
    if check.get("reason"):
        raise RuntimeError(check["reason"])
    print("CPU extension built", extension.device_info())
