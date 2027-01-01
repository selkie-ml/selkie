"""Blackwell NVRTC and driver bindings, TMA descriptors and panel layouts."""
import ctypes as ct
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

from . import blackwell_ultra as ultra, cuda_libs

P, U, Q = ct.c_void_p, ct.c_uint32, ct.c_uint64


class Attribute(ct.Structure):
    # CUlaunchAttributeValue is a 64-byte union with 8-byte alignment.
    _fields_ = [("id", U), ("pad", U), ("dimensions", U * 3), ("rest", Q * 6)]


class Config(ct.Structure):
    _fields_ = [("grid", U * 3), ("block", U * 3), ("shared", U), ("stream", P),
                ("attrs", ct.POINTER(Attribute)), ("count", U)]


def check(rc):
    if rc:
        raise RuntimeError(f"CUDA return code {rc}")


def _toolkit():
    if sys.platform == "win32":
        return cuda_libs.toolkit_root()
    return Path("/usr/local/cuda-13.2")


def nvrtc(src, *, minimum_version=False):
    lib = cuda_libs.load_nvrtc(preferred_dir=_toolkit() / ("bin" if sys.platform == "win32" else "lib64"))
    major, minor = ct.c_int(), ct.c_int()
    check(lib.nvrtcVersion(ct.byref(major), ct.byref(minor)))
    version = (major.value, minor.value)
    if version < (13, 2) or (not minimum_version and version != (13, 2)):
        raise RuntimeError("expected NVRTC 13.2")
    prog = P()
    check(lib.nvrtcCreateProgram(ct.byref(prog), src.encode(), b"kernel.cu", 0, None, None))

    def fetch(field):
        size = ct.c_size_t()
        check(getattr(lib, "nvrtcGet"+field+"Size")(prog, ct.byref(size)))
        buf = ct.create_string_buffer(size.value)
        check(getattr(lib, "nvrtcGet"+field)(prog, buf))
        return buf.raw

    try:
        options = (ct.c_char_p * 3)(b"-arch=sm_103a", b"--std=c++17", b"--ptxas-options=-v")
        rc = lib.nvrtcCompileProgram(prog, len(options), options)
        log = fetch("ProgramLog").rstrip(b"\0").decode()
        if rc:
            raise RuntimeError(f"NVRTC {rc}\n{log}")
        return fetch("CUBIN"), log
    finally:
        lib.nvrtcDestroyProgram(ct.byref(prog))


def assemble(src, scratch):
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        root = Path(directory)
        root.chmod(0o700)
        source, binary = root / "probe.ptx", root / "probe.cubin"
        source.write_text(src)
        ptxas = _toolkit() / "bin" / ("ptxas.exe" if sys.platform == "win32" else "ptxas")
        p = subprocess.run([ptxas, "-arch=sm_103a", "-v", source, "-o", binary],
                           capture_output=True, text=True, timeout=8)
        return p.returncode, b"" if p.returncode else binary.read_bytes(), p.stderr+p.stdout


def resources(log):
    def number(pattern, default=None):
        hit = re.search(pattern, log)
        return int(hit[1]) if hit else default

    return dict(regs=number(r"Used (\d+) registers"), static_smem=number(r"(\d+) bytes smem", 0),
                spill_stores=number(r"(\d+) bytes spill stores"),
                spill_loads=number(r"(\d+) bytes spill loads"))


def _matrix(operand):
    """Read contiguous device matrix metadata without copying the payload."""
    interface = operand.__cuda_array_interface__
    height, width = interface["shape"]
    itemsize = np.dtype(interface["typestr"]).itemsize
    pitch = width * itemsize
    address = interface["data"][0]
    if (not address or address % 16 or height <= 0 or width <= 0
            or interface.get("strides") not in (None, (pitch, itemsize))):
        raise ValueError("invalid TMA tile or operand")
    return address, height, pitch


class Driver:
    def __init__(self, scratch):
        self.scratch = scratch
        self.cu = cuda_libs.load_cuda_driver()
        self.cache = {}
        self.modules = []
        check(self.cu.cuInit(0))
        version = ct.c_int()
        check(self.cu.cuDriverGetVersion(ct.byref(version)))
        self.version = version.value

    def close(self):
        while self.modules:
            check(self.cu.cuModuleUnload(self.modules.pop()))

    def tensor_map(self, x, rows, *, swizzle=True):
        address, height, pitch = _matrix(x)
        if pitch % 128 or height % rows:
            raise ValueError("invalid 128-byte TMA box")
        storage = ct.create_string_buffer(255)
        desc = (Q * 16).from_buffer(storage, -ct.addressof(storage) % 128)
        check(self.cu.cuTensorMapEncodeTiled(
            ct.byref(desc), 0, 2, P(address), (Q*2)(pitch, height), (Q*1)(pitch),
            (U*2)(128, rows), (U*2)(1, 1), 0, 3 if swizzle else 0, 0, 0))
        return desc

    def compile(self, src, name, shared):
        if src in self.cache:
            return self.cache[src]
        ultra.validate_sm103_source(src)
        start = time.monotonic()
        if src.startswith(".version"):
            rc, binary, log = assemble(src, self.scratch)
            if rc:
                raise RuntimeError(log)
        else:
            binary, log = nvrtc(src)
        info = dict(resources(log), cubin_bytes=len(binary), elapsed_s=time.monotonic()-start)
        info["smem"] = info["static_smem"] + shared
        mod, func = P(), P()
        check(self.cu.cuModuleLoadData(ct.byref(mod), ct.c_char_p(binary)))
        self.modules.append(mod)
        check(self.cu.cuModuleGetFunction(ct.byref(func), mod, name.encode()))
        if shared:
            check(self.cu.cuFuncSetAttribute(func, 8, shared))
        self.cache[src] = func, info
        return func, info

    def bind(self, src, name, grid, threads, args, shared=0, cluster=1, stream=None):
        func, info = self.compile(src, name, shared)
        values = [ct.c_int(x) if type(x) is int else x for x in args]
        params = (P*len(values))(*(ct.addressof(x) for x in values))
        stream = P(stream)
        attr = Attribute(4, 0, (U*3)(cluster, 1, 1))
        config = Config((U*3)(grid, 1, 1), (U*3)(threads, 1, 1), shared, stream,
                        ct.pointer(attr), 1)

        def launch(keepalive=(args, values)):
            if cluster == 2:
                check(self.cu.cuLaunchKernelEx(ct.byref(config), func, params, None))
            else:
                check(self.cu.cuLaunchKernel(func, grid, 1, 1, threads, 1, 1, shared,
                                             stream, params, None))

        return launch, info


def _pad(array, widths):
    return np.pad(array, [(0, 0)] * (array.ndim - 1) + [widths])


def scale_planes(s, layout):
    """Pack one MMA's UE4M3 bytes in tcgen05.cp order."""
    s = _pad(s, (0, -s.shape[1] % 4))
    order = {"per_128": (0, 3, 2, 1, 4), "per_k": (3, 0, 2, 1, 4)}[layout]
    return s.reshape(-1, 4, 32, s.shape[1]//4, 4).transpose(order).flatten()


def swizzle(x):
    rows = _pad(x, (0, 128-x.shape[1]))
    atoms = np.arange(rows.size//16)
    return rows.reshape(-1, 16)[atoms ^ ((atoms >> 3) & 7)].flatten()


def errors(out, ref):
    err = np.abs(out.astype(np.float64) - ref)
    bad = int((~np.isfinite(err)).sum())
    return dict(max_abs_err=None if bad else err.max().item(), nan_inf_count=bad)


def projection_errors(out, ref):
    """Allow BF16 output rounding and FP32 accumulation error on random data."""
    err = errors(out, ref)
    if err["nan_inf_count"]:
        return dict(err, rel_err=None, passed=False)
    rel = float(np.linalg.norm(out.astype(np.float64)-ref) / max(np.linalg.norm(ref), 1e-30))
    return dict(err, rel_err=rel, passed=rel <= .01)


def pack_boxes(p, s, mma_k, slots, tile_rows):
    """Separate the K96 payload padding from its two 512-byte scale planes."""

    rows, half_k = p.shape
    boxes = (2*half_k + mma_k*slots-1)//(mma_k*slots)
    count = boxes*slots
    planes = 2 if mma_k == 96 else 1
    if mma_k == 96:
        data = _pad(p, (0, count*48-half_k)).reshape(rows, count, 48)
        p = _pad(data, (0, 128//slots-48)).reshape(rows, boxes*128)
    elif mma_k != 64 or half_k != boxes*128:
        raise ValueError("K64 needs complete 128-byte boxes")
    # [tile, group of 128, quartet member, lane, step, plane, byte]
    s = _pad(s, (0, count*(mma_k//16)-s.shape[1])).reshape(rows, count, mma_k//16)
    s = _pad(s, (0, planes*4-s.shape[2]))
    scales = s.reshape(-1, tile_rows//128, 4, 32, count, planes, 4)
    return p, scales.transpose(0, 4, 5, 1, 3, 2, 6).flatten()


def scale_maps(driver, sa, sb, slots, mma_k):
    """One unswizzled 128-byte-wide TMA box per local A or full B scale tile."""
    rows = slots * (2 if mma_k == 96 else 1) * (512//128)
    return [driver.tensor_map(sa.reshape(-1, 128), rows, swizzle=False),
            driver.tensor_map(sb.reshape(-1, 128), 2*rows, swizzle=False)]


def attempt(rows, **params):
    """Append before executing so each failure retains the exact case."""
    def record(fn):
        row = dict(params)
        rows.append(row)
        try:
            row.update(fn())
            row.setdefault("passed", True)
            if row.get("spill_stores", 0) != 0 or row.get("spill_loads", 0) != 0:
                row["passed"] = False
        except Exception:
            row.update(passed=False, traceback=traceback.format_exc())
        return row

    return record


class TensorMap(ct.Structure):
    """Aligned by-value driver descriptor for a contiguous, K-major byte tile."""

    _fields_ = [("opaque", ct.c_uint64 * 16)]

    @classmethod
    def tiled(cls, cu, operand, box_bytes, box_rows):
        address, height, pitch = _matrix(operand)
        if (box_bytes not in (64, 128) or box_rows not in (128, 256)
                or pitch % box_bytes or height % box_rows):
            raise ValueError("invalid TMA tile or operand")
        # from_buffer pins the over-allocation for the lifetime of the map.
        data = ct.create_string_buffer(ct.sizeof(cls) + 127)
        desc = cls.from_buffer(data, -ct.addressof(data) % 128)
        encode = cu.cuTensorMapEncodeTiled
        p, i, u, q = ct.c_void_p, ct.c_int, ct.c_uint32, ct.c_uint64
        encode.restype = ct.c_int
        encode.argtypes = [p, i, u, p, p, p, p, p, i, i, i, i]
        encode.errcheck = cu.cuFuncGetAttribute.errcheck
        # UINT8 preserves packed NVFP4 and BF16 alike. No interleave, no OOB.
        encode(
            ct.byref(desc),
            0,
            2,
            address,
            (q * 2)(pitch, height),
            (q * 1)(pitch),
            (u * 2)(box_bytes, box_rows),
            (u * 2)(1, 1),
            0,
            3 if box_bytes == 128 else 2,
            0,
            0,
        )
        return desc
