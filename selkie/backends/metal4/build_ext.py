"""Build the CPython Metal 4 runner on first use, without linking MLX."""
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading


_SOURCE = Path(__file__).resolve().with_name("runner.cpp")
_PYTHON_INCLUDE = sysconfig.get_path("include")
_NAME = "_selkie_mtl4"
_BUILD_LOCK = threading.Lock()


def build_command(output: str | Path, *, source: str | Path = _SOURCE,
                  python_include: str | Path = _PYTHON_INCLUDE) -> list[str]:
    """Return clang argv for runner.cpp. Place zero_verify.h beside the output library."""
    return [
        "xcrun", "clang++", "-x", "objective-c++", "-std=c++17", "-O3", "-DNDEBUG",
        "-shared", "-undefined", "dynamic_lookup", "-fobjc-arc", "-fobjc-arc-exceptions",
        "-fblocks", "-mmacosx-version-min=26.0", f"-I{python_include}", f"-I{Path(output).parent}",
        str(source), "-framework", "Metal", "-framework", "Foundation", "-o", str(output),
    ]


def _build_root():
    shm = Path("/dev/shm")
    if not shm.is_dir():
        return None  # macOS per-user temporary directory
    root = shm / ".selkie_cache"
    root.mkdir(mode=0o700, exist_ok=True)
    info = root.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise RuntimeError(f"Metal build cache requires a private owner-only directory at {root}")
    return root


def _build_extension():
    shader = _SOURCE.with_name("zero_verify_msl.h").read_bytes()
    digest = hashlib.sha256()
    for data in (_SOURCE.read_bytes(), _SOURCE.with_name("leases.h").read_bytes(), shader):
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    prefix = f"selkie_mtl4_{digest.hexdigest()[:16]}_"
    with tempfile.TemporaryDirectory(prefix=prefix, dir=_build_root()) as tmp:
        os.chmod(tmp, 0o700)
        literal = json.dumps(shader.decode("utf-8"), ensure_ascii=False)
        Path(tmp, "zero_verify.h").write_text(
            f"static const char kZeroVerifySource[] = {literal};\n", encoding="utf-8")
        output = Path(tmp, _NAME + sysconfig.get_config_var("EXT_SUFFIX"))
        result = subprocess.run(
            build_command(output), capture_output=True, text=True, timeout=120,
            env=dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp))
        if result.returncode:
            raise RuntimeError(f"Metal 4 extension compilation failed\n{result.stderr[-8000:]}")
        spec = importlib.util.spec_from_file_location(_NAME, output)
        if spec is None or spec.loader is None:
            raise ImportError(f"No extension loader for {output}")
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        return ext


@lru_cache(maxsize=1)
def _extension():
    if (sys.platform != "darwin" or sys.implementation.name != "cpython"
            or int(platform.mac_ver()[0].split(".")[0] or 0) < 26 or not shutil.which("xcrun")):
        return None, "Metal 4 requires macOS 26 or later, CPython and xcrun"
    try:
        return _build_extension(), None
    except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return None, str(exc)


def load_metal4_ext():
    """Load once or raise RuntimeError with compiler diagnostics.

    compile_program(kernels, buckets, mode="hybrid_icb4") takes two dictionaries.
    Map kernel_id to {source, name, threads, support_icb} and bucket_m (1, 4, 8)
    to {slots, rcb_slot, out_slot, wipe_slots, epochs, segments}. Slots specify
    slot_id, storage (integer), nbytes and align. Include every mutable slot in
    wipe_slots. Segments specify kind (blit, icb, direct), start_epoch and
    exclusive end_epoch. Each epoch has integer pre_barrier and a list of ops.

    Every op has op_id and kind. Fill takes slot_id, offset, nbytes and value.
    Copy takes src_slot, src_off, dst_slot, dst_off and nbytes. Launch takes
    kernel_id, grid, threads and bindings of {arg_index, slot_id, byte_offset,
    access} with access read, write or atomic_add. Grid and threads are triples.
    Optional keys include tg_mem_bytes, tg_mem_index, uses_rcb (default True)
    and dispatch_threads (direct only, changes grid from groups to threads).

    open_episode(program, bindings) maps each slot_id to ("owned", "private"
    or "shared", bytes or None) or ("dlpack", capsule, owner). For asynchronous
    submit(ep, bucket_m, rcb_bytes, sync=False), call wait(ep, ticket_id) through
    the latest ticket before read_output(ep). It returns a read-only memoryview
    of shared output. Owned views observe subsequent writes and the close_episode
    wipe. Borrowed output is a snapshot. The shared RCB occupies 256 bytes.
    """
    # lru_cache by itself permits duplicate builds on a simultaneous first call.
    with _BUILD_LOCK:
        ext, reason = _extension()
    if ext is None:
        raise RuntimeError(reason)
    return ext


def metal4_ext_available() -> bool:
    """Check the toolchain, live device family and current quarantine state."""
    try:
        ext = load_metal4_ext()
        return bool(ext.device_info()["supports_metal4"] and not ext.is_quarantined())
    except RuntimeError:
        return False
