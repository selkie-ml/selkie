"""Lazy, process-local CPython build. No SDK or toolchain needed offline."""
import atexit
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading

_NAME = "_selkie_apple_ane"
_SOURCE = Path(__file__).with_name("ane_runtime.cpp").resolve()
_LOCK = threading.Lock()


def build_command(output, *, source=_SOURCE, python_include=None):
    return [
        "xcrun", "clang++", "-x", "objective-c++", "-std=c++20", "-O3", "-DNDEBUG",
        "-Wall", "-Wextra", "-Werror",
        "-shared", "-undefined", "dynamic_lookup", "-fobjc-arc", "-fobjc-arc-exceptions",
        "-fblocks", "-mmacosx-version-min=15.0",
        "-I" + str(python_include or sysconfig.get_path("include")),
        str(source), "-framework", "Foundation", "-framework", "IOSurface", "-o", str(output),
    ]


@lru_cache(maxsize=1)
def _extension():
    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or sys.implementation.name != "cpython" or not shutil.which("xcrun")
            or int(platform.mac_ver()[0].split(".")[0] or 0) < 15):
        return None, "Apple ANE requires arm64 macOS 15+, CPython and xcrun"
    try:
        with tempfile.TemporaryDirectory(prefix="selkie_ane_") as tmp:
            os.chmod(tmp, 0o700)
            output = Path(tmp, _NAME + sysconfig.get_config_var("EXT_SUFFIX"))
            result = subprocess.run(build_command(output), capture_output=True, text=True,
                                    env=dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp),
                                    timeout=90)
            if result.returncode:
                return None, result.stderr[-8000:]
            spec = importlib.util.spec_from_file_location(_NAME, output)
            if spec is None or spec.loader is None:
                return None, "Missing CPython extension loader"
            ext = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ext)
            atexit.register(ext._shutdown)
            return ext, None
    except (OSError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
        return None, str(exc)


def _require_platform():
    if sys.platform == "win32":
        from selkie.serve.engine import BackendUnavailableError
        raise BackendUnavailableError("Apple ANE is unavailable on Windows", backend="apple_ane")


def load_apple_ane_ext():
    _require_platform()
    with _LOCK:
        ext, reason = _extension()
    if ext is None:
        raise RuntimeError(reason)
    return ext


def apple_ane_available() -> bool:
    try:
        info = load_apple_ane_ext().device_info()
        return bool(info["has_ane"] and not info["quarantined"])
    except RuntimeError:
        return False


if __name__ == "__main__":
    _require_platform()
    # Compile both translation units without probing devices or loading models.
    with tempfile.TemporaryDirectory(prefix="selkie_ane_check_") as tmp:
        for source in (_SOURCE, _SOURCE.with_name("gpu_bridge_ext.cpp")):
            command = build_command(Path(tmp, source.stem + ".so"), source=source)
            if source != _SOURCE:
                command.extend(["-framework", "Metal"])
            subprocess.run(command, check=True, timeout=10,
                           env=dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp))
            print("Built", source.name)
