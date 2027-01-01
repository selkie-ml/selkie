"""Build settings and trusted stencil manifest."""
import ctypes as c
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
JIT = ROOT / "selkie/jit"
HERE = ROOT / "tools/w59"
TARGETS = ("linux_aarch64", "linux_x86_64", "macos_arm64")
TRIPLES = dict(zip(TARGETS, ("aarch64-linux-gnu", "x86_64-linux-gnu", "arm64-apple-darwin")))
FLAGS = ("-std=c++20 -O3 -DNDEBUG -fPIC -pthread -fno-fast-math -ffp-contract=off "
         "-fno-lto -Wall -Wextra -Werror").split()
STENCIL_FLAGS = ("-std=c++20 -O3 -DNDEBUG -fPIC -fno-exceptions -fno-stack-protector "
                 "-fno-asynchronous-unwind-tables -fno-fast-math -ffp-contract=off -fno-lto "
                 "-mbranch-protection=none -ffixed-x18 -c").split()
MARKERS = {"dfa_ranges": 2, "fused_f32": 4, "fused_f32_nan": 4,
           "sparse_dot": 1, "sparse_matvec": 1}


def host_target():
    return ("macos" if platform.system() == "Darwin" else platform.system().lower()) + (
        "_" + platform.machine().lower())


def digest(*paths):
    h = sha256()
    for path in paths:
        data = path.read_bytes()
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
    return h.hexdigest()


def check_limits(size, count):
    if not 1 <= size <= 2048 or not 0 <= count <= 16:
        raise ValueError("stencil exceeds ABI limits")


@lru_cache(maxsize=1)
def build_standalone_mock():
    """Explicit test helper linking the mock runtime with Package B sources."""
    from selkie.jit import _native
    with tempfile.TemporaryDirectory() as tmp:
        darwin = sys.platform == "darwin"
        dest = Path(tmp) / ("test.dylib" if darwin else "test.so")
        subprocess.run(["clang++" if darwin else "g++", *FLAGS, "-dynamiclib" if darwin else "-shared",
                        HERE/"mock_runtime.cpp", JIT/"kernels.cpp", JIT/"aot.cpp", "-o", dest],
                       env=dict(os.environ, TMPDIR=tmp), check=True)
        return _native.bind(c.CDLL(str(dest)))
