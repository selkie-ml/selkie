"""Hermetic checks for native erasure and logical checkpoint binding."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.apple_ane.gpu_bridge import compile_and_arm_mil
from selkie.backends.apple_ane.mil_emit import emit_linear_chain

from selkie.frames import CoordinateFrame, FramedTensor, require_matching_frame

BACKENDS = Path(__file__).resolve().parents[1] / "backends"
BRIDGE = BACKENDS / "apple_ane/gpu_bridge_ext.cpp"
ANE_RUNTIME = BACKENDS / "apple_ane/ane_runtime.cpp"
MIL_WIPE = BACKENDS / "apple_ane/mil_wipe.h"


def _native(tmp_path, source, optimization):
    if sys.platform != "linux" or not shutil.which("g++"):
        pytest.skip("requires Linux g++")
    exe = tmp_path / "probe"
    subprocess.run([
        "g++", "-std=c++20", optimization, "-Wall", "-Wextra", "-Werror",
        "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie",
        "-I", str(BACKENDS), "-x", "c++", "-", "-o", str(exe),
    ], input=source, text=True, check=True)
    # LeakSanitizer needs access to /proc/<pid>/task, unavailable in sandboxed CI.
    subprocess.run([exe], cwd=tmp_path, check=True,
                   env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})


def test_secure_erase(tmp_path):
    _native(tmp_path, r"""
#include "cpu_sme/wipe.h"
#include <cassert>
#include <initializer_list>
int main() {
    assert(secure_erase(nullptr, 0) == 0);
    assert(secure_erase(nullptr, 16) == EINVAL);
    alignas(8) unsigned char bytes[66];
    for (int offset : {0, 1}) {
        std::memset(bytes, 255, sizeof bytes);
        assert(secure_erase(bytes + offset, 65) == 0);
        assert(verify_zero(bytes + offset, 65) == 0);
        assert(bytes[offset ? 0 : 65] == 255);
    }
}
""", "-O2")


def test_memset_s_failure(tmp_path):
    _native(tmp_path, r"""
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
using errno_t = int;
static int fake_memset_s(void *, size_t, int, size_t) { return ERANGE; }
#define __APPLE__ 1
#define memset_s fake_memset_s
#include "cpu_sme/wipe.h"
int main() {
    unsigned char byte = 123;
    assert(secure_erase(&byte, 1) == ERANGE);
    assert(byte == 123);
}
""", "-O2")


def test_native_wipe_status_checked():
    cpu = (BACKENDS / "cpu_sme/ext.cpp").read_text()
    wipe = cpu.split("PyObject *wipe(", 1)[1].split("\n}", 1)[0]
    assert wipe.count("secure_erase(") == wipe.count("erase_rc |= secure_erase(") == 2
    assert ("if (nz || failed || erase_rc) { g_quarantined.store(true, std::memory_order_release);"
            in " ".join(wipe.split()))
    assert "if (nz || erase_rc)" in wipe
    assert "return PyLong_FromLong(erase_rc ? erase_rc : (nz != 0));" in wipe
    for path in (BRIDGE, ANE_RUNTIME):
        text = path.read_text()
        assert '#include "mil_wipe.h"' in text
        calls = [line for line in text.splitlines() if "memset_s(" in line]
        assert len(calls) >= 3
        assert all("!memset_s(" in line or "!= 0" in line or "== 0" in line for line in calls)
        unload = text.split("void unload()", 1)[1].split("\n    }", 1)[0]
        pre = unload.index("wipeDirectoryContentsAndRemove(")
        unload_qos = unload.index("[model unloadWithQoS:")
        purge = unload.index("[model purgeCompiledModel]")
        tail = unload.index("wipeDirectoryContentsAndRemove(", purge)
        assert pre < unload_qos < purge < tail
        assert "quarantined = true;" in unload
    ane_text = ANE_RUNTIME.read_text()
    for fn in ("PyObject *deviceInfo(", "PyObject *unloadProgram(", "PyObject *closeEpisode("):
        body = ane_text.split(fn, 1)[1].split("\n}", 1)[0]
        assert '"temp_files_wiped"' in body and '"temp_wipe_status"' in body


def test_staging_wipe(tmp_path):
    helpers = MIL_WIPE.read_text().split("// BEGIN POSIX WIPE", 1)[1].split("// END POSIX WIPE", 1)[0]
    for name, size in (("model.mil", 13), ("weights/weight.bin", 8257), ("a/b/c", 4096)):
        file = tmp_path / "stage" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"x" * size)
    outside = tmp_path / "outside"
    outside.write_bytes(b"untouched")
    (tmp_path / "stage/link").symlink_to(outside)
    _native(tmp_path, r"""
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>

static int checked = 0;
static int checked_unlinkat(int parent, const char *path, int flags) {
    struct stat st{};
    assert(::fstatat(parent, path, &st, AT_SYMLINK_NOFOLLOW) == 0);
    if (S_ISREG(st.st_mode)) {
        FILE *f = ::fdopen(::openat(parent, path, O_RDONLY | O_NOFOLLOW), "rb");
        assert(f);
        for (off_t i = 0; i < st.st_size; ++i) assert(std::fgetc(f) == 0);
        assert(std::fclose(f) == 0);
        ++checked;
    }
    return ::unlinkat(parent, path, flags);
}
#define unlink(path) checked_unlinkat(AT_FDCWD, path, 0)
#define unlinkat checked_unlinkat
namespace {
""" + helpers + r"""
}
#undef unlink
#undef unlinkat
int main() {
    size_t files = 0, bytes = 0;
    assert(wipeRegularFileAndUnlink("stage/link", &files, &bytes) != 0);
    assert(wipeDirectoryContentsAndRemove("stage", &files, &bytes) == 0);
    assert(checked == 3 && files == 3 && bytes == 13 + 8257 + 4096);
    assert(::access("stage", F_OK) == -1 && errno == ENOENT);
    assert(wipeDirectoryContentsAndRemove("stage", nullptr, nullptr) == 0);
    assert(::close(::creat("empty", 0600)) == 0);
    assert(wipeRegularFileAndUnlink("empty", &files, &bytes) == 0);
    assert(checked == 4 && files == 4 && bytes == 13 + 8257 + 4096);
    assert(::access("empty", F_OK) == -1 && errno == ENOENT);
    assert(::mkdir("mixed", 0700) == 0);
    assert(::mkfifo("mixed/fifo", 0600) == 0);
    assert(::close(::creat("mixed/file", 0600)) == 0);
    assert(wipeDirectoryContentsAndRemove("mixed", &files, &bytes) == EINVAL);
    assert(checked == 5 && files == 5 && ::access("mixed/fifo", F_OK) == 0);
}
""", "-O1")
    assert outside.read_bytes() == b"untouched"


@pytest.mark.parametrize("raw, unload, files, status", [
    ({}, None, 0, 0),
    ({"temp_files_wiped": 19}, {"temp_files_wiped": 2, "temp_wipe_status": 0}, 4, 0),
    ({"temp_files_wiped": 3, "temp_wipe_status": 5}, None, 3, 5),
    ({}, {"temp_wipe_status": 13}, 0, 13),
    ({}, RuntimeError("native wipe failed"), 2, 5),
])
def test_bridge_receipt(raw, unload, files, status):
    ext = Mock()
    ext.compile_program.side_effect = [object(), object()]
    ext.unload_program.return_value = unload
    ext.close_bridge.return_value = dict(wiped_slots=(0, 1), verified_zero=True,
                                        verify_zero_status=0, wiped_bytes=128,
                                        residency_detached=True, **raw)
    ext.device_info.return_value = dict(quarantined=False, live_models=0,
                                       live_iosurfaces=0, live_events=0)
    if isinstance(unload, RuntimeError):
        ext.unload_program.side_effect = [unload, {"temp_files_wiped": 2}]
        ext.device_info.return_value.update(quarantined=True, temp_wipe_status=status)
    artifact = emit_linear_chain((np.zeros((64, 64), dtype=np.float16),), spatial=32)
    bridge = compile_and_arm_mil(artifact, lanes=2, ext=ext)
    if status:
        with pytest.raises(RuntimeError, match="GPU/ANE bridge wipe failed"):
            bridge.close()
    else:
        assert bridge.close() is bridge.receipt
    assert ext.unload_program.call_count == 2
    assert bridge.receipt.temp_files_wiped == files
    assert bridge.receipt.temp_wipe_status == status


@pytest.mark.parametrize("raw, files, status", [
    ({}, 0, 0),
    ({"temp_files_wiped": 4, "temp_wipe_status": 0}, 4, 0),
    ({"temp_files_wiped": 2, "temp_wipe_status": 5}, 2, 5),
])
def test_ane_runner_receipt_temp_wipe(raw, files, status):
    from selkie.backends.apple_ane.runner import AppleAneRunner

    artifact = emit_linear_chain((np.zeros((64, 64), dtype=np.float16),), spatial=32)
    ext = Mock()
    ext.compile_program.return_value = object()
    ext.open_episode.return_value = object()
    ext.close_episode.return_value = dict(
        wiped_slots=(0,), verified_zero=True, verify_zero_status=0, wiped_bytes=128,
        residency_detached=True, quarantine_triggered=False, live_models=1, live_iosurfaces=0,
        **raw,
    )
    runner = AppleAneRunner(ext=ext)
    compiled = runner.compile_artifact(artifact)
    if status:
        with pytest.raises(RuntimeError, match="ANE episode wipe failed"):
            with runner.open_episode(compiled):
                pass
        assert runner.quarantined
    else:
        with runner.open_episode(compiled) as session:
            pass
        assert session.receipt.temp_files_wiped == files
        assert session.receipt.temp_wipe_status == status

def test_coordinate_frames():
    standard, hadamard, orthogonal = CoordinateFrame
    tensor = FramedTensor("query", hadamard, 128)
    assert require_matching_frame(tensor, hadamard) is hadamard
    assert require_matching_frame(standard, standard) is standard
    for lhs, rhs in ((standard, tensor), (tensor, orthogonal),
                     (FramedTensor("a", standard, 32), FramedTensor("b", standard, 64))):
        with pytest.raises(ValueError, match="score.*lhs.*rhs"):
            require_matching_frame(lhs, rhs, op="score")
    with pytest.raises(ValueError):
        FramedTensor("key", hadamard, 64)
    with pytest.raises(TypeError):
        FramedTensor("key", "standard")
    with pytest.raises(TypeError):
        require_matching_frame("standard", standard)
