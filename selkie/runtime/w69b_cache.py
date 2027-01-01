"""OS-reported per-domain CPU cache geometry, shared by both CPU probe paths."""
import ctypes
from pathlib import Path
import platform


def parse_linux_cache_sysfs(cache_root):
    result = {}
    for path in sorted(Path(cache_root).glob("index*")):
        try:
            kind = (path / "type").read_text().strip()
            level = int((path / "level").read_text())
            size = (path / "size").read_text().strip().upper()
            scale = {"K": 1024, "M": 1 << 20, "G": 1 << 30}.get(size[-1:], 1)
            capacity = int(size[:-1] if scale > 1 else size) * scale
        except (OSError, ValueError):
            continue
        if level < 1 or capacity <= 0 or kind not in ("Instruction", "Data", "Unified"):
            continue
        if level == 1:
            if kind != "Data":
                result["l1i_bytes"] = capacity
            if kind != "Instruction":
                result["l1d_bytes"] = capacity
        elif kind != "Instruction":
            result[f"l{level}_bytes"] = capacity
        try:
            line = int((path / "coherency_line_size").read_text())
            if line > 0:
                result.setdefault("line_bytes", line)
        except (OSError, ValueError):
            pass
    return result


def parse_darwin_cache_sysctl(query_fn):
    result = {}
    for key in ("l1i", "l1d", "l2", "l3", "line"):
        names = (("hw.cachelinesize",) if key == "line" else
                 (f"hw.perflevel0.{key}cachesize", f"hw.{key}cachesize"))
        for name in names:
            try:
                size = int(query_fn(name) or 0)
            except (OSError, KeyError, ValueError):
                continue
            if size > 0:
                result[key + "_bytes"] = size
                break
    return result


def cache_geometry_detailed():
    if platform.system() != "Darwin":
        return parse_linux_cache_sysfs("/sys/devices/system/cpu/cpu0/cache")
    sysctl = ctypes.CDLL(None).sysctlbyname

    def query(name):
        value, length = ctypes.c_uint64(), ctypes.c_size_t(8)
        if not sysctl(name.encode(), ctypes.byref(value), ctypes.byref(length), None, 0):
            return value.value

    return parse_darwin_cache_sysctl(query)
