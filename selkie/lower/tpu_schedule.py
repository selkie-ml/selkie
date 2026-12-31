"""Finite TPU schedule overlays. Rates belong to the device profile."""
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
import json

from ..contracts import require
from ..schedule import TPU_MXU_DIMS, schedule_arch
from ..target import TargetProfile


@dataclass(frozen=True, slots=True)
class TpuSchedule:
    kernel: str
    tile_m: int
    tile_n: int
    tile_k: int
    buffers: int
    split_k: int
    vmem_limit_bytes: int
    accumulate_dtype: str
    reduction: str
    phases: tuple[str, ...]

    def __post_init__(self):
        require(all(type(i) is int and i > 0 for i in (
            self.tile_m, self.tile_n, self.tile_k, self.buffers, self.split_k, self.vmem_limit_bytes))
            and self.tile_m % 8 == self.tile_n % 128 == self.tile_k % 128 == 0
            and self.vmem_limit_bytes <= 48 << 20, "invalid TPU launch geometry")
        require(self.buffers in (1, 2) and self.accumulate_dtype in ("int32", "float32")
                and self.reduction in ("ordered", "vmem_fuse", "two_stage")
                and type(self.phases) is tuple and self.phases, "invalid TPU reduction or pipeline")


@dataclass(frozen=True, slots=True)
class TpuScheduleTable:
    version: int
    arch: str
    mxu_dim: int
    ltw_enabled: bool
    default_vmem_limit_bytes: int
    max_vmem_limit_bytes: int
    dense_tiles: tuple[tuple[int, int, int], ...]
    flash_tiles: tuple[tuple[int, int], ...]
    moe_tiles: tuple[tuple[int, int, int], ...]
    delta_chunks: tuple[int, ...]
    index_tiles: tuple[int, ...]
    buffers: tuple[int, ...]
    split_k: tuple[int, ...]


@cache
def _table(arch):
    require(arch in TPU_MXU_DIMS, "unknown TPU architecture")
    raw = json.loads(files("selkie").joinpath("tables", f"tpu_{arch}.json").read_text("utf-8"))
    for key in ("dense_tiles", "flash_tiles", "moe_tiles"):
        raw[key] = tuple(map(tuple, raw[key]))
    for key in ("delta_chunks", "index_tiles", "buffers", "split_k"):
        raw[key] = tuple(raw[key])
    table = TpuScheduleTable(**raw)
    require(table.version == 1 and table.arch == arch and table.ltw_enabled is False
            and table.mxu_dim == TPU_MXU_DIMS[arch]
            and table.default_vmem_limit_bytes == 16 << 20
            and table.max_vmem_limit_bytes == (48 if arch == "v6e" else 16) << 20,
            "invalid TPU schedule overlay")
    for m, *widths in table.dense_tiles + table.moe_tiles + table.flash_tiles:
        require(m > 0 and m % 8 == 0 and all(n > 0 and n % 128 == 0 for n in widths),
                "unaligned TPU tile")
    return table


def load_tpu_v1(profile_or_arch: TargetProfile | str) -> TpuScheduleTable:
    if isinstance(profile_or_arch, str):
        return _table(profile_or_arch.removeprefix("tpu_"))
    caps = profile_or_arch.tpu
    table = _table(schedule_arch(profile_or_arch))
    require(caps is not None and caps.mxu_dim == table.mxu_dim
            and caps.mosaic_limit_bytes <= table.max_vmem_limit_bytes,
            "TPU profile disagrees with overlay")
    return table


def resolve_vmem_limit(target: TargetProfile | str = "v6e", override_bytes: int | None = None) -> int:
    """Resolve the exclusive Mosaic limit independently of any kernel reservation."""
    if isinstance(target, str):
        arch = target.removeprefix("tpu_")
        family, sep, count = arch.rpartition("_")
        if sep and count.isdecimal() and int(count) > 0:
            arch = family
        table = _table(arch)
        cap = table.max_vmem_limit_bytes
    else:
        if not isinstance(target, TargetProfile) or target.tpu is None:
            raise ValueError("expected a TPU target")
        table = _table(schedule_arch(target))
        cap = min(table.max_vmem_limit_bytes, target.tpu.mosaic_limit_bytes)
    if override_bytes is None:
        return min(table.default_vmem_limit_bytes, cap)
    if type(override_bytes) is not int or not 0 < override_bytes <= cap:
        raise ValueError(f"VMEM limit must be a positive integer <= {cap} bytes")
    return override_bytes
