"""Canonical frozen, unslotted 20-field Schedule shared by Selkie and Metal Forge."""
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Schedule:
    tile_m: int = 16
    tile_n: int = 64
    tile_k: int = 256
    split_k: int = 1
    panels_per_tg: int = 1
    simdgroups: int = 4
    vec_bits: int = 128
    prefetch_stages: int = 0
    double_buffer_x: bool = True
    sram_stage: bool = True
    layout: str = "auto"
    matmul_engine: str = "auto"
    route_mode: str = "sorted"
    max_run_len: int = 4
    epilogue_mode: str = "auto"
    sync_mode: str = "none"
    grid_mode: str = "2d"
    interleaved: bool = False
    down_aligned: bool = False
    channels_per_tg: int = 4

    def __post_init__(self):
        if any(type(getattr(self, f.name)) is not f.type for f in fields(self)):
            raise ValueError("Schedule fields must have their declared types")
        if self.grid_mode not in ("2d", "flat") or self.channels_per_tg not in (4, 8):
            raise ValueError("Expected 2d or flat dispatch and four or eight channels per group")
