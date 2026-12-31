"""Static route capacity and histogram-sensitive costing for grouped contractions."""
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from math import isfinite
from typing import Literal


@dataclass(frozen=True, slots=True)
class WorkDomain:
    logical_elements: int
    issued_elements: int
    capacity_elements: int
    expanded_bytes: int
    reused_bytes: int
    reduction_extent: int
    exact_order: bool


Mode = Literal["raw", "packed_chunks", "resident"]
RAW_TILES = (8, 16, 32, 64)


def raw_tiles(mxu_dim: int) -> tuple[int, ...]:
    return tuple(t for t in RAW_TILES if t <= mxu_dim // 2)


@dataclass(frozen=True, slots=True)
class SegmentedWorkPrices:
    """Relative costs per issued row, per tile setup and per reserved row."""
    compute: float = 1.0
    bandwidth: float = 1.0
    tile_overhead: float = 2.0
    memory: float = 0.05

    def __post_init__(self):
        if any(not isfinite(x) or x < 0 for x in
               (self.compute, self.bandwidth, self.tile_overhead, self.memory)):
            raise ValueError("expected finite nonnegative segmented work prices")


@dataclass(frozen=True, slots=True)
class SegmentedWorkPlan:
    """Offsets index the stable sorted stream, or padded chunks in packed mode."""
    routes: int
    experts: int
    top_k: int
    tile_m: int
    counts: tuple[int, ...] | None
    permutation: tuple[int, ...] | None
    inverse_permutation: tuple[int, ...] | None
    offsets: tuple[int, ...] | None
    lengths: tuple[int, ...] | None
    active_segments: tuple[int, ...] | None
    capacity_tiles: int
    capacity_rows: int
    expected_tiles: float
    expected_issued_rows: float
    chunk_rows: int | None
    mode: Mode
    work_domain: WorkDomain
    chunk_experts: tuple[int, ...] | None = None


def capacity_tiles(routes: int, experts: int, tile_m: int) -> int:
    """The first tile costs one route per active expert, each extra costs T.

    Activating as many experts as possible and assigning all remaining
    routes to one of them attains this upper bound.
    """
    if any(type(x) is not int or x < 0 for x in (routes, experts)):
        raise ValueError("invalid route or expert count")
    if type(tile_m) is not int or tile_m <= 0:
        raise ValueError("invalid tile_m")
    active = min(routes, experts)
    return active + (routes - active) // tile_m if active else 0


@lru_cache(maxsize=512)
def _uniform_tiles(routes, experts, tile):
    """E * mean(ceil(X/T)) for X ~ Binomial(R, 1/E).

    Normalize relative probabilities from the mode outwards. Both tails
    decrease, so no factorials or exponentially small starting mass are needed.
    """
    if not routes or not experts:
        return 0.0
    if experts == 1:
        return float((routes + tile - 1) // tile)
    mode = (routes + 1) // experts
    mass = 1.0
    total = (mode + tile - 1) // tile
    p = 1.0
    for i in range(mode, 0, -1):
        p *= i * (experts - 1) / (routes - i + 1)
        mass += p
        total += p * ((i + tile - 2) // tile)
        if not p:
            break
    p = 1.0
    for i in range(mode, routes):
        p *= (routes - i) / ((i + 1) * (experts - 1))
        mass += p
        total += p * (i // tile + 1)
        if not p:
            break
    return min(float(capacity_tiles(routes, experts, tile)), experts * total / mass)


def plan_segmented_work(
    routes: int, experts: int, top_k: int, *,
    counts: Sequence[int] | None = None,
    route_ids: Sequence[int] | None = None,
    supported_tiles: tuple[int, ...] = RAW_TILES,
    mode: Mode = "raw",
    prices: SegmentedWorkPrices | None = None,
) -> SegmentedWorkPlan:
    if any(type(x) is not int or x < 0 for x in (routes, experts, top_k)) or not top_k:
        raise ValueError("invalid route, expert or top_k count")
    if mode not in ("raw", "packed_chunks", "resident"):
        raise ValueError("invalid segmented work mode")
    if not supported_tiles or any(type(t) is not int or t <= 0 or t % 8 for t in supported_tiles):
        raise ValueError("tile_m must be a positive multiple of eight")
    if counts is not None:
        counts = tuple(counts)
        if (len(counts) != experts or any(type(c) is not int or c < 0 for c in counts)
                or sum(counts) != routes):
            raise ValueError("invalid expert counts")
    order = inverse = offsets = lengths = active = chunk_experts = None
    if route_ids is not None:
        ids = tuple(route_ids)
        if len(ids) != routes or any(type(i) is not int or not 0 <= i < experts for i in ids):
            raise ValueError("invalid route length or expert ID")
        groups = [[] for _ in range(experts)]
        for index, expert in enumerate(ids):
            groups[expert].append(index)
        histogram = tuple(map(len, groups))
        if counts is not None and histogram != counts:
            raise ValueError("counts disagree with expert IDs")
        counts = histogram
        order = tuple(i for group in groups for i in group)
        positions = [0] * routes
        for rank, index in enumerate(order):
            positions[index] = rank
        inverse = tuple(positions)

    packed = mode == "packed_chunks"
    if packed and 8 not in supported_tiles:
        raise ValueError("packed chunks require eight-row tails")
    if counts is not None:
        active = tuple(i for i, c in enumerate(counts) if c)
        lengths = counts
        if packed:
            chunk_experts = tuple(i for i in active for _ in range(0, counts[i], 64))
            lengths = tuple((min(64, c - start) + 7) // 8 * 8
                            for c in counts for start in range(0, c, 64))
        offsets = tuple(accumulate(lengths, initial=0))[:-1]

    prices = prices or SegmentedWorkPrices()

    def price(tile):
        capacity = capacity_tiles(routes, experts, tile)
        expected = (_uniform_tiles(routes, experts, tile) if counts is None else
                    sum((c + tile - 1) // tile for c in counts))
        cost = expected * (tile * max(prices.compute, prices.bandwidth) + prices.tile_overhead)
        return cost + capacity * tile * prices.memory, tile, capacity, expected

    _, tile, capacity, expected = min(map(price, (8,) if packed else supported_tiles))
    # Count rows, with top_k as the ordered mixing reduction. Without a
    # histogram the static grid is the only guaranteed integral issue count.
    issued = capacity if counts is None else expected
    domain = WorkDomain(routes, issued * tile, capacity * tile, 0, 0, top_k, True)
    return SegmentedWorkPlan(
        routes, experts, top_k, tile, counts, order, inverse, offsets, lengths, active,
        capacity, capacity * tile, float(expected), float(expected * tile),
        64 if packed else None, mode, domain, chunk_experts)
