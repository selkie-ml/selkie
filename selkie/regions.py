"""Byte views and dependency declarations for a bounded DAG of launches."""
from dataclasses import dataclass
from itertools import combinations
from math import isfinite

from .contracts import require
from .ir import AccessMode


@dataclass(frozen=True, slots=True)
class View:
    """Union of count half-open byte intervals in a backing allocation."""
    tensor: str
    offset: int
    length: int
    count: int = 1
    pitch: int = 0
    alias_group: str = ""
    dynamic: bool = False

    def __post_init__(self):
        require(type(self.tensor) is str and self.tensor and type(self.alias_group) is str
                and type(self.dynamic) is bool, "invalid backing allocation")
        require(all(type(x) is int for x in (self.offset, self.length, self.count, self.pitch))
                and self.offset >= 0 and self.length > 0 and self.count > 0 and self.pitch >= 0
                and (self.count == 1 or self.pitch >= self.length), "invalid byte view")

    @property
    def end(self):
        return self.offset + (self.count - 1) * self.pitch + self.length

    @property
    def allocation(self):
        return self.alias_group or self.tensor

    def overlaps(self, other: "View") -> bool:
        if self.tensor != other.tensor and self.allocation != other.allocation:
            return False
        if self.dynamic or other.dynamic:
            return True  # an unresolved gather may touch the whole backing
        if self.end <= other.offset or other.end <= self.offset:
            return False
        a, b = sorted((self, other), key=lambda v: v.count)
        if b.count == 1:
            return True
        # For each interval of a, locate the first interval of b ending after
        # its start. With equal pitches the relative offset never changes.
        if a.pitch == b.pitch:
            delta = (a.offset - b.offset) % b.pitch
            return delta < b.length or b.pitch - delta < a.length
        for i in range(a.count):
            start = a.offset + i * a.pitch
            j = max(0, (start - b.offset - b.length) // b.pitch + 1)
            if j < b.count and b.offset + j * b.pitch < start + a.length:
                return True
        return False


@dataclass(frozen=True, slots=True)
class Effect:
    view: View
    access: AccessMode

    def __post_init__(self):
        require(type(self.view) is View and type(self.access) is AccessMode, "invalid region effect")

    def conflicts(self, other: "Effect") -> bool:
        writes = self.access is not AccessMode.READ or other.access is not AccessMode.READ
        return writes and self.view.overlaps(other.view)


def verify_siblings(effects: tuple[tuple[Effect, ...], ...]) -> None:
    """Check all RAW, WAR and WAW pairs. Atomic increments also write."""
    for left, right in combinations(effects, 2):
        for a in left:
            for b in right:
                require(not a.conflicts(b), f"overlapping sibling effects on {a.view.allocation}")


@dataclass(frozen=True, slots=True)
class RegionOpSpec:
    op_id: str
    bindings: tuple[tuple[str, View], ...] = ()
    depends_on: tuple[str, ...] = ()
    lpt_cost_us: float = 0.0

    def __post_init__(self):
        require(type(self.op_id) is str and self.op_id and type(self.depends_on) is tuple
                and all(type(key) is str and key for key in self.depends_on)
                and len(set(self.depends_on)) == len(self.depends_on), "invalid region dependencies")
        require(type(self.bindings) is tuple and all(
            type(b) is tuple and len(b) == 2 and type(b[0]) is str and b[0] and type(b[1]) is View
            for b in self.bindings) and len(dict(self.bindings)) == len(self.bindings),
            "invalid or duplicate region bindings")
        require(type(self.lpt_cost_us) in (int, float) and isfinite(self.lpt_cost_us)
                and self.lpt_cost_us >= 0, "invalid region launch cost")


@dataclass(frozen=True, slots=True)
class RegionSpec:
    ops: tuple[RegionOpSpec, ...]

    def __post_init__(self):
        require(type(self.ops) is tuple and 2 <= len(self.ops) <= 12
                and all(type(op) is RegionOpSpec for op in self.ops), "expected 2 to 12 region ops")
        names = {op.op_id for op in self.ops}
        require(len(names) == len(self.ops) and all(set(op.depends_on) <= names for op in self.ops),
                "duplicate op or unknown dependency")
