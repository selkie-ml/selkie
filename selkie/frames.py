"""Coordinate frame compatibility for transformed tensor operations."""
from dataclasses import dataclass
from enum import Enum


class CoordinateFrame(str, Enum):
    STANDARD = "standard"
    HADAMARD_128 = "hadamard_128"
    ORTHOGONAL_D = "orthogonal_d"


@dataclass(frozen=True, slots=True)
class FramedTensor:
    name: str
    frame: CoordinateFrame
    group_size: int = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not isinstance(self.frame, CoordinateFrame):
            raise TypeError("expected a tensor name and CoordinateFrame")
        if type(self.group_size) is not int or self.group_size < 0:
            raise ValueError("group_size must be a nonnegative integer")
        if self.frame is CoordinateFrame.HADAMARD_128 and self.group_size not in (0, 128):
            raise ValueError("HADAMARD_128 requires group_size 0 or 128")


def require_matching_frame(lhs: FramedTensor | CoordinateFrame, rhs: FramedTensor | CoordinateFrame,
                           *, op: str = "dot") -> CoordinateFrame:
    """Reject mixed bases and incompatible explicit group sizes before a contraction."""
    def tensor(value, side):
        if isinstance(value, CoordinateFrame):
            return FramedTensor(side, value)
        if isinstance(value, FramedTensor):
            return value
        raise TypeError(f"{op}: {side} must be a FramedTensor or CoordinateFrame")

    left, right = tensor(lhs, "lhs"), tensor(rhs, "rhs")
    if left.frame is not right.frame or (left.group_size and right.group_size
                                         and left.group_size != right.group_size):
        raise ValueError(f"{op}: incompatible coordinate frames or groups: lhs={left!r}, rhs={right!r}")
    return left.frame
