"""Static, round-local reservations for last-tile-wins reductions."""
from dataclasses import dataclass
from typing import Iterable

from ..contracts import require


STRIDE = 32  # 128 bytes per uint32 counter
USABLE_WORDS = 393_216
BACKING_WORDS = USABLE_WORDS + 1  # 12,288 128-byte slots plus 1 tail counter word (idx 393,216)
SLOTS_PER_SLAB = USABLE_WORDS // STRIDE


@dataclass(frozen=True, slots=True)
class CounterReservation:
    slab_id: int
    base_word: int
    slots: int
    stride: int = STRIDE

    @property
    def end_word(self) -> int:
        return self.base_word + self.slots * self.stride

    def __post_init__(self):
        require(all(type(x) is int for x in (self.slab_id, self.base_word, self.slots, self.stride))
                and self.slab_id >= 0 and self.base_word >= 0 and self.base_word % STRIDE == 0
                and self.stride == STRIDE and self.slots > 0 and self.end_word <= USABLE_WORDS,
                "invalid LTW counter alignment or slab bounds")


def verify_reservations(reservations: Iterable[CounterReservation]) -> None:
    """A slab is cleared once per round, so even serial launches cannot reuse slots."""
    spans = tuple(reservations)
    require(all(type(span) is CounterReservation for span in spans), "expected counter reservations")
    previous = None
    for span in sorted(spans, key=lambda r: (r.slab_id, r.base_word)):
        require(previous is None or previous.slab_id != span.slab_id
                or previous.end_word <= span.base_word, "overlapping counter reservations")
        previous = span


class CounterAllocator:
    """Plan the entire round before dispatch. Each slab ID is a fresh clear epoch."""

    @staticmethod
    def allocate(requests: Iterable[int]) -> tuple[CounterReservation, ...]:
        slab = cursor = 0
        result = []
        for slots in requests:
            require(type(slots) is int and 0 < slots <= SLOTS_PER_SLAB,
                    "invalid or oversized LTW counter request")
            if cursor + slots > SLOTS_PER_SLAB:
                cursor = 0
                slab += 1
            result.append(CounterReservation(slab, cursor * STRIDE, slots))
            cursor += slots
        verify_reservations(result)
        return tuple(result)


def paired_qkv_arrivals(splits: int, nq: int = 6552) -> tuple[int, ...]:
    """Invert every launched panel, including inactive rows and the Q singles."""
    require(type(splits) is int and splits in (2, 3, 4, 6), "invalid paired QKV split count")
    require(type(nq) is int and nq in (3480, 6552), "invalid paired QKV width")
    q_end = (nq + 63) // 64
    k_end, total = q_end + 16, q_end + 32
    arrivals = [0] * total
    for tile in range(total):
        # K and V start on odd global indices. Pair parity restarts at each plane.
        start = 0 if tile < q_end else q_end if tile < k_end else k_end
        leader = tile if 48 <= tile < q_end else tile - (tile - start) % 2
        arrivals[leader] += splits
    return tuple(arrivals)


def verify_paired_qkv(arrivals: Iterable[int], splits: int, nq: int = 6552) -> None:
    """Check against the plane layout independently of the producer inversion."""
    require(type(splits) is int and splits in (2, 3, 4, 6), "invalid paired QKV split count")
    require(type(nq) is int and nq in (3480, 6552), "invalid paired QKV width")
    singles = (nq + 63) // 64 - 48
    counts = tuple(arrivals)
    pair = (2 * splits, 0)
    expected = pair * 24 + (splits,) * singles + pair * 8 + pair * 8
    require(counts == expected and all(type(c) is int for c in counts),
            "invalid paired QKV counter arrivals or nonzero unused slot")
