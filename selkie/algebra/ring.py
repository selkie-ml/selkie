"""Bounded credit proof for a persistent, single-producer, multi-reader ring."""
from __future__ import annotations

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter


@dataclass(frozen=True, slots=True)
class RingRole:
    """Additional waits within one generation, by role name."""
    name: str
    waits_for: tuple[str, ...] = ()

    def __post_init__(self):
        if (type(self.name) is not str or not self.name or type(self.waits_for) is not tuple
                or any(type(name) is not str or not name for name in self.waits_for)):
            raise ValueError("invalid ring role")


@dataclass(frozen=True, slots=True)
class RingStep:
    """The producer's hardware-visible position, carried across tiles."""
    cursor: int = 0
    parity: int = 0

    def advance(self, stages, flip):
        if self.cursor + 1 == stages:
            return RingStep(0, self.parity ^ int(flip))
        return RingStep(self.cursor + 1, self.parity)


@dataclass(frozen=True, slots=True)
class RingProtocol:
    """Roles are the producer followed by one role per reader warp.

    Transaction bytes are per iteration. An explicit arrival trace can model
    uneven transfers. By default the final arrival completes the transfer.
    """
    stages: int
    k_iters: int
    persistent_tiles: int = 3
    arrivals_per_iter: int = 1
    tx_bytes: int = 0
    readers: int = 2
    roles: tuple[RingRole, ...] = ()
    arrival_bytes: tuple[int, ...] | None = None
    flip_on_wrap: bool = True
    reset_parity_on_tile: bool = False
    skip_short_k: bool = False
    warp_skew: int = 0
    release_on_exit: bool = True
    dup_arrive: bool = False
    max_steps: int = 100_000


@dataclass(slots=True)
class _Slot:
    full_parity: int = 1
    empty_parity: int = 0
    owner: str = "empty"
    generation: int = -1
    arrived: int = 0
    readers_left: int = 0
    tx_bytes: int = 0


def _reader_order(p):
    # Every reuse edge targets an earlier generation, so a cycle must lie
    # entirely within one generation. All readers implicitly wait on full.
    if not p.roles:
        return range(p.readers)
    names = {role.name: i for i, role in enumerate(p.roles)}
    if len(names) != len(p.roles) or len(names) != p.readers + 1:
        raise ValueError("expected one producer and distinct reader roles")
    graph = TopologicalSorter()
    for i, role in enumerate(p.roles):
        if any(name not in names for name in role.waits_for):
            raise ValueError("unknown wait dependency")
        graph.add(i, *(names[name] for name in role.waits_for))
        if i:
            graph.add(i, 0)
    try:
        return tuple(i - 1 for i in graph.static_order() if i)
    except CycleError as exc:
        raise ValueError("ring wait dependency cycle") from exc


def verify_ring_credits(protocol: RingProtocol) -> None:
    """Execute maximal prefetch, then oldest-first consumption and a tile drain.

    Independent readers commute until their common release. Delaying reads
    until the last available credit exercises the earliest legal slot reuse.
    """
    p = protocol
    s, k = p.stages, p.k_iters
    flags = (p.flip_on_wrap, p.reset_parity_on_tile, p.skip_short_k, p.release_on_exit, p.dup_arrive)
    if (any(type(x) is not bool for x in flags)
            or any(type(x) is not int or x < 1 for x in (s, p.readers, p.persistent_tiles, p.arrivals_per_iter))
            or any(type(x) is not int or x < 0 for x in (k, p.tx_bytes, p.max_steps))
            or type(p.roles) is not tuple or any(type(role) is not RingRole for role in p.roles)
            or p.arrival_bytes is not None and type(p.arrival_bytes) is not tuple
            or type(p.warp_skew) is not int):
        raise ValueError("invalid ring geometry")
    n_arrivals = p.arrivals_per_iter if p.arrival_bytes is None else len(p.arrival_bytes)
    steps = sum(1 + len(role.waits_for) for role in p.roles)
    steps += p.persistent_tiles * (s + 1 + k * (2 + n_arrivals + p.dup_arrive + 2*p.readers))
    if steps > p.max_steps or p.readers + p.arrivals_per_iter > p.max_steps:
        raise ValueError("ring exploration bound exhausted")
    order = _reader_order(p)
    arrivals = p.arrival_bytes
    if arrivals is None:
        arrivals = (0,) * (p.arrivals_per_iter - 1) + (p.tx_bytes,)
    if (len(arrivals) > p.max_steps or any(type(n) is not int or n < 0 for n in arrivals)):
        raise ValueError("invalid arrival trace")
    if p.dup_arrive:
        arrivals += arrivals[:1]

    slots = [_Slot() for _ in range(s)]
    acquired = released = 0
    position = RingStep()

    def consume(exit_step):
        nonlocal released
        slot = slots[released % s]
        if slot.owner != "full" or slot.full_parity != ((released // s) & 1):
            raise ValueError("reader waited on stale full parity")
        slot.owner = "read"
        for warp in order:
            step = released + (p.warp_skew if warp else 0)
            if slots[step % s] is not slot or step != slot.generation:
                raise ValueError("reader warp generation mismatch")
            if not exit_step or p.release_on_exit:
                slot.readers_left -= 1
        if slot.readers_left:
            raise ValueError("exit leaked reader credit")
        slot.empty_parity = slot.full_parity ^ 1
        slot.owner = "empty"
        released += 1
        if not 0 <= acquired - released <= s:
            raise ValueError("ring credit underflow")

    for tile in range(p.persistent_tiles):
        if tile and p.reset_parity_on_tile:
            position = RingStep(position.cursor, 0)
        for _ in range(k):
            if acquired - released == s:
                consume(False)
            slot = slots[position.cursor]
            if slot.owner != "empty" or slot.readers_left:
                raise ValueError("producer overwrite before all readers released")
            if position.parity != slot.empty_parity or position.parity != ((acquired // s) & 1):
                raise ValueError("stale empty parity at acquisition")
            slot.owner = "fill"
            slot.generation = acquired
            slot.arrived = slot.tx_bytes = 0
            acquired += 1
            if not 0 <= acquired - released <= s:
                raise ValueError("ring credit overflow")
            for n in arrivals:
                slot.arrived += 1
                slot.tx_bytes += n
                if slot.arrived > p.arrivals_per_iter:
                    raise ValueError("excess producer arrival")
            if slot.arrived != p.arrivals_per_iter or slot.tx_bytes != p.tx_bytes:
                raise ValueError("incomplete arrivals or transaction byte mismatch")
            slot.full_parity = position.parity
            slot.readers_left = p.readers
            slot.owner = "full"
            position = position.advance(s, p.flip_on_wrap)
            if position.parity != ((acquired // s) & 1):
                raise ValueError("missing parity flip on wrap")

        if not (p.skip_short_k and k < s):
            while released < acquired:
                consume(released + 1 == acquired)
        if acquired != released or any(slot.owner != "empty" for slot in slots):
            raise ValueError("tile drain left pending full slots")


def verify_ring_suite():
    for stages in range(2, 6):
        for k in (0, 1, stages - 1, stages, stages + 1, 2 * stages + 1):
            verify_ring_credits(RingProtocol(stages, k, arrivals_per_iter=2, tx_bytes=128))
