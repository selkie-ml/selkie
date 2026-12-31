"""Portable decoding contracts. A verify transaction owns all pending rows."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from math import isfinite
from typing import Callable, Literal, Protocol, Sequence, runtime_checkable

import numpy as np

from selkie.contracts import StaticIsolationProof


class DecodeMode(str, Enum):
    GREEDY = "greedy"
    COUPLED = "coupled"
    REJECTION = "rejection"


@dataclass(frozen=True)
class SamplingConfig:
    mode: DecodeMode = DecodeMode.GREEDY
    temperature: float = .8
    top_p: float = .95
    seed: int = 0
    terminal_ids: tuple[int, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "mode", DecodeMode(self.mode))
        object.__setattr__(self, "terminal_ids", tuple(self.terminal_ids))
        if not isfinite(self.temperature) or self.temperature < 0 or (
            self.mode != DecodeMode.GREEDY and self.temperature == 0
        ):
            raise ValueError("Sampling requires positive finite temperature")
        if not 0 < self.top_p <= 1:
            raise ValueError("Invalid nucleus probability")


@dataclass(frozen=True)
class RoundCostModel:
    verify_ms: dict[int, float]
    draft_ms: dict[int, float]
    cpu_t0_ms: float = .04
    native_r3_ms: dict[int, float] | None = None

    def __post_init__(self):
        if 1 not in self.verify_ms or any(
            m < 1 or not isfinite(t) or t <= 0 for m, t in self.verify_ms.items()
        ):
            raise ValueError("Expected positive verify times including serial decoding")
        if any(not isfinite(t) or t < 0 for t in (*self.draft_ms.values(), self.cpu_t0_ms)):
            raise ValueError("Invalid planning cost")
        if self.native_r3_ms is not None and any(
            m < 1 or not isfinite(t) or t <= 0 for m, t in self.native_r3_ms.items()
        ):
            raise ValueError("Expected positive native R3 round times")


DEFAULT_ROUND_COSTS = RoundCostModel(
    {1: 11.82, 2: 12.46, 4: 13.79, 8: 16.02, 12: 21.48, 16: 27.26},
    {4: 1.63, 8: 1.58, 12: 1.58},
)


@lru_cache(maxsize=8)
def _legacy_alias(name, replacement):
    """Qualified names predate configurable targets. They always use the single default."""
    import warnings
    warnings.warn(f"{name} is deprecated. Use {replacement} instead.",
                  DeprecationWarning, stacklevel=3)


def __getattr__(name):
    # Compatibility for the old DEVICE_TARGET_COSTS spelling.
    device, _, family = name.removesuffix("_COSTS").partition("_")
    if (name.endswith("_COSTS") and name.isupper() and family.isalpha()
            and device.isalnum() and any(c.isdigit() for c in device)):
        _legacy_alias(name, "DEFAULT_ROUND_COSTS")
        return DEFAULT_ROUND_COSTS
    raise AttributeError(name)


@dataclass(frozen=True)
class Capabilities:
    vocab_size: int
    terminal_ids: tuple[int, ...]
    verify_widths: tuple[int, ...]
    max_draft_depth: int
    max_support: int
    relay: Literal["none", "markov", "scan", "parallel"]


@dataclass(frozen=True)
class DraftRow:
    ids: np.ndarray
    logits: np.ndarray
    lse: float


_UNIT = np.frombuffer(np.ones(1).tobytes(), np.float64)


@dataclass(frozen=True, slots=True)
class OfferLaw:
    """Conditional distribution fixed before drawing this sibling."""
    ids: np.ndarray
    probs: np.ndarray
    kind: Literal["categorical", "dirac"] = "categorical"

    @classmethod
    def dirac(cls, token: int) -> OfferLaw:
        return cls(np.array([token], dtype=np.intp), _UNIT, "dirac")


@dataclass(frozen=True, slots=True)
class CandidateTree:
    """Row zero consumes the pending root. Law keys are paths after it.

    Width is a capacity. A terminal or exhausted frontier may use fewer rows.
    """
    tokens: tuple[int, ...]
    parents: tuple[int, ...]
    laws: dict[tuple[int, ...], list[OfferLaw]]
    width: int
    route: str
    forecast_el: float
    source_tags: tuple[str, ...] = ()

    @property
    def paths(self) -> tuple[tuple[int, ...], ...]:
        result = [()]
        for i in range(1, len(self.tokens)):
            result.append(result[self.parents[i]] + (self.tokens[i],))
        return tuple(result)


def validate_tree(tree: CandidateTree, vocab_size: int, terminal_ids: Sequence[int]) -> None:
    """Check row addressing before handing indices to a target adapter."""
    if not 0 < len(tree.tokens) == len(tree.parents) <= tree.width or tree.parents[0] != -1:
        raise ValueError("Expected one root with parent -1 and one parent per row within width")
    edges = set()
    for i, (token, parent) in enumerate(zip(tree.tokens, tree.parents)):
        if not isinstance(token, (int, np.integer)) or not 0 <= token < vocab_size:
            raise ValueError("Token outside vocabulary")
        if not isinstance(parent, (int, np.integer)):
            raise ValueError("Expected an integer parent")
        if i == 0:
            continue
        if not 0 <= parent < i:
            raise ValueError("Non-topological parent")
        if tree.tokens[parent] in terminal_ids:
            raise ValueError("Terminal nodes cannot have children")
        if (parent, token) in edges:
            raise ValueError("Duplicate sibling")
        edges.add((parent, token))


@dataclass(frozen=True)
class Decision:
    """The final emitted token is the pending root, outside path_nodes."""
    path_nodes: tuple[int, ...]
    emitted: tuple[int, ...]
    bonus: int
    terminal: bool
    matched: int
    mass_error: float = 0.
    kl_mbpb: float = 0.


@dataclass(frozen=True)
class RelayResult:
    prefix_tokens: tuple[int, ...]
    rows: tuple[DraftRow, ...]


@dataclass(frozen=True)
class RoundTelemetry:
    route: str
    width: int
    forecast_el: float
    matched: int
    emitted: int
    cost_ms: float
    mass_error: float = 0.
    kl_mbpb: float = 0.
    tier0_cpu_us: float = field(default=0.0, compare=False)


@dataclass
class EpisodeTelemetry:
    rounds: list[RoundTelemetry] = field(default_factory=list)


@dataclass(frozen=True)
class WipeReceipt:
    wiped_bytes: int
    all_zero: bool
    cross_episode_matches: int
    proof: StaticIsolationProof | None = None


@runtime_checkable
class TargetAdapter(Protocol):
    """commit_path consumes the handle and returns taps for committed rows."""
    capabilities: Capabilities

    def cost_model(self, ctx_len: int) -> RoundCostModel: ...
    def embed_proj(self, token_ids: Sequence[int]) -> np.ndarray: ...
    def verify_tree(self, tree: CandidateTree, *, return_taps: bool,
                    return_argmax: bool) -> tuple[object, np.ndarray]: ...
    def commit_path(self, handle: object, path_nodes: tuple[int, ...],
                    emitted: tuple[int, ...]) -> object: ...
    def abort_verify(self, handle: object) -> None: ...
    def wipe(self) -> WipeReceipt: ...


@runtime_checkable
class DraftAdapter(Protocol):
    """Round-local draft rows remain valid until release_round."""
    capabilities: Capabilities
    supports_prefix_relay: bool

    def on_prefill(self, prompt_ids: Sequence[int], prefill_taps: object, shortlist: object) -> None: ...
    def on_target_commit(self, emitted_tokens: Sequence[int], commit_taps: object,
                         shortlist: object) -> None: ...
    def prepare_round(self, root: int, pos: int, shortlist: object) -> Callable[[tuple[int, ...]], DraftRow]: ...
    def relay_from_prefix(self, root: int, prefix_tokens: tuple[int, ...], max_m: int,
                          pos: int, shortlist: object) -> RelayResult: ...
    def release_round(self) -> None: ...
    def wipe(self) -> WipeReceipt: ...
