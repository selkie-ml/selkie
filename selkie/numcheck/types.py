"""Value contracts shared by numerical checks and adapter authors."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Callable, Literal, Protocol


class Tier(str, Enum):
    QUICK = "quick"
    STANDARD = "standard"
    EXHAUSTIVE = "exhaustive"


class AtomicPolicy(str, Enum):
    DETERMINISTIC = "deterministic"
    PERMUTATION_EQUIVALENT = "permutation_equivalent"
    BOUNDED_ATOMIC_SUM = "bounded_atomic_sum"


class ExitCode(IntEnum):
    PASS = 0
    NUMERICAL_FAIL = 1
    INVALID_CLI = 2
    INCOMPLETE_BUDGET = 3
    INFRA_ERROR = 4
    UNRESOLVED_ENV = 5


TimingQuality = Literal["exact", "estimated", "cold", "warm"]
Pairs = tuple[tuple[str, object], ...]
Shape = tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class TierBudget:
    wall_s: float
    compile_s: float
    max_new_compiles: int
    extra_static_shapes: int
    extra_static_s: float
    shrink_trials: int
    shrink_cap_s: float
    shrink_reserve_s: float
    report_reserve_s: float
    atomic_repeats: int


@dataclass(frozen=True, slots=True)
class CostReceipt:
    stage_s: float = 0.
    compile_ms: float = 0.
    graph_capture_ms: float = 0.
    upload_ms: float = 0.
    first_exec_ms: float = 0.
    warm_exec_ms: float = 0.
    warm_exec_p95_ms: float = 0.
    warm_exec_total_ms: float = 0.
    reference_ms: float = 0.
    comparison_ms: float = 0.
    download_ms: float = 0.
    wipe_ms: float = 0.
    wall_ms: float = 0.
    compile_count: int = 0
    launches: int = 0
    packed_cases: int = 0
    graph_recaptures: int = 0
    graph_exec_updates: int = 0
    cold_vs_warm: str = "warm"
    synchronization: str = "synchronous"
    timing_quality: TimingQuality = "exact"


@dataclass(frozen=True, slots=True)
class CheckRecord:
    name: str
    metric: float
    threshold: float
    passed: bool
    max_error: float = 0.
    tol_class: str = ""
    details: Pairs = ()


@dataclass(frozen=True, slots=True)
class FailureKey:
    op_name: str
    check_name: str
    failure_class: str
    boundary_class: str
    compile_key: str


@dataclass(frozen=True, slots=True)
class WorstCoord:
    output_index: int
    index: tuple[int, ...]
    candidate: float
    reference: float
    abs_err: float
    rel_err: float
    ulp: int
    kl_mbpb: float | None = None


@dataclass(frozen=True, slots=True)
class FailureAutopsy:
    failure_key: FailureKey
    worst_coord: WorstCoord
    cand_val: float
    ref_val: float
    abs_err: float
    rel_l2: float
    ulp: int
    kl_bpb: float | None
    kl_mbpb: float | None
    predicted_class: str
    evidence: tuple[CheckRecord, ...]


@dataclass(frozen=True, slots=True)
class ReproRecipe:
    version: int
    backend: str
    op_name: str
    tier: Tier
    seed: int
    shape: Shape
    lanes: tuple[int, ...]
    check_name: str
    failure_key: FailureKey
    boundary_class: str
    cli_command: str
    mutation: str | None = None
    arch: str | None = None
    checks: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CaseSpec:
    """Factories produce stateful operators on dictionaries of named arrays.

    make_inputs(seed, shape, lanes) returns (arrays, inactive_masks).
    Optional probes yield (check, observed, expected) for diagnosis.
    Mixed outputs declare policies by name. atomic_inputs(inputs, reference)
    supplies independent checker arguments for each nondeterministic output.
    """
    name: str
    family: str
    atomic_policy: AtomicPolicy
    check_kinds: tuple[str, ...]
    default_shape: Shape
    make_inputs: Callable
    make_candidate: Callable
    make_reference: Callable
    surrogate_primal: Callable | None = None
    metadata: Pairs = ()
    probes: Callable | None = None
    output_policies: tuple[tuple[str, AtomicPolicy], ...] = ()
    atomic_inputs: Callable | None = None

    def __post_init__(self):
        if not self.name or not all(isinstance(x, tuple) for x in (
                self.check_kinds, self.default_shape, self.metadata, self.output_policies)):
            raise ValueError("expected named case with tuple fields")
        if len(dict(self.default_shape)) != len(self.default_shape):
            raise ValueError("duplicate shape parameter")
        if len(dict(self.output_policies)) != len(self.output_policies):
            raise ValueError("duplicate output policy")
        hash((self.check_kinds, self.default_shape, self.metadata, self.output_policies))


class BackendAdapter(Protocol):
    """Expose cumulative compile_count and graph_recaptures for replay checks.

    These counters may live on the prepared callable, adapter or in info().
    A backend with no compiler or capture facility may omit them.
    """
    name: str

    def available(self) -> bool: ...
    def info(self) -> dict: ...

    def run_case(self, spec: CaseSpec, *, shape: dict, arch: str | None,
                 cold: bool) -> Callable:
        """Prepare once and return a reusable callable on named arrays."""
        ...


@dataclass(frozen=True, slots=True)
class NumcheckReport:
    schema_version: int
    ok: bool
    status: Literal["pass", "fail", "skipped_due_to_budget", "infra_error", "UNRESOLVED_ENV"]
    exit_code: ExitCode
    tier: Tier
    backend: str
    seed: int
    cost: CostReceipt
    cases: tuple[dict, ...]
    failures: tuple[FailureKey, ...]
    autopsies: tuple[FailureAutopsy, ...]
    repros: tuple[ReproRecipe, ...]
    skipped: tuple[str, ...]
    checks_summary: dict
