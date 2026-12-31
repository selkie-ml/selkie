"""TPU execution metadata. The portable proof contains no backend objects."""
from dataclasses import dataclass

from ..contracts import OrderPolicy
from ..sim import TpuStage
from .physical_ir import LaunchPolicy, PhysicalPlan
from .tpu_schedule import TpuSchedule


@dataclass(frozen=True, slots=True)
class TpuKernelLaunch:
    family: str
    op_ids: tuple[str, ...]
    grid: tuple[int, ...]
    semantics: tuple[str, ...]
    schedule: TpuSchedule
    vmem_bytes: int
    dependencies: tuple[int, ...]
    numeric: OrderPolicy
    policy: LaunchPolicy = LaunchPolicy()
    weight_layouts: tuple[tuple[str, str], ...] = ()
    budget: int | None = None
    live_outputs: tuple[tuple[str, int], ...] = ()  # External SSA name and logical bytes.


@dataclass(frozen=True, slots=True)
class TpuExecutionPlan:
    portable: PhysicalPlan
    launches: tuple[TpuKernelLaunch, ...]
    stages: tuple[TpuStage, ...]
    peak_vmem_bytes: int
    host_ple_bytes: int
    scratch_bytes: int = 0
    glue: bool = False
