"""Selection and explicit opt-in for Core IR execution policies."""
from dataclasses import dataclass

from selkie.contracts import OrderPolicy
from selkie.core_ir.executable_refinement import ExecutionPolicy, RefinedExecPlan, refine_core_graph


POLICY_CHOICES: tuple[str, ...] = tuple(p.value for p in ExecutionPolicy)
DEFAULT_EXECUTION_POLICY: ExecutionPolicy = ExecutionPolicy.BOUNDED


@dataclass(frozen=True, slots=True)
class ExecutionPolicyConfig:
    policy: ExecutionPolicy
    allow_fast_opt_in: bool
    forbid_fp_reassociation: bool
    source: str

    def __post_init__(self):
        if self.source not in ("default", "cli", "env", "api"):
            raise ValueError("invalid execution policy source")
        if not isinstance(self.policy, ExecutionPolicy):
            raise ValueError("expected an ExecutionPolicy")
        parse_execution_policy(self.policy, allow_fast_opt_in=self.allow_fast_opt_in)
        if self.forbid_fp_reassociation is not (self.policy is ExecutionPolicy.EXACT):
            raise ValueError("inconsistent FP reassociation policy")


def parse_execution_policy(value, *, allow_fast_opt_in=False) -> ExecutionPolicy:
    if type(allow_fast_opt_in) is not bool:
        raise ValueError("allow_fast_opt_in must be a boolean")
    if isinstance(value, ExecutionPolicy):
        policy = value
    elif type(value) is str and value in POLICY_CHOICES:
        policy = ExecutionPolicy(value)
    else:
        raise ValueError(f"invalid execution policy {value!r}, expected one of {POLICY_CHOICES}")
    if policy is ExecutionPolicy.FAST and not allow_fast_opt_in:
        raise ValueError("--execution-policy fast requires --allow-fast-execution (allow_fast_opt_in=True)")
    return policy


def select_default_policy(graph=None) -> ExecutionPolicy:
    """Use exact if any node in the graph, regions or visit templates requires it."""
    if graph is not None:
        for node in graph.nodes:
            if node.meta.order_policy is OrderPolicy.EXACT or any(
                    select_default_policy(r) is ExecutionPolicy.EXACT for r in node.regions):
                return ExecutionPolicy.EXACT
        if graph.visit_templates and any(select_default_policy(t.body) is ExecutionPolicy.EXACT
                                         for t in graph.visit_templates.templates):
            return ExecutionPolicy.EXACT
    return DEFAULT_EXECUTION_POLICY


def resolve_execution_policy(raw=None, *, allow_fast_opt_in=False, graph=None,
                             source=None) -> ExecutionPolicyConfig:
    if source is None:
        source = "default" if raw is None else "api"
    policy = parse_execution_policy(select_default_policy(graph) if raw is None else raw,
                                    allow_fast_opt_in=allow_fast_opt_in)
    return ExecutionPolicyConfig(policy, allow_fast_opt_in, policy is ExecutionPolicy.EXACT, source)


def register_execution_policy_args(parser) -> None:
    parser.add_argument("--execution-policy", choices=POLICY_CHOICES, default=None,
                        help="Default bounded where sound. exact forbids FP reassociation. "
                             "fast requires --allow-fast-execution.")
    parser.add_argument("--allow-fast-execution", action="store_true",
                        help="Explicitly opt in to fast execution")


def policy_config_from_args(args, *, graph=None) -> ExecutionPolicyConfig:
    raw = getattr(args, "execution_policy", None)
    return resolve_execution_policy(raw, allow_fast_opt_in=getattr(args, "allow_fast_execution", False),
                                    graph=graph, source="cli" if raw is not None else "default")


def refine_with_policy(graph, config: ExecutionPolicyConfig, *, env=None, counts=None,
                       enable_fusion=True, enable_arena_reuse=True, alignment_bytes=64,
                       allow_boundary=False) -> RefinedExecPlan:
    return refine_core_graph(graph, policy=config.policy, allow_fast_opt_in=config.allow_fast_opt_in,
                             env=env, counts=counts, enable_fusion=enable_fusion,
                             enable_arena_reuse=enable_arena_reuse, alignment_bytes=alignment_bytes,
                             allow_boundary=allow_boundary)
