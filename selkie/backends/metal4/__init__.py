"""Whole-round Metal runner with lazy device and MLX access."""
from .buckets import (
    CapturedOp, ScratchArenaPlanner, SiblingConfig, build_target_draft_synthetic_buckets,
    capture_graph_to_execution_plan, reference_synthetic_round,
)
from .build_ext import load_metal4_ext, metal4_ext_available
from .compile_model import (
    CompiledMetal4Model, Metal4ModelEpisode, Metal4ModelRunner, compile_model_metal4,
)
from .dsl_materialize import materialize_model_metal4_plan
from .registry import (
    DEFAULT_REGISTRY, EmitContext, EmitterEntry, EmitterRegistry, MissingEmitter,
    PhysicalWeightDesc, register_emitter, register_epoch_pass,
)
from .runner import Metal4EpisodeSession, Metal4Runner, plan_to_ext_specs, select_metal4_mode

__all__ = ("emit_custom_op",
    "CapturedOp", "Metal4EpisodeSession", "Metal4Runner", "ScratchArenaPlanner",
    "SiblingConfig", "build_target_draft_synthetic_buckets", "capture_graph_to_execution_plan",
    "load_metal4_ext", "metal4_ext_available", "plan_to_ext_specs", "reference_synthetic_round",
    "select_metal4_mode",
    "CompiledMetal4Model", "Metal4ModelEpisode", "Metal4ModelRunner", "compile_model_metal4",
    "materialize_model_metal4_plan", "DEFAULT_REGISTRY", "EmitContext", "EmitterEntry",
    "EmitterRegistry", "MissingEmitter", "PhysicalWeightDesc", "register_emitter", "register_epoch_pass",
)


def emit_custom_op(node, *args, registry=None, **kwargs):
    """Emit a registered custom kernel for this backend."""
    from ...registry import emit_custom_op as emit
    return emit(node, "metal4", *args, registry=registry, **kwargs)
