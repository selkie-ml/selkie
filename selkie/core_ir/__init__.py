"""Compositional semantic IR, symbolic proofs and reference execution."""
from selkie.contracts import (
    OrderPolicy, VerificationError, require,
)
from .sym import (
    D, SymExpr, SymConst, SymVar, SymSum, Binary, Add, Sub, Mul, FloorDiv, CeilDiv, Min, Max,
    SymAssumptions, dim, sym_add, sym_sub, sym_mul, sym_floordiv, sym_ceildiv, sym_min,
    sym_max, sym_prod, is_symbolic, static_numel, sym_bounds, prove_equal, prove_divisible,
    prove_nonnegative, prove_in_bounds, prove_reshape_volume, resolve, resolve_shape,
    canonical_key, sym_hash,
)
from .ir import (
    FAULT_EMPTY, TrapCode, new_fault_slot, pack_fault_code, latch_fault, is_faulted,
    decode_fault, CoreOp, Uniformity, uniformity_rank, join_uniformity, SyncScope,
    SyncMemAnnotation, EffectToken, Effect, StateSlotDesc, CoreTensor, CoreMeta, Guard,
    BoundaryABI, CoreNode, make_params, param_dict, VisitTemplate, VisitInstance,
    VisitTemplateTable, CoreGraph, is_rounding_fence, can_reorder_across, can_reassociate,
    graph_to_canonical_obj, graph_from_canonical_obj, graph_digest,
)
from .verify import (
    VerificationReport, verify_graph, verify_no_reorder,
)
from .aot_import import (
    AotImportError, SELKIE_IR_SCHEMA, SELKIE_IR_MAGIC, WIRE_IR_SCHEMA, SelkieIRArtifact,
    save_selkie_ir, load_selkie_ir, load_selkie_ir_artifact, import_wire_ir, import_wire_ir_file,
    export_hf_via_subprocess,
)
from .executable_refinement import (
    ExecutionPolicy, BoundaryContract, FusionGroup, ArenaBuffer, RefinedStage, RefinedExecPlan,
    RefinementVerificationReport, compute_refined_plan_digest, refine_core_graph, verify_refined_plan,
)
from .interp import (
    CoreTrapError, InterpResult, cast_with_rounding, run_graph, bf16_round_f64,
    fp8_e4m3fn_round_f64,
)
from .lower_from_spec import (
    lower_from_spec, compute_spec_physical_bytes, recover_source_ops, build_fp64_graph,
    build_mamba2_graph, build_dit_graph, build_ragged_moe_graph, build_early_exit_graph,
    lower_gated_conv_glu, recover_commit_bindings, recover_weight_packs,
)
from .vjp_core import (
    Save, SaveAction, VJP, VerifiedForward, build_vjp, validate_save_actions, vjp_to_canonical_obj,
    vjp_from_canonical_obj,
)

__all__ = (
    "AotImportError", "SELKIE_IR_SCHEMA", "SELKIE_IR_MAGIC", "WIRE_IR_SCHEMA", "SelkieIRArtifact",
    "save_selkie_ir", "load_selkie_ir", "load_selkie_ir_artifact", "import_wire_ir", "import_wire_ir_file",
    "export_hf_via_subprocess",
    "OrderPolicy", "VerificationError", "require", "D", "SymExpr", "SymConst", "SymVar",
    "SymSum", "Binary", "Add", "Sub", "Mul", "FloorDiv", "CeilDiv", "Min", "Max",
    "SymAssumptions", "dim", "sym_add", "sym_sub", "sym_mul", "sym_floordiv", "sym_ceildiv",
    "sym_min", "sym_max", "sym_prod", "is_symbolic", "static_numel", "sym_bounds",
    "prove_equal", "prove_divisible", "prove_nonnegative", "prove_in_bounds",
    "prove_reshape_volume", "resolve", "resolve_shape", "canonical_key", "sym_hash",
    "FAULT_EMPTY", "TrapCode", "new_fault_slot", "pack_fault_code", "latch_fault",
    "is_faulted", "decode_fault", "CoreOp", "Uniformity", "uniformity_rank", "join_uniformity",
    "SyncScope", "SyncMemAnnotation", "EffectToken", "Effect", "StateSlotDesc", "CoreTensor",
    "CoreMeta", "Guard", "BoundaryABI", "CoreNode", "make_params", "param_dict",
    "VisitTemplate", "VisitInstance", "VisitTemplateTable", "CoreGraph", "is_rounding_fence",
    "can_reorder_across", "can_reassociate", "graph_to_canonical_obj", "graph_from_canonical_obj", "graph_digest",
    "VerificationReport", "verify_graph", "verify_no_reorder", "CoreTrapError", "InterpResult",
    "ExecutionPolicy", "BoundaryContract", "FusionGroup", "ArenaBuffer", "RefinedStage",
    "RefinedExecPlan", "RefinementVerificationReport", "compute_refined_plan_digest",
    "refine_core_graph", "verify_refined_plan",
    "cast_with_rounding", "run_graph", "bf16_round_f64", "fp8_e4m3fn_round_f64",
    "lower_from_spec", "compute_spec_physical_bytes", "recover_source_ops", "build_fp64_graph",
    "build_mamba2_graph", "build_dit_graph", "build_ragged_moe_graph", "build_early_exit_graph",
    "recover_commit_bindings", "recover_weight_packs", "lower_gated_conv_glu",
    "Save", "SaveAction", "VJP", "VerifiedForward", "build_vjp", "validate_save_actions",
    "vjp_to_canonical_obj", "vjp_from_canonical_obj",
)
