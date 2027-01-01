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
    graph_to_canonical_obj, graph_digest,
)
from .verify import (
    VerificationReport, verify_graph, verify_no_reorder,
)
from .interp import (
    CoreTrapError, InterpResult, cast_with_rounding, run_graph, bf16_round_f64,
    fp8_e4m3fn_round_f64,
)

__all__ = (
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
    "can_reorder_across", "can_reassociate", "graph_to_canonical_obj", "graph_digest",
    "VerificationReport", "verify_graph", "verify_no_reorder", "CoreTrapError", "InterpResult",
    "cast_with_rounding", "run_graph", "bf16_round_f64", "fp8_e4m3fn_round_f64",
)
