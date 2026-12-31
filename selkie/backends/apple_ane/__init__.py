"""Apple Neural Engine backend. Native compilation and discovery are lazy."""
from .build_ext import apple_ane_available, load_apple_ane_ext
from .lane_manager import AneLaneManager, wipe_staged
from .mil_emit import (MilArtifact, MilOp, emit_linear_chain, emit_sharded_pair,
                       emit_swiglu_block)
from .mil_verify import eval_mil_numpy, verify_package
from .probe_driver import AppleAneProbeDriver
from .runner import (AppleAneEpisodeSession, AppleAneRunner, AppleAneWipeReceipt,
                     EngineLane, available)
from .weight_pack import ChunkEntry, pack_weights, unpack_weights

__all__ = ("emit_custom_op", "AneLaneManager", "wipe_staged",
    "AppleAneEpisodeSession", "AppleAneProbeDriver", "AppleAneRunner", "AppleAneWipeReceipt",
    "ChunkEntry", "EngineLane", "MilArtifact", "MilOp", "apple_ane_available", "available",
    "emit_linear_chain", "emit_sharded_pair", "emit_swiglu_block", "eval_mil_numpy",
    "load_apple_ane_ext", "pack_weights", "unpack_weights", "verify_package",
)


def emit_custom_op(node, *args, registry=None, **kwargs):
    """Emit a registered custom kernel for this backend."""
    from ...registry import emit_custom_op as emit
    return emit(node, "apple_ane", *args, registry=registry, **kwargs)
