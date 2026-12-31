"""Pure lowering passes. No driver is loaded when importing a compiler pass."""

from .codec_catalog import (
    CODEC_CATALOG, NVFP4_PRIOR_CODEC, ODD_UNIFORM_R4_ALPHAS, ODD_UNIFORM_R4_LEVELS,
    ODD_UNIFORM_R4_MULTIPLIERS, U9_ALPHAS, U9_LUT4_INT8, U9_ROTATE_MASKS,
    CodecCatalogEntry, OddUniformEncodedPiece, U9EncodedPiece, build_provenance_guarded_overlay,
    decode_odd_uniform_r4_g16, decode_odd_uniform_r4_g16_int8, decode_u9_coarse_lut4_s8,
    decode_u9_coarse_lut4_s8_int8, encode_odd_uniform_r4_g16, encode_u9_coarse_lut4_s8,
    gaussian_lloyd_max_lut4_int8, model_moe_weight_codecs, nvfp4_footprint_bytes,
    odd_uniform_footprint_bytes, piece_size, rotate128_np, sqnr_db, u9_footprint_bytes,
    unrotate128_np,
)
from .codec_catalog import __all__ as _codec_exports

__all__ = (*_codec_exports, "AutoFusionResult", "run_auto_fusion_pipeline")


def __getattr__(name):
    if name in ("AutoFusionResult", "run_auto_fusion_pipeline"):
        from . import auto_fuse
        return getattr(auto_fuse, name)
    raise AttributeError(name)
