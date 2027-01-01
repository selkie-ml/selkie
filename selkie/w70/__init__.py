"""Portable, opt-in sparse KV drafting primitives."""

from .fp8_page_index import (
    FP8PageIndex, decode_e4m3fn, encode_e4m3fn_ceil, encode_e4m3fn_floor,
    verify_box_enclosure,
)

__all__ = [
    "FP8PageIndex", "decode_e4m3fn", "encode_e4m3fn_ceil", "encode_e4m3fn_floor",
    "verify_box_enclosure",
]
