"""Passive proof descriptors and local legality tests for algebraic elimination."""
from dataclasses import dataclass, fields, is_dataclass, replace
from hashlib import sha256
from math import isfinite
from typing import Literal

import numpy as np

from .contracts import require


Tier = Literal["exact", "epsilon_bounded"]


def digest_payload(*parts) -> bytes:
    """Hash typed, length-delimited records, including array shape and storage type."""
    h = sha256()

    def emit(x):
        if isinstance(x, np.ndarray):
            require(not x.dtype.hasobject, "object array in proof")
            h.update(b"A")
            emit((x.dtype.str, x.shape, x.tobytes()))
        elif is_dataclass(x):
            h.update(b"D")
            emit((type(x).__qualname__, tuple((f.name, getattr(x, f.name)) for f in fields(x))))
        elif isinstance(x, (list, tuple)):
            h.update(b"(" if isinstance(x, tuple) else b"[")
            for v in x:
                emit(v)
            h.update(b")")
        elif isinstance(x, dict):
            h.update(b"M")
            emit(tuple(sorted(x.items())))
        elif isinstance(x, frozenset):
            h.update(b"F")
            emit(tuple(sorted(map(digest_payload, x))))
        else:
            data = x if isinstance(x, bytes) else (hex(x) if type(x) is int else repr(x)).encode()
            h.update(type(x).__name__.encode() + b":" + len(data).to_bytes(8, "big"))
            h.update(data)

    emit(parts)
    return h.digest()


def _validate_limits(kl, ulp):
    require(type(kl) in (int, float) and isfinite(kl) and kl >= 0
            and type(ulp) is int and ulp >= 0, "invalid KL or ULP limit")


@dataclass(frozen=True, slots=True)
class RewriteCertificate:
    """One scoped rewrite. Analytical-only bounds live in witnesses.

    A missing numcheck_digest means no empirical KL or ULP observation was made.
    """
    tier: Tier
    rule: str
    flops_eliminated: int
    io_bytes_eliminated: int
    max_kl_mbpb: float
    max_ulp: int
    conditions_checked: tuple[str, ...]
    sound: bool
    source_ids: tuple[str, ...] = ()
    source_digest: bytes = b""
    replacement_digest: bytes = b""
    contract_digest: bytes = b""
    byte_scope: str = "logical_intermediate"
    witnesses: tuple[tuple[str, object], ...] = ()
    numcheck_digest: bytes | None = None
    fallback: Literal["original_region"] = "original_region"
    receipt_digest: bytes = b""

    def __post_init__(self):
        _validate_limits(self.max_kl_mbpb, self.max_ulp)
        require(type(self.tier) is str and self.tier in ("exact", "epsilon_bounded") and isinstance(self.rule, str)
                and self.rule and type(self.sound) is bool and type(self.flops_eliminated) is int
                and type(self.io_bytes_eliminated) is int, "invalid rewrite descriptor")
        require(not self.sound or self.tier != "exact" or self.max_kl_mbpb == self.max_ulp == 0,
                "exact rewrite requires zero ULP and zero KL")
        require(self.fallback == "original_region" and type(self.byte_scope) is str and self.byte_scope
                and all(type(t) is tuple and all(type(v) is str and v for v in t)
                        for t in (self.conditions_checked, self.source_ids))
                and type(self.witnesses) is tuple
                and all(type(p) is tuple and len(p) == 2 and type(p[0]) is str for p in self.witnesses)
                and len(dict(self.witnesses)) == len(self.witnesses), "invalid proof metadata")
        require(all(type(d) is bytes and len(d) in (0, 32) for d in (
            self.source_digest, self.replacement_digest, self.contract_digest, self.receipt_digest))
            and (self.numcheck_digest is None or type(self.numcheck_digest) is bytes
                 and len(self.numcheck_digest) == 32), "invalid proof digest")


@dataclass(frozen=True, slots=True)
class EliminationPolicy:
    allow_bounded: bool = False
    max_kl_mbpb: float = 0.1
    max_ulp: int = 2
    default_on_exact_rules: tuple[str, ...] = ("E.diagonal", "E.inverse_pair")

    def __post_init__(self):
        _validate_limits(self.max_kl_mbpb, self.max_ulp)
        require(type(self.allow_bounded) is bool and type(self.default_on_exact_rules) is tuple
                and all(type(r) is str and r for r in self.default_on_exact_rules), "invalid policy")

    def admits(self, cert: RewriteCertificate) -> bool:
        if not cert.sound or max(cert.flops_eliminated, cert.io_bytes_eliminated) <= 0:
            return False
        if cert.tier == "exact":
            return cert.max_ulp == cert.max_kl_mbpb == 0
        if not self.allow_bounded:
            return False
        if cert.numcheck_digest is None:
            # Masked gradients have a separate finite-VJP dot envelope.
            bound = dict(cert.witnesses).get("fp32_envelope")
            return cert.rule == "F.masked_dot" and type(bound) in (int, float) and 0 < bound <= .02
        return cert.max_kl_mbpb <= self.max_kl_mbpb and cert.max_ulp <= self.max_ulp


def verify_certificate_integrity(cert) -> None:
    require(type(cert) is RewriteCertificate, "expected rewrite certificate")
    unsigned = replace(cert, receipt_digest=b"")
    if any((cert.receipt_digest, cert.source_digest, cert.replacement_digest, cert.contract_digest)):
        require(type(cert.receipt_digest) is bytes and cert.receipt_digest == digest_payload(unsigned),
                "rewrite digest mismatch")
    if cert.numcheck_digest is not None:
        require(cert.numcheck_digest == digest_payload((cert.max_ulp, cert.max_kl_mbpb), cert.witnesses),
                "numerical receipt mismatch")
    if cert.sound:
        require(cert.conditions_checked, "missing proof conditions")
        require(cert.tier == "epsilon_bounded" or cert.rule not in ("A.chain", "F.masked_dot", "A.mla"),
                "reassociation requires bounded admission")


@dataclass(frozen=True, slots=True)
class CodecLegalityResult:
    legal: bool
    tier: Tier
    reason: str
    transform_mode: str


def check_codec_gamma_legality(codec, gamma, *, group_size=None, scale_dtype=None,
                               has_master_fp=False, allow_bounded=False, require_exact=True):
    """Test the gain domain. The caller must also check transformed scales and operands."""
    def reject(reason):
        return CodecLegalityResult(False, "epsilon_bounded", reason, "reject")

    g = np.asarray(gamma)
    if (g.ndim != 1 or not g.size or g.dtype.kind not in "fiu"
            or not np.isfinite(g).all() or (g == 0).any()):
        return reject("expected finite nonzero channel gains")
    magnitude = abs(g.astype(np.float64))
    pow2 = bool((np.frexp(magnitude)[0] == .5).all())
    bounded = allow_bounded and not require_exact
    if codec in ("bf16", "f32"):
        if pow2 and magnitude.min() >= 2.**-126 and magnitude.max() <= 2.**127:
            return CodecLegalityResult(True, "exact", "check exponent range on operands", "column_scale")
        if bounded and magnitude.max() <= np.finfo(np.float32).max:
            return CodecLegalityResult(True, "epsilon_bounded", "rounding fence", "column_scale")
        return reject("unproved rounding fence or exponent range")
    if codec not in ("q4_g64", "w8a8", "nvfp4"):
        return reject("unknown codec")
    width = {"q4_g64": 64, "w8a8": g.size, "nvfp4": 16}[codec]
    if (group_size is not None and (type(group_size) is not int or
            group_size != width and not (codec == "w8a8" and group_size == 0))) or g.size % width:
        return reject("incorrect or partial codec group")
    groups = g.reshape(-1, width)
    if not (groups == groups[:, :1]).all():
        return reject("row-scale only" if codec == "w8a8" else "nonconstant input group")
    if (g <= 0).any():
        return reject("positive scale required")
    if codec == "nvfp4":
        if scale_dtype not in (None, "e4m3fn", "fp8_e4m3fn"):
            return reject("expected E4M3FN scales")
        if pow2 and magnitude.min() >= 2.**-9 and magnitude.max() <= 448:
            return CodecLegalityResult(True, "exact", "check E4M3FN range", "group_scale")
        if bounded and has_master_fp:
            return CodecLegalityResult(True, "epsilon_bounded", "calibrate master", "master_calibration")
        return reject("unproved E4M3FN scale")
    half = scale_dtype in ("float16", "fp16")
    if scale_dtype not in (None, "f32", "float32") and not (half and codec == "q4_g64"):
        return reject("invalid scale dtype")
    limits = np.finfo(np.float16 if half else np.float32)
    if not pow2 or magnitude.min() < limits.tiny or magnitude.max() > limits.max:
        return reject("scale transform is not universally exact")
    mode = "affine_scale_bias" if codec == "q4_g64" else "row_scale"
    return CodecLegalityResult(True, "exact", "preserve codes and check scale range", mode)


def check_qk_norm_rope_commutation(gamma, *, head_dim, rotary_dim=None, rtol=0.0,
                                   atol=0.0) -> tuple[bool, str]:
    """The two diagonal entries on each rotated plane must coincide."""
    g = np.asarray(gamma)
    d = head_dim if rotary_dim is None else rotary_dim
    if (type(head_dim) is not int or head_dim <= 0 or head_dim % 2 or type(d) is not int
            or d % 2 or not 0 <= d <= head_dim or g.shape != (head_dim,)
            or g.dtype.kind not in "fiu" or not np.isfinite(g).all()
            or not all(isfinite(t) and t >= 0 for t in (rtol, atol))):
        return False, "invalid head, rotary dimension, tolerance or gain"
    half = d // 2
    left, right = g[:half], g[half:d]
    equal = np.isclose(left, right, rtol=rtol, atol=atol) if rtol or atol else left == right
    if not equal.all():
        j = int(np.flatnonzero(~equal)[0])
        return False, f"unequal gains for half-split RoPE pair ({j}, {j + half})"
    return True, "all half-split RoPE pairs commute"
