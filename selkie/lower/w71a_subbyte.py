"""Pack-time endpoint proof for unsigned affine subbyte groups."""
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
from numbers import Integral
import re
from typing import Literal

import numpy as np

from ..dsl import CODEC_REGISTRY
from ..representation_contracts import ContractValidationError, digest_json
from .launch_geometry import (
    SUBBYTE_FINITE_ENDPOINT_LIMIT, SubbyteDequantContractV1, max_endpoint_magnitude, packed_metadata_pairs,
)

_UNSIGNED_SUBBYTE_CODEC_RE = re.compile(r"^(?:awq_u|u|uint)([1-8])(?:_[a-z0-9]+)?$")


def _validate_codec_bits(quant_codec: str, bits: int) -> None:
    if type(quant_codec) is not str or not quant_codec.strip():
        raise ContractValidationError("empty quant_codec")
    if type(bits) is not int or not 1 <= bits <= 8:
        raise ContractValidationError("invalid subbyte width")
    spec = CODEC_REGISTRY.get(quant_codec)
    if spec is not None:
        if spec.signed or spec.bits > 8:
            raise ContractValidationError(f"codec {quant_codec!r} is not an unsigned subbyte affine codec")
        if spec.bits != bits:
            raise ContractValidationError(f"codec {quant_codec!r} requires bits={spec.bits}, got {bits}")
        return
    match = _UNSIGNED_SUBBYTE_CODEC_RE.fullmatch(quant_codec)
    if match is None:
        raise ContractValidationError(f"unsupported unsigned subbyte codec {quant_codec!r}")
    declared = int(match.group(1))
    if declared != bits:
        raise ContractValidationError(f"codec {quant_codec!r} requires bits={declared}, got {bits}")


def to_f16(x: float) -> float:
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            value = float(np.float16(x))
    except (ValueError, TypeError, OverflowError) as exc:
        raise ContractValidationError("invalid binary16 scalar") from exc
    if not isfinite(value):
        raise ContractValidationError("nonfinite binary16 scalar")
    return value


def step_f16_toward_zero(x: float) -> float:
    with np.errstate(under="ignore"):
        return float(np.nextafter(np.float16(to_f16(x)), np.float16(0)))


@dataclass(frozen=True, slots=True)
class SubbyteCertificationResult:
    contract: SubbyteDequantContractV1
    repaired: bool
    recoded: bool
    original_bias_f16: float
    original_scale_f16: float
    certified_bias_f16: float
    certified_scale_f16: float
    max_endpoint: float
    scale_steps: int
    codes: tuple[int, ...] | None = None


def certify_subbyte_group(
    bias_f16: float, scale_f16: float, *, codes=None, raw_values=None,
    quant_codec: str = "q4_g64", bits: int = 4,
    endpoint_limit: float = SUBBYTE_FINITE_ENDPOINT_LIMIT, arch: str = "gfx942",
    extraction_kind: Literal["native_cvt", "magic_bias"] = "native_cvt",
    allow_repair: bool = True, provenance_digest: str | None = None,
) -> SubbyteCertificationResult:
    _validate_codec_bits(quant_codec, bits)
    if type(endpoint_limit) not in (float, int) or not 0 < endpoint_limit <= SUBBYTE_FINITE_ENDPOINT_LIMIT:
        raise ContractValidationError("invalid endpoint_limit")
    limit = float(endpoint_limit)
    q_max = (1 << bits) - 1
    bias, original = to_f16(bias_f16), to_f16(scale_f16)
    if codes is not None:
        codes = tuple(codes)
        if any(not isinstance(q, Integral) or isinstance(q, bool) or not 0 <= q <= q_max for q in codes):
            raise ContractValidationError("invalid unsigned subbyte code")
        codes = tuple(map(int, codes))
    validated_raw = None
    if raw_values is not None:
        try:
            validated_raw = tuple(float(v) for v in raw_values)
        except (TypeError, ValueError) as exc:
            raise ContractValidationError("invalid raw values") from exc
        if codes is not None and len(validated_raw) != len(codes):
            raise ContractValidationError("mismatched codes and raw values")
        if not all(map(isfinite, validated_raw)):
            raise ContractValidationError("nonfinite raw value")
    scale = original
    steps = 0
    endpoint = max_endpoint_magnitude(bias, scale, q_max)
    # Zero scale is a feasible terminus precisely when the bias itself fits.
    if allow_repair and abs(bias) <= limit:
        while endpoint > limit:
            scale = step_f16_toward_zero(scale)
            steps += 1
            endpoint = max_endpoint_magnitude(bias, scale, q_max)
    admit = endpoint <= limit
    if provenance_digest is None:
        provenance_digest = digest_json((quant_codec, bits, bias, scale, limit, arch,
                                         extraction_kind, admit))
    contract = SubbyteDequantContractV1(
        quant_codec=quant_codec, bits=bits, q_max=q_max, bias_f16=bias, scale_f16=scale,
        endpoint_limit=limit, arch=arch, extraction_kind=extraction_kind,
        admit_branchless_finite=admit, provenance_digest=provenance_digest)

    recoded = bool(steps and (codes is not None or validated_raw is not None))
    if recoded:
        values = (validated_raw if validated_raw is not None
                  else tuple(bias + q * original for q in codes))
        codes = tuple(int(np.clip(np.rint((v - bias) / scale), 0, q_max)) if scale else 0
                      for v in values)
    return SubbyteCertificationResult(contract, bool(steps), recoded, bias, original, bias,
                                      scale, endpoint, steps, codes)


@dataclass(frozen=True, slots=True)
class SubbyteTensorCertificate:
    all_finite_certified: bool
    repaired_groups: int
    rejected_groups: int
    max_endpoint: float
    contracts: tuple[SubbyteDequantContractV1, ...]
    summary_contract: SubbyteDequantContractV1
    provenance_digest: str
    groups: tuple[SubbyteCertificationResult, ...]


def certify_subbyte_tensor(biases, scales, *, codes=None, raw_values=None,
                           **options) -> SubbyteTensorCertificate:
    """Flatten metadata in row-major order, preserving repaired codes per group."""
    biases, scales = np.asarray(biases), np.asarray(scales)
    if not biases.size or biases.shape != scales.shape:
        raise ContractValidationError("expected matching nonempty metadata arrays")

    def rows(data):
        if data is None:
            return (None,) * biases.size
        if isinstance(data, np.ndarray) and data.shape[:-1] == biases.shape:
            return data.reshape(biases.size, -1)
        if len(data) != biases.size:
            raise ContractValidationError("expected one row per group")
        return data

    groups = tuple(certify_subbyte_group(b, s, codes=c, raw_values=v, **options)
                   for b, s, c, v in zip(biases.flat, scales.flat, rows(codes), rows(raw_values),
                                         strict=True))
    contracts = tuple(g.contract for g in groups)
    if not options.get("allow_repair", True) and contracts[0].quant_codec == "q4_g64":
        pairs = packed_metadata_pairs([c.scale_f16 for c in contracts], [c.bias_f16 for c in contracts])
        digest = sha256(pairs.tobytes()).hexdigest()
    else:
        digest = digest_json((biases.shape, [c.canonical_digest() for c in contracts]))
    worst = max(groups, key=lambda g: g.max_endpoint)
    rejected = sum(not c.admit_branchless_finite for c in contracts)
    summary = replace(worst.contract, admit_branchless_finite=not rejected, provenance_digest=digest)
    return SubbyteTensorCertificate(not rejected, sum(g.repaired for g in groups), rejected,
                                    worst.max_endpoint, contracts, summary, digest, groups)
