"""Passive proof descriptors and local legality tests for algebraic elimination."""
from dataclasses import dataclass, fields, is_dataclass, replace
from fractions import Fraction
from hashlib import sha256
from math import isfinite
from typing import Literal

import numpy as np

from .algebra.fidelity import FidelityTier, dot_error_bound, gamma_rational
from .contracts import require
from .dsl import AlgebraicRewriteWitness, ObservableContract
from .epsilon import admits_plan, logit_err_to_kl_mbpb, valid_bound
from .proof_kernel import compute_live_env_digest, live_ir_digest, make_proof_digest, replay_proof
from .w53_api import ALL_SAFETY_MASK, Bound, Cert, ErrorMode, Proof


Tier = Literal["exact", "epsilon_bounded"]


class _LiveDigest(bytes):
    """Carry issuance inputs through the legacy digest-only constructor.

    The certificate stores plain bytes. Deserializing a digest can never
    supply the original observation or generate a new numerical receipt.
    """

    def __new__(cls, digest, inputs):
        obj = super().__new__(cls, digest)
        obj.inputs = inputs
        return obj


# Only these pre-existing producers issue numerical observations via the
# old two-argument hash. A bare hash or an arbitrary witness is insufficient.
_OBSERVATION_FIELDS = {
    "A.chain": {("dimensions", "unit_bytes", "write_read_bytes", "fp32_envelope",
                 "max_abs", "native_ulp", "bindings")},
    "A.mla": {("fp64_max_abs", "bindings", "region")},
    "E.diagonal": {("calibration",), ("codec", "consumers", "rows"), ("site",)},
    "E.inverse_pair": {("site",)},
}


def digest_payload(*parts) -> bytes:
    """Hash typed, length-delimited records, including array shape and storage type."""
    h = sha256()

    def emit(x):
        if isinstance(x, _LiveDigest):
            emit(bytes(x))
        elif isinstance(x, np.ndarray):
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
    digest = h.digest()
    if (len(parts) == 1 and type(parts[0]) in (AlgebraicRewriteWitness, ObservableContract)
            or len(parts) == 2 and type(parts[0]) is tuple and len(parts[0]) == 2
            and type(parts[0][0]) is int and type(parts[0][1]) is float
            and type(parts[1]) is tuple and parts[1]):
        return _LiveDigest(digest, parts)
    return digest


def _validate_limits(kl, ulp):
    require(type(kl) in (int, float) and isfinite(kl) and kl >= 0
            and type(ulp) is int and ulp >= 0, "invalid KL or ULP limit")


@dataclass(frozen=True, slots=True)
class RewriteCertificate:
    """One scoped rewrite. Analytical-only bounds live in witnesses.

    A masked-dot static receipt certifies a finite-VJP envelope only.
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
        source, contract, observation = self.source_digest, self.contract_digest, self.numcheck_digest
        for field in ("source_digest", "replacement_digest", "contract_digest", "numcheck_digest"):
            if isinstance(getattr(self, field), _LiveDigest):
                object.__setattr__(self, field, bytes(getattr(self, field)))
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
        if not self.receipt_digest and all((source, self.replacement_digest, contract)):
            if (isinstance(observation, _LiveDigest)
                    and tuple(dict(self.witnesses)) in _OBSERVATION_FIELDS.get(self.rule, ())):
                require(observation.inputs == ((self.max_ulp, self.max_kl_mbpb), self.witnesses),
                        "numerical observation mismatch")
                object.__setattr__(self, "numcheck_digest", compute_numcheck_digest(self))
            elif (self.rule == "F.masked_dot" and observation is None
                  and isinstance(source, _LiveDigest) and isinstance(contract, _LiveDigest)):
                evidence = (source.inputs[0], contract.inputs[0])
                _verify_masked_dot(self, *evidence)
                object.__setattr__(self, "witnesses", self.witnesses + (("static_dot", evidence),))
                object.__setattr__(self, "numcheck_digest", compute_numcheck_digest(self))


def _verify_masked_dot(cert, w, c):
    """Recheck the legacy planner's tail support, cost and both dot schedules."""
    require(type(w) is AlgebraicRewriteWitness and type(c) is ObservableContract
            and w.rule_id.value == cert.rule == "F.masked_dot"
            and w.before_ops == cert.source_ids and w.after_ops == ("contract_active",)
            and w.fidelity is FidelityTier.REAL_EXACT_BOUNDED_FP
            and c.mode.value == "train_fwd_bwd" and c.trainable is None
            and c.finite_scope == "declared" and w.cost_gate and w.cost_gate.admitted
            and w.cost_gate.rule_id == w.rule_id and w.cost_gate.operand == w.operand
            and len(w.before_ops) == 1 and not w.slot and not w.capacity
            and len(w.dimensions) == 2 and type(w.dimensions[0]) is int
            and type(w.dimensions[1]) is tuple and len(w.dimensions[1]) == 2
            and all(type(d) is int and d > 0 for d in w.dimensions[1])
            and cert.conditions_checked == ("finite VJP", "zero adjoints", "dot envelope")
            and cert.tier == "epsilon_bounded" and cert.max_ulp == cert.max_kl_mbpb == 0
            and cert.source_digest == digest_payload(w) and cert.contract_digest == digest_payload(c)
            and cert.replacement_digest == digest_payload(w.after_ops), "invalid masked-dot scope")
    mask, (rows, cols) = w.dimensions
    old, active = c.n * c.streams, mask.bit_count() * c.streams
    require(0 < mask < c.all and mask == c.tail(mask.bit_count()) and c.active & mask == c.active
            and cert.flops_eliminated == w.cost_gate.delta.flops == 2*(old-active)*rows*cols
            and w.envelope == dict(cert.witnesses).get("fp32_envelope") == dot_error_bound(old, active)
            and w.envelope <= .02, "invalid masked-dot evidence")
    # The planner certifies a coefficient on the sum of absolute products.
    # Without a condition factor it cannot issue a relative or ULP judgment.
    require(Fraction(w.envelope) >= gamma_rational(2*old) + gamma_rational(2*active),
            "understated masked-dot envelope")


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
        if cert.rule == "F.masked_dot":
            if cert.numcheck_digest is None or cert.tier == "exact":
                return False
            try:
                verify_certificate_integrity(cert)
            except (ValueError, TypeError, ArithmeticError, AttributeError):
                return False
            if "static_dot" in dict(cert.witnesses) and self.max_ulp == self.max_kl_mbpb == 0:
                return False
        if cert.tier == "exact":
            return cert.max_ulp == cert.max_kl_mbpb == 0
        if not self.allow_bounded:
            return False
        if cert.numcheck_digest is None:
            return False
        return cert.max_kl_mbpb <= self.max_kl_mbpb and cert.max_ulp <= self.max_ulp

    def admits_plan(self, proof_or_cert, sink_cert=None, *, required_safety=ALL_SAFETY_MASK,
                    max_kl_mbpb=None, expected_source_digest=None, expected_replacement_digest=None,
                    expected_contract_digest=None, expected_env_digest=None, max_logit_mag=None) -> bool:
        limit = Fraction(self.max_kl_mbpb)
        if max_kl_mbpb is not None:
            limit = min(limit, Fraction(max_kl_mbpb))
        item = proof_or_cert
        if isinstance(item, Proof):
            if not item.roots or any(type(r) is not tuple or len(r) != 2 for r in item.roots):
                return False
            try:
                src, dst = zip(*item.roots, strict=True)
                exp_src = expected_source_digest if expected_source_digest is not None else live_ir_digest(item.terms, src, item.facts)
                exp_dst = expected_replacement_digest if expected_replacement_digest is not None else live_ir_digest(item.terms, dst, item.facts)
                env_name = item.terms[0].env if item.terms else ""
                exp_env = expected_env_digest if expected_env_digest is not None else (
                    compute_live_env_digest(env_name.encode()) if env_name else item.env_digest)
                exp_contract = expected_contract_digest if expected_contract_digest is not None else item.contract_digest
            except (ValueError, TypeError, AttributeError, LookupError, ArithmeticError):
                return False
            if sink_cert is not None and (not isinstance(sink_cert, Cert)
                                          or sink_cert.contract != exp_contract):
                return False
            item = replay_proof(item, expected_source_digest=exp_src,
                                expected_replacement_digest=exp_dst,
                                expected_contract_digest=exp_contract,
                                expected_env_digest=exp_env,
                                require_safety=required_safety)
            if (not valid_bound(item) or item.safety & required_safety != required_safety
                    or item.ulp > self.max_ulp or item.kl_mbpb > limit):
                return False
            if item.mode == "BOUND":
                if not self.allow_bounded or sink_cert is None or max_logit_mag is None:
                    return False
                if type(max_logit_mag) not in (int, Fraction) or max_logit_mag < 0:
                    return False
                if sink_cert.b < logit_err_to_kl_mbpb(item.rel * max_logit_mag):
                    return False
        elif isinstance(item, Cert):
            if item.domain != "TOP" or not admits_plan(item, max_b=item.b, required_safety=required_safety):
                return False
            if sink_cert is not None and (not isinstance(sink_cert, Cert) or sink_cert.contract != item.contract
                                          or (item.src, item.dst) != (sink_cert.src, sink_cert.dst)):
                return False
            if not item.exact and not self.allow_bounded:
                return False
            if sink_cert is None and not item.exact:
                sink_cert = item
            elif sink_cert is not None and not item.exact:
                if item.mode is ErrorMode.ABS and sink_cert.b < logit_err_to_kl_mbpb(item.b):
                    return False
                if item.mode is ErrorMode.REL:
                    if max_logit_mag is None or type(max_logit_mag) not in (int, Fraction) or max_logit_mag < 0:
                        return False
                    if sink_cert.b < logit_err_to_kl_mbpb(item.b * max_logit_mag):
                        return False
        else:
            return False
        return sink_cert is None or (isinstance(sink_cert, Cert) and sink_cert.mode is ErrorMode.K
                and sink_cert.norm == "KL_MBPB"
                and (self.allow_bounded or sink_cert.exact) and sink_cert.domain == "TOP"
                and admits_plan(sink_cert, max_b=limit, required_safety=required_safety))


def compute_numcheck_digest(cert, *, fp_env_digest=b""):
    require(type(fp_env_digest) is bytes and len(fp_env_digest) in (0, 32), "invalid FP environment")
    return digest_payload("numcheck.v1", cert.rule, cert.source_digest, cert.replacement_digest,
                          cert.contract_digest, fp_env_digest, (cert.max_ulp, cert.max_kl_mbpb), cert.witnesses)


def verify_certificate_integrity(cert, *, strict=False, fp_env_digest=b"") -> None:
    require(type(cert) is RewriteCertificate, "expected rewrite certificate")
    unsigned = replace(cert, receipt_digest=b"")
    digests = cert.receipt_digest, cert.source_digest, cert.replacement_digest, cert.contract_digest
    if strict or any(digests):
        require(all(any(d) for d in digests) and cert.receipt_digest == digest_payload(unsigned),
                "rewrite digest mismatch")
    if cert.numcheck_digest is not None:
        expected = compute_numcheck_digest(cert, fp_env_digest=fp_env_digest)
        require(cert.numcheck_digest == expected or not strict and not any(digests)
                and cert.numcheck_digest == digest_payload((cert.max_ulp, cert.max_kl_mbpb), cert.witnesses),
                "numerical receipt mismatch")
    elif strict:
        require(cert.tier == "exact", "missing bounded numerical receipt")
    evidence = dict(cert.witnesses).get("static_dot")
    if evidence is not None or cert.rule == "F.masked_dot":
        require(cert.numcheck_digest and all(digests) and type(evidence) is tuple and len(evidence) == 2,
                "missing or invalid static dot receipt")
        _verify_masked_dot(cert, *evidence)
    if cert.sound:
        require(cert.conditions_checked, "missing proof conditions")
        require(cert.tier == "epsilon_bounded" or cert.rule not in ("A.chain", "F.masked_dot", "A.mla"),
                "reassociation requires bounded admission")


def verify_proof_binding(cert, proof, *, source_digest, replacement_digest, contract_digest,
                         env_digest, require_safety=ALL_SAFETY_MASK) -> Bound:
    """Reconstruct both live port selections and check any additional proof commitment."""
    digests = source_digest, replacement_digest, contract_digest, env_digest
    require(all(isinstance(d, bytes) and len(d) == 32 and any(d) for d in digests), "missing live binding")
    source_digest, replacement_digest, contract_digest, env_digest = map(bytes, digests)
    verify_certificate_integrity(cert, strict=True, fp_env_digest=env_digest)
    require(cert.sound and (cert.source_digest, cert.replacement_digest, cert.contract_digest)
            == (source_digest, replacement_digest, contract_digest), "live rewrite mismatch")
    bound = replay_proof(proof, expected_source_digest=source_digest,
                         expected_replacement_digest=replacement_digest,
                         expected_contract_digest=contract_digest, expected_env_digest=env_digest,
                         require_safety=require_safety)
    require(bound is not None and bound.domain == "TOP" and (cert.tier != "exact" or bound.mode == "BIT"),
            "proof binding mismatch")
    src, dst = zip(*proof.roots)
    require(source_digest == live_ir_digest(proof.terms, src, proof.facts)
            and replacement_digest == live_ir_digest(proof.terms, dst, proof.facts),
            "live proof port mismatch")
    witnesses = dict(cert.witnesses)
    if "proof_digest" in witnesses:
        require(witnesses["proof_digest"] == make_proof_digest(proof), "proof digest mismatch")
    return bound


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
    if g.dtype.kind in "iu":
        pow2 = all(v > 0 and not v & (v - 1) for v in map(abs, map(int, g)))
        magnitude = abs(g.astype(np.float64))
    else:
        magnitude = abs(g)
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
                                   atol=0.0, pairing: Literal["half_split", "interleaved"] = "half_split",
                                   allow_bounded: bool = False) -> tuple[bool, str]:
    """The two diagonal entries on each rotated plane must coincide."""
    g = np.asarray(gamma)
    d = head_dim if rotary_dim is None else rotary_dim
    if (type(head_dim) is not int or head_dim <= 0 or head_dim % 2 or type(d) is not int
            or d % 2 or not 0 <= d <= head_dim or g.shape != (head_dim,)
            or g.dtype.kind not in "fiu" or not np.isfinite(g).all()
            or not all(isfinite(t) and t >= 0 for t in (rtol, atol))):
        return False, "invalid head, rotary dimension, tolerance or gain"
    if (rtol or atol) and allow_bounded is not True:
        return False, "nonzero tolerance requires bounded policy"
    if pairing not in ("half_split", "interleaved"):
        return False, "invalid RoPE pairing"
    half = d // 2
    left, right = (g[:half], g[half:d]) if pairing == "half_split" else (g[:d:2], g[1:d:2])
    if g.dtype.kind in "iu" and (rtol or atol):
        absolute, relative = (Fraction(*t.as_integer_ratio()) if isinstance(t, np.floating)
                              else Fraction(t) for t in (atol, rtol))
        equal = np.fromiter((abs(int(l) - int(r)) <= absolute + relative * abs(int(r))
                             for l, r in zip(left, right)), dtype=bool, count=half)
    else:
        equal = np.isclose(left, right, rtol=rtol, atol=atol) if rtol or atol else left == right
    if not (rtol or atol) and g.dtype.kind == "f":
        equal &= np.signbit(left) == np.signbit(right)
    if not equal.all():
        j = int(np.flatnonzero(~equal)[0])
        pair = (j, j + half) if pairing == "half_split" else (2*j, 2*j + 1)
        return False, f"unequal gains for {pairing} RoPE pair {pair}"
    return True, f"all {pairing} RoPE pairs commute"
