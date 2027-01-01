"""Certified elimination over private arithmetic regions and latent attention.

Costs describe one invocation. Numerical receipts refer to the supplied bindings.
An analytical schedule alone never authorizes a floating-point reassociation.
"""
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from ..algebra.fidelity import FidelityTier, chain_error_bound
from ..algebraic_proof import (
    EliminationPolicy, RewriteCertificate, check_codec_gamma_legality,
    check_qk_norm_rope_commutation, digest_payload,
)
from ..contracts import require
from ..dsl import AlgebraicExposurePolicy, AlgebraicRewriteWitness, AlgebraicRuleId as Rule
from ..numcheck.oracle import compare_tensors, kl_metrics, ulp_distance
from ..numeric import bf16_fence_np, swar_e4m3fn_pack, swar_e4m3fn_unpack
from ..numpy_ref import _linear, _softmax, quantize_int8
from ..ops import OpKind as K
from ..pack import pack_q4_g64, unpack_q4_g64
from ..schedule import mla_flop_crossover, mla_hbm_ratio, select_elimination, select_mla_schedule
from ..verifier import (
    verify_arithmetic_witness, verify_causal_slice_soundness, verify_chain_witness,
    verify_rewrite_certificate,
)
from . import fusion_cost, prefusion
from .algebraic_exposure import (
    choose_chain, expose_algebraic_dead_work, verify_exact_elimination_policy,
)
from .subgraph_ir import decode_codec, encode_codec


@dataclass(frozen=True, slots=True)
class MLARegion:
    """One shared KV history per batch item. Independent histories do not amortize expansion."""
    B: int = 1
    S: int = 2048
    q: int = 1
    H: int = 32
    dc: int = 512
    dn: int = 128
    dr: int = 64
    dv: int = 128
    cache: str = "latent"
    shared_prefix_streams: int = 1
    bpe: int = 2
    fold_rope: bool = False
    latent_dtype: str = "f32"
    op_id: str = "mla"


@dataclass(frozen=True, slots=True)
class EliminationPlan:
    region: MLARegion
    choice: str
    decision: fusion_cost.AttnFlipDecision
    flop_choice: str
    crossover: float
    hbm_ratio: float
    expanded_flops: int
    absorbed_flops: int
    expanded_kv_bytes: int
    latent_kv_bytes: int

    @property
    def flops_eliminated(self):
        return self.expanded_flops - self.absorbed_flops

    @property
    def io_bytes_eliminated(self):
        return self.expanded_kv_bytes - self.latent_kv_bytes


@dataclass(frozen=True, slots=True)
class AbsorbedMLA:
    region: MLARegion
    certificate: RewriteCertificate
    policy: EliminationPolicy

    def execute(self, *tensors, mask=None):
        """Replay the checked BF16 observation only for its original operands and mask."""
        cert = self.certificate
        verify_elimination(cert, policy=self.policy)
        dtype = _latent_type(self.region.latent_dtype)
        require(cert.rule == "A.mla" and cert.source_digest == digest_payload(self.region)
                and cert.contract_digest == digest_payload((dtype.__name__, mask))
                and dict(cert.witnesses).get("bindings") == digest_payload(tensors),
                "MLA bindings changed")
        inputs = tuple(map(bf16_fence_np, tensors))
        return bf16_fence_np(execute_mla_absorbed(*inputs, mask=mask, latent_dtype=dtype))


@dataclass(frozen=True, slots=True)
class EliminationIR:
    region: object
    certificate: RewriteCertificate
    operations: tuple[str, ...]


def _issue(rule, region, replacement, flops, io, conditions, *, tier="epsilon_bounded",
           metrics=None, witnesses=(), scope="logical_intermediate", source_ids=(), contract=()):
    ulp, kl = metrics if metrics is not None else (0, 0.)
    cert = RewriteCertificate(
        tier, rule, flops, io, kl, ulp, conditions, True, source_ids,
        digest_payload(region), digest_payload(replacement), digest_payload(contract),
        scope, witnesses, None if metrics is None else digest_payload(metrics, witnesses))
    return replace(cert, receipt_digest=digest_payload(cert))


def _rejected(rule, reason):
    return RewriteCertificate("epsilon_bounded", rule, 0, 0, 0., 0, (str(reason),), False)


def _metrics(original, candidate, *, bf16=False):
    require(np.isfinite(original).all() and np.isfinite(candidate).all(), "nonfinite numerical check")
    # Preserve the worst slice (batch, head or calibration set).
    def slices(x):
        return x.reshape(-1, *x.shape[-2:])

    kl = max(kl_metrics(got, ref)["kl_mbpb"]
             for got, ref in zip(slices(candidate), slices(original), strict=True))
    return ulp_distance(candidate, original, bf16=bf16), kl


def _chain_operands(arrays, n):
    a, b, c = map(np.asarray, arrays)
    return a, b, c[:, None] if n == 1 and c.ndim == 1 else c


def certify_matrix_chain(m, k, r, n, *, arrays=None, unit_bytes=4, private=True,
                         rounding_free=True, tile=1, cost_profile=None) -> RewriteCertificate:
    """Prove A(BC), including a final vector treated as a single column.

    The delta counts one logical intermediate. A write and read save twice that size.
    Without arrays the analytical estimate is ineligible for bounded lowering.
    """
    dims = m, k, r, n
    order, delta = choose_chain(*dims, unit=unit_bytes, tile=tile, cost_profile=cost_profile)
    require(order == "right", "left association retained")
    shapes = ((m, k), (k, r), (r, n))
    tier = FidelityTier.REAL_EXACT_BOUNDED_FP
    witness = AlgebraicRewriteWitness(Rule.MATRIX_CHAIN, ("AB", "(AB)C"), ("BC", "A(BC)"),
                                      "AB", dims, tier, chain_error_bound(k, r), "AB", 4 * k * n)
    verify_chain_witness(witness, shapes, AlgebraicExposurePolicy(0, tier, "bounded_tensor", .01),
                         private=private, rounding_free=rounding_free, tile=tile)
    evidence = (("dimensions", dims), ("unit_bytes", unit_bytes),
                ("write_read_bytes", 2 * delta.intermediate_bytes), ("fp32_envelope", witness.envelope))
    metrics = None
    if arrays is not None:
        a, b, c = _chain_operands(arrays, n)
        require((a.shape, b.shape, c.shape) == shapes and a.dtype == b.dtype == c.dtype
                and a.dtype in (np.float32, np.float64), "invalid chain bindings")
        with np.errstate(over="raise", invalid="raise"):
            left, right = (a @ b) @ c, a @ (b @ c)
            bound = chain_error_bound(k, r, 53 if a.dtype == np.float64 else 24)
            allowance = bound * (abs(a) @ abs(b) @ abs(c))
            check = compare_tensors(right, left, atol=allowance)
        require(check["passed"], "chain exceeds componentwise error bound")
        # The native error is checked above. The policy compares the final BF16 observation.
        metrics = _metrics(bf16_fence_np(left), bf16_fence_np(right), bf16=True)
        evidence += (("max_abs", check["max_abs"]), ("native_ulp", check["ulp"]),
                     ("bindings", digest_payload(a, b, c)))
    return _issue(Rule.MATRIX_CHAIN.value, dims, witness.after_ops, delta.flops, delta.intermediate_bytes,
                  ("private intermediate", "rounding-free edge", "chain envelope", "cost gate"),
                  metrics=metrics, witnesses=evidence, contract=(tile, private, rounding_free))


def _latent_type(dtype):
    if dtype in ("f32", "float32", np.float32):
        return np.float32
    if dtype in ("f64", "float64", np.float64):
        return np.float64
    raise ValueError("FP32_REASSOC requires f32 or f64 latent accumulation")


def plan_mla_absorption(region=None, *, profile=None, residency=None, noise_us=0.,
                        pressure_bytes=0, **dimensions) -> EliminationPlan:
    """Price both paths. Keep the target's incumbent at a residency cliff."""
    r = MLARegion(**dimensions) if region is None else replace(region, **dimensions)
    require(not r.fold_rope, "decoupled RoPE cannot be absorbed")
    _latent_type(r.latent_dtype)
    flop_choice = select_mla_schedule(r.S, r.q, r.dc, r.dn, r.dv, r.dr, r.H, cache=r.cache,
                                      shared_prefix_streams=r.shared_prefix_streams)
    q = r.q * r.shared_prefix_streams
    decision = fusion_cost.select_mla(
        fusion_cost.load_fusion_cost_profile(profile) if profile is not None
        else fusion_cost.M5_ULTRA_CARBON_REFERENCE,
        r.B, r.S, q, r.H, r.dc, r.dn, r.dr, r.dv, cache=r.cache, bpe=r.bpe,
        residency=residency, noise_us=noise_us, pressure_bytes=pressure_bytes)
    width = r.dn + r.dv
    projection = r.dc * width
    factor = 2 * r.B * r.H
    # An existing expanded cache has already paid for its projections.
    expand_work = r.S * projection if r.cache == "latent" else 0
    expanded = factor * (expand_work + q * r.S * (width + r.dr))
    absorbed = factor * q * (projection + r.S * (2 * r.dc + r.dr))
    cache_unit = r.bpe * r.B * r.S
    return EliminationPlan(
        r, decision.choice, decision, flop_choice, mla_flop_crossover(r.S, r.dc, r.dn, r.dv),
        mla_hbm_ratio(r.dc, r.dn, r.dv, r.dr, r.H), expanded, absorbed,
        cache_unit * (r.H * width + r.dr), cache_unit * (r.dc + r.dr))


def _mla_inputs(tensors, dtype):
    """Accept a single head or [B,H,q,d] queries with shared [B,S,d] cache."""
    qn, qr, c, kr, uk, uv = (np.asarray(x, dtype=dtype) for x in tensors)
    if qn.ndim == 4 and c.ndim == kr.ndim == 3:
        c, kr = c[:, None], kr[:, None]
    require(all(x.ndim >= 2 and x.size and np.isfinite(x).all() for x in (qn, qr, c, kr, uk, uv))
            and qr.shape[:-1] == qn.shape[:-1] and c.shape[:-1] == kr.shape[:-1]
            and qr.shape[-1] == kr.shape[-1] and uk.shape[-2:] == (qn.shape[-1], c.shape[-1])
            and uv.shape[-1] == c.shape[-1], "invalid MLA operands")
    return qn, qr, c, kr, uk, uv


def _mla_forward(tensors, mask, *, absorb, dtype):
    qn, qr, c, kr, uk, uv = _mla_inputs(tensors, dtype)
    q, s = qn.shape[-2], c.shape[-2]
    if mask is None:
        require(q <= s, "causal query exceeds cache")
        mask = np.where(np.arange(s) > np.arange(s - q, s)[:, None], -np.inf, 0.)
    mask = np.asarray(mask, dtype=dtype)
    if mask.ndim == 3 and qn.ndim == 4:
        mask = mask[:, None]
    keys = c if absorb else c @ uk.swapaxes(-1, -2)
    content = (qn @ uk if absorb else qn) @ keys.swapaxes(-1, -2)
    rotary = qr @ kr.swapaxes(-1, -2)
    scores = (content + rotary) * dtype(1 / np.sqrt(qn.shape[-1] + qr.shape[-1]))
    require(np.broadcast_shapes(scores.shape, mask.shape) == scores.shape
            and np.isfinite(scores).all() and np.all((mask == -np.inf) | np.isfinite(mask)),
            "nonfinite MLA scores or mask")
    p = _softmax(scores + mask)
    vt = uv.swapaxes(-1, -2)
    return (p @ c) @ vt if absorb else p @ (c @ vt)


def execute_mla_absorbed(qn, qr, c, kr, uk, uv, *, mask=None, fold_rope=False, latent_dtype=None):
    """Execute the absorbed path without materializing either expanded history."""
    require(not fold_rope, "decoupled RoPE cannot be absorbed")
    dtype = _latent_type(qn.dtype if latent_dtype is None else latent_dtype)
    return _mla_forward((qn, qr, c, kr, uk, uv), mask, absorb=True, dtype=dtype)


def certify_mla_absorption(region, tensors=None, *, mask=None, profile=None, residency=None,
                           fold_rope=False, latent_dtype=None) -> RewriteCertificate:
    require(not fold_rope, "decoupled RoPE cannot be absorbed")
    if latent_dtype is not None:
        require(_latent_type(latent_dtype) == _latent_type(region.latent_dtype),
                "latent accumulation differs from region")
    plan = plan_mla_absorption(region, profile=profile, residency=residency)
    if plan.choice != "absorb" or tensors is None:
        return _rejected("A.mla", "missing numerical bindings or absorption not selected")
    r = region
    tensors = tuple(tensors)
    qn, qr, c, kr, uk, uv = _mla_inputs(tensors, np.float64)
    require(qn.shape[-2:] == (r.shared_prefix_streams * r.q, r.dn)
            and qr.shape[-1] == r.dr and c.shape[-2:] == (r.S, r.dc)
            and uv.shape[-2] == r.dv and
            ((r.B == r.H == 1 and all(x.ndim == 2 for x in (qn, qr, c, kr, uk, uv)))
             or (qn.shape[:-2] == (r.B, r.H) and c.shape[:-2] == (r.B, 1)
                 and uk.shape[:-2] == uv.shape[:-2] == (r.H,))), "MLA region mismatch")
    require(r.shared_prefix_streams == 1 or mask is not None, "shared queries need explicit visibility")
    ref = _mla_forward(tensors, mask, absorb=False, dtype=np.float64)
    got = execute_mla_absorbed(*tensors, mask=mask, latent_dtype=np.float64)
    check = compare_tensors(got, ref, atol=1.e-12)
    require(check["passed"], "FP64 MLA identity failed")
    fenced = tuple(map(bf16_fence_np, tensors))
    dtype = _latent_type(r.latent_dtype)
    a = bf16_fence_np(_mla_forward(fenced, mask, absorb=False, dtype=dtype))
    b = bf16_fence_np(execute_mla_absorbed(*fenced, mask=mask, latent_dtype=dtype))
    metrics = _metrics(a, b, bf16=True)
    if metrics[0] > 2 or metrics[1] >= .01:
        return _rejected("A.mla", "BF16 observation exceeds MLA envelope")
    return _issue("A.mla", r, ("Q_N @ W_UK", "P @ C", "latent @ W_UV.T"),
                  plan.flops_eliminated, plan.io_bytes_eliminated,
                  ("decoupled RoPE", "full precision latent", "FP64 identity", "BF16 observation"),
                  metrics=metrics, scope="kv_cache", source_ids=(r.op_id,),
                  contract=(dtype.__name__, mask),
                  witnesses=(("fp64_max_abs", check["max_abs"]),
                             ("bindings", digest_payload(tensors)), ("region", r)))


def _normal_scale(values, gain, dtype):
    """Reject loss at either exponent boundary, including a cast that flushes to zero."""
    product = values.astype(np.float64) * gain
    stored = product.astype(dtype)
    require(np.isfinite(stored).all() and np.array_equal(stored, product)
            and np.all((abs(gain) == 1) | (stored == 0) | (abs(stored) >= np.finfo(dtype).tiny)),
            "inexact or out-of-range scale")
    return stored


def _fold_matrix(w, gain, codec, mode, x, xg, scale_dtype, tensor_scale, *, prefused=None):
    """Replay offline replacement masters or transform the stored weight locally."""
    if codec == "w8a8":
        require(w.shape[1] * 128**2 < 2**31, "INT32 overflow")
        codes, scales = quantize_int8(w)
        changed = _normal_scale(scales, gain[0], np.float32)
        orig_q, orig_s = quantize_int8(xg)
        new_q, new_s = quantize_int8(x)
        require(np.array_equal(orig_q, new_q) and np.array_equal(orig_s, new_s * gain[0]),
                "activation quantization changed")
        return (codes * changed[:, None], _linear(xg, (codes, scales), codec),
                _linear(x, (codes, changed), codec))
    if prefused is not None:
        master, policy = prefused
        original = prefusion._quantized(w.astype(np.float64, copy=False), policy)
        folded = prefusion._quantized(master, policy)
    elif codec == "q4_g64":
        dtype = np.float16 if scale_dtype in ("fp16", "float16") else np.float32
        codes, scale, bias = pack_q4_g64(w, scale_dtype=dtype)
        original = unpack_q4_g64(codes, scale, bias)
        folded = unpack_q4_g64(codes, _normal_scale(scale, gain[::64], dtype),
                               _normal_scale(bias, gain[::64], dtype))
    elif codec == "nvfp4":
        codes, scales = encode_codec(w, codec, tensor_scale=tensor_scale)
        original = decode_codec(codes, scales, codec, tensor_scale=tensor_scale, dtype=np.float32)
        if mode == "master_calibration":
            policy = prefusion.GammaFoldPolicy("nvfp4_e4m3fn", 16, "e4m3fn", tensor_scale, True)
            require(all(m.admitted for m in prefusion.calibrate_gamma(policy, x, w, gain)),
                    "master calibration exceeds excess KL gate")
            codes, scales = encode_codec(w * gain, codec, tensor_scale=tensor_scale)
        else:
            changed = swar_e4m3fn_unpack(scales) * gain[::16]
            scales = swar_e4m3fn_pack(changed)
            require(np.array_equal(swar_e4m3fn_unpack(scales), changed), "E4M3FN scale overflow")
        folded = decode_codec(codes, scales, codec, tensor_scale=tensor_scale, dtype=np.float32)
    else:
        store = bf16_fence_np if codec == "bf16" else np.float32
        original = store(w)
        folded = store(w.astype(np.float64) * gain) if codec == "bf16" else store(original * gain)
    if mode != "master_calibration" and np.all(np.frexp(abs(gain))[0] == .5):
        require(np.array_equal(folded, _normal_scale(original, gain, np.float32)),
                "weight rounding changed")
    return folded, _linear(xg, original), _linear(x, folded)


def certify_rmsnorm_gamma_fold(gamma, weights, x_norm, *, codec="bf16", consumers=None,
                               tied=False, immutable=True, scale_offset=0., bf16_before_scale=False,
                               head_dim=None, rotary_dim=None, group_size=None, scale_dtype=None,
                               tensor_scale=1., has_master_fp=False, allow_bounded=False, strict=False,
                               _prefusion_result=None):
    """Certify one complete fanout on supplied normalized rows and read-only masters.

    Pass one output-major matrix or a tuple in consumer order. Packed formats return
    the decoded transformed weights for the oracle. No static code repacking is implied.
    """
    try:
        single = isinstance(weights, np.ndarray)
        matrices = (weights,) if single else tuple(weights)
        require(immutable is True and not tied and matrices and all(
            isinstance(w, np.ndarray) and w.ndim == 2 and w.size and w.dtype.kind == "f"
            and not w.flags.writeable and np.isfinite(w).all() for w in matrices),
            "expected immutable untied floating weights")
        require(not any(np.may_share_memory(w, other) for i, w in enumerate(matrices)
                        for other in (*matrices[:i], gamma)), "shared weight storage")
        if consumers is not None:
            require(len(consumers) == len(matrices) and all(
                getattr(o, "op", o) in (K.Linear, "linear", "Linear") for o in consumers),
                "incomplete or nonlinear fanout")
        require(np.ndim(scale_offset) == 0 and np.isfinite(scale_offset), "invalid gain offset")
        g = np.asarray(gamma, dtype=np.float32) + np.float32(scale_offset)
        rows = np.asarray(x_norm, dtype=np.float32)
        require(g.ndim == 1 and rows.ndim in (2, 3) and rows.size and np.isfinite(rows).all()
                and rows.shape[-1] == len(g) and all(w.shape[1] == len(g) for w in matrices),
                "gain, normalized rows or weight shape")
        if head_dim is not None or rotary_dim is not None:
            ok, why = check_qk_norm_rope_commutation(g, head_dim=head_dim, rotary_dim=rotary_dim)
            require(ok, why)
        result = check_codec_gamma_legality(codec, g, group_size=group_size, scale_dtype=scale_dtype,
                                            has_master_fp=has_master_fp, allow_bounded=allow_bounded,
                                            require_exact=not allow_bounded)
        require(result.legal, result.reason)
        exact = result.tier == "exact"
        require(not bf16_before_scale or exact, "bf16_before_scale rounding fence")
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            fence = np.float32 if codec == "f32" else bf16_fence_np
            base = bf16_fence_np(rows) if bf16_before_scale else rows
            x, xg = fence(base), fence(base * g)
            if exact:
                require(np.all((abs(g) == 1) | (rows == 0) | (abs(rows) >= np.finfo(np.float32).tiny))
                        and np.array_equal(xg, _normal_scale(x, g, np.float32)),
                        "activation rounding changed")
            folded, observations = [], []
            replacements = dict(_prefusion_result.replacements) if _prefusion_result is not None else None
            for i, w in enumerate(matrices):
                prefused = None
                if replacements is not None:
                    prefused = replacements[consumers[i].weights[0]], _prefusion_result.report.policy
                new, ref, got = _fold_matrix(w, g, codec, result.transform_mode, x, xg,
                                              scale_dtype, tensor_scale, prefused=prefused)
                require(np.isfinite(new).all(), "nonfinite folded weight")
                if exact:
                    require(compare_tensors(got, ref, bit_exact=True)["passed"], "changed dot product")
                observations.append(_metrics(fence(ref), fence(got), bf16=codec != "f32"))
                new.flags.writeable = False
                folded.append(new)
        metrics = tuple(map(max, zip(*observations)))
        require(metrics[1] <= .1, "gamma KL gate")
        replacement = folded[0] if single else tuple(folded)
        cert = _issue(Rule.DIAGONAL_SCALE.value, (gamma, weights, x_norm), replacement, rows.size,
                      0, ("complete linear fanout", "immutable weights", result.transform_mode,
                          "activation fence", "numerical replay"), tier=result.tier, metrics=metrics,
                      witnesses=(("codec", codec), ("consumers", len(matrices)), ("rows", rows.size)),
                      contract=(scale_offset, bf16_before_scale, head_dim, rotary_dim, tensor_scale,
                                group_size, scale_dtype))
        return replacement, cert
    except (TypeError, ValueError, ArithmeticError) as exc:
        if strict:
            raise
        return None, _rejected(Rule.DIAGONAL_SCALE.value, exc)


def certify_arithmetic_site(site, values):
    """Promote only the existing exact, private diagonal or permutation proofs."""
    require(site.op in (Rule.DIAGONAL_SCALE, Rule.INVERSE_FRAME), "unsupported exact site")
    w = AlgebraicRewriteWitness(site.op, ("source",), ("replacement",), "x", (site.width,))
    result = verify_arithmetic_witness(site, w, AlgebraicExposurePolicy(), values)
    if site.op is Rule.INVERSE_FRAME:
        require(np.array_equal(result, values), "inverse permutation mismatch")
        flops, size = 0, result.size * (4 if site.codec == "f32" else 2)
    else:
        flops, size = result.size, 0
    return _issue(site.op.value, (site, values), result, flops, size,
                  ("private", "frozen", "exact arithmetic witness"), tier="exact",
                  metrics=(0, 0.), witnesses=(("site", site),))


def _graph_gamma_candidates(spec, plan, masters, policy):
    """Use prefusion's full graph ownership and stored-gain checks before issuing receipts."""
    graph = prefusion._GammaGraph(spec, plan.contract)
    effects = dict(plan.certificate.effects)
    for norm in spec.ops:
        if norm.op is not K.RMSNorm or not norm.weights or not effects.get(norm.op_id):
            continue
        name = norm.outputs[0].name
        x = masters.get((norm.op_id, "x_norm"))
        users = graph.users[name]
        if x is None or not users or not users[0].weights:
            continue
        w = graph.weights[users[0].weights[0]]
        if w.codec not in ("bf16", "q4_g64", "nvfp4"):
            continue
        fmt = "nvfp4_e4m3fn" if w.codec == "nvfp4" else w.codec
        fmt_policy = prefusion.GammaFoldPolicy(fmt, w.group_size or 1, w.scale_dtype, has_master_fp=True)
        kw = dict(contract=plan.contract, policy=fmt_policy, masters=masters, x_norm=x)
        result = prefusion.fold_gamma(spec, norm.op_id, **kw)
        if result is None and policy.allow_bounded:
            result = prefusion.fold_gamma(spec, norm.op_id, precondition=prefusion.BOUNDED_KL_PRECONDITION,
                                          **kw)
        if result is None:
            continue
        gamma = masters[norm.weights[0]]
        stored = graph.weights[norm.weights[0]].codec
        gamma = bf16_fence_np(gamma) if stored == "bf16" else gamma.astype(
            np.float16 if stored == "fp16" else np.float32)
        gain = np.tile(gamma, norm.outputs[0].shape[-1] // gamma.size)
        weights = tuple(masters[o.weights[0]] for o in users)
        _, cert = certify_rmsnorm_gamma_fold(
            gain, weights, x, codec=w.codec, consumers=users, scale_dtype=w.scale_dtype,
            scale_offset=dict(norm.attrs).get("scale_offset", 0.), has_master_fp=True,
            allow_bounded=policy.allow_bounded, _prefusion_result=result)
        if not cert.sound:
            continue
        region = (norm, *users)
        count = effects[norm.op_id].bit_count() * plan.contract.streams * len(gain)
        # Exact replay of a sample cannot promote an offline bounded variant.
        bitwise = "bitwise" in result.report.precondition.observations
        yield _issue(cert.rule, region, result.replacements, count, 0, cert.conditions_checked,
                     tier=cert.tier if bitwise else "epsilon_bounded", metrics=(cert.max_ulp, cert.max_kl_mbpb),
                     source_ids=tuple(o.op_id for o in region), contract=plan.contract,
                     witnesses=(("calibration", cert.receipt_digest),))


def plan_algebraic_elimination(spec, sliced_plan, *, policy=None, profile=None, masters=None,
                               mla_regions=()) -> tuple[RewriteCertificate, ...]:
    """Collect graph folds and optional region-local proofs, preserving the observation contract.

    Masters are named read-only weights plus normalized rows under (norm_id, "x_norm").
    MLA entries are (region, tensors) or regions with tensors under their op_id.
    """
    policy = verify_exact_elimination_policy(policy)
    candidates = []
    if spec is not None or sliced_plan is not None:
        verify_causal_slice_soundness(spec, sliced_plan, sliced_plan.contract, sliced_plan.certificate)
        if masters and sliced_plan.training_graph is None:
            candidates.extend(_graph_gamma_candidates(spec, sliced_plan, masters, policy))
        if policy.allow_bounded and sliced_plan.training_graph is not None:
            exposure = expose_algebraic_dead_work(
                spec, sliced_plan, AlgebraicExposurePolicy(
                    max_fidelity=FidelityTier.REAL_EXACT_BOUNDED_FP,
                    observe="gradients", fp32_dot_limit=.02, finite_vjp=True),
                allow_real_exact_bounded_fp=True)
            for w in exposure.rewrites:
                if w.rule_id is Rule.MASKED_DW:
                    candidates.append(_issue(
                        w.rule_id.value, w, w.after_ops, w.cost_gate.delta.flops, 0,
                        ("finite VJP", "zero adjoints", "dot envelope"), source_ids=w.before_ops,
                        contract=sliced_plan.contract, witnesses=(("fp32_envelope", w.envelope),)))
    if policy.allow_bounded:
        for entry in mla_regions:
            if isinstance(entry, MLARegion):
                region, tensors = entry, (masters or {}).get(entry.op_id)
            else:
                region, tensors = entry
            candidates.append(certify_mla_absorption(region, tensors, profile=profile))
    enabled = tuple(c for c in candidates if c.tier != "exact" or c.rule in policy.default_on_exact_rules)
    return select_elimination(enabled, allow_bounded=policy.allow_bounded, max_kl_mbpb=policy.max_kl_mbpb,
                              max_ulp=policy.max_ulp)


def verify_elimination(cert, *, policy=None) -> None:
    policy = verify_exact_elimination_policy(policy)
    verify_rewrite_certificate(cert, policy=policy)
    require(cert.tier != "exact" or cert.rule in policy.default_on_exact_rules, "disabled exact rule")
    require(cert.receipt_digest and cert.source_digest and cert.replacement_digest and cert.contract_digest,
            "missing elimination provenance")
    evidence = dict(cert.witnesses)
    if cert.rule == "A.chain":
        dims = evidence.get("dimensions")
        require(type(dims) is tuple and len(dims) == 4 and cert.source_digest == digest_payload(dims),
                "missing chain geometry")
        bindings = evidence.get("bindings")
        require(cert.numcheck_digest and type(bindings) is bytes and len(bindings) == 32,
                "missing chain numerical evidence")
        m, k, r, n = dims
        require(cert.flops_eliminated == 2 * (m*k*r + m*r*n - k*r*n - m*k*n) > 0
                and cert.io_bytes_eliminated == evidence.get("unit_bytes", 0) * (m*r - k*n) > 0
                and evidence.get("write_read_bytes") == 2 * cert.io_bytes_eliminated
                and evidence.get("fp32_envelope") == chain_error_bound(k, r), "chain receipt mismatch")
    elif cert.rule == "A.mla":
        r = evidence.get("region")
        require(type(r) is MLARegion and digest_payload(r) == cert.source_digest
                and cert.numcheck_digest and evidence.get("bindings")
                and cert.max_ulp <= 2 and cert.max_kl_mbpb < .01
                and evidence.get("fp64_max_abs", 1.) <= 1e-12,
                "missing MLA evidence")
        plan = plan_mla_absorption(r)
        require((plan.flops_eliminated, plan.io_bytes_eliminated) ==
                (cert.flops_eliminated, cert.io_bytes_eliminated), "MLA cost mismatch")
    elif cert.rule == Rule.MASKED_DW.value:
        require(0 < evidence.get("fp32_envelope", 0) <= .02, "missing adjoint bound")
    else:
        require(cert.rule in (Rule.DIAGONAL_SCALE.value, Rule.INVERSE_FRAME.value)
                and cert.numcheck_digest, "unknown or unchecked arithmetic rule")


def lower_elimination(region, cert, *, capabilities=frozenset(), policy=None,
                      arrays=None) -> EliminationIR | None:
    """Require matching region and chain operands, rule capability and observer admission."""
    try:
        verify_elimination(cert, policy=policy)
        if cert.rule not in capabilities or digest_payload(region) != cert.source_digest:
            return None
        if cert.rule == "A.chain":
            bindings = dict(cert.witnesses)["bindings"]
            if arrays is None or digest_payload(*_chain_operands(arrays, region[-1])) != bindings:
                return None
        ops = {
            "A.chain": ("BC", "A(BC)"), "A.mla": ("Q_N @ W_UK", "P @ C", "latent @ W_UV.T"),
            "E.diagonal": ("fold_diagonal",), "E.inverse_pair": ("identity",),
            "F.masked_dot": ("contract_active",),
        }
        return EliminationIR(region, cert, ops[cert.rule])
    except (ValueError, TypeError, ArithmeticError, KeyError):
        return None


def lower_mla_absorption(region, cert, *, capabilities=frozenset(), policy=None):
    ir = lower_elimination(region, cert, capabilities=capabilities, policy=policy)
    return AbsorbedMLA(region, cert, policy) if ir is not None and cert.rule == "A.mla" else None


@dataclass(frozen=True, slots=True)
class SharedPrefixRegion:
    """A common history with private tails, or a forest of candidate projections."""
    shared_prefix_streams: int
    prefix_len: int
    suffix_lens: tuple[int, ...]
    n_heads: int
    kv_heads: int
    head_dim: int
    elem_bytes: int = 2
    kind: Literal["decode", "radix_prefill", "tree"] = "decode"
    parents: tuple[int, ...] = ()
    experts: int = 0
    top_k: int = 0
    op_id: str = "shared_prefix"

    def __post_init__(self):
        require(self.kind in ("decode", "radix_prefill", "tree")
                and isinstance(self.op_id, str) and self.op_id, "invalid prefix region")
        require(all(type(x) is int and x > 0 for x in (self.shared_prefix_streams,
                self.n_heads, self.kv_heads, self.head_dim, self.elem_bytes))
                and self.n_heads % self.kv_heads == 0, "invalid prefix geometry")
        require(type(self.suffix_lens) is tuple and type(self.parents) is tuple
                and (len(self.suffix_lens) == self.shared_prefix_streams
                     or (self.kind == "tree" and not self.suffix_lens))
                and all(type(x) is int and x >= 0 for x in (
                    self.prefix_len, self.experts, self.top_k, *self.suffix_lens))
                and self.top_k <= self.experts and bool(self.top_k) == bool(self.experts),
                "invalid prefix lengths or expert selection")
        require(bool(self.parents) == (self.kind == "tree")
                and all(type(p) is int and -1 <= p < i for i, p in enumerate(self.parents)),
                "expected topologically ordered tree parents")


@dataclass(frozen=True, slots=True)
class PrefixFactoringPlan:
    region: SharedPrefixRegion
    logical_tokens: int
    distinct_tokens: int
    logical_pairs: int
    distinct_pairs: int
    kv_write_bytes_saved: int
    projection_flops_saved: int


def plan_prefix_factoring(region: SharedPrefixRegion, *,
                          projection_flops_per_token: int) -> PrefixFactoringPlan:
    """Count per-layer projection and commit savings. Pair counts are per query head."""
    require(isinstance(region, SharedPrefixRegion) and type(projection_flops_per_token) is int
            and projection_flops_per_token >= 0, "invalid prefix projection cost")

    def triangular(n):
        return n * (n + 1) // 2

    if region.kind == "tree":
        depths = []
        internal = set(region.parents)
        for parent in region.parents:
            depths.append(1 if parent < 0 else depths[parent] + 1)
        paths = [depth for i, depth in enumerate(depths) if i not in internal]
        logical, distinct = sum(paths), len(depths)
        pairs, unique_pairs = sum(map(triangular, paths)), sum(depths)
    else:
        prefix, tails = region.prefix_len, region.suffix_lens
        logical = region.shared_prefix_streams * prefix + sum(tails)
        distinct = prefix + sum(tails)
        # Decode evaluates one query per stream, including its current KV in the tail.
        pairs = unique_pairs = logical
        if region.kind == "radix_prefill":
            pairs = sum(triangular(prefix + u) for u in tails)
            unique_pairs = triangular(prefix) + sum(prefix * u + triangular(u) for u in tails)
    saved = logical - distinct
    row_bytes = 2 * region.kv_heads * region.head_dim * region.elem_bytes
    return PrefixFactoringPlan(region, logical, distinct, pairs, unique_pairs,
                               0 if region.kind == "decode" else saved * row_bytes,
                               saved * projection_flops_per_token)
