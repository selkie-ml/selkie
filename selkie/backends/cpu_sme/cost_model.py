"""Price measured CPU58 worker configurations without extrapolating speedup."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, isfinite

from ...learn_math import check_digest, digest_json
from ...runtime.learn_store import LearnStore, _decode, _publish, _read


@dataclass(frozen=True, slots=True)
class CpuChoice:
    workers: int
    fast_only: bool
    isa: str
    tile_m: int
    tile_n: int
    tile_k: int
    packing: str
    predicted_us: float
    calibration_digest: str


_SCHEMA = "selkie.learn.cpu_selector.v1"
_curves: dict[str, tuple[object, dict]] = {}
_roots = {}


def bind_selector_root(key_digest, root):
    # PhysicalFit has a namespace digest, but no filesystem path.
    if len(_roots) >= 16 and key_digest not in _roots:
        _roots.pop(next(iter(_roots)))
    _roots[key_digest] = root


def _name(fit):
    return f"cpu_selector_{check_digest(fit.evidence_digest)[:16]}.json"


def _positive(x):
    return type(x) in (int, float) and isfinite(x) and x > 0


def _validate_selector(record, fit):
    """Validate both the sealed envelope and every field consumed by pricing."""
    payload = record["payload"]
    if (record["schema"] != _SCHEMA or record["key_digest"] != fit.key_digest
            or record["evidence_digest"] != fit.evidence_digest
            or payload["calibration_digest"] != fit.evidence_digest
            or record["payload_sha256"] != digest_json(payload)
            or set(payload) != {"isa", "worker_scaling", "calibration_digest"}
            or not isinstance(payload["isa"], str) or not payload["isa"]
            or not isinstance(payload["worker_scaling"], list) or not payload["worker_scaling"]):
        raise ValueError("invalid CPU selector envelope")
    seen = set()
    for curve in payload["worker_scaling"]:
        w = curve["workers"]
        if (type(w) is not int or not 1 <= w <= 64 or w in seen or type(curve["fast_only"]) is not bool
                or not _positive(curve["dispatch_us"]) or not _positive(curve["q4_gbs"])
                or curve["implementation"] not in ("cpu58", "numpy")
                or not all(_positive(curve["pack_us_per_byte"][kind])
                           for kind in ("bf16", "fp32", "int8", "q4"))
                or not curve["working_sets"] or not curve["matrix"]):
            raise ValueError("invalid CPU worker curve")
        seen.add(w)
        for point in curve["working_sets"]:
            if (point["mode"] not in ("read", "write", "copy") or not _positive(point["gbs"])
                    or not _positive(point["working_set_bytes"])):
                raise ValueError("invalid CPU bandwidth point")
        for point in curve["matrix"]:
            if (point["variant"] not in ("numpy", "prepared", "inclusive", "micro58")
                    or point["kind"] not in ("bf16", "fp32", "int8")
                    or not isinstance(point["isa"], str) or not point["isa"]
                    or not all(_positive(point[k]) for k in ("m", "n", "k", "tops"))):
                raise ValueError("invalid CPU matrix point")
    return payload


def _remember(fit, root, payload):
    if len(_curves) >= 8:
        _curves.pop(next(iter(_curves)))
    _curves[fit.evidence_digest] = (root, payload)
    return payload


def publish_selector(fit, diagnostics, root):
    """Use the store's private namespace lock, 0600 staging file, fsync and replace."""
    if not fit.persistable or not fit.bw_accepted or diagnostics.get("wipe_ok") is not True:
        return False
    try:
        payload = {key: diagnostics[key] for key in ("isa", "worker_scaling", "calibration_digest")}
        record = dict(schema=_SCHEMA, key_digest=fit.key_digest, evidence_digest=fit.evidence_digest,
                      payload=payload, payload_sha256=digest_json(payload))
        _validate_selector(record, fit)
        with LearnStore.open_physical(fit.key_digest, root=root) as store:
            with store._transaction(write=True) as (_, directory):
                _publish(directory, _name(fit), record, lambda obj: _validate_selector(obj, fit))
        return True
    except (OSError, TypeError, KeyError, ValueError, OverflowError):
        return False


def curves_for_fit(fit, *, root=None, reload=False):
    if not fit.persistable or not fit.bw_accepted:
        return {}
    if root is None:
        root = _roots.get(fit.key_digest)
    cached = _curves.get(fit.evidence_digest)
    if not reload and cached and cached[0] == root:
        return cached[1]
    _curves.pop(fit.evidence_digest, None)
    try:
        with LearnStore.open_physical(fit.key_digest, root=root, readonly=True) as store:
            with store._transaction() as (_, directory):
                raw = _read(directory, _name(fit))
        if raw is not None:
            return _remember(fit, root, _decode(raw, lambda obj: _validate_selector(obj, fit)))
    except (OSError, TypeError, ValueError, OverflowError):
        pass
    return {}


def resolve_calibration(calibration, *, root=None):
    if calibration == "auto":
        # Use the same lazy provider discovery as open_learning, even when
        # the runner is the first CPU module requested by the application.
        from ...runtime.learn_registry import resolve_learning_backend
        provider = resolve_learning_backend("cpu_sme")
        if provider is None:
            return None
        try:
            calibration = provider.cached_calibration(root)
        finally:
            provider.close()
    if isinstance(calibration, dict) or calibration is None:
        return calibration
    if getattr(calibration, "bw_accepted", False):
        curves = curves_for_fit(calibration, root=root)
        return dict(curves, selector_available=bool(curves), dram_read_gbs=calibration.dram_read_gbs,
                    dram_write_gbs=calibration.dram_write_gbs, calibration_digest=calibration.evidence_digest)
    return None


def _bandwidth(curve, data, size, mode):
    points = [p for p in curve.get("working_sets", ()) if p["mode"] == mode]
    if points:
        # Use the first measured footprint covering this panel set, and
        # the coldest measured point beyond the end of the sweep.
        return min(points, key=lambda p: (p["working_set_bytes"] < size,
                                          abs(p["working_set_bytes"] - size)))["gbs"]
    return curve.get("bandwidth_gbs", data.get(f"dram_{mode}_gbs", 13.))


def _matrix(curve, kind, m, n, k):
    points = [p for p in curve.get("matrix", ()) if p["kind"] == kind and
              p["variant"] in ("prepared", "numpy")]
    if not points:
        return {}
    return min(points, key=lambda p: (abs(p["m"] - m), abs(p["k"] - k), abs(p["n"] - n)))


def select_cpu_choice(m, n, k, kind="bf16", *, calibration=None, workers=None, reuse=1,
                      fast_only=None, scratch_bytes=0, reduction_us=0., dictionary=None,
                      default_workers=1):
    """Score the CPU panel ABI. Only an already compatible codec may select Q4/Q8."""
    if (any(type(x) is not int or x < 1 for x in (m, n, k)) or not isfinite(reuse) or reuse < 1
            or workers is not None and (type(workers) is not int or workers < 1)
            or scratch_bytes < 0 or reduction_us < 0):
        raise ValueError("invalid CPU projection geometry")
    data = resolve_calibration(calibration) or {}
    digest = data.get("calibration_digest") or digest_json(data)
    curves = data.get("worker_scaling") or [dict(workers=workers or default_workers)]
    if workers is not None:
        # Borrow only the nearest measured rates. Never multiply them by a worker ratio.
        curves = [dict(min(curves, key=lambda c: abs(c["workers"] - workers)), workers=workers)]
    q4 = kind in ("q4", "q4_g64")
    if q4 and k % 64:
        raise ValueError("Q4 requires complete groups of 64")
    precision = "int8" if kind == "q8" else kind
    step = 64 if q4 else 4 if precision == "int8" else 1 if kind == "fp32" else 2
    width = .5 if q4 else 4 / step
    pm, pn, pk = 32 * ceil(m/32), 32 * ceil(n/32), step * ceil(k/step)
    a = pm * pk * (4 if q4 else width)
    b = pn * pk * width + (pn * pk // 64 * 8 if q4 else 0)
    output = 4 * m * n
    choices = []
    for curve in curves:
        w = curve["workers"]
        fast = curve.get("fast_only", w == 1) if fast_only is None else fast_only
        if workers and fast_only is None and workers > max(
                (c["workers"] for c in data.get("worker_scaling", ()) if c.get("fast_only")), default=1):
            fast = False
        dispatch = curve.get("dispatch_us", 0.)
        point = _matrix(curve, precision, m, n, k)
        isa = point.get("isa", curve.get("isa", data.get("isa", "portable")))
        tops = point.get("tops", curve.get("tops", .01))
        pack = curve.get("pack_us_per_byte", {}).get(precision, 0.)
        pack_a, pack_b = a * pack, b * pack
        packing = "raw"
        if q4 or kind == "q8":
            packing = "packed_q4" if q4 else "packed_q8"
            pack_b = 0.
        elif pack_b:
            # Only retain a panel when the saved repacks cover a pool dispatch.
            packing = "prepacked" if (reuse - 1) * pack_b > dispatch else "inline"
        if (kind == "bf16" and m == 1 and reuse > 1 and dictionary is not None
                and dictionary.admitted(n, k, w)):
            packing = "dictionary"
        persistent = packing in ("prepacked", "dictionary")
        amortize = reuse if persistent else 1
        for tile in sorted({pm, min(pm, 256), min(pm, 64)}):
            blocks = ceil(m / tile)
            size = int(b + (a + output) * tile / pm + scratch_bytes)
            read = _bandwidth(curve, data, size, "read")
            write = _bandwidth(curve, data, size, "write")
            if q4:
                read = curve.get("q4_gbs", read)
            # M blocks reread weights. Scratch is produced and consumed once.
            # Measured packing already includes the source and panel stores.
            memory = ((a + blocks * b + scratch_bytes) / read + (output + scratch_bytes) / write) / 1000
            compute = 2 * m * n * k / (1e6 * tops)
            service = max(memory, compute)
            if packing == "dictionary":
                service = dictionary.gate_metrics["median_dict_ns"] / 1000
            # Each signed Q8 digit rereads B and repacks its activation.
            passes = 4 if kind == "q8" else 1
            total = passes * (blocks * dispatch + pack_a + service) + pack_b / amortize + reduction_us
            choices.append(CpuChoice(w, fast, isa, tile, pn, pk, packing, total, digest))
    best = min(c.predicted_us for c in choices)
    return min((c for c in choices if c.predicted_us <= best * 1.02),
               key=lambda c: (c.workers, c.predicted_us, -c.tile_m))


def execution_choice(m, n, k, kind, *, calibration, policy, workers, default_workers,
                     reuse, dictionary=None):
    """Enforce execution invariants even for a caller-supplied policy."""
    choice = (policy or select_cpu_choice)(
        m, n, k, kind, calibration=calibration, workers=workers, reuse=reuse,
        default_workers=default_workers, dictionary=dictionary)
    if workers is not None and workers != choice.workers:
        choice = replace(choice, workers=workers, fast_only=False)
    if choice.packing == "dictionary" and (
            dictionary is None or m != 1 or kind != "bf16" or not dictionary.admitted(n, k, choice.workers)):
        choice = replace(choice, packing="raw")
    if (choice.workers < 1 or choice.tile_m < 32 or choice.tile_n < 32
            or choice.tile_m % 32 or choice.tile_n % 32):
        raise ValueError("invalid CPU panel choice")
    return choice


def run_panels(ext, kind, left, right, out, k, choice, policy=0, full=False):
    """Slice complete row panels, preserving the full reduction and contiguous output."""
    for start in range(0, len(out), choice.tile_m):
        stop = start + choice.tile_m
        ext.gemm(kind, left[start//32:stop//32], right, out[start:stop], k,
                 choice.workers, choice.fast_only, policy, full)


def gated_dictionary(ext, right, n, k, choice, reuse):
    """Opt-in, immutable, single-owner BF16 GEMV only. Benchmark on synthetic A."""
    import numpy as np
    from .cpu58_ops import Bf16DictPlan, Cpu58Error

    if choice.workers != 1 or reuse <= 1:
        return None
    try:
        plan = Bf16DictPlan(right, n, k, reuse=int(reuse), workers=1, enforce_gate=True)
    except (Cpu58Error, OSError, RuntimeError):
        return None
    logical = right.transpose(0, 2, 1, 3).reshape(len(right)*32, -1)[:n, :k]
    if not np.array_equal(plan.decode(), logical):
        return None
    left = np.zeros((1, (k+1)//2, 32, 2), np.uint16)
    left[0, :, 0] = 0x3f80
    if k % 2:
        left[0, -1, 0, 1] = 0
    out = np.empty((1, n), np.float32)

    def raw(x):
        ext.gemm(0, x, right, out, k, 1, choice.fast_only)

    if plan.evaluate_gate(raw, left) and np.array_equal(out, plan.run(left)):
        return plan
    return None
