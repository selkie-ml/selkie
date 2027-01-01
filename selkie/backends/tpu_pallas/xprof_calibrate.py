"""Offline Trillium roofline overlay. No device runtime or table mutation.

Times are microseconds, rates decimal, errors and regrets fractions. Inputs
are candidate rows with family, group_id, variant, dev_ms, bytes_accessed,
flops and optional sustained XProf fields. Group IDs identify entire workloads
across variants. Counters are training evidence only, never prediction features.
"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from ...learn_math import check_digest, fit_affine
from ...lower import tpu_schedule
from ...target import TPU_HARDWARE_PROFILES


STOCK = dict(bw_read_gbs=1440., peak_mxu_tflops=852.4, tau_launch_us=200.)
_INT8_RATIO = 1478. / STOCK["peak_mxu_tflops"]
_DELTA = .12
# Pass 16 v6e fenced tile-byte slopes reached 1,569 GB/s with four DMA slots.
# Match Wave 67A physical_bounds_v2. This is a sanity envelope, not a port spec.
DMA4_LIMIT_GBS = 1.10 * 1440.


def canonical_family(family, group_id):
    """Separate recurrent scans from state streaming in legacy receipts."""
    if family == "gdn":
        key = group_id.lower()
        if "prefill" in key or "backward" in key:
            return "gdn_prefill"
        if any(op in key for op in ("decode", "verify", "commit", "tree")):
            return "gdn_decode"
    return family


def counter_summaries(receipt, *, peak_hbm_gbs=STOCK["bw_read_gbs"]):
    """Read nested Pass 7 summaries or aggregate live or JSON XSpace records."""
    if isinstance(receipt, (str, Path)):
        receipt = json.loads(Path(receipt).read_text())
    found = []

    def visit(node):
        if isinstance(node, (list, tuple)):
            if node and (hasattr(node[0], "op_name") or
                         isinstance(node[0], dict) and "op_name" in node[0] and "gpu_us" in node[0]):
                from ...counters import KernelCounterRecord
                from .counter_capture import summarize_sustained_xprof_metrics
                found.append(summarize_sustained_xprof_metrics(
                    [KernelCounterRecord.from_dict(op) if isinstance(op, dict) else op for op in node],
                    peak_hbm_gbs=peak_hbm_gbs))
                return
            for item in node:
                visit(item)
        elif isinstance(node, dict):
            if "sustained_dram_bw_gbs" in node and "op_count" in node:
                summary = dict(node)
                if "mxu_pct" in node:
                    summary.setdefault("weighted_tensor_unit_pct", node["mxu_pct"])
                found.append(summary)
            else:
                for item in node.values():
                    visit(item)

    visit(receipt)
    if not found:
        raise ValueError("no sustained XProf counters in receipt")
    return found


def _work(rows):
    # Units chosen so dividing by the corresponding rate gives microseconds.
    return np.array([(r["bytes_accessed"]/1e3, r["flops"]/1e6 /
                      (_INT8_RATIO if r.get("precision") == "int8" else 1.))
                     for r in rows], dtype=float)


def _predict(work, params):
    return params[2] + np.max(work / params[:2], axis=1)


def _fit(rows, prior, ridge, delta, variants=(), *, live_anchors=None, limits=None, terms=None):
    """Projected Huber IRLS on log(tau + max(bytes/bw, flops/peak)).

    Run from both sides of the roofline kink. Counter rates supply weak
    log-rate observations because leaf occupancy includes idle intervals.
    """
    work = _work(rows)
    log_y = np.log([1000*r["dev_ms"] for r in rows])
    anchors = []
    for r in rows if live_anchors is None else live_anchors:
        for i, key in enumerate(("sustained_dram_bw_gbs", "weighted_tensor_unit_pct")):
            value = r.get(key)
            if value is not None and value > 0 and np.isfinite(value):
                peak = STOCK["peak_mxu_tflops"] if live_anchors is None else prior[1]
                rate = value if i == 0 else peak * value / 100
                anchors.append((i, np.log(rate), .03 if live_anchors is None else r["weight"]))
    axes = np.array([i for i, _, _ in anchors], dtype=int)
    targets = np.array([v for _, v, _ in anchors])
    weights = np.r_[np.ones(len(rows)), [w for _, _, w in anchors]]
    # One log multiplier per schedule, shrunk toward the family roofline.
    # Its log-time derivative is service / (launch + service), so samples
    # dominated by launch have little leverage on the inferred work rate.
    design = np.array([[r["variant"] == v for v in variants] for r in rows], dtype=float)
    if variants:
        # Fix the common scale ambiguity between the two rates and all
        # multipliers. The geometric mean schedule has unit work factor.
        design -= 1. / len(variants)
    center = np.r_[np.log(prior), np.zeros(len(variants))]
    eye = np.eye(len(center))
    if limits is None:
        limits = (DMA4_LIMIT_GBS if all(r.get("dma_slots") == 4 for r in rows) else 1441.5, 852.4)
    lo, hi = np.log([.01, .001, .001]), np.log([*limits, 1e5])

    def evaluate(z):
        bw, mxu, tau = np.exp(z[:3])
        factor = np.exp(design @ z[3:])
        if terms is None:
            mem, dot = (work / (bw, mxu)).T * factor
            service = np.maximum(mem, dot)
            db, dp = -mem*(mem >= dot), -dot*(dot > mem)
        else:
            # Derivatives of the deployed directional, partially overlapped cost.
            read, fixed, ops, vmem, overlap, reduction = terms
            mem, dot = read/bw + fixed, ops/mxu
            compute = np.maximum(dot, vmem)
            service = factor * (mem + compute - overlap*np.minimum(mem, compute) + reduction)
            db = -factor * read/bw * (1 - overlap*(mem < compute))
            dp = -factor * dot * (dot >= vmem) * (1 - overlap*(compute <= mem))
        pred = service + tau
        residual = np.r_[np.log(pred) - log_y, z[axes] - targets]
        jac = np.stack((db, dp, np.full_like(dot, tau)), 1)
        jac = np.column_stack((jac, design * service[:, None]))
        jac = np.vstack((jac/pred[:, None], eye[axes]))
        clipped = np.minimum(np.abs(residual), delta)
        cost = weights @ (clipped * (np.abs(residual) - .5*clipped))
        return cost + .5*ridge*np.sum((z-center)**2), residual, jac

    best = np.inf
    for rates in ([1., 1.], [.05, 1.], [1., .05]):
        z = center.copy()
        z[:2] += np.log(rates)
        z[2] = min(z[2], log_y.min() - 1.)
        z[:3] = np.clip(z[:3], lo, hi)
        cost, r, jac = evaluate(z)
        for _ in range(40):
            w = weights * delta / np.maximum(np.abs(r), delta)
            lhs = jac.T * w
            step = np.linalg.solve(lhs @ jac + (ridge + 1e-10)*eye,
                                   lhs @ r + ridge*(z-center))
            if np.max(np.abs(step)) < 1e-7:
                break
            for scale in (1., .5, .25, .125, .03125, .00390625):
                nxt = z - scale*step
                nxt[:3] = np.clip(nxt[:3], lo, hi)
                nxt[3:] = np.clip(nxt[3:], -20., 20.)
                new, error, deriv = evaluate(nxt)
                if new < cost:
                    z, cost, r, jac = nxt, new, error, deriv
                    break
            else:
                break
        if cost < best:
            if variants:
                z[3:] -= z[3:].mean()
            best, result = cost, np.exp(z)
    return result


def _overlay(rows, stock, ridge, delta):
    rates = _fit(rows, stock, ridge, delta)
    families = {}
    for name in sorted({r["family"] for r in rows}):
        subset = [r for r in rows if r["family"] == name]
        variants = sorted({r["variant"] for r in subset})
        # Anchor the joint fit at the pooled family estimate. Both fits
        # see only the training workloads, including their counter evidence.
        pooled = _fit(subset, rates, ridge, delta)
        p = _fit(subset, pooled, ridge, delta, variants)
        effects = dict(zip(variants, p[3:].tolist()))
        # Old overlays multiply the entire prediction. Keep that field
        # neutral for new overlays so launch is paid exactly once.
        families[name] = dict(effective_hbm_gbs=float(p[0]), effective_mxu_tflops=float(p[1]),
                              launch_overhead_us=float(p[2]), variant_work_factors=effects,
                              variant_time_factors=dict.fromkeys(variants, 1.))
    return dict(global_rates=dict(zip(STOCK, rates.tolist())), families=families)


def predict_us(row, overlay):
    """Apply a fitted overlay using only static candidate information."""
    name = canonical_family(row["family"], row.get("group_id", ""))
    family = overlay["families"].get(name, overlay["families"].get(row["family"]))
    if "physical" in overlay:
        schedule, workload = _live_candidate(row)
        return tpu_schedule.score_tpu_schedule(schedule, profile=_V6E, calibration=overlay,
                                               workload=workload)
    work = _work([row])
    if family is None:
        params = [overlay["global_rates"][k] for k in STOCK]
        factor = 1.
    else:
        params = [family[k] for k in ("effective_hbm_gbs", "effective_mxu_tflops", "launch_overhead_us")]
        work *= family.get("variant_work_factors", {}).get(row["variant"], 1.)
        factor = family["variant_time_factors"].get(row["variant"], 1.)
    prediction = float(_predict(work, params)[0] * factor)
    if family is not None and "gdn_state_ns" in family:
        center = [overlay["global_rates"][k] for k in STOCK]
        state = _predict(_work([row]), center)[0] + family["gdn_state_ns"] * _state_work(row)
        prediction = max(prediction, float(state))
    return prediction


def _logo_metrics(obs, stock, cv, groups, *, choices=None):
    def metrics(pred, selected=None):
        regrets = []
        for i, ids in enumerate(groups):
            chosen = ids[np.argmin(pred[ids]) if selected is None else selected[i]]
            regrets.append(obs[chosen] / obs[ids].min() - 1.)
        return (float(np.mean(np.abs(pred/obs - 1.))),
                float(np.mean(2*np.abs(pred-obs)/(pred+obs))),
                float(np.mean(regrets)), float(max(regrets)))

    bm, bs, before, worst_before = metrics(stock)
    cm, cs, regret, worst = metrics(cv, choices)
    change = regret - before
    safe = change <= .002 and worst <= max(worst_before, .05)
    gain = change <= -.005 or (bs > 0 and (cs-bs)/bs <= -.02)
    decision = "enabled" if safe and gain else "prediction_only" if cs < bs else "diagnostic"
    if len(groups) < 4:
        decision = "diagnostic"
    return dict(baseline_mape=bm, baseline_smape=bs, baseline_logo_regret=before,
                baseline_max_group_regret=worst_before, cv_mape=cm, cv_smape=cs,
                logo_regret=regret, max_group_regret=worst, decision=decision,
                improvement_mape_pct=100*(bm-cm)/bm if bm else None,
                improvement_smape_pct=100*(bs-cs)/bs if bs else None,
                regret_delta=change, regret_reduction_x=before/regret if regret else None)


def fit_and_evaluate_logo_cv(records, *, ridge=.05, delta=_DELTA):
    """Refit global rates, family priors and schedule effects inside each fold.

    Predictions are in input order. The deployable all-data fit is computed
    last. Undefined ratios are None for strict JSON serialization.
    """
    return _evaluate(records, ridge, delta, _overlay)


def _validated_rows(records, ridge, delta):
    rows = [dict(row) for row in records]
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row.get("provenance") == "diagnostic_only_synthetic_sync":
            raise ValueError("expected unprofiled operational timings")
        if any(not isinstance(row.get(k), str) or not row[k] for k in ("family", "group_id", "variant")):
            raise ValueError("expected family, group_id and variant")
        row["family"] = canonical_family(row["family"], row["group_id"])
        if (not np.isfinite([row["dev_ms"], row["bytes_accessed"], row["flops"]]).all()
                or row["dev_ms"] <= 0 or min(row["bytes_accessed"], row["flops"]) < 0
                or row.get("finite") is False):
            raise ValueError("invalid candidate timing, work or numerical result")
        groups[row["group_id"]].append(i)
    if not np.isfinite([ridge, delta]).all() or ridge < 0 or delta <= 0:
        raise ValueError("need nonnegative ridge and positive Huber delta")
    if any(len({rows[i]["family"] for i in ids}) != 1 for ids in groups.values()):
        raise ValueError("group_id must identify a single workload family")
    return rows, groups


def _evaluate(records, ridge, delta, build):
    rows, groups = _validated_rows(records, ridge, delta)
    if len(groups) < 2:
        raise ValueError("need at least two groups, nonnegative ridge and positive Huber delta")

    stock = np.array(list(STOCK.values()))
    obs = np.array([r["dev_ms"]*1000 for r in rows], dtype=float)
    baseline = _predict(_work(rows), stock)
    cv = np.empty_like(obs)
    folds = {}
    for key, ids in groups.items():
        train = [r for r in rows if r["group_id"] != key]
        folds[key] = build(train, stock, ridge, delta)
        cv[ids] = [predict_us(rows[i], folds[key]) for i in ids]
    overlay = build(rows, stock, ridge, delta)
    choices = {}
    if "physical" in overlay:
        for group, ids in groups.items():
            pairs = [_live_candidate(rows[i]) for i in ids]
            candidates = [s for s, _ in pairs]
            legal = [s for s, work in pairs if tpu_schedule.legal_tpu_schedule(
                s, profile=_V6E, workload=work)]
            # Only static validation metadata is attached, after fold prediction.
            # Non-executable regimes can support predictions but cannot certify ranking.
            folds[group].update(held_out_group=group, held_out_family=rows[ids[0]]["family"],
                                legal_schedules=len(set(legal)), all_legal=len(legal) == len(pairs))
            choices[group] = tpu_schedule.winning_schedule_index(
                candidates, cv[ids], folds[group].get("uncertainty", .01))
    for name, family in overlay["families"].items():
        subset = [ids for ids in groups.values() if rows[ids[0]]["family"] == name]
        if not subset:
            family.update(n_groups=0, n_samples=0, decision="diagnostic")
            continue
        indices = np.concatenate(subset)
        local = np.split(np.arange(len(indices)), np.cumsum(list(map(len, subset)))[:-1])
        selected = [choices[rows[ids[0]]["group_id"]] for ids in subset] if choices else None
        m = _logo_metrics(obs[indices], baseline[indices], cv[indices], local, choices=selected)
        family.update(n_groups=len(subset), n_samples=len(indices), mape_before=m["baseline_mape"],
                      mape_after=m["cv_mape"], regret_before=m["baseline_logo_regret"],
                      regret_after=m["logo_regret"], decision=m["decision"])
    selected = list(choices.values()) if choices else None
    return dict(**_logo_metrics(obs, baseline, cv, list(groups.values()), choices=selected), **overlay,
                ridge=ridge, huber_delta=delta,
                n_groups=len(groups), n_samples=len(rows), folds=folds, stock=STOCK.copy(),
                baseline_us=baseline.tolist(), cv_us=cv.tolist())


_PURE_ROOF_FAMILIES = ("dense_stream", "stream", "pure_mxu_roof")
_ORGAN_FAMILIES = {"gdn": ("gdn_prefill", "gdn_decode")}


def _local_family(rows, center, ridge, delta):
    work = _work(rows)
    mem, dot = (work/center[:2]).T
    pred = _predict(work, center)
    jac = np.stack((-mem*(mem >= dot), -dot*(dot > mem), np.full_like(dot, center[2])), axis=1)
    variants = sorted({r["variant"] for r in rows})
    effects = np.array([[r["variant"] == v for v in variants] for r in rows], float)
    A = np.column_stack((jac/pred[:, None], effects))
    y = np.log([1000*r["dev_ms"] for r in rows]/pred)
    prior = np.r_[np.full(3, max(ridge, 1e-10)), np.ones(len(variants))]
    hi = np.full(len(prior), 8.)
    hi[:2] = np.log(1.05)
    fit = fit_affine(A, y, np.ones(len(rows)), prior, np.full_like(hi, -8.), hi, delta=delta)
    p = center*np.exp(fit.u[:3])
    return dict(effective_hbm_gbs=float(p[0]), effective_mxu_tflops=float(p[1]),
                launch_overhead_us=float(p[2]), variant_time_factors=dict(zip(
                    variants, np.exp(fit.u[3:]).tolist())), certified=fit.certified)


def _state_work(row):
    # Counts in thousands, so ns per state element gives us. A byte is
    # the fallback work unit for receipts without an explicit state count.
    return row.get("state_elements", row["bytes_accessed"])/1000.


def _state_cost(rows, center):
    predictions = _predict(_work(rows), center)
    costs = [(1000*r["dev_ms"]-p)/_state_work(r) for r, p in zip(rows, predictions) if _state_work(r)]
    return max(0., float(np.median(costs))) if costs else 0.


def _share_gdn(rows, center, families, ridge, delta):
    """Nested LOGO on the training split only. Transfer one additive VPU cost."""
    organ = _ORGAN_FAMILIES["gdn"]
    members = [r for r in rows if r["family"] in organ]
    groups = sorted({r["group_id"] for r in members})
    if len(groups) < 2:
        return
    changes = defaultdict(list)
    for g in groups:
        held = [r for r in members if r["group_id"] == g]
        train = [r for r in members if r["group_id"] != g]
        name = held[0]["family"]
        local = [r for r in train if r["family"] == name]
        cost = _state_cost(train, center)
        solo = dict(global_rates=dict(zip(STOCK, center)),
                    families={name: _local_family(local, center, ridge, delta)} if local else {})
        before = np.array([predict_us(r, solo) for r in held])
        # Estimate the remaining state cost after the independent local fit.
        shared = np.maximum(before, _predict(_work(held), center) +
                            cost*np.array([_state_work(r) for r in held]))
        times = np.array([r["dev_ms"] for r in held])
        changes[name].append((times[shared.argmin()]-times[before.argmin()])/times.min())
    if any(np.mean(ds) > .002 for ds in changes.values()):
        return
    cost = _state_cost(members, center)
    if cost <= 0:
        return
    for name in organ:
        family = families.setdefault(name, dict(effective_hbm_gbs=float(center[0]),
                                                effective_mxu_tflops=float(center[1]),
                                                launch_overhead_us=float(center[2]),
                                                variant_time_factors={}))
        family["gdn_state_ns"] = cost


def fit_local_logo_cv(records, *, physical_rates=None, physical_digest=None,
                      ridge=.05, delta=_DELTA, allow_organ_sharing=False):
    """Offline diagnostic LOGO. Only pure roofs may change the common center."""
    if physical_digest is not None:
        check_digest(physical_digest)
    if physical_rates is not None:
        physical_rates = np.asarray(physical_rates, float)
        if (physical_rates.shape != (3,) or not np.isfinite(physical_rates).all()
                or min(physical_rates) <= 0):
            raise ValueError("invalid physical center")

    def build(rows, stock, ridge, delta):
        roofs, partitions = [], defaultdict(list)
        for row in rows:
            if row["family"] in _PURE_ROOF_FAMILIES:
                roofs.append(row)
            else:
                partitions[row["family"]].append(row)
        center = stock if physical_rates is None else physical_rates
        if roofs and physical_rates is None:
            center = _fit(roofs, stock, ridge, delta)
        families = {f: _local_family(subset, center, ridge, delta)
                    for f, subset in sorted(partitions.items())}
        if allow_organ_sharing:
            _share_gdn(rows, center, families, ridge, delta)
        rates = dict(zip(STOCK, center.tolist()))
        return dict(global_rates=rates, tier_b_rates=rates, physical_digest=physical_digest,
                    families=families)

    return _evaluate(records, ridge, delta, build)


_V6E = TPU_HARDWARE_PROFILES["tpu_v6e_1"]


def _live_candidate(row):
    """Use recorded geometry when available, otherwise explicit issued work."""
    family = canonical_family(row["family"], row.get("group_id", ""))
    precision = row.get("precision", "int8" if family == "w8a8_dense" else "bf16")
    slots = row.get("dma_slots")
    if slots is not None and (type(slots) is not int or slots not in (2, 4)):
        raise ValueError("missing physical DMA regime")
    impl = row.get("implementation_id", "dma_dense" if slots else "legacy")
    split = row.get("split_k", 1)
    schedule = tpu_schedule.TpuSchedule(
        family, row.get("tile_m", 8), row.get("tile_n", 256), row.get("tile_k", 256),
        row.get("buffers", 2), split, _V6E.tpu.mosaic_limit_bytes,
        "int32" if precision in ("int8", "s8") else "float32",
        "ordered" if split == 1 else "two_stage", ("tpu_pipeline",), slots, impl)
    write = row.get("write_bytes", 0)
    work = dict(row)
    work.setdefault("read_bytes", row["bytes_accessed"] - write)
    return schedule, work


def _regime(schedule):
    return str(schedule.dma_slots or "legacy") + (
        "/int8" if schedule.accumulate_dtype == "int32" else "/bf16")


def _center(physical, key):
    slots, precision = key.split("/")
    bw = (physical.get("hbm_read_gbs", _V6E.dram_read_gbs) if slots == "legacy"
          else physical["dma_read_gbs"][slots])
    peak = physical["mxu_int8_tops" if precision == "int8" else "mxu_bf16_tflops"]
    return bw, peak, physical["step_overhead_us"]


def fit_live_logo_cv(records, *, physical, anchors=(), ridge=.05, delta=_DELTA):
    """Refit family/precision/depth effects inside LOGO. Physical probes stay independent."""
    from .counter_capture import extract_xprof_anchors

    rows, groups = _validated_rows(records, ridge, delta)
    if tpu_schedule.diagnostic_evidence(physical) or any(
            tpu_schedule.diagnostic_evidence(r) or r.get("parity_ok") is False or
            r.get("legal") is False for r in rows):
        raise ValueError("expected unprofiled legal operational timings")
    physical = dict(physical, dma_read_gbs={str(k): v for k, v in physical["dma_read_gbs"].items()})
    rates = (*_center(physical, "2/bf16"), *_center(physical, "4/int8"), *_center(physical, "legacy/bf16"))
    if not physical.get("dispatch_diagnostic_only"):
        rates += (physical["dispatch_us"],)
    if (not np.isfinite(rates).all() or min(rates) <= 0 or
            physical["dma_read_gbs"]["4"] > DMA4_LIMIT_GBS or
            physical["dma_read_gbs"]["2"] > 1440*1.03):
        raise ValueError("invalid physical TPU center")
    diagnostics = extract_xprof_anchors(anchors)

    def build(train, stock, ridge, delta):
        # Assign a group-level counter once, even if its variants span regimes.
        partitions, owners = defaultdict(list), {}
        for row in train:
            schedule, workload = _live_candidate(row)
            pair = row["family"], _regime(schedule)
            terms = tpu_schedule.pricing_terms(schedule, profile=_V6E, calibration=physical, workload=workload)
            variant = f"dma{schedule.dma_slots}" if schedule.dma_slots else schedule.implementation_id
            partitions[pair].append(dict(row, variant=variant, terms=terms))
            owners.setdefault(row["group_id"], pair)
        weak = extract_xprof_anchors([*train, *(a for a in diagnostics if a["group_id"] in owners)])
        families = {}
        for (name, key), subset in sorted(partitions.items()):
            center = _center(physical, key)
            variants = sorted({r["variant"] for r in subset})
            local = [a for a in weak if owners[a["group_id"]] == (name, key)]
            limit = DMA4_LIMIT_GBS if key.startswith("4/") else 1440*1.03
            p = _fit(subset, center, ridge, delta, variants, live_anchors=local,
                     limits=(min(limit, center[0]*1.05), center[1]*1.05),
                     terms=np.asarray([r["terms"] for r in subset]).T)
            family = families.setdefault(name, dict(regimes={}))
            family["regimes"][key] = dict(effective_hbm_gbs=float(p[0]), effective_mxu_tflops=float(p[1]),
                launch_overhead_us=float(p[2]), variant_work_factors=dict(zip(variants, p[3:].tolist())))
        return dict(physical, physical=physical, families=families, anchors=weak,
                    provenance=tpu_schedule.LOGO_PROVENANCE)

    if len(groups) < 2:
        report = dict(build(rows, None, ridge, delta), decision="prediction_only", folds={},
                      n_groups=len(groups), n_samples=len(rows))
    else:
        report = _evaluate(rows, ridge, delta, build)
    legal = all(fold["all_legal"] for fold in report["folds"].values())
    enabled = False
    for name, family in report["families"].items():
        ids = sorted(g for g, fold in report["folds"].items()
                     if fold["held_out_family"] == name and fold["legal_schedules"] >= 2)
        count = len(ids)
        rank = legal and count >= 4 and family.get("decision") == report["decision"] == "enabled"
        family.update(competing_groups=count, competing_group_ids=ids, provenance=tpu_schedule.LOGO_PROVENANCE,
                      ranking="enabled" if rank else "prediction_only")
        enabled |= rank
    report["ranking"] = "enabled" if enabled else "prediction_only"
    if not enabled and report["decision"] == "enabled":
        report["decision"] = "prediction_only"
    return report
