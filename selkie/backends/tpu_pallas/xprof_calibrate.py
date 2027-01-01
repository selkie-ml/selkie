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


STOCK = dict(bw_read_gbs=1440., peak_mxu_tflops=852.4, tau_launch_us=200.)
_INT8_RATIO = 1478. / STOCK["peak_mxu_tflops"]
_DELTA = .12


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
                found.append(dict(node))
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


def _fit(rows, prior, ridge, delta, variants=()):
    """Projected Huber IRLS on log(tau + max(bytes/bw, flops/peak)).

    Run from both sides of the roofline kink. Counter rates supply weak
    log-rate observations because leaf occupancy includes idle intervals.
    """
    work = _work(rows)
    log_y = np.log([1000*r["dev_ms"] for r in rows])
    anchors = []
    for r in rows:
        for i, key in enumerate(("sustained_dram_bw_gbs", "weighted_tensor_unit_pct")):
            value = r.get(key)
            if value is not None and value > 0 and np.isfinite(value):
                rate = value if i == 0 else STOCK["peak_mxu_tflops"] * value / 100
                anchors.append((i, np.log(rate)))
    axes = np.array([i for i, _ in anchors], dtype=int)
    targets = np.array([v for _, v in anchors])
    weights = np.r_[np.ones(len(rows)), np.full(len(anchors), .03)]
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
    lo, hi = np.log([.01, .001, .001]), np.log([1441.5, 852.4, 1e5])

    def evaluate(z):
        bw, mxu, tau = np.exp(z[:3])
        mem, dot = (work / (bw, mxu)).T * np.exp(design @ z[3:])
        service = np.maximum(mem, dot)
        pred = service + tau
        residual = np.r_[np.log(pred) - log_y, z[axes] - targets]
        jac = np.stack((-mem*(mem >= dot), -dot*(dot > mem), np.full_like(dot, tau)), 1)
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


def _logo_metrics(obs, stock, cv, groups):
    def metrics(pred):
        regrets = []
        for ids in groups:
            chosen = ids[np.argmin(pred[ids])]
            regrets.append(obs[chosen] / obs[ids].min() - 1.)
        return (float(np.mean(np.abs(pred/obs - 1.))),
                float(np.mean(2*np.abs(pred-obs)/(pred+obs))),
                float(np.mean(regrets)), float(max(regrets)))

    bm, bs, before, worst_before = metrics(stock)
    cm, cs, regret, worst = metrics(cv)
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


def _evaluate(records, ridge, delta, build):
    rows = [dict(row) for row in records]
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if any(not isinstance(row.get(k), str) or not row[k] for k in ("family", "group_id", "variant")):
            raise ValueError("expected family, group_id and variant")
        row["family"] = canonical_family(row["family"], row["group_id"])
        if (not np.isfinite([row["dev_ms"], row["bytes_accessed"], row["flops"]]).all()
                or row["dev_ms"] <= 0 or min(row["bytes_accessed"], row["flops"]) < 0
                or row.get("finite") is False):
            raise ValueError("invalid candidate timing, work or numerical result")
        groups[row["group_id"]].append(i)
    if len(groups) < 2 or not np.isfinite([ridge, delta]).all() or ridge < 0 or delta <= 0:
        raise ValueError("need at least two groups, nonnegative ridge and positive Huber delta")
    if any(len({rows[i]["family"] for i in ids}) != 1 for ids in groups.values()):
        raise ValueError("group_id must identify a single workload family")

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
    for name, family in overlay["families"].items():
        subset = [ids for ids in groups.values() if rows[ids[0]]["family"] == name]
        if not subset:
            family.update(n_groups=0, n_samples=0, decision="diagnostic")
            continue
        indices = np.concatenate(subset)
        local = np.split(np.arange(len(indices)), np.cumsum(list(map(len, subset)))[:-1])
        m = _logo_metrics(obs[indices], baseline[indices], cv[indices], local)
        family.update(n_groups=len(subset), n_samples=len(indices), mape_before=m["baseline_mape"],
                      mape_after=m["cv_mape"], regret_before=m["baseline_logo_regret"],
                      regret_after=m["logo_regret"], decision=m["decision"])
    return dict(**_logo_metrics(obs, baseline, cv, list(groups.values())), **overlay,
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
