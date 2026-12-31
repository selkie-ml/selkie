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


STOCK = dict(bw_read_gbs=1440., peak_mxu_tflops=852.4, tau_launch_us=200.)
_INT8_RATIO = 1478. / STOCK["peak_mxu_tflops"]
_DELTA = .12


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


def _fit(rows, prior, ridge, delta):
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
    center = np.log(prior)
    lo, hi = np.log([.01, .001, .001]), np.log([1441.5, 852.4, 1e5])

    def evaluate(z):
        bw, mxu, tau = np.exp(z)
        mem, dot = (work / (bw, mxu)).T
        pred = np.maximum(mem, dot) + tau
        residual = np.r_[np.log(pred) - log_y, z[axes] - targets]
        jac = np.stack((-mem*(mem >= dot), -dot*(dot > mem), np.full_like(dot, tau)), 1)
        jac = np.vstack((jac/pred[:, None], np.eye(3)[axes]))
        clipped = np.minimum(np.abs(residual), delta)
        cost = weights @ (clipped * (np.abs(residual) - .5*clipped))
        return cost + .5*ridge*np.sum((z-center)**2), residual, jac

    best = np.inf
    for rates in ([1., 1.], [.05, 1.], [1., .05]):
        z = center.copy()
        z[:2] += np.log(rates)
        z[2] = min(z[2], log_y.min() - 1.)
        z = np.clip(z, lo, hi)
        cost, r, jac = evaluate(z)
        for _ in range(40):
            w = weights * delta / np.maximum(np.abs(r), delta)
            lhs = jac.T * w
            step = np.linalg.solve(lhs @ jac + (ridge + 1e-10)*np.eye(3),
                                   lhs @ r + ridge*(z-center))
            if np.max(np.abs(step)) < 1e-7:
                break
            for scale in (1., .5, .25, .125, .03125, .00390625):
                nxt = np.clip(z - scale*step, lo, hi)
                new, error, deriv = evaluate(nxt)
                if new < cost:
                    z, cost, r, jac = nxt, new, error, deriv
                    break
            else:
                break
        if cost < best:
            best, result = cost, np.exp(z)
    return result


def _overlay(rows, stock, ridge, delta):
    rates = _fit(rows, stock, ridge, delta)
    families = {}
    for name in sorted({r["family"] for r in rows}):
        subset = [r for r in rows if r["family"] == name]
        p = _fit(subset, rates, ridge, delta)
        # Candidate-specific efficiencies break ties between schedules with
        # identical logical work. Shrink log effects toward zero on small folds.
        residuals = defaultdict(list)
        for row, pred in zip(subset, _predict(_work(subset), p)):
            residuals[row["variant"]].append(np.log(1000*row["dev_ms"]/pred))
        effects = {}
        for variant, values in residuals.items():
            errors = np.asarray(values)
            offset = 0.
            for _ in range(24):
                w = delta / np.maximum(np.abs(errors - offset), delta)
                offset = (w @ errors) / (w.sum() + 1.)
            effects[variant] = float(np.exp(offset))
        families[name] = dict(effective_hbm_gbs=float(p[0]), effective_mxu_tflops=float(p[1]),
                              launch_overhead_us=float(p[2]), variant_time_factors=effects)
    return dict(global_rates=dict(zip(STOCK, rates.tolist())), families=families)


def predict_us(row, overlay):
    """Apply a fitted overlay using only static candidate information."""
    family = overlay["families"].get(row["family"])
    if family is None:
        params = [overlay["global_rates"][k] for k in STOCK]
        factor = 1.
    else:
        params = [family[k] for k in ("effective_hbm_gbs", "effective_mxu_tflops", "launch_overhead_us")]
        factor = family["variant_time_factors"].get(row["variant"], 1.)
    return float(_predict(_work([row]), params)[0] * factor)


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
    rows = list(records)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if any(not isinstance(row.get(k), str) or not row[k] for k in ("family", "group_id", "variant")):
            raise ValueError("expected family, group_id and variant")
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
    obs = np.array([r["dev_ms"]*1000 for r in rows])
    baseline = _predict(_work(rows), stock)
    cv = np.empty_like(obs)
    folds = {}
    for key, ids in groups.items():
        train = [r for r in rows if r["group_id"] != key]
        folds[key] = _overlay(train, stock, ridge, delta)
        cv[ids] = [predict_us(rows[i], folds[key]) for i in ids]
    overlay = _overlay(rows, stock, ridge, delta)
    for name, family in overlay["families"].items():
        subset = [ids for ids in groups.values() if rows[ids[0]]["family"] == name]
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
