"""Strict JSON and compact terminal receipts."""
from dataclasses import fields, is_dataclass
import json
import math

import numpy as np

from .types import ExitCode


def resolve_exit_code(failures=False, infra_error=False, skipped=False):
    if failures:
        return ExitCode.NUMERICAL_FAIL
    if infra_error:
        return ExitCode.INFRA_ERROR
    return ExitCode.INCOMPLETE_BUDGET if skipped else ExitCode.PASS


def json_safe(value):
    if is_dataclass(value):
        return {field.name: json_safe(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {key: json_safe(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"__nonfinite__": str(value)}
    return value


def decode_nonfinite(obj):
    if set(obj) == {"__nonfinite__"} and obj["__nonfinite__"] in ("inf", "-inf", "nan"):
        return float(obj["__nonfinite__"])
    return obj


def dumps(value):
    return json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False, indent=2)


def loads(data):
    return json.loads(data, object_hook=decode_nonfinite)


def format_report(report):
    rows = [f"{report.backend}  {report.tier.value}  seed {report.seed}",
            "   case                        checks"]
    for case in report.cases:
        checks = case["checks"]
        rows.append(f"{case['verdict']}  {case['name']:<27} {sum(c.passed for c in checks)}/{len(checks)}")
    for failure in report.autopsies:
        w = failure.worst_coord
        rows.append(f"✗  {failure.failure_key.op_name}  {failure.predicted_class}  "
                    f"worst_coord {w.output_index}{w.index}  {w.candidate} vs {w.reference}")
        if failure.kl_mbpb is not None:
            rows.append(f"   KL {failure.kl_bpb:g} BPB  {failure.kl_mbpb:g} mBPB")
    for reason in report.skipped:
        rows.append(f"⊘  skipped_due_to_budget  {reason}")
    for error in report.checks_summary.get("errors", ()):
        rows.append(f"✗  {error}")
    cost = report.cost
    rows.extend((f"KL  {report.checks_summary['kl_bpb']:.6g} BPB  "
                 f"{report.checks_summary['kl_mbpb']:.6g} mBPB",
                 f"cold_vs_warm {cost.cold_vs_warm}  compile_ms {cost.compile_ms:.3f}  "
                 f"warm_exec_ms {cost.warm_exec_ms:.3f}  wall_ms {cost.wall_ms:.3f}",
                 f"{report.checks_summary['verdict']} Overall  {report.status}"))
    return "\n".join(rows)
