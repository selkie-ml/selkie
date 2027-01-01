"""Read-only Move III exports using the closed Wave 56 wire contract."""
from collections.abc import Sequence
from copy import copy
import json
import math
from statistics import fmean

import numpy as np

from ..learn_math import Design, PHYSICAL_PARAM_NAMES, canonical_json
from ..target import LearnKey
from .learn_contracts import (DecisionRecord, GaussianBlock, LocalPhysicsPosterior, Posterior,
                              RegretCertificate, Wave56Snapshot)
from .learn_store import LearnStore


_MAX_PAYLOAD = 4 * 1024 * 1024
# GaussianBlock permits arbitrary identifiers for local experiments. Only
# shipped coordinates and the generic affine axes belong on the wire.
_COORDINATES = frozenset(name for family in Design().families for name in family.names) | {"x", "y"}


def measured_regret(selected_us: float, admissible_us: Sequence[float]) -> float | None:
    """Return regret against an observed minimum, or None without a comparable minimum."""
    if any(type(x) not in (float, int) or not math.isfinite(x) or x <= 0
           for x in (selected_us, *admissible_us)):
        raise ValueError("expected positive finite timings")
    if not admissible_us:
        return None
    fastest = min(admissible_us)
    if fastest > selected_us + 1e-12 * max(1., selected_us):
        return None
    regret = max(0., selected_us / fastest - 1.)
    if not math.isfinite(regret):
        raise ValueError("nonfinite regret")
    return regret


def _validate(snapshot):
    if type(snapshot) is not Wave56Snapshot:
        raise ValueError("expected Wave56Snapshot")
    try:
        # Reconstruct even frozen records to recheck nested dimensions, PSD,
        # digest formats, enum values, identity ordering and closed fields.
        checked = Wave56Snapshot.from_dict(snapshot.to_dict())
        if checked.physical.names != PHYSICAL_PARAM_NAMES or any(
                type(f.conditional) is not GaussianBlock or not _COORDINATES.issuperset(f.conditional.names)
                for f in checked.families):
            raise ValueError("unknown export coordinate")
        return checked
    except (TypeError, KeyError, AttributeError, OverflowError, RecursionError, np.linalg.LinAlgError) as exc:
        raise ValueError("malformed Wave 56 snapshot") from exc


def export_wave56(store: LearnStore, posterior: Posterior) -> Wave56Snapshot:
    # A writable handle tombstones corrupt records on read. Preserve its
    # directory identity checks while disabling even these recovery writes.
    if not store.readonly:
        store = copy(store)
        store.readonly = True
    control = store.read_control()
    if control.key_digest != posterior.key.digest:
        raise ValueError("posterior namespace mismatch")
    return _validate(Wave56Snapshot.from_posterior(posterior, control.decisions))


def export_wave56_readonly(key: LearnKey, posterior: Posterior, *, root=None) -> Wave56Snapshot:
    with LearnStore.open(key, root=root, readonly=True) as store:
        return export_wave56(store, posterior)


def export_local_physics_posterior(posterior: Posterior, *, overlay=None,
                                   decisions: Sequence[DecisionRecord] = (), priors=None,
                                   regret_certificate=None) -> LocalPhysicsPosterior:
    if regret_certificate is None:
        regrets = []
        for record in decisions:
            if type(record) is not DecisionRecord:
                raise ValueError("expected a decision record")
            if record.comparison_kind == "measured" and record.regret is not None:
                regrets.append(record.regret)
        regret_certificate = RegretCertificate(logo_realized_regret=fmean(regrets) if regrets else None,
                                               max_group_regret=max(regrets, default=None))
    return LocalPhysicsPosterior.from_posterior(posterior, overlay=overlay, priors=priors,
                                                regret_certificate=regret_certificate)


def snapshot_to_json(snapshot: Wave56Snapshot) -> str:
    payload = canonical_json(_validate(snapshot).to_dict())
    if len(payload) > _MAX_PAYLOAD:
        raise ValueError("oversize Wave 56 snapshot")
    return payload


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON key")
    return data


def _number(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite number")
    return value


def snapshot_from_json(payload: str) -> Wave56Snapshot:
    if type(payload) is not str or len(payload) > _MAX_PAYLOAD:
        raise ValueError("expected a bounded JSON string")
    try:
        data = json.loads(payload, object_pairs_hook=_unique, parse_constant=_number, parse_float=_number)
        return _validate(Wave56Snapshot.from_dict(data))
    except (TypeError, KeyError, AttributeError, OverflowError, RecursionError, np.linalg.LinAlgError) as exc:
        raise ValueError("malformed Wave 56 snapshot") from exc
