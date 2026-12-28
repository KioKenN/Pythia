"""Availability aggregate and JSON-safe conversion for the review UI.

``wait_aggregate`` is the availability view for a wait set: exact expected wall
copies from the allocation belief plus the baseline hypergeometric tail, with
the model-consistent ``P(no live copy)`` multiplying the per-tile zeros.
``_json_safe`` turns numpy scalars and non-finite floats into plain JSON types.
"""

from __future__ import annotations

import numpy as np

from . import paths  # noqa: F401
from .model_gbm import hyper_dist
from .prior import wait_stats
from .report import tile_name

__all__ = ["wait_aggregate"]


def _json_safe(x):
    """Recursively convert numpy scalars and non-finite floats for JSON."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if np.isfinite(v) else None
    return x


def wait_aggregate(view: dict, M, wait_types, label: str = "") -> dict:
    """Availability aggregate for a wait set ``S`` (Milestone-1 + model).

    Exact quantities: expected wall copies ``sum_k M[k, wall]`` and the
    baseline hypergeometric tail.  The model-consistent ``P(no live copy)``
    multiplies the per-tile mean-matched hypergeometric zeros -- only
    marginals are modelled, so cross-type independence is an explicit
    approximation (stated in the payload and the report).
    """
    types = [int(k) for k in wait_types]
    r = np.asarray(view["r34"], dtype=np.int64)
    caps = np.asarray(view["caps"], dtype=np.float64)
    u = int(view["unseen_total"])
    cw = float(caps[3])
    base = wait_stats(view, types)
    exp_model = float(sum(float(M[k, 3]) for k in types))
    p_none = 1.0
    for k in types:
        if int(r[k]) <= 0:
            continue
        p_none *= float(hyper_dist(float(M[k, 3]), int(r[k]), u)[0])
    p_none = float(np.clip(p_none, 0.0, 1.0))
    return {
        "label": label,
        "types": [int(k) for k in types],
        "names": [tile_name(k) for k in types],
        "dead": [int(k) for k in types if int(r[k]) <= 0],
        "unseen": int(sum(int(r[k]) for k in types)),
        "expected_wall_model": exp_model,
        "expected_wall_base": float(base["expected_wall"]),
        "p_none_base": float(base["p_none"]),
        "p_at_least_one_base": float(base["p_at_least_one"]),
        "p_at_least_one": float(1.0 - p_none),
        "p_draw_next": float(exp_model / cw) if cw else 0.0,
        "capacity_wall": int(cw),
        "capacity_total": u,
        "note": "P(no live copy) multiplies per-tile model-consistent "
                "hypergeometric zeros (cross-type independence "
                "approximation); expected counts are exact",
    }
