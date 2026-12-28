"""Apply stored post-hoc probability calibration maps.

Pythia only *applies* calibration here: the shipped JSON maps are loaded with
:func:`load_calibration` and applied by :func:`apply_calibration` (binary heads:
Platt / isotonic) and :func:`apply_grid_calibration` (the M7.1 ``(han, fu)``
payment grid: vector scaling).  :func:`logit`, :func:`sigmoid` and
:func:`apply_log_odds` are the small primitives those maps and the danger stack
share; :func:`softmax` is the grid renormaliser.

Pythia only *applies* the stored maps; the fitting and the fit-quality metrics
are not part of this package.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = [
    "logit", "sigmoid", "platt_apply", "isotonic_apply", "apply_calibration",
    "apply_log_odds", "softmax", "vector_scale_apply", "apply_grid_calibration",
    "load_calibration",
]


def logit(p, eps: float = 1e-6):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def platt_apply(p, spec: dict):
    if not spec or spec.get("kind") != "platt":
        return np.asarray(p, dtype=np.float64)
    return sigmoid(float(spec.get("a", 1.0)) * logit(p)
                   + float(spec.get("b", 0.0)))


def isotonic_apply(p, spec: dict):
    if not spec or spec.get("kind") != "isotonic":
        return np.asarray(p, dtype=np.float64)
    out = np.interp(np.asarray(p, dtype=np.float64),
                    np.asarray(spec["x"], dtype=np.float64),
                    np.asarray(spec["y"], dtype=np.float64))
    if spec.get("log_odds_shift"):
        out = apply_log_odds(out, float(spec["log_odds_shift"]))
    return out


def apply_log_odds(p, shift, eps: float = 1e-9):
    """Exact Bayes reweighting of a binary probability: ``sigmoid(logit p + c)``.

    ``shift`` may be an array (broadcast against ``p``) and is applied per
    stratum by the caller.  ``eps`` is deliberately small: the deal-in head
    lives at 1e-6..1e-3, where the 1e-6 clip of :func:`logit` would flatten
    real differences.
    """
    p = np.asarray(p, dtype=np.float64)
    x = np.log(np.clip(p, eps, 1.0 - eps)
               / (1.0 - np.clip(p, eps, 1.0 - eps))) + np.asarray(shift,
                                                                  dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def apply_calibration(p, spec: dict | None):
    if not spec:
        return np.asarray(p, dtype=np.float64)
    if spec.get("kind") == "isotonic":
        return isotonic_apply(p, spec)
    if spec.get("kind") == "platt":
        return platt_apply(p, spec)
    return np.asarray(p, dtype=np.float64)          # "identity"


# --------------------------------------------------------------------------- #
# multiclass calibration (Milestone 7.1: the (han, fu) payment grid)
# --------------------------------------------------------------------------- #
def softmax(x, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    z = np.asarray(x, dtype=np.float64)
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(np.clip(z, -700.0, 0.0))
    return e / e.sum(axis=axis, keepdims=True)


def vector_scale_apply(p, spec: dict) -> np.ndarray:
    """Apply a stored vector-scaling map to a probability grid."""
    pp = np.asarray(p, dtype=np.float64)
    if not spec or spec.get("kind") not in ("vector", "vector_bias"):
        return pp
    a = float(spec.get("a", 1.0))
    b = np.asarray(spec.get("b", np.zeros(pp.shape[-1])), dtype=np.float64)
    if b.shape[-1] != pp.shape[-1]:
        return pp
    z = a * np.log(np.clip(pp, 1e-12, 1.0)) + b
    return softmax(z, axis=-1)


def apply_grid_calibration(p, spec: dict | None, *, eps: float = 1e-12):
    """Dispatch a stored grid map (``identity`` / ``vector`` / ``vector_bias``).

    The impossible class (``payments.GRID_IMPOSSIBLE``) is re-zeroed and the
    vector renormalised, so a calibrated map can never resurrect a cell the
    rules forbid (the M6.2 lesson, applied to the classification head).
    """
    pp = np.asarray(p, dtype=np.float64)
    if not spec or spec.get("kind") == "identity":
        return pp
    out = vector_scale_apply(pp, spec)
    try:                                        # keep (1, 25) at exactly 0
        from .payments import GRID_IMPOSSIBLE

        if out.shape[-1] > max(GRID_IMPOSSIBLE):
            keep = np.ones(out.shape[-1], dtype=bool)
            keep[list(GRID_IMPOSSIBLE)] = False
            out = np.where(keep, out, 0.0)
    except Exception:                            # pragma: no cover - defensive
        pass
    s = out.sum(-1, keepdims=True)
    return np.where(s > eps, out / np.maximum(s, eps), pp)


def load_calibration(path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)
