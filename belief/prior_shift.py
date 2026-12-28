"""Prior-shift (label-shift) spec: stratum keys and the stored level shift.

The danger stack applies a per-stratum **level** shift (one monotone log-odds
map per stratum) taken from ``prior_shift.json`` next to ``params.msgpack``.
A level shift cannot reorder the cells inside a stratum, so the ranking of the
candidate discards within a stratum is unchanged.

Spec JSON::

    {
      "method": "em_saerens",
      "turn_edges": [4, 8, 12, 16, 25],
      "global":     {"log_odds_shift": 0.0, "pi_src": ..., "pi_tgt": ...},
      "by_regime":  {"concealed": {...}, "open": {...}, "riichi": {...}},
      "by_regime_turn": {"concealed": {"0": {...}, "5": {...}}}
    }

The stratum precedence is ``by_regime_turn`` -> ``by_regime`` -> ``global``.
This module owns the stratum keys (:data:`REGIMES`, :data:`TURN_EDGES`,
:func:`turn_bins`) and reads the shift matrix out of that spec
(:func:`shift_matrix`).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "TURN_EDGES", "TURN_BIN_NAMES", "turn_bins", "shift_matrix", "REGIMES",
]

REGIMES = ("riichi", "open", "concealed")
TURN_EDGES = (4, 8, 12, 16, 25)
TURN_BIN_NAMES = ("0-3", "4-7", "8-11", "12-15", "16-24", "25+")


def turn_bins(turn) -> np.ndarray:
    """Map a turn index to the coarse public bins used by the level model."""
    t = np.asarray(turn, dtype=np.float64)
    return np.digitize(t, np.asarray(TURN_EDGES, dtype=np.float64)).astype(
        np.int64)


def shift_matrix(spec: dict | None, regimes, turn_bin=None) -> np.ndarray:
    """Per-(position, opponent) log-odds shift, shape ``regimes.shape``."""
    reg = np.asarray(regimes)
    if not spec:
        return np.zeros(reg.shape, dtype=np.float64)
    g = (spec.get("global") or {}).get("log_odds_shift", 0.0)
    out = np.full(reg.shape, float(g), dtype=np.float64)
    for name, val in (spec.get("by_regime") or {}).items():
        out = np.where(reg == name, float(val.get("log_odds_shift", 0.0)), out)
    if turn_bin is not None:
        tb = np.asarray(turn_bin)
        if tb.ndim < reg.ndim:              # (n,) turn bins vs (n, 3) regimes
            tb = tb[..., None]
        for name, per_bin in (spec.get("by_regime_turn") or {}).items():
            for key, val in per_bin.items():
                out = np.where((reg == name) & (tb == int(key)),
                               float(val.get("log_odds_shift", 0.0)), out)
    return out
