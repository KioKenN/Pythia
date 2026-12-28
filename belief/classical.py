"""Tenhou danger priors and empirical-Bayes shrinkage.

The reference tables come from Miinin's *Statistical Mahjong Strategy*
(Tenhou Houou east-south logs) and
live in ``belief/config/m8_priors.json``.  They are **priors, not truth**:
Tenhou is a different population and era from the Majsoul Throne logs, and
the book's numbers are aggregated 1-vs-1 statistics, while M8 aims at
state-conditioned estimates.

Two-stage use (locked decision):

1. **Domain shift.**  On well-supported cells, compare our measured rate with
   the prior and keep a shrunk multiplicative shift (toward 1 when our sample
   is small / the discrepancy is noisy), so we never shrink toward an
   uncorrected foreign level.
2. **Beta-Binomial shrinkage.**  For a sparse cell with ``k`` successes in
   ``n`` trials and shifted prior mean ``p0``:
   ``posterior = (k + kappa p0) / (n + kappa)``, ``weight = kappa / (n + kappa)``.
   ``kappa`` depends on how solid the prior cell is (measured table cell vs
   interpolated vs derived) and every reported number carries ``n`` and
   ``weight``.

The module also exposes the book's other priors (ura distribution, average
hand value by yaku, betaori baselines, chase rate, push/fold thresholds) for
the report's classical reference column and for M8.1's cross-checks.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

from . import paths  # noqa: F401

__all__ = [
    "load_priors", "danger_column", "reference_danger", "shifted_prior",
    "wilson_ci", "yaku_value", "betaori_baseline", "chase_rate",
    "ippatsu_share", "visible4_group", "visible4_regime_ratio",
    "PRIOR_STRENGTH",
]

_PRIOR_PATH = Path(__file__).resolve().parent / "config" / "m8_priors.json"

#: pseudo-count of the prior, by how solid the underlying book cell is.
#: ``majsoul`` is our own measured rate (not a Tenhou book cell) and ``rule``
#: is an exact rule fact (genbutsu, 4-visible honour), so it must not be
#: shrunk toward a foreign population.
PRIOR_STRENGTH = {"table": 25.0, "interp": 10.0, "derived": 5.0,
                  "honor": 20.0, "majsoul": 5.0, "rule": 0.0}


@lru_cache(maxsize=2)
def load_priors(path: str | None = None) -> dict:
    with open(path or _PRIOR_PATH) as f:
        return json.load(f)


def _col_values(name: str) -> tuple:
    p = load_priors()
    return tuple(float(p["number_danger"][str(t)][name]) if
                 p["number_danger"][str(t)].get(name) is not None else None
                 for t in range(1, 20))


def _interp(values: tuple, turn: float) -> float | None:
    """Linear interpolation over turns 1..19 (clamped); None if no support."""
    xs = [float(t) for t in range(1, 20) if values[t - 1] is not None]
    ys = [float(values[t - 1]) for t in range(1, 20)
          if values[t - 1] is not None]
    if not xs:
        return None
    if turn <= xs[0]:
        return ys[0]
    if turn >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if turn <= xs[i]:
            f = (turn - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + f * (ys[i] - ys[i - 1])
    return ys[-1]


def danger_column(k: int, cls: str, *, dead=None) -> str | None:
    """Book column for a ``defense.SAFETY_CLASSES`` value and tile type.

    ``dead`` (optional) is the set of dead suji class numbers (1..6) for the
    tile's suit.  It distinguishes the book's two half-suji 46 columns: **A**
    (half suji by 1/9) and **B** (half suji by 3/7).  Without it the historical
    A column is used (the pre-existing behaviour).
    """
    k = int(k)
    rank = (k % 9) if k < 27 else None
    if cls in ("non_suji_5", "non_suji_46", "non_suji_37", "non_suji_28",
               "non_suji_19"):
        return cls
    if cls in ("suji_full", "suji_half"):
        if rank == 4:
            return "full_suji_5" if cls == "suji_full" else "half_suji_5"
        if rank in (3, 5):
            if cls == "suji_full":
                return "full_suji_46"
            # 0-based rank 3 = 4p (classes 1 and 4), 5 = 6p (classes 6 and 3);
            # A = dead by 1/9, B = dead by 3/7.
            a_cls, b_cls = ((1, 4) if rank == 3 else (6, 3))
            d = set(dead or ())
            if d and (b_cls in d) and (a_cls not in d):
                return "half_suji_46b"
            return "half_suji_46a"
        return {0: "suji_19", 8: "suji_19", 1: "suji_28", 7: "suji_28",
                2: "suji_37", 6: "suji_37"}.get(rank)
    return None


def _non_suji_column(k: int) -> str:
    rank = int(k) % 9
    return ("non_suji_5" if rank == 4 else
            "non_suji_46" if rank in (3, 5) else
            "non_suji_37" if rank in (2, 6) else
            "non_suji_28" if rank in (1, 7) else "non_suji_19")


def visible4_group(k: int) -> str:
    """Rank group used by the 4-visible number model."""
    rank = int(k) % 9
    return ("19" if rank in (0, 8) else "28" if rank in (1, 7) else
            "37" if rank in (2, 6) else "46" if rank in (3, 5) else "5")


def visible4_regime_ratio(k: int) -> dict:
    """Measured open/closed danger relative to riichi for a 4-visible number."""
    p = load_priors()
    rows = p.get("visible4_number_regime_ratio") or {}
    row = rows.get(visible4_group(k)) or {}
    return {"open": float(row.get("open", 1.0)),
            "closed": float(row.get("closed", 1.0))}


def reference_danger(k: int, cls: str, turn: float, *,
                     dora: bool = False, dead=None,
                     honor_kind: str | None = None) -> dict:
    """Tenhou reference danger (percent) for a tile/class/turn.

    ``one_chance`` / ``no_chance`` / ``sotogawa`` are derived from the
    non-suji column of the same rank scaled with the book's turn-9 ratios.
    ``dead`` distinguishes the half-suji 46 A/B columns; ``honor_kind``
    (``"yakuhai"`` / ``"guest"``) selects the book's honour column instead of
    the yakuhai/guest average.
    """
    p = load_priors()
    turn = float(max(1.0, min(19.0, float(turn))))
    if cls == "genbutsu":
        # a river tile cannot be ronned (permanent furiten): a rule fact, not
        # a Tenhou estimate.
        return {"rate": 0.0, "rate_frac": 0.0, "column": "genbutsu",
                "source": "rule"}
    if cls == "visible4":
        # A 4-visible honour cannot be a tanki/shanpon wait (no copy can be
        # held); measured 0, so it is a rule zero.  A 4-visible *number* can
        # still be ronned by a ryanmen/kanchan/penchan wait: price it from the
        # rank's non-suji book cell scaled by the measured ratio of 4-visible
        # number danger to that cell (v5 20k Majsoul calib scan).  The old
        # single 1.58% pooled the honour (0) and number (4.8%) cells and was
        # far too safe for middle tiles.
        if k >= 27:
            r = float(p.get("visible4_rate_honor", 0.0))
            return {"rate": 100.0 * r, "rate_frac": r,
                    "column": "visible4_honor", "source": "rule"}
        base_col = _non_suji_column(k)
        base = _interp(_col_values(base_col), turn)
        ratio = (p.get("visible4_number_ratio") or {}).get(
            visible4_group(k))
        if base is None or ratio is None:
            r = float(p.get("visible4_rate_number",
                            p.get("visible4_rate", 0.0158)))
            return {"rate": 100.0 * r, "rate_frac": r,
                    "column": "visible4_number", "source": "majsoul"}
        rate = float(base) * float(ratio)
        return {"rate": rate, "rate_frac": rate / 100.0,
                "column": f"visible4:{base_col}", "source": "majsoul_ratio",
                "base_column": base_col, "ratio": float(ratio)}
    if cls in ("honor_3", "honor_2", "honor_1", "honor_live"):
        h = p["honor_danger"][str(int(round(turn)))]
        column = cls
        kind = str(honor_kind or "").lower()
        if kind not in ("yakuhai", "guest"):
            kind = ""
        if cls == "honor_live":
            rate = (float(h[f"{kind}_live"]) if kind else
                    0.5 * (float(h["yakuhai_live"]) + float(h["guest_live"])))
            source = "table"
        elif cls == "honor_1":
            rate = (float(h[f"{kind}_1"]) if kind else
                    0.5 * (float(h["yakuhai_1"]) + float(h["guest_1"])))
            source = "table"
        elif cls == "honor_2":
            rate = (float(h[f"{kind}_2"]) if kind else
                    0.5 * (float(h["yakuhai_2"]) + float(h["guest_2"])))
            source = "table"
        else:
            rate = 0.1
            source = "derived"
        if kind:
            column = f"{cls}:{kind}"
    elif cls in ("one_chance", "sotogawa"):
        base_col = _non_suji_column(k)
        base = _interp(_col_values(base_col), turn) or 0.0
        if cls == "sotogawa":
            rate = float(p["sotogawa"]["ratio_to_non_suji"]) * base
        else:
            table = p["one_chance_turn9"]
            base9 = float(p["overall_turn9"][base_col])
            ratio = float(table[base_col]) / base9 if base9 > 0 else 1.0
            rate = ratio * base
        column = f"{cls}:{base_col}"
        source = "derived"
    elif cls in ("no_chance", "no_chance_half"):
        # The v3 taxonomy is route-based: ``no_chance`` means *both* ryanmen
        # routes are dead and ``no_chance_half`` means one is dead while a
        # live route remains.  The book has no kabe column, so use its
        # structurally equivalent suji cells as the shrinkage prior; the
        # measured v3 class cell overrides this wherever it has support.
        mapped = "suji_full" if cls == "no_chance" else "suji_half"
        col = danger_column(k, mapped)
        if col is None:
            return {"rate": None, "rate_frac": None, "column": None,
                    "source": "unmapped"}
        rate = _interp(_col_values(col), turn)
        if rate is None:
            return {"rate": None, "rate_frac": None, "column": None,
                    "source": "unmapped"}
        column = f"{cls}:{col}"
        source = "derived"
    else:
        column = danger_column(k, cls, dead=dead)
        if column is None:
            return {"rate": None, "rate_frac": None, "column": None,
                    "source": "unmapped"}
        rate = _interp(_col_values(column), turn)
        if rate is None:
            return {"rate": None, "rate_frac": None, "column": column,
                    "source": "unmapped"}
        source = "table"
    if dora:
        rate = float(rate) * float(p["dora_uplift"])
    return {"rate": float(rate), "rate_frac": float(rate) / 100.0,
            "column": column, "source": source}


def wilson_ci(k: float, n: float, z: float = 1.96) -> tuple:
    """Wilson score interval for a binomial rate (0 when ``n == 0``)."""
    if n <= 0:
        return (0.0, 1.0)
    p = float(k) / float(n)
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def shifted_prior(prior_p: float, shift: float) -> float:
    return float(max(1e-6, min(1.0 - 1e-6, float(prior_p) * float(shift))))


def yaku_value(name: str, *, dealer: bool = False,
               tsumo: bool = False) -> dict:
    """Tenhou average hand value for a common yaku (tsumo vs ron)."""
    table = load_priors()["yaku_value"]["dealer" if dealer else "nondealer"]
    v = table.get(name)
    if v is None:
        return {"available": False, "name": name}
    return {"available": True, "name": name,
            "tsumo": float(v[0]), "ron": float(v[1]),
            "value": float(v[0] if tsumo else v[1])}


def betaori_baseline(kind: str = "one_riichi",
                     key: str = "nondealer_vs_nondealer") -> dict:
    """Book betaori round balance (the EV of folding is not zero)."""
    p = load_priors()["betaori"]
    block = p.get("turn9_one_riichi" if kind == "one_riichi"
                  else "two_riichi_turn11")
    if block is None or key not in block:
        return {"available": False, "kind": kind, "key": key}
    return {"available": True, "kind": kind, "key": key,
            "round_balance": float(block[key]),
            "outcomes": block.get("outcomes")}


def honor_tanki_prior(turn: float = 8.0, visible: int = 0) -> dict:
    """Book honour-tanki win / ron-fraction prior by visible copies (ch.1 s11).

    The table prints the **ron rate** (ron / episodes) and the **ron fraction**
    (ron / wins) at turns 8 and 12 for 0/1/2 visible copies.  The episode win
    rate is their ratio; this is what a tanki wait's win probability should be
    conditioned on.  The prior is interpolated linearly in the turn and clamped
    to the published rows.  ``available=False`` when the prior file predates
    the table.
    """
    p = (load_priors().get("honor_tanki") or {})
    xs = tuple(float(t) for t in (p.get("turns") or ()))
    v = str(max(0, min(2, int(visible))))
    rr = (p.get("ron_rate") or {}).get(v)
    rf = (p.get("ron_fraction") or {}).get(v)
    if not xs or not rr or not rf or len(rr) != len(xs) or len(rf) != len(xs):
        return {"available": False, "visible": int(visible)}
    t = float(max(xs[0], min(xs[-1], float(turn))))

    def _at(ys):
        ys = [float(y) for y in ys]
        for i in range(1, len(xs)):
            if t <= xs[i]:
                f = (t - xs[i - 1]) / (xs[i] - xs[i - 1])
                return float(ys[i - 1] + f * (ys[i] - ys[i - 1]))
        return float(ys[-1])
    ron = _at(rr)
    frac = _at(rf)
    return {"available": True, "turn": t, "visible": int(visible),
            "ron_rate": ron, "ron_fraction": frac,
            "win": (ron / frac) if frac > 0 else None,
            "source": "Miinin honor_tanki_riichi_data (ch.1 s11)"}


def chase_rate() -> float:
    """Probability another opponent declares riichi after the first (17 %)."""
    return float(load_priors()["chase_rate"])


def ippatsu_share(mode: str, shape_set: str = "unknown",
                  turn: float = 8.0) -> float:
    """P(ippatsu | the hand wins), a **prior**, never a certainty.

    Only a riichi declaration has ippatsu; the value is the book's share of
    riichi *wins* that were ippatsu at turns 5/8/12 (13/16/23 % for a ryanmen,
    10/14/20 % for a bad shape), linearly interpolated and clamped.  This is
    the probability the report mixes into the hand value when a declaration is
    part of the action; an already-declared hand gets 0 because at a
    pre-discard observation point its window for a *future* win has closed.
    """
    if str(mode) != "riichi":
        return 0.0
    p = load_priors().get("ippatsu_share") or {}
    xs = tuple(float(t) for t in (p.get("turns") or ()))
    key = ("ryanmen_riichi" if "ryanmen" in str(shape_set)
           else "bad_shape_riichi")
    ys = tuple(float(v) / 100.0 for v in (p.get(key) or ()))
    if not xs or len(ys) != len(xs):
        return 0.0
    t = float(max(xs[0], min(xs[-1], float(turn))))
    for i in range(1, len(xs)):
        if t <= xs[i]:
            f = (t - xs[i - 1]) / (xs[i] - xs[i - 1])
            return float(ys[i - 1] + f * (ys[i] - ys[i - 1]))
    return float(ys[-1])
