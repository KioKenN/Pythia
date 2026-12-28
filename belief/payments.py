"""rules layer: payment, value decomposition, payment PMF.

M6 produces a calibrated *deal-in probability*; M7 turns it into an expected
loss.  This module is the deterministic half of that:

* :func:`payment_for` -- the exact payment of one ``(han, fu)`` cell;
* :func:`payment_pmf` / :func:`expected_payment` -- the deterministic map from
  a (han, fu) distribution to a payment distribution, so the expected loss is
  exact rather than binned;
* :func:`p_mangan_plus` / :func:`p_mangan_plus_han` -- the tail probabilities
  the review panel prints next to the expected loss.

The payment **target** is the joint ``(han, fu)`` grid (:data:`HAN_FU_GRID`),
not a payment bin and not a han / fu pair of separate heads: the payment is an
exact function of (han, fu, dealer), so the grid loses no information; honba
and the dealer multiplier are public facts applied at inference; and the
``8+`` grid class absorbs sanbaiman / yakuman, which cannot be calibrated as
classes (~0.4 % of legal-ron cells).

Two red-five details are load-bearing (see ``waits.type_to_136`` /
``waits.seat_pool``): a black five must never receive the aka id, and meld
tiles must draw from the same physical pool as the concealed tiles.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import paths  # noqa: F401
from .concepts import _ensure_mahjong_import
from .waits import is_open_hand

__all__ = [
    "FU_VALUES", "LIMIT_HAN", "HAN_FU_GRID", "GRID_INDEX", "N_GRID",
    "GRID_IMPOSSIBLE", "HAN_TAIL_VALUES", "HAN_TAIL_PMF", "YAKU_CARD",
    "payment_for", "grid_index", "classify_response", "payment_pmf",
    "expected_payment", "p_mangan_plus", "mangan_plus_cells",
    "p_mangan_plus_grid", "grid_probs",
]

# --------------------------------------------------------------------------- #
# the (han, fu) grid
# --------------------------------------------------------------------------- #
#: ron-reachable fu classes; 60 means "60 or more" (60/70/80/...)
FU_VALUES = (25, 30, 40, 50, 60)
#: limit tiers; the last entry means "8 or more han"
LIMIT_HAN = (5, 6, 7, 8)
#: the 24 grid classes
HAN_FU_GRID = (tuple((h, f) for h in (1, 2, 3, 4) for f in FU_VALUES)
               + tuple((h, 0) for h in LIMIT_HAN))
N_GRID = len(HAN_FU_GRID)                      # 24
GRID_INDEX = {cell: i for i, cell in enumerate(HAN_FU_GRID)}
#: 25 fu requires chiitoitsu (a 2-han yaku), so (1, 25) is impossible
GRID_IMPOSSIBLE = (GRID_INDEX[(1, 25)],)
#: payment sub-distribution inside the "8 or more" class.  Default measured on
#: 1,603 legal-ron cells (12 / 5 / 1 / 2 / 1 cells, in order of
#: ``HAN_TAIL_VALUES``); M7.1 refits it on the train split and stores it next
#: to the checkpoint.  The exact counts are used so the vector sums to 1.
HAN_TAIL_VALUES = (8, 9, 10, 11, 13)
HAN_TAIL_PMF = (12 / 21, 5 / 21, 1 / 21, 2 / 21, 1 / 21)


#: the interpretable yaku card (auxiliary heads + report).  Names are exact
#: except ``yakuhai`` which matches the ``Yakuhai (...)`` family.
YAKU_CARD = ("tanyao", "pinfu", "peikou", "sanshoku", "ittsu", "chanta",
             "honitsu", "chinitsu", "chiitoi", "toitoi", "sanankou",
             "yakuhai")
_YAKU_MATCH = {
    "tanyao": ("Tanyao",),
    "pinfu": ("Pinfu",),
    "peikou": ("Iipeiko", "Ryanpeikou"),
    "sanshoku": ("Sanshoku Doujun", "Sanshoku Doukou"),
    "ittsu": ("Ittsu",),
    "chanta": ("Chantai", "Junchan"),
    "honitsu": ("Honitsu",),
    "chinitsu": ("Chinitsu",),
    "chiitoi": ("Chiitoitsu",),
    "toitoi": ("Toitoi",),
    "sanankou": ("San Ankou",),
    "yakuhai": (),                      # prefix match
}


@lru_cache(maxsize=4096)
def payment_for(han: int, fu: int, is_dealer: bool = False) -> int:
    """Discarder payment (honba-free) of a ``han`` / ``fu`` ron.

    ``fu = 0`` means "fu irrelevant" (han >= 5) and is evaluated at 30 fu.
    This is the only place that knows the score table; every PMF goes through
    it, so a rules change is one edit.
    """
    _ensure_mahjong_import()
    from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
    from mahjong.hand_calculating.scores import ScoresCalculator

    han = int(han)
    fu = int(fu) if int(fu) > 0 else 30
    cfg = HandConfig(
        is_tsumo=False, player_wind=27 if is_dealer else 28,
        options=OptionalRules(has_open_tanyao=True, has_aka_dora=True,
                              kiriage=False))
    r = ScoresCalculator.calculate_scores(han, fu, cfg, is_yakuman=han >= 13)
    return int(r["main"])


def grid_index(han: int, fu: int) -> int:
    """Map a measured ``(han, fu)`` pair onto the grid class index."""
    h = int(han)
    f = int(fu)
    if h >= 8:
        return GRID_INDEX[(8, 0)]
    if h >= 5:
        return GRID_INDEX[(h, 0)]
    if f < 25:            # 20 fu is not reachable on a ron; snap to 30
        f = 30
    if f <= 25:
        cls = 25
    elif f <= 30:
        cls = 30
    elif f <= 40:
        cls = 40
    elif f <= 50:
        cls = 50
    else:
        cls = 60
    return GRID_INDEX[(max(1, min(4, h)), cls)]


def _yaku_mask(names) -> int:
    """12-bit yaku card mask of a list of yaku names."""
    out = 0
    for i, key in enumerate(YAKU_CARD):
        hit = False
        for nm in names:
            if key == "yakuhai":
                hit = hit or str(nm).startswith("Yakuhai")
            else:
                hit = hit or str(nm) in _YAKU_MATCH[key]
        if hit:
            out |= 1 << i
    return out


def classify_response(res, *, base: int | None = None) -> dict:
    """``HandResponse`` -> the payment label / explanation bundle.

    Keys: ``legal``, ``han``, ``fu``, ``payment`` (discarder's loss including
    honba), ``base`` (honba-free, what the grid implies), ``total`` (winner's
    gain including the pot), ``grid``, ``yaku`` (names), ``yaku_mask``,
    ``han_yaku`` / ``han_dora`` / ``han_aka`` / ``han_ura``, ``yakuman``,
    ``yaku_level``.
    """
    cost = res.cost
    open_hand = bool(res.is_open_hand)
    names = [y.name for y in (res.yaku or [])]
    han_yaku = 0
    han_dora = han_aka = han_ura = 0
    for y in res.yaku or []:
        if y.name == "Dora":
            han_dora += int(y.han_closed)
        elif y.name == "Aka Dora":
            han_aka += int(y.han_closed)
        elif y.name == "Ura Dora":
            han_ura += int(y.han_closed)
        else:
            han_yaku += int(y.han_open if open_hand else y.han_closed)
    level = str((cost or {}).get("yaku_level", "") or "")
    han = int(res.han or 0)
    fu = int(res.fu or 0)
    return {
        "legal": True,
        "han": han,
        "fu": fu,
        "payment": int(cost["main"] + cost["main_bonus"]),
        "base": int(cost["main"]) if base is None else int(base),
        "total": int(cost["total"]),
        "grid": grid_index(han, fu),
        "yaku": names,
        "yaku_mask": _yaku_mask(names),
        "han_yaku": int(han_yaku),
        "han_dora": int(han_dora),
        "han_aka": int(han_aka),
        "han_ura": int(han_ura),
        "yakuman": bool("yakuman" in level),
        "yaku_level": level,
    }


# --------------------------------------------------------------------------- #
# grid -> payment distribution (exact, no bins)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=16)
def _grid_map(is_dealer: bool, tail_values: tuple, tail_pmf: tuple) -> tuple:
    """Sparse ``grid cell -> payment`` map with weights (cached)."""
    self_w = float(sum(tail_pmf))
    if self_w <= 0:
        raise ValueError("tail_pmf must have positive mass")
    tail_pmf = tuple(float(w) / self_w for w in tail_pmf)
    cells, pays, weights = [], [], []
    for i, (h, f) in enumerate(HAN_FU_GRID):
        if i in GRID_IMPOSSIBLE:
            continue
        if h == 8:
            for t, w in zip(tail_values, tail_pmf):
                if w <= 0:
                    continue
                cells.append(i)
                pays.append(payment_for(int(t), 0, is_dealer))
                weights.append(float(w))
        else:
            cells.append(i)
            pays.append(payment_for(int(h), int(f), is_dealer))
            weights.append(1.0)
    uniq = sorted(set(pays))
    idx = {p: j for j, p in enumerate(uniq)}
    return (np.asarray(cells, dtype=np.int64),
            np.asarray([idx[p] for p in pays], dtype=np.int64),
            np.asarray(weights, dtype=np.float64),
            np.asarray(uniq, dtype=np.int64))


def payment_pmf(p_grid, is_dealer: bool = False, *,
                tail_values=HAN_TAIL_VALUES, tail_pmf=HAN_TAIL_PMF):
    """``(han, fu)`` grid probabilities -> ``(payment pmf, payment values)``.

    The map is exact: each grid cell is one payment (the tail class expands
    through ``tail_pmf``), so the expected payment has no binning error.  Add
    honba outside (``+ 300 * honba`` per winner for a four-player game).
    """
    p = np.asarray(p_grid, dtype=np.float64)
    if p.shape[-1] != N_GRID:
        raise ValueError(f"last axis must be {N_GRID} grid classes")
    cell, pidx, w, pays = _grid_map(bool(is_dealer), tuple(tail_values),
                                    tuple(tail_pmf))
    out = np.zeros(p.shape[:-1] + (len(pays),), dtype=np.float64)
    for c, pi, wi in zip(cell, pidx, w):
        out[..., pi] += p[..., c] * wi
    return out, pays


def expected_payment(pmf, pays) -> np.ndarray:
    """``sum(pmf * pays)`` over the last axis."""
    return (np.asarray(pmf, dtype=np.float64)
            @ np.asarray(pays, dtype=np.float64))


def p_mangan_plus(p_grid) -> np.ndarray:
    """P(han >= 5) = the mangan-or-higher probability **by han**.

    This is the *han marginal* (the grid's 5+ han cells summed), not
    the score class: a 4-han 40-fu hand is a mangan while its han is 4.  The
    score-class definition is :func:`p_mangan_plus_grid`; keep this one for the
    yaku-consistency monitor and as the ``p_mangan_plus_han`` diagnostic.
    """
    p = np.asarray(p_grid, dtype=np.float64)
    idx = [GRID_INDEX[(h, 0)] for h in LIMIT_HAN]
    return p[..., idx].sum(-1)


def grid_probs(logits, dtype=np.float64) -> np.ndarray:
    """Softmax over the ``(han, fu)`` grid with the impossible cell at exactly 0.

    ``(1, 25)`` cannot occur (25 fu only exists for chiitoitsu, a 2-han yaku),
    so its probability must be exactly zero everywhere -- in the training loss,
    in the calibration fit and in serving.  One masking rule, one place.
    ``dtype`` lets the evaluation keep the full grid in float32 (the pooled
    arrays are ~8x smaller).
    """
    x = np.array(logits, dtype=np.float64, copy=True)
    if x.shape[-1] != N_GRID:
        raise ValueError(f"last axis must be {N_GRID} grid classes")
    x[..., list(GRID_IMPOSSIBLE)] = -1e9
    m = x.max(-1, keepdims=True)
    e = np.exp(np.clip(x - m, -700.0, 0.0))
    out = e / e.sum(-1, keepdims=True)
    # exp(-1e9) underflows to a *denormal*, not to 0.0, so zero the cell
    # explicitly and renormalise the (1 - 1e-306) remainder
    out[..., list(GRID_IMPOSSIBLE)] = 0.0
    s = out.sum(-1, keepdims=True)
    out = out / np.maximum(s, 1e-300)
    return out.astype(dtype, copy=False)


@lru_cache(maxsize=4)
def _mangan_cells(is_dealer: bool) -> tuple:
    """``(24,)`` bool table: grid cell is mangan-or-higher by score class."""
    _ensure_mahjong_import()
    from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
    from mahjong.hand_calculating.scores import ScoresCalculator

    cfg = HandConfig(
        is_tsumo=False, player_wind=27 if is_dealer else 28,
        options=OptionalRules(has_open_tanyao=True, has_aka_dora=True,
                              kiriage=False))
    out = []
    for han, fu in HAN_FU_GRID:
        f = int(fu) if int(fu) > 0 else 30
        r = ScoresCalculator.calculate_scores(int(han), f, cfg,
                                              is_yakuman=int(han) >= 13)
        # the engine labels every capped tier ("mangan" .. "yakuman") and leaves
        # the level empty below mangan -- use that string, never a payment
        # threshold on a honba-inclusive amount
        out.append(str(r.get("yaku_level", "") or "") != "")
    return tuple(out)


def mangan_plus_cells(is_dealer: bool = False) -> tuple:
    """Public ``(24,)`` bool table of the mangan-or-higher grid cells.

    Derived from the score table (``ScoresCalculator``'s ``yaku_level``), so a
    rules change is one edit.  With the current grid the table is identical for
    dealer and non-dealer -- the (4, 40/50/60) cells are mangans for both, and
    (4, 30) / (3, 60) are below the dealer cap too -- but the argument is kept
    so a finer grid cannot silently drift.

    The ``fu = 60`` grid class is the "60 or more" class: a true 3-han 70/80-fu
    hand *is* a mangan, and evaluating that cell at 60 fu under-counts it.  The
    incidence is measured and reported by ``eval_payment`` (the interface
    bound), never hidden.
    """
    return _mangan_cells(bool(is_dealer))


def p_mangan_plus_grid(p_grid, is_dealer=False) -> np.ndarray:
    """P(mangan or higher) by **score class**, from a (han, fu) grid pmf.

    ``is_dealer`` may be a scalar or broadcast against ``p_grid[..., 0]`` (the
    dealer flag is per opponent).  Honba and the riichi pot never enter: the
    grid carries the honba-free, capped score class.
    """
    p = np.asarray(p_grid, dtype=np.float64)
    if p.shape[-1] != N_GRID:
        raise ValueError(f"last axis must be {N_GRID} grid classes")
    dealer = np.asarray(is_dealer, dtype=bool)
    if dealer.ndim == 0:
        idx = np.flatnonzero(np.asarray(mangan_plus_cells(bool(dealer))))
        return p[..., idx].sum(-1)
    d_idx = np.flatnonzero(np.asarray(mangan_plus_cells(True)))
    n_idx = np.flatnonzero(np.asarray(mangan_plus_cells(False)))
    d = dealer
    while d.ndim < p.ndim - 1:          # (..., 3) -> (..., 3, 1) for the sum
        d = d[..., None]
    return np.where(d, p[..., d_idx].sum(-1), p[..., n_idx].sum(-1))


# --------------------------------------------------------------------------- #
# per-position labels
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# validation against the recorded hora deltas (the M7.0 gate)
