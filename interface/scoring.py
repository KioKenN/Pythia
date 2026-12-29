"""M21.1 decision scoring for the review UI (pure python / numpy).

The discard-lane normalised EV-regret instrument used by the "next blunder"
navigation and the focused-seat performance report: the score itself and the
helpers the UI needs.

The instrument (M21.1):

* ``v* = max_i v_i`` over the priced candidate rows, ``m_low`` the lower
  median candidate EV;
* ``noise = max(25, 0.02 * |v*|)``;
* ``norm = regret / max(v* - m_low, 0.05 * |v*|, 25)`` (half the spread when
  the top is tied);
* ``score = 100 * clip(1 - norm/2, 0, 1)`` -- 100 tool-best, 50 at the
  lower-median candidate;
* a decision is ``flat`` when the whole candidate spread is at most 25 points
  (recorded, excluded from the mean score);
* tiers on the normalised regret: ``best`` (within noise), ``reasonable``
  (norm < 0.5), ``poor`` (norm <= 1), ``blunder`` (norm > 1).

``next_blunder`` flags a decision when it is material (not flat, regret above
noise) and either the M21 tier is ``blunder`` or the chosen row sits in the
bottom quartile of the suggested rows (EV rank or displayed/served rank, with
at least three candidates).  The M32 Throne screen (median score ~93.3,
blunder share ~3.4 %) is the rarity sanity reference for that cutoff.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

__all__ = [
    "FLAT_EPS", "NOISE_REL", "SCALE_REL", "BOTTOM_Q_MIN_N",
    "DEFENSE_EXCESS_PP_WARN", "CALL_BLUNDER_POINTS", "ev_stats",
    "score_values", "fold_tile", "row_physical_id", "match_actual_row",
    "ordered_candidates",
    "select_actual_rows", "forced_riichi", "score_ev_decision", "is_blunder",
    "ev_tile_tiers",
    "round_decision_records", "summarize_records", "canonical_action",
    "riichi_state", "score_declaration_decision", "score_defense_decision",
    "score_call_decision", "is_call_blunder", "claim_windows",
    "round_declaration_records", "round_safety_records", "round_call_records",
    "summarize_declaration", "summarize_call", "summarize_safety",
]

#: candidate spreads at or below this are flat (the EV tie band)
FLAT_EPS = 25.0
_EPS = 1e-9
#: M21.1 relative noise band (2 % of the hand's EV on top of FLAT_EPS)
NOISE_REL = 0.02
#: M21.1 normaliser floor (5 % of the hand's EV)
SCALE_REL = 0.05
#: quartile ranks need at least three candidates
BOTTOM_Q_MIN_N = 3

TIER_NAMES = ("best", "reasonable", "poor", "blunder", "flat")
_RED_TO_TYPE = {34: 4, 35: 13, 36: 22}


def _finite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def _f(x, default=None):
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _median_lower(values) -> float:
    """Lower median: the ordinary median for odd counts, the lower middle for
    even counts (always a real candidate, never an interpolated point)."""
    x = np.sort(np.asarray([float(v) for v in values], dtype=np.float64))
    return float(x[(len(x) - 1) // 2])


def ev_stats(values, *, flat_eps: float = FLAT_EPS, ref_abs: float | None = None,
             unit: float = 1.0) -> dict:
    """Candidate-set statistics, scoring scale and noise band (M21.1).

    ``ref_abs``/``unit`` keep the 25-point / 2 % / 5 % floors calibrated when
    the scored values are not round points (the placement objective's E[uma]
    is in ``unit``-point units, ``m10_uma.json`` ``unit = 1000``).
    """
    vals = [float(v) for v in (values or []) if _finite(v)]
    n = len(vals)
    if n == 0:
        return {"n": 0, "best": None, "median": None, "med_lower": None,
                "q25": None, "q75": None, "worst": None, "scale": None,
                "scale_med": None, "scale_eff": None, "spread": None,
                "noise": None, "flat": True, "binary": False}
    arr = np.asarray(vals, dtype=np.float64)
    best, worst = float(arr.max()), float(arr.min())
    med = float(np.median(arr))
    med_low = _median_lower(vals)
    q25, q75 = (float(x) for x in np.percentile(arr, [25, 75]))
    scale = float(best - med)
    scale_med = float(best - med_low)
    spread = float(best - worst)
    if scale_med <= float(flat_eps) + _EPS:
        # tied top: the stake is the table's range, not a few-point gap
        scale_med = 0.5 * spread
    ref = abs(best) if ref_abs is None else abs(float(ref_abs))
    ref_unit = max(float(unit), _EPS)
    scale_eff = float(max(scale_med, SCALE_REL * ref / ref_unit,
                          float(flat_eps), _EPS))
    noise = float(max(float(flat_eps), NOISE_REL * ref / ref_unit))
    flat = bool(n <= 1 or spread <= float(flat_eps) + _EPS)
    return {"n": int(n), "best": best, "median": med, "med_lower": med_low,
            "q25": q25, "q75": q75, "worst": worst, "scale": scale,
            "scale_med": scale_med, "spread": spread,
            "scale_eff": scale_eff, "noise": noise, "flat": flat,
            "binary": bool(n == 2)}


def _rank_of(values, actual, *, eps: float = _EPS) -> int:
    vals = [float(v) for v in values if _finite(v)]
    if not vals or actual is None or not _finite(actual):
        return 0
    a = float(actual)
    return int(1 + sum(1 for v in vals if v > a + eps))


def _distinct_ev_values(values, *, tol: float = 1.0) -> list[float]:
    """Collapse candidate EVs within ``tol`` into distinct EV outcomes.

    Two row shapes that produce the same EV (e.g. two equivalent chi
    patterns) are one decision outcome for scoring: the M21 instrument and
    the call-lane binary rule should see distinct outcomes, not duplicated
    rows.  The highest value of each tie cluster is kept so ``best`` is
    unchanged.
    """
    vals = sorted((float(v) for v in (values or []) if _finite(v)),
                  reverse=True)
    out: list[float] = []
    for v in vals:
        if out and abs(out[-1] - v) <= float(tol) + _EPS:
            continue
        out.append(v)
    return out


def _score_from_stats(st: dict, actual, *, flat_eps: float = FLAT_EPS,
                      rank: int = 0, served_rank: int | None = None,
                      served_ev: float | None = None) -> dict:
    """Regret, normalised quality and tier from precomputed candidate stats."""
    out = dict(st)
    out["actual"] = _f(actual)
    n = int(st.get("n") or 0)
    if (not n or actual is None or not _finite(actual)):
        out.update({"regret": None, "norm": None, "quality": None,
                    "score": None, "tier": "unscored", "rank": 0,
                    "rank_pct": None, "bottom_q": False,
                    "binary_disagreement": False, "material": False,
                    "served_rank": served_rank, "served_rank_pct": None,
                    "served_bottom_q": False, "served_regret": None,
                    "served_norm": None, "served_score": None})
        return out
    a = float(actual)
    best = float(st["best"])
    regret = max(0.0, best - a)
    rank = int(rank or 0)
    rank_pct = (float(rank - 1) / max(1, n - 1)) if n > 1 else 0.0
    bottom = bool(n >= BOTTOM_Q_MIN_N and rank / n > 0.75)
    flat = bool(st.get("flat"))
    noise = st.get("noise")
    if noise is None:
        noise = max(float(flat_eps), NOISE_REL * abs(best))
    noise = float(noise)
    material = bool(regret > noise + _EPS)
    scale_eff = st.get("scale_eff")
    if scale_eff is None:
        scale_eff = max(float(st.get("scale_med") or 0.0),
                        SCALE_REL * abs(best), float(flat_eps), _EPS)
    scale_eff = float(max(float(scale_eff), _EPS))
    if flat:
        norm, quality, score, tier = 0.0, 1.0, 100.0, "flat"
    elif not material:
        norm, quality, score, tier = 0.0, 1.0, 100.0, "best"
    else:
        norm = float(regret / scale_eff)
        quality = float(1.0 - 0.5 * norm)
        score = float(100.0 * min(1.0, max(0.0, quality)))
        if norm < 0.5:
            tier = "reasonable"
        elif norm <= 1.0 + _EPS:
            tier = "poor"
        else:
            tier = "blunder"
    out.update({"regret": float(regret), "norm": float(norm),
                "quality": float(quality), "score": float(score),
                "tier": tier, "rank": int(rank),
                "rank_pct": float(rank_pct), "bottom_q": bottom,
                "binary_disagreement": bool(n == 2 and rank >= 2),
                "material": bool(material), "scale_used": float(scale_eff)})
    srank = int(served_rank) if served_rank is not None else None
    out["served_rank"] = srank
    out["served_rank_pct"] = ((float(srank - 1) / max(1, n - 1))
                              if srank and n > 1 else 0.0)
    out["served_bottom_q"] = bool(srank and n >= BOTTOM_Q_MIN_N
                                  and srank / n > 0.75)
    if served_ev is not None and _finite(served_ev):
        sreg = max(0.0, best - float(served_ev))
        sreg_eff = 0.0 if sreg <= noise + _EPS else sreg
        out["served_regret"] = float(sreg)
        out["served_norm"] = (0.0 if flat else
                              float(sreg_eff / max(scale_eff, _EPS)))
        served_score = (100.0 if flat else
                        float(100.0 * min(1.0, max(
                            0.0, 1.0 - 0.5 * float(out["served_norm"])))))
        out["served_score"] = served_score
    else:
        out.update({"served_regret": None, "served_norm": None,
                    "served_score": None})
    return out


def score_values(values, actual, *, flat_eps: float = FLAT_EPS,
                 served_rank: int | None = None,
                 served_ev: float | None = None,
                 ref_abs: float | None = None, unit: float = 1.0,
                 rank: int | None = None) -> dict:
    """M21.1 score of one chosen candidate EV inside a candidate value list."""
    st = ev_stats(values, flat_eps=flat_eps, ref_abs=ref_abs, unit=unit)
    if rank is None:
        rank = _rank_of(values, actual)
    return _score_from_stats(st, actual, flat_eps=flat_eps, rank=rank,
                             served_rank=served_rank, served_ev=served_ev)


# --------------------------------------------------------------------------- #
# Pythia EV-payload helpers
# --------------------------------------------------------------------------- #
def fold_tile(tile) -> int:
    """Red five id (34/35/36) -> folded tile type; other ids unchanged."""
    t = int(tile)
    return _RED_TO_TYPE.get(t, t)


def _row_objective_value(row, objective: str):
    """The value a row is ranked and scored by under ``objective``.

    ``points`` -> round-point EV; ``placement`` -> E[uma] (``rank_score`` when
    the payload carries it, else the row's placement block, else the EV)*;
    ``blend`` -> ``E[uma] + lambda * EV/1000`` (``rank_score`` carries it).
    """
    if not isinstance(row, dict):
        return None
    obj = str(objective or "points")
    if obj in ("placement", "blend"):
        s = _f(row.get("rank_score"))
        if s is not None:
            return s
        p = row.get("placement") or {}
        if isinstance(p, dict) and p.get("available") \
                and _finite(p.get("e_uma")):
            e = float(p["e_uma"])
            if obj == "blend":
                e += float(row.get("ev") or 0.0) / 1000.0
            return e
        return None
    return _f(row.get("ev"))


def _objective_of(block, rows=None) -> str:
    """The objective a block was ranked by (row ``rank_objective`` first)."""
    rows = rows if rows is not None else ((block or {}).get("candidates") or [])
    objs = {str(r.get("rank_objective")) for r in (rows or [])
            if isinstance(r, dict) and r.get("rank_objective")}
    if len(objs) == 1:
        return next(iter(objs))
    po = (block or {}).get("placement_objective") or {}
    used = po.get("objective_used")
    if used:
        return str(used)
    for r in rows or []:
        if isinstance(r, dict) and r.get("rank_objective"):
            return str(r["rank_objective"])
    return "points"


def _uma_unit(uma) -> float:
    """Points per placement unit (``m10_uma.json``: 1000 by default)."""
    try:
        u = float((uma or {}).get("unit") or 1000.0)
    except (TypeError, ValueError, AttributeError):
        u = 1000.0
    return u if u > 0 else 1000.0


def _entry_evs(rows) -> list[float]:
    return [float(r["ev"]) for r in (rows or [])
            if isinstance(r, dict) and _finite(r.get("ev"))]


def _entry_values(rows, objective: str) -> list[float]:
    vals = [_row_objective_value(r, objective) for r in (rows or [])]
    return [float(v) for v in vals if _finite(v)]


_TYPE_TO_RED = {folded: red for red, folded in _RED_TO_TYPE.items()}


def row_physical_id(row: dict | None) -> int | None:
    """Physical tile id of one candidate row (red five = 34/35/36).

    ``display_tile`` is the physical id (a red row carries the red id, a black
    row the folded type).  Older payloads may omit it; then ``tile`` +
    ``is_red`` reconstructs the id.
    """
    if not isinstance(row, dict):
        return None
    t = row.get("display_tile")
    if t is not None:
        try:
            return int(t)
        except (TypeError, ValueError):
            return None
    try:
        base = int(row.get("tile"))
    except (TypeError, ValueError):
        return None
    if bool(row.get("is_red")):
        return int(_TYPE_TO_RED.get(base, base))
    return base


def _row_folded(row: dict | None) -> int | None:
    if not isinstance(row, dict):
        return None
    try:
        return int(row.get("tile"))
    except (TypeError, ValueError):
        return None


def _match_row(rows, pred, mode: str | None) -> dict | None:
    for r in rows or []:
        if not isinstance(r, dict) or not pred(r):
            continue
        if mode is not None:
            rm = (r.get("action")
                  or ("riichi" if r.get("riichi_action") else "dama"))
            if str(rm) != str(mode):
                continue
        return r
    return None


def match_actual_row(rows, tile, physical: int | None = None,
                     mode: str | None = None) -> dict | None:
    """Find the human's row in an EV candidate list by physical tile identity.

    ``tile`` is the folded tile type the board reports; ``physical`` is the
    actual physical tile id (red fives are 34/35/36).  A red five and a plain
    five are **different** discards with different EVs (aka dora), so the
    match is on the physical id first: the old folded-type fallback let
    whichever of the ``5m`` / ``5mr`` rows came first stand in for both.
    ``mode`` selects the riichi or dama action row when both exist for the
    same tile (M19).
    """
    if tile is None and physical is None:
        return None
    phys = int(physical) if physical is not None else None
    folded = int(tile) if tile is not None else fold_tile(phys)
    if phys is not None:
        row = _match_row(rows, lambda r: row_physical_id(r) == phys, mode)
        if row is not None:
            return row
    # no exact physical row (older payload / missing red option): fall back to
    # the folded type, preferring the plain five over a red one
    row = _match_row(rows, lambda r: _row_folded(r) == folded
                     and not bool(r.get("is_red")), mode)
    if row is not None:
        return row
    return _match_row(rows, lambda r: _row_folded(r) == folded, mode)


def ordered_candidates(ev: dict | None) -> list:
    """Rows in the panel's displayed order (served pick first)."""
    rows = list((ev or {}).get("candidates") or [])
    if any(str(r.get("rank_objective")) in ("placement", "blend")
           and r.get("rank_score") is not None for r in rows):
        # the payload's ``rank`` is the served placement order (E[uma] with
        # the EV tie-break kept inside a 25-point tie band, see
        # belief.report_own.placement_order); older payloads keep the
        # rank_score order with ``rank`` as the tie-break
        if any(r.get("ev_order") is not None for r in rows):
            return sorted(rows, key=lambda r: (
                r.get("rank") is None,
                int(r.get("rank") or 10 ** 9),
                -(r.get("rank_score") or 0.0)))
        return sorted(rows, key=lambda r: (
            r.get("rank_score") is None,
            -(r.get("rank_score") or 0.0),
            r.get("rank") if r.get("rank") is not None else 10 ** 9))
    if any(r.get("rank") is not None for r in rows):
        pick = min(rows, key=lambda r: int(r.get("rank") or 10 ** 9))
        rest = [r for r in rows if r is not pick]
        rest.sort(key=lambda r: (
            -(float(r.get("ev")) if r.get("ev") is not None else -1e18),
            int(r.get("ev_rank") or 10 ** 9),
            int(r.get("rank") or 10 ** 9)))
        return [pick] + rest
    return sorted(rows, key=lambda r: -(
        float(r.get("ev")) if r.get("ev") is not None else -1e18))


def select_actual_rows(ev: dict | None, actual_mode: str | None) -> list:
    """Candidate rows conditional on the action actually taken (M21 discard lane).

    A closed tenpai decision carries dama rows and appended riichi action rows.
    The discard score is conditional on the action: use the riichi rows when
    the hand declared riichi, otherwise the non-riichi rows.  Fall back to all
    candidates when the chosen slice is empty.
    """
    cands = [r for r in ((ev or {}).get("candidates") or [])
             if r is not None]
    if str(actual_mode) == "riichi":
        ri = [r for r in cands if str(r.get("action")) == "riichi"]
        if ri:
            return ri
    base = [r for r in cands if str(r.get("action")) != "riichi"]
    if base:
        return base
    return cands


def forced_riichi(ev: dict | None, snap: dict | None = None) -> bool:
    """True when the discard is a forced post-acceptance riichi tsumogiri.

    After riichi is accepted only the drawn tile may be discarded.  The EV
    block still prices every concealed discard (the panel keeps showing the
    EV), but the review report must not score that move: there is no choice
    to grade.  A *pending* reach declaration (declared, not yet accepted) is
    a real decision and stays scoreable -- ``own_hand_block`` strips the
    pending reach, so its block carries ``riichi_now=False`` and the
    snapshot's ``riichi_accepted`` is still false for that actor.
    """
    if isinstance(ev, dict) and bool(ev.get("riichi_now")):
        return True
    if not isinstance(snap, dict):
        return False
    actor = snap.get("target_actor")
    if actor is None:
        return False
    try:
        acc = list(snap.get("riichi_accepted") or [False] * 4)
        return bool(acc[int(actor)])
    except (TypeError, ValueError, IndexError):
        return False


def score_ev_decision(ev: dict | None, target_tile, *,
                      snap: dict | None = None) -> dict:
    """Score the human's actual discard from one ``bundle._ev_block`` payload.

    Returns a JSON-safe dict with the M21.1 fields plus the matched tile/action
    and ``is_blunder``.  ``available=False`` when the step has no scoreable
    discard decision, including a forced post-riichi discard (see
    :func:`forced_riichi`); pass the pre-discard ``snap`` so the guard can
    read the accepted-riichi rule state.
    """
    if not isinstance(ev, dict) or not ev.get("available"):
        return {"available": False,
                "reason": (ev or {}).get("reason")
                if isinstance(ev, dict) else "no EV block"}
    if forced_riichi(ev, snap):
        return {"available": False, "reason": "forced riichi discard"}
    if target_tile is None or int(target_tile) < 0:
        return {"available": False, "reason": "no actual discard tile"}
    tile = int(target_tile)
    folded = fold_tile(tile)
    actual_mode = ev.get("actual_mode")
    mode = "riichi" if str(actual_mode) == "riichi" else "dama"
    rows = select_actual_rows(ev, mode)
    row = match_actual_row(rows, folded, physical=tile, mode=mode)
    if row is None:
        row = match_actual_row(rows, folded, physical=tile)
    if row is None:
        # the action-row selection can miss an unusual payload; try everything
        rows = [r for r in (ev.get("candidates") or []) if r is not None]
        row = (match_actual_row(rows, folded, physical=tile, mode=mode)
               or match_actual_row(rows, folded, physical=tile))
    if row is None or not _finite(row.get("ev")):
        return {"available": False,
                "reason": "actual discard not in candidates"}
    objective = _objective_of(ev, rows)
    placement_obj = objective in ("placement", "blend")
    ev_values = _entry_evs(rows)
    actual_ev = float(row["ev"])
    ordered = ordered_candidates({"candidates": rows})
    served_rank = None
    for j, rr in enumerate(ordered):
        if rr is row:
            served_rank = j + 1
            break
    if placement_obj:
        # the last round is scored in the objective the panel served: E[uma].
        # The M21.1 floors stay point-calibrated through ``unit``.
        unit = _uma_unit((ev.get("placement_objective") or {}).get("uma"))
        flat_eps = FLAT_EPS / unit
        values = _entry_values(rows, objective)
        actual_value = _row_objective_value(row, objective)
        if not values or not _finite(actual_value):
            return {"available": False,
                    "reason": "actual discard not priced under placement"}
        if served_rank is None:
            served_rank = _rank_of(values, actual_value)
        served_value = (_row_objective_value(ordered[0], objective)
                        if ordered else None)
        row_rank = _f(row.get("rank"))
        m = score_values(values, actual_value, flat_eps=flat_eps,
                         served_rank=served_rank, served_ev=served_value,
                         ref_abs=max((abs(v) for v in ev_values), default=None),
                         unit=unit,
                         rank=(int(row_rank) if row_rank else None))
    else:
        unit = 1.0
        values = ev_values
        actual_value = actual_ev
        if served_rank is None:
            served_rank = _rank_of(values, actual_ev)
        served_ev = _f(ordered[0].get("ev")) if ordered else None
        m = score_values(values, actual_ev, served_rank=served_rank,
                         served_ev=served_ev)
    ev_best = max(ev_values) if ev_values else actual_ev
    out = dict(m)
    out.update({
        "available": True,
        "tile": row.get("tile"),
        "display_tile": row.get("display_tile", row.get("tile")),
        "name": row.get("name"),
        "action": row.get("action")
        or ("riichi" if row.get("riichi_action") else "dama"),
        "ev": actual_ev,
        "value": float(actual_value),
        "objective": objective,
        "regret_unit": ("uma" if placement_obj else "round_points"),
        "unit": float(unit),
        "ev_regret": float(max(0.0, ev_best - actual_ev)),
        "is_blunder": is_blunder(m),
    })
    return out


def ev_tile_tiers(ev: dict | None) -> dict[int, str]:
    """Physical tile id -> M21.1 tier of that discard's best action.

    Backs the board's EV strip under the own hand: the objective is the one
    the panel ranks by (round-point EV, or E[uma] when the placement objective
    drives the decision), riichi/dama rows collapse to the better action of
    the physical tile, and a red five stays a distinct tile.
    """
    if not isinstance(ev, dict) or not ev.get("available"):
        return {}
    rows = [r for r in (ev.get("candidates") or []) if isinstance(r, dict)]
    if not rows:
        return {}
    objective = _objective_of(ev, rows)
    placement_obj = objective in ("placement", "blend")
    unit = (_uma_unit((ev.get("placement_objective") or {}).get("uma"))
            if placement_obj else 1.0)
    values = _entry_values(rows, objective)
    if not values:
        return {}
    if placement_obj:
        flat_eps = FLAT_EPS / unit
        st = ev_stats(values, flat_eps=flat_eps, unit=unit,
                      ref_abs=max((abs(v) for v in _entry_evs(rows)),
                                  default=None))
    else:
        flat_eps = FLAT_EPS
        st = ev_stats(values)
    best_per_tile: dict[int, float] = {}
    for r in rows:
        v = _row_objective_value(r, objective)
        phys = row_physical_id(r)
        if phys is None or not _finite(v):
            continue
        if float(v) > best_per_tile.get(phys, float("-inf")):
            best_per_tile[phys] = float(v)
    out = {}
    for phys, v in best_per_tile.items():
        tier = str(_score_from_stats(st, v, flat_eps=flat_eps)["tier"])
        out[int(phys)] = "best" if tier in ("flat", "unscored") else tier
    return out


def is_blunder(score: dict | None) -> bool:
    """Whether a scored decision is a blunder by the review's nav rule.

    Not flat, regret above the noise band, and either the M21 ``blunder`` tier
    (norm > 1, score < 50) or the actual row in the bottom quartile of at
    least three candidates (EV rank or displayed/served rank).  A decision
    that matches the tool's own served pick is never a blunder.
    """
    if not isinstance(score, dict) or not score.get("available", True):
        return False
    if int(score.get("served_rank") or 0) == 1:
        return False
    if score.get("flat") or not score.get("material"):
        return False
    if str(score.get("tier")) == "blunder":
        return True
    n = int(score.get("n") or 0)
    if n >= BOTTOM_Q_MIN_N:
        return bool(score.get("bottom_q") or score.get("served_bottom_q"))
    return False


def round_decision_records(ev_map: dict | None, snaps: list,
                           round_index: int | None = None) -> list:
    """Score every own-discard EV block of one round against its snapshot."""
    out = []
    for key, block in (ev_map or {}).items():
        try:
            i = int(key)
        except (TypeError, ValueError):
            continue
        snap = snaps[i] if 0 <= i < len(snaps) else {}
        target = snap.get("target_tile")
        res = score_ev_decision(block, target, snap=snap)
        if not res.get("available"):
            continue
        rec = dict(res)
        rec["step"] = i
        if round_index is not None:
            rec["round"] = int(round_index)
        out.append(rec)
    out.sort(key=lambda r: int(r.get("step") or 0))
    return out


def _mean(xs):
    vals = [float(x) for x in xs if _finite(x)]
    return float(np.mean(vals)) if vals else None


def _median(xs):
    vals = [float(x) for x in xs if _finite(x)]
    return float(np.median(vals)) if vals else None


def _share(flags):
    flags = [bool(x) for x in flags]
    return float(np.mean(flags)) if flags else None


def summarize_records(records: list) -> dict:
    """M21.3-style overall summary of scored discard decisions."""
    recs = [r for r in (records or [])
            if isinstance(r, dict) and r.get("available", True)]
    if not recs:
        return {"n": 0, "n_scored": 0, "n_flat": 0, "score_mean": None,
                "score_median": None, "regret_mean": None,
                "regret_total": None, "uma_regret_mean": None,
                "uma_regret_total": None, "n_placement": 0,
                "top1": None, "bottom_q": None,
                "flagged_n": 0, "flagged_share": None,
                "tier_counts": {k: 0 for k in TIER_NAMES},
                "tier_share": {k: None for k in TIER_NAMES}}
    nonflat = [r for r in recs if not bool(r.get("flat"))]

    def _uma(r):
        return str(r.get("regret_unit") or "round_points") == "uma"

    scores = [float(r["score"]) for r in nonflat if _finite(r.get("score"))]
    regrets = [float(r["regret"]) for r in nonflat
               if not _uma(r) and _finite(r.get("regret"))]
    all_regrets = [float(r["regret"]) for r in recs
                   if not _uma(r) and _finite(r.get("regret"))]
    uma_regrets = [float(r["regret"]) for r in nonflat
                   if _uma(r) and _finite(r.get("regret"))]
    all_uma = [float(r["regret"]) for r in recs
               if _uma(r) and _finite(r.get("regret"))]
    ranks = [int(r["rank"]) for r in recs
             if _finite(r.get("rank")) and int(r.get("rank") or 0) > 0]
    tier = Counter(str(r.get("tier") or "unscored") for r in recs)
    flags = [bool(r.get("is_blunder")) for r in recs]
    return {
        "n": int(len(recs)),
        "n_scored": int(len(nonflat)),
        "n_flat": int(len(recs) - len(nonflat)),
        "score_mean": _mean(scores),
        "score_median": _median(scores),
        "regret_mean": _mean(regrets),
        "regret_total": (float(sum(all_regrets)) if all_regrets else None),
        "uma_regret_mean": _mean(uma_regrets),
        "uma_regret_total": (float(sum(all_uma)) if all_uma else None),
        "n_placement": int(sum(1 for r in recs if _uma(r))),
        "top1": _share([k == 1 for k in ranks]),
        "bottom_q": _share([bool(r.get("bottom_q")) for r in recs]),
        "flagged_n": int(sum(1 for x in flags if x)),
        "flagged_share": _share(flags),
        "tier_counts": {k: int(tier.get(k, 0)) for k in TIER_NAMES},
        "tier_share": {k: (float(tier.get(k, 0) / len(recs)))
                       for k in TIER_NAMES},
    }


# --------------------------------------------------------------------------- #
# M37 lane instruments (declaration / defence / call)
# --------------------------------------------------------------------------- #
#: Excess immediate deal-now probability (percentage points) above the safest
#: candidate that the safety tab counts as a defence warning.
DEFENSE_EXCESS_PP_WARN = 5.0
#: A two-candidate call whose material EV loss exceeds this many round points
#: is flagged by the navigation rule (the M21.1 binary loser is `poor`, not
#: `blunder`, so calls would otherwise almost never be flagged).  The M37
#: ledger puts the combined call flag rate at 4.5 % (M21.3 3.4 % + binary
#: > 750 1.1 %), between discard (2.7 %) and declaration (13.2 %).
CALL_BLUNDER_POINTS = 750.0


def canonical_action(action):
    """Canonical lane action label (``break_tenpai`` -> ``break`` etc.)."""
    if action is None:
        return None
    a = str(action)
    if a == "break_tenpai":
        return "break"
    if a in ("ankan", "kakan"):
        return "kan"
    return a


def riichi_state(snap: dict | None, actor: int) -> dict:
    """Riichi facts for the table, the actor and the seat-relative opponents."""
    s = snap or {}
    o = int(actor)
    decl = list(s.get("riichi_declared") or [False] * 4)
    acc = list(s.get("riichi_accepted") or [False] * 4)
    flags = [bool(decl[x] or acc[x]) for x in range(4)]
    opp = sum(1 for z in (1, 2, 3) if flags[(o + z) % 4])
    actor_flag = bool(flags[o])
    pending = bool(decl[o] and not acc[o])
    forced = bool(acc[o])
    return {
        "riichi_total": int(sum(flags)),
        "riichi_opp": int(opp),
        "riichi_actor": bool(actor_flag),
        "pending": pending,
        "forced": forced,
        "riichi_flags": flags,
    }


def _branch_evs(call: dict | None) -> dict:
    out = {}
    for name in ("dama", "riichi", "break"):
        b = (call or {}).get(name)
        if isinstance(b, dict) and _finite(b.get("ev")):
            out[name] = b
    return out


def _points_recommended(branches: dict, tie_margin: float = 1.0):
    if not branches:
        return None
    order = sorted(branches.items(), key=lambda kv: -float(kv[1]["ev"]))
    rec = order[0][0]
    if len(order) > 1:
        margin = float(order[0][1]["ev"]) - float(order[1][1]["ev"])
        if margin <= float(tie_margin):
            rec = "tie"
    return rec


def _row_evs(rows) -> list:
    return [float(r["ev"]) for r in (rows or [])
            if isinstance(r, dict) and _finite(r.get("ev"))]


def _declaration_recommended(call: dict, branches: dict, objective: str,
                             tie_tol: float):
    """The tool's declaration recommendation (its own action when present)."""
    act = call.get("action")
    if act:
        return str(act)
    scored = {k: _row_objective_value(b, objective)
              for k, b in branches.items()}
    scored = {k: float(v) for k, v in scored.items() if _finite(v)}
    if not scored:
        return None
    order = sorted(scored.items(), key=lambda kv: -kv[1])
    rec = order[0][0]
    if len(order) > 1 and order[0][1] - order[1][1] <= float(tie_tol):
        rec = "tie"
    return rec


def score_declaration_decision(ev: dict | None, target_tile) -> dict:
    """Score the human's dama / riichi / break-tenpai action (M21 declaration).

    The action score compares the priced branch values (round points, or
    E[uma] when the block was ranked by the placement objective -- the last
    round is scored in the objective the panel served); the tile sub-score
    compares the discards inside the branch actually taken.  Actual action:
    pending reach = ``riichi``; otherwise the human's tile keeps tenpai ->
    ``dama``, else ``break``.
    """
    if not isinstance(ev, dict) or not ev.get("available"):
        return {"available": False,
                "reason": (ev or {}).get("reason")
                if isinstance(ev, dict) else "no EV block"}
    call = ev.get("call")
    if not isinstance(call, dict) or not call.get("available"):
        return {"available": False,
                "reason": (call or {}).get("reason")
                if isinstance(call, dict) else "no declaration decision"}
    branches = _branch_evs(call)
    if len(branches) < 2:
        return {"available": False,
                "reason": "fewer than two priced declaration branches"}
    if target_tile is None or int(target_tile) < 0:
        return {"available": False, "reason": "no actual discard tile"}
    tile = int(target_tile)
    folded = fold_tile(tile)
    cands = [r for r in (ev.get("candidates") or []) if isinstance(r, dict)]
    pending = str(ev.get("actual_mode") or "") == "riichi"
    base = [r for r in cands if str(r.get("action")) != "riichi"]
    if pending:
        rows = [r for r in cands if str(r.get("action")) == "riichi"]
        row = (match_actual_row(rows, folded, physical=tile, mode="riichi")
               or match_actual_row(cands, folded, physical=tile))
        actual_action = "riichi"
    else:
        row = (match_actual_row(base, folded, physical=tile, mode="dama")
               or match_actual_row(cands, folded, physical=tile))
        actual_action = ("dama" if row is not None
                         and bool(row.get("tenpai")) else "break")
    branch = branches.get(actual_action)
    actual_ev = _f(branch.get("ev")) if branch else None
    if actual_ev is None and row is not None:
        actual_ev = _f(row.get("ev"))
    if actual_ev is None:
        return {"available": False,
                "reason": "actual declaration branch not priced"}
    objective = str(call.get("rank_objective") or _objective_of(ev) or "points")
    placement_obj = objective in ("placement", "blend")
    uma = (((call.get("placement") or {}).get("uma"))
           or ((ev.get("placement_objective") or {}).get("uma")))
    unit = _uma_unit(uma) if placement_obj else 1.0
    flat_eps = FLAT_EPS / unit if placement_obj else FLAT_EPS
    tie_tol = 0.05 if placement_obj else 1.0
    bvals = {k: _row_objective_value(b, objective)
             for k, b in branches.items()}
    bvals = {k: float(v) for k, v in bvals.items() if _finite(v)}
    if placement_obj and len(bvals) < 2:
        # a partially priced placement block falls back to its EV prices
        objective = "points"
        placement_obj = False
        unit = 1.0
        flat_eps = FLAT_EPS
        tie_tol = 1.0
        bvals = {k: float(b["ev"]) for k, b in branches.items()
                 if _finite(b.get("ev"))}
    if len(bvals) < 2:
        return {"available": False,
                "reason": "fewer than two priced declaration branches"}
    actual_value = bvals.get(actual_action)
    if actual_value is None:
        actual_value = _row_objective_value(branch, objective)
    if actual_value is None and placement_obj and row is not None:
        actual_value = _row_objective_value(row, objective)
    if actual_value is None:
        actual_value = actual_ev
    values = list(bvals.values())
    recommended = _declaration_recommended(call, branches, objective, tie_tol)
    aa = canonical_action(actual_action)
    rr = canonical_action(recommended)
    best = max(values)
    hit = bool(aa is not None and rr is not None and aa == rr)
    if rr == "tie" and abs(float(actual_value) - best) <= tie_tol + _EPS:
        hit = True
    served_rank = 1 if hit else _rank_of(values, actual_value)
    branch_evs = [float(b["ev"]) for b in branches.values()
                  if _finite(b.get("ev"))]
    m = score_values(values, actual_value, flat_eps=flat_eps,
                     served_rank=served_rank, served_ev=best,
                     ref_abs=max((abs(v) for v in branch_evs), default=None),
                     unit=unit,
                     rank=(served_rank if placement_obj else None))
    out = dict(m)
    out.update({
        "available": True, "lane": "declaration",
        "actual_action": aa, "recommended": recommended,
        "hit": bool(hit),
        "branch_evs": {k: float(v["ev"]) for k, v in branches.items()},
        "objective": objective,
        "regret_unit": ("uma" if placement_obj else "round_points"),
        "unit": float(unit),
        "value": float(actual_value),
        "tile": row.get("tile") if row is not None else folded,
        "display_tile": (row.get("display_tile", row.get("tile"))
                         if row is not None else tile),
        "name": row.get("name") if row is not None else None,
        "ev": float(actual_ev),
    })
    out["is_blunder"] = is_blunder({**out, "available": True})
    if actual_action == "riichi":
        tile_rows = [r for r in cands if str(r.get("action")) == "riichi"]
    elif actual_action == "dama":
        tile_rows = [r for r in base if bool(r.get("tenpai"))]
    else:
        tile_rows = [r for r in base if not bool(r.get("tenpai"))]
    if placement_obj:
        tvals = _entry_values(tile_rows, objective)
        tile_val = (_row_objective_value(row, objective)
                    if row is not None else None)
        tile_ref = max((abs(float(r["ev"])) for r in tile_rows
                        if _finite(r.get("ev"))), default=None)
    else:
        tvals = _row_evs(tile_rows)
        tile_val = _f(row.get("ev")) if row is not None else None
        tile_ref = None
    if tvals and tile_val is not None:
        tm = score_values(tvals, tile_val, flat_eps=flat_eps,
                          ref_abs=tile_ref, unit=unit)
        for k in ("flat", "regret", "norm", "score", "tier", "rank",
                  "bottom_q", "binary_disagreement", "material"):
            out["tile_" + k] = tm.get(k)
    return out


def score_defense_decision(ev: dict | None, snap: dict | None, observer: int,
                           target_tile) -> dict:
    """M21.2 defence fields from one EV block + the pre-discard snapshot.

    Trigger: at least one opponent has declared/accepted riichi.  ``p_now`` is
    the candidate's all-opponent immediate deal-now probability
    (``immediate.p_any``); the safest candidate minimises it; ``excess_pp`` is
    ``100 * (human p_now - safest p_now)`` and ``score = 100 * p_safest/p_h``.
    Forced post-acceptance riichi discards have no choice and are skipped.
    """
    if not isinstance(ev, dict) or not ev.get("available"):
        return {"available": False, "reason": "no EV block"}
    ri = riichi_state(snap, observer)
    if int(ri.get("riichi_opp") or 0) < 1:
        return {"available": False, "reason": "no opponent riichi"}
    if bool(ri.get("forced")):
        return {"available": False, "reason": "forced riichi discard"}
    if target_tile is None or int(target_tile) < 0:
        return {"available": False, "reason": "no actual discard tile"}
    tile = int(target_tile)
    folded = fold_tile(tile)
    mode = "riichi" if str(ev.get("actual_mode") or "") == "riichi" else "dama"
    rows = select_actual_rows(ev, mode)
    if not rows:
        rows = [r for r in (ev.get("candidates") or []) if isinstance(r, dict)]
    human = (match_actual_row(rows, folded, physical=tile, mode=mode)
             or match_actual_row(ev.get("candidates") or [], folded,
                                 physical=tile))

    def _p(r):
        return _f((r or {}).get("p_deal_now"))

    cand = [r for r in rows if r is not None and _finite(_p(r))]
    if not cand:
        return {"available": False, "reason": "no immediate deal-now values"}
    if human is None or not _finite(_p(human)):
        human = (match_actual_row(cand, folded, physical=tile)
                 or next((r for r in cand
                          if int(r.get("tile", -1)) == folded
                          and not bool(r.get("is_red"))), None))
    if human is None or not _finite(_p(human)):
        return {"available": False, "reason": "actual discard not in candidates"}

    def _key(r):
        rest = _f((r or {}).get("p_deal_rest"))
        if rest is None:
            rest = _f((r or {}).get("p_deal_in"))
        return (float(_p(r)), float(rest or 0.0),
                -float(_f((r or {}).get("ev")) or 0.0),
                int(r.get("tile") or 0))

    safest = min(cand, key=_key)
    p_h = float(_p(human))
    p_s = float(_p(safest))
    excess = max(0.0, p_h - p_s)
    return {
        "available": True, "lane": "defense",
        "n_candidates": int(len(cand)),
        "p_now": p_h, "p_now_safest": p_s,
        "excess": float(excess), "excess_pp": float(100.0 * excess),
        "ratio": (float(p_h / p_s) if p_s > _EPS else None),
        "score": (float(100.0 * p_s / p_h) if p_h > _EPS else 100.0),
        "avoidable_share": (float(1.0 - p_s / p_h) if p_h > _EPS else 0.0),
        "safest_tile": int(safest.get("tile") or 0),
        "safest_name": safest.get("name"),
        "safest_class": safest.get("book_class"),
        "human_class": human.get("book_class"),
        "human_is_safest": bool(abs(p_h - p_s) <= _EPS),
        "genbutsu_available": bool(any(bool(r.get("safe_now"))
                                       for r in cand)),
        "human_safe_all": bool(human.get("safe_now")),
        "p_deal_rest": _f(human.get("p_deal_rest", human.get("p_deal_in"))),
        "p_deal_rest_safest": _f(safest.get("p_deal_rest",
                                            safest.get("p_deal_in"))),
        "riichi_opp": int(ri.get("riichi_opp") or 0),
        "flagged": bool(100.0 * excess >= DEFENSE_EXCESS_PP_WARN + _EPS),
        "tile": folded, "name": human.get("name"),
    }


def score_call_decision(result: dict | None, window: dict | None = None) -> dict:
    """Score one priced claim/kan decision (``bundle.build_claim`` output)."""
    if not isinstance(result, dict) or not result.get("available"):
        return {"available": False,
                "reason": (result or {}).get("reason")
                if isinstance(result, dict) else "no claim result"}
    kind = str(result.get("kind") or "claim")
    res = result.get("claim") if kind == "claim" else result.get("kan")
    if not isinstance(res, dict) or not res.get("available"):
        return {"available": False,
                "reason": (res or {}).get("reason")
                if isinstance(res, dict) else "claim not priced"}
    actual = result.get("actual") or {}
    objective = str(res.get("objective_used") or result.get("objective_used")
                    or "points")
    placement_obj = objective in ("placement", "blend")
    uma = (((res.get("placement") or {}).get("uma"))
           or ((result.get("placement") or {}).get("uma")))
    unit = _uma_unit(uma) if placement_obj else 1.0
    rows = [r for r in (res.get("candidates") or [])
            if isinstance(r, dict) and _finite(r.get("ev"))]
    if placement_obj:
        raw_values = _entry_values(rows, objective)
        if len(raw_values) < 2:
            objective = "points"
            placement_obj = False
            unit = 1.0
            raw_values = [float(r["ev"]) for r in rows]
    else:
        raw_values = [float(r["ev"]) for r in rows]
    flat_eps = FLAT_EPS / unit if placement_obj else FLAT_EPS
    values = _distinct_ev_values(raw_values,
                                 tol=(1.0 / unit if placement_obj else 1.0))
    if not values:
        return {"available": False, "reason": "no priced action candidates"}
    actual_action = str(actual.get("action") or
                        ("pass" if kind == "claim" else "discard"))
    actual_ev = _f(actual.get("ev"))
    actual_row = actual.get("row") if isinstance(actual.get("row"), dict) \
        else None
    if actual_ev is None and actual_row is not None:
        actual_ev = _f(actual_row.get("ev"))
    if actual_ev is None:
        return {"available": False, "reason": "actual action not priced"}
    actual_value = None
    if placement_obj:
        actual_value = _row_objective_value(actual_row, objective)
        if actual_value is None:
            actual_value = _f(actual.get("rank_score"))
    if actual_value is None:
        actual_value = actual_ev
    recommended = res.get("action")
    aa = canonical_action(actual_action)
    rr = canonical_action(recommended)
    best = max(values)
    tie_tol = 1e-9 if placement_obj else 1.0
    hit = bool(aa is not None and rr is not None and aa == rr)
    if rr == "tie" and abs(float(actual_value) - best) <= tie_tol + _EPS:
        hit = True
    deduped = len(values) < len(raw_values)
    srank = actual.get("rank")
    served_rank = 1 if hit else None
    if served_rank is None:
        if deduped or placement_obj or not _finite(srank):
            served_rank = _rank_of(values, actual_value)
        else:
            served_rank = int(srank)
    ev_values = [float(r["ev"]) for r in rows]
    m = score_values(values, actual_value, flat_eps=flat_eps,
                     served_rank=served_rank, served_ev=best,
                     ref_abs=max((abs(v) for v in ev_values), default=None),
                     unit=unit,
                     rank=(served_rank if placement_obj else None))
    w = window or {}
    out = dict(m)
    out.update({
        "available": True, "lane": "call", "kind": kind,
        "actual_action": actual_action, "recommended": recommended,
        "hit": bool(hit),
        "n_cand": int(len(raw_values)),
        "n_distinct": int(len(values)),
        "n_legal": int(w.get("n_legal") or 0),
        "target_tile": w.get("tile"),
        "tile_name": w.get("tile_name"),
        "ev": float(actual_ev),
        "value": float(actual_value),
        "objective": objective,
        "regret_unit": ("uma" if placement_obj else "round_points"),
        "unit": float(unit),
        "tile": actual.get("tile"),
        "name": actual.get("tile_name"),
    })
    out["is_blunder"] = is_call_blunder({**out, "available": True})
    return out


def is_call_blunder(score: dict | None) -> bool:
    """Navigation blunder rule for the call lane (M37).

    The M21.3 rule (tier ``blunder`` or bottom quartile with >= 3 candidates)
    cannot flag a binary claim: the worse of two candidates is ``poor``
    (norm = 1).  Most call decisions are binary, so the call lane adds: not
    flat, material, actual is not the best and the EV regret exceeds
    :data:`CALL_BLUNDER_POINTS` round points (converted through the score's
    ``unit`` when the block was priced under the placement objective).  The
    3+ candidate M21.3 rule stays in force; the served pick is never flagged.
    """
    if not isinstance(score, dict) or not score.get("available", True):
        return False
    if is_blunder(score):
        return True
    if int(score.get("served_rank") or 0) == 1:
        return False
    if score.get("flat") or not score.get("material"):
        return False
    n = int(score.get("n") or 0)
    regret = _f(score.get("regret"))
    unit = _f(score.get("unit")) or 1.0
    limit = float(CALL_BLUNDER_POINTS) / max(unit, _EPS)
    return bool(n <= 2 and regret is not None and regret > limit + _EPS)


# --------------------------------------------------------------------------- #
# M37 per-round record extraction
# --------------------------------------------------------------------------- #
def claim_windows(snaps: list, observer: int) -> list:
    """Priceable claim/kan windows of one round for ``observer`` (cheap).

    Uses the rules-only summaries from :mod:`interface.claims`; nothing is
    priced here.  Returns ``[{"step", "kind", "window"}, ...]``.
    """
    from . import claims as C

    out = []
    o = int(observer)
    sn = list(snaps or [])
    for i, snap in enumerate(sn):
        if not isinstance(snap, dict):
            continue
        actor = snap.get("target_actor")
        if actor is None:
            continue
        nxt = sn[i + 1] if i + 1 < len(sn) else None
        try:
            if int(actor) == o:
                kw = C.kan_window_summary(snap, o, nxt)
                if kw and kw.get("priceable"):
                    out.append({"step": int(i), "kind": "kan",
                                "window": kw})
            else:
                cw = C.claim_window_summary(snap, o, nxt)
                if cw and cw.get("priceable"):
                    out.append({"step": int(i), "kind": "claim",
                                "window": cw})
        except Exception:                     # pragma: no cover - defensive
            continue
    return out


def round_declaration_records(ev_map: dict | None, snaps: list,
                              round_index: int | None = None) -> list:
    """Score every declaration-lane decision of one round."""
    out = []
    for key, block in (ev_map or {}).items():
        try:
            i = int(key)
        except (TypeError, ValueError):
            continue
        snap = snaps[i] if 0 <= i < len(snaps) else {}
        res = score_declaration_decision(block, (snap or {}).get("target_tile"))
        if not res.get("available"):
            continue
        rec = dict(res)
        rec["step"] = i
        if round_index is not None:
            rec["round"] = int(round_index)
        out.append(rec)
    out.sort(key=lambda r: int(r.get("step") or 0))
    return out


def _state_safety(block: dict | None, step: int) -> dict:
    s = (block or {}).get("safety")
    if not isinstance(s, dict) or not s.get("available"):
        return {"step": int(step), "available": False}
    opps = [o for o in (s.get("opponents") or []) if isinstance(o, dict)]
    if not opps:
        return {"step": int(step), "available": False}
    p_deal = [_f(o.get("p_deal_in")) for o in opps]
    p_deal = [v for v in p_deal if v is not None]
    scores = []
    for o in opps:
        v = _f(o.get("score_used"))
        if v is None:
            v = _f(o.get("score"))
        if v is not None:
            scores.append(v)
    eloss = [v for v in (_f(o.get("e_loss")) for o in opps)
             if v is not None]
    copies = [int(o.get("safe_copies") or 0) for o in opps]
    return {
        "step": int(step), "available": True,
        "n_opponents": int(len(opps)),
        "n_riichi": int(s.get("n_riichi") or 0),
        "n_open": int(s.get("n_open") or 0),
        "no_safe_tiles": bool(s.get("no_safe_tiles")),
        "p_deal_in_mean": _mean(p_deal),
        "p_deal_in_worst": (max(p_deal) if p_deal else None),
        "score_mean": _mean(scores),
        "score_worst": (min(scores) if scores else None),
        "e_loss_worst": (max(eloss) if eloss else None),
        "safe_copies_min": (min(copies) if copies else None),
    }


def round_safety_records(ev_map: dict | None, snaps: list, observer: int,
                         round_index: int | None = None) -> list:
    """Safety-score state + defence decision per own-discard step."""
    out = []
    for key, block in (ev_map or {}).items():
        try:
            i = int(key)
        except (TypeError, ValueError):
            continue
        snap = snaps[i] if 0 <= i < len(snaps) else {}
        target = (snap or {}).get("target_tile")
        rec = _state_safety(block, i)
        if not rec.get("available"):
            continue
        defense = score_defense_decision(block, snap, int(observer), target)
        rec["defense"] = (defense if defense.get("available") else None)
        rec["actual_tile"] = target
        if round_index is not None:
            rec["round"] = int(round_index)
        out.append(rec)
    out.sort(key=lambda r: int(r.get("step") or 0))
    return out


def round_call_records(windows: list, results_by_step: dict | None,
                       round_index: int | None = None) -> list:
    """Score priced call/kan windows for one round."""
    out = []
    by = results_by_step or {}
    for w in windows or []:
        try:
            i = int(w.get("step"))
        except (TypeError, ValueError):
            continue
        res = by.get(i)
        if res is None:
            res = by.get(str(i))
        if not res:
            continue
        rec = score_call_decision(res, w.get("window"))
        if not rec.get("available"):
            continue
        rec["step"] = i
        rec["kind"] = str(w.get("kind") or rec.get("kind") or "claim")
        if round_index is not None:
            rec["round"] = int(round_index)
        out.append(rec)
    out.sort(key=lambda r: int(r.get("step") or 0))
    return out


# --------------------------------------------------------------------------- #
# M37 lane summaries
# --------------------------------------------------------------------------- #
def _quantile(xs, q):
    vals = [float(x) for x in xs if _finite(x)]
    return float(np.percentile(vals, q)) if vals else None


def _base_lane_summary(recs: list) -> dict:
    recs = [r for r in (recs or [])
            if isinstance(r, dict) and r.get("available", True)]
    if not recs:
        return {"n": 0, "n_scored": 0, "n_flat": 0, "score_mean": None,
                "score_median": None, "regret_mean": None,
                "regret_total": None, "uma_regret_mean": None,
                "uma_regret_total": None, "n_placement": 0,
                "top1": None, "bottom_q": None,
                "flagged_n": 0, "flagged_share": None,
                "tier_counts": {k: 0 for k in TIER_NAMES},
                "tier_share": {k: None for k in TIER_NAMES}}
    nonflat = [r for r in recs if not bool(r.get("flat"))]

    def _uma(r):
        return str(r.get("regret_unit") or "round_points") == "uma"

    scores = [float(r["score"]) for r in nonflat
              if _finite(r.get("score"))]
    regrets = [float(r["regret"]) for r in nonflat
               if not _uma(r) and _finite(r.get("regret"))]
    all_regrets = [float(r["regret"]) for r in recs
                   if not _uma(r) and _finite(r.get("regret"))]
    uma_regrets = [float(r["regret"]) for r in nonflat
                   if _uma(r) and _finite(r.get("regret"))]
    all_uma = [float(r["regret"]) for r in recs
               if _uma(r) and _finite(r.get("regret"))]
    ranks = [int(r["rank"]) for r in recs
             if _finite(r.get("rank")) and int(r.get("rank") or 0) > 0]
    tier = Counter(str(r.get("tier") or "unscored") for r in recs)
    flags = [bool(r.get("is_blunder")) for r in recs]
    return {
        "n": int(len(recs)),
        "n_scored": int(len(nonflat)),
        "n_flat": int(len(recs) - len(nonflat)),
        "score_mean": _mean(scores),
        "score_median": _median(scores),
        "regret_mean": _mean(regrets),
        "regret_total": (float(sum(all_regrets)) if all_regrets else None),
        "uma_regret_mean": _mean(uma_regrets),
        "uma_regret_total": (float(sum(all_uma)) if all_uma else None),
        "n_placement": int(sum(1 for r in recs if _uma(r))),
        "top1": _share([k == 1 for k in ranks]),
        "bottom_q": _share([bool(r.get("bottom_q")) for r in recs]),
        "flagged_n": int(sum(1 for x in flags if x)),
        "flagged_share": _share(flags),
        "tier_counts": {k: int(tier.get(k, 0)) for k in TIER_NAMES},
        "tier_share": {k: float(tier.get(k, 0) / len(recs))
                       for k in TIER_NAMES},
    }


def _action_mix(recs: list, key: str = "actual_action") -> dict:
    cnt = Counter(str(r.get(key) or "?") for r in recs)
    n = len(recs)
    return {"counts": {k: int(v) for k, v in sorted(cnt.items())},
            "share": {k: float(v / n) for k, v in sorted(cnt.items())}}


def summarize_declaration(records: list) -> dict:
    """Overall declaration-lane summary (action score + action mix/hit)."""
    recs = [r for r in (records or [])
            if isinstance(r, dict) and r.get("available", True)]
    out = _base_lane_summary(recs)
    mix = _action_mix(recs)
    out.update({
        "lane": "declaration",
        "action_counts": mix["counts"], "action_share": mix["share"],
        "recommended_counts": _action_mix(recs, "recommended")["counts"],
        "hit": _share([bool(r.get("hit")) for r in recs
                       if r.get("hit") is not None]),
        "hit_n": int(sum(1 for r in recs if r.get("hit") is not None)),
    })
    return out


def summarize_call(records: list) -> dict:
    """Overall call-lane summary (action EV score, hit, action mix)."""
    recs = [r for r in (records or [])
            if isinstance(r, dict) and r.get("available", True)]
    out = _base_lane_summary(recs)
    out.update({
        "lane": "call",
        "kind_counts": _action_mix(recs, "kind")["counts"],
        "action_counts": _action_mix(recs)["counts"],
        "recommended_counts": _action_mix(recs, "recommended")["counts"],
        "hit": _share([bool(r.get("hit")) for r in recs
                       if r.get("hit") is not None]),
        "hit_n": int(sum(1 for r in recs if r.get("hit") is not None)),
        "binary_share": _share([int(r.get("n") or 0) == 2 for r in recs]),
        "n_cand_mean": _mean([r.get("n") for r in recs]),
    })
    return out


def summarize_safety(records: list) -> dict:
    """Overall safety-tab summary: state safety score + defence decisions."""
    recs = [r for r in (records or []) if isinstance(r, dict)]
    states = [r for r in recs if r.get("available")]
    defs = [r.get("defense") for r in recs
            if isinstance(r.get("defense"), dict)
            and r["defense"].get("available")]
    ex = [v for v in (_f(d.get("excess_pp")) for d in defs)
          if v is not None]
    scores = [v for v in (_f(d.get("score")) for d in defs)
              if v is not None]
    return {
        "lane": "safety",
        "n": int(len(recs)),
        "n_states": int(len(states)),
        "n_triggered": int(len(defs)),
        "p_deal_in_mean": _mean([r.get("p_deal_in_mean") for r in states]),
        "p_deal_in_worst": _mean([r.get("p_deal_in_worst") for r in states]),
        "state_score_mean": _mean([r.get("score_mean") for r in states]),
        "state_score_worst": _mean([r.get("score_worst") for r in states]),
        "e_loss_worst": _mean([r.get("e_loss_worst") for r in states]),
        "safe_copies_min": _mean([r.get("safe_copies_min") for r in states]),
        "p_now_mean": _mean([d.get("p_now") for d in defs]),
        "p_now_safest_mean": _mean([d.get("p_now_safest") for d in defs]),
        "defense_score_mean": _mean(scores),
        "defense_score_median": _median(scores),
        "excess_pp_mean": _mean(ex),
        "excess_pp_median": _median(ex),
        "excess_pp_p90": _quantile(ex, 90),
        "chosen_safest": _share([bool(d.get("human_is_safest"))
                                 for d in defs]),
        "genbutsu_available": _share([bool(d.get("genbutsu_available"))
                                      for d in defs]),
        "human_safe_all": _share([bool(d.get("human_safe_all"))
                                  for d in defs]),
        "flagged_n": int(sum(1 for d in defs if d.get("flagged"))),
        "flagged_share": _share([bool(d.get("flagged")) for d in defs]),
        "excess_threshold_share": {
            str(t): _share([(v is not None and v >= t) for v in ex])
            for t in (1, 2, 5, 10, 20)},
    }
