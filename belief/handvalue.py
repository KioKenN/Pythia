"""Hand value potential: what *this* hand is worth if it completes.

The M8.1 EV prices future wins with ``HazardModel.win_payment`` -- a population
average keyed by ``(shanten, ukeire, turn, mode, dealer)``.

This module supplies the missing half: a deterministic **rules projection** of
the hand's value, built from machinery that already exists --

* ``ownhand.hand_families`` -- dora / aka counts and the yaku families the shape
  can still make (tanyao, honitsu, chinitsu, toitoi, chiitoi, yakuhai);
* ``ownvalue.score_bundle`` -- the exact score table (han, fu, dealer, tsumo);
* ``classical.yaku_value`` -- the book's average hand value for an archetype.

Three conventions keep it honest:

* it is a **projection**, never a measurement: ``source`` is reported next to
  every number and the value is labelled "if the hand completes";
* the absolute level is the book average of the archetype plus this hand's
  dora/aka at the score-table marginal.  The archetype average already contains
  an average dora, so the absolute level is only indicative -- the EV uses the
  **zero-mean difference across a candidate set**
  (``ev_own.evaluate_discards``), which cancels that shared offset and leaves
  exactly the value the candidate discard keeps or gives up;
* the archetype is only claimed for near-complete hands (``shanten <= 2``);
  further out, a one-suit hand is a plan, not a value.

No model, no scan, no privileged information: everything here is derived from
the observer's own hand and the public dora indicators.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import classical
from . import paths  # noqa: F401  (sys.path bootstrap)
from . import yaku_potential
from .ownhand import hand_families
from .ownvalue import score_bundle
from .waits import is_open_hand

__all__ = [
    "value_potential", "marginal_dora_points", "dora_map", "dora_bucket",
    "value_class_parts", "plan_class", "dora_class_from_band_key",
]

_FU = 30                 # representative fu for the han <-> points inversion
_MAX_HAN = 13

#: dora / aka buckets used as a table key by the scan and the EV (M8.5)
DORA_BUCKETS = ("0", "1", "2", "3+")


def dora_bucket(used: int) -> str:
    """``0`` / ``1`` / ``2`` / ``3+`` bucket of the dora+aka a hand can use."""
    n = max(0, int(used))
    return "3+" if n >= 3 else str(n)


def value_class_parts(value_class) -> tuple[str, str, str] | None:
    """Split a ``family|han_bucket|dora_class`` value class (M8.6 Phase B).

    Returns ``None`` for anything that is not the exact three-part class, so a
    caller can fall back to the dora or value-blind cell instead of building a
    malformed table key.
    """
    parts = str(value_class or "").split("|")
    if len(parts) != 3 or not all(parts):
        return None
    family, han_bucket, dora_class = parts
    if dora_class not in DORA_BUCKETS:
        return None
    return family, han_bucket, dora_class


def plan_class(value_plan_family=None, value_plan_han=0,
               dora_class: str = "0") -> str:
    """``family|han_bucket|dora`` of the plan that drives the served value.

    M16 P1b.  The legacy ``value_class`` is built from ``best_family`` (the
    highest ``credibility * value`` plan), while the served plan delta uses
    ``value_plan_family`` (the highest ``credibility * (value - base)`` plan).
    The two disagree on ~12 % of candidate states, so the measured level was
    applied to a different population than the one the EV prices.  This is the
    key the aligned table (``win_value_plan``) is measured under.
    """
    fam = str(value_plan_family or "base")
    hb = yaku_potential._han_bucket(int(value_plan_han or 0))
    return f"{fam}|{hb}|{dora_class}"


def dora_class_from_band_key(key) -> str:
    """Dora component of a ``win_value_band`` key.

    Phase B keys the band by the panel's value class plus the turn bin
    (``family|han_bucket|dora_class|turn``), while older scans used
    ``dora_class|turn``.  Both shapes have to aggregate to the same per-dora
    calibration, so the dora component is read from the right position.
    """
    parts = str(key or "").split("|")
    if len(parts) >= 4 and parts[2] in DORA_BUCKETS:
        return parts[2]
    return parts[0] if parts else "0"


@lru_cache(maxsize=None)
def _dora_map_cached(inds: tuple) -> tuple:
    from .concepts import _ensure_mahjong_import

    _ensure_mahjong_import()
    from mahjong.utils import build_dora_count_map

    return tuple(sorted((int(k), int(c)) for k, c in
                        build_dora_count_map([int(t) for t in inds]).items()
                        if 0 <= int(k) < 34))


def dora_map(dora_inds) -> dict:
    """``{34-type: dora count}`` from 136-format indicator ids (cached)."""
    return dict(_dora_map_cached(tuple(int(t) for t in (dora_inds or ()))))


@lru_cache(maxsize=None)
def _book(arch: str, dealer: bool, tsumo: bool) -> dict:
    """Cached :func:`belief.classical.yaku_value` (never mutated by callers)."""
    return classical.yaku_value(str(arch), dealer=bool(dealer),
                                tsumo=bool(tsumo))


@lru_cache(maxsize=None)
def marginal_dora_points(han: int | None = None, *, fu: int = _FU,
                         dealer: bool = False, tsumo: bool = False,
                         lo: int = 1, hi: int = 6) -> float:
    """Points one extra han (one dora) is worth.

    ``han`` given: the pointwise increment at that score level.  ``han=None``:
    the **average** increment over the ``lo..hi`` han range, which is the right
    estimator when the level itself is only known in expectation (the book
    average of an archetype is a mean over a han distribution, and the score
    table is a step function -- pricing at one integer han makes a dora worth
    anything from 0 to 3,800 points depending on where the inversion lands).
    """
    if han is not None:
        h = max(1, int(han))
        a = float(score_bundle(h, fu, dealer, tsumo)["total"])
        b = float(score_bundle(min(_MAX_HAN, h + 1), fu, dealer, tsumo)["total"])
        return float(b - a)
    inc = []
    for h in range(max(1, int(lo)), max(2, int(hi))):
        a = float(score_bundle(h, fu, dealer, tsumo)["total"])
        b = float(score_bundle(min(_MAX_HAN, h + 1), fu, dealer,
                               tsumo)["total"])
        inc.append(b - a)
    return float(np.mean(inc)) if inc else 0.0


def _archetype(fam: dict, *, riichi: bool, shanten: int | None) -> str:
    """Book archetype key for :func:`belief.classical.yaku_value`.

    Only near-complete hands get an archetype: at ``shanten >= 3`` the family is
    a plan, not a value, so the population average is used instead.
    """
    if riichi:
        return "riichi"
    if shanten is not None and int(shanten) <= 2:
        suits = fam.get("suits") or []
        if len(suits) <= 1 and (fam.get("has_honors") or len(suits) == 1):
            return "honitsu_open"
        if fam.get("toitoi_material"):
            return "toitoi_open"
        if fam.get("yakuhai_pair"):
            return "yakuhai"
        if fam.get("tanyao"):
            return "tanyao_open"
    return "overall"


def _floating(dmap: dict, hand, extra=()) -> int:
    """Dora / aka tiles that sit in no shape at all (dead weight in hand).

    A dora tile only scores when it is *used* by the winning hand; a tile with
    no pair and no neighbour within two ranks will be discarded, so counting it
    would over-value exactly the case the field report complained about
    ("the dora is a hindrance").  ``extra`` lists the tile types of the aka
    fives held in hand, which are dora as well.
    """
    v = np.asarray(hand, dtype=np.int64)
    seen = set()
    n = 0
    for k, c in dmap.items():
        if not c or not 0 <= int(k) < 34:
            continue
        seen.add(int(k))
        vk = int(v[int(k)])
        if vk <= 0:
            continue
        if int(k) >= 27:                    # an honour needs a pair to be used
            if vk < 2:
                n += vk
            continue
        if vk >= 2:
            continue
        rank, suit = int(k) % 9, int(k) // 9
        near = any(0 <= rank + d < 9 and int(v[suit * 9 + rank + d]) > 0
                   for d in (-2, -1, 1, 2))
        if not near:
            n += vk
    for k in extra:                          # aka fives
        k = int(k)
        if k in seen or not 0 <= k < 27 or int(v[k]) <= 0:
            continue
        if int(v[k]) >= 2:
            continue
        rank, suit = k % 9, k // 9
        near = any(0 <= rank + d < 9 and int(v[suit * 9 + rank + d]) > 0
                   for d in (-2, -1, 1, 2))
        if not near:
            n += int(v[k])
    return int(n)


def _dora_potential(dmap: dict, hand, r34, *, best_han: int = 1,
                    dealer: bool = False, fu: int = _FU) -> dict:
    """Expected value of drawing a second copy of an isolated dora.

    The book treats a single isolated dora as keepable because the second copy
    is strong ("draw a second dora for a dora pair is far stronger than being
    able to make a ryanmen").  ``_floating`` correctly refuses to score a dora
    that is not *used* yet; this helper prices that future use as a discounted
    probability, using the exact score table's next-han increment and the
    public live copies.  It is a projection, never a promise, and it is only
    consumed when the ``dora_value`` overlay is enabled.
    """
    v = np.asarray(hand, dtype=np.int64)
    live = (np.asarray(r34, dtype=np.float64).reshape(-1)
            if r34 is not None else None)
    n_pot = 0.0
    kinds = []
    for k, c in (dmap or {}).items():
        k = int(k)
        if int(c or 0) <= 0 or not 0 <= k < 34:
            continue
        held = int(v[k])
        if held != 1:                    # pairs/triplets are already scored
            continue
        lv = float(live[k]) if live is not None else 2.0
        if lv <= 0.0:
            continue
        # a simple public-copy probability, deliberately conservative
        p_pair = min(0.85, lv / (lv + 3.0))
        n_pot += float(p_pair)
        kinds.append({"tile": k, "live": int(lv),
                      "p_pair": float(p_pair)})
    gain_ron = max(0.0, marginal_dora_points(max(1, int(best_han)),
                                             fu=int(fu), dealer=bool(dealer),
                                             tsumo=False))
    gain_tsu = max(0.0, marginal_dora_points(max(1, int(best_han)),
                                             fu=int(fu), dealer=bool(dealer),
                                             tsumo=True))
    # each isolated dora can add one han; cap the aggregate at one full dora
    weight = min(1.0, n_pot)
    return {
        "dora_potential": float(weight),
        "dora_potential_points": float(weight * gain_ron),
        "dora_potential_points_tsumo": float(weight * gain_tsu),
        "dora_potential_han": float(weight),
        "dora_potential_tiles": kinds,
        "dora_potential_gain_ron": float(gain_ron),
        "dora_potential_gain_tsumo": float(gain_tsu),
    }


def value_potential(snap: dict, view: dict, seat: int, *,
                    shanten: int | None = None, mode: str | None = None,
                    dora_inds=None, hand34=None,
                    value_calibration: dict | None = None,
                    plan_cred: dict | None = None,
                    dora_value: bool = False,
                    turn: int | None = None) -> dict:
    """Projected value of ``seat``'s hand **if it completes**.

    ``shanten`` (optional) lets the caller reuse the shanten it already
    computed; passing ``None`` keeps the archetype at the population average
    (the dora/aka part is always computed).  ``dora_inds`` are 136-format
    indicator ids and default to the snapshot's revealed indicators.

    Returns ``{"dora", "aka", "dora_used", "floating_dora", "yaku_paths",
    "yaku_possible", "archetype", "han", "fu", "value_ron", "value_tsumo",
    "d_value", "closed", "riichi", "dealer", "shanten", "source", "note"}``.
    """
    from .waits import type_to_136

    seat = int(seat)
    if hand34 is None:
        from .concepts import effective_hand

        hand = np.asarray(effective_hand(snap, seat), dtype=np.int64)
    else:
        hand = np.asarray(hand34, dtype=np.int64).reshape(-1)
    closed = not is_open_hand(snap, seat)
    if turn is None:
        try:
            turn = len((snap.get("rivers") or [[]] * 4)[seat])
        except (TypeError, IndexError):
            turn = None
    c37 = (snap.get("concealed_counts37") or [{}] * 4)[seat]
    aka = int(sum(int(c37.get(r, 0)) for r in (34, 35, 36)))
    inds = ([type_to_136(t) for t in snap.get("dora_revealed", [])]
            if dora_inds is None else [int(t) for t in dora_inds])
    dmap = dora_map(inds)
    melds = [(k, tuple(t)) for k, t in
             (snap.get("melds") or [[]] * 4)[seat]]
    fam = hand_families(hand, closed, snap=snap, seat=seat, melds=melds,
                        dora_inds=inds, aka_count=aka,
                        r34=(view or {}).get("r34"))
    riichi = bool((snap.get("riichi_accepted") or [False] * 4)[seat]
                  or (snap.get("riichi_declared") or [False] * 4)[seat]
                  or str(mode) == "riichi")
    meta = snap.get("round_meta") or [0, 0, 0, 0]
    oya = int(meta[3]) if len(meta) > 3 else 0
    bakaze = int(meta[1]) if len(meta) > 1 else 0
    dealer = bool(len(meta) > 3 and int(meta[3]) == seat)
    arch = _archetype(fam, riichi=riichi, shanten=shanten)
    aka_types = [int(k) for k in (4, 13, 22)
                 if int(c37.get({4: 34, 13: 35, 22: 36}[k], 0)) > 0]
    floating = _floating(dmap, hand, aka_types)
    # only dora that the winning hand can *use* scores (a floating dora is
    # dead weight -- that is the "discard the dora" case)
    dora_used = max(0, int(fam.get("dora", 0)) + int(aka) - int(floating))
    # the book average is a mean over a han distribution, so a dora is priced
    # at the average score-table increment, not at one arbitrary integer han
    d_ron = marginal_dora_points(dealer=dealer, tsumo=False)
    d_tsu = marginal_dora_points(dealer=dealer, tsumo=True)
    paths = {k: bool(fam.get(k)) for k in
             ("tanyao", "honitsu", "chinitsu", "toitoi_material",
              "yakuhai_pair", "chiitoi_possible")}
    proj = yaku_potential.value_projection(
        hand, melds, closed=closed, seat=seat, oya=oya, bakaze=bakaze,
        r34=(view or {}).get("r34"), dora_used=dora_used, aka=aka,
        dealer=dealer, shanten=shanten, mode=mode, riichi=riichi,
        cred_override=plan_cred, turn=turn)
    # The plan layer is a *difference* engine.  Anchor the displayed absolute
    # value to the book's population average so the panel's "if it completes"
    # number stays comparable to the measured win payment; the anchor cancels
    # in the zero-mean delta the EV consumes.
    bo = _book("overall", bool(dealer), False)
    bot = _book("overall", bool(dealer), True)
    anchor_ron = (float(bo.get("ron") or 0.0)
                  - float(proj["base_value_ron_yaku"]))
    anchor_tsu = (float(bot.get("tsumo") or 0.0)
                  - float(proj["base_value_tsumo_yaku"]))
    dora_ron = float(proj["value_ron"]) - float(proj["value_ron_yaku"])
    dora_tsu = float(proj["value_tsumo"]) - float(proj["value_tsumo_yaku"])
    pot = _dora_potential(dmap, hand, (view or {}).get("r34"),
                          best_han=int(proj.get("best_han") or 1),
                          dealer=bool(dealer), fu=int(_FU))
    yaku_ron = float(proj["value_ron_yaku"])
    yaku_tsu = float(proj["value_tsumo_yaku"])
    if dora_value:
        yaku_ron += float(pot["dora_potential_points"])
        yaku_tsu += float(pot["dora_potential_points_tsumo"])
    return _apply_value_calibration({
        "dora": int(fam.get("dora", 0)), "aka": int(aka),
        "dora_used": int(dora_used),
        "dora_used_current": int(dora_used),
        "floating_dora": int(floating),
        "dora_potential": float(pot["dora_potential"]),
        "dora_potential_points": float(pot["dora_potential_points"]),
        "dora_potential_points_tsumo": float(
            pot["dora_potential_points_tsumo"]),
        "dora_potential_han": float(pot["dora_potential_han"]),
        "dora_potential_tiles": list(pot["dora_potential_tiles"]),
        "dora_value_applied": bool(dora_value),
        "yaku_paths": paths,
        # a closed hand always has menzen tsumo; a real *path* means the ron is
        # reachable without one (exact legality is ownvalue's job at tenpai)
        "yaku_possible": bool(any(paths.values()) or proj["plans"]
                              or (closed and riichi)),
        "archetype": arch, "han": int(proj["best_han"]), "fu": int(_FU),
        "value_ron": float(yaku_ron + dora_ron + anchor_ron),
        "value_tsumo": float(yaku_tsu + dora_tsu + anchor_tsu),
        "value_ron_yaku": float(yaku_ron),
        "value_tsumo_yaku": float(yaku_tsu),
        "plans": proj["plans"], "best_plan": proj["best_plan"],
        "best_family": proj["best_family"],
        "best_han": int(proj["best_han"]),
        "value_plan": proj.get("value_plan"),
        "value_plan_family": proj.get("value_plan_family"),
        "value_plan_han": int(proj.get("value_plan_han") or 0),
        "value_plan_base_han": int(proj.get("value_plan_base_han") or 0),
        "value_plan_bonus_han": int(proj.get("value_plan_bonus_han") or 0),
        "value_plan_need": int(proj.get("value_plan_need") or 0),
        "value_plan_credibility": float(
            proj.get("value_plan_credibility") or 0.0),
        "value_plan_credibility_raw": float(
            proj.get("value_plan_credibility_raw") or 0.0),
        "value_plan_prior_capped": bool(
            proj.get("value_plan_prior_capped")),
        "plan_prior": proj.get("plan_prior") or {},
        "cred_source": proj.get("cred_source"),
        "yakuhai_cal": bool(proj.get("yakuhai_cal")),
        "expected_yaku_han": float(proj["expected_yaku_han"]),
        "value_class": str(proj["value_class"]),
        # M12.3a realistic/open-yaku fields (additive; legacy value_class and
        # best_* above remain the scan/gate keys)
        "realistic_plan": proj.get("realistic_plan"),
        "realistic_family": proj.get("realistic_family"),
        "realistic_han": int(proj.get("realistic_han") or 0),
        "realistic_need": int(proj.get("realistic_need") or 0),
        "realistic_credibility": float(proj.get("realistic_credibility") or 0.0),
        "realistic_class": proj.get("realistic_class"),
        "realistic_value_ron": float(proj.get("realistic_value_ron") or 0.0),
        "realistic_value_tsumo": float(proj.get("realistic_value_tsumo") or 0.0),
        "realistic_value_ron_yaku": float(
            proj.get("realistic_value_ron_yaku") or 0.0),
        "realistic_value_tsumo_yaku": float(
            proj.get("realistic_value_tsumo_yaku") or 0.0),
        "realistic_yakuman_tail": bool(proj.get("realistic_yakuman_tail")),
        "realistic_plans": proj.get("realistic_plans") or [],
        "open_yaku": proj.get("open_yaku") or {},
        "shanten_scale": float(proj["shanten_scale"]),
        "d_value": float(d_ron), "closed": bool(closed),
        "riichi": bool(riichi), "dealer": bool(dealer),
        "dora_class": dora_bucket(dora_used),
        "shanten": (None if shanten is None else int(shanten)),
        "source": "projection",
        "note": "value if the hand completes: the best credible yaku plan "
                "(exact han, tile distance and public live copies) plus this "
                "hand's dora/aka.  Credibility is a distance proxy, not a win "
                "probability; the EV uses the zero-mean difference across "
                "candidates and prices dora through the measured table.",
    }, value_calibration)


def _apply_value_calibration(out: dict, vcal: dict | None) -> dict:
    """Scale the projection to the measured level of its dora bucket (M8.5).

    ``vcal`` is ``{dora_class: {"factor", "n"}}`` measured by the scan
    (``HazardModel.value_cal``): the realised bare win payment over the
    projection's mean for that bucket.  The factor is clamped to a sane range so
    a thin or anomalous cell cannot silently rewrite the display.
    """
    if not vcal:
        return out
    dc = str(out.get("dora_class")
             or dora_bucket(int(out.get("dora_used") or 0)))
    cell = vcal.get(dc) or {}
    f = float(cell.get("factor") or 0.0)
    if not (0.30 <= f <= 1.50):
        return out
    res = dict(out)
    res["value_ron_projected"] = float(out.get("value_ron") or 0.0)
    res["value_tsumo_projected"] = float(out.get("value_tsumo") or 0.0)
    res["value_ron"] = res["value_ron_projected"] * f
    res["value_tsumo"] = res["value_tsumo_projected"] * f
    res["value_calibration"] = {"bucket": dc, "factor": f,
                                "n": int(cell.get("n") or 0)}
    res["source"] = "projection_calibrated"
    return res
