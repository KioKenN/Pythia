"""Safety score per opponent.

The reviewer question is *"if that opponent reaches tenpai, how safe are we
against him?"*.  This module answers it as a **probability**, not as an
invented point scale:

``q(k, z)``   P(we deal into ``z`` by discarding tile ``k``) while ``z`` is
              tenpai -- the classical danger cell, measured on Majsoul and
              shrunk toward the domain-shifted Tenhou table
              (:meth:`belief.ev_own.HazardModel.deal_rate`; exact ``0`` for
              genbutsu and for a 4-visible honour).  A 4-visible **number** is
              not safe: sequence waits remain, so it is priced from the rank's
              non-suji cell scaled by the measured 4-visible/non-suji ratio
              (4-visible class).  Measured on the v3 20k
              test scan: genbutsu **0.00 %**, suji full 3.43 %, no chance (both
              routes) 2.87 %, no chance half 10.17 %, sotogawa 6.31 %,
              one chance 7.65 %, non-suji 46 12.95 %, non-suji 5 14.42 %
              (riichi slice).

``score_z``   100 x ``S_z`` where ``S_z = P(no deal-in to z for the rest of
              the round | z is tenpai, we fold with the current hand)``::

                  S_z     = prod_{t=1..n_rem} (1 - risk_t)
                  risk_t  = 0                        while a hard-safe tile
                                                     is still held
                          = p_live^(t-1) * q_exposed afterwards
                  q_exposed = min(safest live tile danger, random-tile danger)

              with ``n_rem`` our remaining discards (live wall / 4) and
              ``p_live`` the measured per-cycle probability that the round is
              still running (1 - P(somebody wins or an exhaustive draw)).

Two layers are reported per opponent because they answer different questions:
``p_deal_next`` / ``best_now`` (the danger of the lowest-danger discard *now*,
which is not necessarily safe) and the round-long ``score_z`` / ``p_deal_in``
(what the fold capacity buys over the remaining discards).  ``e_loss``
expresses ``p_deal_in`` in round points.  ``score_used`` is the displayed
score: when no rule-safe tile is held and a riichi exists (or the raw deal-in
is at least 50 %), it is ``min(calibrated, raw)`` so a no-safe position cannot
read ~85.

**Regimes.**  An opponent is ``riichi`` (certain tenpai), ``open`` (calls,
possible tenpai) or ``closed`` (possible tenpai).  The hazard cell is looked up
per regime because the v3 measurements are not a single discount: live honours
are *more* dangerous against called hands (2.60 % vs 1.73 %), while suji
full/half and the non-suji aggregate are lower on the open slice.  A single
"open discount" would still misprice the honour classes and hide the
one-sided-kabe cases.  The regime tables are measured by
the offline safety scan; until a cell has support the score falls back to
the riichi cell with a ``low_support`` flag (the Tenhou book has no open-hand
rows at all).

The model is **observational** (human continuation) and the fold policy is
stated, not optimised: the score is a decision aid, never a causal claim.
"""

from __future__ import annotations

import numpy as np

from . import classical, defense, ev_own
from .prior import NUM_TYPES
from .report import tile_name

__all__ = [
    "SEAT_NAMES", "CLASS_GROUP", "remaining_discards", "hand_danger",
    "opponent_safety", "safety_score", "score_from_components",
]

#: observer-relative seat names (turn order: +1, +2, +3)
SEAT_NAMES = ("shimocha", "toimen", "kamicha")

#: class -> coarse group (display + the calibration cells)
CLASS_GROUP = {
    "genbutsu": "genbutsu", "visible4": "visible4",
    "honor_live": "honour", "honor_1": "honour", "honor_2": "honour",
    "honor_3": "honour",
    "suji_full": "suji", "suji_half": "half_suji",
    "sotogawa": "sotogawa", "one_chance": "one_chance",
    "no_chance": "no_chance", "no_chance_half": "no_chance_half",
    "non_suji_19": "non_suji", "non_suji_28": "non_suji",
    "non_suji_37": "non_suji", "non_suji_46": "non_suji",
    "non_suji_5": "non_suji",
}

#: book average ron value key by regime (honba added separately).  The book has
#: no open-hand *danger* rows, but it does publish average hand values, and
#: that is what ``e_loss`` needs.
_PAY_KEY = {"riichi": "riichi", "open": "overall", "closed": "overall"}


def remaining_discards(snap: dict, *, cap: int = 18) -> int:
    """Our remaining discards: live draws left / 4 (the wall is shared)."""
    live = int(snap.get("live_draws") or 0)
    left = max(0, 70 - live)
    return int(min(int(cap), -(-left // 4)))


def _hand_counts(snap: dict, observer: int, hand=None) -> np.ndarray:
    if hand is not None:
        return np.asarray(hand, dtype=np.int64)
    from .waits import effective_hand
    return np.asarray(effective_hand(snap, int(observer)), dtype=np.int64)


def hand_danger(snap: dict, view: dict, observer: int, model, *,
                turn: int | None = None, hand=None, ctx: dict | None = None,
                dora_inds=None) -> dict:
    """Per-tile measured danger of our hand against every opponent.

    Returns ``{"turn", "n_rem", "hand", "opponents": [{seat, z, name, regime,
    kind, per_tile, q_next, q_worst, wall, safe_copies, ...}]}``.  ``per_tile``
    is sorted safest-first and carries the class, ``q``, the cell's ``n`` and
    ``source``, and a Wilson upper bound when a measured zero is not a rule
    zero (so a lucky 0 is never printed as certainty).
    """
    from .waits import type_to_136

    o = int(observer)
    if dora_inds is None:
        dora_inds = [type_to_136(x) for x in snap.get("dora_revealed", [])]
    if ctx is None:
        ctx = defense.safety_context(snap, view, dora_inds=dora_inds)
    t = int(turn if turn is not None
            else len((snap.get("rivers") or [[]] * 4)[o]))
    hand = _hand_counts(snap, o, hand)
    n_rem = remaining_discards(snap)
    out = []
    for z in range(3):
        seat = (o + z + 1) % 4
        regime = defense.threat_regime(snap, seat)
        rows = []
        for k in range(NUM_TYPES):
            n = int(hand[k])
            if n <= 0:
                continue
            info = defense._classify(ctx, seat, k)
            cell = model.deal_rate(info["class"], k, t, dora=info["dora"],
                                   regime=regime, decl=info.get("decl"))
            q = float(cell["p"])
            q_hi = None
            if int(cell.get("n") or 0) > 0 and q <= 0.0:
                kk = float(cell.get("empirical") or 0.0) * float(cell["n"])
                q_hi = float(classical.wilson_ci(kk, cell["n"])[1])
            rows.append({"tile": int(k), "name": tile_name(k), "copies": n,
                         "class": info["class"],
                         "group": CLASS_GROUP.get(info["class"], "other"),
                         "label": (info.get("label") or
                                   defense.class_label(info["class"])),
                         "suji_state": info.get("suji_state"),
                         "visible4_kind": info.get("visible4_kind"),
                         "decl": info.get("decl"),
                         "route_note": info.get("route_note"),
                         "live_routes": info.get("live_routes"),
                         "dead_routes": info.get("dead_routes"),
                         "q": q, "q_hi": q_hi, "n": int(cell.get("n") or 0),
                         "n_regime": int(cell.get("n_regime") or 0),
                         "source": cell.get("source"),
                         "regime_fallback": bool(cell.get("regime_fallback")),
                         "rule_zero": bool(cell.get("source") == "rule"),
                         "hard_safe": bool(info["hard_safe"]),
                         "dora": bool(info["dora"])})
        rows.sort(key=lambda r: (r["q"], -r["copies"], r["tile"]))
        live = [r for r in rows if r["q"] > 0.0]
        wall = model.wall_danger(view, seat, t, ctx=ctx)
        out.append({
            "seat": int(seat), "z": int(z), "name": SEAT_NAMES[z],
            "regime": regime,
            "kind": ("riichi" if regime == "riichi" else
                     "open" if regime == "open" else "concealed"),
            "per_tile": rows,
            "q_next": (float(live[0]["q"]) if live else 0.0),
            "q_worst": (float(max(r["q"] for r in rows)) if rows else 0.0),
            "wall": wall,
            "safe_copies": int(sum(r["copies"] for r in rows if r["q"] <= 0.0)),
            "rule_safe_copies": int(sum(r["copies"] for r in rows
                                        if r["rule_zero"])),
            "suji_copies": int(sum(r["copies"] for r in rows
                                   if r["group"] == "suji")),
            "n_melds": int(len((snap.get("melds") or [[]] * 4)[seat])),
        })
    return {"turn": t, "n_rem": int(n_rem), "hand": hand.tolist(),
            "opponents": out}


def score_from_components(safe_copies: int, live_q, q_wall: float,
                         n_rem: int, p_live: float) -> dict:
    """The fold-survival product (pure function; used by tests and the panel).

    The first ``safe_copies`` discards cost nothing (genbutsu / 4-visible
    honour); the exposed turns then **spend the held live tiles cheapest
    first** (``live_q``, ascending, with multiplicities) and fall back to the
    danger of a random wall draw (``q_wall``) once the cheap tiles are gone.
    Every risk is discounted by the measured chance that the threat is still
    alive ``t-1`` turns from now.

    ``live_q`` may be a single number (a one-tile proxy) or an ascending list.
    """
    if isinstance(live_q, (int, float)):
        seq = [float(live_q)]
    else:
        seq = sorted(float(x) for x in (live_q or []))
    wall = max(0.0, float(q_wall))
    risks = []
    surv = 1.0
    safe = int(max(0, int(safe_copies)))
    for t in range(1, int(max(0, int(n_rem))) + 1):
        if t <= safe:
            r = 0.0
        else:
            i = t - safe - 1
            base = seq[i] if i < len(seq) else wall
            r = float(p_live) ** (t - 1) * min(max(0.0, base), wall)
        r = float(min(max(r, 0.0), 1.0))
        risks.append(r)
        surv *= (1.0 - r)
    surv = float(max(0.0, min(1.0, surv)))
    return {"survival": surv, "p_deal_in": float(1.0 - surv), "risk": risks,
            "exposed_turns": int(sum(1 for r in risks if r > 0.0))}


def _threat_counts(snap: dict, observer: int) -> tuple:
    """Public threat counts (riichi, open) for the threat-bin key."""
    o = int(observer)
    n_riichi = n_open = 0
    for z in range(3):
        reg = defense.threat_regime(snap, (o + z + 1) % 4)
        n_riichi += int(reg == "riichi")
        n_open += int(reg == "open")
    return n_riichi, n_open


def _pay_regime(snap: dict, regime: str) -> dict:
    """Book average ron value for the regime + 300/honba (an average payment)."""
    meta = snap.get("round_meta")
    try:
        honba = int(meta[4])
    except (TypeError, IndexError, ValueError):
        honba = 0
    key = _PAY_KEY.get(str(regime), "overall")
    v = classical.yaku_value(key, tsumo=False)
    base = float(v.get("value") or 0.0) if v.get("available") else 0.0
    return {"available": bool(v.get("available")), "name": key, "ron": base,
            "honba": honba, "pay": base + 300.0 * honba,
            "note": "book average ron value + 300/honba; not the exact hand "
                    "(the opponent's tiles are hidden)"}


def opponent_safety(snap: dict, view: dict, observer: int, model, *,
                    turn: int | None = None, hand=None, ctx: dict | None = None,
                    dora_inds=None, calibration: dict | None = None) -> dict:
    """The safety-score block: per-opponent survival + its components.

    ``calibration`` is the monotone ``p_deal -> realised rate`` map of
    :func:`fit_safety_calibration` (``None`` disables it, ``"auto"``/omitted
    loads the shipped ``config/m8_safety_calibration.json`` when present).  The
    raw product is always reported alongside the calibrated one.
    """
    if calibration is None:
        calibration = load_calibration()
    d = hand_danger(snap, view, observer, model, turn=turn, hand=hand, ctx=ctx,
                    dora_inds=dora_inds)
    t, n_rem = int(d["turn"]), int(d["n_rem"])
    n_riichi, n_open = _threat_counts(snap, observer)
    tb = ev_own.threat_bin(n_riichi, n_open)
    life = model.threat_life(tb, ev_own.turn_bin(t))
    n_min = int(getattr(model, "n_min", 50) or 50)
    rows = []
    for z in d["opponents"]:
        live = [float(r["q"]) for r in z["per_tile"] if r["q"] > 0.0
                for _ in range(int(r["copies"]))]
        q_exp = min(float(z["q_next"] or 0.0), float(z["wall"]["q"]))
        sc = score_from_components(z["safe_copies"], live,
                                   float(z["wall"]["q"]), n_rem,
                                   float(life["p_live"]))
        p_raw = float(sc["p_deal_in"])
        n_safe = int(z["safe_copies"])
        p_cal = float(apply_safety_calibration(
            p_raw, calibration, safe_copies=n_safe, n_riichi=n_riichi))
        pay = _pay_regime(snap, z["regime"])
        thin = [r for r in z["per_tile"] if r["q"] > 0.0 and r["n"] < n_min]
        raw_score = float(100.0 * (1.0 - p_raw))
        cal_score = float(100.0 * (1.0 - p_cal))
        no_safe = n_safe <= 0
        guard = bool(no_safe and (n_riichi >= 1 or p_raw >= 0.5))
        score_used = min(cal_score, raw_score) if guard else cal_score
        grade = ("no_safe_tiles" if no_safe else
                 "danger" if p_raw > 0.5 else
                 "safe" if n_safe >= n_rem else "thin")
        rows.append({
            "seat": z["seat"], "z": z["z"], "name": z["name"],
            "regime": z["regime"], "kind": z["kind"], "n_melds": z["n_melds"],
            "tenpai_evidence": ("certain (riichi)" if z["regime"] == "riichi"
                                else "possible (calls)" if z["regime"] == "open"
                                else "possible (concealed)"),
            "score": cal_score,
            "raw_score": raw_score,
            "calibrated_score": cal_score,
            "score_used": float(score_used),
            "score_source": ("raw_no_safe_tiles" if guard else
                             "calibrated" if calibration else "raw"),
            "safety_grade": grade,
            "no_safe_tiles": bool(no_safe),
            "warning": ("no rule-safe tile in hand; every remaining discard "
                        "can deal in" if no_safe else None),
            "p_deal_in": p_cal,
            "p_deal_in_raw": p_raw,
            "calibrated": bool(calibration),
            "p_deal_next": float(z["q_next"]),
            "p_deal_worst": float(z["q_worst"]),
            "best_now": ({"tile": z["per_tile"][0]["tile"],
                          "name": z["per_tile"][0]["name"],
                          "class": z["per_tile"][0]["class"],
                          "label": z["per_tile"][0].get("label"),
                          "route_note": z["per_tile"][0].get("route_note"),
                          "q": z["per_tile"][0]["q"]} if z["per_tile"] else None),
            "worst_now": ({"tile": z["per_tile"][-1]["tile"],
                           "name": z["per_tile"][-1]["name"],
                           "class": z["per_tile"][-1]["class"],
                           "label": z["per_tile"][-1].get("label"),
                           "route_note": z["per_tile"][-1].get("route_note"),
                           "q": z["per_tile"][-1]["q"]}
                          if z["per_tile"] else None),
            "safe_copies": n_safe,
            "rule_safe_copies": int(z["rule_safe_copies"]),
            "suji_copies": int(z["suji_copies"]),
            "safe_tiles": [r["name"] for r in z["per_tile"] if r["rule_zero"]],
            "rule_safe_tiles": [r["name"] for r in z["per_tile"]
                                if r["rule_zero"]],
            "lowest_danger_tiles": [r["name"] for r in z["per_tile"][:3]],
            "n_riichi": int(n_riichi), "n_open": int(n_open),
            "q_exposed": float(q_exp), "q_wall": float(z["wall"]["q"]),
            "n_rem": n_rem,
            "horizon": {"p_live": float(life["p_live"]),
                        "p_end": float(life["p_end"]), "n": int(life["n"]),
                        "threat_bin": tb,
                        "exposed_turns": int(sc["exposed_turns"])},
            "e_loss": (float(p_cal * pay["pay"])
                       if pay["available"] else None),
            "pay": pay, "per_tile": z["per_tile"],
            "support": {"low_support": bool(thin or z["regime"] != "riichi"),
                        "thin_cells": int(len(thin)), "n_min": n_min,
                        "variant": getattr(model, "variant", None),
                        "regime_measured": z["regime"] == "riichi",
                        "inventory_calibration": bool(
                            calibration and calibration.get("kind") ==
                            "isotonic_inventory")},
        })
    rows.sort(key=lambda r: r["z"])
    return {"turn": t, "n_rem": n_rem, "opponents": rows,
            "n_riichi": int(n_riichi), "n_open": int(n_open),
            "no_safe_tiles": bool(any(r["no_safe_tiles"] for r in rows))}


def safety_score(snap: dict, view: dict, observer: int, model, **kw) -> dict:
    """The report-facing block: three opponents, unrounded and JSON-ready."""
    if model is None:
        return {"available": False, "reason": "no hazard model"}
    from .waits import effective_hand

    o = int(observer)
    hand = kw.pop("hand", None)
    if hand is None:
        hand = effective_hand(snap, o)
    total = int(np.asarray(hand).sum())
    if total not in (13, 14):
        return {"available": False,
                "reason": f"no own-hand state ({total} tiles)"}
    b = opponent_safety(snap, view, o, model, hand=hand, **kw)
    rows = b["opponents"]
    worst = max(rows, key=lambda r: r["p_deal_in"]) if rows else None
    best = min(rows, key=lambda r: r["p_deal_in"]) if rows else None
    return {
        "available": True, "turn": b["turn"], "n_rem": b["n_rem"],
        "currency": "probability (round-long, fold policy stated)",
        "opponents": rows,
        "n_riichi": int(b.get("n_riichi") or 0),
        "n_open": int(b.get("n_open") or 0),
        "no_safe_tiles": bool(b.get("no_safe_tiles")),
        "summary": {"worst": (worst or {}).get("name"),
                    "worst_p_deal_in": (worst or {}).get("p_deal_in"),
                    "worst_score_used": (worst or {}).get("score_used"),
                    "safest": (best or {}).get("name"),
                    "safest_p_deal_in": (best or {}).get("p_deal_in"),
                    "safest_score_used": (best or {}).get("score_used")},
        "support": {"variant": getattr(model, "variant", None),
                    "n_min": int(getattr(model, "n_min", 0) or 0),
                    "calibrated": bool(any(r.get("calibrated") for r in rows)),
                    "inventory_calibration": bool(any(
                        (r.get("support") or {}).get("inventory_calibration")
                        for r in rows)),
                    "low_support": bool(any(r["support"]["low_support"]
                                            for r in rows))},
        "notes": [
            "score_used is the displayed score; score / calibrated_score is "
            "the calibrated survival, raw_score is 100 x the uncalibrated "
            "survival product.  When there is no rule-safe tile and either a "
            "riichi exists or the raw deal-in is >= 50 %, score_used = "
            "min(calibrated, raw) and the source is raw_no_safe_tiles",
            "q is the measured per-class danger cell; genbutsu and 4-visible "
            "honours are exact rule zeros.  A 4-visible *number* is not safe: "
            "it can still be ronned by a sequence wait, so its danger is "
            "priced from the rank's non-suji cell (measured ratio), not as a "
            "near-safe class",
            "suji is a heuristic and is NOT safe against called hands; a "
            "4-visible number that is also suji keeps the suji class and is "
            "reported as such",
            "the horizon discount p_live is the measured per-cycle chance the "
            "round is still running",
            "hazards are observational human continuation under a stated fold "
            "policy, not a causal counterfactual",
        ],
    }


def apply_safety_calibration(p, spec: dict | None, *,
                             safe_copies: int | None = None,
                             n_riichi: int | None = None):
    """Apply the monotone safety map to a probability (scalar or array).

    ``spec`` may be a plain isotonic map (the M8.3 format) or an
    ``isotonic_inventory`` map with a ``global`` map and per-inventory ``bins``
    keyed ``safe_bin|n_riichi_bin``.  An exact zero is a **rule fact** (every
    remaining turn is covered by a genbutsu tile); the map's first knot is
    fitted on the safest *measured* bin, so it must not turn a rule zero into a
    positive rate.
    """
    if spec and spec.get("kind") == "isotonic_inventory":
        sub = spec.get("global")
        if safe_copies is not None and n_riichi is not None:
            key = f"{min(2, int(safe_copies))}|{min(2, int(n_riichi))}"
            sub = (spec.get("bins") or {}).get(key) or sub
        spec = sub
    if not spec or spec.get("kind") in (None, "identity"):
        return p
    from .calibration import apply_calibration

    scalar = np.isscalar(p)
    arr = np.atleast_1d(np.asarray(p, dtype=np.float64))
    out = apply_calibration(arr, spec)
    out = np.where(arr <= 0.0, 0.0, out)
    out = np.clip(out, 0.0, 1.0)
    return float(out[0]) if scalar else out


_CAL_CACHE: dict = {}


def load_calibration(path: str | None = None) -> dict | None:
    """Load (and cache) the shipped safety calibration map, if any.

    M12.5 prefers ``config/m12_safety_calibration.json`` (global + inventory
    bins) and falls back to the M8.3 ``m8_safety_calibration.json``.
    """
    import json
    from pathlib import Path

    base = Path(__file__).resolve().parent / "config"
    if path:
        p = Path(path)
    else:
        p = base / "m12_safety_calibration.json"
        if not p.exists():
            p = base / "m8_safety_calibration.json"
    key = str(p)
    if key in _CAL_CACHE:
        return _CAL_CACHE[key]
    spec = None
    if p.exists():
        try:
            with open(p) as f:
                spec = json.load(f)
        except Exception:                   # pragma: no cover - defensive
            spec = None
    _CAL_CACHE[key] = spec
    return spec
