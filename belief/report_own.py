"""Own-hand discard analysis panel data.

This module is the *data* half of the own-hand report panel.  It turns one
public-prefix position plus the M8.1 hazard model into a plain JSON-ready
structure that the review UI consumes.  Nothing here is a new model: the value
is the exact rules engine
(``ownvalue``), the hazards are the measured/shrunk ``HazardModel`` tables and
the defensive resources are public-fact rules (``defense``).

The block answers, per candidate discard:

* **value** -- the exact ron/tsumo payment distribution ("if the hand wins
  now"), the band, ``P(mangan+)`` and the expected han (``value_detail``);
* **speed** -- ``P(win)``, the tenpai- and win-turn distributions, ukeire and
  the wait-live availability (exact expected wall copies + the documented
  independence approximation for ``P(no live copy)``);
* **safety** -- the candidate tile's deal-in probability against each threat
  with its safety class, ``n``, source and the raw Tenhou reference column; and
  (M8.3) the **per-opponent safety score** block: ``100 x P(no deal-in to that
  opponent for the rest of the round | he is tenpai, we fold)`` with its
  components, ``p_deal_next`` and the round-points ``E[loss]``
  (``belief.safety``);
* **fold resources** -- genbutsu inventory, shared-safe count, second-riichi
  resilience and the fold-policy EV (flagged **counterfactual**: a stated
  policy, not a causal effect);
* **uncertainty** -- ``p_sum``, the support flag and the prior weight, never a
  hidden scalar.

The zero point of the currency is the round-points account of
the own-hand EV model.  The panel never claims a counterfactual
outcome: hazards are human continuation under the observed mode.
"""

from __future__ import annotations

import numpy as np

from . import classical, defense, ev_own
from .report import tile_name

__all__ = ["own_hand_block", "fold_resources", "riichi_dama_compare",
           "placement_band", "placement_order"]


def _f(x):
    """float or ``None`` (never a numpy scalar, never NaN)."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _name(tile: int, is_red: bool = False) -> str:
    k = int(tile)
    base = tile_name(k % 34 if k < 34 else {34: 4, 35: 13, 36: 22}.get(k, k))
    return base + ("r" if is_red else "")


def _threats(snap: dict, observer: int) -> list:
    return [t for t in defense.threats(snap, observer, include_open=False)
            if t["is_threat"]]


def _book_columns(snap: dict, view: dict, observer: int, tile: int,
                  turn: int, *, ctx: dict | None = None) -> dict:
    """Raw Tenhou reference danger for the candidate (max over threats)."""
    from .waits import type_to_136

    dora_inds = [type_to_136(t) for t in snap.get("dora_revealed", [])]
    if ctx is None:
        ctx = defense.safety_context(snap, view, dora_inds=dora_inds)
    worst = None
    worst_cls = None
    per = []
    for th in _threats(snap, observer):
        info = defense.safety_class(snap, view, th["seat"], int(tile),
                                    dora_inds=dora_inds, ctx=ctx)
        ref = classical.reference_danger(int(tile), info["class"], turn,
                                         dora=info["dora"],
                                         dead=info.get("dead_classes"),
                                         honor_kind=info.get("honor_kind"))
        r = _f(ref.get("rate_frac"))
        per.append({"seat": th["seat"], "class": info["class"],
                    "label": (info.get("label") or
                              defense.class_label(info["class"])),
                    "route_note": info.get("route_note"),
                    "book": r, "source": ref.get("source"),
                    "hard_safe": bool(info["hard_safe"])})
        if r is not None and (worst is None or r > worst):
            worst, worst_cls = r, info["class"]
    return {"book_deal_in": worst, "book_class": worst_cls,
            "per_opponent": per}


def fold_resources(snap: dict, view: dict, observer: int, *,
                   ctx: dict | None = None) -> dict:
    """Defensive inventory of the *current* hand (public facts + rules).

    Genbutsu is the only hard-safe class; a 4-visible honour is near-safe, but
    a 4-visible number is not (sequence waits remain).  Suji is a heuristic
    (Tenhou priors, chapter 11.6).  The numbers are the fold capacity
    the EV's fold branch consumes.
    """
    from .waits import effective_hand, type_to_136

    o = int(observer)
    v = effective_hand(snap, o)
    dora_inds = [type_to_136(t) for t in snap.get("dora_revealed", [])]
    inv = defense.safety_inventory(snap, view, o, v, dora_inds=dora_inds,
                                   include_open=False, ctx=ctx)
    cls = classical.betaori_baseline(
        "one_riichi" if inv["n_threats"] <= 1 else "two_riichi")
    return {
        "n_threats": int(inv["n_threats"]),
        "active_threats": list(inv["active_threats"]),
        "fold_capacity": int(inv["fold_capacity"]),
        "suji_capacity": int(inv["suji_capacity"]),
        "shared_genbutsu": int(inv["shared_genbutsu"]),
        "hard_safe_any_future": int(inv["hard_safe_any_future"]),
        "per_threat_counts": inv["per_threat_counts"],
        "hard_safe_tiles": [_name(t["k"]) for t in inv["tiles"]
                            if t["hard_safe_all"]],
        "book_betaori": {
            "available": bool(cls.get("available")),
            "round_balance": cls.get("round_balance"),
            "note": "Tenhou betaori baseline -- a comparator, not a target",
        },
        "chase_rate": float(classical.chase_rate()),
        "note": ("hard safe = genbutsu only; 4-visible honours are near-safe, "
                 "but 4-visible numbers are not (sequence waits remain); suji "
                 "is a heuristic"),
    }


def _placement_score(row: dict | None, objective_used: str,
                     uma: dict | None = None):
    """The objective-specific score of one row (M12.6).

    ``ev`` and ``e_uma`` are never mixed in one number: ``rank_score`` is
    exactly ``E[uma]`` when placement drives the order, ``E[uma] + lambda *
    ev/1000`` only for the explicit blend objective, and the round-point EV
    otherwise.  ``None`` means the row could not be priced under the objective.
    """
    if not row or row.get("ev") is None:
        return None
    if str(objective_used) in ("placement", "blend"):
        p = row.get("placement") or {}
        if not p.get("available"):
            return None
        s = float(p.get("e_uma") or 0.0)
        if str(objective_used) == "blend":
            lam = float((uma or {}).get("blend_lambda", 1.0))
            s += lam * float(row.get("ev") or 0.0) / 1000.0
        return s
    return float(row["ev"])


def placement_band(uma: dict | None = None) -> float:
    """The 25-point EV tie band expressed in the placement score's unit."""
    unit = float((uma or {}).get("unit") or 1000.0)
    return float(ev_own.EV_TIE_EPS) / max(unit, 1.0)


def placement_order(rows: list, band: float | None = None) -> list:
    """Order rows by the placement score, keeping the EV tie-break in a band.

    ``evaluate_discards`` already applies the M12 EV-band tie-break (shape /
    mechanical / riichi key) and stores it as each row's served ``rank``.
    Sorting the placement score naively threw that order away: two EV-tied
    rows could swap on an E[uma] difference of a thousandth.  E[uma] stays
    the primary key; inside a placement tie band (the same 25-point width,
    converted through the uma unit) the EV served order decides.  Rows with
    no served rank (appended riichi action rows) fall back to their EV rank.
    """
    band = float(placement_band() if band is None else band)

    def _score(r):
        s = r.get("rank_score")
        return None if s is None else float(s)

    def _ev_order(r):
        for key in ("ev_order", "rank", "ev_rank"):
            v = r.get(key)
            if v is not None:
                return int(v)
        return 10 ** 9

    ordered = sorted(rows, key=lambda r: (
        _score(r) is None,
        -(_score(r) if _score(r) is not None else 0.0),
        _ev_order(r)))
    out = []
    i = 0
    n = len(ordered)
    while i < n:
        top = _score(ordered[i])
        j = i + 1
        if top is not None:
            while (j < n and _score(ordered[j]) is not None
                   and abs(top - _score(ordered[j])) <= band):
                j += 1
        group = ordered[i:j]
        if len(group) > 1:
            group = sorted(group, key=lambda r: (
                _ev_order(r), int(r.get("ev_rank") or 10 ** 9)))
        out.extend(group)
        i = j
    return out


def _set_placement_pick(rows: list) -> None:
    """Mark the placement pick and keep the EV pick it displaced visible."""
    if not rows:
        return
    pick = next((r for r in rows if r.get("ev_order") == 1), None)
    top = rows[0]
    if pick is not None and pick is not top:
        top["selected_by"] = "placement"
        top["placement_ev_pick"] = {
            "tile": pick.get("tile"), "name": pick.get("name"),
            "is_red": bool(pick.get("is_red"))}


def _first_reach_summary(o: dict, turn: int) -> dict | None:
    """M16 P3: cumulative first-reach (k1..k3) for the DP and the call mix.

    ``ev_discard`` returns ``tenpai_first_turn_pmf`` (the DP's no-call curve),
    ``tenpai_first_turn_pmf_mixed`` (the ``p_call * call_reach`` candidate) and
    ``first_reach_mix`` (whether the mixture is *served*).  Only the first three
    later own discards are reported: they are exactly what the oracle's
    ``first.k{1,2,3}`` and ``ev_ev.decisions.first_reach`` gates score, so the
    panel can show the quantity the M16 P3 arms were measured on.  The mixture
    needs the v9 ``call_reach`` table; ``mix_available`` says whether the loaded
    fit has one (never faked).
    """
    dp = o.get("tenpai_first_turn_pmf_dp") or o.get("tenpai_first_turn_pmf") or {}
    if not dp:
        return None
    mix = o.get("tenpai_first_turn_pmf_mixed") or {}
    info = o.get("first_reach_mix") or {}

    def _cum(pmf):
        got = ev_own.first_reach_by_k(pmf, int(turn), 3)
        return {f"k{k}": _f(got.get(k)) for k in (1, 2, 3)}

    return {"dp": _cum(dp),
            "mixed": (_cum(mix) if mix else None),
            "served": ("mixed" if (info.get("served") and mix) else "dp"),
            "mix_available": bool(info.get("applied")),
            "p_mix": _f(info.get("p_mix")),
            "p_call_dp": _f(info.get("p_call_dp"))}


def _candidate_row(o: dict, snap: dict, view: dict, observer: int, M,
                   turn: int, *, ctx: dict | None = None) -> dict:
    """One ``ev_discard`` result -> one panel row (JSON-ready)."""
    k = int(o["tile"])
    red = bool(o.get("is_red"))
    book = _book_columns(snap, view, observer, k, turn, ctx=ctx)
    shape = o.get("shape_set")
    # M27 Phase 4 (shipped): the *shape summary* (distinct live yakuhai units
    # and the arm's weight for the second one) lives on ``o["shape"]``; the
    # panel row below ships ``shape`` as the wait-shape **label**, so the two
    # numbers must travel under their own keys.
    _sh = o.get("shape")
    _sh = _sh if isinstance(_sh, dict) else {}
    mode = o.get("mode")
    book_win = (ev_own.book_win(
        shape, turn, mode,
        honor=any(int(w) >= 27 for w in (o.get("waits") or [])))
        if o.get("tenpai") and shape and shape != "unknown" else None)
    avail = None
    vd = o.get("value_detail")
    if vd and vd.get("waits"):
        from .report_payload import wait_aggregate
        types = [int(w["tile"]) for w in vd["waits"] if not w.get("dead")]
        if types:
            avail = wait_aggregate(view, M, types, label="wait set")
    safety = []
    for row in (o.get("immediate") or {}).get("per_opponent", []):
        safety.append({"seat": int(row["seat"]), "kind": row["kind"],
                       "class": row["class"],
                       "label": row.get("label"),
                       "route_note": row.get("route_note"),
                       "live_routes": row.get("live_routes"),
                       "dead_routes": row.get("dead_routes"),
                       "p": _f(row["p"]),
                       "q": _f(row.get("q")),
                       "q_raw": _f(row.get("q_raw")),
                       "weight": _f(row.get("weight")),
                       "riichi": bool(row.get("riichi")),
                       "n": int(row.get("n") or 0),
                       "source": row.get("source"),
                       "hard_safe": bool(row.get("hard_safe")),
                       "rule_zero": bool(row.get("rule_zero")),
                       "genbutsu_kind": row.get("genbutsu_kind"),
                       "visible4_kind": row.get("visible4_kind"),
                       "decl": row.get("decl"),
                       "suji_state": row.get("suji_state")})
    sup = o.get("support") or {}
    red_id = {4: 34, 13: 35, 22: 36}.get(int(k), int(k)) if red else int(k)
    return {
        "tile": k, "name": _name(k, red), "is_red": red,
        "display_tile": int(red_id),
        "action": (o.get("action") or
                   ("riichi" if o.get("riichi_action") else "dama")),
        "option_key": o.get("option_key"),
        "mode": mode, "policy": o.get("policy"),
        "riichi_action": bool(o.get("riichi_action")),
        "ev": _f(o.get("ev")),
        "components": o.get("components") or {},
        "p_win": _f(o.get("p_win")), "p_win_ron": _f(o.get("p_win_ron")),
        "p_win_tsumo": _f(o.get("p_win_tsumo")),
        "p_deal_in": _f(o.get("p_deal_in")),
        "p_other_tsumo": _f(o.get("p_other_tsumo")),
        "p_other_ron": _f(o.get("p_other_ron")),
        "p_draw": _f(o.get("p_draw")), "p_call": _f(o.get("p_call")),
        "p_sum": _f(o.get("p_sum")),
        "terminal": o.get("terminal") or {},
        "outcome_delta": o.get("outcome_delta") or {},
        "tenpai": bool(o.get("tenpai")), "shape": shape,
        # M27 Phase 4: distinct live yakuhai units + the shipped second-unit
        # weight (``shape`` above is the wait-shape label, not the summary)
        "yakuhai_units": (int(_sh["yakuhai_units"])
                          if _sh.get("yakuhai_units") is not None else None),
        "second_yakuhai": (float(_sh["second_yakuhai"])
                           if _sh.get("second_yakuhai") is not None else None),
        "ukeire": int(o.get("ukeire") or 0),
        "ukeire_bin": o.get("ukeire_bin"), "live_bin": o.get("live_bin"),
        # M18: the exact acceptance set priced under the unseen pool and the
        # belief live wall, plus the source of the selected live-copy bin.
        "acceptance": o.get("acceptance") or {},
        "acceptance_kind": o.get("acceptance_kind"),
        "p_advance": _f(o.get("p_advance")),
        "p_advance_live": _f(o.get("p_advance_live")),
        "live_bin_unseen": o.get("live_bin_unseen"),
        "live_bin_source": o.get("live_bin_source"),
        "live_acceptance_applied": bool(o.get("live_acceptance_applied")),
        "live_acceptance_ratio": _f(o.get("live_acceptance_ratio")),
        "n_threats": int(o.get("n_threats") or 0), "threat": o.get("threat"),
        "fold_capacity": int(o.get("fold_capacity") or 0),
        "shared_genbutsu": int(o.get("shared_genbutsu") or 0),
        "win_ron_payment": _f(o.get("win_ron_payment")),
        "win_tsumo_payment": _f(o.get("win_tsumo_payment")),
        "value": o.get("value") or {},
        "value_detail": vd,
        "p_ippatsu": float((vd or {}).get("p_ippatsu") or 0.0),
        "immediate": o.get("immediate") or {},
        "safety": safety,
        "book_deal_in": book["book_deal_in"],
        "book_class": book["book_class"],
        "book_per_opponent": book["per_opponent"],
        "book_win": _f(book_win),
        "tenpai_turn_pmf": o.get("tenpai_turn_pmf") or {},
        "win_turn_pmf": o.get("win_turn_pmf") or {},
        "availability": avail,
        "support": {"n_min": int(sup.get("n_min") or 0),
                    "immediate_n_min": int(sup.get("immediate_n_min") or 0),
                    "low_support": bool(sup.get("low_support")),
                    "variant": sup.get("variant"),
                    "fade_n": sup.get("fade_n"),
                    "cell_n": int(sup.get("cell_n") or 0),
                    "cell_source": sup.get("cell_source"),
                    "threat_n": int(sup.get("threat_n") or 0)},
        "families": o.get("families"),
        "waits_defined": bool(o.get("waits_defined")),
        # M12.1/M12.2 tile logic and the EV-tie bookkeeping.  These are
        # additive: the EV, components and probabilities are unchanged.
        "shanten": (None if o.get("shanten") is None
                    else int(o.get("shanten"))),
        "block": o.get("block") or {},
        "block_key_after": o.get("block_key_after"),
        "block_score_after": _f(o.get("block_score_after")),
        "rank": (None if o.get("rank") is None else int(o.get("rank"))),
        "tie_size": int(o.get("tie_size") or 1),
        "tie_rank": (None if o.get("tie_rank") is None
                     else int(o.get("tie_rank"))),
        "mechanical_rank": (None if o.get("mechanical_rank") is None
                            else int(o.get("mechanical_rank"))),
        "selected_by": o.get("selected_by"),
        "develop_cell": o.get("develop_cell") or {},
        "resolution": o.get("resolution") or {},
        "tiebreak": o.get("tiebreak") or {},
        "dora_value": bool(o.get("dora_value")),
        # hand value potential (dora / aka / yaku archetype): a rules
        # projection, with the zero-mean candidate delta the EV applied
        "hand_value": o.get("hand_value") or {},
        # M8.5: the deal-in cost the EV applied (measured when the model has
        # the table) and its provenance
        "loss": _f(o.get("loss")),
        "loss_meta": o.get("loss_meta") or {},
        "stick_cost": _f(o.get("stick_cost")),
        # measured-vs-DP tenpai reach (the early-game optimism cap) + which M16
        # P3 mapping the DP applied (``mode`` / ``applied``) and the reported
        # first-reach curve (the DP's and the call-assisted candidate)
        "tenpai_reach": o.get("tenpai_reach") or {},
        "first_reach": _first_reach_summary(o, turn),
    }


def riichi_dama_compare(snap: dict, view: dict, M, observer: int, model,
                        tile: int, *, red: bool = False,
                        horizon: int = 18, ctx: dict | None = None,
                        p_tenpai=None,
                        plan_probs: dict | None = None,
                        reach_mode: str | None = None,
                        call_mix: bool | None = None) -> dict:
    """Value one discard under a dama declaration vs a riichi declaration.

    Only defined for a closed hand that has not declared riichi yet (you cannot
    un-declare).  The two branches share the hand; the difference is the +1 han
    / ura branch of riichi and the 1000-point stick it pays.  ``ctx`` /
    ``p_tenpai`` are optional shared-context inputs (the M10 call model passes
    them); ``plan_probs`` is accepted for API parity (the value projection is
    already baked into the hand-value callers).  ``reach_mode`` / ``call_mix``
    are the M16 P3 arms (``None`` = the process default).
    """
    o = int(observer)
    if (snap.get("melds") or [[]] * 4)[o]:
        return {"available": False,
                "reason": "open hand: riichi is not available"}
    if bool((snap.get("riichi_accepted") or [False] * 4)[o]
            or (snap.get("riichi_declared") or [False] * 4)[o]):
        return {"available": False, "reason": "already declared riichi"}
    dama = ev_own.ev_discard(snap, view, M, o, tile, model=model,
                             red=red, mode="dama", policy="push",
                             horizon=horizon, ctx=ctx, p_tenpai=p_tenpai,
                             reach_mode=reach_mode, call_mix=call_mix)
    riichi = ev_own.ev_discard(snap, view, M, o, tile, model=model,
                               red=red, mode="riichi", policy="push",
                               horizon=horizon, ctx=ctx, p_tenpai=p_tenpai,
                               reach_mode=reach_mode, call_mix=call_mix)
    d_ev, r_ev = dama.get("ev"), riichi.get("ev")
    return {
        "available": True, "tile": int(tile), "name": _name(tile, red),
        "dama_ev": _f(d_ev), "riichi_ev": _f(r_ev),
        "delta": (_f((r_ev or 0.0) - (d_ev or 0.0))
                  if d_ev is not None and r_ev is not None else None),
        "dama_win_ron": _f(dama.get("win_ron_payment")),
        "riichi_win_ron": _f(riichi.get("win_ron_payment")),
        "dama_p_win": _f(dama.get("p_win")),
        "riichi_p_win": _f(riichi.get("p_win")),
        "dama_p_deal": _f(dama.get("p_deal_in")),
        "riichi_p_deal": _f(riichi.get("p_deal_in")),
        "stick_cost": _f(riichi.get("stick_cost")),
        "advice": ("riichi" if (r_ev or 0.0) > (d_ev or 0.0) else "dama"),
        "note": ("a declaration is a policy choice: riichi adds the ura branch "
                 "and makes a no-yaku hand ron-able, at the price of the "
                 "1000-point stick and a tighter opponent fold"),
    }


def own_hand_block(snap: dict, view: dict, M, observer: int, model, *,
                   mode: str | None = None, compare_modes: bool = True,
                   details: bool = True, top_k: int = 3,
                   safety: bool = True, p_tenpai=None,
                   plan_probs: dict | None = None,
                   placement_model=None, placement_uma=None,
                   objective: str = "auto",
                   force_final: bool = False,
                   last_round_in_game: bool = False,
                   wall_tiebreak: bool = False,
                   dora_value: bool = False,
                   fine_tables: bool = False,
                   kokushi_early: bool = False,
                   reach_mode: str | None = None,
                   call_mix: bool | None = None,
                   live_acceptance: bool | None = None,
                   live_wait_bin: bool | None = None) -> dict:
    """The own-hand discard panel block (see the module docstring).

    ``p_tenpai`` (observer-relative 3-vector, riichi = 1) prices every opponent
    in the *first-cycle* deal-in, i.e. the number the panel shows as
    "deal now".  It is passed through unchanged from the caller (the interface
    takes it from the belief model's concept head); ``None`` keeps the shipped
    riichi-only convention so the M8.x report/eval numbers are unchanged.

    ``reach_mode`` / ``call_mix`` are the M16 P3 arms.  ``None`` keeps the
    process default (``ev_own.EV_REACH_MODE`` / ``EV_FIRST_REACH_CALL_MIX``),
    so a caller that does not pass them is byte-identical to before; the
    interface passes ``"per_step"`` + ``True`` for its candidate switch.

    ``live_acceptance`` / ``live_wait_bin`` are the M18 opt-in arms: price the
    first development step and the tenpai wait bin with the belief matrix's
    hidden-wall composition (``M[:, 3]``) instead of the uniform unseen pool.
    ``None`` keeps the process default (both off).
    """
    if model is None:
        return {"available": False, "reason": "no own-hand EV model"}
    o = int(observer)
    Mv = np.asarray(M, dtype=np.float64)
    turn = len((snap.get("rivers") or [[]] * 4)[o])
    # The MJAI stream emits ``reach`` *before* the declaration discard.  At
    # that review step the decision is the declaration itself, so analyse the
    # pre-declaration state (the hand/rivers are unchanged; only the pending
    # flag, the pending reach event and the effective score are adjusted).
    _pending_reach = bool((snap.get("riichi_declared") or [False] * 4)[o]) \
        and not bool((snap.get("riichi_accepted") or [False] * 4)[o])
    actual_mode = "riichi" if _pending_reach else None
    if _pending_reach:
        from .call_labels import strip_pending_reach
        snap = strip_pending_reach(snap, o)
    from .waits import type_to_136

    base_ctx = defense.safety_context(
        snap, view,
        dora_inds=[type_to_136(t) for t in snap.get("dora_revealed", [])])
    # a forced declaration mode is only meaningful when it is still available:
    # a riichi hand cannot un-declare, an open hand cannot declare
    _riichi_now = bool((snap.get("riichi_accepted") or [False] * 4)[o]
                       or (snap.get("riichi_declared") or [False] * 4)[o])
    _closed = not (snap.get("melds") or [[]] * 4)[o]
    if mode is not None and (_riichi_now or (mode == "riichi" and not _closed)):
        mode = None
    res = ev_own.evaluate_discards(snap, view, Mv, o, model=model, mode=mode,
                                   p_tenpai=p_tenpai,
                                   plan_probs=plan_probs, ctx=base_ctx,
                                   wall_tiebreak=bool(wall_tiebreak),
                                   dora_value=bool(dora_value),
                                   fine_tables=bool(fine_tables),
                                   kokushi_early=bool(kokushi_early),
                                   reach_mode=reach_mode,
                                   call_mix=call_mix,
                                   live_acceptance=live_acceptance,
                                   live_wait_bin=live_wait_bin)
    if not res.get("available"):
        return {"available": False, "total": res.get("total"),
                "reason": res.get("reason", "no discard decision at this "
                                            "position")}
    rows = [_candidate_row(c, snap, view, o, Mv, turn, ctx=base_ctx)
            for c in res.get("options", [])]
    fold = res.get("fold")
    fold_row = (_candidate_row(fold, snap, view, o, Mv, turn, ctx=base_ctx)
                if fold else None)
    if fold_row is not None:
        fold_row["safe_tile"] = fold.get("safe_tile")
        fold_row["counterfactual"] = True

    # ------------------------------------------------------------------ #
    # M12.6: placement for every discard.
    #
    # The context is shared with the declaration / claim lanes, so the panel
    # ranks discards with exactly the round and uma the call model used.  The
    # EV stays round points; ``rank_score`` is the objective that drives the
    # display order (E[uma] under placement, EV otherwise).  ``rank_score``
    # is attached even in points mode so the panel has one column contract.
    # ------------------------------------------------------------------ #
    from . import placement as _placement

    pctx = _placement.placement_context(
        snap, o, placement_model, placement_uma,
        force_final=bool(force_final),
        last_round_in_game=bool(last_round_in_game), objective=objective)
    rank_objective = str(pctx.get("objective_used") or "points")
    placement_active = rank_objective in ("placement", "blend")
    # M14: the push rows carry a true raw-EV rank.  ``rank`` is the served
    # order (EV band + tile logic, or the early book order); the panel keeps
    # the served pick first and sorts the alternatives by raw EV.
    for ev_i, r in enumerate(sorted(
            rows, key=lambda r: (-float(r.get("ev") or 0.0),
                                 int(r.get("rank") or 10 ** 9)))):
        r["ev_rank"] = ev_i + 1
    priced_rows = rows + ([fold_row] if fold_row is not None else [])
    for r in priced_rows:
        r["placement"] = None
        if pctx.get("shown"):
            try:
                r["placement"] = _placement.placement_ev(
                    r, pctx["scores"], pctx["seat"],
                    pctx["fr"].get("meta_used") or pctx["meta"],
                    pctx["model"], uma=pctx["uma"], scope="final")
            except Exception as exc:        # pragma: no cover - defensive
                r["placement"] = {"available": False, "reason": str(exc)}
        r["ev_rank"] = r.get("ev_rank") or r.get("rank")
        r["rank_objective"] = rank_objective
        r["rank_score"] = _placement_score(r, rank_objective, pctx["uma"])
    if placement_active:
        # E[uma] orders the rows; inside a placement tie band the EV served
        # order (the M12 tile-logic tie-break) decides, never raw ev_rank.
        for r in rows:
            r["ev_order"] = r.get("rank")
        rows[:] = placement_order(rows, band=placement_band(pctx.get("uma")))
        for i, r in enumerate(rows):
            r["rank"] = i + 1
        _set_placement_pick(rows)

    # ``evaluate_discards`` already applies the M12 EV-tie / tile-logic order;
    # keep its first row instead of re-sorting by raw EV (which would undo the
    # mechanical tie-break).  Under placement the first row is the E[uma] one.
    best_push = (rows[0] if rows else None)
    best_fold = fold_row
    policy = "push"
    chosen = best_push
    if best_push is not None and best_fold is not None:
        push_s = _placement_score(best_push, rank_objective, pctx["uma"])
        fold_s = _placement_score(best_fold, rank_objective, pctx["uma"])
        if fold_s is not None and push_s is not None and fold_s > push_s:
            policy, chosen = "fold", best_fold
    elif best_fold is not None:
        policy, chosen = "fold", best_fold

    call = None
    try:
        from .call_model import decide_declaration
        call = decide_declaration(snap, view, Mv, o, model, res=res,
                                  ctx=base_ctx, p_tenpai=p_tenpai,
                                  plan_probs=plan_probs,
                                  placement_model=placement_model,
                                  uma=placement_uma, objective=objective,
                                  force_final=bool(force_final),
                                  last_round_in_game=bool(last_round_in_game),
                                  live_acceptance=live_acceptance,
                                  live_wait_bin=live_wait_bin,
                                  return_rows=True)
    except Exception as exc:            # pragma: no cover - defensive
        call = {"available": False, "reason": str(exc)}
    if isinstance(call, dict) and actual_mode:
        call["actual_mode"] = actual_mode
    # ------------------------------------------------------------------ #
    # M19 action rows: one row per (physical tile, action) pair.
    #
    # ``decide_declaration`` already priced every tenpai discard under
    # ``mode="riichi"`` (the ura branch, the no-yaku ron legality and the
    # 1000-point stick).  Appending those rows to the dama rows and ranking
    # them together is what fixes the pending-reach case: the no-yaku 7p had
    # EV 140 as a dama discard but EV 1999 as a riichi declaration, so a
    # dama-only table ranked the human's correct declaration last.
    # ------------------------------------------------------------------ #
    action_rows = 0
    ri_raw = ((call.get("riichi_rows")
               if isinstance(call, dict) else None) or []) \
        if compare_modes else []
    for rr in ri_raw:
        try:
            row = _candidate_row(rr, snap, view, o, Mv, turn, ctx=base_ctx)
        except Exception:               # pragma: no cover - defensive
            continue
        row["action"] = "riichi"
        row["riichi_action"] = True
        row["mode"] = "riichi"
        rows.append(row)
        action_rows += 1
    for r in rows:
        r.setdefault("action", "riichi" if r.get("riichi_action") else "dama")
    if action_rows:
        # Rank the action rows together and put the served action first.
        for ev_i, r in enumerate(sorted(
                rows, key=lambda r: (-float(r.get("ev") or 0.0),
                                     int(r.get("rank") or 10 ** 9)))):
            r["ev_rank"] = ev_i + 1
        for r in rows:
            r["placement"] = None
            if pctx.get("shown"):
                try:
                    r["placement"] = _placement.placement_ev(
                        r, pctx["scores"], pctx["seat"],
                        pctx["fr"].get("meta_used") or pctx["meta"],
                        pctx["model"], uma=pctx["uma"], scope="final")
                except Exception as exc:     # pragma: no cover - defensive
                    r["placement"] = {"available": False, "reason": str(exc)}
            r["ev_rank"] = r.get("ev_rank") or r.get("rank")
            r["rank_objective"] = rank_objective
            r["rank_score"] = _placement_score(r, rank_objective, pctx["uma"])
        if placement_active:
            # the placement objective orders every action row; inside a
            # placement tie band keep the EV rank order (the appended riichi
            # rows carry no served EV-tie rank of their own).
            for r in rows:
                r["ev_order"] = r.get("ev_rank")
            rows[:] = placement_order(rows, band=placement_band(pctx.get("uma")))
        else:
            served = max(rows, key=lambda r: (
                float(r.get("rank_score"))
                if r.get("rank_score") is not None else -1e18))
            rest = [r for r in rows if r is not served]
            rest.sort(key=lambda r: (-(float(r.get("ev"))
                                       if r.get("ev") is not None else -1e18),
                                     int(r.get("ev_rank") or 10 ** 9)))
            rows = [served] + rest
        for i, r in enumerate(rows):
            r["rank"] = i + 1
        if placement_active:
            _set_placement_pick(rows)
        best_push = rows[0]
        policy = "push"
        chosen = best_push
        if best_push is not None and best_fold is not None:
            push_s = _placement_score(best_push, rank_objective, pctx["uma"])
            fold_s = _placement_score(best_fold, rank_objective, pctx["uma"])
            if fold_s is not None and push_s is not None and fold_s > push_s:
                policy, chosen = "fold", best_fold
        elif best_fold is not None:
            policy, chosen = "fold", best_fold
    mode_rows = []
    if call.get("available") and call.get("dama") and call.get("riichi"):
        d, r, c = call["dama"], call["riichi"], call.get("comparison") or {}
        mode_rows = [{
            "available": True, "tile": d["tile"], "name": d["name"],
            "dama_ev": d["ev"], "riichi_ev": r["ev"],
            "delta": c.get("delta_ev"),
            "dama_win_ron": d["win_ron_payment"],
            "riichi_win_ron": r["win_ron_payment"],
            "dama_p_win": d["p_win"], "riichi_p_win": r["p_win"],
            "dama_p_deal": d["p_deal_in"], "riichi_p_deal": r["p_deal_in"],
            "dama_e_uma": (d.get("placement") or {}).get("e_uma"),
            "riichi_e_uma": (r.get("placement") or {}).get("e_uma"),
            "dama_p_rank": (d.get("placement") or {}).get("p_rank"),
            "riichi_p_rank": (r.get("placement") or {}).get("p_rank"),
            "delta_e_uma": c.get("delta_e_uma"),
            "stick_cost": r.get("stick_cost") or 1000.0,
            "advice": (call.get("action") if call.get("action") != "tie"
                       else "tie"),
            "note": ("the same hand under dama and riichi with one shared "
                     "context; the declaration is a policy, not a value"),
        }]
    elif compare_modes and rows:
        # fallback for callers that do not want the full call block
        for r in sorted(rows, key=lambda x: -(x["ev"] or -1e18))[
                :max(1, int(top_k))]:
            cmp = riichi_dama_compare(snap, view, Mv, o, model, r["tile"],
                                      red=r["is_red"], ctx=base_ctx,
                                      p_tenpai=p_tenpai,
                                      plan_probs=plan_probs)
            if cmp.get("available"):
                mode_rows.append(cmp)
    mode_now = rows[0]["mode"] if rows else None

    resources = fold_resources(snap, view, o, ctx=base_ctx)
    safety_block = None
    if safety:
        from .safety import safety_score

        try:
            safety_block = safety_score(snap, view, o, model,
                                        ctx=base_ctx)
        except Exception as exc:            # pragma: no cover - defensive
            safety_block = {"available": False, "reason": str(exc)}
    support = {"variant": getattr(model, "variant", None),
               "n_min": int(getattr(model, "n_min", 0) or 0),
               "fade_n": float(ev_own.EV_DEAL_FADE_N),
               "domain_shift": _f(getattr(model, "shift", None)),
               "low_support": bool(any(r["support"]["low_support"]
                                       for r in rows) if rows else False)}
    # M12.6: one block explains *why* the ranking uses E[uma], and one ranking
    # dict carries the EV objective and the active objective side by side.
    placement_objective = {
        "shown": bool(pctx.get("shown")),
        "applied": bool(pctx.get("applied")),
        "active": bool(placement_active),
        "available": bool(pctx.get("available")),
        "objective": str(pctx.get("objective")),
        "objective_used": rank_objective,
        "final_round": bool(pctx.get("final_round")),
        "final_round_source": pctx.get("final_round_source"),
        "last_round_in_game": bool(pctx.get("last_round_in_game")),
        "review_only": bool(pctx.get("review_only")),
        "forced": bool(pctx.get("forced")),
        "is_dealer": bool(pctx.get("is_dealer")),
        "scores_start": list(pctx.get("scores") or []),
        "uma": pctx.get("uma"),
        "top1": None if best_push is None else {
            "tile": best_push.get("tile"), "name": best_push.get("name"),
            "e_uma": (best_push.get("placement") or {}).get("e_uma"),
            "p_rank": (best_push.get("placement") or {}).get("p_rank"),
            "rank_score": best_push.get("rank_score")},
        "note": ("round EV stays the headline; the placement objective only "
                 "changes the order (E[uma]) and is never mixed into EV"),
    }
    ranking = dict(res.get("ranking") or {})
    ranking["ev_objective"] = ranking.get("objective")
    ranking["rank_objective"] = rank_objective
    ranking["placement_shown"] = bool(pctx.get("shown"))
    ranking["placement_active"] = bool(placement_active)
    ranking["final_round_source"] = pctx.get("final_round_source")
    if best_push is not None:
        ranking["placement_top1"] = placement_objective["top1"]
    return {
        "available": True,
        "turn": int(turn), "mode": mode_now,
        "actual_mode": actual_mode,
        "n_action_rows": int(sum(1 for r in rows
                                 if r.get("action") == "riichi")),
        "rank_objective": rank_objective,
        "riichi_now": bool((snap.get("riichi_accepted") or [False] * 4)[o]
                           or (snap.get("riichi_declared") or [False] * 4)[o]),
        "closed": bool(not (snap.get("melds") or [[]] * 4)[o]),
        "currency": "round points",
        "advice": {
            "policy": policy,
            "objective_used": (call or {}).get("objective_used"),
            "rank_objective": rank_objective,
            "tile": (chosen or {}).get("tile"),
            "name": (chosen or {}).get("name"),
            "ev": (chosen or {}).get("ev"),
            "action": (chosen or {}).get("action"),
            "riichi_action": bool((chosen or {}).get("riichi_action")),
            "rank_score": (chosen or {}).get("rank_score"),
            "push_best": None if best_push is None else {
                "tile": best_push["tile"], "name": best_push["name"],
                "ev": best_push["ev"],
                "rank_score": best_push.get("rank_score")},
            "fold": None if best_fold is None else {
                "tile": best_fold["tile"], "name": best_fold["name"],
                "ev": best_fold["ev"],
                "rank_score": best_fold.get("rank_score")},
            "counterfactual": policy == "fold",
            "note": ("push EV is per candidate discard; the fold EV is a "
                     "stated policy over the safest tile and is flagged "
                     "counterfactual -- all hazards are observational human "
                     "continuation, not causal effects"),
        },
        "mode_compare": {
            "available": bool(mode_rows),
            "rows": mode_rows,
            "reason": (None if mode_rows else
                       ((call or {}).get("reason") or
                        ("open hand" if (snap.get("melds") or [[]] * 4)[o]
                         else "already declared riichi"
                         if bool((snap.get("riichi_accepted")
                                  or [False] * 4)[o]
                                 or (snap.get("riichi_declared")
                                     or [False] * 4)[o])
                         else "no closed-hand declaration decision"))),
        },
        "call": call,
        "placement": (call or {}).get("placement"),
        "placement_objective": placement_objective,
        "ranking": ranking,
        "candidates": rows,
        "fold": fold_row,
        "fold_resources": resources,
        "safety": safety_block,
        "support": support,
        "details": bool(details),
        "notes": [
            "value is exact (rules engine); speed is the measured/shrunk "
            "hazard tables; safety is the candidate tile's own class",
            "the classical reference column is the raw Tenhou prior (not "
            "domain-shifted) -- a baseline, never truth",
            "round points are the headline on ordinary turns; at the last "
            "dealer turn the call model adds placement EV (P(rank) / E[uma])",
            "placement is a conditional empirical model: opponents' deltas "
            "are marginalised and it is not a full game simulator",
            "the dama/riichi comparison shares one context; matched mode "
            "rates are observational, not a causal win-rate lift",
            "hazards are observational: the model does not claim a causal "
            "counterfactual outcome",
        ],
    }
