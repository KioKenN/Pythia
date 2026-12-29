"""interpretable declaration call model (riichi / dama / break tenpai).

The model is a thin **decision layer** over the existing M8/M9 machinery:

* the exact own-hand value (``ownvalue``) and the measured continuation
  hazards (``HazardModel``) are already in ``ev_own.ev_discard``;
* this module prices the *same hand* under **dama** and **riichi** with one
  shared context (``p_tenpai``, ``plan_probs``, ``ctx``, hand value), so the
  two numbers reconcile with the panel's main EV;
* it adds the **break-tenpai** branch when the pre-discard 14-tile hand has a
  tenpai-keeping discard but the chosen discard does not;
* it returns a component decomposition (value / win-rate / deal-in / stick)
  and a short, human-readable reason list.

The headline objective is **round points** on ordinary turns.  ``objective="auto"``
serves **placement EV at the game's final round for every seat** (M10.5) when a
placement model is loaded and applied, and round points otherwise;
``objective="placement"`` forces placement (with a fallback note) and
``force_final`` is the interface what-if that prices a non-final round as if it
were the final one.

Usage::

    from belief.call_model import decide_declaration
    out = decide_declaration(snap, view, M, observer, hazard_model,
                             p_tenpai=p_tenpai, plan_probs=plan_probs)
"""

from __future__ import annotations

from . import call_labels, ev_own, placement
from .report import tile_name

__all__ = ["decide_declaration", "compare_branches", "branch_summary"]


def _name(tile: int, is_red: bool = False) -> str:
    k = int(tile)
    base = tile_name(k % 34 if k < 34 else {34: 4, 35: 13, 36: 22}.get(k, k))
    return base + ("r" if is_red else "")


def _ev(r):
    try:
        return float(r.get("ev"))
    except (TypeError, ValueError):
        return None


def branch_summary(r: dict | None) -> dict | None:
    """Compact, JSON-safe view of one ``ev_discard`` branch."""
    if not r:
        return None
    out = {
        "tile": int(r.get("tile")),
        "name": _name(int(r.get("tile")), bool(r.get("is_red"))),
        "is_red": bool(r.get("is_red")),
        "mode": r.get("mode"), "policy": r.get("policy"),
        "riichi_action": bool(r.get("riichi_action")),
        "ev": _ev(r), "components": r.get("components") or {},
        "p_win": r.get("p_win"), "p_win_ron": r.get("p_win_ron"),
        "p_win_tsumo": r.get("p_win_tsumo"),
        "p_deal_in": r.get("p_deal_in"),
        "p_other_tsumo": r.get("p_other_tsumo"),
        "p_other_ron": r.get("p_other_ron"),
        "p_draw": r.get("p_draw"), "p_call": r.get("p_call"),
        "p_sum": r.get("p_sum"),
        "terminal": r.get("terminal") or {},
        "outcome_delta": r.get("outcome_delta") or {},
        "win_ron_payment": r.get("win_ron_payment"),
        "win_tsumo_payment": r.get("win_tsumo_payment"),
        # M10.4 rule legality: a gated leg is zero for the whole episode
        "furiten": bool(r.get("furiten")),
        "ron_gated": bool(r.get("ron_gated")),
        "tsumo_gated": bool(r.get("tsumo_gated")),
        "hazard_legality": r.get("hazard_legality"),
        "tenpai_cell": r.get("tenpai_cell") or {},
        "loss": r.get("loss"), "stick_cost": r.get("stick_cost"),
        "draw_payment_tenpai": r.get("draw_payment_tenpai"),
        "draw_payment_noten": r.get("draw_payment_noten"),
        "tenpai": bool(r.get("tenpai")), "shape": r.get("shape_set"),
        "live_bin": r.get("live_bin"), "ukeire": r.get("ukeire"),
        "ukeire_bin": r.get("ukeire_bin"),
        "hand_value": r.get("hand_value") or {},
        "value_detail": r.get("value_detail"),
        "support": r.get("support") or {},
    }
    return out


def compare_branches(dama: dict | None, riichi: dict | None) -> dict:
    """Exact component decomposition of ``riichi.ev - dama.ev``.

    The branch ``components`` ({win, deal, other_tsumo, draw, stick}) sum to
    ``ev`` by construction (``ev_own.ev_discard``).  The win component is
    split into a **win-rate effect** (the extra/fewer wins valued at the dama
    average win) and a **value effect** (the riichi value on the wins); the
    remaining components are reported directly.  ``residual`` should be ~0.
    """
    if not dama or not riichi:
        return {"available": False}
    de, re = _ev(dama), _ev(riichi)
    if de is None or re is None:
        return {"available": False}
    cd = dama.get("components") or {}
    cr = riichi.get("components") or {}
    keys = ("win", "deal", "other_tsumo", "draw", "stick")
    delta_c = {k: float(cr.get(k, 0.0)) - float(cd.get(k, 0.0))
               for k in keys}
    p_d = float(dama.get("p_win") or 0.0)
    p_r = float(riichi.get("p_win") or 0.0)
    v_d = (float(cd.get("win", 0.0)) / p_d) if p_d > 1e-12 else 0.0
    v_r = (float(cr.get("win", 0.0)) / p_r) if p_r > 1e-12 else 0.0
    winrate_effect = (p_r - p_d) * v_d
    value_effect = p_r * (v_r - v_d)
    residual = (re - de) - (delta_c["win"] + delta_c["deal"]
                            + delta_c["other_tsumo"] + delta_c["draw"]
                            + delta_c["stick"])
    return {
        "available": True,
        "dama_ev": de, "riichi_ev": re, "delta_ev": re - de,
        "delta_p_win": p_r - p_d,
        "delta_p_win_ron": float(riichi.get("p_win_ron") or 0.0)
        - float(dama.get("p_win_ron") or 0.0),
        "delta_p_win_tsumo": float(riichi.get("p_win_tsumo") or 0.0)
        - float(dama.get("p_win_tsumo") or 0.0),
        "delta_p_deal": float(riichi.get("p_deal_in") or 0.0)
        - float(dama.get("p_deal_in") or 0.0),
        "delta_value_ron": (float(riichi.get("win_ron_payment") or 0.0)
                            - float(dama.get("win_ron_payment") or 0.0)),
        "delta_value_tsumo": (float(riichi.get("win_tsumo_payment") or 0.0)
                              - float(dama.get("win_tsumo_payment") or 0.0)),
        "stick": float(delta_c["stick"]),
        "win_component": float(delta_c["win"]),
        "deal_component": float(delta_c["deal"]),
        "draw_component": float(delta_c["draw"]),
        "other_component": float(delta_c["other_tsumo"]),
        "winrate_effect": float(winrate_effect),
        "value_effect": float(value_effect),
        "residual": float(residual),
        "components_ok": bool(abs(residual) <= 1e-6),
        "component_sum_ok": bool(
            abs((re - de) - sum(delta_c.values())) <= 1e-6),
    }


def _break_reason(dama_row: dict | None, break_row: dict | None,
                  n_threats: int) -> str | None:
    if not break_row:
        return None
    if (break_row.get("policy") == "fold"
            or break_row.get("counterfactual")
            or break_row.get("safe_tile") is not None):
        return "safety"
    st = (dama_row or {}).get("structure") or {}
    if st.get("furiten"):
        return "furiten / dead wait"
    return "value / speed"


def decide_declaration(snap: dict, view: dict, M, observer: int, model, *,
                       res: dict | None = None, ctx: dict | None = None,
                       p_tenpai=None, plan_probs: dict | None = None,
                       objective: str = "auto", uma=None,
                       placement_model=None, game_mode: str | None = None,
                       force_final: bool = False,
                       last_round_in_game: bool = False,
                       horizon: int = 18, tie_margin: float = 1.0,
                       uma_tie_margin: float = 0.05,
                       live_acceptance: bool | None = None,
                       live_wait_bin: bool | None = None,
                       return_rows: bool = False) -> dict:
    """Price riichi / dama / break-tenpai for one pre-discard decision.

    ``res`` may be an already-computed ``ev_own.evaluate_discards`` result (the
    report/interface path), so the dama branch is not recomputed.  The riichi
    branch reuses the same ``ctx`` / ``p_tenpai`` / ``plan_probs`` / hand value;
    only the mode and the declaration rules differ.

    ``objective="auto"`` (default) uses **placement EV at the game's final
    round for every seat** (M10.5) when a placement model is loaded and
    applied, and **round points** otherwise.  ``"points"`` forces round EV,
    ``"placement"`` forces placement (with a fallback note), ``"blend"`` uses
    ``E[uma] + lambda * EV/1000``.

    ``force_final`` is the interface what-if: it prices a non-final round as if
    it were the final scheduled round (useful when a player is close to
    busting and the game may end early).  ``last_round_in_game`` is the
    review-only actual last round of a game (``source="last_in_game"``).

    ``return_rows`` (M19) adds the raw ``ev_discard(mode="riichi")`` rows to
    the result under ``riichi_rows`` so the panel can build one action row per
    (physical tile, riichi/dama) pair without recomputing the riichi branch.
    The default keeps the payload JSON-safe for every other caller.
    """
    o = int(observer)
    if model is None:
        return {"available": False, "reason": "no own-hand EV model"}
    # A closed kan keeps the hand closed for riichi / yaku.  ``not melds``
    # would reject every ankan hand here (the book's kan riichi cases).
    from .waits import is_closed_hand

    closed = is_closed_hand(snap, o)
    riichi_now = bool((snap.get("riichi_accepted") or [False] * 4)[o]
                      or (snap.get("riichi_declared") or [False] * 4)[o])
    meta = list(snap.get("round_meta") or [0, 0, 0, 0, 0, 0, 0, 0])
    rctx = snap.get("round_context") or {}
    gmode = str(game_mode or rctx.get("game_mode")
                or (uma or {}).get("game_mode")
                or call_labels.DEFAULT_GAME_MODE)
    ld = call_labels.last_dealer_state(meta, o, game_mode=gmode)
    pctx = placement.placement_context(
        snap, o, placement_model, uma, force_final=bool(force_final),
        last_round_in_game=bool(last_round_in_game), game_mode=gmode,
        objective=objective)
    fr = pctx["fr"]
    meta_used = fr.get("meta_used") or meta
    scores = list(pctx["scores"])
    uma_cfg = dict(pctx["uma"])
    riichi_affordable = bool(len(scores) > o and int(scores[o]) >= 1000)
    pm_applied = bool(pctx.get("available")
                      and getattr(placement_model, "applied", True))
    # M10.5: show the estimate at the final round even when the model is
    # opt-in (diagnostic), but only let it drive the action when applied.
    placement_shown = bool(pctx.get("shown"))
    placement_active = bool(pm_applied and fr["active"]
                            and str(objective or "auto").lower()
                            in ("auto", "placement", "blend"))
    rank_objective = str(pctx.get("objective_used") or "points")

    def _pm_unavailable_reason():
        if placement_model is None:
            return "no placement model loaded"
        if not getattr(placement_model, "available", lambda: True)():
            return "placement model is disabled"
        if not getattr(placement_model, "applied", True):
            return "placement model is fitted but not applied (gate/opt-in)"
        if not fr["active"]:
            return "not the final round"
        return None

    def _place(b):
        if not b or not placement_shown:
            return None
        try:
            return placement.placement_ev(b, scores, o, meta_used,
                                          placement_model, uma=uma_cfg,
                                          scope="final")
        except Exception as exc:            # pragma: no cover - defensive
            return {"available": False, "reason": str(exc)}

    lam = float(uma_cfg.get("blend_lambda", 1.0))

    def _row_score(r):
        """The M12.6 rank score: E[uma] under placement, EV otherwise."""
        ev = _ev(r)
        if ev is None:
            return None
        if rank_objective in ("placement", "blend"):
            p = r.get("placement")
            if p is None:
                p = r["placement"] = _place(r)
            if p and p.get("available"):
                s = float(p.get("e_uma") or 0.0)
                if rank_objective == "blend":
                    s += lam * ev / 1000.0
                return s
            return None
        return ev

    placement_block = {
        "available": bool(pctx.get("available")), "shown": placement_shown,
        "active": placement_active, "applied": bool(pctx.get("applied")),
        "final_round": bool(fr.get("active")),
        "is_dealer": bool(fr.get("is_dealer")),
        "forced": bool(force_final),
        "source": fr.get("source"),
        "final_round_source": pctx.get("final_round_source"),
        "last_round_in_game": bool(pctx.get("last_round_in_game")),
        "review_only": bool(pctx.get("review_only")),
        "game_mode": gmode, "uma": uma_cfg,
        "objective_used": rank_objective,
        "reason": _pm_unavailable_reason(),
    }

    if not closed:
        return {"available": False,
                "reason": "open hand: no riichi declaration decision",
                "closed": False, "riichi_now": bool(riichi_now),
                "turn": len((snap.get("rivers") or [[]] * 4)[o]),
                "rank_objective": rank_objective,
                "placement": {**placement_block, "available": False,
                              "reason": _pm_unavailable_reason()
                              or "no declaration decision",
                              "last_dealer": bool(ld["active"])}}
    if riichi_now:
        return {"available": False,
                "reason": "already declared riichi: no declaration decision",
                "closed": True, "riichi_now": True,
                "turn": len((snap.get("rivers") or [[]] * 4)[o]),
                "rank_objective": rank_objective,
                "placement": {**placement_block, "available": False,
                              "reason": _pm_unavailable_reason()
                              or "no declaration decision",
                              "last_dealer": bool(ld["active"])}}
    if res is None:
        res = ev_own.evaluate_discards(
            snap, view, M, o, model=model, p_tenpai=p_tenpai,
            plan_probs=plan_probs, ctx=ctx)
    if not res.get("available"):
        return {"available": False, "reason": res.get("reason",
                                                       "no discard decision"),
                "total": res.get("total")}
    opts = res.get("options") or []
    if not opts:
        return {"available": False, "reason": "no discard options"}
    any_tp = any(bool(r.get("tenpai")) for r in opts)
    if not any_tp:
        return {"available": False,
                "reason": "no discard leaves a tenpai hand: no declaration "
                          "decision (the break branch is a discard choice, "
                          "not a call)",
                "turn": len((snap.get("rivers") or [[]] * 4)[o]),
                "candidates": [branch_summary(r) for r in opts]}

    tenpai_rows = [r for r in opts if r.get("tenpai")]
    break_rows = [r for r in opts if not r.get("tenpai")]
    fold = res.get("fold")
    if fold is not None and not fold.get("tenpai") \
            and _ev(fold) is not None:
        break_rows = break_rows + [fold]

    def _best(rows):
        """Best candidate under the active objective (M12.6).

        Rows are the raw ``evaluate_discards`` options; under placement the
        same E[uma] score the report ranks discards with selects the branch,
        so a tile discarded for placement is the tile the declaration is
        priced on.  ``rank_score`` is cached on the row.
        """
        rows = [r for r in rows if _ev(r) is not None]
        if not rows:
            return None
        for r in rows:
            if "rank_score" not in r or r.get("rank_score") is None:
                r["rank_score"] = _row_score(r)
                r["rank_objective"] = rank_objective
        usable = [r for r in rows if r.get("rank_score") is not None]
        if not usable:
            usable = rows
            return max(usable, key=lambda r: _ev(r))
        return max(usable, key=lambda r: float(r["rank_score"]))

    dama_row = _best(tenpai_rows)
    break_row = _best(break_rows)
    ri_rows = []
    if closed and not riichi_now and riichi_affordable:
        for r in tenpai_rows:
            try:
                rr = ev_own.ev_discard(
                    snap, view, M, o, int(r["tile"]),
                    red=bool(r.get("is_red")), model=model, mode="riichi",
                    policy="push", horizon=horizon,
                    structure=r.get("structure"), ctx=ctx,
                    p_tenpai=p_tenpai,
                    hand_value=r.get("hand_value"),
                    value_delta=(r.get("hand_value") or {}).get(
                        "yaku_delta_points"),
                    live_acceptance=live_acceptance,
                    live_wait_bin=live_wait_bin)
                ri_rows.append(rr)
            except Exception:
                continue
    riichi_row = _best(ri_rows)

    dama = branch_summary(dama_row)
    riichi = branch_summary(riichi_row)
    brk = branch_summary(break_row)
    comp = compare_branches(dama, riichi)

    # --- M10.2/M10.5 placement EV -------------------------------------- #
    p_dama, p_riichi, p_brk = _place(dama), _place(riichi), _place(brk)
    for b, p in ((dama, p_dama), (riichi, p_riichi), (brk, p_brk)):
        if b is not None and p is not None:
            b["placement"] = p
    for b in (dama, riichi, brk):
        if b is not None:
            b["rank_objective"] = rank_objective
            b["rank_score"] = (_row_score(b) if rank_objective
                               in ("placement", "blend")
                               else b.get("ev"))
    pcomp = {"available": False}
    if (p_dama and p_riichi and p_dama.get("available")
            and p_riichi.get("available")):
        pcomp = {
            "available": True,
            "dama_e_uma": p_dama["e_uma"],
            "riichi_e_uma": p_riichi["e_uma"],
            "delta_e_uma": p_riichi["e_uma"] - p_dama["e_uma"],
            "delta_p_rank": [a - b for a, b in zip(p_riichi["p_rank"],
                                                   p_dama["p_rank"])],
            "components_ok": True,
        }
        comp["delta_e_uma"] = pcomp["delta_e_uma"]
        comp["delta_p_rank"] = pcomp["delta_p_rank"]
    obj = str(objective or "auto").lower()
    objective_used = rank_objective
    items = [(n, b, p) for n, b, p in (("dama", dama, p_dama),
                                       ("riichi", riichi, p_riichi),
                                       ("break_tenpai", brk, p_brk))
             if b and b.get("ev") is not None]
    if objective_used in ("placement", "blend"):
        usable = [x for x in items if x[2] and x[2].get("available")]
        if not usable:
            objective_used = "points"
            rank_objective = "points"
            placement_active = False
            placement_block["active"] = False
    cands = []
    for name, b, p in items:
        if objective_used in ("placement", "blend"):
            if not (p and p.get("available")):
                continue
            score = float(p["e_uma"])
            if objective_used == "blend":
                score += lam * float(b["ev"]) / 1000.0
        else:
            score = float(b["ev"])
        b["rank_objective"] = objective_used
        b["rank_score"] = float(score)
        cands.append((name, b, p, float(score)))
    cands.sort(key=lambda x: (-x[3], -float(x[1].get("ev") or 0.0)))
    action = None
    candidate = None
    margin = None
    placement_margin = None
    tie = False
    if cands:
        action = cands[0][0]
        candidate = {"tile": cands[0][1]["tile"],
                     "name": cands[0][1]["name"],
                     "is_red": cands[0][1]["is_red"]}
        if len(cands) > 1:
            margin = float(cands[0][1]["ev"] - cands[1][1]["ev"])
            if objective_used == "points":
                if margin <= float(tie_margin):
                    tie = True
                    action = "tie"
            else:
                p0, p1 = cands[0][2], cands[1][2]
                if (p0 and p1 and p0.get("available")
                        and p1.get("available")):
                    placement_margin = float(p0["e_uma"] - p1["e_uma"])
                # an E[uma] tie (placement or blend) is a tie too; the branch
                # order keeps the higher raw EV as its tie-break
                if float(cands[0][3] - cands[1][3]) <= float(uma_tie_margin):
                    tie = True
                    action = "tie"

    ri_by = {}
    for rr in ri_rows:
        b = branch_summary(rr)
        if b:
            ri_by[(int(b["tile"]), bool(b["is_red"]))] = b
    candidates = []
    for r in opts:
        b = branch_summary(r)
        if not b:
            continue
        rr = ri_by.get((int(b["tile"]), bool(b["is_red"])))
        candidates.append({
            "tile": b["tile"], "name": b["name"], "is_red": b["is_red"],
            "tenpai": b["tenpai"],
            "dama_ev": b["ev"] if b["tenpai"] else None,
            "riichi_ev": (rr["ev"] if rr else None),
            "break_ev": b["ev"] if not b["tenpai"] else None,
            "p_win": b["p_win"], "p_deal_in": b["p_deal_in"],
            "components": b["components"], "hand_value": b["hand_value"],
            "rank_score": b.get("rank_score"),
            "rank_objective": b.get("rank_objective"),
            "action": (action if (candidate and b["tile"] == candidate["tile"]
                                  and b["name"] == candidate["name"])
                       else None),
        })
    if brk and brk.get("policy") == "fold" and not brk.get("tenpai"):
        candidates.append({
            "tile": brk["tile"], "name": brk["name"],
            "is_red": brk["is_red"], "tenpai": False,
            "dama_ev": None, "riichi_ev": None, "break_ev": brk["ev"],
            "p_win": brk["p_win"], "p_deal_in": brk["p_deal_in"],
            "components": brk["components"],
            "hand_value": brk["hand_value"],
            "rank_score": brk.get("rank_score"),
            "rank_objective": brk.get("rank_objective"),
            "action": (action if (candidate and brk["tile"] == candidate["tile"]
                                  and brk["name"] == candidate["name"])
                       else None),
        })

    tp_actions = [b for b in (dama, riichi) if b and b.get("ev") is not None]
    best_tp = max(tp_actions, key=lambda b: b["ev"]) if tp_actions else None
    tp_place = [p for b, p in ((dama, p_dama), (riichi, p_riichi))
                if p and p.get("available")]
    best_tp_place = (max(tp_place, key=lambda p: p["e_uma"])
                     if tp_place else None)
    brk_place = p_brk if (p_brk or {}).get("available") else None
    break_block = {"available": bool(brk and best_tp),
                   "best_tenpai": best_tp, "best_break": brk,
                   "delta_ev": (float(brk["ev"]) - float(best_tp["ev"])
                                if brk and best_tp else None),
                   "delta_e_uma": (float(brk_place["e_uma"])
                                   - float(best_tp_place["e_uma"])
                                   if brk_place and best_tp_place else None),
                   "reason": _break_reason(dama_row, break_row,
                                           int((dama_row or {}).get(
                                               "n_threats") or 0))}
    reasons = []
    if comp.get("available"):
        reasons.append(
            f"riichi value effect: {comp['value_effect']:+,.0f} points "
            f"(the +1 han / ura / no-yaku branch)")
        reasons.append(
            f"win-rate effect: {comp['winrate_effect']:+,.0f} points "
            f"({100.0 * comp['delta_p_win']:+.1f} pp at the dama win value)")
        reasons.append(
            f"deal-in effect: {comp['deal_component']:+,.0f}; "
            f"stick: {comp['stick']:+,.0f}")
    if action == "break_tenpai":
        reasons.append(
            "break tenpai beats the best tenpai action by "
            f"{(break_block.get('delta_ev') or 0):+,.0f} points "
            f"({break_block.get('reason')})")
    if not riichi_affordable:
        reasons.append(
            "riichi is not affordable at the round-start score "
            f"({int(scores[o]) if len(scores) > o else '?'} points < 1,000)")
    reasons.append(
        "the dama/riichi mode rates are matched observational cohorts, not a "
        "causal win-rate lift; the exact value effect is rule-based")
    support = (cands[0][1].get("support") if cands else {}) or {}
    note = None
    if obj != objective_used:
        note = (f"objective={obj!r} requested; placement is "
                f"{'active' if placement_active else 'unavailable'} here "
                f"({_pm_unavailable_reason() or 'no supported branch'}); "
                f"used {objective_used}.")
    placement_block = {
        **placement_block,
        "last_dealer": bool(ld["active"]),
        "scope": "final",
        "reason": (None if placement_active
                   else (_pm_unavailable_reason() or "no supported branch")),
        "continuation": getattr(placement_model, "final_continuation_rate",
                                None),
        "branches": {"dama": p_dama, "riichi": p_riichi, "break": p_brk},
        "comparison": pcomp,
        "note": ("placement EV is applied at the game's final round "
                 "(hanchan: South-4 or any West round) for every seat; the "
                 "final-round table's label includes dealer continuations.  "
                 "A forced what-if prices a non-final round the same way; "
                 "round EV is shown side by side"),
    }
    result = {
        "available": True, "reason": None,
        "action": action, "candidate": candidate,
        "tie": bool(tie), "margin": margin,
        "placement_margin": placement_margin,
        "closed": bool(closed), "riichi_now": bool(riichi_now),
        "riichi_affordable": bool(riichi_affordable),
        "turn": len((snap.get("rivers") or [[]] * 4)[o]),
        "objective": str(objective), "objective_used": objective_used,
        "rank_objective": rank_objective,
        "uma": uma_cfg or getattr(placement_model, "uma", None),
        "game_mode": gmode, "last_dealer": bool(ld["active"]),
        "final_round": bool(fr["active"]), "is_dealer": bool(fr["is_dealer"]),
        "forced_final": bool(fr["forced"]),
        "scores_start": [int(x) for x in scores],
        "dama": dama, "riichi": riichi, "break": brk,
        "comparison": comp,
        "break_tenpai": break_block,
        "candidates": candidates,
        "reasons": reasons,
        "support": support,
        "placement": placement_block,
        "note": note,
        "notes": [
            "objective auto: placement EV at the game's final round for "
            "every seat (South-4 / any West round), round points otherwise; "
            "the two are shown side by side",
            "the final-round detector uses the configured game_mode (hanchan "
            "for this dataset; tonpuu is a future dataset switch); a forced "
            "what-if prices an earlier round as if it were the final one",
            "the final-round table is fitted on every final-round seat-row "
            "with the game's eventual final rank, so dealer continuations "
            "are folded into the label instead of being excluded",
            "placement is a conditional empirical model: opponents' deltas "
            "are marginalised and it is not a full game simulator",
            "the riichi and dama branches share one context; only the mode "
            "and declaration rules differ",
            "hazards are observational human continuation; the recommendation "
            "is a decision aid, not a causal claim",
        ],
    }
    if return_rows:
        result["riichi_rows"] = list(ri_rows)
    return result


