"""interpretable chi / pon / kan / pass claim model.

The model is a thin decision layer over the M8/M10 machinery:

* ``pass`` -> :func:`belief.ev_own.ev_wait` on the current 13-tile state;
* ``chi`` / ``pon`` / ``daiminkan`` -> :func:`belief.ev_own.evaluate_discards`
  on the post-claim state (the claimed tile moves from a river to a meld, so
  the observer's belief matrix is unchanged);
* ``ankan`` / ``kakan`` -> :func:`decide_kan` at the observer's own post-draw
  step, comparing the best discard with the post-kan ``ev_wait`` plus the
  measured kan terms (new dora / rinshan / chankan);
* ``ron`` -> exact :func:`belief.ownvalue.completion_value` win-now branch.

Every branch returns the same terminal PMF / outcome deltas / components /
placement inputs as the M10 declaration model.  There is no new neural head.

Kan dora/rinshan/chankan terms are priced by :mod:`belief.kan_effects`
(M11.4): the dora term is analytic and calibrated by the measured table, and
the rinshan/chankan terms are measured when a ``kan_effects`` table is
supplied.  The EV-resolution issue (early-round coarse bins) is M12; this
module exposes a small ``resolution``/``support`` warning only.
"""

from __future__ import annotations

import os

from . import (call_labels, calls, ev_own, kan_effects as kan_effects_mod,
               ownvalue, placement, yaku_potential)
from .prior import public_view
from .report import tile_name
from .waits import effective_hand, is_open_hand, type_to_136

__all__ = [
    "decide_claim", "decide_kan", "compare_claim", "price_claim_post_discard",
    "tile_matches_option", "CLAIM_USES_REALISTIC_CLASS", "open_acceptance",
    "OPEN_ACCEPT_MODE", "OPEN_ACCEPT_ON", "OPEN_ACCEPT_DIAG",
    "OPEN_ACCEPT_WEIGHT",
]

#: M12.4: claim decisions price pass and the claim with the realistic plan
#: class (every-suit honitsu/chinitsu, yakuman tail capped).  The global
#: ``ev_own.EV_USES_REALISTIC_CLASS`` switch stays off until its own A/B, so
#: this only affects the claim lane.
CLAIM_USES_REALISTIC_CLASS = True

#: M30 Phase 6: open acceptance / calling efficiency.  ``diag`` only reports
#: the chi (x2) / pon (x4) callable-tile score on every claim row; ``on`` also
#: adds a small tie-break bonus to the claim branch.  The book (Ch.7 *Chii is
#: 2x, and Pon 4x As Fast*) uses this as a speed comparison, not a replacement
#: for the measured open-hand EV.
OPEN_ACCEPT_MODE = os.environ.get("BELIEF_OPEN_ACCEPT", "off").lower()
OPEN_ACCEPT_ON = OPEN_ACCEPT_MODE in ("on", "1", "true", "yes")
OPEN_ACCEPT_DIAG = OPEN_ACCEPT_ON or OPEN_ACCEPT_MODE in ("diag", "report")
OPEN_ACCEPT_WEIGHT = float(os.environ.get("BELIEF_OPEN_ACCEPT_WEIGHT", "1.0"))


def _f(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def _name(tile, is_red: bool = False):
    if tile is None:
        return None
    k = int(tile)
    base = tile_name(k % 34 if k < 34 else {34: 4, 35: 13, 36: 22}.get(k, k))
    return base + ("r" if is_red else "")


def _cum(pmf, k: int) -> float:
    """Cumulative mass at own discard count <= k from a turn PMF."""
    out = 0.0
    for key, v in (pmf or {}).items():
        try:
            if int(key) <= int(k):
                out += float(v)
        except (TypeError, ValueError):
            continue
    return out


def _components(r) -> dict:
    return dict((r or {}).get("components") or {})


#: fields the claim/kan row exposes from ``open_yaku_status``
_YAKU_KEYS = ("status", "best_plan", "family", "han_open", "need", "live",
              "rank", "yaku_need", "no_yaku", "confirmed", "weak",
              "far", "unconfirmed", "confidence",
              "closed_alternative", "closed_only_plan", "source")

#: M27 Phase 5: price a **weak** yaku plan (a non-guaranteed yakuhai that still
#: needs two tiles and has no pair yet) in the claim gate.  The E3/S1 field
#: cases claimed on exactly that plan: +292 / +133 EV on tempo but -95 / -143
#: value, and ``_claim_branch`` never gated it because it only gates
#: ``status == "none"``.  **On by default since the M27 review**, on the doubled
#: ``belief.eval_claims`` sample (600 rounds, 2,344 scored decisions): decision
#: agreement 0.7065 -> 0.7180, paired net +1.15 pp with a 95 % McNemar interval
#: [+0.06, +2.24] pp (169 discordant), EV spearman -0.0005, every hard gate
#: passing.  The one-sided discount also takes the recommended-claim rate from
#: 0.625 to 0.551 against a human 0.608 -- the stated trade-off (it removes 175
#: tempo claims, 98 of them on human passes) -- and the book is unchanged
#: (0 / 0; no book claim carries a weak plan).  ``BELIEF_WEAK_YAKU_GATE=0`` is
#: the control.
WEAK_YAKU_GATE = os.environ.get("BELIEF_WEAK_YAKU_GATE", "1").strip().lower() in (
    "1", "on", "true", "yes", "all")

#: M28: the **far plan** gate.  M27 Phase 5 gated only a non-guaranteed
#: *yakuhai* plan.  A non-yakuhai open plan with ``need >= 2`` is just as far
#: from a promise: the S4 field case (745147 South 4, chi on 7p) claimed on an
#: ``ittsuu`` plan with no head, won on tempo, and left a hand that cannot
#: complete the plan and a pair without breaking the plan.
#:
#: ``BELIEF_PLAN_YAKU_GATE`` modes:
#:   * ``shape`` (shipped default) -- gate only a far plan that also trips the
#:     no-head shape guard.  This is the S4 correctness case; a far plan with
#:     a live head is left to the EV.
#:   * ``all`` / ``1`` / ``far`` -- gate every unconfirmed ``plan`` with
#:     ``need >= 2`` (the broad arm; measured +0.34 pp paired on 1,164
#:     decisions, 95 % CI [-0.24, +0.93], so not decisive).
#:   * ``0`` / ``off`` -- control.
PLAN_YAKU_GATE_MODE = os.environ.get("BELIEF_PLAN_YAKU_GATE", "shape").strip().lower()
PLAN_YAKU_GATE_ALL = PLAN_YAKU_GATE_MODE in (
    "1", "on", "true", "yes", "all", "far")
PLAN_YAKU_GATE_SHAPE = PLAN_YAKU_GATE_MODE in ("shape", "head", "nohead") \
    or PLAN_YAKU_GATE_ALL
PLAN_YAKU_GATE = bool(PLAN_YAKU_GATE_ALL or PLAN_YAKU_GATE_SHAPE)

#: M39: the third-tier open yaku plans (book rank B / B-) are the weakest
#: claim promises.  An unconfirmed plan on one of these families is gated even
#: when the no-head shape guard does not fire; the win legs are capped at
#: ``HARD_PLAN_PYAKU_CAP`` and the plan distance is recomputed with meld-aware
#: coverage (a locked 678 meld does not secure a 789 ittsuu block).
HARD_OPEN_FAMILIES = frozenset(
    fam for fam, rank in yaku_potential.OPEN_YAKU_RANK.items()
    if rank in ("B", "B-"))
HARD_PLAN_YAKU_GATE = os.environ.get(
    "BELIEF_HARD_PLAN_GATE", "1").strip().lower() not in (
        "0", "off", "false", "no")
HARD_PLAN_PYAKU_CAP = float(os.environ.get(
    "BELIEF_HARD_PLAN_PYAKU_CAP", "0.10"))
_TRIPLET_MELD_KINDS = frozenset(
    ("pon", "kan_open", "kan_added", "kan_closed"))


def _plan_is_far(yaku: dict) -> bool:
    return bool(yaku and yaku.get("status") == "plan"
                and not yaku.get("confirmed")
                and int(yaku.get("need") or 0) >= 2)


def _hard_plan(yaku: dict) -> bool:
    """M39: unconfirmed open plan on a rank B / B- family."""
    return bool(yaku and yaku.get("status") == "plan"
                and not yaku.get("confirmed")
                and str(yaku.get("family") or "") in HARD_OPEN_FAMILIES)


def _yaku_need_bin(n) -> str:
    """Open-hand yaku distance bin (same mapping as ``scan_own``)."""
    if n is None:
        return "closed"
    n = int(n)
    if n <= 0:
        return "0"
    if n <= 2:
        return "1-2"
    if n <= 4:
        return "3-4"
    return "5+"


def _compact_yaku(y) -> dict | None:
    """JSON-safe claim yaku block (M12.4)."""
    if not y:
        return None
    out = {k: y.get(k) for k in _YAKU_KEYS}
    plans = list(y.get("plans") or [])
    if plans:
        out["plans"] = [{
            "name": p.get("name"), "family": p.get("family"),
            "han": p.get("han"), "need": p.get("need"),
            "credibility": p.get("credibility"),
            "han_open": p.get("han_open"), "rank": p.get("rank"),
            "live": p.get("live"),
        } for p in plans[:4]]
    return out


def _yaku_block(post: dict, o: int, *, view: dict | None = None,
                shanten: int | None = None, mode: str | None = None) -> dict:
    """``open_yaku_status`` on a claim/kan post state (M12.4)."""
    try:
        meta = post.get("round_meta") or [0] * 8
        seat = int(o)
        oya = int(meta[3]) if len(meta) > 3 else 0
        bakaze = int(meta[1]) if len(meta) > 1 else 0
        closed = not is_open_hand(post, seat)
        st = yaku_potential.open_yaku_status(
            effective_hand(post, seat),
            (post.get("melds") or [[]] * 4)[seat], closed=closed,
            seat=seat, oya=oya, bakaze=bakaze,
            r34=(view or {}).get("r34"), shanten=shanten, mode=mode,
            turn=len((post.get("rivers") or [[]] * 4)[seat]))
        out = dict(st)
        out["closed"] = bool(closed)
        return out
    except Exception:                         # pragma: no cover - defensive
        return {"status": "unknown", "best_plan": None, "family": None,
                "han_open": 0, "need": None, "live": None, "rank": None,
                "yaku_need": None, "no_yaku": False, "confirmed": False,
                "closed_alternative": None, "source": "error"}


def _ukeire_fine(n) -> str:
    """The M12.3b fine acceptance bin (kept local to avoid a scan import)."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return "0"
    if n <= 0:
        return "0"
    if n <= 2:
        return "1-2"
    if n <= 4:
        return "3-4"
    if n <= 8:
        return "5-8"
    if n <= 12:
        return "9-12"
    if n <= 18:
        return "13-18"
    if n <= 27:
        return "19-27"
    return "28+"


def _claim_p_yaku(row: dict, yaku: dict, model, threat: str,
                  yaku_need: str | None = None) -> tuple:
    """Estimate P(the opened hand can still win with a yaku).

    The measured ``develop_yaku`` cell (``yaku_need='none'``) supplies the
    no-yaku state's per-cycle win rate; it is divided by the generic develop
    cell's win rate, so the gate is the *relative* loss from having no yaku.
    When the fine cell is absent, the best plan credibility is the fallback.
    """
    measured, meta = None, None
    sh = row.get("shanten")
    ub = row.get("ukeire_bin")
    if (model is not None and getattr(model, "develop_yaku", None)
            and sh is not None and ub is not None and int(sh) > 0):
        try:
            tb = ev_own.turn_bin(int(row.get("turn") or 0))
            mode = str(row.get("mode") or "open")
            uf = _ukeire_fine(row.get("ukeire"))
            yn = str(yaku_need or "none")
            cell = model.develop(int(sh), str(ub), tb, str(threat), mode,
                                 ukeire_fine=uf, yaku_need=yn)
            gen = model.develop(int(sh), str(ub), tb, str(threat), mode,
                                ukeire_fine=uf)
            cmeta = dict(cell.get("_meta") or {})
            level = list(cmeta.get("level") or [])
            if (cmeta.get("fine") and len(level) >= 6
                    and str(level[-1]) == yn):
                wr = (float(cell.get("win_ron") or 0.0)
                      + float(cell.get("win_tsumo") or 0.0))
                gr = (float(gen.get("win_ron") or 0.0)
                      + float(gen.get("win_tsumo") or 0.0))
                if gr > 1e-9:
                    measured = float(max(0.02, min(1.0, wr / gr)))
                    meta = {"win_yaku": wr, "win_generic": gr,
                            "level": level, "n": cmeta.get("n")}
        except Exception:                     # pragma: no cover - defensive
            measured, meta = None, None
    if measured is not None:
        return measured, "measured_develop_yaku", meta
    plans = list(yaku.get("plans") or [])
    cred = max((float(p.get("credibility") or 0.0) for p in plans),
               default=0.0)
    p = float(max(0.02, min(1.0, cred if cred > 0.0 else 0.05)))
    return p, "best_plan_credibility", {"credibility": cred}


def _shape_guard(row: dict, yaku: dict) -> dict:
    """M28: does the claimed hand still have a head and a reachable plan?

    The book's Chapter 2 (*No Head*, *One Head*) and Chapter 6 (*Scrimping*)
    both say the same thing: a call that consumes the only pair and leaves
    two joints with no head is a bad shape.  The S4 field case (745147 South
    4, chi on 7p) is exactly it: after the call and the best discard the hand
    is ``3 groups + 2 kanchan + 0 pairs``, and the open yaku plan needs both
    joints to become groups -- which leaves no pair.

    This is a pure rule/diagnostic over the already computed block summary.
    It returns a ``factor`` the yaku gate applies when ``PLAN_YAKU_GATE`` is
    on; the guard itself is always reported.
    """
    b = (row or {}).get("block") or {}
    after = b.get("blocks_after") or {}
    pairs = int(after.get("pairs") or b.get("pair_count_after") or 0)
    taatsu = int(after.get("taatsu") or 0)
    groups = int(after.get("groups") or 0)
    isolated = int(after.get("isolated") or 0)
    head_kept = bool(b.get("head_kept"))
    sh = row.get("shanten")
    sh = 99 if sh is None else int(sh)
    need = int(yaku.get("need") or 0)
    plan = bool(yaku) and not bool(yaku.get("confirmed"))
    no_head = bool(pairs == 0)
    plan_all = bool(no_head and plan and need >= 2 and taatsu >= 2
                    and sh <= 1)
    factor = 1.0
    if no_head and plan and need >= 2 and sh <= 1:
        factor = 0.5
    if plan_all:
        factor = min(factor, 0.35)
    reason = None
    if plan_all:
        reason = ("the call leaves no head: the yaku plan needs both joints "
                  "to become groups, so a pair has to break the plan")
    elif no_head and plan and sh <= 1:
        reason = "the call leaves no pair (headless hand)"
    return {
        "available": True, "pairs": pairs, "taatsu": taatsu,
        "groups": groups, "isolated": isolated, "head_kept": head_kept,
        "shanten": sh, "yaku_need": need, "no_head": no_head,
        "plan_needs_all_joints": bool(plan_all), "factor": float(factor),
        "reason": reason,
    }


def _folded_meld_list(melds) -> list[tuple[str, tuple[int, ...]]]:
    """M39: fold and sort meld tiles (chi melds are not stored sorted)."""
    out = []
    for kind, tiles in (melds or ()):
        folded = tuple(sorted(calls.fold_tile(t) for t in tiles))
        out.append((str(kind), folded))
    return out


def _plan_from_yaku(yaku: dict) -> dict | None:
    """The open-yaku plan block matching the top-level ``best_plan``."""
    plans = list((yaku or {}).get("plans") or [])
    best_name = (yaku or {}).get("best_plan")
    if best_name:
        for p in plans:
            if p.get("name") == best_name:
                return p
    fam = (yaku or {}).get("family")
    for p in plans:
        if fam and p.get("family") == fam:
            return p
    return None


def _plan_name_index(name, prefix: str) -> int | None:
    s = str(name or "").strip()
    if not s.startswith(prefix):
        return None
    try:
        return int(s[len(prefix):].strip())
    except (TypeError, ValueError):
        return None


def _meld_aware_hard_p_yaku(yaku: dict, post: dict, post_view: dict | None,
                            o: int, shanten) -> tuple[float | None, dict]:
    """M39: recompute a hard plan's credibility with meld-aware coverage.

    ``concepts.effective_hand`` folds the first three tiles of every meld back
    into the virtual hand, which made chi 678 + leftover 9s look identical to
    chi 789 + leftover 6s.  Here the concealed counts exclude meld tiles and a
    meld only covers a plan block when its folded, sorted tiles actually form
    that block; non-matching melds are locked and contribute nothing.
    """
    fam = str((yaku or {}).get("family") or "")
    plan = _plan_from_yaku(yaku)
    if not isinstance(plan, dict):
        return None, {"family": fam, "fallback": True, "reason": "no plan"}
    plan = dict(plan)
    need0 = int(plan.get("need") or 0)
    required0 = tuple(int(t) for t in (plan.get("required") or ()))
    name = str(plan.get("name") or (yaku or {}).get("best_plan") or "")
    try:
        eff = effective_hand(post, int(o))
        melds_raw = (post.get("melds") or [[]] * 4)[int(o)]
        concealed, _eff, _full = yaku_potential._effective_counts(
            eff, melds_raw, v_has_melds=True)
        concealed = [int(x) for x in concealed]
        melds = _folded_meld_list(melds_raw)
    except Exception:                         # pragma: no cover - defensive
        return None, {"family": fam, "fallback": True, "reason": "no post"}
    need, required = need0, required0
    adjusted = False
    if fam == "ittsuu":
        suit = _plan_name_index(name, "ittsuu ")
        if suit is not None and 0 <= suit < 3:
            base = suit * 9
            covered = {r for r in range(9)
                       if 0 <= base + r < len(concealed)
                       and concealed[base + r] > 0}
            for kind, tiles in melds:
                if kind != "chi" or len(tiles) != 3:
                    continue
                if all(base <= t < base + 9 for t in tiles):
                    rel = tuple(t - base for t in tiles)
                    if rel in ((0, 1, 2), (3, 4, 5), (6, 7, 8)):
                        covered.update(rel)
            need = 9 - len(covered)
            required = tuple(sorted(base + r for r in range(9)
                                    if r not in covered))
            adjusted = True
    elif fam == "sanshoku":
        rank = _plan_name_index(name, "sanshoku ")
        if rank is not None and 0 <= rank <= 6:
            covered = set()
            req = []
            for suit in range(3):
                base = suit * 9 + rank
                meld_ok = any(kind == "chi"
                              and tiles == (base, base + 1, base + 2)
                              for kind, tiles in melds)
                hand_ok = all(concealed[base + j] > 0 for j in range(3))
                if meld_ok or hand_ok:
                    covered.add(suit)
                else:
                    for j in range(3):
                        if concealed[base + j] <= 0:
                            req.append(base + j)
            need = 3 - len(covered)
            required = tuple(sorted(set(req)))
            adjusted = True
    elif fam == "sanshoku_doukou":
        rank = _plan_name_index(name, "sanshoku doukou ")
        if rank is not None and 0 <= rank <= 8:
            covered = set()
            req = []
            for suit in range(3):
                t = suit * 9 + rank
                meld_ok = any(kind in _TRIPLET_MELD_KINDS
                              and len(tiles) >= 3
                              and all(x == t for x in tiles)
                              for kind, tiles in melds)
                hand_ok = concealed[t] >= 3
                if meld_ok or hand_ok:
                    covered.add(suit)
                else:
                    req.append(t)
            need = 3 - len(covered)
            required = tuple(sorted(set(req)))
            adjusted = True
    adj = dict(plan)
    adj["need"] = int(max(0, need))
    adj["required"] = tuple(int(x) for x in required)
    adj["guaranteed"] = bool(plan.get("guaranteed")
                              or int(need) <= 0)
    try:
        cred = float(yaku_potential._credibility_realistic(
            adj, r34=(post_view or {}).get("r34"), shanten=shanten))
    except Exception:                         # pragma: no cover - defensive
        cred = None
    meta = {"family": fam, "plan": name, "need": int(max(0, need)),
            "required": [int(x) for x in required],
            "credibility": cred, "adjusted": bool(adjusted),
            "fallback": not adjusted}
    return cred, meta


def _apply_hard_plan_cap(yaku: dict, post: dict, post_view: dict | None,
                         o: int, shanten, p_yaku: float,
                         gmeta: dict) -> float:
    """M39: cap an unconfirmed hard-plan p_yaku using meld-aware distance."""
    mc, mmeta = _meld_aware_hard_p_yaku(yaku, post, post_view, o, shanten)
    cap = float(HARD_PLAN_PYAKU_CAP)
    gmeta["hard_plan"] = True
    gmeta["meld_aware_need"] = mmeta.get("need")
    gmeta["meld_aware_cred"] = mc
    gmeta["cap"] = cap
    gmeta["meld_aware"] = mmeta
    p = float(p_yaku)
    if mc is not None:
        p = min(p, float(mc))
    return min(p, cap)

def _gate_needed(yaku: dict) -> bool:
    """M27/M28: does the claim gate apply to this yaku block?

    * ``status == "none"`` -- opening leaves no yaku at all (the 760060 case);
    * ``weak`` -- a non-guaranteed yakuhai that still needs two tiles and has
      no pair yet (the E3/S1 field cases), priced as a plan by the measured
      ``develop_yaku`` ratio or by its credibility;
    * ``far`` -- M28: any other non-guaranteed open ``plan`` with ``need >= 2``
      (the S4 ``ittsuu`` case), under ``BELIEF_PLAN_YAKU_GATE``.
    """
    if not yaku:
        return False
    if yaku.get("status") == "none":
        return True
    if bool(WEAK_YAKU_GATE and yaku.get("weak")):
        return True
    if HARD_PLAN_YAKU_GATE and _hard_plan(yaku):
        return True
    if PLAN_YAKU_GATE_ALL and _plan_is_far(yaku):
        return True
    return False


def _apply_yaku_gate(row: dict | None, yaku: dict, p_yaku: float, *,
                     source: str, meta: dict | None = None) -> dict | None:
    """Discount the win legs of a no-yaku open branch by ``p_yaku``.

    The win component and the terminal win probabilities are scaled together,
    so ``sum(components) == ev`` and the placement PMF sees the same lower win
    mass.  The raw fields stay on the row for the panel/reviewer.
    """
    if not row or row.get("ev") is None:
        return row
    p = float(max(0.0, min(1.0, p_yaku)))
    comp = dict(row.get("components") or {})
    win_before = float(comp.get("win") or 0.0)
    if win_before <= 0.0:
        return row
    row["ev_before_yaku"] = float(row.get("ev") or 0.0)
    for k in ("p_win", "p_win_ron", "p_win_tsumo", "p_sum"):
        row[f"{k}_raw"] = row.get(k)
    row["p_win"] = (_f(row.get("p_win")) or 0.0) * p
    row["p_win_ron"] = (_f(row.get("p_win_ron")) or 0.0) * p
    row["p_win_tsumo"] = (_f(row.get("p_win_tsumo")) or 0.0) * p
    if row.get("p_sum") is not None:
        row["p_sum"] = max(0.0, float(row["p_sum"]) - (1.0 - p) * (
            float(row.get("p_win_raw") or 0.0)))
    terminal = dict(row.get("terminal") or {})
    for k in ("win_ron", "win_tsumo"):
        terminal[k] = float(terminal.get(k) or 0.0) * p
    row["terminal"] = terminal
    comp["win"] = win_before * p
    keys = ("win", "deal", "other_tsumo", "draw", "stick", "kan")
    ev = sum(float(comp.get(k) or 0.0) for k in keys)
    comp["sum"] = ev
    comp["ok"] = True
    row["components"] = comp
    row["ev"] = ev
    gate = {
        "applied": True, "p_yaku": p, "source": source,
        "reason": "opening leaves no yaku; win legs discounted",
        "win_ev_before": win_before, "win_ev_after": win_before * p,
        "warning": (p < 0.15),
        "measured": dict(meta or {}),
    }
    row["yaku_gate"] = gate
    if p < 0.15:
        row["warnings"] = list(row.get("warnings") or []) + [
            "open hand has no confirmed yaku; "
            f"p_yaku={p:.2f} < 0.15, do not treat the call as recommended"]
    return row


def _row(r, *, kind: str, claim: dict | None = None,
         post_discard=None, post_discard_red: bool = False) -> dict | None:
    """Compact branch row shared by pass, claims and kan."""
    if not r or _f(r.get("ev")) is None:
        return None
    hv = dict(r.get("hand_value") or {})
    yaku = _compact_yaku(hv.get("open_yaku") or {})
    out = {
        "kind": str(kind),
        "ev": _f(r.get("ev")),
        "components": _components(r),
        "p_win": _f(r.get("p_win")),
        "p_win_ron": _f(r.get("p_win_ron")),
        "p_win_tsumo": _f(r.get("p_win_tsumo")),
        "p_deal_in": _f(r.get("p_deal_in")),
        "p_other_tsumo": _f(r.get("p_other_tsumo")),
        "p_other_ron": _f(r.get("p_other_ron")),
        "p_draw": _f(r.get("p_draw")), "p_call": _f(r.get("p_call")),
        "p_sum": _f(r.get("p_sum")),
        "terminal": dict(r.get("terminal") or {}),
        "outcome_delta": dict(r.get("outcome_delta") or {}),
        "win_ron_payment": _f(r.get("win_ron_payment")),
        "win_tsumo_payment": _f(r.get("win_tsumo_payment")),
        "loss": _f(r.get("loss")), "stick_cost": _f(r.get("stick_cost")),
        "ron_gated": bool(r.get("ron_gated")),
        "tsumo_gated": bool(r.get("tsumo_gated")),
        "turn": int(r.get("turn") or 0),
        "mode": r.get("mode"), "policy": r.get("policy"),
        "tenpai": bool(r.get("tenpai")),
        "shape": r.get("shape_set"), "ukeire": r.get("ukeire"),
        "ukeire_bin": r.get("ukeire_bin"), "live_bin": r.get("live_bin"),
        "shanten": r.get("shanten"),
        "threat": r.get("threat"),
        "n_threats": int(r.get("n_threats") or 0),
        "tenpai_turn_pmf": dict(r.get("tenpai_turn_pmf") or {}),
        "win_turn_pmf": dict(r.get("win_turn_pmf") or {}),
        "hand_value": hv,
        "yaku": yaku,
        "block": dict(r.get("block") or {}),
        "support": dict(r.get("support") or {}),
        "tenpai_cell": dict(r.get("tenpai_cell") or {}),
        "claim": claim,
        "post_discard": post_discard,
        "post_discard_name": _name(post_discard, post_discard_red),
        "post_discard_red": bool(post_discard_red),
        "tile": r.get("tile"),
        "name": _name(r.get("tile"), bool(r.get("is_red"))),
        "is_red": bool(r.get("is_red")),
        "pass": bool(r.get("pass")),
        "resolution": {
            "available": False,
            "reason": "EV resolution diagnostics are M12; support/tenpai cell shown instead",
            "tenpai_cell": dict(r.get("tenpai_cell") or {}),
            "low_support": bool((r.get("support") or {}).get("low_support")),
        },
    }
    return out


def _pass_branch(snap: dict, view: dict, M, o: int, model, *,
                 p_tenpai=None, horizon: int = 18) -> dict | None:
    try:
        r = ev_own.ev_wait(snap, view, M, o, model=model, horizon=int(horizon),
                           p_tenpai=p_tenpai,
                           ev_value_class=bool(CLAIM_USES_REALISTIC_CLASS))
    except Exception as exc:                 # pragma: no cover - defensive
        return {"kind": "pass", "available": False, "reason": str(exc)}
    if r.get("available") is False:
        return {"kind": "pass", "available": False,
                "reason": r.get("reason", "no pass state")}
    row = _row(r, kind="pass")
    if row is not None and not row.get("yaku"):
        row["yaku"] = _compact_yaku(_yaku_block(
            snap, o, view=view, shanten=r.get("shanten"),
            mode=r.get("mode")))
    return row


def _ron_branch(snap: dict, view: dict, M, o: int, claim: dict) -> dict | None:
    """Exact win-now branch for a legal ron on the claim tile."""
    tile = int(claim.get("tile", -1))
    if tile < 0:
        return None
    try:
        dora = [type_to_136(t) for t in snap.get("dora_revealed", [])]
        cv = ownvalue.completion_value(
            snap, view, o, tile, is_tsumo=False, M=M,
            dora_indicators=dora, r34=view.get("r34"))
    except Exception:                         # pragma: no cover - defensive
        return None
    if not cv.get("legal") or cv.get("mean") is None:
        return None
    honba = int((snap.get("round_meta") or [0] * 8)[4])
    pot = float(ev_own._pot(snap)) * 1000.0
    ev = float(cv["mean"]) + 300.0 * honba + pot
    comp = {"win": ev, "deal": 0.0, "other_tsumo": 0.0, "draw": 0.0,
            "stick": 0.0, "sum": ev, "ok": True}
    return {
        "kind": "ron", "ev": ev, "components": comp,
        "p_win": 1.0, "p_win_ron": 1.0, "p_win_tsumo": 0.0,
        "p_deal_in": 0.0, "p_other_tsumo": 0.0, "p_other_ron": 0.0,
        "p_draw": 0.0, "p_call": 0.0, "p_sum": 1.0,
        "terminal": {"win_ron": 1.0, "win_tsumo": 0.0, "deal_in": 0.0,
                     "other_tsumo": 0.0, "other_ron": 0.0, "draw": 0.0,
                     "call": 0.0, "sum": 1.0,
                     "p_draw_tenpai": 0.0, "p_draw_noten": 0.0},
        "outcome_delta": {"win_ron": ev, "win_tsumo": 0.0,
                          "deal_in": 0.0, "other_tsumo": 0.0,
                          "other_ron": 0.0, "draw_tenpai": 0.0,
                          "draw_noten": 0.0},
        "win_ron_payment": ev, "win_tsumo_payment": 0.0,
        "stick_cost": 0.0, "turn": len((snap.get("rivers") or [[]] * 4)[o]),
        "mode": "ron", "policy": "ron", "tenpai": True,
        "shape": None, "ukeire": 0, "ukeire_bin": None, "live_bin": None,
        "tenpai_turn_pmf": {}, "win_turn_pmf": {},
        "hand_value": {}, "support": {"low_support": False, "n_min": 0},
        "yaku": {"status": "confirmed", "best_plan": "ron",
                 "family": None, "han_open": 0, "need": 0, "live": None,
                 "rank": "A+", "yaku_need": 0, "no_yaku": False,
                 "confirmed": True, "closed_alternative": None,
                 "source": "ron_exact"},
        "tenpai_cell": {}, "claim": claim, "post_discard": None,
        "post_discard_name": None, "post_discard_red": False,
        "tile": tile, "name": _name(tile, tile >= 34), "is_red": tile >= 34,
        "pass": False,
        "resolution": {"available": False, "reason": "ron is exact"},
    }


def _apply_kan_terms(row: dict | None, terms: dict | None) -> dict | None:
    """Add the measured kan terms to a branch row, keeping the identity exact.

    The whole kan effect is booked in ``components['kan']`` so
    ``sum(components) == ev`` and ``compare_claim`` decomposes it without a
    residual.  The continuation's terminal PMF / p_* / win payments stay the
    post-kan ``ev_wait`` values; the chankan is reported in the kan block.
    """
    if not row or not terms:
        return row
    base = float(terms.get("base_ev", row.get("ev") or 0.0))
    ev = float(terms.get("ev", base))
    delta = ev - base
    comp = dict(row.get("components") or {})
    comp["kan"] = float(comp.get("kan", 0.0) or 0.0) + delta
    comp["sum"] = float(comp.get("sum", 0.0) or 0.0) + delta
    row["components"] = comp
    row["ev"] = ev
    comp["ok"] = bool(abs(float(comp["sum"]) - ev) <= 1e-6)
    row["kan"] = terms
    row["ev_before_kan"] = base
    sup = dict(row.get("support") or {})
    sup["kan"] = dict(terms.get("support") or {})
    sup["low_support"] = bool(sup.get("low_support")
                              or (terms.get("support") or {}).get(
                                  "low_support"))
    row["support"] = sup
    return row


def tile_matches_option(opt_tile, opt_red, tile) -> bool:
    """True when an option's (tile type, red flag) is the physical ``tile``."""
    t = int(tile)
    k = calls.fold_tile(t)
    if t >= 34:
        return bool(opt_red) and int(opt_tile) == k
    return (not bool(opt_red)) and int(opt_tile) == k


def _pick_option(res: dict, tile) -> dict | None:
    """The evaluate_discards row for the actual physical tile (red-aware)."""
    opts = list((res or {}).get("options") or [])
    for o in opts:
        if tile_matches_option(o.get("tile", -1), o.get("is_red"), tile):
            return o
    k = calls.fold_tile(tile)
    for o in opts:
        if int(o.get("tile", -1)) >= 0 and calls.fold_tile(o["tile"]) == k:
            return o
    return None


def price_claim_post_discard(snap: dict, view: dict, M, observer: int,
                             hazard_model, claim: dict, post_tile, *,
                             p_tenpai=None, plan_probs=None,
                             horizon: int = 18) -> dict | None:
    """Price one **actual** post-claim discard (the M11.3 chosen branch).

    ``decide_claim`` prices the best post-claim discard; the evaluation gate
    scores the discard the human actually made.  The claimed tiles are already
    removed from the observer's hand, so the same belief matrix ``M`` applies.
    ``evaluate_discards`` is used (not a bare ``ev_discard``) so the actual
    discard carries the same zero-mean yaku-plan value delta as the branch.
    """
    try:
        post = calls.apply_claim(snap, int(observer), claim)
        post_view = public_view(post, int(observer))
        res = ev_own.evaluate_discards(
            post, post_view, M, int(observer), model=hazard_model,
            p_tenpai=p_tenpai, plan_probs=plan_probs, horizon=int(horizon),
            ev_value_class=bool(CLAIM_USES_REALISTIC_CLASS))
    except Exception:                         # pragma: no cover - defensive
        return None
    if not res.get("available"):
        return None
    opt = _pick_option(res, post_tile)
    if opt is None:
        return None
    return _row(opt, kind=str(claim.get("kind")), claim=claim,
                post_discard=opt.get("tile"),
                post_discard_red=bool(opt.get("is_red")))


def open_acceptance(snap: dict, view: dict, seat: int) -> dict:
    """Book Ch.7 open acceptance: chi counts x2, pon counts x4.

    The post-claim concealed hand is charged with the live tiles it could call
    next: a chi tile (only from kamicha, hence the x2 access) and a pon tile
    (from any opponent, x4).  It is a diagnostic/tie-break score, not an EV.
    """
    hand = ((snap.get("hands34") or [[0] * 34] * 4)[int(seat)])
    r34 = list(view.get("r34") or [0] * 34)
    chi, pon = set(), set()
    for s in range(3):
        base = s * 9
        for lo in range(7):
            need = [base + lo, base + lo + 1, base + lo + 2]
            have = [int(hand[t]) for t in need]
            for j in range(3):
                if have[j] < 1:
                    continue
                if all(have[k] >= 1 for k in range(3) if k != j):
                    chi.add(need[j])
        for r in range(9):
            t = base + r
            if int(hand[t]) >= 2:
                pon.add(t)
    chi_live = sum(int(r34[t]) if t < len(r34) else 0 for t in chi)
    pon_live = sum(int(r34[t]) if t < len(r34) else 0 for t in pon)
    return {
        "chi_kinds": len(chi), "pon_kinds": len(pon),
        "chi_live": int(chi_live), "pon_live": int(pon_live),
        "score": int(2 * chi_live + 4 * pon_live),
        "source": "book: chi x2 / pon x4",
    }


def _claim_branch(snap: dict, view: dict, M, o: int, model,
                  claim: dict, *, p_tenpai=None, plan_probs=None,
                  horizon: int = 18, kan_effects=None) -> dict | None:
    """Price one legal chi/pon/daiminkan/ron claim."""
    kind = str(claim.get("kind") or "")
    if kind == "ron":
        return _ron_branch(snap, view, M, o, claim)
    try:
        post = calls.apply_claim(snap, o, claim)
        post_view = public_view(post, o)
    except Exception:                         # pragma: no cover - defensive
        return None
    pre_yaku = _yaku_block(post, o, view=post_view)
    force_realistic = bool(pre_yaku.get("status") in ("plan", "confirmed"))
    value_kw = ({"ev_value_class": True}
                if (CLAIM_USES_REALISTIC_CLASS or force_realistic) else {})
    if kind in ("chi", "pon"):
        try:
            res = ev_own.evaluate_discards(
                post, post_view, M, o, model=model, p_tenpai=p_tenpai,
                plan_probs=plan_probs, horizon=int(horizon), **value_kw)
        except Exception:                     # pragma: no cover - defensive
            return None
        if not res.get("available") or not res.get("options"):
            return None
        banned = set() if bool(claim.get("allow_kuikae")) \
            else calls.kuikae_banned(claim)
        opts = [o for o in (res.get("options") or [])
                if int(o.get("tile")) not in banned]
        if not opts:
            return None
        best = opts[0]
        row = _row(best, kind=kind, claim=claim,
                   post_discard=best.get("tile"),
                   post_discard_red=bool(best.get("is_red")))
        if row is not None:
            yaku = ((best.get("hand_value") or {}).get("open_yaku")
                    or pre_yaku)
            row["yaku"] = _compact_yaku(yaku)
            if OPEN_ACCEPT_DIAG:
                try:
                    row["open_acceptance"] = open_acceptance(post, post_view, o)
                except Exception:           # pragma: no cover - defensive
                    row["open_acceptance"] = None
            guard = _shape_guard(best, yaku)
            row["shape_guard"] = guard
            if guard.get("reason"):
                row["warnings"] = list(row.get("warnings") or []) + [
                    str(guard["reason"])]
            need_gate = _gate_needed(yaku)
            if (not need_gate and PLAN_YAKU_GATE_SHAPE
                    and _plan_is_far(yaku) and guard.get("no_head")):
                # shape-scoped arm: only a far plan that also leaves no head
                need_gate = True
            if need_gate and not row.get("tenpai"):
                yn = _yaku_need_bin(yaku.get("need"))
                p_yaku, src, gmeta = _claim_p_yaku(
                    row, yaku, model, str(row.get("threat") or "none"),
                    yaku_need=yn)
                gmeta = dict(gmeta or {})
                if PLAN_YAKU_GATE and guard.get("no_head"):
                    p_yaku = float(p_yaku) * float(guard.get("factor") or 1.0)
                    gmeta["shape_guard"] = {
                        "no_head": bool(guard.get("no_head")),
                        "plan_needs_all_joints": bool(
                            guard.get("plan_needs_all_joints")),
                        "factor": float(guard.get("factor") or 1.0),
                    }
                if HARD_PLAN_YAKU_GATE and _hard_plan(yaku):
                    p_yaku = _apply_hard_plan_cap(
                        yaku, post, post_view, o, row.get("shanten"),
                        p_yaku, gmeta)
                _apply_yaku_gate(row, yaku, p_yaku, source=src,
                                 meta=gmeta)
            row["n_discards"] = len(opts)
            row["post_discard_options"] = [
                {"tile": int(x.get("tile")),
                 "name": _name(x.get("tile"), bool(x.get("is_red"))),
                 "ev": _f(x.get("ev"))}
                for x in opts[:12]
            ]
        return row
    if kind == "daiminkan":
        try:
            r = ev_own.ev_wait(post, post_view, M, o, model=model,
                               horizon=int(horizon), p_tenpai=p_tenpai,
                               **value_kw)
        except Exception:                     # pragma: no cover - defensive
            return None
        if r.get("available") is False:
            return None
        row = _row(r, kind=kind, claim=claim)
        if row is not None:
            yaku = ((r.get("hand_value") or {}).get("open_yaku")
                    or pre_yaku)
            row["yaku"] = _compact_yaku(yaku)
            if OPEN_ACCEPT_DIAG:
                try:
                    row["open_acceptance"] = open_acceptance(post, post_view, o)
                except Exception:           # pragma: no cover - defensive
                    row["open_acceptance"] = None
            if _gate_needed(yaku) and not row.get("tenpai"):
                p_yaku, src, gmeta = _claim_p_yaku(
                    row, yaku, model, str(row.get("threat") or "none"))
                gmeta = dict(gmeta or {})
                if HARD_PLAN_YAKU_GATE and _hard_plan(yaku):
                    p_yaku = _apply_hard_plan_cap(
                        yaku, post, post_view, o, row.get("shanten"),
                        p_yaku, gmeta)
                _apply_yaku_gate(row, yaku, p_yaku, source=src,
                                 meta=gmeta)
            terms = kan_effects_mod.kan_terms(
                snap, view, M, o, model, claim, row,
                p_tenpai=p_tenpai, effects=kan_effects)
            row = _apply_kan_terms(row, terms)
        return row
    return None


def _placement_context(snap: dict, o: int, placement_model, uma,
                       force_final: bool, *, last_round_in_game: bool = False,
                       objective: str = "auto") -> dict:
    """Backwards-compatible wrapper over :func:`placement.placement_context`."""
    return placement.placement_context(
        snap, o, placement_model, uma, force_final=bool(force_final),
        last_round_in_game=bool(last_round_in_game), objective=objective)


def _place(row: dict | None, ctx: dict) -> dict | None:
    if not row or not ctx.get("shown"):
        return None
    try:
        return placement.placement_ev(
            row, ctx["scores"], ctx["seat"], ctx["fr"]["meta_used"],
            ctx["model"], uma=ctx["uma"], scope="final")
    except Exception as exc:                  # pragma: no cover - defensive
        return {"available": False, "reason": str(exc)}


def _score(row: dict, ctx: dict, objective_used: str):
    if row is None or row.get("ev") is None:
        return None
    if objective_used in ("placement", "blend"):
        p = row.get("placement") or {}
        if not p.get("available"):
            return None
        s = float(p["e_uma"])
        if objective_used == "blend":
            lam = float((ctx.get("uma") or {}).get("blend_lambda", 1.0))
            s += lam * float(row["ev"]) / 1000.0
        return s
    return float(row["ev"])


def _objective(ctx: dict, objective: str) -> str:
    obj = str(objective or "auto").lower()
    if obj in ("auto", "placement"):
        return "placement" if ctx.get("applied") else "points"
    if obj == "blend" and ctx.get("applied"):
        return "blend"
    return "points"


def _reasons(pass_row: dict | None, best: dict, comp: dict,
             ctx: dict, objective_used: str) -> list:
    out = []
    if comp.get("available"):
        ck = (comp.get("claim") or {}).get("kind") or "claim"
        d = float(comp["delta_ev"])
        out.append(f"{ck} {comp['claim_ev']:+,.0f} vs pass "
                   f"{comp['pass_ev']:+,.0f} (difference {d:+,.0f})")
        out.append("the call is preferred" if d > 0
                   else "pass is preferred by the difference")
        out.append(f"value effect {comp['value_effect']:+,.0f}; win-rate "
                   f"effect {comp['winrate_effect']:+,.0f}")
        out.append(f"deal-in {comp['delta_components'].get('deal', 0.0):+,.0f}; "
                   f"draw {comp['delta_components'].get('draw', 0.0):+,.0f}; "
                   f"kan {comp['delta_components'].get('kan', 0.0):+,.0f}")
    elif best.get("kind") == "pass":
        out.append("pass is the only legal action at this opportunity")
    sup = best.get("support") or {}
    if sup.get("low_support"):
        out.append("low support: the measured continuation cell is thin; "
                   "treat the EV as a decision aid")
    if best.get("kind") != "pass":
        y = best.get("yaku") or {}
        if y:
            # M27: a weak plan is stated as such (a yakuhai that still needs
            # two tiles and has no pair yet is not a promise)
            out.append(f"open yaku {y.get('status')} "
                       + ("(weak) " if y.get("weak") else "")
                       + f"({y.get('family') or '-'}, "
                       f"rank {y.get('rank') or '-'}, "
                       f"han_open {y.get('han_open') or 0}, "
                       f"need {y.get('need')})")
        gate = best.get("yaku_gate") or {}
        if gate.get("applied"):
            out.append(f"no-yaku gate p_yaku={gate.get('p_yaku', 0.0):.2f} "
                       f"({gate.get('source')}); win EV "
                       f"{gate.get('win_ev_before', 0.0):+,.0f} -> "
                       f"{gate.get('win_ev_after', 0.0):+,.0f}")
    res = best.get("resolution") or {}
    if res.get("available") is False and res.get("reason"):
        out.append(res["reason"])
    if objective_used == "placement":
        out.append("final-round placement EV is the active objective")
    elif objective_used == "blend":
        out.append("blend of placement E[uma] and round points")
    return out


def _claim_equivalence(rows: list) -> list:
    """Mark claim rows that are genuinely the same claim/resulting hand.

    The key includes the claimed physical tile, the folded sorted consumed
    tiles and the red identity: two chi patterns that consume different tiles
    (chi 678 keeps 9s; chi 789 keeps 6s) are never two labels for the same
    choice, even when the virtual hand's EV happens to be equal.
    """
    def _int_or(v, default: int = -1) -> int:
        try:
            return int(v) if v is not None else int(default)
        except (TypeError, ValueError):
            return int(default)

    groups: dict = {}
    meta: dict = {}
    for r in rows or []:
        c = r.get("claim") or {}
        raw = tuple(_int_or(x, -1) for x in (c.get("consumed") or ()))
        consumed = tuple(sorted(calls.fold_tile(t) for t in raw
                                if int(t) >= 0))
        tile = _int_or(c.get("tile"), -1)
        red = bool(c.get("red")) or tile >= 34 or any(t >= 34 for t in raw)
        key = (str(r.get("kind")), tile, _int_or(c.get("tile34"), -1),
               consumed, bool(red), r.get("post_discard"),
               bool(r.get("post_discard_red")),
               str((r.get("block") or {}).get("key_after") or ""),
               str((r.get("yaku") or {}).get("family") or ""),
               round(float(r.get("ev") or 0.0), 1))
        groups.setdefault(key, []).append(r)
        meta[key] = c
    out = []
    for key, rs in groups.items():
        if len(rs) <= 1:
            continue
        c0 = meta.get(key) or (rs[0].get("claim") or {})
        label = str(rs[0].get("kind") or "claim")
        if label == "chi" and c0.get("chi_pattern"):
            label = f"chi {c0.get('chi_pattern')}"
        for r in rs:
            r["equivalent_to"] = label
            r["equivalent_group_size"] = int(len(rs))
            r["equivalent_same_result"] = True
        out.append({"group": label, "size": int(len(rs)),
                    "tile": key[1], "tile34": key[2],
                    "consumed": [int(x) for x in key[3]],
                    "red": bool(key[4]),
                    "post_discard": key[5],
                    "post_discard_red": bool(key[6]),
                    "block_key_after": key[7], "yaku_family": key[8],
                    "ev": key[9],
                    "members": [str((r.get("claim") or {}).get("chi_pattern")
                                    or r.get("kind")) for r in rs]})
    return out


def _call_value(pass_row: dict | None, claim_row: dict | None,
                comp: dict, objective_used: str) -> dict:
    """Book-style call comparator (M12.4).

    ``speed_gain`` is the P(tenpai by 2) difference, ``value_gain`` the
    realistic-value difference, and ``rank`` the open-yaku book rank.  The
    EV/placement objective remains the decision; this block explains the call.
    """
    if not comp.get("available") or not claim_row:
        return {"available": False}
    y = claim_row.get("yaku") or {}
    sp = (comp.get("speed") or {}).get("p_tenpai_2") or [None, None]
    speed_gain = (float(sp[1]) - float(sp[0])
                  if sp[0] is not None and sp[1] is not None else None)
    gate = dict(claim_row.get("yaku_gate") or {})
    status = y.get("status")
    confirmed = bool(y.get("confirmed") or status == "confirmed")
    rank = y.get("rank") or ("A+" if confirmed else "C")
    realistic_gain = comp.get("delta_realistic_value")
    # M28: a low-credibility "realistic" tail (the S4 ``chinitsu 1`` plan,
    # credibility ~0.07) is an upside, not the value the EV used.  Show the
    # EV-basis value for an unconfirmed far plan so the panel cannot read a
    # +7000 call that is actually -100 on the value leg.
    far_plan = bool(y.get("far"))
    if realistic_gain is not None and (confirmed or not far_plan):
        value_gain = realistic_gain
    else:
        value_gain = comp.get("value_effect")
    preferred = "call" if float(comp.get("delta_ev") or 0.0) > 0 else "pass"
    if gate.get("warning") and preferred == "call":
        preferred = "pass"
    # M27 Phase 5: a *cheap* open -- a 1-han unconfirmed yaku and a negative
    # value difference -- is a speed/defence call, not a value call.  The
    # warning is reported always; it only downgrades the preference through the
    # gate above (``BELIEF_WEAK_YAKU_GATE``), so the EV decision is unchanged.
    han_open = int(y.get("han_open") or 0)
    value_effect = comp.get("value_effect")
    cheap_open = bool(value_effect is not None and float(value_effect) < 0
                      and not confirmed and han_open <= 1)
    reason = (f"{claim_row.get('kind')} {float(comp.get('delta_ev') or 0):+,.0f} "
              f"EV vs pass; open yaku {status} ({rank})")
    if cheap_open:
        reason += (f"; cheap open: value {float(value_effect):+,.0f} "
                   f"({han_open} han{'' if confirmed else ', unconfirmed'})"
                   " -- speed/defence, not value")
    if gate.get("applied"):
        reason += (f"; p_yaku={float(gate.get('p_yaku') or 0):.2f}"
                   f" ({gate.get('source')})")
    return {
        "available": True, "preferred": preferred,
        "speed_gain": speed_gain,
        "value_gain": (None if value_gain is None else float(value_gain)),
        "realistic_value_gain": (None if realistic_gain is None
                                 else float(realistic_gain)),
        "delta_ev": float(comp.get("delta_ev") or 0.0),
        "confirmed_yaku": confirmed, "yaku_status": status,
        "yaku_family": y.get("family"), "rank": rank,
        "han_open": han_open,
        "weak_plan": bool(y.get("weak")),
        "plan_confidence": y.get("confidence"),
        "value_effect": (None if value_effect is None
                         else float(value_effect)),
        "value_warning": bool(cheap_open),
        "no_yaku_open": bool(y.get("no_yaku")),
        "p_yaku": (gate.get("p_yaku") if gate.get("applied") else None),
        "yaku_warning": bool(gate.get("warning")),
        "objective": objective_used, "reason": reason,
    }


def decide_claim(snap: dict, view: dict, M, observer: int, hazard_model,
                 claim_tile, source: int, *, p_tenpai=None, plan_probs=None,
                 placement_model=None, uma=None, objective: str = "auto",
                 force_final: bool = False, allow_kuikae: bool = False,
                 rules: dict | None = None, horizon: int = 18,
                 kan_effects=None, last_round_in_game: bool = False) -> dict:
    """Decide pass / chi / pon / daiminkan / ron at a claim opportunity.

    ``snap`` is the **pre-claim** public state: the source's discard is already
    in its river and the observer's hand is 13 tiles.  ``claim_tile`` is the
    physical tile just discarded.  The observer's belief matrix ``M`` is
    unchanged by the claim (the claim only moves visible tiles between the
    river, the observer's own hand and the new meld), so the same ``M`` is used
    for the post-claim discard branches.
    """
    o = int(observer)
    try:
        legal = calls.legal_claims(
            snap, o, claim_tile, source=int(source),
            allow_kuikae=bool(allow_kuikae), rules=rules,
            furiten_temp=bool((snap.get("furiten_temp")
                               or [False] * 4)[o]),
            riichi_furiten=bool((snap.get("riichi_furiten")
                                 or [False] * 4)[o]))
    except Exception:                         # pragma: no cover - defensive
        legal = []
    rows = []
    pass_row = _pass_branch(snap, view, M, o, hazard_model,
                            p_tenpai=p_tenpai, horizon=int(horizon))
    if pass_row and pass_row.get("ev") is not None:
        rows.append(pass_row)
    for claim in legal:
        row = _claim_branch(snap, view, M, o, hazard_model, claim,
                            p_tenpai=p_tenpai, plan_probs=plan_probs,
                            horizon=int(horizon), kan_effects=kan_effects)
        if row and row.get("ev") is not None:
            rows.append(row)
    if not rows:
        return {"available": False,
                "reason": "no legal pass/claim branch could be priced",
                "claim_tile": int(claim_tile) if claim_tile is not None else None,
                "source": int(source)}
    ctx = _placement_context(snap, o, placement_model, uma, force_final,
                             last_round_in_game=bool(last_round_in_game),
                             objective=objective)
    for row in rows:
        row["placement"] = _place(row, ctx)
    objective_used = _objective(ctx, objective)
    scored = []
    for row in rows:
        s = _score(row, ctx, objective_used)
        if s is not None:
            scored.append((row, s))
    if not scored:
        objective_used = "points"
        scored = [(row, float(row["ev"])) for row in rows
                  if row.get("ev") is not None]
    for row, s in scored:
        row["rank_objective"] = objective_used
        row["rank_score"] = float(s)
    if OPEN_ACCEPT_ON:
        # Ch.7: when the EVs are close, prefer the call that keeps the most
        # open acceptance (chi x2 / pon x4).  Weight 1.0 point per live-access
        # unit is a tie-break, not a replacement for the measured open EV.
        # Under placement the score is E[uma], so the point bonus is converted
        # through the uma unit.
        unit = 1000.0 if objective_used in ("placement", "blend") else 1.0
        adj = []
        for row, s in scored:
            oa = row.get("open_acceptance") or {}
            bonus = (float(OPEN_ACCEPT_WEIGHT) * float(oa.get("score") or 0)
                     / unit
                     if row.get("kind") in ("chi", "pon", "daiminkan")
                     else 0.0)
            adj.append((row, float(s) + bonus))
        scored = adj
    scored.sort(key=lambda x: (-x[1], -float(x[0].get("ev") or 0.0)))
    best, best_score = scored[0]
    margin = (best_score - scored[1][1]) if len(scored) > 1 else None
    eps = 1e-9 if objective_used in ("placement", "blend") else 1.0
    tie = bool(margin is not None and abs(margin) <= eps)
    pass_b = next((r for r in rows if r.get("kind") == "pass"), None)
    claim_rows = [r for r in rows if r.get("kind") != "pass"]
    best_claim = (max(claim_rows,
                      key=lambda r: _score(r, ctx, objective_used)
                      if _score(r, ctx, objective_used) is not None else -1e18)
                  if claim_rows else None)
    comp = compare_claim(pass_b, best_claim)
    action = best.get("kind") if best else None
    if tie:
        action = "tie"
    support = {
        "low_support": bool(any((r.get("support") or {}).get("low_support")
                                for r in rows)),
        "n_min": int(max([int((r.get("support") or {}).get("n_min") or 0)
                          for r in rows] or [0])),
        "resolution": (best.get("resolution") or {}),
        "note": "claim support is reported from the measured hazard cells; "
                "the EV-resolution diagnostics are M12",
    }
    placement_block = {
        "available": bool(placement_model is not None
                          and getattr(placement_model, "available",
                                      lambda: True)()),
        "shown": bool(ctx.get("shown")), "active": bool(ctx.get("applied")),
        "final_round": bool((ctx.get("fr") or {}).get("active")),
        "is_dealer": bool((ctx.get("fr") or {}).get("is_dealer")),
        "forced": bool(force_final),
        "source": (ctx.get("fr") or {}).get("source"),
        "final_round_source": ctx.get("final_round_source"),
        "last_round_in_game": bool(ctx.get("last_round_in_game")),
        "review_only": bool(ctx.get("review_only")),
        "game_mode": ctx.get("game_mode"), "uma": ctx.get("uma"),
        "branches": [{"kind": r["kind"], "ev": r.get("ev"),
                      "placement": r.get("placement")} for r in rows],
        "comparison": ({"delta_e_uma": comp.get("delta_e_uma"),
                        "delta_p_rank": comp.get("delta_p_rank")}
                       if comp.get("available") else {"available": False}),
        "note": "final-round placement EV is for every seat; a forced "
                "what-if prices a non-final round the same way",
    }
    reasons = _reasons(pass_row, best, comp, ctx, objective_used)
    call_value = _call_value(pass_row, best_claim, comp, objective_used)
    equivalence = _claim_equivalence(claim_rows)
    warnings = [w for r in rows for w in (r.get("warnings") or [])]
    if warnings:
        reasons.append(warnings[0])
    recommended = not (action != "pass" and call_value.get("yaku_warning"))
    note = None
    if str(objective or "auto").lower() not in ("auto", objective_used):
        note = (f"objective={objective!r} requested; placement is "
                f"{'active' if ctx.get('applied') else 'unavailable'}; "
                f"used {objective_used}.")
    return {
        "available": True, "reason": None, "action": action,
        "candidate": best, "tie": bool(tie), "margin": _f(margin),
        "claim_tile": int(claim_tile) if claim_tile is not None else None,
        "source": int(source), "turn": len((snap.get("rivers") or
                                             [[]] * 4)[o]),
        "n_legal": int(len(legal)), "objective": str(objective),
        "objective_used": objective_used, "final_round": bool(
            (ctx.get("fr") or {}).get("active")),
        "is_dealer": bool((ctx.get("fr") or {}).get("is_dealer")),
        "forced_final": bool(force_final),
        "scores_start": list(ctx.get("scores") or []),
        "pass": pass_row, "claims": claim_rows, "candidates": rows,
        "claim_equivalence": equivalence,
        "comparison": comp, "support": support,
        "placement": placement_block, "reasons": reasons,
        "call_value": call_value, "recommended": bool(recommended),
        "warnings": warnings,
        "note": note,
        "notes": [
            "pass, claims and ron share one EV account; the claim only "
            "moves visible tiles, so the observer's belief matrix is unchanged",
            "kan dora/rinshan/chankan terms come from the measured "
            "kan-effects table when supplied (M11.4)",
            "an open no-yaku branch discounts its win legs by p_yaku "
            "(measured develop_yaku cell, else plan credibility); "
            "p_yaku < 0.15 is never a silent recommendation",
            "the EV is observational human continuation, not a causal claim",
            "early-round EV resolution is a known M12 issue; use the support "
            "badge and the mechanical facts",
        ],
    }


def _compare(base: dict | None, alt: dict | None) -> dict:
    """Exact component decomposition of ``alt.ev - base.ev``."""
    if not base or not alt or base.get("ev") is None or alt.get("ev") is None:
        return {"available": False}
    be, ae = float(base["ev"]), float(alt["ev"])
    bc, ac = _components(base), _components(alt)
    keys = ("win", "deal", "other_tsumo", "draw", "stick", "kan")
    delta_c = {k: float(ac.get(k, 0.0)) - float(bc.get(k, 0.0))
               for k in keys}
    p_b = float(base.get("p_win") or 0.0)
    p_a = float(alt.get("p_win") or 0.0)
    v_b = (float(bc.get("win", 0.0)) / p_b) if p_b > 1e-12 else 0.0
    v_a = (float(ac.get("win", 0.0)) / p_a) if p_a > 1e-12 else 0.0
    winrate_effect = (p_a - p_b) * v_b
    value_effect = p_a * (v_a - v_b)
    residual = (ae - be) - sum(delta_c.values())
    out = {
        "available": True, "base_ev": be, "alt_ev": ae,
        "delta_ev": ae - be, "delta_p_win": p_a - p_b,
        "delta_p_win_ron": float(alt.get("p_win_ron") or 0.0)
        - float(base.get("p_win_ron") or 0.0),
        "delta_p_win_tsumo": float(alt.get("p_win_tsumo") or 0.0)
        - float(base.get("p_win_tsumo") or 0.0),
        "delta_p_deal": float(alt.get("p_deal_in") or 0.0)
        - float(base.get("p_deal_in") or 0.0),
        "delta_value_ron": float(alt.get("win_ron_payment") or 0.0)
        - float(base.get("win_ron_payment") or 0.0),
        "delta_value_tsumo": float(alt.get("win_tsumo_payment") or 0.0)
        - float(base.get("win_tsumo_payment") or 0.0),
        "delta_components": delta_c,
        "winrate_effect": float(winrate_effect),
        "value_effect": float(value_effect),
        "residual": float(residual),
        "components_ok": bool(abs(residual) <= 1e-6),
        "speed": {
            "p_tenpai_1": [_f(base.get("tenpai_turn_pmf") and
                              _cum(base.get("tenpai_turn_pmf"), 1)),
                          _f(alt.get("tenpai_turn_pmf") and
                              _cum(alt.get("tenpai_turn_pmf"), 1))],
            "p_tenpai_2": [_f(base.get("tenpai_turn_pmf") and
                              _cum(base.get("tenpai_turn_pmf"), 2)),
                          _f(alt.get("tenpai_turn_pmf") and
                              _cum(alt.get("tenpai_turn_pmf"), 2))],
            "p_tenpai_4": [_f(base.get("tenpai_turn_pmf") and
                              _cum(base.get("tenpai_turn_pmf"), 4)),
                          _f(alt.get("tenpai_turn_pmf") and
                              _cum(alt.get("tenpai_turn_pmf"), 4))],
        },
    }
    pb, pa = base.get("placement") or {}, alt.get("placement") or {}
    if pb.get("available") and pa.get("available"):
        out["delta_e_uma"] = float(pa["e_uma"]) - float(pb["e_uma"])
        out["delta_p_rank"] = [float(a) - float(b) for a, b in
                               zip(pa["p_rank"], pb["p_rank"])]
        out["placement_components_ok"] = True
    return out


def compare_claim(pass_row: dict | None, claim_row: dict | None) -> dict:
    """Pass-vs-claim decomposition; mirrors ``call_model.compare_branches``."""
    c = _compare(pass_row, claim_row)
    if not c.get("available"):
        return c
    c["pass_ev"] = c["base_ev"]
    c["claim_ev"] = c["alt_ev"]
    c["pass"] = pass_row
    c["claim"] = claim_row
    # M12.4: the open-yaku view and the realistic-value decomposition.  The
    # yaku delta is the difference in the yaku-only projected value per win;
    # the realistic delta includes dora/aka.  The EV decomposition above stays
    # exact and keeps its residual.
    py = (pass_row or {}).get("yaku") or {}
    cy = (claim_row or {}).get("yaku") or {}
    ph = (pass_row or {}).get("hand_value") or {}
    ch = (claim_row or {}).get("hand_value") or {}
    c["yaku_status"] = cy.get("status")
    c["yaku_family"] = cy.get("family")
    c["open_yaku_rank"] = cy.get("rank")
    c["no_yaku_open"] = bool(cy.get("no_yaku"))
    c["pass_yaku_status"] = py.get("status")
    c["delta_yaku"] = ((_f(ch.get("realistic_value_ron_yaku")) or 0.0)
                       - (_f(ph.get("realistic_value_ron_yaku")) or 0.0))
    c["delta_realistic_value"] = (
        (_f(ch.get("realistic_value_ron")) or 0.0)
        - (_f(ph.get("realistic_value_ron")) or 0.0))
    c["yaku_gate"] = dict((claim_row or {}).get("yaku_gate") or {})
    return c


def decide_kan(snap: dict, view: dict, M, observer: int, hazard_model, *,
               p_tenpai=None, plan_probs=None, placement_model=None,
               uma=None, objective: str = "auto", force_final: bool = False,
               rules: dict | None = None, horizon: int = 18,
               kan_effects=None, last_round_in_game: bool = False) -> dict:
    """Decide discard vs ankan/kakan at the observer's own post-draw step.

    The baseline is the best concealed discard from ``evaluate_discards``.  A
    kan branch is the post-kan ``ev_wait`` continuation plus the measured kan
    terms (:func:`belief.kan_effects.kan_terms`): own/opponent new dora,
    rinshan premium and chankan.  Without a ``kan_effects`` table the dora
    term is analytic and the rinshan/chankan measured terms are zero, marked
    ``unmeasured``; the branch never hides which basis it used.
    """
    o = int(observer)
    try:
        kans = calls.legal_kan_at_draw(snap, o, rules=rules)
    except Exception:                         # pragma: no cover - defensive
        kans = []
    if not kans:
        return {"available": False,
                "reason": "no legal ankan/kakan at this draw"}
    try:
        res = ev_own.evaluate_discards(
            snap, view, M, o, model=hazard_model, p_tenpai=p_tenpai,
            plan_probs=plan_probs, horizon=int(horizon),
            ev_value_class=bool(CLAIM_USES_REALISTIC_CLASS))
    except Exception:                         # pragma: no cover - defensive
        res = {"available": False}
    if not res.get("available") or not res.get("options"):
        return {"available": False,
                "reason": res.get("reason", "no discard baseline")}
    best = res["options"][0]
    discard_row = _row(best, kind="discard", post_discard=best.get("tile"),
                       post_discard_red=bool(best.get("is_red")))
    rows = [discard_row] if discard_row else []
    for claim in kans:
        try:
            post = calls.apply_claim(snap, o, claim)
            post_view = public_view(post, o)
            r = ev_own.ev_wait(post, post_view, M, o, model=hazard_model,
                               horizon=int(horizon), p_tenpai=p_tenpai,
                               ev_value_class=bool(CLAIM_USES_REALISTIC_CLASS))
        except Exception:                     # pragma: no cover - defensive
            continue
        if r.get("available") is False:
            continue
        row = _row(r, kind=claim["kind"], claim=claim)
        if row is None:
            continue
        terms = kan_effects_mod.kan_terms(
            snap, view, M, o, hazard_model, claim, row,
            p_tenpai=p_tenpai, effects=kan_effects)
        row = _apply_kan_terms(row, terms)
        rows.append(row)
    if not rows:
        return {"available": False, "reason": "no kan branch could be priced"}
    ctx = _placement_context(snap, o, placement_model, uma, force_final,
                             last_round_in_game=bool(last_round_in_game),
                             objective=objective)
    for row in rows:
        row["placement"] = _place(row, ctx)
    objective_used = _objective(ctx, objective)
    scored = [(row, _score(row, ctx, objective_used)) for row in rows]
    scored = [(row, s) for row, s in scored if s is not None]
    if not scored:
        objective_used = "points"
        scored = [(row, float(row["ev"])) for row in rows
                  if row.get("ev") is not None]
    for row, s in scored:
        row["rank_objective"] = objective_used
        row["rank_score"] = float(s)
    scored.sort(key=lambda x: (-x[1], -float(x[0].get("ev") or 0.0)))
    best, best_score = scored[0]
    margin = (best_score - scored[1][1]) if len(scored) > 1 else None
    eps = 1e-9 if objective_used in ("placement", "blend") else 1.0
    tie = bool(margin is not None and abs(margin) <= eps)
    kan_rows = [r for r in rows if r.get("kind") != "discard"]
    best_kan = (max(kan_rows,
                    key=lambda r: _score(r, ctx, objective_used)
                    if _score(r, ctx, objective_used) is not None else -1e18)
                if kan_rows else None)
    comp = _compare(discard_row, best_kan) if best_kan else {"available": False}
    action = "kan" if best.get("kind") != "discard" else "discard"
    if tie:
        action = "tie"
    reasons = []
    if comp.get("available"):
        reasons.append(f"best kan {comp['alt_ev']:+,.0f} vs discard "
                       f"{comp['base_ev']:+,.0f} (margin {comp['delta_ev']:+,.0f})")
        reasons.append(f"chankan/kan term "
                       f"{comp['delta_components'].get('kan', 0.0):+,.0f}; "
                       f"deal-in {comp['delta_components'].get('deal', 0.0):+,.0f}")
    reasons.append("kan terms: own/opponent new dora priced; rinshan and "
                   "chankan priced when the measured kan-effects table is "
                   "supplied, otherwise reported as unmeasured")
    call_value = _call_value(discard_row, best_kan, comp, objective_used)
    return {
        "available": True, "action": action, "candidate": best,
        "tie": bool(tie), "margin": _f(margin),
        "kan_kind": (best.get("kind") if best.get("kind") != "discard"
                     else None),
        "objective_used": objective_used, "objective": str(objective),
        "final_round": bool((ctx.get("fr") or {}).get("active")),
        "is_dealer": bool((ctx.get("fr") or {}).get("is_dealer")),
        "forced_final": bool(force_final),
        "scores_start": list(ctx.get("scores") or []),
        "discard": discard_row, "kans": kan_rows, "candidates": rows,
        "comparison": comp, "call_value": call_value,
        "support": {"low_support": bool(any(
            (r.get("support") or {}).get("low_support") for r in rows))},
        "placement": {"available": bool(placement_model is not None),
                      "shown": bool(ctx.get("shown")),
                      "active": bool(ctx.get("applied")),
                      "final_round": bool((ctx.get("fr") or {}).get("active")),
                      "source": (ctx.get("fr") or {}).get("source"),
                      "final_round_source": ctx.get("final_round_source"),
                      "last_round_in_game": bool(ctx.get("last_round_in_game")),
                      "review_only": bool(ctx.get("review_only")),
                      "game_mode": ctx.get("game_mode"),
                      "uma": ctx.get("uma")},
        "reasons": reasons,
        "notes": ["ankan/kakan baseline is the best concealed discard; "
                  "the kan branch is the post-kan ev_wait continuation",
                  "kan dora is analytic from the hidden-wall indicator "
                  "distribution and calibrated by the measured table",
                  "rinshan prices only the premium over the branch's tsumo "
                  "value; the base DP already contains a draw",
                  "kakan chankan uses the larger of the measured rate and "
                  "p_tenpai x danger; ankan/daiminkan is kokushi-only"],
    }
