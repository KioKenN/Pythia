"""M11.5 claim windows and kan opportunities for the review interface.

This module is the **rules-only** half of the claim UI: it turns the pending
discard of one review step into the pre-claim snapshot, enumerates the legal
calls, and reads the human's actual action from the next step's public event
slice.  It never prices a branch (that is ``bundle.build_claim``), so building a
round can add the cheap "claim window" block without paying for an EV DP.

Two integration details matter:

* the review steps are *pre-discard* snapshots, so a claim needs
  :func:`belief.ownvalue.post_discard_snapshot` first;
* the human's post-claim discard is the next step's pending discard, not part
  of ``events_since_prev``.  The summary therefore fills it from ``next_step``
  when the parser cannot see it.

A human ankan/kakan happens at a tsumo point, which is not a review step.  The
current step's ``events_since_prev`` records that the kan was taken; the
on-demand pricer reconstructs the pre-kan snapshot from ``events_prefix`` (see
:func:`pre_kan_snapshot`).  A normal own pre-discard step is already the correct
14-tile decision state.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from belief import calls, ownvalue
from belief.events import (ANKAN, CHI, DAHAI, DAIMINKAN, HORA, KAKAN, PON,
                           RYUKYOKU)
from belief.report import tile_name

__all__ = [
    "pre_claim_state", "action_from_events", "claim_from_event", "same_claim",
    "claim_window_summary", "kan_window_summary", "pre_kan_snapshot",
    "events_after_step", "compact_result",
]

_CLAIM_KIND = {CHI: "chi", PON: "pon", DAIMINKAN: "daiminkan"}
_KAN_KIND = {ANKAN: "ankan", KAKAN: "kakan"}


def _tile34(tile) -> int:
    return int(calls.fold_tile(int(tile)))


def _name(tile, red: bool = False) -> str | None:
    if tile is None or int(tile) < 0:
        return None
    return tile_name(_tile34(tile)) + ("r" if red else "")


def pre_claim_state(snap: dict, actor: int, tile) -> dict:
    """The public state after ``actor`` discards ``tile`` (pre-claim).

    ``post_discard_snapshot`` moves the tile from the source's concealed hand to
    its river.  The pending discard event is appended to ``events_prefix`` so
    the rule/history consumers see the same prefix a replay would have fed.
    """
    actor = int(actor)
    t = int(tile)
    red = bool(t >= 34)
    post = ownvalue.post_discard_snapshot(snap, actor, t, red=red)
    ev = (DAHAI, actor, -1, t, (),
          int(snap.get("target_tsumogiri") or 0))
    post["events_prefix"] = list(snap.get("events_prefix") or []) + [ev]
    post["events_since_prev"] = list(snap.get("events_since_prev") or [])
    post["target_actor"] = actor
    post["target_tile"] = t
    # ``post_discard_snapshot`` keeps ``hands34`` as an ndarray; the rules
    # helpers use the tracker's list shape (and test it truth-wise).
    if "hands34" in post:
        post["hands34"] = np.asarray(post["hands34"], dtype=np.int64).tolist()
    return post


def claim_from_event(seat: int, source: int, kind: str, tile,
                     consumed: Iterable = ()) -> dict:
    """Build the claim-dict shape used by ``calls``/``claim_model``."""
    t = int(tile) if tile is not None else -1
    cons = tuple(int(x) for x in (consumed or ()))
    return {
        "kind": str(kind), "actor": int(seat), "source": int(source),
        "tile": t, "tile34": _tile34(t) if t >= 0 else -1,
        "consumed": cons, "meld_tiles": cons, "chi_pattern": None,
        "red": bool(t >= 34 or any(int(x) >= 34 for x in cons)),
        "legal": True, "reason": None,
    }


def same_claim(a: dict | None, b: dict | None) -> bool:
    """Identity match by kind, folded tile and the consumed physical copies."""
    if not a or not b:
        return False
    if str(a.get("kind")) != str(b.get("kind")):
        return False
    if int(a.get("tile34", -1)) != int(b.get("tile34", -1)):
        return False
    ca = tuple(sorted(int(x) for x in (a.get("consumed") or ())))
    cb = tuple(sorted(int(x) for x in (b.get("consumed") or ())))
    return ca == cb



def _post_discard_after(events, observer: int):
    for e in events or []:
        try:
            if int(e[0]) == DAHAI and int(e[1]) == int(observer):
                return int(e[3]) if len(e) > 3 else None
        except (TypeError, IndexError, ValueError):
            continue
    return None


def _claim_actual(kind: str, event, following, observer: int,
                  pending_tile=None) -> dict:
    tile = int(event[3]) if len(event) > 3 else -1
    consumed = tuple(int(x) for x in (event[4] if len(event) > 4 else ()))
    if kind == "ankan" and tile < 0 and consumed:
        tile = int(consumed[0])
    post = _post_discard_after(following, observer)
    return {
        "action": kind, "kind": kind, "tile": tile,
        "tile34": _tile34(tile) if tile >= 0 else -1,
        "tile_name": _name(tile, red=bool(tile >= 34)),
        "consumed": consumed,
        "post_discard": post,
        "post_discard_name": _name(post) if post is not None else None,
    }


def action_from_events(events, observer: int, source: int | None = None,
                       pending_tile=None) -> dict:
    """Read the observer's action from the events after a pending discard.

    ``events`` must start **after** the pending discard (the caller drops it
    from ``events_since_prev`` or uses :func:`events_after_step`).  The first
    observer call wins; if a later player discards first, the observer passed.
    A final-discard ron is visible because the round-end ``HORA`` is in the
    slice.
    """
    o = int(observer)
    src = None if source is None else int(source)
    for i, e in enumerate(events or []):
        try:
            t = int(e[0])
            a = int(e[1]) if len(e) > 1 else -1
        except (TypeError, IndexError, ValueError):
            continue
        if t in _CLAIM_KIND and a == o:
            return _claim_actual(_CLAIM_KIND[t], e, (events or [])[i + 1:],
                                 o, pending_tile=pending_tile)
        if t == HORA and a == o:
            target = int(e[2]) if len(e) > 2 else -1
            if src is not None and target >= 0 and target != src:
                continue
            return {
                "action": "ron", "kind": "ron",
                "tile": (int(pending_tile) if pending_tile is not None
                         else -1),
                "tile34": (_tile34(pending_tile)
                           if pending_tile is not None else -1),
                "tile_name": _name(pending_tile,
                                   red=bool(pending_tile is not None
                                            and int(pending_tile) >= 34)),
                "consumed": (),
                "post_discard": None, "post_discard_name": None,
            }
        if t in _KAN_KIND and a == o:
            if src is not None:
                # an ankan/kakan is never a response to another discard; it
                # belongs to the observer's own later turn
                continue
            return _claim_actual(_KAN_KIND[t], e, (events or [])[i + 1:],
                                 o, pending_tile=pending_tile)
        if t == DAHAI:
            # any next discard (by the observer or a later player) means no
            # claim/kan by the observer on the pending discard
            return {"action": "pass", "kind": None, "tile": None,
                    "tile34": -1, "tile_name": None, "consumed": (),
                    "post_discard": None, "post_discard_name": None}
        if t == RYUKYOKU:
            break
    return {"action": "pass", "kind": None, "tile": None, "tile34": -1,
            "tile_name": None, "consumed": (), "post_discard": None,
            "post_discard_name": None}


def _legal_summary(legal: list) -> list:
    out, seen = [], set()
    for c in legal or []:
        kind = str(c.get("kind") or "")
        pat = c.get("chi_pattern")
        t34 = int(c.get("tile34", -1))
        red = bool(c.get("red"))
        key = (kind, pat or "-", red, t34)
        if key in seen:
            continue
        seen.add(key)
        tile = int(c.get("tile", -1))
        out.append({"kind": kind, "chi_pattern": pat, "tile34": t34,
                    "tile": tile, "red": red,
                    "name": _name(tile, red=bool(tile >= 34))})
    return out


def _next_events(next_step: dict | None) -> list:
    """Events after the pending discard, when a next review step exists."""
    if not next_step:
        return []
    evs = list(next_step.get("events_since_prev") or [])
    return evs[1:] if evs else []



def _fill_post_discard(actual: dict, next_step: dict | None,
                       observer: int) -> dict:
    """The post-claim discard is the next step's pending discard."""
    if (next_step is not None
            and actual.get("action") in ("chi", "pon", "daiminkan")
            and actual.get("post_discard") is None
            and next_step.get("target_actor") is not None
            and int(next_step["target_actor"]) == int(observer)
            and next_step.get("target_tile") is not None):
        t = int(next_step["target_tile"])
        actual["post_discard"] = t
        actual["post_discard_name"] = _name(t, red=bool(t >= 34))
    return actual


def claim_window_summary(snap: dict, observer: int,
                         next_step: dict | None = None) -> dict | None:
    """Cheap public summary of the observer's claim window at this step."""
    actor = snap.get("target_actor")
    tile = snap.get("target_tile")
    if actor is None or tile is None:
        return None
    actor, tile = int(actor), int(tile)
    o = int(observer)
    if actor == o or tile < 0:
        return None
    try:
        post = pre_claim_state(snap, actor, tile)
        legal = calls.legal_claims(post, o, tile, source=actor,
                                   allow_kuikae=True)
    except Exception:                              # pragma: no cover - defensive
        legal = []
    actual = action_from_events(_next_events(next_step), o, source=actor,
                                pending_tile=tile)
    actual = _fill_post_discard(actual, next_step, o)
    if next_step is None:
        actual = {"action": None, "kind": None, "tile": None, "tile34": -1,
                  "tile_name": None, "consumed": (), "post_discard": None,
                  "post_discard_name": None,
                  "reason": "round ends on this discard"}
    return {
        "window": True, "actor": actor, "tile": tile, "tile34": _tile34(tile),
        "tile_name": _name(tile, red=bool(tile >= 34)),
        "legal": _legal_summary(legal), "n_legal": int(len(legal)),
        "actual": actual, "priceable": bool(legal),
    }


def _kan_summary(kans: list) -> list:
    out, seen = [], set()
    for c in kans or []:
        kind = str(c.get("kind") or "")
        t34 = int(c.get("tile34", -1))
        key = (kind, t34)
        if key in seen:
            continue
        seen.add(key)
        out.append({"kind": kind, "tile34": t34,
                    "name": _name(t34, red=bool(c.get("red"))),
                    "red": bool(c.get("red"))})
    return out


def kan_window_summary(snap: dict, observer: int,
                       next_step: dict | None = None) -> dict | None:
    """Cheap summary of ankan/kakan alternatives at the observer's own step."""
    actor = snap.get("target_actor")
    if actor is None or int(actor) != int(observer):
        return None
    o = int(observer)
    since = list(snap.get("events_since_prev") or [])
    actual = action_from_events(since[1:] if since else [], o, source=None)
    pre_kan = actual.get("action") in ("ankan", "kakan")
    try:
        kans = [] if pre_kan else calls.legal_kan_at_draw(snap, o)
    except Exception:                              # pragma: no cover - defensive
        kans = []
    if not kans and not pre_kan:
        return None
    if not pre_kan:
        tile = snap.get("target_tile")
        ok = tile is not None and int(tile) >= 0
        actual = {"action": "discard", "kind": None,
                  "tile": int(tile) if ok else None,
                  "tile34": _tile34(tile) if ok else -1,
                  "tile_name": (_name(tile, red=bool(int(tile) >= 34))
                                if ok else None),
                  "consumed": (), "post_discard": None,
                  "post_discard_name": None}
    return {
        "available": True, "actor": o, "pre_kan": bool(pre_kan),
        "kans": _kan_summary(kans), "actual": actual,
        "priceable": bool(kans or pre_kan),
    }


def _find_kan(prefix: list, since: list, observer: int):
    """Index in ``prefix`` of the human kan recorded in this step's interval."""
    start = max(0, len(prefix) - len(since))
    for j in range(start, len(prefix)):
        try:
            t, a = int(prefix[j][0]), int(prefix[j][1])
        except (TypeError, IndexError, ValueError):
            continue
        if t in _KAN_KIND and a == int(observer):
            return j
    return None


def pre_kan_snapshot(snap: dict, wall, oya: int, observer: int, *,
                     aka: bool = True) -> dict | None:
    """Reconstruct the pre-kan 14-tile snapshot for an actual human kan.

    ``snap`` is the step **after** the kan (the post-rinshan discard point).
    The kan sits in ``events_prefix`` after its draw; replaying the prefix up to
    (excluding) the kan restores the decision state the reviewer should see.
    ``aka`` is the game's red-five setting (``belief.data.round_source_flags``).
    """
    from belief.tracker import RoundTracker

    prefix = list(snap.get("events_prefix") or [])
    since = list(snap.get("events_since_prev") or [])
    idx = _find_kan(prefix, since, int(observer))
    if idx is None:
        return None
    pre_prefix = prefix[:idx]
    tr = RoundTracker(wall, int(oya), aka=bool(aka), check=False)
    for e in pre_prefix:
        tr.feed(e)
    pre = tr.snapshot(actor=int(observer))
    pre["events_prefix"] = pre_prefix
    pre["events_since_prev"] = []
    for key in ("round_meta", "round_deltas", "round_context",
                "scores_start", "scores_effective"):
        if key in snap:
            pre[key] = snap[key]
    pre["step_idx"] = snap.get("step_idx")
    pre["target_actor"] = int(observer)
    pre["target_tile"] = -1
    pre["target_tsumogiri"] = 0
    return pre


def events_after_step(events: list, step: int) -> list:
    """Full decoded event list -> events after the ``step``-th discard."""
    seen = -1
    for j, e in enumerate(events or []):
        try:
            if int(e[0]) == DAHAI:
                seen += 1
                if seen == int(step):
                    return [tuple(x) for x in events[j + 1:]]
        except (TypeError, IndexError, ValueError):
            continue
    return []


#: raw per-turn PMFs are not rendered by the interface; dropping them keeps the
#: worker -> server payload small (the placement block is already computed).
_DROP_ROW = ("terminal", "outcome_delta", "tenpai_turn_pmf", "win_turn_pmf")


def _compact_row(row):
    if not isinstance(row, dict):
        return row
    return {k: v for k, v in row.items() if k not in _DROP_ROW}


def compact_result(result: dict | None) -> dict | None:
    """Strip raw turn PMFs from a ``decide_claim`` / ``decide_kan`` result."""
    if not result:
        return result
    out = dict(result)
    seen = {}

    def _one(row):
        if not isinstance(row, dict):
            return row
        key = id(row)
        if key not in seen:
            seen[key] = _compact_row(row)
        return seen[key]

    for key in ("candidate", "discard", "pass"):
        if out.get(key):
            out[key] = _one(out[key])
    for key in ("candidates", "claims", "kans"):
        if out.get(key):
            out[key] = [_one(r) for r in out[key]]
    comp = out.get("comparison")
    if isinstance(comp, dict):
        comp = dict(comp)
        for key in ("pass", "claim"):
            if comp.get(key):
                comp[key] = _one(comp[key])
        out["comparison"] = comp
    return out

