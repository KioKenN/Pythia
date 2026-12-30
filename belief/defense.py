"""Defensive resources of the own hand (rules only).

For every tile in the observer's hand this module classifies its safety
against each opponent from **public facts only**:

``visible4``  no copy is unseen anywhere.  **This is not hard safe**: it
              rules out pair/triplet waits (no copy can be held), but a
              *number* tile can still be ronned by a ryanmen, kanchan or
              penchan wait.  Its danger is rank-dependent (a 5 is much more
              dangerous than a 1/9) and is modelled by
              :func:`belief.classical.reference_danger`; a 4-visible **honour**
              cannot be a tanki/shanpon wait (**0.00 %** measured, exact rule
              for all practical purposes).  A 4-visible number is therefore
              *not* near-safe and is **not** counted as fold-safe unless it is
              also suji;
``genbutsu``  in that opponent's river (they cannot ron it: permanent furiten)
              **or** discarded by anybody after that opponent declared riichi
              (a frozen riichi hand can never wait on it, whether or not the
              tile was in the wait - see ``waits.riichi_passed_types``);
              **the only hard-safe class**;
``honor_3`` / ``honor_2`` / ``honor_1`` / ``honor_live``
              how often that honour is already in the opponent's river;
``suji_full`` / ``suji_half``
              every / one two-sided shape through the tile is dead because
              the opponent discarded the other side (heuristic);
``no_chance`` / ``no_chance_half``
              **both** / **one** ryanmen route on this tile is dead.  A route
              is one of the two shapes ``{r-2,r-1}`` and ``{r+1,r+2}`` that can
              wait on rank ``r``; it dies when its suji class is dead or either
              shape tile is 4-visible.  The old code checked only the adjacent
              ``r±1`` tile and called any one dead side "no chance"; that is
              why the field report saw ``5p`` at 1.9 % while the upper 6-7
              route was still alive;
``one_chance``
              no live ryanmen route remains and at least one route is limited
              to one copy (either shape tile is 3-visible);
``sotogawa``  one of the candidate's ryanmen shape tiles was discarded
              *before* riichi and lies **strictly closer to the centre**, on
              the same side (so 2p is outside 3p/4p but **inside** 1p; 1p is
              sotogawa after 2p/3p).  This direction check is the second field
              fix: a 1p discard must never make 2p sotogawa;
``non_suji_5`` / ``non_suji_46`` / ``non_suji_37`` / ``non_suji_28`` /
``non_suji_19``  the classical danger classes of the remaining tiles.

The class names are the keys of the Tenhou reference tables in
:mod:`belief.classical`; the measured v3 cells override the book priors.
**Suji is a heuristic, never safety**; genbutsu is the only hard-safe class.
A 4-visible honour is near-safe (pair/triplet waits impossible); a 4-visible
**number** is not (sequence waits remain) and is not fold-safe unless it is
also suji.  ``no_chance`` is *no ryanmen*, not "no wait": kanchan, shanpon
and tanki waits remain.  The module also reports the defensive inventory the
user asked for: how many safe tiles remain, the shared (multi-threat) safe
count, the fold capacity, and the resilience if a second opponent declares
riichi.

The 17 % chase statistic (another opponent declaring riichi after the first)
is a measured prior, not a rule; it lives in :mod:`belief.classical`.

**Speed (M8.3).**  Classifying one tile against one opponent used to rescan
that opponent's river four times (~26 us per call, ~3.6 ms for 4 seats x 34
tiles), which is too slow to recompute for every discard while navigating a
round.  :func:`safety_context` extracts the public facts per opponent **once per
position** (river type set, pre-riichi river, dead suji classes, honour counts,
visible counts, dora map) and :func:`safety_class` consumes it through
``ctx=`` -- same rules, same classes, ~1-2 us per tile.  The contract is
pinned by an independent-reference equivalence test.
"""

from __future__ import annotations

import numpy as np

from . import paths  # noqa: F401
from .ownhand import fold_tile
from .prior import NUM_TYPES
from .suji import dead_classes

__all__ = [
    "SAFETY_CLASSES", "HARD_SAFE", "FOLD_SAFE", "threats", "river_types",
    "pre_riichi_river_types", "safety_class", "safety_context",
    "safety_inventory", "threat_regime", "ryanmen_routes", "class_label",
    "fold_safe", "furiten_flags",
]

SAFETY_CLASSES = (
    "visible4", "genbutsu", "honor_3", "honor_2", "honor_1", "honor_live",
    "suji_full", "suji_half", "no_chance", "no_chance_half", "one_chance",
    "sotogawa", "non_suji_19", "non_suji_28", "non_suji_37", "non_suji_46",
    "non_suji_5",
)
#: only genbutsu is *hard* safe against ron from that opponent (their river
#: cannot be ronned: permanent furiten).
HARD_SAFE = ("genbutsu",)
#: near-safe classes used for fold capacity: 3x/2x honours, full suji and
#: **both ryanmen routes dead**.  These are still heuristics (kanchan / shanpon
#: / tanki waits remain).  A plain 4-visible number is **not** near-safe (it
#: can still be sequence-ronned); use :func:`fold_safe`, which excludes it.
#: A 4-visible honour, or a 4-visible number that is also suji, is included.
FOLD_SAFE = HARD_SAFE + ("visible4", "honor_3", "honor_2", "suji_full",
                         "no_chance")
#: suji payload for honour tiles (no suji exists for honours)
_HONOR_SUJI = {"state": "honor", "total": 0, "alive": 0}
#: red five -> folded type: safety only ever depends on the folded type
_RED_TO_TYPE = {34: 4, 35: 13, 36: 22}
_SUIT = "mps"

#: human labels (the UI/report should never print a raw ``non_suji_28``)
CLASS_LABELS = {
    "visible4": "4-visible", "genbutsu": "genbutsu",
    "honor_3": "honour ×3", "honor_2": "honour ×2", "honor_1": "honour ×1",
    "honor_live": "live honour",
    "suji_full": "suji (both)", "suji_half": "suji (one)",
    "no_chance": "no ryanmen", "no_chance_half": "no ryanmen (1 side)",
    "one_chance": "one chance", "sotogawa": "sotogawa",
    "non_suji_19": "musuji 19", "non_suji_28": "musuji 28",
    "non_suji_37": "musuji 37", "non_suji_46": "musuji 46",
    "non_suji_5": "musuji 5",
}


def _river_entries(snap: dict, seat: int) -> list:
    return list(snap.get("rivers", [[]] * 4)[int(seat)])


def river_types(snap: dict, seat: int) -> list:
    """Folded tile types in a seat's river (claimed entries included)."""
    return [fold_tile(e[0]) for e in _river_entries(snap, seat)]


def pre_riichi_river_types(snap: dict, seat: int) -> list:
    """River tiles discarded *before* the riichi declaration (all if none)."""
    seat = int(seat)
    entries = _river_entries(snap, seat)
    ix = int((snap.get("riichi_river_ix") or [-1] * 4)[seat])
    if ix < 0:
        return [fold_tile(e[0]) for e in entries]
    return [fold_tile(e[0]) for e in entries[:ix + 1]]


def furiten_flags(snap: dict) -> list:
    """Per-seat whole-hand furiten flags from the replay.

    ``temp`` is temporary furiten (a legal ron was passed; cleared on the
    player's next draw) and ``riichi_fur`` is riichi furiten (a riichi player
    passed a ron; permanent for the round).  Both make **every** ron illegal,
    unlike permanent furiten, which is tile-specific and is already handled by
    the ``genbutsu`` class.  A snapshot without the keys (legacy eval/scan
    callers) returns all ``False`` and keeps the old behaviour.
    """
    temp = list(snap.get("furiten_temp") or [False] * 4)
    riichi = list(snap.get("riichi_furiten") or [False] * 4)
    return [bool(temp[i]) or bool(riichi[i]) for i in range(4)]


def threats(snap: dict, observer: int, *, include_open: bool = False) -> list:
    """Per-opponent threat descriptors (observer-relative ``z``)."""
    o = int(observer)
    fur = furiten_flags(snap)
    out = []
    for z in range(3):
        seat = (o + z + 1) % 4
        riichi = bool((snap.get("riichi_accepted") or [False] * 4)[seat]
                      or (snap.get("riichi_declared") or [False] * 4)[seat])
        opened = bool((snap.get("melds") or [[]] * 4)[seat])
        kind = "riichi" if riichi else ("open" if opened else "concealed")
        is_threat = bool(riichi or (include_open and opened))
        out.append({
            "z": z, "seat": seat, "kind": kind, "riichi": riichi,
            "open": opened,
            "is_threat": is_threat,
            #: the declared threat's ron is impossible this cycle (temp /
            #: riichi furiten).  Keep ``is_threat`` for the public declaration
            #: count; the danger layer must use ``ron_threat``.
            "furiten": bool(fur[seat]),
            "ron_threat": bool(is_threat and not fur[seat]),
            "declaration_river_ix": int(
                (snap.get("riichi_river_ix") or [-1] * 4)[seat]),
        })
    return out


def _shape_tiles(suit: int, ranks) -> list:
    return [int(suit) * 9 + int(x) - 1 for x in ranks if 1 <= int(x) <= 9]


def _route_status(vis, dead, suit: int, shape, suji_cls: int) -> dict:
    """Status of one ryanmen route (shape tiles, suji class, kabe count)."""
    tiles = _shape_tiles(suit, shape)
    kabe4 = [t for t in tiles if int(vis[t]) >= 4]
    kabe3 = [t for t in tiles if int(vis[t]) == 3]
    sj = bool(1 <= int(suji_cls) <= 6 and (int(suit), int(suji_cls)) in dead)
    status = "dead" if (sj or kabe4) else ("one" if kabe3 else "live")
    return {"shape": [int(x) for x in shape], "tiles": tiles,
            "status": status, "suji": sj,
            "kabe4": kabe4, "kabe3": kabe3}


def ryanmen_routes(ctx: dict, seat: int, k: int) -> dict:
    """The two ryanmen routes that can wait on number tile ``k``.

    For rank ``r`` the lower route is the shape ``{r-2, r-1}`` (waits ``r`` and
    ``r-3``) and the upper route is ``{r+1, r+2}`` (waits ``r`` and ``r+3``).
    A route exists only when it is a two-sided shape: the lower route for
    ``r >= 4``, the upper for ``r <= 6``.  Each route is dead when its suji
    class is dead or either shape tile is 4-visible, and one-chance when either
    shape tile is 3-visible.  This is the single structural fact the safety
    classes are built from; the old ``r±1`` checks could not see the far shape
    tile and called ``5p`` "no chance" when only the lower route was dead.
    """
    k = int(k)
    if k >= 34:
        k = _RED_TO_TYPE.get(k, k % 34)
    if k >= 27:
        return {}
    suit, r = divmod(k, 9)
    rank = r + 1
    vis = ctx["visible37"]
    dead = ctx["seats"][int(seat)]["dead"]
    out = {}
    if rank >= 4:
        out["low"] = _route_status(vis, dead, suit,
                                   (rank - 2, rank - 1), rank - 3)
    if rank <= 6:
        out["high"] = _route_status(vis, dead, suit,
                                    (rank + 1, rank + 2), rank)
    return out


def _sotogawa_ctx(ctx: dict, seat: int, k: int) -> bool:
    """Direction-correct sotogawa test (pre-riichi discards only).

    A tile is sotogawa when a pre-riichi discard lies on the **same side** and
    strictly closer to the centre, among the candidate's ryanmen shape tiles.
    So ``2p`` is sotogawa after ``3p``/``4p`` but **not** after ``1p`` (1p is
    outside 2p, not inside it); ``1p`` is sotogawa after ``2p``/``3p``.
    """
    k = int(k)
    if k >= 34:
        k = _RED_TO_TYPE.get(k, k % 34)
    if k >= 27:
        return False
    suit, r = divmod(k, 9)
    rank = r + 1
    pre = ctx["seats"][int(seat)].get("pre", set())
    ranks = (rank - 2, rank - 1, rank + 1, rank + 2)
    for d in ranks:
        if not (1 <= d <= 9):
            continue
        toward = ((rank < 5 and rank < d <= 5) or
                  (rank > 5 and 5 <= d < rank))
        if toward and (suit * 9 + d - 1) in pre:
            return True
    return False


def _sotogawa_decl(ctx: dict, seat: int, k: int) -> bool:
    """Sotogawa whose trigger discard is the riichi declaration tile."""
    dt = ctx["seats"][int(seat)].get("decl")
    k = int(k)
    if dt is None or k >= 27 or int(dt) >= 27:
        return False
    suit, r = divmod(k, 9)
    rank = r + 1
    ds, dr = divmod(int(dt), 9)
    drk = dr + 1
    if ds != suit or abs(drk - rank) not in (1, 2):
        return False
    return bool((rank < 5 and rank < drk <= 5)
                or (rank > 5 and 5 <= drk < rank))


def _route_note(routes: dict) -> str | None:
    """Compact human explanation of the routes (None when all are live)."""
    if not any(r["status"] != "live" for r in routes.values()):
        return None
    bits = []
    for name, r in routes.items():
        tiles = ", ".join(f"{t % 9 + 1}{_SUIT[t // 9]}" for t in r["kabe4"])
        one = ", ".join(f"{t % 9 + 1}{_SUIT[t // 9]}" for t in r["kabe3"])
        why = []
        if r["suji"]:
            why.append("suji")
        if tiles:
            why.append(f"{tiles} ×4")
        if one:
            why.append(f"{one} ×3")
        bits.append(f"{'lower' if name == 'low' else 'upper'} "
                    f"{r['shape'][0]}-{r['shape'][1]} {r['status']}"
                    + (f" ({'; '.join(why)})" if why else ""))
    return "; ".join(bits) or None


def class_label(cls: str) -> str:
    """Human label for a safety class (never a raw underscore name)."""
    return CLASS_LABELS.get(str(cls), str(cls).replace("_", " "))


def fold_safe(info: dict) -> bool:
    """Near-safe for fold capacity (``FOLD_SAFE`` minus 4-visible numbers).

    A plain 4-visible *number* can still be ronned by a sequence wait, so it
    must not buy fold capacity.  A 4-visible honour is safe against pair/triplet
    waits, and a 4-visible number that is also suji keeps its suji class, so
    both remain in the near-safe set.
    """
    cls = str((info or {}).get("class"))
    if cls == "visible4" and (info or {}).get("visible4_kind") != "honor":
        return False
    return cls in FOLD_SAFE


def safety_context(snap: dict, view: dict, *, dora_inds=()) -> dict:
    """All public facts the safety taxonomy needs, extracted **once**.

    Returns ``{"r34", "visible37", "dora", "seats": {seat: {...}}}`` where each
    seat entry holds the river type set (claimed entries included), the
    pre-riichi river, the dead suji classes, the honour counts and the
    **post-riichi passed** set (:func:`belief.waits.riichi_passed_types`: tiles
    discarded by anybody after that seat declared riichi -- a frozen riichi hand
    can never wait on them, so they are genbutsu).  Passing the result to
    :func:`safety_class` makes classification O(1) per
    tile instead of four river rescans.
    """
    from .waits import riichi_passed_types      # local: keeps the import DAG flat

    passed = riichi_passed_types(snap.get("events_prefix") or ())
    rix = list(snap.get("riichi_river_ix") or [-1] * 4)
    seats = {}
    for seat in range(4):
        river = river_types(snap, seat)
        pre = pre_riichi_river_types(snap, seat)
        hon: dict = {}
        for t in river:
            if t >= 27:
                hon[t] = hon.get(t, 0) + 1
        # the riichi declaration discard, claimed or not (tracker keeps it)
        di = int(rix[seat]) if seat < len(rix) else -1
        decl = int(river[di]) if 0 <= di < len(river) else None
        seats[int(seat)] = {"river": set(river), "river_list": river,
                            "pre": set(pre), "dead": dead_classes(river),
                            "decl": decl,
                            "dead_decl": (dead_classes([decl])
                                          if decl is not None else set()),
                            "honor": hon, "passed": passed[int(seat)]}
    return {"r34": list(view["r34"]),
            "visible37": list(view["visible37"]),
            "dora": _dora_map(dora_inds), "seats": seats,
            "meta": list(snap.get("round_meta") or [0] * 8),
            "oya": int((snap.get("round_meta") or [0] * 8)[3])
            if len(snap.get("round_meta") or []) > 3 else 0}


def _dora_map(dora_inds) -> dict:
    if not dora_inds:
        return {}
    try:
        from .concepts import _ensure_mahjong_import
        _ensure_mahjong_import()
        from mahjong.utils import build_dora_count_map
        return build_dora_count_map([int(t) for t in dora_inds])
    except Exception:                    # pragma: no cover - defensive
        return {}


def threat_regime(snap: dict, seat: int) -> str:
    """Public threat regime of one opponent: ``riichi`` / ``open`` / ``closed``.

    ``riichi`` implies tenpai (a rule fact); ``open`` and ``closed`` are only
    *possible* tenpai, which is why the hazard tables are keyed by regime.
    """
    seat = int(seat)
    if bool((snap.get("riichi_accepted") or [False] * 4)[seat]
            or (snap.get("riichi_declared") or [False] * 4)[seat]):
        return "riichi"
    return "open" if (snap.get("melds") or [[]] * 4)[seat] else "closed"


def _classify(ctx: dict, seat: int, k: int) -> dict:
    """O(1) core of :func:`safety_class` (context already extracted)."""
    k = int(k)
    if k >= 34:                     # a red five is its black twin for safety
        k = _RED_TO_TYPE.get(k, k % 34)
    st = ctx["seats"][int(seat)]
    dead = st["dead"]
    if k < 27:
        suit, r = divmod(k, 9)
        rank = r + 1
        classes = [a for a in (rank, rank - 3) if 1 <= a <= 6]
        n_alive = sum(1 for a in classes if (suit, a) not in dead)
        sj_state = ("full" if n_alive == 0 else
                    "half" if n_alive < len(classes) else "none")
        suji = {"total": len(classes), "alive": n_alive, "state": sj_state,
                "classes": list(classes),
                "dead": [a for a in classes if (suit, a) in dead]}
    else:
        suji = dict(_HONOR_SUJI)
        sj_state = "honor"
    visible4_kind = None
    genbutsu_kind = None
    routes: dict = {}
    note = None
    if k in st["river"]:
        cls = "genbutsu"
        genbutsu_kind = "river"
    elif k in st.get("passed", ()):
        # discarded by somebody *after* this opponent declared riichi: a frozen
        # riichi hand can never wait on it (waits.riichi_passed_types)
        cls = "genbutsu"
        genbutsu_kind = "passed"
    elif k >= 27:
        # A 4-visible honour cannot be a tanki/shanpon wait (no copy can be
        # held); the measured residual is 0 (only the rare kokushi / last-copy
        # case remains).  Keep it a rule zero.
        if ctx["r34"][k] <= 0:
            cls = "visible4"
            visible4_kind = "honor"
            note = "last honour copy; pair/triplet waits impossible"
        else:
            n = st["honor"].get(k, 0)
            cls = "honor_3" if n >= 3 else "honor_2" if n == 2 \
                else "honor_1" if n == 1 else "honor_live"
    elif ctx["r34"][k] <= 0:
        # The last copy of a *number* tile.  Pair/triplet waits are impossible,
        # but ryanmen/kanchan/penchan waits are not.  If the tile is also suji,
        # keep the suji class (the public, interpretable fact) and record the
        # 4th-copy condition separately.
        visible4_kind = "number"
        if sj_state in ("full", "half"):
            cls = "suji_full" if sj_state == "full" else "suji_half"
            routes = ryanmen_routes(ctx, seat, k)
            note = "4th copy: tanki/shanpon impossible"
        else:
            cls = "visible4"
            note = "sequence waits still possible"
    elif sj_state == "full":
        cls = "suji_full"
        routes = ryanmen_routes(ctx, seat, k)
        note = _route_note(routes)
    else:
        routes = ryanmen_routes(ctx, seat, k)
        note = _route_note(routes)
        sts = [x["status"] for x in routes.values()]
        n_dead = sum(1 for x in sts if x == "dead")
        n_live = sum(1 for x in sts if x == "live")
        dead_routes = [x for x in routes.values() if x["status"] == "dead"]
        if sts and n_dead == len(sts):
            # every ryanmen route is dead.  ``suji_full`` keeps its old name
            # when all of them died by suji; a kabe contribution is the new
            # (stricter) ``no_chance``.
            cls = ("suji_full" if all(x["suji"] for x in dead_routes)
                   else "no_chance")
        elif n_live == 0:
            # only one-chance routes remain (possibly with a dead route too)
            cls = "one_chance"
        elif n_dead:
            # one route survived: half suji if the dead route died by suji,
            # otherwise the new half-kabe class (more dangerous than the old
            # "no chance" label by construction)
            cls = ("suji_half" if all(x["suji"] for x in dead_routes)
                   else "no_chance_half")
        elif any(x == "one" for x in sts):
            cls = "one_chance"
        elif _sotogawa_ctx(ctx, seat, k):
            cls = "sotogawa"
        else:
            cls = ("non_suji_5" if r == 4 else
                   "non_suji_46" if r in (3, 5) else
                   "non_suji_37" if r in (2, 6) else
                   "non_suji_28" if r in (1, 7) else "non_suji_19")
    label = class_label(cls)
    # suji / sotogawa built from the riichi declaration discard (measurably
    # more dangerous: suji_full 4.8 % vs 2.9 %, sotogawa 8.9 % vs 5.6 %)
    suji_decl = False
    if k < 27:
        dead_decl = st.get("dead_decl") or ()
        suji_decl = any((k // 9, a) in dead_decl
                        for a in (suji.get("dead") or ()))
    decl = None
    if st.get("decl") is not None:
        if cls == "sotogawa":
            decl = _sotogawa_decl(ctx, seat, k)
        elif cls in ("suji_full", "suji_half"):
            decl = bool(suji_decl)
    if decl:
        note = (f"{note}; " if note else "") + "riichi declaration tile"
    if cls == "visible4":
        label = ("4th copy honour" if visible4_kind == "honor"
                 else "4th copy")
    honor_kind = None
    if k >= 27:
        meta = list(ctx.get("meta") or [0] * 8)
        bakaze = int(meta[1]) if len(meta) > 1 else 0
        oya = int(ctx.get("oya", 0))
        seat_wind = 27 + ((int(seat) - oya) % 4)
        round_wind = 27 + bakaze
        honor_kind = ("yakuhai" if (k >= 31 or k == seat_wind
                                    or k == round_wind) else "guest")
    return {"class": cls, "suji": suji, "suji_state": sj_state,
            "honor": st["honor"].get(k, 0) if k >= 27 else 0,
            "honor_kind": honor_kind,
            "dead_classes": list(suji.get("dead") or ()),
            "dora": bool(ctx["dora"].get(k, 0) > 0),
            "hard_safe": cls in HARD_SAFE, "visible4_kind": visible4_kind,
            "visible4": bool(visible4_kind is not None),
            "genbutsu_kind": genbutsu_kind, "label": label,
            "decl": decl,
            "routes": routes if k < 27 else {},
            "route_note": note,
            "live_routes": ([name for name, x in routes.items()
                             if x["status"] == "live"]
                            if k < 27 else []),
            "dead_routes": ([name for name, x in routes.items()
                             if x["status"] == "dead"]
                            if k < 27 else [])}


def safety_class(snap: dict, view: dict, seat: int, k: int, *,
                 dora_inds=(), ctx: dict | None = None) -> dict:
    """Classify tile ``k`` against opponent ``seat`` (see the module docstring).

    Returns ``{"class", "suji", "honor", "dora", "hard_safe",
    "visible4_kind"}``; ``class`` is one of :data:`SAFETY_CLASSES`.
    ``visible4_kind`` is ``"honor"`` / ``"number"`` for the 4th-copy class
    (the reference danger is exact zero for honours and our measured Majsoul
    rate for numbers), else ``None``.

    ``ctx`` is an optional :func:`safety_context` result; pass it when many
    tiles at one position are classified (the report, the scanner, the safety
    score).  The rules and the returned values are identical either way.
    """
    if ctx is None:
        ctx = safety_context(snap, view, dora_inds=dora_inds)
    return _classify(ctx, seat, k)


def safety_inventory(snap: dict, view: dict, observer: int, hand34, *,
                     dora_inds=(), include_open: bool = True,
                     ctx: dict | None = None) -> dict:
    """Defensive inventory of a hand (rules derivation; no EV).

    ``hand34`` is the hand *after* the candidate discard (or any hand the
    caller wants).  The output is the data the report and the fold/push model
    need:

    * ``tiles`` -- per hand tile, its class and hard-safe flag against every
      opponent;
    * ``hard_safe_all`` / ``fold_safe_all`` -- tiles safe (hard / near-safe)
      against every *current* threat (riichi, optionally open);
    * ``shared_genbutsu`` / ``hard_safe_any_future`` -- tiles safe against
      all three opponents (the second-riichi resilience measure);
    * ``fold_capacity`` / ``suji_capacity`` -- how many safe discards are
      available now;
    * ``per_threat_counts`` -- inventory histogram per opponent.
    """
    o = int(observer)
    hand = np.asarray(hand34, dtype=np.int64)
    ths = threats(snap, o, include_open=include_open)
    ctx = ctx if ctx is not None else safety_context(
        snap, view, dora_inds=dora_inds)
    active = [t for t in ths if t["is_threat"]]
    tiles = []
    per_threat = {t["seat"]: {c: 0 for c in SAFETY_CLASSES} for t in ths}
    for k in range(NUM_TYPES):
        n = int(hand[k])
        if n <= 0:
            continue
        classes = {}
        hard = True
        fold = True
        gen_all = True
        hard_future = True
        for t in ths:
            info = _classify(ctx, t["seat"], k)
            classes[str(t["seat"])] = info["class"]
            per_threat[t["seat"]][info["class"]] += n
            if info["class"] not in HARD_SAFE:
                gen_all = False
                if not fold_safe(info):
                    hard_future = False
                if t["is_threat"]:
                    hard = False
            if not fold_safe(info) and t["is_threat"]:
                fold = False
        tiles.append({
            "k": int(k), "n": n, "classes": classes,
            "hard_safe_all": bool(hard and active),
            "fold_safe_all": bool(fold and active),
            "genbutsu_all": bool(gen_all),
            "hard_safe_any_future": bool(hard_future),
            "no_threat": not active,
        })
    return {
        "active_threats": [t["kind"] for t in active],
        "n_threats": len(active),
        "tiles": tiles,
        "hard_safe_all": int(sum(t["n"] for t in tiles if t["hard_safe_all"])),
        "fold_safe_all": int(sum(t["n"] for t in tiles if t["fold_safe_all"])),
        "shared_genbutsu": int(sum(t["n"] for t in tiles
                                   if t["genbutsu_all"])),
        "hard_safe_any_future": int(sum(t["n"] for t in tiles
                                        if t["hard_safe_any_future"])),
        "fold_capacity": int(sum(t["n"] for t in tiles if t["hard_safe_all"])),
        "suji_capacity": int(sum(t["n"] for t in tiles if t["fold_safe_all"])),
        "per_threat_counts": per_threat,
        "note": "hard safe = genbutsu only; 4-visible honours are near-safe "
                "(pair/triplet waits impossible) but 4-visible numbers are "
                "not (sequence waits remain); suji/one-chance are heuristics "
                "and are counted separately",
    }
