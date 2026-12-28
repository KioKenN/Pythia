"""Deterministic own-hand analysis for the analyst interface.

Everything here is a **rule-engine derivation**, never a learned belief:
the observer's concealed hand is known to the observer, and the structural
waits of a hand are pure combinatorics.  The module exists so the report can
offer wait-level aggregation on the observer's own hand:

* a 13-tile effective hand (the observer is *not* the player about to
  discard) has well-defined structural waits;
* a 14-tile effective hand (the observer is about to discard) has one
  structural wait set per legal discard -- the natural "what would this
  discard leave me waiting on" panel;
* the 15-tile post-claim state (see ``concepts.effective_hand``) is reported
  as a 14-tile remainder without waits, with an explicit note that a further
  discard is needed before waits exist.

Yaku/furiten legality is deliberately **not** evaluated here (same convention
as the Milestone-4 tenpai labels): a structural wait may still be a dead wait
because no yaku applies.  Availability (zero unseen copies) is flagged
separately from the rules layer via ``prior.public_view``; own-river furiten
is reported as a rule fact by :func:`ron_blocked`.

Milestone 8 additions (still pure rules): red/black five discard identity
(:func:`discard_variants`), wait shapes from the vendored hand divider
(:func:`wait_shapes`), deterministic hand-development families
(:func:`hand_families`), the per-discard hand cost / ukeire, and the own
furiten consequence of a discard.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import blocks, paths  # noqa: F401
from .concepts import _ensure_mahjong_import, effective_hand
from .prior import NUM_TYPES

__all__ = [
    "hand_total", "is_closed", "waits_of_hand", "discard_options",
    "discard_variants", "wait_shapes", "hand_families", "ron_blocked",
    "fold_tile", "shanten_of",
]


_SHANTEN_CLS = None


def _shanten_calculator():
    _ensure_mahjong_import()
    from mahjong.shanten import Shanten

    global _SHANTEN_CLS
    if _SHANTEN_CLS is None:
        _SHANTEN_CLS = Shanten()
    return _SHANTEN_CLS


@lru_cache(maxsize=65536)
def _shanten_key(key: bytes, closed: bool) -> int:
    """Cached exact shanten of a 34-count vector (bytes key)."""
    v = np.frombuffer(key, dtype=np.int8).astype(np.int64)
    return int(_shanten_calculator().calculate_shanten(
        v.tolist(), use_chiitoitsu=bool(closed), use_kokushi=bool(closed)))


def hand_total(snap: dict, seat: int) -> int:
    """Effective hand size at this observation point (13/14/15)."""
    return int(effective_hand(snap, seat).sum())


def is_closed(snap: dict, seat: int) -> bool:
    return not snap["melds"][seat]


def _shanten(v, closed: bool, sh_cls=None) -> int:
    """Shanten of a 13/14-tile effective hand (15 handled by the caller).

    The mahjong calculator is exact but pure Python (~0.3 ms); the EV path
    asks for 34 increments per candidate and ``discard_options`` already
    computed the same hands.  A bounded LRU keyed by the count vector makes
    repeated red/black and duplicate-candidate calls free, with identical
    output (the calculator is deterministic).
    """
    arr = np.ascontiguousarray(np.asarray(v, dtype=np.int8))
    return _shanten_key(arr.tobytes(), bool(closed))


def shanten_of(v, closed: bool = True) -> int:
    """Public cached exact shanten of a 13/14-tile hand vector.

    Thin wrapper over the module's cached calculator so callers outside this
    module (the toy exact-lookahead experiments) do not need the private name.
    """
    return _shanten(v, bool(closed))


def _availability(types, r34) -> dict:
    """Unseen/dead annotation per candidate type (rules fact, not a belief)."""
    if r34 is None:
        return {}
    out = {}
    for k in types:
        r = int(r34[k])
        out[int(k)] = {"unseen": r, "dead": r == 0}
    return out


def waits_of_hand(v, closed: bool, sh_cls=None, r34=None) -> dict:
    """Structural waits / shanten-improving tiles of a 13-tile effective hand.

    ``r34`` (unseen copies per type) is optional; when given, every wait and
    improving tile carries ``unseen`` and a ``dead`` flag (zero copies left
    anywhere).  The wait set is exact combinatorics: a tile type ``k`` is a
    wait iff adding a copy completes the hand (shanten -1).
    """
    sh_cls = sh_cls or _shanten_calculator()
    v = np.asarray(v, dtype=np.int64)
    total = int(v.sum())
    if total != 13:
        raise ValueError(f"waits need a 13-tile hand, got {total}")
    sh = _shanten(v, closed, sh_cls)
    tenpai = sh == 0
    waits, improving = [], []
    for k in range(NUM_TYPES):
        if v[k] >= 4:
            continue
        w = v.copy()
        w[k] += 1
        s = _shanten(w, closed, sh_cls)
        if s == -1:
            waits.append(k)
        elif s < sh:
            improving.append(k)
    useful = waits if tenpai else improving
    ukeire = (int(sum(int(r34[k]) for k in useful))
              if r34 is not None else None)
    return {
        "total": total,
        "shanten": int(sh),
        "tenpai": bool(tenpai),
        "waits": [int(k) for k in (waits if tenpai else [])],
        "improving": [int(k) for k in ([] if tenpai else improving)],
        "availability": _availability(useful, r34),
        "n_waits": len(waits),
        "n_improving": len(improving),
        "ukeire_unseen": ukeire,
    }


# --------------------------------------------------------------------------- #
# Milestone 8: red/black discard identity, wait shapes, hand families
# --------------------------------------------------------------------------- #
RED_IDS = {4: 34, 13: 35, 22: 36}
_RED_FOLD = {34: 4, 35: 13, 36: 22}


def fold_tile(tile: int) -> int:
    """Tracker tile id 0-36 -> folded 34 type (red fives become their type)."""
    t = int(tile)
    return _RED_FOLD.get(t, t)


def discard_variants(snap: dict, seat: int) -> list:
    """Distinct concealed discards **including red/black five identity**.

    ``concealed_counts37`` stores black counts under the 34 type id and red
    counts under 34/35/36.  ``key`` is unique per option (tile type for a
    black discard, ``100 + type`` for a red one) so a UI can key a dropdown
    without losing the red five.  Structure (shanten/waits) is identical for
    the two identities; only the win value differs (aka dora).
    """
    seat = int(seat)
    c37 = (snap.get("concealed_counts37") or [{}] * 4)[seat]
    folded = np.asarray(snap.get("hands34", [[0] * 34] * 4)[seat],
                        dtype=np.int64)
    out = []
    for k in range(NUM_TYPES):
        red = int(c37.get(RED_IDS[k], 0)) if k in RED_IDS else 0
        black = int(c37.get(k, 0))
        if black + red != int(folded[k]):
            # synthetic snapshots (tests) may omit the 37-count bookkeeping;
            # fall back to the folded hand with no red identity
            black = max(int(folded[k]) - red, 0)
        if black > 0:
            out.append({"tile": int(k), "key": int(k), "is_red": False})
        if red > 0:
            out.append({"tile": int(k), "key": 100 + int(k), "is_red": True})
    return out


def _meld_objects(snap: dict, seat: int) -> list:
    """Lazy ``waits.meld_objects`` (avoids an import cycle at module load)."""
    try:
        from .waits import meld_objects
    except Exception:                    # pragma: no cover - defensive
        return []
    try:
        return meld_objects(snap, int(seat))
    except Exception:                    # pragma: no cover - defensive
        return []


def _decomp_wait_shape(block, win: int) -> str:
    """Classify the block of a 14-tile decomposition that holds ``win``."""
    if len(block) == 2:
        return "tanki"
    if len(block) in (3, 4) and all(x == block[0] for x in block):
        return "shanpon"
    if len(block) == 3 and block[1] == block[0] + 1 \
            and block[2] == block[0] + 2:
        r = block[0] % 9
        if win == block[1]:
            return "kanchan"
        if (r == 0 and win == block[2]) or (r == 6 and win == block[0]):
            return "penchan"
        return "ryanmen"
    return "unknown"


_SHAPE_PRIORITY = {"ryanmen": 0, "kanchan": 1, "penchan": 2,
                   "shanpon": 3, "tanki": 4, "unknown": 9}


def wait_shapes(v, waits, *, snap: dict | None = None, seat: int | None = None,
                melds=None) -> dict:
    """Wait shape per completing tile (rules derivation, exact decomposition).

    Shapes: ``ryanmen`` (two-sided sequence), ``kanchan`` (closed sequence),
    ``penchan`` (edge sequence), ``shanpon`` (pair -> triplet), ``tanki``
    (single tile -> pair / seven pairs).  Uses the vendored divider; when a
    completion has several decompositions the strongest shape wins
    (ryanmen > kanchan > penchan > shanpon > tanki), which follows the fu
    calculator's convention for ambiguous hands.  ``melds`` may be passed
    directly or derived from ``snap``/``seat``.
    """
    _ensure_mahjong_import()
    from mahjong.hand_calculating.divider import HandDivider

    v = np.asarray(v, dtype=np.int64)
    if melds is None and snap is not None and seat is not None:
        melds = _meld_objects(snap, seat)
    melds = list(melds or [])
    out = {}
    for k in waits:
        k = int(k)
        if int(v[k]) >= 4:
            continue
        w = v.copy()
        w[k] += 1
        try:
            decomps = HandDivider.divide_hand(w.tolist(), melds)
        except Exception:                # pragma: no cover - defensive
            decomps = []
        best = "unknown"
        for blocks in decomps:
            # seven pairs is its own hand: the winning tile completes the pair
            if len(blocks) == 7 and all(len(b) == 2 for b in blocks):
                best = "tanki"
                break
            for block in blocks:
                if k not in block:
                    continue
                s = _decomp_wait_shape(list(block), k)
                if _SHAPE_PRIORITY[s] < _SHAPE_PRIORITY[best]:
                    best = s
        out[k] = best
    return out


def _full_counts(v, melds, *, v_has_melds: bool = True) -> np.ndarray:
    """Physical hand counts (34 types) from an effective/concealed hand.

    Production callers pass ``effective_hand`` -- concealed + the first three
    tiles of every meld -- so the melds are already in ``v``.  Adding them
    again (the pre-M8.6 behaviour) double-counted every open hand.  With
    ``v_has_melds=True`` only the dead fourth tile of a kan is added, for dora
    counting; with ``v_has_melds=False`` the caller passed the concealed hand
    and every meld tile is added.
    """
    out = np.asarray(v, dtype=np.int64).copy()
    for kind, tiles in melds or ():
        kind = str(kind)
        seq = tuple(int(t) for t in tiles)
        if v_has_melds:
            if kind in ("kan_open", "kan_added", "kan_closed") \
                    and len(seq) >= 4:
                out[fold_tile(seq[3])] += 1
        else:
            for t in seq:
                out[fold_tile(t)] += 1
    return out


def _functional_honors(snap: dict, seat: int) -> frozenset:
    meta = snap.get("round_meta") or [0] * 8
    oya = int(meta[3])
    bakaze = int(meta[1])
    return frozenset((27 + (int(seat) - oya) % 4, 27 + bakaze, 31, 32, 33))


def hand_families(v, closed: bool, *, snap: dict | None = None,
                  seat: int | None = None, melds=None, dora_inds=(),
                  aka_count: int = 0, r34=None,
                  v_has_melds: bool = True) -> dict:
    """Deterministic hand-development predicates (rules facts, not beliefs).

    Tenpai hands should use the exact yaku card of :mod:`belief.ownvalue`;
    this function answers "which families are still possible" for any hand
    (used on shanten >= 1 states and as a display aid).  ``tanyao`` /
    ``honitsu`` / ``chinitsu`` / ``chiitoi`` / ``toitoi`` / ``yakuhai`` are
    *possibility* predicates -- they never claim a yaku will be scored.
    """
    _ensure_mahjong_import()
    from mahjong.shanten import Shanten
    from mahjong.utils import build_dora_count_map

    v = np.asarray(v, dtype=np.int64)
    if melds is None and snap is not None and seat is not None:
        melds = [(k, tuple(t)) for k, t in
                 snap.get("melds", [[]] * 4)[int(seat)]]
    melds = [(str(k), tuple(int(t) for t in tiles))
             for k, tiles in (melds or [])]
    full = _full_counts(v, melds, v_has_melds=bool(v_has_melds))
    meta = snap.get("round_meta") or [0] * 8 if snap is not None else [0] * 8
    oya = int(meta[3]) if len(meta) > 3 else 0
    bakaze = int(meta[1]) if len(meta) > 1 else 0
    suits = {int(k) // 9 for k in range(27) if full[k] > 0}
    honors = bool(full[27:].any())
    terminals = int(sum(full[k] for k in (0, 8, 9, 17, 18, 26)))
    pairs = int(sum(1 for k in range(NUM_TYPES) if full[k] >= 2))
    triplet_sets = 0
    for kind, _tiles in melds:
        if str(kind) in ("pon", "kan_open", "kan_added", "kan_closed"):
            triplet_sets += 1
    chiitoi_shanten = None
    if closed and not melds:
        chiitoi_shanten = int(Shanten().calculate_shanten(
            v.tolist(), use_chiitoitsu=True, use_kokushi=False))
    fh = _functional_honors(snap, seat) if snap is not None else frozenset()
    yakuhai = any(int(full[t]) >= 2 for t in fh) if fh else False
    yakuhai_triplet = any(int(full[t]) >= 3 for t in fh) if fh else False
    yakuhai_single = any(int(full[t]) == 1 for t in fh) if fh else False
    for kind, tiles in melds:
        if str(kind) in ("pon", "kan_open", "kan_added", "kan_closed") \
                and tiles and fold_tile(int(tiles[0])) in fh:
            yakuhai = True
            yakuhai_triplet = True
    suit_counts = [int(sum(int(full[s * 9 + r]) for r in range(9)))
                   for s in range(3)]
    honours_n = int(sum(int(full[k]) for k in range(27, 34)))
    best_suit = (max(range(3), key=lambda s: suit_counts[s])
                 if any(suit_counts) else None)
    off_suit_count = (int(sum(suit_counts) + int(honours_n)
                         - (suit_counts[best_suit] if best_suit is not None
                            else 0)))
    dora = 0
    if dora_inds:
        dmap = build_dora_count_map(list(dora_inds))
        dora = int(sum(c * int(full[k]) for k, c in dmap.items()
                       if 0 <= k < NUM_TYPES))
    return {
        "open": bool(melds),
        "n_melds": len(melds),
        "suits": sorted(suits),
        "has_honors": honors,
        "terminals": terminals,
        "tanyao": bool(terminals == 0 and not honors),
        "honitsu": bool(len(suits) <= 1),
        "chinitsu": bool(len(suits) == 1 and not honors),
        "chiitoi_shanten": chiitoi_shanten,
        "chiitoi_possible": bool(chiitoi_shanten is not None
                                 and chiitoi_shanten <= 2),
        "toitoi_material": bool(pairs + triplet_sets >= 3),
        "toitoi_distance": int(max(0, 4 - (pairs + triplet_sets))),
        "yakuhai_pair": bool(yakuhai),
        "yakuhai_triplet": bool(yakuhai_triplet),
        "yakuhai_single": bool(yakuhai_single),
        "best_suit": (None if best_suit is None else int(best_suit)),
        "off_suit_count": int(off_suit_count),
        "dora": int(dora),
        "aka": int(aka_count),
        "distinct_types": int(sum(1 for k in range(NUM_TYPES) if v[k] > 0)),
        "pairs": pairs,
        "triplet_sets": triplet_sets,
        # M8.6 inputs for the general yaku-plan projection.  ``melds`` is the
        # normalised declared-meld list, and the round wind / seat give the
        # exact double-East / double-South / double-West yakuhai han.
        "melds": melds,
        "seat": (int(seat) if seat is not None else None),
        "oya": int(oya), "bakaze": int(bakaze),
        "r34": (list(int(x) for x in r34) if r34 is not None else None),
        "v_has_melds": bool(v_has_melds),
    }


def ron_blocked(snap: dict, seat: int, waits, extra=()) -> list:
    """Wait tiles that cannot be ronned (own river furiten; rules fact).

    A tile in *our own* river blocks ron on the whole hand (permanent
    furiten); ``extra`` adds the tile about to be discarded, so a discard
    that is itself a wait is flagged as the furiten it creates.  Temporary
    furiten (passing on a ron) needs the event stream and is a separate note.
    """
    river = {fold_tile(e[0]) for e in snap.get("rivers", [[]] * 4)[int(seat)]}
    river |= {fold_tile(int(x)) for x in extra}
    return sorted(set(int(k) for k in waits) & river)


def _own_dora_counts(snap: dict, seat: int) -> dict:
    """Public dora map + the red fives this hand can discard.

    ``handvalue.dora_map`` is the single source of truth for indicator ->
    dora; the local import avoids the ``ownhand -> handvalue -> ownhand``
    module cycle at import time.  Red fives are marked as dora of their type
    so the value-tile tie-break also protects an aka discard.
    """
    counts: dict = {}
    try:
        from .handvalue import dora_map
        from .waits import type_to_136

        inds = [type_to_136(int(t)) for t in snap.get("dora_revealed", [])]
        counts = {int(k): int(v) for k, v in dora_map(inds).items()}
    except Exception:                    # pragma: no cover - defensive
        counts = {}
    c37 = (snap.get("concealed_counts37") or [{}] * 4)[int(seat)]
    for k, r in ((4, 34), (13, 35), (22, 36)):
        if int(c37.get(r, 0) or 0) > 0:
            counts[int(k)] = max(1, int(counts.get(int(k), 0) or 0))
    return counts


def discard_options(snap: dict, seat: int, r34=None, *,
                    dora_counts: dict | None = None,
                    value_tiles: bool = False,
                    with_blocks: bool = True) -> dict:
    """Per-discard structural analysis of the observer's 14/15-tile hand.

    Each legal concealed discard yields the shanten of the 13-tile remainder
    (14-tile hand) or of the 14-tile remainder (15-tile post-claim state,
    where waits are not yet defined).  Deterministic rule-engine output; no
    yaku evaluation.  Red/black fives are distinct options (``key`` /
    ``is_red``); the structure is identical, the win value is not.

    M12: every option also carries ``block`` -- the book's five-block /
    chiitoi / kokushi break analysis (``blocks.discard_effects``).  It is
    additive metadata: shanten, waits and ukeire are unchanged.
    ``with_blocks=False`` skips that metadata for callers that only need
    shanten/waits (the scanner); the default output is unchanged.
    """
    seat = int(seat)
    total = hand_total(snap, seat)
    if total not in (14, 15):
        return {"available": False, "total": total, "reason":
                "the observer's hand is not a pre-discard 14/15-tile hand"}
    if not with_blocks:
        dora_counts = dora_counts or {}
    elif dora_counts is None:
        dora_counts = (_own_dora_counts(snap, seat) if value_tiles else {})
    sh_cls = _shanten_calculator()
    v = effective_hand(snap, seat)
    closed = is_closed(snap, seat)
    melds = _meld_objects(snap, seat) if not closed else []
    meta = snap.get("round_meta") or [0] * 8
    oya = int(meta[3]) if len(meta) > 3 else 0
    bakaze = int(meta[1]) if len(meta) > 1 else 0
    # a 15-tile post-claim state has no shanten yet (the next discard is still
    # required); only the 14-tile pre-discard hand gets a before-shanten.
    sh_before = _shanten(v, closed, sh_cls) if total == 14 else None
    struct_before = (blocks.best_structure(
        v, closed=closed, shanten=sh_before, r34=r34, seat=seat, oya=oya,
        bakaze=bakaze) if with_blocks else None)
    structure = {}
    for k in range(NUM_TYPES):
        if int(v[k]) <= 0:
            continue
        w = v.copy()
        w[int(k)] -= 1
        after = int(w.sum())
        if after == 13:
            info = waits_of_hand(w, closed, sh_cls, r34=r34)
            useful = info["waits"] if info["waits"] else info["improving"]
            structure[k] = {
                "after_total": 13,
                "shanten": info["shanten"], "tenpai": info["tenpai"],
                "waits": info["waits"], "improving": info["improving"],
                "availability": info["availability"], "waits_defined": True,
                "n_waits": info["n_waits"],
                "n_improving": info["n_improving"],
                "ukeire_unseen": info["ukeire_unseen"],
                "shapes": wait_shapes(w, info["waits"], melds=melds)
                if info["waits"] else {},
                "furiten": ron_blocked(snap, seat, useful, extra=(k,)),
            }
        else:  # 15-tile post-claim state -> 14-tile remainder
            sh = _shanten(w, closed, sh_cls)
            structure[k] = {
                "after_total": after, "shanten": int(sh),
                "tenpai": False, "waits": [], "improving": [],
                "availability": {}, "waits_defined": False,
                "n_waits": 0, "n_improving": 0, "ukeire_unseen": None,
                "shapes": {}, "furiten": [],
                "note": "a further discard is required before waits exist",
            }
        if not with_blocks:
            continue
        # M12 tile logic: additive block metadata (never changes shanten or
        # ukeire).  ``before`` is the pre-discard 14/15-tile structure; the
        # after structure is the 13/14-tile remainder.
        six = structure[k].get("shanten")
        struct_after = blocks.best_structure(
            w, closed=closed, shanten=six, r34=r34, seat=seat, oya=oya,
            bakaze=bakaze)
        blk = blocks.discard_effects(
            v, w, k, before=struct_before, after=struct_after,
            closed=closed, shanten_before=sh_before, shanten_after=six,
            r34=r34, seat=seat, oya=oya, bakaze=bakaze,
            dora_counts=dora_counts, value_tiles=value_tiles)
        structure[k].update({
            "block": blk,
            "block_key_after": struct_after.get("key"),
            "block_score_after": float(struct_after.get("block_score") or 0.0),
            "n_blocks_after": int(struct_after.get("n_blocks") or 0),
            "special_after": struct_after.get("special"),
            "special_candidates": struct_after.get("special_candidates") or [],
        })
    options = []
    for variant in discard_variants(snap, seat):
        k = int(variant["tile"])
        if k not in structure:
            continue
        opt = {"tile": k, "key": int(variant["key"]),
               "is_red": bool(variant["is_red"])}
        opt.update(structure[k])
        options.append(opt)
    options.sort(key=lambda o: (o["shanten"], o["tile"], o["is_red"]))
    return {"available": True, "total": total, "closed": bool(closed),
            "options": options, "red_note":
            "red fives are distinct discard options here (key / is_red); the "
            "structure is identical, the win value differs by aka dora"}
