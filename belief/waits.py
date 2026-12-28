""" rules layer: opponent waits and legal-ron labels.

Deterministic rule-engine derivations, separate from the model.  The public
state is sufficient for public facts; the hidden hand is read only to produce
training labels and opt-in reveal information.

Definitions
-----------
* ``tenpai`` -- effective shanten == 0 (structural; yaku/furiten excluded,
  on the same virtual hand as ``concepts.effective_hand``);
* **structural wait** -- a tile type ``k`` whose addition to a 13-tile
  effective hand completes it (shanten becomes ``-1``);
* **legal ron** -- a structural wait on ``k`` whose winning hand has at least
  one yaku and is not blocked by furiten.  Yaku use the vendored pure-Python
  ``mahjong`` hand calculator; permanent, temporary and riichi furiten are
  applied by :func:`legal_ron`.

Two ``mahjong``-library conventions are critical:

1. chi meld tiles must be sorted by 34-type -- the divider assumes the first
   tile is the lowest.  The tracker stores melds in event order;
2. ``HandCalculator.estimate_hand_value`` expects the **full physical hand**
   (14 tiles, 15/16 with kans) in ``tiles``; melds are passed separately and
   the fourth kan tile is dead for shanten.
"""

from __future__ import annotations

import numpy as np

from . import paths  # noqa: F401
from .concepts import _ensure_mahjong_import, effective_hand
from .events import CHI, DAHAI, PON, REACH, REACH_ACCEPTED
from .prior import NUM_TYPES
from .tracker import OPEN_MELD_KINDS, RED_OF_TYPE

__all__ = [
    "meld_objects", "full_hand_counts", "structural_waits",
    "evaluate_ron", "legal_ron", "is_open_hand", "is_closed_hand",
    "type_to_136", "seat_pool", "exact_hand_ids", "ippatsu_state",
    "riichi_passed_types", "is_houtei_state",
    "MAX_LIVE_DRAWS",
]

MAX_LIVE_DRAWS = 70


def is_houtei_state(snap: dict) -> bool:
    """True when the live wall is exhausted (houtei / haitei territory).

    A kan draws its replacement tile from the dead wall, which is replenished
    from the live wall's far end, so **each kan removes one live-wall draw**:
    the round always has exactly ``MAX_LIVE_DRAWS`` draws in total, of which
    ``rinshan_draws`` come from the rinshan slots.  Testing
    ``live_draws >= 70`` alone (the pre-M7 code) misses the houtei discard of
    every kan round -- 8 of 10,100 ron events in the M7.0 gate, each under-paid
    by exactly one han.
    """
    return (int(snap.get("live_draws", 0))
            + int(snap.get("rinshan_draws", 0))) >= MAX_LIVE_DRAWS
_RED_FOLD = {int(v): int(k) for k, v in RED_OF_TYPE.items()}  # red id -> type

# 136-format ids of the red fives (the first physical copy of 5m/5p/5s).
AKA_136 = {4: 16, 13: 52, 22: 88}
# tracker red tile id (34/35/36) -> its folded 34-type
RED_TYPE = {34: 4, 35: 13, 36: 22}
_CALLISH = (2, 3, 4, 5, 6)  # chi, pon, daiminkan, ankan, kakan


def _fold(tile: int) -> int:
    t = int(tile)
    return _RED_FOLD.get(t, t)


def is_open_hand(snap: dict, seat: int) -> bool:
    """A hand with any open meld (a closed kan does not open the hand)."""
    return any(str(kind) in OPEN_MELD_KINDS
               for kind, _tiles in snap["melds"][int(seat)])


def is_closed_hand(snap: dict, seat: int) -> bool:
    return not is_open_hand(snap, seat)


def _shanten_cls():
    _ensure_mahjong_import()
    from mahjong.shanten import Shanten

    return Shanten()


def _closed_for_shanten(snap: dict, seat: int) -> bool:
    """Chiitoitsu/kokushi are closed-only; any declared kan disables them.

    A closed-kan hand cannot be chiitoitsu or kokushi anyway, so ``not melds``
    is the correct conservative flag for the shanten calculator even though
    the hand remains *closed* for yaku.
    """
    return not snap["melds"][int(seat)]


def _meld_type(kind: str):
    _ensure_mahjong_import()
    from mahjong.meld import Meld

    return {
        "chi": Meld.CHI,
        "pon": Meld.PON,
        "kan_open": Meld.KAN,
        "kan_closed": Meld.KAN,
        "kan_added": Meld.SHOUMINKAN,
    }.get(str(kind))


def meld_objects(snap: dict, seat: int) -> list:
    """Tracker melds -> sorted ``mahjong.meld.Meld`` objects (for yaku)."""
    _ensure_mahjong_import()
    from mahjong.meld import Meld

    out = []
    for kind, tiles in snap["melds"][int(seat)]:
        if str(kind) == "ron":
            continue
        mtype = _meld_type(kind)
        if mtype is None:
            continue
        types = sorted(_fold(t) for t in tiles)
        ids, seen = [], {}
        for t in types:
            j = seen.get(t, 0)
            ids.append(4 * t + j)
            seen[t] = j + 1
        out.append(Meld(mtype, ids, opened=(str(kind) != "kan_closed"),
                        who=int(seat)))
    return out


def full_hand_counts(snap: dict, seat: int) -> np.ndarray:
    """Concealed + all meld tiles (kan = 4), folded to the 34 types.

    This is the physical hand expected by ``HandCalculator`` (14 tiles, or
    15/16 with kans).  It differs from ``effective_hand`` only by the dead
    fourth tile of a kan / added kan.
    """
    v = np.asarray(snap["hands34"][int(seat)], dtype=np.int64).copy()
    for kind, tiles in snap["melds"][int(seat)]:
        if str(kind) == "ron":
            continue
        for t in tiles:
            v[_fold(t)] += 1
    return v


def type_to_136(tile: int) -> int:
    """Tracker tile id (0-36, red fives 34/35/36) -> a 136-format tile id.

    A **black** five never receives the aka id (``16/52/88`` = the first
    physical copy of 5m/5p/5s): doing so would claim an aka dora the hand does
    not hold.  This is the single most important detail of the payment layer
    -- with a naive ``4*k`` mapping the recorded-payment match rate drops from
    99.3 % to 36 %.
    """
    t = int(tile)
    if t in RED_TYPE:
        return AKA_136[RED_TYPE[t]]
    if t in AKA_136:
        return 4 * t + 1
    return 4 * t


def seat_pool(snap: dict, seat: int) -> dict:
    """Physical 136 ids held by ``seat`` (concealed + meld tiles), by type.

    Red fives map to the aka ids; a type whose red copy is not held never
    contains the aka id.  Meld tiles are drawn from the **same** pool as the
    concealed tiles, so no physical id can be counted twice (counting a red
    twice is the second classic way to over-pay a hand).
    """
    seat = int(seat)
    counts37 = dict(snap["concealed_counts37"][seat])
    for kind, tiles in snap["melds"][seat]:
        if str(kind) == "ron":
            continue
        for t in tiles:
            counts37[int(t)] = counts37.get(int(t), 0) + 1
    black = [0] * NUM_TYPES
    red = [0] * NUM_TYPES
    for t, c in counts37.items():
        c = int(c)
        if c <= 0:
            continue
        if t in RED_TYPE:
            red[RED_TYPE[t]] += c
        elif 0 <= t < NUM_TYPES:
            black[t] += c
    pool = {}
    for k in range(NUM_TYPES):
        ids = [4 * k + j for j in range(4)]
        aka = AKA_136.get(int(k))
        if aka is not None:
            ids = [p for p in ids if p != aka]
            if red[k]:
                ids = [aka] + ids
        pool[int(k)] = ids[: black[k] + red[k]]
    return pool


def exact_hand_ids(pool: dict, snap: dict, seat: int,
                   win_tile: int, *, win_id: int | None = None) -> tuple:
    """``(tiles, win_tile, melds)`` for a ron on ``win_tile``.

    ``win_tile`` is a **tracker tile id** (0-36): pass 34/35/36 when the
    discarded tile is the red five, so the winning tile keeps its aka
    identity.  ``pool`` comes from :func:`seat_pool` and is not modified.
    ``tiles`` is the full physical hand (14 tiles, 15/16 with kans) plus the
    winning tile, exactly what ``HandCalculator`` expects; ``melds`` reuse the
    same physical ids (red fives preserved).  ``win_tile`` is ``None`` when no
    physical copy of the tile is available (a dead tile).

    ``win_id`` (Milestone 8) forces the **136-format id** of the winning
    tile -- needed for the red-five completion branch of the own-hand value,
    where the aka copy is not in our pool.  It must belong to ``win_tile``'s
    type; when it is somehow in our hand the normal free-copy logic wins.
    """
    _ensure_mahjong_import()
    from mahjong.meld import Meld

    seat = int(seat)
    p = {k: list(v) for k, v in pool.items()}
    hand = [x for k in range(NUM_TYPES) for x in p[k]]
    melds = []
    for kind, tiles in snap["melds"][seat]:
        if str(kind) == "ron":
            continue
        mtype = _meld_type(kind)
        if mtype is None:
            continue
        ids = []
        for t in sorted((int(v) for v in tiles), key=_fold):
            k = _fold(t)
            ids.append(p[k].pop() if p[k] else type_to_136(t))
        melds.append(Meld(mtype, ids, opened=(str(kind) != "kan_closed"),
                          who=seat))
    win = int(win_id) if win_id is not None else type_to_136(win_tile)
    if win in hand:            # a held copy cannot be the winning tile
        win = type_to_136(win_tile)
        if win in hand:
            k = win // 4
            aka = AKA_136.get(k)
            free = [4 * k + j for j in range(4)
                    if (4 * k + j) not in hand and (4 * k + j) != aka]
            win = free[0] if free else None
    return hand + ([win] if win is not None else []), win, melds


def ippatsu_state(events) -> tuple:
    """``(ippatsu, double_riichi)`` per seat from a public event prefix.

    Ippatsu lasts from the riichi acceptance until the player's next discard
    and is cancelled by any call (chi/pon/kan, including a closed kan).
    Double riichi is a riichi declared on the player's first discard with no
    prior call: both are public facts, so this is a rules derivation, not a
    belief.
    """
    ip = [False] * 4
    dbl = [False] * 4
    ndahai = [0] * 4
    calls = 0
    for ev in events or ():
        t = int(ev[0])
        a = int(ev[1])
        if t == DAHAI:
            if 0 <= a < 4:
                ip[a] = False
                ndahai[a] += 1
        elif t == REACH:
            if 0 <= a < 4 and calls == 0 and ndahai[a] == 0:
                dbl[a] = True
        elif t == REACH_ACCEPTED:
            if 0 <= a < 4:
                ip[a] = True
        elif t in _CALLISH:
            ip = [False] * 4
            calls += 1
    return ip, dbl


def riichi_passed_types(events) -> list:
    """Tile types each seat **passed on** after declaring riichi (public fact).

    A riichi hand is frozen at the declaration: no calls are allowed and an
    ankan may not change the wait, so the wait set can never change again.
    Every tile discarded by *another* seat after the declaration and not ronned
    therefore cannot be a wait of that player for the rest of the round -- it
    is **genbutsu**, whether or not it happened to be in the wait:

    * a winning tile that was declined makes the player permanently furiten,
      which kills the whole hand (so the tile is safe as well);
    * a tile that was not a wait can never become one (the hand is frozen).

    The cutoff is the **declaration event** (``reach``, before its acceptance):
    the hand is already frozen when the sideways tile is discarded, so tiles
    discarded between the two are safe too.  Tiles that were subsequently
    *called* are included -- a ron outranks a call, so passing on one is the
    same public fact.

    Returns four ``frozenset``s indexed by absolute seat (empty for a seat that
    has not declared riichi).  This is the rule-layer deduction behind the
    ``genbutsu`` class in :mod:`belief.defense` and the danger-stack rule mask
    in :meth:`belief.model_hist.HistModel.danger_from_outputs`; it is *not* a
    model belief.
    """
    evs = list(events or ())
    cut = [None] * 4
    passed = [set() for _ in range(4)]
    for i, ev in enumerate(evs):
        t, a = int(ev[0]), int(ev[1])
        if t in (REACH, REACH_ACCEPTED) and 0 <= a < 4 and cut[a] is None:
            cut[a] = i
    if any(c is not None for c in cut):
        for i, ev in enumerate(evs):
            if int(ev[0]) != DAHAI:
                continue
            actor = int(ev[1])
            k = _fold(ev[3])
            for seat in range(4):
                if seat != actor and cut[seat] is not None and i > cut[seat]:
                    passed[seat].add(k)
    return [frozenset(s) for s in passed]


def _to_136(counts, extra_tile: int | None = None):
    """34 counts (+ one winning tile) -> (tiles list, win tile id)."""
    counts = np.asarray(counts, dtype=np.int64)
    used = {k: 0 for k in range(NUM_TYPES)}
    tiles = []
    for k in range(NUM_TYPES):
        for _ in range(int(counts[k])):
            if used[k] >= 4:
                raise ValueError(f"more than four copies of type {k}")
            tiles.append(4 * k + used[k])
            used[k] += 1
    win = None
    if extra_tile is not None:
        k = int(extra_tile)
        if used[k] >= 4:
            return None, None
        win = 4 * k + used[k]
        tiles.append(win)
    return tiles, win


def structural_waits(snap: dict, seat: int, sh_cls=None) -> dict:
    """Structural waits of a 13-tile effective hand (rule derivation).

    ``available`` is false for a 14/15-tile pre-discard hand: the target actor
    must discard first, so a wait set is not yet defined.  A 13-tile hand is
    the normal non-actor state.
    """
    seat = int(seat)
    v = effective_hand(snap, seat)
    total = int(v.sum())
    if total != 13:
        return {"available": False, "total": total, "shanten": None,
                "tenpai": False, "waits": [],
                "reason": f"effective hand has {total} tiles, waits need 13"}
    sh_cls = sh_cls or _shanten_cls()
    closed = _closed_for_shanten(snap, seat)
    sh = int(sh_cls.calculate_shanten(
        v.tolist(), use_chiitoitsu=closed, use_kokushi=closed))
    waits = []
    if sh == 0:
        for k in range(NUM_TYPES):
            if int(v[k]) >= 4:
                continue
            w = v.copy()
            w[k] += 1
            if int(sh_cls.calculate_shanten(
                    w.tolist(), use_chiitoitsu=closed,
                    use_kokushi=closed)) == -1:
                waits.append(int(k))
    return {"available": True, "total": 13, "shanten": sh,
            "tenpai": bool(sh == 0), "waits": waits}


def _hand_config(snap: dict, seat: int, *, is_houtei: bool,
                 is_chankan: bool, is_ippatsu: bool = False,
                 is_daburu_riichi: bool = False, tsumi_number: int = 0,
                 kyoutaku_number: int = 0, is_tsumo: bool = False,
                 is_haitei: bool = False, assume_riichi: bool = False):
    """``HandConfig`` for a ron (default) or a tsumo by ``seat``.

    The M6 legality path uses the defaults (no ippatsu / honba / pot), which
    keeps its labels bit-identical; the M7 payment path supplies the public
    flags (ippatsu, double riichi, honba) and the pot so the score matches
    the recorded delta.  ``is_tsumo`` / ``is_haitei`` are Milestone-8 own-hand
    value inputs and default off, so every pre-M8 caller is unchanged.
    """
    _ensure_mahjong_import()
    from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules

    meta = snap.get("round_meta") or [0] * 8
    oya = int(meta[3])
    bakaze = int(meta[1])
    open_hand = is_open_hand(snap, seat)
    riichi = bool(snap.get("riichi_accepted", [False] * 4)[int(seat)]
                  or snap.get("riichi_declared", [False] * 4)[int(seat)])
    if assume_riichi and not open_hand:
        riichi = True
    return HandConfig(
        is_tsumo=bool(is_tsumo),
        is_riichi=bool(riichi and not open_hand),
        is_ippatsu=bool(is_ippatsu and riichi and not open_hand),
        is_daburu_riichi=bool(is_daburu_riichi and riichi and not open_hand),
        is_houtei=bool(is_houtei),
        is_haitei=bool(is_haitei),
        is_chankan=bool(is_chankan),
        player_wind=27 + (int(seat) - oya) % 4,
        round_wind=27 + bakaze,
        tsumi_number=int(tsumi_number),
        kyoutaku_number=int(kyoutaku_number),
        options=OptionalRules(has_open_tanyao=True, has_aka_dora=True,
                              kiriage=False),
    )


def evaluate_ron(snap: dict, seat: int, tile: int, *,
                 r34=None, furiten_perm: bool | None = None,
                 furiten_temp: bool = False, riichi_furiten: bool = False,
                 is_houtei: bool | None = None, is_chankan: bool = False,
                 wait_info: dict | None = None,
                 exact_ids: bool = False, win_tile: int | None = None,
                 dora_indicators=None, ura_dora_indicators=None,
                 is_ippatsu: bool = False, is_daburu_riichi: bool = False,
                 tsumi_number: int = 0, kyoutaku_number: int = 0,
                 is_tsumo: bool = False, is_haitei: bool = False,
                 win_id: int | None = None,
                 assume_riichi: bool = False) -> tuple:
    """Evaluate a win by ``seat`` on 34-type ``tile`` (ron, or tsumo).

    Returns ``(response, reason)`` where ``response`` is the
    ``mahjong`` ``HandResponse`` (``None`` when the win is illegal).  This is
    the **single** code path behind :func:`legal_ron` (M6 legality) and
    ``payments.payment_on_ron`` (M7 value): the M7 layer needs the han / fu /
    cost of exactly the hand M6 declared legal.

    ``exact_ids=True`` builds the physical 136-id hand (red fives preserved)
    and is required for a correct score; the default reproduces the M6
    legality arithmetic.  ``dora_indicators`` / ``ura_dora_indicators`` are
    136-format ids; dora never affects legality, only the value.  The
    ``is_ippatsu`` / ``is_daburu_riichi`` / ``tsumi_number`` /
    ``kyoutaku_number`` arguments are public facts supplied by the caller
    (defaults keep the M6 label bit-identical).

    ``is_tsumo`` / ``is_haitei`` are the Milestone-8 own-hand value inputs:
    a tsumo skips the furiten checks (furiten blocks ron only) and uses the
    tsumo score split; both default off so every pre-M8 result is unchanged.
    """
    seat = int(seat)
    k = int(tile)
    if not (0 <= k < NUM_TYPES):
        return None, "bad tile"
    info = wait_info if wait_info is not None else structural_waits(snap, seat)
    if not info["available"]:
        return None, info.get("reason", "waits undefined")
    if not info["tenpai"]:
        # ``wait_on_tile`` reports a one-tile shorthand whose ``tenpai`` means
        # "this tile completes the hand"; its reason distinguishes that from a
        # hand that is not tenpai at all, and the panel has to be able to say
        # "not one of their waits" (a tile that is merely passed is *not*
        # furiten -- see ``riichi_passed_types``)
        return None, info.get("reason") or "not tenpai"
    if k not in set(info["waits"]):
        return None, "not a wait"
    if r34 is not None and int(np.asarray(r34)[k]) <= 0:
        return None, "dead tile"
    if not is_tsumo:                     # furiten blocks ron only
        if furiten_temp:
            return None, "temporary furiten"
        if riichi_furiten:
            return None, "riichi furiten"
        if furiten_perm is None:
            river = {_fold(e[0]) for e in snap["rivers"][seat]}
            furiten_perm = k in river
        if furiten_perm:
            return None, "furiten"
        if is_houtei is None:
            is_houtei = is_houtei_state(snap)
    else:
        is_houtei = False
    try:
        _ensure_mahjong_import()
        from mahjong.hand_calculating.hand import HandCalculator

        if exact_ids or dora_indicators is not None \
                or ura_dora_indicators or win_tile is not None:
            pool = seat_pool(snap, seat)
            tiles, win, melds = exact_hand_ids(
                pool, snap, seat,
                int(win_tile) if win_tile is not None else int(k),
                win_id=win_id)
            if win is None:
                return None, "no copy for win tile"
        else:
            full = full_hand_counts(snap, seat)
            tiles, win = _to_136(full, extra_tile=k)
            if tiles is None:
                return None, "no copy for win tile"
            melds = meld_objects(snap, seat)
        if dora_indicators is None:
            dora_indicators = []
        if ura_dora_indicators is None:
            ura_dora_indicators = []
        res = HandCalculator.estimate_hand_value(
            tiles, win, melds=melds,
            dora_indicators=list(dora_indicators),
            ura_dora_indicators=list(ura_dora_indicators),
            config=_hand_config(
                snap, seat, is_houtei=bool(is_houtei),
                is_chankan=bool(is_chankan), is_ippatsu=bool(is_ippatsu),
                is_daburu_riichi=bool(is_daburu_riichi),
                tsumi_number=int(tsumi_number),
                kyoutaku_number=int(kyoutaku_number),
                is_tsumo=bool(is_tsumo), is_haitei=bool(is_haitei),
                assume_riichi=bool(assume_riichi)))
        if res.error is None:
            return res, "ok"
        if res.error == HandCalculator.ERR_NO_YAKU:
            return None, "no yaku"
        return None, str(res.error)
    except Exception as exc:  # pragma: no cover - defensive
        return None, f"rules error: {exc}"


def legal_ron(snap: dict, seat: int, tile: int, *,
              r34=None, furiten_perm: bool | None = None,
              furiten_temp: bool = False, riichi_furiten: bool = False,
              is_houtei: bool | None = None,
              is_chankan: bool = False, wait_info: dict | None = None) -> tuple:
    """``(legal, reason)`` for a ron by ``seat`` on 34-type ``tile``.

    ``legal`` is true only for a structural wait with a yaku and no furiten.
    ``r34`` (unseen copies) is optional; when given, a dead tile is illegal.
    Permanent furiten is auto-detected from the player's own river unless
    ``furiten_perm`` is supplied by a full-round tracker.  ``wait_info``
    accepts a precomputed ``structural_waits``/``wait_on_tile`` result (the
    caller already knows the hand is unchanged); omitting it costs one
    ``structural_waits`` derivation.

    Thin wrapper over :func:`evaluate_ron` -- the legality labels are
    unchanged by the M7 payment work.
    """
    res, why = evaluate_ron(
        snap, seat, tile, r34=r34, furiten_perm=furiten_perm,
        furiten_temp=furiten_temp, riichi_furiten=riichi_furiten,
        is_houtei=is_houtei, is_chankan=is_chankan, wait_info=wait_info)
    return (res is not None), why
