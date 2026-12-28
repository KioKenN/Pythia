"""Public facts for the board -- straight from one round's snapshots.

``ingest.browser.LogBrowser`` owns navigation (log -> game -> round -> step);
this module only turns one pre-discard snapshot into the compact dictionaries
the board, the header and the timeline render: rivers, melds, dora, riichi
flags, hand sizes and the observer's own concealed tiles.  The pending discard
(``target_tile``) stays privileged and only surfaces through the panel's
opt-in ``actual`` field; the settlement comes from ``LogBrowser.round_summary``.

Pure python: no model, no JAX, no files.
"""

from __future__ import annotations

from belief import paths  # noqa: F401  (sys.path bootstrap)
from belief.events import TSUMO

from .tiles import seat_wind_label

__all__ = [
    "RED_TO_TYPE", "step_facts", "round_header", "own_hand_tiles",
    "drawn_tile",
]

RED_TO_TYPE = {34: 4, 35: 13, 36: 22}  # red five -> folded tile type
_WINDS = ("East", "South", "West", "North")
_ROUND_WINDS = ("E", "S", "W", "N")


def _fold(tile: int) -> int:
    t = int(tile)
    return RED_TO_TYPE.get(t, t)


# ---------------------------------------------------------------------- #
# fast-lane facts (public information only)
# ---------------------------------------------------------------------- #
def own_hand_tiles(snap: dict, seat: int) -> list:
    """Observer's concealed tiles as explicit ids (sorted, reds after fives)."""
    cnt = snap["concealed_counts37"][int(seat)]
    tiles = []
    for k in range(34):
        tiles.extend([k] * int(cnt.get(k, 0)))
    for red in RED_TO_TYPE:
        tiles.extend([red] * int(cnt.get(red, 0)))
    tiles.sort(key=lambda t: (_fold(t), t))
    return tiles


def drawn_tile(snap: dict, seat: int):
    """Tile the seat just drew when it is their pending discard (else None).

    Read from the observer's own public event prefix: a draw that is not yet
    followed by that seat's discard.  Only meaningful for the observer's own
    concealed hand (which is why the board highlights it only there).
    """
    seat = int(seat)
    for ev in reversed(snap.get("events_prefix") or []):
        t, actor = int(ev[0]), int(ev[1])
        if actor != seat:
            continue
        if t == TSUMO:
            return int(ev[3])
        return None  # a discard or a call means no pending draw
    return None


def step_facts(snap: dict, observer: int) -> dict:
    """One snapshot -> the compact facts the board renders.

    Public information only: rivers, melds, dora, riichi flags, hand sizes and
    the observer's own concealed tiles.  The pending discard
    (``snap['target_tile']``) is deliberately absent -- it is privileged and
    only ever surfaces through the panel's opt-in ``actual`` field.
    """
    o = int(observer)
    meta = snap.get("round_meta") or [0, 0, 0, 0, 0, 0, 0, 0]
    oya = int(meta[3])
    rivers = []
    for p in range(4):
        rivers.append([{"tile": int(t), "tsumogiri": bool(tg),
                        "riichi": bool(ri), "claimed": bool(cl)}
                       for t, tg, ri, cl in snap["rivers"][p]])
    melds = []
    for p in range(4):
        melds.append([{"kind": str(kind), "tiles": [int(t) for t in tiles]}
                      for kind, tiles in snap["melds"][p]])
    actor = snap.get("target_actor")
    return {
        "step": int(snap.get("step_idx", snap.get("turn", 0))),
        "observer": o,
        "live_draws": int(snap["live_draws"]),
        "calls": int(snap["calls"]),
        "oya": oya,
        "winds": [seat_wind_label(p, oya) for p in range(4)],
        "dora": [int(t) for t in snap["dora_revealed"]],
        "rivers": rivers,
        "melds": melds,
        "sizes": [int(s) for s in snap["concealed_sizes"]],
        "n_kan": [int(n) for n in snap["n_kan"]],
        "riichi_declared": [bool(x) for x in snap["riichi_declared"]],
        "riichi_accepted": [bool(x) for x in snap["riichi_accepted"]],
        "own": own_hand_tiles(snap, o),
        "own_red": [int(r) for r in sorted(RED_TO_TYPE)
                    if int(snap["concealed_counts37"][o].get(r, 0))],
        "drawn": drawn_tile(snap, o),
        # whose discard is pending is public knowledge (turn order); the tile
        # itself is not, which is why only this seat index is carried here
        "to_discard": None if actor is None or int(actor) < 0 else int(actor),
        "is_own_action": bool(actor is not None and int(actor) == o),
        "hand_size": int(snap["concealed_sizes"][o]),
    }


def round_header(meta: dict, observer: int) -> dict:
    """Round banner: 'E2 · 1 honba' plus seat-relative winds and scores."""
    o = int(observer) % 4
    oya = int(meta["oya"])
    return {
        "label": f"{_ROUND_WINDS[int(meta['bakaze']) % 4]}{int(meta['kyoku'])}",
        "kyoku": int(meta["kyoku"]),
        "bakaze": _ROUND_WINDS[int(meta["bakaze"]) % 4],
        "honba": int(meta["honba"]), "kyotaku": int(meta["kyotaku"]),
        "oya_relative": (oya - o) % 4,
        "dealer_wind": _WINDS[(oya - o) % 4],
        "scores_rel": [int(meta["scores"][(o + z) % 4]) for z in range(4)],
        "winds_rel": [_WINDS[z] for z in range(4)],
        "end_kind": int(meta["end_kind"]),
        "round_no": int(meta["round_no"]),
    }

