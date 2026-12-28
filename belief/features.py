"""Explicit per-tile features from the public state.

One feature row per tile type ``k`` (34 rows), built **only** from the
observer-view fields of a tracker snapshot plus ``prior.public_view`` facts.
Privileged fields (``hands34``, ``wall34``, ...) are never read here, so the
feature builder is leakage-free by construction.

Feature groups:

* **visibility** -- own/visible/unseen counts, per-opponent river and meld
  counts, dora-indicator count, dora/adjacency flags;
* **timing** -- river-distance since the opponent's last discard of the type,
  discard counts before/after riichi, tedashi/tsumogiri counts, last-discard
  tsumogiri flag, early-discard and discard-while-open flags;
* **traditional concepts** -- per-opponent suji and genbutsu status, neighbour
  visibility, suit/honor concentration of each opponent's visible tiles,
  open/closed status, call/kan/riichi state;
* **structure** -- suit/rank/honor/terminal/five encodings and neighbour
  visibility;
* **position context** -- hand/wall capacities, unseen total, turn, live-wall
  draws, calls, riichi sticks, kans.

Regions are turn-relative to the observer (shimocha = +1, toimen = +2,
kamicha = +3): region ``z`` rows index seat ``(observer + z + 1) % 4`` for
``z < 3``; region 3 is the hidden wall.  Every row carries *all three*
opponents' feature blocks; the four per-region GBMs pick the columns they
need (which also keeps one shared feature builder for all regions).
"""

from __future__ import annotations

import numpy as np

from . import paths  # noqa: F401
from .prior import NUM_TYPES

__all__ = [
    "FEATURE_NAMES", "N_FEATURES", "N_OPPO_FEATURES", "tile_features",
    "fold_type",
]

# red tile ids -> type fold (34=5mr, 35=5pr, 36=5sr)
_RED_FOLD = {34: 4, 35: 13, 36: 22}
_DIST_MISSING = -1.0  # sentinel: opponent never discarded this type
_NO_RIICHI = -1.0     # sentinel for last_was_tsumogiri when never discarded

GLOBAL_FEATURES = [
    "own_cnt", "visible_cnt", "r_unseen",
    "dora_ind_cnt", "is_dora", "is_dora_adj",
    "suit_id", "rank", "is_honor", "is_terminal", "is_five",
    "vis_m1", "vis_p1",
    "wall_cap", "hand_cap", "unseen_total",
    "turn", "live_draws", "calls_total", "riichi_sticks", "kans_total",
]

OPPO_FEATURES = [
    "riv_cnt", "meld_cnt",
    "last_disc_dist", "disc_before_riichi", "disc_after_riichi",
    "tedashi_cnt", "tsumogiri_cnt", "last_was_tsumogiri",
    "suji", "genbutsu", "riv_m1", "riv_p1",
    "early_disc", "disc_open",
    "suit_frac", "honor_frac", "is_open", "n_melds", "n_kan",
    "river_len", "riichi_state",
]
N_OPPO_FEATURES = len(OPPO_FEATURES)

FEATURE_NAMES = GLOBAL_FEATURES + [f"o{z + 1}_{name}"
                                   for z in range(3) for name in OPPO_FEATURES]
N_FEATURES = len(FEATURE_NAMES)

OPEN_MELD_KINDS = ("chi", "pon", "kan_open", "kan_added")


def fold_type(tile: int) -> int:
    """Tile id 0-36 -> 34-type (reds folded into their five)."""
    t = int(tile)
    return t if t < 34 else _RED_FOLD[t]

def _suji_safe(river_types: set, k: int) -> float:
    """1.0 when k is two-sided-suji-safe vs this river (1-4-7 / 2-5-8 / 3-6-9)."""
    if k >= 27:
        return 0.0
    r = k % 9  # 0-based rank
    if r <= 2:
        need = [r + 3]
    elif r >= 6:
        need = [r - 3]
    else:
        need = [r - 3, r + 3]
    return 1.0 if all((r0 + 9 * (k // 9)) in river_types for r0 in need) else 0.0


def _dora_flags(dora_ind_types: list, k: int) -> tuple:
    """(indicator count of k, k is dora, k adjacent to a dora)."""
    cnt = sum(1 for d in dora_ind_types if d == k)
    if cnt:
        return cnt, 1.0, 1.0
    for d in dora_ind_types:
        if d >= 27:
            continue
        if d // 9 == k // 9 and abs(d % 9 - k % 9) <= 2:
            return 0, 1.0, 1.0
    return 0, 0.0, 0.0


def tile_features(snap: dict, view: dict, observer: int) -> np.ndarray:
    """(34, N_FEATURES) float32 feature matrix from the public state only."""
    X = np.zeros((NUM_TYPES, N_FEATURES), dtype=np.float32)
    g = {name: i for i, name in enumerate(GLOBAL_FEATURES)}

    visible = np.asarray(view["visible37"][:34], dtype=np.float32)
    own37 = snap["concealed_counts37"][observer]
    own = np.zeros(NUM_TYPES, dtype=np.float32)
    for v in range(34):
        own[v] = own37[v] + (own37[_RED_FOLD[v]] if v in _RED_FOLD else 0)
    dora_ind = [fold_type(t) for t in snap["dora_revealed"]]
    dora_cnt = np.zeros(NUM_TYPES, dtype=np.float32)
    is_dora = np.zeros(NUM_TYPES, dtype=np.float32)
    dora_adj = np.zeros(NUM_TYPES, dtype=np.float32)
    for k in range(NUM_TYPES):
        c, isd, adj = _dora_flags(dora_ind, k)
        dora_cnt[k], is_dora[k], dora_adj[k] = c, isd, adj

    suit = np.zeros(NUM_TYPES, dtype=np.float32)
    rank = np.zeros(NUM_TYPES, dtype=np.float32)
    honor = np.zeros(NUM_TYPES, dtype=np.float32)
    terminal = np.zeros(NUM_TYPES, dtype=np.float32)
    five = np.zeros(NUM_TYPES, dtype=np.float32)
    vis_m1 = np.zeros(NUM_TYPES, dtype=np.float32)
    vis_p1 = np.zeros(NUM_TYPES, dtype=np.float32)
    for k in range(NUM_TYPES):
        s, r = k // 9, k % 9
        suit[k] = s
        honor[k] = 1.0 if k >= 27 else 0.0
        if k < 27:
            rank[k] = r + 1
            terminal[k] = 1.0 if r in (0, 8) else 0.0
            five[k] = 1.0 if r == 4 else 0.0
            if r >= 1:
                vis_m1[k] = visible[k - 1]
            if r <= 7:
                vis_p1[k] = visible[k + 1]

    X[:, g["own_cnt"]] = own
    X[:, g["visible_cnt"]] = visible
    X[:, g["r_unseen"]] = np.asarray(view["r34"], dtype=np.float32)
    X[:, g["dora_ind_cnt"]] = dora_cnt
    X[:, g["is_dora"]] = is_dora
    X[:, g["is_dora_adj"]] = dora_adj
    X[:, g["suit_id"]] = suit
    X[:, g["rank"]] = rank
    X[:, g["is_honor"]] = honor
    X[:, g["is_terminal"]] = terminal
    X[:, g["is_five"]] = five
    X[:, g["vis_m1"]] = vis_m1
    X[:, g["vis_p1"]] = vis_p1

    # position context
    caps = view["caps"]
    X[:, g["wall_cap"]] = caps[3]
    X[:, g["hand_cap"]] = sum(caps[:3])
    X[:, g["unseen_total"]] = view["unseen_total"]
    X[:, g["turn"]] = snap.get("step_idx", snap.get("turn", 0))
    X[:, g["live_draws"]] = snap["live_draws"]
    X[:, g["calls_total"]] = snap["calls"]
    X[:, g["riichi_sticks"]] = sum(bool(b) for b in snap["riichi_accepted"])
    X[:, g["kans_total"]] = sum(snap["n_kan"])

    for z in range(3):
        base = len(GLOBAL_FEATURES) + z * N_OPPO_FEATURES
        _fill_opponent(X, base, snap, (observer + z + 1) % 4)

    assert np.isfinite(X).all()
    return X


def _fill_opponent(X: np.ndarray, base: int, snap: dict, seat: int) -> None:
    """Fill one opponent's feature block for all 34 rows."""
    riichi_ix = snap["riichi_river_ix"][seat]
    melds = snap["melds"][seat]
    n_open = sum(1 for kind, _t in melds if kind in OPEN_MELD_KINDS)

    riv = []  # (type, tsumogiri, riichi_cat, river_index)
                 # riichi_cat: 0 none, 1 before riichi, 2 at riichi, 3 after
    for i, entry in enumerate(snap["rivers"][seat]):
        tile, tg, _ri, claimed = entry[0], entry[1], entry[2], entry[3]
        if claimed:
            continue
        if riichi_ix < 0:
            cat = 0
        elif i < riichi_ix:
            cat = 1
        elif i == riichi_ix:
            cat = 2
        else:
            cat = 3
        riv.append((fold_type(tile), tg, cat, i))
    river_len = len(riv)

    riv_cnt = np.zeros(34)
    tedashi = np.zeros(34)
    tsumogiri = np.zeros(34)
    before_ri = np.zeros(34)
    after_ri = np.zeros(34)
    first_ix: dict = {}
    last_ix: dict = {}
    last_tg: dict = {}
    suit_counts = [0, 0, 0]
    total_tiles = 0
    for typ, tg, cat, i in riv:
        riv_cnt[typ] += 1
        if tg:
            tsumogiri[typ] += 1
        else:
            tedashi[typ] += 1
        if cat == 1:
            before_ri[typ] += 1
        elif cat == 3:
            after_ri[typ] += 1
        if typ not in first_ix:
            first_ix[typ] = i
        last_ix[typ] = i
        last_tg[typ] = tg
        if typ < 27:
            suit_counts[typ // 9] += 1
        total_tiles += 1

    riv_m1 = np.zeros(34)
    riv_p1 = np.zeros(34)
    for k in range(34):
        r = k % 9
        if k < 27:
            if r >= 1:
                riv_m1[k] = riv_cnt[k - 1]
            if r <= 7:
                riv_p1[k] = riv_cnt[k + 1]

    meld_cnt = np.zeros(34)
    for _kind, tiles in melds:
        for t in tiles:
            meld_cnt[fold_type(t)] += 1
    total_visible = riv_cnt.sum() + meld_cnt.sum()

    suit_frac = np.zeros(34)
    honor_frac = np.zeros(34)
    honor_tiles = total_tiles - sum(suit_counts)
    for k in range(34):
        if k >= 27:
            honor_frac[k] = honor_tiles / total_tiles if total_tiles else 0.0
        else:
            suit_frac[k] = (suit_counts[k // 9] / total_tiles) if total_tiles else 0.0

    river_types = {typ for typ, *_ in riv}
    declared = bool(snap["riichi_declared"][seat])
    accepted = bool(snap["riichi_accepted"][seat])
    riichi_state = 2.0 if accepted else (1.0 if declared else 0.0)

    for k in range(34):
        X[k, base + 0] = riv_cnt[k]
        X[k, base + 1] = meld_cnt[k]
        X[k, base + 2] = (river_len - 1 - last_ix[k]) if k in last_ix else _DIST_MISSING
        X[k, base + 3] = before_ri[k]
        X[k, base + 4] = after_ri[k]
        X[k, base + 5] = tedashi[k]
        X[k, base + 6] = tsumogiri[k]
        X[k, base + 7] = (last_tg[k] if k in last_ix else _NO_RIICHI)
        X[k, base + 8] = _suji_safe(river_types, k)
        X[k, base + 9] = 1.0 if k in last_ix else 0.0            # genbutsu
        X[k, base + 10] = riv_m1[k]
        X[k, base + 11] = riv_p1[k]
        X[k, base + 12] = 1.0 if (k in first_ix and first_ix[k] < 6) else 0.0
        # discard happened by a now-open player (conservative flag: melds are
        # visible only in aggregate, exact open-time is not reconstructed)
        X[k, base + 13] = 1.0 if (n_open and k in last_ix) else 0.0
        X[k, base + 14] = suit_frac[k]
        X[k, base + 15] = honor_frac[k]
        X[k, base + 16] = 1.0 if n_open else 0.0
        X[k, base + 17] = len(melds)
        X[k, base + 18] = snap["n_kan"][seat]
        X[k, base + 19] = river_len
        X[k, base + 20] = riichi_state
