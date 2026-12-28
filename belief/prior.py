"""Combinatorial capacity-only baseline.

For a position and an observer seat, the *public view* determines exactly:

* the unseen count per tile type, ``r_k`` (public facts, not learned),
* the four hidden-region capacities: the three opponents' concealed hand
  sizes and the hidden-wall capacity ``C_W = 136 - visible - hands``.

The baseline allocates unseen copies proportionally to capacity,

    M0[k, z] = r_k * C_z / U,      U = sum_z C_z,

and gives each region a full count distribution via the (marginal)
hypergeometric law of dealing ``r_k`` unseen tiles into capacities
``(C_0..C_3)``:

    P(n_{k,z} = c) = C(C_z, c) * C(U - C_z, r_k - c) / C(U, r_k)

This module is the minimum useful analysis product and the reference every
learned model must beat.  All quantities are exact arithmetic -- no learning.
"""

from __future__ import annotations

from math import comb

import numpy as np

from .tracker import RED_OF_TYPE

__all__ = [
    "N_REGIONS", "public_view", "capacity_prior", "count_distribution",
    "wait_stats",
]

# regions are turn-relative to the observer: shimocha = seat (o+1)%4 (plays
# after the observer), toimen = (o+2)%4, kamicha = (o+3)%4 (plays before).
N_REGIONS = 4
NUM_TYPES = 34
TOTAL_TILES = 136


def public_view(snap: dict, observer: int) -> dict:
    """Observer's visible facts from a tracker snapshot.

    Visible copies per tile type (a claimed river tile is counted once, in
    the meld it now belongs to), unseen counts per type ``r_k``, and the four
    hidden-region capacities.
    """
    RED_OF = RED_OF_TYPE
    own = snap["concealed_counts37"][observer]
    visible37 = [0] * 37
    for v in range(34):
        visible37[v] += own[v]
    for k, r in RED_OF.items():
        visible37[k] += own[r]
    for p in range(4):
        for tile, _tg, _ri, claimed in snap["rivers"][p]:
            if claimed:
                continue  # counted in the meld below
            tt = tile if tile < 34 else {34: 4, 35: 13, 36: 22}[tile]
            visible37[tt] += 1
        for _kind, tiles in snap["melds"][p]:
            for tile in tiles:
                tt = tile if tile < 34 else {34: 4, 35: 13, 36: 22}[tile]
                visible37[tt] += 1
    for tile in snap["dora_revealed"]:
        tt = tile if tile < 34 else {34: 4, 35: 13, 36: 22}[tile]
        visible37[tt] += 1

    r34 = [4 - visible37[v] for v in range(34)]
    red_visible = {}
    for k, r in RED_OF.items():
        red_visible[k] = (
            own[r] > 0
            or any(r in tiles for _k, tiles in sum(
                (snap["melds"][p] for p in range(4)), []))
            or any(e[0] == r and not e[3]
                   for p in range(4) for e in snap["rivers"][p])
            or r in snap["dora_revealed"]
        )
    r_red = [0 if red_visible[k] else 1 for k in (4, 13, 22)]

    # capacities: opponents' concealed sizes are public (13/14 - melded out);
    # ordered turn-relative: shimocha (+1), toimen (+2), kamicha (+3)
    o = observer
    cap_hands = [snap["concealed_sizes"][(o + i) % 4] for i in (1, 2, 3)]
    visible_total = sum(visible37)
    cap_wall = TOTAL_TILES - visible_total - sum(cap_hands)
    caps = cap_hands + [cap_wall]
    assert cap_wall >= 0, "negative hidden-wall capacity"
    return {
        "observer": observer,
        "visible37": visible37,
        "r34": r34,
        "r_red": r_red,
        "caps": caps,           # [opp_left, opp_across, opp_right, wall]
        "unseen_total": sum(caps),
    }


def capacity_prior(view: dict) -> np.ndarray:
    """M0 (34, 4): expected unseen copies per (tile type, region)."""
    r = np.asarray(view["r34"], dtype=np.float64)
    caps = np.asarray(view["caps"], dtype=np.float64)
    u = caps.sum()
    if u <= 0:
        return np.zeros((NUM_TYPES, N_REGIONS))
    return r[:, None] * caps[None, :] / u


def count_distribution(view: dict, k: int, z: int) -> np.ndarray:
    """P(n_{k,z} = c) for c = 0..4 (hypergeometric marginal), length-5 vector.

    Entries beyond min(r_k, C_z) are zero; the distribution is exact under
    the uniform allocation model.
    """
    r_k = int(view["r34"][k])
    c_z = int(view["caps"][z])
    u = int(view["unseen_total"])
    p = np.zeros(5)
    if r_k <= 0 or c_z <= 0 or u <= 0:
        p[0] = 1.0 if r_k == 0 else 0.0
        return p
    denom = comb(u, r_k)
    lo = max(0, r_k - (u - c_z))
    hi = min(r_k, c_z, 4)
    for c in range(lo, hi + 1):
        p[c] = comb(c_z, c) * comb(u - c_z, r_k - c) / denom
    return p


def hold_prob(M, view: dict) -> np.ndarray:
    """Per-opponent ``P(holds >= 1 copy of k)`` from a projected belief matrix.

    M19: an honour tanki/shanpon wait requires the opponent to hold at least
    one copy of that honour.  The danger tables are conditioned on the opponent
    being tenpai, not on ownership, so a tile that is almost certainly in the
    wall or in our own hand was still charged a full class rate.  With a
    single unseen copy the per-opponent product is also invalid (at most one
    opponent can hold it), which is why the callers use ``sum`` for
    ``r34[k] == 1``.

    ``M`` has shape (34, 4): the expected unseen copies per region.  The
    first three regions are the turn-relative opponents, the fourth the wall.
    The hypergeometric population is the **total unseen** ``view["unseen_total"]``
    (the region capacity is not the population: passing the capacity as ``u``
    used to collapse the mean-matched distribution to ``P(0) = 1`` whenever
    ``mean * cap / r_k < 1``).  This is the same hypergeometric tail
    ``interface.bundle._belief_block`` reports as ``p_ge1_hands``.
    """
    import numpy as np

    from .model_gbm import hyper_dist

    Mb = np.asarray(M, dtype=np.float64)
    r = np.asarray(view["r34"], dtype=np.int64)
    caps = list(view.get("caps") or [])
    u = int(view.get("unseen_total") or 0)
    if u <= 0:
        u = int(sum(caps))
    if u <= 0:
        return np.zeros((3, NUM_TYPES), dtype=np.float64)
    out = np.zeros((3, NUM_TYPES), dtype=np.float64)
    for z in range(3):
        cap = int(caps[z]) if z < len(caps) else 0
        if cap <= 0:
            continue
        for k in range(NUM_TYPES):
            rk = int(r[k])
            if rk <= 0:
                continue
            out[z, k] = float(1.0 - hyper_dist(float(Mb[k, z]), rk, u)[0])
    return out


def wait_stats(view: dict, wait_types) -> dict:
    """Aggregate availability for a wait set S of tile types.

    Under the uniform model the number of unseen copies of S that fall in
    the wall region is hypergeometric with population sizes (C_W, U - C_W)
    over r_S = sum_{k in S} r_k unseen copies -- the exact analogue of the
    baseline P(no live copy remains) for the merged hidden wall.
    """
    r_s = int(sum(view["r34"][k] for k in wait_types))
    c_w = int(view["caps"][3])
    u = int(view["unseen_total"])
    expected_wall = r_s * c_w / u if u else 0.0
    if r_s <= 0:
        p_none, p_at_least_one = 1.0, 0.0
    elif u - c_w < r_s:  # every copy must be somewhere in the wall
        p_none, p_at_least_one = 0.0, 1.0
    else:
        p_none = comb(u - c_w, r_s) / comb(u, r_s)
        p_at_least_one = 1.0 - p_none
    # approx next-draw probability under the uniform model: the fraction of
    # the hidden wall that is drawable (live draws + rinshan; the unrevealed
    # indicator slots are not drawable, which the merged region cannot
    # distinguish -- documented approximation).
    p_draw_next = expected_wall / c_w if c_w else 0.0
    return {
        "unseen": r_s,
        "expected_wall": expected_wall,
        "p_none": p_none,
        "p_at_least_one": p_at_least_one,
        "p_draw_next": p_draw_next,
        "capacity_wall": c_w,
        "capacity_total": u,
    }
