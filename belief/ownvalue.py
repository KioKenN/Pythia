"""Exact own-hand win value for candidate discards.

The observer's hand is **known**, so the value of winning is a rules
derivation, not a belief.  What is not known is *which* completion arrives and
whether it is red, and -- under riichi -- the ura indicators.  This module
turns that into an exact payment distribution per completion tile:

* the base hand value comes from the same :func:`belief.waits.evaluate_ron`
  path as M6/M7 (visible dora, own red fives, yaku, fu, dealer, honba, pot);
* a **ron and a tsumo value** are both computed (a closed no-yaku hand can
  tsumo through menzen tsumo but cannot ron; tsumo adds the han and the fu
  rules, pinfu tsumo is 20 fu, and the payer split differs);
* the red-five completion branch adds 1 han with probability
  ``unseen_red / r_k`` when the aka copy is still live;
* under riichi the ura indicators are unresolved: the ura han count is a
  distribution over the hidden wall (drawn with replacement, i.e. a cross-type
  independence approximation);
* the aggregate over a wait set is the **availability-weighted** mixture of the
  per-completion distributions -- explicitly labelled as "if the hand wins
  now", never as an eventual win probability.

The post-discard state is a shallow copy of the snapshot with the discarded
tile moved from the concealed hand to the river; everything else (public view
counts, wall capacity, dora indicators) is unchanged because the tile was
already visible to the observer.

Usage (report / eval)::

    from belief.ownvalue import post_discard_snapshot, own_hand_value
    post = post_discard_snapshot(snap, observer, tile, red=is_red)
    val = own_hand_value(post, view, M, observer, is_tsumo=False)
"""

from __future__ import annotations

import numpy as np

from . import paths  # noqa: F401
from .ownhand import RED_IDS, fold_tile
from .prior import NUM_TYPES
from .waits import (evaluate_ron, full_hand_counts, is_open_hand,
                    type_to_136)

__all__ = [
    "post_discard_snapshot", "score_bundle", "ura_pmf", "completion_value",
    "own_hand_value", "is_haitei_state",
]


def post_discard_snapshot(snap: dict, seat: int, tile: int, *,
                          red: bool = False, extend_river: bool = True) -> dict:
    """Snapshot of the state after ``seat`` discards ``tile``.

    The hand, the 37-count bookkeeping, the concealed size and (optionally)
    the river are updated; every other field is shared.  ``red=True``
    discards the aka copy of a five (the physical id 34/35/36), otherwise a
    black copy.  If the requested identity is not held, the other one is
    used (synthetic snapshots in tests carry no 37 bookkeeping).
    """
    seat = int(seat)
    k = fold_tile(tile)
    red_id = RED_IDS.get(k)
    c37 = dict((snap.get("concealed_counts37") or [{}] * 4)[seat])
    black = int(c37.get(k, 0))
    red_n = int(c37.get(red_id, 0)) if red_id is not None else 0
    if red and red_n > 0:
        c37[red_id] = red_n - 1
        phys = int(red_id)
    elif black > 0:
        c37[k] = black - 1
        phys = int(k)
    elif red_n > 0:                           # only the aka is held
        c37[red_id] = red_n - 1
        phys = int(red_id)
    else:                                     # synthetic snapshot fallback
        phys = int(red_id) if (red and red_id is not None) else int(k)
    out = dict(snap)
    hands = np.array(snap["hands34"], dtype=np.int64, copy=True)
    if hands[seat, k] > 0:
        hands[seat, k] -= 1
    out["hands34"] = hands
    c37_all = list(snap.get("concealed_counts37") or [{}] * 4)
    c37_all = [dict(d) for d in c37_all]
    c37_all[seat] = c37
    out["concealed_counts37"] = c37_all
    sizes = list(snap.get("concealed_sizes") or [0] * 4)
    if sizes[seat] > 0:
        sizes[seat] -= 1
    out["concealed_sizes"] = sizes
    if extend_river:
        rivers = [list(r) for r in (snap.get("rivers") or [[]] * 4)]
        rivers[seat] = list(rivers[seat]) + [[int(phys), 1, 0, 0]]
        out["rivers"] = rivers
    return out


def score_bundle(han: int, fu: int, is_dealer: bool,
                 is_tsumo: bool = False) -> dict:
    """Exact score-table bundle for one (han, fu, dealer, mode) cell.

    ``main`` is the discarder's payment for a ron, the dealer's payment for a
    non-dealer tsumo and each player's payment for a dealer tsumo;
    ``additional`` is each non-dealer's payment on a non-dealer tsumo;
    ``total`` is the winner's gain (honba/pot excluded here).
    """
    from .concepts import _ensure_mahjong_import
    _ensure_mahjong_import()
    from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
    from mahjong.hand_calculating.scores import ScoresCalculator

    cfg = HandConfig(
        is_tsumo=bool(is_tsumo), is_riichi=False,
        player_wind=27 if is_dealer else 28, round_wind=27,
        options=OptionalRules(has_open_tanyao=True, has_aka_dora=True,
                              kiriage=False))
    r = ScoresCalculator.calculate_scores(int(han), int(fu), cfg,
                                          is_yakuman=int(han) >= 13)
    return {"main": int(r["main"]), "additional": int(r["additional"]),
            "total": int(r["total"]), "yaku_level": str(r["yaku_level"] or ""),
            "is_tsumo": bool(is_tsumo), "is_dealer": bool(is_dealer)}


def is_haitei_state(snap: dict) -> bool:
    """The last live draw has been taken (a tsumo now is haitei)."""
    return int(snap.get("live_draws", 0) or 0) >= 70


def ura_pmf(snap: dict, view: dict, seat: int, M, *, win_tile=None,
            n_ura: int | None = None) -> dict:
    """Distribution of ura-dora han for our hand (riichi only).

    Each ura indicator is treated as an independent draw (with replacement)
    from the hidden-wall belief ``M[:, 3] / C_W``; ``n_ura = 1 + kans``.
    Returns ``{han: probability}``; ``{0: 1.0}`` when there is no support.
    """
    M = np.asarray(M, dtype=np.float64)
    if M.shape != (NUM_TYPES, 4):
        return {0: 1.0}
    if n_ura is None:
        n_ura = 1 + int(sum(snap.get("n_kan") or [0] * 4))
    n_ura = int(n_ura)
    cap = float(view["caps"][3]) if view.get("caps") else 0.0
    if n_ura <= 0 or cap <= 0:
        return {0: 1.0}
    from .concepts import _ensure_mahjong_import
    _ensure_mahjong_import()
    from mahjong.utils import build_dora_count_map

    hand = full_hand_counts(snap, int(seat)).astype(np.float64)
    if win_tile is not None:
        hand[fold_tile(win_tile)] += 1.0
    wall = M[:, 3] / cap
    max_u = 4 * n_ura
    slot = np.zeros(max_u + 1, dtype=np.float64)
    for t in range(NUM_TYPES):
        p = float(wall[t])
        if p <= 0.0:
            continue
        dmap = build_dora_count_map([type_to_136(t)])
        u = int(sum(hand[k] * dmap.get(k, 0) for k in range(NUM_TYPES)))
        slot[min(u, max_u)] += p
    dist = np.array([1.0])
    for _ in range(n_ura):
        dist = np.convolve(dist, slot)[:max_u + 1]
    s = float(dist.sum())
    if s <= 0:
        return {0: 1.0}
    return {int(u): float(p / s) for u, p in enumerate(dist) if p > 1e-12}


def _mixture(rows, weights) -> dict:
    """Availability-weighted mixture of per-completion payment pmfs."""
    out = {}
    wsum = float(sum(weights))
    if wsum <= 0:
        return {"pays": [], "pmf": [], "mean": None, "band": None,
                "p_mangan_plus": None, "expected_han": None}
    e_han = 0.0
    p_m = 0.0
    for row, w in zip(rows, weights):
        if not row.get("legal"):
            continue
        p = float(w) / wsum
        for v, q in zip(row["pays"], row["pmf"]):
            out[v] = out.get(v, 0.0) + p * q
        e_han += p * float(row.get("expected_han") or row.get("han") or 0)
        p_m += p * float(row.get("p_mangan_plus") or 0.0)
    pays = sorted(out)
    probs = [out[v] for v in pays]
    s = float(sum(probs))
    if s > 0:
        probs = [p / s for p in probs]
    c = np.cumsum(probs) if probs else np.array([])

    def _q(x):
        if not pays:
            return None
        return float(pays[min(int(np.searchsorted(c, x)), len(pays) - 1)])

    return {"pays": [int(v) for v in pays], "pmf": [float(p) for p in probs],
            "mean": float(sum(v * p for v, p in zip(pays, probs)))
            if pays else None,
            "band": [_q(0.1), _q(0.5), _q(0.9)],
            "p_mangan_plus": float(p_m), "expected_han": float(e_han)}


def completion_value(snap: dict, view: dict, seat: int, tile: int, *,
                     is_tsumo: bool = False, M=None, dora_indicators=None,
                     ura: dict | None = None, red_prob: float | None = None,
                     r34=None, assume_riichi: bool = False,
                     win_id: int | None = None,
                     ippatsu_prob: float = 0.0,
                     furiten: bool = False,
                     furiten_temp: bool = False,
                     riichi_furiten: bool = False) -> dict:
    """Exact payment distribution for one completion tile (13-tile hand).

    ``snap`` is the post-discard state (use :func:`post_discard_snapshot`).
    The base value comes from :func:`waits.evaluate_ron`; the red-five branch,
    the unresolved ura dora and **ippatsu** are mixed in explicitly as
    probability branches.  Ippatsu is never a certainty: the live event flag
    only says the window is open *for the current action*, while the valued win
    is a future draw/discard, so the han is added with ``ippatsu_prob``
    (``P(ippatsu | win)``, a prior / measured share) rather than guaranteed.  A
    no-yaku hand can still be ``legal`` for ``is_tsumo`` (menzen tsumo); the ron
    is then illegal and no payment is produced.

    ``furiten`` is the **hand-level** permanent-furiten rule: one winning tile
    in our own river blocks ron on *every* wait (``ownhand.ron_blocked`` calls
    it a rule fact).  A tsumo is unaffected, so the tsumo side stays legal.
    ``furiten_temp`` / ``riichi_furiten`` are the M21.3 actor-side furiten
    states: a passed ron blocks the current completion and a riichi declarer
    stays furiten for the round.  They gate ron only; tsumo remains legal.
    """
    from .payments import classify_response
    from .waits import ippatsu_state

    seat = int(seat)
    k = fold_tile(tile)
    r34v = (np.asarray(view["r34"], dtype=np.int64) if r34 is None
            else np.asarray(r34, dtype=np.int64))
    meta = snap.get("round_meta") or [0] * 8
    oya = int(meta[3])
    is_dealer = (seat - oya) % 4 == 0
    closed = not is_open_hand(snap, seat)
    riichi_now = bool((snap.get("riichi_accepted") or [False] * 4)[seat]
                      or (snap.get("riichi_declared") or [False] * 4)[seat])
    riichi = bool(closed and (riichi_now or assume_riichi))
    ip, dbl = ippatsu_state(snap.get("events_prefix", []))
    p_ip = float(max(0.0, min(1.0, float(ippatsu_prob))))
    if not riichi:
        p_ip = 0.0
    if dora_indicators is None:
        dora_indicators = [type_to_136(t)
                           for t in snap.get("dora_revealed", [])]
    if ura is None:
        ura = (ura_pmf(snap, view, seat, M, win_tile=k)
               if (riichi and M is not None) else {0: 1.0})
    if red_prob is None:
        red_prob = 0.0
        idx = {4: 0, 13: 1, 22: 2}.get(k)
        if idx is not None and int(r34v[k]) > 0:
            rred = (view.get("r_red") or [0, 0, 0])[idx]
            if int(rred) == 1:
                red_prob = 1.0 / int(r34v[k])
    res, why = evaluate_ron(
        snap, seat, k, r34=r34v,
        # permanent furiten is a hand-level rule: one wait tile in our own
        # river blocks ron on *every* wait.  ``is_tsumo`` still bypasses it.
        furiten_perm=bool(furiten), furiten_temp=bool(furiten_temp),
        riichi_furiten=bool(riichi_furiten), is_tsumo=bool(is_tsumo),
        is_haitei=is_haitei_state(snap) if is_tsumo else False,
        dora_indicators=list(dora_indicators), ura_dora_indicators=[],
        # ippatsu is a probability branch below, never a certainty here
        is_ippatsu=False, is_daburu_riichi=bool(dbl[seat]),
        tsumi_number=0, kyoutaku_number=0, win_id=win_id,
        assume_riichi=bool(assume_riichi))
    if res is None:
        return {"legal": False, "reason": why, "tile": int(k),
                "is_tsumo": bool(is_tsumo), "riichi": riichi,
                "dead": int(r34v[k]) <= 0}
    base = classify_response(res)
    fu = int(base["fu"])
    pmf = {}
    tier_mass = 0.0
    e_han = 0.0
    for ip_branch, p_ipp in ((False, 1.0 - p_ip), (True, p_ip)):
        if p_ipp <= 0.0:
            continue
        ip_han = 1 if ip_branch else 0
        for red_branch, p_red in ((False, 1.0 - float(red_prob)),
                                  (True, float(red_prob))):
            if p_red <= 0.0:
                continue
            add = 1 if red_branch else 0
            for u, pu in (ura or {0: 1.0}).items():
                p = p_ipp * p_red * float(pu)
                if p <= 0.0:
                    continue
                han = int(base["han"]) + ip_han + add + int(u)
                sc = score_bundle(han, fu, is_dealer, bool(is_tsumo))
                value = int(sc["total"] if is_tsumo else sc["main"])
                pmf[value] = pmf.get(value, 0.0) + p
                if sc["yaku_level"]:
                    tier_mass += p
                e_han += p * han
    pays = sorted(pmf)
    probs = [pmf[v] for v in pays]
    s = float(sum(probs))
    if s > 0:
        probs = [p / s for p in probs]
    c = np.cumsum(probs) if probs else np.array([])

    def _q(x):
        if not pays:
            return None
        return float(pays[min(int(np.searchsorted(c, x)), len(pays) - 1)])

    return {
        "legal": True, "tile": int(k), "is_tsumo": bool(is_tsumo),
        "riichi": bool(riichi), "assume_riichi": bool(assume_riichi
                                                     and not riichi_now),
        "han": int(base["han"]), "fu": fu, "yaku": base["yaku"],
        "yaku_mask": int(base["yaku_mask"]),
        "han_yaku": int(base["han_yaku"]), "han_dora": int(base["han_dora"]),
        "han_aka": int(base["han_aka"]),
        "expected_han": float(e_han), "red_prob": float(red_prob),
        "p_ippatsu": float(p_ip),
        "ippatsu_live": bool(ip[seat]) if len(ip) > seat else False,
        "ura": {int(u): float(p) for u, p in (ura or {0: 1.0}).items()},
        "ura_mean": float(sum(int(u) * float(p)
                              for u, p in (ura or {0: 1.0}).items())),
        "pays": [int(v) for v in pays], "pmf": [float(p) for p in probs],
        "mean": float(sum(v * p for v, p in zip(pays, probs)))
        if pays else None,
        "band": [_q(0.1), _q(0.5), _q(0.9)],
        "p_mangan_plus": float(tier_mass),
        "dead": int(r34v[k]) <= 0, "is_dealer": bool(is_dealer),
        "components": {
            "yaku": int(base["han_yaku"]), "dora": int(base["han_dora"]),
            "aka": int(base["han_aka"]) + float(red_prob),
            "ippatsu": float(p_ip),
            "ura": float(sum(int(u) * float(p)
                             for u, p in (ura or {0: 1.0}).items())),
        },
    }


def own_hand_value(snap: dict, view: dict, M, seat: int, *,
                   is_tsumo: bool = False, assume_riichi: bool = False,
                   dora_indicators=None, r34=None,
                   ippatsu_prob: float = 0.0,
                   furiten: bool = False,
                   furiten_temp: bool = False,
                   riichi_furiten: bool = False) -> dict:
    """Value of a 13-tile hand: per completion tile + availability mixture.

    The aggregate is the expected-copy weighted mixture over the wait set
    (``M[k, wall]`` when a belief is given, otherwise the unseen counts) and
    is labelled "if the hand wins now"; it is **not** a win probability.
    Ron and tsumo are separate calls: a closed no-yaku hand has no legal ron
    but does have a legal tsumo.  ``furiten`` is the hand-level permanent
    furiten rule and blocks the ron side entirely (a tsumo is unaffected).
    ``ippatsu_prob`` is ``P(ippatsu | win)`` and is only non-zero when the
    declaration is part of the action (a live event flag is **not** a
    guarantee).
    """
    from .waits import structural_waits

    seat = int(seat)
    info = structural_waits(snap, seat)
    if not info.get("available") or not info.get("tenpai"):
        return {"available": False, "tenpai": bool(info.get("tenpai")),
                "shanten": info.get("shanten"),
                "reason": info.get("reason", "not tenpai")}
    r34v = (np.asarray(view["r34"], dtype=np.int64) if r34 is None
            else np.asarray(r34, dtype=np.int64))
    Mv = np.asarray(M, dtype=np.float64) if M is not None else None
    closed = not is_open_hand(snap, seat)
    riichi_now = bool((snap.get("riichi_accepted") or [False] * 4)[seat]
                      or (snap.get("riichi_declared") or [False] * 4)[seat])
    riichi = bool(closed and (riichi_now or assume_riichi))
    n_ura = (1 + int(sum(snap.get("n_kan") or [0] * 4))) if riichi else 0
    rows = []
    weights = []
    for k in info["waits"]:
        k = int(k)
        row = completion_value(
            snap, view, seat, k, is_tsumo=bool(is_tsumo), M=Mv,
            dora_indicators=dora_indicators,
            assume_riichi=bool(assume_riichi),
            ippatsu_prob=float(ippatsu_prob),
            furiten=bool(furiten),
            furiten_temp=bool(furiten_temp),
            riichi_furiten=bool(riichi_furiten))
        row["dead"] = bool(int(r34v[k]) <= 0)
        row["weight_model"] = (float(Mv[k, 3]) if Mv is not None else None)
        row["weight_unseen"] = int(r34v[k])
        rows.append(row)
        w = float(Mv[k, 3]) if Mv is not None else float(r34v[k])
        weights.append(0.0 if row["dead"] else w)
    agg = _mixture(rows, weights)
    return {
        "available": True, "tenpai": True, "waits": list(info["waits"]),
        "closed": bool(closed), "riichi": bool(riichi),
        "riichi_now": bool(riichi_now), "assume_riichi": bool(
            assume_riichi and not riichi_now and closed),
        "is_tsumo": bool(is_tsumo), "n_ura": int(n_ura),
        "p_ippatsu": float(ippatsu_prob) if riichi else 0.0,
        "furiten": bool(furiten),
        "per_tile": rows, "aggregate": agg,
        "any_legal": bool(any(r.get("legal") for r in rows)),
        "note": "aggregate weights the completion tiles by expected hidden-"
                "wall copies (M[k, wall]); it is 'value if the hand wins now', "
                "not a win probability.  Ippatsu enters as P(ippatsu | win), "
                "a prior/measured share, never as a live-flag certainty.",
    }
