"""Book-grounded shape analysis for the own hand.

The measured EV is keyed by coarse cells (``shanten x ukeire_bin x turn``)
and cannot see the *final wait*: a 1-shanten with 8 tiles that can only become
a kanchan is not the same as an 8-tile perfect 1-shanten.  This module is the
pure rule layer the WWYD-chan book (``docs/Tile_Efficiency_(wwyd-chan 3).pdf``)
uses to explain those differences:

* heads -- two-head theory, "three heads is worst", four heads = chiitoi;
* complex shapes -- yonrenkei, nakabukure, aryanmen, ryankan, wings,
  adjacent / detached / flying pairs, potential iipeikou, sanshoku;
* ``wait_profile`` -- exact wait tiles decomposed into
  ryanmen / kanchan / penchan / shanpon / tanki (``ownhand.wait_shapes``),
  with a value factor for pinfu / tanyao / iipeikou / sanshoku / dora / aka;
* ``shape_score`` -- the terminal used by the two-step lookahead.

Nothing here is a learned or privileged input; every number is a stated rule.
The weights are deliberately small and monotone so the A/B can tune them
without hiding a black box.
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from . import blocks, ownhand

__all__ = [
    "SHAPE_WEIGHT", "CLASS_GOOD_PRIOR", "SHAPE_VALUE", "SHAPE_VALUE_ALPHA",
    "SHAPE_ACCEPT_MODE", "SHAPE_VALUE_FIRST", "heads", "PEAK_SHAPE",
    "PEAK_SHAPE_MODE", "PEAK_CLASS_WEIGHT", "PEAK_HEADS_WEIGHT", "PROSPECTIVE",
    "PROSPECTIVE_MODE", "PROSPECTIVE_WEIGHT", "complex_shapes",
    "iishanten_class", "wait_profile", "shape_score", "shape_summary",
    "tiebreak_key", "CHIITOI_TANKI", "CHIITOI_TANKI_ON", "CHIITOI_TANKI_FULL",
    "CHIITOI_TANKI_WEIGHT", "CHIITOI_TANKI_REF", "tanki_class",
    "chiitoi_tanki_profile",
]

#: relative terminal weight of a winning tile by wait shape (ryanmen = 1).
#: The book ranks ryanmen > kanchan > penchan and treats shanpon/tanki as
#: value-dependent; these are the start points for the A/B, not claims.
SHAPE_WEIGHT = {
    "ryanmen": 1.00,
    "kanchan": 0.68,
    "penchan": 0.58,
    "shanpon": 0.82,
    "tanki": 0.72,
    "unknown": 0.60,
}

#: value multipliers for confirmed / near-confirmed yaku (one han each, but a
#: shape terminal is not a score; these nudge equal-speed choices).
_VALUE_WEIGHT = {
    "pinfu": 0.12,
    "tanyao": 0.10,
    "iipeikou": 0.06,
    "sanshoku": 0.08,
    "yakuhai": 0.10,
    "dora": 0.04,
    "aka": 0.04,
}

#: M27 Phase 4: **second live yakuhai unit**.  ``_VALUE_WEIGHT["yakuhai"]`` is a
#: single boolean (the hand has *a* live yakuhai pair/triplet), so the S1 field
#: case (471722 South 1: a confirmed South pon plus the East *pair*) could not
#: see that completing the seat-wind pair is another han -- every candidate had
#: ``value_factor`` 1.1 and the mechanical key discarded East inside a 3-way
#: shape tie (EV gap 18 points, inside ``EV_TIE_EPS``).
#:
#: With ``BELIEF_SECOND_YAKUHAI=1`` the factor counts **distinct live yakuhai
#: units** (a tile of which the hand holds two or more copies) and the second
#: one is worth ``BELIEF_SECOND_YAKUHAI_WEIGHT`` (default 0.10 = the same weight
#: as the first, i.e. "another han").  **On by default since the M27 review**:
#: the book control 360 -> 361 clean (1 W / 0 L, ``2025-04-27`` 7z -> 6p), the
#: Tenhou discard gate is numerically identical (the factor changes no EV, only
#: the tie-band order: 0 / 770 book rows move an EV), the doubled claim gate
#: shows no regression, and the S1 field case (a confirmed South pon next to
#: the East pair) keeps the East pair.  ``BELIEF_SECOND_YAKUHAI=0`` is the
#: control.
SECOND_YAKUHAI = os.environ.get("BELIEF_SECOND_YAKUHAI", "1") not in (
    "", "0", "off", "none", "false", "no")
SECOND_YAKUHAI_WEIGHT = float(
    os.environ.get("BELIEF_SECOND_YAKUHAI_WEIGHT", "0.10") or 0.10)


#: M3.2a: at 1-shanten the static terminal is the live improving count.  The
#: book repeatedly trades a little acceptance for value (pinfu / tanyao /
#: iipeikou / sanshoku / dora / aka), but the pre-M3.2 key only used
#: ``value_factor`` as a lexicographic tie-break.  The terminal is multiplied
#: by ``value_factor ** alpha`` instead.  **On by default** after the
#: 2026-11-25 gates: book clean 349 -> 352, discard 344 -> 348 (4 W->R / 0
#: R->W), oracle served regret 209.1 -> 204.7, Tenhou 608 decisions unchanged.
#: ``BELIEF_SHAPE_VALUE=0`` restores the raw terminal.
SHAPE_VALUE = os.environ.get("BELIEF_SHAPE_VALUE", "1") != "0"
SHAPE_VALUE_ALPHA = float(os.environ.get("BELIEF_SHAPE_VALUE_ALPHA", "1.0"))

#: M24 (band acceptance): the EV prices acceptance, but through a coarse bin --
#: ``ev_own._ukeire_bin`` saturates at ``9+``, so a 1-shanten hand with 13 live
#: improving tiles and one with 21 are the *same* measured develop cell (both
#: carry ``resolution.low_resolution``).  The exact count is already on the
#: row (``shape.improving_tiles`` / ``shape.total`` from the rules engine), so
#: the tie band can use it exactly where the EV cannot see it.  ``off`` is the
#: shipped order; ``on`` adds it everywhere, ``lowres`` only when the develop
#: cell saturates.  Offline (a re-rank of the stored option rows) it looked
#: like **+0.5-0.7 pp** as a late term and *worse* as the first term; on the
#: **product path** it is negative (-0.26 pp discard lane, 12 W / 14 L) and it
#: dilutes the value arm, because the EV has already priced acceptance and the
#: band only double-counts.  It ships **off**, kept as the knob for a future
#: *measured* develop table; it is never added to a tenpai band, where the
#: wait-quality ``score`` already is the acceptance.
SHAPE_ACCEPT_MODE = os.environ.get("BELIEF_SHAPE_ACCEPT", "off").lower()

#: M24 (value axis): order the band by the candidate's *value* before its
#: acceptance.  The book trades one or two live tiles for a keepable dora /
#: live yakuhai / pinfu more often than the 0.04 dora weight implies.  On the
#: stored 786-row ledger this is the strongest single band change: the offline
#: re-rank moves the discard lane 43.2 % -> 44.5 % (band 25) and 43.6 % ->
#: 45.1 % (band 50), +2.2 pp on the non-early slice.
#:
#: **On by default (M24, 2026-12-03)** after the full 786-row A/B on the
#: product path and the paired Tenhou gate: book clean 45.14 % -> 46.04 %
#: (+0.90 pp), discard lane 45.45 % -> 45.97 % (+0.52 pp, 11 W / 7 L), turn
#: 1-4 33.3 % -> 34.5 %; Tenhou served top-1 unchanged (53.62 %, n=608) with
#: served regret 2.108 -> 2.076.  ``BELIEF_SHAPE_VALUE_AXIS=off`` is the
#: control.  The gain is small and not individually significant (McNemar
#: p ~ 0.48); it is shipped on direction + a clean no-regression gate, not on
#: a decisive p-value.
SHAPE_VALUE_FIRST = os.environ.get("BELIEF_SHAPE_VALUE_AXIS", "first").lower() in (
    "1", "on", "first", "true", "yes")

#: M30 Phase 3: the book's 1-shanten peak / two-head theory as a **soft**
#: multiplier on the 1-shanten score.  ``BELIEF_PEAK_SHAPE=late`` keeps the
#: acceptance terminal first and applies the book bonus inside the score, so a
#: better class / two heads can compensate a small acceptance loss without
#: replacing the measured ukeire order.  The weights are book-derived start
#: points, not fitted; ``BELIEF_PEAK_CLASS`` / ``BELIEF_PEAK_HEADS`` tune them.
PEAK_SHAPE_MODE = os.environ.get("BELIEF_PEAK_SHAPE", "off").lower()
PEAK_SHAPE = PEAK_SHAPE_MODE in ("late", "on", "1", "true", "yes")
PEAK_CLASS_WEIGHT = float(os.environ.get("BELIEF_PEAK_CLASS", "0.10"))
PEAK_HEADS_WEIGHT = float(os.environ.get("BELIEF_PEAK_HEADS", "0.10"))

#: M30 Phase 5: prospective yaku / complex-shape value (Ch.6 *Prospective
#: Upgrades*, *Scrimping*, *Cutting Inward*).  Adds a small value-factor term
#: for one-away ittsuu, sanshoku, potential iipeikou and the complex shapes the
#: book keeps across a 1-shanten.  Off by default; the exact two-step lookahead
#: stays the diagnostic instrument.
PROSPECTIVE_MODE = os.environ.get("BELIEF_PROSPECTIVE", "off").lower()
PROSPECTIVE = PROSPECTIVE_MODE in ("on", "1", "true", "yes")
PROSPECTIVE_WEIGHT = float(os.environ.get("BELIEF_PROSPECTIVE_WEIGHT", "1.0"))

#: Fallback ``good / total`` share by iishanten class when the exact one-ply
#: acceptance is over budget.  Start points taken from the RMS 1.5 table
#: (``acceptance into good end shape / total acceptance``), not tuned claims:
#: perfect 20/20, anko headless 28/28, extra tile 16/16 or 4/12, headless
#: 12/28..26/37, sticky 14/29..30/50.
CLASS_GOOD_PRIOR = {
    "perfect": 1.00,
    "anko_headless": 1.00,
    "extra_tile": 0.60,
    "headless": 0.40,
    "sticky": 0.50,
    "chiitoi": 0.0,
    "kokushi": 0.0,
    "other": 0.50,
}


def _c(v):
    return [int(x) for x in np.asarray(v, dtype=np.int64).reshape(-1)[:34]]


def _suits(c):
    return [c[s * 9:(s + 1) * 9] for s in range(3)]


def _is_number(t: int) -> bool:
    return 0 <= int(t) < 27


def _rank(t: int) -> int:
    return int(t) % 9 + 1 if _is_number(t) else 0


def _all_tanyao(c) -> bool:
    for k, n in enumerate(c):
        if not n:
            continue
        if k >= 27 or _rank(k) not in range(2, 9):
            return False
    return True


def heads(v, *, closed=True, r34=None, seat=None, oya=None, bakaze=None):
    """Head candidates and the book's two/three/four-head flags.

    ``blocks.best_structure`` already counts pair blocks; a pair is a *head
    candidate* in the book's sense (drawing its third tile turns it into a
    triplet and the other pair becomes the head).  ``stable`` is true when
    there is exactly one pair, or when the only pairs are terminals/honours
    (the book's "fix the head" cases); a pair inside a complex shape is
    reported as ``unstable``.
    """
    c = _c(v)
    st = blocks.best_structure(
        np.asarray(c, dtype=np.int64), closed=bool(closed), r34=r34,
        seat=seat, oya=oya, bakaze=bakaze)
    pairs = []
    for b in st.get("pairs") or ():
        t = int(b.get("tiles", [0])[0])
        pairs.append(t)
    pair_types = [k for k, n in enumerate(c) if n >= 2]
    n = len(pair_types)
    terminal_pairs = [t for t in pair_types
                      if t >= 27 or _rank(t) in (1, 9)]
    return {
        "n_heads": int(n),
        "headless": bool(n == 0),
        "two_heads": bool(n == 2),
        "three_heads": bool(n == 3),
        "four_plus_heads": bool(n >= 4),
        "stable": bool(n == 1),
        "terminal_pairs": terminal_pairs,
        "pairs": pair_types,
        "n_blocks": int(st.get("n_blocks") or 0),
        "overrun": bool(st.get("overrun")),
        "block_key": st.get("key"),
    }


def _suit_complex(c, suit: int):
    """Complex shapes inside one suit (rank index 0..8)."""
    out = {"yonrenkei": [], "nakabukure": [], "aryanmen": [],
           "ryankan": [], "long_ryankan": [], "wings": [],
           "adjacent_pairs": [], "detached_pairs": [], "flying_pairs": [],
           "potential_iipeikou": []}
    base = suit * 9
    # yonrenkei: four consecutive ranks all present
    for i in range(6):
        if all(c[i + j] >= 1 for j in range(4)):
            out["yonrenkei"].append({
                "ranks": [base + i + j for j in range(4)],
                "edge": bool(i == 0 or i + 3 == 8),
            })
    # nakabukure: a 4-rank run with one *inner* rank doubled (5 tiles)
    for i in range(6):
        w = c[i:i + 4]
        if all(x >= 1 for x in w) and sum(w) == 5:
            for j in (1, 2):
                if w[j] == 2:
                    out["nakabukure"].append({
                        "ranks": [base + i + k for k in range(4)],
                        "doubled": base + i + j,
                    })
                    break
    # aryanmen: a 3-rank run with an *outer* rank doubled (4 tiles)
    for i in range(7):
        w = c[i:i + 3]
        if all(x >= 1 for x in w) and sum(w) == 4 and (
                w[0] == 2 or w[2] == 2):
            out["aryanmen"].append({
                "ranks": [base + i + k for k in range(3)],
                "doubled": base + i + (0 if w[0] == 2 else 2),
            })
    # ryankan: a-b-d, a-c-d or a-c-e (one tile missing in the middle)
    for i in range(6):
        if c[i] >= 1 and c[i + 1] >= 1 and c[i + 2] == 0 and c[i + 3] >= 1:
            out["ryankan"].append({"ranks": [base + i, base + i + 1,
                                             base + i + 3]})
        if c[i] >= 1 and c[i + 1] == 0 and c[i + 2] >= 1 and c[i + 3] >= 1:
            out["ryankan"].append({"ranks": [base + i, base + i + 2,
                                             base + i + 3]})
    for i in range(5):
        if (c[i] >= 1 and c[i + 1] == 0 and c[i + 2] >= 1
                and c[i + 3] == 0 and c[i + 4] >= 1):
            out["ryankan"].append({"ranks": [base + i, base + i + 2,
                                             base + i + 4]})
    # long ryankan: an extended middle (a,a+2,a+2,a+4), book Ch.4 Ryankan (4).
    # It accepts the same two ranks as a regular ryankan; the doubled middle
    # only makes the shape easier to upgrade.
    for i in range(5):
        if c[i] >= 1 and c[i + 2] >= 2 and c[i + 4] >= 1:
            out["long_ryankan"].append({
                "ranks": [base + i, base + i + 2, base + i + 4],
                "doubled": base + i + 2,
            })
    # adjacent / detached / flying pairs
    for i in range(8):
        if c[i] >= 2 and c[i + 1] >= 2:
            out["adjacent_pairs"].append({"ranks": [base + i, base + i + 1]})
    for i in range(7):
        if c[i] >= 2 and c[i + 1] < 2 and c[i + 2] >= 2:
            out["detached_pairs"].append({"ranks": [base + i, base + i + 2]})
    for i in range(5):
        if (c[i] >= 2 and c[i + 2] >= 2 and c[i + 4] >= 2
                and c[i + 1] < 2 and c[i + 3] < 2):
            out["flying_pairs"].append({"ranks": [base + i, base + i + 2,
                                                  base + i + 4]})
    # potential iipeikou: the same sequence can be made twice
    for i in range(7):
        if all(c[i + j] >= 2 for j in range(3)):
            out["potential_iipeikou"].append(
                {"ranks": [base + i + j for j in range(3)]})
    # wings: a symmetric 8- or 9-rank span with at least one doubled rank
    for n in (8, 9):
        for i in range(0, 10 - n):
            w = c[i:i + n]
            if all(x >= 1 for x in w) and sum(w) >= n + 1 \
                    and list(w) == list(reversed(w)):
                out["wings"].append({"ranks": [base + i + k
                                               for k in range(n)],
                                     "size": n})
    return out


def complex_shapes(v):
    """Every complex shape in the hand, grouped by kind and suit.

    The definitions follow the book's lessons (so they can be shown to the
    reviewer), not a learned feature.  Overlaps are intentional: a 23345
    shape is both a nakabukure and a pair-in-a-run; the caller decides.
    """
    return _complex_cached(tuple(_c(v)))


@lru_cache(maxsize=200000)
def _complex_cached(c):
    suits = _suits(c)
    out = {k: [] for k in (
        "yonrenkei", "nakabukure", "aryanmen", "ryankan", "long_ryankan",
        "wings", "adjacent_pairs", "detached_pairs", "flying_pairs",
        "potential_iipeikou", "sanshoku", "ittsuu_potential")}
    for s in range(3):
        for kind, items in _suit_complex(suits[s], s).items():
            out[kind].extend(items)
    # sanshoku: the same sequence present in at least two suits
    for s in range(3):
        c1 = suits[s]
        for i in range(7):
            if not all(c1[i + j] >= 1 for j in range(3)):
                continue
            hits = [s]
            for o in range(3):
                if o == s:
                    continue
                if all(suits[o][i + j] >= 1 for j in range(3)):
                    hits.append(o)
            if len(hits) >= 2:
                # record each triple once, keyed by the rank set
                key = tuple(sorted(hits))
                if not any(x.get("ranks") == [i, i + 1, i + 2]
                           and x.get("suits") == list(key)
                           for x in out["sanshoku"]):
                    out["sanshoku"].append({
                        "ranks": [i, i + 1, i + 2], "suits": list(key)})
    # ittsuu potential: at least two of the three 123 / 456 / 789 runs in one
    # suit (the book's "prospective upgrade" value; not a confirmed yaku).
    for s in range(3):
        runs = [bool(all(suits[s][base + j] >= 1 for j in range(3)))
                for base in (0, 3, 6)]
        if sum(runs) >= 2:
            out["ittsuu_potential"].append({
                "suit": s, "runs": runs, "count": int(sum(runs))})
    out["kinds"] = sorted(k for k, v in out.items() if v and k != "kinds")
    return out


def _yakuhai_pair(c, yakuhai_types) -> bool:
    return any(c[int(t)] >= 2 for t in (yakuhai_types or ()))


def iishanten_class(v13, *, closed=True, shanten=None, r34=None, melds=None,
                    structure=None):
    """RMS 1.5 iishanten class of a 13-tile hand.

    The RMS classes (``docs/Riichi Mahjong Strategy (rms).pdf`` 1.5):

    * ``extra_tile``    -- 2 groups, 2 joints (+ extra tile), 1 head;
    * ``perfect``       -- 2 groups, 1 complex + 1 simple joint, 1 head
                           (no extra tile; ryanmen + ryanmen pair);
    * ``headless``      -- 3 groups, 2 joints (or 1 joint + 2 isolated), no
                           head; ``anko_headless`` when a closed set is present;
    * ``sticky``        -- 3 groups, 0 joints, 1 head, 2 isolated (kutsuki);
    * ``chiitoi`` / ``kokushi`` / ``other``.

    The class is a label, not a score: the measured ``good / total``
    acceptance of the hand is what the terminal prices.

    ``structure`` reuses an already-computed :func:`belief.blocks.best_structure`
    of the same hand (the M23 caller resolves it once for the wait family), so
    the label costs no second beam search.
    """
    c = _c(v13)
    st = structure
    if not st:
        try:
            st = blocks.best_structure(
                np.asarray(c, dtype=np.int64), closed=bool(closed),
                shanten=shanten, r34=r34)
        except Exception:                   # pragma: no cover - defensive
            st = {}
    ng = int(st.get("n_groups") or 0)
    nt = int(st.get("n_taatsu") or 0)
    npp = int(st.get("n_pairs") or 0)
    ni = int(st.get("n_isolated") or 0)
    special = str(st.get("special") or "")
    anko = any(str(g.get("kind")) == "triplet" for g in st.get("groups") or ())
    serial = bool(complex_shapes(c).get("yonrenkei"))
    if special == "chiitoi":
        cls = "chiitoi"
    elif special == "kokushi":
        cls = "kokushi"
    elif ng >= 3 and npp == 0 and nt >= 2:
        cls = "anko_headless" if anko else "headless"
    elif ng >= 3 and npp == 0 and nt == 1 and ni >= 2:
        cls = "headless"
    elif ng >= 3 and npp == 1 and nt == 0 and ni >= 2:
        cls = "sticky"
    elif ng == 2 and npp == 1 and nt >= 2:
        cls = "extra_tile"
    elif ng == 2 and npp == 1 and nt == 1:
        cls = "perfect"
    else:
        cls = "other"
    return {
        "class": cls,
        "perfect": bool(cls == "perfect"),
        "anko_headless": bool(cls == "anko_headless"),
        "headless": bool(cls in ("headless", "anko_headless")),
        "sticky": bool(cls == "sticky"),
        "extra_tile": bool(cls == "extra_tile"),
        "anko": bool(anko),
        "serial": bool(serial),
        "joint_kinds": [str(b.get("kind")) for b in st.get("taatsu") or ()],
        "n_groups": ng, "n_taatsu": nt, "n_pairs": npp, "n_isolated": ni,
    }


def _normalise_live(r34):
    if r34 is None:
        return None
    return tuple(int(x) for x in np.asarray(r34, dtype=np.int64).reshape(-1)[:34])


def _normalise_melds(melds):
    out = []
    for k, ts in (melds or ()):
        tiles = []
        for t in ts:
            t = int(t)
            tiles.append({34: 4, 35: 13, 36: 22}.get(t, t))
        out.append((str(k), tuple(tiles)))
    return tuple(out)


def _shape_melds(melds_key):
    """Build the ``mahjong.meld.Meld`` objects ``wait_shapes`` expects."""
    if not melds_key:
        return []
    try:
        from .waits import _meld_type
        from mahjong.meld import Meld
    except Exception:                       # pragma: no cover - defensive
        return []
    out = []
    for kind, tiles in melds_key:
        mtype = _meld_type(kind)
        if mtype is None:
            continue
        types = sorted(int(t) for t in tiles)
        ids, seen = [], {}
        for t in types:
            j = seen.get(t, 0)
            ids.append(4 * t + j)
            seen[t] = j + 1
        out.append(Meld(mtype, ids, opened=(str(kind) != "kan_closed"),
                        who=0))
    return out


def _discard_order(h):
    """Discard candidates for the one-ply acceptance check, cheap first.

    Isolated tiles first, then pairs, then tiles from completed groups.  The
    caller only needs the *first* discard that reaches a good tenpai, so this
    order is the whole budget.
    """
    types = [k for k, n in enumerate(h) if int(n) > 0]
    return sorted(types, key=lambda t: (
        0 if h[t] == 1 else (1 if h[t] == 2 else 2),
        abs(int(t) % 9 - 4), int(t)))


def _good_acceptance(c, live, closed, melds_key, yak_key, dora_key, aka_in,
                     aka_key, improving, *, max_seconds=0.10):
    """Exact RMS 1.5 ``good`` acceptance of a 1-shanten hand.

    For each live improving draw, try the cheap discards in ``_discard_order``
    and stop at the first one whose 13-tile remainder is tenpai with at least
    one ryanmen wait.  Cached through ``_wait_profile_cached`` so repeated
    draw/discard states across candidate discards are computed once.
    """
    import time

    t0 = time.monotonic()
    good = 0
    budget_hit = False
    for t in improving:
        n_live = int(live[int(t)])
        if n_live <= 0:
            continue
        if max_seconds and (time.monotonic() - t0) > max_seconds:
            budget_hit = True
            continue
        h = list(c)
        h[int(t)] += 1
        found = False
        for d in _discard_order(h):
            if h[d] <= 0:
                continue
            h[d] -= 1
            p = _wait_profile_cached(
                tuple(h), tuple(live), bool(closed), melds_key, yak_key,
                dora_key, int(aka_in), aka_key, False, 0.0)
            h[d] += 1
            if p["tenpai"] and int(p["good_tiles"]) > 0:
                found = True
                break
        if found:
            good += n_live
    return good, budget_hit


@lru_cache(maxsize=200000)
def _wait_profile_cached(c_key, live_key, closed, melds_key, yak_key, dora_key,
                         aka_in, aka_key, quality, budget_s, yak2=0.0):
    c = list(c_key)
    live = list(live_key) if live_key is not None else [4] * 34
    melds = [(str(k), tuple(int(t) for t in ts)) for k, ts in melds_key]
    aka = int(aka_in)
    if aka_key:
        aka = max(int(aka), sum(1 for t in aka_key if int(c[int(t)]) > 0))
    arr = np.asarray(c, dtype=np.int64)
    info = ownhand.waits_of_hand(
        arr, bool(closed), r34=(list(live) if live_key is not None else None))
    waits = [int(k) for k in (info.get("waits") or ())]
    shapes = {}
    if waits:
        try:
            shapes = ownhand.wait_shapes(arr, waits,
                                         melds=_shape_melds(melds_key))
        except Exception:                   # pragma: no cover - defensive
            shapes = {k: "unknown" for k in waits}
    by_shape = {}
    quality_val = 0.0
    for k in waits:
        s = str(shapes.get(k) or "unknown")
        by_shape[s] = by_shape.get(s, 0) + int(live[k])
        quality_val += (int(live[k])
                        * SHAPE_WEIGHT.get(s, SHAPE_WEIGHT["unknown"]))
    win_tiles = int(sum(int(live[k]) for k in waits))
    good = int(by_shape.get("ryanmen", 0))
    sh = int(info.get("shanten", 9))
    cs = complex_shapes(c)
    tanyao = _all_tanyao(c)
    iipeikou = bool(cs.get("potential_iipeikou"))
    sanshoku = bool(cs.get("sanshoku"))
    pinfu = bool(closed and waits and shapes
                 and all(str(shapes.get(k)) == "ryanmen" for k in waits)
                 and not _yakuhai_pair(c, yak_key))
    if pinfu and any(int(n) >= 3 for n in c):
        # a concealed triplet anywhere makes pinfu impossible; the shape
        # checks above already guarantee a ryanmen wait and a non-yakuhai pair
        pinfu = False
    dora = sum(int(c[int(t)]) for t in (dora_key or ()))
    # M27 Phase 4: distinct live yakuhai **units** (a live pair or triplet of a
    # functional honour).  The first unit is the legacy boolean weight; a second
    # one is a second han and is priced only when the arm is on (``yak2`` > 0).
    yak_units = sum(1 for t in (yak_key or ()) if int(c[int(t)]) >= 2)
    factor = 1.0
    factor += _VALUE_WEIGHT["pinfu"] * (1 if pinfu else 0)
    factor += _VALUE_WEIGHT["tanyao"] * (1 if tanyao else 0)
    factor += _VALUE_WEIGHT["iipeikou"] * (1 if iipeikou else 0)
    factor += _VALUE_WEIGHT["sanshoku"] * (1 if sanshoku else 0)
    factor += _VALUE_WEIGHT["yakuhai"] * (1 if yak_units else 0)
    if yak_units >= 2 and float(yak2 or 0.0) > 0:
        factor += float(yak2)
    factor += _VALUE_WEIGHT["dora"] * min(int(dora), 3)
    factor += _VALUE_WEIGHT["aka"] * min(int(aka), 2)
    potential_yaku = 0.0
    if PROSPECTIVE:
        potential_yaku = (
            0.03 * len(cs.get("ittsuu_potential") or ())
            + 0.02 * len(cs.get("sanshoku") or ())
            + 0.02 * len(cs.get("yonrenkei") or ())
            + 0.02 * len(cs.get("nakabukure") or ())
            + 0.01 * len(cs.get("potential_iipeikou") or ()))
        factor += float(PROSPECTIVE_WEIGHT) * float(potential_yaku)
    improving = [int(k) for k in (info.get("improving") or ())]
    improving_tiles = (int(sum(int(live[k]) for k in improving))
                       if improving else 0)
    cls = None
    n_heads = (sum(1 for x in c if int(x) >= 2) if sh == 1 else 0)
    peak_bonus = 0.0
    good_imp = bad_imp = None
    p_good_imp = 0.0
    perfect_good = False
    budget_hit = False
    if sh == 1:
        prior = 0.5
        if quality or PEAK_SHAPE or PROSPECTIVE:
            cls = iishanten_class(
                c, closed=bool(closed), shanten=sh,
                r34=(list(live) if live_key is not None else None), melds=melds)
            prior = float(CLASS_GOOD_PRIOR.get(cls["class"], 0.5))
        if quality:
            priced, budget_hit = _good_acceptance(
                c, live, closed, melds_key, yak_key, dora_key, aka_in,
                aka_key, improving, max_seconds=float(budget_s or 0.0))
            good_imp = int(round(priced + prior * max(
                0, improving_tiles - int(priced))))
            good_imp = max(0, min(int(good_imp), int(improving_tiles)))
            bad_imp = int(improving_tiles) - int(good_imp)
            p_good_imp = (good_imp / improving_tiles) if improving_tiles else 0.0
            perfect_good = bool(improving_tiles > 0
                                and good_imp >= improving_tiles)
    if sh == 0:
        score = float(quality_val) * float(factor)
    elif sh == 1:
        # M1a terminal: the live acceptance count.  The RMS ``good``/``bad``
        # split is reported alongside it as a diagnostic, but the M2 A/B
        # (2026-11-24) showed that ordering the band by the good-weighted
        # score regressed the book top-1 (304/771 vs 330/771), so the proven
        # M1a count stays the ordering input.
        score = 0.18 * float(improving_tiles)
        if PEAK_SHAPE:
            cls_name = (cls or {}).get("class")
            class_good = {"perfect": 1.0, "extra_tile": 0.5,
                          "other": 0.0, "headless": -0.5,
                          "anko_headless": -0.5, "sticky": -0.5}.get(
                              cls_name, 0.0)
            head_good = (1.0 if n_heads == 2 else
                         -0.5 if n_heads >= 3 else 0.0)
            peak_bonus = (float(PEAK_CLASS_WEIGHT) * class_good
                          + float(PEAK_HEADS_WEIGHT) * head_good)
            score *= max(0.2, 1.0 + peak_bonus)
    else:
        score = -0.25 * float(sh)
    return {
        "shanten": int(sh),
        "tenpai": bool(info.get("tenpai")),
        "waits": waits,
        "wait_shapes": shapes,
        "by_shape": by_shape,
        "win_tiles": win_tiles,
        "good_tiles": good,
        "bad_tiles": win_tiles - good,
        "p_good": (good / win_tiles if win_tiles else 0.0),
        "quality": float(quality_val),
        "improving": improving,
        "improving_tiles": improving_tiles,
        "good_improving": good_imp,
        "bad_improving": bad_imp,
        "p_good_improving": float(p_good_imp),
        "perfect_good": bool(perfect_good),
        "quality_budget_hit": bool(budget_hit),
        "class": cls,
        "n_heads": int(n_heads),
        "two_heads": bool(n_heads == 2),
        "three_heads": bool(n_heads >= 3),
        "peak_bonus": round(float(peak_bonus), 4),
        "potential_yaku": round(float(potential_yaku), 4),
        "score": float(score),
        "pinfu": bool(pinfu), "tanyao": bool(tanyao),
        "iipeikou": bool(iipeikou), "sanshoku": bool(sanshoku),
        "dora": int(dora), "aka": int(aka),
        "value_factor": float(factor),
        # M27 Phase 4: distinct live yakuhai units and the arm weight served
        "yakuhai_units": int(yak_units),
        "second_yakuhai": float(yak2),
        "complex": cs,
    }


def wait_profile(v13, r34=None, *, closed=True, melds=None,
                 yakuhai_types=(), dora_types=(), aka=0, aka_types=(),
                 quality=False, budget_s=0.10, second_yakuhai=None):
    """Exact waits of a 13-tile hand + their shapes and value flags.

    ``v13`` is the effective 13-tile hand.  ``r34`` is the unseen count per
    type (the lookahead's live pool); when omitted every wait is treated as
    four copies.  ``closed`` / ``melds`` feed the shanten and divider.

    ``quality=True`` adds the RMS 1.5 one-ply acceptance split
    (``good_improving`` / ``bad_improving`` / ``p_good_improving``) at
    1-shanten; ``budget_s`` is the per-hand time guard, after which the
    remaining improving tiles keep the class prior.  The profile is cached by
    (hand, live pool, melds, value context), so the recursive checks inside
    ``_good_acceptance`` are shared across candidate discards.

    ``second_yakuhai`` is the extra value weight of a **second** live yakuhai
    unit (M27 Phase 4); ``None`` reads :data:`SECOND_YAKUHAI` /
    :data:`SECOND_YAKUHAI_WEIGHT`, and ``0`` keeps the legacy single boolean.
    """
    yak2 = (float(SECOND_YAKUHAI_WEIGHT if SECOND_YAKUHAI else 0.0)
            if second_yakuhai is None else float(second_yakuhai))
    prof = _wait_profile_cached(
        tuple(_c(v13)), _normalise_live(r34), bool(closed),
        _normalise_melds(melds),
        tuple(sorted(int(t) for t in (yakuhai_types or ()))),
        tuple(sorted(int(t) for t in (dora_types or ()))),
        int(aka), tuple(sorted(int(t) for t in (aka_types or ()))),
        bool(quality), float(budget_s or 0.0), yak2)
    if SHAPE_VALUE and int(prof.get("shanten") or 9) == 1:
        # M3.2a: keep the cached raw terminal and apply the value multiplier in
        # one place, so the cache key does not depend on the env flags.
        raw = float(prof.get("score") or 0.0)
        out = dict(prof)
        out["score_raw"] = raw
        out["score"] = float(
            raw * (float(prof.get("value_factor") or 1.0)
                   ** float(SHAPE_VALUE_ALPHA)))
        return out
    return prof


def shape_score(v13, r34=None, *, closed=True, melds=None,
                yakuhai_types=(), dora_types=(), aka=0, aka_types=()):
    """Terminal value of a 13-tile hand for the two-step lookahead.

    Tenpai: live winning tiles times their wait-shape weight times the value
    factor (the book's "acceptance x final wait x value").  One-shanten: a
    small pull for the live improving tiles, so equal tenpai chances do not
    collapse to zero.  Deeper hands contribute nothing: the lookahead is a
    speed/value proxy, not a 3-shanten planner.
    """
    prof = wait_profile(
        v13, r34, closed=closed, melds=melds,
        yakuhai_types=yakuhai_types, dora_types=dora_types, aka=aka,
        aka_types=aka_types)
    return {"score": float(prof["score"]), **{k: prof[k] for k in (
        "shanten", "tenpai", "waits", "wait_shapes", "win_tiles",
        "good_tiles", "p_good", "quality", "improving_tiles",
        "good_improving", "bad_improving", "p_good_improving",
        "perfect_good", "class",
        "pinfu", "tanyao", "iipeikou", "sanshoku", "dora", "aka",
        "value_factor")}}


def shape_summary(v13, r34=None, *, quality=False, budget_s=0.10, **kw):
    """Compact, JSON-safe shape facts for the panel / ledger.

    ``quality=True`` adds the RMS 1.5 one-ply ``good / total`` acceptance at
    1-shanten (the ledger's tie-break input).  Without it the terminal uses the
    class prior, which keeps the product path cheap.
    """
    prof = wait_profile(v13, r34, quality=bool(quality),
                        budget_s=float(budget_s), **kw)
    cs = prof.get("complex") or {}
    cls = prof.get("class") or {}
    return {
        "shanten": prof["shanten"],
        "tenpai": bool(prof["tenpai"]),
        "score": round(float(prof["score"]), 4),
        "score_raw": round(float(prof.get("score_raw", prof["score"])), 4),
        "wait_shapes": dict(prof["wait_shapes"]),
        "by_shape": dict(prof["by_shape"]),
        "win_tiles": prof["win_tiles"],
        "good_tiles": prof["good_tiles"],
        "quality": round(float(prof["quality"]), 4),
        "improving_tiles": prof["improving_tiles"],
        "good": prof.get("good_improving"),
        "bad": prof.get("bad_improving"),
        "total": prof["improving_tiles"],
        "p_good": round(float(prof.get("p_good_improving") or 0.0), 3),
        "perfect_good": bool(prof.get("perfect_good")),
        "class": cls.get("class") if cls else None,
        "n_heads": int(prof.get("n_heads") or 0),
        "two_heads": bool(prof.get("two_heads")),
        "three_heads": bool(prof.get("three_heads")),
        "peak_bonus": round(float(prof.get("peak_bonus") or 0.0), 4),
        "potential_yaku": round(float(prof.get("potential_yaku") or 0.0), 4),
        "anko_headless": bool(cls.get("anko_headless")) if cls else False,
        "serial": bool(cls.get("serial")) if cls else False,
        "quality_budget_hit": bool(prof.get("quality_budget_hit")),
        "value_factor": round(float(prof["value_factor"]), 3),
        "pinfu": prof["pinfu"], "tanyao": prof["tanyao"],
        "iipeikou": prof["iipeikou"], "sanshoku": prof["sanshoku"],
        "dora": prof["dora"], "aka": prof["aka"],
        # M27 Phase 4: how many live yakuhai units the hand holds and the
        # weight the arm served for the second one (0.0 when the arm is off)
        "yakuhai_units": prof.get("yakuhai_units", 0),
        "second_yakuhai": prof.get("second_yakuhai", 0.0),
        "complex": [k for k in (cs.get("kinds") or ())],
    }


# --------------------------------------------------------------------------- #
# M27: chiitoi final-wait (tanki) profile
# --------------------------------------------------------------------------- #
#: The last tanki of a chiitoi hand is the one wait the hand cannot change
#: cheaply, and the coarse ``tanki / 1-2`` cell cannot price it: a once-visible
#: terminal is a *good* tanki and a twice-visible simple is a near-hell wait
#: (book ch.1 s11 honour-tanki table and the bad-shape by-tile table).  The
#: S3 field case (471722, South 3) is exactly this: keeping ``1p`` (visible 1,
#: terminal) for the final tanki is better than keeping ``6m`` (visible 2,
#: simple), but the EV only saw "tanki / 1-2" for both.
#:
#: ``BELIEF_CHIITOI_TANKI`` arms the profile:
#:
#: * ``off``    -- shipped behaviour (the DP keeps ``tanki / 1-2``);
#: * ``ukeire`` -- serve the exact final-wait live count as the tenpai
#:                 ``live_bin`` only (control arm: no win-rate change);
#: * ``win``    -- scale the DP's tanki win legs by the profile's relative
#:                 final-wait win rate;
#: * ``full``   -- ``win`` plus the book ron share, i.e. the mechanism the book
#:                 states (hard-to-use tiles come out of other players' hands,
#:                 so the ron rate is what makes the wait good).
#:
#: Off by default: the arm is priced on the S3 case and the book/Tenhou gates
#: before it becomes a default (M27 Phase 2).
CHIITOI_TANKI = os.environ.get("BELIEF_CHIITOI_TANKI", "off").strip().lower()
CHIITOI_TANKI_ON = CHIITOI_TANKI not in ("", "off", "0", "none", "false", "no")
CHIITOI_TANKI_FULL = CHIITOI_TANKI in ("full", "all")

#: how the potential final waits are combined: ``weighted`` (the expected
#: final wait over the remaining singles, equal weights), ``min`` (the final
#: wait could be the worst one) or ``best`` (optimistic).
CHIITOI_TANKI_WEIGHT = os.environ.get(
    "BELIEF_CHIITOI_TANKI_WEIGHT", "weighted").strip().lower()

#: what the DP's ``tanki`` cell is taken to mean.  ``book456v1`` is the book's
#: generic number-tile bad-shape tanki (non-suji 456) at one visible copy --
#: the neutral row of the by-tile table; ``mean`` is the flat mean of the nine
#: book tile classes at the same visibility.  Only the *level* of the win mass
#: moves: the ordering across candidate discards is reference-free, because the
#: same reference divides every candidate.
CHIITOI_TANKI_REF = os.environ.get(
    "BELIEF_CHIITOI_TANKI_REF", "book456v1").strip().lower()

#: the book's by-tile bad-shape table is a turn 5-12 pooled cohort; the honour
#: table is interpolated linearly on its own printed turns.
_TANKI_TURNS = (5.0, 8.0, 12.0)


@lru_cache(maxsize=4)
def _tanki_book() -> dict:
    """The book's ``wait_win`` block (cached; the prior file is small)."""
    try:
        from . import classical
        return dict(classical.load_priors().get("wait_win") or {})
    except Exception:                       # pragma: no cover - defensive
        return {}


def _interp_turn(values, turn, xs=_TANKI_TURNS) -> float:
    ys = [float(v) for v in values]
    t = float(max(xs[0], min(xs[-1], float(turn))))
    for i in range(1, len(xs)):
        if t <= xs[i]:
            f = (t - xs[i - 1]) / (xs[i] - xs[i - 1])
            return float(ys[i - 1] + f * (ys[i] - ys[i - 1]))
    return float(ys[-1])


def tanki_class(tile: int) -> str:
    """Book bad-shape class of a **number** tile (non-suji reading).

    The book's ``suji_*`` rows need opponent-discard evidence about the wait
    tile (a 19 tanki is suji only when the 4/6 partner is gone everywhere).
    A chiitoi hand cannot establish that from its own tiles, so the non-suji
    rows are served; the suji rows are left for a future arm.
    """
    r = (int(tile) % 9) + 1
    if r in (1, 9):
        return "non_suji_19"
    if r in (2, 8):
        return "non_suji_28"
    if r in (3, 7):
        return "non_suji_37"
    return "non_suji_456"


def _tanki_number_prior(tile: int, visible: int, *, turn: float = 8.0):
    """Book win / ron-fraction of a number-tile tanki by visible copies.

    The table prints the 0- and 2-visible columns; the 1-visible value is the
    linear midpoint (a stated interpolation, not a fitted cell).  ``None`` when
    the prior file has no by-tile table.
    """
    p = _tanki_book()
    t0 = p.get("bad_shape_by_tile_0visible") or {}
    t2 = p.get("bad_shape_by_tile_2visible") or {}
    s0 = p.get("bad_shape_by_tile_0visible_tsumo") or {}
    s2 = p.get("bad_shape_by_tile_2visible_tsumo") or {}
    cls = tanki_class(tile)
    v0, v2 = t0.get(cls), t2.get(cls)
    if v0 is None and v2 is None:
        return None
    if v0 is None:
        v0 = v2
    if v2 is None:
        v2 = v0
    f = max(0.0, min(1.0, float(visible) / 2.0))
    win = (float(v0) + f * (float(v2) - float(v0))) / 100.0
    # ron fraction: 1 - tsumo/wins.  The by-tile ``tsumo`` column is the book's
    # tsumo percentage; without it, the pooled bad-shape riichi share is
    # interpolated on the book turn grid.
    share = None
    if cls in s0 and cls in s2:
        tsumo = float(s0[cls]) + f * (float(s2[cls]) - float(s0[cls]))
        if 0.0 < tsumo < 100.0:
            share = max(0.0, 1.0 - tsumo / 100.0)
    if share is None:
        try:
            share = 1.0 - _interp_turn(
                p["bad_shape_riichi"]["tsumo_share"], turn) / 100.0
        except (KeyError, TypeError, IndexError):
            share = None
    return {"win": float(win), "ron_fraction": share, "class": cls,
            "source": "book_bad_shape_tanki"}


def _tanki_reference(turn: float = 8.0, *, visible: int = 1) -> float:
    """Win rate the DP's ``tanki`` cell is taken to represent (M27)."""
    if CHIITOI_TANKI_REF == "mean":
        p = _tanki_book()
        lo, hi = [], []
        for key in ("bad_shape_by_tile_0visible",
                    "bad_shape_by_tile_2visible"):
            vals = [float(v) for v in (p.get(key) or {}).values()
                    if v is not None]
            if not vals:
                continue
            if key.endswith("0visible"):
                lo = vals
            else:
                hi = vals
        if lo and hi and len(lo) == len(hi):
            f = max(0.0, min(1.0, float(visible) / 2.0))
            m = sum(lo) / len(lo)
            n = sum(hi) / len(hi)
            return (m + f * (n - m)) / 100.0
    nb = _tanki_number_prior(4, visible, turn=turn)   # non-suji 456
    if nb:
        return float(nb["win"])
    return 0.30


def chiitoi_tanki_profile(v13, r34=None, *, turn: float = 8.0,
                          mode: str = "closed", threat: str = "none",
                          weighting: str | None = None) -> dict:
    """Potential final tanki waits of a chiitoi 1-shanten hand (M27).

    ``v13`` is the **post-discard** 13-tile hand (five pairs + three singles).
    For every single the profile prices the tanki the hand ends on if that
    single is the last unpaired tile:

    * ``live`` -- unseen copies outside our hand (the ``r34`` convention: our
      own copy is excluded, exactly like ``ukeire``),
    * ``visible`` -- ``4 - 1 (our copy) - live`` clamped to ``0..3``,
    * ``win`` -- the book's head-start win rate of that tanki: the honour table
      (``classical.honor_tanki_prior``, visibility-keyed 0/1/2) for honours,
      the bad-shape by-tile table for numbers,
    * ``ron_fraction`` -- the share of those wins that are ron.

    ``weighted`` (default) is the expected final wait over the remaining
    singles with equal weights; ``min`` / ``best`` are the conservative and
    optimistic arms.  ``scale`` is the win-rate ratio against the reference
    wait (:data:`CHIITOI_TANKI_REF`), which is what the EV applies to the DP's
    tanki win legs.

    Returns ``available=False`` (with a ``reason``) when the hand is not a
    chiitoi 1-shanten or no single has a book cell.
    """
    c = _c(v13)
    n_pairs = sum(1 for n in c if n >= 2)
    n_single = sum(1 for n in c if n == 1)
    if not (n_pairs == 5 and n_single == 3 and int(sum(c)) == 13):
        return {"available": False, "reason": "not a chiitoi 1-shanten",
                "singles": [], "flag": CHIITOI_TANKI}
    live = ([int(x) for x in np.asarray(r34, dtype=np.int64).reshape(-1)[:34]]
            if r34 is not None else [3] * 34)
    singles = []
    for t in range(34):
        if int(c[t]) != 1:
            continue
        lv = max(0, min(4, int(live[t])))
        vis = max(0, min(3, 4 - 1 - lv))
        honor = bool(t >= 27)
        rank = None if honor else (t % 9) + 1
        row = {"tile": int(t), "live": int(lv), "visible": int(vis),
               "honor": honor, "terminal": bool(rank in (1, 9)),
               "rank": rank, "class": None, "win": None,
               "ron_fraction": None, "ron_rate": None, "source": None}
        if honor:
            try:
                from . import classical
                hb = classical.honor_tanki_prior(turn, vis)
            except Exception:               # pragma: no cover - defensive
                hb = {}
            if hb.get("available") and hb.get("win") is not None:
                row.update(win=float(hb["win"]),
                           ron_fraction=float(hb.get("ron_fraction") or 0.0),
                           ron_rate=float(hb.get("ron_rate") or 0.0),
                           source="book_honor_tanki")
        if row["win"] is None:
            nb = _tanki_number_prior(t, vis, turn=turn)
            if nb:
                row.update({"win": float(nb["win"]),
                            "ron_fraction": nb.get("ron_fraction"),
                            "class": nb.get("class"),
                            "source": nb.get("source")})
        if row["win"] is None:
            continue
        singles.append(row)
    w = str(weighting or CHIITOI_TANKI_WEIGHT or "weighted").lower()
    out = {"available": bool(singles), "singles": singles,
           "weighting": w, "mode": str(mode), "threat": str(threat),
           "turn": float(turn), "flag": CHIITOI_TANKI,
           "source": "chiitoi_tanki_profile"}
    if not singles:
        out["reason"] = "no book tanki cell for this hand"
        return out
    wins = [float(s["win"]) for s in singles]
    if w == "min":
        q = min(wins)
    elif w in ("best", "max"):
        q = max(wins)
    else:
        q = sum(wins) / len(wins)
        w = "weighted"
    shares = [float(s["ron_fraction"]) for s in singles
              if s.get("ron_fraction") is not None]
    ref = _tanki_reference(turn=turn)
    out.update({
        "weighting": w,
        "final_wait_win": float(q),
        "min_win": float(min(wins)), "best_win": float(max(wins)),
        "reference_win": float(ref),
        "reference": CHIITOI_TANKI_REF,
        "scale": (float(q / ref) if ref > 0 else 1.0),
        "ron_fraction": (sum(shares) / len(shares) if shares else None),
        "live_mean": (sum(float(s["live"]) for s in singles) / len(singles)),
        "visible_mean": (sum(float(s["visible"]) for s in singles)
                         / len(singles)),
    })
    return out


def next_tenpai_bin(v13, *, closed=True, shanten=None, r34=None, melds=None):
    """Guess of the tenpai **a 1-shanten hand is heading for** (M23).

    The EV's DP reaches tenpai through a generic state and used to price that
    state at ``shape="unknown"`` / ``live="1-2"`` -- i.e. the kanchan/tanki
    level.  The measured ``tenpai_cycle`` table says that is wrong by a factor
    of ~3: at a fixed (turn 5-8, closed, no threat) a **ryanmen** tenpai wins
    20.3 %% of cycles against 6.9 %% for a kanchan and 7.2 %% for a tanki.  A
    hand that keeps a double ryanmen therefore has to be priced with a
    ryanmen-shaped future, or every wider-but-worse discard looks free.

    The RMS 1.5 iishanten classes name exactly this coupling: ``perfect`` =
    ryanmen + ryanmen, ``extra_tile`` = two joints plus a spare tile,
    ``headless`` / ``sticky`` = kanchan-ish, chiitoi = tanki, a closed set
    headless = shanpon.  The mapping below is the book's, not a fitted one:
    it only picks *which measured cell* prices the future tenpai.

    Returns ``{"shape_set", "live_bin", "class", "source"}``; ``shape_set`` is
    ``"unknown"`` (and ``live_bin`` ``"1-2"``) when the hand is not 1-shanten,
    which is exactly the pre-M23 lookup.

    The mapping is *structural*: a 1-shanten hand completes through its best
    joint (ryanmen / ryankan -> a two-sided tenpai, kanchan / penchan -> the
    closed one), and a hand with no joint can only pair up (tanki) or use a
    second pair (shanpon).  The RMS class is carried as a diagnostic label;
    it is not required for the mapping, so every 1-shanten hand is covered.
    """
    out = {"shape_set": "unknown", "live_bin": "1-2", "class": None,
           "source": "default"}
    sh = shanten
    if sh is None:
        try:
            vv = np.asarray(v13, dtype=np.int64)
            sh = ownhand.shanten_of(vv, closed=bool(closed)) \
                if int(vv.sum()) == 13 else None
        except Exception:                   # pragma: no cover - defensive
            sh = None
    if sh is None or int(sh) != 1:
        return out
    try:
        st = blocks.best_structure(
            np.asarray(v13, dtype=np.int64), closed=bool(closed),
            shanten=int(sh), r34=r34)
    except Exception:                       # pragma: no cover - defensive
        st = {}
    try:
        cls = iishanten_class(v13, closed=bool(closed), shanten=int(sh),
                              r34=r34, melds=melds, structure=st)
        out["class"] = cls.get("class")
    except Exception:                       # pragma: no cover - defensive
        cls = {}
    special = str(st.get("special") or "")
    if special in ("chiitoi", "kokushi"):
        out.update(shape_set="tanki", live_bin="1-2", source=special)
        return out
    kinds = [str(b.get("kind")) for b in (st.get("taatsu") or [])]
    best = None
    for k in ("ryankan", "ryanmen", "kanchan", "penchan"):
        if k in kinds:
            best = k
            break
    if best in ("ryankan", "ryanmen"):
        out.update(shape_set="ryanmen", live_bin="5+", source="joint")
    elif best in ("kanchan", "penchan"):
        out.update(shape_set=str(best), live_bin="3-4", source="joint")
    else:
        npairs = int(st.get("n_pairs") or 0)
        if npairs >= 2:
            out.update(shape_set="shanpon", live_bin="3-4", source="shanpon")
        else:
            out.update(shape_set="tanki", live_bin="1-2", source="tanki")
    return out


def tiebreak_key(row, *, use_lookahead: bool = True, fallback: str = "mech",
                 block_first: bool = False, value_first: bool | None = None,
                 accept_mode: str | None = None):
    """Book-shape key used **only inside the EV tie band** (M1a).

    Lexicographic: shanten, then -- for a **developing** hand -- the discard
    class (what the tile breaks), then the static terminal (wait quality for a
    tenpai remainder, the live acceptance count at 1-shanten), then live
    ryanmen tiles, then the value factor, then the two-step score if present,
    then the mechanical (or M13 exact-ukeire) tile key.  A missing shape block
    sorts last; the EV values are untouched.  ``use_lookahead=False`` omits the
    partial ``shape_ev`` column.  ``fallback="hiso"`` uses the M13 key
    (isolated-first, then exact unseen ukeire) instead of the mechanical key.

    M2 kept this order: the RMS 1.5 ``good / total`` terminal and the class
    prior are reported on the row (``shape.good`` / ``shape.class``) but the
    A/B measured them worse than the count, so they are diagnostics, not the
    ordering key.

    **M22 (block integrity).** Inside an EV tie the shape terminal used to
    decide alone, and it is a monotone function of the live acceptance count --
    the same quantity the EV had already declared tied.  So the band was
    ordered by ukeire a second time, and a discard that *broke a completed
    set* to gain one or two live tiles won the tie (``belief.audit_blocks``
    measured 38 / 1,972 decisions, 3 % of the 1-2-shanten population).  The
    book order is explicit (RMS 1.5 / five-block theory): keep the completed
    set, cut the isolated tile, and only then compare acceptance.  For a
    developing hand (post-discard shanten >= 1) the discard class therefore
    comes **before** the shape terminal.  A tenpai band is unchanged: there
    the trade *is* wait quality (a ryanmen is worth ~3x a kanchan, measured in
    ``tenpai_cycle``), so the shape terminal must keep deciding it.
    ``block_first`` is the **M22 arm only**; it lost the book gate
    (45.27 % -> 36.96 % clean primary on the 786-row WWYD ledger, see
    ``belief.ev_own.EV_BLOCK_TIEBREAK``), so it defaults off.

    **M24.** Two optional arms, both measured on the same 786-row ledger by
    re-ranking its stored option rows:

    * ``value_first`` (``SHAPE_VALUE_FIRST``, ``BELIEF_SHAPE_VALUE_AXIS``)
      moves ``-value_factor`` ahead of the terminal.  The book trades a tile or
      two of acceptance for a keepable dora / live yakuhai / pinfu more often
      than the 0.04 dora weight implies; the offline re-rank moved the discard
      lane 43.2 % -> 44.5 % (band 25) / 43.6 % -> 45.1 % (band 50).
    * ``accept_mode`` (``SHAPE_ACCEPT_MODE``, ``BELIEF_SHAPE_ACCEPT``) adds the
      **exact** noten acceptance count after the terminal (``"on"`` everywhere,
      ``"lowres"`` only where the measured develop cell saturates at ``9+``).
      Offline it looked like +0.5-0.7 pp as a late term, but on the product path
      it is **negative** (-0.26 pp discard lane, +12 W / -14 L) and it dilutes
      the value arm, so it ships **off**.  It never displaces the terminal and a
      tenpai band never gets it (its wait quality already is the acceptance).

    Neither arm changes an EV value.  ``value_first`` is the shipped default
    since M24; ``accept_mode`` is the M24 control/knob (default ``off``).
    """
    sh = row.get("shanten")
    sh = 99 if sh is None else int(sh)
    shape = row.get("shape") or {}
    has = 1 if shape else 0
    look = (-float(row.get("shape_ev") or 0.0)
            if use_lookahead and row.get("shape_ev") is not None else 0.0)
    base = (blocks.hiso_key(row) if fallback == "hiso"
            else blocks.mechanical_key(row))
    # M24: exact acceptance is new information only for a *noten* band whose
    # measured develop cell saturates; a tenpai band already orders on its wait
    # quality (``score``), so the improving count is never added there.
    mode = str(SHAPE_ACCEPT_MODE if accept_mode is None else accept_mode).lower()
    lowres = bool((row.get("resolution") or {}).get("low_resolution"))
    accept = ()
    if int(sh) >= 1 and not bool(row.get("tenpai")):
        if mode in ("on", "1", "true", "all") or (
                mode in ("lowres", "low-res", "low") and lowres):
            imp = shape.get("improving_tiles")
            if imp is None:
                imp = shape.get("total")
            accept = (-int(imp or 0),)
    vf = -float(shape.get("value_factor") or 0.0)
    terminal = -float(shape.get("score") or 0.0)
    good = -int(shape.get("good_tiles") or 0)
    use_value_first = (SHAPE_VALUE_FIRST if value_first is None
                       else bool(value_first))
    if use_value_first:
        # value, terminal, good, then the exact count (the measured "D" order)
        tail = (vf, terminal, good, *accept, look, -has, base)
    else:
        # terminal, good, value, then the exact count ("B" order)
        tail = (terminal, good, vf, *accept, look, -has, base)
    if sh >= 1 and block_first:
        # developing hand: structural integrity first (M22)
        brk = int(blocks.BREAK_RANK.get(
            str((row.get("block") or {}).get("breaks")), 9))
        return (int(sh), int(brk), *tail)
    return (int(sh), *tail)
