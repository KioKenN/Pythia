"""Named opponent concepts: the Milestone-4 concept taxonomy and rules layer.

The shipped transformer has a concept head over the three opponents (regions
z = 0..2 = seats ``(observer + z + 1) % 4``) whose columns are fixed by
``CONCEPT_NAMES``.  This module holds that taxonomy plus the shared rules
pieces the other analysis layers build on:

* :func:`effective_hand` -- the virtual 34-count hand of an open seat
  (concealed tiles + three tiles per meld set), the convention every shanten
  and wait derivation in Pythia uses;
* :func:`functional_honour_availability` -- the public-fact upper bound on a
  seat's yakuhai feasibility;
* :func:`rule_tenpai` -- the deterministic tenpai override (riichi, four
  melds + tanki) that no model head may contradict.

Concept vector layout (``CONCEPT_NAMES``):

=====  ============  =========================================================
col    name          label (from the concealed hand + public melds)
=====  ============  =========================================================
0      tenpai        1.0 iff effective shanten == 0 (structural: yaku and
                     furiten deliberately excluded -- the rules layer owns
                     that distinction).  Riichi-accepted opponents are
                     tenpai by rule; the flag is exposed in ``known`` so the
                     report/eval can apply the deterministic override.
1      shanten       effective shanten clipped to 0..5 (5 = "5+")
2      chiitoi       seven-pairs shanten clipped to 0..6; **only valid for
                     closed hands** (validity mask 0 when melds exist)
3      toitoi_cnt    concealed pairs/triplets + melded triplets, clipped 0..4
4      toitoi_ok     1.0 iff toitoi_cnt >= 3
5      suit_frac     fraction of concealed tiles in the dominant suit
6      honitsu       1.0 iff at most one suit is present (honors allowed)
7      chinitsu      1.0 iff exactly one suit and no honors
8      termhonor     fraction of concealed tiles that are terminals/honors
9      yakuhai       1.0 iff a functional honor (seat/round wind, dragons)
                     is held as a concealed pair/triplet or melded triplet
=====  ============  =========================================================

**Effective shanten for open hands.**  The ``mahjong`` shanten calculator
takes a plain 34-count vector of a closed hand.  The virtual hand used here
is *concealed + 3 tiles per meld set* (kan melds contribute their set of
three -- the fourth kan tile is dead; kakan contributes nothing because the
original pon set is already counted).
At any pre-discard observation point this totals 13 or 14, with one
legitimate exception: immediately after a chi/pon claim the claimer
holds 15 physical tiles and is about to discard one *concealed* tile,
so the tenpai/shanten value of such a state is the exact discard-shanten
(minimum over concealed-held types of the shanten of the 14-tile
remainder).  For open hands chiitoitsu/kokushi are disabled (closed-hand
shapes).

Shanten values come from the vendored pure-Python ``mahjong`` calculator, so
this module stays free of JAX.
"""

from __future__ import annotations

import os
import sys

import numpy as np

from . import paths  # noqa: F401  (sys.path bootstrap)

__all__ = [
    "CONCEPT_NAMES", "effective_hand", "functional_honour_availability",
    "rule_tenpai",
]

CONCEPT_NAMES = (
    "tenpai", "shanten", "chiitoi", "toitoi_cnt", "toitoi_ok",
    "suit_frac", "honitsu", "chinitsu", "termhonor", "yakuhai",
)


WIND_BASE = 27                 # E=27 S=28 W=29 N=30, dragons 31..33

#: M28: the four-meld tanki rule is a correctness fix; the switch exists only
#: for the paired A/B (``BELIEF_RULE_TENPAI=0`` restores the model head).
RULE_TENPAI = os.environ.get("BELIEF_RULE_TENPAI", "1").strip().lower() not in (
    "0", "off", "false", "no", "none")
_TRIPLET_KINDS = ("pon", "kan_open", "kan_closed", "kan_added")
_RED_FOLD = {34: 4, 35: 13, 36: 22}


def _ensure_mahjong_import() -> None:
    """Import the vendored pure-Python ``mahjong`` calculator (no JAX).

    ``belief.paths`` puts ``Pythia/vendor`` on ``sys.path`` before this is
    called, so the import resolves to the pinned 2.0.0 snapshot rather than a
    pip-installed copy.
    """
    if "mahjong.shanten" in sys.modules:
        return
    import mahjong.shanten  # noqa: F401  (vendored via belief.paths)


def effective_hand(snap: dict, seat: int) -> np.ndarray:
    """Virtual hand: concealed counts + 3 tiles per meld set.

    Every meld entry contributes its first three tiles as one completed
    set; the fourth tile of a kan (and the added tile of a kakan) is dead
    (locked in the meld, never a hand tile).  ``kan_added`` **replaces** the
    original pon in the tracker (``RoundTracker._feed_kakan``), so it must
    contribute its own three tiles -- skipping it (the pre-M7 behaviour) made
    every kakan hand 3 tiles short, which silently removed all such hands from
    the wait / tenpai / payment labels.

    At any pre-discard observation point the total is 13 or 14 -- except
    immediately after a chi/pon claim, where the claimer temporarily
    holds 15 physical tiles (the claimed tile is inside the meld) and
    one *concealed* tile is about to be discarded; the shanten of such a
    state is the exact discard-shanten (min over concealed-held types of
    the shanten of the 14-tile remainder).  Per-type counts stay <= 4 (a
    kan's set tiles plus at most one concealed copy).
    """
    v = np.asarray(snap["hands34"][seat], dtype=np.int64).copy()
    for kind, tiles in snap["melds"][seat]:
        for t in tuple(tiles)[:3]:
            v[_RED_FOLD.get(int(t), int(t))] += 1
    return v


def _functional_honors(snap: dict, seat: int) -> frozenset:
    """Yaku-scoring honor types for ``seat``: dragons + seat/round wind."""
    meta = snap.get("round_meta")
    oya = int(meta[3]) if meta else 0
    bakaze = int(meta[1]) if meta else 0
    return frozenset((WIND_BASE + (seat - oya) % 4, WIND_BASE + bakaze,
                      31, 32, 33))


def functional_honour_availability(snap: dict, view: dict, seat: int) -> dict:
    """Public-fact upper bound on ``seat``'s yakuhai feasibility.

    ``yakuhai`` (the concept) is 1 iff this seat holds a *functional* honour
    -- its seat wind, the round wind, or a dragon -- as a concealed pair or
    triplet, or as a melded triplet.  Both require a copy of that honour type
    the observer has not seen, so ``view["r34"]`` bounds it publicly:

    * ``unseen``      -- total unseen copies of this seat's functional honours
      (an upper bound on what it could hold);
    * ``pair_capable`` -- how many of those types still have >= 2 unseen
      copies (each could become a concealed pair);
    * ``feasible``    -- ``pair_capable >= 1`` or a public melded triplet of a
      functional honour.  When False a yakuhai pair/triplet is *impossible*.

    The concept head is an unmasked sigmoid, so it still spends ~0.11
    probability mass on the 0.28 % of test cells where this is False; the
    report uses ``feasible`` to annotate (and mask) its ``yakuhai`` display.
    Public facts only -- unseen counts are the observer's, the melds are open;
    no hidden-hand field is read.
    """
    r34 = np.asarray(view["r34"], dtype=np.int64)
    fh = _functional_honors(snap, seat)
    unseen = int(sum(int(r34[t]) for t in fh))
    pair_capable = int(sum(1 for t in fh if int(r34[t]) >= 2))
    meld_triplet = False
    for kind, tiles in snap.get("melds", [[]] * 4)[seat]:
        if str(kind) not in _TRIPLET_KINDS or not tiles:
            continue
        t0 = int(tiles[0])
        t0 = _RED_FOLD.get(t0, t0) if t0 >= 34 else t0
        if t0 in fh:
            meld_triplet = True
            break
    return {"unseen": unseen, "pair_capable": pair_capable,
            "feasible": bool(pair_capable >= 1 or meld_triplet)}


def rule_tenpai(snap: dict, view: dict, seat: int) -> dict | None:
    """Public rule fact for a **four-meld tanki** hand.

    A hand with four declared melds and one concealed tile is a tanki wait by
    shape.  The concealed tile is hidden, so the observer cannot know *which*
    tile it is; under the uniform hidden-tile posterior the hand is tenpai
    unless the single happens to be the last unseen copy of its type (a dead
    wait).  With ``r34[t]`` unseen copies of type ``t``::

        P(live tanki) = sum_{t: r34[t] >= 2} r34[t] / sum_t r34[t]

    The one invisible copy is the concealed single itself, so ``r34[t] - 1``
    is the number of winning copies if the single is ``t``.

    This is deliberately **public information only** (melds, concealed sizes
    and the observer's unseen counts); it never reads ``hands34``.  A riichi
    hand is handled by the caller's riichi override first.

    Returns ``None`` when the rule does not apply.  ``shape`` is the rule's
    structural tenpai (1.0 for a tanki hand), ``live`` is the posterior used
    for deal-in weighting, and ``dead_wait_risk`` is ``1 - live``.
    """
    if not RULE_TENPAI:
        return None
    try:
        seat = int(seat)
        melds = (snap.get("melds") or [[]] * 4)[seat]
        sizes = snap.get("concealed_sizes") or [0] * 4
        concealed = int(sizes[seat])
        r34 = np.asarray((view or {}).get("r34") or [], dtype=np.int64)
    except (TypeError, IndexError, ValueError):
        return None
    if len(melds) != 4 or concealed != 1 or r34.size != 34:
        return None
    total = int(r34.sum())
    if total <= 0:
        return None
    live = int(r34[r34 >= 2].sum()) / float(total)
    live = float(max(0.0, min(1.0, live)))
    return {
        "shape": 1.0,
        "live": live,
        "dead_wait_risk": float(1.0 - live),
        "source": "rule: 4 melds + tanki",
        "concealed": int(concealed),
        "n_melds": int(len(melds)),
        "unseen_total": int(total),
    }
