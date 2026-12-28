"""Classical suji counting as a structural wait prior.

Riichi is declared on ~90 % of tenpai hands (dama is the exception: keeping a
hand hidden usually gives up expected value), so the useful defensive question
is not "will they riichi?" but "**which** tiles can a tenpai hand be waiting
on?".  Experienced players answer it with suji: a two-sided (ryanmen) wait is
the overwhelmingly common wait, and a discarded tile rules out the two-sided
shapes that pass through it.

There are **18 suji classes**, six per suit.  Class ``a`` (``1 <= a <= 6``) is
the ryanmen pair ``(a, a + 3)``, i.e. it waits on ``a - 1`` and ``a + 4``.  A
tile of 1-based rank ``s`` belongs to the classes ``s`` and ``s - 3``:

================  ===================  ======================================
tile rank s       classes containing   interpretation
================  ===================  ======================================
1, 2, 3, 7, 8, 9  1                    one two-sided shape can wait on it
4, 5, 6           2                    two two-sided shapes can wait on it
honours           -                    no suji logic (tanki / shanpon / kokushi)
================  ===================  ======================================

Every class is shared by two tiles, so ``sum(counts) = 2 * 18 = 36``.  A
discard of rank ``s`` kills the classes ``s`` and ``s - 3`` (a wait through a
tile the opponent has discarded is furiten), which is exactly the classical
"2p kills the 2-5 wait, 3p kills the 3-6 wait".
"""

from __future__ import annotations

import numpy as np

from .prior import NUM_TYPES

__all__ = [
    "SUJI_PER_SUIT", "WAITS_PER_TENPAI_HAND", "HONOR_FLOOR", "DEAD_SUJI_FLOOR",
    "dead_classes", "suji_counts", "suji_prior", "prior_for_snap",
]

SUJI_PER_SUIT = 6
WAITS_PER_TENPAI_HAND = 1.65     # measured on the 2023/2024 label set
HONOR_FLOOR = 0.25               # counts-units weight of an honour wait
DEAD_SUJI_FLOOR = 0.15           # fully suji-dead suited tile (tanki/kanchan)


def _fold(tile: int) -> int:
    """34-type id (red fives 34/35/36 fold onto their type)."""
    t = int(tile)
    return t - 27 if t >= 34 else t


def dead_classes(river) -> set:
    """``{(suit, a)}`` classes killed by the tiles in ``river``.

    ``river`` holds 34-type ids (reds already folded).  Honours have no suji.
    """
    dead = set()
    for t in river:
        t = _fold(t)
        if t >= 27:
            continue
        suit, s = divmod(t, 9)
        s += 1                                    # 1-based rank
        for a in (s, s - 3):
            if 1 <= a <= SUJI_PER_SUIT:
                dead.add((suit, a))
    return dead


def suji_counts(river, *, honor_floor: float = HONOR_FLOOR,
                dead_floor: float = DEAD_SUJI_FLOOR) -> np.ndarray:
    """Per-tile number of alive suji classes, with floors (counts units)."""
    dead = dead_classes(river)
    out = np.zeros(NUM_TYPES, dtype=np.float32)
    for k in range(27):
        suit, r = divmod(k, 9)
        s = r + 1
        alive = sum(1 for a in (s, s - 3)
                    if 1 <= a <= SUJI_PER_SUIT and (suit, a) not in dead)
        out[k] = float(alive) if alive else float(dead_floor)
    out[27:] = float(honor_floor)
    return out


def suji_prior(river, *, waits_per_hand: float = WAITS_PER_TENPAI_HAND,
               honor_floor: float = HONOR_FLOOR,
               dead_floor: float = DEAD_SUJI_FLOOR) -> np.ndarray:
    """Waiting distribution implied by the river, scaled to one tenpai hand.

    ``sum(prior) == waits_per_hand`` (1.65 by default), so the values are
    directly comparable with :func:`belief.waits.structural_waits` labels
    (``wait`` cells) and can be multiplied into a deal-in probability.
    """
    c = suji_counts(river, honor_floor=honor_floor, dead_floor=dead_floor)
    total = float(c.sum())
    if total <= 0:                                # pragma: no cover - defensive
        return np.full(NUM_TYPES, waits_per_hand / NUM_TYPES, dtype=np.float32)
    return (c * (float(waits_per_hand) / total)).astype(np.float32)


def prior_for_snap(snap: dict, observer: int, *, deal: bool = False,
                   **kw) -> np.ndarray:
    """(3, 34) suji priors for the observer-relative opponent regions.

    Row ``z`` is the opponent ``(observer + z + 1) % 4``.  With ``deal=True``
    the opponent's own river tiles (furiten) are zeroed and the prior is
    renormalised -- that is the version that composes with a legal-ron factor,
    while the structural version compares against the ``wait`` label.
    """
    o = int(observer)
    out = np.zeros((3, NUM_TYPES), dtype=np.float32)
    rivers = snap.get("rivers") or []

    def _tiles(entry) -> list:
        """Tracker rivers store ``(tile, seat, tsumogiri, riichi)`` tuples."""
        out_ = []
        for e in entry or []:
            out_.append(int(e[0]) if isinstance(e, (tuple, list, np.ndarray))
                        else int(e))
        return out_

    for z in range(3):
        seat = (o + z + 1) % 4
        river = _tiles(rivers[seat] if seat < len(rivers) else [])
        p = suji_prior(river, **kw)
        if deal:
            mask = np.ones(NUM_TYPES, dtype=bool)
            mask[np.unique(np.asarray(river, dtype=np.int64))] = False
            p = p * mask
            tot = float(p.sum())
            if tot > 0:
                p = p * (float(kw.get("waits_per_hand",
                                      WAITS_PER_TENPAI_HAND)) / tot)
        out[z] = p
    return out
