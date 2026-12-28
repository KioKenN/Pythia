"""136-slot deck layout constants (JAX-free).

These are the deck indices used by the wall reconstruction and the round
tracker.  They are kept in a module of their own, free of JAX, so importing
the constants does not pull the model stack into the process.

Layout:

* ``84..135``      dealt hands, 13 per player in ``tehais`` order
* ``83 down to 14`` live-wall draws in ``tsumo``-event order (70 slots)
* ``10..13``       rinshan draws in kan order
* ``9,7,5,3,1``    dora indicators (initial + kan dora in reveal order)
* ``8,6,4,2,0``    ura indicators (reveal-ordered, paired slot-wise)
"""

from __future__ import annotations

KAN_DORA_IX = [9, 7, 5, 3, 1]
URA_DORA_IX = [8, 6, 4, 2, 0]
RINSHAN_BASE_IX = 10
LIVE_WALL_START_IX = 83  # first live-wall draw
HAND_DEAL_START_IX = 84  # deck[84:136] reshaped (4, 13) are the dealt hands

__all__ = [
    "KAN_DORA_IX", "URA_DORA_IX", "RINSHAN_BASE_IX", "LIVE_WALL_START_IX",
    "HAND_DEAL_START_IX",
]
