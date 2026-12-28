"""Binning helpers shared with the shipped EV tables.

The shipped tables were aggregated over coarse cells; these helpers reproduce
the cell keys the lookups use, so a live state lands in the same bin the table
was fitted on:

* :func:`_ukeire_fine` -- the M12.3b fine acceptance bins;
* :func:`_yaku_need_bin` -- the open-hand yaku-distance bins;
* :data:`_TURN_REP` -- the representative turn of each coarse turn bin.
"""

from __future__ import annotations

from . import paths  # noqa: F401


def _ukeire_fine(u) -> str:
    """M12.3b fine acceptance bins (the coarse 9+ cell split in four)."""
    if u is None:
        return "na"
    u = int(u)
    if u == 0:
        return "0"
    if u <= 2:
        return "1-2"
    if u <= 4:
        return "3-4"
    if u <= 8:
        return "5-8"
    if u <= 12:
        return "9-12"
    if u <= 18:
        return "13-18"
    if u <= 27:
        return "19-27"
    return "28+"


def _yaku_need_bin(n) -> str:
    """Open-hand yaku distance bin for the M12.3b ``develop_yaku`` cell."""
    if n is None:
        return "closed"
    n = int(n)
    if n <= 0:
        return "0"
    if n <= 2:
        return "1-2"
    if n <= 4:
        return "3-4"
    return "5+"


_TURN_REP = {"1-4": 2.5, "5-8": 6.5, "9-12": 10.5, "13-16": 14.5,
             "17+": 18.0}
