"""MJAI round replay -> 136-slot wall reconstruction (no JAX).

The deck constants live in :mod:`belief.wall_layout`, so this module stays free
of JAX and fork-safe.

Deck layout:

* ``84..135``  dealt hands, 13 per player in ``tehais`` order
* ``83 down to 14``  live-wall draws in ``tsumo``-event order (70 slots)
* ``10..13``   rinshan draws in kan order
* ``9,7,5,3,1`` dora indicators (initial + kan dora in reveal order)
* ``8,6,4,2,0`` ura indicators (reveal-ordered, paired slot-wise)

Undrawn slots are leftover-filled deterministically (tiles 0..36 in id order
into the first empty slots).  The leftover *multiset* is exact -- every tile
that appeared in the log (hands, draws, revealed markers) was placed -- so the
hidden-wall per-type counts derived from the wall are exact ground truth even
though the arrangement of never-used slots is not recoverable.
"""

from __future__ import annotations

from analysis.tiles import string_to_tile, tile_limit

from .wall_layout import (  # JAX-free deck constants
    HAND_DEAL_START_IX,
    KAN_DORA_IX,
    LIVE_WALL_START_IX,
    RINSHAN_BASE_IX,
    URA_DORA_IX,
)

NUM_LIVE_DRAWS = 70
KAN_EVENT_TYPES = ("ankan", "kakan", "daiminkan")

__all__ = ["WallError", "WallBuilder", "split_rounds", "NUM_LIVE_DRAWS"]


class WallError(RuntimeError):
    """Raised when a round log cannot be reconstructed into a 136-slot wall."""


def split_rounds(events: list) -> list:
    """Split a validated game event list into ``[(start_kyoku, in-round events)]``."""
    rounds = []
    current = None
    for ev in events:
        t = ev["type"]
        if t == "start_kyoku":
            current = (ev, [])
            rounds.append(current)
        elif t == "end_kyoku":
            if current is None:
                raise WallError("end_kyoku without start_kyoku")
            current = None
        elif t in ("start_game", "end_game"):
            continue
        else:
            if current is None:
                raise WallError(f"event {t} outside a kyoku")
            current[1].append(ev)
    if not rounds:
        raise WallError("game has no rounds")
    return rounds


class WallBuilder:
    """Reconstructs a round's 136-slot wall from its MJAI events."""

    def __init__(self, start_ev: dict, aka: bool = True):
        self.aka = aka
        self.wall: list = [None] * 136
        self.used: dict[int, int] = {}
        self.live_draws = 0
        self.rinshan_draws = 0
        self.dora_markers = [start_ev["dora_marker"]]
        self.ura_markers: list = []
        for p, hand in enumerate(start_ev["tehais"]):
            for i, s in enumerate(hand):
                self._place(HAND_DEAL_START_IX + 13 * p + i, string_to_tile(s))
        self._place(KAN_DORA_IX[0], string_to_tile(start_ev["dora_marker"]))

    def _place(self, ix: int, tile: int) -> None:
        if not 0 <= ix < 136:
            raise WallError(f"wall index {ix} out of range")
        if self.wall[ix] is not None:
            raise WallError(f"wall slot {ix} assigned twice (tile {tile})")
        limit = tile_limit(tile, aka=self.aka)
        if self.used.get(tile, 0) >= limit:
            raise WallError(f"tile {tile} used more than {limit} times")
        self.wall[ix] = int(tile)
        self.used[tile] = self.used.get(tile, 0) + 1

    def feed(self, round_events: list) -> None:
        pending_rinshan_actor = None  # kan awaiting its rinshan draw
        for ev in round_events:
            t = ev["type"]
            if t == "tsumo":
                tile = string_to_tile(ev["pai"])
                is_rinshan = ev["actor"] == pending_rinshan_actor
                pending_rinshan_actor = None
                if is_rinshan:
                    if self.rinshan_draws >= 4:
                        raise WallError("more than 4 rinshan draws")
                    self._place(RINSHAN_BASE_IX + self.rinshan_draws, tile)
                    self.rinshan_draws += 1
                else:
                    if self.live_draws >= NUM_LIVE_DRAWS:
                        raise WallError("more than 70 live-wall draws")
                    self._place(LIVE_WALL_START_IX - self.live_draws, tile)
                    self.live_draws += 1
            elif t == "dora":
                # a kan-dora reveal does not cancel the pending rinshan draw
                self.dora_markers.append(ev["dora_marker"])
                k = len(self.dora_markers) - 1
                if k >= len(KAN_DORA_IX):
                    raise WallError("more than 4 kan dora reveals")
                self._place(KAN_DORA_IX[k], string_to_tile(ev["dora_marker"]))
            elif t in KAN_EVENT_TYPES:
                pending_rinshan_actor = ev["actor"]
            else:
                pending_rinshan_actor = None
            if t == "hora":
                for i, s in enumerate(ev["ura_markers"]):
                    if i >= len(URA_DORA_IX):
                        raise WallError("more than 5 ura dora markers")
                    if i == len(self.ura_markers):
                        self.ura_markers.append(s)
                        self._place(URA_DORA_IX[i], string_to_tile(s))
                    elif self.ura_markers[i] != s:
                        raise WallError(
                            f"inconsistent ura markers across hora events: "
                            f"{s} vs {self.ura_markers[i]}"
                        )

    def finish(self) -> list:
        """Leftover-fill the undrawn slots deterministically and return the wall."""
        for v in range(37):
            missing = tile_limit(v, aka=self.aka) - self.used.get(v, 0)
            for _ in range(missing):
                try:
                    ix = self.wall.index(None)
                except ValueError:
                    raise WallError("wall over-full while leftover-filling") from None
                self.wall[ix] = v
                self.used[v] = self.used.get(v, 0) + 1
        if any(w is None for w in self.wall):
            raise WallError("wall under-full after leftover-filling")
        return list(self.wall)
