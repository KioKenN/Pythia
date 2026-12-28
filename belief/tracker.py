"""Round tracker: public-state replay + privileged labels from the wall.

Replays a round's packed event stream (``belief.events``) against its
reconstructed 136-slot wall (``belief.wallbuild``) and maintains, at every
observation point, both:

* the **public state** every player sees (rivers with tsumogiri/riichi flags,
  melds with red identity, revealed dora indicators, concealed hand sizes,
  riichi states, call/kan/draw counters), and
* the **privileged labels** the belief model is trained against -- the exact
  per-player concealed tile counts and the exact hidden-wall counts.

Observation points are the moments *before each discard* (``dahai``); the
discarded tile is the natural next-action target.  Every snapshot's hidden
labels satisfy exact conservation: for each of the 37
tile ids (34 types + 3 red fives)

    concealed(4 players) + melds + rivers + revealed dora + hidden wall
        == tile id multiplicity (4, or 3 black + 1 red for a five)

and each player's concealed hand size is

    13 + draws taken - tiles melded out - discards made

Both invariants are enforced (optionally per event) and cross-check every
``tsumo``/``dora`` event tile against its fixed wall slot, which makes the
tracker self-validating on real logs.
"""

from __future__ import annotations

from .events import (
    ANKAN,
    CHI,
    DAHAI,
    DAIMINKAN,
    DORA,
    HORA,
    KAKAN,
    PON,
    REACH,
    REACH_ACCEPTED,
    RYUKYOKU,
    TSUMO,
)
from .wallbuild import (
    HAND_DEAL_START_IX,
    KAN_DORA_IX,
    LIVE_WALL_START_IX,
    RINSHAN_BASE_IX,
)

__all__ = ["TrackerError", "RoundTracker"]

RED_OF_TYPE = {4: 34, 13: 35, 22: 36}  # tile_type -> red five tile id
OPEN_MELD_KINDS = frozenset(("chi", "pon", "kan_open", "kan_added"))


class TrackerError(RuntimeError):
    """Raised when an event stream is inconsistent with the wall/state."""


def _multiplicities(aka: bool = True) -> list:
    """Tile-id multiplicity: 4 normally, 3 black + 1 red for fives with aka."""
    if not aka:
        return [4] * 34 + [0, 0, 0]
    mult = [4] * 37
    mult[4] = mult[13] = mult[22] = 3  # black copies only
    mult[34] = mult[35] = mult[36] = 1  # the red fives
    return mult


class RoundTracker:
    """Replays one round; one instance per round."""

    def __init__(self, wall, oya: int, aka: bool = True, check: bool = True):
        self.wall = list(wall)
        self.oya = int(oya)
        self.aka = bool(aka)
        self.check = bool(check)
        self.check_events = bool(check)  # per-event conservation (tests only)
        self.mult = _multiplicities(self.aka)
        # concealed hands: per player, dict tile-id -> count
        self.cnt = [dict.fromkeys(range(37), 0) for _ in range(4)]
        for p in range(4):
            for v in self.wall[HAND_DEAL_START_IX + 13 * p:HAND_DEAL_START_IX + 13 * p + 13]:
                self.cnt[p][v] += 1
        self.river_cnt = [0] * 37
        self.meld_cnt = [0] * 37
        self.dora_cnt = [0] * 37
        # the initial dora indicator (wall slot 9) is public from start_kyoku
        self.dora_revealed: list = [self.wall[KAN_DORA_IX[0]]]
        self.dora_cnt[self.dora_revealed[0]] += 1
        # rivers[p]: list of [tile_id, tsumogiri, is_riichi_discard, is_claimed]
        self.rivers = [[], [], [], []]
        # melds[p]: list of (kind, tiles tuple); kinds:
        #   chi | pon | kan_open | kan_closed | kan_added
        self.melds = [[], [], [], []]
        self.riichi_declared = [False] * 4
        self.riichi_accepted = [False] * 4
        self.riichi_river_ix = [-1] * 4
        self.live_draws = 0
        self.rinshan_draws = 0
        self.n_kan = [0, 0, 0, 0]
        self.calls = 0
        self.dahais = 0
        self.draws_p = [0, 0, 0, 0]
        self.melded_out_p = [0, 0, 0, 0]
        self.last_draw = [None, None, None, None]
        self.winners: list = []
        self.round_over = False
        self.saw_hora = False
        self.pending_rinshan = None
        # per-dahai step keys (observation points, emitted pre-discard)
        self.step_key_list: list = []

    # ------------------------------------------------------------------ #
    # invariants
    # ------------------------------------------------------------------ #
    def hand_size(self, p: int) -> int:
        return sum(self.cnt[p].values())

    def check_conservation(self) -> int:
        """Exact tile conservation + hand-size invariants; returns hidden count."""
        used = [0] * 37
        for p in range(4):
            for v, c in self.cnt[p].items():
                used[v] += c
            expect = 13 + self.draws_p[p] - self.melded_out_p[p] - len(self.rivers[p])
            got = self.hand_size(p)
            if got != expect:
                raise TrackerError(
                    f"player {p}: concealed size {got} != 13+{self.draws_p[p]}"
                    f"-{self.melded_out_p[p]}-{len(self.rivers[p])}"
                )
        for arr in (self.river_cnt, self.meld_cnt, self.dora_cnt):
            for v, c in enumerate(arr):
                used[v] += c
        hidden = 0
        for v in range(37):
            hidden_v = self.mult[v] - used[v]
            if hidden_v < 0:
                raise TrackerError(
                    f"tile {v}: {used[v]} used > multiplicity {self.mult[v]}"
                )
            hidden += hidden_v
        return hidden

    # ------------------------------------------------------------------ #
    # labels
    # ------------------------------------------------------------------ #
    def _used37(self) -> list:
        used = [0] * 37
        for p in range(4):
            for v, c in self.cnt[p].items():
                used[v] += c
        for arr in (self.river_cnt, self.meld_cnt, self.dora_cnt):
            for v, c in enumerate(arr):
                used[v] += c
        return used

    def wall_counts37(self) -> list:
        """Hidden-wall tile-id counts: multiplicity minus everything used."""
        used = self._used37()
        return [self.mult[v] - used[v] for v in range(37)]

    def wall34(self) -> list:
        """Hidden-wall counts folded to 34 types (reds folded into their type)."""
        h = self.wall_counts37()
        out = list(h[:34])
        for k, r in RED_OF_TYPE.items():
            out[k] += h[r]
        return out

    def wall_red(self) -> list:
        h = self.wall_counts37()
        return [h[34], h[35], h[36]]

    def hands34(self) -> list:
        """Per-player concealed counts folded to 34 types: 4 rows of 34."""
        out = []
        for p in range(4):
            c = self.cnt[p]
            row = [c[k] + (c[RED_OF_TYPE[k]] if k in RED_OF_TYPE else 0)
                   for k in range(34)]
            out.append(row)
        return out

    def hands_red(self) -> list:
        """Per-player concealed red-five counts: 4 rows of [5mr, 5pr, 5sr]."""
        return [[self.cnt[p][34], self.cnt[p][35], self.cnt[p][36]]
                for p in range(4)]

    # ------------------------------------------------------------------ #
    # observation points
    # ------------------------------------------------------------------ #
    def open_meld_count(self) -> int:
        n = 0
        for p in range(4):
            for kind, _ in self.melds[p]:
                if kind in OPEN_MELD_KINDS:
                    n += 1
        return n

    def step_key(self) -> tuple:
        """Current pre-discard stratification key.

        ``(turn, live_draws, calls, riichi, open_melds, kans)``, each clamped
        to 255 so the key packs into the ``step_keys`` uint8 array.
        """
        return (
            min(self.dahais, 255),
            min(self.live_draws, 255),
            min(self.calls, 255),
            min(sum(self.riichi_accepted), 255),
            min(self.open_meld_count(), 255),
            min(sum(self.n_kan), 255),
        )

    # ------------------------------------------------------------------ #
    # event application
    # ------------------------------------------------------------------ #
    def feed(self, evt: tuple) -> None:
        """Apply one decoded event ``(type, actor, target, tile, consumed, tsumogiri)``."""
        t, actor, target, tile, consumed, tsumogiri = evt
        if self.round_over:
            raise TrackerError(f"event after round end: type {t}")
        if self.saw_hora and t != HORA:
            raise TrackerError(f"event type {t} after hora")
        if t not in (TSUMO, DORA, ANKAN, KAKAN, DAIMINKAN):
            self.pending_rinshan = None
        if t == TSUMO:
            self._feed_tsumo(actor, tile)
        elif t == DAHAI:
            self._feed_dahai(actor, tile, tsumogiri)
        elif t in (CHI, PON, DAIMINKAN):
            self._feed_claim(t, actor, target, tile, consumed)
        elif t == ANKAN:
            self._feed_ankan(actor, consumed)
        elif t == KAKAN:
            self._feed_kakan(actor, tile, consumed)
        elif t == DORA:
            self._feed_dora(tile)
        elif t == REACH:
            if self.riichi_declared[actor]:
                raise TrackerError(f"player {actor} declares riichi twice")
            self.riichi_declared[actor] = True
        elif t == REACH_ACCEPTED:
            if not self.riichi_declared[actor]:
                raise TrackerError(f"reach_accepted without reach for player {actor}")
            self.riichi_accepted[actor] = True
        elif t == HORA:
            if target >= 0 and target != actor:
                # ron: the winning tile is claimed from the discarder's river
                if self.rivers[target]:
                    last = self.rivers[target][-1]
                    if not last[3]:
                        last[3] = 1
                        self.river_cnt[last[0]] -= 1
                        self.meld_cnt[last[0]] += 1
                        self.melds[actor].append(("ron", (last[0],)))
            self.winners.append(actor)
            self.saw_hora = True
        elif t == RYUKYOKU:
            self.round_over = True
        else:
            raise TrackerError(f"unknown event type {t}")
        if self.check and (self.check_events or t in (HORA, RYUKYOKU)):
            self.check_conservation()

    def _feed_tsumo(self, actor: int, tile: int) -> None:
        if actor < 0:
            raise TrackerError("tsumo without actor")
        if self.pending_rinshan == actor:
            slot = RINSHAN_BASE_IX + self.rinshan_draws
            self.rinshan_draws += 1
            self.pending_rinshan = None
        else:
            slot = LIVE_WALL_START_IX - self.live_draws
            self.live_draws += 1
        self.last_draw[actor] = tile
        if not (0 <= slot < 136) or self.wall[slot] != tile:
            got = self.wall[slot] if 0 <= slot < 136 else None
            raise TrackerError(
                f"draw mismatch: event tile {tile} vs wall slot {slot} = {got}"
            )
        self.cnt[actor][tile] += 1
        self.draws_p[actor] += 1

    def _feed_dahai(self, actor: int, tile: int, tsumogiri: int) -> None:
        if actor < 0 or tile < 0:
            raise TrackerError("dahai without actor/tile")
        self.step_key_list.append(self.step_key())  # observation point pre-discard
        if tsumogiri:
            if self.last_draw[actor] != tile:
                raise TrackerError(
                    f"tsumogiri mismatch: player {actor} last draw "
                    f"{self.last_draw[actor]} vs discard {tile}"
                )
        elif self.cnt[actor][tile] <= 0:
            raise TrackerError(f"player {actor} discards tile {tile} not in hand")
        self.cnt[actor][tile] -= 1
        ri = 1 if (self.riichi_declared[actor] and not self.riichi_accepted[actor]) else 0
        self.rivers[actor].append([tile, int(bool(tsumogiri)), ri, 0])
        self.river_cnt[tile] += 1
        if ri:
            self.riichi_river_ix[actor] = len(self.rivers[actor]) - 1
        self.last_draw[actor] = None
        self.dahais += 1

    def _feed_claim(self, t: int, actor: int, target: int, tile: int, consumed: tuple) -> None:
        if actor < 0 or target < 0 or tile < 0 or not consumed:
            raise TrackerError(f"malformed call event {t}")
        self._claim_from_river(target, tile)
        for c in consumed:
            if self.cnt[actor][c] <= 0:
                raise TrackerError(
                    f"player {actor} call consumes tile {c} not in hand"
                )
            self.cnt[actor][c] -= 1
        self.melded_out_p[actor] += len(consumed)
        kind = ("chi", "pon", "kan_open")[t - CHI]
        tiles_ = tuple(consumed) + (tile,)
        self.melds[actor].append((kind, tiles_))
        for v in tiles_:
            self.meld_cnt[v] += 1
        self.calls += 1
        self.last_draw[actor] = None
        if t == DAIMINKAN:
            self.n_kan[actor] += 1
            self.pending_rinshan = actor

    def _claim_from_river(self, target: int, tile: int) -> None:
        """Move the claimed tile out of the river's conservation count.

        The physical tile now lives in the caller's meld; the river keeps the
        entry with a ``claimed`` flag (it remains public information).  The
        claimed tile is always the discarder's most recent river entry.
        Double ron is handled: an already-claimed entry is not re-decremented.
        """
        if not self.rivers[target] or self.rivers[target][-1][0] != tile:
            raise TrackerError(
                f"claimed tile {tile} is not {target}'s last discard"
            )
        entry = self.rivers[target][-1]
        if not entry[3]:
            entry[3] = 1
            self.river_cnt[tile] -= 1
            # the caller's meld loop accounts for the claimed tile in meld_cnt

    def _feed_ankan(self, actor: int, consumed: tuple) -> None:
        if actor < 0 or len(consumed) != 4:
            raise TrackerError("malformed ankan")
        for c in consumed:
            if self.cnt[actor][c] <= 0:
                raise TrackerError(f"player {actor} ankan consumes tile {c} not in hand")
            self.cnt[actor][c] -= 1
        self.melded_out_p[actor] += 4
        self.melds[actor].append(("kan_closed", tuple(consumed)))
        for v in consumed:
            self.meld_cnt[v] += 1
        self.calls += 1
        self.n_kan[actor] += 1
        self.pending_rinshan = actor
        self.last_draw[actor] = None

    def _feed_kakan(self, actor: int, tile: int, consumed: tuple) -> None:
        if actor < 0 or tile < 0 or len(consumed) != 3:
            raise TrackerError("malformed kakan")
        if self.cnt[actor][tile] <= 0:
            raise TrackerError(f"player {actor} kakan adds tile {tile} not in hand")
        want = tuple(sorted(consumed))
        found = None
        for i, (kind, tiles_) in enumerate(self.melds[actor]):
            if kind == "pon" and tuple(sorted(tiles_)) == want:
                found = i
                break
        if found is None:
            raise TrackerError(f"kakan without matching pon meld (consumed={consumed})")
        self.cnt[actor][tile] -= 1
        self.melded_out_p[actor] += 1
        _kind, tiles_ = self.melds[actor][found]
        self.melds[actor][found] = ("kan_added", tiles_ + (tile,))
        self.meld_cnt[tile] += 1
        self.calls += 1
        self.n_kan[actor] += 1
        self.pending_rinshan = actor
        self.last_draw[actor] = None

    def _feed_dora(self, tile: int) -> None:
        k = len(self.dora_revealed)
        if k >= 5:
            raise TrackerError("more than 5 dora reveals")
        slot = KAN_DORA_IX[k]
        if self.wall[slot] != tile:
            raise TrackerError(
                f"dora mismatch: event tile {tile} vs wall slot {slot} = {self.wall[slot]}"
            )
        self.dora_revealed.append(tile)
        self.dora_cnt[tile] += 1

    # ------------------------------------------------------------------ #
    # full snapshot (train-time feature/label extraction)
    # ------------------------------------------------------------------ #
    def snapshot(self, actor: int | None = None) -> dict:
        """Public state + privileged labels at the current point.

        ``actor`` optionally marks the observing player (their concealed
        counts are public knowledge; the three others are hidden regions).
        """
        return {
            "actor": actor,
            "turn": self.dahais,
            "live_draws": self.live_draws,
            "rinshan_draws": self.rinshan_draws,
            "calls": self.calls,
            "concealed_counts37": [dict(self.cnt[p]) for p in range(4)],
            "concealed_sizes": [self.hand_size(p) for p in range(4)],
            "rivers": [[list(r) for r in self.rivers[p]] for p in range(4)],
            "melds": [[(k, tuple(t)) for k, t in self.melds[p]] for p in range(4)],
            "dora_revealed": list(self.dora_revealed),
            "riichi_declared": list(self.riichi_declared),
            "riichi_accepted": list(self.riichi_accepted),
            "riichi_river_ix": list(self.riichi_river_ix),
            "n_kan": list(self.n_kan),
            "hands34": self.hands34(),
            "hands_red": self.hands_red(),
            "wall34": self.wall34(),
            "wall_red": self.wall_red(),
            "wall_counts37": self.wall_counts37(),
        }


def step_keys_array(step_key_list) -> "np.ndarray":
    """List of step-key tuples -> (S, 6) uint8 array."""
    import numpy as np

    if not step_key_list:
        return np.zeros((0, 6), dtype=np.uint8)
    return np.asarray(step_key_list, dtype=np.uint8)
