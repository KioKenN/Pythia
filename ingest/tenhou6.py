"""tenhou.net/6 JSON -> MJAI conversion.

Port of the Apache-2.0 reference converter (see ``docs/CREDITS.md`` for the
attribution).  Pure stdlib: no numpy, no JAX, so the ingestion layer stays
importable without the model.

Wire shape of one round (17 elements)::

    [kyoku_num, honba, kyoutaku]        header(3); kyoku_num = wind * 4 + kyoku - 1
    [s0, s1, s2, s3]                    scores at round start
    [dora, ...]                         dora indicators (the first is start_kyoku's)
    [ura, ...]                          ura indicators
    [haipai(13), takes, discards] x 4   per player, in seat order
    [result, ...]                       "和了" -> (deltas, detail)*; else [token, deltas?]

Items in ``takes`` are a tile id (tsumo) or a decorated meld string (``c`` chi,
``p`` pon, ``m`` daiminkan).  Items in ``discards`` are tile ids, ``60``
(tsumogiri), ``0`` (dummy after a daiminkan), or decorated strings (``r``
reach, ``a`` ankan, ``k`` kakan).  The letter's position carries the caller's
target seat, exactly as in the reference converter:

* ``c`` at 0: chi from kamicha;
* ``p`` at 0/2/4: pon from kamicha / toimen / shimocha;
* ``m`` at 0/2/6: daiminkan from the same three seats;
* ``k`` at 0/2/4: kakan whose added tile sits at ``letter_pos // 2``;
* ``a`` at 6: ankan (all four tiles are listed, so red identity survives);
* ``rNN`` / ``r60``: reach declaration followed by its discard.

Tiles are decoded to MahJax ids 0-36 (red fives 34/35/36) and turned back into
MJAI tile strings only when events are emitted, so red-five identity is kept and
the reconstructed 136-slot wall matches the dataset the model was trained on.

The two hard parts are ported verbatim from the reference implementation:

* ``_finalize_discards`` pairs takes with discards, fills tsumogiri placeholders
  with the drawn tile, and drops the dummy discard after a daiminkan;
* the next-actor search plus the three-state backtrack map that disambiguates
  two identical discards claimed by a pon (see the ``confusing_nakis`` and
  ``complex_nakis`` fixtures).  Simplifying it to "shimocha unless somebody
  called" breaks those logs.

Score reconciliation and red normalization are implemented in
:mod:`ingest.scores`, which :func:`parse` runs over the finished log (it rewrites
``Tenhou6Round.rows`` and the tile ids held by the parsed rounds).  This module
always emits one MJAI game (``start_game`` .. ``end_game``).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from analysis.tiles import tile_to_string

__all__ = [
    "Discard",
    "PlayerActions",
    "Take",
    "Tenhou6Error",
    "Tenhou6Log",
    "Tenhou6Round",
    "TileRef",
    "looks_like_tenhou6",
    "parse",
    "round_events",
    "to_mjai",
]

BAKAZE = ("E", "S", "W", "N")
MAX_KYOKU_NUM = 15
TSUMOGIRI = 60
DUMMY = 0
AKA_KEYS = ("aka", "aka51", "aka52", "aka53")
CLAIM_KINDS = ("chi", "pon", "daiminkan")
NAKI_ORDER = {"chi": 0, "pon": 1, "daiminkan": -1}

#: Tenhou wire tile id -> MahJax tile id (0-33 types, 34/35/36 red fives).
TENHOU_TILE_IDS: dict[int, int] = {}
for _i in range(9):
    TENHOU_TILE_IDS[11 + _i] = _i          # 1m .. 9m
    TENHOU_TILE_IDS[21 + _i] = 9 + _i      # 1p .. 9p
    TENHOU_TILE_IDS[31 + _i] = 18 + _i     # 1s .. 9s
for _i in range(7):
    TENHOU_TILE_IDS[41 + _i] = 27 + _i     # E S W N P F C
TENHOU_TILE_IDS[51] = 34                   # 5mr
TENHOU_TILE_IDS[52] = 35                   # 5pr
TENHOU_TILE_IDS[53] = 36                   # 5sr
del _i


class Tenhou6Error(ValueError):
    """A tenhou.net/6 log could not be parsed or converted."""

    def __init__(self, message: str, *, round_index: int | None = None):
        super().__init__(message)
        self.message = message
        self.round_index = round_index

    def __str__(self) -> str:
        if self.round_index is None:
            return self.message
        return f"round {self.round_index}: {self.message}"


@dataclass
class TileRef:
    """A mutable handle on one placed tile id inside a parsed round.

    ``container`` is either a ``list`` (then ``key`` is an index) or a dataclass
    instance (then ``key`` is an attribute name).  :mod:`ingest.scores` uses
    these to rewrite red-five identity without knowing the round layout.
    """

    container: Any
    key: int | str

    def get(self) -> int:
        if isinstance(self.key, int):
            return int(self.container[self.key])
        return int(getattr(self.container, self.key))

    def set(self, tile: int) -> None:
        if isinstance(self.key, int):
            self.container[self.key] = int(tile)
        else:
            setattr(self.container, self.key, int(tile))


@dataclass
class Take:
    """One incoming action: a draw (``tsumo``) or a call."""

    kind: str                                   # TSUMO / chi / pon / daiminkan
    pai: int
    consumed: tuple[int, ...] = ()
    target: int | None = None


@dataclass
class Discard:
    """One outgoing action.

    ``kind`` is ``dahai`` (with ``tsumogiri`` telling the two apart), ``dummy``
    (the ``0`` placeholder after a daiminkan, removed by finalization), ``reach``
    (followed by its own ``dahai``), ``ankan`` or ``kakan``.
    """

    kind: str
    pai: int | None = None
    consumed: tuple[int, ...] = ()
    tsumogiri: bool = False


@dataclass
class PlayerActions:
    """One player's dealt hand and action tables for a round."""

    haipai: list[int]
    takes: list[Take] = field(default_factory=list)
    discards: list[Discard] = field(default_factory=list)


@dataclass
class Tenhou6Round:
    """One parsed kyoku (still in tenhou.net/6 order, nothing emitted yet)."""

    kyoku_num: int
    honba: int
    kyoutaku: int
    scores: list[int]
    dora: list[int]
    ura: list[int]
    players: list[PlayerActions]
    end_token: str
    rows: list[list[int]]                 # one delta row per winner, or one for a draw
    hora: list[tuple[int, int]]           # (who, from_who) per winner

    @property
    def bakaze(self) -> int:
        """Round wind rank: 0=East, 1=South, 2=West, 3=North."""
        return self.kyoku_num // 4

    @property
    def kyoku(self) -> int:
        """Round number within the wind, 1-based (MJAI ``start_kyoku.kyoku``)."""
        return self.kyoku_num % 4 + 1

    @property
    def oya(self) -> int:
        return self.kyoku_num % 4

    def placed_tile_refs(self) -> list[TileRef]:
        """Every physical tile this round places into the 136-slot wall.

        That is the dealt hands, the drawn tiles, and the revealed dora/ura
        indicators -- exactly the tiles :class:`belief.wallbuild.WallBuilder`
        assigns to a slot.  Called tiles and kan members are not included: they
        come out of a hand or a draw and are therefore already listed here.
        """
        refs: list[TileRef] = []
        for acts in self.players:
            for i in range(len(acts.haipai)):
                refs.append(TileRef(acts.haipai, i))
            for take in acts.takes:
                if take.kind == "tsumo":
                    refs.append(TileRef(take, "pai"))
        for i in range(len(self.dora)):
            refs.append(TileRef(self.dora, i))
        for i in range(len(self.ura)):
            refs.append(TileRef(self.ura, i))
        return refs


@dataclass
class Tenhou6Log:
    """A whole game in tenhou.net/6 form, plus the header facts MJAI needs."""

    names: list[str]
    aka: bool
    kyoku_first: int                      # 0 = hanchan, 4 = tonpuu
    rounds: list[Tenhou6Round]
    sc: list[int] | None = None           # final scores from the top-level "sc"
    warnings: list[str] = field(default_factory=list)   # from ingest.scores


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def _as_int(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise Tenhou6Error(f"{what} is not an integer: {value!r}")
    return value


def _as_list(value, what: str) -> list:
    if not isinstance(value, list):
        raise Tenhou6Error(f"{what} is not an array: {value!r}")
    return value


def _int_list(value, n: int, what: str) -> list[int]:
    items = _as_list(value, what)
    if len(items) != n:
        raise Tenhou6Error(f"{what} has {len(items)} entries, expected {n}")
    return [_as_int(v, what) for v in items]


def tenhou_tile(value) -> int:
    """Decode one tenhou wire tile id to a MahJax tile id (0-36)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise Tenhou6Error(f"tile id is not an integer: {value!r}")
    tile = TENHOU_TILE_IDS.get(value)
    if tile is None:
        raise Tenhou6Error(f"invalid tenhou tile id: {value!r}")
    return tile


def _tiles(value, what: str) -> list[int]:
    return [tenhou_tile(v) for v in _as_list(value, what)]


def _decorated(s: str) -> tuple[list[int], str, int]:
    """Split ``"c275226"``-style meld strings into tiles, letter and position."""
    if not s or not s.isascii() or not s.isalnum():
        raise Tenhou6Error(f"invalid meld string: {s!r}")
    positions = [i for i, c in enumerate(s) if c.isalpha()]
    if len(positions) != 1:
        raise Tenhou6Error(f"invalid meld string: {s!r}")
    pos = positions[0]
    if pos % 2:
        raise Tenhou6Error(f"invalid meld string (letter position {pos}): {s!r}")
    digits = s[:pos] + s[pos + 1:]
    if len(digits) % 2 or not digits.isdigit():
        raise Tenhou6Error(f"invalid meld string: {s!r}")
    tiles = [tenhou_tile(int(digits[i:i + 2])) for i in range(0, len(digits), 2)]
    return tiles, s[pos], pos


def _claim_target(actor: int, letter_pos: int) -> int:
    """Seat a call is taken from: kamicha / toimen / shimocha."""
    return {
        0: (actor + 3) % 4,
        2: (actor + 2) % 4,
        4: (actor + 1) % 4,
        6: (actor + 1) % 4,
    }[letter_pos]


def _parse_take(value, actor: int) -> Take:
    if isinstance(value, bool):
        raise Tenhou6Error(f"invalid take item: {value!r}")
    if isinstance(value, int):
        return Take(kind="tsumo", pai=tenhou_tile(value))
    if not isinstance(value, str):
        raise Tenhou6Error(f"invalid take item: {value!r}")
    tiles, letter, pos = _decorated(value)
    if letter == "c":
        if pos != 0 or len(tiles) != 3:
            raise Tenhou6Error(f"invalid chi string: {value!r}")
        return Take("chi", tiles[0], (tiles[1], tiles[2]), _claim_target(actor, pos))
    if letter == "p":
        if len(tiles) != 3 or pos not in (0, 2, 4):
            raise Tenhou6Error(f"invalid pon string: {value!r}")
        idx = pos // 2
        consumed = tuple(t for i, t in enumerate(tiles) if i != idx)
        return Take("pon", tiles[idx], consumed, _claim_target(actor, pos))
    if letter == "m":
        if len(tiles) != 4 or pos not in (0, 2, 6):
            raise Tenhou6Error(f"invalid daiminkan string: {value!r}")
        idx = pos // 2
        consumed = tuple(t for i, t in enumerate(tiles) if i != idx)
        return Take("daiminkan", tiles[idx], consumed, _claim_target(actor, pos))
    raise Tenhou6Error(f"invalid take string: {value!r}")


def _parse_discards(value) -> list[Discard]:
    """One wire item -> the discard events it stands for (a reach yields two)."""
    if isinstance(value, bool):
        raise Tenhou6Error(f"invalid discard item: {value!r}")
    if isinstance(value, int):
        if value == TSUMOGIRI:
            return [Discard("dahai", None, (), True)]
        if value == DUMMY:
            return [Discard("dummy")]
        return [Discard("dahai", tenhou_tile(value))]
    if not isinstance(value, str):
        raise Tenhou6Error(f"invalid discard item: {value!r}")
    if value == "r60":
        return [Discard("reach"), Discard("dahai", None, (), True)]
    tiles, letter, pos = _decorated(value)
    if letter == "r":
        if len(tiles) != 1:
            raise Tenhou6Error(f"invalid reach string: {value!r}")
        return [Discard("reach"), Discard("dahai", tiles[0])]
    if letter == "a":
        if len(tiles) != 4 or pos != 6:
            raise Tenhou6Error(f"invalid ankan string: {value!r}")
        return [Discard("ankan", None, tuple(tiles))]
    if letter == "k":
        if len(tiles) != 4 or pos not in (0, 2, 4):
            raise Tenhou6Error(f"invalid kakan string: {value!r}")
        idx = pos // 2
        consumed = tuple(t for i, t in enumerate(tiles) if i != idx)
        return [Discard("kakan", tiles[idx], consumed)]
    raise Tenhou6Error(f"invalid discard string: {value!r}")


def _parse_result(value) -> tuple[str, list[list[int]], list[tuple[int, int]]]:
    """``[token, ...]`` -> ``(token, delta rows, (winner, from_who) pairs)``."""
    if not isinstance(value, list) or not value:
        raise Tenhou6Error("round result is empty")
    token = value[0]
    if not isinstance(token, str):
        raise Tenhou6Error(f"round result token is not a string: {token!r}")
    if token == "和了":
        tail = value[1:]
        if len(tail) % 2:
            raise Tenhou6Error("'和了' result has an odd number of entries")
        rows: list[list[int]] = []
        hora: list[tuple[int, int]] = []
        for i in range(0, len(tail), 2):
            rows.append(_int_list(tail[i], 4, "'和了' deltas"))
            detail = _as_list(tail[i + 1], "'和了' detail")
            if len(detail) < 2:
                raise Tenhou6Error("'和了' detail is too short")
            who = _as_int(detail[0], "'和了' who")
            target = _as_int(detail[1], "'和了' from_who")
            if not (0 <= who <= 3 and 0 <= target <= 3):
                raise Tenhou6Error(f"'和了' has an invalid winner pair: {who}/{target}")
            hora.append((who, target))
        if not rows:
            raise Tenhou6Error("'和了' result has no winners")
        return token, rows, hora
    # "流局" (exhaustive draw / 流し満貫) and every abortive draw
    # (九種九牌, 四家立直, 三家和了, 四槓散了, 四風連打, ...) carry an optional row.
    rows = [_int_list(value[1], 4, f"'{token}' deltas")] if len(value) >= 2 else []
    return token, rows, []


def _parse_round(value) -> Tenhou6Round:
    items = _as_list(value, "round")
    if len(items) < 17:
        raise Tenhou6Error(f"round has {len(items)} elements, expected at least 17")
    header = _as_list(items[0], "round header")
    if len(header) < 3:
        raise Tenhou6Error(f"round header has {len(header)} entries, expected 3")
    kyoku_num = _as_int(header[0], "kyoku_num")
    if not 0 <= kyoku_num <= MAX_KYOKU_NUM:
        raise Tenhou6Error(
            f"kyoku_num {kyoku_num} is out of range 0..{MAX_KYOKU_NUM}"
        )
    honba = _as_int(header[1], "honba")
    kyoutaku = _as_int(header[2], "kyoutaku")
    scores = _int_list(items[1], 4, "round scores")
    dora = _tiles(items[2], "dora indicators")
    if not dora:
        raise Tenhou6Error("round has no dora indicator")
    ura = _tiles(items[3], "ura indicators")

    players: list[PlayerActions] = []
    for p in range(4):
        tables = items[4 + 3 * p:7 + 3 * p]
        if len(tables) != 3:
            raise Tenhou6Error(f"player {p} action tables are truncated")
        haipai = _tiles(tables[0], f"player {p} haipai")
        if len(haipai) != 13:
            raise Tenhou6Error(
                f"player {p} haipai has {len(haipai)} tiles, expected 13"
            )
        takes = [
            _parse_take(item, p) for item in _as_list(tables[1], f"player {p} takes")
        ]
        discards: list[Discard] = []
        for item in _as_list(tables[2], f"player {p} discards"):
            discards.extend(_parse_discards(item))
        players.append(PlayerActions(haipai=haipai, takes=takes, discards=discards))

    token, rows, hora = _parse_result(items[16])
    return Tenhou6Round(
        kyoku_num=kyoku_num,
        honba=honba,
        kyoutaku=kyoutaku,
        scores=scores,
        dora=dora,
        ura=ura,
        players=players,
        end_token=token,
        rows=rows,
        hora=hora,
    )


def _parse_aka(rule: dict) -> bool:
    """Whether the log plays with red fives (``rule.aka`` / ``aka51..53``).

    A log without any aka key never declared no-aka, so the standard red fives
    are assumed.  Both settings are supported downstream: ``WallBuilder`` and
    ``RoundTracker`` take the flag, and ``ingest.scores.normalize_reds`` is a
    no-op when reds are off.
    """
    if any(k in rule for k in AKA_KEYS):
        return any(_as_int(rule.get(k, 0) or 0, f"rule.{k}") for k in AKA_KEYS)
    return True


def _kyoku_first(rule: dict, rounds: list[Tenhou6Round]) -> int:
    """0 for a hanchan (East + South), 4 for a tonpuu (East only)."""
    disp = rule.get("disp")
    disp = disp if isinstance(disp, str) else ""
    lowered = disp.lower()
    if "三" in disp or "3-player" in lowered or "sanma" in lowered:
        raise Tenhou6Error(
            f"three-player (sanma) logs are not supported (disp={disp!r})"
        )
    if "東" in disp or "east" in lowered:
        return 4
    if "南" in disp or "south" in lowered:
        return 0
    # No usable wind in the room string: fall back to the rounds present.
    return 0 if any(r.kyoku_num >= 4 for r in rounds) else 4


def _parse_sc(value) -> list[int] | None:
    if value is None:
        return None
    items = _as_list(value, "'sc'")
    if len(items) != 8:
        raise Tenhou6Error(f"'sc' has {len(items)} entries, expected 8")
    return [_as_int(items[i], f"sc[{i}]") for i in (0, 2, 4, 6)]


def _load_json(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, (bytes, bytearray)):
        try:
            value = bytes(value).decode("utf-8")
        except UnicodeDecodeError as e:
            raise Tenhou6Error(f"log is not valid UTF-8: {e}") from None
    if not isinstance(value, str):
        raise Tenhou6Error(
            f"log is not text or a JSON object: {type(value).__name__}"
        )
    try:
        obj = json.loads(value)
    except json.JSONDecodeError as e:
        raise Tenhou6Error(f"invalid JSON: {e}") from None
    if not isinstance(obj, dict):
        raise Tenhou6Error("top-level JSON value is not an object")
    return obj


def looks_like_tenhou6(value) -> bool:
    """Whether ``value`` looks like a tenhou.net/6 object rather than MJAI."""
    try:
        obj = _load_json(value)
    except Tenhou6Error:
        return False
    if not isinstance(obj.get("log"), list):
        return False
    return isinstance(obj.get("name"), list) or isinstance(obj.get("rule"), dict)


def parse(value) -> Tenhou6Log:
    """Parse a tenhou.net/6 log (JSON text, bytes or dict) into a model."""
    obj = _load_json(value)
    # Some capture wrappers nest the real log one level down.
    if isinstance(obj.get("log"), dict):
        obj = obj["log"]

    names = obj.get("name")
    if not isinstance(names, list) or len(names) != 4 or not all(
        isinstance(n, str) for n in names
    ):
        raise Tenhou6Error("log has no 4-player 'name' array")
    rule = obj.get("rule")
    rule = rule if isinstance(rule, dict) else {}
    aka = _parse_aka(rule)

    raw_rounds = obj.get("log")
    if not isinstance(raw_rounds, list) or not raw_rounds:
        raise Tenhou6Error("log has no rounds")

    rounds: list[Tenhou6Round] = []
    for index, raw in enumerate(raw_rounds):
        try:
            rounds.append(_parse_round(raw))
        except Tenhou6Error as e:
            if e.round_index is None:
                e.round_index = index
            raise

    log = Tenhou6Log(
        names=[str(n) for n in names],
        aka=aka,
        kyoku_first=_kyoku_first(rule, rounds),
        rounds=rounds,
        sc=_parse_sc(obj.get("sc")),
    )
    # Score reconciliation and red normalization rewrite the parsed rounds in
    # place; they live in ``ingest.scores`` (imported here to keep this module
    # free of that import cycle and usable on its own).
    from . import scores

    log.warnings.extend(scores.apply(log))
    return log


# --------------------------------------------------------------------------- #
# conversion
# --------------------------------------------------------------------------- #
MAX_ATTEMPTS = 1000


def _tile_s(tile) -> str:
    if tile is None:
        raise Tenhou6Error(
            "a discard tile was never resolved (tsumogiri without a draw)"
        )
    return tile_to_string(int(tile))


def _start_kyoku(rnd: Tenhou6Round) -> dict:
    if not 0 <= rnd.bakaze < len(BAKAZE):
        raise Tenhou6Error(f"invalid round wind for kyoku_num {rnd.kyoku_num}")
    return {
        "type": "start_kyoku",
        "bakaze": BAKAZE[rnd.bakaze],
        "kyoku": rnd.kyoku,
        "honba": rnd.honba,
        "kyotaku": rnd.kyoutaku,
        "oya": rnd.oya,
        "scores": list(rnd.scores),
        "dora_marker": _tile_s(rnd.dora[0]),
        "tehais": [[_tile_s(t) for t in acts.haipai] for acts in rnd.players],
    }


def to_mjai(log: Tenhou6Log) -> list[dict]:
    """Convert a parsed log into one MJAI game (``start_game`` .. ``end_game``)."""
    events: list[dict] = [
        {
            "type": "start_game",
            "names": list(log.names),
            "kyoku_first": int(log.kyoku_first),
            "aka_flag": bool(log.aka),
        }
    ]
    for index, rnd in enumerate(log.rounds):
        try:
            events.extend(round_events(rnd))
        except Tenhou6Error as e:
            if e.round_index is None:
                e.round_index = index
            raise
    events.append({"type": "end_game"})
    return events


def _finalize_discards(takes: list[Take], discards: list[Discard]) -> None:
    """Fill tsumogiri placeholders and drop the dummy discard after a daiminkan.

    Ported from ``conv.rs::finalize_discards``: walk the takes in order, pair
    each with the next discard (skipping a reach declaration), replace a
    tsumogiri placeholder with the tile actually drawn, and remove the ``0``
    dummy slot.  Removing a dummy does not advance the cursor, so the same slot
    is paired with the next take.
    """
    di = 0
    for take in takes:
        if di >= len(discards):
            break
        if discards[di].kind == "reach":
            di += 1
        if di >= len(discards):
            break
        current = discards[di]
        if current.kind == "dahai" and current.tsumogiri:
            if take.kind == "tsumo":
                current.pai = take.pai
        elif current.kind == "dummy":
            del discards[di]
            continue
        di += 1


def round_events(rnd: Tenhou6Round) -> list[dict]:
    """Convert one parsed round into ``start_kyoku`` .. ``end_kyoku`` events."""
    takes = [list(acts.takes) for acts in rnd.players]
    discards = [list(acts.discards) for acts in rnd.players]
    for p in range(4):
        _finalize_discards(takes[p], discards[p])

    # The backtrack state is shared across attempts; everything else is local to
    # one attempt (exactly like the reference implementation).
    backtracks: dict[tuple[int, int, int], bool] = {}
    first_error: Tenhou6Error | None = None
    for _ in range(MAX_ATTEMPTS):
        try:
            return _attempt(rnd, takes, discards, backtracks)
        except Tenhou6Error as e:
            if first_error is None:
                first_error = e
            if not backtracks:
                raise first_error from None
    raise Tenhou6Error(
        f"gave up after {MAX_ATTEMPTS} attempts; last error: {first_error}"
    ) from None


def _attempt(
    rnd: Tenhou6Round,
    takes: list[list[Take]],
    discards: list[list[Discard]],
    backtracks: dict[tuple[int, int, int], bool],
) -> list[dict]:
    """One full interleaving attempt; raises to trigger a backtrack."""
    events: list[dict] = [_start_kyoku(rnd)]
    dora = rnd.dora
    dora_pos = 1

    def next_dora() -> int:
        nonlocal dora_pos
        if dora_pos >= len(dora):
            raise Tenhou6Error("not enough dora indicators for a kan dora reveal")
        tile = dora[dora_pos]
        dora_pos += 1
        return tile

    discard_sets: list[Counter] = [Counter() for _ in range(4)]
    for p in range(4):
        for discard in discards[p]:
            if discard.kind == "dahai":
                if discard.pai is None:
                    raise Tenhou6Error(
                        f"player {p} has a tsumogiri discard with no drawn tile"
                    )
                discard_sets[p][discard.pai] += 1

    take_idxs = [0, 0, 0, 0]
    discard_idxs = [0, 0, 0, 0]
    reach_flag: int | None = None
    last_discard: int | None = None
    last_actor: int | None = None
    need_new_dora_at_discard = False
    need_new_dora_at_tsumo = False
    actor = rnd.oya

    while True:
        # ---- take -------------------------------------------------------- #
        if take_idxs[actor] >= len(takes[actor]):
            raise Tenhou6Error(f"player {actor} has no take left to emit")
        take = takes[actor][take_idxs[actor]]
        take_idxs[actor] += 1
        if take.kind in CLAIM_KINDS and (
            take.pai != last_discard
            or (
                last_actor is not None
                and (last_actor != take.target or last_actor == actor)
            )
        ):
            raise Tenhou6Error(
                f"player {actor} claims {take.kind} on tile {take.pai} but the "
                f"last discard was tile {last_discard} from {last_actor}"
            )

        # The previous reach declaration is accepted now.
        if reach_flag is not None:
            events.append({"type": "reach_accepted", "actor": reach_flag})
            reach_flag = None

        if take.kind == "daiminkan":
            if need_new_dora_at_discard:
                events.append({"type": "dora", "dora_marker": _tile_s(next_dora())})
            events.append(_take_event(actor, take))
            need_new_dora_at_discard = True
            continue
        # A kakan's kan dora waits for the replacement draw (chankan is possible
        # until then).
        if take.kind == "tsumo" and need_new_dora_at_tsumo:
            events.append({"type": "dora", "dora_marker": _tile_s(next_dora())})
            need_new_dora_at_tsumo = False
        events.append(_take_event(actor, take))

        # The round may end here (九種九牌, or a tsumo with nothing left to discard).
        if discard_idxs[actor] >= len(discards[actor]):
            _end_kyoku(events, rnd)
            break

        # ---- discard ----------------------------------------------------- #
        discard = discards[actor][discard_idxs[actor]]
        discard_idxs[actor] += 1
        if discard.kind == "dahai":
            last_discard = discard.pai
            discard_sets[actor][discard.pai] -= 1
        # A previous minkan (or kakan, via the replacement draw) reveals now.
        if need_new_dora_at_discard:
            if discard.kind in ("dahai", "ankan"):
                events.append({"type": "dora", "dora_marker": _tile_s(next_dora())})
                need_new_dora_at_discard = False
            elif discard.kind == "kakan":
                need_new_dora_at_tsumo = True
        events.append(_discard_event(actor, discard))
        if discard.kind == "reach":
            # A reach declaration is immediately followed by its discard.
            reach_flag = actor
            if discard_idxs[actor] >= len(discards[actor]):
                raise Tenhou6Error("a reach declaration has no discard after it")
            dahai = discards[actor][discard_idxs[actor]]
            discard_idxs[actor] += 1
            if dahai.kind != "dahai":
                raise Tenhou6Error(
                    "a reach declaration must be followed by a discard"
                )
            last_discard = dahai.pai
            discard_sets[actor][dahai.pai] -= 1
            events.append(_discard_event(actor, dahai))

        # The round may also end here (exhaustive draw or ron).
        if all(take_idxs[a] >= len(takes[a]) for a in range(4)):
            _end_kyoku(events, rnd)
            break

        if discard.kind == "ankan":
            # An ankan reveals its kan dora immediately and keeps the turn.
            events.append({"type": "dora", "dora_marker": _tile_s(next_dora())})
            continue
        if discard.kind == "kakan":
            need_new_dora_at_discard = True
            continue

        last_actor = actor
        actor = _next_actor(
            actor, last_discard, takes, take_idxs, discards, discard_idxs,
            discard_sets, backtracks,
        )
    return events


def _next_actor(
    actor: int,
    last_discard: int | None,
    takes: list[list[Take]],
    take_idxs: list[int],
    discards: list[list[Discard]],
    discard_idxs: list[int],
    discard_sets: list[Counter],
    backtracks: dict[tuple[int, int, int], bool],
) -> int:
    """Pick who acts next, with the reference converter's backtracking.

    Normally the shimocha discards next.  A player whose next take is a
    chi/pon/daiminkan of the tile just discarded from ``actor`` takes over
    instead; when several players could, the highest ``naki_to_ord`` wins
    (pon beats chi, and Rust's ``max_by_key`` keeps the *last* maximum, so ties
    go to the highest seat).  Two identical discards from the same actor make
    the attribution genuinely ambiguous, so the choice is recorded in
    ``backtracks`` and revisited on the next attempt.
    """
    best: tuple[int, int] | None = None
    for a in range(4):
        if a == actor or take_idxs[a] >= len(takes[a]):
            continue
        take = takes[a][take_idxs[a]]
        if (
            take.kind in CLAIM_KINDS
            and take.target == actor
            and take.pai == last_discard
        ):
            candidate = (a, NAKI_ORDER[take.kind])
            if best is None or candidate[1] >= best[1]:
                best = candidate
    if best is None:
        return (actor + 1) % 4

    claimed = best[0]
    # No future discard of this actor could be confused with the current one.
    if discard_idxs[actor] >= len(discards[actor]):
        return claimed
    if discard_sets[actor].get(last_discard, 0) <= 0:
        return claimed

    key = (last_discard, actor, discard_idxs[actor])
    if key not in backtracks:
        # First visit: take the first matching discard as the real call.
        backtracks[key] = True
        return claimed
    if backtracks[key]:
        # The first branch failed; try the second identical discard.
        backtracks[key] = False
    else:
        # Both branches failed; drop the entry so the outer loop retries the
        # round (and eventually gives up on this divergence point).
        del backtracks[key]
    return (actor + 1) % 4


def _end_kyoku(events: list[dict], rnd: Tenhou6Round) -> None:
    """Append the round's settlement and ``end_kyoku``."""
    ura = [_tile_s(t) for t in rnd.ura]
    if rnd.hora:
        for i, (who, target) in enumerate(rnd.hora):
            deltas = list(rnd.rows[i]) if i < len(rnd.rows) else [0, 0, 0, 0]
            events.append(
                {
                    "type": "hora",
                    "actor": who,
                    "target": target,
                    "deltas": deltas,
                    "ura_markers": list(ura),
                }
            )
    else:
        deltas = list(rnd.rows[0]) if rnd.rows else [0, 0, 0, 0]
        events.append({"type": "ryukyoku", "deltas": deltas})
    events.append({"type": "end_kyoku"})


def _take_event(actor: int, take: Take) -> dict:
    if take.kind == "tsumo":
        return {"type": "tsumo", "actor": actor, "pai": _tile_s(take.pai)}
    return {
        "type": take.kind,
        "actor": actor,
        "target": take.target,
        "pai": _tile_s(take.pai),
        "consumed": [_tile_s(t) for t in take.consumed],
    }


def _discard_event(actor: int, discard: Discard) -> dict:
    if discard.kind == "dahai":
        return {
            "type": "dahai",
            "actor": actor,
            "pai": _tile_s(discard.pai),
            "tsumogiri": bool(discard.tsumogiri),
        }
    if discard.kind == "reach":
        return {"type": "reach", "actor": actor}
    if discard.kind == "ankan":
        return {
            "type": "ankan",
            "actor": actor,
            "consumed": [_tile_s(t) for t in discard.consumed],
        }
    if discard.kind == "kakan":
        return {
            "type": "kakan",
            "actor": actor,
            "pai": _tile_s(discard.pai),
            "consumed": [_tile_s(t) for t in discard.consumed],
        }
    raise Tenhou6Error(
        f"player {actor} has an unpaired dummy discard (corrupt log)"
    )
