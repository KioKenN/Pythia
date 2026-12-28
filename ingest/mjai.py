"""MJAI input: JSONL, a JSON array of events, or a JSON array of games.

The event vocabulary is the one the analyzer replays (``belief.events``):

    start_game, start_kyoku, tsumo, dahai, chi, pon, daiminkan, ankan,
    kakan, dora, reach, reach_accepted, hora, ryukyoku, end_kyoku, end_game

Three accepted shapes, all parsed by :func:`parse_games`:

* **JSONL** -- one event per line; games are split on ``end_game``, so a file
  that concatenates several games works unchanged (the Throne layout without
  the tar/zstd container);
* a **JSON array of events** -- one game;
* a **JSON array of games** -- an array of arrays.

Validation (:func:`validate_game_events`) is deliberately lenient about
*fields* and strict about *structure*: unknown event types, malformed tile
strings, out-of-range seats and missing ``start_game`` / ``end_game`` /
``end_kyoku`` are rejected; extra fields are tolerated, because real logs carry
producer-specific extras and the analyzer ignores them anyway.  Both red-five
settings are supported: ``aka_flag`` true accepts ``5mr``/``5pr``/``5sr``, and
an explicit ``aka_flag`` false rejects them (a no-aka log carrying red fives is
malformed).  A log that never wrote ``aka_flag`` is assumed to have red fives,
with a warning.

:func:`round_end_kinds` derives ``meta`` end kinds from the settlement events
with exactly the rule the shard builder uses, so Pythia's labels match the
training data: ``0`` = a win (any ``hora``), ``1`` = a draw whose ``ryukyoku``
moved scores (noten payments), ``2`` = abortive.  An exhaustive draw with no
tenpai payments is therefore indistinguishable from an abortive draw; that is
the dataset convention, not an oversight.
"""

from __future__ import annotations

import json

from analysis.tiles import validate_tile_string

__all__ = [
    "EVENT_FIELDS",
    "MJAIError",
    "looks_like_mjai",
    "parse_games",
    "round_end_kinds",
    "validate_game_events",
]

#: Required fields per event type (extra fields are tolerated).  ``aka_flag``
#: is deliberately absent from ``start_game``: a header without it is accepted
#: with a warning.
EVENT_FIELDS: dict[str, tuple[str, ...]] = {
    "start_game": ("names", "kyoku_first"),
    "start_kyoku": ("bakaze", "kyoku", "honba", "kyotaku", "oya", "scores",
                    "dora_marker", "tehais"),
    "tsumo": ("actor", "pai"),
    "dahai": ("actor", "pai", "tsumogiri"),
    "chi": ("actor", "target", "pai", "consumed"),
    "pon": ("actor", "target", "pai", "consumed"),
    "daiminkan": ("actor", "target", "pai", "consumed"),
    "ankan": ("actor", "consumed"),
    "kakan": ("actor", "pai", "consumed"),
    "dora": ("dora_marker",),
    "reach": ("actor",),
    "reach_accepted": ("actor",),
    "hora": ("actor", "target", "deltas", "ura_markers"),
    "ryukyoku": ("deltas",),
    "end_kyoku": (),
    "end_game": (),
}

GAME_HEADER = "start_game"
GAME_FOOTER = "end_game"
ROUND_HEADER = "start_kyoku"
ROUND_FOOTER = "end_kyoku"
BAKAZE = "ESWN"


class MJAIError(ValueError):
    """Raised when an MJAI log cannot be parsed or is structurally invalid."""

    def __init__(self, message: str, *, game_index: int | None = None):
        self.reason = message
        self.game_index = game_index
        super().__init__(message)

    def __str__(self) -> str:
        if self.game_index is None:
            return self.reason
        return f"game {self.game_index}: {self.reason}"


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def _require_dicts(value, what: str) -> list[dict]:
    if not isinstance(value, list) or not value:
        raise MJAIError(f"{what} must be a non-empty array of events")
    for i, ev in enumerate(value):
        if not isinstance(ev, dict):
            raise MJAIError(f"{what}: event {i} is not an object")
    return value


def _split(events: list[dict]) -> list[list[dict]]:
    """Split an event stream into games on ``end_game``."""
    games: list[list[dict]] = []
    current: list[dict] = []
    for ev in events:
        current.append(ev)
        if ev.get("type") == GAME_FOOTER:
            games.append(current)
            current = []
    if current:
        raise MJAIError(
            f"the log ends after event {len(events) - 1} without "
            f"{GAME_FOOTER!r} (truncated game, {len(current)} trailing events)"
        )
    return games


def _from_array(value: list) -> list[list[dict]]:
    """A JSON array: either one game (of events) or a list of games."""
    if not value:
        raise MJAIError("the log is an empty array")
    if all(isinstance(item, dict) for item in value):
        return _split(_require_dicts(value, "events"))
    if all(isinstance(item, list) for item in value):
        games: list[list[dict]] = []
        for i, game in enumerate(value):
            # ``extend``: an element that itself concatenates two games is
            # still split correctly, so the shape is "arrays of events".
            games.extend(_split(_require_dicts(game, f"game {i}")))
        return games
    raise MJAIError("a JSON array must hold events (objects) or games (arrays)")


def _from_jsonl(text: str) -> list[list[dict]]:
    events: list[dict] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError as e:
            raise MJAIError(f"line {line_no}: invalid JSON: {e}") from e
        if not isinstance(ev, dict):
            raise MJAIError(f"line {line_no}: event is not an object")
        events.append(ev)
    if not events:
        raise MJAIError("the log has no events")
    return _split(events)


def parse_games(value) -> list[list[dict]]:
    """Parse MJAI text, bytes, a dict or a list into ``[game_events, ...]``."""
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return _split([value])
    if isinstance(value, list):
        return _from_array(value)
    if not isinstance(value, str):
        raise MJAIError(f"cannot read MJAI from {type(value).__name__}")

    text = value.strip()
    if not text:
        raise MJAIError("the log is empty")
    if text[0] in "[{":
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            decoded = None          # multi-line JSONL: parse it line by line
        if decoded is not None:
            if isinstance(decoded, list):
                return _from_array(decoded)
            if not isinstance(decoded, dict):
                raise MJAIError("the log is not an object or an array")
            return _split([decoded])
    return _from_jsonl(text)


def _first_event(value) -> dict | None:
    """The first event of any accepted shape (``None`` when unreadable)."""
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        first = value[0] if value else None
        return _first_event(first) if isinstance(first, list) else first
    return None


def looks_like_mjai(value) -> bool:
    """Whether ``value`` is an MJAI event stream rather than something else."""
    try:
        if isinstance(value, (bytes, bytearray)):
            value = bytes(value).decode("utf-8", errors="replace")
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return False
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                # multi-line JSONL: the first non-empty line is the header
                first = next(ln for ln in text.splitlines() if ln.strip())
                value = json.loads(first)
    except (json.JSONDecodeError, UnicodeDecodeError, StopIteration):
        return False
    first = _first_event(value)
    return isinstance(first, dict) and first.get("type") in EVENT_FIELDS


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _seat(value, ctx: str, what: str) -> int:
    if not _is_int(value) or not 0 <= value <= 3:
        raise MJAIError(f"{ctx}: {what} must be a seat 0-3, got {value!r}")
    return int(value)


def _count(value, ctx: str, what: str, *, low: int = 0) -> int:
    if not _is_int(value) or value < low:
        raise MJAIError(f"{ctx}: {what} must be an integer >= {low}, "
                        f"got {value!r}")
    return int(value)


def _tile(value, ctx: str, aka: bool, what: str = "tile") -> str:
    if not isinstance(value, str):
        raise MJAIError(f"{ctx}: {what} must be a string, got {value!r}")
    try:
        validate_tile_string(value)
    except ValueError as e:
        raise MJAIError(f"{ctx}: {e}") from e
    if not aka and len(value) == 3:
        raise MJAIError(f"{ctx}: the log declares no red fives but contains "
                        f"{value!r}")
    return value


def _tiles(value, ctx: str, aka: bool, what: str, *,
           count: int | tuple[int, ...] | None = None) -> list[str]:
    if not isinstance(value, list):
        raise MJAIError(f"{ctx}: {what} must be an array of tiles, "
                        f"got {value!r}")
    if count is not None:
        allowed = (count,) if isinstance(count, int) else count
        want = " or ".join(str(n) for n in allowed)
        if len(value) not in allowed:
            raise MJAIError(f"{ctx}: {what} must hold {want} tiles, "
                            f"got {len(value)}")
    return [_tile(t, ctx, aka, what) for t in value]


def _settlement(ev: dict, ctx: str) -> list[int]:
    deltas = ev["deltas"]
    if (not isinstance(deltas, list) or len(deltas) != 4
            or not all(_is_int(x) for x in deltas)):
        raise MJAIError(f"{ctx}: 'deltas' must be 4 integers, got {deltas!r}")
    return [int(x) for x in deltas]


def _check_start_kyoku(ev: dict, ctx: str, aka: bool) -> None:
    if ev["bakaze"] not in BAKAZE:
        raise MJAIError(f"{ctx}: bakaze must be one of {BAKAZE!r}, "
                        f"got {ev['bakaze']!r}")
    kyoku = _count(ev["kyoku"], ctx, "kyoku", low=1)
    if kyoku > 4:
        raise MJAIError(f"{ctx}: kyoku must be 1-4, got {kyoku}")
    _count(ev["honba"], ctx, "honba")
    _count(ev["kyotaku"], ctx, "kyotaku")
    _seat(ev["oya"], ctx, "oya")
    scores = ev["scores"]
    if (not isinstance(scores, list) or len(scores) != 4
            or not all(_is_int(s) for s in scores)):
        raise MJAIError(f"{ctx}: 'scores' must be 4 integers, got {scores!r}")
    _tile(ev["dora_marker"], ctx, aka, "dora_marker")
    tehais = ev["tehais"]
    if not isinstance(tehais, list) or len(tehais) != 4:
        raise MJAIError(f"{ctx}: 'tehais' must be 4 hands, got {tehais!r}")
    for seat, hand in enumerate(tehais):
        _tiles(hand, ctx, aka, f"tehais[{seat}]", count=13)


#: Tiles each call consumes, by event type.  Producers disagree on whether the
#: called tile is repeated in ``consumed`` (the dataset has both), so the open
#: calls accept either; an ankan always lists its four tiles.
_CONSUMED = {"chi": (2, 3), "pon": (2, 3), "daiminkan": (2, 3),
             "kakan": (2, 3), "ankan": (4,)}

#: Events whose ``actor`` is a seat.
_ACTOR_EVENTS = frozenset(("tsumo", "dahai", "chi", "pon", "daiminkan", "ankan",
                           "kakan", "reach", "reach_accepted", "hora"))
#: Events whose ``target`` is a seat.
_TARGET_EVENTS = frozenset(("chi", "pon", "daiminkan", "hora"))
#: Events carrying a ``pai``.
_PAI_EVENTS = frozenset(("tsumo", "dahai", "chi", "pon", "daiminkan", "kakan"))


def _check_round_event(ev: dict, ctx: str, aka: bool) -> None:
    t = ev["type"]
    if t in _ACTOR_EVENTS:
        _seat(ev["actor"], ctx, "actor")
    if t in _TARGET_EVENTS:
        _seat(ev["target"], ctx, "target")
    if t in _PAI_EVENTS:
        _tile(ev["pai"], ctx, aka, "pai")
    if t in _CONSUMED:
        _tiles(ev["consumed"], ctx, aka, "consumed", count=_CONSUMED[t])
    if t == "dahai" and not isinstance(ev["tsumogiri"], bool):
        raise MJAIError(f"{ctx}: 'tsumogiri' must be a boolean, "
                        f"got {ev['tsumogiri']!r}")
    if t == "dora":
        _tile(ev["dora_marker"], ctx, aka, "dora_marker")
    if t in ("hora", "ryukyoku"):
        _settlement(ev, ctx)
    if t == "hora":
        _tiles(ev["ura_markers"], ctx, aka, "ura_markers")


def validate_game_events(events, *, label: str = "") -> dict:
    """Structurally validate one MJAI game; return its header facts.

    Returns ``{"names", "aka", "kyoku_first", "warnings"}``: the first three
    come from ``start_game``, ``warnings`` lists anything recoverable (a header
    without ``aka_flag``).  Raises :class:`MJAIError` on a structural problem.
    """
    prefix = f"{label}: " if label else ""
    if not isinstance(events, list) or not events:
        raise MJAIError(f"{prefix}the game has no events")
    if not all(isinstance(ev, dict) for ev in events):
        raise MJAIError(f"{prefix}every event must be an object")
    if events[0].get("type") != GAME_HEADER:
        raise MJAIError(f"{prefix}the game does not start with {GAME_HEADER!r}")
    if events[-1].get("type") != GAME_FOOTER:
        raise MJAIError(f"{prefix}the game does not end with {GAME_FOOTER!r} "
                        "(truncated log)")

    header = events[0]
    names = header.get("names")
    if (not isinstance(names, list) or len(names) != 4
            or not all(isinstance(n, str) for n in names)):
        raise MJAIError(
            f"{prefix}{GAME_HEADER} needs a 4-player 'names' array "
            "(three-player logs are not supported)"
        )
    kyoku_first = header["kyoku_first"]
    if not _is_int(kyoku_first) or kyoku_first < 0:
        raise MJAIError(f"{prefix}'kyoku_first' must be 0 (hanchan) or 4 "
                        f"(tonpuu), got {kyoku_first!r}")
    warnings: list[str] = []
    if "aka_flag" not in header:
        warnings.append(f"{prefix}{GAME_HEADER} has no 'aka_flag'; "
                        "assuming red fives")
    aka = bool(header.get("aka_flag", True))

    in_round = False
    last = len(events) - 1
    for i, ev in enumerate(events):
        t = ev.get("type")
        ctx = f"{prefix}event {i} ({t})"
        if t not in EVENT_FIELDS:
            raise MJAIError(f"{ctx}: unknown event type {t!r}")
        missing = [k for k in EVENT_FIELDS[t] if k not in ev]
        if missing:
            raise MJAIError(f"{ctx}: missing fields {missing}")
        if t in (GAME_HEADER, GAME_FOOTER):
            if i not in (0, last):
                raise MJAIError(f"{ctx}: {t!r} may only be the first or last "
                                "event of a game")
            continue
        if t == ROUND_HEADER:
            if in_round:
                raise MJAIError(f"{ctx}: nested {ROUND_HEADER!r}")
            in_round = True
            _check_start_kyoku(ev, ctx, aka)
            continue
        if t == ROUND_FOOTER:
            if not in_round:
                raise MJAIError(f"{ctx}: {ROUND_FOOTER!r} without "
                                f"{ROUND_HEADER!r}")
            in_round = False
            continue
        if not in_round:
            raise MJAIError(f"{ctx}: {t!r} outside a round")
        _check_round_event(ev, ctx, aka)
    if in_round:
        raise MJAIError(f"{prefix}a round starts without {ROUND_FOOTER!r} "
                        "(truncated log)")
    return {
        "names": [str(n) for n in names],
        "aka": aka,
        "kyoku_first": int(kyoku_first),
        "warnings": warnings,
    }


def round_end_kinds(events) -> list[int]:
    """``meta`` end kinds, one per round, in event order.

    ``0`` = a win (any ``hora``), ``1`` = a draw whose ``ryukyoku`` moved
    scores, ``2`` = abortive -- the shard builder's rule.
    """
    kinds: list[int] = []
    in_round = win = moved = False
    for ev in events:
        t = ev.get("type")
        if t == ROUND_HEADER:
            in_round, win, moved = True, False, False
        elif not in_round:
            continue
        elif t == "hora":
            win = True
        elif t == "ryukyoku":
            moved = moved or any(int(x) != 0 for x in ev.get("deltas") or ())
        elif t == ROUND_FOOTER:
            kinds.append(0 if win else (1 if moved else 2))
            in_round = False
    if in_round:            # unterminated round; validate_game_events rejects it
        kinds.append(0 if win else (1 if moved else 2))
    return kinds



