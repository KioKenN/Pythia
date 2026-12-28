"""One imported log: Tenhou XML / tenhou.net/6 / MJAI -> validated games.

:func:`create_source_from_text`, :func:`create_source_from_upload` and
:func:`create_source_from_link` all funnel through one detection path and one
validator (:func:`ingest.mjai.validate_game_events`), so every producer gets the
same guarantees:

* exactly one :class:`ParsedGame` per game in the input, each holding the MJAI
  event stream (``start_game`` .. ``end_game``), the player names, the round end
  kinds and the warnings;
* ``aka`` (both settings are supported) and ``game_mode`` (``hanchan`` or
  ``tonpuu``, from ``kyoku_first``) resolved once, from ``start_game``;
* three-player and structurally broken logs rejected with a readable message.

Detected input kinds:

* Tenhou XML  -- text starting with ``<mjloggm`` / ``<mjlogs`` (gzip is sniffed
  and decompressed first), or a Tenhou log id / ``tenhou.net/0/?log=`` link,
  which is the **only** thing this module ever downloads;
* tenhou.net/6 -- JSON with ``log`` plus ``name``/``rule``, including the
  ``https://tenhou.net/6/#json=...`` fragment (URL-decoded);
* MJAI -- JSONL, a JSON array of events, or an array of games.

A Mahjong Soul replay URL is rejected with a pointer to the bundled userscript;
no arbitrary URL is ever fetched.

Imported sources live in :data:`SOURCES` for the process lifetime, keyed by a
random token, so the review page can look one up by URL.
"""

from __future__ import annotations

import gzip
import secrets
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

from analysis import tenhou as tenhou_xml

from . import mjai, scores, tenhou6

__all__ = [
    "LogSource",
    "ParsedGame",
    "SOURCES",
    "SourceError",
    "create_source_from_link",
    "create_source_from_text",
    "create_source_from_upload",
    "game_mode_of",
]

#: Imported logs, kept for the lifetime of the process (no shard files).
SOURCES: dict[str, "LogSource"] = {}

GZIP_MAGIC = b"\x1f\x8b"
TENHOU6_FRAGMENT = "#json="
#: Hosts whose replays must be exported with the userscript instead.
MAJSOUL_HOSTS = ("mahjongsoul.com", "maj-soul.com", "mahjongsoul.yo-star.com",
                 "game.maj-soul")


class SourceError(ValueError):
    """Raised when a log cannot be detected, downloaded or validated."""


@dataclass
class ParsedGame:
    """One validated game, ready for :func:`ingest.rounds.build_game_arrays`."""

    events: list[dict]              # MJAI events, start_game .. end_game
    names: list[str]
    label: str
    warnings: list[str] = field(default_factory=list)
    end_kinds: list[int] = field(default_factory=list)   # per round: 0/1/2
    aka: bool = True
    game_mode: str = "hanchan"      # "hanchan" | "tonpuu"


@dataclass
class LogSource:
    """An imported log: one or more games plus a token the UI can route on."""

    token: str
    kind: str                       # "tenhou6" | "tenhou_xml" | "mjai"
    label: str
    games: list[ParsedGame]
    warnings: list[str] = field(default_factory=list)

    def game_key(self, gid) -> tuple:
        """Stable cache key for one game (also pickles to a worker)."""
        return (self.token, int(gid))


def game_mode_of(kyoku_first) -> str:
    """``start_game.kyoku_first`` -> ``"tonpuu"`` (4) or ``"hanchan"`` (0)."""
    return "tonpuu" if int(kyoku_first) == 4 else "hanchan"


NO_AKA_WARNING = ("this log plays without red fives; the model's value "
                  "estimates are calibrated on games that have them")


# --------------------------------------------------------------------------- #
# adapters: MJAI / tenhou.net/6 / Tenhou XML -> ParsedGame
# --------------------------------------------------------------------------- #
def _game_label(base: str, index: int, count: int) -> str:
    return base if count == 1 else f"{base} #{index + 1}"


def _parsed_games(games: list[list[dict]], label: str) -> list[ParsedGame]:
    """Validate MJAI event streams and wrap each one as a ``ParsedGame``."""
    out: list[ParsedGame] = []
    for i, events in enumerate(games):
        glabel = _game_label(label, i, len(games))
        try:
            header = mjai.validate_game_events(events, label=glabel)
        except mjai.MJAIError as e:
            raise SourceError(str(e)) from e
        warnings = list(header["warnings"])
        if not header["aka"]:
            warnings.append(NO_AKA_WARNING)
        out.append(ParsedGame(
            events=events,
            names=header["names"],
            label=glabel,
            warnings=warnings,
            end_kinds=mjai.round_end_kinds(events),
            aka=bool(header["aka"]),
            game_mode=game_mode_of(header["kyoku_first"]),
        ))
    return out


def _from_mjai(value, label: str) -> list[ParsedGame]:
    try:
        games = mjai.parse_games(value)
    except mjai.MJAIError as e:
        raise SourceError(str(e)) from e
    return _parsed_games(games, label)


def _from_tenhou6(value, label: str) -> list[ParsedGame]:
    try:
        log = tenhou6.parse(value)
        events = tenhou6.to_mjai(log)
    except tenhou6.Tenhou6Error as e:
        raise SourceError(f"{label}: {e}") from e
    game = _parsed_games([events], label)[0]
    # The result token is authoritative for the end kind (it distinguishes a
    # noten draw from an abortive one, which the deltas alone cannot).
    kinds = [scores.end_kind(rnd.end_token) for rnd in log.rounds]
    if len(kinds) != len(game.end_kinds):
        raise SourceError(
            f"{label}: converter and settlement disagree ({len(game.end_kinds)} "
            f"rounds converted, {len(kinds)} parsed)"
        )
    game.end_kinds = kinds
    game.warnings = list(log.warnings) + game.warnings
    return [game]


def _from_xml(xml_text: str, label: str) -> list[ParsedGame]:
    try:
        games = tenhou_xml.mjlog_to_mjai(xml_text)
    except tenhou_xml.TenhouError as e:
        raise SourceError(f"{label}: {e}") from e
    return _parsed_games(games, label)


# --------------------------------------------------------------------------- #
# detection
# --------------------------------------------------------------------------- #
def _decode(value) -> str:
    """Text of a log; upload bytes are gunzipped when they carry the magic."""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        data = bytes(value)
        if data[:2] == GZIP_MAGIC:
            try:
                data = gzip.decompress(data)
            except (OSError, EOFError) as e:
                raise SourceError(f"the file is not valid gzip data: {e}") from e
        return data.decode("utf-8", errors="replace")
    raise SourceError(f"cannot read a log from {type(value).__name__}")


def _looks_like_link(text: str) -> bool:
    low = text.strip().lower()
    return (low.startswith(("http://", "https://"))
            or tenhou_xml.parse_log_id(low) is not None)


def _from_link(text: str, label: str | None,
               timeout: float) -> tuple[str, str, list[ParsedGame]]:
    """Resolve a link / log id.  Only official Tenhou log ids are downloaded."""
    low = text.strip().lower()
    if TENHOU6_FRAGMENT in text:
        # The Tenhou viewer appends query-like params after the JSON
        # (``&ts=<timestamp>``).  The fragment is ``&``-separated with
        # percent-encoded values, so a raw ``&`` is always a separator (a
        # literal ``&`` inside the JSON arrives as ``%26``).
        fragment = text.split(TENHOU6_FRAGMENT, 1)[1].split("&", 1)[0]
        payload = urllib.parse.unquote(fragment)
        base = label or "tenhou.net/6"
        return "tenhou6", base, _from_tenhou6(payload, base)
    if any(host in low for host in MAJSOUL_HOSTS):
        raise SourceError(
            "Mahjong Soul replays cannot be downloaded directly; export the "
            "game with the bundled userscript (press 's' on the replay page) "
            "and upload the JSON it saves"
        )
    log_id = tenhou_xml.parse_log_id(low)
    if log_id is None:
        raise SourceError(
            "not a Tenhou link: expected tenhou.net/0/?log=<id>, a bare log id, "
            "or a tenhou.net/6/#json=... link"
        )
    base = label or log_id
    try:
        xml = tenhou_xml.download_tenhou_log(log_id, timeout=timeout)
    except tenhou_xml.TenhouError as e:
        raise SourceError(str(e)) from e
    return "tenhou_xml", base, _from_xml(xml, base)


def _register(kind: str, label: str, games: list[ParsedGame]) -> LogSource:
    if not games:
        raise SourceError("the log contains no games")
    token = secrets.token_urlsafe(12)
    while token in SOURCES:                 # pragma: no cover - collision
        token = secrets.token_urlsafe(12)
    warnings = [f"the log holds {len(games)} games"] if len(games) > 1 else []
    src = LogSource(token=token, kind=kind, label=label, games=games,
                    warnings=warnings)
    SOURCES[token] = src
    return src


def _create(value, *, label: str | None, timeout: float) -> LogSource:
    text = _decode(value).strip()
    if not text:
        raise SourceError("the log is empty")
    # Content is classified before links: a log whose *text* happens to contain
    # a Tenhou id must never trigger a download.
    if text.startswith("<"):
        base = label or "tenhou log"
        kind, games = "tenhou_xml", _from_xml(text, base)
    elif tenhou6.looks_like_tenhou6(text):
        base = label or "tenhou.net/6"
        kind, games = "tenhou6", _from_tenhou6(text, base)
    elif mjai.looks_like_mjai(text):
        base = label or "imported log"
        kind, games = "mjai", _from_mjai(text, base)
    elif _looks_like_link(text):
        kind, base, games = _from_link(text, label, timeout)
    else:
        raise SourceError(
            "unrecognised log: expected a Tenhou link or log id, tenhou.net/6 "
            "JSON, MJAI JSON/JSONL, or Tenhou XML"
        )
    return _register(kind, base, games)


# --------------------------------------------------------------------------- #
# public entry points
# --------------------------------------------------------------------------- #
def create_source_from_text(value, *, label: str = "pasted log",
                            timeout: float = 20.0) -> LogSource:
    """Import pasted text (or a link/log id) and register it in ``SOURCES``."""
    return _create(value, label=label, timeout=timeout)


def create_source_from_upload(data, filename, *,
                              timeout: float = 20.0) -> LogSource:
    """Import uploaded bytes; the file name becomes the source label."""
    label = Path(str(filename)).stem or "uploaded log"
    return _create(data, label=label, timeout=timeout)


def create_source_from_link(value, *, timeout: float = 20.0) -> LogSource:
    """Import a Tenhou link / log id (and only that: no arbitrary fetch)."""
    return _create(value, label=None, timeout=timeout)


