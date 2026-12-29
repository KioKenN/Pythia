"""Tile id <-> SVG asset mapping for the review interface.

Three 40-file artwork sets ship in ``interface/assets/tiles/``: ``color`` (the
traditional tiles in colour, the default), ``ja`` (the same tiles in monochrome
ink) and ``en`` (arabic numerals, latin honours).  ``color`` is 300x400,
``ja``/``en`` are 58x83 (see :data:`TILE_RATIOS`), all served statically so the
app is self-contained.  Their licences and sources are in
``interface/assets/tiles/NOTICE.md``.

Tile ids follow the rest of the project (``analysis.tiles``): ``0-26`` are
``1m..9s``, ``27-30`` the winds ``east/south/west/north``, ``31-33`` the
dragons ``white/gd/rd`` (haku / hatsu / chun) and ``34-36`` the red fives
``5mr/5pr/5sr``.  The asset set also contains ``back`` (tile back), ``oya``
(dealer marker) and ``b`` (blank face) -- ``back`` is exposed here.

This module is deliberately free of NiceGUI imports so that the analysis
worker process can use it too.
"""

from __future__ import annotations

__all__ = [
    "TILE_STYLES", "DEFAULT_STYLE", "TILE_RATIOS", "tile_ratio",
    "tile_stem", "tile_url", "tile_label", "tile_long_label",
    "seat_wind_label", "HONOR_LABELS",
]

#: bundled artwork sets (``color`` = traditional tiles in colour, ``ja`` =
#: monochrome traditional tiles, ``en`` = with arabic numerals / latin honours)
TILE_STYLES = ("color", "ja", "en")
DEFAULT_STYLE = "color"

#: rendered height / width of one tile per set (the bundled SVGs' aspect ratio)
TILE_RATIOS = {
    "color": 400.0 / 300.0,
    "ja": 83.0 / 58.0,
    "en": 83.0 / 58.0,
}


def tile_ratio(style: str = DEFAULT_STYLE) -> float:
    """Rendered height / width of the tiles of one artwork set."""
    return float(TILE_RATIOS.get(str(style), TILE_RATIOS[DEFAULT_STYLE]))


_SUITS = ("m", "p", "s")
_HONOR_STEMS = ("east", "south", "west", "north", "white", "gd", "rd")
_RED_STEMS = {34: "5mr", 35: "5pr", 36: "5sr"}
_RED_TO_TYPE = {34: 4, 35: 13, 36: 22}  # red five -> its folded tile type

#: short labels, aligned with ``belief.report.tile_name`` + the red suffix
HONOR_LABELS = ("E", "S", "W", "N", "P", "F", "C")
HONOR_LONG = ("East", "South", "West", "North",
              "Haku (white)", "Hatsu (green)", "Chun (red)")

_SEAT_WINDS = ("East", "South", "West", "North")


def tile_stem(tile: int) -> str:
    """Tile id 0-36 -> asset file stem ('5p', '5pr', 'east', ...)."""
    t = int(tile)
    if t in _RED_STEMS:
        return _RED_STEMS[t]
    if 0 <= t < 27:
        return f"{t % 9 + 1}{_SUITS[t // 9]}"
    if 27 <= t < 34:
        return _HONOR_STEMS[t - 27]
    raise ValueError(f"bad tile id {tile}")


def tile_url(tile: int, style: str = DEFAULT_STYLE) -> str:
    """Static URL of one tile (served by ``app.add_static_files('/tiles')``)."""
    return f"/tiles/{style}/{tile_stem(tile)}.svg"


def back_url(style: str = DEFAULT_STYLE) -> str:
    return f"/tiles/{style}/back.svg"


def tile_label(tile: int) -> str:
    """Short label: '5m', 'E', 'P', red fives as '5pr'."""
    t = int(tile)
    if t in _RED_STEMS:
        return _RED_STEMS[t]
    if 0 <= t < 27:
        return f"{t % 9 + 1}{_SUITS[t // 9]}"
    if 27 <= t < 34:
        return HONOR_LABELS[t - 27]
    raise ValueError(f"bad tile id {tile}")


def tile_long_label(tile: int) -> str:
    """Human label: '5 pin', 'East', 'Chun (red)', '5 pin (red)'."""
    t = int(tile)
    if t in _RED_STEMS:
        return tile_long_label(_RED_TO_TYPE[t]) + " (red)"
    if 0 <= t < 27:
        return f"{t % 9 + 1} {('man', 'pin', 'sou')[t // 9]}"
    if 27 <= t < 34:
        return HONOR_LONG[t - 27]
    raise ValueError(f"bad tile id {tile}")


def seat_wind_label(seat: int, oya: int) -> str:
    """Seat wind of absolute ``seat`` given the dealer ``oya``."""
    return _SEAT_WINDS[(int(seat) - int(oya)) % 4]
