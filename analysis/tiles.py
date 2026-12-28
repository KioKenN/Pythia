"""MJAI tile strings <-> MahJax integer tile encodings.

MahJax encodings:

* ``tile_type`` 0-33 -- MJX order: 0-8 manzu, 9-17 pinzu, 18-26 souzu,
  27-30 winds (E, S, W, N), 31-33 dragons (P, F, C).
* ``tile`` 0-36 -- ``tile_type`` plus red fives at 34 (5mr), 35 (5pr), 36 (5sr).
* ``tile_id`` 0-135 -- physical tile, ``tile_type * 4 + copy``; the unique red
  five ``tile_id``s are 16, 52, 88 (one per suit).

MJAI tile strings (verified across the Majsoul Throne dataset):

* ``1m``..``9m``, ``1p``..``9p``, ``1s``..``9s``
* honors ``E``, ``S``, ``W``, ``N``, ``P``, ``F``, ``C``
* red fives ``5mr``, ``5pr``, ``5sr``
"""

from __future__ import annotations

__all__ = [
    "NUM_TILE_TYPE", "is_red", "tile_to_string", "tile_to_tile_type",
    "string_to_tile", "string_to_tile_type", "tile_type_to_string",
    "validate_tile_string",
]

SUIT_BASE = {"m": 0, "p": 9, "s": 18}
HONOR_TO_TYPE = {"E": 27, "S": 28, "W": 29, "N": 30, "P": 31, "F": 32, "C": 33}
TYPE_TO_HONOR = {v: k for k, v in HONOR_TO_TYPE.items()}
RED_FIVE_TO_TILE = {"5mr": 34, "5pr": 35, "5sr": 36}
BLACK_FIVE_TILE = {"m": 4, "p": 13, "s": 22}
RED_FIVE_TILE = {"m": 34, "p": 35, "s": 36}

NUM_TILE_TYPE = 34


def validate_tile_string(s: str) -> str:
    """Return ``s`` if it is a canonical MJAI tile string, else raise ValueError."""
    if s in RED_FIVE_TO_TILE:
        return s
    if s in HONOR_TO_TYPE:
        return s
    if len(s) == 2 and s[0] in "123456789" and s[1] in SUIT_BASE:
        return s
    raise ValueError(f"invalid mjai tile string: {s!r}")


def string_to_tile(s: str) -> int:
    """MJAI tile string -> MahJax ``tile`` (0-36)."""
    if s in RED_FIVE_TO_TILE:
        return RED_FIVE_TO_TILE[s]
    if s in HONOR_TO_TYPE:
        return HONOR_TO_TYPE[s]
    if len(s) == 2 and s[0] in "123456789" and s[1] in SUIT_BASE:
        return SUIT_BASE[s[1]] + (int(s[0]) - 1)
    raise ValueError(f"invalid mjai tile string: {s!r}")


def tile_to_string(tile: int) -> str:
    """MahJax ``tile`` (0-36) -> MJAI tile string."""
    tile = int(tile)
    if tile in RED_FIVE_TILE.values():
        suit = next(k for k, v in RED_FIVE_TILE.items() if v == tile)
        return "5" + suit + "r"
    if 0 <= tile < NUM_TILE_TYPE:
        if tile >= 27:
            return TYPE_TO_HONOR[tile]
        for suit, base in SUIT_BASE.items():
            if base <= tile < base + 9:
                return f"{tile - base + 1}{suit}"
    raise ValueError(f"invalid mahjax tile index: {tile}")


def tile_to_tile_type(tile: int) -> int:
    """MahJax ``tile`` (0-36) -> ``tile_type`` (0-33); red fives fold into their type."""
    tile = int(tile)
    if tile in RED_FIVE_TILE.values():
        suit = next(k for k, v in RED_FIVE_TILE.items() if v == tile)
        return BLACK_FIVE_TILE[suit]
    if not 0 <= tile < NUM_TILE_TYPE:
        raise ValueError(f"invalid mahjax tile index: {tile}")
    return tile


def string_to_tile_type(s: str) -> int:
    """MJAI tile string -> MahJax ``tile_type`` (0-33)."""
    return tile_to_tile_type(string_to_tile(s))


def tile_type_to_string(tile_type: int) -> str:
    """MahJax ``tile_type`` (0-33) -> MJAI tile string (black representation)."""
    tile_type = int(tile_type)
    if not 0 <= tile_type < NUM_TILE_TYPE:
        raise ValueError(f"invalid mahjax tile type: {tile_type}")
    if tile_type >= 27:
        return TYPE_TO_HONOR[tile_type]
    for suit, base in SUIT_BASE.items():
        if base <= tile_type < base + 9:
            return f"{tile_type - base + 1}{suit}"
    raise ValueError(f"invalid mahjax tile type: {tile_type}")


def is_red(tile: int) -> bool:
    """Whether a MahJax ``tile`` (0-36) is a red five."""
    return int(tile) >= NUM_TILE_TYPE


def tile_limit(tile: int, aka: bool = True) -> int:
    """Maximum number of copies of ``tile`` (0-36) in a 136-tile set.

    With red fives in play (``aka=True``) each black five has 3 copies and each
    red five 1; without red fives every type has 4 black copies.
    """
    tile = int(tile)
    if is_red(tile):
        return 1 if aka else 0
    if aka and tile in BLACK_FIVE_TILE.values():
        return 3
    return 4
