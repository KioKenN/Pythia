"""Tile-name helper shared by the analysis, report and UI layers."""

from __future__ import annotations

from . import paths  # noqa: F401
from .prior import NUM_TYPES

__all__ = ["tile_name"]

_SUITS = "mps"
_HONORS = "ESWNPFC"


def tile_name(k: int) -> str:
    """Tile type 0-33 -> MJAI-style name ('5m', ..., 'E', 'C')."""
    k = int(k)
    if not 0 <= k < NUM_TYPES:
        raise ValueError(f"bad tile type {k}")
    return f"{k % 9 + 1}{_SUITS[k // 9]}" if k < 27 else _HONORS[k - 27]

