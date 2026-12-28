"""Tenhou input helpers shipped with Pythia.

Modules (imported lazily, PEP 562):

    tenhou  -- Tenhou.net XML (``mjloggm``) -> MJAI, 4-player
    tiles   -- MJAI tile-string <-> integer tile encodings

The lazy import keeps ``ingest`` from pulling a converter (and JAX) into the
process unless a log is actually converted, which is what lets the CPU review
server start without touching a GPU stack.
"""

from __future__ import annotations

import importlib

_LAZY = ("tenhou", "tiles")

__all__ = list(_LAZY)


def __getattr__(name: str):
    if name in _LAZY:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))

