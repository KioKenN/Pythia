"""Interactive review interface for the belief analyzer (NiceGUI).

This package is a *view* on the validated ``belief`` package: it re-uses the
tracker snapshots, the capacity prior, the learned belief/concept/danger heads,
the payment stack and the own-hand EV engine exactly as the HTML report does.

Layout::

    tiles.py        tile id <-> SVG asset mapping (pure python, worker-safe)
    rounds.py       one round's snapshots -> the public facts the board renders
    claims.py       M11.5 rules-only claim/kan window + actual-action parsing
    scoring.py      M21 discard score + M37 declaration / call / safety lanes
    report.py       focused-seat performance report (four clickable tabs)
    bundle.py       per-round analysis bundle (runs in a worker process)
    views.py        NiceGUI tile/board/panel components
    panel.py        the right-hand decision panel (ranking, threats, drill-down)
    app.py          the page (layout, navigation, keyboard, caching, prefetch)
    import_page.py  the landing page (Tenhou link / upload / paste)
    quit.py         the in-app close button (stops the local server)
    main.py         entry point: python app.py (or -m interface.main)

Navigation comes from :mod:`ingest` (``LogSource`` / ``LogBrowser``), which
turns one imported log into the same in-memory round arrays the analyzer's
shards use; ``belief.data`` reads either.  The GUI never blocks the event loop:
the fast lane (public facts, ~1 ms per step) runs in the server process and the
slow lane (beliefs, danger, per-candidate EV) runs in one persistent worker
process.
"""

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)  # repository root
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

__all__ = []
