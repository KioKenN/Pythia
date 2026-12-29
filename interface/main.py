"""Entry point for the review server.

    python app.py                 # or: python3 -m interface.main
    python app.py --port 8799 --no-browser

Then open http://127.0.0.1:8799 .  ``/`` imports a log (Tenhou link, uploaded
file or pasted text) and ``/review/<token>`` opens it.  Settings: reveal all
hands, treat this round as the last round, show technical details, show
player names and the tile artwork (clean traditional tiles by default, the
number / letter set on request).  The header round field is an all-rounds
dropdown; the report
button opens the focused-seat performance screen with four tabs (discard /
declaration / call / safety).  The ✕ button on both pages closes the browser
tab (best effort) and stops this local server process.  Keyboard: left/right =
step, up/down = round, space = next own discard, m = next blunder, r = toggle
reveal all hands.
"""

from __future__ import annotations

import argparse

from nicegui import app as ng_app
from nicegui import ui

from .app import register_assets, review_page, shutdown_pool
from .import_page import import_page

__all__ = ["CSS", "main"]

CSS = """
.tag { border-radius: 4px; padding: 0 4px; font-size: 9px;
       text-transform: uppercase; letter-spacing: .04em;
       border: 1px solid currentColor; opacity: .9; }
.tag-rule   { color: #fbbf24; background: rgba(251,191,36,.10); }
.tag-belief { color: #93c5fd; background: rgba(96,165,250,.10); }
.tag-fact   { color: #6ee7b7; background: rgba(52,211,153,.10); }
.tag-danger { color: #fca5a5; background: rgba(248,113,113,.12); }
.q-table__container { background: transparent !important; }
.q-table { background: transparent !important; }
.nicegui-content { padding: 0 !important; }
body { overflow-y: auto; }
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pythia — riichi mahjong review")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (default: 127.0.0.1, local only)")
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--no-browser", action="store_true",
                    help="do not open a browser window")
    args = ap.parse_args(argv)

    register_assets()
    ui.add_css(CSS, shared=True)
    ng_app.on_shutdown(shutdown_pool)

    @ui.page("/")
    def index() -> None:  # pragma: no cover - browser entry point
        import_page()

    @ui.page("/review/{token}")
    def review(token: str) -> None:  # pragma: no cover - browser entry point
        review_page(token=token)

    ui.run(host=args.host, port=int(args.port), title="Pythia",
           dark=True, show=not args.no_browser, reload=False,
           favicon="🀄", storage_secret="pythia")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
