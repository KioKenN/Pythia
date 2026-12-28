"""The in-app "close Pythia" control (stops the local server process).

Pythia runs as one local process that owns the analysis worker pools; closing
the browser tab alone leaves it running.  Both pages therefore carry an ✕
button that confirms, asks the browser to close the tab (best effort -- most
browsers only let script-opened windows close themselves) and then shuts the
server down.

``nicegui.app.shutdown()`` stops uvicorn, so ``ui.run`` returns and
``python app.py`` exits; the registered ``on_shutdown`` hook and ``atexit``
shut the worker pools down with it.
"""

from __future__ import annotations

import asyncio

from nicegui import app as ng_app
from nicegui import background_tasks, ui

__all__ = ["stop_server", "quit_button"]


def stop_server() -> None:
    """Stop the local NiceGUI server (the process ends when ``ui.run`` returns)."""
    ng_app.shutdown()


def _request_close(client) -> None:
    """Ask the browser to close the tab; a refusal is harmless.

    Fire-and-forget on purpose: if the tab really closes, the reply to an
    awaited ``run_javascript`` would never arrive and the shutdown must not
    depend on the browser at all.
    """
    try:
        client.run_javascript("window.close()")
    except Exception:                             # pragma: no cover - best effort
        pass


async def _stop(client=None) -> None:
    """Close the tab if the browser allows it, then stop the server."""
    if client is not None:
        _request_close(client)
    await asyncio.sleep(0.25)                     # let the outbox flush first
    stop_server()


def _confirm(dialog) -> None:
    dialog.close()
    ui.notify("Pythia stopped — you can close this window",
              type="info", timeout=4000)
    background_tasks.create(_stop(ui.context.client))


def quit_button(*, mark: str = "quit") -> ui.button:
    """An ✕ button (with a confirm dialog) that closes Pythia for good."""
    dialog = ui.dialog()
    with dialog, ui.card().classes("bg-grey-9 text-grey-1 w-[320px] gap-3"):
        ui.label("Close Pythia?").classes("text-sm font-semibold text-grey-1")
        ui.label(
            "Closing stops the local server, so every open Pythia tab closes "
            "too.  Imported logs are kept in memory and will be lost."
        ).classes("text-[11px] text-grey-4 leading-snug")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Cancel", on_click=dialog.close).props(
                "flat dense no-caps").classes("text-grey-3")
            ui.button("Close Pythia", icon="close",
                      on_click=lambda: _confirm(dialog)).props(
                "unelevated dense no-caps").mark(f"{mark}-confirm")
    return ui.button(icon="close", on_click=dialog.open).props(
        "flat dense round").classes("text-grey-3").tooltip(
        "close Pythia and stop the server").mark(mark)
