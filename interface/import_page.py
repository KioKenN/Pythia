"""Landing page at ``/``: import a log, then open it in the review.

Three input paths, all funnelled through :mod:`ingest.source`:

* a Tenhou link or log id -- the only thing the server ever downloads;
* an uploaded file (tenhou.net/6 JSON, MJAI ``.json``/``.jsonl``, Tenhou XML);
* pasted text (any of the above, including a link).

Parsing runs in a worker thread (``run.io_bound``) so the event loop stays
live, and the first game's arrays are built here: a log whose rounds cannot be
reconstructed fails on this page instead of opening an empty review.
"""

from __future__ import annotations

from pathlib import Path

from nicegui import run, ui

from ingest.source import (
    create_source_from_link,
    create_source_from_text,
    create_source_from_upload,
)

from .app import browser_for
from .quit import quit_button

__all__ = ["import_page"]

_ROOT = Path(__file__).resolve().parent.parent          # Pythia/
USERSCRIPT = _ROOT / "userscript" / "download_logs.js"

_CARD = "w-full bg-grey-9 text-grey-1 gap-2"
_INPUT = "dense dark"
#: Quasar has no icon prop for the uploader's add button, so the default "+"
#: glyph is swapped for a folder icon on the button that owns the file input
#: (the add button; the upload/abort buttons have no input child).  Page-scoped
#: through ``ui.add_css`` so nothing else in the app is affected.
_UPLOAD_CSS = """
.upload-log .q-uploader__header .q-btn:has(input.q-uploader__input) {
  border: 1px solid rgba(255, 255, 255, 0.8);
  border-radius: 6px;
  background: rgba(255, 255, 255, 0.14);
  padding: 3px 8px;
}
.upload-log .q-uploader__header .q-btn:has(input.q-uploader__input):hover {
  background: rgba(255, 255, 255, 0.30);
}
.upload-log .q-uploader__header .q-btn:has(input.q-uploader__input) .q-icon {
  font-size: 0 !important;
  width: 24px;
  height: 24px;
}
.upload-log .q-uploader__header .q-btn:has(input.q-uploader__input) .q-icon::before {
  content: 'folder_open';
  font-size: 24px;
  line-height: 1;
}
"""
_SCRIPT_TEXT: str | None = None


def _userscript_text() -> str:
    """The userscript source, read once per process (the field is lazy)."""
    global _SCRIPT_TEXT
    if _SCRIPT_TEXT is None:
        _SCRIPT_TEXT = USERSCRIPT.read_text(encoding="utf-8")
    return _SCRIPT_TEXT


def import_page() -> None:
    """``@ui.page('/')`` body."""
    ui.query("body").classes("bg-grey-10")
    ui.add_css(_UPLOAD_CSS)
    busy = {"on": False}

    async def _open(fn, *args) -> None:
        """Run one importer off the event loop, verify it, then navigate."""
        if busy["on"]:
            return
        busy["on"] = True
        spinner.set_visibility(True)
        error.set_visibility(False)
        try:
            src = await run.io_bound(fn, *args)
            # build the first game now: an unusable round set must fail here
            await run.io_bound(lambda: browser_for(src).game_info(0))
            ui.navigate.to(f"/review/{src.token}")
        except Exception as exc:      # SourceError / IngestError / OSError
            msg = str(exc) or type(exc).__name__
            error.set_text(msg)
            error.set_visibility(True)
            ui.notify(msg, type="negative", multi_line=True)
        finally:
            busy["on"] = False
            spinner.set_visibility(False)

    async def _upload(event) -> None:
        data = await event.file.read()
        await _open(create_source_from_upload, data, event.file.name)

    with ui.column().classes("w-full max-w-2xl mx-auto gap-4 py-10 px-4"):
        with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
            with ui.row().classes("items-center gap-2"):
                ui.label("Pythia").classes("text-3xl font-semibold text-grey-2")
                spinner = ui.spinner(size="18px")
                spinner.set_visibility(False)
            ui.space()
            quit_button()
        ui.label(
            "Riichi mahjong review: import a log and step through every "
            "discard with the model's pick, the threat read and the "
            "hand's EV.").classes("text-sm text-grey-4")

        with ui.card().classes(_CARD):
            ui.label("Tenhou link").classes(
                "text-[11px] tracking-widest text-grey-4 font-semibold")
            with ui.row().classes("w-full items-center gap-2 flex-nowrap"):
                link = ui.input(
                    placeholder="tenhou.net/0/?log=…  ·  tenhou.net/6/#json=…  "
                                "·  a bare log id").props(_INPUT).classes("grow").mark(
                                    "link-input")
                ui.button(
                    "Open", icon="travel_explore",
                    on_click=lambda: _open(create_source_from_link,
                                           link.value),
                ).props("unelevated").mark("open-link")
            ui.label(
                "Only Tenhou links are downloaded; everything else is parsed "
                "locally.").classes("text-[10px] text-grey-6")

        with ui.card().classes(_CARD):
            ui.label("Upload a log").classes(
                "text-[11px] tracking-widest text-grey-4 font-semibold")
            ui.upload(
                on_upload=_upload, auto_upload=True, max_file_size=50_000_000,
            ).props('accept=".json,.jsonl,.xml,.mjlog,.gz" flat dense').classes(
                "w-full upload-log").mark("log-upload")
            ui.label(
                "tenhou.net/6 JSON exported by the userscript, MJAI JSON/JSONL, "
                "or Tenhou XML.").classes("text-[10px] text-grey-6")

        with ui.expansion("Paste a log", icon="content_paste").classes(
                "w-full bg-grey-9 text-grey-1 rounded"):
            pasted = ui.textarea(
                placeholder="MJAI JSONL, tenhou.net/6 JSON, Tenhou XML or a "
                            "Tenhou link").props(_INPUT).classes("w-full").mark(
                                "paste-text")
            ui.button(
                "Open pasted log", icon="input",
                on_click=lambda: _open(create_source_from_text, pasted.value),
            ).props("unelevated").mark("open-paste")

        def _fill_script(e) -> None:
            if e.value and not script_field.value:
                script_field.set_value(_userscript_text())

        with ui.expansion("Show download userscript", icon="download",
                          on_value_change=_fill_script).classes(
                "w-full bg-grey-9 text-grey-1 rounded").mark(
                    "download-userscript"):
            ui.label(
                "for Mahjong Soul replays: install it in FireMonkey, "
                "Tampermonkey or Violentmonkey, then press 's' on the replay "
                "page and upload the .json it saves.").classes(
                    "text-[10px] text-grey-6")
            script_field = ui.textarea(
                placeholder="open to load the userscript").props(
                    f"{_INPUT} outlined readonly input-style=height:220px;"
                ).classes("w-full font-mono").style("font-size:11px").mark(
                    "userscript-text")
            ui.button(
                "Download script", icon="download",
                on_click=lambda: ui.download(USERSCRIPT, "download_logs.js"),
            ).props("unelevated dense no-caps").mark("download-script")

        error = ui.label("").classes("text-sm text-red-400")
        error.set_visibility(False)
        ui.label(
            "Logs stay on this machine: they are parsed in memory and never "
            "uploaded anywhere.").classes("text-[10px] text-grey-6")
