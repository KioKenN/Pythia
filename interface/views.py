"""NiceGUI components for the review interface (tiles, board, small widgets).

Everything here is a thin *view*: it renders facts produced by
``interface.rounds`` (fast lane) and ``interface.bundle`` (analysis lane) and
keeps element trees stable -- ``TileStrip`` allocates its slots once and only
swaps image sources on a step change, which is what keeps "next turn" instant.
"""

from __future__ import annotations

from contextlib import nullcontext
import math

from nicegui import ui

from .tiles import DEFAULT_STYLE, back_url, tile_url

__all__ = [
    "TileStrip", "RiskStrip", "Meter", "tag", "pct", "money", "tile_height",
    "seat_height", "seat_for", "seat_name", "REL_NAMES",
    "confirmed_tenpai_opponents", "risk_strip_visible",
]

REL_NAMES = ("you", "shimocha", "toimen", "kamicha")


def seat_name(raw) -> str | None:
    """A log player name trimmed for the fixed-width seat title (None if blank)."""
    s = " ".join(str(raw or "").split())
    if not s:
        return None
    return s if len(s) <= 12 else s[:11] + "…"

#: the mahjax SVGs are 58x83 -> a tile is ~1.431x taller than it is wide
TILE_RATIO = 83.0 / 58.0


def tile_height(width: int) -> int:
    """Rendered height (px) of a tile drawn ``width`` pixels wide."""
    return int(round(int(width) * TILE_RATIO))


def _img_style(width: int) -> str:
    # the SVG artwork has no filled face: an ivory background makes the tiles
    # readable on the dark board and gives them a physical-tile look
    return (f"width:{width}px;height:auto;display:block;"
            "background:#f7f4ec;border-radius:3px;"
            "box-shadow:0 1px 2px rgba(0,0,0,.55)")


def pct(x, digits: int = 1) -> str:
    """0.0731 -> '7.3 %' (a dash for missing values)."""
    if x is None:
        return "–"
    try:
        return f"{100.0 * float(x):.{digits}f} %"
    except (TypeError, ValueError):
        return "–"


def money(x) -> str:
    """Round-points number with a sign and thousands separators."""
    if x is None:
        return "–"
    try:
        return f"{float(x):+,.0f}"
    except (TypeError, ValueError):
        return "–"


def tag(text: str, kind: str = "belief") -> ui.element:
    """Small layer tag: ``fact`` / ``rule`` / ``belief`` (the report's rule)."""
    return ui.html(str(text)).classes(f"tag tag-{kind}")


def seat_for(rel: int, observer: int) -> int:
    """Board position (``rel``: 0 you, 1 shimocha, 2 toimen, 3 kamicha) -> seat.

    The board is drawn relative to you, the tracker's public facts are indexed
    by absolute seat, so this is the single conversion between the two.
    """
    return (int(observer) % 4 + int(rel)) % 4


def _river_fields(entry) -> tuple:
    """River record -> ``(tile, tsumogiri, riichi, claimed)``.

    ``interface.rounds.step_facts`` emits dicts, the tracker emits
    ``[tile, tsumogiri, is_riichi_discard, is_claimed]``; a bare tile id (the
    old board contract) is still accepted so a caller never has to adapt.
    """
    if isinstance(entry, dict):
        return (int(entry.get("tile", -1)), bool(entry.get("tsumogiri")),
                bool(entry.get("riichi")), bool(entry.get("claimed")))
    if isinstance(entry, (list, tuple)):
        vals = list(entry) + [0, 0, 0]
        return (int(vals[0]), bool(vals[1]), bool(vals[2]), bool(vals[3]))
    return (int(entry), False, False, False)


class TileStrip:
    """A fixed-length row of tiles updated in place.

    ``render(tiles)`` swaps the ``src`` of the pre-allocated images and hides
    the unused ones; nothing is created or destroyed, so a step change is a
    handful of property updates instead of a tree rebuild.

    ``height`` optionally wraps the row in a fixed-height box: a strip whose
    content grows (a hand that just drew, a river that gained a tile) can then
    never reflow the board around it.  ``reserve`` keeps that many slots
    *occupying space* even when they hold no tile (an invisible spacer), so a
    row that gains or loses a tile - the drawn tile appearing at your discard,
    an opponent's hand shrinking after a call - never re-centres its neighbours.

    Every style is applied with ``replace=True``.  NiceGUI's ``style()``
    *merges* into the existing CSS by default, which used to leave a slot's
    one-off decoration (the old "actual discard" outline, the drawn-tile gap)
    stuck on that slot for the rest of the session -- the "random gaps and
    yellow borders" bug.
    """

    def __init__(self, slots: int, *, width: int = 26, style: str = DEFAULT_STYLE,
                 classes: str = "gap-[2px] items-end flex-nowrap",
                 tooltip: bool = False, height: int | None = None,
                 align: str = "center", reserve: int | None = None,
                 grid: tuple | None = None, drawn_slot: bool = False):
        self.width = int(width)
        self.height = int(height) if height is not None else None
        self.style = style
        self.tooltip = tooltip
        self.reserve = int(reserve) if reserve else None
        self.grid = grid                      # (cols, col_gap, row_gap)
        self.drawn_slot = bool(drawn_slot)
        self._src: list = [None] * int(slots)
        self._sty: list = [None] * int(slots)
        self.box = None
        if self.height is not None:
            self.box = ui.element("div").style(
                f"width:100%;height:{self.height}px;display:flex;"
                f"align-items:{align};justify-content:center;overflow:visible")
        with (nullcontext() if self.box is None else self.box):
            self.row = ui.row().classes(classes)
            if self.grid is not None:
                cols, cgap, rgap = self.grid
                # a fixed grid: every tile owns its cell, so an existing
                # discard never moves when a new one is added
                self.row.style(replace=(
                    f"display:grid;grid-template-columns:repeat({int(cols)},"
                    f"{self.width}px);column-gap:{int(cgap)}px;"
                    f"row-gap:{int(rgap)}px;justify-content:center;"
                    "align-content:flex-start;flex-wrap:nowrap"))
            with self.row:
                self.images = [
                    ui.image(back_url(style)).style(_img_style(self.width))
                    for _ in range(int(slots))
                ]
        for im in self.images:
            im.visible = False

    def _set(self, i: int, tile, *, gap: int = 0, dim: bool = False,
             rot: bool = False, ghost: bool = False) -> None:
        im = self.images[i]
        src = tile_url(tile, self.style) if tile >= 0 else back_url(self.style)
        style = _img_style(self.width)
        if gap:
            style += f";margin-left:{int(gap)}px"
        if dim:
            style += ";opacity:0.45"
        if ghost:
            style += ";opacity:0"          # occupies space, never visible
        if rot:
            # a riichi declaration tile lies on its side: the element keeps its
            # upright layout box, so the row/cell advances normally and only the
            # artwork overlaps its neighbour (as a real sideways tile does)
            style += ";transform:rotate(90deg);z-index:2;position:relative"
        # only touch the client when something actually changed: a step change
        # usually keeps most of the board identical
        if self._sty[i] != style:
            im.style(replace=style)
            self._sty[i] = style
        if self._src[i] != src:
            im.set_source(src)
            self._src[i] = src
        if not im.visible:
            im.visible = True

    def hide(self) -> None:
        for im in self.images:
            im.visible = False

    def set_style(self, style: str) -> None:
        """Switch the artwork set; the next ``render`` re-issues every source."""
        if style == self.style:
            return
        self.style = style
        self._src = [None] * len(self.images)
        self._sty = [None] * len(self.images)

    def _ghost_from(self, start: int, *, gap_at: int | None = None,
                    gap: int = 0) -> None:
        """Keep slots ``start..reserve`` in the layout as invisible spacers."""
        if not self.reserve:
            return
        for i in range(start, min(self.reserve, len(self.images))):
            self._set(i, -1, gap=gap if (gap_at is not None and i == gap_at)
                      else 0, ghost=True)

    def render(self, tiles, *, drawn=None, dim=(), backs: int = 0,
               drawn_gap: int = 14, max_gap_before: int = 0) -> None:
        """Show ``tiles`` (ids), an optional ``drawn`` tile after a gap and
        ``backs`` concealed tiles appended as tile backs."""
        tiles = [int(t) for t in (tiles or [])]
        dim = set(int(t) for t in dim)
        self.hide()
        i = 0
        for n, tile in enumerate(tiles):
            if i >= len(self.images):
                break
            self._set(i, tile, gap=max_gap_before if n == 0 else 0,
                      dim=tile in dim)
            i += 1
        if drawn is not None and i < len(self.images):
            self._set(i, int(drawn), gap=int(drawn_gap),
                      dim=int(drawn) in dim)
            i += 1
        elif (self.drawn_slot and i < len(self.images)
              and i < (self.reserve or 0)):
            # reserve the drawn slot *with its gap* even when nothing is drawn,
            # so the hand never re-centres between your turn and the others'
            self._set(i, -1, gap=int(drawn_gap), ghost=True)
            i += 1
        for _ in range(int(backs)):
            if i >= len(self.images):
                break
            self._set(i, -1)
            i += 1
        self._ghost_from(i)

    def render_river(self, entries) -> None:
        """Show one seat's river from ``(tile, tsumogiri, riichi, claimed)``.

        ``entries`` are the tracker's public river records (dicts from
        ``interface.rounds.step_facts`` or raw sequences).  The riichi
        declaration tile is drawn sideways and a tile somebody called is
        dimmed, so the river tells the round's story at a glance.  No tooltips
        are attached here on purpose: the river is redrawn on every step and a
        tooltip per slot would add ~130 DOM nodes for no information the
        visuals do not already carry.
        """
        self.hide()
        for i, e in enumerate(entries or []):
            if i >= len(self.images):
                break
            tile, _tsumogiri, riichi, claimed = _river_fields(e)
            self._set(i, int(tile), rot=bool(riichi), dim=bool(claimed))



def confirmed_tenpai_opponents(danger: dict | None) -> list[int]:
    """Opponent indices whose tenpai is rule-confirmed (riichi / 4 melds+tanki)."""
    if not isinstance(danger, dict):
        return []
    sources = danger.get("tenpai_source") or []
    return [z for z, s in enumerate(sources) if str(s).startswith("rule")]


def risk_strip_visible(facts: dict | None, danger: dict | None) -> bool:
    """The strip is shown only on the observer's own turn with rule tenpai.

    Showing it while only the model suspects tenpai makes the colours read as
    a warning before anyone is known to be tenpai; on own discard turns the
    danger stack has no target-actor mask, so ``loss_any`` is exact here.
    """
    return bool((facts or {}).get("is_own_action")) and bool(
        confirmed_tenpai_opponents(danger))


class RiskStrip:
    """Coloured danger bars aligned tile-for-tile under a hand.

    The bars use the hand's own geometry (tile width, 2 px gap, the same gap
    before the drawn tile), so bar *i* sits exactly under tile *i*.
    """

    GAP = 2
    #: zero risk is a readable darker green (transparent conveys nothing)
    ZERO_COLOUR = "rgba(22, 101, 52, 0.85)"

    def __init__(self, slots: int, *, width: int = 26, height: int = 4,
                 drawn_gap: int = 14, reserve: int | None = None):
        self.width = int(width)
        self.height = int(height)
        self.drawn_gap = int(drawn_gap)
        self.reserve = int(reserve) if reserve else None
        self._sty: list = [None] * int(slots)
        self.row = ui.row().classes(
            f"gap-[{self.GAP}px] items-center flex-nowrap")
        with self.row:
            self.bars = [
                ui.element("div").style(
                    f"width:{self.width}px;height:{self.height}px;"
                    "border-radius:2px;background:transparent")
                for _ in range(int(slots))
            ]

    @staticmethod
    def colour(frac) -> str:
        """Green -> amber -> red ramp for a normalised risk in [0, 1]."""
        if frac is None:
            return "transparent"
        try:
            fv = float(frac)
        except (TypeError, ValueError):
            return "transparent"
        if not math.isfinite(fv):
            return "transparent"
        f = max(0.0, min(1.0, fv))
        if f <= 0.0:
            return RiskStrip.ZERO_COLOUR
        if f < 0.5:
            return f"rgba(74, 222, 128, {0.35 + 0.6 * f:.2f})"
        if f < 0.8:
            return f"rgba(251, 191, 36, {0.45 + 0.4 * f:.2f})"
        return f"rgba(248, 113, 113, {0.55 + 0.4 * f:.2f})"

    @staticmethod
    def fractions(values, *, drawn_value=None) -> tuple[list, float | None, float]:
        """Normalise held and drawn losses by the hand maximum (including drawn)."""
        def _num(v):
            if v is None:
                return None
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return f if math.isfinite(f) else None

        vals = [_num(v) for v in (values or [])]
        dval = _num(drawn_value)
        top = max([v for v in vals if v is not None]
                  + ([dval] if dval is not None else []) + [0.0])

        def frac(v):
            if v is None:
                return None
            if top <= 0.0 or v <= 0.0:
                return 0.0              # darker green
            return v / top

        return [frac(v) for v in vals], frac(dval), float(top)

    def _style(self, i: int, frac, *, gap: int = 0) -> None:
        bar = self.bars[i]
        style = (f"width:{self.width}px;height:{self.height}px;"
                 f"border-radius:2px;background:{self.colour(frac)}")
        if gap:
            style += f";margin-left:{int(gap)}px"
        if self._sty[i] != style:
            bar.style(replace=style)      # never leave a stale margin behind
            self._sty[i] = style

    def render(self, values, *, drawn_value=None) -> None:
        fracs, drawn_frac, _top = self.fractions(values, drawn_value=drawn_value)
        for i, bar in enumerate(self.bars):
            if i < len(fracs):
                self._style(i, fracs[i])
                bar.visible = True
            elif i == len(fracs):
                # the drawn slot keeps its gap whether or not a tile was drawn,
                # so the bars stay under the hand when the hand grows/shrinks
                self._style(i, drawn_frac, gap=self.drawn_gap)
                bar.visible = True
            elif self.reserve and i < self.reserve:
                self._style(i, None)
                bar.visible = True
            else:
                bar.visible = False

    def hide(self) -> None:
        for bar in self.bars:
            bar.visible = False


class Meter:
    """A labelled horizontal meter (bar + value text)."""

    def __init__(self, label: str, *, width: int = 110,
                 colour: str = "#60a5fa",
                 text_classes: str = "text-xs text-grey-4",
                 label_width: int = 72):
        self.colour = colour
        self.width = int(width)
        with ui.row().classes("items-center gap-2 flex-nowrap"):
            ui.label(label).classes(
                f"{text_classes} shrink-0").style(f"width:{label_width}px")
            self.track = ui.element("div").style(
                f"width:{self.width}px;height:6px;border-radius:3px;"
                "background:rgba(255,255,255,0.12);overflow:hidden")
            with self.track:
                self.fill = ui.element("div").style(
                    "height:6px;border-radius:3px;width:0%;"
                    f"background:{colour}")
            self.value = ui.label("–").classes("text-xs text-grey-3")

    def render(self, frac, text) -> None:
        f = 0.0 if frac is None else max(0.0, min(1.0, float(frac)))
        self.fill.style(replace=(f"height:6px;border-radius:3px;"
                                 f"width:{100 * f:.1f}%;"
                                 f"background:{self.colour}"))
        self.value.set_text(text)




def seat_height(tile_w: int, river_w: int, river_rows: int = 3,
                own: bool = False) -> int:
    """Reserved height (px) of one seat block -- see :class:`SeatBlock`.

    Mirrors the block's children exactly (title, hand, [risk strip], melds,
    river grid) plus the ``gap-1`` between them, so the reserved height
    is the height the block actually needs.
    """
    gap, title_h, risk_h = 4, 18, 4
    hand_h = tile_height(tile_w)
    river_h = tile_height(river_w)
    parts = [title_h, hand_h]
    if own:
        parts.append(risk_h)
    parts += [hand_h, river_rows * (river_h + 2)]
    return sum(parts) + gap * (len(parts) - 1)


class SeatBlock:
    """One seat: title line, concealed tiles (or backs), melds, river.

    Every strip lives in a **fixed-height box** and the river is
    pre-allocated, so the block has its final size from step 1: a discard
    never pushes the rest of the page around.
    """

    TITLE_H = 18
    GAP = 4
    #: default meld-strip capacity (4 sets x 3 tiles, a kakan adds one)
    MELD_SLOTS = 12
    #: gap between the concealed hand and the freshly drawn tile
    DRAWN_GAP = 14

    def __init__(self, rel: int, *, style: str = DEFAULT_STYLE, own: bool = False,
                 tile_w: int = 26, river_w: int = 20, river_cols: int = 9,
                 river_rows: int = 3, hand_slots: int = 13,
                 meld_slots: int = 12):
        self.rel = int(rel)
        self.own = bool(own)
        self.style = style
        self.tile_w = int(tile_w)
        self.river_w = int(river_w)
        self.river_cols = int(river_cols)
        self.river_rows = int(river_rows)
        self.hand_slots = int(hand_slots)
        self.hand_h = tile_height(self.tile_w)
        self.river_h = tile_height(self.river_w)
        self.river_box_h = river_rows * (self.river_h + 2)
        # a fixed block width (the hand row) keeps every row centred on the
        # same axis: no row can widen the block and shift its neighbours
        self.width = (self.hand_slots * self.tile_w
                      + 2 * (self.hand_slots - 1)
                      + (self.DRAWN_GAP if own else 0))
        self.height = seat_height(self.tile_w, self.river_w, river_rows, own)

        self.wrap = ui.column().classes("items-center gap-1").style(
            f"height:{self.height}px;width:{self.width}px;"
            "justify-content:flex-start")
        with self.wrap:
            self.title = ui.label("").classes("text-xs text-grey-3").style(
                f"height:{self.TITLE_H}px;line-height:{self.TITLE_H}px;"
                f"max-width:{self.width}px;overflow:hidden;"
                "text-overflow:ellipsis;white-space:nowrap")
            self.hand = TileStrip(self.hand_slots, width=self.tile_w,
                                  style=style,
                                  classes="gap-[2px] items-end flex-nowrap",
                                  height=self.hand_h,
                                  reserve=self.hand_slots,
                                  drawn_slot=own)
            self.risk = (RiskStrip(self.hand_slots, width=self.tile_w,
                                  drawn_gap=self.DRAWN_GAP,
                                  reserve=self.hand_slots) if own else None)
            self.melds = TileStrip(meld_slots, width=self.tile_w,
                                   style=style,
                                   classes="gap-[2px] items-end flex-nowrap",
                                   height=self.hand_h)
            self.river = TileStrip(river_cols * river_rows, width=self.river_w,
                                   style=style, height=self.river_box_h,
                                   align="flex-start",
                                   grid=(river_cols, 2, 2))


    def set_style(self, style: str) -> None:
        self.style = style
        for strip in (self.hand, self.melds, self.river):
            strip.set_style(style)

    def render(self, *, wind: str, score, riichi: bool,
               tiles=None, backs: int = 0, drawn=None, melds=(),
               river=(), dim=(), danger=None, drawn_danger=None,
               player_name: str | None = None) -> None:
        name = "you" if self.rel == 0 else REL_NAMES[self.rel]
        bits = ([str(player_name)] if player_name else []) + [
            wind, name, f"{int(score):,}" if score is not None else "–"]
        txt = "  ·  ".join(bits)
        if riichi:
            txt += "   RIICHI"
        self.title.set_text(txt)
        self.title.classes(
            replace="text-xs text-amber-300 font-medium" if riichi
            else "text-xs text-grey-3")
        if tiles is None:
            self.hand.render([], backs=backs)
        else:
            self.hand.render(tiles, drawn=drawn, dim=dim)
        self.melds.render(list(melds) if melds else [])
        self.river.render_river(list(river) if river else [])
        if self.risk is not None:
            if danger is None:
                self.risk.hide()
            else:
                self.risk.render(danger, drawn_value=drawn_danger)


class Board:
    """The four-seat table: opponents, own hand, dora and round facts."""

    #: fixed width of the middle column: the round/pot/dora/wall block grows
    #: with the pot, and a *content-sized* middle column used to push the
    #: left/right seats around on nearly every step
    CENTER_W = 240
    GRID_GAP = 6
    OPP_TILE_W, OPP_RIVER_W = 26, 20
    OWN_TILE_W, OWN_RIVER_W = 44, 28
    DORA_TILE_W = 26

    def __init__(self, style: str = DEFAULT_STYLE):
        self.style = style
        top_h = seat_height(self.OPP_TILE_W, self.OPP_RIVER_W, 3, False)
        own_h = seat_height(self.OWN_TILE_W, self.OWN_RIVER_W, 3, True)
        # fixed grid rows and a fixed middle column: the board is a
        # constant-size card, so navigation never moves anything
        grid = ui.element("div").style(
            f"display:grid;width:100%;gap:{self.GRID_GAP}px;align-items:center;"
            "justify-items:center;"
            "grid-template-areas:'top top top' 'left center right' "
            "'bottom bottom bottom';"
            f"grid-template-columns:1fr {self.CENTER_W}px 1fr;"
            f"grid-template-rows:{top_h}px {top_h}px {own_h}px")
        with grid:
            # the blocks must be *created inside* the grid: NiceGUI attaches an
            # element to its creation context, so a block built earlier would
            # not be a grid item at all
            self.top = self._cell(SeatBlock(2, style=style,
                                            tile_w=self.OPP_TILE_W,
                                            river_w=self.OPP_RIVER_W), "top")
            self.left = self._cell(SeatBlock(3, style=style,
                                             tile_w=self.OPP_TILE_W,
                                             river_w=self.OPP_RIVER_W), "left")
            self.right = self._cell(SeatBlock(1, style=style,
                                              tile_w=self.OPP_TILE_W,
                                              river_w=self.OPP_RIVER_W), "right")
            self.own = self._cell(SeatBlock(0, style=style, own=True,
                                            tile_w=self.OWN_TILE_W,
                                            river_w=self.OWN_RIVER_W,
                                            river_rows=3, hand_slots=14),
                                  "bottom")
            self.center = ui.column().classes("items-center gap-1").style(
                f"grid-area:center;width:{self.CENTER_W}px")
            with self.center:
                self.round_label = ui.label("").classes(
                    "text-sm font-semibold text-grey-2").style(
                    "white-space:nowrap")
                self.sub_label = ui.label("").classes(
                    "text-[11px] text-grey-5").style("white-space:nowrap")
                with ui.row().classes("items-center gap-1"):
                    # the tiles below are the *indicators* (the wall slots that
                    # are revealed); the dora itself is the next tile of the
                    # suit.  Labelling them "dora" made reviewers think the
                    # indicator tile was the dora.
                    ui.label("dora indicator").classes("text-[11px] text-grey-5")
                    self.dora = TileStrip(5, width=self.DORA_TILE_W, style=style,
                                          classes="gap-[2px] flex-nowrap")
                self.wall_label = ui.label("").classes(
                    "text-[11px] text-grey-5").style("white-space:nowrap")
        # natural board size: published as CSS variables so the fit script can
        # scale the board up on a large window and down on a small one
        self.height = top_h * 2 + own_h + 2 * self.GRID_GAP
        self.width = max(self.own.width,
                         self.left.width + self.right.width
                         + self.CENTER_W + 2 * self.GRID_GAP)

    def fit_style(self) -> str:
        """Inline style publishing the natural board size to the fit script."""
        return f"--board-w:{self.width}px;--board-h:{self.height}px"

    def set_style(self, style: str) -> None:
        self.style = style
        for block in (self.top, self.left, self.right, self.own):
            block.set_style(style)
        self.dora.set_style(style)

    @staticmethod
    def _cell(block: SeatBlock, area: str) -> SeatBlock:
        block.wrap.style(replace=f"grid-area:{area};height:{block.height}px;"
                                 f"width:{block.width}px;"
                                 "justify-content:flex-start")
        return block



    def render(self, facts: dict, header: dict, *, reveal=None,
               loss_any=None, names=None) -> None:
        """Render one step.  ``reveal`` optionally supplies the true hands.

        The board is laid out **observer-relative** (you at the bottom), while
        ``step_facts`` keeps winds/rivers/melds/sizes/riichi in *absolute* seat
        order.  ``seat_for(rel, observer)`` is the only conversion, so the
        block labelled "toimen" always shows the player across from you -- the
        earlier code passed the relative index straight into the absolute
        arrays, which mislabelled every seat as soon as ``observer != 0``.

        ``names`` is the log's four player names in absolute seat order; when
        given, each seat title carries the name before the wind
        (``Aさん · East · toimen · 18,800``).
        """
        observer = int(facts.get("observer", 0))
        seat_names = list(names) if names else []

        def _pname(seat: int) -> str | None:
            return (seat_name(seat_names[seat])
                    if 0 <= int(seat) < len(seat_names) else None)

        def _k(t):
            return t if t < 34 else {34: 4, 35: 13, 36: 22}[t]

        own = [int(t) for t in facts.get("own") or []]
        drawn = facts.get("drawn")
        display = list(own)
        if drawn is not None and int(drawn) in display:
            display.remove(int(drawn))      # the drawn tile is shown apart
        danger_vals = None
        drawn_danger = None
        if loss_any is not None and own:
            def _loss(t):
                try:
                    v = loss_any[_k(t)]
                except (IndexError, KeyError, TypeError):
                    return None
                return None if v is None else float(v)

            danger_vals = [_loss(t) for t in display]
            if drawn is not None:
                drawn_danger = _loss(int(drawn))

        for rel, block in ((2, self.top), (3, self.left), (1, self.right)):
            seat = seat_for(rel, observer)
            kw = dict(
                wind=facts["winds"][seat],
                score=header["scores_rel"][rel] if header else None,
                riichi=bool(facts["riichi_accepted"][seat]
                            or facts["riichi_declared"][seat]),
                melds=[t for m in facts["melds"][seat] for t in m["tiles"]],
                river=facts["rivers"][seat],
                player_name=_pname(seat),
            )
            if reveal is not None:
                hand = [k for k, n in enumerate(reveal["hands"][seat])
                        for _ in range(int(n))]
                block.render(tiles=hand, **kw)
            else:
                block.render(backs=int(facts["sizes"][seat]), **kw)

        self.own.render(
            wind=facts["winds"][observer],
            score=header["scores_rel"][0] if header else None,
            riichi=bool(facts["riichi_accepted"][observer]
                        or facts["riichi_declared"][observer]),
            tiles=display, drawn=drawn,
            melds=[t for m in facts["melds"][observer] for t in m["tiles"]],
            river=facts["rivers"][observer],
            danger=danger_vals, drawn_danger=drawn_danger,
            player_name=_pname(observer),
        )
        if header:
            self.round_label.set_text(
                f"{header['label']}  ·  {header['honba']} honba")
            pot = (f"{header['kyotaku'] * 1000:,} in the pot"
                   if header["kyotaku"] else "")
            self.sub_label.set_text(pot)
            self.sub_label.set_visibility(bool(pot))
        self.dora.render(facts["dora"])
        self.wall_label.set_text(
            f"wall {max(0, 70 - facts['live_draws'])} tiles left")

