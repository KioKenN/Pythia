"""Focused-seat performance report.

A full-screen NiceGUI dialog that shows the focused seat's decision scores for
the game, one clickable tab per standalone lane:

* **discard** (default): tile decision score (EV regret, top-1, tier mix,
  per-round table);
* **declaration**: dama / riichi / break-tenpai branch action score from the
  same EV block, with the action mix and hit rate;
* **call**: claim/kan action EV score; priced on demand by the session (the
  tab never prices anything itself);
* **safety**: the defence decision fields (opponent-riichi trigger, excess
  deal-now pp, defence score, safest/genbutsu choices) plus the state safety
  score block (per-opponent survival probability).

It is a pure view: the session computes the data and calls ``render_state``
whenever a round or claim pricing finishes.  Only the active tab is rebuilt
and every lane is standalone (never summed).
"""

from __future__ import annotations

from nicegui import ui

from .scoring import TIER_NAMES

__all__ = ["PerformanceReport"]

_TABS = (("discard", "discard"), ("declaration", "declaration"),
         ("call", "call"), ("safety", "safety"))
_SCORE_W = "w-[70px] text-right tabular-nums"
_NUM_W = "w-[64px] text-right tabular-nums"
_ROUND_MIN_W = "min-w-[620px]"


def _fmt_score(x) -> str:
    if x is None:
        return "–"
    try:
        return f"{float(x):.1f}"
    except (TypeError, ValueError):
        return "–"


def _fmt_money(x) -> str:
    if x is None:
        return "–"
    try:
        return f"{float(x):+,.0f}"
    except (TypeError, ValueError):
        return "–"


def _fmt_pct(x, digits: int = 1) -> str:
    if x is None:
        return "–"
    try:
        return f"{100.0 * float(x):.{digits}f} %"
    except (TypeError, ValueError):
        return "–"


def _fmt_pp(x, digits: int = 2) -> str:
    if x is None:
        return "–"
    try:
        return f"{float(x):.{digits}f} pp"
    except (TypeError, ValueError):
        return "–"


def _round_status_label(status: str) -> str:
    return {"pending": "pending", "computing": "analysing…",
            "ready": "done", "unavailable": "unavailable",
            "skipped": "no steps", "empty": "no decisions",
            "pricing": "pricing claims…", "partial": "awaiting pricing",
            "off": "analysis off"}.get(str(status or ""),
                                       str(status or "–"))


def _objective_label(objective) -> str:
    return "E[uma]" if str(objective or "") in ("placement", "blend") \
        else "points"


def _placement_regret_line(s: dict) -> str:
    if s.get("uma_regret_total") is None:
        return ""
    return (f"placement regret (E[uma], 1 = 1000 pts) total "
            f"{_fmt_score(s.get('uma_regret_total'))}  ·  mean "
            f"{_fmt_score(s.get('uma_regret_mean'))}")


def _row_decisions(row: dict, lane: str = "discard") -> str:
    s = ((row.get("summaries") or {}).get(lane)
         if lane != "discard" else row.get("summary")) or {}
    n = int(s.get("n") or 0)
    if not n:
        return "–"
    if lane == "safety":
        return (f"{int(s.get('n_triggered') or 0)} triggered / "
                f"{int(s.get('n_states') or 0)} states")
    scored = int(s.get("n_scored") or 0)
    flat = int(s.get("n_flat") or 0)
    return f"{n} ({scored} scored, {flat} flat)"


def _row_blunders(row: dict, lane: str = "discard") -> str:
    s = ((row.get("summaries") or {}).get(lane)
         if lane != "discard" else row.get("summary")) or {}
    if not int(s.get("n") or 0):
        return "–"
    flags = int(s.get("flagged_n") or 0)
    if lane == "safety":
        return f"flagged {flags}"
    tier = int((s.get("tier_counts") or {}).get("blunder") or 0)
    return f"tier {tier} · flagged {flags}"


def _lane_summary(state: dict, lane: str) -> dict:
    return (((state.get("lanes") or {}).get(lane) or {}).get("summary")
            or {})


def _row_status(row: dict, lane: str) -> str:
    statuses = row.get("statuses")
    if isinstance(statuses, dict) and lane in statuses:
        return str(statuses.get(lane) or "")
    if lane == "discard":
        return str(row.get("status") or "")
    return str(row.get("status") or "")


def _row_summary(row: dict, lane: str) -> dict:
    if lane == "discard":
        return row.get("summary") or {}
    s = (row.get("summaries") or {}).get(lane)
    if isinstance(s, dict):
        return s
    return {}

def _overall_cards(summary: dict) -> list[dict]:
    s = summary or {}
    return [
        {"label": "discard score", "value": _fmt_score(s.get("score_mean")),
         "sub": "mean of scored decisions (0–100)"},
        {"label": "decisions",
         "value": f"{int(s.get('n_scored') or 0)}/{int(s.get('n') or 0)}",
         "sub": f"scored · flat {int(s.get('n_flat') or 0)}"},
        {"label": "EV regret", "value": _fmt_money(s.get("regret_mean")),
         "sub": "mean round points difference (points rounds)"},
        {"label": "top-1", "value": _fmt_pct(s.get("top1"), 1),
         "sub": "actual = served order #1"},
        {"label": "bottom quartile",
         "value": _fmt_pct(s.get("bottom_q"), 1),
         "sub": "rank in bottom 25 % (≥3 candidates)"},
        {"label": "blunder tier",
         "value": _fmt_pct((s.get("tier_share") or {}).get("blunder"), 1),
         "sub": f"flagged {int(s.get('flagged_n') or 0)}"},
    ]


def _declaration_cards(s: dict) -> list[dict]:
    s = s or {}
    return [
        {"label": "declaration score",
         "value": _fmt_score(s.get("score_mean")),
         "sub": "branch action score (0–100)"},
        {"label": "decisions",
         "value": f"{int(s.get('n_scored') or 0)}/{int(s.get('n') or 0)}",
         "sub": f"scored · flat {int(s.get('n_flat') or 0)}"},
        {"label": "EV regret", "value": _fmt_money(s.get("regret_mean")),
         "sub": "mean round points difference (points rounds)"},
        {"label": "action hit", "value": _fmt_pct(s.get("hit"), 1),
         "sub": f"actual = tool action ({int(s.get('hit_n') or 0)} scored)"},
        {"label": "blunder tier",
         "value": _fmt_pct((s.get("tier_share") or {}).get("blunder"), 1),
         "sub": f"flagged {int(s.get('flagged_n') or 0)}"},
    ]


def _call_cards(s: dict) -> list[dict]:
    s = s or {}
    return [
        {"label": "call score", "value": _fmt_score(s.get("score_mean")),
         "sub": "action EV score (0–100)"},
        {"label": "decisions",
         "value": f"{int(s.get('n_scored') or 0)}/{int(s.get('n') or 0)}",
         "sub": f"scored · flat {int(s.get('n_flat') or 0)}"},
        {"label": "EV regret", "value": _fmt_money(s.get("regret_mean")),
         "sub": "mean round points difference (points rounds)"},
        {"label": "action hit", "value": _fmt_pct(s.get("hit"), 1),
         "sub": f"actual = tool action ({int(s.get('hit_n') or 0)} scored)"},
        {"label": "binary share", "value": _fmt_pct(s.get("binary_share"), 1),
         "sub": "pass vs one claim/kan (2 distinct EVs)"},
        {"label": "blunder tier",
         "value": _fmt_pct((s.get("tier_share") or {}).get("blunder"), 1),
         "sub": f"flagged {int(s.get('flagged_n') or 0)}"},
    ]


def _safety_cards(s: dict) -> list[dict]:
    s = s or {}
    return [
        {"label": "defence decisions",
         "value": f"{int(s.get('n_triggered') or 0)}",
         "sub": f"opponent-riichi trigger · {int(s.get('n_states') or 0)} "
                f"own-discard states"},
        {"label": "defence score",
         "value": _fmt_score(s.get("defense_score_mean")),
         "sub": "100 × p_safest / p_human (triggered)"},
        {"label": "excess risk", "value": _fmt_pp(s.get("excess_pp_mean"), 2),
         "sub": f"median {_fmt_pp(s.get('excess_pp_median'), 2)} · p90 "
                f"{_fmt_pp(s.get('excess_pp_p90'), 2)}"},
        {"label": "chosen safest",
         "value": _fmt_pct(s.get("chosen_safest"), 1),
         "sub": f"genbutsu available {_fmt_pct(s.get('genbutsu_available'), 1)}"
                f" · safe-all {_fmt_pct(s.get('human_safe_all'), 1)}"},
        {"label": "safety score (state)",
         "value": _fmt_score(s.get("state_score_worst")),
         "sub": f"worst-opponent mean · p(deal) "
                f"{_fmt_pct(s.get('p_deal_in_worst'), 1)}"},
        {"label": "mean p(deal now)",
         "value": _fmt_pct(s.get("p_now_mean"), 2),
         "sub": ("safest " + _fmt_pct(s.get("p_now_safest_mean"), 2)
                 if s.get("p_now_safest_mean") is not None else "safest –")},
        {"label": "excess ≥ 5 pp",
         "value": _fmt_pct(s.get("flagged_share"), 1),
         "sub": f"{int(s.get('flagged_n') or 0)} defence decisions"},
    ]


def _tier_line(s: dict) -> str:
    tier = (s or {}).get("tier_counts") or {}
    share = (s or {}).get("tier_share") or {}
    return "tiers: " + "  ·  ".join(
        f"{k} {int(tier.get(k) or 0)} ({_fmt_pct(share.get(k), 1)})"
        for k in TIER_NAMES)


def _mix_line(s: dict, label: str = "actions") -> str:
    counts = (s or {}).get("action_counts") or {}
    share = (s or {}).get("action_share") or {}
    if not counts:
        return ""
    return label + ": " + "  ·  ".join(
        f"{k} {int(v)} ({_fmt_pct(share.get(k), 1)})"
        for k, v in sorted(counts.items()))


def _render_cards(cards: list[dict]) -> None:
    with ui.element("div").classes(
            "grid w-full gap-2 grid-cols-2 sm:grid-cols-3 lg:grid-cols-4"):
        for c in cards:
            with ui.card().classes("bg-grey-9 text-grey-1 gap-0 p-3 w-full"):
                ui.label(c["label"]).classes(
                    "text-[10px] tracking-widest text-grey-4 font-semibold")
                ui.label(c["value"]).classes(
                    "text-xl font-semibold text-grey-1")
                ui.label(str(c.get("sub") or "–")).classes(
                    "text-[10px] text-grey-5")


def _empty_lane(text: str, sub: str) -> None:
    with ui.card().classes("w-full bg-grey-9 text-grey-1 gap-1 p-3"):
        ui.label(text).classes("text-sm text-grey-3")
        ui.label(sub).classes("text-[10px] text-grey-5")


def _brief_actions(s: dict) -> str:
    counts = (s or {}).get("action_counts") or {}
    if not counts:
        return "–"
    return " · ".join(f"{k} {int(v)}" for k, v in sorted(counts.items()))


class PerformanceReport:
    """The full-screen performance report dialog (four standalone lanes)."""

    def __init__(self, *, on_goto=None, on_tab=None):
        self.on_goto = on_goto
        self.on_tab = on_tab
        self.state: dict | None = None
        self.active_tab = "discard"
        self.tab_buttons: dict = {}
        self.dialog = ui.dialog().props("maximized")
        with self.dialog:
            with ui.card().classes(
                    "w-full h-full bg-grey-10 text-grey-1 gap-3 p-4").style(
                        "max-width:none;max-height:none;border-radius:0;"
                        "overflow:auto").mark("performance-report"):
                with ui.row().classes(
                        "w-full items-center gap-2 flex-nowrap"):
                    ui.label("performance report").classes(
                        "text-xl font-semibold text-grey-2")
                    self.context = ui.label("").classes(
                        "text-xs text-grey-4")
                    ui.space()
                    self.progress = ui.label("").classes(
                        "text-[11px] text-amber-300")
                    ui.button("close", icon="close",
                              on_click=self.dialog.close).props(
                        "flat dense no-caps").mark("report-close")
                with ui.row().classes(
                        "w-full items-center gap-1 flex-wrap").mark(
                            "report-tabs"):
                    for key, label in _TABS:
                        # color=None: otherwise Quasar's text-primary
                        # (!important) overrides the active amber inline color
                        b = ui.button(
                            label, color=None,
                            on_click=lambda e, k=key: self.select_tab(k))
                        b.props("flat dense no-caps").mark(
                            f"report-tab-{key}")
                        self.tab_buttons[key] = b
                ui.separator().classes("w-full")
                self.body = ui.column().classes("w-full gap-2").mark(
                    "report-body")
                self.note = ui.label("").classes(
                    "text-[10px] text-grey-6 leading-snug")
        self._style_tabs()
        self.render_state({
            "game_label": "", "seat_label": "", "rounds": [],
            "overall": {}, "lanes": {}, "progress": {}, "note": "",
        })

    # ------------------------------------------------------------------ #
    def open(self) -> None:
        self.dialog.open()

    def close(self) -> None:
        self.dialog.close()

    def select_tab(self, key: str) -> None:
        if key not in self.tab_buttons:
            return
        self.active_tab = key
        self._style_tabs()
        self._render_active()
        if self.on_tab is not None:
            self.on_tab(key)

    def _style_tabs(self) -> None:
        for key, b in self.tab_buttons.items():
            active = key == self.active_tab
            b.style(f"color:{'#fbbf24' if active else '#9ca3af'};"
                    f"font-weight:{'600' if active else '400'};")

    def render_state(self, state: dict) -> None:
        """Refresh the whole report body from one session state snapshot."""
        self.state = dict(state or {})
        s = self.state
        game = str(s.get("game_label") or "game")
        seat = str(s.get("seat_label") or "")
        obs = s.get("observer")
        bits = ["focused seat: " + seat if seat else "focused seat"]
        if obs is not None:
            bits.append(f"seat index {int(obs)}")
        bits.append(f"game: {game}")
        if s.get("force_final"):
            bits.append("forced final round")
        self.context.set_text("  ·  ".join(b for b in bits if b))
        pr = s.get("progress") or {}
        if s.get("analysing"):
            cur = pr.get("current_label")
            done = int(pr.get("done") or 0)
            total = int(pr.get("total") or 0)
            shown = done + 1 if total and done < total else done
            txt = f"analysing round {shown}/{total}"
            if cur:
                txt += f" ({cur})"
            self.progress.set_text(txt)
        elif s.get("pricing_claims"):
            cp = s.get("claim_progress") or {}
            self.progress.set_text(
                f"pricing claims {int(cp.get('done') or 0)}/"
                f"{int(cp.get('total') or 0)}")
        else:
            self.progress.set_text("")
        if self.active_tab not in self.tab_buttons:
            self.active_tab = "discard"
        self._style_tabs()
        self._render_active()
        self.note.set_text(str(s.get("note") or ""))


    # ------------------------------------------------------------------ #
    def _render_active(self) -> None:
        self.body.clear()
        with self.body:
            if self.active_tab == "declaration":
                self._render_declaration()
            elif self.active_tab == "call":
                self._render_call()
            elif self.active_tab == "safety":
                self._render_safety()
            else:
                self._render_discard()
            lane_note = (self.state or {}).get("lane_notes") or {}
            txt = lane_note.get(self.active_tab)
            if txt:
                ui.label(str(txt)).classes(
                    "text-[10px] text-grey-6 leading-snug")

    def _render_discard(self) -> None:
        ui.label("OVERALL").classes(
            "text-[11px] tracking-widest text-grey-4 font-semibold")
        s = _lane_summary(self.state or {}, "discard") or (
            (self.state or {}).get("overall") or {})
        if not int(s.get("n") or 0):
            _empty_lane(
                "no scored discard decisions yet",
                "Open a round with analysis on, or let the report finish "
                "pricing the game's decisions.")
        else:
            _render_cards(_overall_cards(s))
            ui.label(_tier_line(s)).classes("text-[11px] text-grey-4")
            ui.label(
                f"EV regret total {_fmt_money(s.get('regret_total'))} "
                f"round points  ·  mean {_fmt_money(s.get('regret_mean'))} "
                f"(scored decisions)").classes("text-[10px] text-grey-5")
            pl = _placement_regret_line(s)
            if pl:
                ui.label(pl).classes("text-[10px] text-grey-5")
        self._render_round_table("discard")

    def _render_declaration(self) -> None:
        ui.label("OVERALL").classes(
            "text-[11px] tracking-widest text-grey-4 font-semibold")
        s = _lane_summary(self.state or {}, "declaration")
        if not int(s.get("n") or 0):
            _empty_lane(
                "no scored declaration decisions yet",
                "Declaration covers closed tenpai hands: dama / riichi / "
                "break-tenpai branch EV, from the same EV pass.")
        else:
            _render_cards(_declaration_cards(s))
            ui.label(_tier_line(s)).classes("text-[11px] text-grey-4")
            ui.label(_mix_line(s, "actions") or "actions: –").classes(
                "text-[11px] text-grey-4")
            ui.label(
                f"EV regret total {_fmt_money(s.get('regret_total'))} "
                f"round points  ·  action hit {_fmt_pct(s.get('hit'), 1)}"
            ).classes("text-[10px] text-grey-5")
            pl = _placement_regret_line(s)
            if pl:
                ui.label(pl).classes("text-[10px] text-grey-5")
        self._render_round_table("declaration")

    def _render_call(self) -> None:
        ui.label("OVERALL").classes(
            "text-[11px] tracking-widest text-grey-4 font-semibold")
        lane = ((self.state or {}).get("lanes") or {}).get("call") or {}
        s = lane.get("summary") or {}
        if not int(s.get("n") or 0):
            if int(lane.get("total_windows") or 0):
                _empty_lane(
                    "claim windows not priced yet",
                    "Switch to this tab with analysis on to price the game's "
                    "claim/kan windows in the background.")
            else:
                _empty_lane(
                    "no priced call decisions yet",
                    "Claim/kan action EV loss is priced on demand; the tab "
                    "shows progress while the claim worker runs.")
        else:
            _render_cards(_call_cards(s))
            ui.label(_tier_line(s)).classes("text-[11px] text-grey-4")
            ui.label(_mix_line(s, "actual") or "actual: –").classes(
                "text-[11px] text-grey-4")
            ui.label(
                f"EV regret total {_fmt_money(s.get('regret_total'))} "
                f"round points  ·  action hit {_fmt_pct(s.get('hit'), 1)}"
            ).classes("text-[10px] text-grey-5")
            pl = _placement_regret_line(s)
            if pl:
                ui.label(pl).classes("text-[10px] text-grey-5")
        self._render_round_table("call")

    def _render_safety(self) -> None:
        ui.label("OVERALL").classes(
            "text-[11px] tracking-widest text-grey-4 font-semibold")
        s = _lane_summary(self.state or {}, "safety")
        if not int(s.get("n") or 0):
            _empty_lane(
                "no safety states yet",
                "Safety covers every own-discard state (per-opponent survival "
                "score) and the opponent-riichi defence decisions.")
        else:
            _render_cards(_safety_cards(s))
            thr = s.get("excess_threshold_share") or {}
            if thr:
                ui.label(
                    "excess deal-now thresholds: " + "  ·  ".join(
                        f"≥{k} pp {_fmt_pct(thr.get(k), 1)}"
                        for k in ("1", "2", "5", "10", "20") if k in thr)
                ).classes("text-[10px] text-grey-5")
            ui.label(
                f"state safety: n={int(s.get('n_states') or 0)}  ·  "
                f"mean worst-opp p(deal) "
                f"{_fmt_pct(s.get('p_deal_in_worst'), 1)}  ·  worst-opp "
                f"score {_fmt_score(s.get('state_score_worst'))}  ·  "
                f"triggered {int(s.get('n_triggered') or 0)}"
            ).classes("text-[10px] text-grey-5")
        self._render_round_table("safety")


    # ------------------------------------------------------------------ #
    def _round_columns(self, lane: str) -> list:
        """Column specs: (label, class, value_fn(row, index, summary))."""
        cols = [
            ("#", "w-[24px] text-[11px] text-grey-4",
             lambda r, i, s: str(i + 1)),
            ("round", "w-[66px] text-[11px] font-medium text-grey-2",
             lambda r, i, s: str(r.get("label") or "?")),
            ("honba", "w-[42px] text-right text-[11px] text-grey-3",
             lambda r, i, s: str(int(r.get("honba") or 0))),
            ("status", "w-[112px] text-[10px] text-grey-4",
             lambda r, i, s: _round_status_label(_row_status(r, lane))),
            ("obj", "w-[52px] text-[10px] text-grey-4",
             lambda r, i, s: _objective_label(r.get("objective"))),
            ("decisions", "w-[144px] text-[10px] text-grey-3",
             lambda r, i, s: _row_decisions(r, lane)),
        ]
        score = ("score", _SCORE_W + " text-[11px] text-grey-1",
                 lambda r, i, s: _fmt_score(s.get("score_mean")))
        regret = ("EV regret", _NUM_W + " text-[10px] text-grey-3",
                  lambda r, i, s: _fmt_money(s.get("regret_mean")))
        top1 = ("top-1", _NUM_W + " text-[10px] text-grey-3",
                lambda r, i, s: _fmt_pct(s.get("top1"), 0))
        hit = ("hit", _NUM_W + " text-[10px] text-grey-3",
               lambda r, i, s: _fmt_pct(s.get("hit"), 0))
        bl = ("blunders", "w-[124px] text-[10px] text-grey-4",
              lambda r, i, s: _row_blunders(r, lane))
        if lane == "discard":
            return cols + [score, regret, top1, bl]
        if lane == "declaration":
            return cols + [
                score, regret, hit,
                ("actions", "w-[210px] text-[10px] text-grey-3",
                 lambda r, i, s: _brief_actions(s)),
                bl]
        if lane == "call":
            return cols + [
                score, regret, hit,
                ("binary", _NUM_W + " text-[10px] text-grey-3",
                 lambda r, i, s: _fmt_pct(s.get("binary_share"), 0)),
                bl]
        return cols + [
            ("excess", _NUM_W + " text-right text-[10px] text-grey-3",
             lambda r, i, s: _fmt_pp(s.get("excess_pp_mean"), 2)),
            ("score", _SCORE_W + " text-[11px] text-grey-1",
             lambda r, i, s: _fmt_score(s.get("defense_score_mean"))),
            ("safest", _NUM_W + " text-[10px] text-grey-3",
             lambda r, i, s: _fmt_pct(s.get("chosen_safest"), 0)),
            ("genbutsu", _NUM_W + " text-[10px] text-grey-3",
             lambda r, i, s: _fmt_pct(s.get("genbutsu_available"), 0)),
            ("p(deal)", _NUM_W + " text-[10px] text-grey-3",
             lambda r, i, s: _fmt_pct(s.get("p_deal_in_worst"), 1)),
            bl]

    def _render_round_table(self, lane: str) -> None:
        ui.label("PER ROUND").classes(
            "text-[11px] tracking-widest text-grey-4 font-semibold")
        rows = (self.state or {}).get("rounds") or []
        if not rows:
            ui.label("no rounds in this game").classes(
                "text-[11px] text-grey-5")
            return
        cols = self._round_columns(lane)
        with ui.element("div").classes("w-full overflow-x-auto"):
            with ui.column().classes("w-full gap-0 " + _ROUND_MIN_W):
                with ui.row().classes(
                        "w-full items-center gap-2 px-1 text-[10px] "
                        "text-grey-5 flex-nowrap"):
                    for label, cls, _fn in cols:
                        ui.label(label).classes(
                            cls.split("text-")[0] + "text-[10px]")
                for i, row in enumerate(rows):
                    s = _row_summary(row, lane)
                    status = _row_status(row, lane)
                    key = row.get("round_pos", i)
                    with ui.row().classes(
                            "row w-full items-center gap-2 px-1 py-[2px] "
                            "rounded cursor-pointer hover:bg-grey-9 "
                            "flex-nowrap") as r:
                        if (self.on_goto is not None
                                and status in ("ready", "empty", "partial")):
                            r.on("click",
                                 lambda e, k=key: self.on_goto(int(k)))
                        for _label, cls, fn in cols:
                            ui.label(fn(row, i, s)).classes(cls)

