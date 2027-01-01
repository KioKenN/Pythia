"""The right-hand decision panel (the hero panel of the review UI).

It answers the question players actually ask -- *did I discard the best tile,
and where does it rank?* -- at a glance, and keeps everything else behind
collapsed sections:

* the **ranking** (EV per candidate, win %, deal-in %, value, live tiles),
  with the human's actual discard marked and its rank/regret printed;
* a **trade-off** block for the selected tile (value vs speed vs safety);
* a compact **threat strip** per opponent (tenpai, waits, E[pay]);
* collapsed **advanced** tables (belief matrix, concepts, payment, reveal).

Every number carries its layer: facts/rules are labelled, beliefs are the
model's.  The panel never invents a value: missing data renders as "–".
"""

from __future__ import annotations

from nicegui import ui

from .claims import same_claim
from .scoring import match_actual_row
from .tiles import DEFAULT_STYLE, tile_label, tile_long_label, tile_url
from .views import Meter, REL_NAMES, money, pct, tag, tile_img

__all__ = ["DecisionPanel", "speed_text", "speed_cell", "safety_line",
           "candidate_value", "exact_value"]

#: every column is ``shrink-0``: the panel is a flex row, and without it the
#: cells shrink by different amounts whenever a row's trailing badge group
#: gains the ``you`` label -- which made the columns drift between rows
_RANK_W = "w-5 text-right shrink-0"
_NUM_W = "w-[46px] text-right tabular-nums shrink-0"
_NUM_W2 = "w-[54px] text-right tabular-nums shrink-0"
_NUM_DEAL_W = "w-[72px] text-right tabular-nums shrink-0"
_EV_W = "w-[54px] text-right tabular-nums shrink-0"
_SPEED_W = "w-[84px] text-right tabular-nums shrink-0 whitespace-pre"
_NAME_W = "w-[26px] shrink-0"
_ACT_W = "w-[34px] shrink-0"
#: fixed slot for the star / you / safe / warn badges
_BADGES_W = 58


def speed_text(row: dict) -> str:
    """Shanten + ukeire label of one discard candidate (M36).

    A bare ukeire count was confusing when two candidates led to different
    shanten (``23 tiles`` can be worse than ``14 tiles``); the cell now states
    both, e.g. ``tenpai · 8`` or ``2-sh · 23``.
    """
    sh = row.get("shanten")
    if sh is None:
        if row.get("tenpai"):
            sh_label = "tenpai"
        elif row.get("shape") and str(row.get("shape")) != "unknown":
            return str(row.get("shape"))[:9]
        else:
            return "–"
    else:
        try:
            s = int(sh)
        except (TypeError, ValueError):
            s = None
        if s is None:
            sh_label = "–"
        else:
            sh_label = "tenpai" if s <= 0 else f"{s}-sh"
    uk = row.get("ukeire")
    try:
        u = int(uk) if uk is not None else None
    except (TypeError, ValueError):
        u = None
    if u is not None:
        return f"{sh_label} · {u}"
    return sh_label


def speed_cell(row: dict) -> str:
    """``speed_text`` padded for the fixed-width table cell.

    ``2-sh · 23`` and ``tenpai · 8`` are right-aligned into one 11-character
    field (the cell renders with ``white-space: pre``), so the ``·`` and the
    numbers line up across every discard row.
    """
    txt = speed_text(row)
    if " · " not in txt:
        return txt
    sh, uk = txt.split(" · ", 1)
    return f"{sh:>6} · {uk:>2}"
#: fixed bar track: every row draws its EV bar on the same axis, which is what
#: keeps the table symmetric (the bar used to be a percentage of a growing
#: column, so no two rows shared a reference)
_BAR_W = 64


def _tile_img(tile: int, style: str, width: int = 22) -> ui.image:
    return tile_img(tile_url(tile, style), width, style).style("flex:0 0 auto")


def _ron_blocked(row: dict) -> bool:
    """True when the candidate is tenpai but its ron is illegal (no yaku).

    The exact own-hand value reports ``ron.available = False`` for such a hand:
    only a tsumo (menzen tsumo) or a riichi declaration can win it.  The panel
    must say so, because the EV column otherwise looks like a plain
    "worse than the safe tile" comparison.
    """
    if not row.get("tenpai"):
        return False
    vd = row.get("value_detail") or {}
    ron = vd.get("ron") or {}
    return ron.get("available") is False


def exact_value(row: dict):
    """Exact per-wait value if this discard is tenpai (``value_detail``)."""
    vd = row.get("value_detail") or {}
    ron = vd.get("ron") or {}
    if ron.get("available") and ron.get("mean") is not None:
        return float(ron["mean"])
    tsu = vd.get("tsumo") or {}
    if tsu.get("available") and tsu.get("mean") is not None:
        return float(tsu["mean"])
    return None


def candidate_value(row: dict):
    """Value if this discard completes the hand: exact per wait else projection."""
    v = exact_value(row)
    if v is not None:
        return v
    hv = row.get("hand_value") or {}
    v = hv.get("value_ron")
    return None if v is None else float(v)


def _pct_small(x, digits: int = 2) -> str:
    """Percent that never rounds a non-zero rate down to a bare ``0.00 %``.

    A measured zero (0/n hazard cell, an isotonic block fitted at 0) is *below
    resolution*; printing ``0.00 %`` for a positive probability is what made the
    field reports read "safe" into a cell that simply had no events.
    """
    if x is None:
        return "–"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "–"
    if 0.0 < v < 0.5 * 10.0 ** (-digits) / 100.0:
        return f"<{10.0 ** (-digits):.{digits}f} %"
    return pct(v, digits)


def _reach_note(row: dict) -> str | None:
    """One-line reach provenance for the support row (M16 P3 aware).

    * ``capped`` (the shipped default) keeps the legacy text: the measured/
      implied cap the DP applied, when it is a real cap.
    * ``per_step`` / ``refit`` state the mapping and the *reported* first-reach
      by k1..k3, because the call-assisted mixture only moves that number (the
      EV column is unchanged by it).  A fit without ``call_reach`` says so
      instead of printing a "call mix" label over the DP curve.
    """
    tr = row.get("tenpai_reach") or {}
    fr = row.get("first_reach") or {}
    mode = str(tr.get("mode") or "capped")
    if mode in ("per_step", "refit"):
        served = (fr.get("mixed") if fr.get("served") == "mixed"
                  else fr.get("dp")) or {}
        label = mode + (" + call mix" if fr.get("served") == "mixed" else "")
        vals = "/".join(_pct_small(served.get(f"k{k}"), 1).replace(" %", "%")
                        for k in (1, 2, 3))
        note = f"reach {label}" + (f" · by k1/k2/k3 {vals}" if vals else "")
        if fr and not fr.get("mix_available"):
            note += " · call mix n/a (fit has no call_reach)"
        return note
    if tr.get("scale") is not None and float(tr["scale"]) < 0.999:
        return (f"reach cap ×{float(tr['scale']):.2f}"
                + (f" (measured {pct(tr.get('measured'), 0)} vs DP "
                   f"{pct(tr.get('implied'), 0)})"
                   if tr.get("measured") is not None else ""))
    return None


def safety_line(sz: dict, show_details: bool = False) -> str:
    """The opponents safety line; the raw / next-discard rates are detail."""
    score = sz.get("score_used", sz.get("score"))
    if score is None:
        return "   safety score unavailable"
    safe = int(sz.get("safe_copies") or 0)
    txt = f"   safety {score:.0f} / 100 while folding  ·  safe copies {safe}"
    if show_details:
        txt += (f"  ·  raw {pct(sz.get('p_deal_in_raw'))}"
                f"  ·  next discard {pct(sz.get('p_deal_next'), 2)}")
    return txt


def _live_note(row: dict) -> str | None:
    """M18 live-wall provenance: unseen vs belief-wall one-draw acceptance.

    The normal statistic is ``p_advance``; ``p_advance_live`` replaces the
    denominator/numerator with the belief's hidden-wall composition.  A tenpai
    row also states the live wait count and the win-vs-deal-in race so the
    difference is visible instead of being a hidden switch.
    """
    acc = row.get("acceptance") or {}
    bits = []
    adv = row.get("p_advance")
    advl = row.get("p_advance_live")
    if adv is not None or advl is not None:
        word = "wait" if row.get("tenpai") else "advance"
        bits.append(f"{word} {pct(adv, 1)} unseen vs {pct(advl, 1)} live")
        ratio = (acc.get("ratio") if acc else row.get("live_acceptance_ratio"))
        applied = bool(row.get("live_acceptance_applied"))
        live_bin_on = row.get("live_bin_source") == "live_wall"
        if ratio is not None:
            try:
                bits.append(f"×{float(ratio):.2f}"
                            + ("" if (applied or live_bin_on) else " (arm off)"))
            except (TypeError, ValueError):
                pass
    if row.get("tenpai"):
        if row.get("live_bin_source") == "live_wall":
            try:
                bits.append(f"wait live {float(acc.get('wall') or 0):.1f}"
                            f" · bin {row.get('live_bin')}")
            except (TypeError, ValueError):
                bits.append(f"wait bin {row.get('live_bin')}")
        race = row.get("race") or {}
        if race:
            txt = (f"race win {pct(race.get('p_win'), 1)}"
                   f" vs deal {pct(race.get('p_deal_in'), 1)}")
            if race.get("win_share") is not None:
                txt += f" (share {pct(race.get('win_share'), 1)})"
            bits.append(txt)
    return " · ".join(bits) if bits else None


#: yaku families that die when the hand opens (M27).  ``open_yaku_status``
#: filters them out of the open plan; the panel must never call them "open".
CLOSED_ONLY_FAMILIES = frozenset(("chiitoi", "kokushi", "suuankou", "pinfu",
                                  "iipeikou", "ryanpeikou"))


def _open_yaku_label(oy: dict, *, with_rank: bool = False) -> str:
    """Panel label for an ``open_yaku`` block (M27).

    A closed-only family (chiitoi / kokushi / suuankou / pinfu / iipeikou /
    ryanpeikou) is never an open yaku: opening the hand destroys it.  The
    service layer already filters it out of ``open_yaku_status``; this labels
    the remaining closed alternative instead of printing
    "open yaku plan (chiitoi)".
    """
    fam = str(oy.get("family") or "")
    status = str(oy.get("status") or "")
    alt = oy.get("closed_alternative") or oy.get("closed_only_plan")
    if fam and fam in CLOSED_ONLY_FAMILIES:
        head = f"closed yaku plan ({fam})"
    elif status == "none" and alt:
        head = f"open yaku none (closed {alt})"
    else:
        head = f"open yaku {status}" + (f" ({fam})" if fam else "")
    if with_rank:
        head += f", {oy.get('rank') or '-'}"
    return head


def _split_note(row: dict) -> str | None:
    """M27 Phase 3: is the fine develop split served or floored?

    The E2 field case loaded the fine split but the coarse reach raised both
    cells' ``down`` rate to the same value, so the served transition could not
    tell 10 from 14 ukeire.  The panel states which one happened instead of
    hiding it.
    """
    rs = row.get("resolution") or {}
    if not rs.get("split_fine"):
        return None
    raw, served = rs.get("split_raw"), rs.get("split_served")
    if raw is None or served is None:
        return None
    if rs.get("split_floored"):
        fine_mode = str(rs.get("reach_fine_mode") or "off") not in (
            "", "off", "0", "none")
        source = ("the split's own curve" if fine_mode
                  else "the coarse reach; BELIEF_REACH_FINE=auto serves the "
                       "split")
        return (f"split floored {float(raw):.3f} → {float(served):.3f}"
                f" ({source})")
    return f"split served {float(raw):.3f} → {float(served):.3f}"


def _yakuhai_unit_note(row: dict) -> str | None:
    """M27 Phase 4 (shipped): name the second live yakuhai unit.

    ``value_factor`` counts **distinct live yakuhai units** (a concealed pair
    plus a melded triplet both count -- ``effective_hand`` adds the meld's
    three tiles), and the second one adds ``BELIEF_SECOND_YAKUHAI_WEIGHT``.
    The S1 field case is exactly this, so the panel says it when the factor
    is carrying the extra weight instead of leaving a bare 1.2 unexplained.

    The count is read from the **top-level** ``yakuhai_units`` /
    ``second_yakuhai`` fields (``interface.bundle._EV_KEYS`` forwards them from
    ``report_own._candidate_row``).  ``row["shape"]`` must **not** be assumed
    to be the shape summary: in the product payload it is the wait-shape
    *label* (``"unknown"`` / ``"ryanmen"`` ...), and reading it broke every
    step change of the app.  A dict under ``shape`` is still accepted for
    legacy callers (the ``wwyd_cases`` row), and anything else is ignored.
    """
    units = row.get("yakuhai_units")
    extra = row.get("second_yakuhai")
    sh = row.get("shape")
    if isinstance(sh, dict):
        if units is None:
            units = sh.get("yakuhai_units")
        if extra is None:
            extra = sh.get("second_yakuhai")
    try:
        units = int(units)
        extra = float(extra)
    except (TypeError, ValueError):
        return None
    if extra <= 0.0 or units < 2:
        return None
    return f"{units} live yakuhai units (value +{extra:.2f})"


def _chiitoi_note(row: dict) -> str | None:
    """M27 final-wait provenance for a chiitoi 1-shanten row.

    States which single would be the last tanki, how visible it is and the
    book win rate the profile gave it, so the panel explains *why* the arm
    keeps ``1p`` instead of a twice-visible simple.
    """
    ct = row.get("chiitoi_tanki") or {}
    if not ct or not ct.get("available"):
        return None
    bits = []
    singles = row.get("chiitoi_tanki_singles") or []
    if singles:
        parts = []
        for s in singles[:4]:
            w = s.get("win")
            parts.append(
                str(tile_label(int(s.get("tile", 0))))
                + f" v{int(s.get('visible') or 0)}"
                + (f" {100.0 * float(w):.0f}%" if w is not None else ""))
        bits.append("final tanki " + " · ".join(parts))
    fw = ct.get("final_wait_win")
    if fw is not None:
        bits.append(f"{ct.get('weighting') or 'weighted'} "
                    f"{100.0 * float(fw):.1f}% vs ref "
                    f"{100.0 * float(ct.get('reference_win') or 0):.1f}%")
    if ct.get("ron_fraction") is not None:
        bits.append(f"ron {100.0 * float(ct['ron_fraction']):.0f}%")
    if ct.get("scale") is not None:
        bits.append(f"×{float(ct['scale']):.2f}")
    if ct.get("applied"):
        bits.append("priced" + (" (win+ron share)"
                                if ct.get("win_arm") else ""))
    else:
        bits.append(f"arm off ({ct.get('flag') or 'off'})")
    return " · ".join(bits)


def _row_classes(is_selected: bool, is_actual: bool) -> str:
    # NOTE: "row" must stay: ``classes(replace=...)`` overwrites the whole
    # class list, and Quasar's ``row`` class is what makes it a flex row
    base = ("row w-full items-center gap-1 px-1 py-[1px] rounded "
            "cursor-pointer hover:bg-grey-9")
    if is_selected:
        base += " bg-blue-10"
    return base


def _row_style(is_actual: bool) -> str:
    """Inline style of a ranking row: nowrap plus the actual-row marker.

    The amber marker used to be ``border-l-2 border-amber-400``, which pushed
    every column of that row 2 px right of its neighbours (the "you" row was
    visibly off).  An inset box-shadow paints the same bar without taking any
    layout width.
    """
    style = "flex-wrap:nowrap;"
    if is_actual:
        style += "box-shadow:inset 2px 0 0 #fbbf24;"
    return style


_RANK_ORD = ("1st", "2nd", "3rd", "4th")
_RANK_COLS = ("#fbbf24", "#60a5fa", "#94a3b8", "#64748b")


def placement_rows(placement: dict | None) -> list:
    """Branch rows for the expected-placement widget (JSON-safe)."""
    br = (placement or {}).get("branches") or {}
    out = []
    for key, label in (("dama", "dama"), ("riichi", "riichi"),
                       ("break", "break tenpai")):
        b = br.get(key) or {}
        p_rank = b.get("p_rank") if b.get("available") else None
        if not p_rank or len(p_rank) != 4:
            continue
        out.append({"key": key, "label": label,
                    "p_rank": [float(x) for x in p_rank],
                    "e_uma": b.get("e_uma"), "ev": b.get("ev"),
                    "source": b.get("source"), "n": b.get("n"),
                    "sources": b.get("sources") or {},
                    "continuation": b.get("continuation")})
    return out


def placement_meta(placement: dict | None, objective=None) -> dict:
    """Header/labels for the expected-placement widget."""
    p = placement or {}
    source = p.get("source")
    if source == "forced":
        tag = "forced what-if"
    elif source == "last_in_game":
        tag = "last round (review-only)"
    elif source == "west":
        tag = "West round"
    elif source == "east4":
        tag = "East-4"
    else:
        tag = "final round"
    active = bool(p.get("active"))
    return {"tag": tag,
            "role": "dealer" if p.get("is_dealer") else "non-dealer",
            "objective": objective or ("placement" if active else "points"),
            "source": source, "forced": bool(p.get("forced")),
            "final_round": bool(p.get("final_round")),
            "active": active, "continuation": p.get("continuation"),
            "reason": p.get("reason")}


def _claim_score(row: dict, objective: str | None):
    if not row or row.get("ev") is None:
        return -1e18
    p = row.get("placement") or {}
    if str(objective) in ("placement", "blend") and p.get("available"):
        s = float(p.get("e_uma") or 0.0)
        if str(objective) == "blend":
            s += float(row["ev"]) / 1000.0
        return s
    return float(row["ev"])


def _claim_sorted(rows, objective: str | None) -> list:
    return sorted([r for r in (rows or []) if r.get("ev") is not None],
                  key=lambda r: _claim_score(r, objective), reverse=True)


def _same_row(a: dict | None, b: dict | None) -> bool:
    if not a or not b:
        return False
    if a is b:
        return True
    return (str(a.get("kind")) == str(b.get("kind"))
            and same_claim(a.get("claim"), b.get("claim"))
            and a.get("post_discard") == b.get("post_discard"))


def _claim_kind_label(row: dict) -> str:
    kind = str(row.get("kind") or "?")
    claim = row.get("claim") or {}
    pat = claim.get("chi_pattern")
    if kind == "chi" and pat:
        label = f"chi {pat}"
    elif kind == "discard":
        label = "discard"
    else:
        label = kind
    if row.get("equivalent_same_result"):
        label += " ≡"
    return label


class DecisionPanel:
    """Renders one step's decision analysis into a stable skeleton."""

    def __init__(self, style: str = DEFAULT_STYLE, *, on_select=None,
                 on_goto_step=None, on_claim=None):
        self.style = style
        self.on_select = on_select
        self.on_goto_step = on_goto_step
        self.on_claim = on_claim
        self.rows_box = None
        self._claim_sig = None
        #: tile shown in the "who holds it" section (0-33)
        self._tile_pick = 0
        self._last_state: dict | None = None
        self._build()

    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        with ui.column().classes("w-full gap-2"):
            self.headline = ui.column().classes("w-full gap-0")
            self.claim_box = ui.column().classes("w-full gap-1")
            self.status = ui.label("").classes("text-[11px] text-grey-5")
            self.table_head = ui.column().classes("w-full gap-0")
            self.table_box = ui.column().classes("w-full gap-0")
            self._build_rows()
            ui.separator().classes("my-1")
            self.detail = ui.column().classes("w-full gap-1")
            ui.separator().classes("my-1")
            self.threats = ui.column().classes("w-full gap-1")
            with ui.expansion("Advanced · beliefs, concepts, payment",
                              icon="insights",
                              on_value_change=self._on_adv_toggle
                              ).classes("w-full") as self.adv:
                ui.label("who holds this tile?").classes(
                    "text-[10px] tracking-widest text-grey-5 mt-1")
                self.tile_select = ui.select(
                    {k: tile_long_label(k) for k in range(34)},
                    value=self._tile_pick, label="tile",
                    on_change=lambda e: self._on_tile_pick(e.value)
                    ).props("dense dark options-dense").classes("w-full")
                self.region_table = ui.table(
                    columns=[
                        {"name": "who", "label": "region", "field": "who",
                         "align": "left"},
                        {"name": "exp", "label": "E[copies]", "field": "exp",
                         "align": "right"},
                        {"name": "prior", "label": "prior", "field": "prior",
                         "align": "right"},
                        {"name": "delta", "label": "Δ", "field": "delta",
                         "align": "right"},
                        {"name": "p1", "label": "P(≥1)", "field": "p1",
                         "align": "right"},
                        {"name": "cap", "label": "cap", "field": "cap",
                         "align": "right"},
                    ], rows=[], row_key="who").props(
                    "dense flat bordered dark").classes("w-full text-xs")
                self.region_note = ui.label("").classes(
                    "text-[10px] text-grey-6")
                self.belief_table = ui.table(
                    columns=[
                        {"name": "tile", "label": "tile", "field": "tile",
                         "align": "left"},
                        {"name": "unseen", "label": "unseen", "field": "unseen",
                         "align": "right"},
                        {"name": "wall", "label": "E[wall]", "field": "wall",
                         "align": "right"},
                        {"name": "delta", "label": "Δ prior", "field": "delta",
                         "align": "right"},
                        {"name": "p1", "label": "P(≥1)", "field": "p1",
                         "align": "right"},
                    ], rows=[], row_key="tile").props(
                    "dense flat bordered dark").classes("w-full text-xs")
                # clicking a row answers "who holds this tile?" for that tile
                self.belief_table.on("rowClick", self._on_belief_row)
                self.concept_table = ui.table(
                    columns=[
                        {"name": "who", "label": "opponent", "field": "who",
                         "align": "left"},
                        {"name": "tenpai", "label": "tenpai", "field": "tenpai",
                         "align": "right"},
                        {"name": "shanten", "label": "shanten", "field":
                         "shanten", "align": "right"},
                        {"name": "honitsu", "label": "honitsu", "field":
                         "honitsu", "align": "right"},
                        {"name": "toitoi", "label": "toitoi mat.", "field":
                         "toitoi", "align": "right"},
                        {"name": "chiitoi", "label": "chiitoi", "field":
                         "chiitoi", "align": "right"},
                        {"name": "yakuhai", "label": "yakuhai", "field":
                         "yakuhai", "align": "right"},
                    ], rows=[], row_key="who").props(
                    "dense flat bordered dark").classes("w-full text-xs")
                self.pay_table = ui.table(
                    columns=[
                        {"name": "who", "label": "opponent", "field": "who",
                         "align": "left"},
                        {"name": "regime", "label": "regime", "field":
                         "regime", "align": "left"},
                        {"name": "epay", "label": "E[pay]", "field": "epay",
                         "align": "right"},
                        {"name": "band", "label": "10–90 %", "field": "band",
                         "align": "right"},
                        {"name": "mangan", "label": "P(mangan+)", "field":
                         "mangan", "align": "right"},
                    ], rows=[], row_key="who").props(
                    "dense flat bordered dark").classes("w-full text-xs")
                ui.label("Beliefs are model outputs from public information "
                         "only; facts and rule derivations are tagged in the "
                         "board. Riichi tenpai = 1 is a rule, not a belief."
                         ).classes("text-[11px] text-grey-5 mt-1")

    # ------------------------------------------------------------------ #
    # rendering
    # ------------------------------------------------------------------ #
    @staticmethod
    def _row_act(r: dict) -> str:
        return str(r.get("action")
                   or ("riichi" if r.get("riichi_action") else "dama"))

    @classmethod
    def _riichi_option(cls, rows) -> bool:
        """True when the decision offers a riichi declaration on some row."""
        return any(cls._row_act(r) == "riichi" for r in (rows or []))

    @staticmethod
    def _ranked(ev: dict | None) -> list:
        rows = list((ev or {}).get("candidates") or [])
        # M12.6: when placement drives the order every row carries
        # ``rank_score`` = E[uma] (``rank_objective`` says so) and the served
        # ``rank`` (report_own's placement order: E[uma] with the EV
        # tie-break kept inside a 25-point tie band).  Keep that served order
        # first; fall back to the score only when the payload has no ranks.
        if any(str(r.get("rank_objective")) in ("placement", "blend")
               and r.get("rank_score") is not None for r in rows):
            if any(r.get("ev_order") is not None for r in rows):
                # new payload: ``rank`` is the placement served order
                return sorted(rows, key=lambda r: (
                    r.get("rank") is None,
                    int(r.get("rank") or 10 ** 9),
                    -(r.get("rank_score") or 0.0)))
            return sorted(rows, key=lambda r: (
                r.get("rank_score") is None,
                -(r.get("rank_score") or 0.0),
                r.get("rank") if r.get("rank") is not None else 10 ** 9))
        # M12.2: ``bundle._ev_row`` carries the final rank (EV, then the
        # mechanical tile-logic tie-break).  Fall back to EV for old payloads.
        # M14: the served pick stays first (``rank == 1``); the alternatives
        # are ordered by raw EV, so the EV column is monotone below the pick.
        # The pick itself can be EV #2 (or lower) when the early book order or
        # an EV tie band chose it; ``ev_rank`` and the ★ explain that.
        if any(r.get("rank") is not None for r in rows):
            pick = min(rows, key=lambda r: int(r.get("rank") or 10 ** 9))
            rest = [r for r in rows if r is not pick]
            rest.sort(key=lambda r: (
                -(float(r.get("ev")) if r.get("ev") is not None else -1e18),
                int(r.get("ev_rank") or 10 ** 9),
                int(r.get("rank") or 10 ** 9)))
            return [pick] + rest
        return sorted(rows, key=lambda r: -(r.get("ev") if r.get("ev")
                                            is not None else -1e18))

    @staticmethod
    def _rank_of(rows, tile, mode: str | None = None,
                 physical: int | None = None) -> int | None:
        """Row number of the physical tile (+action) in the ranked table.

        ``tile`` is the folded tile type the board reports; ``physical`` is the
        actual physical tile id (red fives are 34/35/36); ``mode`` selects the
        riichi or dama action row when both exist for the same tile (M19).
        Matching goes through :func:`interface.scoring.match_actual_row`, so a
        red five and a plain five are never confused (same rule as the report).
        """
        row = match_actual_row(rows, tile, physical=physical, mode=mode)
        if row is None:
            return None
        for i, r in enumerate(rows):
            if r is row:
                return i + 1
        return None

    def set_style(self, style: str) -> None:
        """Switch the tile artwork; the next ``render`` rebuilds the tiles."""
        if style == self.style:
            return
        self.style = style
        for cells in self.rows:
            cells["_tile"] = None

    def render(self, state: dict) -> None:
        self._last_state = state
        cl = state.get("claim") or {}
        # the hero blocks are pure functions of (ev, actual, selected): while
        # stepping through opponents' turns nothing changes, so skip the
        # rebuild and only refresh the threat strip
        sig = (id(state.get("ev")), state.get("store_rev"),
               state.get("actual"), state.get("selected"),
               bool(state.get("is_current")), state.get("ev_state"),
               state.get("observer"), state.get("next_own_step"),
               state.get("step"), cl.get("state"), id(cl.get("result")),
               bool(cl.get("summary")), bool(cl.get("kan")),
               bool(state.get("show_details", False)), self.style)
        if sig != getattr(self, "_sig", None):
            self._sig = sig
            self._render_headline(state)
            self._render_claim(state)
            self._render_table(state)
            self._render_detail(state)
        else:
            self._render_claim(state)
        self._render_threats(state)
        self._render_advanced(state)

    # -- headline ------------------------------------------------------- #
    def _render_headline(self, s: dict) -> None:
        self.headline.clear()
        facts = s.get("facts") or {}
        ev = s.get("ev")
        rows = self._ranked(ev)
        actual = s.get("actual") if s.get("show_actual") else None
        observer = int(s.get("observer") or 0)
        with self.headline:
            is_current = bool(s.get("is_current", facts.get("is_own_action")))
            if is_current:
                ui.label("YOUR MOVE").classes(
                    "text-[11px] tracking-widest text-amber-300 font-semibold")
            else:
                actor = facts.get("to_discard")
                # the actor is an *absolute* seat: convert before naming it
                who = (REL_NAMES[(int(actor) - observer) % 4]
                       if actor is not None else "nobody")
                step_no = s.get("panel_step")
                label = f"{who.upper()} TO DISCARD"
                if step_no is not None and rows:
                    label += f"   ·   your last decision: step {int(step_no) + 1}"
                ui.label(label).classes(
                    "text-[11px] tracking-widest text-grey-4 font-semibold")
            if not rows:
                msg = s.get("status") or ""
                if facts.get("is_own_action"):
                    state = s.get("ev_state")
                    if state == "off":
                        msg = ("EV is off (--fast). Restart without --fast to "
                               "rank this decision.")
                    elif state == "pending":
                        msg = "analysing your decision…"
                nxt = s.get("next_own_step")
                with ui.column().classes("gap-1"):
                    ui.label(msg or "no decision to show yet").classes(
                        "text-sm text-grey-3")
                    if nxt is not None and self.on_goto_step is not None:
                        ui.button(f"jump to your first discard "
                                  f"(step {int(nxt) + 1})",
                                  icon="skip_next",
                                  on_click=lambda: self.on_goto_step(int(nxt))
                                  ).props("flat dense no-caps")
                return
            best = rows[0]
            best_ev_rank = best.get("ev_rank")
            actual_tile = s.get("actual_tile", actual)
            act_mode = (ev or {}).get("actual_mode") or "dama"
            rank = self._rank_of(rows, actual, mode=act_mode,
                                 physical=actual_tile)
            with ui.row().classes("items-center gap-2 flex-nowrap"):
                _tile_img(int(best.get("display_tile", best["tile"])),
                          self.style, 34)
                with ui.column().classes("gap-0 leading-tight"):
                    if rank is None:
                        label = ("pick" if (best_ev_rank is not None
                                             and int(best_ev_rank) > 1)
                                 else "best")
                        ui.label(f"{label}  {best.get('name')}").classes(
                            "text-base font-semibold")
                    else:
                        played = int(actual_tile if actual_tile is not None
                                     else actual)
                        ui.label(
                            f"you played {tile_label(played)}"
                            + (f" ({act_mode})"
                               if (act_mode and self._riichi_option(rows))
                               else "")
                            + f"  ·  rank #{rank} of {len(rows)}").classes(
                            "text-base font-semibold")
                    show_details = bool(s.get("show_details", False))
                    if rank is None:
                        ev_txt = f"EV {money(best.get('ev'))}"
                        if best_ev_rank is not None and show_details:
                            ev_txt += f"  ·  EV #{int(best_ev_rank)}"
                        ui.label(ev_txt).classes("text-xs text-grey-4")
                    else:
                        r = rows[rank - 1]
                        ev_txt = f"EV {money(r.get('ev'))}"
                        if show_details:
                            d = r.get("ev") or 0.0
                            d -= best.get("ev") or 0.0
                            ev_txt += (f"  ·  {money(d)} vs best "
                                       f"({best.get('name')} "
                                       f"{money(best.get('ev'))})")
                        ui.label(ev_txt).classes("text-xs text-grey-4")
            # M19: the riichi/dama comparison lives in the EV table as action
            # rows, so the old "call: RIICHI ..." headline is gone.
            po = (ev or {}).get("placement_objective") or {}
            if po.get("active") or po.get("shown"):
                self._render_discard_placement(po, rows)
            placement = (ev or {}).get("placement") or {}
            if placement.get("active") or placement.get("final_round") \
                    or placement.get("shown"):
                # The declaration payload lives on the EV block, not in the
                # claim state: ``report_own.own_hand_block`` returns
                # ``"call": call`` (and ``"placement" = call.placement``), and
                # ``bundle._ev_block`` forwards both.  Reading a local
                # ``call`` here raised NameError on every own decision in the
                # last round of a game, because ``last_round_in_game`` makes
                # ``placement.final_round`` true.
                self._render_placement((ev or {}).get("call"))

    def _render_discard_placement(self, po: dict, rows: list) -> None:
        """M12.6: the discard ranking's placement objective (E[uma]/P(rank)).

        The EV table keeps its round-points column; this line says which
        objective orders the rows and quotes the best candidate's E[uma] and
        P(final rank).  A diagnostic-only model is shown but never claims to
        drive the order.
        """
        src = str(po.get("final_round_source") or "")
        label = {"south4": "final round", "west": "West round",
                 "east4": "East-4", "forced": "forced what-if",
                 "last_in_game": "last round of this game (review-only)"
                 }.get(src, src or "final round")
        top = po.get("top1") or {}
        if po.get("active"):
            bits = ["placement objective: E[uma] orders the discards", label]
            if top.get("e_uma") is not None:
                bits.append(f"best {top.get('name')} "
                            f"E[uma] {money(top.get('e_uma'))}")
            pr = top.get("p_rank") or []
            if len(pr) == 4:
                bits.append("P(rank) " + " ".join(
                    f"{_RANK_ORD[i]} {100.0 * float(x):.0f}%"
                    for i, x in enumerate(pr)))
            ui.label("  ·  ".join(b for b in bits if b)).classes(
                "text-[10px] text-grey-5")
        else:
            ui.label(f"placement estimate shown ({label}) · diagnostic, "
                     "the order stays round EV").classes(
                "text-[10px] text-grey-6")

    def _render_placement(self, call: dict | None) -> None:
        """M10.5 expected placement at the final round (every seat)."""
        p = (call or {}).get("placement") or {}
        rows = placement_rows(p)
        if not rows:
            if p.get("reason"):
                ui.label(
                    "final round · placement estimate unavailable"
                    f" ({p.get('reason')})").classes(
                    "text-[11px] text-grey-6")
            return
        meta = placement_meta(p, (call or {}).get("objective_used"))
        action = (call or {}).get("action")
        rec = {"riichi": "riichi", "dama": "dama",
               "break_tenpai": "break"}.get(action)
        with ui.column().classes("w-full gap-1 mt-1"):
            with ui.row().classes("items-center gap-2 flex-nowrap"):
                ui.label("expected placement").classes(
                    "text-[10px] tracking-widest text-grey-4 font-semibold")
                ui.html(str(meta["tag"])).classes(
                    "tag tag-belief" if meta["forced"] else "tag tag-rule")
                ui.label(f"{meta['role']} · objective {meta['objective']}"
                         ).classes("text-[10px] text-grey-5")
                if not meta["active"]:
                    ui.label("diagnostic · not applied").classes(
                        "tag tag-belief")
            for r in rows:
                is_rec = r["key"] == rec
                with ui.row().classes("items-center gap-1 flex-nowrap"):
                    ui.label(r["label"]).classes(
                        "w-[62px] text-[11px] font-semibold text-amber-300"
                        if is_rec else
                        "w-[62px] text-[11px] text-grey-4")
                    for i, x in enumerate(r["p_rank"]):
                        ui.label(f"{_RANK_ORD[i]} {100.0 * x:.0f}%").classes(
                            "w-[46px] text-right text-[10px] text-grey-3"
                        ).tooltip(f"P(final rank {_RANK_ORD[i].lower()})")
                    ui.label(f"E[uma] {money(r['e_uma'])}").classes(
                        "text-[10px] text-grey-3")
            best = max(rows, key=lambda r: (r["e_uma"] is not None,
                                            r["e_uma"] or -1e9))
            with ui.row().classes("w-full gap-0").style(
                    "height:6px;border-radius:3px;overflow:hidden"):
                for x, col in zip(best["p_rank"], _RANK_COLS):
                    ui.element("div").style(
                        f"width:{max(0.0, float(x)) * 100.0:.1f}%;"
                        f"height:6px;background:{col}")
            d = (call or {}).get("dama") or {}
            r = (call or {}).get("riichi") or {}
            delta = None
            if d.get("placement") and r.get("placement"):
                pd, pr = d["placement"], r["placement"]
                if pd.get("available") and pr.get("available"):
                    delta = float(pr["e_uma"]) - float(pd["e_uma"])
            bits = []
            if delta is not None:
                bits.append(f"ΔE[uma] riichi − dama {money(delta)}")
            src = ", ".join(f"{k}×{v}" for k, v in
                            sorted((best.get("sources") or {}).items()))
            if src:
                bits.append(f"source {src}")
            if best.get("n") is not None:
                bits.append(f"n {float(best['n']):.0f}")
            cont = best.get("continuation")
            if cont is None:
                cont = meta.get("continuation")
            if cont is not None:
                bits.append(f"continuation {100.0 * float(cont):.1f}% folded in")
            bits.append("final-round table")
            ui.label("  ·  ".join(bits)).classes("text-[10px] text-grey-6")


    # -- claim / kan block ---------------------------------------------- #
    def _render_claim(self, s: dict) -> None:
        """M11.5 claim window / kan alternatives (rules summary + priced result)."""
        cl = s.get("claim") or {}
        summ = cl.get("summary") or {}
        kan_sum = cl.get("kan") or {}
        res = cl.get("result") or {}
        state = str(cl.get("state") or "idle")
        show_details = bool(s.get("show_details", False))
        sig = (s.get("step"), state, id(res), bool(summ), bool(kan_sum),
               (summ or {}).get("actor"), (summ or {}).get("tile"),
               ((kan_sum or {}).get("actual") or {}).get("action"),
               bool((res or {}).get("actual")), show_details)
        if sig == self._claim_sig:
            return
        self._claim_sig = sig
        self.claim_box.clear()
        if not summ and not kan_sum and not res:
            return
        with self.claim_box:
            if summ:
                self._claim_header(summ, show_details)
            elif kan_sum:
                self._kan_header(kan_sum, show_details)
            if state == "off":
                ui.label("claim pricing is off in --fast mode").classes(
                    "text-[10px] text-grey-6")
                return
            if summ and not summ.get("legal"):
                ui.label("no legal chi / pon / kan / ron").classes(
                    "text-[11px] text-grey-4")
            if res and res.get("available") is False:
                ui.label(str(res.get("reason") or "claim pricing unavailable")
                         ).classes("text-[11px] text-grey-4")
            elif res and res.get("kind") == "claim":
                self._render_claim_result(res, cl, show_details)
            elif res and res.get("kind") == "kan":
                self._render_kan_result(res, cl, show_details)
            elif state == "pending":
                with ui.row().classes("items-center gap-1"):
                    ui.spinner(size="14px")
                    ui.label("pricing claim…").classes(
                        "text-[11px] text-grey-4")
            elif state == "idle":
                priceable = bool(summ.get("priceable")
                                 or kan_sum.get("priceable"))
                if not priceable:
                    ui.label("nothing to price here").classes(
                        "text-[10px] text-grey-6")
                else:
                    with ui.row().classes(
                            "items-center gap-1 flex-nowrap"):
                        ui.button("price this claim", icon="calculate",
                                  on_click=self._on_claim_click).props(
                            "flat dense no-caps").classes("text-[11px]")
                        if cl.get("auto"):
                            ui.label("auto-prices after a short pause").classes(
                                "text-[10px] text-grey-6")

    def _on_claim_click(self) -> None:
        if self.on_claim is not None:
            self.on_claim()

    def _claim_header(self, summ: dict, show_details: bool = False) -> None:
        obs = int((self._last_state or {}).get("observer") or 0)
        actor = summ.get("actor")
        who = (REL_NAMES[(int(actor) - obs) % 4] if actor is not None
               else "?")
        with ui.row().classes("items-center gap-1 flex-nowrap"):
            tag("claim window", "belief")
            ui.label(f"{who} discarded").classes("text-[11px] text-grey-4")
            if summ.get("tile") is not None:
                _tile_img(int(summ["tile"]), self.style, 18)
                ui.label(str(summ.get("tile_name") or "")).classes(
                    "text-[11px] text-grey-2")
            act = (summ.get("actual") or {}).get("action")
            if act:
                if show_details:
                    txt = ("you passed" if act == "pass" else
                           f"you {act}"
                           + (f" {(summ.get('actual') or {}).get('tile_name')}"
                              if (summ.get("actual") or {}).get("tile_name")
                              else ""))
                    post = (summ.get("actual") or {}).get("post_discard_name")
                    if post:
                        txt += f" → discarded {post}"
                    ui.label(txt).classes("text-[11px] text-amber-300")
            elif (summ.get("actual") or {}).get("reason") and show_details:
                ui.label(str(summ["actual"]["reason"])).classes(
                    "text-[10px] text-grey-6")
        kinds = []
        for x in summ.get("legal") or []:
            k = str(x.get("kind"))
            if k == "chi" and x.get("chi_pattern"):
                k = f"chi {x['chi_pattern']}"
            if k not in kinds:
                kinds.append(k)
        if kinds:
            ui.label("could: " + " · ".join(kinds)).classes(
                "text-[10px] text-grey-5")

    def _kan_header(self, kw: dict, show_details: bool = False) -> None:
        with ui.row().classes("items-center gap-1 flex-nowrap"):
            tag("kan", "belief")
            ui.label("your post-draw step").classes("text-[11px] text-grey-4")
            act = kw.get("actual") or {}
            if act.get("action") in ("ankan", "kakan"):
                if show_details:
                    ui.label(f"you used {act.get('action')} "
                             f"{act.get('tile_name') or ''}").classes(
                        "text-[11px] text-amber-300")
                    ui.label("pre-kan choices can be priced").classes(
                        "text-[10px] text-grey-5")
            else:
                ui.label(f"you discarded {act.get('tile_name') or ''}").classes(
                    "text-[11px] text-grey-3")
        ks = [f"{x.get('kind')} {x.get('name')}"
              for x in (kw.get("kans") or [])]
        if ks:
            ui.label("available: " + " · ".join(ks)).classes(
                "text-[10px] text-grey-5")


    def _claim_col_header(self, objective: str | None = None) -> None:
        """Column titles for the claim/kan candidate rows (mirroring widths)."""
        with ui.row().classes(
                "items-center gap-1 flex-nowrap px-1 text-[10px] "
                "text-grey-5"):
            ui.element("div").style("flex:0 0 12px")
            ui.label("action").classes(
                "w-[62px] text-[10px] text-grey-5 shrink-0")
            ui.label("discard").classes(
                "w-[34px] text-[10px] text-grey-5 shrink-0")
            ui.label("EV").classes(_EV_W + " text-[10px] text-grey-5")
            ui.label("difference").classes(
                "w-[54px] text-right text-[10px] text-grey-5 shrink-0")
            ui.label("win").classes(
                _NUM_W + " text-[10px] text-grey-5").tooltip(
                "probability that the hand wins after this action")
            ui.label("round deal-in").classes(
                _NUM_DEAL_W + " text-[10px] text-grey-5").tooltip(
                "deal-in over the rest of the round from the state after "
                "this action (the EV forward pass)")
            if objective in ("placement", "blend"):
                ui.label("E[uma]").classes("text-[10px] text-grey-5")

    def _row_line(self, row: dict, best_ev, objective, actual_row,
                  show_details: bool = False) -> None:
        ev = row.get("ev")
        place = row.get("placement") or {}
        e_uma = place.get("e_uma") if place.get("available") else None
        is_actual = _same_row(row, actual_row)
        with ui.row().classes(
                "items-center gap-1 flex-nowrap rounded px-1 py-[1px] " +
                ("bg-blue-10" if is_actual else "")):
            # the star always occupies its slot (hidden on other rows), and
            # every fixed column is ``shrink-0`` with a placeholder when empty,
            # so the star row aligns exactly with its neighbours
            star = ui.icon("star", size="12px").classes("text-amber-300")
            star.style("flex:0 0 12px")
            if not is_actual:
                star.style("visibility:hidden")
            ui.label(_claim_kind_label(row)).classes(
                "w-[62px] text-[11px] font-semibold text-grey-2 shrink-0")
            post = row.get("post_discard_name")
            ui.label(f"→{post}" if post else "").classes(
                "w-[34px] text-[10px] text-grey-5 shrink-0")
            ui.label(money(ev)).classes(_EV_W + " text-[11px]")
            delta = (money(float(ev) - float(best_ev))
                     if ev is not None and best_ev is not None else "–")
            ui.label(delta).classes(
                "w-[54px] text-right text-[10px] text-grey-4 shrink-0")
            ui.label(pct(row.get("p_win"))).classes(
                _NUM_W + " text-[10px] text-grey-3")
            ui.label(_pct_small(row.get("p_deal_in"))).classes(
                _NUM_DEAL_W + " text-[10px] text-grey-3")
            if objective in ("placement", "blend") and e_uma is not None:
                ui.label(f"E[uma] {money(e_uma)}").classes(
                    "text-[10px] text-grey-3")
            comp = row.get("components") or {}
            if abs(float(comp.get("kan") or 0.0)) > 1e-9:
                ui.label(f"kan {money(comp.get('kan'))}").classes(
                    "text-[10px] text-cyan-300")
            # the thin-support question mark is a technical-details marker
            if show_details and (row.get("support") or {}).get("low_support"):
                ui.icon("help_outline", size="12px").classes(
                    "text-grey-5").tooltip("thin measured support")

    def _render_claim_result(self, res: dict, cl: dict,
                             show_details: bool = False) -> None:
        claim = res.get("claim") or {}
        if not claim.get("available"):
            ui.label(str(claim.get("reason") or "claim unavailable")).classes(
                "text-[11px] text-grey-4")
            return
        objective = claim.get("objective_used")
        rows = _claim_sorted(claim.get("candidates") or [], objective)
        if not rows:
            return
        actual = (res.get("actual") or {}).get("row")
        if actual is not None and not any(_same_row(r, actual) for r in rows):
            rows = rows + [actual]
        best = rows[0]
        best_ev = best.get("ev")
        self._claim_col_header(objective)
        for r in rows:
            self._row_line(r, best_ev, objective, actual, show_details)
        # the provenance lines below belong to the technical-details switch
        # (default OFF keeps the call block to the candidate rows + header)
        if show_details:
            comp = claim.get("comparison") or {}
            if comp.get("available"):
                claim_row = comp.get("claim") or {}
                bits = [f"pass {money(comp.get('pass_ev'))} vs "
                        f"{claim_row.get('kind', 'claim')} "
                        f"{money(comp.get('claim_ev'))} "
                        f"(Δ {money(comp.get('delta_ev'))})",
                        f"value {money(comp.get('value_effect'))} · "
                        f"win-rate {money(comp.get('winrate_effect'))}"]
                dc = comp.get("delta_components") or {}
                bits.append("deal " + money(dc.get("deal")) +
                            " · draw " + money(dc.get("draw")) +
                            " · kan " + money(dc.get("kan")))
                if comp.get("delta_e_uma") is not None:
                    bits.append(f"ΔE[uma] {money(comp.get('delta_e_uma'))}")
                ui.label("  ·  ".join(bits)).classes("text-[10px] text-grey-5")
                y = (claim_row.get("yaku") or {})
                if y:
                    ui.label(
                        f"{_open_yaku_label(y, with_rank=True)} · "
                        f"Δyaku {money(comp.get('delta_yaku'))} · "
                        f"Δrealistic {money(comp.get('delta_realistic_value'))}"
                        + (f" · weak plan (cred {pct(y.get('confidence'), 0)})"
                           if y.get("weak") else "")
                    ).classes("text-[10px] text-grey-5")
                gate = claim_row.get("yaku_gate") or {}
                if gate.get("applied"):
                    head = ("NO YAKU" if (y.get("status") == "none")
                            else "UNCONFIRMED PLAN"
                            if (y.get("status") == "plan")
                            else "WEAK PLAN")
                    gm = gate.get("measured") or {}
                    src = str(gate.get("source") or "")
                    if gm.get("hard_plan"):
                        detail = ("hard_plan_cap; meld-aware need "
                                  f"{gm.get('meld_aware_need')}")
                        src = f"{src}; {detail}" if src else detail
                    ui.label(
                        f"{head} · p_yaku {pct(gate.get('p_yaku'), 0)} "
                        f"({src}) · win EV "
                        f"{money(gate.get('win_ev_before'))} → "
                        f"{money(gate.get('win_ev_after'))}"
                    ).classes("text-[10px] text-amber-300")
                guard = claim_row.get("shape_guard") or {}
                if guard.get("reason"):
                    ui.label(f"shape guard · {guard.get('reason')}").classes(
                        "text-[10px] text-amber-300")
            eq = claim.get("claim_equivalence") or []
            if eq:
                parts = []
                for g in eq:
                    mem = " / ".join(str(x) for x in (g.get("members") or []))
                    parts.append(f"{g.get('group')} ≡ {mem} "
                                 f"(same resulting hand)")
                ui.label(" · ".join(parts)).classes("text-[10px] text-grey-4")
            cv = claim.get("call_value") or {}
            if cv.get("available"):
                ui.label(
                    f"call value: speed {pct(cv.get('speed_gain'), 1)} · "
                    f"value {money(cv.get('value_gain'))} · "
                    f"rank {cv.get('rank')} · {cv.get('preferred')}"
                ).classes("text-[10px] text-grey-6")
                # M27 Phase 5: the cheap-open warning (a 1-han unconfirmed plan
                # with a negative value effect is a speed/defence call)
                if cv.get("value_warning"):
                    ui.label(
                        f"cheap open: value {money(cv.get('value_effect'))} "
                        f"({int(cv.get('han_open') or 0)} han"
                        f"{'' if cv.get('confirmed_yaku') else ', unconfirmed'})"
                        " -- speed/defence, not value"
                        + (" · gate applied" if cv.get("p_yaku") is not None
                           else "")
                    ).classes("text-[10px] text-amber-300")
            self._claim_notes(claim, res)
        self._render_claim_placement(res, rows, objective)

    def _render_kan_result(self, res: dict, cl: dict,
                           show_details: bool = False) -> None:
        kan = res.get("kan") or {}
        if not kan.get("available"):
            ui.label(str(kan.get("reason") or "kan unavailable")).classes(
                "text-[11px] text-grey-4")
            return
        objective = kan.get("objective_used")
        rows = _claim_sorted(kan.get("candidates") or [], objective)
        if not rows:
            return
        best_ev = rows[0].get("ev")
        actual = (res.get("actual") or {}).get("row")
        self._claim_col_header(objective)
        for r in rows:
            self._row_line(r, best_ev, objective, actual, show_details)
            if not show_details:
                continue
            terms = r.get("kan") or {}
            if terms:
                dora = terms.get("dora") or {}
                rin = terms.get("rinshan") or {}
                chan = terms.get("chankan") or {}
                ui.label(
                    f"kan terms: own dora {money(dora.get('ev_own'))} · "
                    f"opp dora {money(dora.get('ev_opp'))} · "
                    f"rinshan {money(rin.get('ev'))} "
                    f"({pct(rin.get('p'), 1)}, {rin.get('source')}) · "
                    f"chankan {money(chan.get('ev'))} "
                    f"({pct(chan.get('p'), 1)}, {chan.get('source')})"
                ).classes("text-[10px] text-grey-6 pl-6")
        if show_details:
            comp = kan.get("comparison") or {}
            if comp.get("available"):
                ui.label(f"best kan {money(comp.get('alt_ev'))} vs discard "
                         f"{money(comp.get('base_ev'))} "
                         f"(Δ {money(comp.get('delta_ev'))})").classes(
                    "text-[10px] text-grey-5")
            self._claim_notes(kan, res)
        self._render_claim_placement(res, rows, objective)


    def _claim_notes(self, block: dict, res: dict) -> None:
        sup = block.get("support") or {}
        if sup.get("low_support"):
            ui.label("low support: the measured continuation cell is thin"
                     ).classes("text-[10px] text-amber-300")
        resx = block.get("resolution") or {}
        if resx.get("available") is False:
            ui.label("resolution diagnostic — EV bins are coarse in early "
                     "rounds (M12)").classes(
                "text-[10px] text-grey-6").tooltip(
                str(resx.get("reason") or ""))
        for txt in (block.get("reasons") or [])[:2]:
            ui.label(str(txt)).classes("text-[10px] text-grey-6")
        for txt in (block.get("warnings") or [])[:2]:
            ui.label(str(txt)).classes("text-[10px] text-amber-300")

    def _render_claim_placement(self, res: dict, rows, objective) -> None:
        p = res.get("placement") or {}
        if not (p.get("shown") or p.get("active") or p.get("final_round")):
            return
        meta = placement_meta(p, objective)
        with ui.column().classes("w-full gap-1 mt-1"):
            with ui.row().classes("items-center gap-2 flex-nowrap"):
                ui.label("expected placement").classes(
                    "text-[10px] tracking-widest text-grey-4 font-semibold")
                ui.html(str(meta["tag"])).classes(
                    "tag tag-belief" if meta["forced"] else "tag tag-rule")
                ui.label(f"{meta['role']} · objective {meta['objective']}"
                         ).classes("text-[10px] text-grey-5")
                if not meta["active"]:
                    ui.label("diagnostic · not applied").classes(
                        "tag tag-belief")
            for r in rows:
                pr = r.get("placement") or {}
                if not pr.get("available") or not pr.get("p_rank"):
                    continue
                with ui.row().classes("items-center gap-1 flex-nowrap"):
                    ui.label(_claim_kind_label(r)).classes(
                        "w-[62px] text-[10px] text-grey-4")
                    for i, x in enumerate(pr.get("p_rank") or []):
                        if i >= len(_RANK_ORD):
                            break
                        ui.label(f"{_RANK_ORD[i]} {100.0 * float(x):.0f}%"
                                 ).classes(
                            "w-[46px] text-right text-[10px] text-grey-3")
                    ui.label(f"E[uma] {money(pr.get('e_uma'))}").classes(
                        "text-[10px] text-grey-3")
                    if pr.get("source"):
                        ui.label(f"{pr.get('source')}"
                                 + (f" ×{pr.get('n')}" if pr.get("n")
                                    is not None else "")).classes(
                            "text-[9px] text-grey-6")


    # -- ranking table -------------------------------------------------- #
    def _render_table(self, s: dict) -> None:
        show_details = bool(s.get("show_details", False))
        rows = self._ranked(s.get("ev"))
        # the header is built once and *never* cleared: it used to be emptied
        # together with the rows (a seat switch or a step without a decision
        # blanks the table), after which ``_head_done`` kept it empty forever
        if not getattr(self, "_head_done", False):
            with self.table_head:
                with ui.row().classes(
                        "w-full items-center gap-1 px-1 text-[10px] "
                        "text-grey-5 flex-nowrap"):
                    ui.label("#").classes(_RANK_W)
                    ui.label("").classes("w-[20px] shrink-0")
                    ui.label("tile").classes(_NAME_W)
                    self.head_act = ui.label("act").classes(
                        _ACT_W + " text-grey-5").tooltip(
                        "riichi = declare reach with this discard (ura "
                        "branch, +1 han, 1000-point stick); the column is "
                        "only shown when a riichi declaration is possible")
                    ui.label("EV").classes(f"{_EV_W} pr-1").tooltip(
                        "rows below the ★ are ordered by raw EV; the ★ row is "
                        "the model's served pick (early turns: book/tile logic "
                        "inside the EV band).")
                    ui.label("").classes(f"w-[{_BAR_W}px] shrink-0")
                    ui.label("win").classes(_NUM_W)
                    ui.label("deal now").classes(_NUM_W2 + " tooltip",
                                                 ).tooltip(
                        "chance that an opponent rons this very discard, each "
                        "opponent weighted by the model's tenpai read (riichi "
                        "= 1); exactly 0 for genbutsu.  This is the measured "
                        "class table the EV uses (the same estimator as the "
                        "round column); the model's wait/ron heads are shown "
                        "separately in the selected-tile detail")
                    ui.label("round").classes(_NUM_W + " tooltip").tooltip(
                        "deal-in over the rest of the round, per the EV "
                        "forward pass -- the basis of the safety score")
                    ui.label("value").classes(_NUM_W2 + " tooltip").tooltip(
                        "value if this discard completes the hand: the exact "
                        "per-wait payment when the discard is tenpai (ura and "
                        "ippatsu enter as expectations under riichi), "
                        "otherwise the hand's value projection")
                    ui.label("shanten · ukeire").classes(
                        _SPEED_W + " text-grey-5").tooltip(
                        "shanten after this discard · ukeire (unseen "
                        "improving / winning tiles)")
            self._head_done = True
        riichi_opt = self._riichi_option(rows)
        if getattr(self, "head_act", None) is not None:
            self.head_act.set_visibility(riichi_opt)
        if not rows:
            self._hide_rows(0)
            self._row_tiles = []
            return
        actual = s.get("actual") if s.get("show_actual") else None
        actual_tile = (s.get("actual_tile") if s.get("show_actual") else None)
        act_mode = ((s.get("ev") or {}).get("actual_mode") or "dama")
        selected = s.get("selected")
        lo_ev = min([float(r["ev"]) for r in rows if r.get("ev") is not None],
                    default=0.0)
        hi_ev = max([float(r["ev"]) for r in rows if r.get("ev") is not None],
                    default=0.0)
        ev_span = abs(hi_ev - lo_ev) or 1.0
        keys = []
        for r in rows:
            disp = int(r.get("display_tile", r.get("tile", 0)))
            act = (r.get("action")
                   or ("riichi" if r.get("riichi_action") else "dama"))
            keys.append(f"{disp}:{act}")
        self._row_tiles = keys
        for i, r in enumerate(rows):
            if i >= len(self.rows):
                break
            c = self.rows[i]
            tile = int(r["tile"])
            disp = int(r.get("display_tile", tile))
            act = (r.get("action")
                   or ("riichi" if r.get("riichi_action") else "dama"))
            phys = int(actual_tile if actual_tile is not None else
                       (actual if actual is not None else -1))
            act_match = (str(act) == str(act_mode))
            if actual_tile is not None:
                is_act = disp == phys and act_match
            else:
                is_act = (actual is not None and tile == int(actual)
                          and act_match)
            sel_key = str(selected) if selected is not None else None
            is_sel = (sel_key == keys[i] if sel_key is not None else False)
            if sel_key is not None and not is_sel and str(selected).isdigit():
                is_sel = tile == int(selected) and act_match
            c["rank"].set_text(str(i + 1))
            if c.get("_tile") != disp:
                c["img"].set_source(tile_url(disp, self.style))
                c["name"].set_text(tile_label(disp))
                c["_tile"] = disp
            if c.get("_act") != act:
                shown = ("riichi" if (riichi_opt and str(act) == "riichi")
                         else "")
                c["act"].set_text(shown)
                c["act"].classes(
                    replace=(_ACT_W + " text-[9px] uppercase " +
                             ("text-amber-300" if shown
                              else "text-grey-5")))
                c["_act"] = act
            c["act"].visible = riichi_opt
            ev_v = r.get("ev")
            c["ev"].set_text(money(ev_v))
            w = (0.0 if ev_v is None else
                 max(0.02, min(1.0, (float(ev_v) - lo_ev) / ev_span)))
            # fixed-width track, so every bar shares one axis
            c["bar"].style(replace=(
                f"height:4px;border-radius:2px;background:#60a5fa;"
                f"width:{max(2.0, _BAR_W * w):.0f}px"))
            c["win"].set_text(pct(r.get("p_win")))
            now = r.get("p_deal_now_best")
            if now is None:
                now = r.get("p_deal_now")
            c["deal"].set_text(_pct_small(now) if now is not None else "–")
            hot = now is not None and float(now) >= 0.02
            # green means *provably* safe (rule), never "the model's cell
            # happens to round to zero": a 0/n hazard cell or an isotonic block
            # fitted at 0 is below resolution, not safe
            c["deal"].classes(
                replace=f"{_NUM_W2} text-[11px] " +
                ("text-red-300" if hot else
                 "text-emerald-300" if r.get("safe_now")
                 else "text-grey-3"))
            c["rest"].set_text(pct(r.get("p_deal_rest")))
            # the value column is *this hand's* plan value ("if it completes"),
            # not an average over other hands: the measured value-class cell is
            # an observational prediction and is not part of the review panel
            hv = r.get("hand_value") or {}
            plan_value = candidate_value(r)
            c["value"].set_text(money(plan_value) if plan_value is not None
                                else "–")
            # blue = this discard keeps more hand value than the average
            # candidate (dora / aka / yaku plan), amber = it gives value up
            dv = float(hv.get("yaku_delta_points")
                       if hv.get("delta_applied")
                       else hv.get("delta_points") or 0.0)
            c["value"].classes(
                replace=f"{_NUM_W2} text-[11px] " +
                ("text-sky-300" if dv > 1.0 else
                 "text-amber-300" if dv < -1.0 else "text-grey-3"))
            c["speed"].set_text(speed_cell(r))
            c["star"].visible = i == 0
            c["you"].visible = is_act
            c["warn"].visible = show_details and bool(
                (r.get("support") or {}).get("low_support"))
            c["safe"].visible = bool(r.get("safe_now"))
            c["row"].classes(replace=_row_classes(is_sel, is_act))
            c["row"].style(replace=_row_style(is_act))
            c["row"].visible = True
        self._hide_rows(len(rows))

    def _build_rows(self) -> None:
        """Pre-allocate the ranking rows (updated in place, never rebuilt)."""
        self.rows: list = []
        self._row_tiles: list = []
        with self.table_box:
            for i in range(16):
                cells = {}
                with ui.row().classes(_row_classes(False, False)) as row:
                    row.style(_row_style(False))
                    cells["row"] = row
                    cells["rank"] = ui.label("").classes(
                        f"{_RANK_W} text-[11px] text-grey-4")
                    cells["img"] = _tile_img(0, self.style, 20)
                    cells["name"] = ui.label("").classes(_NAME_W + " text-xs")
                    cells["act"] = ui.label("").classes(
                        _ACT_W + " text-[9px] uppercase text-grey-5")
                    cells["ev"] = ui.label("").classes(
                        f"{_EV_W} text-[11px] pr-1")
                    # fixed-width track: the fill is updated inside it, so the
                    # columns after it never shift
                    track = ui.element("div").style(
                        f"width:{_BAR_W}px;height:4px;border-radius:2px;"
                        "background:rgba(255,255,255,0.08);flex:0 0 auto;"
                        "overflow:hidden")
                    with track:
                        cells["bar"] = ui.element("div").style(
                            "height:4px;border-radius:2px;width:0;"
                            "background:#60a5fa")
                    cells["win"] = ui.label("").classes(
                        f"{_NUM_W} text-[11px] text-grey-3")
                    cells["deal"] = ui.label("").classes(
                        f"{_NUM_W2} text-[11px] text-grey-3")
                    cells["rest"] = ui.label("").classes(
                        f"{_NUM_W} text-[11px] text-grey-5")
                    cells["value"] = ui.label("").classes(
                        f"{_NUM_W2} text-[11px] text-grey-3")
                    cells["speed"] = ui.label("").classes(
                        _SPEED_W + " text-[10px] text-grey-3")
                    with ui.row().classes("items-center gap-0 flex-nowrap").style(
                            f"width:{_BADGES_W}px;flex:0 0 {_BADGES_W}px"):
                        cells["star"] = ui.icon("star",
                                                size="14px").classes(
                            "text-amber-300")
                        cells["you"] = ui.label("you").classes(
                            "text-[9px] text-amber-300 uppercase")
                        cells["safe"] = ui.icon("shield", size="12px").classes(
                            "text-emerald-300").tooltip(
                            "safe now: every current threat is unable to ron "
                            "this tile by rule (genbutsu, incl. tiles passed "
                            "after their riichi)")
                        cells["warn"] = ui.icon("help_outline",
                                                size="12px").classes(
                            "text-grey-5").tooltip(
                            "thin support: the EV cell rests on few "
                            "observations")
                row.on("click", lambda e, i=i: self._select_row(i))
                cells["tile"] = None
                cells["_act"] = None
                cells["_badges"] = True
                self.rows.append(cells)
        self._hide_rows(0)

    def _hide_rows(self, start: int = 0) -> None:
        for cells in self.rows[start:]:
            cells["row"].visible = False

    def _select_row(self, i: int) -> None:
        if 0 <= i < len(self._row_tiles) and self._row_tiles[i] is not None:
            self._select(self._row_tiles[i])

    def _select(self, key) -> None:
        if self.on_select is not None:
            self.on_select(key)

    def _on_adv_toggle(self, e) -> None:
        """Fill the advanced tables the moment the section is opened."""
        if getattr(e, "value", False) and getattr(self, "_last_state", None):
            self._render_advanced(self._last_state)


    # -- selected tile trade-off ---------------------------------------- #
    def _build_detail(self) -> None:
        """Fixed skeleton for the selected-tile drill-down (updated in place)."""
        with self.detail:
            with ui.row().classes("items-center gap-2 flex-nowrap"):
                ui.label("SELECTED").classes(
                    "text-[10px] tracking-widest text-grey-5")
                self.d_img = _tile_img(0, self.style, 26)
                self.d_name = ui.label("").classes("text-sm font-medium")
                self.d_tags = ui.row().classes("items-center gap-1")
            with ui.column().classes("gap-0"):
                self.m_ev = Meter("EV", width=120, colour="#60a5fa")
                self.m_win = Meter("win", width=120, colour="#34d399")
                self.m_deal = Meter("deal-in", width=120, colour="#f87171")
                self.m_value = Meter("value", width=120, colour="#fbbf24")
            self.d_waits = ui.label("").classes("text-[11px] text-grey-4")
            self.d_blocks = ui.label("").classes("text-[10px] text-grey-5")
            self.d_deal = ui.label("").classes("text-[11px] text-grey-4")
            self.d_value = ui.label("").classes("text-[11px] text-grey-4")
            self.d_safety = ui.label("").classes("text-[11px] text-grey-5")
            self.d_support = ui.label("").classes("text-[10px] text-grey-6")

    def _render_detail(self, s: dict) -> None:
        if not getattr(self, "d_name", None):
            self._build_detail()
        show_details = bool(s.get("show_details", False))
        rows = self._ranked(s.get("ev"))
        if not rows:
            # a step without a decision (or a fresh seat) must not leave the
            # previous tile, its meters and its tags on screen
            for w in (self.d_name, self.d_waits, self.d_blocks, self.d_deal,
                      self.d_value, self.d_safety, self.d_support):
                w.set_text("")
            for w in (self.d_blocks, self.d_deal, self.d_value,
                      self.d_support):
                w.set_visibility(show_details)
            self.d_img.set_source(tile_url(0, self.style))
            self.d_tags.clear()
            self._d_tags = None
            for m in (self.m_ev, self.m_win, self.m_deal, self.m_value):
                m.render(0.0, "–")
            return
        observer = int(s.get("observer") or 0)
        sel = s.get("selected")

        def _row_key(r):
            disp = int(r.get("display_tile", r.get("tile", -1)))
            act = (r.get("action")
                   or ("riichi" if r.get("riichi_action") else "dama"))
            return f"{disp}:{act}"

        row = None
        if sel is not None:
            row = next((r for r in rows if _row_key(r) == str(sel)), None)
            if row is None and str(sel).isdigit():
                row = next((r for r in rows
                            if int(r.get("tile", -1)) == int(sel)), None)
        row = row or rows[0]
        tile = int(row.get("display_tile", row["tile"]))
        self.d_img.set_source(tile_url(tile, self.style))
        self.d_name.set_text(tile_long_label(tile))
        action = (row.get("action")
                  or ("riichi" if row.get("riichi_action") else "dama"))
        if (row.get("tenpai"), row.get("is_red"), row.get("safe_now"),
                row.get("safe_now_kind"), action) != getattr(self, "_d_tags",
                                                            None):
            self.d_tags.clear()
            with self.d_tags:
                if row.get("is_red"):
                    tag("red five", "fact")
                if self._riichi_option(rows):
                    tag("riichi" if str(action) == "riichi" else "dama",
                        "rule")
                if row.get("tenpai"):
                    tag("tenpai", "rule")
                if row.get("safe_now"):
                    tag("safe now · passed after riichi"
                        if row.get("safe_now_kind") == "passed"
                        else "safe now · genbutsu", "rule")
                if _ron_blocked(row):
                    tag("no yaku · riichi only", "rule")
            self._d_tags = (row.get("tenpai"), row.get("is_red"),
                            row.get("safe_now"), row.get("safe_now_kind"),
                            _ron_blocked(row), action)
        top_ev = max(abs(r.get("ev") or 0.0) for r in rows) or 1.0
        self.m_ev.render(abs(row.get("ev") or 0.0) / top_ev,
                         money(row.get("ev")))
        self.m_win.render(
            row.get("p_win"),
            f"{pct(row.get('p_win'))} (ron {pct(row.get('p_win_ron'))}"
            f" / tsumo {pct(row.get('p_win_tsumo'))})")
        # the *immediate* number is the headline: what can ron this tile now
        now = row.get("p_deal_now")
        self.m_deal.render(min(1.0, (now or 0.0) / 0.15),
                           f"{_pct_small(now, 2)} now"
                           f"  ·  {pct(row.get('p_deal_rest'))} to the end")
        model_now = row.get("p_deal_now_model")
        if row.get("safe_now"):
            self.d_deal.set_text(
                "deal now: 0 % by rule — this tile cannot be ronned")
        elif model_now is None:
            self.d_deal.set_text("")
        else:
            txt = (f"deal now: class table {_pct_small(now, 2)}"
                   f"  ·  model wait/ron heads {_pct_small(model_now, 2)}"
                   "   (two estimators of the same question; the EV uses the "
                   "class table)")
            if row.get("p_deal_now_flag") or (
                    now is not None
                    and float(model_now) > 2.0 * max(float(now), 1e-6)):
                txt += "   ⚠ the heads read substantially higher"
            if row.get("deal_now_single_copy"):
                txt += ("   ·  one unseen copy: exclusive allocation (not a "
                        "per-opponent product)")
            elif row.get("deal_now_ownership_gated"):
                txt += "   ·  honour ownership gate applied"
            sup = row.get("support") or {}
            if sup.get("cell_n") is not None and row.get("tenpai"):
                txt += (f"   ·  live cell n={int(sup.get('cell_n') or 0)}"
                        f" ({sup.get('cell_source') or '?'};"
                        f" fade {int(sup.get('fade_n') or 0)})")
            lv = row.get("loss")
            if lv:
                src = (row.get("loss_meta") or {}).get("source")
                txt += f"   ·  cost if it happens {money(lv)}"
                if src and src != "book":
                    txt += f" (measured, n={int((row['loss_meta'] or {}).get('n') or 0)})"
            self.d_deal.set_text(txt)
        hv = row.get("hand_value") or {}
        exact = exact_value(row)
        if not hv and exact is None:
            self.d_value.set_text("")
        else:
            val = exact if exact is not None else hv.get("value_ron")
            bits = [f"value {money(val)} if it completes"]
            used = int(hv.get("dora_used") or 0)
            if used:
                bits.append(f"{used} dora/aka in use")
            if exact is None and int(hv.get("floating_dora") or 0):
                bits.append(f"{int(hv['floating_dora'])} floating (dead weight)")
            if hv.get("archetype") and hv["archetype"] != "overall":
                bits.append(str(hv["archetype"]))
            if hv.get("value_plan") or hv.get("best_plan"):
                plan_name = hv.get("value_plan") or hv.get("best_plan")
                plan_han = (hv.get("value_plan_han")
                            if hv.get("value_plan") else hv.get("best_han"))
                plan_need = (hv.get("value_plan_need")
                             if hv.get("value_plan") else None)
                plan_bits = [f"plan {plan_name}"]
                if plan_han:
                    plan_bits.append(f"{int(plan_han)} han")
                if plan_need is None:
                    plans = hv.get("plans") or []
                    plan_need = (int(plans[0].get("need") or 0) if plans
                                 else None)
                if plan_need is not None:
                    plan_bits.append(f"{int(plan_need)} away")
                bits.append(" ".join(plan_bits))
            pp = row.get("plan_probs") or {}
            if pp:
                top = sorted(pp.items(), key=lambda kv: -kv[1])[:3]
                bits.append("plans " + " · ".join(
                    f"{k} {100.0 * float(v):.0f}%" for k, v in top))
            # M19: the EV applied the **yaku** delta; dora/aka are already in
            # the measured win payment.  Showing the total projection as "Δ"
            # claimed +975 was applied at game 558235 when the applied amount
            # was the ~+195 yaku part.
            d = float(hv.get("delta_points") or 0.0)
            yd = float(hv.get("yaku_delta_points") or 0.0)
            if hv.get("delta_applied") and abs(yd) >= 1.0:
                bits.append(f"Δ applied {money(yd)} (yaku part; dora priced "
                            "separately)")
                if abs(d - yd) >= 1.0:
                    bits.append(f"total projection Δ {money(d)}")
            elif abs(d) >= 1.0:
                bits.append(f"Δ {money(d)} vs the other candidates"
                            + ("" if hv.get("delta_applied")
                               else " (not applied: exact value in use)"))
            elif abs(yd) >= 1.0:
                bits.append(f"yaku part {money(yd)}")
            if hv.get("yaku_possible") is False:
                bits.append("no yaku path")
            vc = hv.get("value_calibration") or {}
            if vc.get("factor") is not None:
                # M8.5: the projection is scaled to the measured level of its
                # dora bucket -- say so, with the support behind the factor
                bits.append(f"calibrated ×{float(vc['factor']):.2f}"
                            f" ({int(vc.get('n') or 0)} wins)")
            self.d_value.set_text("  ·  ".join(bits))
        pv = candidate_value(row)
        self.m_value.render(
            min(1.0, float(pv or 0.0) / 12000.0),
            f"{money(pv)} if it completes" if pv is not None else "–")
        waits = row.get("waits") or {}
        self.d_waits.set_text(
            ("waits " + (", ".join(waits.get("names") or []) or "–")
             + f"  ·  {waits.get('unseen', 0)} unseen  ·  "
             f"P(a live copy) {pct(waits.get('p_at_least_one'))}")
            if waits else "")
        blk = row.get("block") or {}
        if blk:
            after = blk.get("blocks_after") or {}
            bits = [
                "tile logic: "
                + f"{int(after.get('groups') or 0)} groups · "
                + f"{int(after.get('taatsu') or 0)} joints · "
                + f"{int(after.get('pairs') or 0)} pairs · "
                + f"{int(after.get('isolated') or 0)} isolated",
                f"breaks {blk.get('breaks') or '?'}"
                + (f" ({blk.get('break_subtype')})"
                   if blk.get("break_subtype") else ""),
            ]
            if blk.get("special_after"):
                bits.append(f"special {blk.get('special_after')}")
            ranking = (s.get("ev") or {}).get("ranking") or {}
            if ranking.get("five_blocks"):
                bits.append("five-block hand: EV order; shape breaks ties")
            elif ranking.get("five_blocks_count") \
                    and not ranking.get("five_blocks_quality"):
                bits.append("five blocks but weak joints: early book order")
            resx = row.get("resolution") or {}
            dc = row.get("develop_cell") or {}
            if resx.get("low_resolution") and "fine" not in str(
                    dc.get("source") or ""):
                bits.append("coarse develop cell: the 'fine measured table' "
                            "setting prices the exact ukeire/block")
            if row.get("selected_by") == "mechanical_early":
                bits.append("early tile-logic order; the EV is still shown")
            elif row.get("selected_by") == "mechanical":
                bits.append(f"chosen in a {int(row.get('tie_size') or 1)}-way "
                            f"EV tie by tile logic")
            elif row.get("selected_by") == "hiso_tie":
                bits.append(f"chosen in a {int(row.get('tie_size') or 1)}-way "
                            f"EV tie by isolated-first + exact ukeire")
            elif row.get("selected_by") in ("shape", "shape_lookahead"):
                bits.append(f"chosen in a {int(row.get('tie_size') or 1)}-way "
                            f"EV tie by the book shape key"
                            + (" (two-step)" if row.get("selected_by") ==
                               "shape_lookahead" else ""))
            elif row.get("selected_by") == "placement":
                alt = row.get("placement_ev_pick") or {}
                bits.append(
                    "chosen by the placement objective (E[uma])"
                    + (f"; EV tie-break pick was {alt.get('name')}"
                       if alt.get("name") else ""))
            # M27 Phase 4 (shipped): a second live yakuhai unit is worth one
            # more han in the shape value factor, so say it when it decides a
            # band (S1: the East pair next to the confirmed South pon).
            _yn = _yakuhai_unit_note(row)
            if _yn:
                bits.append(_yn)
            if row.get("mechanical_rank"):
                bits.append(f"mechanical #{int(row['mechanical_rank'])}")
            tb = row.get("tiebreak") or {}
            if tb:
                kind = str(tb.get("kind") or "wall")
                bits.append(
                    f"wall {float(tb.get('wall_support') or 0):.2f} copies "
                    f"({kind})")
                if tb.get("win_rate") is not None:
                    bits.append(f"win rate {pct(tb.get('win_rate'))}")
            hv = row.get("hand_value") or {}
            if hv.get("dora_potential"):
                bits.append(
                    f"dora potential {float(hv.get('dora_potential') or 0):.2f}"
                    f" (+{money(hv.get('dora_potential_points') or 0)})")
            oy = hv.get("open_yaku") or {}
            if oy and (oy.get("status") or oy.get("closed_alternative")):
                bits.append(_open_yaku_label(oy))
            pr = row.get("placement") or {}
            if pr.get("available") and str(row.get("rank_objective")) in (
                    "placement", "blend"):
                bits.append(f"E[uma] {money(pr.get('e_uma'))}")
                pra = pr.get("p_rank") or []
                if len(pra) == 4:
                    bits.append("P(rank) " + " ".join(
                        f"{_RANK_ORD[i]} {100.0 * float(x):.0f}%"
                        for i, x in enumerate(pra)))
            self.d_blocks.set_text("  ·  ".join(bits))
        else:
            self.d_blocks.set_text("")
        safety = row.get("safety") or []
        if safety:
            bits = []
            for sp in safety:
                rel = sp.get("rel")
                name = (REL_NAMES[int(rel) % 4] if rel is not None
                        else str(sp.get("seat")))
                cls = str(sp.get("label") or sp.get("class") or "")
                if not cls:
                    cls = "?"
                note = sp.get("route_note")
                p = float(sp.get("p") or 0.0)
                w = sp.get("weight")
                suffix = f" ({note})" if note else ""
                if cls == "genbutsu":
                    # rule fact: either in that opponent's river, or passed by
                    # somebody after they declared riichi (frozen hand)
                    kind = ("passed after riichi"
                            if sp.get("genbutsu_kind") == "passed"
                            else "in their river")
                    bits.append(f"{name} genbutsu ({kind}, 0 %)")
                elif sp.get("rule_zero"):
                    bits.append(f"{name} 4-visible honour (0 %, rule)")
                elif sp.get("riichi"):
                    bits.append(f"{name} riichi {cls} {_pct_small(p, 2)}"
                                f"{suffix}")
                elif w is not None:
                    # dama / called: the class rate enters weighted by P(tenpai)
                    bits.append(f"{name} {cls} {pct(w, 0)}×{pct(sp.get('q'), 1)}"
                                f"={_pct_small(p, 2)}{suffix}")
                else:
                    bits.append(f"{name} {cls} {_pct_small(p, 2)}{suffix}")
            txt = "this discard vs: " + "  ·  ".join(bits)
        else:
            txt = "this discard vs: nobody is tenpai enough to price"
        if not s.get("is_current"):
            step_no = s.get("panel_step")
            if step_no is not None:
                txt += f"   (step {int(step_no) + 1})"
        self.d_safety.set_text(txt)
        sup = row.get("support") or {}
        if sup:
            bits = [f"support: {sup.get('variant')}, n_min {sup.get('n_min')}"]
            if sup.get("cell_n") is not None:
                bits.append(f"live cell n={int(sup.get('cell_n') or 0)}"
                            f" ({sup.get('cell_source') or '?'})")
            if sup.get("low_support"):
                bits.append(f"thin: fade {int(sup.get('fade_n') or 0)}")
            self.d_support.set_text("  ·  ".join(bits))
        else:
            self.d_support.set_text("")
        note = _reach_note(row)
        if note:
            self.d_support.set_text(
                (self.d_support.text + "  ·  " if self.d_support.text else "")
                + note)
        live_note = _live_note(row)
        if live_note:
            self.d_support.set_text(
                (self.d_support.text + "  ·  " if self.d_support.text else "")
                + live_note)
        chiitoi_note = _chiitoi_note(row)
        if chiitoi_note:
            self.d_support.set_text(
                (self.d_support.text + "  ·  " if self.d_support.text else "")
                + chiitoi_note)
        split_note = _split_note(row)
        if split_note:
            self.d_support.set_text(
                (self.d_support.text + "  ·  " if self.d_support.text else "")
                + split_note)
        # make the provenance explicit when the panel is showing an older
        # decision (the numbers above belong to that step, not to this one)
        if not s.get("is_current"):
            step_no = s.get("panel_step")
            if step_no is not None:
                self.d_support.set_text(
                    (self.d_support.text + "  ·  " if self.d_support.text
                     else "") + f"as of step {int(step_no) + 1}")
        # M36: the technical provenance lines are opt-in (settings switch,
        # default OFF); the per-player ``this discard vs:`` breakdown and the
        # waits line stay visible.
        for w in (self.d_blocks, self.d_deal, self.d_value, self.d_support):
            w.set_visibility(show_details)


    # -- threat strip ---------------------------------------------------- #
    def _render_threats(self, s: dict) -> None:
        danger = s.get("danger") or {}
        ev = s.get("ev") or {}
        safety = (ev or {}).get("safety") or {}
        sig = (id(danger), id(ev), s.get("store_rev"),
               bool(s.get("show_details", False)))
        if sig == getattr(self, "_threat_sig", None):
            return
        self._threat_sig = sig
        self.threats.clear()
        if not danger.get("available"):
            with self.threats:
                ui.label("threat model unavailable").classes(
                    "text-[11px] text-grey-5")
            return
        pay = danger.get("pay") or {}
        tenpai_live = danger.get("tenpai") or [0, 0, 0]
        tenpai = danger.get("tenpai_shape") or tenpai_live
        dead_risk = danger.get("dead_wait_risk") or [0.0] * 3
        regimes = danger.get("regime") or ["concealed"] * 3
        sources = danger.get("tenpai_source") or ["model"] * 3
        opps = danger.get("opponents") or []
        sops = safety.get("opponents") or []
        with self.threats:
            ui.label("OPPONENTS").classes(
                "text-[10px] tracking-widest text-grey-5")
            for z in range(3):
                o = opps[z] if z < len(opps) else {}
                waits = ", ".join(tile_label(k) for k in
                                  (o.get("wait_top") or [])[:3]) or "–"
                with ui.row().classes("items-center gap-2 flex-nowrap"):
                    ui.label(REL_NAMES[z + 1]).classes(
                        "text-[11px] text-grey-4 w-[58px] shrink-0")
                    tp = ui.label(pct(tenpai[z])).classes(
                        "text-[11px] font-medium w-[50px]")
                    if "4 melds" in str(sources[z]):
                        tp.tooltip(
                            "tanki shape by rule; live wait "
                            f"{pct(tenpai_live[z])} "
                            f"(dead-wait risk {pct(dead_risk[z])})")
                    if str(sources[z]).startswith("rule"):
                        tag("rule", "rule")
                    else:
                        tag(str(regimes[z]), "belief")
                    ui.label(f"waits {waits}").classes(
                        "text-[11px] text-grey-4")
                    if pay:
                        pz = (pay.get("opponents") or [{}] * 3)[z]
                        band = pz.get("band") or [None, None, None]
                        if pz.get("e_pay") is None:
                            ui.label("no ron risk (this tile)").classes(
                                "text-[11px] text-grey-6")
                        else:
                            ui.label(
                                f"E[pay] {money(pz.get('e_pay'))} "
                                f"[{money(band[0])}, {money(band[2])}]  ·  "
                                f"P(mangan+) {pct(pz.get('p_mangan_plus'))}"
                            ).classes("text-[11px] text-grey-5")
                if sops:
                    sz = sops[z] if z < len(sops) else {}
                    txt = safety_line(sz, bool(s.get("show_details")))
                    with ui.row().classes(
                            "items-center gap-2 flex-nowrap pl-[58px]"):
                        ui.label(txt).classes("text-[10px] text-grey-6")
                        if sz.get("no_safe_tiles"):
                            tag("NO SAFE TILES", "danger")
                        elif sz.get("low_support") and s.get("show_details"):
                            tag("thin", "belief")
                        if sz.get("warning"):
                            ui.label(str(sz.get("warning"))).classes(
                                "text-[10px] text-red-400")
            if sops and s.get("show_details"):
                sup = safety.get("support") or {}
                ui.label(
                    "safety = 100 x P(no deal-in for the rest of the round | "
                    "that opponent is tenpai and we fold with this hand); the "
                    "displayed score uses the raw survival product when no "
                    "rule-safe tile is held (min(calibrated, raw)), so a "
                    "no-safe position cannot read ~85"
                ).classes("text-[10px] text-grey-6")
                if sup.get("variant"):
                    ui.label(
                        f"safety model: {sup.get('variant')}, n_min "
                        f"{sup.get('n_min')}"
                        + (", calibrated" if sup.get("calibrated") else "")
                        + (", inventory map"
                           if sup.get("inventory_calibration") else "")
                    ).classes("text-[10px] text-grey-6")

    # -- advanced tables ------------------------------------------------- #
    def _render_regions(self, belief: dict) -> None:
        """Who holds this tile -- the allocation across the three hands."""
        k = int(self._tile_pick) % 34
        hands = belief.get("m_hands") or [[0.0] * 34] * 3
        prior = belief.get("m0_hands") or [[0.0] * 34] * 3
        p1h = belief.get("p_ge1_hands") or [[None] * 34] * 3
        wall = belief.get("m_wall") or [0.0] * 34
        wall0 = belief.get("m0_wall") or [0.0] * 34
        p1w = belief.get("p_ge1") or [None] * 34
        caps = belief.get("caps") or []
        unseen = belief.get("unseen34") or [None] * 34
        rows = []
        for z in range(3):
            exp = float(hands[z][k])
            pri = float(prior[z][k])
            rows.append({
                "who": REL_NAMES[z + 1],
                "exp": f"{exp:.2f}",
                "prior": f"{pri:.2f}",
                "delta": f"{exp - pri:+.2f}",
                "p1": pct(p1h[z][k], 0) if z < len(p1h) else "–",
                "cap": (str(caps[z]) if z < len(caps) else "–"),
            })
        exp, pri = float(wall[k]), float(wall0[k])
        rows.append({
            "who": "hidden wall",
            "exp": f"{exp:.2f}", "prior": f"{pri:.2f}",
            "delta": f"{exp - pri:+.2f}", "p1": pct(p1w[k], 0),
            "cap": (str(caps[3]) if len(caps) > 3 else "–"),
        })
        self.region_table.rows = rows
        total = sum(float(hands[z][k]) + 0.0 for z in range(3)) + exp
        self.region_note.set_text(
            f"{tile_long_label(k)}: {unseen[k]} unseen in total, allocated "
            f"{total:.2f} copies over the four hidden regions "
            f"(capacity prior: "
            f"{sum(float(prior[z][k]) for z in range(3)) + pri:.2f})")

    def _on_tile_pick(self, value) -> None:
        try:
            self._tile_pick = int(value) % 34
        except (TypeError, ValueError):
            return
        belief = ((self._last_state or {}).get("belief") or {})
        if belief:
            self._render_regions(belief)

    def _on_belief_row(self, e) -> None:
        """Clicking a belief table row drives the 'who holds it' selector."""
        try:
            row = e.args[1] if isinstance(e.args, (list, tuple)) else e.args
            k = int(row.get("k", -1))
        except Exception:                            # pragma: no cover
            return
        if 0 <= k < 34 and getattr(self, "tile_select", None) is not None:
            self.tile_select.value = k     # fires _on_tile_pick

    def _render_advanced(self, s: dict) -> None:
        if not getattr(self.adv, "value", False):
            return          # only filled while the section is open
        belief = s.get("belief") or {}
        concepts = s.get("concepts") or {}
        danger = s.get("danger") or {}
        unseen = belief.get("unseen34") or [None] * 34
        wall = belief.get("m_wall") or [0.0] * 34
        delta = belief.get("delta") or [None] * 34
        p1 = belief.get("p_ge1") or [0.0] * 34
        self.belief_table.rows = [{
            "k": k,
            "tile": tile_label(k),
            "unseen": unseen[k],
            "wall": round(float(wall[k]), 2),
            "delta": (f"{float(delta[k]):+.2f}" if delta[k] is not None
                      else None),
            "p1": pct(p1[k], 0),
        } for k in range(34)]
        if belief.get("m_hands"):
            self._render_regions(belief)

        tenpai = concepts.get("tenpai") or [None] * 3
        shanten = concepts.get("shanten_mode") or [None] * 3
        self.concept_table.rows = [{
            "who": REL_NAMES[z + 1],
            "tenpai": pct(tenpai[z]),
            "shanten": ("–" if shanten[z] is None else str(shanten[z])),
            "honitsu": pct((concepts.get("honitsu") or [None] * 3)[z]),
            "toitoi": pct((concepts.get("toitoi_ok") or [None] * 3)[z]),
            "chiitoi": (f"{float((concepts.get('chiitoi') or [0] * 3)[z]):.1f}"),
            "yakuhai": pct((concepts.get("yakuhai_display")
                            or [None] * 3)[z]),
        } for z in range(3)]

        pay = danger.get("pay") or {}
        if pay:
            rows = []
            for z in range(3):
                pz = (pay.get("opponents") or [{}] * 3)[z]
                band = pz.get("band") or [None, None, None]
                rows.append({
                    "who": REL_NAMES[z + 1],
                    "regime": (danger.get("regime") or ["–"] * 3)[z],
                    "epay": money(pz.get("e_pay")),
                    "band": f"{money(band[0])} – {money(band[2])}",
                    "mangan": pct(pz.get("p_mangan_plus")),
                })
            self.pay_table.rows = rows
        else:
            self.pay_table.rows = []
