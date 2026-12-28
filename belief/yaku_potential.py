"""General yaku-plan value potential.

The pre-M8.6 value projection was a seven-entry book lookup
(``overall`` / ``riichi`` / ``honitsu_open`` / ``toitoi_open`` /
``tanyao_open`` / ``yakuhai``).  It could not tell a double East from a
dragon, a pair that keeps a suuankou path from one that kills it, or a
straight hand from a toitoi hand, because those distinctions are not
archetypes -- they are **yaku plans**.

This module builds every plan the
hand can still reach, where a plan is one rule-defined yaku family:

* the exact scoring han (double East is 2, seat/round wind 1, dragon 1; open
  versus closed han for ittsu / honitsu / chinitsu / sanshoku / chanta),
* a tile distance ``need`` (how many draws/removals complete the pattern),
* the live copies of the tiles it still needs (public ``r34``),
* a **credibility** in ``[0, 1]`` -- an explicit distance proxy, *not* a win
  probability,
* the exact points from ``ownvalue.score_bundle`` at a representative fu.

The hand's value is the best credible plan, mixed with a minimum-yaku
baseline.  The output is a projection, exactly like the M8.4 layer it
replaces: ``source`` says so and the EV consumes only the **zero-mean
difference** across the candidate discards.

No model, no scan, no privileged information: the hand is the observer's own,
the dora indicators and the unseen counts are public, and the round meta gives
the seat / round wind (so double South and double West work in extension
rounds, not only double East).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from . import paths  # noqa: F401  (sys.path bootstrap)
from .ownvalue import score_bundle

__all__ = [
    "PLAN_HAN", "honour_han", "plan_specs", "value_projection",
    "open_yaku_status", "OPEN_YAKU_RANK", "load_yakuhai_table", "yakuhai_cell",
    "lookup_yakuhai_cred", "calibrated_yakuhai_cred", "YAKUHAI_CRED",
    "load_plan_base_rates", "prior_capped_credibility", "PLAN_BASE_RATE",
    "PLAN_PRIOR", "PLAN_PRIOR_FAMILIES", "PLAN_PRIOR_LIFT", "PLAN_PRIOR_SCOPE",
    "PLAN_PRIOR_TABLE_ON", "prior_in_scope", "HEAD_FAMILIES", "PLAN_ADDITIVE",
    "PLAN_ADDITIVE_ON", "PLAN_M32_ON", "M32_FAMILIES", "m32_enabled",
    "load_plan_prior", "lookup_plan_prior", "plan_cell", "PLAN_PRIOR_TABLE",
]

#: plan family -> (closed han, open han).  Yakuman are all 13.
#:
#: M3.2 appends the four common yaku the value layer could not price before
#: (pinfu / iipeikou / ryanpeikou / shousangen).  They are appended at the end
#: so the first :data:`HEAD_FAMILIES` entries -- the 21-wide taxonomy the
#: trained plan head was built on -- keep their indices.
PLAN_HAN = {
    "yakuhai": (1, 1),          # per honour; a double wind is 2, see honour_han
    "toitoi": (2, 2),
    "sanankou": (2, 2),
    "suuankou": (13, 0),        # closed only
    "ittsuu": (2, 1),
    "honitsu": (3, 2),
    "chinitsu": (6, 5),
    "tanyao": (1, 1),
    "chiitoi": (2, 0),          # closed only
    "sanshoku": (2, 1),
    "sanshoku_doukou": (2, 2),
    "chanta": (2, 1),
    "junchan": (3, 2),
    "kokushi": (13, 0),         # closed only
    "tsuuiisou": (13, 13),
    "chinroutou": (13, 13),
    "ryuuiisou": (13, 13),
    "daisangen": (13, 13),
    "shousuushii": (13, 13),
    "daisuushii": (13, 13),
    "suukantsu": (13, 13),
    # --- M3.2: common yaku absent from the pre-M3.2 plan taxonomy ----------
    "pinfu": (1, 0),            # closed only
    "iipeikou": (1, 0),         # closed only
    "ryanpeikou": (3, 0),       # closed only
    "shousangen": (2, 2),
}


#: The 21 rule families the trained plan head (``n_plans=21``) predicts.
#: ``plan_labels`` exposes exactly this tuple so every existing checkpoint and
#: ``plan_calibration.json`` keeps loading; the four M3.2 families are served
#: by the rule/value layer only (no retrain).  Deliberately a literal, not a
#: slice: the head's label order is a frozen contract.
HEAD_FAMILIES = (
    "yakuhai", "toitoi", "sanankou", "suuankou", "ittsuu", "honitsu",
    "chinitsu", "tanyao", "chiitoi", "sanshoku", "sanshoku_doukou",
    "chanta", "junchan", "kokushi", "tsuuiisou", "chinroutou", "ryuuiisou",
    "daisangen", "shousuushii", "daisuushii", "suukantsu",
)

#: Families priced with a **baseline-yaku increment** in the served mix.
#:
#: ``_BASE_HAN`` is 1 han at 30 fu, so a 1-han plan (pinfu / iipeikou / tanyao)
#: produces ``value == base`` and contributes exactly zero to the mixture.
#: When ``BELIEF_PLAN_ADDITIVE=1`` the served value of these families is
#: computed at ``han + bonus`` -- the value of *having a yaku at all* -- while
#: the legacy ``plans`` / ``best_*`` / ``value_class`` keys stay untouched.
PLAN_ADDITIVE = {"pinfu": 1, "iipeikou": 1}

#: M3.2b: serve the additive baseline-yaku increment.  Off by default until the
#: book / oracle / Tenhou gates pass (the probe measured a noisy +1 row).
PLAN_ADDITIVE_ON = os.environ.get("BELIEF_PLAN_ADDITIVE", "0") != "0"

#: M3.2b: let the four new families enter the value mix at all.  Off by default:
#: with riichi a 1-han pinfu/iipeikou plan becomes a 2-han plan and would change
#: the served level even without the additive increment, so flag-off must stay
#: bit-identical.  ``BELIEF_PLAN_ADDITIVE=1`` implies this.
PLAN_M32_ON = os.environ.get("BELIEF_PLAN_M32", "0") != "0"

#: the four M3.2 families (closed-only for the first three)
M32_FAMILIES = frozenset(("pinfu", "iipeikou", "ryanpeikou", "shousangen"))


def m32_enabled() -> bool:
    """True when the M3.2 families may enter the served/legacy value mix."""
    return bool(PLAN_M32_ON or PLAN_ADDITIVE_ON)


#: representative fu per family (only used to turn han into points)
PLAN_FU = {
    "yakuhai": 40, "toitoi": 40, "sanankou": 40, "suuankou": 40,
    "ittsuu": 30, "honitsu": 30, "chinitsu": 30, "tanyao": 30,
    "chiitoi": 25, "sanshoku": 30, "sanshoku_doukou": 40,
    "chanta": 30, "junchan": 30,
    "kokushi": 40, "tsuuiisou": 40, "chinroutou": 40, "ryuuiisou": 40,
    "daisangen": 40, "shousuushii": 40, "daisuushii": 40, "suukantsu": 40,
    # M3.2
    "pinfu": 30, "iipeikou": 30, "ryanpeikou": 30, "shousangen": 40,
}

_YAKUMAN = frozenset(("suuankou", "kokushi", "tsuuiisou", "chinroutou",
                      "ryuuiisou", "daisangen", "shousuushii", "daisuushii",
                      "suukantsu"))
_KAN_KINDS = frozenset(("kan_open", "kan_added", "kan_closed"))
_MELD_TRIPLET_KINDS = frozenset(("pon", "kan_open", "kan_added", "kan_closed"))
_TERMINAL_HONOUR = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
_TERMINAL_NUMBER = (0, 8, 9, 17, 18, 26)
_RYUUII = frozenset((19, 20, 21, 23, 25, 31))     # 2s 3s 4s 6s 8s hatsu

#: distance -> credibility temperature.  ``exp(-need / T)``; a lower T makes
#: plans less credible and therefore less dominant in the mixture.
_T = 1.5
_YAKUMAN_CAP = 0.25
_MAX_HAN = 13
_BASE_HAN = 1
_BUCKETS = (("13+", 13), ("8-12", 8), ("5-7", 5), ("3-4", 3), ("1-2", 1))

#: M15: the data-driven yakuhai completion table is opt-in until its own A/B.
#: ``BELIEF_YAKUHAI_CRED=1`` turns it on; the default keeps the distance proxy
#: byte-identical to the pre-M15 behaviour.
YAKUHAI_CRED = os.environ.get("BELIEF_YAKUHAI_CRED", "0") != "0"
_YAKUHAI_TABLE_PATH = Path(__file__).with_name("config") / "m15_yakuhai_cred.json"
_YAKUHAI_CACHE: dict = {}

#: M3.0: base-rate cap for vertical / yakuman plans.  The distance proxy gives
#: every family the same ``exp(-need/1.5)`` curve, but the measured
#: ``P(yaku | win)`` spans four orders of magnitude (suuankou 0.039 %, tanyao
#: 22.1 %).  The cap limits a non-guaranteed plan's served credibility to
#: ``base_rate * PLAN_PRIOR_LIFT[need]`` (M3.0) or the fitted table (M3.1,
#: ``BELIEF_PLAN_PRIOR_TABLE=1``).  The cap acts only on the served value mix
#: (``value_plan`` / ``value_*``); the legacy ``plans`` / ``best_*`` /
#: ``value_class`` keys stay bit-identical for the scan and gates.
#:
#: **On by default** after the 2026-11-25 gates: book clean 335 -> 349, oracle
#: served regret 223.0 -> 209.1, Tenhou served top-1 unchanged (mean regret
#: +0.05 model points, no slice beyond the 1 pp no-regression rule).
#: ``BELIEF_PLAN_PRIOR=0`` is the control.
PLAN_PRIOR = os.environ.get("BELIEF_PLAN_PRIOR", "1") != "0"

#: Families whose distance proxy is replaced by the measured base-rate cap.
#: These are the vertical plans and every yakuman; suit / honour plans are left
#: on the proxy until a family-specific lift is fitted (M3.1).
PLAN_PRIOR_FAMILIES = frozenset((
    "suuankou", "sanankou", "toitoi", "chiitoi",
    "kokushi", "tsuuiisou", "chinroutou", "ryuuiisou", "daisangen",
    "shousuushii", "daisuushii", "suukantsu",
))

#: Maximum conditional lift over the unconditional ``P(yaku | win)``.  A
#: 1-away plan in a live hand can be tens of times more likely than the
#: average winning hand; a 4-away tail can be at most about twice as likely.
#: ``need`` 0 is a guaranteed plan and never reaches this table.
PLAN_PRIOR_LIFT = {1: 30.0, 2: 10.0, 3: 4.0, 4: 2.0}

_PLAN_BASE_RATE_PATH = Path(__file__).with_name("config") / "plan_base_rates.json"
_PLAN_BASE_RATE_CACHE: dict = {}

#: level order of the fitted table (richest cell first, pooled pair last)
_YK_LEVELS = (("cell", 5), ("no_mode", 4), ("no_live", 3), ("no_sh", 2),
              ("no_turn", 1), ("pair", 0))


def load_yakuhai_table(path=None) -> dict | None:
    """Load the fitted completion table (cached).  ``None`` if absent."""
    key = str(path or _YAKUHAI_TABLE_PATH)
    if key in _YAKUHAI_CACHE:
        return _YAKUHAI_CACHE[key]
    try:
        with open(key) as f:
            table = json.load(f) or {}
    except (OSError, ValueError):
        table = None
    _YAKUHAI_CACHE[key] = table
    return table


def load_plan_base_rates(path=None) -> dict:
    """Load the measured ``P(yaku | win)`` priors (cached).

    Returns ``{family: rate}`` with non-numeric / missing families omitted
    (``sanshoku_doukou`` is ``null`` in the source table and therefore keeps
    the distance proxy).  A missing or malformed file returns ``{}`` so the
    caller falls back to the pre-M3.0 behaviour.
    """
    key = str(path or _PLAN_BASE_RATE_PATH)
    if key in _PLAN_BASE_RATE_CACHE:
        return _PLAN_BASE_RATE_CACHE[key]
    try:
        with open(key) as f:
            raw = json.load(f) or {}
        rates = raw.get("rates") if isinstance(raw, dict) else None
        table = {str(k): float(v) for k, v in (rates or {}).items()
                 if isinstance(v, (int, float))}
    except (OSError, ValueError, TypeError, AttributeError):
        table = {}
    _PLAN_BASE_RATE_CACHE[key] = table
    return table


#: The loaded table (one read at import; callers may monkeypatch it in tests).
PLAN_BASE_RATE = load_plan_base_rates()

_PLAN_PRIOR_PATH = Path(__file__).with_name("config") / "plan_prior.json"
_PLAN_PRIOR_CACHE: dict = {}


def load_plan_prior(path=None) -> dict | None:
    """Load the M3.1 fitted plan prior (cached).  ``None`` if absent."""
    key = str(path or _PLAN_PRIOR_PATH)
    if key in _PLAN_PRIOR_CACHE:
        return _PLAN_PRIOR_CACHE[key]
    try:
        with open(key) as f:
            table = json.load(f) or {}
    except (OSError, ValueError, TypeError):
        table = None
    _PLAN_PRIOR_CACHE[key] = table if table else None
    return _PLAN_PRIOR_CACHE[key]


PLAN_PRIOR_TABLE = load_plan_prior()

#: lookup levels, most specific first (``cell`` is the fitted cell key)
_PLAN_PRIOR_LEVELS = ("need_sh_live", "need_sh", "need", "pooled")


def _live_bin(r34, required) -> str:
    """``0`` / ``1`` / ``2`` / ``3+`` of the plan's scarcest required tile."""
    if r34 is None:
        return "na"
    live = np.asarray(r34, dtype=np.float64).reshape(-1)
    req = [int(t) for t in (required or ())]
    if not req:
        return "na"
    vals = [float(live[t]) if 0 <= t < live.size else 0.0 for t in req]
    n = int(min(vals)) if vals else 0
    return "0" if n <= 0 else "1" if n == 1 else "2" if n == 2 else "3+"


def plan_cell(p: dict, r34=None, shanten=None, *, live_bin=None) -> dict:
    """The serving cell of one plan for the M3.1 prior table."""
    need = max(0, int(p.get("need") or 0))
    sh_bin = ("na" if shanten is None
              else str(min(max(int(shanten), 0), 5)))
    if live_bin is None:
        live_bin = _live_bin(r34, p.get("required") or ())
    return {"family": str(p.get("family")), "need": need,
            "sh_bin": sh_bin, "live_bin": str(live_bin)}


def lookup_plan_prior(table: dict | None, cell: dict) -> tuple:
    """Most specific supported fitted cell -> (posterior, level, key, row).

    Returns ``(None, None, None, None)`` when the table is absent or has no
    supported cell for the family.
    """
    if not table:
        return (None, None, None, None)
    fam = (table.get("families") or {}).get(str(cell.get("family"))) or {}
    if not fam:
        return (None, None, None, None)
    levels = fam.get("levels") or {}
    keys = {
        "need_sh_live": f"{cell['need']}|{cell['sh_bin']}|{cell['live_bin']}",
        "need_sh": f"{cell['need']}|{cell['sh_bin']}",
        "need": str(cell["need"]),
        "pooled": "",
    }
    for name in _PLAN_PRIOR_LEVELS:
        key = keys[name]
        row = (levels.get(name) or {}).get(key) if key else fam.get("pooled")
        if not row:
            continue
        if not row.get("supported", True):
            continue
        post = row.get("posterior")
        if post is None:
            continue
        return (float(post), name, key, row)
    return (None, None, None, None)


#: M3.1b: which families the fitted table may cap.  ``vertical`` keeps the
#: M3.0 population (vertical + yakuman) and is the measured default; ``all`` is
#: the A/B arm.  The fitted suit/honour rows are still in the table.
PLAN_PRIOR_SCOPE = os.environ.get("BELIEF_PLAN_PRIOR_SCOPE", "vertical")

#: M3.1: serve the fitted table.  Off by default: the held-out label gate
#: passes, but the 786-row book A/B is -1 row vs the M3.0 vertical LIFT cap, so
#: ``BELIEF_PLAN_PRIOR=1`` keeps the measured M3.0 ceiling.  Turn both on
#: (``BELIEF_PLAN_PRIOR_TABLE=1``) for the M3.1 arm.
PLAN_PRIOR_TABLE_ON = os.environ.get(
    "BELIEF_PLAN_PRIOR_TABLE", "0") != "0"


def prior_in_scope(family) -> bool:
    """True when the fitted table may cap ``family`` under the current scope."""
    return (str(PLAN_PRIOR_SCOPE).lower() == "all"
            or str(family) in PLAN_PRIOR_FAMILIES)


def prior_capped_credibility(p: dict, cred: float, base_rates=None, *,
                             table=None, shanten=None, r34=None,
                             live_bin=None) -> float:
    """Apply the M3.1 fitted prior (or the M3.0 base-rate cap) to one plan.

    The fitted table is the primary ceiling: ``min(cred, P(f|win, need, sh,
    live))``.  A guaranteed plan is a rule fact and is never capped.  When the
    table has no row for the family the M3.0 ceiling
    ``P(yaku | win) * PLAN_PRIOR_LIFT[need]`` is used for
    :data:`PLAN_PRIOR_FAMILIES`; other families keep the distance proxy.

    ``table={}`` forces the M3.0 fallback (the A/B / backwards-compatibility
    path).  ``table=None`` uses :data:`PLAN_PRIOR_TABLE`.
    """
    fam = str(p.get("family"))
    if p.get("guaranteed"):
        return float(cred)
    if p.get("cred_cal"):
        # M15's measured yakuhai completion table already produced a
        # calibrated probability; capping it again with a second prior is a
        # double shrink.
        return float(cred)
    if not prior_in_scope(fam):
        # M3.0 population only: the measured A/B is neutral/negative when the
        # fitted ceiling is applied to the suit/honour families as well.
        return float(cred)
    tbl = (table if table is not None
           else (PLAN_PRIOR_TABLE if PLAN_PRIOR_TABLE_ON else None))
    cell = plan_cell(p, r34, shanten, live_bin=live_bin)
    post, _level, _key, _row = lookup_plan_prior(tbl, cell)
    if post is not None:
        return float(min(float(cred), float(post)))
    if fam not in PLAN_PRIOR_FAMILIES:
        return float(cred)
    rates = PLAN_BASE_RATE if base_rates is None else base_rates
    base = (rates or {}).get(fam)
    if base is None:
        return float(cred)
    need = max(0, int(p.get("need") or 0))
    lift = PLAN_PRIOR_LIFT.get(min(need, 4), 1.0)
    return float(min(float(cred), float(base) * float(lift)))


def yakuhai_cell(p: dict, r34, shanten, *, seat: int | None = None,
                 oya: int | None = None, bakaze: int | None = None,
                 turn: int | None = None, mode: str | None = None,
                 closed: bool = True, melds=None) -> dict | None:
    """The product-computable cell of a yakuhai plan (M15)."""
    req = tuple(p.get("required") or ())
    if not req:
        return None
    h = int(req[0])
    if h < 27 or h > 33:
        return None
    need = int(p.get("need") or 0)
    if need <= 0 or p.get("guaranteed"):
        return None
    pair = "pair" if need == 1 else "single"
    han = int(honour_han(h, seat, oya, bakaze))
    wind_class = ("double" if han >= 2
                  else ("dragon" if h >= 31 else "wind"))
    live = None
    if r34 is not None:
        try:
            live = int(np.asarray(r34).reshape(-1)[h])
        except (IndexError, TypeError, ValueError):
            live = None
    if live is None:
        live = int(p.get("live_copies") or 0)
    live_bin = ("0" if live <= 0 else "1" if live == 1 else "2"
                if live == 2 else "3+")
    if turn is None:
        return None
    tb = ("1-4" if int(turn) <= 4 else "5-8" if int(turn) <= 8
          else "9-12" if int(turn) <= 12 else "13-16"
          if int(turn) <= 16 else "17+")
    sh_bin = ("na" if shanten is None
              else str(min(max(int(shanten), 0), 5)))
    if not closed:
        md = "open"
    elif str(mode) == "riichi":
        md = "riichi"
    elif any(str(k) in ("kan_closed", "kan_added") for k, _t in (melds or ())):
        md = "closed_kan"
    else:
        md = "closed"
    return {"pair": pair, "wind_class": wind_class, "turn_bin": tb,
            "sh_bin": sh_bin, "live_bin": live_bin, "mode": md,
            "live": int(live), "h": int(h), "need": int(need)}


def lookup_yakuhai_cred(table: dict, cell: dict, *,
                        require_supported: bool = True) -> tuple:
    """Most specific supported table level -> (prob, level, key, row)."""
    if not table:
        return (None, None, None, None)
    parts = [cell["pair"], cell["wind_class"], cell["turn_bin"],
             cell["sh_bin"], cell["live_bin"], cell["mode"]]
    for name, nf in _YK_LEVELS:
        key = "|".join(parts[:nf + 1])
        row = ((table.get("levels") or {}).get(name) or {}).get(key)
        if row and (row.get("supported") or not require_supported):
            return (float(row.get("posterior") or 0.0), name, key, row)
    if require_supported:
        return (None, None, None, None)
    pair = (table.get("pooled") or {}).get(parts[0]) or {}
    return (float(pair.get("rate") or 0.0), "pooled", parts[0], pair)


def calibrated_yakuhai_cred(p: dict, r34, shanten, *, seat=None, oya=None,
                            bakaze=None, turn=None, mode=None, closed=True,
                            melds=None, table=None) -> tuple:
    """(credibility, meta) from the M15 table, or (None, None).

    Only uncompleted yakuhai plans are calibrated: a guaranteed triplet is a
    rule fact (credibility 1) and must not be shrunk.  The exact han and the
    book open-yaku rank are untouched.
    """
    if not YAKUHAI_CRED and table is None:
        return (None, None)
    table = table if table is not None else load_yakuhai_table()
    cell = yakuhai_cell(p, r34, shanten, seat=seat, oya=oya, bakaze=bakaze,
                        turn=turn, mode=mode, closed=closed, melds=melds)
    if cell is None or not table:
        return (None, None)
    prob, level, key, row = lookup_yakuhai_cred(table, cell)
    if prob is None:
        return (None, None)
    return (float(prob), {
        "cred_source": "yakuhai_table", "cell": key, "level": level,
        "n": int((row or {}).get("n") or 0),
        "rate": (row or {}).get("rate"),
        "posterior": float(prob), "live": int(cell["live"]),
    })


def _fold(t) -> int:
    t = int(t)
    return {34: 4, 35: 13, 36: 22}.get(t, t)


def _meld_list(melds) -> list:
    out = []
    for kind, tiles in (melds or ()):
        out.append((str(kind), tuple(int(_fold(t)) for t in tiles)))
    return out


def _effective_counts(hand34, melds, *, v_has_melds: bool = True) -> tuple:
    """Return ``(concealed, effective, full)`` count arrays.

    ``hand34`` is normally the **effective** hand (concealed + the first three
    tiles of every meld; this is what ``concepts.effective_hand`` returns).
    With ``v_has_melds=False`` it is the concealed hand and the meld tiles are
    added here.  ``full`` additionally carries the dead fourth tile of a kan
    so dora counting is right; the fourth tile never changes a yaku shape.
    """
    hidden = np.asarray(hand34, dtype=np.int64).reshape(-1).copy()
    melds = _meld_list(melds)
    if v_has_melds:
        effective = hidden.copy()
        concealed = hidden.copy()
        for kind, tiles in melds:
            for t in tiles[:3]:
                if 0 <= t < 34:
                    concealed[t] -= 1
        full = effective.copy()
        for kind, tiles in melds:
            if kind in _KAN_KINDS and len(tiles) >= 4:
                full[tiles[3]] += 1
    else:
        concealed = hidden.copy()
        effective = hidden.copy()
        full = hidden.copy()
        for _kind, tiles in melds:
            for t in tiles[:3]:
                if 0 <= t < 34:
                    effective[t] += 1
            for t in tiles:
                if 0 <= t < 34:
                    full[t] += 1
    return np.maximum(concealed, 0), effective, full


def _seat_wind(seat, oya) -> int:
    try:
        return 27 + (int(seat) - int(oya)) % 4
    except (TypeError, ValueError):
        return 27


def _round_wind(bakaze) -> int:
    try:
        return 27 + int(bakaze) % 4
    except (TypeError, ValueError):
        return 27


def honour_han(h: int, seat: int | None, oya: int | None,
               bakaze: int | None) -> int:
    """Exact yakuhai han of honour type ``h`` for this seat/round.

    Dragons are 1; a seat or round wind is 1; **both at once is 2**.  The
    formula is generic, so double South (South round, South seat) and double
    West (West extension round, West seat) work exactly like double East, and
    a North extension round gives double North.
    """
    h = int(h)
    if h < 27 or h > 33:
        return 0
    if h >= 31:                       # haku / hatsu / chun
        return 1
    sw = _seat_wind(seat, oya)
    rw = _round_wind(bakaze)
    if h == sw and h == rw:
        return 2
    if h == sw or h == rw:
        return 1
    return 0


def _meld_counts(melds) -> tuple:
    """``(triplets, closed_triplets, kans)`` from declared melds."""
    triplets = closed = kans = 0
    for kind, _tiles in _meld_list(melds):
        if kind in _MELD_TRIPLET_KINDS:
            triplets += 1
        if kind == "kan_closed":
            closed += 1
        if kind in _KAN_KINDS:
            kans += 1
    return triplets, closed, kans


def _needed_for_triplets(t: int, p: int) -> int:
    """Draws to reach 4 triplets + one pair from ``t`` triplets / ``p`` pairs.

    ``k = 4 - t`` pairs must become triplets and a pair must remain.  When
    there are not enough pairs, the deficit has to be drawn as new pairs
    first, so each missing pair costs two draws (pair, then triplet).
    """
    k = max(0, 4 - int(t))
    p = max(0, int(p))
    if p >= k + 1:
        return k
    return 2 * k + 1 - p


def _needed_for_three_triplets(t: int, p: int) -> int:
    k = max(0, 3 - int(t))
    p = max(0, int(p))
    if k == 0:
        return 0
    if p >= k + 1:
        return k
    return 2 * k + 1 - p


def _plan(name: str, family: str, han: int, need: int, fu: int,
          required=(), guaranteed: bool = False) -> dict:
    return {
        "name": str(name), "family": str(family), "han": int(han),
        "need": int(max(0, need)), "fu": int(fu),
        "required": tuple(int(x) for x in required),
        "guaranteed": bool(guaranteed),
        "yakuman": str(family) in _YAKUMAN,
    }


def _add_plan(out: list, name: str, family: str, han: int, need: int,
              required=(), guaranteed: bool = False) -> None:
    if int(han) <= 0:
        return
    out.append(_plan(name, family, han, need, PLAN_FU.get(family, 30),
                     required=required, guaranteed=guaranteed))


def _greedy_sequences(concealed):
    """Cheap fallback decomposition: disjoint sequences + triplets + joints.

    Only used for the M3.2 pinfu/iipeikou distance when the caller did not
    pass a shanten (so the exact block beam is not worth it).  Returns
    ``(sequences, triplet_types, n_joints)``.
    """
    c = [int(x) for x in concealed]
    seqs = []
    for s in range(3):
        base = s * 9
        for r in range(7):
            while c[base + r] > 0 and c[base + r + 1] > 0 and c[base + r + 2] > 0:
                c[base + r] -= 1
                c[base + r + 1] -= 1
                c[base + r + 2] -= 1
                seqs.append((base + r, base + r + 1, base + r + 2))
    trips = [k for k in range(34) if c[k] >= 3]
    joints = 0
    for s in range(3):
        base = s * 9
        for r in range(8):
            if c[base + r] > 0 and c[base + r + 1] > 0:
                joints += 1
                c[base + r] -= 1
                c[base + r + 1] -= 1
        for r in range(7):
            if c[base + r] > 0 and c[base + r + 2] > 0:
                joints += 1
                c[base + r] -= 1
                c[base + r + 2] -= 1
    return seqs, trips, joints


def _pinfu_shape(concealed, *, shanten=None, seat=None, oya=None,
                 bakaze=None):
    """``(need, sequences)`` for the pinfu plan (M3.2).

    Pinfu needs four sequences, a non-value pair and a ryanmen wait.  With a
    known ``shanten <= 2`` the exact five-block beam (``blocks.best_structure``,
    ~2 ms) supplies the groups and the joint *kind*; otherwise a cheap greedy
    decomposition is used.  ``need`` is a distance proxy (>= 1: a potential
    plan is never guaranteed at a discard decision), capped at 5.
    """
    seqs = []
    if shanten is not None and 0 <= int(shanten) <= 2:
        try:
            from . import blocks
            st = blocks.best_structure(
                np.asarray(concealed, dtype=np.int64), closed=True,
                shanten=int(shanten), seat=seat, oya=oya, bakaze=bakaze,
                fast=True)
            groups = list(st.get("groups") or ())
            seqs = [tuple(int(t) for t in b["tiles"]) for b in groups
                    if str(b.get("kind")) == "sequence"]
            trips = [b for b in groups if str(b.get("kind")) == "triplet"]
            taatsu = list(st.get("taatsu") or ())
            head_ok = any(
                int(b["tiles"][0]) < 27
                or honour_han(int(b["tiles"][0]), seat, oya, bakaze) == 0
                for b in (st.get("pairs") or ()))
            missing = max(0, 4 - len(seqs) - len(trips) - len(taatsu))
            need = missing + len(trips) + (0 if head_ok else 1)
            if (taatsu and missing == 0
                    and all(str(b.get("kind")) != "ryanmen" for b in taatsu)):
                need += 1
            return max(1, min(5, int(need))), seqs
        except Exception:                     # pragma: no cover - defensive
            pass
    seqs, trips, joints = _greedy_sequences(concealed)
    head_ok = any(int(concealed[k]) >= 2
                  and (k < 27 or honour_han(k, seat, oya, bakaze) == 0)
                  for k in range(34))
    missing = max(0, 4 - len(seqs) - len(trips) - joints)
    need = missing + len(trips) + (0 if head_ok else 1)
    return max(1, min(5, int(need))), seqs


def _m32_plans(out: list, concealed, *, closed: bool, melds, shanten=None,
               seat=None, oya=None, bakaze=None) -> None:
    """Append the M3.2 common-yaku plans.

    Closed-only families are skipped for open hands.  A closed kan keeps the
    hand closed but makes pinfu impossible (a triplet block); iipeikou /
    ryanpeikou remain possible with a closed kan.
    """
    c = np.asarray(concealed, dtype=np.int64)
    has_meld = bool(melds)
    # --- pinfu: four sequences + a non-value pair + a ryanmen wait ----------
    if closed and not has_meld:
        need, seqs = _pinfu_shape(c, shanten=shanten, seat=seat, oya=oya,
                                  bakaze=bakaze)
        _add_plan(out, "pinfu", "pinfu", 1, need, guaranteed=False)
    else:
        seqs = []
    # --- iipeikou / ryanpeikou: duplicated sequences -----------------------
    if closed:
        if not seqs:
            seqs, _trips, _joints = _greedy_sequences(c)
        doubled = len(seqs) - len({tuple(sorted(s)) for s in seqs})
        if doubled >= 1:
            _add_plan(out, "iipeikou", "iipeikou", 1, 0, guaranteed=True)
        else:
            partial = False
            for s in seqs:
                if sum(1 for t in s if int(c[int(t)]) >= 2) >= 2:
                    partial = True
                    break
            if partial:
                _add_plan(out, "iipeikou", "iipeikou", 1, 1,
                          guaranteed=False)
        if doubled >= 2:
            _add_plan(out, "ryanpeikou", "ryanpeikou", 3, 0, guaranteed=True)
        elif doubled >= 1:
            _add_plan(out, "ryanpeikou", "ryanpeikou", 3, 2,
                      guaranteed=False)
    # --- shousangen: two dragon triplets + one dragon pair ------------------
    n_trip = sum(1 for i in range(3) if int(c[31 + i]) >= 3)
    has_pair = any(int(c[31 + i]) == 2 for i in range(3))
    if n_trip + (1 if has_pair else 0) >= 2:
        missing = tuple(31 + i for i in range(3) if int(c[31 + i]) < 3)
        need = max(0, 2 - n_trip) + (0 if has_pair else 1)
        _add_plan(out, "shousangen", "shousangen", 2, need,
                  required=missing, guaranteed=(need == 0))


def plan_specs(hand34, melds, *, closed: bool, seat: int | None = None,
               oya: int | None = None, bakaze: int | None = None,
               v_has_melds: bool = True, extended: bool = False,
               r34=None, shanten: int | None = None,
               m32: bool | None = None) -> list:
    """Every yaku plan the hand can still reach, with distance and han.

    The list is intentionally not de-duplicated by value: the EV wants the
    best plan, and a reviewer wants to see the alternatives.  Impossible
    plans (open suuankou / chiitoi, a dead straight, ...) are omitted.

    ``shanten`` (optional, M3.2) lets the closed pinfu plan use the exact
    five-block beam instead of the cheap count proxy; every other family is
    unaffected, so a caller that omits it keeps the pre-M3.2 plans.
    ``m32`` (default: ``m32_enabled()``) includes the four M3.2 families; the
    flag-off product path does not pay the block-beam cost.
    """
    concealed, _effective, full = _effective_counts(
        hand34, melds, v_has_melds=bool(v_has_melds))
    melds = _meld_list(melds)
    mt, mc, kans = _meld_counts(melds)
    p_exact = int(np.sum(concealed == 2))
    t_concealed = int(np.sum(concealed >= 3))
    t_total = int(t_concealed) + int(mt)
    t_closed = int(t_concealed) + int(mc)
    suits = {int(k) // 9 for k in range(27) if int(full[k]) > 0}
    honours_n = int(sum(int(full[k]) for k in range(27, 34)))
    terminals_n = int(sum(int(full[k]) for k in _TERMINAL_NUMBER))
    out: list = []

    # --- yakuhai: singles count too; the exact double-wind han is the value
    for h in range(27, 34):
        n = int(full[h])
        if n <= 0:
            continue
        han = honour_han(h, seat, oya, bakaze)
        if han <= 0:
            continue
        # A dead honour cannot be *completed*, but a triplet that is already
        # formed is a yaku by itself.  The 760060 East-4 East pon is exactly
        # this case: all four East are visible, so ``r34[27] == 0``, yet the
        # pon has already made the yakuhai.  Dropping the guaranteed plan made
        # the claim model report "no yaku" and discount the pon's win legs.
        if extended and r34 is not None and int(r34[h]) <= 0 and n < 3:
            continue
        _add_plan(out, f"yakuhai {h}", "yakuhai", han, max(0, 3 - n),
                  required=(h,), guaranteed=(n >= 3))
        out[-1]["live_copies"] = (int(r34[h]) if r34 is not None else None)

    # --- toitoi / sanankou / suuankou
    if t_total + p_exact >= 3:
        need = _needed_for_triplets(t_total, p_exact)
        if need <= 4:
            _add_plan(out, "toitoi", "toitoi", 2, need,
                      guaranteed=(t_total >= 4 and p_exact >= 1))
    if t_closed + p_exact >= 2:
        need = _needed_for_three_triplets(t_closed, p_exact)
        if need <= 4:
            _add_plan(out, "sanankou", "sanankou", 2, need,
                      guaranteed=(t_closed >= 3))
    if closed:
        need = _needed_for_triplets(t_closed, p_exact)
        if need <= 4:
            _add_plan(out, "suuankou", "suuankou", 13, need,
                      guaranteed=(t_closed >= 4 and p_exact >= 1))

    # --- iittsuu: one plan per suit, distance = missing ranks
    for s in range(3):
        ranks = [int(full[s * 9 + r]) for r in range(9)]
        held = sum(1 for x in ranks if x > 0)
        need = 9 - held
        if need <= 5:
            missing = tuple(s * 9 + r for r in range(9) if ranks[r] <= 0)
            _add_plan(out, f"ittsuu {s}", "ittsuu",
                      2 if closed else 1, need, required=missing,
                      guaranteed=(need == 0))

    # --- honitsu / chinitsu: distance = off-suit tiles (+ honours for chinitsu)
    if len(suits) == 1:
        s = next(iter(suits))
        off = int(sum(int(full[k]) for k in range(27) if int(k) // 9 != s))
        hon = int(honours_n)
        if off + hon <= 6:
            if hon == 0:
                _add_plan(out, "chinitsu", "chinitsu", 6 if closed else 5,
                          off, guaranteed=(off == 0))
            else:
                _add_plan(out, "honitsu", "honitsu", 3 if closed else 2,
                          off + hon, guaranteed=(off + hon == 0))
    if extended:
        # M12.3a: every suit is a candidate, not only the single one that is
        # already present.  The off-suit tiles are discardable, so the plan is
        # `required=()` and its distance is the number of off-suit copies plus
        # honours (chinitsu also needs the honours gone).  The live-copy count
        # is the public support for the kept suit's missing tiles.
        for s in range(3):
            off = int(sum(int(full[k]) for k in range(27)
                          if int(k) // 9 != s))
            hon = int(honours_n)
            kept_live = (int(sum(int(r34[k]) for k in range(s * 9, s * 9 + 9)
                                 if int(full[k]) <= 0))
                         if r34 is not None else None)
            if off + hon <= 8:
                _add_plan(out, f"honitsu {s}", "honitsu",
                          3 if closed else 2, off + hon, required=(),
                          guaranteed=(off + hon == 0))
                out[-1].update({"suit": int(s), "off_suit": off,
                                "live_copies": kept_live})
            if hon == 0 and off <= 8:
                _add_plan(out, f"chinitsu {s}", "chinitsu",
                          6 if closed else 5, off, required=(),
                          guaranteed=(off == 0))
                out[-1].update({"suit": int(s), "off_suit": off,
                                "live_copies": kept_live})

    # --- tanyao
    bad = int(terminals_n + honours_n)
    if bad <= 6:
        _add_plan(out, "tanyao", "tanyao", 1, bad,
                  required=tuple(_TERMINAL_HONOUR), guaranteed=(bad == 0))

    # --- chiitoi (closed, no melds)
    if closed and not melds:
        kinds = int(sum(1 for k in range(34) if int(concealed[k]) > 0))
        need = 6 - p_exact + max(0, 7 - kinds)
        if need <= 6:
            _add_plan(out, "chiitoi", "chiitoi", 2, need,
                      guaranteed=(need == 0))

    # --- sanshoku doujun / doukou (a loose but general distance)
    for r in range(7):
        n = sum(1 for s in range(3)
                if all(int(full[s * 9 + r + j]) > 0 for j in range(3)))
        if n >= 2:
            _add_plan(out, f"sanshoku {r}", "sanshoku",
                      2 if closed else 1, 3 - n,
                      required=tuple(s * 9 + r + j for s in range(3)
                                     for j in range(3)
                                     if int(full[s * 9 + r + j]) <= 0))
    for r in range(9):
        n = sum(1 for s in range(3) if int(full[s * 9 + r]) >= 3)
        if n >= 2:
            _add_plan(out, f"sanshoku doukou {r}", "sanshoku_doukou",
                      2, 3 - n, required=tuple(s * 9 + r for s in range(3)
                                               if int(full[s * 9 + r]) < 3))

    # --- M3.2: pinfu / iipeikou / ryanpeikou / shousangen -------------------
    use_m32 = m32_enabled() if m32 is None else bool(m32)
    if use_m32:
        _m32_plans(out, concealed, closed=bool(closed), melds=melds,
                   shanten=shanten, seat=seat, oya=oya, bakaze=bakaze)

    # --- chanta / junchan are deliberately not claimed in Phase A: a tile
    # count is not a block decomposition, and a false "guaranteed" plan is
    # worse than a missing one.  Phase B can add them from the exact divider.
    # --- yakuman
    if closed and not melds:
        distinct = sum(1 for k in _TERMINAL_HONOUR if int(full[k]) > 0)
        pair = any(int(full[k]) >= 2 for k in _TERMINAL_HONOUR)
        need = 13 - distinct + (0 if pair else 1)
        if need <= 13:
            _add_plan(out, "kokushi", "kokushi", 13, need,
                      guaranteed=(need == 0))
    non_honour = 27 - honours_n
    if 0 <= non_honour <= 5:
        _add_plan(out, "tsuuiisou", "tsuuiisou", 13, non_honour,
                  guaranteed=(non_honour == 0))
    non_terminal = int(full.sum()) - terminals_n
    if 0 <= non_terminal <= 5:
        _add_plan(out, "chinroutou", "chinroutou", 13, non_terminal,
                  guaranteed=(non_terminal == 0))
    bad_ryuu = int(sum(int(full[k]) for k in range(34) if k not in _RYUUII))
    if 0 <= bad_ryuu <= 5:
        _add_plan(out, "ryuuiisou", "ryuuiisou", 13, bad_ryuu,
                  guaranteed=(bad_ryuu == 0))
    drag_need = sum(max(0, 3 - int(full[31 + i])) for i in range(3))
    if drag_need <= 4:
        _add_plan(out, "daisangen", "daisangen", 13, drag_need,
                  guaranteed=(drag_need == 0))
    wind_trip = sum(1 for i in range(4) if int(full[27 + i]) >= 3)
    wind_pair = sum(1 for i in range(4) if int(full[27 + i]) == 2)
    if wind_trip >= 3:
        _add_plan(out, "daisuushii", "daisuushii", 13, 4 - wind_trip,
                  guaranteed=(wind_trip == 4))
        if wind_pair >= 1:
            _add_plan(out, "shousuushii", "shousuushii", 13,
                      4 - wind_trip - wind_pair, guaranteed=False)
    if kans >= 3:
        _add_plan(out, "suukantsu", "suukantsu", 13, 4 - kans,
                  guaranteed=(kans >= 4))

    # stable, useful order for display: best first, then name
    out.sort(key=lambda p: (-p["han"], p["need"], p["name"]))
    return out


def _credibility_from_head(p: dict, probs, r34) -> float:
    """Credibility from a learned plan head (M8.6 Phase C).

    ``probs`` maps family -> ``P(family present in the winning hand | this hand
    wins)``.  The head replaces the tile-distance proxy in the value mixture; a
    plan whose required tile has no live copy is still impossible (a hard rule
    mask), and a plan already formed in the hand keeps a high floor.
    """
    try:
        cred = float((probs or {}).get(str(p.get("family")), 0.0))
    except (TypeError, ValueError):
        cred = 0.0
    if cred <= 0.0:
        return 0.0
    if p.get("guaranteed"):
        cred = max(cred, 0.9)
    if r34 is not None:
        live = np.asarray(r34, dtype=np.float64).reshape(-1)
        for t in p.get("required") or ():
            t = int(t)
            if not (0 <= t < live.size) or float(live[t]) <= 0.0:
                return 0.0
    return float(max(0.0, min(1.0, cred)))


def _credibility(p: dict, r34, shanten) -> float:
    """Legacy distance/availability credibility of one plan.

    Kept exactly as the scan/gate baseline: the ``need <= 2`` floor is applied
    *after* the live-copy multiplier and a yakuman is capped at
    ``_YAKUMAN_CAP``.  M12.3a's corrected order lives in
    :func:`_credibility_realistic` so the existing ``value_class`` keys stay
    bit-identical.
    """
    scale = (math.exp(-max(0, int(shanten) - 1) / 3.0)
             if shanten is not None else 1.0)
    if p.get("guaranteed"):
        return float(max(0.0, min(1.0, scale)))
    need = max(0, int(p.get("need") or 0))
    cred = math.exp(-need / _T)
    if r34 is not None:
        live = np.asarray(r34, dtype=np.float64).reshape(-1)
        for t in p.get("required") or ():
            t = int(t)
            r = float(live[t]) if 0 <= t < live.size else 0.0
            if r <= 0.0:
                return 0.0
            # one live copy is half-credible, two or more is full:
            # this is a distance proxy, not a probability
            cred *= min(1.0, r / 2.0)
    if p.get("yakuman"):
        cred = min(cred, _YAKUMAN_CAP)
    else:
        if need <= 2:
            cred = max(cred, 0.35)
    cred *= scale
    return float(max(0.0, min(1.0, cred)))


def _credibility_realistic(p: dict, r34, shanten, probs=None) -> float:
    """M12.3a realistic credibility: corrected floor order + noisy-or head.

    The ``need <= 2`` floor is applied **before** the live-copy multiplier, so
    a single East with one live copy is ~0.175, not 0.35.  A non-guaranteed
    yakuman further than one tile away is capped at 0.02.  The rule plan is
    the source of truth; a learned head can only raise it.
    """
    scale = (math.exp(-max(0, int(shanten) - 1) / 3.0)
             if shanten is not None else 1.0)
    if p.get("guaranteed"):
        rule = float(max(0.0, min(1.0, scale)))
    else:
        need = max(0, int(p.get("need") or 0))
        rule = math.exp(-need / _T)
        if need <= 2:
            rule = max(rule, 0.35)
        if r34 is not None:
            live = np.asarray(r34, dtype=np.float64).reshape(-1)
            for t in p.get("required") or ():
                t = int(t)
                r = float(live[t]) if 0 <= t < live.size else 0.0
                if r <= 0.0:
                    return 0.0
                rule *= min(1.0, r / 2.0)
        if p.get("yakuman"):
            if need > 1 and not p.get("guaranteed"):
                rule = min(rule, 0.02)
            else:
                rule = min(rule, _YAKUMAN_CAP)
        rule *= scale
        rule = float(max(0.0, min(1.0, rule)))
    if rule <= 0.0 or not probs:
        return float(rule)
    try:
        head = float((probs or {}).get(str(p.get("family")), 0.0))
    except (TypeError, ValueError):
        head = 0.0
    if head <= 0.0:
        return float(rule)
    head = min(1.0, max(0.0, head))
    return float(min(1.0, 1.0 - (1.0 - rule) * (1.0 - head)))


def _points(han: int, fu: int, dealer: bool, tsumo: bool) -> float:
    h = max(1, min(_MAX_HAN, int(han)))
    return float(score_bundle(h, int(fu), bool(dealer), bool(tsumo))["total"])


def _han_bucket(han: int) -> str:
    h = int(han)
    for label, lo in _BUCKETS:
        if h >= lo:
            return label
    return "1-2"


def _dora_bucket(n: int) -> str:
    n = max(0, int(n))
    return "3+" if n >= 3 else str(n)


def value_projection(hand34, melds, *, closed: bool,
                     seat: int | None = None, oya: int | None = None,
                     bakaze: int | None = None, r34=None,
                     dora_used: int = 0, aka: int = 0,
                     dealer: bool = False, shanten: int | None = None,
                     mode: str | None = None, riichi: bool | None = None,
                     cred_override: dict | None = None,
                     turn: int | None = None,
                     v_has_melds: bool = True) -> dict:
    """Project the hand's value from its reachable yaku plans.

    The value is the **best credible plan** blended with a minimum-yaku
    baseline.  ``value_ron_yaku`` / ``value_tsumo_yaku`` exclude dora and aka;
    ``value_ron`` / ``value_tsumo`` include them and are the display numbers.
    The EV uses the yaku-only numbers so the measured dora-class table is not
    double counted.
    """
    specs = plan_specs(hand34, melds, closed=closed, seat=seat, oya=oya,
                       bakaze=bakaze, v_has_melds=bool(v_has_melds),
                       shanten=shanten, m32=m32_enabled())
    if not m32_enabled():
        # Bit-identical flag-off path: the M3.2 families are rule-only and are
        # not allowed to change the legacy value mix until the flag is on.
        specs = [p for p in specs if str(p.get("family")) not in M32_FAMILIES]
    riichi = bool(riichi if riichi is not None else str(mode) == "riichi")
    add_riichi = bool(riichi and closed)
    plans = []
    for p in specs:
        cred = (_credibility(p, r34, shanten) if cred_override is None
                else _credibility_from_head(p, cred_override, r34))
        cal_meta = None
        if (str(p.get("family")) == "yakuhai" and not p.get("guaranteed")):
            c2, m2 = calibrated_yakuhai_cred(
                p, r34, shanten, seat=seat, oya=oya, bakaze=bakaze,
                turn=turn, mode=mode, closed=bool(closed), melds=melds)
            if c2 is not None:
                cred, cal_meta = c2, m2
        if cred <= 0.0:
            continue
        han = int(p["han"]) + (1 if add_riichi and not p["yakuman"] else 0)
        vy_ron = _points(han, p["fu"], dealer, False)
        vy_tsu = _points(han, p["fu"], dealer, True)
        vt_ron = _points(han + int(dora_used), p["fu"], dealer, False)
        vt_tsu = _points(han + int(dora_used), p["fu"], dealer, True)
        plans.append({
            **p, "han": han,
            "credibility": float(cred),
            "value_ron_yaku": vy_ron, "value_tsumo_yaku": vy_tsu,
            "value_ron": vt_ron, "value_tsumo": vt_tsu,
            "source": "distance_proxy" if cred_override is None
                      else "plan_head",
            **({"cred_cal": cal_meta} if cal_meta else {}),
        })
    plans.sort(key=lambda p: (-(p["credibility"] * p["value_ron"]),
                              -p["han"], p["need"], p["name"]))

    # M3.0/M3.1: cap and re-price the **served** value pool.  ``plans`` /
    # ``best_*`` / ``value_class`` above stay the legacy scan/gate keys; only
    # the served mix and ``value_plan`` use the capped credibility and the
    # M3.2 additive baseline-yaku increment.  Both are opt-in
    # (``BELIEF_PLAN_PRIOR`` / ``BELIEF_PLAN_ADDITIVE``), so flag-off callers
    # are byte-identical.
    served_plans = plans
    prior_info = {"enabled": bool(PLAN_PRIOR),
                  "table_served": bool(PLAN_PRIOR and PLAN_PRIOR_TABLE_ON),
                  "additive": bool(PLAN_ADDITIVE_ON),
                  "table": ((PLAN_PRIOR_TABLE or {}).get("schema")
                            if PLAN_PRIOR and PLAN_PRIOR_TABLE_ON else None),
                  "n_capped": 0, "levels": []}
    if PLAN_PRIOR or PLAN_ADDITIVE_ON:
        base_rates = load_plan_base_rates() if PLAN_PRIOR else None
        served_plans = []
        for p in plans:
            q = dict(p)
            raw = float(p["credibility"])
            capped = raw
            if PLAN_PRIOR and str(p.get("source")) != "plan_head":
                # A plan-head probability is already a calibrated
                # ``P(family | win)``; capping it again double-shrinks.
                capped = prior_capped_credibility(
                    p, raw, base_rates, shanten=shanten, r34=r34)
            q["credibility_raw"] = raw
            q["prior_capped"] = bool(capped < raw - 1e-12)
            q["credibility"] = capped
            cell = plan_cell(p, r34, shanten)
            post, level, _key, row = lookup_plan_prior(
                PLAN_PRIOR_TABLE, cell) if (PLAN_PRIOR and PLAN_PRIOR_TABLE_ON
                                           and prior_in_scope(
                                               p.get("family"))) else (
                None, None, None, None)
            if level:
                q["prior_level"] = level
                q["prior_posterior"] = post
                prior_info["levels"].append(
                    {"family": str(p["family"]), "level": level,
                     "posterior": post, "n": (row or {}).get("n")})
            bonus = int(PLAN_ADDITIVE.get(str(p["family"]), 0)
                        if PLAN_ADDITIVE_ON else 0)
            if bonus:
                han = int(p["han"]) + bonus
                q["bonus_han"] = bonus
                q["served_han"] = han
                q["value_ron_yaku"] = _points(han, p["fu"], dealer, False)
                q["value_tsumo_yaku"] = _points(han, p["fu"], dealer, True)
                q["value_ron"] = _points(han + int(dora_used), p["fu"],
                                         dealer, False)
                q["value_tsumo"] = _points(han + int(dora_used), p["fu"],
                                           dealer, True)
            if q["prior_capped"]:
                prior_info["n_capped"] += 1
            served_plans.append(q)

    # M12.3a realistic plan: extended specs (every-suit honitsu/chinitsu,
    # live-copy yakuhai) with the rule/head noisy-or.  This is additive; the
    # legacy ``plans`` / ``best_*`` / ``value_class`` above remain the scan
    # and gate keys.
    rplans = []
    specs_ext = plan_specs(hand34, melds, closed=closed, seat=seat, oya=oya,
                           bakaze=bakaze, v_has_melds=bool(v_has_melds),
                           extended=True, r34=r34, shanten=shanten,
                           m32=m32_enabled())
    if not m32_enabled():
        specs_ext = [p for p in specs_ext
                     if str(p.get("family")) not in M32_FAMILIES]
    for p in specs_ext:
        cred = _credibility_realistic(p, r34, shanten, cred_override)
        cal_meta = None
        if (str(p.get("family")) == "yakuhai" and not p.get("guaranteed")):
            c2, m2 = calibrated_yakuhai_cred(
                p, r34, shanten, seat=seat, oya=oya, bakaze=bakaze,
                turn=turn, mode=mode, closed=bool(closed), melds=melds)
            if c2 is not None:
                cred, cal_meta = c2, m2
        if cred <= 0.0:
            continue
        han = int(p["han"]) + (1 if add_riichi and not p["yakuman"] else 0)
        tail = bool(p.get("yakuman") and int(p.get("need") or 0) > 1
                    and not p.get("guaranteed"))
        vy_ron = _points(han, p["fu"], dealer, False)
        vy_tsu = _points(han, p["fu"], dealer, True)
        vt_ron = _points(han + int(dora_used), p["fu"], dealer, False)
        vt_tsu = _points(han + int(dora_used), p["fu"], dealer, True)
        rplans.append({**p, "han": han, "credibility": float(cred),
                       "value_ron_yaku": vy_ron, "value_tsumo_yaku": vy_tsu,
                       "value_ron": vt_ron, "value_tsumo": vt_tsu,
                       "yakuman_tail": tail,
                       "source": "realistic_plan",
                       **({"cred_cal": cal_meta} if cal_meta else {})})
    rplans.sort(key=lambda p: (-(p["credibility"] * p["value_ron"]),
                               -p["han"], p["need"], p["name"]))
    realistic = next((p for p in rplans if not p.get("yakuman_tail")),
                     (rplans[0] if rplans else None))
    if realistic is None:
        realistic = None
    realistic_class = (
        f"{realistic['family']}|{_han_bucket(realistic['han'])}|"
        f"{_dora_bucket(dora_used)}" if realistic else None)

    base_y_ron = _points(_BASE_HAN, 30, dealer, False)
    base_y_tsu = _points(_BASE_HAN, 30, dealer, True)
    base_t_ron = _points(_BASE_HAN + int(dora_used), 30, dealer, False)
    base_t_tsu = _points(_BASE_HAN + int(dora_used), 30, dealer, True)

    def _mix(base: float, field: str, pool=None) -> float:
        pool = plans if pool is None else pool
        if not pool:
            return float(base)
        return max(float(p["credibility"]) * float(p[field])
                   + (1.0 - float(p["credibility"])) * float(base)
                   for p in pool)

    value_yaku_ron = _mix(base_y_ron, "value_ron_yaku", served_plans)
    value_yaku_tsu = _mix(base_y_tsu, "value_tsumo_yaku", served_plans)
    value_ron = _mix(base_t_ron, "value_ron", served_plans)
    value_tsumo = _mix(base_t_tsu, "value_tsumo", served_plans)
    best = plans[0] if plans else None

    # The plan that actually drives the displayed value.  ``_mix`` maximises
    # ``cred*value + (1-cred)*base``, i.e. ``cred*(value-base)``; a plan with a
    # lower ``cred*value`` can still add more over the minimum-yaku baseline
    # (field report 760059 E1: the value came from ``sanankou`` while the
    # highest ``cred*value`` was ``chiitoi``).  ``best_*`` stays exactly as the
    # scan booked it (``value_class`` parity); ``value_plan*`` is what the
    # reviewer should see as "this hand's plan".
    def _value_contrib(p):
        return float(p["credibility"]) * (float(p["value_ron"])
                                          - float(base_t_ron))

    value_plan = (max(served_plans, key=lambda p: (_value_contrib(p),
                                                   -p["need"], p["name"]))
                  if served_plans else None)
    dora_class = _dora_bucket(dora_used)
    best_han = int(best["han"]) if best else _BASE_HAN
    best_family = str(best["family"]) if best else "base"
    shanten_scale = (math.exp(-max(0, int(shanten) - 1) / 3.0)
                     if shanten is not None else 1.0)
    return {
        "available": True,
        "plans": plans,
        "served_plans": served_plans[:12],
        "best_plan": (best["name"] if best else "base"),
        "best_family": best_family,
        "best_han": best_han,
        "value_plan": (value_plan["name"] if value_plan else "base"),
        "value_plan_family": (str(value_plan["family"]) if value_plan
                              else "base"),
        "value_plan_han": (int(value_plan.get("served_han",
                                             value_plan["han"]))
                           if value_plan else _BASE_HAN),
        "value_plan_base_han": (int(value_plan["han"]) if value_plan
                                else _BASE_HAN),
        "value_plan_bonus_han": (int(value_plan.get("bonus_han") or 0)
                                 if value_plan else 0),
        "value_plan_need": (int(value_plan["need"]) if value_plan else 0),
        "value_plan_credibility": (float(value_plan["credibility"])
                                   if value_plan else 0.0),
        "value_plan_credibility_raw": (
            float(value_plan.get("credibility_raw",
                                 value_plan["credibility"]))
            if value_plan else 0.0),
        "value_plan_prior_capped": (bool(value_plan.get("prior_capped"))
                                    if value_plan else False),
        "cred_source": ("distance_proxy" if cred_override is None
                        else "plan_head"),
        "expected_yaku_han": float(best_han) if best else float(_BASE_HAN),
        "value_ron_yaku": float(value_yaku_ron),
        "value_tsumo_yaku": float(value_yaku_tsu),
        "value_ron": float(value_ron),
        "value_tsumo": float(value_tsumo),
        "base_value_ron_yaku": float(base_y_ron),
        "base_value_tsumo_yaku": float(base_y_tsu),
        "base_value_ron": float(base_t_ron),
        "base_value_tsumo": float(base_t_tsu),
        "dora_used": int(dora_used), "aka": int(aka),
        "riichi": bool(riichi and closed),
        "dora_class": dora_class,
        "value_class": f"{best_family}|{_han_bucket(best_han)}|{dora_class}",
        # M12.3a: realistic plan (extended specs + noisy-or) and the open-yaku
        # status.  ``value_class`` above is the legacy scan/gate key.
        "realistic_plan": (realistic["name"] if realistic else "base"),
        "realistic_family": (str(realistic["family"]) if realistic
                             else "base"),
        "realistic_han": (int(realistic["han"]) if realistic else _BASE_HAN),
        "realistic_need": (int(realistic["need"]) if realistic else 0),
        "realistic_credibility": (float(realistic["credibility"])
                                  if realistic else 0.0),
        "realistic_class": str(realistic_class or
                               f"base|{_han_bucket(_BASE_HAN)}|{dora_class}"),
        "realistic_value_ron": (float(realistic["value_ron"]) if realistic
                                else base_t_ron),
        "realistic_value_tsumo": (float(realistic["value_tsumo"]) if realistic
                                  else base_t_tsu),
        "realistic_value_ron_yaku": (float(realistic["value_ron_yaku"])
                                     if realistic else base_y_ron),
        "realistic_value_tsumo_yaku": (float(realistic["value_tsumo_yaku"])
                                       if realistic else base_y_tsu),
        "realistic_yakuman_tail": bool(
            realistic.get("yakuman_tail") if realistic else False),
        "realistic_plans": rplans[:12],
        "yakuhai_cal": bool(any(p.get("cred_cal") for p in rplans)
                            or any(p.get("cred_cal") for p in plans)),
        "open_yaku": open_yaku_status(
            hand34, melds, closed=closed, seat=seat, oya=oya, bakaze=bakaze,
            r34=r34, shanten=shanten, mode=mode, dealer=dealer,
            turn=turn, v_has_melds=bool(v_has_melds), specs=specs_ext),
        "shanten_scale": float(shanten_scale),
        "plan_prior": {
            **prior_info,
            "families": sorted(PLAN_PRIOR_FAMILIES) if PLAN_PRIOR else [],
            "lift": {str(k): float(v) for k, v in PLAN_PRIOR_LIFT.items()},
            "additive_families": (sorted(PLAN_ADDITIVE)
                                  if PLAN_ADDITIVE_ON else []),
        },
        "source": "yaku_plan_projection",
        "note": ("value if the hand completes along its best credible yaku "
                 "plan; credibility is a distance/availability proxy, not a "
                 "win probability, and the EV consumes only the zero-mean "
                 "difference across the candidate discards"
                 + ("; BELIEF_PLAN_PRIOR caps the served credibility at the "
                    "fitted P(family | win, need, shanten, live) (or the "
                    "base_rate*LIFT fallback)" if PLAN_PRIOR else "")
                 + ("; BELIEF_PLAN_ADDITIVE prices a baseline-yaku plan at "
                    "han + its yaku han in the served mix"
                    if PLAN_ADDITIVE_ON else "")),
    }


#: book chapter 1 open-yaku value order (A+ best, B- weakest)
OPEN_YAKU_RANK = {
    "tanyao": "A+", "yakuhai": "A+",
    "honitsu": "A", "chinitsu": "A",
    "toitoi": "B+",
    "sanshoku": "B", "sanshoku_doukou": "B", "ittsuu": "B",
    "chanta": "B-", "junchan": "B-",
}


def _weak_plan(p: dict) -> bool:
    """M27 Phase 5: is this ``plan`` too far away to call on?

    A ``status="plan"`` yaku is not a *promise*.  The E3/S1 field cases claimed
    on a yakuhai plan with **no pair yet and two tiles to go** (credibility
    0.2508, a distance proxy): the call won on tempo and lost value.  A
    non-guaranteed yakuhai with ``need >= 2`` is labelled weak so the claim
    gate can price it; every other family keeps the legacy treatment.
    """
    if p.get("confirmed"):
        return False
    if int(p.get("need") or 0) <= 0:
        return False
    return str(p.get("family") or "") == "yakuhai"


def open_yaku_status(hand34, melds, *, closed: bool,
                     seat: int | None = None, oya: int | None = None,
                     bakaze: int | None = None, r34=None,
                     shanten: int | None = None, mode: str | None = None,
                     dealer: bool = False,
                     turn: int | None = None,
                     v_has_melds: bool = True,
                     specs=None) -> dict:
    """Rule status of the hand's open yaku plan (M12.3a/M12.4).

    ``confirmed`` means the yaku is already formed (or a guaranteed plan);
    ``plan`` means a credible open plan exists but still needs tiles; ``none``
    means opening the hand would leave it without a legal yaku (the 760060 E1
    step 14 case).  The rank is the book's open-yaku value class, not a
    probability.

    **M27.** The status is about the *open* hand, so a closed-only family
    (chiitoi / kokushi / suuankou / pinfu / iipeikou / ryanpeikou) is filtered
    here **unconditionally**: opening kills the yaku, and a closed hand that
    only reaches chiitoi has *no* open plan (``status="none"``,
    ``closed_alternative="chiitoi"``, ``closed_only_plan="chiitoi"``).  It
    stays in :func:`plan_specs` -- it is a valid closed value plan.
    """
    if specs is None:
        specs = plan_specs(hand34, melds, closed=closed, seat=seat, oya=oya,
                           bakaze=bakaze, v_has_melds=bool(v_has_melds),
                           extended=True, r34=r34, shanten=shanten,
                           m32=m32_enabled())
    candidates = []
    closed_cands = []
    for p in specs:
        fam = str(p.get("family"))
        if fam in M32_FAMILIES and not m32_enabled():
            continue
        if int(PLAN_HAN.get(fam, (0, 0))[1]) <= 0:
            # M27: a **closed-only** family (chiitoi / kokushi / suuankou /
            # pinfu / iipeikou / ryanpeikou) is never an *open*-yaku plan --
            # opening the hand destroys the yaku -- so it is filtered even
            # while the hand is still closed.  Before M27 the filter only ran
            # for ``not closed``, so a closed chiitoi hand was reported as
            # "open yaku plan (chiitoi)" in the panel.  It is kept here as the
            # *closed* alternative instead.
            cred_c = _credibility_realistic(p, r34, shanten)
            if cred_c > 0.0:
                closed_cands.append({**p, "credibility": float(cred_c)})
            continue
        cred = _credibility_realistic(p, r34, shanten)
        cal_meta = None
        if (fam == "yakuhai" and not p.get("guaranteed")):
            c2, m2 = calibrated_yakuhai_cred(
                p, r34, shanten, seat=seat, oya=oya, bakaze=bakaze,
                turn=turn, mode=mode, closed=bool(closed), melds=melds)
            if c2 is not None:
                cred, cal_meta = c2, m2
        if cred <= 0.0:
            continue
        live = None
        if r34 is not None:
            req = [int(t) for t in (p.get("required") or ())]
            live = (min(int(r34[t]) for t in req) if req else None)
        han_open = int(p.get("han") or 0)
        if not closed:
            han_open = int(PLAN_HAN.get(fam, (han_open, han_open))[1])
            if fam == "yakuhai" and int(p.get("han") or 0) > 0:
                han_open = int(p["han"])
        candidates.append({
            **p, "credibility": float(cred), "live": live,
            "han_open": int(han_open),
            "rank": OPEN_YAKU_RANK.get(fam, "C"),
            "confirmed": bool(p.get("guaranteed")
                               or int(p.get("need") or 0) <= 0),
            **({"cred_cal": cal_meta} if cal_meta else {}),
        })
    candidates.sort(key=lambda p: (
        not p["confirmed"],
        -float(p["credibility"]) * float(p["han_open"]),
        int(p.get("need") or 0), p.get("name") or ""))
    best = candidates[0] if candidates else None
    if best is None:
        status = "none"
    elif best["confirmed"]:
        status = "confirmed"
    elif int(best.get("need") or 0) <= 3 and float(best["credibility"]) >= 0.15:
        status = "plan"
    else:
        status = "none"
    closed_best = None
    if not closed:
        # Open hand: the best **confirmed** plan is the yaku the hand keeps
        # even if it never completes another tile.  Kept for compatibility
        # (the bundle/panel expose it as ``closed_alternative``).
        closed_specs = [p for p in candidates if p.get("confirmed")]
        closed_best = closed_specs[0] if closed_specs else None
    else:
        # M27: closed hand -- the best **closed-only** plan (chiitoi / kokushi
        # / suuankou / pinfu / iipeikou / ryanpeikou) is the alternative the
        # hand could still win on while it stays closed.  It is reported here
        # and never as an open-yaku plan.
        closed_cands.sort(key=lambda p: (
            -float(p["credibility"]) * float(p.get("han") or 0),
            int(p.get("need") or 0), p.get("name") or ""))
        closed_best = closed_cands[0] if closed_cands else None
    return {
        "status": status,
        "best_plan": (best.get("name") if best else None),
        "family": (best.get("family") if best else None),
        "han_open": (int(best["han_open"]) if best else 0),
        "need": (int(best.get("need") or 0) if best else None),
        "live": (best.get("live") if best else None),
        "rank": (best.get("rank") if best else None),
        "yaku_need": (int(best.get("need") or 0) if best else None),
        "no_yaku": bool(status == "none"),
        "confirmed": bool(status == "confirmed"),
        # M27 Phase 5: a `plan` that still needs two tiles (no pair yet) is a
        # weak plan; ``confidence`` is the served credibility (a distance
        # proxy, not a win probability).
        "weak": bool(best is not None and status == "plan"
                     and _weak_plan(best)),
        # M28: any non-guaranteed open plan that still needs >= 2 tiles is
        # "far"; ``weak`` stays the narrower M27 yakuhai flag so existing
        # consumers are unchanged.
        "unconfirmed": bool(status == "plan" and not bool(best["confirmed"])
                            if best else False),
        "far": bool(best is not None and status == "plan"
                    and not bool(best["confirmed"])
                    and int(best.get("need") or 0) >= 2),
        "confidence": (float(best["credibility"]) if best else 0.0),
        "closed_alternative": (closed_best.get("name")
                               if closed_best else None),
        "closed_only_plan": (closed_best.get("family")
                             if (closed and closed_best is not None) else None),
        "plans": candidates[:8],
        "source": "rule_plan_extended",
    }
