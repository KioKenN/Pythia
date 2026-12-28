"""Measured kan effects: new-dora value, rinshan draw, chankan.

A kan reveals a new dora indicator, grants a replacement draw and (for kakan)
can be robbed.  :func:`kan_terms` prices those three effects on one post-kan
branch using the shipped ``results/m11_kan_effects_calib_20k.json`` table
(schema ``m11-kan-effects-v1``).

The dora term is analytic: the next indicator is a hidden tile and the
indicator -> dora map is a bijection over the 34 types, so the expected own
gain follows from the hidden-wall belief, scaled by the measured ratio.  The
table is deliberately a side file, not part of the hazard-model JSON, and
:func:`kan_terms` works without it -- the rinshan/chankan terms are then zero
and marked ``unmeasured``, so the report never implies a measured kan EV it
has not got.
"""

from __future__ import annotations

import json

import numpy as np

from . import calls, handvalue, paths  # noqa: F401
from .prior import NUM_TYPES


def indicator_for_dora(k) -> int:
    """34-type ``k`` -> the indicator type that makes ``k`` dora.

    The map is a bijection over the 34 types (numbers 1..9 within a suit,
    E->S->W->N->E, Haku->Hatsu->Chun->Haku), which is what makes the expected
    new-dora count exact under the hidden-wall belief.
    """
    k = int(k)
    if k < 27:
        suit, rank = divmod(k, 9)
        return suit * 9 + (rank - 1) % 9
    if k < 31:
        return 27 + ((k - 27) - 1) % 4
    return 31 + ((k - 31) - 1) % 3


def expected_dora_gain(counts34, wall34, *, scale: float = 1.0) -> float:
    """Expected copies of the *next* dora in ``counts34``.

    ``wall34`` is the observer's hidden-wall count per type (the next
    indicator is one hidden tile).  ``scale`` is the measured calibration
    factor from :func:`summarize`; 1.0 is the analytic value.
    """
    hidden = int(sum(int(x) for x in (wall34 or ())))
    if hidden <= 0:
        return 0.0
    total = 0
    for k in range(NUM_TYPES):
        n = int(counts34[k]) if k < len(counts34) else 0
        if not n:
            continue
        total += n * int(wall34[indicator_for_dora(k)])
    return float(scale) * float(total) / float(hidden)


def _owned_counts(snap: dict, seat: int) -> list:
    """Concealed + meld tile counts of ``seat`` folded to 34 types."""
    seat = int(seat)
    hands = snap.get("hands34") or [[0] * NUM_TYPES] * 4
    out = [int(x) for x in hands[seat]]
    for _kind, tiles in (snap.get("melds") or [[]] * 4)[seat]:
        for t in tiles:
            out[calls.fold_tile(t)] += 1
    return out


class KanEffects:
    """Measured kan-effect table used by :func:`kan_terms`."""

    def __init__(self, *, rinshan=None, chankan=None, dora=None,
                 meta=None, n_min: int = 50):
        self.rinshan = dict(rinshan or {})
        self.chankan = dict(chankan or {})
        self.dora = dict(dora or {})
        self.meta = dict(meta or {})
        self.n_min = int(n_min)


    def _cell(self, table: dict, kind: str) -> dict | None:
        cur = table.get(str(kind))
        if cur is None:
            cur = table.get("pooled")
        return cur

    def rinshan_cell(self, kind: str) -> dict | None:
        return self._cell(self.rinshan, kind)

    def chankan_cell(self, kind: str, *, pooled: bool = True) -> dict | None:
        """Kind-specific chankan cell; the pooled cell is kakan-driven.

        Ankan/daiminkan are kokushi-only, so the caller passes
        ``pooled=False`` for them: a pooled rate would import the ordinary
        kakan chankan risk into a rule that does not have it.
        """
        cur = self.chankan.get(str(kind))
        if cur is None and pooled:
            cur = self.chankan.get("pooled")
        return cur


    def scale(self, name: str, default: float = 1.0) -> float:
        vals = [float(v.get(name)) for v in self.dora.values()
                if v.get(name) is not None]
        if not vals:
            return float(default)
        # a measured ratio outside [0.5, 2.0] is a support failure, not a
        # licence to rescale the EV by an order of magnitude
        return max(0.5, min(2.0, float(np.mean(vals))))

    def support(self, kind: str) -> dict:
        rc = self.rinshan_cell(kind) or {}
        cc = self.chankan_cell(kind) or {}
        n = max(int(rc.get("n") or 0), int(cc.get("n") or 0))
        return {"n": int(n), "n_min": int(self.n_min),
                "low_support": bool(n < int(self.n_min)),
                "source": ("measured" if n > 0 else "unmeasured")}


    @classmethod
    def from_summary(cls, summary: dict, *, n_min: int | None = None):
        s = summary or {}
        return cls(rinshan=s.get("rinshan") or {},
                   chankan=s.get("chankan") or {},
                   dora=s.get("dora") or {},
                   meta=s.get("meta") or {},
                   n_min=int(n_min if n_min is not None
                             else (s.get("n_min") or 50)))


def load_kan_effects(path, *, n_min: int | None = None) -> KanEffects:
    """Load a ``m11-kan-effects-v1`` file (or a bare summary)."""
    with open(path, "r") as f:
        doc = json.load(f)
    summary = doc.get("summary") if isinstance(doc, dict) else None
    if summary is None:
        summary = doc if isinstance(doc, dict) else {}
        meta = dict(summary.get("meta") or {})
    else:
        meta = dict(doc.get("meta") or {})
    summary = dict(summary)
    summary["meta"] = meta
    return KanEffects.from_summary(summary, n_min=n_min)


def kan_terms(snap: dict, view: dict, M, seat: int, hazard_model, claim: dict,
              branch: dict, *, p_tenpai=None, effects: KanEffects | None = None,
              turn: int | None = None) -> dict:
    """Price the measured kan effects on a post-kan ``ev_wait`` branch.

    ``branch`` is the continuation row (``ev_wait`` on the 13-virtual post-kan
    state).  The returned ``ev`` is the kan EV and ``delta_ev`` is the exact
    amount the caller must add to the branch's ``components['kan']``; the
    continuation's terminal PMF is left untouched (the chankan is an
    immediate, separate outcome and is reported in ``chankan``).
    """
    kind = str(claim.get("kind") or "")
    o = int(seat)
    branch = dict(branch or {})
    ev0 = float(branch.get("ev") or 0.0)
    p_win = float(branch.get("p_win") or 0.0)
    p_deal = float(branch.get("p_deal_in") or 0.0)
    if turn is None:
        turn = len((snap.get("rivers") or [[]] * 4)[o])
    own = _owned_counts(snap, o)
    if kind == "daiminkan" and claim.get("tile34") is not None:
        # the claimed 4th copy joins the meld: it is dora with the same
        # probability as the three copies already in hand
        own[int(claim["tile34"])] += 1
    wall34 = [int(x) for x in (snap.get("wall34") or [0] * NUM_TYPES)]
    hidden = int(sum(wall34))
    Mat = np.asarray(M if M is not None else np.zeros((NUM_TYPES, 4)),
                     dtype=np.float64)
    if Mat.ndim != 2 or Mat.shape[0] != NUM_TYPES:
        Mat = np.zeros((NUM_TYPES, 4))
    opp = (Mat[:, :3].sum(axis=1) if Mat.shape[1] >= 3
           else np.zeros(NUM_TYPES))
    marginal = getattr(hazard_model, "dora_marginal", None)
    if marginal is None or float(marginal) <= 0.0:
        marginal = handvalue.marginal_dora_points()
    marginal = float(marginal)
    scale_own = effects.scale("own_scale") if effects else 1.0
    scale_opp = effects.scale("opp_scale") if effects else 1.0
    d_own = expected_dora_gain(own, wall34, scale=scale_own)
    d_opp = expected_dora_gain(opp, wall34, scale=scale_opp)
    d_opp_deal = float(d_opp) / 3.0
    ev_dora_own = p_win * d_own * marginal
    ev_dora_opp = -p_deal * d_opp_deal * marginal
    dora = {
        "own_expected": float(d_own), "opp_expected": float(d_opp),
        "opp_expected_dealing": float(d_opp_deal),
        "marginal": float(marginal), "p_win": p_win, "p_deal": p_deal,
        "ev_own": float(ev_dora_own), "ev_opp": float(ev_dora_opp),
        "scale_own": float(scale_own), "scale_opp": float(scale_opp),
        "hidden_wall": int(hidden),
        "indicator_count": len(snap.get("dora_revealed") or []),
        "next_indicator": len(snap.get("dora_revealed") or []) + 1,
        "source": "analytic+measured_scale" if effects else "analytic",
    }
    rc = effects.rinshan_cell(kind) if effects else None
    p_r = float(rc.get("p") or 0.0) if rc else 0.0
    mean_win = rc.get("mean_win") if rc else None
    base_tsu = float(branch.get("win_tsumo_payment") or 0.0)
    if mean_win is not None:
        premium = (max(0.0, float(mean_win) - base_tsu)
                   if base_tsu > 0 else float(mean_win))
    else:
        premium = None
    ev_rinshan = p_r * (premium or 0.0)
    rinshan = {
        "p": p_r, "mean_win": (None if mean_win is None
                               else float(mean_win)),
        "base_tsumo": base_tsu, "premium": premium,
        "ev": float(ev_rinshan),
        "n": int(rc.get("n") or 0) if rc else 0,
        "source": "measured" if rc else "unmeasured",
        "timing": ("dora_before_rinshan" if kind != "kakan"
                   else "dora_after_rinshan_discard"),
        "note": ("only the premium over the branch's tsumo value is added; "
                 "the base DP already contains a draw"),
    }
    cc = (effects.chankan_cell(kind, pooled=(kind == "kakan"))
          if effects else None)
    p_meas = (float(cc.get("p") or 0.0) if cc is not None else None)
    mean_loss = cc.get("mean_loss") if cc else None
    p_model = None
    if kind == "kakan":
        try:
            from . import ev_own

            ch = ev_own.immediate_deal_rate(
                hazard_model, snap, view, o, int(claim.get("tile") or -1),
                int(turn), p_tenpai=p_tenpai, include_open=True)
            p_model = float(ch.get("p_any") or 0.0)
        except Exception:                     # pragma: no cover - defensive
            p_model = None
    if kind == "kakan":
        p_ch = max(p_meas or 0.0, p_model or 0.0)
    else:
        p_ch = p_meas or 0.0
    if mean_loss is not None:
        loss = float(mean_loss)
    else:
        loss = (abs(float(hazard_model.mean_payment("deal_in") or 0.0))
                or 5000.0) + marginal
    ev_ch = p_ch * loss
    chankan = {
        "p": float(p_ch), "p_model": p_model, "p_measured": p_meas,
        "loss": float(loss), "ev": float(ev_ch),
        "n": int(cc.get("n") or 0) if cc else 0,
        "source": ("measured" if cc is not None else "model_only"),
        "applies": bool(kind == "kakan"),
        "rule": ("kakan: any wait can rob; ankan/daiminkan: kokushi-only"
                 if kind != "kakan" else "any wait"),
    }
    survival = max(0.0, 1.0 - float(p_ch))
    ev_cont = (ev0 + ev_dora_own + ev_dora_opp + float(ev_rinshan))
    ev = survival * ev_cont - ev_ch
    sup = (effects.support(kind) if effects else
           {"n": 0, "n_min": 50, "low_support": True,
            "source": "unmeasured"})
    sup = dict(sup)
    sup["dora"] = {"hidden_wall": int(hidden),
                   "low_support": bool(hidden <= 0 or marginal <= 0)}
    sup["low_support"] = bool(sup.get("low_support")
                              or sup["dora"]["low_support"])
    notes = [
        "kan EV = (1 - P(chankan)) * (post-kan EV_wait + own new-dora - "
        "opponent new-dora + rinshan premium) - P(chankan) * loss",
        "the continuation terminal PMF is unchanged; the chankan is a "
        "separate immediate outcome reported in the kan block",
    ]
    if effects is None:
        notes.append("no measured kan-effects table: rinshan/chankan "
                     "measured terms are zero and marked unmeasured")
    if kind != "kakan" and not p_meas:
        notes.append("ankan/daiminkan chankan is kokushi-only by rule and "
                     "was not observed in the scan")
    return {
        "kind": kind, "base_ev": ev0, "ev": float(ev),
        "delta_ev": float(ev - ev0), "survival": survival,
        "dora": dora, "rinshan": rinshan, "chankan": chankan,
        "support": sup, "notes": notes,
    }
