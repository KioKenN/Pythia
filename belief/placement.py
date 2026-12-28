"""placement EV: P(final rank | state, outcome, score delta).

The model is a small **measured table + multinomial-logistic backoff** over
public, current-state features.  It is served in two scopes:

* **final round** (M10.5, all four seats): South-4 or any West round in a
  hanchan (East-4 for tonpuu).  The final-round table uses the game's eventual
  final rank, so a dealer continuation / enchousen is folded into the label.
  Serving order::

      final (full key, shrunk to the coarse cell) -> final coarse -> all-rows
      table -> logistic -> per-rank isotonic (``rank_calibration_final``)

* **last dealer turn** (M10.2 legacy / ended-only diagnostic): the old
  ``last_table -> table -> logistic -> rank_calibration`` path.  The product
  no longer serves this path; it is kept so the M10.2 gate is reproducible.

``p = (n*p_cell + kappa*p_back) / (n + kappa)``; ``n``, ``source`` and
``kappa`` are always reported.  The model file is
``belief/config/m10_placement.json``; the uma schedule is
``belief/config/m10_uma.json``.  Both are plain JSON and optional at runtime
(a missing model makes placement ``available: False``; the report keeps round
EV as the headline).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import call_labels, calibration

__all__ = [
    "PLACEMENT_SCHEMA", "DEFAULT_UMA", "load_uma", "load_model",
    "placement_context", "PlacementModel", "outcome_pmf", "placement_ev",
]

PLACEMENT_SCHEMA = "m10-placement-v2"
DEFAULT_UMA = {"schedule": [15, 5, -5, -15], "unit": 1000.0, "oka": 0.0,
               "tie_break": "seat_order", "objective": "auto",
               "game_mode": call_labels.DEFAULT_GAME_MODE,
               "blend_lambda": 1.0}


_HERE = Path(__file__).resolve().parent
_CONFIG = _HERE / "config"


def load_uma(path=None) -> dict:
    """Load the uma config (defaults if the file is absent)."""
    cfg = dict(DEFAULT_UMA)
    p = Path(path) if path else _CONFIG / "m10_uma.json"
    if p.exists():
        try:
            with open(p) as f:
                cfg.update(json.load(f) or {})
        except (OSError, ValueError):
            pass
    for k, v in DEFAULT_UMA.items():
        cfg.setdefault(k, v)
    return cfg


def placement_context(snap: dict, seat: int, model=None, uma=None, *,
                      force_final: bool = False,
                      last_round_in_game: bool = False,
                      game_mode: str | None = None,
                      objective: str = "auto") -> dict:
    """One placement context shared by every decision lane (M12.6).

    The declaration lane (``call_model``), the claim lane (``claim_model``) and
    the per-discard ranking in ``report_own`` must agree on **which** round is
    priced and with which scores/uma; this function is the single place that
    resolves it.

    ``force_final`` is the review what-if: price a non-final round with the
    final-round placement tables.  ``last_round_in_game`` is the review-only
    actual last round of a game (a tobi can end a hanchan before South-4); it
    sets ``source="last_in_game"`` so the panel can label it as review-only.
    ``objective`` is ``auto`` / ``points`` / ``placement`` / ``blend``;
    ``objective_used`` is resolved against the model's ``applied`` flag, so a
    diagnostic-only model is still shown but never drives the order.
    """
    o = int(seat)
    meta = list(snap.get("round_meta") or [0] * 8)
    rctx = snap.get("round_context") or {}
    gmode = str(game_mode or rctx.get("game_mode")
                or (uma or {}).get("game_mode")
                or call_labels.DEFAULT_GAME_MODE)
    actual_final = call_labels.is_final_round(meta, game_mode=gmode)
    review_final = bool(last_round_in_game and not actual_final)
    force = bool(force_final or review_final)
    fr = dict(call_labels.last_round_state(meta, o, game_mode=gmode,
                                           force=force))
    if review_final:
        # an early-ended game's actual last round is not the scheduled final;
        # mark the provenance instead of pretending it is South-4
        fr["source"] = "last_in_game"
    fr["last_round_in_game"] = bool(last_round_in_game)
    fr["review_only"] = bool(review_final)
    scores = list(snap.get("scores_start") or rctx.get("scores_start")
                  or [25000] * 4)
    uma_cfg = dict(uma or getattr(model, "uma", None) or load_uma())
    available = bool(model is not None
                     and getattr(model, "available", lambda: True)())
    shown = bool(available and fr["active"])
    applied = bool(shown and getattr(model, "applied", True))
    obj = str(objective or "auto").lower()
    if obj in ("auto", "placement"):
        objective_used = "placement" if applied else "points"
    elif obj == "blend":
        objective_used = "blend" if applied else "points"
    else:
        objective_used = "points"
    return {
        "meta": meta, "game_mode": gmode, "fr": fr, "scores": scores,
        "uma": uma_cfg, "model": model, "seat": o, "available": available,
        "shown": shown, "applied": applied, "objective": obj,
        "objective_used": objective_used,
        "final_round_source": str(fr.get("source") or "not_final"),
        "final_round": bool(fr.get("active")),
        "is_dealer": bool(fr.get("is_dealer")),
        "forced": bool(force_final),
        "last_round_in_game": bool(last_round_in_game),
        "review_only": bool(review_final),
    }


_OUTCOMES = ("win_ron", "win_tsumo", "deal_in", "other_win", "draw")


def _features(scores, seat: int, meta_row, outcome: str,
              delta: float) -> np.ndarray:
    o = int(seat)
    sc = [float(x) for x in scores]
    others = [sc[i] for i in range(4) if i != o]
    mx, mn = max(others), min(others)
    mean = sum(others) / 3.0
    r = int(call_labels.rank_scores(sc)[o])
    ph = call_labels.phase_of(meta_row)
    m = list(meta_row) if meta_row is not None else [0, 0, 1, 0]
    oya = int(m[3]) if len(m) > 3 else 0
    out = str(outcome)
    if out in ("other_tsumo", "other_ron"):
        out = "other_win"
    if out not in _OUTCOMES:
        out = "draw"
    x = [sc[o] / 30000.0,
         (sc[o] - mx) / 10000.0,
         (sc[o] - mn) / 10000.0,
         (sc[o] - mean) / 10000.0]
    x += [1.0 if r == i else 0.0 for i in range(4)]
    x += [1.0 if o == oya else 0.0]
    x += [1.0 if ph == p else 0.0 for p in call_labels.PHASES]
    x += [1.0 if out == k else 0.0 for k in _OUTCOMES]
    d = float(max(-40000.0, min(40000.0, float(delta)))) / 8000.0
    x += [d]
    db = int(call_labels.delta_bucket(delta))
    nb = len(call_labels.DELTA_BUCKETS) - 1
    x += [1.0 if db == i else 0.0 for i in range(nb)]
    return np.asarray(x, dtype=np.float64)


class PlacementModel:
    """P(final rank) from a measured table + logistic backoff."""

    def __init__(self, cfg: dict, uma: dict | None = None):
        self.cfg = dict(cfg or {})
        self.schema = str(self.cfg.get("schema") or PLACEMENT_SCHEMA)
        self.game_mode = str(self.cfg.get("game_mode")
                             or call_labels.DEFAULT_GAME_MODE)
        self.uma = dict(uma or self.cfg.get("uma") or load_uma())
        self.kappa = float(self.cfg.get("kappa") or 0.0)
        self.prior = np.asarray(self.cfg.get("prior") or [0.25] * 4,
                                dtype=np.float64)
        self.prior = self.prior / max(1e-12, self.prior.sum())
        log = self.cfg.get("logistic") or {}
        self._mean = np.asarray(log.get("mean") or [], dtype=np.float64)
        self._std = np.asarray(log.get("std") or [], dtype=np.float64)
        self._W = np.asarray(log.get("W") or [], dtype=np.float64)
        self._b = np.asarray(log.get("b") or [0.0] * 4, dtype=np.float64)
        self._has_logistic = bool(self._W.size and self._mean.size
                                  and self._W.ndim == 2
                                  and self._W.shape[0] == self._mean.size)
        self.table = {str(k): np.asarray(v, dtype=np.float64)
                      for k, v in (self.cfg.get("table") or {}).items()}
        self.last_table = {str(k): np.asarray(v, dtype=np.float64)
                           for k, v in (self.cfg.get("last_table") or {}).items()}
        self.final_table = {str(k): np.asarray(v, dtype=np.float64)
                            for k, v in (self.cfg.get("final_table")
                                         or {}).items()}
        self.final_coarse_table = {
            str(k): np.asarray(v, dtype=np.float64)
            for k, v in (self.cfg.get("final_coarse_table") or {}).items()}
        self.kappa_final = float(self.cfg.get("kappa_final") or 0.0)
        self.final_continuation_rate = self.cfg.get("final_continuation_rate")
        self.enabled = bool(self.cfg.get("enabled", True))
        self.applied = bool(self.cfg.get("applied", self.enabled))
        self.blend_logistic = float(self.cfg.get("blend_logistic") or 0.0)
        self.rank_cal = list(self.cfg.get("rank_calibration") or [])
        self.rank_cal_final = list(self.cfg.get("rank_calibration_final")
                                   or [])

    # ------------------------------------------------------------------ #

    def available(self) -> bool:
        return bool(self.enabled)

    def _logistic(self, x: np.ndarray) -> np.ndarray:
        if not self._has_logistic:
            return self.prior.copy()
        z = (x - self._mean) / np.where(self._std > 1e-12, self._std, 1.0)
        logits = z @ self._W + self._b
        logits = logits - logits.max()
        e = np.exp(logits)
        return e / max(1e-12, e.sum())

    def _cell(self, table: dict, key: str):
        v = table.get(str(key))
        if v is None or len(v) < 5:
            return None, 0.0
        n = float(v[0])
        p = np.asarray(v[1:5], dtype=np.float64)
        s = p.sum()
        if n <= 0 or s <= 0:
            return None, 0.0
        return p / s, n

    def _scope_final(self, scope, meta_row) -> bool:
        """Resolve ``scope``: final-round serving vs the legacy path."""
        s = str(scope or "auto").lower()
        if s == "final":
            return True
        if s in ("last_dealer", "legacy"):
            return False
        return call_labels.is_final_round(meta_row, game_mode=self.game_mode)

    def _table_cell(self, table, key, *, kappa, back):
        p, n = self._cell(table, key)
        if p is None:
            return None, 0.0
        k = max(0.0, float(kappa))
        q = (n * p + k * back) / (n + k) if (n + k) > 0 else back
        return q, n

    def predict_pmf(self, scores, seat: int, *, outcome: str, delta: float,
                    meta_row, use_last: bool = True,
                    scope: str | None = None) -> dict:
        """Predict ``[p0, p1, p2, p3]`` plus provenance.

        ``scope`` is ``"auto"`` (final-round serving when the meta says the
        round is the final scheduled round), ``"final"`` (force the final-round
        cascade, used by the interface what-if switch) or ``"last_dealer"``
        (the legacy ended-only diagnostic path).
        """
        final = self._scope_final(scope, meta_row)
        key = call_labels.placement_key(scores, seat, meta_row, outcome, delta)
        x = _features(scores, seat, meta_row, outcome, delta)
        back = self._logistic(x)
        n_full = n_coarse = n = 0.0
        if final:
            key_c = call_labels.placement_key_coarse(scores, seat, meta_row,
                                                     outcome, delta)
            p_full, n_full = self._cell(self.final_table, key)
            p_coarse, n_coarse = self._cell(self.final_coarse_table, key_c)
            if p_full is not None:
                # hierarchical: the (sparse) full cell shrinks toward the
                # supported coarse cell, or toward the logistic if absent
                b = p_coarse if p_coarse is not None else back
                kf = max(0.0, float(self.kappa_final))
                p = ((n_full * p_full + kf * b) / (n_full + kf)
                     if (n_full + kf) > 0 else b)
                src, n = "final", n_full
            elif p_coarse is not None:
                p, n = self._table_cell(self.final_coarse_table, key_c,
                                        kappa=self.kappa, back=back)
                src = "final_coarse"
            else:
                p, n = self._table_cell(self.table, key, kappa=self.kappa,
                                        back=back)
                src = "table" if p is not None else "logistic"
                if p is None:
                    p, n = back, 0.0
            if p_full is not None or p_coarse is not None:
                support_n = max(n_full, n_coarse)
            else:
                support_n = n
            cal = self.rank_cal_final if len(self.rank_cal_final) == 4 \
                else self.rank_cal
            scope_used = "final"
        else:
            candidates = []
            if use_last:
                candidates.append(("last_table", self.last_table))
            candidates.append(("table", self.table))
            cell = None
            src = "logistic"
            for name, table in candidates:
                cell, nn = self._cell(table, key)
                if cell is not None:
                    n, src = nn, name
                    break
            if cell is None:
                p, n = back, 0.0
            else:
                k = max(0.0, float(self.kappa))
                p = (n * cell + k * back) / (n + k) if (n + k) > 0 else back
            support_n = n
            cal = self.rank_cal
            scope_used = "last_dealer"
        # A small logistic blend smooths the noisy empirical cell and keeps
        # score monotonicity under perturbation; 0 = pure table.
        b = max(0.0, min(1.0, float(self.blend_logistic)))
        if b > 0 and self._has_logistic:
            p = (1.0 - b) * p + b * back
        if len(cal) == 4:
            try:
                q = np.stack([calibration.isotonic_apply(p[k], cal[k])
                              for k in range(4)])
                p = np.maximum(q, 1e-9)
            except Exception:               # pragma: no cover - defensive
                pass
        p = np.maximum(p, 0.0)
        s = p.sum()
        p = p / s if s > 0 else self.prior.copy()
        return {"p_rank": p.tolist(), "n": float(n), "source": src,
                "key": key, "kappa": float(self.kappa),
                "kappa_final": float(self.kappa_final),
                "n_full": float(n_full), "n_coarse": float(n_coarse),
                "support_n": float(support_n), "final": bool(final),
                "scope": scope_used, "logistic": back.tolist()}

    def e_uma(self, p_rank) -> float:
        sch = np.asarray(self.uma.get("schedule") or [15, 5, -5, -15],
                         dtype=np.float64)
        p = np.asarray(p_rank, dtype=np.float64)
        return float(np.dot(sch, p))


def load_model(path=None, *, uma=None, strict: bool = False):
    """Load a placement model; ``None`` when the file is absent."""
    p = Path(path) if path else _CONFIG / "m10_placement.json"
    if not p.exists():
        if strict:
            raise FileNotFoundError(str(p))
        return None
    with open(p) as f:
        cfg = json.load(f)
    return PlacementModel(cfg, uma=uma or load_uma())


def outcome_pmf(branch: dict) -> dict:
    """Terminal outcome PMF of an ``ev_discard`` branch, call mass removed.

    Returns ``{outcome: (p, delta)}`` for the six terminal outcomes.  The
    declaration stick is **not** included in ``delta``; :func:`placement_ev`
    subtracts ``branch["stick_cost"]`` once.  ``p_call`` is non-terminal and
    is dropped (its mass is returned by :func:`placement_ev`).
    """
    t = branch.get("terminal") or {}
    od = branch.get("outcome_delta") or {}
    out = {}
    for k in ("win_ron", "win_tsumo", "deal_in", "other_tsumo", "other_ron"):
        p = float(t.get(k, 0.0) or 0.0)
        if p > 0:
            out[k] = (p, float(od.get(k, 0.0) or 0.0))
    p_draw = float(t.get("draw", 0.0) or 0.0)
    if p_draw > 0:
        pt = float(t.get("p_draw_tenpai", 0.0) or 0.0)
        pn = float(t.get("p_draw_noten", 0.0) or 0.0)
        if pt > 0:
            out["draw"] = (pt, float(od.get("draw_tenpai", 0.0) or 0.0))
        if pn > 0:
            key = "draw" if "draw" not in out else "draw_noten"
            out[key] = (pn, float(od.get("draw_noten", 0.0) or 0.0))
        if pt <= 0 and pn <= 0:
            out["draw"] = (p_draw,
                           float(od.get("draw_tenpai", 0.0) or 0.0))
    z = sum(p for p, _ in out.values())
    if z <= 0:
        return {}
    return {k: (p / z, d) for k, (p, d) in out.items()}


def placement_ev(branch: dict, scores, seat: int, meta_row, model,
                 *, uma: dict | None = None, use_last: bool = True,
                 scope: str | None = None) -> dict:
    """Integrate a branch's terminal PMF through the placement model."""
    if model is None or not getattr(model, "available", lambda: True)():
        return {"available": False, "reason": "no placement model"}
    pmf = outcome_pmf(branch)
    if not pmf:
        return {"available": False, "reason": "no terminal outcome mass"}
    stick = float(branch.get("stick_cost", 0.0) or 0.0)
    p_rank = np.zeros(4, dtype=np.float64)
    by = {}
    for outcome, (q, d) in pmf.items():
        r = model.predict_pmf(scores, seat, outcome=outcome,
                              delta=float(d) - stick, meta_row=meta_row,
                              use_last=use_last, scope=scope)
        p_rank += q * np.asarray(r["p_rank"], dtype=np.float64)
        by[outcome] = {"p": float(q), "delta": float(d) - stick,
                       "p_rank": r["p_rank"],
                       "e_uma": model.e_uma(r["p_rank"]),
                       "source": r["source"], "n": r["n"],
                       "n_full": r.get("n_full"), "n_coarse": r.get("n_coarse"),
                       "support_n": r.get("support_n"),
                       "level": r.get("source"), "final": r.get("final")}
    s = p_rank.sum()
    p_rank = p_rank / s if s > 0 else np.asarray(model.prior)
    call_mass = float((branch.get("terminal") or {}).get("call", 0.0) or 0.0)
    sources = {}
    for x in by.values():
        sources[x["source"]] = sources.get(x["source"], 0) + 1
    support = [x["support_n"] for x in by.values()
               if float(x.get("p") or 0.0) >= 0.01]
    out = {"available": True, "p_rank": p_rank.tolist(),
           "e_uma": model.e_uma(p_rank), "by_outcome": by,
           "call_mass": call_mass, "stick": stick,
           "sources": sources,
           "n": (min(support) if support else 0.0),
           "support_n": (min(support) if support else 0.0),
           "final": bool(any(x.get("final") for x in by.values())),
           "scope": ("final" if any(x.get("final") for x in by.values())
                     else "last_dealer"),
           "continuation": getattr(model, "final_continuation_rate", None),
           "note": ("placement EV integrates the branch terminal PMF; the "
                    "call mass is non-terminal and renormalised away; "
                    "opponents' deltas are marginalised")}
    return out
