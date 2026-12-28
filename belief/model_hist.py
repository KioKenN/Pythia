"""Checkpoint adapter: the shipped transformer as a batched predictor.

``HistModel`` loads ``params.msgpack`` + ``config.json`` from the shipped
``belief/results`` directory and serves the belief layer in one batched forward
pass (``predict_all``): static features from ``features.tile_features``, event
tokens from ``hist_tokens.tokenize_history`` over the public event prefix, and
the masked rows of the resulting delta projected back onto the exact
conservation constraints (``project`` -> ``model_gbm.ipf_balance``).  The
per-step danger/payment stack is assembled by ``danger_from_outputs`` on top of
the same batch, so no step costs a second forward.

The module imports JAX only inside functions, so the platform is chosen before
the first import.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import paths  # noqa: F401  (sys.path bootstrap; CPU JAX defaults)
from .calibration import apply_calibration, load_calibration, sigmoid

__all__ = ["HistModel", "gate_deal_by_ownership"]


def gate_deal_by_ownership(deal, hold_prob, r34):
    """M19 ownership gate for a per-opponent deal map.

    ``deal`` is the model's ``(3, 34)`` deal-in map ``p_tenpai * p_wait *
    p_ron``; ``hold_prob`` is the projected per-opponent P(holds >= 1 copy).
    An honour wait requires a copy in hand, so the map is multiplied by it.
    With **one** unseen copy at most one opponent can hold it, so the
    per-tile "any opponent" probability is the *sum* over opponents, not the
    independent product (which double-counts mutually exclusive holds).

    Returns ``(deal_gated, p_any, ownership_gated)``; ``hold_prob=None`` is
    the identity.
    """
    deal = np.asarray(deal, dtype=np.float64)
    p_any = 1.0 - np.prod(1.0 - np.clip(deal, 0.0, 1.0), axis=0)
    if hold_prob is None:
        return deal, p_any, False
    hp = np.asarray(hold_prob, dtype=np.float64)
    if hp.shape != deal.shape:
        return deal, p_any, False
    deal = np.array(deal, dtype=np.float64, copy=True)
    # honours only: a number wait (ryanmen/kanchan/penchan) does not require
    # the opponent to hold the winning tile, so the ownership gate must never
    # zero a number tile.
    deal[:, 27:] = np.clip(deal[:, 27:] * hp[:, 27:], 0.0, 1.0)
    p_any = 1.0 - np.prod(1.0 - deal, axis=0)
    r = np.asarray(r34, dtype=np.int64)
    for k in range(27, 34):
        if int(r[k]) == 1:
            p_any[k] = min(1.0, float(np.sum(deal[:, k])))
    return deal, p_any, True


class HistModel:
    """Saved HistBelief weights + IPF projection, serving the review pipeline."""

    def __init__(self, model_dir: str, device: str = "cpu",
                 use_calibration: bool = True):
        if device == "cuda":
            import os

            os.environ["JAX_PLATFORMS"] = "cuda"
        self.dir = Path(model_dir)
        with open(self.dir / "config.json") as f:
            self.config = json.load(f)
        # ``use_calibration=False`` is what the fitter uses: a calibration map
        # must never be fitted on top of another map (M6.2)
        self.calibration = (load_calibration(self.dir / "calibration.json")
                            if use_calibration else None)
        self.level = (load_calibration(self.dir / "prior_shift.json")
                      if use_calibration else None)
        # the refitted "8 or more han" payment sub-distribution (M7.1); absent
        # for an M6 checkpoint, in which case payments.HAN_TAIL_* is used
        self.pay_tail = ((self.calibration or {}).get("grid_tail")
                         if use_calibration else None)
        # per-family plan calibration (M8.6 Phase C); absent for an M6/M7 run
        self.plan_calibration = (load_calibration(self.dir / "plan_calibration.json")
                                 if use_calibration else None)
        import flax.serialization
        import jax

        from .nets_hist import config_from_json, make_model

        self.model = make_model(config_from_json(self.config))
        self.params = jax.device_put(
            flax.serialization.from_bytes(None,
                                          (self.dir / "params.msgpack")
                                          .read_bytes()))
        self._apply = jax.jit(self.model.apply)
        self._apply_override = jax.jit(self.model.apply)

    # ------------------------------------------------------------------ #
    def predict_all(self, events, ev_mask, X, concept_override=None,
                    suji=None, pay_ctx=None) -> dict:
        """Batched raw model outputs for already-built inputs.

        ``concept_override`` (B, 3, 15) replaces the predicted Milestone-4
        bottleneck vector for each opponent -- the concept-intervention path
        of the analyst report (no parameters involved, so a checkpoint is
        unchanged).

        ``suji`` (B, 3, 34) is the river-derived wait prior required by a
        model trained with ``use_wait_prior``.  Callers that only consume the
        delta head (the M5 report's ablations/timeline) may omit it: a uniform
        prior is substituted, which leaves the (unused) wait logits
        meaningless without changing any delta output.

        ``pay_ctx`` (B, 3, 2) = ``[is_dealer, is_ippatsu]`` is passed to a model
        trained with ``use_payments`` (Milestone 7.1) and ignored otherwise.
        Both are public facts; honba is not an input.  Omitting it for such a
        model substitutes zeros -- fine for the delta/concept paths, wrong for
        the grid, so ``danger_inputs`` always supplies the real values.
        """
        batch = {
            "events": np.asarray(events, dtype=np.int32),
            "ev_mask": np.asarray(ev_mask, dtype=np.float32),
            "X": np.asarray(X, dtype=np.float32),
        }
        if suji is not None:
            batch["suji"] = np.asarray(suji, dtype=np.float32)
        elif getattr(self, "config", {}).get("use_wait_prior", False):
            b = batch["X"].shape[0]
            batch["suji"] = np.full((b, 3, 34), 1.65 / 34.0, dtype=np.float32)
        if getattr(self, "config", {}).get("use_payments", False):
            if pay_ctx is None:
                # the grid head needs the public [is_dealer, is_ippatsu]; the
                # delta/concept paths do not, so a missing value only degrades
                # the (unused) grid outputs
                pay_ctx = np.zeros((batch["X"].shape[0], 3, 2),
                                   dtype=np.float32)
            batch["pay_ctx"] = np.asarray(pay_ctx, dtype=np.float32)
        if concept_override is None:
            out = self._apply(self.params, batch)
        else:
            batch["concept_override"] = np.asarray(concept_override,
                                                  dtype=np.float32)
            out = self._apply_override(self.params, batch)
        return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


    def calibrate_plans(self, logits, *, calibrated: bool = True) -> np.ndarray:
        """Sigmoid + per-family calibration for an already-computed logits row.

        Split out so a caller that already ran the batched forward (the review
        interface's bundle, or an ablation) pays no second pass.
        """
        p = 1.0 / (1.0 + np.exp(-np.clip(
            np.asarray(logits, dtype=np.float64), -50.0, 50.0)))
        if calibrated and self.plan_calibration:
            from .calibration import apply_calibration
            from .plan_labels import PLAN_FAMILIES
            p = np.stack([
                apply_calibration(p[:, i],
                                  (self.plan_calibration or {}).get(name))
                for i, name in enumerate(PLAN_FAMILIES)], axis=1)
        return p


    def _calibrated(self, p, head: str, regime: str):
        c = self.calibration or {}
        h = c.get(head) or {}
        spec = h.get(regime)
        if spec is None and "|" in str(regime):
            # composite "<regime>|<turn_bin>" keys fall back to the regime map
            spec = h.get(str(regime).split("|")[0])
        if spec is None:
            spec = h.get("global")
        return apply_calibration(p, spec) if spec else np.asarray(
            p, dtype=np.float64)

    def _calibrate_head(self, p, head: str, regime: str):
        """One head's full calibration: the isotonic/Platt map, plus the
        legal-ron shrinkage (M6.1) when ``head == "ron"``."""
        q = self._calibrated(p, head, regime)
        return self._ron_shrunk(q, regime) if head == "ron" else q

    def _calibrate_grid(self, p, key: str):
        """Per-stratum multivariate calibration of the (han, fu) grid (M7.1).

        ``key`` is ``"<regime>|<dealer|nondealer>"``; an absent composite key
        falls back to the per-regime map and then to ``"global"`` -- exactly
        the M6.2 fallback rule, so a stratum the no-harm guard rejected simply
        inherits its parent rather than being silently uncalibrated.
        """
        from .calibration import apply_grid_calibration

        g = (self.calibration or {}).get("grid") or {}
        spec = g.get(key)
        if spec is None and "|" in str(key):
            spec = g.get(str(key).split("|")[0])
        if spec is None:
            spec = g.get("global")
        return apply_grid_calibration(p, spec)

    def _ron_shrunk(self, p, regime: str):
        """Blend the legal-ron head toward its regime marginal (M6.1).

        Within the open/concealed regimes a public-feature logistic reaches
        AUC ~0.55 for ``ron`` -- the head adds variance, not information, so the
        calibrated move is a convex blend fitted on the calibration split
        (``calibration.json['ron_shrink']``).  Without a fitted spec this is the
        identity.
        """
        p = np.asarray(p, dtype=np.float64)
        spec = (self.calibration or {}).get("ron_shrink")
        if not spec:
            return p
        q = (spec.get("q") or {}).get(regime)
        if q is None:
            q = (spec.get("q") or {}).get("global")
        lam = float(spec.get("lam", 0.0))
        if q is None or lam <= 0.0:
            return p
        return (1.0 - lam) * p + lam * float(q)

    def danger_inputs(self, snaps, views) -> dict:
        """Batched forward inputs for the danger stack (public facts only).

        One ``predict_all`` call can serve the belief matrix, the concepts and
        the whole danger/payment stack for a batch of positions (the interface
        uses one batch per round instead of one forward per step).
        """
        from .features import tile_features
        from .hist_tokens import tokenize_history
        from .suji import prior_for_snap
        from .waits import ippatsu_state

        want_suji = bool(getattr(self, "config", {}).get("use_wait_prior",
                                                         False))
        want_pay = bool(getattr(self, "config", {}).get("use_payments", False))
        X, toks, mask, suji, pay = [], [], [], [], []
        for snap, view in zip(snaps, views):
            o = int(view["observer"])
            X.append(tile_features(snap, view, o))
            tk, mk = tokenize_history(snap.get("events_prefix", []), o)
            toks.append(tk)
            mask.append(mk)
            suji.append(prior_for_snap(snap, o))
            meta = snap.get("round_meta") or [0] * 8
            oya = int(meta[3])
            # [is_dealer, is_ippatsu]: both public facts (never honba, which is
            # applied to the payment at the end of the stack)
            ip, _dbl = ippatsu_state(snap.get("events_prefix", []))
            pay.append([[int((o + z + 1) % 4 == oya),
                         int(bool(ip[(o + z + 1) % 4]))] for z in range(3)])
        return {
            "events": np.asarray(toks, dtype=np.int32),
            "ev_mask": np.asarray(mask, dtype=np.float32),
            "X": np.asarray(X, dtype=np.float32),
            "suji": (np.asarray(suji, dtype=np.float32) if want_suji else None),
            "pay_ctx": (np.asarray(pay, dtype=np.float32) if want_pay else None),
        }


    def danger_from_outputs(self, out: dict, index: int, snap: dict,
                            view: dict, hold_prob=None) -> dict:
        """The danger/payment stack for ``position index`` of ``out``.

        ``out`` is the raw batch returned by :meth:`predict_all`; this is the
        assembly (head maps -> riichi override -> product -> deal map -> level
        -> payment grid -> rule masks last) with **no** forward pass of its own,
        so a caller that already ran the batch (the review interface, the
        report timeline) pays for exactly one model evaluation.

        The rule mask at the end covers both kinds of genbutsu: the opponent's
        own river *and* every tile discarded by somebody else after that
        opponent declared riichi (:func:`belief.waits.riichi_passed_types`) --
        a frozen riichi hand can never ron either, so those cells are exactly 0
        no matter what the heads or the calibration maps say.
        """
        from .concepts import rule_tenpai
        from .danger_stack import apply_danger_stack
        from .prior_shift import turn_bins
        from .waits import _fold, is_open_hand, riichi_passed_types

        i = int(index)
        o = int(view["observer"])
        passed = riichi_passed_types(snap.get("events_prefix") or ())

        i = int(index)
        o = int(view["observer"])
        want_pay = bool(getattr(self, "config", {}).get("use_payments", False))
        meta = snap.get("round_meta") or [0] * 8
        oya = int(meta[3])
        honba = int(meta[4])
        p_tenpai_raw = sigmoid(out["cpt_tenpai"][i])

        wait = sigmoid(out["wait_logits"][i])                 # (3, 34)
        ron = sigmoid(out["ron_logits"][i])                   # (3, 34)
        grid = None
        if want_pay:
            from .payments import grid_probs

            grid = grid_probs(out["grid_logits"][i])          # (3, 34, 24)
        r34 = np.asarray(view["r34"], dtype=np.int64)
        dead = r34 <= 0
        seats = [(o + z + 1) % 4 for z in range(3)]
        target = int(snap.get("target_actor", -1))
        p_tenpai = p_tenpai_raw.copy()
        tenpai_source = ["model"] * 3
        # M28: the model's structural tenpai and the live-wait probability are
        # separate.  A four-meld tanki is tenpai *by shape* (1.0) but the
        # concealed single can be a dead wait; the danger product uses the
        # public live posterior, the panel shows the rule shape and the risk.
        tenpai_shape = p_tenpai_raw.copy()
        tenpai_live = p_tenpai_raw.copy()
        dead_wait_risk = np.zeros(3, dtype=np.float64)
        wait_supported = np.ones(3, dtype=bool)
        river_mask = np.zeros((3, 34), dtype=bool)
        riichi = np.zeros(3, dtype=bool)
        for z, seat in enumerate(seats):
            declared = bool(snap.get("riichi_declared", [False] * 4)[seat])
            accepted = bool(snap.get("riichi_accepted", [False] * 4)[seat])
            riichi[z] = bool(declared or accepted)
            if accepted:
                p_tenpai[z] = 1.0
                tenpai_shape[z] = 1.0
                tenpai_live[z] = 1.0
                tenpai_source[z] = "rule: riichi accepted"
            elif declared:
                p_tenpai[z] = 1.0
                tenpai_shape[z] = 1.0
                tenpai_live[z] = 1.0
                tenpai_source[z] = "rule: riichi declared"
            else:
                rule = rule_tenpai(snap, view, seat)
                if rule is not None:
                    p_tenpai[z] = float(rule["live"])
                    tenpai_shape[z] = float(rule["shape"])
                    tenpai_live[z] = float(rule["live"])
                    dead_wait_risk[z] = float(rule["dead_wait_risk"])
                    tenpai_source[z] = str(rule["source"])
            for e in snap.get("rivers", [[]] * 4)[seat]:
                river_mask[z, _fold(e[0])] = True
            # a riichi hand is frozen at the declaration, so every tile somebody
            # else discarded afterwards is genbutsu as well (rule layer; the
            # mask is applied last in the stack, so no calibration map can
            # resurrect the cell)
            for t in passed[seat]:
                river_mask[z, int(t)] = True
            if seat == target:
                wait_supported[z] = False
        is_open = np.array([False if riichi[z] else is_open_hand(snap, seats[z])
                            for z in range(3)], dtype=bool)
        regimes = np.where(riichi, "riichi",
                           np.where(is_open, "open", "concealed"))
        actor = np.array([seats[z] == target for z in range(3)], dtype=bool)
        # riichi is itself a yaku: the legal-ron factor is 1 by rule unless the
        # tile is dead or public permanent furiten
        ron_override = (riichi[:, None] & ~dead[None, :] & ~river_mask)
        turn = int(snap.get("step_idx", snap.get("turn", 0)) or 0)
        st = apply_danger_stack(
            p_ten=p_tenpai, p_wait_cond=wait, p_ron=ron, regimes=regimes,
            dead=dead, furiten=river_mask, actor=actor,
            wait_support=wait_supported, ron_override=ron_override,
            calibrate=self._calibrate_head, level=getattr(self, "level", None),
            turn_bin=turn_bins(np.array([turn]))[0],
            grid=grid,
            dealer=np.array([(o + z + 1) % 4 == oya for z in range(3)],
                            dtype=bool) if want_pay else None,
            honba=honba, calibrate_grid=self._calibrate_grid,
            pay_tail=getattr(self, "pay_tail", None))
        wait, ron = st["wait"], st["p_ron"]
        p_wait, deal = st["p_wait"], st["deal"]
        deal, p_any, ownership_gated = gate_deal_by_ownership(
            deal, hold_prob, r34)
        top = [int(k) for k in np.argsort(-p_any)[:8] if p_any[k] > 1e-6]
        return {
            "available": True,
            "tenpai": p_tenpai,
            "tenpai_raw": p_tenpai_raw,
            "tenpai_shape": tenpai_shape,
            "tenpai_live": tenpai_live,
            "dead_wait_risk": dead_wait_risk,
            "tenpai_source": tenpai_source,
            "wait": wait,
            "p_wait": p_wait,
            "ron": ron,
            "deal": deal,
            "p_any": p_any,
            "ownership_gated": bool(ownership_gated),
            "top": top,
            "wait_supported": wait_supported,
            "riichi": riichi,
            "dead": dead,
            "river_mask": river_mask,
            "target_actor": target,
            "threat_class": list(regimes),
            "level_shift": None if st["shift"] is None else [
                float(x) for x in st["shift"]],
            "calibration": {
                "maps": bool(self.calibration),
                "level": bool(getattr(self, "level", None)),
                "pay_maps": bool((self.calibration or {}).get("grid")),
            },
            # Milestone-7 payment block (None for an M6 checkpoint)
            "pay_available": grid is not None,
            "honba": honba,
            "pay_grid": st.get("grid"),
            "pay_pmf": st.get("pay_pmf"),
            "pays": st.get("pays"),
            "e_pay": st.get("e_pay"),
            "e_pay_eff": st.get("e_pay_eff"),
            "p_mangan_plus": st.get("p_mangan_plus"),
            "p_mangan_plus_han": st.get("p_mangan_plus_han"),
            "loss": st.get("loss"),
            "loss_any": st.get("loss_any"),
        }


    def project(self, m0: np.ndarray, delta: np.ndarray, r34, caps):
        """M0 + delta -> exact-conservation matrix (34, 4)."""
        from .model_gbm import ipf_balance

        M = np.asarray(m0, dtype=np.float64) + np.asarray(delta, np.float64)
        return ipf_balance(M, np.asarray(r34), np.asarray(caps))
