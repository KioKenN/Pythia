"""Policy-conditional round-points EV of the own hand (Milestone 8.1).

M8.0 gives the exact value of the hand (``ownvalue``), the defensive
inventory (``defense``) and the measured hazard catalogue (the shipped EV
tables).  This module turns those ingredients into the mutually-exclusive
round-points account::

    E[Δ | discard d, policy, mode] =
        P(our ron)     * (exact ron value + honba + pot)
      + P(our tsumo)   * (exact tsumo value + honba + pot)
      - P(deal-in)     * E[loss | deal-in]
      - P(opp tsumo)   * our share
      + P(draw)        * draw payment (tenpai / noten)
      - riichi stick (when the declaration is part of the action)

The core is a finite-horizon **forward DP** over the abstract state
``(phase, shanten, wait config, safe inventory, threat state, turn)``:
the tenpai phase uses the scanner's ``tenpai_cycle`` table, the non-tenpai
phase uses ``develop``, and the fold branch uses the policy-consistent
``fold_policy`` cohort.  Every cell reports ``n``, ``kappa``, ``weight`` and
``source``.  The reference tables are **Tenhou priors, not truth**; the fit
is Majsoul calib and the shrinkage is toward the domain-shifted prior.
``visible4`` numbers use our Majsoul measurement and ``visible4`` honours
are an exact rule zero (see :func:`belief.classical.reference_danger`).

The model is deliberately **observational**: hazards are human continuation
under the observed mode, and the fold branch is a stated policy.  It is a
decision aid, not a causal counterfactual; alternative-discard/fold outputs
carry support flags.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import paths  # noqa: F401
from . import blocks, classical, defense, handvalue, ownhand, ownvalue
from . import shapes, two_step
# M27: the chiitoi final-wait arm's switches are read from ``belief.shapes``,
# where the profile lives; the local ``shapes`` name is shadowed inside
# ``ev_discard`` by the wait-shape map, so the names are bound here.
from .shapes import (CHIITOI_TANKI, CHIITOI_TANKI_FULL, CHIITOI_TANKI_ON,
                     CHIITOI_TANKI_WEIGHT, chiitoi_tanki_profile)
from .prior import NUM_TYPES, hold_prob as _hold_prob, public_view, wait_stats
from .scan_own import _TURN_REP, _ukeire_fine, _yaku_need_bin
from .waits import effective_hand, is_open_hand, structural_waits

__all__ = [
    "HazardModel", "load_hazard_model", "ev_discard", "ev_wait",
    "evaluate_discards", "fold_discard", "immediate_deal_rate", "turn_bin",
    "book_win", "support_flag", "threat_bin", "value_class_levels",
    "dora_levels", "blind_levels",
]

#: column layouts of the scanner tables
TC_COLS = ("win_ron", "win_tsumo", "deal_in", "other_tsumo", "other_ron",
           "draw", "stay", "call")
DV_COLS = ("down", "same", "up", "win_ron", "win_tsumo", "deal_in",
           "other_tsumo", "other_ron", "draw", "call")
FOLD_COLS = ("deal_in", "other_win", "draw", "survive", "call")

#: Whether the EV prices a future win with the measured **value-class** cell.
#:
#: ``False`` is the shipped decision rule.  The value-class cell is an
#: observational average of *other* hands whose value projection looked
#: similar; serving it as *this* hand's payoff let a class contrast that does
#: not replicate outrank the hand's own yaku plan (field report 760059 E1:
#: discarding ``2s`` moved the projection to ``chiitoi`` and the fitted cell
#: paid +502 points more than ``ittsuu``, though held-out it paid 105 less, so
#: ``2s`` beat the straight-keeping ``4p``).  The EV therefore prices the win
#: at the measured dora/aka level (M8.5.2) and takes the candidate differences
#: from the yaku-plan projection (Phase A).  Flip to ``True`` only for the
#: A/B measurement (``eval_ev --value-class``).
EV_USES_VALUE_CLASS = False

#: M12.3a: use the extended realistic plan class (every-suit honitsu/chinitsu,
#: live-copy yakuhai, tail discipline) as the measured payoff class.  Off until
#: the Phase B A/B; the legacy value class remains the scan/gate key.
EV_USES_REALISTIC_CLASS = False

#: M16 P1: use the measured **value-class** cell for the win-payment *level*
#: only, leaving the dora-class cell to price the within-decision variation.
#: This is deliberately narrower than :data:`EV_USES_VALUE_CLASS` (which serves
#: the class cell per candidate and was rejected by the 760059 E1 A/B because a
#: non-replicating class contrast reordered the discards).  A **decision-level**
#: level offset cannot reorder the candidates of an all-push decision; it only
#: corrects the absolute win level (and therefore the push/fold threshold).
#: ``evaluate_discards`` computes the offset and passes it as
#: ``value_level_delta``; the default is off and ``eval_ev --value-level`` is the
#: A/B.
EV_USES_VALUE_LEVEL = False
#: A/B flag for the plan-aligned class (the class of the plan that drives the
#: served value) instead of the legacy highest-``cred*value`` class.  Off until
#: the P1b gate; the scan writes the table additively as ``win_value_plan``.
EV_USES_PLAN_CLASS = os.environ.get("BELIEF_EV_VALUE_PLAN", "0") != "0"
#: Empirical-Bayes pseudo-count for the class level: ``w = n / (n + n0)``.  A
#: class cell with ``n = n0`` gets half its raw offset.
VALUE_LEVEL_N0 = 50.0
#: ``"blend"`` anchor weight (the other anchors are ``"mean"``, ``"max"`` and
#: ``"candidate"``).
VALUE_LEVEL_LAMBDA = 0.5
#: Clamp on the applied offset (round points), so a thin or anomalous cell
#: cannot rewrite the EV level.
VALUE_LEVEL_LO = -3000.0
VALUE_LEVEL_HI = 6000.0

#: M16 P2: allocate the DP's **call** mass over the measured post-call terminal
#: distribution instead of dropping it.  The DP books ``comp["call"]`` as an
#: absorbing branch (a chi/pon/kan by the observer ends the modelled path), so
#: the returned win/deal/draw probabilities are conditional on *no call* and sum
#: to ``1 - p_call``.  With this flag **and** a ``call_final`` table the row also
#: returns ``terminal_uncond`` (the call mass spread by ``P(final | call)``) and
#: the served ``p_win`` / ``p_deal_in`` / ``p_draw`` / ``p_other_*`` use it.
#: The EV point estimate is unchanged.  Off until the held-out A/B.
EV_TERMINAL_TWO_STAGE = False

#: M26: allocate the observer's own **call** mass over the measured
#: ``call_final`` continuation *in the EV*, not only in the reported PMF.
#:
#: The DP books ``comp`` (the terminal distribution) conditional on *no call*,
#: so the call branch contributes zero to the point estimate.  On the 608-decision
#: Tenhou gate the four legs sum to **0.825** predicted against **1.0** realised
#: (win −3.7 pp, deal −4.8 pp, other −6.6 pp, draw −2.4 pp), i.e. ~17.5 % of the
#: terminal mass is the observer's own call.  ``cont`` already carries the measured
#: ``P(terminal | call)`` weighted by the call mass (``_add_call_cont``), so this
#: arm prices that mass with the same win/loss/draw payoffs.
#:
#: Off by default (the A/B arm); ``BELIEF_EV_TWO_STAGE=1`` turns it on.
EV_EV_TWO_STAGE = os.environ.get("BELIEF_EV_TWO_STAGE", "0") != "0"

#: M26: re-anchor the **terminal composition** with the measured unconditional
#: PMF (``final_state``, M16 P4).
#:
#: The DP's served legs sum to ~0.825 of the realised terminal mass (the own
#: call is absorbed) and, more importantly, the *composition* is off: on the
#: 608-decision gate it predicts deal-in .095 / other .381 against realised
#: .143 / .447 (renormalised .115 / .462).  Re-pricing the difference at the
#: row's own payoffs is a **state-level scalar** (the measured PMF is the level
#: of the state, not of the candidate), so it corrects the push/fold threshold
#: without inventing a per-candidate contrast.  The offset is clamped and
#: shrunk by support; ``EV_EV_TERMINAL_LEVEL`` is the A/B switch (default off).
EV_EV_TERMINAL_LEVEL = (os.environ.get("BELIEF_EV_TERMINAL_LEVEL", "0") != "0")
EV_TERMINAL_LEVEL_N0 = float(
    os.environ.get("BELIEF_EV_TERMINAL_LEVEL_N0", "100"))
EV_TERMINAL_LEVEL_LO = -2500.0
EV_TERMINAL_LEVEL_HI = 2500.0

#: M31: how ``P(an opponent's win is a tsumo | an opponent wins)`` is served.
#:
#: The calibration scan counts an ``other_win`` **per post-discard state**, and the
#: sighting multiplicity depends on the terminal type: a ron is seen by the two
#: seats that neither won nor discarded (the discarder sees ``deal_in`` and the
#: winner ``win_ron``), a tsumo by the three non-winners.  The stored table's
#: ``n_tsumo / (n_tsumo + n_ron)`` is therefore biased **3:2** towards the tsumo
#: leg: it serves **0.4966** on the 20k calib fit while the round-level share is
#: **0.3964** (169,615 raw calib rounds) / **0.3910** (126,375 test rounds).
#: Only the tsumo leg is priced (a ron between two opponents costs the observer
#: nothing), so the bias over-charges the "an opponent wins" mass wherever the
#: share is applied: **the fold branch** (``policy="fold"``) and the ``P(final |
#: the observer calls)`` continuation that is reported as ``terminal_uncond``
#: and priced by the M26 two-stage arm.  The push branches do **not** use it --
#: the ``develop`` / ``tenpai_cycle`` cells carry ``other_tsumo`` and
#: ``other_ron`` as separate columns -- so on the standard gates the fix moves
#: only the fold EV (measured: the SMS ``c2g`` push/fold row, fold EV -1645.8 ->
#: -1480.8).  The charge is ``(share - 0.394) * p_other_fold * ~2,256``.
#:
#: ``legacy``    -- serve the per-state ratio unchanged (the pre-M31 behaviour;
#:                 this is the **control** now that ``incidence`` is the
#:                 shipped default).
#: ``incidence`` -- divide the tsumo count by 3 and the ron count by 2 first
#:                 (the **shipped default** since M31: the parameter served is
#:                 0.341 against a measured 0.333, where ``legacy`` served
#:                 0.433).  Exact for the sighting structure, needs no new
#:                 artifact, and reproduces the measured round-level share to 3
#:                 decimals on every stored fit (0.3967 vs 0.3964 on the 20k
#:                 calib fit).
#: ``round``     -- serve the round-level measurement
#:                 (``belief/config/other_win_split.json``, written by
#:                 ``python3 -m belief.fit_other_split``), falling back to
#:                 ``incidence`` wherever that file has no support.
OTHER_SPLIT_MODE = (os.environ.get("BELIEF_OTHER_SPLIT", "incidence") or
                    "incidence").strip().lower()
#: sightings of one terminal as ``other_win``: ``(tsumo, ron)``
OTHER_SPLIT_INCIDENCE = (3.0, 2.0)

#: M16 P3: how the measured reach curve is applied to the DP's development
#: chain.  ``"capped"`` is the M8.5 behaviour (the cumulative ``min(1, m/c)``
#: ratio applied at the same step index: it can only ever slow the chain, and
#: it is off by one step -- step ``k`` produces the k+1-th first-reach).
#: ``"per_step"`` applies the measured *incremental* ratio
#: ``inc_scale[k+1]`` to step ``k`` and allows a speed-up by moving the extra
#: improvement out of the stayed mass.  ``"refit"`` (M16 P3c) uses the pooled,
#: PAVA-smoothed table written by :mod:`belief.reach_refit` instead of the
#: per-cell ratio (falling back to the cell-local increment where the table has
#: no entry); it needs ``reach_inc`` on the model (``--reach-inc``).
#: ``"off"`` removes the correction.
EV_REACH_MODE = os.environ.get("BELIEF_REACH_MODE", "capped").lower()

#: M16 P3: serve the call-assisted first-reach as ``tenpai_first_turn_pmf``.
#: The DP books the observer's own chi/pon/kan as an absorbing branch, so its
#: first-reach curve is conditional on *no call*; the measured ``call_reach``
#: table supplies ``P(tenpai by k | call)`` and :func:`mix_first_reach` adds
#: the ``p_call * call_reach`` continuation.  Off until the Step-4 gate is
#: recorded -- the mixed curve is always reported separately as
#: ``tenpai_first_turn_pmf_mixed``.
EV_FIRST_REACH_CALL_MIX = (os.environ.get("BELIEF_FIRST_REACH_CALL_MIX", "0")
                           != "0")

#: M18: use the belief live-wall composition for the one-draw acceptance
#: probability.  The normal statistic ``ukeire / unseen_total`` assumes the
#: unseen pool is uniform; the belief matrix's hidden-wall region ``M[:, 3]``
#: carries the learned composition (opponents keep the tiles they need).  When
#: on, the DP's **first** development step is scaled by ``p_live / p_unseen``
#: with the mass conserved in ``same``.  The row always reports both numbers;
#: the flag only decides whether the measured development step uses the live
#: ratio.  Off by default: this is an arm until the held-out A/B.
EV_LIVE_ACCEPTANCE = os.environ.get("BELIEF_LIVE_ACCEPTANCE", "0") != "0"

#: M18: use the belief live-wall expectation for a tenpai wait's copy bin.
#: ``tenpai_cycle`` is keyed by the **unseen** wait count; the belief wall says
#: how many of those copies are actually left in the wall.  On, the measured
#: cell is selected by ``_live_bin(round(sum(M[k, 3] for k in waits)))``.
#: Off by default (the legacy serving path is byte-identical).
EV_LIVE_WAIT_BIN = os.environ.get("BELIEF_LIVE_WAIT_BIN", "0") != "0"

#: M19: fade threshold for a thin measured deal-in cell.  A cell with
#: ``n >= n_min`` used to be served verbatim, so a 51-sample ``n=51, events=7``
#: turn/dora cell (q=13.7 %) overrode a 557-sample coarse cell (q=10.1 %) and a
#: 2,000+ sample model head (8.0 %).  Below this threshold the empirical rate is
#: blended with the next coarser supported cell:
#:
#:     q = (n_fine * q_fine + w * q_coarse) / (n_fine + w),
#:     w = max(0, EV_DEAL_FADE_N - n_fine)
#:
#: The blend is EV-serving specific (``deal_rate``), not a global ``n_min``
#: change, so the existing scan/eval gates keep their tables.
EV_DEAL_FADE_N = float(os.environ.get("BELIEF_EV_DEAL_FADE_N", "150"))

#: M34: thin-cell blend for the tenpai hazard table.  A larger scan lets finer
#: ``tenpai_cycle`` keys cross ``n_min=50``; a 152-sample cohort was then served
#: verbatim over a 14,884-sample parent (``unknown`` shape fell through to the
#: pooled parent at 20k).  With ``fade > 0`` a chosen cell with ``n < fade`` is
#: blended with the next coarser supported level of the same hierarchy:
#:
#:     rate = (n_fine * rate_fine + w * rate_coarse) / (n_fine + w),
#:     w = fade - n_fine
#:
#: ``0`` is the pre-M34 behaviour (off; the A/B control).
EV_TENPAI_FADE_N = float(os.environ.get("BELIEF_TENPAI_FADE_N", "0") or 0)

#: M34 Phase 3: **event-aware** support.  ``n_min`` counts rows, and a larger
#: scan lets fine cells cross it while still holding almost no *resolved*
#: outcomes (at 100k, 63 % of the served ``tenpai_cycle`` cells have <= 10
#: deal-in events).  ``events`` is the informative-outcome count of the cell:
#:
#:   * ``tenpai_cycle`` / ``wait_visible``: resolved cycles
#:     (win_ron + win_tsumo + deal_in + other_tsumo + other_ron + draw) -- the
#:     ``stay`` / ``call`` columns carry no hazard information;
#:   * ``develop*``: terminal hazard outcomes (win_ron + win_tsumo + deal_in +
#:     other_tsumo + other_ron + draw) -- the transition columns are dense.
#:
#: ``*_MIN_EVENTS`` is a hard floor (a cell below it is not served, the next
#: supported parent is); ``*_FADE_EVENTS`` is an empirical-Bayes blend toward
#: that parent with the missing events converted to rows at the cell's own
#: event rate,
#:
#:     w = n_fine * (fade_events - events) / events,
#:
#: so one setting is scale-free across the 20k / 100k / 1M scans.  ``0`` is the
#: pre-M34 behaviour (off, byte-identical; the A/B control).
#:
#: M35: the shipped default is ``EV_TC_FADE_EVENTS = 400`` on the 1M scan.
#: Deep 2,000-round test sample (n=3,065): served top-1 57.49% vs 56.48%
#: (20k) and 57.10% (1M base), paired 132 W / 101 L (p=0.049) and 36 W / 24 L
#: (p=0.155 vs 1M base); tenpai top-1 86.73% vs 84.14% (31 W / 15 L, p=0.026);
#: standard-tier gates all pass (claims agreement 74.83% vs 75.17%).  The
#: develop fade stays ``0`` (not measured).
EV_TC_MIN_EVENTS = float(os.environ.get("BELIEF_TC_MIN_EVENTS", "0") or 0)
EV_TC_FADE_EVENTS = float(os.environ.get("BELIEF_TC_FADE_EVENTS", "400") or 0)
EV_DV_MIN_EVENTS = float(os.environ.get("BELIEF_DV_MIN_EVENTS", "0") or 0)
EV_DV_FADE_EVENTS = float(os.environ.get("BELIEF_DV_FADE_EVENTS", "0") or 0)

#: M12.3c: when the fine table is active, enforce a monotone transition (a
#: lower shanten cannot have a smaller measured improvement chance than a
#: worse shanten at the same acceptance).  The raw cell and the source are
#: reported; the EV values are still the same DP, only the transition changes.
#: ``BELIEF_DEVELOP_CONSISTENT=0`` is the A/B control.
EV_DEVELOP_CONSISTENT = (
    os.environ.get("BELIEF_DEVELOP_CONSISTENT", "1") != "0")

#: M21.4 diagnostic switch: serve the fine ``ukeire/block/yaku`` develop bins.
#: ``fine_tables=True`` with this off isolates the monotone floor (coarse cells
#: + ``develop_consistent``) from the fine-cell lookup.
EV_FINE_BINS = True

#: M25: serve the **ukeire split** of the non-tenpai ``develop`` cell.
#:
#: The coarse cell saturates at ``9+``, so a 1-shanten hand with 13 live
#: improving tiles (East 2: 4s) and one with 21 (9p) are the same measured
#: transition even though the scan already records them separately.  The 20k
#: ``--fine`` scan's ``develop_fine`` table has the split (``9-12 / 13-18 /
#: 19-27 / 28+``) and sums back to the coarse table **exactly** (387 cells,
#: 0 differences on the shipped model), so this arm is a pure serve change:
#: ``develop(..., uke_n=<exact count>)`` looks the fine cell up.  No rescan.
#:
#: ``BELIEF_DEVELOP_SPLIT`` values:
#:
#: * ``dev5`` (**shipped default**, M26) -- shanten-aware merge of only the
#:   sparse low bins (shanten 1 full; shanten 2 ``0-4``; shanten 3 ``0-8 /
#:   9-18``; shanten 4+ ``0-18``);
#: * ``off`` -- the coarse ``9+`` cell, byte-identical to M24 (the A/B control);
#: * ``dev4`` -- the scan's own four-way split;
#: * ``dev3`` -- M25's ``9-12 / 13-18 / 19+`` (merges the two top bins).
#:
#: M25 measurement (2026-12-04): the split is a real aggregate win -- on the
#: 786-row WWYD book ``dev5`` beats the M24 value-first control by **+0.89 pp
#: all / +0.78 pp clean / +0.28 pp discard** (47.07 / 46.82 / 45.92 vs
#: 46.18 / 46.04 / 45.64); on the paired Tenhou gate (n=608) human top-1 is
#: **53.62 % vs 53.12 %** and served regret **1.7708 vs 1.8815**.  M25 kept it
#: opt-in because it broke ``c2f`` and the ``ev_mean_error`` level gate.
#:
#: M26 (2026-12-04, shipped) closed the product blocker and most of the level:
#:
#: * the reach ratios are now computed on the transition the DP steps
#:   (``develop_consistent``), not the raw cell -- the served reach used to
#:   over-shoot the measured curve by ~1.1 pp weighted (sh1-3) and ~13 pp on
#:   ``c2f``'s late-turn ``28+`` cell;
#: * the split is scoped to **noten** decisions (``dev_split_ok``): a tenpai
#:   hand's break alternative keeps the coarse cell, so ``c2f`` serves
#:   ``riichi`` again and the statistical-book tests pass;
#: * the measured per-bin reach (``EV_REACH_FINE``) is available but **off** --
#:   it is slightly negative on the book (46.56 vs 46.95 all);
#: * the level delta of the split falls from +108 to **+64** (Tenhou 608:
#:   399.9 -> 463.5, MAE flat 2977 -> 2984); the remaining bias is the baseline
#:   tenpai/terminal composition, not the split (see the M26 notes and
#:   ``payment_metrics``).
#:
#: The arm is only active when the model carries ``develop_fine``; otherwise
#: the coarse table is served as before.  It never enables the M21.4
#: ``block``/``yaku`` fine cells (the measured-negative overlay).
EV_DEVELOP_SPLIT = os.environ.get("BELIEF_DEVELOP_SPLIT",
                                  "dev5").strip().lower()

#: M26: serve the **first-reach curve** of the same acceptance split.
#:
#: M25 split the non-tenpai ``develop`` cell but left the reach target coarse:
#: ``tenpai_curve`` looked the measured curve up at ``9+`` while the DP stepped
#: a ``9-12`` / ``19-27`` / ``28+`` transition.  The scan already writes the
#: per-fine-bin curve (``speed_curve_fine``, 792 five-part cells after pooling
#: over ``block_bin``; 99.4 % of states have ``n >= n_min``), and the bins need
#: corrections in **both** directions (``9-12`` is under the chain at early
#: turns, ``28+`` is over it), so the coarse target + the monotone floor is a
#: proxy rather than a measurement.
#:
#: On, ``_measured_curve`` tries the split's fine label first and backs off to
#: the coarse ``tenpai_curve`` table below ``n_min``.  ``off`` (the shipped
#: default until the M26 A/B) keeps the coarse curve byte-identically.
#:
#: **M27 Phase 3** adds ``BELIEF_REACH_FINE=auto``: the fine curve is used only
#: where the DP is *already* stepping the fine develop cell (``uke_n`` is
#: passed) **and** that cell is supported, i.e. exactly the states the E2 field
#: case needs.  ``on`` keeps M26's broad arm; both leave the coarse backoff.
EV_REACH_FINE_MODE = os.environ.get("BELIEF_REACH_FINE", "anchor").strip().lower()
EV_REACH_FINE = EV_REACH_FINE_MODE in ("1", "on", "true", "yes", "all")
EV_REACH_FINE_AUTO = EV_REACH_FINE_MODE in ("auto",)
#: M28: use the fine curve for **ordering only** -- rescale it so its final
#: level equals the coarse measured reach (the M27 review's arm (b)).  This
#: keeps the level the book/Tenhou gates calibrated and restores the fine
#: 19-vs-57-ukeire separation that the coarse ``9+`` cap flattens.
#:
#: The broad anchor changed 4 book rows (1 W / 3 L: the win is 1-shanten, the
#: three losses are 2-shanten).  The shipped arm is scoped to **shanten >= 3**
#: (the E3 field case), where the book is 0 / 0.  ``BELIEF_REACH_FINE=anchor_all``
#: is the broad arm, ``0`` the control, and ``BELIEF_REACH_FINE_MIN_SH`` the
#: scope.
EV_REACH_FINE_ANCHOR = EV_REACH_FINE_MODE in ("anchor", "anchor_all")
EV_REACH_FINE_ANCHOR_MIN_SH = (
    0 if EV_REACH_FINE_MODE == "anchor_all"
    else int(os.environ.get("BELIEF_REACH_FINE_MIN_SH", "3") or 3))

#: M12.2 EV-tie width (round points).  Rows whose EV is within this band are
#: ordered by the mechanical tile-logic key (``belief.blocks``), never by an
#: invented point bonus.  The default is deliberately small: it groups the
#: coarse-cell ties (760060 E1 step 5 is a 0.1-point spread) without lifting a
#: row that is a genuine ~30 points worse.  Calibrate on the calib early slice.
EV_TIE_EPS = 25.0

#: M12.3 value-tile tie width (round points).  Inside this band the book's
#: "when equally efficient, prefer dora/yaku" rule wins: a candidate that
#: discards a dora / functional yakuhai is ranked after one that keeps it.
#: The raw EV is still shown unchanged; a genuine larger speed loss wins.
DORA_TIE_EPS = 25.0

#: M12.2 early-game tile-logic mode.  In the first ``EV_EARLY_TURN_MAX`` own
#: turns, with no threat and no tenpai option, the candidate order is the
#: mechanical block key rather than the coarse measured EV.  The EV values are
#: still reported; only the ranking changes.  This is the direct answer to the
#: field reports (760060 E1 step 13: a 1-shanten with 8 tiles was ranked below
#: a 2-shanten with 27 because the measured ``develop`` cell inverted them).
#: The M12.3 fine table will replace this with a measured transition; keep the
#: switch explicit so the A/B is honest.
#:
#: M40: ``BELIEF_EARLY_MECHANICAL=0`` lets the measured EV order those early
#: decisions as well (measured 2026-12-29: worse -- human top-1 36 W / 65 L on
#: the deep tier, so the shipped default ``1`` keeps the mechanical order).
EV_EARLY_MECHANICAL = (
    os.environ.get("BELIEF_EARLY_MECHANICAL", "1") != "0")
EV_EARLY_TURN_MAX = 6

#: M24: what may send the **whole** candidate set to the early book order
#: instead of ordering each EV band (``early_whole_set``).
#:
#: The whole-set route exists for the functional-yakuhai plan (760060 E1: the
#: no-call EV under-prices a live honour pair, as the M14 L4 calibration
#: measured).  It was gated on ``any`` candidate projecting a yakuhai plan, and a
#: single such candidate switches the *entire* decision away from the EV: the
#: 2026-11-24 WWYD East 3 case (hand ``1p3p4p5p6p8p 4s4s5s5s6s7s haku haku``,
#: turn 3, drawn dora 8p) kept the whole set in book order because the 4p/5p/6p
#: rows projected ``yakuhai 31``, and served the dora at EV #5, 374 points
#: (29 %) below the EV-best 1p.
#:
#: ``served`` is the **shipped default** (M24, 2026-12-03): the 786-row book
#: ledger is unchanged (0 rows flip -- no book hand projects a yakuhai plan
#: only on a non-top candidate), the 10 ``m12_cases`` field cases and the 30
#: statistical-book cases still pass, and it removes the failure mode above
#: (East 3 serves 7s at EV #4 instead of the dora 8p at EV #5, 374 points
#: below the EV-best; the dora discard was 29 % off).  ``any`` is the M20
#: control for the A/B; ``off`` never takes the whole-set route.
#: ``BELIEF_EARLY_YAKUHAI`` selects the mode.
EV_EARLY_YAKUHAI = os.environ.get("BELIEF_EARLY_YAKUHAI", "served").lower()

#: M13.0: order an **EV tie band** by the book's isolated-first rule, then the
#: exact unseen ukeire, then the mechanical key.  The M13.0 one-player
#: oracle pilot measured this key against exact
#: E[tsumo score]: mean exact regret -19 % overall (94.4 -> 76.4 points) with
#: the M12 early slice and its field cases unchanged.  A full early-mode
#: override would read -24 % but flips the checked 760060 E1 step-5 case
#: (the oracle has the two tiles within ~5 points while our measured EV
#: prefers 1s by 32), so the early order stays the book order.
#: It is a key only -- every EV value is untouched.  ``BELIEF_HISO=0``
#: restores the M12 mechanical-only tie band for the A/B.
EV_HISO_TIEBREAK = os.environ.get("BELIEF_HISO", "1") != "0"

#: M1a/M2 (2026-11-24): order an **EV tie band** with the book's shape key
#: (:func:`belief.shapes.tiebreak_key`) instead of the mechanical key.  It is
#: a key only -- every EV value is untouched.  This is the **default** M2
#: order: the 400-round Tenhou gate is +1.0 pp human top-1 (53.6% -> 54.6%)
#: and the book A/B is +0.7 pp clean primary (42.8% -> 43.5%).
#: ``BELIEF_SHAPE=0`` restores the M12/M13 (Hiso/mechanical) order for the A/B.
EV_SHAPE_TIEBREAK = os.environ.get("BELIEF_SHAPE", "1") != "0"

#: M2: allow the shape key to order an **all-tenpai** EV band.  This is the
#: measured M2 gain (the claim / post-discard rows and one agari-top row) and
#: is on whenever the shape key is on.  ``BELIEF_SHAPE_TENPAI=0`` restores the
#: M1a behaviour (the shape key only orders bands that contain a non-tenpai
#: candidate) for the A/B.
EV_SHAPE_TENPAI = os.environ.get("BELIEF_SHAPE_TENPAI", "1") != "0"

#: M1b: add the exact two-step shape score to every candidate (closed, no
#: threat).  It is reported as ``shape_ev`` and can break the EV band after
#: the static shape key.  ``BELIEF_SHAPE_LOOKAHEAD=1`` enables it;
#: ``BELIEF_SHAPE_TOPK`` caps the draw expectation and
#: ``BELIEF_SHAPE_BUDGET`` is a per-decision seconds guard (the remaining
#: candidates keep ``None`` and fall back to the static key / EV).
EV_SHAPE_LOOKAHEAD = os.environ.get("BELIEF_SHAPE_LOOKAHEAD", "0") != "0"
SHAPE_LOOKAHEAD_TOP_K = int(os.environ.get("BELIEF_SHAPE_TOPK", "6"))
SHAPE_LOOKAHEAD_BUDGET = float(os.environ.get("BELIEF_SHAPE_BUDGET", "0.05"))

#: M2 (RMS 1.5): compute the one-ply ``good / total`` acceptance split at
#: 1-shanten in the shape summary.  It is the tie-break input the book's
#: iishanten table calls for; it never changes an EV value.  It costs more
#: than the count terminal, so ``BELIEF_SHAPE_QUALITY_BUDGET`` bounds the
#: per-hand work (remaining improving tiles keep the class prior).
EV_SHAPE_QUALITY = os.environ.get("BELIEF_SHAPE_QUALITY", "0") != "0"
SHAPE_QUALITY_BUDGET = float(
    os.environ.get("BELIEF_SHAPE_QUALITY_BUDGET", "0.08"))

#: M2: the final fallback of the shape tie-break.  ``hiso`` reuses the M13
#: isolated-first + exact-unseen-ukeire key; ``mech`` keeps M1a's mechanical
#: key.  A/B only.
SHAPE_FALLBACK = os.environ.get("BELIEF_SHAPE_FALLBACK", "mech")

#: M22 (block integrity): inside an EV tie band, order a **developing** hand
#: by what the discard breaks *before* the shape terminal.  The shape terminal
#: is a monotone function of live acceptance, i.e. the same quantity the EV has
#: already declared tied, so the band was being ordered by ukeire twice, and a
#: discard that broke a completed set to gain a tile or two could win the tie
#: (``belief.audit_blocks``: 173 -> 132 unit-breaking served discards, the
#: in-band share 41 -> 17, on 1,972 decisions).
#:
#: **MEASURED NEGATIVE — default OFF.**  On the 786-row WWYD book ledger
#: (40k fit, ``python3 -m belief.wwyd_cases``) the clean primary falls
#: **45.27 % -> 36.96 %** (all 45.67 % -> 37.40 %), i.e. it gives back the whole
#: M2 shape-key gain: putting the discard class first reduces the band order to
#: the mechanical key, which the WWYD accuracy study already measured as
#: the worse order (36.1 % vs 42.8 % in M1a).  The audit's "fewer unit breaks"
#: is therefore *not* the book's preference: inside an EV tie the book wants the
#: better shape/wait, not the more conservative block.  Keep the switch for
#: diagnosis and for a future variant that only demotes *completed-group*
#: breaks (never pairs/joints) inside a band.
#: ``BELIEF_BLOCK_TIE=1`` enables the M22 arm.
EV_BLOCK_TIEBREAK = os.environ.get("BELIEF_BLOCK_TIE", "0") != "0"

#: M23 (next-tenpai shape): the DP reaches tenpai through a generic state priced
#: at ``shape="unknown"`` / ``live="1-2"``, i.e. the kanchan/tanki level, while
#: the measured ``tenpai_cycle`` table says a **ryanmen** tenpai wins ~20 % of
#: cycles at turn 5-8 against ~7 % for a kanchan / tanki.  When the candidate is
#: 1-shanten the iishanten structure says which tenpai family the hand is
#: heading for (:func:`belief.shapes.next_tenpai_bin`) and the DP then prices
#: the *first* tenpai transition with that measured cell.
#:
#: **MEASURED NEGATIVE — default OFF.**  On the WWYD book ledger the clean
#: primary falls **45.27 % -> 41.89 %** (all 45.67 % -> 42.37 %) at 40k.  The
#: rule-mapped family is too coarse (530 of 761 applications are "ryanmen") and
#: it is applied only to the first transition, so the pyramid is inconsistent:
#: the first cycle gets a 20 % tenpai win rate and every later cycle keeps the
#: 7 % placeholder.  The blindspot is real (a ryanmen is worth ~3x a kanchan)
#: but it has to be *measured*: tabulate, per 1-shanten state, the wait family
#: the hand actually reached next cycle (``next_tenpai(state)`` in the scan) and
#: serve that distribution instead of a rule map.
#: ``BELIEF_NEXT_TENPAI=1`` enables the M23 arm.
EV_NEXT_TENPAI = os.environ.get("BELIEF_NEXT_TENPAI", "0") != "0"


def turn_bin(turn: int) -> str:
    """Scanner turn bins (the book's junme convention)."""
    t = int(turn)
    if t <= 4:
        return "1-4"
    if t <= 8:
        return "5-8"
    if t <= 12:
        return "9-12"
    if t <= 16:
        return "13-16"
    return "17+"


def _rep_turn(tb: str) -> float:
    return float(_TURN_REP.get(str(tb), 8.0))


def value_class_levels(shanten, ukeire, tb, mode, dealer, family,
                       han_bucket, dora_class) -> list:
    """Backoff levels of the measured **value-class** cell (M8.6 Phase B).

    The finest level is the exact state + class; then the usual
    ``shanten``/``ukeire`` coarsening, a dealer-only class cell, a fully pooled
    class cell, and finally family+dora (the class without the han bucket).
    The gate in :mod:`belief.eval_value` uses the same list, so the measurement
    cannot drift from what ``win_payment`` serves.
    """
    d = str(int(bool(int(dealer))))
    fam, hb, dc = str(family), str(han_bucket), str(dora_class)
    return [
        [int(shanten), ukeire, tb, mode, d, fam, hb, dc],
        [int(shanten), ukeire, None, mode, d, fam, hb, dc],
        [int(shanten), None, None, mode, d, fam, hb, dc],
        [None, None, None, None, d, fam, hb, dc],
        [None, None, None, None, None, fam, hb, dc],
        [None, None, None, None, None, fam, None, dc],
    ]


def dora_levels(shanten, ukeire, tb, mode, dealer, dora_class) -> list:
    """Backoff levels of the measured **dora-class** cell (M8.5)."""
    d = str(int(bool(int(dealer))))
    dc = str(dora_class)
    return [
        [int(shanten), ukeire, tb, mode, d, dc],
        [int(shanten), ukeire, None, mode, d, dc],
        [int(shanten), None, None, mode, d, dc],
        [None, None, None, None, d, dc],
    ]


def blind_levels(shanten, ukeire, tb, mode, dealer) -> list:
    """Backoff levels of the value-blind cell."""
    d = str(int(bool(int(dealer))))
    return [
        [int(shanten), ukeire, tb, mode, d],
        [int(shanten), ukeire, None, mode, d],
        [int(shanten), None, None, mode, d],
        [None, None, None, None, d],
        [None, None, None, None, None],
    ]


def threat_bin(n_riichi: int, n_open: int) -> str:
    """Threat bin of the shipped hazard tables (scanner keys)."""
    if int(n_riichi) >= 2:
        return "2+riichi"
    if int(n_riichi) == 1:
        return "1riichi"
    return "open" if int(n_open) >= 1 else "none"


def _live_bin(n) -> str:
    n = int(n)
    return "0" if n <= 0 else "1-2" if n <= 2 else "3-4" if n <= 4 else "5+"


def live_acceptance_stats(view: dict, M, needed, *,
                          snap: dict | None = None) -> dict:
    """One-draw acceptance probability: unseen pool vs the belief live wall.

    ``p_unseen`` is the normal-statistics baseline
    ``sum(r34[k] for k in needed) / sum(r34)``.  ``p_live`` replaces the
    numerator and denominator with the belief matrix's hidden-wall region
    ``M[:, 3]`` -- the composition the next live-wall draw is expected to
    follow.  If the acceptance tiles are concentrated in the wall the live
    probability is higher; if the opponents are keeping them it is lower.

    ``ratio = p_live / p_unseen`` is the multiplicative correction
    :func:`ev_discard` applies to the first measured development step when
    ``live_acceptance=True``.  The wall region is the belief's merged hidden
    wall (live draws + dead wall); the live-total scale cancels, so the
    one-draw probability is the region's composition share.  This is the
    proportional live-wall assumption documented in the M18 pilot: the
    acceptance set is exact, the per-tile live counts are the model's.
    """
    need = sorted({int(k) for k in (needed or ())
                   if 0 <= int(k) < int(NUM_TYPES)})
    r = list(view.get("r34") or [])
    unseen = int(sum(int(r[k]) for k in need)) if r else 0
    unseen_total = int(sum(int(x) for x in r)) if r else 0
    p_unseen = (float(unseen) / float(unseen_total)) if unseen_total else None
    live = live_total = None
    if M is not None:
        try:
            Mm = np.asarray(M, dtype=np.float64)
            if (Mm.ndim == 2 and Mm.shape[0] >= int(NUM_TYPES)
                    and Mm.shape[1] >= 4):
                w = np.maximum(Mm[:, 3], 0.0)
                live = float(sum(float(w[k]) for k in need))
                live_total = float(w.sum())
        except Exception:                 # pragma: no cover - defensive
            live = live_total = None
    p_live = (live / live_total) if (live_total and live_total > 0) else None
    ratio = ((p_live / p_unseen)
             if (p_live is not None and p_unseen and p_unseen > 1e-12)
             else None)
    live_draws_left = None
    if snap is not None:
        try:
            live_draws_left = max(0, 70 - int(snap.get("live_draws") or 0))
        except Exception:                 # pragma: no cover - defensive
            live_draws_left = None
    return {
        "available": bool(need) and p_unseen is not None,
        "needed": need, "n_needed": len(need),
        "unseen": int(unseen), "unseen_total": int(unseen_total),
        "wall": (None if live is None else float(live)),
        "wall_total": (None if live_total is None else float(live_total)),
        "p_unseen": p_unseen, "p_live": p_live,
        "p_advance": (p_live if p_live is not None else p_unseen),
        "ratio": ratio, "live_draws_left": live_draws_left,
        "capacity_wall": int((view.get("caps") or [0, 0, 0, 0])[3]),
        "source": ("belief_wall" if p_live is not None else "unseen"),
        "note": ("proportional live-wall assumption; the acceptance set is "
                 "exact and M[:, 3] is the belief's hidden-wall composition"),
    }


def _scale_down(down: float, same: float, up: float,
                ratio: float) -> tuple:
    """Scale the shanten-down mass, keeping ``down + same + up`` fixed."""
    total = float(down) + float(same) + float(up)
    room = max(0.0, total - float(up))
    new_down = min(room, max(0.0, float(down) * float(ratio)))
    new_same = max(0.0, room - new_down)
    return new_down, new_same


def reach_step_scale(step: int, inc_by_k: dict, *,
                     fallback: float = 1.0) -> float:
    """Reach scale for DP step ``step``, from the measured curve (M16 P3).

    DP step ``k = t - turn`` moves the hand one cycle and produces the
    ``k+1``-th first-reach, so the ratio it must apply is the measured
    *incremental* one ``inc_by_k[k + 1]`` -- not the cumulative ``scale[k]``
    (the M8.5 mapping was both off by one step and saturating at 1.0, so a
    chain that was uniformly too slow could never be sped up).
    """
    return float((inc_by_k or {}).get(int(step) + 1, fallback))


def reach_inc_from_table(table: dict | None, shanten: int,
                         max_t: int) -> dict:
    """Per-increment ratios from a P3c refit table (M16 P3c).

    ``table`` is the artifact written by :mod:`belief.reach_refit`::

        {"k": {"1": 1.04, "2": 1.36, ...},
         "shanten": {"2": {"1": 1.10, ...}, ...},
         ...}

    The ``shanten`` level wins where it exists; a step without an entry at
    either level is the identity (``1.0``), never a borrow from another
    shanten.  Returns ``{k: ratio}`` for ``k = 1..max_t`` (the increment
    index, i.e. ``reach_step_scale(step, ...)`` reads ``[step + 1]``).
    """
    if not table:
        return {}
    per = (table.get("shanten") or {}).get(str(int(shanten))) or {}
    pooled = table.get("k") or {}
    out: dict = {}
    for k in range(1, int(max_t) + 1):
        v = per.get(str(int(k)), pooled.get(str(int(k))))
        out[int(k)] = float(v) if v is not None else 1.0
    return out


def first_reach_by_k(pmf: dict, turn: int, max_k: int = 18) -> dict:
    """Cumulative first-reach by ``k`` from an absolute-turn first PMF.

    M16 P3.  ``pmf`` is an absolute-turn first-reach PMF: the raw DP curve
    ``tenpai_first_turn_pmf_dp`` or, when the mixture is served, the mixed one
    (increments keyed by the own turn at which the hand *first* reaches
    tenpai).  The DP books the current discard as ``turn`` (``k=0``) and the
    ``k``-th later own discard as ``turn + k``, which is the same alignment the
    oracle's ``first.k{k}`` metric uses (``calibrate._cum_first(row, turn + k)``).
    """
    pmf = {int(k): float(v) for k, v in (pmf or {}).items()}
    out = {}
    for k in range(0, int(max_k) + 1):
        out[k] = float(sum(v for t, v in pmf.items()
                           if t <= int(turn) + int(k)))
    return out


def mix_first_reach(dp_pmf: dict, turn: int, call_curve: dict,
                    p_call: float, max_k: int = 18) -> dict:
    """First-reach PMF with the ``p_call * call_reach`` continuation (M16 P3).

    ``dp_pmf`` is the DP's **absolute** first-reach increment PMF (every
    no-call path that reaches tenpai at a turn; the call branch is absorbing,
    so it carries no call mass).  It is *not* normalised conditional on
    no-call: the DP's terminal mass is booked separately, so
    ``sum(dp_pmf) < 1 - p`` in general.  ``call_curve`` is the measured
    ``{k: P(tenpai by k | the observer calls at the next cycle)}``.

    Returns an **increment** PMF keyed like ``dp_pmf`` (absolute turns):

    ``P(by k) = P_dp(by k, no call) + p * P_call(by k | call)``

    (the two events are disjoint by the first call, so the probabilities add;
    an early version scaled ``dp`` by ``(1 - p)`` as if it were conditional,
    which biased the forecast low by ``p * dp``).

    ``p_call`` must be the **one-cycle** call probability (the
    ``call_rate`` cell), not the DP's horizon call mass: ``call_curve`` is
    measured from states whose next cycle is a call.  Reduces to ``dp_pmf``
    at ``p = 0``; never creates mass beyond ``sum(dp) + p``.
    """
    p = min(1.0, max(0.0, float(p_call or 0.0)))
    dp = first_reach_by_k(dp_pmf, turn, max_k)
    cr = {int(k): float(v) for k, v in (call_curve or {}).items()}
    out = {}
    prev = 0.0
    for k in range(0, int(max_k) + 1):
        cum = dp.get(k, 0.0) + p * cr.get(k, 0.0)
        inc = max(0.0, cum - prev)
        if inc > 1e-12 or (int(turn) + k) in dp:
            out[int(turn) + k] = inc
        prev = cum
    return out


def reach_rates(down: float, same: float, up: float, scale: float,
                k_scale: float) -> tuple:
    """Development rates after the measured reach correction (M16 P3).

    ``down`` / ``same`` / ``up`` are the measured development probabilities,
    ``scale`` the first-cycle mass factor and ``k_scale`` the measured reach
    ratio.  The three returned rates always sum to
    ``(down + same + up) * scale`` -- the correction only ever *moves* mass:

    * ``k_scale < 1``: the improvement is capped; the removed mass stays at
      this shanten (the M8.5 behaviour);
    * ``k_scale > 1``: the extra improvement comes out of ``same`` only (a
      measured faster reach does not make the hand worsen faster) and is
      clamped so the stayed mass cannot go negative;
    * ``k_scale == 1``: the identity.
    """
    k = float(k_scale)
    if k < 1.0:
        moved = (down + up) * scale * (1.0 - k)
        return down * scale * k, same * scale + moved, up * scale * k
    if k > 1.0:
        if down > 1e-9:
            k = min(k, 1.0 + same / down)
        return (down * scale * k,
                max(0.0, same * scale - down * scale * (k - 1.0)),
                up * scale)
    return down * scale, same * scale, up * scale


def _next_live(live: str) -> str:
    return {"5+": "3-4", "3-4": "1-2", "1-2": "0", "0": "0"}.get(
        str(live), "0")


def _fold_bin(n) -> str:
    n = int(n)
    return "0" if n <= 0 else "1-2" if n <= 2 else "3-4" if n <= 4 else "5+"


def _next_fold(f: str) -> str:
    return {"5+": "3-4", "3-4": "1-2", "1-2": "0", "0": "0"}.get(
        str(f), "0")


def _shared_bin(n) -> str:
    n = int(n)
    return "0" if n <= 0 else "1-2" if n <= 2 else "3+"


def _ukeire_bin(n) -> str:
    if n is None:
        return "na"
    n = int(n)
    return ("0" if n == 0 else "1-2" if n <= 2 else "3-4" if n <= 4
            else "5-8" if n <= 8 else "9+")


def _develop_ukeire_bin_dev5(shanten, fine_bin: str) -> str:
    """M25 ``dev5``: merge only the sparse low bins, per shanten.

    The high bins stay apart: at shanten 2 ``19-27`` and ``28+`` are both
    large cells with very different measured ``down`` rates (0.173 vs 0.297).
    """
    sh = int(shanten)
    if sh >= 4:
        return ("0-18" if fine_bin in ("0", "1-2", "3-4", "5-8", "9-12",
                                       "13-18") else fine_bin)
    if sh == 3:
        if fine_bin in ("0", "1-2", "3-4", "5-8"):
            return "0-8"
        if fine_bin in ("9-12", "13-18"):
            return "9-18"
        return fine_bin
    if sh == 2:
        return "0-4" if fine_bin in ("0", "1-2", "3-4") else fine_bin
    return fine_bin


def _develop_ukeire_bin(shanten, n, scheme=None) -> str | None:
    """M25: the develop-cell acceptance label for a split scheme.

    ``off`` / unknown returns ``None`` (the caller keeps the coarse bin).
    ``dev4`` is the scan's own ``_ukeire_fine`` split; ``dev3`` merges the
    two top bins; ``dev5`` merges only the sparse low bins per shanten.
    ``dev6``/``dev7``/``dev8`` (M40) are the exact-count schemes: they keep
    the ``dev5`` low bins and split the open-ended ``28+`` cell per shanten
    (they need the scan's ``develop_raw`` table; see :func:`_rebin_develop_raw`).
    """
    sch = str(scheme if scheme is not None else EV_DEVELOP_SPLIT or "off")
    sch = sch.strip().lower()
    if sch in ("", "off", "0", "none") or n is None:
        return None
    cuts = _raw_split_cuts(sch)
    if cuts is not None:
        return _ukeire_split_label(int(shanten), int(n), cuts)
    fine_bin = _ukeire_fine(n)
    if sch == "dev4":
        return fine_bin
    if sch == "dev3":
        return "19+" if fine_bin in ("19-27", "28+") else fine_bin
    if sch == "dev5":
        return _develop_ukeire_bin_dev5(int(shanten), fine_bin)
    return None


def _rebinned_develop_key(key, scheme) -> str | None:
    """The ``develop_fine`` key under a coarser M25 scheme (``dev3``/``dev5``)."""
    parts = str(key).split("|")
    if len(parts) < 2:
        return None
    try:
        sh = int(parts[0])
    except (TypeError, ValueError):
        return None
    sch = str(scheme or "").strip().lower()
    if sch == "dev5":
        label = _develop_ukeire_bin_dev5(sh, parts[1])
    elif sch == "dev3":
        label = "19+" if parts[1] in ("19-27", "28+") else parts[1]
    else:
        label = parts[1]
    return "|".join([str(sh), label] + parts[2:])


def _rebin_develop_fine(table: dict | None, scheme) -> dict:
    """M25: sum ``develop_fine`` rows into a coarser bin scheme (in memory).

    A maximum-likelihood re-bin of the same measured counts -- not a new scan.
    The high bins are preserved for ``dev4`` (identity) and ``dev3``/``dev5``
    only merge complete fine bins, so no state is lost and the total ``n`` is
    conserved.
    """
    sch = str(scheme or "").strip().lower()
    if not table or sch in ("", "off", "0", "none", "dev4"):
        return dict(table or {})
    out: dict[str, list[int]] = {}
    for key, cur in table.items():
        nk = _rebinned_develop_key(key, sch)
        if nk is None:
            out[str(key)] = [int(x) for x in cur]
            continue
        dst = out.setdefault(nk, [0] * len(cur))
        for i, x in enumerate(cur):
            dst[i] += int(x)
    return out


def _rebin_speed_curve_fine(table: dict | None, scheme) -> dict:
    """M26: rebin ``speed_curve_fine`` to a develop split, pooling ``block_bin``.

    The split is only the **ukeire** dimension (the M21.4 block/yaku cells stay
    opt-in), so the first-reach curve of a bin is the sum over the block bins.
    Both the ukeire rebin and the block pooling conserve every state: the raw
    table is 806,948 states and so is the returned five-part table.
    """
    if not table:
        return {}
    out: dict[str, list[int]] = {}
    for key, cur in table.items():
        parts = str(key).split("|")
        if len(parts) < 6:
            continue
        nk = _rebinned_develop_key(key, scheme)
        q = str(nk if nk is not None else key).split("|")
        dst = out.setdefault("|".join(q[:5]), [0] * len(cur))
        for i, x in enumerate(cur):
            dst[i] += int(x)
    return out


#: M40: the **exact-count** acceptance schemes.  ``dev5`` (the shipped
#: default) tops out at ``28+``; on the 1M calib+train cohort that one cell
#: holds 36.9 % of all noten states (4.9 % of shanten 1, 30.1 % of shanten 2,
#: 73.2 % of shanten 3, 88.4 % of shanten 4) with a median of 39 / 49 / 68
#: live improving tiles inside it, so two discards with 30 vs 55 acceptance
#: are the *same* DP state.  Each scheme below keeps the ``dev5`` low bins
#: unchanged and partitions the ``>= 28`` region per shanten by the empirical
#: quantiles of the measured distribution:
#:
#: * ``dev6`` -- tertiles (3 buckets) of ``28+`` per shanten;
#: * ``dev7`` -- quartiles (4 buckets) of ``28+`` per shanten;
#: * ``dev8`` -- the uniform control: ``28-35 / 36-47 / 48-63 / 64+``.
#:
#: They need the scan's ``develop_raw`` / ``speed_curve_raw`` tables (keyed by
#: the exact acceptance count); on an asset without them ``from_aggregate``
#: falls back to ``dev5`` so a raw scheme can never pair with an un-split fine
#: table.  Measured on the untouched test split (8.05M noten states): the
#: served ``P(down)`` Brier 0.14962 -> 0.14721 (dev6) / 0.14703 (dev7),
#: log-loss 0.46509 -> 0.45956, so the default is left at ``dev5`` only
#: because the decision lanes are flat (human top-1 33 W / 35 L on the deep
#: tier) rather than a gate-clean win.
_DEV6_CUTS = {
    1: ((31, "28-31"), (35, "32-35"), (None, "36+")),
    2: ((35, "28-35"), (44, "36-44"), (None, "45+")),
    3: ((43, "28-43"), (55, "44-55"), (None, "56+")),
    4: ((62, "28-62"), (74, "63-74"), (None, "75+")),
    5: ((76, "28-76"), (87, "77-87"), (None, "88+")),
    6: ((76, "28-76"), (87, "77-87"), (None, "88+")),
}
_DEV7_CUTS = {
    1: ((30, "28-30"), (33, "31-33"), (36, "34-36"), (None, "37+")),
    2: ((33, "28-33"), (39, "34-39"), (47, "40-47"), (None, "48+")),
    3: ((40, "28-40"), (49, "41-49"), (59, "50-59"), (None, "60+")),
    4: ((58, "28-58"), (68, "59-68"), (76, "69-76"), (None, "77+")),
    5: ((71, "28-71"), (82, "72-82"), (89, "83-89"), (None, "90+")),
    6: ((71, "28-71"), (82, "72-82"), (89, "83-89"), (None, "90+")),
}
_DEV8_CUTS = {sh: ((35, "28-35"), (47, "36-47"), (63, "48-63"),
                   (None, "64+")) for sh in range(1, 7)}
_RAW_SPLIT_CUTS = {"dev6": _DEV6_CUTS, "dev7": _DEV7_CUTS,
                   "dev8": _DEV8_CUTS}


def _raw_split_cuts(scheme):
    """The per-shanten ``>= 28`` cut table of an M40 scheme (``None`` else)."""
    return _RAW_SPLIT_CUTS.get(str(scheme or "").strip().lower())


def _ukeire_split_label(shanten, n, cuts) -> str:
    """M40: the acceptance label of an exact count under a raw scheme.

    Below 28 the ``dev5`` low-bin merge is kept unchanged (it is the shipped
    M26 default there, and those cells are not the problem); the cut table
    only partitions the open-ended top bin, so no state is lost.
    """
    sh = int(shanten)
    n = int(n)
    if n < 28:
        return _develop_ukeire_bin_dev5(sh, _ukeire_fine(n))
    table = cuts.get(sh, cuts.get(max(cuts)))
    for hi, label in table:
        if hi is None or n <= hi:
            return label
    return table[-1][1]


def _rebin_develop_raw(table: dict | None, scheme) -> dict:
    """M40: sum ``develop_raw`` rows into a scheme's acceptance bins.

    The raw table is keyed ``shanten|exact_ukeire|turn_bin|threat|mode`` and
    carries the same 11 ``DV_COLS`` counts as ``develop_fine``, so this is a
    maximum-likelihood re-bin of the measured counts (no new model): rebinning
    onto ``_ukeire_fine`` reproduces ``develop_fine`` cell for cell.
    """
    cuts = _raw_split_cuts(scheme)
    if not table or cuts is None:
        return {}
    out: dict[str, list[int]] = {}
    for key, cur in table.items():
        parts = str(key).split("|")
        if len(parts) < 5:
            continue
        try:
            sh = int(parts[0])
            uk = int(parts[1])
        except (TypeError, ValueError):
            continue
        nk = "|".join([str(sh), _ukeire_split_label(sh, uk, cuts)]
                      + parts[2:5])
        dst = out.setdefault(nk, [0] * len(cur))
        for i, x in enumerate(cur):
            dst[i] += int(x)
    return out


def _rebin_speed_curve_raw(table: dict | None, scheme) -> dict:
    """M40: the 19-col first-reach curve of ``speed_curve_raw`` under a scheme.

    Same key as ``develop_raw`` -> the 5-part ``shanten|ukeire|turn|threat|mode``
    key of ``speed_curve_fine_split`` (there is no ``block_bin`` dimension in
    the raw table: the split is the ukeire axis only).
    """
    cuts = _raw_split_cuts(scheme)
    if not table or cuts is None:
        return {}
    out: dict[str, list[int]] = {}
    for key, cur in table.items():
        parts = str(key).split("|")
        if len(parts) < 5 or len(cur) < 19:
            continue
        try:
            sh = int(parts[0])
            uk = int(parts[1])
        except (TypeError, ValueError):
            continue
        nk = "|".join([str(sh), _ukeire_split_label(sh, uk, cuts)]
                      + parts[2:5])
        dst = out.setdefault(nk, [0] * 19)
        for i, x in enumerate(cur[:19]):
            dst[i] += int(x)
    return out


def _threat_bin(n_riichi: int, n_open: int) -> str:
    if n_riichi >= 2:
        return "2+riichi"
    if n_riichi == 1:
        return "1riichi"
    if n_open >= 1:
        return "open"
    return "none"


def _next_threat(threat: str) -> str:
    return {"none": "1riichi", "open": "1riichi", "1riichi": "2+riichi",
            "2+riichi": "2+riichi"}.get(str(threat), "2+riichi")


def _mode_of(snap: dict, seat: int) -> str:
    riichi = bool((snap.get("riichi_accepted") or [False] * 4)[seat]
                  or (snap.get("riichi_declared") or [False] * 4)[seat])
    if riichi:
        return "riichi"
    return "open" if (snap.get("melds") or [[]] * 4)[seat] else "closed"


def _dealer(snap: dict, seat: int) -> bool:
    meta = snap.get("round_meta") or [0] * 8
    return bool(int(meta[3]) == int(seat)) if len(meta) > 3 else False


def _honba(snap: dict) -> int:
    meta = snap.get("round_meta") or [0] * 8
    return int(meta[4]) if len(meta) > 4 else 0


def _pot(snap: dict) -> int:
    """Kyoutaku sticks on the table now (round-start pot + in-round riichi)."""
    meta = snap.get("round_meta") or [0] * 8
    start = int(meta[5]) if len(meta) > 5 else 0
    try:
        decl = snap.get("riichi_declared") or [False] * 4
        acc = snap.get("riichi_accepted") or [False] * 4
        sticks = sum(1 for s in range(4)
                     if bool(decl[s]) or bool(acc[s]))
    except (TypeError, IndexError):
        sticks = 0
    return int(start) + int(sticks)


def _table_from_aggregate(agg: dict, name: str, width: int) -> dict:
    """Convert a raw aggregate ``{key: [counts...]}`` to a table dict."""
    out = {}
    for key, cur in (agg.get(name) or {}).items():
        if not isinstance(cur, (list, tuple)) or len(cur) < width:
            continue
        out[str(key)] = [int(x) for x in cur[:width]]
    return out


def other_split_share(n_tsumo, n_ron, *, mode: str | None = None) -> float:
    """``P(an opponent's win is a tsumo | an opponent wins)``.

    ``n_tsumo`` / ``n_ron`` are the **per-state sightings** the scan records
    (``other_win_split``, ``develop``, ``tenpai_cycle``).  One ron terminal is
    seen as ``other_win`` by two seats and one tsumo terminal by three, so the
    raw ratio is 3:2 biased towards the tsumo leg; ``mode="incidence"`` divides
    by the sightings before taking the ratio (see :data:`OTHER_SPLIT_MODE`).

    Falls back to the raw ratio when the cell is empty, and to 0.5 when both
    counts are zero -- the same defaults the legacy method used.
    """
    ot = float(n_tsumo or 0.0)
    orr = float(n_ron or 0.0)
    if ot <= 0 and orr <= 0:
        return 0.5
    m = (OTHER_SPLIT_MODE if mode is None else str(mode)).strip().lower()
    if m in ("incidence", "round"):
        wt, wr = OTHER_SPLIT_INCIDENCE
        ot = ot / float(wt)
        orr = orr / float(wr)
    tot = ot + orr
    return float(ot / tot) if tot > 0 else 0.5


OTHER_SPLIT_CONFIG = (Path(__file__).resolve().parent / "config"
                      / "other_win_split.json")


def load_other_round_split(path=None) -> dict:
    """The round-level ``other_win_split`` table (``{key: [n, n_tsumo]}``).

    Written by ``python3 -m belief.fit_other_split``.  Missing or malformed
    file -> ``{}``, in which case ``BELIEF_OTHER_SPLIT=round`` falls back to the
    exact ``incidence`` correction instead of failing.
    """
    p = Path(path) if path else OTHER_SPLIT_CONFIG
    try:
        with open(p) as f:
            d = json.load(f) or {}
    except (OSError, ValueError):
        return {}
    tbl = d.get("split") or d.get("cells") or {}
    out = {}
    for key, cur in (tbl or {}).items():
        if isinstance(cur, (list, tuple)) and len(cur) >= 2:
            try:
                out[str(key)] = [float(cur[0]), float(cur[1])]
            except (TypeError, ValueError):
                continue
    return out


def _sum_rows(table: dict, parts, width: int) -> list:
    """Sum rows whose key fields match the non-``None`` ``parts``."""
    out = [0] * width
    nparts = len(parts)
    for key, cur in table.items():
        kp = str(key).split("|")
        if len(kp) != nparts:
            continue
        ok = True
        for i, v in enumerate(parts):
            if v is not None and kp[i] != str(v):
                ok = False
                break
        if not ok:
            continue
        for i in range(min(width, len(cur))):
            out[i] += int(cur[i])
    return out


def _rates(cur, cols) -> dict:
    n = float(cur[0]) if cur and cur[0] else 0.0
    if n <= 0:
        return {c: 0.0 for c in cols}
    return {c: float(cur[i + 1]) / n for i, c in enumerate(cols)}


#: outcome columns that count as *evidence* for a cell (M34 Phase 3, see
#: ``EV_TC_MIN_EVENTS``).  Rows are ``[n, <cols>...]`` (``_rates`` maps
#: ``cols[i] -> row[i + 1]``), so these are 1-based row positions.
TC_EV_COLS = (1, 2, 3, 4, 5, 6)   # resolved cycles, excl. stay (7) / call (8)
DV_EV_COLS = (4, 5, 6, 7, 8, 9)   # terminal hazards, excl. transitions / call


def _row_events(cur, cols) -> int:
    """Informative-outcome count of a count row (``row[0]`` is ``n``)."""
    if not cur:
        return 0
    return int(sum(int(cur[i]) for i in cols if len(cur) > i))


def _index_rows(table: dict, nparts: int, widths, ncols: int = 3) -> dict:
    """Coarse lookup rows for a keyed count table (M8.5 performance fix).

    Returns ``{width: {(parts...): [n, d1, d2]}}`` where each row is the
    elementwise sum of every cell whose key parts at ``width`` match.  Used by
    :meth:`HazardModel.deal_rate` / ``_apply_regime`` so a hierarchical backoff
    is O(1): the old code rescanned the whole table (up to ~4.8k cells) for
    every tile of every state, which made a ``--safety`` scan unusable.
    """
    out = {tuple(w): {} for w in widths}
    for key, cur in (table or {}).items():
        kp = str(key).split("|")
        if len(kp) != int(nparts) or not isinstance(cur, (list, tuple)) \
                or len(cur) < ncols:
            continue
        for w in widths:
            kk = tuple(kp[i] for i in w)
            acc = out[w].setdefault(kk, [0] * ncols)
            for j in range(ncols):
                acc[j] += int(cur[j])
    return out


def _pick_rows(cands, n_min: int, min_events: int = 0):
    """Finest candidate with ``n >= n_min`` (and enough events), else most data.

    The event-count guard is what keeps a ``2/105`` tile cell from being served
    as a 1.9 % estimate when the class cell behind it has 209 events: support is
    not just row count, it is the number of observed deal-ins.  ``min_events=0``
    keeps the old behaviour for the win/development tables.
    """
    best = None
    for row, lvl in cands:
        if row is None or int(row[0]) <= 0:
            continue
        events = int(row[2]) if len(row) > 2 else 0
        if int(row[0]) >= int(n_min) and (int(min_events) <= 0
                                          or events >= int(min_events)):
            return row, lvl
        if best is None or int(row[0]) > int(best[0][0]):
            best = (row, lvl)
    if best is not None:
        return best
    return [0, 0, 0], None


def _book_win(shape_set: str, turn: float, mode: str, honor: bool = False):
    """Tenhou reference eventual win rate, or ``None`` when no book cell.

    The value is an **episode** win rate; the DP converts it to a per-cycle
    hazard with the observed expected episode length.  ``honor`` selects the
    book's honour-wait row (tanki/shanpon on an honour), which the shape alone
    cannot identify; without it a honour wait was compared with the number-tile
    bad-shape row.
    """
    p = classical.load_priors().get("wait_win") or {}
    shape = str(shape_set).split("+")[0]
    table = None
    if mode == "riichi":
        if honor:
            table = (p.get("honor_riichi") or {}).get("win")
        elif shape == "ryanmen":
            table = (p.get("ryanmen_riichi") or {}).get("win")
        elif shape in ("kanchan", "penchan", "tanki", "shanpon",
                       "chiitoi", "unknown"):
            table = (p.get("bad_shape_riichi") or {}).get("win")
    elif mode in ("closed", "dama") and honor:
        table = (p.get("honor_dama") or {}).get("win")
    elif mode in ("closed", "dama") and shape == "ryanmen":
        # the book's dama ryanmen cell is a closed-hand statistic; the book
        # explicitly has no open-hand data, so mode "open" gets no Tenhou
        # prior (pooled Majsoul measurement with a low-support flag instead).
        table = (p.get("ryanmen_dama") or {}).get("win")
    elif mode in ("closed", "dama") and shape in (
            "kanchan", "penchan", "tanki", "shanpon", "chiitoi", "unknown"):
        table = (p.get("bad_shape_dama") or {}).get("win")
    if not table:
        return None
    xs, ys = (5.0, 8.0, 12.0), tuple(float(v) / 100.0 for v in table)
    t = float(max(xs[0], min(xs[-1], float(turn))))
    for i in range(1, len(xs)):
        if t <= xs[i]:
            f = (t - xs[i - 1]) / (xs[i] - xs[i - 1])
            return float(ys[i - 1] + f * (ys[i] - ys[i - 1]))
    return float(ys[-1])


def book_win(shape_set: str, turn: float, mode: str,
             honor: bool = False):
    """Public accessor: the Tenhou reference episode win rate (or ``None``).

    Thin wrapper over :func:`_book_win` so the report panel can show the
    classical comparator column without importing a private name -- a number
    in the book is a baseline, not truth.
    """
    return _book_win(shape_set, turn, mode, honor=honor)


def _prior_tenpai(rows) -> dict:
    out = {}
    for r in rows:
        try:
            n = int(r["n"])
            out[str(r["key"])] = [
                n, int(round(r["win_ron"] * n)),
                int(round(r["win_tsumo"] * n)),
                int(round(r["deal_in"] * n)),
                int(round(r["other_tsumo"] * n)),
                int(round(r["other_ron"] * n)),
                int(round(r["draw"] * n)),
                int(round(r["stay"] * n)),
                int(round(r["call"] * n))]
        except Exception:
            continue
    return out


def _prior_develop(rows) -> dict:
    out = {}
    for r in rows:
        try:
            n = int(r["n"])
            out[str(r["key"])] = [n] + [
                int(round(float(r[c]) * n)) for c in DV_COLS]
        except Exception:
            continue
    return out


def _prior_fold_policy(rows) -> dict:
    out = {}
    for r in rows:
        try:
            n = int(r["n"])
            out[str(r["key"])] = [n] + [
                int(round(float(r[c]) * n)) for c in FOLD_COLS]
        except Exception:
            continue
    return out


def _prior_deal(rows) -> dict:
    out = {}
    for r in rows:
        try:
            key = (f"{r['class']}|{int(r['tile'])}|{r['turn_bin']}|"
                   f"{int(bool(r.get('dora')))}")
            out[key] = [int(r["n"]), int(r["deal_in_any"]),
                        int(r["deal_in_this"])]
        except Exception:
            continue
    return out


def _prior_draw(rows) -> dict:
    out = {}
    for r in rows:
        try:
            n = int(r["n"])
            mean = float(r.get("mean_delta") or 0.0)
            out[str(r["key"])] = [n, int(round(mean * n)), 0,
                                  int(r.get("n_nagashi") or 0)]
        except Exception:
            continue
    return out


def _prior_win_value(rows) -> dict:
    out = {}
    for r in rows:
        try:
            n = int(r["n"])
            mean = float(r.get("mean_payment") or 0.0)
            out[str(r["key"])] = [n, int(round(mean * n)), 0,
                                  int(round(float(r["ron_share"]) * n)),
                                  int(round(float(r["tsumo_share"]) * n))]
        except Exception:
            continue
    return out


def _value_calibration(agg: dict) -> tuple:
    """Measured calibration of the ``handvalue`` projection (M8.5).

    Returns ``(value_cal, dora_marginal, dora_mean_bucket, mean_honba)``:

    * ``value_cal`` -- ``{dora_class: {"factor", "n"}}`` where ``factor`` is the
      realised **bare** win payment over the projection's mean for that bucket
      (the projection runs 15-40 % high);
    * the measured points per dora/aka (the slope over the buckets) and the
      mean bucket of the fit population, so a value-blind cell can be shifted to
      the candidate's value class;
    * ``mean_honba`` -- so the win-payment mean's embedded honba can be removed
      and replaced by the round's actual honba;
    * ``None`` / ``0`` on a v1 scan, in which case every consumer keeps its
      legacy behaviour.
    """
    band = agg.get("win_value_band") or {}
    rows: dict = {}
    honba_sum = 0.0
    honba_n = 0
    for key, cur in (agg.get("win_value") or {}).items():
        kp = str(key).split("|")
        if len(kp) != 6 or len(cur) < 8 or int(cur[0]) <= 0:
            continue
        r = rows.setdefault(str(kp[5]), [0, 0.0])
        r[0] += int(cur[0])
        r[1] += float(cur[1]) - 300.0 * float(cur[5]) - 1000.0 * float(cur[6])
        honba_sum += float(cur[5])
        honba_n += int(cur[0])
    proj: dict = {}
    for key, cur in band.items():
        if len(cur) < 3 or int(cur[0]) <= 0:
            continue
        # class-keyed (M8.6) or legacy dora-keyed band rows
        dc = handvalue.dora_class_from_band_key(key)
        p = proj.setdefault(dc, [0, 0.0])
        p[0] += int(cur[0])
        p[1] += float(cur[1])
    vcal = {}
    for dc, (n, s) in rows.items():
        pp = proj.get(dc)
        if int(n) >= 200 and pp and pp[1] > 0:
            vcal[str(dc)] = {"factor": float(s) / float(pp[1]), "n": int(n)}
    buckets = ("0", "1", "2", "3+")
    xs, ys = [], []
    for i, dc in enumerate(buckets):
        r = rows.get(dc)
        if r and r[0] > 0:
            xs.append(float(i))
            ys.append(float(r[1]) / float(r[0]))
    marg = None
    if len(xs) >= 2:
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den > 0:
            marg = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    tot = sum(int(r[0]) for r in rows.values())
    mean_bucket = 0.0
    if tot:
        mean_bucket = sum(i * int((rows.get(dc) or [0])[0])
                          for i, dc in enumerate(buckets)) / float(tot)
    mean_honba = (honba_sum / honba_n) if honba_n else None
    return vcal, marg, mean_bucket, mean_honba


class HazardModel:
    """Measured + shrunk hazards for the own-hand DP.

    ``variant`` selects the estimate used by the model: ``"shrunk"`` (the
    default; empirical shrunk toward the domain-shifted prior), ``"raw"``
    (empirical with a pooled fallback) or ``"book"`` (the Tenhou prior only,
    used as a comparator in the shrinkage gate).
    """

    def __init__(self, *, tenpai_cycle: dict, develop: dict,
                 fold_policy: dict, deal_class: dict, draw_state: dict,
                 win_value: dict, payments: dict | None = None,
                 payments_dealer: dict | None = None,
                 other_win_split: dict | None = None,
                 other_round_split: dict | None = None,
                 other_tsumo_winner: dict | None = None,
                 episode: list | None = None,
                 threat_arrival: list | None = None, variant: str = "shrunk",
                 n_min: int = 50, min_events: int = 5,
                 meta: dict | None = None,
                 shift: float = 1.0, round_end: dict | None = None,
                 deal_regime: dict | None = None,
                 tenpai_time: dict | None = None,
                 deal_loss: dict | None = None,
                 wait_visible: dict | None = None,
                 tenpai_curve: dict | None = None,
                 value_cal: dict | None = None,
                 dora_marginal: float | None = None,
                 dora_mean_bucket: float = 0.0,
                 mean_honba: float | None = None,
                 deal_now_joint: dict | None = None,
                 develop_fine: dict | None = None,
                 develop_block: dict | None = None,
                 develop_yaku: dict | None = None,
                 speed_curve_fine: dict | None = None,
                 speed_curve_fine_split: dict | None = None,
                 call_final: dict | None = None,
                 final_state: dict | None = None,
                 call_rate: dict | None = None,
                 call_reach: dict | None = None,
                 win_value_plan: dict | None = None,
                 win_value_real: dict | None = None,
                 reach_inc: dict | None = None,
                 develop_split: str | None = None,
                 deal_class_decl: dict | None = None):
        self.tenpai_cycle = tenpai_cycle or {}
        #: M17: per-wait hazards keyed
        #: ``shape|honor|visible|turn_bin|threat|mode`` (9 columns, the
        #: ``tenpai_cycle`` layout).  Empty on a legacy scan.
        self.wait_visible = wait_visible or {}
        self.develop_t = develop or {}
        self.develop_fine = develop_fine or {}
        #: M25: the acceptance-split scheme served for the non-tenpai develop
        #: cell (``off`` keeps the coarse ``9+`` table).  A model constructed
        #: without it inherits ``BELIEF_DEVELOP_SPLIT``.
        self.develop_split = str(
            develop_split if develop_split is not None else EV_DEVELOP_SPLIT
            or "off").strip().lower()
        self.develop_block = develop_block or {}
        self.develop_yaku = develop_yaku or {}
        self.speed_curve_fine = speed_curve_fine or {}
        #: M26: the same curve keyed by the develop split and pooled over
        #: ``block_bin`` (``shanten|ukeire_split|turn_bin|threat|mode``).  Empty
        #: unless the model was loaded with a split scheme and the scan has the
        #: fine curve; ``EV_REACH_FINE`` decides whether it is served.
        self.speed_curve_fine_split = speed_curve_fine_split or {}
        # M16 P3c: the PAVA-refit per-increment reach ratios (table written by
        # ``belief.reach_refit``).  Empty = the cell-local ``inc_scale`` only.
        self.reach_inc = reach_inc or {}
        self.fold_policy = fold_policy or {}
        self.deal_class = deal_class or {}
        #: ``deal_class`` split by whether the suji / sotogawa came from the
        #: riichi declaration discard (``class|tile|turn|dora|decl``).  Empty
        #: on a legacy scan, in which case ``deal_rate`` ignores ``decl``.
        self.deal_class_decl = deal_class_decl or {}
        self.deal_regime = deal_regime or {}
        self.round_end = round_end or {}
        # measured P(reach tenpai at any later own discard) per
        # (shanten, ukeire, turn bin) -- see ``tenpai_reach``
        self.tenpai_time = tenpai_time or {}
        # M8.5: the measured counterparts -- what a deal-in cost, the per-k
        # reach curve, the value projection's calibration and the measured
        # dora marginal.  All absent on a v1 scan, in which case every
        # consumer keeps its legacy behaviour.
        self.deal_loss = deal_loss or {}
        self.tenpai_curve_tbl = tenpai_curve or {}
        self.value_cal = value_cal or {}
        self.dora_marginal = dora_marginal
        self.dora_mean_bucket = float(dora_mean_bucket or 0.0)
        self.mean_honba = float(mean_honba) if mean_honba is not None else 0.56
        self.deal_now_joint = deal_now_joint or {}
        self.draw_state = draw_state or {}
        self.win_value = win_value or {}
        #: M16 P1b: the same measured wins keyed by the **served** value plan
        #: (``value_plan_family|han_bucket|dora``) and by the realistic plan.
        #: Additive: absent on a legacy scan, in which case the class lookup
        #: falls back to ``win_value``.
        self.win_value_plan = win_value_plan or {}
        self.win_value_real = win_value_real or {}
        #: M16 P2: measured ``P(final | the observer calls)`` keyed by
        #: ``shanten|ukeire|turn_bin|threat|mode`` (7 columns:
        #: ``n, win_ron, win_tsumo, deal, other, draw, censor``).
        self.call_final = call_final or {}
        #: M16 P4: the **unconditional** measured terminal PMF from the same
        #: state key (same 7-column layout), and the state's observed own-call
        #: rate (``[n, called]``).  Reported next to the DP's censored PMF so
        #: the terminal level is grounded in a measurement, not only in the
        #: ``comp + p_call * Q`` reconstruction.
        self.final_state = final_state or {}
        self.call_rate = call_rate or {}
        #: M16 P3: measured ``P(tenpai by k | the observer calls)`` keyed like
        #: the coarse reach curve (``shanten|ukeire|turn_bin|threat|mode``,
        #: 19 columns: ``[n] + first-reached-at-k``).  Absent on a legacy scan.
        self.call_reach = call_reach or {}
        #: column width of the win-value cells (8 on the M8.5 schema)
        self._wv_cols = (8 if any(len(v) >= 8 for v in self.win_value.values())
                         else 5)
        self.payments = payments or {}
        #: M17 dealer-conditioned payment means (``name|own_dealer|winner_dealer``
        #: plus ``*`` backoffs).  Empty on a legacy scan, in which case
        #: :meth:`payment_mean` returns the pooled mean unchanged.
        self.payments_dealer = payments_dealer or {}
        #: P(tsumo | another opponent wins) keyed ``own|dealer_threat|n``
        #: (``[n, n_tsumo]``).  Empty on a legacy scan.
        self.other_win_split = other_win_split or {}
        #: M31: the same split measured **once per round terminal** (no
        #: per-state sighting multiplicity), keyed like ``other_win_split``
        #: plus ``all``.  Served only under ``BELIEF_OTHER_SPLIT=round``.
        self.other_round_split = other_round_split or {}
        self.other_tsumo_winner = other_tsumo_winner or {}
        self.episode = episode or []
        self.threat_arrival = threat_arrival or []
        self.variant = str(variant)
        self.n_min = int(n_min)
        #: event-count support guard for the danger cell (a 2/105 tile cell is
        #: not support for a 1.9 % estimate); the win/develop tables use n only
        self.min_events = int(min_events)
        self.meta = meta or {}
        # global domain shift on the Tenhou **danger** prior (the M8.0
        # non-suji ratio).  It is applied only to deal-in priors; win-rate
        # priors are a different quantity and are not rescaled by it.
        self.shift = float(shift or 1.0)
        self.prior = classical.load_priors()
        self._episode_ix = {}
        for r in self.episode:
            try:
                key = (str(r["shape"]), str(r["turn_bin"]),
                       str(r["threat"]), str(r["mode"]))
            except Exception:
                continue
            self._episode_ix[key] = r
        self._threat_ix = {}
        for r in self.threat_arrival:
            try:
                self._threat_ix[str(r["key"])] = float(r["rate"])
            except Exception:
                continue

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    @property
    def _dc_ix(self) -> dict:
        """Coarse ``deal_class`` rows, built once on first use (M8.5).

        ``deal_class`` keys are ``class|tile|turn|dora``; the coarse levels are
        summed once instead of on every lookup (a ``--safety`` scan does ~48
        lookups per state, and the naive version rescanned a 4.8k-cell table).
        Lazy so that a caller injecting a row right after construction (the
        tests do) still gets a consistent index; production tables are
        immutable after :meth:`from_scan`.
        """
        ix = self.__dict__.get("_dc_ix_cache")
        if ix is None:
            ix = _index_rows(self.deal_class, 4, ((0, 1), (0,), ()))
            self.__dict__["_dc_ix_cache"] = ix
        return ix

    @property
    def _dcd_ix(self) -> dict:
        """Coarse ``deal_class_decl`` rows (same idea, keys add ``|decl``)."""
        ix = self.__dict__.get("_dcd_ix_cache")
        if ix is None:
            ix = _index_rows(self.deal_class_decl, 5,
                             ((0, 1, 4), (0, 4), (4,), ()))
            self.__dict__["_dcd_ix_cache"] = ix
        return ix

    @property
    def _dr_ix(self) -> dict:
        """Coarse ``deal_regime`` rows (same idea, keys add ``|regime``)."""
        ix = self.__dict__.get("_dr_ix_cache")
        if ix is None:
            ix = _index_rows(self.deal_regime, 5,
                             ((0, 1, 4), (0, 4), (4,)))
            self.__dict__["_dr_ix_cache"] = ix
        return ix

    @property
    def _dl_ix(self) -> dict:
        """Coarse ``deal_loss`` rows (``class|turn_bin|regime|n_threats``).

        The DP needs the *pooled* cost for a state (no candidate tile), so the
        regime x threat-count level is the main one; the class level prices the
        first cycle with the discarded tile's own class.
        """
        ix = self.__dict__.get("_dl_ix_cache")
        if ix is None:
            ix = _index_rows(self.deal_loss, 4,
                             ((0, 2, 3), (0, 2), (0,), (2, 3), (2,), ()))
            self.__dict__["_dl_ix_cache"] = ix
        return ix

    @classmethod
    def from_scan(cls, path, *, variant: str = "shrunk",
                  n_min: int = 50,
                  reach_inc: dict | None = None,
                  develop_split: str | None = None) -> "HazardModel":
        with open(path) as f:
            d = json.load(f)
        return cls.from_aggregate(d.get("aggregate") or {},
                                  d.get("priors") or {},
                                  variant=variant, n_min=n_min,
                                  meta=d.get("meta") or {},
                                  reach_inc=reach_inc,
                                  develop_split=develop_split)

    @classmethod
    def from_aggregate(cls, agg: dict, pri: dict | None = None, *,
                       variant: str = "shrunk", n_min: int = 50,
                       meta: dict | None = None,
                       reach_inc: dict | None = None,
                       develop_split: str | None = None) -> "HazardModel":
        """Build the model from an already-parsed scan aggregate (M8.6).

        ``from_scan`` is this function plus the JSON load.  The Phase B value-
        class gate fits on a calib aggregate and evaluates on a test aggregate
        without writing temporary files.
        """
        agg = agg or {}
        pri = pri or {}
        tc = _table_from_aggregate(agg, "tenpai_cycle", 9)
        dv = _table_from_aggregate(agg, "develop", 11)
        dv_fine = _table_from_aggregate(agg, "develop_fine", 11)
        dv_raw = _table_from_aggregate(agg, "develop_raw", 11)
        # M25: ``dev3``/``dev5`` are coarser partitions of the measured fine
        # cells; summing the counts in memory is the refit (no new scan).
        split_scheme = str(
            develop_split if develop_split is not None else EV_DEVELOP_SPLIT
            or "off").strip().lower()
        # M40: the exact-count schemes (``dev6``/``dev7``/``dev8``) partition
        # the ``>= 28`` region out of the scan's ``develop_raw`` table.  An
        # asset without it keeps the shipped ``dev5`` split, so a sub-28+ label
        # can never be paired with an un-split fine table.
        if _raw_split_cuts(split_scheme) is not None and not dv_raw:
            split_scheme = "dev5" if dv_fine else "off"
        if _raw_split_cuts(split_scheme) is not None:
            dv_fine = _rebin_develop_raw(dv_raw, split_scheme)
        else:
            dv_fine = _rebin_develop_fine(dv_fine, split_scheme)
        dv_block = _table_from_aggregate(agg, "develop_block", 11)
        dv_yaku = _table_from_aggregate(agg, "develop_yaku", 11)
        fp = _table_from_aggregate(agg, "fold_policy", 6)
        dc = _table_from_aggregate(agg, "deal_class", 3)
        dcd = _table_from_aggregate(agg, "deal_class_decl", 3)
        ds = _table_from_aggregate(agg, "draw_state", 4)
        wv = _table_from_aggregate(agg, "win_value", 5)
        wv8 = _table_from_aggregate(agg, "win_value", 8)   # M8.5 schema
        re_ = _table_from_aggregate(agg, "round_end", 2)
        drg = _table_from_aggregate(agg, "deal_class_tenpai", 3)
        tt = _table_from_aggregate(agg, "tenpai_time", 3)
        dloss = _table_from_aggregate(agg, "deal_loss", 3)
        wvis = _table_from_aggregate(agg, "wait_visible", 9)
        ows = _table_from_aggregate(agg, "other_win_split", 2)
        # M31: the round-level split (one count per terminal) -- served only
        # under ``BELIEF_OTHER_SPLIT=round``; ``{}`` when the file is absent, in
        # which case that mode falls back to the exact incidence correction.
        ors = load_other_round_split()
        otw = _table_from_aggregate(agg, "other_tsumo_winner", 2)
        pay_d = dict(pri.get("payments_dealer") or {})
        if not pay_d:
            # a direct ``from_aggregate`` caller (tests) may not run the prior
            # block; build the same means from the raw counter aggregate.
            for key, c in (agg.get("payments_dealer") or {}).items():
                if isinstance(c, dict):
                    vals = []
                    for k, v in c.items():
                        vals.extend([float(k)] * int(v))
                    if vals:
                        pay_d[str(key)] = {"n": len(vals),
                                           "mean": float(np.mean(vals))}
        # the measured reach curve lives in the 5-part ``tenpai_time`` rows
        # (``shanten|ukeire|turn_bin|threat|mode``) with 19 columns; keep it
        # apart from the 3-part horizon rows ``tenpai_reach`` reads
        tcurve = {}
        for key, cur in (agg.get("tenpai_time") or {}).items():
            if len(str(key).split("|")) == 5 and len(cur) >= 19:
                tcurve[str(key)] = [int(x) for x in cur[:19]]
        sfin = {}
        for key, cur in (agg.get("speed_curve_fine") or {}).items():
            if len(str(key).split("|")) >= 6 and len(cur) >= 19:
                sfin[str(key)] = [int(x) for x in cur[:19]]
        sfraw = {}
        for key, cur in (agg.get("speed_curve_raw") or {}).items():
            if len(str(key).split("|")) >= 5 and len(cur) >= 19:
                sfraw[str(key)] = [int(x) for x in cur[:19]]
        # M26: the same curve rebinned to the active develop split and pooled
        # over ``block_bin`` (the split is the ukeire dimension only).  Empty
        # for ``off`` so the coarse path is byte-identical.  M40: an exact-count
        # scheme takes its curve from ``speed_curve_raw`` at the same labels.
        if split_scheme in ("", "off", "0", "none"):
            sfin_split = {}
        elif _raw_split_cuts(split_scheme) is not None:
            sfin_split = _rebin_speed_curve_raw(sfraw, split_scheme)
        else:
            sfin_split = _rebin_speed_curve_fine(sfin, split_scheme)
        vcal, dora_marg, dora_mean, mean_honba = _value_calibration(agg)
        dnow = {}
        for key, cur in (agg.get("deal_now_joint") or {}).items():
            if isinstance(cur, list) and len(cur) >= 4:
                dnow[str(key)] = [int(x) for x in cur[:4]]
        # M16 P2: the measured post-call terminal distribution (additive).
        cfinal = {}
        for key, cur in (agg.get("call_final") or {}).items():
            if isinstance(cur, list) and len(cur) >= 7:
                cfinal[str(key)] = [int(x) for x in cur[:7]]
        # M16 P4: the unconditional terminal PMF, the observed call rate and
        # the plan-aligned value cells (all additive; empty on a legacy scan).
        fstate = _table_from_aggregate(agg, "final_state", 7)
        crate = _table_from_aggregate(agg, "call_rate", 2)
        # M16 P3: the call-assisted reach continuation (19-columns, coarse key).
        creach = _table_from_aggregate(agg, "call_reach", 19)
        wv_plan = _table_from_aggregate(agg, "win_value_plan", 8)
        wv_real = _table_from_aggregate(agg, "win_value_real", 8)
        if not tc:
            tc = _prior_tenpai(pri.get("tenpai_cycle") or [])
        if not dv:
            dv = _prior_develop(pri.get("develop") or [])
        if not fp:
            fp = _prior_fold_policy(pri.get("fold_policy") or [])
        if not dc:
            dc = _prior_deal(pri.get("deal_class") or [])
        if not ds:
            ds = _prior_draw(pri.get("draw_state") or [])
        if not wv:
            wv = _prior_win_value(pri.get("win_value") or [])
        return cls(tenpai_cycle=tc, develop=dv, fold_policy=fp,
                   deal_class=dc, draw_state=ds, win_value=(wv8 or wv),
                   payments=pri.get("payments") or {},
                   payments_dealer=pay_d,
                   other_win_split=ows,
                   other_round_split=ors,
                   other_tsumo_winner=otw,
                   episode=pri.get("episode") or [],
                   threat_arrival=pri.get("threat_arrival") or [],
                   variant=variant, n_min=n_min,
                   meta=(meta if meta is not None else {}),
                   shift=float(pri.get("domain_shift") or 1.0),
                   round_end=re_, deal_regime=drg, tenpai_time=tt,
                   deal_loss=dloss, wait_visible=wvis, tenpai_curve=tcurve, value_cal=vcal,
                   dora_marginal=dora_marg, dora_mean_bucket=dora_mean,
                   mean_honba=mean_honba, deal_now_joint=dnow,
                   develop_fine=dv_fine, develop_block=dv_block,
                   develop_yaku=dv_yaku, speed_curve_fine=sfin,
                   speed_curve_fine_split=sfin_split,
                   call_final=cfinal, final_state=fstate, call_rate=crate,
                   call_reach=creach,
                   win_value_plan=wv_plan, win_value_real=wv_real,
                   reach_inc=reach_inc, develop_split=split_scheme,
                   deal_class_decl=dcd)

    # ------------------------------------------------------------------ #
    # backoff
    # ------------------------------------------------------------------ #
    def _best(self, table: dict, levels, width: int, n_min: int,
              min_events: int = 0, ev_cols=None):
        """Finest backoff level with enough support (else the largest n).

        The aggregate tables are keyed by ``a|b|c|...`` and were scanned with
        ``_sum_rows`` for every level of every lookup.  A v2 ``tenpai_cycle``
        scan is 4.9k rows, so that scan dominated the EV DP (0.7-1.0 s per
        round).  The tables are immutable after construction, so build the
        coarse rows once and look them up in O(1); the result is identical to
        ``_sum_rows`` (pinned by a test).

        M34 Phase 3: ``min_events`` adds an **event** floor (``ev_cols`` names
        the informative outcome columns of the summed row).  ``min_events=0``
        is the old row-count rule, byte-identical.
        """
        nparts = len(levels[0]) if levels else 0
        subsets = tuple(sorted({
            tuple(i for i, v in enumerate(parts) if v is not None)
            for parts in levels
        }, key=lambda s: (len(s), s)))
        ikey = (id(table), len(table), int(nparts), subsets, int(width))
        index = self.__dict__.setdefault("_idx_cache", {}).get(ikey)
        if index is None:
            index = _index_rows(table, int(nparts), subsets, int(width))
            self.__dict__.setdefault("_idx_cache", {})[ikey] = index
        best = None
        for parts in levels:
            subset = tuple(i for i, v in enumerate(parts) if v is not None)
            kk = tuple(str(parts[i]) for i in subset)
            cur = index.get(subset, {}).get(kk)
            if cur is None or cur[0] <= 0:
                continue
            if cur[0] >= n_min and (min_events <= 0 or ev_cols is None
                                    or _row_events(cur, ev_cols) >= min_events):
                return cur, parts
            if best is None or cur[0] > best[0][0]:
                best = (cur, parts)
        if best is not None:
            return best
        return [0] * width, None

    def _pooled(self, table: dict, nparts: int, width: int) -> list:
        """Pooled row of a keyed aggregate table (O(1) after the first call)."""
        cur, _ = self._best(table, [[None] * int(nparts)], int(width), 0)
        return cur


    def _finish(self, emp, prior, n, kappa, cols, *, level=None,
                source="majsoul", fade_n_min: float | None = None,
                prior_n0: float | None = None) -> dict:
        n = float(n)
        kappa = float(kappa)
        # the prior is for SPARSE cells: the pseudo-count fades to zero as
        # our support reaches ``fade_n_min`` (default ``n_min``), so a
        # supported measured cell is never degraded by the foreign population.
        # The honour-tanki cohort passes a larger fade point: its cells are
        # small (n ~ 60-80) and the book prior is the better-conditioned
        # estimate there (M17).
        fade = (float(fade_n_min) if fade_n_min is not None
                else max(1.0, float(self.n_min)))
        if prior_n0 is not None:
            # M21.2 composite-shape tail guard: a "+"-joined shape key is a
            # thin cohort even when n passes n_min (the 5m/6p case is a
            # 52-sample 'kanchan+tanki' cell with a 0.48 win rate against a
            # 381-sample ryanmen at 0.85).  Keep a nonzero empirical-Bayes
            # prior weight instead of serving the cell verbatim.
            n0 = max(1.0, float(prior_n0))
            kappa_eff = kappa * n0 / (n0 + n)
        else:
            kappa_eff = kappa * max(0.0, 1.0 - n / max(1.0, fade))
        out = {}
        for i, c in enumerate(cols):
            e = float(emp[i]) if n > 0 else float(prior[i])
            p = float(prior[i])
            post = ((e * n + kappa_eff * p) / (n + kappa_eff)
                    if (n + kappa_eff) > 0 else p)
            if self.variant == "raw":
                out[c] = e
            elif self.variant == "book":
                out[c] = p
            else:
                out[c] = post
        s = float(sum(out.values()))
        if s > 0:
            out = {k: max(0.0, v) / s for k, v in out.items()}
        else:
            out = {c: 1.0 / len(cols) for c in cols}
        out["_meta"] = {"n": int(n), "kappa": kappa,
                        "kappa_eff": kappa_eff,
                        "prior_n0": prior_n0,
                        "weight": (kappa_eff / (n + kappa_eff)
                                   if (n + kappa_eff) > 0 else 1.0),
                        "source": source, "level": level}
        return out

    # ------------------------------------------------------------------ #
    # tenpai / develop / fold
    # ------------------------------------------------------------------ #
    @lru_cache(maxsize=None)
    def tenpai(self, shape_set: str, live: str, tb: str, threat: str,
               mode: str, legality: str | None = "ron_ok",
               honor: bool | None = None,
               visible: int | None = None) -> dict:
        """Measured per-cycle tenpai hazards for one frozen wait.

        ``honor`` / ``visible`` (M17) select the per-wait visibility cohort
        (``wait_visible``) and the book's honour-tanki prior.  They default to
        ``None``, which is byte-identical to the pre-M17 behaviour.

        ``legality`` is the rule fact of the wait (M10.4 Phase C):
        ``"ron_ok"`` for a ron-legal wait, ``"ron_no"`` for a wait whose ron
        is illegal (no yaku / permanent furiten), or ``None`` to use the
        legacy mode-only cohort.  A v5 scan writes both widths; a v4 scan
        (and every test fixture) has only the 5-part mode cell, so the
        6-part lookup falls through to the identical legacy levels.

        The 6-part levels are served **only when supported** (``n >= n_min``);
        otherwise the model backs off to the mode cell and the caller's rule
        gate remains the hard floor (an illegal leg is still zeroed).  The
        pooled shrink prior uses the same key width as the chosen row.
        """
        leg = None if legality is None else str(legality)
        cur, level, width = None, None, 5
        used_levels = None
        table = self.tenpai_cycle
        wv_level = None
        if self.wait_visible and honor is not None and visible is not None:
            hb = int(bool(honor))
            vb = max(0, min(3, int(visible)))
            wv_levels = [
                [shape_set, hb, vb, tb, threat, mode],
                [shape_set, hb, vb, None, None, mode],
                [shape_set, hb, None, tb, threat, mode],
                [shape_set, hb, None, None, None, mode],
                [shape_set, None, vb, tb, threat, mode],
                [shape_set, None, vb, None, None, mode],
                [shape_set, None, None, tb, threat, mode],
                [None, None, None, None, None, mode],
            ]
            wv_cur, wv_level = self._best(self.wait_visible, wv_levels, 9,
                                          self.n_min)
            if wv_level is not None and int(wv_cur[0]) >= self.n_min:
                cur, level, width, table = wv_cur, wv_level, 6, self.wait_visible
                used_levels = wv_levels
        n_leg, level_leg = 0, None
        leg_used = False
        if cur is None and leg is not None:
            levels6 = [[shape_set, live, tb, threat, mode, leg],
                       [shape_set, None, tb, threat, mode, leg],
                       [shape_set, None, None, None, mode, leg],
                       [None, None, None, None, mode, leg]]
            cur6, level_leg = self._best(self.tenpai_cycle, levels6, 9,
                                         self.n_min)
            n_leg = int(cur6[0]) if cur6 else 0
            if level_leg is not None and n_leg >= self.n_min:
                cur, level, width = cur6, level_leg, 6
                used_levels = levels6
                leg_used = True
        if cur is None:
            levels5 = [[shape_set, live, tb, threat, mode],
                       [shape_set, None, tb, threat, mode],
                       [shape_set, None, tb, None, mode],
                       [shape_set, None, None, None, mode],
                       [None, None, None, None, mode],
                       [None, None, None, None, None]]
            cur, level = self._best(self.tenpai_cycle, levels5, 9, self.n_min)
            used_levels = levels5
        emp = _rates(cur, TC_COLS)
        blend_meta = None
        # M34 Phase 3: event-aware support.  A cell can pass ``n_min`` on row
        # count and still hold almost no resolved cycles (a 152-row ``unknown``
        # cell with 14 resolved cycles, or 2,357 rows with 20 % wins that were
        # 451 rows at 20k).  The floor and the fade are expressed in *events*,
        # so one setting is invariant to the scan size.
        tc_ev = _row_events(cur, TC_EV_COLS) if cur else 0
        if (EV_TC_MIN_EVENTS > 0 and cur is not None and used_levels
                and tc_ev < int(EV_TC_MIN_EVENTS)):
            cand, cand_lv = self._best(table, used_levels, 9, self.n_min,
                                       int(EV_TC_MIN_EVENTS), TC_EV_COLS)
            if cand is not None and cand[0] > 0:
                cur, level = cand, cand_lv
                tc_ev = _row_events(cur, TC_EV_COLS)
                emp = _rates(cur, TC_COLS)
        fade_rows = None
        # M34 P3: the **furiten** cohort (``ron_no``) has no same-shape parent
        # -- its 6-part table is only written aggregated over ``live`` -- so the
        # first reachable parent pools the shape, which is the very distinction
        # the legality cohort exists to protect (book case 1.12a).  Do not
        # shrink it.
        furiten_cohort = bool(leg_used and str(leg) == "ron_no")
        if (EV_TENPAI_FADE_N > 0 and cur is not None and used_levels
                and table is self.tenpai_cycle
                and 0 < int(cur[0]) < int(EV_TENPAI_FADE_N)):
            fade_rows = float(EV_TENPAI_FADE_N) - float(cur[0])
        elif (EV_TC_FADE_EVENTS > 0 and cur is not None and used_levels
                and table is self.tenpai_cycle and not furiten_cohort
                and 0 < tc_ev < int(EV_TC_FADE_EVENTS)):
            # scale-free: the missing events expressed as rows at this cell's
            # own event rate (identical to the n-based rule at one rate)
            fade_rows = (float(cur[0])
                         * (float(EV_TC_FADE_EVENTS) - float(tc_ev))
                         / max(1.0, float(tc_ev)))
        if fade_rows is not None:
            # M34 thin-cell blend.  The parent must keep the threat / turn
            # context: the first parent pools over *shape* (the usual reason a
            # cell is thin), then over live copies, then drops turn or threat
            # one at a time.  Dropping turn+threat first would blend a quiet
            # ``none`` cell with a high-threat pool and was wrong.
            n_fine = float(cur[0])
            nparts = len(level) if level is not None else 0
            parents = []
            if nparts >= 5:
                # layout: 0 shape, 1 live, 2 turn, 3 threat, 4 mode[, 5 leg]
                # M34 P3: keep ``shape`` (the win-rate class) as long as
                # possible -- pool the fine dimensions first (live copies, then
                # threat, then turn) and pool the shape only as a last resort.
                # Pooling the shape first made the ryanmen / kanchan contrast
                # collapse (book cases 1.12a/b flipped on the 20k fit).
                for drops in ((1,), (1, 3), (1, 3, 2),
                              (0, 1), (0, 1, 3), (0, 1, 3, 2)):
                    q = list(level)
                    hit = False
                    for i in drops:
                        if q[i] is not None:
                            q[i] = None
                            hit = True
                    if hit and q != list(level) and q not in parents:
                        parents.append(q)
            coarse = None
            coarse_lv = None
            seen = set()
            for cand_lv in parents:
                key = tuple(cand_lv)
                if key in seen or cand_lv == list(level):
                    continue
                seen.add(key)
                cand, _lv = self._best(table, [cand_lv], 9, 0)
                if (cand is not None
                        and int(cand[0]) >= max(int(cur[0]) + 1,
                                                int(self.n_min))):
                    coarse = cand
                    coarse_lv = cand_lv
                    break
            if coarse is not None:
                w = float(fade_rows)
                emp_c = _rates(coarse, TC_COLS)
                emp = {c: ((n_fine * float(emp[c])
                            + w * float(emp_c[c])) / (n_fine + w))
                       for c in TC_COLS}
                blend_meta = {"n_fine": int(n_fine),
                              "n_coarse": int(coarse[0]),
                              "blend_w": float(w),
                              "events": int(tc_ev),
                              "fade_n": float(EV_TENPAI_FADE_N),
                              "fade_events": float(EV_TC_FADE_EVENTS),
                              "coarse_level": list(coarse_lv)}
                level = (list(level) + ["blend"] if level is not None
                         else level)
        n = cur[0]
        pooled = _rates(self._pooled(table, width, 9), TC_COLS)
        book = _book_win(shape_set, _rep_turn(tb), mode)
        book_frac = None
        if (honor is not None and visible is not None
                and str(shape_set).split("+")[0] == "tanki"
                and str(mode) == "riichi"):
            hb = classical.honor_tanki_prior(_rep_turn(tb), int(visible))
            if hb.get("available") and hb.get("win") is not None:
                book = float(hb["win"])
                book_frac = float(hb["ron_fraction"])
        prior = dict(pooled)
        if book is not None:
            obs_win = (emp["win_ron"] + emp["win_tsumo"]
                       + emp["deal_in"] + emp["other_tsumo"]
                       + emp["other_ron"] + emp["draw"])
            length = 1.0 / max(0.05, float(obs_win))
            p_win = (1.0 - (1.0 - min(0.999, max(0.001, book)))
                     ** (1.0 / length))
            ron_share = (book_frac if book_frac is not None else
                         (emp["win_ron"] / (emp["win_ron"] + emp["win_tsumo"])
                          if (emp["win_ron"] + emp["win_tsumo"]) > 0
                          else 0.6))
            prior["win_ron"] = p_win * ron_share
            prior["win_tsumo"] = p_win * (1.0 - ron_share)
        # keep the pooled terminals as the prior for the non-win outcomes
        kappa = (100.0 if book_frac is not None else
                 25.0 if book is not None else 5.0)
        source = ("honour_tanki_book" if book_frac is not None
                  else "tenhou_prior" if book is not None
                  else "majsoul_pooled")
        composite = bool("+" in str(shape_set))
        prior_n0 = (float(self.n_min) if (composite and level
                                         and str(level[0]) == str(shape_set))
                    else None)
        out = self._finish(
            [emp[c] for c in TC_COLS], [prior[c] for c in TC_COLS], n,
            kappa, TC_COLS, level=level, source=source,
            fade_n_min=(200.0 if book_frac is not None else None),
            prior_n0=prior_n0)
        out["book_win"] = book
        if blend_meta is not None:
            out["_meta"]["blend"] = blend_meta
        out["_meta"].update({"legality": leg,
                             "legality_used": bool(leg_used),
                             "legality_n": int(n_leg),
                             "legality_level": level_leg,
                             "honor": honor, "visible": visible,
                             "wait_visible_level": wv_level,
                             "events": int(tc_ev),
                             "min_events": float(EV_TC_MIN_EVENTS),
                             "fade_events": float(EV_TC_FADE_EVENTS)})
        out["_meta"]["composite"] = composite
        out["_meta"]["low_support"] = bool(
            int(n) < int(self.n_min)
            or (EV_TC_MIN_EVENTS > 0 and int(tc_ev) < int(EV_TC_MIN_EVENTS))
            or (EV_TC_FADE_EVENTS > 0 and int(tc_ev) < int(EV_TC_FADE_EVENTS))
            or (composite and int(n) < 2 * int(self.n_min)))
        return out

    @lru_cache(maxsize=None)
    def develop(self, shanten: int, ukeire: str, tb: str, threat: str,
                mode: str, ukeire_fine: str | None = None,
                block_bin: str | None = None,
                yaku_need: str | None = None,
                uke_n: int | None = None) -> dict:
        """Measured non-tenpai development cell.

        M12.3b: when the scan has fine tables (``--fine``), try the finest
        supported cell (block / yaku / fine ukeire) first and back off to the
        existing 5-part ``develop`` cell.  A fine cell is served only with
        ``n >= n_min``; the coarse tables are never modified.

        M25: ``uke_n`` is the *exact* live acceptance count.  When the model
        was loaded with a split scheme (``self.develop_split``), the fine
        ukeire label is derived for this shanten, so 13 vs 21 vs 23 are
        different measured cells instead of all ``9+``.  ``None`` keeps the
        coarse behaviour, so an old caller is byte-identical.
        """
        cur, level, source = None, None, "majsoul_pooled"
        sel_table, sel_levels = None, None
        uf = str(ukeire_fine) if ukeire_fine is not None else None
        if uf is None and uke_n is not None:
            uf = _develop_ukeire_bin(shanten, uke_n, self.develop_split)
        if self.develop_fine and uf:
            specs = []
            base = [int(shanten), uf, str(tb), str(threat), str(mode)]
            if block_bin and self.develop_block:
                specs.append((self.develop_block, [
                    base + [str(block_bin)],
                    [int(shanten), uf, str(tb), None, str(mode), str(block_bin)],
                    [int(shanten), uf, None, None, str(mode), str(block_bin)],
                    [None, None, None, None, str(mode), str(block_bin)],
                ]))
            if yaku_need and self.develop_yaku:
                specs.append((self.develop_yaku, [
                    base + [str(yaku_need)],
                    [int(shanten), uf, str(tb), None, str(mode), str(yaku_need)],
                    [int(shanten), uf, None, None, str(mode), str(yaku_need)],
                    [None, None, None, None, str(mode), str(yaku_need)],
                ]))
            specs.append((self.develop_fine, [
                base,
                [int(shanten), uf, str(tb), None, str(mode)],
                [int(shanten), uf, None, None, str(mode)],
                [int(shanten), None, None, None, str(mode)],
                [None, None, None, None, str(mode)],
            ]))
            for table, levels in specs:
                cur_f, level_f = self._best(table, levels, 11, self.n_min)
                if cur_f and cur_f[0] >= self.n_min:
                    cur, level, source = cur_f, level_f, "majsoul_fine"
                    sel_table, sel_levels = table, levels
                    break
        coarse_levels = [[int(shanten), ukeire, tb, threat, mode],
                         [int(shanten), ukeire, tb, None, mode],
                         [int(shanten), ukeire, None, None, mode],
                         [int(shanten), None, None, None, mode],
                         [None, None, None, None, mode],
                         [None, None, None, None, None]]
        if cur is None:
            cur, level = self._best(self.develop_t, coarse_levels, 11,
                                    self.n_min)
            sel_table, sel_levels = self.develop_t, coarse_levels
        # M34 Phase 3: event-aware support for the develop tables (same
        # mechanism as ``tenpai``; the informative outcome is a terminal hazard,
        # because the transition columns are dense in every cell).
        dv_ev = _row_events(cur, DV_EV_COLS) if cur else 0
        blend_meta = None
        if (EV_DV_MIN_EVENTS > 0 and cur is not None and sel_levels
                and 0 < dv_ev < int(EV_DV_MIN_EVENTS)):
            cand, cand_lv = self._best(sel_table, sel_levels, 11, self.n_min,
                                       int(EV_DV_MIN_EVENTS), DV_EV_COLS)
            if cand is not None and cand[0] > 0:
                cur, level = cand, cand_lv
                dv_ev = _row_events(cur, DV_EV_COLS)
        if (EV_DV_FADE_EVENTS > 0 and cur is not None
                and source == "majsoul_fine" and 0 < dv_ev
                and dv_ev < int(EV_DV_FADE_EVENTS)):
            # parent = the coarse develop cell (pools the fine ukeire dimension
            # only, keeping shanten / turn / threat / mode)
            coarse, coarse_lv = self._best(self.develop_t, coarse_levels, 11, 0)
            if coarse is not None and int(coarse[0]) > int(cur[0]):
                w = (float(cur[0])
                     * (float(EV_DV_FADE_EVENTS) - float(dv_ev))
                     / max(1.0, float(dv_ev)))
                emp_c = _rates(coarse, DV_COLS)
                emp0 = _rates(cur, DV_COLS)
                emp_bl = {c: ((float(cur[0]) * float(emp0[c])
                               + w * float(emp_c[c]))
                              / (float(cur[0]) + w)) for c in DV_COLS}
                blend_meta = {"n_fine": int(cur[0]),
                              "n_coarse": int(coarse[0]),
                              "blend_w": float(w), "events": int(dv_ev),
                              "fade_events": float(EV_DV_FADE_EVENTS),
                              "coarse_level": list(coarse_lv)}
                level = (list(level) + ["blend"] if level is not None
                         else level)
            else:
                emp_bl = None
        else:
            emp_bl = None
        emp = emp_bl if emp_bl is not None else _rates(cur, DV_COLS)
        pooled = _rates(self._pooled(self.develop_t, 5, 11), DV_COLS)
        out = self._finish([emp[c] for c in DV_COLS],
                           [pooled[c] for c in DV_COLS], cur[0], 5.0,
                           DV_COLS, level=level,
                           source=source)
        if blend_meta is not None:
            out["_meta"]["blend"] = blend_meta
        out["_meta"].update({"ukeire_fine": uf, "block_bin": block_bin,
                             "yaku_need": yaku_need,
                             "fine": bool(source == "majsoul_fine"),
                             "events": int(dv_ev),
                             "min_events": float(EV_DV_MIN_EVENTS),
                             "fade_events": float(EV_DV_FADE_EVENTS)})
        return out

    @lru_cache(maxsize=None)
    def develop_consistent(self, shanten: int, ukeire: str, tb: str,
                           threat: str, mode: str, *,
                           ukeire_fine: str | None = None,
                           block_bin: str | None = None,
                           yaku_need: str | None = None,
                           uke_n: int | None = None) -> dict:
        """M12.3c: measured development with a monotone reach correction.

        The raw cell is kept visible in ``transition_raw``.  If a lower
        shanten has a smaller ``down`` probability than a worse shanten at the
        same acceptance (the reported 760060 inversion), the first-cycle
        transition is floored to the worse state's measured value; for shanten
        1 the measured ``tenpai_curve`` P(tenpai by 1) is also used as a floor.
        The 11-column distribution is renormalised so the DP still sees a law.
        """
        cell = self.develop(shanten, ukeire, tb, threat, mode,
                            ukeire_fine=ukeire_fine, block_bin=block_bin,
                            yaku_need=yaku_need, uke_n=uke_n)
        out = {k: (float(v) if isinstance(v, (int, float)) else v)
               for k, v in cell.items() if k != "_meta"}
        out["_meta"] = dict(cell.get("_meta") or {})
        raw = float(cell.get("down") or 0.0)
        target = raw
        source = "fine" if out["_meta"].get("fine") else "coarse"
        applied = False
        if int(shanten) >= 1:
            try:
                worse = self.develop(min(6, int(shanten) + 1), ukeire, tb,
                                     threat, mode, ukeire_fine=ukeire_fine,
                                     block_bin=block_bin,
                                     yaku_need=yaku_need, uke_n=uke_n)
                floor = float(worse.get("down") or 0.0)
                if floor > target:
                    target = floor
                    source = "monotone"
                    applied = True
            except Exception:              # pragma: no cover - defensive
                pass
        if int(shanten) == 1:
            try:
                # M27 Phase 3: ``BELIEF_REACH_FINE=auto`` asks for the split's
                # own curve where the served cell is the fine develop cell, so
                # the floor and the transition come from the same measurement
                # (the E2 case: two fine cells floored to the coarse ``9+``
                # reach become indistinguishable).  Thin bins still back off to
                # the coarse curve inside ``_measured_curve``.
                auto_fine = bool(EV_REACH_FINE_AUTO
                                 and out["_meta"].get("fine"))
                curve = self.tenpai_curve(1, ukeire, tb, threat, mode,
                                          max_t=1, ukeire_fine=ukeire_fine,
                                          block_bin=block_bin, uke_n=uke_n,
                                          consistent=False,
                                          fine_split=(True if auto_fine
                                                      else None))
                p1 = curve.get(1)
                if p1 is not None and float(p1) > target:
                    target = float(p1)
                    source = "curve"
                    applied = True
            except Exception:              # pragma: no cover - defensive
                pass
        if applied:
            delta = target - raw
            out["down"] = float(target)
            for key in ("same", "up", "call", "win_ron", "win_tsumo",
                        "deal_in", "other_tsumo", "other_ron", "draw"):
                if delta <= 1e-12:
                    break
                take = min(float(out.get(key) or 0.0), delta)
                if take > 0:
                    out[key] = float(out.get(key) or 0.0) - take
                    delta -= take
            total = sum(float(out.get(k) or 0.0) for k in DV_COLS)
            if total > 0:
                for k in DV_COLS:
                    out[k] = float(out.get(k) or 0.0) / total
        out["_meta"].update({
            "speed_source": source,
            "monotone_applied": bool(applied),
            "transition_raw": float(raw),
            "transition": float(out.get("down") or 0.0),
        })
        return out

    @lru_cache(maxsize=None)
    def tenpai_horizon(self, shanten: int, ukeire: str, tb: str,
                       threat: str, mode: str, *, max_t: int = 12,
                       turn0: int | None = None,
                       ukeire_fine: str | None = None,
                       block_bin: str | None = None,
                       yaku_need: str | None = None,
                       uke_n: int | None = None,
                       consistent: bool = False) -> dict:
        """P(reach tenpai within k own turns) under the measured develops.

        A call is treated as a continuation of the same shanten state (the
        observed call rate is small and calls can improve the hand); the
        explicit terminal outcomes are not counted as tenpai.

        M26: ``consistent=True`` steps the same transition the DP uses
        (``develop_consistent``, i.e. the monotone floor), so the reach ratios
        are computed against the served chain rather than the raw cell.  The
        default ``False`` is the pre-M26 answer (byte-identical).
        """
        dev = self.develop_consistent if consistent else self.develop
        dist = {max(1, int(shanten)): 1.0}
        out = {}
        t0 = int(turn0) if turn0 is not None else int(_rep_turn(tb))
        cum = 0.0
        for k in range(1, int(max_t) + 1):
            new = {}
            reached = 0.0
            for sh, p in dist.items():
                cell = dev(sh, ukeire, turn_bin(t0 + k),
                           threat, mode, ukeire_fine=ukeire_fine,
                           block_bin=block_bin, yaku_need=yaku_need,
                           uke_n=uke_n)
                call = float(cell["call"])
                term = (float(cell["deal_in"]) + float(cell["other_tsumo"])
                        + float(cell["other_ron"]) + float(cell["draw"]))
                keep = max(0.0, 1.0 - term)
                # a call continues the hand; the explicit terminals do not
                down = (float(cell["down"]) + 0.5 * call) * keep
                same = (float(cell["same"]) + 0.5 * call) * keep
                up = float(cell["up"]) * keep
                if sh - 1 <= 0:
                    reached += p * down
                else:
                    new[sh - 1] = new.get(sh - 1, 0.0) + p * down
                new[sh] = new.get(sh, 0.0) + p * same
                ns = min(6, sh + 1)
                new[ns] = new.get(ns, 0.0) + p * up
            cum += reached
            out[k] = cum
            dist = new
        return out

    @lru_cache(maxsize=None)
    def fold(self, fold_bin: str, threat: str, shared: str,
             hard_safe: int) -> dict:
        levels = [[fold_bin, threat, shared, int(hard_safe)],
                  [fold_bin, threat, None, int(hard_safe)],
                  [fold_bin, threat, None, None],
                  [fold_bin, None, None, None],
                  [None, None, None, None]]
        cur, level = self._best(self.fold_policy, levels, 6, self.n_min)
        emp = _rates(cur, FOLD_COLS)
        pooled = _rates(_sum_rows(self.fold_policy, [None] * 4, 6),
                        FOLD_COLS)
        out = self._finish([emp[c] for c in FOLD_COLS],
                           [pooled[c] for c in FOLD_COLS], cur[0], 5.0,
                           FOLD_COLS, level=level,
                           source="majsoul_pooled")
        return out


    # ------------------------------------------------------------------ #
    # per-discard deal-in (the candidate's own tile)
    # ------------------------------------------------------------------ #
    def _visible4_support(self, tile: int) -> tuple:
        """Measured support (n, threat events) behind a 4-visible rank group.

        The per-tile ``visible4`` cells (all turns/regimes) are summed over the
        rank group.  This is reporting support for the rank prior, not a second
        estimator: the prior itself is the turn-aware, rank-aware value from
        :func:`belief.classical.reference_danger`.
        """
        group = classical.visible4_group(int(tile))
        n = ev = 0
        ix = self._dc_ix[(0, 1)]
        for k in range(27):
            if classical.visible4_group(k) != group:
                continue
            row = ix.get(("visible4", str(k)))
            if row:
                n += int(row[0])
                ev += int(row[2]) if len(row) > 2 else 0
        return n, ev

    @lru_cache(maxsize=None)
    def deal_rate(self, cls: str, tile: int, turn: int, *,
                  dora: bool = False, tb: str | None = None,
                  regime: str | None = None,
                  decl: bool | None = None) -> dict:
        """P(deal-in with ``tile`` | that opponent rons), by regime (M8.3).

        ``regime=None`` / ``"riichi"`` is the M8.0-M8.2 behaviour, unchanged:
        the riichi-conditioned class table shrunk toward the domain-shifted
        Tenhou prior.  For ``"open"`` / ``"closed"`` the measured
        regime-conditioned cell is used when it has ``n_min`` support, else
        the riichi cell times the measured per-class regime ratio -- never a
        single blanket discount, because suji and honours are *not* relatively
        safer against called hands.
        """
        t = int(turn)
        tb = tb or turn_bin(t)
        # M8.5: pick the **finest level with enough support** (``_pick_rows``),
        # not the finest level that exists.  A thin ``class|tile|turn|dora``
        # cell used to dominate the estimate through the book prior -- which is
        # additionally scaled *down* by the domain shift (0.767) -- so a
        # supported class-level measurement lost to a 2/40 tile cell and the
        # tile-level deal-in rate came out ~1.5x low (measured: the tile-level
        # realised/predicted ratio of the riichi cells on 400 test rounds was
        # 1.57).  The coarse rows are precomputed, so this is O(1).
        dora_i = int(bool(dora))
        ref = classical.reference_danger(tile, cls, t, dora=dora)
        if ref.get("source") == "rule" and not ref.get("rate_frac"):
            # genbutsu / a 4-visible honour is an exact rule zero.  It must
            # never go through the table backoff (an unsupported class would
            # otherwise borrow another class's measured event rate).
            return {"p": 0.0, "n": 0, "events": 0, "prior": 0.0,
                    "prior_shifted": 0.0, "shift": float(self.shift),
                    "kappa": 0.0, "kappa_eff": 0.0, "source": "rule",
                    "class": cls, "tile": int(tile), "turn": t,
                    "empirical": 0.0, "regime": regime or "riichi",
                    "level": ["rule"], "min_events": int(self.min_events),
                    "n_regime": 0, "regime_ratio": 1.0,
                    "regime_fallback": False}
        if str(cls) == "visible4" and int(tile) < 27:
            # A 4-visible number is NOT near-safe: it can still be ronned by a
            # ryanmen/kanchan/penchan wait.  Use the turn-aware rank prior
            # (measured rank rate / book non-suji cell) instead of the pooled
            # honour+number class cell, which mixed 0% honours with 4.8%
            # numbers and served ~1.9% for middle tiles.  The per-tile cells
            # are too thin to override this (n=74-340 per rank group).
            prior = float(ref.get("rate_frac") or 0.0)
            n, ev = self._visible4_support(int(tile))
            emp = (float(ev) / n) if n > 0 else 0.0
            out = {"p": float(max(0.0, min(1.0, prior))), "n": int(n),
                   "events": int(ev), "prior": prior,
                   "prior_shifted": prior, "shift": float(self.shift),
                   "kappa": 0.0, "kappa_eff": 0.0,
                   "source": str(ref.get("source") or "majsoul_ratio"),
                   "class": cls, "tile": int(tile), "turn": t,
                   "empirical": emp, "regime": regime or "riichi",
                   "level": ["visible4_rank", classical.visible4_group(tile)],
                   "min_events": int(self.min_events), "n_regime": 0,
                   "regime_ratio": 1.0, "regime_fallback": False}
            if regime in (None, "riichi"):
                return out
            return self._apply_regime(out, cls, int(tile), t, bool(dora),
                                      str(tb), str(regime))
        cands = []
        if decl is not None and self.deal_class_decl:
            d_i = int(bool(decl))
            cands += [
                (self.deal_class_decl.get(
                    f"{cls}|{int(tile)}|{t}|{dora_i}|{d_i}"),
                 [cls, int(tile), t, dora_i, d_i]),
                (self.deal_class_decl.get(
                    f"{cls}|{int(tile)}|{tb}|{dora_i}|{d_i}"),
                 [cls, int(tile), tb, dora_i, d_i]),
                (self._dcd_ix[(0, 1, 4)].get(
                    (str(cls), str(int(tile)), str(d_i))),
                 [cls, int(tile), None, None, d_i]),
                (self._dcd_ix[(0, 4)].get((str(cls), str(d_i))),
                 [cls, None, None, None, d_i]),
            ]
        cands += [
            (self.deal_class.get(f"{cls}|{int(tile)}|{t}|{dora_i}"),
             [cls, int(tile), t, dora_i]),
            (self.deal_class.get(f"{cls}|{int(tile)}|{tb}|{dora_i}"),
             [cls, int(tile), tb, dora_i]),
            (self._dc_ix[(0, 1)].get((str(cls), str(int(tile)))),
             [cls, int(tile), None, None]),
            (self._dc_ix[(0,)].get((str(cls),)), [cls, None, None, None]),
            (self._dc_ix[()].get(()), [None, None, None, None]),
        ]
        cur, level = _pick_rows(cands, self.n_min, self.min_events)
        n = float(cur[0])
        emp = (float(cur[2]) / n if n > 0 else 0.0)  # by the specific threat
        # M19 thin-support fade: a supported-but-thin fine cell is blended with
        # the next coarser supported cell instead of being served verbatim.
        blend_meta = None
        if (n > 0 and n < float(EV_DEAL_FADE_N)
                and self.variant != "raw"):
            # Next coarser supported cell: the exact ``class|tile`` row when
            # the scan stores one, otherwise the pre-aggregated lookup row
            # (``_dc_ix[(0, 1)]``), which is the number the M19 review measured
            # (``non_suji_37|6`` n=557, events=56).
            coarse_n, q_coarse = None, None
            c2 = self.deal_class.get(f"{cls}|{int(tile)}")
            if c2 is not None and len(c2) > 2 \
                    and float(c2[0]) >= float(self.n_min):
                coarse_n = float(c2[0])
                q_coarse = float(c2[2]) / coarse_n
            if coarse_n is None:
                idx_cur = next((i for i, (row, _lvl) in enumerate(cands)
                                if row is cur), None)
                scan = (cands[idx_cur + 1:] if idx_cur is not None
                        else cands)
                for row, _lvl in scan:
                    if not row:
                        continue
                    rn = float(row[0])
                    if rn >= max(float(self.n_min), n + 1.0):
                        coarse_n, q_coarse = rn, float(row[2]) / rn
                        break
            if coarse_n is not None and coarse_n > n:
                w = max(0.0, float(EV_DEAL_FADE_N) - n)
                emp = ((n * emp + w * q_coarse) / (n + w)) if (n + w) else emp
                blend_meta = {"n_fine": int(n), "n_coarse": int(coarse_n),
                              "q_fine": (float(cur[2]) / n if n else 0.0),
                              "q_coarse": q_coarse, "blend_w": float(w),
                              "fade": float(EV_DEAL_FADE_N)}
        ref = classical.reference_danger(tile, cls, t, dora=dora)
        if ref.get("rate_frac") is None:
            pooled = self._dc_ix[(0,)].get((str(cls),)) or [0, 0, 0]
            prior = (float(pooled[2]) / pooled[0] if pooled[0] else 0.0)
            src = "majsoul_pooled"
        else:
            prior = float(ref["rate_frac"])
            src = str(ref["source"])
        prior_raw = float(prior)
        # the domain shift applies to the Tenhou **book** prior only; our own
        # measured (`majsoul`) and rule/zero cells are not rescaled.
        if src in ("table", "interp", "derived", "honor"):
            prior = float(classical.shifted_prior(prior, self.shift))
        kappa = float(classical.PRIOR_STRENGTH.get(src, 5.0))
        kappa_eff = kappa * max(0.0, 1.0 - n / max(1.0, float(self.n_min)))
        events = int(cur[2]) if len(cur) > 2 else 0
        if n >= self.n_min and events <= 0 and self.variant != "raw":
            # a supported row with *zero* events is below resolution, not an
            # exact zero: retain a small prior pseudo-count so the panel never
            # prints a hard 0 % from a 0/n cell.
            kappa_eff = max(kappa_eff, 0.25 * kappa)
        if self.variant == "raw":
            p = emp if n > 0 else prior
        elif self.variant == "book":
            p = prior
        else:
            p = ((emp * n + kappa_eff * prior) / (n + kappa_eff)
                 if (n + kappa_eff) > 0 else prior)
        out = {"p": float(max(0.0, min(1.0, p))), "n": int(n),
               "events": int(events),
               "prior": prior_raw, "prior_shifted": float(prior),
               "shift": float(self.shift), "kappa": kappa,
               "kappa_eff": kappa_eff,
               "source": ("table_blend" if blend_meta else src),
               "class": cls, "tile": int(tile), "turn": t,
               "empirical": float(emp), "regime": regime or "riichi",
               "level": level, "min_events": int(self.min_events),
               "n_regime": 0, "regime_ratio": 1.0, "regime_fallback": False}
        if blend_meta:
            out["blend"] = blend_meta
            out["n_fine"] = blend_meta["n_fine"]
            out["n_coarse"] = blend_meta["n_coarse"]
            out["blend_w"] = blend_meta["blend_w"]
        if regime in (None, "riichi"):
            return out
        return self._apply_regime(out, cls, int(tile), t, bool(dora), str(tb),
                                  str(regime))

    def _apply_regime(self, cell: dict, cls: str, tile: int, t: int,
                      dora: bool, tb: str, regime: str) -> dict:
        """Swap in the measured regime cell (or the scaled fallback)."""
        if cell.get("source") == "rule":
            # an exact rule zero (genbutsu, 4-visible honour) is regime-free
            out = dict(cell)
            out["regime"] = regime
            return out
        if str(cls) == "visible4" and int(tile) < 27:
            # No measured regime cell is stable enough per rank group; use the
            # measured open/closed ratio for 4-visible numbers.
            ratio = float(classical.visible4_regime_ratio(int(tile))
                          .get(regime, 1.0))
            out = dict(cell)
            out["regime"] = regime
            out["n_regime"] = 0
            out["regime_ratio"] = ratio
            out["regime_fallback"] = True
            out["p"] = float(max(0.0, min(1.0, float(cell["p"]) * ratio)))
            out["source"] = f"{cell['source']}_{regime}"
            return out
        ratio = float(self.regime_ratio(cls).get(regime, {}).get("ratio", 1.0))
        cur = self.deal_regime.get(
            f"{cls}|{tile}|{t}|{int(dora)}|{regime}")
        if cur is None:
            cur = self.deal_regime.get(
                f"{cls}|{tile}|{tb}|{int(dora)}|{regime}")
        if cur is None:
            cur = self._dr_ix[(0, 1, 4)].get((str(cls), str(int(tile)),
                                              str(regime)))
        if cur is None or int(cur[0]) <= 0:
            cur = self._dr_ix[(0, 4)].get((str(cls), str(regime)))
        if cur is None or int(cur[0]) <= 0:
            cur = self._dr_ix[(4,)].get((str(regime),))
        if cur is None:
            cur = [0, 0, 0]
        n2 = float(cur[0])
        ev2 = int(cur[2]) if len(cur) > 2 else 0
        out = dict(cell)
        out["regime"] = regime
        out["n_regime"] = int(n2)
        out["events_regime"] = int(ev2)
        out["regime_ratio"] = ratio
        if (n2 >= float(self.n_min) and ev2 >= int(self.min_events)
                and self.variant != "book"):
            emp2 = float(cur[2]) / n2
            prior = max(1e-9, min(1.0 - 1e-9, cell["prior_shifted"] * ratio))
            kappa_eff = out["kappa"] * max(
                0.0, 1.0 - n2 / max(1.0, float(self.n_min)))
            p = ((emp2 * n2 + kappa_eff * prior) / (n2 + kappa_eff)
                 if (n2 + kappa_eff) > 0 else prior)
            out.update({"p": float(max(0.0, min(1.0, p))), "n": int(n2),
                        "empirical": float(emp2),
                        "prior_shifted": float(prior),
                        "kappa_eff": kappa_eff,
                        "source": f"{cell['source']}_{regime}"})
            return out
        # thin regime cell: scale the riichi-shaped cell by the measured
        # per-class ratio and flag the fallback
        p = cell["p"] * ratio
        out.update({"p": float(max(0.0, min(1.0, p))),
                    "source": f"{cell['source']}_ratio",
                    "regime_fallback": True})
        return out

    @lru_cache(maxsize=None)
    def regime_ratio(self, cls: str) -> dict:
        """Measured per-class danger ratio of a regime vs riichi (shrunk)."""
        k1 = self._dc_ix[(0,)].get((str(cls),)) or [0, 0, 0]
        r1 = (k1[2] / k1[0]) if k1[0] > 0 else 0.0
        out = {}
        for reg in ("open", "closed"):
            k2 = self._dr_ix[(0, 4)].get((str(cls), str(reg))) or [0, 0, 0]
            n2 = float(k2[0])
            if n2 <= 0 or r1 <= 0:
                out[reg] = {"ratio": 1.0, "raw": 1.0, "n": int(n2),
                            "weight": 0.0, "source": "none"}
                continue
            raw = float(k2[2] / k2[0]) / r1
            w = n2 / (n2 + 50.0)
            out[reg] = {"ratio": float(max(0.05, min(8.0, 1.0 + w * (raw - 1.0)))),
                        "raw": float(raw), "n": int(n2), "weight": float(w),
                        "source": "majsoul"}
        return out


    # ------------------------------------------------------------------ #
    # threat liveness (the horizon discount of the safety score)
    # ------------------------------------------------------------------ #
    @lru_cache(maxsize=None)
    def threat_life(self, tb: str, tb_turn: str | None = None) -> dict:
        """P(the round ends in the next cycle | threat bin, turn bin).

        Measured one-cycle terminal rate of a state: the round ends because
        somebody wins (us, a threat, another opponent) or by exhaustive draw.
        It is the discount the safety score applies to a threat that is still
        alive ``k`` turns from now: ``p_live ** k``.

        Backoff: (threat bin, turn bin) -> (threat bin) -> pooled.  ``n`` is
        always reported; ``p_live = 1`` when the scan carries no support
        (i.e. no discount, the conservative direction).
        """
        levels = [[str(tb), str(tb_turn)], [str(tb), None], [None, None]]
        cur, level = self._best(self.round_end, levels, 2, self.n_min)
        n = float(cur[0]) if cur else 0.0
        if n <= 0:
            return {"p_end": 0.0, "p_live": 1.0, "n": 0, "level": None,
                    "source": "none",
                    "note": "no measured round-end rate: no horizon discount"}
        p = float(cur[1]) / n
        return {"p_end": p, "p_live": max(0.0, 1.0 - p), "n": int(n),
                "level": level, "source": "majsoul",
                "note": "measured per-cycle terminal rate of the state"}

    def wall_danger(self, view: dict, seat: int, turn: int, *,
                    ctx: dict | None = None, dora_inds=()) -> dict:
        """Expected deal-in danger of a random unseen tile against ``seat``.

        ``E_{k ~ unseen}[ q(k, seat) ]`` -- the risk a fold pays once its safe
        tiles are spent and it discards whatever it draws.  Exact mean over the
        current unseen multiset (a plain average: the draw is uniform).
        """
        if ctx is None:
            ctx = defense.safety_context({}, view, dora_inds=dora_inds)
        r34 = ctx["r34"]
        tot = 0
        acc = 0.0
        for k in range(NUM_TYPES):
            n = int(r34[k])
            if n <= 0:
                continue
            info = defense._classify(ctx, seat, k)
            q = float(self.deal_rate(info["class"], k, int(turn),
                                     decl=info.get("decl"))["p"])
            acc += q * n
            tot += n
        return {"q": (acc / tot if tot else 0.0), "unseen": int(tot)}

    # ------------------------------------------------------------------ #
    # payments
    # ------------------------------------------------------------------ #
    def mean_payment(self, name: str) -> float:
        v = self.payments.get(name) or {}
        return float(v.get("mean") or 0.0)

    def payment_mean(self, name: str, own_dealer: bool | None = None,
                     winner_dealer: bool | None = None) -> float:
        """Recorded payment mean, conditioned on the dealer axes (M17).

        ``name`` is ``deal_in`` / ``other_tsumo``.  The scan records
        ``name|own_dealer|winner_dealer``; a missing cell is aggregated over
        the matching axis (or both) before falling back to the pooled
        ``payments`` mean.  A legacy scan (no ``payments_dealer``) is
        byte-identical to :meth:`mean_payment`.
        """
        if self.payments_dealer:
            exact = f"{name}|{int(bool(own_dealer))}|{int(bool(winner_dealer))}"
            v = self.payments_dealer.get(exact)
            if v and int(v.get("n") or 0) > 0 and v.get("mean") is not None:
                return float(v["mean"])
            tot = num = 0.0
            for k, row in self.payments_dealer.items():
                p = str(k).split("|")
                if len(p) != 3 or p[0] != name:
                    continue
                if own_dealer is not None and p[1] != str(int(bool(own_dealer))):
                    continue
                if winner_dealer is not None \
                        and p[2] != str(int(bool(winner_dealer))):
                    continue
                n = int(row.get("n") or 0)
                mean = row.get("mean")
                if n > 0 and mean is not None:
                    tot += n * float(mean)
                    num += n
            if num > 0:
                return tot / num
        return self.mean_payment(name)

    def dealer_loss_ratio(self) -> float:
        """How much dearer a deal-in into a **dealer** winner is.

        The book's row is 1.4-1.5x (10,000 dealer riichi vs 7,000 non-dealer);
        the measured cell replaces it when supported.  ``loss`` is a positive
        cost, so the ratio is the ratio of absolute means.  The pooled
        ``payments`` fallback is **not** used here: it would make the ratio
        1.0 by construction and silently disable the dealer axis.
        """
        d1 = self._dealer_payment_cell("deal_in", 1)
        d0 = self._dealer_payment_cell("deal_in", 0)
        if d0 and d1:
            r = abs(float(d1) / float(d0))
            if 0.5 <= r <= 3.0:
                return r
        return 1.5

    def _dealer_payment_cell(self, name: str, winner_dealer: int) -> float | None:
        """Weighted mean over ``name|*|winner`` cells (no pooled fallback)."""
        tot = num = 0.0
        for k, row in (self.payments_dealer or {}).items():
            p = str(k).split("|")
            if len(p) != 3 or p[0] != name or p[2] != str(int(winner_dealer)):
                continue
            n = int(row.get("n") or 0)
            mean = row.get("mean")
            if n > 0 and mean is not None:
                tot += n * float(mean)
                num += n
        return (tot / num) if num > 0 else None

    def other_tsumo_dealer_share(self, own_dealer: bool | None = None,
                                 dealer_threat: bool | None = None,
                                 n_threats: int | None = None) -> float:
        """P(the tsumo winner is the dealer | another opponent tsumos)."""
        best = None
        for key, row in (self.other_tsumo_winner or {}).items():
            p = str(key).split("|")
            if len(p) != 3:
                continue
            if own_dealer is not None and p[0] != str(int(bool(own_dealer))):
                continue
            if dealer_threat is not None and p[1] != str(int(bool(dealer_threat))):
                continue
            if n_threats is not None and p[2] != str(int(n_threats)):
                continue
            n = int(row[0]) if len(row) else 0
            if n <= 0:
                continue
            if best is None or n > best[0]:
                best = (n, float(row[1]) / n)
        if best is not None:
            return best[1]
        return 1.0 if dealer_threat else 0.25

    @lru_cache(maxsize=None)
    def draw_payment(self, tenpai: bool, riichi: bool, dealer: bool) -> float:
        """Draw payment **from the decision state** for a hand in ``mode``.

        The measured ``draw_state`` cell is the seat's **round-end** delta
        (the calibration scan records ``deltas[row][actor]``), so a riichi cell already
        contains the 1,000-point stick that seat paid.  The EV DP is priced
        from the current decision, where that stick is sunk (a *new*
        declaration pays it through ``stick_cost`` instead), so the measured
        riichi cell is corrected by ``+1000`` here.  A pooled fallback mixes
        dama and riichi hands, so it is **not** corrected; the rule fallback
        (no measured support) is a net value and is also left as-is.
        """
        parts = ["tenpai" if tenpai else "noten", str(int(bool(riichi))),
                 str(int(bool(dealer)))]
        cur = _sum_rows(self.draw_state, parts, 4)
        pooled = False
        if cur[0] <= 0:
            cur = _sum_rows(self.draw_state, [parts[0], None, None], 4)
            pooled = True
        if cur[0] <= 0:
            cur = _sum_rows(self.draw_state, [None, None, None], 4)
            pooled = True
        n = float(cur[0])
        # nagashi mangan is not a normal draw; do not let it contaminate the
        # noten/tenpai rule payment.
        if n > 0 and float(cur[3]) / n < 0.01:
            v = float(cur[1]) / n
            if riichi and not pooled:
                v += 1000.0
            return v
        return 1000.0 if tenpai else -1000.0

    @lru_cache(maxsize=None)
    def win_payment(self, shanten: int, ukeire: str, turn: int, mode: str,
                    dealer: bool, dora_class: str | None = None,
                    honba: int | None = None, pot: int | None = None,
                    value_class: str | None = None,
                    class_key: str = "value"):
        """(ron, tsumo, meta) conditional win payment for a future state.

        M8.5: ``dora_class`` selects the measured cell keyed by the value class
        of the hand *now* (0/1/2/3+ dora+aka), ``honba``/``pot`` remove the
        honba and pot the cell mean embeds and add the round's own values.  A
        value class without support falls back to the value-blind cell **plus**
        the measured dora marginal shifted to the candidate's bucket.  Every
        new argument defaults to the legacy behaviour.

        M8.6 Phase B: ``value_class`` is the panel's
        ``family|han_bucket|dora_class`` projection.  When the scan measured
        that class, its cell is served first (same ``shanten``/``ukeire``/
        ``turn``/``mode``/``dealer`` backoff as the dora cell, then a pooled
        class cell and a family+dora cell); otherwise the dora cell and then
        the value-blind cell are used.  ``meta["source"]`` records which one.

        M16 P1b: ``class_key="plan"`` looks the class cell up in the
        **plan-aligned** table (``win_value_plan``: the class of the plan that
        drives the served value), falling back to the legacy table when the
        scan did not measure it.  ``class_key="real"`` selects the realistic
        plan's table.  Both default to the legacy behaviour.
        """
        tb = turn_bin(turn)
        num_cols = int(self._wv_cols)
        parts = handvalue.value_class_parts(value_class)
        if dora_class is None and parts is not None:
            dora_class = parts[2]
        cur, level, source = None, None, None
        used_cols = num_cols
        # 0. the plan-aligned / realistic class table (M16 P1b, opt-in)
        cls_table = {"plan": self.win_value_plan,
                     "real": self.win_value_real}.get(str(class_key)) or {}
        if parts is not None and num_cols >= 8 and cls_table:
            family, han_bucket, dc_vc = parts
            lv8 = value_class_levels(shanten, ukeire, tb, mode, dealer,
                                     family, han_bucket, dc_vc)
            cur8, lvl8 = self._best(cls_table, lv8, 8, self.n_min)
            if cur8 and int(cur8[0]) >= self.n_min and lvl8 \
                    and len(lvl8) == 8:
                cur, level, used_cols = cur8, lvl8, 8
                source = ("majsoul_plan_class" if str(class_key) == "plan"
                          else "majsoul_real_class")
        # 1. the measured value-class cell (M8.6 Phase B)
        if cur is None and parts is not None and num_cols >= 8:
            family, han_bucket, dc_vc = parts
            lv8 = value_class_levels(shanten, ukeire, tb, mode, dealer,
                                     family, han_bucket, dc_vc)
            cur8, lvl8 = self._best(self.win_value, lv8, num_cols,
                                    self.n_min)
            if cur8 and int(cur8[0]) >= self.n_min and lvl8 \
                    and len(lvl8) == 8:
                cur, level, source = cur8, lvl8, "majsoul_value_class"
        # 2. the measured dora-class cell (M8.5)
        if cur is None and dora_class is not None:
            lv6 = dora_levels(shanten, ukeire, tb, mode, dealer, dora_class)
            cur6, lvl6 = self._best(self.win_value, lv6, num_cols, self.n_min)
            if cur6 and int(cur6[0]) >= self.n_min and lvl6 \
                    and len(lvl6) == 6:
                cur, level, source = cur6, lvl6, "majsoul"
        # 3. the value-blind cell
        if cur is None:
            levels = blind_levels(shanten, ukeire, tb, mode, dealer)
            cur, level = self._best(self.win_value, levels, num_cols,
                                    self.n_min)
            source = "majsoul_value_blind"
        n = float(cur[0])
        if n > 0 and cur[1]:
            mean = float(cur[1]) / n
            meta = {"n": int(n), "level": level, "dora_class": dora_class,
                    "source": str(source), "class_key": str(class_key)}
            if parts is not None:
                meta["value_class"] = str(value_class)
                meta["family"] = parts[0]
                meta["han_bucket"] = parts[1]
            if used_cols >= 8:
                mean_honba = float(cur[5]) / n
                mean_pot = float(cur[6]) / n
                h = float(honba) if honba is not None else mean_honba
                p_ = float(pot) if pot is not None else mean_pot
                mean = (mean - 300.0 * mean_honba - 1000.0 * mean_pot
                        + 300.0 * h + 1000.0 * p_)
                meta["honba"] = {"mean_cell": mean_honba, "used": h}
                meta["pot"] = {"mean_cell": mean_pot, "used": p_}
            if (dora_class is not None
                    and str(source) == "majsoul_value_blind"
                    and self.dora_marginal):
                idx = {"0": 0.0, "1": 1.0, "2": 2.0, "3+": 3.0}.get(
                    str(dora_class), float(self.dora_mean_bucket))
                shift = (idx - float(self.dora_mean_bucket)) \
                    * float(self.dora_marginal)
                mean += shift
                meta["dora_shift"] = float(shift)
                meta["marginal"] = float(self.dora_marginal)
            return mean, mean, meta
        y = classical.yaku_value("overall", dealer=bool(dealer), tsumo=False)
        ron = float(y.get("ron") or 0.0)
        tsu = float(y.get("tsumo") or 0.0)
        pay = self.payments.get("win") or {}
        if pay.get("mean"):
            ron = tsu = float(pay["mean"])
        return ron, tsu, {"n": 0, "source": "book/global",
                          "dora_class": dora_class,
                          "value_class": value_class}

    def value_level(self, shanten: int, ukeire: str, turn: int, mode: str,
                    dealer: bool, *, dora_class: str | None = None,
                    value_class: str | None = None,
                    honba: int | None = None, pot: int | None = None,
                    n0: float | None = None,
                    class_key: str = "value") -> tuple[float, dict]:
        """Level offset of the measured value-class cell over the dora cell.

        M16 P1.  The served win payment is the measured **dora/aka** cell plus a
        zero-mean yaku-plan delta, so the *absolute level* ignores the hand's
        yaku family.  The class cell measures what wins from a
        ``family|han_bucket|dora`` class actually paid, which is the missing
        level (held-out open ``toitoi`` ~7.5k vs the dora cell's ~4.5k).  This
        method returns the difference ``class_cell - dora_cell``, shrunk by
        ``n / (n + n0)`` and clamped, so a caller can add it as a
        **decision-level** offset without introducing a per-candidate class
        contrast (the M8.6 Phase C regression).

        ``value_class=None`` or a table without the 8-column cells returns
        ``(0.0, meta)`` and changes nothing.
        """
        meta = {"available": False, "value_class": value_class,
                "dora_class": dora_class, "source": None, "n": 0,
                "raw": 0.0, "offset": 0.0, "weight": 0.0,
                "class_key": str(class_key)}
        if not value_class or int(self._wv_cols) < 8:
            return 0.0, meta
        try:
            c_mean, _, c_meta = self.win_payment(
                shanten, ukeire, turn, mode, dealer,
                dora_class=dora_class, honba=honba, pot=pot,
                value_class=value_class, class_key=str(class_key))
            d_mean, _, d_meta = self.win_payment(
                shanten, ukeire, turn, mode, dealer,
                dora_class=dora_class, honba=honba, pot=pot,
                value_class=None)
        except Exception:                 # pragma: no cover - defensive
            return 0.0, meta
        src = str((c_meta or {}).get("source") or "")
        n = float((c_meta or {}).get("n") or 0.0)
        raw = float(c_mean) - float(d_mean)
        meta.update({
            "available": src in ("majsoul_value_class",
                                 "majsoul_plan_class",
                                 "majsoul_real_class") and n > 0,
            "source": src, "n": int(n),
            "class_mean": float(c_mean), "dora_mean": float(d_mean),
            "dora_source": str((d_meta or {}).get("source") or ""),
            "raw": raw,
        })
        if not meta["available"]:
            return 0.0, meta
        n_eff = float(VALUE_LEVEL_N0 if n0 is None else n0)
        w = n / (n + max(1e-9, n_eff))
        off = max(VALUE_LEVEL_LO, min(VALUE_LEVEL_HI, w * raw))
        meta.update({"offset": off, "weight": w})
        return float(off), meta

    @lru_cache(maxsize=None)
    def call_continuation(self, shanten: int, ukeire: str, turn: str,
                          threat: str, mode: str) -> dict | None:
        """Measured ``P(final | the observer calls)`` for one DP state.

        M16 P2.  The DP's ``call`` mass is an absorbing branch (the observer's
        chi/pon/kan), so it contributes zero to the terminal distribution and
        the returned probabilities are conditional on no call.  The calibration scan
        measures the terminal outcome after such a call; this method returns the
        normalised ``{win_ron, win_tsumo, deal, other, draw}`` (the ``censor``
        column is dropped) or ``None`` when no cell has support.

        Keys/backoff mirror :meth:`tenpai_curve`: the exact
        ``shanten|ukeire|turn|threat|mode`` first, then coarser levels down to
        the mode alone.
        """
        if not self.call_final:
            return None
        levels = [
            [int(shanten), str(ukeire), str(turn), str(threat), str(mode)],
            [int(shanten), str(ukeire), str(turn), None, str(mode)],
            [int(shanten), str(ukeire), None, None, str(mode)],
            [int(shanten), None, None, None, str(mode)],
            [None, None, None, None, str(mode)],
            [None, None, None, None, None],
        ]
        cur, _level = self._best(self.call_final, levels, 7, self.n_min)
        n = float(cur[0]) if cur else 0.0
        if n <= 0:
            return None
        # columns: n, win_ron, win_tsumo, deal, other, draw, censor
        vals = [max(0.0, float(cur[i])) for i in range(1, 6)]
        total = sum(vals)
        if total <= 0:
            return None
        return {"win_ron": vals[0] / total, "win_tsumo": vals[1] / total,
                "deal": vals[2] / total, "other": vals[3] / total,
                "draw": vals[4] / total, "n": int(n)}


    def _terminal_levels(self, shanten: int, ukeire: str, turn: str,
                         threat: str, mode: str) -> list:
        """Backoff levels shared by the two measured terminal tables."""
        return [
            [int(shanten), str(ukeire), str(turn), str(threat), str(mode)],
            [int(shanten), str(ukeire), str(turn), None, str(mode)],
            [int(shanten), str(ukeire), None, None, str(mode)],
            [int(shanten), None, None, None, str(mode)],
            [None, None, None, None, str(mode)],
            [None, None, None, None, None],
        ]

    @lru_cache(maxsize=None)
    def final_terminal(self, shanten: int, ukeire: str, turn: str,
                       threat: str, mode: str) -> dict | None:
        """Measured **unconditional** terminal PMF from a state (M16 P4).

        The calibration scan books the realised round outcome of *every* state
        (``final_state``; the ``call_final`` 7-column layout), so this is the
        measured answer to "what happens from here".  The returned dict is
        normalised over the non-censor mass (``win_ron, win_tsumo, deal,
        other, draw``) and carries ``censor`` (the share of states whose round
        never reached a terminal in the replay) and ``n``.  ``None`` when no
        cell has support.

        This is a *reporting/gate* quantity: it is the level the DP's censored
        PMF plus ``p_call * Q`` is reconstructing.  Serving it per candidate
        would flatten the candidate contrast, so it is not used for the
        per-candidate probabilities.
        """
        if not self.final_state:
            return None
        levels = self._terminal_levels(shanten, ukeire, turn, threat, mode)
        cur, _level = self._best(self.final_state, levels, 7, self.n_min)
        n = float(cur[0]) if cur else 0.0
        if n <= 0:
            return None
        vals = [max(0.0, float(cur[i])) for i in range(1, 7)]
        total = sum(vals)
        if total <= 0:
            return None
        return {"win_ron": vals[0] / total, "win_tsumo": vals[1] / total,
                "deal": vals[2] / total, "other": vals[3] / total,
                "draw": vals[4] / total, "censor": vals[5] / total,
                "n": int(n), "level": _level}

    @lru_cache(maxsize=None)
    def call_rate_measured(self, shanten: int, ukeire: str, turn: str,
                           threat: str, mode: str) -> dict:
        """Measured own-call rate of a state (M16 P4, ``call_rate``).

        ``p_call`` in the DP is the accumulated ``develop.call`` mass, and on
        the 2,000 open decisions it is ECE 0.09 (mean 0.259 vs observed
        0.169).  This table measures the state's own-call rate directly:
        ``{"p", "n", "k", "level"}`` (``p=0, n=0`` when unsupported).
        """
        if not self.call_rate:
            return {"p": 0.0, "n": 0, "k": 0, "level": None,
                    "source": "none"}
        levels = self._terminal_levels(shanten, ukeire, turn, threat, mode)
        cur, _level = self._best(self.call_rate, levels, 2, self.n_min)
        n = float(cur[0]) if cur else 0.0
        if n <= 0:
            return {"p": 0.0, "n": 0, "k": 0, "level": None,
                    "source": "none"}
        return {"p": float(cur[1]) / n, "n": int(n), "k": int(cur[1]),
                "level": _level, "source": "majsoul"}

    @lru_cache(maxsize=None)
    def call_reach_curve(self, shanten: int, ukeire: str, turn: str,
                         threat: str, mode: str, *,
                         max_t: int = 12) -> dict | None:
        """Measured ``P(tenpai by k | the observer calls)`` for a DP state.

        M16 P3.  The DP books the observer's chi/pon/kan as an absorbing
        branch, so ``tenpai_curve`` is conditional on *no call*.  This table
        measures the reaches that happen after the call (the scan's
        ``call_reach``), keyed exactly like the coarse reach curve.  Returns
        ``{"curve": {k: cumulative}, "n", "level"}`` or ``None`` when the fit
        has no such table / no supported cell.
        """
        if not self.call_reach:
            return None
        levels = [
            [int(shanten), str(ukeire), str(turn), str(threat), str(mode)],
            [int(shanten), str(ukeire), str(turn), None, str(mode)],
            [int(shanten), str(ukeire), None, None, str(mode)],
            [int(shanten), None, None, None, str(mode)],
            [None, None, None, None, str(mode)],
            [None, None, None, None, None],
        ]
        cur, level = self._best(self.call_reach, levels, 19, self.n_min)
        n = float(cur[0]) if cur else 0.0
        if n <= 0:
            return None
        out = {}
        cum = 0.0
        for k in range(1, int(max_t) + 1):
            cum += float(cur[k]) / n
            out[int(k)] = cum
        return {"curve": out, "n": int(n), "level": level}

    @lru_cache(maxsize=None)
    def deal_loss_rate(self, cls: str | None, tb: str, regime: str,
                       n_threats: int, *, honba: int | None = None,
                       turn: int | None = None) -> dict:
        """Measured cost of a deal-in (M8.5), or the book fallback.

        The M8.1 DP applied one tile-blind book constant (``yaku_value`` of the
        dearest threat).  The scan measures the payment we actually made, keyed
        by the class of our discarded tile against the winner, the turn bin, the
        winner's regime and the number of visible threats -- so a riichi deal-in
        is priced ~27 % higher than the book and a called one ~0 flat (measured
        6,611 / 4,339 on the test split).

        ``cls=None`` asks for the state-level (class-pooled) cell, which is what
        the DP applies to the cycles after the first.  Backoff: class x turn x
        regime x threats -> class x turn x regime -> class x turn -> class ->
        regime -> pooled.  The cell mean embeds the fit's honba, so the round's
        own honba is substituted (``honba`` given).
        """
        if not self.deal_loss:
            return {"cost": None, "n": 0, "source": "none"}
        tb = str(tb) if turn is None else turn_bin(int(turn))
        nthr = str(int(n_threats))
        cands = []
        if cls is not None:
            cands.append((self.deal_loss.get(f"{cls}|{tb}|{regime}|{nthr}"),
                          [cls, tb, regime, nthr]))
            cands.append(
                (self._dl_ix[(0, 2, 3)].get((str(cls), str(tb), str(regime))),
                 [cls, tb, regime, None]))
        else:
            cands.append((self._dl_ix[(2, 3)].get((str(regime), nthr)),
                          [None, None, regime, nthr]))
        cands += [
            (self._dl_ix[(0, 2)].get((str(cls), str(tb)))
             if cls is not None else None, [cls, tb, None, None]),
            (self._dl_ix[(0,)].get((str(cls),)) if cls is not None else None,
             [cls, None, None, None]),
            (self._dl_ix[(2,)].get((str(regime),)), [None, None, regime, None]),
            (self._dl_ix[()].get(()), [None, None, None, None]),
        ]
        cur, level = _pick_rows(cands, self.n_min)
        n = float(cur[0])
        if n <= 0:
            return {"cost": None, "n": 0, "source": "none"}
        mean = float(cur[1]) / n          # negative = we paid
        cost = -mean
        h = float(honba) if honba is not None else None
        if h is not None:
            # the cell mean embeds the fit's mean honba (300 each); replace it
            cost = cost + 300.0 * (h - float(self.mean_honba))
        return {"cost": float(cost), "n": int(n), "level": level,
                "source": "majsoul", "mean": float(mean),
                "honba_used": (h if h is not None else None),
                "honba_mean": float(self.mean_honba)}

    # ------------------------------------------------------------------ #
    # measured reach curve
    # ------------------------------------------------------------------ #
    @lru_cache(maxsize=None)
    def _measured_curve(self, shanten: int, ukeire: str, tb: str,
                        threat: str, mode: str, max_t: int,
                        ukeire_fine: str | None = None,
                        block_bin: str | None = None,
                        uke_n: int | None = None,
                        fine_split: bool | None = None):
        if self.speed_curve_fine and ukeire_fine:
            levels = [
                [int(shanten), str(ukeire_fine), str(tb), str(threat),
                 str(mode), str(block_bin or "")],
                [int(shanten), str(ukeire_fine), str(tb), None, str(mode),
                 str(block_bin or "")],
                [int(shanten), str(ukeire_fine), None, None, str(mode),
                 str(block_bin or "")],
                [None, None, None, None, str(mode), str(block_bin or "")],
            ]
            cur, level = self._best(self.speed_curve_fine, levels, 19,
                                    self.n_min)
            n = float(cur[0]) if cur else 0.0
            if n > 0:
                out = {}
                cum = 0.0
                for k in range(1, int(max_t) + 1):
                    cum += float(cur[k]) / n
                    out[int(k)] = cum
                return out, level, "majsoul_fine"
        # M26: the same curve at the develop split's acceptance bin, pooled
        # over ``block_bin``.  Served only with support; the coarse cell is the
        # backoff, so a thin bin never rewrites the reach level.
        # M27: ``fine_split`` lets the caller ask for this arm explicitly --
        # ``BELIEF_REACH_FINE=auto`` uses it only where the DP already steps the
        # fine develop cell (``uke_n``) and the cell is supported.
        if ((EV_REACH_FINE or bool(fine_split)) and self.speed_curve_fine_split
                and uke_n is not None):
            uf = _develop_ukeire_bin(shanten, uke_n,
                                     getattr(self, "develop_split", "off"))
            if uf:
                levels = [
                    [int(shanten), str(uf), str(tb), str(threat), str(mode)],
                    [int(shanten), str(uf), str(tb), None, str(mode)],
                    [int(shanten), str(uf), None, None, str(mode)],
                    [int(shanten), None, None, None, str(mode)],
                    [None, None, None, None, str(mode)],
                    [None, None, None, None, None],
                ]
                cur, level = self._best(self.speed_curve_fine_split, levels,
                                        19, self.n_min)
                n = float(cur[0]) if cur else 0.0
                if n >= self.n_min:
                    out = {}
                    cum = 0.0
                    for k in range(1, int(max_t) + 1):
                        cum += float(cur[k]) / n
                        out[int(k)] = cum
                    return out, level, "majsoul_fine_split"
        if not self.tenpai_curve_tbl:
            return None, None, "none"
        levels = [[int(shanten), str(ukeire), str(tb), str(threat), str(mode)],
                  [int(shanten), str(ukeire), None, None, str(mode)],
                  [int(shanten), None, None, None, str(mode)],
                  [None, None, None, None, str(mode)]]
        cur, level = self._best(self.tenpai_curve_tbl, levels, 19, self.n_min)
        n = float(cur[0]) if cur else 0.0
        if n <= 0:
            return None, None, "none"
        out = {}
        cum = 0.0
        for k in range(1, int(max_t) + 1):
            cum += float(cur[k]) / n
            out[int(k)] = cum
        return out, level, "majsoul"

    @lru_cache(maxsize=None)
    def tenpai_curve(self, shanten: int, ukeire: str, tb: str, threat: str,
                     mode: str, *, max_t: int = 12,
                     turn0: int | None = None,
                     ukeire_fine: str | None = None,
                     block_bin: str | None = None,
                     yaku_need: str | None = None,
                     uke_n: int | None = None,
                     consistent: bool = False,
                     fine_split: bool | None = None) -> dict:
        """P(reach tenpai by k) -- the measured curve when the scan has one.

        The M8.4 reach cap used a single measured horizon against the DP's
        development chain.  The scan now measures the whole curve keyed by
        ``shanten|ukeire|turn_bin|threat|mode`` (``c_k`` = first reached at the
        k-th later own discard), so this returns the measured cumulative share
        per k, the chain's value, and the per-k scale factor the DP applies to
        its development mass (``min(1, measured/chain)``).

        M16 P3 adds two derived quantities:

        * ``_meta["inc_scale"]`` -- the **per-step** ratio
          ``(m_k - m_{k-1}) / (c_k - c_{k-1})``.  DP step ``k = t - turn``
          produces the k+1-th first-reach, so step ``k`` must apply
          ``inc_scale[k+1]``; the cumulative ``scale`` is off by one step and
          saturates at 1.0 whenever the measured curve is ahead.
        * ``yaku_need`` is accepted (and ignored) so the fine-table call site
          can pass its keyword set unchanged; before this, ``**fine_kw`` raised
          and the whole per-k curve was silently dropped on ``--fine``.
        """
        chain = self.tenpai_horizon(shanten, ukeire, tb, threat, mode,
                                    max_t=max_t, turn0=turn0,
                                    ukeire_fine=ukeire_fine,
                                    block_bin=block_bin, uke_n=uke_n,
                                    consistent=consistent)
        anchor_level = None
        anchor_mode = bool(EV_REACH_FINE_ANCHOR and not EV_REACH_FINE_AUTO)
        anchor_applies = bool(
            anchor_mode and fine_split
            and int(shanten) >= int(EV_REACH_FINE_ANCHOR_MIN_SH))
        if anchor_applies:
            # M28(b): the fine curve supplies the *shape* of the reach, the
            # coarse curve supplies the *level*.  Rescaling the fine cumulative
            # curve to the coarse final point keeps the calibrated level while
            # preserving the 19-vs-57-ukeire ordering the coarse ``9+`` cell
            # flattened (E3: ``2s`` implied 0.43 vs ``N`` implied 0.79, both
            # capped to the same 0.375).
            fine, level_f, _src_f = self._measured_curve(
                shanten, ukeire, tb, threat, mode,
                max_t, ukeire_fine=ukeire_fine,
                block_bin=block_bin, uke_n=uke_n, fine_split=True)
            coarse, level_c, src_c = self._measured_curve(
                shanten, ukeire, tb, threat, mode,
                max_t, ukeire_fine=ukeire_fine,
                block_bin=block_bin, uke_n=uke_n, fine_split=False)
            if fine and coarse:
                k_end = max(fine)
                f_end = float(fine.get(k_end, 0.0) or 0.0)
                c_end = float(coarse.get(k_end, 0.0) or 0.0)
                if f_end > 1e-9:
                    meas = {int(k): float(min(1.0, max(0.0,
                                                         c_end * float(v) / f_end)))
                            for k, v in fine.items()}
                    level = level_f or level_c
                    meas_src = "majsoul_fine_split_anchored"
                    anchor_level = c_end
                else:                       # pragma: no cover - defensive
                    meas, level, meas_src = coarse, level_c, src_c
            else:                           # pragma: no cover - defensive
                meas, level, meas_src = coarse, level_c, src_c
        else:
            meas, level, meas_src = self._measured_curve(
                shanten, ukeire, tb, threat, mode,
                max_t, ukeire_fine=ukeire_fine,
                block_bin=block_bin, uke_n=uke_n,
                # An anchor request outside its shanten scope must fall back
                # to the *coarse* curve, not to the fine-curve arm.
                fine_split=(fine_split if not anchor_mode else False))
        out: dict = {}
        scale: dict = {}
        inc: dict = {}
        prev_served = prev_c = 0.0
        for k in sorted(chain):
            c = float(chain.get(k, 0.0) or 0.0)
            m = None if meas is None else meas.get(int(k))
            served = c if m is None else float(m)
            # the measured share is the served answer, including where the
            # chain cannot produce mass yet (a 2-shanten hand reaching tenpai
            # after one discard is measurable but not chain-reachable)
            out[int(k)] = served
            scale[int(k)] = (float(min(1.0, max(0.05, served / c)))
                             if c > 1e-9 else 1.0)
            ds, dc = served - prev_served, c - prev_c
            inc[int(k)] = (float(min(2.0, max(0.05, ds / dc)))
                           if dc > 1e-9 else 1.0)
            prev_served, prev_c = served, c
        out["_meta"] = {"measured": meas is not None, "level": level,
                        "scale": scale, "inc_scale": inc,
                        "chain": {int(k): float(v)
                                  for k, v in chain.items()},
                        "source": "majsoul" if meas is not None else "chain",
                        # M26: which transition the ratios were computed on
                        # and which measured table was the target.  A split
                        # cell whose fine curve has no support reports
                        # ``majsoul`` (the coarse backoff).
                        "consistent": bool(consistent),
                        "measured_source": str(meas_src or "none"),
                        "anchored": bool(anchor_level is not None),
                        "anchor_level": (None if anchor_level is None
                                         else float(anchor_level)),
                        "measured_fine": str(meas_src or "").startswith(
                            "majsoul_fine")}
        if self.reach_inc:
            # M16 P3c: the pooled/PAVA refit table (``belief.reach_refit``).
            # Reported next to the cell-local ``inc_scale`` so an arm can
            # choose between them without recomputing anything.
            ref = reach_inc_from_table(self.reach_inc, shanten, max_t)
            if ref:
                out["_meta"]["inc_refit"] = {
                    int(k): float(ref.get(int(k), 1.0))
                    for k in sorted(chain)}
                out["_meta"]["refit"] = {
                    "source": "reach_inc_refit",
                    "meta": dict(self.reach_inc.get("meta") or {}),
                }
        return out

    @lru_cache(maxsize=None)
    def deal_now_calibration(self, n_riichi: int, n_open: int) -> dict:
        """Measured realised-vs-product ratio for a threat bin (M8.5, diagnostic).

        From ``deal_now_joint``: for every state with that many visible threats
        the scan records whether somebody ronned the actual discard, the
        unweighted independence product over the threats present, and the same
        product weighted by the *structural* tenpai labels.  ``factor`` is the
        measured realised over the tenpai-weighted product.

        It is **not applied** to ``p_any``: the scan that produced it was scored
        with the model that shipped *before* the M8.5 values, so part of the
        ratio is that model's own bias rather than the product's dependence.
        The number is reported as evidence for the next re-scan, which will use
        the deployed model and make the factor deployable.
        """
        key = f"{int(n_riichi)}|{int(n_open)}"
        cur = self.deal_now_joint.get(key)
        if not cur or int(cur[0]) <= 0:
            return {"available": False, "factor": 1.0, "n": 0, "applied": False}
        n = float(cur[0])
        real = float(cur[1]) / n
        prod = float(cur[2]) / 1000.0 / n
        wprod = float(cur[3]) / 1000.0 / n
        return {"available": True, "n": int(n), "realised": real,
                "product": prod, "product_tenpai": wprod,
                "factor": (float(real / wprod) if wprod > 0 else 1.0),
                "applied": False,
                "scored_by": (self.meta or {}).get("hazard_model"),
                "note": "measured realised / tenpai-weighted product; a "
                        "diagnostic, not applied (the scan was scored with the "
                        "pre-M8.5 model)"}


    @lru_cache(maxsize=None)
    @lru_cache(maxsize=None)
    def tenpai_reach(self, shanten: int, ukeire: str, tb: str) -> dict:
        """Measured P(reach tenpai at any later own discard) for a state.

        The calibration scan records, for every non-tenpai actor state, whether the hand
        reached tenpai later in the round (``tenpai_time``, keyed by
        ``shanten|ukeire_bin|turn_bin``).  That is the measured answer to "can
        we even get there?" -- the DP's own chain of development hazards is
        *not* (it over-predicted early-game reach by up to 6.2 pp on the test
        split, the failing ``tenpai_by_turn_4`` gate).  Used once per decision as
        a level correction on the development mass (see ``ev_discard``).
        """
        levels = [[int(shanten), str(ukeire), str(tb)],
                  [int(shanten), str(ukeire), None],
                  [int(shanten), None, None],
                  [None, None, None]]
        cur, level = self._best(self.tenpai_time, levels, 3, self.n_min)
        n = float(cur[0]) if cur else 0.0
        if n <= 0:
            return {"available": False, "p": None, "n": 0, "level": None}
        return {"available": True, "p": float(cur[1]) / n, "n": int(n),
                "level": level, "source": "majsoul",
                "note": "measured share of states that reached tenpai later"}

    @lru_cache(maxsize=None)
    def threat_next(self, tb: str, threat: str) -> float:
        key = f"{tb}|{threat}"
        if key in self._threat_ix:
            return float(self._threat_ix[key])
        if threat == "1riichi":
            return float(classical.chase_rate())
        if threat in ("2+riichi",):
            return 0.0
        return 0.0

    @lru_cache(maxsize=None)
    def other_tsumo_share(self, own_dealer=None, dealer_threat=None,
                          n_threats=None) -> float:
        """Share of ``other_win`` events that are a tsumo (we pay).

        The stored tables count a sighting **per post-discard state**, and a
        tsumo terminal is sighted by three seats where a ron terminal is
        sighted by two, so the raw ratio over-weights the tsumo leg (0.4966
        served against a measured 0.396 round-level share).  ``BELIEF_OTHER_SPLIT``
        selects the served estimate -- see :data:`OTHER_SPLIT_MODE`;
        ``incidence`` is the shipped default and ``legacy`` is the pre-M31
        control.
        """
        mode = OTHER_SPLIT_MODE
        if mode == "round" and self.other_round_split:
            cur = self._round_split_row(own_dealer, dealer_threat, n_threats)
            if cur is not None and float(cur[0]) > 0:
                return float(cur[1]) / float(cur[0])
            mode = "incidence"                 # no round support -> exact fallback
        if self.other_win_split:
            best = None
            for key, cur in self.other_win_split.items():
                p = str(key).split("|")
                if len(p) != 3:
                    continue
                if own_dealer is not None and p[0] != str(int(bool(own_dealer))):
                    continue
                if dealer_threat is not None \
                        and p[1] != str(int(bool(dealer_threat))):
                    continue
                if n_threats is not None and p[2] != str(int(n_threats)):
                    continue
                n = int(cur[0]) if len(cur) else 0
                if n <= 0:
                    continue
                if best is None or n > best[0]:
                    best = (n, float(cur[1]) / n)
            if best is not None:
                if mode == "legacy":
                    return best[1]              # byte-identical pre-M31 path
                return other_split_share(
                    best[0] * best[1], best[0] * (1.0 - best[1]), mode=mode)
        cur = self._pooled(self.develop_t, 5, 11)
        ot, orr = float(cur[7]), float(cur[8])
        if ot + orr > 0:
            return other_split_share(ot, orr, mode=mode)
        cur = self._pooled(self.tenpai_cycle, 5, 9)
        ot, orr = float(cur[4]), float(cur[5])
        return other_split_share(ot, orr, mode=mode)

    def _round_split_row(self, own_dealer=None, dealer_threat=None,
                         n_threats=None):
        """Finest supported ``other_round_split`` row (``[n, n_tsumo]``)."""
        tbl = self.other_round_split or {}
        if not tbl:
            return None
        cands = []
        if (own_dealer is not None and dealer_threat is not None
                and n_threats is not None):
            cands.append(f"{int(bool(own_dealer))}|{int(bool(dealer_threat))}|"
                         f"{int(n_threats)}")
        if own_dealer is not None and dealer_threat is not None:
            cands.append(f"{int(bool(own_dealer))}|{int(bool(dealer_threat))}|*")
        if own_dealer is not None:
            cands.append(f"{int(bool(own_dealer))}|*|*")
        cands.append("all")
        for key in cands:
            cur = tbl.get(key)
            if isinstance(cur, (list, tuple)) and len(cur) >= 2 \
                    and float(cur[0]) > 0:
                return cur
        return None


def _value_detail(ron: dict, tsu: dict, honba: int, pot: int,
                  p_ippatsu: float = 0.0) -> dict:
    """Compact exact-value drill-down for the report panel (M8.2).

    Pure restructuring of :func:`belief.ownvalue.own_hand_value` output: the
    per-completion exact payment pmfs, their availability-weighted mixture
    (labelled "if the hand wins now") and the per-wait rows.  No new model is
    involved; the payments are the rules engine's.
    """
    def _side(r):
        agg = (r or {}).get("aggregate") or {}
        return {"available": bool((r or {}).get("any_legal")),
                "mean": agg.get("mean"), "band": agg.get("band"),
                "p_mangan_plus": agg.get("p_mangan_plus"),
                "expected_han": agg.get("expected_han"),
                "pays": agg.get("pays"), "pmf": agg.get("pmf")}

    waits = []
    for row in ((ron or {}).get("per_tile") or []):
        waits.append({
            "tile": int(row["tile"]), "legal": bool(row.get("legal")),
            "dead": bool(row.get("dead")),
            "han": row.get("han"), "fu": row.get("fu"),
            "value": row.get("mean"), "p_mangan_plus": row.get("p_mangan_plus"),
            "weight_model": row.get("weight_model"),
            "weight_unseen": row.get("weight_unseen"),
            "ura_mean": row.get("ura_mean"), "red_prob": row.get("red_prob"),
            "p_ippatsu": row.get("p_ippatsu", 0.0),
            "yaku": row.get("yaku"), "components": row.get("components"),
            "pays": row.get("pays"), "pmf": row.get("pmf"),
        })
    waits.sort(key=lambda w: -(float(w.get("weight_model") or 0.0)))
    return {"ron": _side(ron), "tsumo": _side(tsu), "waits": waits,
            "honba": int(honba), "pot": int(pot),
            "p_ippatsu": float(p_ippatsu or 0.0),
            "n_ura": int((ron or {}).get("n_ura") or 0),
            "riichi": bool((ron or {}).get("riichi")),
            "closed": bool((ron or {}).get("closed")),
            "note": "the ron/tsumo means are the confirmed hand value; honba "
                    "and the pot are added separately to the win payment.  "
                    "Ippatsu enters as P(ippatsu | win) (never a certainty); "
                    "ura is a distribution too -- only the yaku/dora/aka part "
                    "is confirmed."}


def immediate_deal_rate(model: HazardModel, snap: dict, view: dict,
                        seat: int, tile: int, turn: int, *,
                        include_open: bool = False,
                        p_tenpai=None, ctx: dict | None = None,
                        dora_inds=None, M=None,
                        hold_prob=None) -> dict:
    """P(any opponent rons ``tile`` on this discard), per opponent.

    The measured danger cell ``q(class of tile against that opponent)`` is
    conditioned on the opponent *being tenpai*, so
    the contribution of an opponent that is not certainly tenpai is

        ``p_tenpai[z] * q(class, z)``

    ``p_tenpai`` is the observer-relative 3-vector of the model's tenpai
    probabilities (riichi = 1 by rule).  Passing it prices **every** opponent --
    riichi, called (open) and concealed (dama) -- which is what the review panel
    shows as "deal now".  Without it the historical convention is kept
    bit-identical: only riichi hands are threats (plus called hands when
    ``include_open=True``, unweighted = as if certainly tenpai).

    The class comes from :mod:`belief.defense`, so a genbutsu tile (the
    opponent's river *or* anything discarded after their riichi) is exactly 0
    for that opponent, and ``rule_zero`` marks the cells that are safe by rule
    rather than merely below resolution.
    """
    from .waits import type_to_136

    o = int(seat)
    k = int(tile)
    if dora_inds is None:
        dora_inds = [type_to_136(x) for x in snap.get("dora_revealed", [])]
    if ctx is None:
        ctx = defense.safety_context(snap, view, dora_inds=dora_inds)
    # M19: ownership gate.  An honour tanki/shanpon needs at least one copy in
    # the opponent's hand; the class table is conditioned on tenpai, not on
    # ownership.  ``hold_prob`` is the projected per-opponent P(>=1 copy).
    hold = hold_prob
    if hold is None and M is not None:
        try:
            hold = _hold_prob(M, view)
        except Exception:                   # pragma: no cover - defensive
            hold = None
    r_k = int((view.get("r34") or [0] * 34)[k])
    honour = k >= 27
    single_copy = bool(hold is not None and honour and r_k == 1)
    weighted = p_tenpai is not None
    thr = defense.threats(snap, o, include_open=bool(include_open) or weighted)
    rows = []
    ps = []
    for th in thr:
        # M21.2: a temporary/riichi-furiten opponent cannot ron this cycle.
        # The public riichi declaration still counts for the diagnostic
        # n_riichi/n_open bins, but it must not contribute to p_any.
        if th.get("furiten"):
            continue
        z = int(th["z"])
        if weighted and not th["riichi"]:
            w = max(0.0, min(1.0, float(p_tenpai[z])))
        else:
            w = 1.0 if (th["riichi"] or include_open) else 0.0
        if w <= 0.0:
            continue
        info = defense._classify(ctx, th["seat"], k)
        cell = model.deal_rate(info["class"], k, turn, dora=info["dora"],
                               regime=defense.threat_regime(snap, th["seat"]),
                               decl=info.get("decl"))
        q_raw = float(cell["p"])
        q_eff = q_raw
        # M19 ownership gate: for an honour, ``q`` is P(ron | tenpai), not
        # P(ron | tenpai, holds >= 1).  Multiplying by the projected hold
        # probability is the missing conditioning; a zero-hold opponent is a
        # hard zero and a single unseen copy is a mutually exclusive
        # allocation (``p_any = sum`` below).  ``q`` in the row is the
        # *effective* rate so ``p = weight * q`` stays the row invariant;
        # ``q_raw`` keeps the measured table value.
        if hold is not None and honour:
            try:
                q_eff = q_raw * float(hold[z, k])
            except (IndexError, TypeError):  # pragma: no cover - defensive
                q_eff = q_raw
        p = w * q_eff
        # a *rule* zero is a certainty (genbutsu, or a 4-visible honour that
        # nobody can hold).  Everything else -- including a 0/n measured cell or
        # an isotonic block fitted at 0 -- is only "below resolution" and must
        # never be presented as "safe now".
        rule_zero = bool(info["hard_safe"] or
                         (info["class"] == "visible4"
                          and info.get("visible4_kind") == "honor"))
        rows.append({"seat": th["seat"], "kind": th["kind"],
                     "regime": defense.threat_regime(snap, th["seat"]),
                     "class": info["class"], "p": p, "q": q_eff,
                     "q_raw": q_raw, "weight": w,
                     "label": (info.get("label") or
                               defense.class_label(info["class"])),
                     "suji_state": info.get("suji_state"),
                     "route_note": info.get("route_note"),
                     "live_routes": info.get("live_routes"),
                     "dead_routes": info.get("dead_routes"),
                     "riichi": bool(th["riichi"]),
                     "hard_safe": bool(info["hard_safe"]),
                     "rule_zero": rule_zero,
                     "n": cell["n"], "source": cell["source"],
                     "genbutsu_kind": info.get("genbutsu_kind"),
                     "visible4_kind": info.get("visible4_kind"),
                     "decl": info.get("decl")})
        ps.append(float(p))
    if single_copy:
        # one unseen copy: at most one opponent can hold it, so the independent
        # per-opponent product double-counts mutually exclusive scenarios.
        p_any = min(1.0, float(sum(ps)))
    else:
        keep = 1.0
        for p in ps:
            keep *= (1.0 - p)
        p_any = 1.0 - keep
    n_riichi = sum(1 for th in thr if th["riichi"])
    n_open = sum(1 for th in thr if th["open"] and not th["riichi"])
    out = {"p_any": float(p_any), "p_any_raw": float(1.0 - p_any),
           "per_opponent": rows,
           "n_threats": len(rows), "weighted": weighted,
           "furiten_opponents": [int(th["seat"]) for th in thr
                                 if th.get("furiten")],
           "ownership_gated": bool(hold is not None and honour),
           "single_copy": bool(single_copy),
           "note": ("single unseen copy: exclusive allocation (sum, not "
                    "product)" if single_copy else
                    "no double-count correction; threats are rare and the "
                    "product is the documented independence approximation")}
    try:
        joint = model.deal_now_calibration(n_riichi, n_open)
        if joint.get("available"):
            out["joint"] = joint
    except AttributeError:                 # pre-M8.5 model
        pass
    return out


def support_flag(per_opponent, *, n_min: int = 50,
                 fade_n: float | None = None,
                 variant: str | None = None) -> dict:
    """M19 support summary for one EV row's immediate cells.

    Genbutsu / rule-zero opponents have ``n=0`` by construction and must not
    make the row look thin: the metric describes the *live* measured cells that
    actually set the deal-in rate.  ``low_support`` uses the EV fade threshold
    (not the global ``n_min``), so a 51-sample cell is honestly flagged even
    though it passes ``n_min``.
    """
    fade = float(EV_DEAL_FADE_N if fade_n is None else fade_n)
    live = [r for r in (per_opponent or [])
            if not r.get("hard_safe") and not r.get("rule_zero")]
    support_n = min([int(r.get("n") or 0) for r in live] or [0])
    cell = min(live, key=lambda r: int(r.get("n") or 0)) if live else None
    return {
        "immediate_n_min": int(support_n),
        "low_support": bool(any(int(r.get("n") or 0) < fade for r in live)),
        "n_min": int(n_min),
        "variant": variant,
        "fade_n": fade,
        "cell_n": int(cell.get("n") or 0) if cell else 0,
        "cell_source": cell.get("source") if cell else None,
        "threat_n": len(live),
    }


def _state_key(phase, shanten, shape, live, ukeire, fold, shared, hard,
               threat, turn):
    return (str(phase), int(shanten), str(shape), str(live), str(ukeire),
            str(fold), str(shared), int(hard), str(threat), int(turn))


def _decrement_dist(dst, state, p, nxt, stay_p, p_arr, next_threat):
    """Add a stay mass, split by the measured threat-arrival hazard."""
    if stay_p <= 0:
        return
    if p_arr > 0 and next_threat != state[8]:
        dst[nxt[:8] + (next_threat, nxt[9])] = \
            dst.get(nxt[:8] + (next_threat, nxt[9]), 0.0) + \
            p * stay_p * p_arr
        dst[nxt] = dst.get(nxt, 0.0) + p * stay_p * (1.0 - p_arr)
    else:
        dst[nxt] = dst.get(nxt, 0.0) + p * stay_p


def _state_deal_loss(snap: dict, seat: int) -> float:
    """Expected ron payment against the **current** threats (book, by regime).

    The DP used a single constant for every deal-in (the population mean,
    ~5,389).  A ron into a riichi hand is worth more than into a dama/called
    one, and honba adds 300 per stick, so the loss is taken from the dearest
    current threat; with no threat the caller falls back to the constant.
    """
    best = 0.0
    honba = _honba(snap)
    for th in defense.threats(snap, seat):
        if not th.get("is_threat"):
            continue
        key = "riichi" if th.get("riichi") else "overall"
        v = classical.yaku_value(key, tsumo=False)
        if v.get("available"):
            best = max(best, float(v.get("value") or 0.0) + 300.0 * honba)
    return float(best)


def ev_discard(snap: dict, view: dict, M, seat: int, tile: int, *, model,
               red: bool = False, mode: str | None = None,
               policy: str = "push", loss: float | None = None,
               opp_tsumo_loss: float | None = None, honba: int | None = None,
               pot: int | None = None, horizon: int = 18,
               assume_riichi: bool | None = None,
               dora_indicators=None, p_tenpai=None,
               value_delta: float | None = None,
               structure: dict | None = None,
               post: dict | None = None, post_view: dict | None = None,
               ctx: dict | None = None,
               immediate: dict | None = None,
               hand_value: dict | None = None,
               value_level_delta: float | None = None,
               value_level_meta: dict | None = None,
               ev_value_class: bool | None = None,
               reach_mode: str | None = None,
               call_mix: bool | None = None,
               live_acceptance: bool | None = None,
               live_wait_bin: bool | None = None,
               fine_tables: bool = False,
               fine_consistent: bool | None = None,
               fine_bins: bool | None = None,
               ukeire_fine: str | None = None,
               block_bin: str | None = None,
               yaku_need: str | None = None,
               dev_split_ok: bool = True) -> dict:
    """Round-points EV of discarding ``tile`` (push or fold policy).

    ``policy="push"`` values the candidate discard and its wait/development
    continuation; ``policy="fold"`` values the safe-tile fold branch (the
    caller should pass the safest tile).  ``mode`` is ``"dama"``,
    ``"riichi"`` or ``None`` (derive from the snapshot); a new riichi
    declaration pays the 1000-point stick and adds the ura branch through
    :mod:`belief.ownvalue`.

    ``p_tenpai`` (observer-relative 3-vector) makes the *first-cycle* deal-in
    price every opponent -- riichi, called and concealed -- as
    ``p_tenpai[z] * q(class)``, the same basis as the rest of the DP (whose
    wait/development tables are already threat-bin conditioned) and as the
    safety score.  ``None`` keeps the historical riichi-only convention.

    ``value_delta`` (round points) is added to the win payments when the hand is
    **not** tenpai: the ``win_value`` table is a population average that cannot
    see this hand's dora / aka / yaku archetype, so ``evaluate_discards`` passes
    the zero-mean projection difference of
    :func:`belief.handvalue.value_potential` (zero-mean across the candidate set
    keeps the calibrated EV level).  A tenpai hand keeps its exact, already
    dora-aware ownvalue, and a noten fold gives the value up, so neither is
    adjusted.

    ``ev_value_class`` selects the *payoff* of a future win.  ``None`` uses the
    module default (:data:`EV_USES_VALUE_CLASS`, ``False``): the measured
    dora/aka level plus the hand's yaku-plan delta.  ``True`` restores the
    M8.6 Phase B behaviour (the measured value-class cell) for the A/B
    measurement only -- the class is an average over other hands, not this
    hand's plan.

    ``policy="fold"`` is a **real fold** for a non-riichi hand: no shanten
    development (a hand that keeps discarding safe tiles does not improve), no
    win legs unless the hand is already tenpai (a tenpai hand still rons a
    winning tile), and the terminal rates from the measured ``fold_policy``
    table (``fold_bin | threat | shared | hard_safe``) instead of the push
    hazards.  A hand that has **declared riichi** cannot fold -- its wait is
    frozen and it keeps winning passively -- so there ``policy="fold"`` is the
    push line with the safest tile, which is exactly the choice being compared.
    """
    from .waits import type_to_136

    seat, tile = int(seat), int(tile)
    policy = str(policy)
    if mode is None:
        mode = _mode_of(snap, seat)
    if mode == "dama":
        mode = "closed" if not (snap.get("melds") or [[]] * 4)[seat] else "open"
    closed_pre = not (snap.get("melds") or [[]] * 4)[seat]
    if mode == "riichi" and not closed_pre:
        mode = "open"
    riichi_now = bool((snap.get("riichi_accepted") or [False] * 4)[seat]
                      or (snap.get("riichi_declared") or [False] * 4)[seat])
    if assume_riichi is None:
        assume_riichi = bool(mode == "riichi" and not riichi_now)
    riichi_action = bool(assume_riichi and closed_pre and not riichi_now)
    stick_cost = 1000.0 if riichi_action else 0.0
    # a declared riichi hand cannot stop winning (its wait is frozen), so it has
    # no fold branch of its own: "fold" there is the push line with the safest
    # tile.  Every other hand gets the real fold semantics below.
    fold_mode = bool(policy == "fold" and not riichi_now)

    post = (post if post is not None
            else ownvalue.post_discard_snapshot(snap, seat, tile, red=red))
    post_view = (post_view if post_view is not None
                 else public_view(post, seat))
    v = effective_hand(post, seat)
    closed = not is_open_hand(post, seat)
    if structure is not None and int(v.sum()) == 13:
        # ``discard_options`` already ran the exact shanten/wait enumeration
        # for this candidate; reusing it is what removed the duplicate
        # ``waits_of_hand`` cost (the largest EV hotspot after the v2 tables).
        info = structure
    elif int(v.sum()) == 13:
        # ``waits.structural_waits`` does **not** report the shanten-improving
        # tiles, so ``ukeire`` used to fall through as 0 for every non-tenpai
        # hand and the DP always looked up the "0" ukeire bin -- while the scan
        # tables were aggregated with the *real* bin (the scan uses
        # ownhand's version).  That is a train/serve mismatch on the state
        # dimension that drives early-game development; use the same function
        # the tables were built from.
        info = ownhand.waits_of_hand(
            v, not (post.get("melds") or [[]] * 4)[seat],
            r34=post_view["r34"])
    else:                                   # pragma: no cover - 14/15-tile state
        info = structural_waits(post, seat)
    tenpai = bool(info.get("tenpai"))
    waits = [int(k) for k in (info.get("waits") or [])]
    improving = [int(k) for k in (info.get("improving") or [])]
    shanten = info.get("shanten")
    # The DP freezes this wait for the whole tenpai episode (the state's
    # ``shape`` never changes, only the live-copy bin), so a rule fact that
    # blocks the win *now* blocks it for every cycle of the episode.  A noten
    # hand is different: it will change shape before reaching tenpai, so its
    # future win legs stay population-priced.
    started_tenpai = bool(tenpai)
    # Permanent furiten is a hand-level rule: one wait tile in our own river
    # blocks ron on *every* wait (``ownhand.ron_blocked``).  ``structure``
    # already carries the list (computed with the discard folded in); the
    # fallback derives it from the post-discard snapshot for direct callers.
    if structure is not None:
        furiten_hand = bool(structure.get("furiten"))
    else:
        try:
            furiten_hand = bool(ownhand.ron_blocked(post, seat, waits))
        except Exception:                   # pragma: no cover - defensive
            furiten_hand = False
    # furiten blocks ron only when the hand has waits; a noten hand's
    # ``improving`` tiles are not a wait set (the structure list is reused for
    # them), and a noten hand is not gated anyway.
    furiten_hand = bool(furiten_hand) and bool(tenpai)
    # M21.3: actor-side temporary / riichi furiten.  The opponent side of the
    # danger layer already used these flags (M21.2); the own-hand value did
    # not, so a player who had passed a ron was still priced a legal ron.
    # Temporary furiten gates the current completion; riichi furiten is a
    # permanent round state.  Tsumo remains legal under both.
    furiten_temp = bool((snap.get("furiten_temp") or [False] * 4)[seat])
    riichi_furiten = bool((snap.get("riichi_furiten") or [False] * 4)[seat])
    if structure is not None:
        shapes = dict(info.get("shapes") or {})
    else:
        shapes = (ownhand.wait_shapes(v, waits, snap=post, seat=seat)
                  if tenpai and waits else {})
    shape_set = ("+".join(sorted(set(str(x) for x in shapes.values())))
                 if shapes else "unknown")
    ukeire = (int(info["ukeire_unseen"])
              if info.get("ukeire_unseen") is not None
              else int(sum(int(post_view["r34"][k])
                           for k in (waits if tenpai else improving))))
    live_unseen = ukeire if tenpai else 0
    live_bin = _live_bin(live_unseen)
    # M17: an honour tanki wait's visibility is a *public* count of copies
    # outside our hand.  Only a single-tile honour wait can use the book's
    # honour-tanki prior; a mixed wait keeps the legacy pooled cell.
    wait_honor = None
    wait_vis = None
    if tenpai and len(waits) == 1 and int(waits[0]) >= 27:
        w0 = int(waits[0])
        wait_honor = True
        wait_vis = max(0, min(3, 4 - int(post_view["r34"][w0]) - int(v[w0])))
    ukeire_bin = _ukeire_bin(ukeire)
    # M18: the exact acceptance set (waits when tenpai, improving tiles when
    # noten) priced under the normal unseen pool and under the belief's
    # hidden-wall composition.  ``p_advance`` is the one-draw statistic; the
    # live ratio is the composition correction to the measured develop cell.
    acc = live_acceptance_stats(post_view, M,
                                waits if tenpai else improving, snap=post)
    live_accept = (EV_LIVE_ACCEPTANCE if live_acceptance is None
                   else bool(live_acceptance))
    live_wbin = (EV_LIVE_WAIT_BIN if live_wait_bin is None
                 else bool(live_wait_bin))
    live_bin_unseen = live_bin
    live_bin_source = "unseen"
    if tenpai and live_wbin and acc.get("wall") is not None:
        live_bin = _live_bin(round(float(acc["wall"])))
        live_bin_source = "live_wall"
    live_ratio = (min(4.0, max(0.25, float(acc["ratio"])))
                  if acc.get("ratio") is not None else None)
    use_consistent = (EV_DEVELOP_CONSISTENT if fine_consistent is None
                      else bool(fine_consistent))
    use_bins = (EV_FINE_BINS if fine_bins is None else bool(fine_bins))
    fine_kw = ({"ukeire_fine": (ukeire_fine if use_bins else None),
                "block_bin": (block_bin if use_bins else None),
                "yaku_need": (yaku_need if use_bins else None)}
               if fine_tables else {})
    # M25: the exact acceptance count selects the fine develop cell.  It is
    # deliberately *not* combined with the M21.4 fine overlay (``fine_tables``)
    # so an A/B isolates the ukeire split from the block/yaku cells.
    # M26: the split is scoped to genuinely **noten** decisions.  For a hand
    # that is already tenpai the break-tenpai alternative is a different
    # question, and the coarse cell is the calibrated comparator (``c2f``);
    # ``evaluate_discards`` passes the decision-level flag.
    dev_split = str(getattr(model, "develop_split", "off") or "off").lower()
    dev_on = (not fine_tables and dev_split not in ("", "off", "0", "none")
              and bool(getattr(model, "develop_fine", None))
              and ukeire is not None and bool(dev_split_ok))
    dev_kw = ({"uke_n": int(ukeire)} if dev_on else {})
    # M26: the reach ratios must be computed on the transition the DP steps
    # with (``_dev``).  With the shipped path (raw develop, no fine tables)
    # this is False, so ``off`` is byte-identical.
    reach_consistent = bool(use_consistent and (fine_tables or dev_on))

    def _dev(sh, uke, tb_t, th, md):
        if use_consistent and (fine_tables or dev_on):
            return model.develop_consistent(sh, uke, tb_t, th, md,
                                            **fine_kw, **dev_kw)
        return model.develop(sh, uke, tb_t, th, md, **fine_kw, **dev_kw)
    turn = len((post.get("rivers") or [[]] * 4)[seat])
    thr = defense.threats(post, seat)
    n_riichi = sum(1 for x in thr if x["riichi"])
    n_open = sum(1 for x in thr if x["open"])
    threat = _threat_bin(n_riichi, n_open)
    meta_row = post.get("round_meta") or [0] * 8
    oya_seat = int(meta_row[3]) if len(meta_row) > 3 else 0
    # public "vs dealer" axis used by the book's betaori rows
    dealer_threat = int(any(
        int(x.get("seat", -1)) == oya_seat and bool(x.get("is_threat"))
        for x in thr))
    dora_inds = ([type_to_136(t) for t in post.get("dora_revealed", [])]
                 if dora_indicators is None else dora_indicators)
    if ctx is None:
        ctx = defense.safety_context(post, post_view, dora_inds=dora_inds)
    inv = defense.safety_inventory(post, post_view, seat, v,
                                   include_open=False, ctx=ctx,
                                   dora_inds=dora_inds)
    fold_bin = _fold_bin(inv["fold_capacity"])
    shared = _shared_bin(inv["shared_genbutsu"])
    if immediate is None:
        imm = immediate_deal_rate(model, post, post_view, seat, tile, turn,
                                  p_tenpai=p_tenpai, ctx=ctx,
                                  dora_inds=dora_inds, M=M)
    else:
        # ``ev_wait`` (a 13-tile pass state) has no discard, so the caller
        # supplies an explicit zero-risk block instead of pricing a tile.
        imm = dict(immediate)
    # hard safe for a fold *policy* means safe against every opponent that is
    # *certainly* tenpai (riichi), not merely one of them.  The dama-weighted
    # rows never make a tile "hard safe" -- their whole point is uncertainty.
    certain = [r for r in imm["per_opponent"] if r.get("riichi")]
    hard = int(all(r["hard_safe"] for r in certain)) if certain else 0
    # what this hand is worth if it completes (dora / aka / yaku archetype).
    # A projection, not a measurement -- see belief/handvalue.py
    if hand_value is None:
        hand_value = handvalue.value_potential(
            post, post_view, seat, shanten=shanten, mode=mode,
            dora_inds=dora_inds,
            value_calibration=getattr(model, "value_cal", None))
    v_delta = float(value_delta or 0.0)
    # Payoff of a future win: the measured dora/aka level plus this hand's yaku
    # plan.  The measured value-class cell is an average over *other* hands and
    # is served only when explicitly requested (the A/B).
    use_value_class = (EV_USES_VALUE_CLASS if ev_value_class is None
                       else bool(ev_value_class))
    use_realistic = bool(EV_USES_REALISTIC_CLASS) and not use_value_class
    win_value_class = (hand_value.get("realistic_class") if use_realistic
                       else hand_value.get("value_class")
                       if use_value_class else None)

    honba = _honba(snap) if honba is None else int(honba)
    pot0 = _pot(snap) if pot is None else int(pot)
    dealer = _dealer(snap, seat)
    # ``pot0`` is a **stick count** (the round's kyoutaku); a new declaration
    # adds the one stick we place, so the increment is +1, not +1000.  The
    # 1000-point conversion happens once, below (``1000.0 * eff_pot``).
    eff_pot = pot0 + (1 if riichi_action else 0)
    loss_meta = {"source": "book"}
    loss_auto = loss is None
    if loss is None:
        loss = None
        # M8.5: the measured cost of a deal-in (by the winner's regime and the
        # number of visible threats) replaces the tile-blind book constant
        if getattr(model, "deal_loss", None):
            try:
                regime_loss = ("riichi" if n_riichi else
                               "open" if n_open else "closed")
                cell = model.deal_loss_rate(None, turn_bin(turn), regime_loss,
                                            n_riichi + n_open, honba=honba)
                if cell.get("cost"):
                    loss = float(cell["cost"])
                    loss_meta = cell
            except Exception:
                loss = None
        if loss is None:
            loss = _state_deal_loss(snap, seat) or (
                abs(model.mean_payment("deal_in")) or 5000.0)
            loss_meta = {"source": "book" if loss else "global"}
    loss = float(loss)
    if loss_auto and dealer_threat:
        # The book's "vs dealer" betaori row is dearer because a dealer ron is
        # ~1.4-1.5x a non-dealer ron.  The measured ratio replaces the book
        # constant when the scan has the winner-dealer cells.
        try:
            ratio = float(model.dealer_loss_ratio())
        except Exception:
            ratio = 1.5
        loss *= ratio
        loss_meta = dict(loss_meta or {})
        loss_meta.update({"dealer_ratio": ratio, "dealer_threat": True})
    if opp_tsumo_loss is None:
        n_thr = n_riichi + n_open
        base = abs(model.mean_payment("other_tsumo")) or 1500.0
        if hasattr(model, "payment_mean"):
            l_d = abs(model.payment_mean("other_tsumo", own_dealer=dealer,
                                         winner_dealer=True))
            l_n = abs(model.payment_mean("other_tsumo", own_dealer=dealer,
                                         winner_dealer=False))
            p_wd = model.other_tsumo_dealer_share(
                dealer, bool(dealer_threat), n_thr)
            if l_d and l_n:
                opp_tsumo_loss = p_wd * l_d + (1.0 - p_wd) * l_n
            else:
                opp_tsumo_loss = base
        else:                            # pragma: no cover - legacy model
            opp_tsumo_loss = base
        # an opponent tsumo costs 100/honba (200 if we are the dealer); the
        # recorded mean embeds the fit's mean honba.  Only correct it when the
        # round has honba or the model actually has the dealer cells; a legacy
        # model at honba 0 stays byte-identical.
        if int(honba) != 0 or getattr(model, "payments_dealer", None):
            mean_h = float(getattr(model, "mean_honba", 0.0) or 0.0)
            opp_tsumo_loss += (200.0 if dealer else 100.0) * (honba - mean_h)
    opp_tsumo_loss = float(opp_tsumo_loss)

    # exact value of the current hand (only for a push/tenpai decision)
    can_ron = can_tsumo = False
    gate_ron = gate_tsumo = False
    win_ron_pay = win_tsumo_pay = None
    value_meta = {}
    value_detail = None
    if tenpai and policy in ("push", "fold"):
        # ippatsu is never a certainty: only a *new* declaration can still win
        # inside the window, and even then it is P(ippatsu | win) from the
        # prior table.  A live event flag means the window is open for the
        # current action, while the valued win is a future draw/discard.
        p_ip = (classical.ippatsu_share(mode, shape_set, turn)
                if riichi_action else 0.0)
        ron = ownvalue.own_hand_value(
            post, post_view, M, seat, is_tsumo=False,
            assume_riichi=riichi_action, dora_indicators=dora_inds,
            ippatsu_prob=p_ip, furiten=furiten_hand,
            furiten_temp=furiten_temp, riichi_furiten=riichi_furiten)
        tsu = ownvalue.own_hand_value(
            post, post_view, M, seat, is_tsumo=True,
            assume_riichi=riichi_action, dora_indicators=dora_inds,
            ippatsu_prob=p_ip, furiten=furiten_hand,
            furiten_temp=furiten_temp, riichi_furiten=riichi_furiten)
        can_ron = bool(ron.get("any_legal"))
        can_tsumo = bool(tsu.get("any_legal"))
        # The DP freezes this wait for the whole episode, so a leg that is
        # illegal *now* is illegal in every later cycle too: a no-yaku or
        # furiten wait cannot ron, and an open no-yaku hand cannot tsumo.
        # (A noten hand is not gated -- its future tenpai can be a different,
        # possibly yaku-bearing hand, priced from the population tables.)
        gate_ron = bool(started_tenpai and not can_ron)
        gate_tsumo = bool(started_tenpai and not can_tsumo)
        if can_ron and ron.get("aggregate", {}).get("mean") is not None:
            win_ron_pay = (float(ron["aggregate"]["mean"])
                           + 300.0 * honba + 1000.0 * eff_pot)
        if can_tsumo and tsu.get("aggregate", {}).get("mean") is not None:
            win_tsumo_pay = (float(tsu["aggregate"]["mean"])
                             + 300.0 * honba + 1000.0 * eff_pot)
        value_meta = {"source": "exact_ownvalue", "ron": win_ron_pay,
                      "tsumo": win_tsumo_pay, "p_ippatsu": float(p_ip),
                      "furiten": bool(furiten_hand),
                      "ron_gated": bool(gate_ron),
                      "tsumo_gated": bool(gate_tsumo),
                      "ev_value_class": bool(use_value_class)}
        value_detail = _value_detail(ron, tsu, honba, eff_pot, p_ip)
    elif policy == "push":
        r, t, vm = model.win_payment(
            shanten if shanten is not None else 4, ukeire_bin, turn,
            mode, dealer, dora_class=hand_value.get("dora_class"),
            honba=honba, pot=eff_pot, value_class=win_value_class)
        win_ron_pay, win_tsumo_pay = r, t
        value_meta = {**dict(vm), "ev_value_class": bool(use_value_class)}
    else:
        win_ron_pay = win_tsumo_pay = 0.0
        value_meta = {"source": "fold",
                      "ev_value_class": bool(use_value_class)}
    if policy == "push" and ((win_ron_pay is None and not gate_ron)
                             or (win_tsumo_pay is None and not gate_tsumo)):
        # The exact engine prices the *current* wait, but the DP books future
        # wins from the measured tenpai cycle, so a leg it cannot price now must
        # not be worth zero: a closed tenpai with no yaku cannot ron today
        # (``can_ron`` False), and booking the DP's 13 % future ron mass at 0
        # points is what made the model break a live tenpai for a safe tile.
        # The fallback is the measured win-value table -- the same population
        # the DP's win rates come from.  It is *not* used for a gated leg: a
        # frozen no-yaku/furiten wait can never collect that payment, so the
        # gate below zeroes it instead.
        t_ron, t_tsu, t_vm = model.win_payment(
            shanten if shanten is not None else 4, ukeire_bin, turn, mode,
            dealer, dora_class=hand_value.get("dora_class"), honba=honba,
            pot=eff_pot, value_class=win_value_class)
        if win_ron_pay is None and not gate_ron:
            win_ron_pay = float(t_ron or 0.0)
            value_meta["ron_fallback"] = "win_value_table"
        if win_tsumo_pay is None and not gate_tsumo:
            win_tsumo_pay = float(t_tsu or 0.0)
            value_meta["tsumo_fallback"] = "win_value_table"
        if not gate_ron and not gate_tsumo:
            value_meta.setdefault("table", dict(t_vm or {}))
    if gate_ron:
        win_ron_pay = 0.0
        value_meta["ron_gated"] = True
        value_meta["ron_gated_reason"] = "no_yaku_or_furiten"
    if gate_tsumo:
        win_tsumo_pay = 0.0
        value_meta["tsumo_gated"] = True
        value_meta["tsumo_gated_reason"] = "no_legal_tsumo"
    # M10.4 Phase C: the frozen wait's legality selects the measured hazard
    # cell for the whole episode.  It is constant here (the DP's state keeps
    # the shape), so it is a local lookup argument, not part of ``_state_key``.
    # A noten hand passes ``None``: its *future* tenpai is a different hand
    # with an unknown legality, and the legacy mode cell is the right prior.
    if started_tenpai and policy in ("push", "fold"):
        tenpai_legality = "ron_ok" if can_ron else "ron_no"
    else:
        tenpai_legality = None
    tenpai_cell = None
    if v_delta and policy == "push" and not tenpai:
        # the win_value table is value-blind, so the candidate's projected dora /
        # aka / archetype difference enters here.  Zero-mean across the
        # candidates (evaluate_discards), so the calibrated level is preserved.
        win_ron_pay = float(win_ron_pay or 0.0) + v_delta
        win_tsumo_pay = float(win_tsumo_pay or 0.0) + v_delta
    if value_level_delta and policy == "push" and not tenpai:
        # M16 P1: the measured value-class level offset.  A decision-level
        # scalar (the caller passes the same value to every candidate for the
        # safe anchors), so it corrects the absolute win level without adding a
        # per-candidate class contrast.  A tenpai hand is priced exactly by
        # ``ownvalue`` and is never adjusted.
        win_ron_pay = float(win_ron_pay or 0.0) + float(value_level_delta)
        win_tsumo_pay = float(win_tsumo_pay or 0.0) + float(value_level_delta)
    if value_level_delta is not None:
        value_meta["value_level"] = {
            "delta": float(value_level_delta or 0.0),
            **dict(value_level_meta or {}),
        }

    phase = "tenpai" if (tenpai and policy in ("push", "fold")) else "noten"
    sh0 = 0 if phase == "tenpai" else max(
        1, int(shanten if shanten is not None else 4))
    shape0 = shape_set if phase == "tenpai" else "unknown"
    live0 = live_bin if phase == "tenpai" else "0"
    state0 = _state_key(phase, sh0, shape0, live0, ukeire_bin, fold_bin,
                        shared, hard, threat, turn)
    dist = {state0: 1.0}
    other_tsumo_share = model.other_tsumo_share(
        dealer, bool(dealer_threat), n_riichi + n_open)
    draw_pay_tenpai = model.draw_payment(True, mode == "riichi", dealer)
    draw_pay_noten = model.draw_payment(False, mode == "riichi", dealer)

    # Measured ceiling on "can we even reach tenpai from here?".  The DP's own
    # chain of development hazards over-predicts early-game reach (the failing
    # tenpai_by_turn_4 gate: 6.2 pp), which is the systematic optimism the field
    # report noticed in noten states.  One-shot level correction on the
    # development mass, applied only when the measured share is *lower*.
    # M16 P3: how the measured reach curve is applied (see ``EV_REACH_MODE``).
    reach_mode = (EV_REACH_MODE if reach_mode is None else str(reach_mode))
    reach = {"measured": None, "implied": None, "scale": 1.0,
             "mode": reach_mode, "applied": {}}
    reach_by_k = {}
    inc_by_k = {}
    inc_refit = {}
    max_t = max(int(horizon), int(turn))
    if phase == "noten" and int(sh0) > 0 and max_t > int(turn):
        meas = model.tenpai_reach(sh0, ukeire_bin, turn_bin(turn))
        try:
            hor = model.tenpai_horizon(sh0, ukeire_bin, turn_bin(turn),
                                       threat, mode,
                                       max_t=max_t - int(turn), turn0=int(turn),
                                       **fine_kw, **dev_kw,
                                       consistent=reach_consistent)
            implied = float(hor.get(max_t - int(turn), 0.0) or 0.0)
        except Exception:                  # pragma: no cover - defensive
            implied = 0.0
        reach.update({"implied": implied})
        if meas.get("available") and implied > 1e-6:
            reach.update({"measured": float(meas["p"]),
                          "scale": float(min(1.0, max(0.05, float(meas["p"])
                                                   / implied)))})
        # M8.5: the measured curve gives a scale **per horizon**, not one
        # number for the whole chain (the shape of the reach is what the
        # tenpai_by_turn gates measure)
        try:
            # M27 Phase 3: ``auto`` keeps the DP's reach target on the same
            # measurement as the transition it steps (the fine develop cell),
            # and the support check inside ``_measured_curve`` backs off to the
            # coarse curve for a thin bin.
            cur = model.tenpai_curve(sh0, ukeire_bin, turn_bin(turn), threat,
                                     mode, max_t=max_t - int(turn),
                                     turn0=int(turn), **fine_kw, **dev_kw,
                                     consistent=reach_consistent,
                                     fine_split=(True if (
                                         (EV_REACH_FINE_AUTO
                                          or EV_REACH_FINE_ANCHOR)
                                         and dev_on) else None))
            meta_c = cur.get("_meta") or {}
            reach_by_k = {int(k): float(v)
                          for k, v in (meta_c.get("scale") or {}).items()}
            inc_by_k = {int(k): float(v)
                        for k, v in (meta_c.get("inc_scale") or {}).items()}
            inc_refit = {int(k): float(v)
                         for k, v in (meta_c.get("inc_refit") or {}).items()}
            reach["source"] = meta_c.get("source", "chain")
            reach["chain_consistent"] = bool(
                meta_c.get("consistent", reach_consistent))
            reach["measured_source"] = meta_c.get("measured_source")
            reach["measured_fine"] = bool(meta_c.get("measured_fine"))
            reach["curve"] = {str(k): float(v)
                              for k, v in cur.items() if isinstance(k, int)}
        except Exception:                  # pragma: no cover - defensive
            reach_by_k = {}
            inc_by_k = {}
            inc_refit = {}
    reach_scale = float(reach["scale"])


    next_tenpai = {"shape_set": "unknown", "live_bin": "1-2",
                   "class": None, "source": "off"}
    if (EV_NEXT_TENPAI and not tenpai and shanten is not None
            and int(shanten) == 1):
        try:
            from .shapes import next_tenpai_bin as _next_tenpai_bin
            next_tenpai = _next_tenpai_bin(
                ownhand.effective_hand(post, seat),
                closed=bool(ownhand.is_closed(post, seat)),
                shanten=int(shanten), r34=post_view.get("r34"),
                melds=(ownhand._meld_objects(post, seat)
                       if not ownhand.is_closed(post, seat) else None))
        except Exception as _ex:               # pragma: no cover - defensive
            next_tenpai = {"shape_set": "unknown", "live_bin": "1-2",
                           "class": None, "source": "error",
                           "error": str(_ex)[:120]}
    # M27: chiitoi final-wait profile.  A chiitoi hand's tenpai is a single
    # tanki *by definition*, and which tanki it is, is decided by the single
    # this discard keeps -- so the coarse ``tanki / 1-2`` cell cannot price it.
    # The profile prices every remaining single with the book's head-start
    # tanki win rate (honour table / bad-shape by-tile table) and the DP's
    # tanki win legs are scaled by the relative quality.  ``stay`` absorbs the
    # difference, so the PMF stays a PMF and ``sum(components) == ev``.
    chiitoi_tanki = {"available": False, "applied": False,
                     "flag": CHIITOI_TANKI}
    chiitoi_scale = 1.0
    chiitoi_ron = None
    _blk = (structure or {}).get("block") or {}
    _special_after = str(_blk.get("special_after")
                         or ((_blk.get("blocks_after") or {}).get("special"))
                         or "")
    if (CHIITOI_TANKI_ON and not tenpai and shanten is not None
            and int(shanten) == 1 and policy == "push"
            and _special_after == "chiitoi"):
        try:
            prof = chiitoi_tanki_profile(
                ownhand.effective_hand(post, seat), post_view.get("r34"),
                turn=turn, mode=str(mode), threat=str(threat),
                weighting=CHIITOI_TANKI_WEIGHT)
        except Exception as _ex:            # pragma: no cover - defensive
            prof = {"available": False, "error": str(_ex)[:120]}
        ukeire_arm = bool(prof.get("available") and CHIITOI_TANKI == "ukeire")
        win_arm = bool(prof.get("available") and not ukeire_arm)
        if ukeire_arm:
            # control arm: only the exact final-wait live count reaches the
            # tenpai state; the win legs keep the measured cell
            lv = int(round(float(prof.get("live_mean") or 0.0)))
            next_tenpai = {"shape_set": "tanki", "live_bin": _live_bin(lv),
                           "class": None, "source": "chiitoi_ukeire"}
        if win_arm:
            chiitoi_scale = float(prof.get("scale") or 1.0)
            if CHIITOI_TANKI_FULL:
                chiitoi_ron = prof.get("ron_fraction")
        chiitoi_tanki = {**prof, "applied": bool(ukeire_arm or win_arm),
                         "win_arm": bool(win_arm),
                         "win_scale": float(chiitoi_scale),
                         "flag": CHIITOI_TANKI}
    next_tenpai["applied"] = bool(
        next_tenpai.get("source") not in ("off", "error", "default")
        and str(next_tenpai.get("shape_set")) != "unknown")
    comp = {k: 0.0 for k in ("win_ron", "win_tsumo", "deal_in",
                             "other_tsumo", "other_ron", "draw", "call")}
    # M16 P2: the DP books the observer's call as an absorbing branch, so the
    # terminal comp above is conditional on *no call*.  When the model carries
    # the measured post-call table, spread that mass over its continuation; the
    # unconditioned PMF is reported as ``terminal_uncond`` and is used for the
    # served probabilities only when ``EV_TERMINAL_TWO_STAGE`` is on.
    cont = ({k: 0.0 for k in ("win_ron", "win_tsumo", "deal", "other", "draw")}
            if getattr(model, "call_final", None) else None)

    def _add_call_cont(amount: float, phase_i: str, sh_i: int, uke_i: str,
                       threat_i: str, turn_i: int) -> None:
        if cont is None or amount <= 0:
            return
        try:
            q = model.call_continuation(
                0 if phase_i == "tenpai" else int(sh_i), str(uke_i),
                turn_bin(int(turn_i)), str(threat_i), str(mode))
        except Exception:                 # pragma: no cover - defensive
            return
        if not q:
            return
        for k in ("win_ron", "win_tsumo", "deal", "other", "draw"):
            cont[k] += float(amount) * float(q.get(k, 0.0))
    ev = 0.0
    draw_val = 0.0
    # M10.2: the terminal-outcome draw split (tenpai / noten at the draw)
    draw_tp = 0.0
    draw_nt = 0.0
    p_imm_used = False
    live_applied = False
    win_at, tenpai_at = {}, {}
    first_tenpai_at = {}
    if tenpai:
        # the hand is already tenpai at the decision point
        first_tenpai_at[int(turn)] = 1.0
    max_t = max(int(horizon), int(turn))
    for t in range(int(turn), max_t + 1):
        if not dist:
            break
        tenpai_at[t] = tenpai_at.get(t, 0.0) + sum(
            p for st, p in dist.items() if st[0] == "tenpai")
        new = {}
        tb_t = turn_bin(t)
        for st, p in dist.items():
            (ph, sh, shape, live, uke, fb, shb, hd, th, _tt) = st
            is_first = bool(t == turn and st == state0 and not p_imm_used)
            if fold_mode:
                # real fold: keep the phase (and therefore a tenpai hand's win
                # legs -- it still rons a winning tile), stop developing, and
                # take the terminal rates from the measured fold_policy table
                fc = model.fold(fb, th, shb, hd)
                di = float(fc["deal_in"])
                dr = float(fc["draw"])
                call = float(fc["call"])
                ow = float(fc["other_win"])
                ot = ow * other_tsumo_share
                orr = ow * (1.0 - other_tsumo_share)
                stay = float(fc["survive"])
                wr = wt = 0.0
                if ph == "tenpai":
                    tc = model.tenpai(shape, live, tb_t, th, mode,
                                      legality=tenpai_legality,
                                      honor=wait_honor, visible=wait_vis)
                    if tenpai_cell is None:
                        tenpai_cell = dict(tc.get("_meta") or {})
                    wr = float(tc["win_ron"])
                    wt = float(tc["win_tsumo"])
                    # the frozen wait's legality holds for every cycle, not
                    # only the first one (see the gate in the exact-value block)
                    if gate_ron:
                        stay += wr
                        wr = 0.0
                    if gate_tsumo:
                        stay += wt
                        wt = 0.0
                if is_first and imm["n_threats"] > 0:
                    delta = imm["p_any"] - di
                    di = float(imm["p_any"])
                    stay = (max(0.0, stay - delta) if delta > 0
                            else stay - delta)
                    p_imm_used = True
                nxt = _state_key(ph, sh, shape,
                                 _next_live(live) if ph == "tenpai" else live,
                                 uke, _next_fold(fb), shb, hd, th, t + 1)
                p_arr = model.threat_next(tb_t, th)
                _decrement_dist(new, st, p, nxt, stay, p_arr, _next_threat(th))
                ev += p * wr * (win_ron_pay or 0.0)
                ev += p * wt * (win_tsumo_pay or 0.0)
                ev -= p * di * loss
                ev -= p * ot * opp_tsumo_loss
                ev += p * dr * (draw_pay_tenpai if ph == "tenpai"
                                else draw_pay_noten)
                draw_val += p * dr * (draw_pay_tenpai if ph == "tenpai"
                                      else draw_pay_noten)
                if ph == "tenpai":
                    draw_tp += p * dr
                else:
                    draw_nt += p * dr
                comp["win_ron"] += p * wr
                comp["win_tsumo"] += p * wt
                comp["deal_in"] += p * di
                comp["other_tsumo"] += p * ot
                comp["other_ron"] += p * orr
                comp["draw"] += p * dr
                comp["call"] += p * call
                _add_call_cont(p * call, ph, sh, uke, th, t)
                if wr + wt > 0:
                    win_at[t] = win_at.get(t, 0.0) + p * (wr + wt)
                continue
            if ph == "tenpai":
                cell = model.tenpai(shape, live, tb_t, th, mode,
                                    legality=tenpai_legality,
                                    honor=wait_honor, visible=wait_vis)
                if tenpai_cell is None:
                    tenpai_cell = dict(cell.get("_meta") or {})
                wr = float(cell["win_ron"])
                wt = float(cell["win_tsumo"])
                di = float(cell["deal_in"])
                ot = float(cell["other_tsumo"])
                orr = float(cell["other_ron"])
                dr = float(cell["draw"])
                stay = float(cell["stay"])
                call = float(cell["call"])
                if chiitoi_scale != 1.0:
                    # M27: the final tanki of this chiitoi hand wins
                    # ``chiitoi_scale`` times the measured tanki cell.  The
                    # win mass that is added (or removed) comes out of
                    # ``stay`` -- the episode simply continues instead -- so
                    # the PMF and ``sum(components) == ev`` both stay intact.
                    gain = (wr + wt) * (chiitoi_scale - 1.0)
                    stay = (max(0.0, stay - gain) if gain > 0
                            else stay - gain)
                    wr *= chiitoi_scale
                    wt *= chiitoi_scale
                    if chiitoi_ron is not None and (wr + wt) > 0:
                        # ``full`` arm: the book's ron share replaces the
                        # measured one (the total win mass is unchanged)
                        tot = wr + wt
                        share = max(0.0, min(1.0, float(chiitoi_ron)))
                        wr = tot * share
                        wt = tot * (1.0 - share)
                if gate_ron:
                    stay += wr
                    wr = 0.0
                if gate_tsumo:
                    stay += wt
                    wt = 0.0
                if is_first:
                    if imm["n_threats"] > 0:
                        delta = imm["p_any"] - di
                        di = float(imm["p_any"])
                        stay = (max(0.0, stay - delta) if delta > 0
                                else stay - delta)
                    p_imm_used = True
                nxt = _state_key("tenpai", 0, shape, _next_live(live), uke,
                                 _next_fold(fb), shb, hd, th, t + 1)
                p_arr = model.threat_next(tb_t, th)
                _decrement_dist(new, st, p, nxt, stay, p_arr,
                                _next_threat(th))
                ev += p * wr * (win_ron_pay or 0.0)
                ev += p * wt * (win_tsumo_pay or 0.0)
                ev -= p * di * loss
                ev -= p * ot * opp_tsumo_loss
                ev += p * dr * draw_pay_tenpai
                draw_val += p * dr * draw_pay_tenpai
                draw_tp += p * dr
                comp["win_ron"] += p * wr
                comp["win_tsumo"] += p * wt
                comp["deal_in"] += p * di
                comp["other_tsumo"] += p * ot
                comp["other_ron"] += p * orr
                comp["draw"] += p * dr
                comp["call"] += p * call
                _add_call_cont(p * call, ph, sh, uke, th, t)
                if wr + wt > 0:
                    win_at[t] = win_at.get(t, 0.0) + p * (wr + wt)

            elif policy == "fold":
                cell = model.fold(fb, th, shb, hd)
                di = float(cell["deal_in"])
                ow = float(cell["other_win"])
                dr = float(cell["draw"])
                stay = float(cell["survive"])
                call = float(cell["call"])
                ot = ow * other_tsumo_share
                orr = ow * (1.0 - other_tsumo_share)
                if is_first:
                    if imm["n_threats"] > 0:
                        delta = imm["p_any"] - di
                        di = float(imm["p_any"])
                        stay = (max(0.0, stay - delta) if delta > 0
                                else stay - delta)
                    p_imm_used = True
                nxt = _state_key("noten", sh, "unknown", "0", uke,
                                 _next_fold(fb), shb, hd, th, t + 1)
                p_arr = model.threat_next(tb_t, th)
                _decrement_dist(new, st, p, nxt, stay, p_arr,
                                _next_threat(th))
                ev -= p * di * loss
                ev -= p * ot * opp_tsumo_loss
                ev += p * dr * draw_pay_noten
                draw_val += p * dr * draw_pay_noten
                draw_nt += p * dr
                comp["deal_in"] += p * di
                comp["other_tsumo"] += p * ot
                comp["other_ron"] += p * orr
                comp["draw"] += p * dr
                comp["call"] += p * call
                _add_call_cont(p * call, ph, sh, uke, th, t)
            else:
                cell = _dev(sh, uke, tb_t, th, mode)
                down = float(cell["down"])
                same = float(cell["same"])
                up = float(cell["up"])
                if is_first and live_accept and live_ratio is not None:
                    # M18: the next draw is priced by the belief wall, not the
                    # uniform unseen pool.  Only the decision step is scaled
                    # (later cycles change shape and their cells are measured
                    # under the population's own composition).
                    down, same = _scale_down(down, same, up, live_ratio)
                    live_applied = True
                wr = float(cell["win_ron"])
                wt = float(cell["win_tsumo"])
                di = float(cell["deal_in"])
                ot = float(cell["other_tsumo"])
                orr = float(cell["other_ron"])
                dr = float(cell["draw"])
                call = float(cell["call"])
                stay = down + same + up
                if is_first:
                    if imm["n_threats"] > 0:
                        delta = imm["p_any"] - di
                        di = float(imm["p_any"])
                        if delta > 0 and stay > 0:
                            scale = max(0.0, stay - delta) / stay
                        elif delta < 0 and stay > 0:
                            scale = (stay - delta) / stay
                        else:
                            scale = 1.0
                    else:
                        scale = 1.0
                    p_imm_used = True
                else:
                    scale = 1.0
                p_arr = model.threat_next(tb_t, th)
                # M8.5: the reach scale is per horizon when the scan measured
                # the curve (``k`` = own discards after this one), else the
                # single horizon cap of M8.4.
                # M16 P3: ``per_step`` maps the measured *incremental* answer
                # onto the step that produces it (step k -> first-reach k+1)
                # and allows a speed-up; ``refit`` uses the pooled/PAVA table
                # from ``belief.reach_refit`` (P3c) and falls back to the
                # cell-local increment where the table has no entry; ``off``
                # disables the correction.
                step = int(t) - int(turn)
                if reach_mode == "per_step":
                    k_scale = reach_step_scale(step, inc_by_k)
                elif reach_mode == "refit":
                    k_scale = (reach_step_scale(step, inc_refit)
                               if inc_refit
                               else reach_step_scale(step, inc_by_k))
                elif reach_mode == "off":
                    k_scale = 1.0
                else:
                    k_scale = reach_by_k.get(step, reach_scale) \
                        if step in reach_by_k else reach_scale
                d_rate, s_rate, u_rate = reach_rates(down, same, up, scale,
                                                     k_scale)
                if k_scale > 1.0 and down > 1e-9:
                    # record the *applied* (clamped) speed-up
                    k_scale = min(float(k_scale), 1.0 + same / down)
                reach["applied"][step] = float(k_scale)
                for rate, ns in ((d_rate, sh - 1), (s_rate, sh),
                                 (u_rate, min(6, sh + 1))):
                    if rate <= 0:
                        continue
                    if ns <= 0:
                        # M23: the first tenpai this decision reaches is priced
                        # with the measured cell of the wait shape it is
                        # heading for (RMS iishanten class), not the
                        # ``unknown|1-2`` placeholder.  Later transitions keep
                        # the placeholder: their hand is not known.
                        np_on = bool(is_first and int(sh) == 1
                                     and next_tenpai.get("applied"))
                        nxt = _state_key(
                            "tenpai", 0,
                            str(next_tenpai["shape_set"]) if np_on
                            else "unknown",
                            str(next_tenpai["live_bin"]) if np_on else "1-2",
                            uke, _next_fold(fb), shb, hd, th, t + 1)
                        first_tenpai_at[t + 1] = (
                            first_tenpai_at.get(t + 1, 0.0) + p * rate)
                    else:
                        nxt = _state_key("noten", ns, "unknown", "0", uke,
                                         _next_fold(fb), shb, hd, th, t + 1)
                    _decrement_dist(new, st, p * rate, nxt, 1.0, p_arr,
                                    _next_threat(th))
                ev += p * wr * (win_ron_pay or 0.0)
                ev += p * wt * (win_tsumo_pay or 0.0)
                ev -= p * di * loss
                ev -= p * ot * opp_tsumo_loss
                ev += p * dr * draw_pay_noten
                draw_val += p * dr * draw_pay_noten
                draw_nt += p * dr
                comp["win_ron"] += p * wr
                comp["win_tsumo"] += p * wt
                comp["deal_in"] += p * di
                comp["other_tsumo"] += p * ot
                comp["other_ron"] += p * orr
                comp["draw"] += p * dr
                comp["call"] += p * call
                _add_call_cont(p * call, ph, sh, uke, th, t)
                if wr + wt > 0:
                    win_at[t] = win_at.get(t, 0.0) + p * (wr + wt)
        dist = new


    left = float(sum(dist.values())) if dist else 0.0
    if left > 0:
        for st, p in dist.items():
            ev += p * (draw_pay_tenpai if st[0] == "tenpai"
                       else draw_pay_noten)
            draw_val += p * (draw_pay_tenpai if st[0] == "tenpai"
                             else draw_pay_noten)
            if st[0] == "tenpai":
                draw_tp += p
            else:
                draw_nt += p
        comp["draw"] += left
    # M16 P4: the *measured* unconditional terminal PMF and own-call rate of
    # the decision state.  Reported next to the DP's censored PMF so the
    # terminal level can be scored against a measurement.  Deliberately not
    # used for the per-candidate probabilities: it is a decision-level level,
    # and substituting it there would flatten the candidate contrast.
    terminal_measured = None
    p_call_measured = None
    try:
        _tb = turn_bin(int(turn))
        terminal_measured = model.final_terminal(
            int(sh0), str(ukeire_bin), _tb, str(threat), str(mode))
        p_call_measured = model.call_rate_measured(
            int(sh0), str(ukeire_bin), _tb, str(threat), str(mode))
    except Exception:                      # pragma: no cover - defensive
        pass
    # M26: the measured terminal-composition re-anchor (``final_state``).
    # A *state-level* scalar: the DP's own no-call composition is re-priced to
    # the measured unconditional one at this row's payoffs, so the push/fold
    # threshold moves without adding a per-candidate contrast.
    terminal_level = {"available": False, "offset": 0.0}
    if (EV_EV_TERMINAL_LEVEL and terminal_measured is not None
            and policy == "push"):
        try:
            d_wr = float(comp["win_ron"])
            d_wt = float(comp["win_tsumo"])
            d_deal = float(comp["deal_in"])
            d_oth = float(comp["other_tsumo"]) + float(comp["other_ron"])
            d_draw = float(comp["draw"])
            tot = d_wr + d_wt + d_deal + d_oth + d_draw
            if tot > 1e-9:
                d_win = (d_wr + d_wt) / tot
                d_deal = d_deal / tot
                d_oth = d_oth / tot
                d_draw = d_draw / tot
                m_win = (float(terminal_measured.get("win_ron") or 0.0)
                         + float(terminal_measured.get("win_tsumo") or 0.0))
                m_deal = float(terminal_measured.get("deal") or 0.0)
                m_oth = float(terminal_measured.get("other") or 0.0)
                m_draw = float(terminal_measured.get("draw") or 0.0)
                win_pay_avg = ((d_wr * float(win_ron_pay or 0.0)
                                + d_wt * float(win_tsumo_pay or 0.0))
                               / max(1e-9, d_wr + d_wt))
                draw_pay = (draw_pay_tenpai if tenpai else draw_pay_noten)
                raw = ((m_win - d_win) * win_pay_avg
                       - (m_deal - d_deal) * float(loss)
                       - (m_oth - d_oth) * float(other_tsumo_share)
                       * float(opp_tsumo_loss)
                       + (m_draw - d_draw) * float(draw_pay))
                _n = float(terminal_measured.get("n") or 0.0)
                w = _n / (_n + max(1e-9, EV_TERMINAL_LEVEL_N0))
                off = max(EV_TERMINAL_LEVEL_LO,
                          min(EV_TERMINAL_LEVEL_HI, w * raw))
                terminal_level = {
                    "available": True, "offset": float(off),
                    "raw": float(raw), "weight": float(w), "n": int(_n),
                    "measured": {k: float(terminal_measured.get(k) or 0.0)
                                 for k in ("win_ron", "win_tsumo", "deal",
                                           "other", "draw")},
                    "dp": {"win": float(d_win), "deal": float(d_deal),
                           "other": float(d_oth), "draw": float(d_draw)},
                }
                ev += float(off)
        except Exception:                  # pragma: no cover - defensive
            terminal_level = {"available": False, "offset": 0.0}
    # chi/pon/kan as an absorbing branch, so ``first_tenpai_at`` is the
    # **absolute** no-call first-reach mass; ``call_reach`` measures
    # P(tenpai by k | call at the next cycle) and the mixture adds
    # ``p_one_cycle * call_reach`` on top (see ``mix_first_reach``).
    # Additive: the legacy PMF is only replaced when the mixture is on --
    # ``call_mix`` (explicit) wins over ``EV_FIRST_REACH_CALL_MIX`` (process),
    # so a UI setting can switch it per decision without a restart.
    use_mix = (EV_FIRST_REACH_CALL_MIX if call_mix is None
               else bool(call_mix))
    first_mix = {"applied": False, "reason": "no call_reach table",
                 "p_call_dp": float(comp.get("call") or 0.0),
                 "p_call_measured": (float(p_call_measured["p"])
                                     if p_call_measured else None),
                 "p_mix": None, "mix_source": None,
                 "served": bool(use_mix)}
    first_mixed = None
    if (not tenpai and int(sh0) > 0
            and getattr(model, "call_reach", None)):
        _horizon = max(1, int(max_t) - int(turn))
        try:
            _cr = model.call_reach_curve(
                int(sh0), str(ukeire_bin), turn_bin(int(turn)), str(threat),
                str(mode), max_t=_horizon)
        except Exception:                  # pragma: no cover - defensive
            _cr = None
        # The mixing ``p`` must be the **one-cycle** call rate: ``call_reach``
        # is measured on states whose next cycle is the call.  ``comp["call"]``
        # is the DP's horizon call mass (the P2 ``p_call`` label) and would
        # over-weight the continuation by an order of magnitude.
        p_mix = (float(p_call_measured["p"])
                 if p_call_measured is not None else None)
        if _cr and p_mix is not None:
            p_mix = min(1.0, max(0.0, p_mix))
            first_mixed = mix_first_reach(first_tenpai_at, int(turn),
                                          _cr["curve"], p_mix,
                                          max_k=_horizon)
            first_mix.update({
                "applied": True, "reason": None,
                "p_mix": p_mix, "mix_source": "call_rate_measured",
                "n": int(_cr["n"]), "level": _cr["level"],
                "call_curve": {int(k): float(v)
                               for k, v in _cr["curve"].items()},
                "total": float(sum(first_mixed.values())),
                "dp_total": float(sum(first_tenpai_at.values())),
            })
        elif _cr:
            first_mix["reason"] = "no call_rate cell"
    _first_served = (first_mixed if (use_mix and first_mixed is not None)
                     else first_tenpai_at)
    terminal_uncond = None
    if cont is not None:
        terminal_uncond = {
            "win_ron": comp["win_ron"] + cont["win_ron"],
            "win_tsumo": comp["win_tsumo"] + cont["win_tsumo"],
            "deal_in": comp["deal_in"] + cont["deal"],
            "other_tsumo": (comp["other_tsumo"]
                            + cont["other"] * other_tsumo_share),
            "other_ron": (comp["other_ron"]
                          + cont["other"] * (1.0 - other_tsumo_share)),
            "draw": comp["draw"] + cont["draw"],
        }
    _served = (terminal_uncond if (EV_TERMINAL_TWO_STAGE and terminal_uncond)
               else comp)
    _p_win_ron = float(_served["win_ron"])
    _p_win_tsumo = float(_served["win_tsumo"])
    _p_deal = float(_served["deal_in"])
    _p_other_tsumo = float(_served["other_tsumo"])
    _p_other_ron = float(_served["other_ron"])
    _p_draw = float(_served["draw"])
    # M26: price the observer's own **call** branch (the DP books it as an
    # absorbing state, so ``comp`` alone leaves ``p_call`` of the terminal mass
    # out of the point estimate).  ``cont`` is the measured
    # ``P(terminal | call)`` weighted by the call mass, so the same payoffs
    # apply; the reported components carry it as ``call``.  ``EV_EV_TWO_STAGE``
    # is the A/B switch (default off).
    call_val = 0.0
    call_detail = {"win_ron": 0.0, "win_tsumo": 0.0, "deal": 0.0,
                   "other": 0.0, "draw": 0.0}
    if EV_EV_TWO_STAGE and cont is not None:
        cwr = float(cont["win_ron"])
        cwt = float(cont["win_tsumo"])
        cdeal = float(cont["deal"])
        coth = float(cont["other"])
        cdr = float(cont["draw"])
        call_detail = {"win_ron": cwr, "win_tsumo": cwt, "deal": cdeal,
                       "other": coth, "draw": cdr}
        call_val = (cwr * float(win_ron_pay or 0.0)
                    + cwt * float(win_tsumo_pay or 0.0)
                    - cdeal * float(loss)
                    - coth * float(other_tsumo_share) * float(opp_tsumo_loss)
                    + cdr * float(draw_pay_tenpai if tenpai
                                  else draw_pay_noten))
        ev += call_val
    ev -= stick_cost
    win_val = (comp["win_ron"] * (win_ron_pay or 0.0)
               + comp["win_tsumo"] * (win_tsumo_pay or 0.0))
    loss_val = comp["deal_in"] * loss
    other_tsumo_val = comp["other_tsumo"] * opp_tsumo_loss
    comp_sum = (win_val - loss_val - other_tsumo_val + draw_val
                + call_val - stick_cost
                + float(terminal_level.get("offset") or 0.0))
    p_win = _p_win_ron + _p_win_tsumo
    p_sum = float(sum(comp.values()))
    p_sum_uncond = (float(sum(terminal_uncond.values()))
                    if terminal_uncond else float(p_sum))
    support = support_flag(imm["per_opponent"], n_min=model.n_min,
                           variant=model.variant)
    # M12.2 instrumentation: the exact measured ``develop`` cell this
    # non-tenpai branch starts from, plus an honest resolution flag.  The
    # coarse ``9+`` ukeire bin is the known M12.3 target; here it is visible.
    develop_cell = {}
    if not tenpai and shanten is not None:
        try:
            dc = _dev(int(shanten), ukeire_bin, turn_bin(turn),
                      threat, mode)
            meta = dict(dc.get("_meta") or {})
            develop_cell = {
                **meta,
                "shanten": int(shanten), "ukeire_bin": str(ukeire_bin),
                "turn_bin": turn_bin(turn), "block_bin":
                    (structure or {}).get("block_key_after"),
            }
        except Exception:                    # pragma: no cover - defensive
            develop_cell = {}
    _cell_n = int(develop_cell.get("n") or 0) if develop_cell else 0
    _split_served = bool(develop_cell.get("fine"))
    # M27 Phase 3: a fine develop split that is present but overwritten by the
    # coarse reach floor is the E2 blind spot -- the two fine cells (10 and 14
    # ukeire) end up with the same served ``down``.  Report it instead of
    # silently serving the floor.
    _split_floored = bool(_split_served
                          and develop_cell.get("monotone_applied"))
    _split_raw = develop_cell.get("transition_raw")
    _split_served_rate = develop_cell.get("transition")
    resolution = {
        "available": bool(develop_cell),
        "low_resolution": bool(
            develop_cell
            and (_cell_n < int(model.n_min)
                 or (str(ukeire_bin) == "9+" and not _split_served))),
        # M26: the split is scoped to noten decisions; a tenpai decision's
        # break alt
        "split_gate": ("noten" if dev_split_ok else "decision_tenpai"),
        # M27 Phase 3: the served-vs-measured split diagnostic
        "split_fine": bool(_split_served),
        "split_floored": bool(_split_floored),
        "split_raw": (None if _split_raw is None else float(_split_raw)),
        "split_served": (None if _split_served_rate is None
                         else float(_split_served_rate)),
        "split_source": (develop_cell.get("speed_source")
                         if develop_cell else None),
        "reach_fine_mode": (EV_REACH_FINE_MODE
                            if (EV_REACH_FINE or EV_REACH_FINE_AUTO
                                or EV_REACH_FINE_ANCHOR)
                            else "off"),
        "reason": (
            (f"the fine develop split is present but "
             + ("its own reach curve floors it"
                if (EV_REACH_FINE or EV_REACH_FINE_AUTO)
                else "the coarse reach floors it")
             + f" ({float(_split_raw or 0):.3f} -> "
             f"{float(_split_served_rate or 0):.3f}); "
             + ("BELIEF_REACH_FINE serves the split's measured curve"
                if (EV_REACH_FINE or EV_REACH_FINE_AUTO) else
                "BELIEF_REACH_FINE=auto serves the split's own curve"
                if not EV_REACH_FINE_ANCHOR else
                "BELIEF_REACH_FINE=anchor keeps the coarse level and "
                "serves the fine curve's shape"))
            if _split_floored else
            "the develop cell is served at the M25 ukeire split"
            if _split_served else
            ("the decision hand is tenpai: the break alternative keeps the "
             "coarse develop cell" if not dev_split_ok else
             ("the M12.3 fine table will split this cell; the coarse "
              "ukeire bin and the measured transition are shown as-is"
              if develop_cell else "no non-tenpai develop cell"))),
    }
    return {
        "tile": int(tile), "is_red": bool(red), "mode": str(mode),
        "policy": str(policy), "riichi_action": bool(riichi_action),
        "turn": int(turn), "tenpai": bool(tenpai),
        "shanten": (None if shanten is None else int(shanten)),
        "shape_set": shape_set, "live_bin": live_bin,
        "waits": [int(k) for k in waits],
        "wait_honor": wait_honor, "wait_visible": wait_vis,
        "ukeire": int(ukeire), "ukeire_bin": ukeire_bin,
        # M18 reach / live-wall evidence.  ``acceptance`` is the exact
        # one-draw acceptance set priced two ways; ``p_advance`` is the normal
        # statistic and ``p_advance_live`` the belief-wall composition.  The
        # DP correction is opt-in and reported (``live_acceptance_applied``).
        "acceptance": dict(acc),
        "acceptance_kind": ("wait" if tenpai else "improving"),
        "p_advance": acc.get("p_unseen"),
        "p_advance_live": acc.get("p_live"),
        "live_bin_unseen": live_bin_unseen,
        "live_bin_source": live_bin_source,
        "live_acceptance_applied": bool(live_applied),
        "live_acceptance_ratio": (None if not live_applied else live_ratio),
        # M12 tile logic: the structural option already carries the block
        # analysis; keep it on the row so the tie-break / panel can use it
        # without recomputing ``discard_options``.
        "block": dict((structure or {}).get("block") or {}),
        "block_key_after": (structure or {}).get("block_key_after"),
        "block_score_after": (structure or {}).get("block_score_after"),
        "n_threats": int(n_riichi + n_open), "threat": threat,
        "fold_capacity": int(inv["fold_capacity"]),
        "shared_genbutsu": int(inv["shared_genbutsu"]),
        "ev": float(ev),
        "components": {
            "win": float(win_val),
            "deal": -float(loss_val),
            "other_tsumo": -float(other_tsumo_val),
            "draw": float(draw_val),
            # M26: the observer's own call branch, priced by ``EV_EV_TWO_STAGE``
            # (0.0 when the switch is off, so the shipped components are
            # byte-identical).
            "call": float(call_val),
            # M26: the measured terminal-composition re-anchor (0.0 when the
            # switch is off).
            "terminal_level": float(terminal_level.get("offset") or 0.0),
            "stick": -float(stick_cost),
            "sum": float(comp_sum),
            "ok": bool(abs(comp_sum - float(ev)) <= 1e-6),
        }, "p_win": float(p_win),
        "p_win_ron": _p_win_ron,
        "p_win_tsumo": _p_win_tsumo,
        "p_deal_in": _p_deal,
        "p_other_tsumo": _p_other_tsumo,
        "p_other_ron": _p_other_ron,
        "p_draw": _p_draw, "p_call": float(comp["call"]),
        "p_sum": p_sum, "p_sum_uncond": p_sum_uncond,
        # M10.2: the terminal outcome PMF + the exact end-of-round score
        # delta *excluding* the declaration stick (the stick is a certain
        # payment; ``placement.placement_ev`` subtracts ``stick_cost`` once).
        "terminal": {
            "win_ron": float(comp["win_ron"]),
            "win_tsumo": float(comp["win_tsumo"]),
            "deal_in": float(comp["deal_in"]),
            "other_tsumo": float(comp["other_tsumo"]),
            "other_ron": float(comp["other_ron"]),
            "draw": float(comp["draw"]),
            "call": float(comp["call"]),
            "sum": float(p_sum),
            "p_draw_tenpai": float(draw_tp),
            "p_draw_noten": float(draw_nt),
        },
        # M16 P2: the call mass allocated by the measured post-call table.
        # ``terminal`` above stays the DP's (call-censored) PMF; this is the
        # unconditioned one, and ``terminal_mode`` says which PMF ``p_win`` and
        # friends currently serve.
        "terminal_uncond": (dict(terminal_uncond)
                            if terminal_uncond is not None else None),
        # M16 P4: the measured terminal level and call rate of the decision
        # state (``final_state`` / ``call_rate``).  Additive reporting only.
        "terminal_measured": (dict(terminal_measured)
                              if terminal_measured is not None else None),
        "p_call_measured": (dict(p_call_measured)
                            if p_call_measured is not None else None),
        "terminal_mode": ("uncond" if (EV_TERMINAL_TWO_STAGE
                                        and terminal_uncond is not None)
                          else "censored"),
        "outcome_delta": {
            "win_ron": float(win_ron_pay or 0.0),
            "win_tsumo": float(win_tsumo_pay or 0.0),
            "deal_in": -float(loss),
            "other_tsumo": -float(opp_tsumo_loss),
            "other_ron": 0.0,
            "draw_tenpai": float(draw_pay_tenpai),
            "draw_noten": float(draw_pay_noten),
        },
        "win_ron_payment": win_ron_pay,
        "win_tsumo_payment": win_tsumo_pay,
        # rule legality of the frozen wait (M10.4): a gated leg is zero in
        # *every* cycle, not just the first one -- the dama/riichi comparison
        # must not price a ron or tsumo the hand cannot make.
        "furiten": bool(furiten_hand),
        "ron_gated": bool(gate_ron),
        "tsumo_gated": bool(gate_tsumo),
        # M10.4 Phase C: which measured hazard cell the frozen wait used
        # (``None`` = legacy mode cohort; ``legality_used`` False = the v5
        # legality cell was too thin and the model backed off to ``mode``)
        "hazard_legality": tenpai_legality,
        "tenpai_cell": tenpai_cell,
        "develop_cell": develop_cell,
        # M23: the tenpai family this 1-shanten candidate is heading for and
        # whether it was served (diagnostic + A/B evidence).
        "next_tenpai": dict(next_tenpai),
        # M27: the chiitoi final-wait profile of this candidate (which single
        # would be the last tanki, its visibility and the book win rate) and
        # whether the arm priced it.
        "chiitoi_tanki": {k: v for k, v in chiitoi_tanki.items()
                          if k != "singles"},
        "chiitoi_tanki_singles": list(chiitoi_tanki.get("singles") or ()),
        "resolution": resolution,
        "loss": loss, "opp_tsumo_loss": opp_tsumo_loss,
        # M31: the served P(an opponent win is a tsumo) this decision used.  The
        # push branches read the per-cycle ``other_tsumo``/``other_ron`` columns,
        # so this is the parameter of the **fold** branch and the call
        # continuation only; ``BELIEF_OTHER_SPLIT`` is what moves it.
        "other_tsumo_share": float(other_tsumo_share),
        "loss_meta": loss_meta,
        "draw_payment_tenpai": draw_pay_tenpai,
        "draw_payment_noten": draw_pay_noten,
        "honba": int(honba), "pot": int(pot0), "stick_cost": stick_cost,
        "immediate": imm,
        "tenpai_turn_pmf": {int(k): float(v)
                            for k, v in sorted(tenpai_at.items())},
        "tenpai_first_turn_pmf": {int(k): float(v)
                                  for k, v in sorted(_first_served.items())},
        # M16 P3: the DP's **raw** no-call first-reach.  ``tenpai_first_turn_pmf``
        # above is the *served* answer, which is the mixed curve when the
        # mixture is on; keeping the raw DP curve apart is what lets the panel
        # (and the eval) compare the two instead of a curve against itself.
        "tenpai_first_turn_pmf_dp": {int(k): float(v)
                                     for k, v in sorted(first_tenpai_at.items())},
        # M16 P3: the ``p_call * call_reach`` mixture (reported even when not
        # served) and its lookup metadata.
        "tenpai_first_turn_pmf_mixed": ({int(k): float(v)
                                         for k, v in sorted(first_mixed.items())}
                                        if first_mixed is not None else None),
        "first_reach_mix": first_mix,
        "win_turn_pmf": {int(k): float(v)
                         for k, v in sorted(win_at.items())},
        "value": value_meta,
        "value_detail": value_detail,
        # M26: the measured own-call branch priced into ``ev`` (0 when
        # ``EV_EV_TWO_STAGE`` is off; the shares are ``P(terminal | call)``
        # weighted by the call mass).
        "ev_two_stage": {"enabled": bool(EV_EV_TWO_STAGE),
                         "applied": bool(EV_EV_TWO_STAGE and cont is not None),
                         "value": float(call_val), **call_detail},
        # M26: the measured ``final_state`` composition next to the DP's
        # no-call composition and the scalar it applies (off by default).
        "terminal_level": dict(terminal_level),
        "hand_value": {**hand_value, "delta_points": float(v_delta),
                       "delta_applied": bool(v_delta and policy == "push"
                                             and not tenpai)},
        "tenpai_reach": reach,
        "support": support,
        "notes": [
            "observational: hazards are human continuation under the "
            "observed mode; the fold branch is a stated policy, not a "
            "causal counterfactual",
            "current-hand win value is exact (ownvalue); future-tenpai value "
            "uses the measured win_value table / book average",
            "the first-cycle deal-in is priced with the candidate tile's "
            "safety class; later cycles use the wait/development table",
            "no dealer-repeat/continuation term and no placement EV",
        ],
    }


def ev_wait(snap: dict, view: dict, M, seat: int, *, model,
            mode: str | None = None, policy: str = "pass", **kw) -> dict:
    """Round-points EV of **passing** at a 13-tile state (M11.1).

    A claim opportunity is a 13-tile state, not a pre-discard 14-tile hand, so
    it cannot use :func:`ev_discard` directly without inventing a discard.  This
    entry point reuses the same DP by treating the current snapshot as the
    post-discard state and supplying an explicit **zero immediate-risk** block
    (there is no discard to price).  The first cycle still comes from the
    measured ``tenpai``/``develop`` cell, so the pass continuation has the same
    terminal PMF, components, draw/win payments and placement inputs as a
    normal discard branch.

    ``policy`` is always evaluated as the push continuation; the returned row
    is labelled ``policy="pass"`` and ``tile=None``.  A 14/15-tile hand is not a
    pass state and returns ``available=False``.
    """
    from .waits import effective_hand

    seat = int(seat)
    v = effective_hand(snap, seat)
    total = int(v.sum())
    if total != 13:
        return {"available": False, "total": total,
                "reason": f"pass needs a 13-tile hand, got {total}"}
    imm = {"p_any": 0.0, "p_any_raw": 0.0, "per_opponent": [],
           "n_threats": 0, "weighted": False,
           "note": "pass state: no discard to price"}
    r = ev_discard(snap, view, M, seat, -1, model=model, mode=mode,
                   policy="push", post=snap, post_view=view,
                   immediate=imm, red=False, **kw)
    r["tile"] = None
    r["is_red"] = False
    r["policy"] = "pass"
    r["pass"] = True
    r["immediate"] = dict(imm)
    r["wait_entry"] = True
    sup = dict(r.get("support") or {})
    sup["pass_state"] = True
    sup["note"] = "no immediate discard; support is the tenpai/develop cell"
    r["support"] = sup
    r["notes"] = list(r.get("notes") or []) + [
        "pass state: no discard; the first cycle uses the measured "
        "tenpai/develop cell",
    ]
    return r


def load_hazard_model(path, *, variant: str = "shrunk",
                      n_min: int = 50,
                      reach_inc: dict | None = None,
                      develop_split: str | None = None) -> HazardModel:
    return HazardModel.from_scan(path, variant=variant, n_min=n_min,
                                 reach_inc=reach_inc,
                                 develop_split=develop_split)


def _safest_tile(snap: dict, view: dict, seat: int, *,
                 ctx: dict | None = None):
    """The fold policy's tile: genbutsu, then near-safe, then min danger."""
    from .waits import type_to_136

    o = int(seat)
    v = effective_hand(snap, o)
    dora_inds = [type_to_136(x) for x in snap.get("dora_revealed", [])]
    if ctx is None:
        ctx = defense.safety_context(snap, view, dora_inds=dora_inds)
    inv = defense.safety_inventory(snap, view, o, v,
                                   dora_inds=dora_inds,
                                   include_open=False, ctx=ctx)
    ths = defense.threats(snap, o, include_open=False)
    active = [t for t in ths if t["is_threat"]]
    if not active:
        return None
    turn = len((snap.get("rivers") or [[]] * 4)[o])
    best = None
    for row in inv["tiles"]:
        k = int(row["k"])
        # max reference danger against the current threats (rules/heuristic)
        worst = 0.0
        cls_worst = None
        hard = True
        for th in active:
            info = defense.safety_class(snap, view, th["seat"], k,
                                        dora_inds=dora_inds, ctx=ctx)
            ref = classical.reference_danger(k, info["class"], turn,
                                             dora=info["dora"])
            r = float(ref.get("rate_frac") or 0.0)
            if r > worst:
                worst, cls_worst = r, info["class"]
            if not info["hard_safe"]:
                hard = False
        key = (0 if hard else 1, worst, k)
        if best is None or key < best[0]:
            best = (key, {"tile": k, "hard_safe": bool(hard),
                          "class": cls_worst, "danger": float(worst)})
    return best[1] if best else None


def fold_discard(snap: dict, view: dict, M, seat: int, *, model,
                 mode: str | None = None, ctx: dict | None = None,
                 **kw) -> dict | None:
    """Value the fold policy (safest tile) or ``None`` without a threat."""
    safe = _safest_tile(snap, view, seat, ctx=ctx)
    if safe is None:
        return None
    r = ev_discard(snap, view, M, seat, safe["tile"], model=model,
                   mode=mode, policy="fold", **kw)
    r["safe_tile"] = safe
    r["counterfactual"] = True
    return r


def _riichi_suji_count(tile: int) -> int:
    """How many number-tile types become suji to a riichi discard.

    A ``3s`` discard makes ``6s`` suji; a ``6s`` discard makes both ``3s`` and
    ``9s`` suji.  Fewer suji means less information/safety handed to the
    opponents, which is the book's c1b2 reasoning.  Honours create none.
    """
    t = int(tile)
    if t < 0 or t >= 27:
        return 0
    r = t % 9 + 1
    return sum(1 for x in (r - 3, r + 3) if 1 <= x <= 9)


def _tile_centrality(tile: int) -> int:
    """Distance from the edge (1/9 = 1, 5 = 5); honours are 0."""
    t = int(tile)
    if t < 0 or t >= 27:
        return 0
    r = t % 9 + 1
    return min(r, 10 - r)


def _tie_rank_rows(opts: list, eps: float, *,
                   early_mode: bool = False, early_whole_set: bool = False,
                   dora_value: bool = False,
                   dora_tie_eps: float = DORA_TIE_EPS,
                   kokushi_attempt: bool = False,
                   wall_tiebreak: bool = False,
                   hiso_tiebreak: bool | None = None,
                   shape_tiebreak: bool = False,
                   shape_tenpai: bool = True,
                   block_tiebreak: bool | None = None,
                   shape_fallback: str = "mech") -> tuple[list, dict]:
    """Order candidates by EV, then by tile logic inside an EV tie (M12.2/3).

    The EV numbers are never changed.  In ``early_mode`` (first own turns, no
    threat, no tenpai option) the mechanical key orders the whole candidate
    set; otherwise a contiguous EV band of width ``eps`` is re-ordered by
    :func:`belief.blocks.mechanical_key`.

    ``shape_tenpai`` (M2) lets the shape key order an all-tenpai band; at
    ``False`` those bands keep the pre-M2 order (M1a A/B).

    ``dora_value`` adds the book's value-tile tie-break: when keeping a dora /
    functional yakuhai is not materially worse in raw EV (``dora_tie_eps``),
    candidates that discard a value tile are ranked after candidates that keep
    it.  This is what fixes 760060 East 2 step 13 (keep Chun dora, discard 2m)
    without inventing a point bonus.
    """
    ordered = sorted(opts, key=lambda r: -float(r.get("ev") or 0.0))
    use_hiso = (EV_HISO_TIEBREAK if hiso_tiebreak is None
                else bool(hiso_tiebreak))
    # M22: the block-integrity ordering of a developing EV band.
    _use_block = (EV_BLOCK_TIEBREAK if block_tiebreak is None
                  else bool(block_tiebreak))
    # The M13 key composes the book's isolated-first rule with exact ukeire.
    # It is only a tie-band/early-mode key and never mixes with the explicitly
    # requested value-tile / wall / kokushi overlays.
    hiso_ok = (use_hiso and not dora_value and not wall_tiebreak
               and not kokushi_attempt and not shape_tiebreak)
    value_override = False
    if dora_value and opts:
        keep = [r for r in opts
                if not bool((r.get("block") or {}).get("value_tile"))]
        cut = [r for r in opts
               if bool((r.get("block") or {}).get("value_tile"))]
        if keep and cut:
            best_keep = max(float(r.get("ev") or 0.0) for r in keep)
            best_cut = max(float(r.get("ev") or 0.0) for r in cut)
            value_override = best_keep >= (best_cut - float(dora_tie_eps))

    def _key(r):
        # The value-tile preference is already encoded in the block rank
        # (isolated dora/yakuhai move one rank later); this key only orders
        # the mechanical tile logic.  The override flag below is a reporting
        # fact, not a global bucket: a genuine weaker candidate must not jump
        # ahead of a stronger block shape just because it keeps a dora.
        mech = blocks.mechanical_key(r)
        if wall_tiebreak:
            tb = r.get("tiebreak") or {}
            kind = str(tb.get("kind") or "general")
            ws = float(tb.get("wall_support") or 0.0)
            wr = float(r.get("p_win") or 0.0)
            if kind == "tenpai":
                base = (-wr, -ws, mech)
            elif kind in ("chiitoi", "kokushi"):
                base = (-ws, -wr, mech)
            else:
                base = (*mech, -ws)
        else:
            base = mech
        if kokushi_attempt and early_mode:
            th = blocks._TERMINAL_HONOUR
            pen = 1 if int(r.get("tile", -1)) in th else 0
            return (pen, base)
        return base

    all_shape_ev = bool(opts) and all(
        r.get("shape_ev") is not None for r in opts)

    def _band_key(r):
        """The key that orders an EV tie band (shape / wall / mechanical).

        The explicit overlays keep their documented precedence: when the wall,
        value-tile or kokushi policy is requested the shape key must not
        silently take over.  (Before M2 this could only happen with
        ``BELIEF_SHAPE=1``; now that the shape key is the default the guard is
        load-bearing for the product overlay switches.)
        """
        if (shape_tiebreak and r.get("shape")
                and not (wall_tiebreak or dora_value or kokushi_attempt)):
            return shapes.tiebreak_key(
                r, use_lookahead=all_shape_ev,
                fallback=str(shape_fallback),
                block_first=bool(_use_block))
        return _key(r)

    # ``mech`` is the **pure** mechanical audit order; the band key may be the
    # shape key, but the ledger's ``mechanical_top1`` must stay comparable to
    # the pre-M1 runs.
    mech = sorted(list(opts or []), key=blocks.mechanical_key)
    mech_rank = {id(r): i + 1 for i, r in enumerate(mech)}
    out = []
    i = 0
    applied = False
    tie_sizes = []
    riichi_ties = 0

    def _pure_riichi_tie(group) -> bool:
        """Identical wait + value under a *new* riichi: a pure defense tie.

        c1b2 is the canonical case: 3s and 6s both leave a 7m kanchan, the
        same yaku/dora and (within 2 %) the same win payment.  The raw EV
        difference is noise; the book chooses 3s because it creates fewer suji
        for the opponents and is less central.  A genuine wait/value
        difference is never reordered by this rule.
        """
        if len(group) < 2:
            return False
        if not all(bool(r.get("tenpai")) and bool(r.get("riichi_action"))
                   and str(r.get("mode")) == "riichi" for r in group):
            return False
        waits = {tuple(sorted(int(k) for k in (r.get("waits") or [])))
                 for r in group}
        if len(waits) != 1:
            return False
        w = next(iter(waits))
        if not w:
            return False
        ron = [float(r.get("win_ron_payment") or 0.0) for r in group]
        tsu = [float(r.get("win_tsumo_payment") or 0.0) for r in group]
        for vals in (ron, tsu):
            hi = max(vals)
            if hi - min(vals) > max(50.0, 0.02 * abs(hi)):
                return False
        return True

    def _riichi_key(r, group):
        danger = float((r.get("immediate") or {}).get("p_any") or 0.0)
        suji = _riichi_suji_count(int(r.get("tile", -1)))
        cent = _tile_centrality(int(r.get("tile", -1)))
        mech = blocks.mechanical_key(r)
        if any(int(x.get("n_threats") or 0) > 0 for x in group):
            return (danger, suji, cent, mech)
        return (suji, cent, mech)

    def _wall_sel(r):
        kind = str((r.get("tiebreak") or {}).get("kind") or "")
        if kind == "tenpai":
            return "tenpai_win"
        if kind == "chiitoi":
            return "chiitoi_wall"
        if kind == "kokushi":
            return "kokushi_wall"
        return "wall"

    if early_mode and early_whole_set:
        # Functional-yakuhai exception (760060 E1 step 13): the book's
        # whole-set early order is intentional because the EV under-prices a
        # live yakuhai plan.  Keep the pre-M21.2 order for this narrow case.
        applied = True
        ordered = sorted(list(opts or []), key=_band_key)
        for t, r in enumerate(ordered):
            r["rank"] = t + 1
            r["tie_size"] = len(ordered)
            r["tie_rank"] = t + 1
            r["mechanical_rank"] = mech_rank.get(id(r))
            if kokushi_attempt and t == 0:
                r["selected_by"] = "kokushi_early"
            elif wall_tiebreak and t == 0:
                r["selected_by"] = _wall_sel(r)
            elif value_override and t == 0:
                r["selected_by"] = "value_early"
            else:
                r["selected_by"] = "mechanical_early"
        out = ordered
        i = len(ordered)
    elif early_mode:
        # M21.2: order each **EV band** by the early mechanical/shape key, not
        # the whole candidate set.  The whole-set sort was the source of the
        # 47 served picks >100 points below EV-best (max 891 on a 1-shanten
        # hand); the mechanical/shape order is still used inside the tie band.
        ordered = sorted(list(opts or []),
                         key=lambda r: -float(r.get("ev") or 0.0))
        out = []
        i = 0
        while i < len(ordered):
            ev0 = float(ordered[i].get("ev") or 0.0)
            j = i + 1
            while j < len(ordered) and abs(
                    float(ordered[j].get("ev") or 0.0) - ev0) <= float(eps):
                j += 1
            group = ordered[i:j]
            if len(group) > 1:
                group = sorted(group, key=_band_key)
                applied = True
                tie_sizes.append(len(group))
            for t, r in enumerate(group):
                r["rank"] = len(out) + t + 1
                r["tie_size"] = len(group)
                r["tie_rank"] = t + 1
                r["mechanical_rank"] = mech_rank.get(id(r))
                if t == 0 and len(group) > 1:
                    if kokushi_attempt:
                        r["selected_by"] = "kokushi_early"
                    elif wall_tiebreak:
                        r["selected_by"] = _wall_sel(r)
                    elif value_override:
                        r["selected_by"] = "value_early"
                    else:
                        r["selected_by"] = "mechanical_early"
                elif t > 0:
                    r["selected_by"] = "mechanical_early"
                else:
                    r["selected_by"] = "ev"
            out.extend(group)
            i = j
        i = len(ordered)
    while i < len(ordered):
        ev0 = float(ordered[i].get("ev") or 0.0)
        j = i + 1
        while j < len(ordered) and abs(
                float(ordered[j].get("ev") or 0.0) - ev0) <= float(eps):
            j += 1
        group = ordered[i:j]
        riichi_group = _pure_riichi_tie(group)
        # M2: a shape tie-break must also be able to order an **all-tenpai**
        # band (the claim's post-discard choice is exactly that: two tenpai
        # discards with the same EV).  Without the shape key -- or with
        # ``shape_tenpai=False`` for the A/B -- the old behaviour is kept.
        active = (len(group) > 1
                  and (wall_tiebreak
                       or (shape_tiebreak and shape_tenpai)
                       or any(not bool(r.get("tenpai")) for r in group)))
        if riichi_group:
            group = sorted(group, key=lambda r: _riichi_key(r, group))
            applied = True
            tie_sizes.append(len(group))
            riichi_ties += 1
        elif active:
            group = sorted(group, key=(blocks.hiso_key if hiso_ok else _band_key))
            applied = True
            tie_sizes.append(len(group))
        for t, r in enumerate(group):
            r["rank"] = len(out) + t + 1
            r["tie_size"] = len(group)
            r["tie_rank"] = t + 1
            r["mechanical_rank"] = mech_rank.get(id(r))
            if riichi_group:
                r["selected_by"] = ("riichi_safe" if t == 0
                                    else "riichi_tie")
            elif active:
                top = group[0] if group else None
                top_keeps = (top is not None
                             and not bool((top.get("block") or {}).get(
                                 "value_tile")))
                if value_override and t == 0 and top_keeps:
                    r["selected_by"] = "value_tile"
                elif wall_tiebreak and t == 0 and top is not None:
                    r["selected_by"] = _wall_sel(top)
                elif shape_tiebreak:
                    r["selected_by"] = ("shape_lookahead"
                                        if top is not None
                                        and top.get("shape_ev") is not None
                                        else "shape")
                elif hiso_ok:
                    r["selected_by"] = "hiso_tie"
                else:
                    r["selected_by"] = "mechanical"
            else:
                r["selected_by"] = "ev"
        out.extend(group)
        i = j
    # M14 display contract: ``rank`` is the served order (EV band + tile
    # logic, or the early book order); ``ev_rank`` is the pure raw-EV rank.
    # The panel keeps the served pick first and sorts the alternatives by
    # ``ev_rank``, so the EV column is honest without changing the decision.
    for ev_i, r in enumerate(sorted(
            out, key=lambda r: (-float(r.get("ev") or 0.0),
                                int(r.get("rank") or 10 ** 9)))):
        r["ev_rank"] = ev_i + 1
    top = out[0] if out else None
    mech_top = mech[0] if mech else None
    if early_mode:
        objective = ("early_kokushi" if kokushi_attempt else
                     "early_wall" if wall_tiebreak else
                     "early_value" if value_override else "early_mechanical")
    else:
        objective = ("points+wall" if wall_tiebreak else
                     "points+value" if value_override else
                     "points+shape" if shape_tiebreak else
                     "points+mechanical")
    ranking = {
        "objective": objective,
        "epsilon": float(eps),
        "dora_tie_eps": float(dora_tie_eps),
        "dora_value": bool(dora_value),
        "value_override": bool(value_override),
        "wall_tiebreak": bool(wall_tiebreak),
        "kokushi_attempt": bool(kokushi_attempt),
        "early_mechanical": bool(early_mode),
        "hiso": bool(hiso_ok),
        "shape": bool(shape_tiebreak),
        "shape_tenpai": bool(shape_tiebreak and shape_tenpai),
        "shape_lookahead": bool(EV_SHAPE_LOOKAHEAD),
        "riichi_tie_breaks": int(riichi_ties),
        "applied": bool(applied or value_override),
        "tie_sizes": tie_sizes,
        "top1": (None if top is None else {
            "tile": int(top.get("tile", -1)),
            "ev": float(top.get("ev") or 0.0),
            "selected_by": top.get("selected_by"),
            "tie_size": int(top.get("tie_size") or 1),
            "breaks": ((top.get("block") or {}).get("breaks")),
            "value_tile": bool((top.get("block") or {}).get("value_tile")),
        }),
        "mechanical_top1": (None if mech_top is None else {
            "tile": int(mech_top.get("tile", -1)),
            "breaks": ((mech_top.get("block") or {}).get("breaks")),
        }),
        "wall_top1": (None if top is None else {
            "tile": int(top.get("tile", -1)),
            "kind": ((top.get("tiebreak") or {}).get("kind")),
            "wall_support": ((top.get("tiebreak") or {}).get("wall_support")),
            "win_rate": ((top.get("tiebreak") or {}).get("win_rate")),
        }),
        "top1_breaks_block": bool(
            top is not None
            and int((top.get("block") or {}).get("break_rank") or 0) >= 2),
        "note": ("early-game tile-logic mode orders every candidate; the EV "
                 "values are unchanged" if early_mode else
                 "within the EV band the mechanical tile-logic key decides; "
                 "the EV values are unchanged"),
    }
    if value_override:
        ranking["note"] += ("; a dora/value tile is kept because the raw EV "
                            "cost is inside the dora tie band")
    if riichi_ties:
        ranking["note"] += ("; an identical-wait riichi tie prefers the "
                            "discard that creates fewer suji and is less "
                            "central (measured danger first when a threat "
                            "exists)")
    return out, ranking


def _wall_tiebreak_context(o: dict, M, view: dict, post: dict,
                           seat: int, tenpai: bool,
                           p_win) -> dict:
    """Belief-network wall support for one candidate (M12.3e).

    The needed types are the waits (tenpai), the chiitoi singles (the tiles
    still needing a pair), the missing kokushi terminals/honours, or the
    shanten-improving tiles of a general hand.  ``M[:, 3]`` is the belief
    network's expected hidden-wall count; the public hypergeometric tail is
    kept alongside it so a serving path without a model still has a value.
    """
    special = o.get("special_after")
    needed = []
    try:
        counts = effective_hand(post, int(seat))
        if tenpai and o.get("waits"):
            needed = [int(k) for k in o["waits"]]
            kind = "tenpai"
        elif special == "chiitoi":
            needed = [int(k) for k in range(34) if int(counts[k]) == 1]
            kind = "chiitoi"
        elif special == "kokushi":
            th = blocks._TERMINAL_HONOUR
            missing = [int(k) for k in th if int(counts[k]) <= 0]
            if not any(int(counts[k]) >= 2 for k in th):
                single = [int(k) for k in th if int(counts[k]) == 1]
                missing = missing + single[:1]
            needed = sorted(set(missing))
            kind = "kokushi"
        else:
            needed = [int(k) for k in (o.get("improving") or [])]
            kind = "general"
    except Exception:                    # pragma: no cover - defensive
        needed, kind = [], "unknown"
    wall = 0.0
    if M is not None and needed:
        try:
            Mm = np.asarray(M, dtype=np.float64)
            wall = float(sum(float(Mm[k, 3]) for k in needed
                             if 0 <= int(k) < Mm.shape[0]))
        except Exception:                # pragma: no cover - defensive
            wall = 0.0
    try:
        ws = wait_stats(view, needed) if needed else {}
    except Exception:                    # pragma: no cover - defensive
        ws = {}
    return {
        "kind": kind,
        "needed": [int(k) for k in needed],
        "wall_support": float(wall),
        "expected_wall_base": float(ws.get("expected_wall") or 0.0),
        "p_at_least_one": float(ws.get("p_at_least_one") or 0.0),
        "win_rate": (None if p_win is None else float(p_win)),
        "special": special,
    }


def _shape_context(snap: dict, seat: int) -> dict:
    """Functional honours, dora types and retained aka for the shape layer."""
    meta = snap.get("round_meta") or [0] * 8
    oya = int(meta[3]) if len(meta) > 3 else 0
    bakaze = int(meta[1]) if len(meta) > 1 else 0
    yak = {27 + (int(seat) - oya) % 4, 27 + bakaze, 31, 32, 33}
    dora = []
    for ind in snap.get("dora_revealed") or ():
        try:
            t = int(ind) % 34
        except (TypeError, ValueError):
            continue
        if t < 27:
            dora.append((t // 9) * 9 + (t % 9 + 1) % 9)
        elif t < 31:
            dora.append(27 + ((t - 27) + 1) % 4)
        else:
            dora.append(31 + ((t - 31) + 1) % 3)
    row = (snap.get("concealed_counts37") or [{}] * 4)[int(seat)]
    aka = []
    for red, normal in ((34, 4), (35, 13), (36, 22)):
        n = 0
        for key in (str(red), red):
            try:
                n = int(dict(row).get(key, 0) or 0)
            except (TypeError, ValueError):
                n = 0
            if n:
                break
        if n:
            aka.append(normal)
    return {"yakuhai_types": tuple(sorted(yak)),
            "dora_types": tuple(sorted(set(dora))),
            "aka_types": tuple(aka),
            "melds": tuple((str(k), tuple(int(t) for t in ts))
                           for k, ts in
                           ((snap.get("melds") or [[]] * 4)[int(seat)]
                            or ()))}


def _early_yakuhai_plan(opts: list, mode: str | None = None) -> bool:
    """M24: does a yaku plan unlock the early **whole-set** book order?

    ``mode`` (default :data:`EV_EARLY_YAKUHAI`) is the A/B switch:

    * ``any``    -- any candidate projecting a yakuhai plan (the M20 shipped
      rule).  One alternative that merely *keeps* the honour pair takes the
      whole decision off the EV order; the 2026-11-24 dora-8p case served
      EV #5 that way (374 points, 29 %, below the EV-best 1p).
    * ``served`` -- only when the top-EV candidate projects the plan, i.e. the
      hand actually wants the honour rather than having it as one option.
    * ``off``    -- never; the early mode still orders each EV band.

    A plan is a *label* from :mod:`belief.yaku_potential`
    (``value_plan`` / ``value_plan_family``), never a measured probability.
    """
    m = str(EV_EARLY_YAKUHAI if mode is None else mode).lower()
    rows = list(opts or [])

    def _is(row: dict) -> bool:
        hv = row.get("hand_value") or {}
        fam = str(hv.get("value_plan_family") or "").lower()
        plan = str(hv.get("value_plan") or "").lower()
        return "yakuhai" in fam or "yakuhai" in plan

    if m in ("off", "0", "none", "never") or not rows:
        return False
    if m in ("served", "best", "top"):
        best = max(rows, key=lambda r: float(r.get("ev") or -1e18))
        return bool(_is(best))
    return any(_is(r) for r in rows)


def evaluate_discards(snap: dict, view: dict, M, seat: int, *, model,
                      mode: str | None = None,
                      plan_probs: dict | None = None,
                      dora_value: bool = False,
                      dora_tie_eps: float = DORA_TIE_EPS,
                      fine_tables: bool = False,
                      fine_consistent: bool | None = None,
                      fine_bins: bool | None = None,
                      kokushi_early: bool = False,
                      wall_tiebreak: bool = False,
                      hiso_tiebreak: bool | None = None,
                      ev_value_level: bool | None = None,
                      ev_value_plan_class: bool | None = None,
                      ev_block_tie: bool | None = None,
                      reach_mode: str | None = None,
                      call_mix: bool | None = None,
                      value_level_anchor: str | None = None,
                      value_level_lambda: float | None = None,
                      **kw) -> dict:
    """Per-candidate push EV + the fold-policy EV for one decision.

    The value term is added here, not in :func:`ev_discard`: each candidate's
    :func:`belief.handvalue.value_potential` is computed once (a cheap rules
    projection of dora / aka / yaku archetype), the **mean** projected win
    value across the candidate set is subtracted, and the zero-mean difference
    is passed as ``value_delta``.  That keeps the calibrated EV *level* (an
    average-value hand is priced exactly as before) while making the ranking
    ``value_delta`` keeps the calibrated EV *level* (an
    average-value hand is priced exactly as before) while making the ranking
    dora/aka-aware: a discard that keeps the aka or the dora-heavy shape gains
    points, one that throws them away loses points -- and if the dora blocks the
    hand badly enough, the speed/safety gain still wins.

    ``plan_probs`` (M8.6 Phase C) maps yaku family -> ``P(family present in the
    winning hand | this hand wins)`` for the observer's own hand.  It replaces
    the tile-distance credibility in the value projection; ``None`` keeps the
    proxy, so every pre-Phase-C caller is unchanged.
    """
    seat = int(seat)
    tie_eps = float(kw.pop("tie_eps", EV_TIE_EPS))
    # When the value-tile overlay is off, pass an empty dora map: the block
    # analysis stays byte-identical to the pre-M12.3 output and we skip the
    # indicator/aka lookup on the hot path.
    dora_counts = None if dora_value else {}
    do = ownhand.discard_options(snap, seat, r34=view["r34"],
                                 dora_counts=dora_counts,
                                 value_tiles=bool(dora_value))
    if not do.get("available"):
        return do
    vps = []
    posts = []
    post_views = []
    shape_profs = []
    shape_on = bool(EV_SHAPE_TIEBREAK or EV_SHAPE_LOOKAHEAD)
    closed_hand = bool(do.get("closed"))
    shape_ctx = (_shape_context(snap, seat) if shape_on else None)
    vcal = getattr(model, "value_cal", None)
    for o in do["options"]:
        post = ownvalue.post_discard_snapshot(snap, seat, int(o["tile"]),
                                             red=bool(o.get("is_red")))
        pv = public_view(post, seat)
        posts.append(post)
        post_views.append(pv)
        prof = None
        if shape_ctx is not None:
            v13 = ownhand.effective_hand(post, seat)
            if int(v13.sum()) == 13:
                prof = shapes.shape_summary(
                    v13, list(pv.get("r34") or []), closed=closed_hand,
                    quality=bool(EV_SHAPE_QUALITY),
                    budget_s=float(SHAPE_QUALITY_BUDGET), **shape_ctx)
        shape_profs.append(prof)
        vps.append(handvalue.value_potential(
            post, pv, seat, shanten=o.get("shanten"), mode=mode,
            value_calibration=vcal, plan_cred=plan_probs,
            dora_value=bool(dora_value),
            turn=int(o.get("turn") or 0)))
    # M1b: the exact two-step shape score.  It is a separate column; the EV
    # values are untouched.  Only closed, 14-tile hands and no threat (the
    # book's domain); the budget keeps a pathological hand from stalling.
    shape_scores = {}
    shape_look_meta = {}
    if EV_SHAPE_LOOKAHEAD and shape_ctx is not None and closed_hand:
        threats_now = defense.threats(snap, seat)
        if not any(bool(x.get("is_threat")) for x in threats_now):
            v14 = ownhand.effective_hand(snap, seat)
            if int(v14.sum()) == 14:
                try:
                    lk = two_step.candidate_scores(
                        v14, list(view.get("r34") or []), closed=True,
                        top_k=SHAPE_LOOKAHEAD_TOP_K,
                        max_seconds=SHAPE_LOOKAHEAD_BUDGET, **shape_ctx)
                    shape_scores = dict(lk.get("scores") or {})
                    shape_look_meta = {k: lk.get(k) for k in (
                        "n_scored", "budget_hit", "type_order")}
                except Exception:         # pragma: no cover - defensive
                    shape_scores = {}
                    shape_look_meta = {"error": True}
    values = [float(v["value_ron"]) for v in vps]
    # The EV applies the yaku-plan difference only.  Dora / aka are already
    # priced by the measured ``win_payment`` table (``dora_class``); adding the
    # total projection as well double-counted them.  The total delta is kept
    # on the row for the panel's value badge.
    yaku_values = [float(v.get("value_ron_yaku", v["value_ron"]))
                   for v in vps]
    mean_value = (sum(values) / len(values)) if values else 0.0
    mean_yaku = (sum(yaku_values) / len(yaku_values)) if yaku_values else 0.0
    # M16 P1: decision-level measured value-class level.  The class cell's
    # *level* is measured (`family|han_bucket|dora`); the dora cell keeps the
    # within-decision variation, so the offset is applied as a scalar (or a
    # shrunk per-candidate blend) and cannot reproduce the M8.6 Phase C
    # per-candidate class contrast unless the caller asks for ``candidate``.
    use_level = (EV_USES_VALUE_LEVEL if ev_value_level is None
                 else bool(ev_value_level))
    # M16 P1b: look the level up under the plan that drives the served value
    # (``win_value_plan``) instead of the legacy highest-``cred*value`` class.
    use_plan_class = (EV_USES_PLAN_CLASS if ev_value_plan_class is None
                      else bool(ev_value_plan_class))
    anchor = str(value_level_anchor or "mean")
    lam = float(VALUE_LEVEL_LAMBDA if value_level_lambda is None
                else value_level_lambda)
    level_offsets, level_meta = [], []
    if use_level and getattr(model, "value_level", None) is not None:
        closed_now = bool(do.get("closed"))
        m_now = mode
        if m_now is None:
            m_now = _mode_of(snap, seat)
        if m_now == "dama":
            m_now = "closed" if closed_now else "open"
        dealer_now = _dealer(snap, seat)
        honba_now = (_honba(snap) if kw.get("honba") is None
                     else int(kw["honba"]))
        pot_now = (_pot(snap) if kw.get("pot") is None else int(kw["pot"]))
        for o, vp in zip(do["options"], vps):
            if use_plan_class:
                vc = handvalue.plan_class(vp.get("value_plan_family"),
                                          vp.get("value_plan_han"),
                                          vp.get("dora_class"))
                ckey = "plan"
            else:
                vc = (vp.get("realistic_class") if EV_USES_REALISTIC_CLASS
                      else vp.get("value_class"))
                ckey = "value"
            sh = o.get("shanten")
            try:
                off, meta = model.value_level(
                    4 if sh is None else int(sh),
                    _ukeire_bin(o.get("ukeire")), int(o.get("turn") or 0),
                    str(m_now), bool(dealer_now),
                    dora_class=vp.get("dora_class"), value_class=vc,
                    honba=honba_now, pot=pot_now, class_key=ckey)
            except Exception:             # pragma: no cover - defensive
                off, meta = 0.0, {"available": False}
            level_offsets.append(float(off))
            level_meta.append({**dict(meta or {}), "anchor": anchor,
                               "lambda": lam, "class": vc,
                               "class_key": ckey})
    else:
        level_offsets = [0.0] * len(vps)
        level_meta = [{"available": False, "anchor": anchor,
                       "lambda": lam,
                       "class": (handvalue.plan_class(
                           vp.get("value_plan_family"),
                           vp.get("value_plan_han"), vp.get("dora_class"))
                           if use_plan_class else vp.get("value_class")),
                       "class_key": ("plan" if use_plan_class else "value")}
                      for vp in vps]
    if not use_level:
        level_applied = [0.0] * len(level_offsets)
    elif anchor == "candidate":
        level_applied = list(level_offsets)
    elif anchor == "max":
        top = max(level_offsets) if level_offsets else 0.0
        level_applied = [float(top)] * len(level_offsets)
    elif anchor == "blend":
        level_applied = [lam * x for x in level_offsets]
    else:                                  # "mean" (default)
        avg = (sum(level_offsets) / len(level_offsets)
               if level_offsets else 0.0)
        level_applied = [float(avg)] * len(level_offsets)
    for meta, applied in zip(level_meta, level_applied):
        meta["applied"] = float(applied)
    # M26: the split is served only when the *decision* hand is noten.  A
    # tenpai 14-tile hand has at least one option that keeps tenpai; its
    # break alternative must keep the coarse develop cell (``c2f``).
    decision_tenpai = any(bool(o.get("tenpai")) for o in do["options"])
    opts = []
    for idx, (o, vp, val, yval, post, pv) in enumerate(
            zip(do["options"], vps, values, yaku_values, posts, post_views)):
        oy = (vp or {}).get("open_yaku") or {}
        if do.get("closed"):
            yn = "closed"
        elif oy.get("status") == "none":
            yn = "none"
        else:
            yn = _yaku_need_bin(oy.get("need"))
        fine_kw = ({"fine_tables": True,
                    "ukeire_fine": _ukeire_fine(o.get("ukeire_unseen")),
                    "block_bin": o.get("block_key_after"),
                    "yaku_need": yn,
                    "fine_consistent": fine_consistent,
                    "fine_bins": fine_bins} if fine_tables else {})
        r = ev_discard(snap, view, M, seat, int(o["tile"]),
                       red=bool(o.get("is_red")), model=model, mode=mode,
                       policy="push", value_delta=yval - mean_yaku,
                       value_level_delta=level_applied[idx],
                       value_level_meta=level_meta[idx],
                       structure=o, post=post, post_view=pv,
                       hand_value=vp, reach_mode=reach_mode,
                       call_mix=call_mix,
                       dev_split_ok=not decision_tenpai,
                       **fine_kw, **kw)
        hv = dict(r.get("hand_value") or {})
        hv["delta_points"] = float(val - mean_value)
        hv["yaku_delta_points"] = float(yval - mean_yaku)
        hv["dora_delta_points"] = float(hv["delta_points"]
                                        - hv["yaku_delta_points"])
        r["hand_value"] = hv
        r["value_level"] = dict(level_meta[idx])
        r["families"] = o.get("families")
        r["waits_defined"] = bool(o.get("waits_defined"))
        # M1: shape facts + the optional two-step score.  Both are diagnostics
        # unless the shape key is on (the default); ``BELIEF_SHAPE=0`` keeps
        # them as columns but restores the M12/M13 order.  The EV values are
        # untouched.
        prof = shape_profs[idx] if idx < len(shape_profs) else None
        r["shape"] = prof
        if shape_scores:
            folded = ownhand.fold_tile(int(o["tile"]))
            r["shape_ev"] = shape_scores.get(folded)
        else:
            r["shape_ev"] = None
        r["option_key"] = o.get("key")
        # M12.3: the value-tile flag is already carried by ``block``; keep the
        # active overlay on the row so the panel can explain the ranking.
        r["dora_value"] = bool(dora_value)
        if wall_tiebreak:
            r["tiebreak"] = _wall_tiebreak_context(
                o, M, view, post, seat, bool(r.get("tenpai")),
                r.get("p_win"))
        # M10.1: the structural option (wait set / furiten / shanten) is
        # public and lets the call model price the same discard under riichi
        # without recomputing ``discard_options``.
        r["structure"] = o
        opts.append(r)
    eps = float(tie_eps)
    ko = {}
    if kokushi_early and do.get("closed"):
        try:
            ko = blocks.kokushi_policy(
                ownhand.effective_hand(snap, seat), r34=view["r34"],
                turn=int(opts[0].get("turn") or 0) if opts else None)
        except Exception:                # pragma: no cover - defensive
            ko = {}
    # A hand that already has five block units is developed enough that the
    # measured EV is the primary order; the early book/shape order is for
    # hands that are still choosing their blocks.  The shape/mechanical key
    # then only orders the EV tie band (the normal path below).
    #
    # Exception: a functional-yakuhai plan (e.g. the double-East pair in
    # 760060 E1) is a `yakuhai_potential` hand where the no-call EV is known
    # to under-price the honour (M14 L4 calibration); the early
    # order stays there.  The shape of the hand is developed, but the EV is
    # not the right value truth for that plan.
    # M24: the whole-set book route (see `_early_yakuhai_plan`).
    yakuhai_plan = _early_yakuhai_plan(opts)
    five_blocks_count = bool(any(blocks.five_block_confirmed(r) for r in opts))
    five_blocks_quality = bool(any(blocks.five_block_quality_ok(r)
                                   for r in opts))
    five_blocks = bool(five_blocks_quality and not yakuhai_plan)
    early = bool(
        EV_EARLY_MECHANICAL and opts
        and not five_blocks
        and not any(bool(r.get("tenpai")) for r in opts)
        and int(opts[0].get("turn") or 0) <= EV_EARLY_TURN_MAX
        and all(int(r.get("n_threats") or 0) == 0 for r in opts)
        and all(str(r.get("mode") or "closed") == "closed" for r in opts))
    opts, ranking = _tie_rank_rows(
        opts, eps, early_mode=early, early_whole_set=bool(yakuhai_plan),
        dora_value=bool(dora_value),
        dora_tie_eps=float(dora_tie_eps),
        kokushi_attempt=bool(ko.get("attempt")),
        wall_tiebreak=bool(wall_tiebreak),
        hiso_tiebreak=hiso_tiebreak,
        shape_tiebreak=bool(EV_SHAPE_TIEBREAK),
        shape_tenpai=bool(EV_SHAPE_TENPAI),
        block_tiebreak=(EV_BLOCK_TIEBREAK if ev_block_tie is None
                        else bool(ev_block_tie)),
        shape_fallback=str(SHAPE_FALLBACK))
    if ko:
        ranking["kokushi"] = ko
    ranking["block_tiebreak"] = bool(
        EV_BLOCK_TIEBREAK if ev_block_tie is None else ev_block_tie)
    ranking["five_blocks"] = bool(five_blocks)
    ranking["five_blocks_count"] = bool(five_blocks_count)
    ranking["five_blocks_quality"] = bool(five_blocks_quality)
    ranking["five_blocks_yakuhai_exempt"] = bool(yakuhai_plan)
    ranking["hiso"] = bool(
        EV_HISO_TIEBREAK if hiso_tiebreak is None else hiso_tiebreak)
    fold = fold_discard(snap, view, M, seat, model=model, mode=mode,
                        reach_mode=reach_mode, call_mix=call_mix, **kw)
    return {
        "available": True, "options": opts, "fold": fold,
        "best": opts[0] if opts else None,
        "ranking": ranking,
        "value_level": {
            "enabled": bool(use_level), "anchor": anchor, "lambda": lam,
            "offsets": [float(x) for x in level_offsets],
            "applied": [float(x) for x in level_applied],
            "candidates": level_meta,
        },
        "note": "push EV is per candidate discard; fold EV is a stated "
                "policy over the safest tile and is flagged counterfactual. "
                "Within an EV tie the M12 mechanical tile-logic key orders "
                "the candidates; the EV values are unchanged. All hazards are "
                "observational (human continuation), not causal effects.",
    }
