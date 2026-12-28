"""The canonical M6.2 danger stack: one order, shared by evaluation and serving.

M6.1 had the ordering spread over two implementations, with the per-regime
calibration maps applied at different points.  That is how a calibration map
ended up running *after* the rule masks -- resurrecting cells the rules had set
to exactly zero -- and how the fitted ``deal`` map got composed with itself.

The order enforced here is::

    raw head probabilities
      -> per-regime wait / legal-ron maps (+ ron shrinkage)
      -> riichi legal-ron rule override
      -> structured product   p_tenpai * p_wait|tenpai * p_ron|wait
      -> per-regime deal map
      -> prior-shift / level correction (EM, unlabeled target inputs)
      -> rule masks (dead tile, public permanent furiten, target actor)
      -> final clip

The rule masks come **last** and are exact: no learned map may resurrect a
cell the Mahjong rules forbid.
"""

from __future__ import annotations

import numpy as np

from .calibration import apply_log_odds
from .prior_shift import REGIMES, TURN_BIN_NAMES, shift_matrix

__all__ = ["apply_danger_stack"]


def _blocked(shape, dead, furiten, actor, wait_support):
    """Boolean mask of cells a rule forbids, broadcast to ``shape``."""
    out = np.zeros(shape, dtype=bool)
    if dead is not None:
        out |= np.broadcast_to(np.asarray(dead, dtype=bool)[..., None, :],
                               shape)
    if furiten is not None:
        out |= np.broadcast_to(np.asarray(furiten, dtype=bool), shape)
    if actor is not None:
        out |= np.broadcast_to(np.asarray(actor, dtype=bool)[..., None],
                               shape)
    if wait_support is not None:
        out |= np.broadcast_to(~np.asarray(wait_support, dtype=bool)[..., None],
                               shape)
    return out


def apply_danger_stack(*, p_ten, p_wait_cond, p_ron, regimes, dead=None,
                       furiten=None, actor=None, wait_support=None,
                       ron_override=None, calibrate=None, level=None,
                       turn_bin=None, grid=None, dealer=None, honba=0,
                       calibrate_grid=None, pay_tail=None) -> dict:
    """Apply the full calibration stack to raw head probabilities.

    Parameters
    ----------
    p_ten : ``(..., 3)`` tenpai probabilities (rule overrides already applied)
    p_wait_cond : ``(..., 3, 34)`` P(wait | tenpai) raw
    p_ron : ``(..., 3, 34)`` P(legal ron | wait) raw
    regimes : ``(..., 3)`` array of ``"riichi"`` / ``"open"`` / ``"concealed"``
    dead, furiten, actor, wait_support : rule masks (broadcastable)
    ron_override : optional ``(..., 3, 34)`` bool, forced to 1 after the ron map
    calibrate : optional ``callable(p, head, regime) -> p``
    level : optional prior-shift spec (``prior_shift.json``)
    turn_bin : optional ``(...,)`` public turn bin for the level spec
    grid : optional ``(..., 3, 34, 24)`` **conditional (han, fu) grid**
        probabilities (Milestone 7.1).  ``dealer`` (..., 3) bool selects the
        score-table column; ``honba`` is a public scalar applied here and is
        never a model input; ``calibrate_grid`` is ``callable(p_grid, key)``
        with ``key = "<regime>|<dealer|nondealer>"`` (the calibrator falls back
        to ``"<regime>"`` and then ``"global"``); ``pay_tail`` overrides
        ``payments.HAN_TAIL_*`` (the refitted ``8+`` sub-distribution).

    Returns ``{"wait", "p_wait_cond", "p_ron", "p_wait", "deal", "shift"}``,
    plus ``grid``, ``pay_pmf``, ``pays``, ``e_pay`` (honba-free),
    ``e_pay_eff`` (with the honba term), ``p_mangan_plus`` (score class),
    ``p_mangan_plus_han``, ``loss`` (``(..., 3, 34)``) and ``loss_any``
    (``(..., 34)``) when ``grid`` is given.

    Honba is awarded **once**, to the first roner in turn order (Majsoul's
    rule, which the M7.0 validation measured: the first winner takes the
    sticks).  With ``z = 0,1,2`` = shimocha / toimen / kamicha, i.e. turn order
    after the observer's discard, the expected honba term for opponent ``z`` is
    ``300 * honba * prod_{z' < z} (1 - p_deal[z'])`` -- the same cross-opponent
    independence approximation the ``p_any`` product already uses.  The riichi
    pot (``kyoutaku``) is never part of the observer's loss.
    """
    p_ten = np.asarray(p_ten, dtype=np.float64)
    p_w = np.array(p_wait_cond, dtype=np.float64, copy=True)
    p_r = np.array(p_ron, dtype=np.float64, copy=True)
    reg = np.asarray(regimes)
    if reg.shape != p_ten.shape:
        raise ValueError(f"regimes {reg.shape} vs tenpai {p_ten.shape}")
    if calibrate is not None:
        # every head map is an elementwise function of one probability, so the
        # per-regime maps can be applied to the whole array and selected with
        # np.where -- this keeps the code shape-agnostic (one position or a
        # batch) without advanced-index gymnastics
        for head, arr in (("wait", p_w), ("ron", p_r)):
            for name in REGIMES:
                sel = (reg == name)[..., None]
                if not sel.any():
                    continue
                arr = np.where(sel, calibrate(arr, head, name), arr)
            if head == "wait":
                p_w = arr
            else:
                p_r = arr
    if ron_override is not None:
        p_r = np.where(np.asarray(ron_override, dtype=bool), 1.0, p_r)
    p_wait = p_ten[..., None] * p_w
    deal = p_wait * p_r
    if calibrate is not None:
        # the deal head may be keyed by "<regime>|<turn_bin>" (M6.2); the
        # calibrator falls back to the per-regime map when a composite key is
        # absent, so exactly one map is applied per cell
        if turn_bin is not None:
            tb = np.asarray(turn_bin)[..., None, None]
            keys = [(f"{name}|{b}", (reg == name)[..., None] & (tb == b))
                    for name in REGIMES
                    for b in range(len(TURN_BIN_NAMES))]
        else:
            keys = [(name, (reg == name)[..., None]) for name in REGIMES]
        for key, sel in keys:
            if not sel.any():
                continue
            deal = np.where(sel, calibrate(deal, "deal", key), deal)
    shifts = shift_matrix(level, reg, turn_bin) if level else None
    if shifts is not None and np.any(shifts != 0.0):
        deal = apply_log_odds(deal, shifts[..., None])
    blocked = _blocked(deal.shape, dead, furiten, actor, wait_support)
    deal = np.where(blocked, 0.0, deal)
    p_wait = np.where(blocked, 0.0, p_wait)
    p_r = np.where(blocked, 0.0, p_r)
    out = {"wait": p_w, "p_wait_cond": p_w, "p_wait": p_wait, "p_ron": p_r,
           "deal": np.clip(deal, 0.0, 1.0),
           "shift": None if shifts is None else shifts}
    if grid is not None:
        out.update(_payment_stage(
            grid=np.asarray(grid, dtype=np.float64), deal=out["deal"],
            regimes=reg, blocked=blocked, dealer=dealer, honba=honba,
            calibrate_grid=calibrate_grid, pay_tail=pay_tail))
    return out


def _payment_stage(*, grid, deal, regimes, blocked, dealer, honba,
                   calibrate_grid=None, pay_tail=None) -> dict:
    """The Milestone-7.1 stage: calibrated grid -> payment pmf -> E[loss].

    Runs **after** the deal-in level and **before** the rule masks are applied
    to the loss, so a learned map can never resurrect a forbidden cell.  The
    grid is a *conditional* (han, fu) distribution over legal ron; the payment
    pmf is the exact score-table map (no bins), and honba is added once, to the
    earliest roner (see :func:`apply_danger_stack`).
    """
    from .payments import (expected_payment, p_mangan_plus,
                           p_mangan_plus_grid, payment_pmf)

    shape = deal.shape
    d = (np.zeros(shape[:-1], dtype=bool) if dealer is None
         else np.asarray(dealer, dtype=bool))
    dsel = d
    while dsel.ndim > len(shape) - 1:     # a cell-shaped flag -> per opponent
        dsel = dsel[..., 0]
    while dsel.ndim < len(shape) - 1:     # (...,) -> (..., 1)
        dsel = dsel[..., None]
    dflag = np.broadcast_to(dsel[..., None], shape)
    p_grid = np.array(grid, dtype=np.float64, copy=True)
    if calibrate_grid is not None:
        for name in REGIMES:
            for dv in (True, False):
                sel = (regimes == name) & (dsel == dv)
                if not sel.any():
                    continue
                key = f"{name}|{'dealer' if dv else 'nondealer'}"
                p_grid = np.where(sel[..., None, None],
                                  calibrate_grid(p_grid, key), p_grid)
    kw = {}
    if pay_tail:
        kw = {"tail_values": tuple(pay_tail.get("values") or ()),
              "tail_pmf": tuple(pay_tail.get("pmf") or ())}
        if not kw["tail_values"] or not kw["tail_pmf"]:
            kw = {}
    pmf_d, pays_d = payment_pmf(p_grid, True, **kw)
    pmf_n, pays_n = payment_pmf(p_grid, False, **kw)
    pays = np.union1d(pays_d, pays_n)
    ia = np.searchsorted(pays, pays_d)
    ib = np.searchsorted(pays, pays_n)
    # the payment axis is the union of both score tables; each cell takes its
    # own dealer column (dealer payments are 1.5x, so the values differ)
    pmf = np.zeros(shape + (len(pays),), dtype=np.float64)
    for j, c in enumerate(ia):
        pmf[..., c] += np.where(dflag, pmf_d[..., j], 0.0)
    for j, c in enumerate(ib):
        pmf[..., c] += np.where(dflag, 0.0, pmf_n[..., j])
    e_pay = np.where(dflag,
                     expected_payment(pmf_d, pays_d),
                     expected_payment(pmf_n, pays_n))
    # honba once, to the first roner in turn order (z = 0,1,2)
    ones = np.ones(shape[:-2] + (1, shape[-1]), dtype=np.float64)
    cp = np.cumprod(np.concatenate([ones, 1.0 - np.clip(deal, 0.0, 1.0)],
                                   axis=-2), axis=-2)
    h = np.asarray(honba, dtype=np.float64)
    while h.ndim < len(shape) - 1:        # scalar / (n,) -> (..., 1)
        h = h[..., None]
    hterm = np.broadcast_to(h[..., None], shape)
    e_pay_eff = e_pay + 300.0 * hterm * cp[..., :shape[-2], :]
    loss = np.where(blocked, 0.0, np.clip(deal, 0.0, 1.0) * e_pay_eff)
    # ``loss`` is already exactly 0 on every forbidden cell, so the per-tile
    # total is a plain sum -- masking again with ``blocked.any(z)`` would zero
    # every tile, because the target actor is always a blocked opponent
    loss_any = loss.sum(axis=-2)
    return {
        "grid": p_grid,
        "pay_pmf": pmf,
        "pays": pays.astype(np.float64),
        "e_pay": e_pay,
        "e_pay_eff": e_pay_eff,
        "p_mangan_plus": p_mangan_plus_grid(p_grid, dflag),
        "p_mangan_plus_han": p_mangan_plus(p_grid),
        "loss": loss,
        "loss_any": loss_any,
    }
