"""Capacity-baseline allocation beliefs: IPF projection and count distributions.

:func:`ipf_balance` projects an allocation matrix back onto the two hard
constraints of the belief layer -- tile conservation ``sum_z M[k, z] = r_k``
and region capacity ``sum_k M[k, z] = C_z`` -- by iterative proportional
fitting, so the displayed matrix always satisfies both exactly.

:func:`hyper_dist` / :func:`hyper_p0` give the mean-matched hypergeometric
count distribution of the unseen copies of one tile type.
"""

from __future__ import annotations

from math import lgamma

import numpy as np

from . import paths  # noqa: F401

__all__ = ["ipf_balance", "hyper_dist", "hyper_p0"]


def _lcomb(n: float, k: int) -> float:
    """log C(n, k) for nonnegative real n and integer k (log-gamma form)."""
    if k < 0 or (n >= 0 and k > n):
        return -np.inf
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def ipf_balance(M, r34, caps, n_iter=200, tol=1e-9):
    """Project a nonneg (34, 4) matrix onto row sums ``r34`` and col sums ``caps``.

    Rows with ``r_k == 0`` are forced to zero; rows with ``r_k > 0`` whose
    entries are all zero get a capacity-proportional fallback row before
    fitting (IPF cannot create mass from nothing).  Exact to floating-point
    tolerance for feasible inputs (total unseen == total capacity here).
    """
    M = np.maximum(np.asarray(M, dtype=np.float64), 0.0)
    r = np.asarray(r34, dtype=np.float64)
    c = np.asarray(caps, dtype=np.float64)
    empty = (r > 0) & (M.sum(1) <= 0)
    if empty.any():
        cap_pos = max(float(c.sum()), 1e-9)
        M[empty] = r[empty, None] * c[None, :] / cap_pos
    M[r == 0] = 0.0
    for _ in range(n_iter):
        s = M.sum(1)
        M *= np.where(r > 0, r / np.maximum(s, 1e-12), 0.0)[:, None]
        s = M.sum(0)
        M *= np.where(c > 0, c / np.maximum(s, 1e-12), 0.0)[None, :]
        if (np.abs(M.sum(1) - r).max() < tol
                and np.abs(M.sum(0) - c).max() < tol):
            break
    return M


def _hyper_int(cap: int, r_k: int, u: int) -> np.ndarray:
    """Exact hypergeometric pmf ``P(n = c)`` for integer region capacity."""
    p = np.zeros(5)
    cap = int(max(0, min(int(cap), int(u))))
    if r_k <= 0 or u <= 0:
        if r_k <= 0:
            p[0] = 1.0
        return p
    if int(r_k) > int(u):
        p[min(int(r_k), 4)] = 1.0
        return p
    denom = _lcomb(float(u), int(r_k))
    for c in range(0, min(int(r_k), 4) + 1):
        if c > cap or int(r_k) - c > int(u) - cap:
            continue
        val = (_lcomb(float(cap), c)
               + _lcomb(float(int(u) - cap), int(r_k) - c) - denom)
        p[c] = float(np.exp(val)) if val > -np.inf else 0.0
    tot = p.sum()
    if tot <= 0:
        p[:] = 0.0
        p[min(int(r_k), 4)] = 1.0
    else:
        p /= tot
    return p


def hyper_dist(mean_wall: float, r_k: int, u: int) -> np.ndarray:
    """P(n_wall = c), c = 0..4, under the mean-matched hypergeometric family.

    The member of the hypergeometric family (population ``u``, draws ``r_k``)
    whose expected count equals ``mean_wall`` has effective capacity
    ``c_eff = mean_wall * u / r_k``.  A fractional capacity is the mean-matched
    mixture of the two neighbouring integer capacities (exact hypergeometric
    pmfs); this keeps the expectation exact and avoids the old log-gamma
    degeneracy where ``c_eff < 1`` forced ``P(0) = 1`` (a small-but-positive
    mean used to become a hard zero).  ``u`` is the **population** (total
    unseen), not the region capacity: the baseline is the
    ``mean_wall = r_k * C_z / u`` member of the same family.
    """
    p = np.zeros(5)
    u = int(u)
    if r_k <= 0 or u <= 0:
        if r_k <= 0:
            p[0] = 1.0
        return p
    c_eff = float(np.clip(mean_wall, 0.0, float(r_k))) * u / float(r_k)
    c_eff = min(max(c_eff, 0.0), float(u))
    lo = int(np.floor(c_eff))
    f = c_eff - lo
    if f <= 1e-12:
        return _hyper_int(lo, int(r_k), u)
    hi = min(int(u), lo + 1)
    p = ((1.0 - f) * _hyper_int(lo, int(r_k), u)
         + f * _hyper_int(hi, int(r_k), u))
    tot = p.sum()
    if tot <= 0:
        p[:] = 0.0
        p[min(int(r_k), 4)] = 1.0
    else:
        p /= tot
    return p


def hyper_p0(c_eff: float, r_k: int, u: int) -> float:
    """P(n = 0) under the mean-matched hypergeometric with capacity ``c_eff``."""
    if r_k <= 0 or u <= 0:
        return 1.0 if r_k <= 0 else 0.0
    u = int(u)
    c_eff = min(max(float(c_eff), 0.0), float(u))

    def _p0(cap: int) -> float:
        cap = int(max(0, min(int(cap), u)))
        if u - cap < int(r_k):
            return 0.0
        val = _lcomb(float(u - cap), int(r_k)) - _lcomb(float(u), int(r_k))
        return float(np.exp(val)) if val > -np.inf else 0.0

    lo = int(np.floor(c_eff))
    f = c_eff - lo
    if f <= 1e-12:
        return _p0(lo)
    return float((1.0 - f) * _p0(lo) + f * _p0(min(u, lo + 1)))
