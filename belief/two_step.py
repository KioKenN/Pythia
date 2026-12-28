"""Exact two-step shape lookahead.

For a pre-discard 14-tile hand and a live pool ``r34``, the score of a
candidate discard ``d`` is

    E[ max_{d'} shape_score(S + t - d') ]      S = hand - d,  t ~ live

i.e. draw one tile, choose the best discard, and evaluate the resulting
13-tile hand with :mod:`belief.shapes` (wait tiles x wait shape x value).  It
is the book's "final shape" objective distilled into one cheap Python step;
the one-player oracle does the full multi-turn DP, this is the bounded rung.

The lookahead is deliberately opt-in (``BELIEF_SHAPE_LOOKAHEAD``) and only
enabled for closed hands with no threat.  It never changes an EV value; it
adds a ``shape_ev`` score the tie band can use.
"""

from __future__ import annotations

import time

import numpy as np

from . import calls, shapes

__all__ = ["candidate_scores", "score_of", "fold_types"]


def fold_types(v):
    """The folded tile types present in a 34-count vector."""
    return [int(k) for k, n in enumerate(np.asarray(v).reshape(-1)[:34])
            if int(n) > 0]


class _Ctx:
    def __init__(self, r34, *, closed, melds, yakuhai_types, dora_types,
                 aka_types):
        self.r34 = tuple(int(x) for x in r34)
        self.closed = bool(closed)
        self.melds = tuple(melds or ())
        self.yakuhai = tuple(sorted(int(t) for t in (yakuhai_types or ())))
        self.dora = tuple(sorted(int(t) for t in (dora_types or ())))
        self.aka = tuple(sorted(int(t) for t in (aka_types or ())))
        self.total = sum(self.r34)
        self.q = {}
        self.best = {}


def _key(v):
    return np.asarray(v, dtype=np.int64).tobytes()


def _q13(v, ctx):
    """shape_score of a 13-tile state, cached per (hand, pool)."""
    k = _key(v)
    hit = ctx.q.get(k)
    if hit is not None:
        return hit
    res = shapes.shape_score(
        v, ctx.r34, closed=ctx.closed, melds=ctx.melds,
        yakuhai_types=ctx.yakuhai, dora_types=ctx.dora,
        aka_types=ctx.aka)
    ctx.q[k] = res
    return res


def _best_after_draw(v14, ctx):
    """Best discard after a draw (14-tile state), cached."""
    k = _key(v14)
    hit = ctx.best.get(k)
    if hit is not None:
        return hit
    best = -1e18
    best_tile = None
    for d in fold_types(v14):
        w = v14.copy()
        w[d] -= 1
        sc = float(_q13(w, ctx)["score"])
        if sc > best:
            best, best_tile = sc, d
    out = (best, best_tile)
    ctx.best[k] = out
    return out


def score_of(v14, ctx, d):
    """Expected two-step shape score of discarding folded type ``d``."""
    S = np.asarray(v14, dtype=np.int64).reshape(-1)[:34].copy()
    if int(S[int(d)]) <= 0:
        return None
    S[int(d)] -= 1
    if ctx.total <= 0:
        return float(_q13(S, ctx)["score"])
    acc = 0.0
    for t in range(34):
        c = ctx.r34[t]
        if c <= 0 or int(S[t]) >= 4:
            continue
        h = S.copy()
        h[t] += 1
        best, _ = _best_after_draw(h, ctx)
        acc += c * best
    return acc / ctx.total


def candidate_scores(v14, r34, *, closed=True, melds=(), yakuhai_types=(),
                     dora_types=(), aka_types=(), top_k=None,
                     max_seconds=None):
    """Score every present discard type with the two-step lookahead.

    ``top_k`` first ranks the candidates by the static 13-tile terminal (one
    ``shape_score`` each) and only runs the draw expectation for the best
    ``top_k``.  The returned dict has a score for every requested type; the
    others are ``None``.  ``max_seconds`` is a hard budget: once exceeded the
    remaining candidates stay ``None`` (the caller keeps the EV order).
    """
    v = np.asarray(v14, dtype=np.int64).reshape(-1)[:34].copy()
    ctx = _Ctx(r34, closed=closed, melds=melds,
               yakuhai_types=yakuhai_types, dora_types=dora_types,
               aka_types=aka_types)
    types = fold_types(v)
    pre = {}
    for d in types:
        w = v.copy()
        w[d] -= 1
        pre[d] = float(_q13(w, ctx)["score"])
    order = sorted(types, key=lambda d: (-pre[d], d))
    if top_k is not None and int(top_k) > 0:
        chosen = set(order[:int(top_k)])
    else:
        chosen = set(order)
    out = {d: None for d in types}
    started = time.monotonic()
    for d in order:
        if d not in chosen:
            continue
        if max_seconds is not None and time.monotonic() - started > float(max_seconds):
            break
        out[d] = score_of(v, ctx, d)
    return {"scores": out, "pre": pre, "type_order": order,
            "n_scored": sum(1 for x in out.values() if x is not None),
            "budget_hit": any(x is None for x in out.values())}
