"""The frozen plan-head taxonomy.

The value layer asks "what is this hand worth if it completes along a yaku
plan".  The shipped transformer answers the mixture weights with a plan head
whose width is fixed by this taxonomy: ``PLAN_FAMILIES`` is the frozen
21-family contract re-exported from ``yaku_potential.HEAD_FAMILIES``, so the
checkpoint and its per-family ``plan_calibration.json`` keep loading.

The taxonomy is deliberately *multi-label*: a hand can win with ittsuu +
honitsu + tanyao, and each is a real plan.  M3.2's pinfu / iipeikou /
ryanpeikou / shousangen are valued by the rule layer only and are
intentionally **not** head labels.
"""

from __future__ import annotations

from . import paths  # noqa: F401  (sys.path bootstrap)
from .yaku_potential import HEAD_FAMILIES

__all__ = ["PLAN_FAMILIES"]

#: The plan-head taxonomy: the first 21 rule families, frozen.  M3.2 appends
#: pinfu / iipeikou / ryanpeikou / shousangen to the *value layer* only, so a
#: 21-wide checkpoint and its ``plan_calibration.json`` keep loading.
PLAN_FAMILIES = HEAD_FAMILIES
