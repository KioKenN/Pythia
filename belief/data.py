"""Shardless round loaders: one round record -> public-prefix snapshots.

A round record is the in-memory array mapping built by
``ingest.rounds.build_game_arrays`` (or an ``.npz`` with the same keys).  An
observation point is the public state just before one discard, as seen by
``observer``; :func:`iter_round_steps` replays the round once with
:class:`belief.tracker.RoundTracker` -- pure Python/numpy, no JAX, no env --
and yields one snapshot per discard.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import call_labels, paths  # noqa: F401
from .events import DAHAI, decode_round
from .tracker import RoundTracker

__all__ = ["load_round_full", "iter_round_steps", "round_source_flags"]


def _meta_game_bounds(meta):
    """Game start indices inside one shard (round_no == 0 & honba == 0)."""
    meta = np.asarray(meta)
    if not len(meta):
        return np.zeros(0, dtype=np.int64), [0]
    starts = np.where((meta[:, 0] == 0) & (meta[:, 4] == 0))[0]
    if not len(starts):
        starts = np.asarray([0], dtype=np.int64)
    return starts.astype(np.int64), list(starts.astype(np.int64)) + [len(meta)]


def _round_game_bounds(meta, round_idx: int):
    starts, bounds = _meta_game_bounds(meta)
    gi = int(np.searchsorted(starts, int(round_idx), side="right") - 1)
    gi = max(0, min(gi, len(starts) - 1))
    return gi, int(bounds[gi]), int(bounds[gi + 1])


def _public_round_context(meta_all, scores_all, round_idx: int, *,
                          game_mode: str = call_labels.DEFAULT_GAME_MODE,
                          aka: bool = True) -> dict:
    """Known-at-the-table round context (no future / no final rank).

    ``game_mode`` is the game's own mode (``hanchan`` or ``tonpuu``), resolved
    once per import from the log, not a dataset-wide switch; legacy shards fall
    back to :data:`belief.call_labels.DEFAULT_GAME_MODE`.
    """
    meta = np.asarray(meta_all[int(round_idx)])
    gi, g0, _g1 = _round_game_bounds(meta_all, round_idx)
    # No-leakage length: only rounds up to the current one.
    prefix = meta_all[g0:int(round_idx) + 1]
    length_prefix = call_labels.game_length_class_prefix(prefix)
    return {
        "scores_start": [int(x) for x in scores_all[int(round_idx)]],
        "round_no": int(meta[0]), "bakaze": int(meta[1]),
        "kyoku": int(meta[2]), "oya": int(meta[3]),
        "honba": int(meta[4]) if len(meta) > 4 else 0,
        "kyoutaku": int(meta[5]) if len(meta) > 5 else 0,
        "game_round_no": int(round_idx) - g0,
        "round_bucket": call_labels.round_bucket(meta),
        "game_length_class": length_prefix,
        "game_length_ambiguous": False,      # the log declares the mode
        "east_only_prefix": bool(length_prefix == "east"),
        "game_length_source": "log",
        "game_mode": str(game_mode),
        "aka": bool(aka),
        "game_index_in_shard": int(gi),
    }


def _full_round_context(z, round_idx: int, public: dict) -> dict:
    """Public context + stick-corrected end/final labels (never serving input)."""
    meta_all = np.asarray(z["meta"])
    scores_all = np.asarray(z["scores_start"])
    deltas_all = np.asarray(z["deltas"])
    d_off = np.asarray(z["delta_offsets"])
    ev_data = z["ev_data"]
    ev_off = np.asarray(z["ev_offsets"])
    _gi, g0, g1 = _round_game_bounds(meta_all, round_idx)

    def _events(ri):
        return decode_round(bytes(ev_data[int(ev_off[ri]):
                                         int(ev_off[ri + 1])]))

    def _deltas(ri):
        return np.asarray(deltas_all[int(d_off[ri]):int(d_off[ri + 1])])

    events = _events(round_idx)
    declared = call_labels.declared_seats(events)
    scores_end = call_labels.score_end(public["scores_start"],
                                       _deltas(round_idx), declared)
    last = g1 - 1
    last_events = _events(last)
    last_declared = call_labels.declared_seats(last_events)
    last_end = call_labels.score_end(
        [int(x) for x in scores_all[last]], _deltas(last), last_declared)
    leftover = call_labels.leftover_pot(np.asarray(meta_all[last]),
                                        last_declared)
    final_scores = list(last_end)
    if leftover:
        first = call_labels.rank_scores(final_scores).index(0)
        final_scores[first] += 1000 * int(leftover)
    final_rank = call_labels.final_placement(last_end, leftover=leftover)
    return {
        **public,
        "n_rounds": int(g1 - g0),
        "game_length_label": call_labels.game_length_class(meta_all[g0:g1]),
        "game_ended_after_round": bool(int(round_idx) == g1 - 1),
        "scores_end": scores_end,
        "declared": declared,
        "sticks": int(sum(declared)),
        "leftover_pot": int(leftover),
        "final_scores": final_scores,
        "final_rank": final_rank,
        "last_round_in_game": int(last),
        "end_kind": int(np.asarray(meta_all[round_idx])[6])
        if len(np.asarray(meta_all[round_idx])) > 6 else 0,
        "n_winners": int(np.asarray(meta_all[round_idx])[7])
        if len(np.asarray(meta_all[round_idx])) > 7 else 0,
    }


@contextmanager
def _open_round_source(source):
    """Yield the round-array mapping: an ``.npz`` path (legacy) or a dict.

    Pythia builds the arrays in memory (``ingest.rounds.build_game_arrays``), so
    the same loaders serve both the training shards and a single imported game.
    """
    if isinstance(source, (str, Path)):
        with np.load(source, allow_pickle=False) as z:
            yield z
    else:
        yield source


def _flags_from(z) -> tuple[bool, str]:
    """``(aka, game_mode)`` stored with the records; legacy defaults otherwise."""
    aka = True
    if "aka" in z:
        aka = bool(int(np.asarray(z["aka"]).reshape(-1)[0]))
    mode = call_labels.DEFAULT_GAME_MODE
    if "game_mode" in z:
        code = int(np.asarray(z["game_mode"]).reshape(-1)[0])
        if 0 <= code < len(call_labels.GAME_MODES):
            mode = call_labels.GAME_MODES[code]
    return aka, mode


def round_source_flags(source) -> tuple[bool, str]:
    """``(aka, game_mode)`` for a round source (path or in-memory mapping)."""
    with _open_round_source(source) as z:
        return _flags_from(z)


def load_round_full(source, round_idx: int, *, with_context=False,
                    full: bool = False):
    """Load one round + an optional public/full score context.

    ``source`` is an ``.npz`` path or an in-memory mapping with the same keys.
    Returns ``(wall, oya, ev_bytes, meta_row, deltas, context)``.  The public
    context contains only facts known at the table; ``full=True`` adds the
    future score finalisation labels (``scores_end`` / ``final_rank``), which
    must never enter a serving model input or a public report payload.
    """
    with _open_round_source(source) as z:
        wall = z["wall"][round_idx]
        meta = np.asarray(z["meta"][round_idx])
        oya = int(meta[3])
        ev = bytes(z["ev_data"][int(z["ev_offsets"][round_idx]):
                                int(z["ev_offsets"][round_idx + 1])])
        d = z["deltas"][int(z["delta_offsets"][round_idx]):
                        int(z["delta_offsets"][round_idx + 1])]
        ctx = None
        if with_context:
            aka, game_mode = _flags_from(z)
            pub = _public_round_context(z["meta"], z["scores_start"],
                                        round_idx, game_mode=game_mode, aka=aka)
            ctx = _full_round_context(z, round_idx, pub) if full else pub
    return wall, oya, ev, meta, np.asarray(d), ctx


def iter_round_steps(source, round_idx: int, observer: int,
                     check: bool = False):
    """Yield every observation point of one round for a fixed observer.

    ``source`` is an ``.npz`` path or an in-memory round-array mapping.  The
    round is replayed once and each snapshot carries, besides the tracker
    state:

    * ``events_since_prev`` -- the public events strictly between the
      previous observation point and this one (the discards/calls/dora/riichi
      that produced the current belief; empty for the first point).

    Every snapshot is a public-prefix state: ``events_prefix`` contains only
    events fed before the target discard, so downstream feature/token builders
    cannot see the future.
    """
    wall, oya, ev, meta, deltas, pub = load_round_full(
        source, round_idx, with_context=True)
    tr = RoundTracker(wall, oya=oya, aka=bool(pub["aka"]), check=check)
    evts = decode_round(ev)
    prefix: list = []
    pending: list = []
    step = 0
    for e in evts:
        if e[0] == DAHAI:
            snap = tr.snapshot(actor=observer)
            snap["events_prefix"] = list(prefix)
            snap["events_since_prev"] = list(pending)
            snap["target_tile"] = int(e[3])
            snap["target_actor"] = int(e[1])
            snap["target_tsumogiri"] = int(e[5])
            snap["step_idx"] = step
            snap["round_meta"] = np.asarray(meta).tolist()
            snap["round_deltas"] = np.asarray(deltas).tolist()
            snap["round_context"] = pub
            snap["scores_start"] = list(pub["scores_start"])
            snap["scores_effective"] = call_labels.effective_scores(
                pub["scores_start"], call_labels.declared_seats(prefix))
            yield snap
            step += 1
            pending = []
        tr.feed(e)
        prefix.append(e)
        pending.append(e)

