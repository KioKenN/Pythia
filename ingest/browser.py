"""Navigation over one imported log -- the UI's data source.

``LogBrowser`` is the shardless replacement for the old dataset
``RoundBrowser``: one log (a :class:`ingest.source.LogSource`) instead of a
split of replay shards.  It keeps

* the per-game round arrays built by :func:`ingest.rounds.build_game_arrays`
  (lazily, one game at a time -- a review session opens one game),
* the round header facts straight from ``meta`` / ``scores_start``,
* the pre-discard snapshots of a round for one observer
  (``belief.data.iter_round_steps``), and
* the true settlement of a round for the reveal-all-hands display
  (the round result itself is always shown in the header/menu).

Everything is pure numpy + replay: no model, no JAX, no files.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from belief import call_labels, paths  # noqa: F401  (sys.path bootstrap)
from belief.data import iter_round_steps, load_round_full
from belief.events import decode_round

from . import rounds
from .source import LogSource

__all__ = ["END_LABELS", "LogBrowser"]

#: ``meta`` end kind -> the label the panel shows.
END_LABELS = {0: "win", 1: "draw (noten)", 2: "abortive"}

STICK = 1000


class LogBrowser:
    """Cached navigation over the games of one imported log."""

    def __init__(self, source: LogSource, *, arrays_cache: int = 2,
                 step_cache: int = 6):
        if not source.games:
            raise ValueError("the log has no games")
        self.source = source
        self._arrays: OrderedDict = OrderedDict()
        self._steps: OrderedDict = OrderedDict()
        self._n_arrays = max(1, int(arrays_cache))
        self._n_steps = max(1, int(step_cache))

    # ------------------------------------------------------------------ #
    # games
    # ------------------------------------------------------------------ #
    @property
    def label(self) -> str:
        return self.source.label

    @property
    def kind(self) -> str:
        return self.source.kind

    @property
    def n_games(self) -> int:
        return len(self.source.games)

    def game_id(self, position: int) -> int:
        """Position in the game list -> game id (wraps, like the old browser)."""
        return int(position) % self.n_games

    def game_position(self, game_id: int) -> int:
        gid = int(game_id)
        if not 0 <= gid < self.n_games:
            raise KeyError(f"game {gid} is not in this log")
        return gid

    def game_key(self, game_id: int) -> tuple:
        """Stable cache key for one game (pickles to a worker)."""
        self.game_position(game_id)
        return self.source.game_key(game_id)

    def game_info(self, game_id: int) -> dict:
        """Label, names, reviewable round count and the import warnings."""
        gid = self.game_position(game_id)
        game = self.source.games[gid]
        arrays, warnings = self._build(gid)
        return {
            "id": gid,
            "label": game.label,
            "names": list(game.names),
            "kind": self.source.kind,
            "game_mode": game.game_mode,
            "aka": bool(game.aka),
            "n_rounds": int(arrays["meta"].shape[0]),
            "n_rounds_imported": len(game.end_kinds),
            "warnings": list(game.warnings) + list(warnings),
        }

    # ------------------------------------------------------------------ #
    # round arrays (lazy, cached)
    # ------------------------------------------------------------------ #
    def _build(self, gid: int) -> tuple[dict, list[str]]:
        hit = self._arrays.get(gid)
        if hit is not None:
            self._arrays.move_to_end(gid)
            return hit
        warnings: list[str] = []
        arrays = rounds.build_game_arrays(self.source.games[gid],
                                          warnings=warnings)
        self._arrays[gid] = (arrays, warnings)
        while len(self._arrays) > self._n_arrays:
            self._arrays.popitem(last=False)
        return arrays, warnings

    def game_arrays(self, game_id: int) -> dict:
        """The analyzer arrays of one game (builds and caches on first use)."""
        return self._build(self.game_position(game_id))[0]


    def rounds_of_game(self, game_id: int) -> np.ndarray:
        """Round indices of one game: only the rounds that reconstructed."""
        meta = self.game_arrays(game_id)["meta"]
        return np.arange(meta.shape[0], dtype=np.int64)

    def round_meta(self, game_id: int, round_index: int) -> dict:
        """Round header facts (bakaze/kyoku/honba/kyotaku/oya/scores)."""
        arrays = self.game_arrays(game_id)
        ri = int(round_index)
        row = np.asarray(arrays["meta"][ri])
        scores = np.asarray(arrays["scores_start"][ri])
        return {
            "round_no": int(row[0]), "bakaze": int(row[1]),
            "kyoku": int(row[2]), "oya": int(row[3]),
            "honba": int(row[4]), "kyotaku": int(row[5]),
            "end_kind": int(row[6]), "n_winners": int(row[7]),
            "scores": [int(v) for v in scores],
        }

    # ------------------------------------------------------------------ #
    # steps (snapshots)
    # ------------------------------------------------------------------ #
    def steps(self, game_id: int, round_index: int, observer: int) -> list:
        """All pre-discard snapshots of one round for one observer."""
        gid = self.game_position(game_id)
        key = (gid, int(round_index), int(observer) % 4)
        cached = self._steps.get(key)
        if cached is not None:
            self._steps.move_to_end(key)
            return cached
        steps = list(iter_round_steps(self.game_arrays(gid),
                                      key[1], key[2]))
        self._steps[key] = steps
        while len(self._steps) > self._n_steps:
            self._steps.popitem(last=False)
        return steps

    def round_n_steps(self, game_id: int, round_index: int) -> int:
        """Observation points in one round (cheap: the step offsets).

        A round can legitimately have **zero** steps: an abortive draw before
        the first discard (e.g. kyuushu kyuuhai) has a draw and a ``ryukyoku``
        but no ``dahai``, so ``iter_round_steps`` yields nothing.  Navigation
        uses this to skip such rounds without replaying them.
        """
        off = np.asarray(self.game_arrays(game_id)["step_offsets"])
        ri = int(round_index)
        if ri < 0 or ri + 1 >= len(off):
            return 0
        return max(0, int(off[ri + 1]) - int(off[ri]))

    def has_steps(self, game_id: int, round_index: int) -> bool:
        """Whether one round has at least one discard observation point."""
        return self.round_n_steps(game_id, round_index) > 0

    # ------------------------------------------------------------------ #
    # truth-mode summary
    # ------------------------------------------------------------------ #
    def round_summary(self, game_id: int, round_index: int) -> dict:
        """The round's true settlement (shown in the round field/menu).

        Only the true concealed hands remain exclusive to the reveal switch;
        the round outcome and seat-relative score movement are always shown
        when the log contains them.

        ``deltas`` are the *true* per-seat score movements: the stored rows
        include the riichi sticks the winner collects, so the ``1000``-point
        declarations come back out (``belief.call_labels``' convention).
        """
        arrays = self.game_arrays(game_id)
        ri = int(round_index)
        _wall, _oya, ev, meta, deltas, _ctx = load_round_full(arrays, ri)
        events = decode_round(ev)
        declared = call_labels.declared_seats(events)
        rows = np.asarray(deltas, dtype=np.int64).reshape(-1, 4)
        true_deltas = (rows.sum(axis=0)
                       - STICK * np.asarray(declared, dtype=np.int64))
        end_kind = int(meta[6])
        return {
            "end_kind": end_kind,
            "end_label": END_LABELS.get(end_kind, "?"),
            "n_winners": int(meta[7]),
            "deltas": [int(x) for x in true_deltas],
            "declared": [int(d) for d in declared],
            "sticks": int(sum(declared)),
        }
