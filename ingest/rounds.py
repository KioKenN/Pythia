"""Build the review records for one game -- in memory, no shard files.

The arrays are the same ones ``belief.build_shards`` writes to ``.npz`` for the
training data, so the analyzer's loaders work unchanged:

* ``wall``          (R, 136) uint8 -- the reconstructed deck (privileged)
* ``ev_data``       flat uint8 event stream, ``ev_offsets`` (R+1) int64
* ``step_keys``     (S, 6) uint8 pre-discard observation keys,
                    ``step_offsets`` (R+1) int64
* ``meta``          (R, 8) int32 -- round_no, bakaze, kyoku, oya, honba,
                    kyotaku, end_kind, n_winners
* ``scores_start``  (R, 4) int32
* ``deltas``        (D, 4) int32 per hora/ryukyoku, ``delta_offsets`` (R+1)
* ``game_round_offsets`` [0, R] int64
* ``game_name_hashes`` (1, 4) uint64, ``game_member_names`` (1,) unicode
* ``stats``         [games_seen, games_failed, rounds, rounds_failed, steps,
                    events] int64
* ``version``       [1] int32

plus two flags the training shards did not need, because one review session can
hold games with different rules:

* ``aka``        [0|1] int8  -- red fives in play
* ``game_mode``  [0|1] int8  -- 0 = hanchan, 1 = tonpuu (East-only)

**Per-round skip.**  A round whose events do not reconstruct (a corrupt capture)
is omitted, a readable note is appended to the caller's ``warnings`` list, and
the rest of the game stays reviewable.  If no round survives, :class:`IngestError`
is raised -- an import that would show an empty game is a failure, not a warning.
"""

from __future__ import annotations

import hashlib

import numpy as np

from belief import paths  # noqa: F401  (sys.path + the vendored mahjong)
from belief.events import decode_round, encode_round
from belief.tracker import RoundTracker, step_keys_array
from belief.wallbuild import WallBuilder, split_rounds

from .source import ParsedGame

__all__ = ["GAME_MODES", "IngestError", "build_game_arrays", "name_hash"]

#: ``meta`` bakaze rank for the four winds.
WIND_RANK = {"E": 0, "S": 1, "W": 2, "N": 3}

#: ``game_mode`` codes stored in the arrays.
GAME_MODES = ("hanchan", "tonpuu")


class IngestError(RuntimeError):
    """Raised when a game cannot be turned into round arrays at all."""


def name_hash(name: str) -> int:
    """blake2b-8 of a player name: the dataset builder's identity."""
    return int.from_bytes(
        hashlib.blake2b(str(name).encode("utf-8"), digest_size=8).digest(),
        "big",
    )


def _round_meta(start_ev: dict, end_kind: int, n_winners: int) -> tuple:
    bakaze = WIND_RANK[str(start_ev["bakaze"])]
    kyoku = int(start_ev["kyoku"])
    return (bakaze * 4 + kyoku - 1, bakaze, kyoku, int(start_ev["oya"]),
            int(start_ev["honba"]), int(start_ev["kyotaku"]),
            int(end_kind), int(n_winners))


def _reconstruct(start_ev: dict, round_events: list, aka: bool):
    """Wall + encoded events + validated replay for one round."""
    wb = WallBuilder(start_ev, aka=aka)
    wb.feed(round_events)
    wall = wb.finish()
    ev_bytes = encode_round(round_events)
    tracker = RoundTracker(wall, oya=int(start_ev["oya"]), aka=aka, check=True)
    for ev in decode_round(ev_bytes):
        tracker.feed(ev)
    return wall, ev_bytes, tracker


def _describe(index: int, start_ev: dict, error: Exception) -> str:
    wind = str(start_ev.get("bakaze", "?"))
    kyoku = start_ev.get("kyoku", "?")
    return (f"round {index} ({wind}{kyoku}) was skipped: "
            f"{type(error).__name__}: {error}")


def build_game_arrays(game: ParsedGame, *,
                      warnings: list[str] | None = None) -> dict:
    """Turn one validated game into the analyzer's in-memory round arrays.

    ``warnings`` (optional) collects one readable note per skipped round; the
    caller keeps them for the review page.  Raises :class:`IngestError` when the
    game has no rounds at all or when every round fails to reconstruct.
    """
    try:
        rounds = split_rounds(game.events)
    except Exception as e:                  # WallError: no rounds / stray events
        raise IngestError(f"{game.label}: {e}") from e
    if len(game.end_kinds) != len(rounds):
        raise IngestError(
            f"{game.label}: {len(rounds)} rounds in the event stream but "
            f"{len(game.end_kinds)} end kinds"
        )

    walls: list = []
    ev_chunks: list = []
    ev_offsets: list[int] = [0]
    step_chunks: list = []
    step_offsets: list[int] = [0]
    meta: list[tuple] = []
    scores_start: list[list[int]] = []
    deltas: list[list[int]] = []
    delta_offsets: list[int] = [0]
    failures: list[tuple[int, dict, Exception]] = []

    for index, (start_ev, round_events) in enumerate(rounds):
        try:
            wall, ev_bytes, tracker = _reconstruct(start_ev, round_events,
                                                   game.aka)
        except Exception as e:              # corrupt round: skip, keep the rest
            failures.append((index, start_ev, e))
            continue
        keys = step_keys_array(tracker.step_key_list)
        rows = [ev["deltas"] for ev in round_events
                if ev["type"] in ("hora", "ryukyoku")]

        walls.append(np.asarray(wall, dtype=np.uint8))
        ev_chunks.append(np.frombuffer(ev_bytes, dtype=np.uint8))
        ev_offsets.append(ev_offsets[-1] + len(ev_bytes))
        step_chunks.append(keys)
        step_offsets.append(step_offsets[-1] + len(keys))
        meta.append(_round_meta(start_ev, game.end_kinds[index],
                                len(tracker.winners)))
        scores_start.append([int(s) for s in start_ev["scores"]])
        for row in rows:
            deltas.append([int(x) for x in row])
        delta_offsets.append(delta_offsets[-1] + len(rows))

    if warnings is not None:
        warnings.extend(_describe(i, ev, e) for i, ev, e in failures)
    if not walls:
        index, start_ev, error = failures[0]
        raise IngestError(
            f"{game.label}: no round could be reconstructed "
            f"({len(rounds)} tried); first failure: {_describe(index, start_ev, error)}"
        )

    ev_data = (np.concatenate(ev_chunks) if ev_chunks
               else np.zeros(0, dtype=np.uint8))
    step_keys = (np.concatenate(step_chunks) if step_chunks
                 else np.zeros((0, 6), dtype=np.uint8))
    return {
        "version": np.array([1], dtype=np.int32),
        "wall": np.stack(walls).astype(np.uint8, copy=False),
        "ev_data": ev_data.astype(np.uint8, copy=False),
        "ev_offsets": np.asarray(ev_offsets, dtype=np.int64),
        "step_keys": step_keys.astype(np.uint8, copy=False),
        "step_offsets": np.asarray(step_offsets, dtype=np.int64),
        "meta": np.asarray(meta, dtype=np.int32).reshape(-1, 8),
        "scores_start": np.asarray(scores_start, dtype=np.int32).reshape(-1, 4),
        "deltas": np.asarray(deltas, dtype=np.int32).reshape(-1, 4),
        "delta_offsets": np.asarray(delta_offsets, dtype=np.int64),
        "game_round_offsets": np.asarray([0, len(walls)], dtype=np.int64),
        "game_name_hashes": np.asarray(
            [[name_hash(n) for n in game.names]], dtype=np.uint64),
        "game_member_names": np.asarray([game.label], dtype=str),
        "stats": np.asarray(
            [1, 0, len(walls), len(failures), int(step_keys.shape[0]),
             int(ev_data.shape[0])],
            dtype=np.int64,
        ),
        "aka": np.asarray([1 if game.aka else 0], dtype=np.int8),
        "game_mode": np.asarray(
            [GAME_MODES.index(game.game_mode)], dtype=np.int8),
    }

