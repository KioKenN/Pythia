"""M10 call / placement labels -- the serving subset.

Pure functions shared by the review UI, the placement what-if and the in-memory
loaders:

* the **riichi-stick score correction** (a shard's ``scores_start`` is pre-stick;
  the ``hora``/``ryukyoku`` deltas include the pot):
  ``scores_end = scores_start + sum(deltas) - 1000 * declared_riichi``;
* final scores / final ranks with the **leftover riichi deposits to 1st** rule
  and a deterministic seat-order tie-break;
* the **last-dealer-turn** predicate (tonpuu: E4, hanchan: S4, enchousen: W4+)
  and the final-round helpers behind the "treat this round as the last round"
  switch;
* the coarse placement keys (``gap_key`` / ``delta_bucket`` / ``phase_of`` /
  ``placement_key``) the placement model consumes.

The module stays free of model imports (numpy / stdlib only), so the labels can
be built without JAX.
"""

from __future__ import annotations

from .events import REACH, REACH_ACCEPTED

__all__ = [
    "score_end", "effective_scores", "rank_scores", "final_placement",
    "leftover_pot", "game_length_class", "game_length_class_prefix",
    "round_bucket", "is_last_dealer_turn", "last_dealer_state",
    "is_final_round", "force_final_meta", "last_round_state",
    "declared_seats", "gap_bin", "gap_key", "delta_bucket", "phase_of",
    "placement_key", "placement_key_coarse", "strip_pending_reach",
    "GAME_MODES", "DEFAULT_GAME_MODE",
]

#: The dataset is 100 % Majsoul hanchan games.  ``tonpuu`` is accepted by the
#: detector/config so a future dataset can switch without touching the model;
#: East-only games in this dataset are hanchan games that ended early (tobi).
GAME_MODES = ("hanchan", "tonpuu")
DEFAULT_GAME_MODE = "hanchan"

DELTA_BUCKETS = (-10 ** 9, -12000, -4000, -1000, 1000, 8000, 10 ** 9)
PHASES = ("east1_2", "east3_4", "south1_2", "south3_4", "west")


def _reach_event(t: int) -> bool:
    return int(t) in (REACH, REACH_ACCEPTED)


def declared_seats(events) -> list:
    """Seats that declared riichi in the round (at most one each)."""
    out = [0, 0, 0, 0]
    for e in events:
        if _reach_event(int(e[0])):
            a = int(e[1])
            if 0 <= a < 4:
                out[a] = 1
    return out


def score_end(scores_start, round_deltas, declared) -> list:
    """Stick-corrected end-of-round scores for one round.

    ``scores_start`` is the pre-stick table score (the shard's
    ``start_kyoku.scores``); ``round_deltas`` are the raw ``hora`` /
    ``ryukyoku`` deltas (which include the pot); each seat that declared
    riichi in the round has already paid its 1,000-point stick at the table
    level, so it is subtracted once here.
    """
    out = [int(x) for x in scores_start]
    if round_deltas is not None and len(round_deltas):
        for row in round_deltas:
            for s in range(4):
                out[s] += int(row[s])
    for s in range(4):
        if declared and declared[s]:
            out[s] -= 1000
    return out


def effective_scores(scores_start, declared_so_far) -> list:
    """Table scores after the sticks already declared *in this round*."""
    out = [int(x) for x in scores_start]
    for s in range(4):
        if declared_so_far and declared_so_far[s]:
            out[s] -= 1000
    return out


def strip_pending_reach(snap: dict, seat: int) -> dict:
    """Copy ``snap`` with a pending (declared-not-accepted) reach removed.

    The MJAI stream emits ``reach`` **before** the declaration discard.  A
    review tool looking at that discard should see the pre-declaration
    decision, not an "already declared" hand.  The hand, rivers, melds and
    dora are unchanged; only the actor's pending riichi flags and the pending
    ``reach`` events are removed, and ``scores_effective`` is recomputed.
    """
    o = int(seat)
    declared = bool((snap.get("riichi_declared") or [False] * 4)[o])
    accepted = bool((snap.get("riichi_accepted") or [False] * 4)[o])
    if not (declared and not accepted):
        return snap
    out = dict(snap)
    for key in ("riichi_declared", "riichi_accepted", "riichi_river_ix"):
        if key in out and isinstance(out[key], list):
            out[key] = list(out[key])
    out["riichi_declared"][o] = False
    out["riichi_accepted"][o] = False
    if "events_prefix" in out:
        out["events_prefix"] = [
            e for e in out["events_prefix"]
            if not (int(e[0]) in (REACH, REACH_ACCEPTED) and int(e[1]) == o)]
    if "scores_start" in out:
        out["scores_effective"] = effective_scores(
            out["scores_start"],
            declared_seats(out.get("events_prefix") or []))
    return out


def rank_scores(scores, tie_order=None) -> list:
    """Per-seat rank ``0..3`` (0 = 1st), higher score first.

    Ties break by ``tie_order`` (default seat 0 first), the Majsoul seat-order
    tie-break.  ``tie_order`` is a list of seats in priority order.
    """
    order = list(tie_order) if tie_order is not None else list(range(4))
    pos = {s: i for i, s in enumerate(order)}
    seats = sorted(range(4), key=lambda s: (-int(scores[s]), pos.get(s, s)))
    rank = [0, 0, 0, 0]
    for r, s in enumerate(seats):
        rank[s] = r
    return rank


def leftover_pot(meta_row, declared) -> int:
    """Riichi sticks left on the table when the round ends in a draw.

    ``meta_row`` is ``[round_no, bakaze, kyoku, oya, honba, kyotaku,
    end_kind, n_winners]``.  ``end_kind == 0`` means a win: the winner took
    the pot.  ``end_kind == 1`` (ryukyoku with deltas) or ``2`` (abortive)
    leaves ``kyotaku + declarations`` sticks for the game-end rule.
    """
    meta_row = list(meta_row) if meta_row is not None else []
    if len(meta_row) < 7 or int(meta_row[6]) == 0:
        return 0
    kyotaku = int(meta_row[5]) if len(meta_row) > 5 else 0
    return int(kyotaku) + int(sum(declared or [0, 0, 0, 0]))


def final_placement(scores, *, leftover: int = 0, tie_order=None) -> list:
    """Final ranks after adding the leftover pot to the current 1st place.

    Returns the per-seat rank ``0..3``.  The leftover pot is awarded to 1st
    place before the rank is taken (it cannot change who is 1st, but it makes
    the stored final score exact).
    """
    sc = [int(x) for x in scores]
    if leftover:
        order = list(tie_order) if tie_order is not None else list(range(4))
        pos = {s: i for i, s in enumerate(order)}
        first = min(range(4), key=lambda s: (-sc[s], pos.get(s, s)))
        sc[first] += 1000 * int(leftover)
    return rank_scores(sc, tie_order=tie_order)


def game_length_class(meta_game) -> str:
    """Coarse game length from the bakaze values seen in the game.

    ``east`` = only East rounds were played (a tonpuu, or a hanchan that ended
    early; the raw logs do not carry the match length), ``south`` = the game
    reached South, ``west+`` = enchousen.
    """
    if meta_game is None or len(meta_game) == 0:
        return "unknown"
    mx = max(int(m[1]) for m in meta_game)
    if mx <= 0:
        return "east"
    if mx == 1:
        return "south"
    return "west+"


def round_bucket(meta_row) -> int:
    """0-based round index in the game (E1=0 .. S4=7, W1=8 ...)."""
    m = list(meta_row) if meta_row is not None else [0, 0, 1]
    bakaze = int(m[1]) if len(m) > 1 else 0
    kyoku = int(m[2]) if len(m) > 2 else 1
    return 4 * bakaze + max(0, min(3, kyoku - 1))


def game_length_class_prefix(meta_prefix) -> str:
    """Game length known from rounds played *up to and including* the current.

    This is the no-leakage variant used by serving code.  The dataset is
    hanchan-only, so ``"east"`` here means "has not reached South yet"; the
    caller applies the configured ``game_mode`` to decide whether East-4 can be
    a last dealer turn (it is only for a true tonpuu).
    """
    return game_length_class(meta_prefix)


def is_last_dealer_turn(meta_row, seat: int, length: str | None = None, *,
                        game_mode: str | None = None) -> bool:
    """Whether ``seat`` is dealer on its final scheduled dealer round.

    ``length`` keeps the M10.0 positional API (``"east"`` / ``"south"`` /
    ``"west+"``).  New callers should pass ``game_mode`` instead:

    * ``"hanchan"`` -- South-4 dealer, or **any West dealer turn** (enchousen
      ends immediately when someone reaches 30,000, so every West dealer turn
      can be the game's last round);
    * ``"tonpuu"`` -- East-4 dealer, or **any South dealer turn** (a 東風戦 that
      goes 南入 plays sudden death until someone reaches 30,000).

    Dealer continuations repeat the same bakaze/kyoku, so every continuation is
    still a candidate.
    """
    m = list(meta_row) if meta_row is not None else []
    if len(m) < 4 or int(m[3]) != int(seat):
        return False
    bakaze = int(m[1]) if len(m) > 1 else 0
    kyoku = int(m[2]) if len(m) > 2 else 1
    if game_mode is not None:
        mode = str(game_mode)
        if mode == "tonpuu":
            return (bakaze == 0 and kyoku == 4) or bakaze >= 1
        if mode == "hanchan":
            return (bakaze == 1 and kyoku == 4) or bakaze >= 2
        return False
    if str(length) == "east":
        return bakaze == 0 and kyoku == 4
    if str(length) == "south":
        return bakaze == 1 and kyoku == 4
    if str(length) == "west+":
        return bakaze >= 2 and kyoku == 4
    return False


def last_dealer_state(meta_row, seat: int, *,
                      game_mode: str = DEFAULT_GAME_MODE) -> dict:
    """Structured last-dealer decision: active flag + provenance.

    ``source`` is one of ``south4``, ``west``, ``east4``, ``south`` (a tonpuu
    in 南入) or ``not_last_dealer``.  The result is a *serving* input: it uses
    only the configured game mode and the current round's public meta (no
    future rounds).  The placement gate additionally excludes games that
    continued to an enchousen after South-4 (``game_ended_after_round``), which
    is a label-side condition.
    """
    m = list(meta_row) if meta_row is not None else []
    mode = str(game_mode or DEFAULT_GAME_MODE)
    if len(m) < 4 or int(m[3]) != int(seat):
        return {"active": False, "source": "not_last_dealer",
                "game_mode": mode, "bakaze": None, "kyoku": None}
    bakaze = int(m[1]) if len(m) > 1 else 0
    kyoku = int(m[2]) if len(m) > 2 else 1
    active = is_last_dealer_turn(m, seat, game_mode=mode)
    if not active:
        source = "not_last_dealer"
    elif mode == "tonpuu":
        source = "east4" if bakaze == 0 else "south"
    elif bakaze >= 2:
        source = "west"
    else:
        source = "south4"
    return {"active": bool(active), "source": source, "game_mode": mode,
            "bakaze": int(bakaze), "kyoku": int(kyoku)}


def is_final_round(meta_row, *,
                   game_mode: str = DEFAULT_GAME_MODE) -> bool:
    """Whether the current round is a **final scheduled round** for the mode.

    Unlike :func:`is_last_dealer_turn` this does not look at the seat: in the
    final round *every* player's declaration can decide the game.  The model is
    served for all seats there (M10.5).

    * ``"hanchan"`` -- South-4, or **any West round** (an enchousen can end at
      the end of any West hand);
    * ``"tonpuu"`` -- East-4, or **any South round** (a 東風戦 that goes 南入
      plays sudden death until someone reaches 30,000).

    Early-ended games (a tobi in E1-E3) are not knowable at the table and are
    deliberately not treated as final; the UI's forced-final switch is the
    explicit opt-in for those games.
    """
    m = list(meta_row) if meta_row is not None else []
    if len(m) < 4:
        return False
    mode = str(game_mode or DEFAULT_GAME_MODE)
    bakaze = int(m[1]) if len(m) > 1 else 0
    kyoku = int(m[2]) if len(m) > 2 else 1
    if mode == "tonpuu":
        return (bakaze == 0 and kyoku == 4) or bakaze >= 1
    if mode == "hanchan":
        return (bakaze == 1 and kyoku == 4) or bakaze >= 2
    return False


def force_final_meta(meta_row, *,
                     game_mode: str = DEFAULT_GAME_MODE) -> list:
    """A synthetic meta that makes a non-final round look like the final one.

    The scores/oya/honba/kyotaku stay the real ones; only the bakaze/kyoku are
    moved to the final scheduled round (South-4 for hanchan, East-4 for
    tonpuu).  An actual final round is returned unchanged.  This is the
    serving-side what-if used by the interface switch for games that are about
    to end early (e.g. a player close to busting).
    """
    m = list(meta_row) if meta_row is not None else []
    while len(m) < 8:
        m.append(0)
    if is_final_round(m, game_mode=game_mode):
        return m
    if str(game_mode or DEFAULT_GAME_MODE) == "tonpuu":
        bakaze, kyoku = 0, 4
    else:
        bakaze, kyoku = 1, 4
    out = list(m)
    out[1] = bakaze
    out[2] = kyoku
    return out


def last_round_state(meta_row, seat: int, *,
                     game_mode: str = DEFAULT_GAME_MODE,
                     force: bool = False) -> dict:
    """Structured final-round decision available to **every** seat.

    ``source`` is ``south4`` / ``west`` / ``east4`` / ``south`` (a tonpuu in
    南入) / ``forced`` / ``not_final``.  ``active`` is true for all four seats
    in the final round; it no longer requires ``seat == oya`` (that is
    ``last_dealer_state``, kept for the ended-only diagnostic slice).

    ``force`` is the serving what-if: it activates the placement objective in a
    non-final round and returns ``meta_used``, a synthetic final-round meta for
    the table lookup (see :func:`force_final_meta`).
    """
    m = list(meta_row) if meta_row is not None else []
    mode = str(game_mode or DEFAULT_GAME_MODE)
    if len(m) < 4:
        return {"active": False, "source": "not_final", "game_mode": mode,
                "bakaze": None, "kyoku": None, "is_dealer": False,
                "forced": bool(force), "meta_used": m}
    bakaze = int(m[1]) if len(m) > 1 else 0
    kyoku = int(m[2]) if len(m) > 2 else 1
    actual = is_final_round(m, game_mode=mode)
    active = bool(actual or force)
    if not active:
        source = "not_final"
    elif not actual:
        source = "forced"
    elif mode == "tonpuu":
        source = "east4" if bakaze == 0 else "south"
    elif bakaze >= 2:
        source = "west"
    else:
        source = "south4"
    return {"active": active, "source": source, "game_mode": mode,
            "bakaze": int(bakaze), "kyoku": int(kyoku),
            "is_dealer": bool(int(m[3]) == int(seat)),
            "forced": bool(force), "meta_used": (force_final_meta(m, game_mode=mode)
                                                 if force else m)}


def gap_bin(value) -> str:
    """Coarse score-gap bucket (absolute points)."""
    x = abs(float(value))
    if x < 3000:
        return "<3k"
    if x < 10000:
        return "3-10k"
    return "10k+"


def gap_key(scores, seat: int) -> tuple:
    """Nearest-above / nearest-below gap buckets for ``seat``."""
    s = int(scores[int(seat)])
    others = [int(x) for i, x in enumerate(scores) if i != int(seat)]
    above = [x for x in others if x > s]
    below = [x for x in others if x < s]
    up = gap_bin(min(above) - s) if above else "none"
    dn = gap_bin(s - max(below)) if below else "none"
    return up, dn


def delta_bucket(delta) -> int:
    """Index into :data:`DELTA_BUCKETS` for a round score delta."""
    v = float(delta)
    for i in range(len(DELTA_BUCKETS) - 1):
        if v < DELTA_BUCKETS[i + 1]:
            return i
    return len(DELTA_BUCKETS) - 2


def phase_of(meta_row) -> str:
    """Coarse round phase for the placement key."""
    m = list(meta_row) if meta_row is not None else [0, 0, 1]
    bakaze = int(m[1]) if len(m) > 1 else 0
    kyoku = int(m[2]) if len(m) > 2 else 1
    if bakaze >= 2:
        return "west"
    if bakaze == 1:
        return "south1_2" if kyoku <= 2 else "south3_4"
    return "east1_2" if kyoku <= 2 else "east3_4"


def _outcome_key(outcome) -> str:
    """Normalise a terminal-outcome name to the placement-table classes."""
    o = str(outcome)
    if o in ("other_tsumo", "other_ron"):
        return "other_win"
    if o == "draw_noten":
        return "draw"
    return o


def placement_key(scores, seat: int, meta_row, outcome: str,
                  delta, dealer: bool | None = None) -> str:
    """Coarsened placement table key.

    ``phase|rank|gap_up|gap_dn|dealer|outcome|delta_bucket``.  This is
    deliberately coarse enough to have support at 40k rounds; the logistic
    backoff carries the rest.  Terminal serving names are normalised
    (``other_tsumo`` / ``other_ron`` -> ``other_win``, ``draw_noten`` ->
    ``draw``) so the branch PMF hits the measured cells.
    """
    rank = int(rank_scores(scores)[int(seat)])
    up, dn = gap_key(scores, seat)
    m = list(meta_row) if meta_row is not None else [0, 0, 1]
    oya = int(m[3]) if len(m) > 3 else 0
    d = int(bool(seat == oya)) if dealer is None else int(bool(dealer))
    return "|".join((phase_of(m), str(rank), up, dn, str(d),
                     _outcome_key(outcome), str(int(delta_bucket(delta)))))


def placement_key_coarse(scores, seat: int, meta_row, outcome: str,
                         delta, dealer: bool | None = None) -> str:
    """The supported coarse key: ``phase|rank|dealer|outcome|delta_bucket``.

    It drops the two gap buckets so the final-round slice keeps
    ``n >= 50`` support; the full key (and the logistic) carries the gaps.
    """
    rank = int(rank_scores(scores)[int(seat)])
    m = list(meta_row) if meta_row is not None else [0, 0, 1]
    oya = int(m[3]) if len(m) > 3 else 0
    d = int(bool(seat == oya)) if dealer is None else int(bool(dealer))
    return "|".join((phase_of(m), str(rank), str(d),
                     _outcome_key(outcome), str(int(delta_bucket(delta)))))
