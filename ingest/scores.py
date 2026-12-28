"""Score reconciliation and red-five normalization for tenhou.net/6 logs.

Two independent repairs run at the end of :func:`ingest.tenhou6.parse`:

**Score reconciliation.**  The per-round ``delta`` rows of a tenhou.net/6 log
come from whichever userscript produced the file, and the old (Equim) and new
(FireMonkey) scripts disagree: the old one writes tenhou's ron/tsumo arithmetic,
the new one writes the raw per-seat score movement.  Neither is trusted.  The
analyzer's contract (``belief.call_labels.score_end``) is

    score_end(start, rows, declared) = start + sum(rows) - 1000 * declared

i.e. the ``hora``/``ryukyoku`` rows include the pot the winner collects but
*not* the 1,000-point sticks the declarers placed on the table (those are
already outside the table scores).  Solve that identity for the rows and every
round has a fixed target:

    target_sum = (next_start - start) + 1000 * declared

where ``next_start`` is the next round's ``scores`` (or the top-level ``sc``
table for the last round).  The log's own rows are kept -- they carry the
winner split for a double/triple ron and the tenpai payments of a draw -- and
the residual ``target_sum - sum(rows)`` is added to the **first** row only.
That reproduces the old capture's rows exactly (residual 0 on all 11 rounds of
the Friendly-South game) and turns the new capture's rows into the same thing,
so both files reconcile to identical arrays.

When ``sc`` is missing (some capture wrappers drop it) the last round has no
target, so the log's convention is detected from the rounds that do have a next
``init``: MJAI-style rows (pot in, sticks out) or raw movement.  Defaults to the
MJAI convention, which is a no-op.

A round's settlement must also balance the pot it moved -- ``1000 * (kyoutaku +
declarations)`` for a win (the winner collects the sticks), ``0`` for a draw --
which holds on every round of the fixture corpus and of all three real captures
that carries a reference table.  A round that does not balance is reported as a
warning: that is how a stale ``init`` table or a stale ``sc`` shows up without
throwing the round away.  A last round with neither a next ``init`` nor ``sc``
has nothing to check against and is left as the log wrote it.

**Red normalization.**  Old captures sometimes lose red-five identity: a round
then holds four *black* copies of one five and no red one, which
:class:`belief.wallbuild.WallBuilder` rejects (``tile_limit`` is 3 black + 1
red with aka on).  One copy is remapped to the red id.  The copy must be one the
owner never spends (never discards, calls with, or kans) or a dora/ura marker:
those are exactly the copies whose removal cannot make a later event reference
a tile the hand no longer holds.  If every copy is spent the identity is
unrecoverable; the round is left alone with a warning and the per-round skip in
``ingest.rounds`` drops it.
"""

from __future__ import annotations

from collections import Counter

from analysis.tiles import tile_to_string

from .tenhou6 import Tenhou6Log, Tenhou6Round

__all__ = [
    "CONVENTION_MJAI",
    "CONVENTION_MOVEMENT",
    "END_KINDS",
    "FIVES",
    "apply",
    "declared_seats",
    "detect_convention",
    "end_kind",
    "normalize_reds",
    "reconcile",
    "score_end",
]

#: Result token -> ``meta`` end kind: 0 win, 1 exhaustive draw, 2 abortive draw.
#: ``流し満貫`` is a nagashi mangan: paid like a win but recorded as a draw.
END_KINDS = {"和了": 0, "流局": 1, "流し満貫": 1}
END_KIND_ABORTIVE = 2

#: Row conventions a log can follow (see the module docstring).
CONVENTION_MJAI = "mjai"
CONVENTION_MOVEMENT = "movement"

#: ``(black five, red five)`` per suit, in MahJax tile ids.
FIVES = ((4, 34), (13, 35), (22, 36))

#: Riichi stick value.
STICK = 1000


def end_kind(token: str) -> int:
    """End kind for a round result token (0 win, 1 draw, 2 abortive)."""
    return END_KINDS.get(token, END_KIND_ABORTIVE)


def declared_seats(rnd: Tenhou6Round) -> list[int]:
    """Seats that declared riichi in the round, one flag each.

    The parser expands ``rNN``/``r60`` into a ``reach`` entry followed by its
    discard, so a declaration is visible without replaying the round.
    """
    out = [0, 0, 0, 0]
    for p, acts in enumerate(rnd.players):
        if any(d.kind == "reach" for d in acts.discards):
            out[p] = 1
    return out


def score_end(scores_start, round_deltas, declared) -> list[int]:
    """Stick-corrected end-of-round scores.

    Mirrors :func:`belief.call_labels.score_end` exactly (kept local so the
    ingestion layer stays independent of the model package).
    """
    out = [int(x) for x in scores_start]
    if round_deltas is not None:
        for row in round_deltas:
            for s in range(4):
                out[s] += int(row[s])
    if declared is not None:
        for s in range(4):
            if declared[s]:
                out[s] -= STICK
    return out


def _row_sum(rnd: Tenhou6Round) -> list[int]:
    """Per-seat sum of the round's result rows (zeros when there is no row)."""
    out = [0, 0, 0, 0]
    for row in rnd.rows:
        for s in range(4):
            out[s] += int(row[s])
    return out


def detect_convention(log: Tenhou6Log) -> str:
    """Whether the log's rows are MJAI-style or raw score movement.

    Votes over every round that has a following ``init`` table.  A round with
    no riichi declaration satisfies both hypotheses, so ties fall back to the
    MJAI convention (which changes nothing).
    """
    rounds = log.rounds
    mjai = 0
    movement = 0
    for i, rnd in enumerate(rounds[:-1]):
        moved = [int(rounds[i + 1].scores[s]) - int(rnd.scores[s]) for s in range(4)]
        base = _row_sum(rnd)
        declared = declared_seats(rnd)
        if [base[s] - STICK * declared[s] for s in range(4)] == moved:
            mjai += 1
        if base == moved:
            movement += 1
    return CONVENTION_MOVEMENT if movement > mjai else CONVENTION_MJAI


def _move_rows(rnd: Tenhou6Round, base: list[int], target: list[int]) -> None:
    """Rewrite the round's rows so that they sum to ``target``.

    The first row absorbs the residual, which keeps the split between the
    winners of a double/triple ron and the tenpai payments of a draw.  A round
    with no row at all (an abortive draw) gains a single row when the scores
    actually moved and keeps its empty result otherwise.
    """
    residual = [target[s] - base[s] for s in range(4)]
    if not rnd.rows:
        if any(residual):
            rnd.rows = [list(target)]
        return
    if any(residual):
        first = rnd.rows[0]
        rnd.rows[0] = [int(first[s]) + residual[s] for s in range(4)]


def reconcile(log: Tenhou6Log) -> list[str]:
    """Rewrite every round's result rows into the analyzed convention.

    Mutates ``Tenhou6Round.rows`` in place and returns warnings.  Applying it
    twice is a no-op: after the first pass the residual of every round is 0.
    """
    warnings: list[str] = []
    rounds = log.rounds
    if not rounds:
        return warnings
    declared = [declared_seats(rnd) for rnd in rounds]
    convention = detect_convention(log)
    for i, rnd in enumerate(rounds):
        base = _row_sum(rnd)
        nxt = rounds[i + 1].scores if i + 1 < len(rounds) else log.sc
        if nxt is None:
            # Last round of a log without a final table: trust the detected
            # convention.  MJAI-style rows already sum to the target.  There is
            # no reference table left to check the settlement against.
            if convention == CONVENTION_MOVEMENT:
                target = [base[s] + STICK * declared[i][s] for s in range(4)]
            else:
                target = base
            _move_rows(rnd, base, target)
            continue
        target = [
            int(nxt[s]) - int(rnd.scores[s]) + STICK * declared[i][s]
            for s in range(4)
        ]
        _move_rows(rnd, base, target)
        # The settlement must conserve the table: a win collects the pot (this
        # round's sticks plus the ones already on the table), a draw collects
        # nothing.  A stale ``init`` table or ``sc`` breaks this balance.
        pot = 0
        if end_kind(rnd.end_token) == 0:
            pot = STICK * (int(rnd.kyoutaku) + sum(declared[i]))
        if sum(target) != pot:
            warnings.append(
                f"round {i}: the settlement {target} does not balance the "
                f"{pot}-point pot the round should have moved "
                "(stale scores in the log?)"
            )
    return warnings


def _spent_tiles(rnd: Tenhou6Round) -> list[set[int]]:
    """Per player, the tile ids their own actions consume from their hand.

    That is the tiles of their discards (a tsumogiri included: the drawn tile
    leaves the hand again), the tiles consumed by a chi/pon/daiminkan, and the
    tiles of an ankan/kakan.  The called tile of a chi/pon/kan is *not* here --
    it comes off somebody else's river.
    """
    out: list[set[int]] = []
    for acts in rnd.players:
        used: set[int] = set()
        for take in acts.takes:
            used.update(int(t) for t in take.consumed)
        for d in acts.discards:
            if d.pai is not None:
                used.add(int(d.pai))
            used.update(int(t) for t in d.consumed)
        out.append(used)
    return out


def _owner_seat(rnd: Tenhou6Round, ref) -> int | None:
    """Seat that placed the referenced tile, or ``None`` for a dead-wall marker."""
    for p, acts in enumerate(rnd.players):
        if ref.container is acts.haipai:
            return p
        for take in acts.takes:
            if ref.container is take:
                return p
    return None


def normalize_reds(log: Tenhou6Log) -> list[str]:
    """Restore red-five identity in rounds that lost it.

    A round holding four black copies of one five and no red copy is repaired by
    remapping a single copy -- one the owner never spends, or a dora/ura marker,
    so that no later event can reference a tile the hand no longer holds.
    Mutates the parsed tile ids in place and returns warnings.
    """
    warnings: list[str] = []
    if not log.aka:
        return warnings
    for i, rnd in enumerate(log.rounds):
        refs = rnd.placed_tile_refs()
        counts = Counter(ref.get() for ref in refs)
        for black, red in FIVES:
            if counts.get(black, 0) != 4 or counts.get(red, 0):
                continue
            spent = _spent_tiles(rnd)
            chosen = None
            for ref in refs:
                if ref.get() != black:
                    continue
                seat = _owner_seat(rnd, ref)
                if seat is None or black not in spent[seat]:
                    chosen = ref
                    break
            if chosen is None:
                warnings.append(
                    f"round {i}: four black {tile_to_string(black)} and no red "
                    "five; every copy is spent, so the red identity cannot be "
                    "restored"
                )
                continue
            chosen.set(red)
    return warnings


def apply(log: Tenhou6Log) -> list[str]:
    """Run both repairs (reds, then scores) and return the warnings."""
    warnings = normalize_reds(log)
    warnings.extend(reconcile(log))
    return warnings
