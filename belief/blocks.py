"""M12 tile logic: five-block decomposition and per-discard break analysis.

Pure rule engine.  The measured EV is keyed by a coarse ``ukeire_bin`` and
cannot tell an isolated terminal from a ryanmen tile; This module follows the
book ``Riichi Mahjong Strategy`` chapter 1:

* four groups + one head (five blocks);
* discard classes ``isolated`` < ``complex joint`` < ``joint`` < ``pair`` <
  ``group`` (the first is the safest to cut);
* isolated ``guest wind < 1/9 << 2/8 << 3-7 <<< 3445/3456``;
* joints ``penchan << outer kanchan << inner kanchan <<< ryanmen``;
* pairs A/B/C (honour/terminal, 2/8, middle), two/three-pair rules;
* more than five blocks -> break the weakest block completely.

Chiitoitsu and kokushi are **not** five-block hands.  A closed hand reports
both special shanten values; ``special="chiitoi"`` wins when it is closer than
the group hand (or equal with >= 5 pairs -- professionals prefer chiitoi over a
slow toitoi), ``special="kokushi"`` only when strictly closer.  The block key
then becomes ``chiitoi:p6s1`` / ``kokushi:d13p1``.

No model, no scan, no privileged field.  ``best_structure`` is a deterministic
beam search; the tests exercise the ordering, the EV/UI use the beam.
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from .prior import NUM_TYPES

__all__ = [
    "BREAK_RANK", "BLOCK_VALUE", "RYANKAN_MODE", "ALIGN_RYANKAN",
    "RYANKAN_VALUE", "LONG_RYANKAN_VALUE", "best_structure", "discard_effects",
    "mechanical_key", "hiso_key", "five_block_confirmed",
    "five_block_quality_ok", "block_bin", "tile_class", "kokushi_policy",
    "KOKUSHI_UNIQUE_ATTEMPT", "KOKUSHI_UNIQUE_DESPERATE",
]


#: discard-class order (lower = safer to discard)
BREAK_RANK = {"isolated": 0, "complex": 1, "taatsu": 2, "pair": 3,
              "group": 4}


#: M30 Phase 2: the book (Ch.4 *Ryankan (4)* / *Ryankan Frames*) ranks a
#: ryankan **above** a regular kanchan ("Ryankans are better than regular
#: kanchans") while the legacy table below priced it below one.  ``align``
#: moves the structural weight between kanchan and ryanmen and enables the
#: long-ryankan block (``a,a+2,a+2,a+4``).  Default ``legacy`` keeps every
#: pre-M30 result bit-identical.
RYANKAN_MODE = os.environ.get("BELIEF_BLOCK_RYANKAN", "legacy").lower()
ALIGN_RYANKAN = RYANKAN_MODE in ("align", "1", "on", "true", "yes")
RYANKAN_VALUE = float(os.environ.get("BELIEF_RYANKAN_VALUE", "34"))
LONG_RYANKAN_VALUE = float(os.environ.get("BELIEF_LONG_RYANKAN_VALUE", "38"))

#: structural weights (relative, not points)
BLOCK_VALUE = {"group": 100.0, "triplet": 100.0, "sequence": 100.0,
               "pair": 30.0, "ryanmen": 45.0, "kanchan": 30.0,
               "penchan": 20.0, "ryankan": 25.0, "long_ryankan": 25.0,
               "isolated": 0.0}
if ALIGN_RYANKAN:
    BLOCK_VALUE["ryankan"] = float(RYANKAN_VALUE)
    BLOCK_VALUE["long_ryankan"] = float(LONG_RYANKAN_VALUE)
_HEAD_BONUS = 20.0
_ISOLATED_VALUE = {"middle": 5.0, "2-8": 3.0, "terminal": 1.0,
                   "yakuhai": 2.0, "guest_wind": 0.0}
#: discard preference among isolated tiles (lower = cut first): the book's
#: ``guest wind < 1/9 << isolated yakuhai < 2/8 << 3-7``.
_ISOLATED_RANK = {"guest_wind": 0, "terminal": 1, "yakuhai": 2,
                  "2-8": 3, "middle": 4}
_TERMINAL_HONOUR = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
_TAATSU_KINDS = frozenset(("ryanmen", "kanchan", "penchan", "ryankan",
                           "long_ryankan"))

#: M12.3d kokushi attempt thresholds (the current theory: 11 unique terminal/
#: honour types is a clear attempt, 10 only when desperate for a big hand,
#: 9 or fewer is not worth it).  The measured ``special_open`` table in
#: ``belief/config/m12_special_rules.json`` can refine the displayed rate.
KOKUSHI_UNIQUE_ATTEMPT = 11
KOKUSHI_UNIQUE_DESPERATE = 10


@lru_cache(maxsize=1)
def _special_rules() -> dict:
    """Optional measured kokushi config (theory constants if absent)."""
    try:
        from pathlib import Path
        import json
        p = Path(__file__).resolve().parent / "config" / "m12_special_rules.json"
        with p.open() as f:
            return dict(json.load(f) or {})
    except Exception:                    # pragma: no cover - optional file
        return {}


def kokushi_policy(v, *, r34=None, desperate: bool = False,
                   turn: int | None = None) -> dict:
    """Rule status of a kokushi attempt from the terminal/honour inventory.

    ``unique`` counts distinct terminal/honour types.  A missing type with no
    live copy makes the hand impossible; otherwise the theory thresholds are
    used (11 = strong, 10 = only when ``desperate``, <= 9 = no).  ``turn`` is
    accepted for the early-play caller and recorded for the UI.
    """
    counts = _counts(v)
    th = [int(counts[k]) for k in _TERMINAL_HONOUR]
    unique = int(sum(1 for x in th if x > 0))
    pair = bool(any(x >= 2 for x in th))
    missing = [int(k) for k in _TERMINAL_HONOUR if int(counts[k]) <= 0]
    if r34 is None:
        missing_live = len(missing)
    else:
        live = [int(r34[k]) for k in missing]
        missing_live = int(sum(1 for x in live if x > 0))
    rules = _special_rules()
    attempt_u = int(rules.get("unique_attempt", KOKUSHI_UNIQUE_ATTEMPT))
    desperate_u = int(rules.get("unique_desperate",
                                KOKUSHI_UNIQUE_DESPERATE))
    possible = bool(missing_live == len(missing))
    attempt = bool(possible and (unique >= attempt_u
                                 or (unique == desperate_u and desperate)))
    if not possible:
        level = "impossible"
    elif unique >= attempt_u:
        level = "strong"
    elif unique == desperate_u and attempt:
        level = "desperate"
    else:
        level = "no"
    measured = (rules.get("measured") or {}).get(str(unique)) or {}
    return {
        "unique": int(unique),
        "pair": bool(pair),
        "missing": int(len(missing)),
        "missing_live": int(missing_live),
        "shanten": int(13 - unique - (1 if pair else 0)),
        "attempt": bool(attempt),
        "level": level,
        "desperate": bool(desperate),
        "turn": (None if turn is None else int(turn)),
        "win_rate": measured.get("win_rate"),
        "n": measured.get("n"),
        "source": "measured" if measured else "theory",
    }


def _f(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)


def tile_class(k: int, *, seat: int | None = None, oya: int | None = None,
               bakaze: int | None = None) -> str:
    """Book class of one isolated tile (guest wind < 1/9 < yakuhai < 2/8 < 3-7)."""
    k = int(k)
    if k >= 27:
        functional = {31, 32, 33}
        if seat is not None:
            functional.add(27 + (int(seat) - int(oya or 0)) % 4)
        if bakaze is not None:
            functional.add(27 + int(bakaze) % 4)
        return "yakuhai" if k in functional else "guest_wind"
    rank = k % 9 + 1
    if rank in (1, 9):
        return "terminal"
    if rank in (2, 8):
        return "2-8"
    return "middle"


def _block(kind: str, tiles) -> dict:
    return {"kind": str(kind), "tiles": tuple(int(t) for t in tiles),
            "value": float(BLOCK_VALUE.get(str(kind), 0.0))}


def _canon(blocks) -> tuple:
    """Canonical, order-independent signature used for de-duplication."""
    return tuple(sorted((str(b["kind"]), tuple(int(t) for t in b["tiles"]))
                        for b in blocks))


def _suit_decomps(counts: tuple) -> tuple:
    """All decompositions of one 9-rank suit (cached, bounded)."""
    return _suit_decomps_cached(tuple(max(0, int(x)) for x in counts))


@lru_cache(maxsize=4096)
def _suit_decomps_cached(counts: tuple) -> tuple:
    if not any(counts):
        return ((),)
    i = next(j for j, c in enumerate(counts) if c)
    n = int(counts[i])
    out = []

    def _take(blocks, use):
        rest = list(counts)
        for j in use:
            rest[j] -= 1
        for tail in _suit_decomps_cached(tuple(rest)):
            out.append(tuple(blocks) + tuple(tail))

    # complete groups first: the book never decomposes a complete group
    if n >= 3:
        _take((_block("triplet", (i, i, i)),), (i, i, i))
    if i <= 6 and counts[i + 1] and counts[i + 2]:
        _take((_block("sequence", (i, i + 1, i + 2)),), (i, i + 1, i + 2))
    if n >= 2:
        _take((_block("pair", (i, i)),), (i, i))
    if i + 1 < 9 and counts[i + 1]:
        kind = "penchan" if i in (0, 7) else "ryanmen"
        _take((_block(kind, (i, i + 1)),), (i, i + 1))
    if i + 2 < 9 and counts[i + 2]:
        _take((_block("kanchan", (i, i + 2)),), (i, i + 2))
    # ryankan (3-5-7 style): a three-tile complex joint
    if i + 4 < 9 and counts[i + 2] and counts[i + 4]:
        _take((_block("ryankan", (i, i + 2, i + 4)),),
              (i, i + 2, i + 4))
    # long ryankan (3-5-5-7): the extended middle.  Book Ch.4 *Ryankan (4)*;
    # only enabled by the M30 ``align`` arm so the legacy decomposition is
    # bit-identical.
    if (ALIGN_RYANKAN and i + 4 < 9 and counts[i]
            and counts[i + 2] >= 2 and counts[i + 4]):
        _take((_block("long_ryankan", (i, i + 2, i + 2, i + 4)),),
              (i, i + 2, i + 2, i + 4))
    _take((_block("isolated", (i,)),), (i,))

    seen = set()
    uniq = []
    for blocks in out:
        sig = _canon(blocks)
        if sig in seen:
            continue
        seen.add(sig)
        uniq.append(blocks)
    uniq.sort(key=_part_score, reverse=True)
    return tuple(uniq[:48])


def _honour_decomps(counts: tuple) -> tuple:
    """Decompositions of the seven honour types (triplets/pairs/singles)."""
    return _honour_decomps_cached(tuple(max(0, int(x)) for x in counts))


@lru_cache(maxsize=1024)
def _honour_decomps_cached(counts: tuple) -> tuple:
    if not any(counts):
        return ((),)
    i = next(j for j, c in enumerate(counts) if c)
    n = int(counts[i])
    out = []

    def _take(blocks, use):
        rest = list(counts)
        for j in use:
            rest[j] -= 1
        for tail in _honour_decomps_cached(tuple(rest)):
            out.append(tuple(blocks) + tuple(tail))

    if n >= 3:
        _take((_block("triplet", (27 + i, 27 + i, 27 + i)),), (i, i, i))
    if n >= 2:
        _take((_block("pair", (27 + i, 27 + i)),), (i, i))
    _take((_block("isolated", (27 + i,)),), (i,))
    seen = set()
    uniq = []
    for blocks in out:
        sig = _canon(blocks)
        if sig in seen:
            continue
        seen.add(sig)
        uniq.append(blocks)
    uniq.sort(key=_part_score, reverse=True)
    return tuple(uniq[:24])


def _part_score(blocks) -> float:
    """Local score of a suit/honour decomposition (before global penalties)."""
    return sum(float(b["value"]) for b in blocks)


def _counts(v) -> tuple:
    a = np.asarray(v, dtype=np.int64).reshape(-1)
    return tuple(int(x) for x in a[:NUM_TYPES])


def _structure_from_blocks(blocks, *, special: str | None = None,
                           shanten: int | None = None,
                           special_candidates=None, r34=None,
                           seat=None, oya=None, bakaze=None) -> dict:
    groups = [b for b in blocks if b["kind"] in ("triplet", "sequence")]
    pairs = [b for b in blocks if b["kind"] == "pair"]
    taatsu = [b for b in blocks if b["kind"] in _TAATSU_KINDS]
    isolated = [b for b in blocks if b["kind"] == "isolated"]
    n_groups, n_pairs = len(groups), len(pairs)
    n_taatsu, n_isolated = len(taatsu), len(isolated)
    n_blocks = n_groups + n_pairs + n_taatsu
    has_head = n_pairs >= 1
    headless = not has_head and n_groups < 4
    overrun = max(0, n_blocks - 5)
    score = sum(float(b["value"]) for b in blocks)
    if n_pairs == 1:
        score += _HEAD_BONUS
    for b in isolated:
        t = int(b["tiles"][0])
        score += _ISOLATED_VALUE.get(
            tile_class(t, seat=seat, oya=oya, bakaze=bakaze), 0.0)
    if overrun:
        score -= 18.0 * overrun
    if headless:
        score -= 12.0
    # upgrade potential: live copies that improve a joint / make a triplet
    upgrade = 0
    live = (np.asarray(r34, dtype=np.int64).reshape(-1)
            if r34 is not None else None)
    for b in taatsu:
        tiles = list(b["tiles"])
        for k in tiles:
            for d in (-1, 1):
                j = int(k) + d
                if 0 <= j < 34 and int(k) // 9 == int(j) // 9:
                    upgrade += int(live[j]) if live is not None else 2
        if len(tiles) == 2 and abs(int(tiles[1]) - int(tiles[0])) == 2:
            j = (int(tiles[0]) + int(tiles[1])) // 2
            upgrade += int(live[j]) if live is not None else 2
    for b in pairs:
        k = int(b["tiles"][0])
        upgrade += int(live[k]) if live is not None else 2
    # display fact: a pair with a nearby floating tile (penchan / kanchan pair)
    complex_joints = []
    pair_tiles = {int(b["tiles"][0]) for b in pairs}
    for b in isolated:
        t = int(b["tiles"][0])
        for p in pair_tiles:
            if p // 9 == t // 9 and abs(p - t) in (1, 2):
                complex_joints.append((p, t))
                break
    key = block_bin({"special": special, "n_groups": n_groups,
                     "n_taatsu": n_taatsu, "n_pairs": n_pairs,
                     "n_isolated": n_isolated, "has_head": has_head})
    return {
        "special": special,
        "special_candidates": list(special_candidates or []),
        "blocks": list(blocks),
        "groups": groups, "pairs": pairs, "taatsu": taatsu,
        "isolated": isolated, "complex_joints": complex_joints,
        "n_groups": n_groups, "n_pairs": n_pairs,
        "n_taatsu": n_taatsu, "n_isolated": n_isolated,
        "n_blocks": n_blocks, "has_head": bool(has_head),
        "headless": bool(headless), "overrun": bool(overrun),
        "block_score": float(score),
        "upgrade_potential": int(upgrade),
        "key": key, "shanten": (None if shanten is None else int(shanten)),
        "source": "beam",
    }


def _special_structures(v, *, closed, shanten, r34, seat, oya, bakaze,
                        special_candidates) -> list:
    """Chiitoi / kokushi structures for a closed hand (never five-block)."""
    if not closed:
        return []
    out = []
    pairs = [k for k in range(34) if int(v[k]) >= 2]
    singles = [k for k in range(34) if int(v[k]) == 1]
    blocks = []
    for k in pairs:
        blocks.append(_block("pair", (k, k)))
    for k in singles:
        blocks.append(_block("isolated", (k,)))
    chi = _structure_from_blocks(
        blocks, special="chiitoi", shanten=shanten,
        special_candidates=special_candidates, r34=r34, seat=seat, oya=oya,
        bakaze=bakaze)
    chi["n_blocks"] = len(pairs)            # pair blocks, not five-block
    chi["chiitoi_pairs"] = len(pairs)
    chi["chiitoi_singles"] = len(singles)
    chi["key"] = block_bin(chi)
    out.append(chi)
    th_pairs = [k for k in pairs if k in _TERMINAL_HONOUR]
    th_single = [k for k in singles if k in _TERMINAL_HONOUR]
    kblocks = []
    if th_pairs:
        kblocks.append(_block("pair", (th_pairs[0], th_pairs[0])))
    for k in th_single:
        kblocks.append(_block("isolated", (k,)))
    for k in th_pairs[1:]:
        kblocks.append(_block("isolated", (k,)))
    kok = _structure_from_blocks(
        kblocks, special="kokushi", shanten=shanten,
        special_candidates=special_candidates, r34=r34, seat=seat, oya=oya,
        bakaze=bakaze)
    kok["n_blocks"] = len(kblocks)
    out.append(kok)
    return out


def _shift_blocks(blocks, base: int) -> tuple:
    """Shift a suit-local decomposition into absolute 34-type indices."""
    out = []
    for b in blocks:
        out.append({"kind": str(b["kind"]),
                    "tiles": tuple(int(t) + int(base) for t in b["tiles"]),
                    "value": float(b["value"])})
    return tuple(out)


def _beam_structures(v, *, r34, limit: int = 16) -> list:
    """Combine per-suit beam decompositions into global structures."""
    suit_parts = []
    for s in range(3):
        counts = tuple(int(v[s * 9 + r]) for r in range(9))
        parts = [_shift_blocks(blocks, s * 9)
                 for blocks in list(_suit_decomps(counts))[:max(4, limit)]]
        suit_parts.append(parts)
    suit_parts.append(list(_honour_decomps(
        tuple(int(v[27 + r]) for r in range(7))))[:max(4, limit)])
    partial = [()]
    for part in suit_parts:
        merged = []
        for base in partial:
            for blocks in part:
                merged.append(tuple(base) + tuple(blocks))
        merged.sort(key=_part_score, reverse=True)
        seen = set()
        keep = []
        for blocks in merged:
            sig = _canon(blocks)
            if sig in seen:
                continue
            seen.add(sig)
            keep.append(blocks)
            if len(keep) >= limit:
                break
        partial = keep
    return list(partial)


def best_structure(v, *, closed: bool = True, shanten: int | None = None,
                   r34=None, seat: int | None = None, oya: int | None = None,
                   bakaze: int | None = None, fast: bool = False) -> dict:
    """Best deterministic block structure of a 13/14/15-tile hand.

    ``shanten`` is the group shanten already computed by the caller.  The
    chiitoi/kokushi candidates are always reported for a closed hand; the
    special plan is selected only when it is at least as close as the group
    hand (chiitoi wins ties at >= 5 pairs).  No learned input is read.
    """
    counts = _counts(v)
    total = int(sum(counts))
    pairs = sum(1 for c in counts if c >= 2)
    distinct = sum(1 for c in counts if c > 0)
    chiitoi_shanten = (6 - pairs + max(0, 7 - distinct)) if closed else None
    th = [int(counts[k]) for k in _TERMINAL_HONOUR]
    th_distinct = sum(1 for c in th if c > 0)
    th_pair = any(c >= 2 for c in th)
    kokushi_shanten = (13 - th_distinct - (1 if th_pair else 0)) if closed \
        else None
    special_candidates = []
    if closed:
        special_candidates.append({
            "kind": "chiitoi", "shanten": int(chiitoi_shanten),
            "pairs": int(pairs), "singles": int(total - 2 * pairs),
            "possible": bool(chiitoi_shanten <= 6),
        })
        special_candidates.append({
            "kind": "kokushi", "shanten": int(kokushi_shanten),
            "distinct": int(th_distinct), "pair": bool(th_pair),
            "possible": bool(kokushi_shanten <= 13),
            **{k: v for k, v in kokushi_policy(counts, r34=r34).items()
               if k in ("attempt", "level", "missing", "missing_live",
                        "win_rate", "n", "source")},
        })
    special = None
    # a 15-tile post-claim state is not a finished 13/14-tile structure; do
    # not let the special-plan selector claim it.  The candidates are still
    # reported for the diagnostic.
    if closed and total <= 14:
        if shanten is None:
            if chiitoi_shanten <= 1:
                special = "chiitoi"
            elif kokushi_shanten <= 1:
                special = "kokushi"
        else:
            sh = int(shanten)
            if chiitoi_shanten < sh or (chiitoi_shanten == sh and pairs >= 5):
                special = "chiitoi"
            if kokushi_shanten < sh and (special is None or
                                         kokushi_shanten < chiitoi_shanten):
                special = "kokushi"
    if special in ("chiitoi", "kokushi"):
        specs = _special_structures(
            counts, closed=closed, shanten=shanten, r34=r34, seat=seat,
            oya=oya, bakaze=bakaze,
            special_candidates=special_candidates)
        chosen = next(x for x in specs if x["special"] == special)
        chosen["source"] = "special"
        chosen["kokushi"] = (kokushi_policy(counts, r34=r34)
                             if closed else None)
        return chosen

    beam = _beam_structures(counts, r34=r34, limit=(8 if fast else 24))
    best = None
    for blocks in beam:
        st = _structure_from_blocks(
            blocks, special=None, shanten=shanten,
            special_candidates=special_candidates, r34=r34, seat=seat,
            oya=oya, bakaze=bakaze)
        if best is None or st["block_score"] > best["block_score"]:
            best = st
    res = best or _structure_from_blocks(
        [], special=None, shanten=shanten,
        special_candidates=special_candidates, r34=r34, seat=seat, oya=oya,
        bakaze=bakaze)
    res["kokushi"] = kokushi_policy(counts, r34=r34) if closed else None
    return res


def _role_of_tile(structure: dict, tile: int) -> tuple[str, str | None]:
    """Role of ``tile`` in a structure -> ``(break_class, subtype)``."""
    k = int(tile)
    for b in structure.get("groups") or []:
        if k in b["tiles"]:
            return "group", str(b["kind"])
    for b in structure.get("taatsu") or []:
        if k in b["tiles"]:
            return "taatsu", str(b["kind"])
    for b in structure.get("pairs") or []:
        if k in b["tiles"]:
            return "pair", "pair"
    return "isolated", None


def _dora_distance(k: int, dora_counts) -> int | None:
    """Rank distance from ``k`` to the nearest dora type in its suit.

    ``0`` means the tile itself is dora, ``1``/``2``/``3`` are the book's
    dora-neighbour ranks, and ``None`` means no same-suit dora exists.  The
    distance is symmetric, so it works for both "1 away from dora" and "dora
    suji" (3 away) annotations.
    """
    if not dora_counts:
        return None
    k = int(k)
    if k >= 27:
        return 0 if int(dora_counts.get(k, 0) or 0) > 0 else None
    best = None
    suit, rank = k // 9, k % 9
    for d, c in (dora_counts or {}).items():
        d = int(d)
        if int(c or 0) <= 0 or d >= 27 or d // 9 != suit:
            continue
        dist = abs(int(d % 9) - rank)
        if best is None or dist < best:
            best = dist
    return best


def discard_effects(before_v, after_v, tile: int, *, before=None, after=None,
                    closed: bool = True, shanten_before: int | None = None,
                    shanten_after: int | None = None, r34=None,
                    seat: int | None = None, oya: int | None = None,
                    bakaze: int | None = None, fast: bool = False,
                    dora_counts=None, red: bool = False,
                    value_tiles: bool = False) -> dict:
    """Per-discard structural effects: what block the discard breaks.

    The role comes from the best **before** structure; preservation/delta
    compare the best before and after structures.  The function is additive:
    it never changes the EV, it only explains it.

    ``dora_counts`` (optional ``{34-type: copies}``) adds the M12.3 value-tile
    annotation: an isolated dora (or a dora that is about to be discarded) is
    one book rank better to keep, while its neighbours / suji get the book's
    smaller adjustments.  ``red`` marks a red-five discard as dora/aka.
    """
    k = int(tile)
    b = before if before is not None else best_structure(
        before_v, closed=closed, shanten=shanten_before, r34=r34,
        seat=seat, oya=oya, bakaze=bakaze, fast=fast)
    a = after if after is not None else best_structure(
        after_v, closed=closed, shanten=shanten_after, r34=r34,
        seat=seat, oya=oya, bakaze=bakaze, fast=fast)
    brk, subtype = _role_of_tile(b, k)
    cls = tile_class(k, seat=seat, oya=oya, bakaze=bakaze)
    base_rank = int(_ISOLATED_RANK.get(cls, 9))
    is_dora = bool(red) or (bool(dora_counts)
                            and int((dora_counts or {}).get(k, 0) or 0) > 0)
    is_yakuhai = cls == "yakuhai"
    value_tile = bool(value_tiles and (is_dora or is_yakuhai))
    dora_dist = _dora_distance(k, dora_counts)
    held_dora = False
    if dora_counts:
        vv = _counts(before_v)
        held_dora = any(int(vv[int(d)]) > 0
                        for d, c in (dora_counts or {}).items()
                        if int(c or 0) > 0 and 0 <= int(d) < NUM_TYPES)
    # Rank is a *discard* rank (lower = cut first).  An isolated value tile
    # moves one rank later, exactly the book's "isolated dora is one rank
    # higher"; a dora neighbour moves later too, while dora suji moves earlier
    # when we already hold the dora.
    rank_after = base_rank
    if value_tiles and brk == "isolated":
        if value_tile:
            rank_after += 1
        if dora_dist == 1 and not is_dora:
            rank_after += 1
        if dora_dist == 3 and held_dora and not is_dora:
            rank_after -= 1
        rank_after = max(0, min(5, int(rank_after)))
    before_w = (100.0 * b["n_groups"] + 20.0 * b["n_taatsu"]
                + 15.0 * b["n_pairs"])
    after_w = (100.0 * a["n_groups"] + 20.0 * a["n_taatsu"]
               + 15.0 * a["n_pairs"])
    return {
        "tile": k,
        "breaks": brk, "break_subtype": subtype,
        "break_rank": int(BREAK_RANK.get(brk, 9)),
        "isolated_class": cls,
        "isolated_rank": int(rank_after) if brk == "isolated" else 9,
        # M12.3 value-tile facts (book chapter 1, "Dora in closed hands"):
        # an isolated dora / yakuhai is one rank better to keep, its 1-away
        # neighbours are stronger, and dora suji is weaker while holding dora.
        "is_dora": bool(is_dora), "is_aka": bool(red),
        "is_yakuhai": bool(is_yakuhai), "value_tile": bool(value_tile),
        "dora_distance": (None if dora_dist is None else int(dora_dist)),
        "held_dora": bool(held_dora),
        "block_preservation": float(after_w - before_w),
        "block_score_delta": float(a["block_score"] - b["block_score"]),
        "upgrade_delta": int(a["upgrade_potential"]
                             - b["upgrade_potential"]),
        "head_kept": bool(a["has_head"]),
        "pair_count_after": int(a["n_pairs"]),
        "blocks_before": {
            "groups": int(b["n_groups"]),
            "taatsu": int(b["n_taatsu"]),
            "pairs": int(b["n_pairs"]),
            "isolated": int(b["n_isolated"]),
            # the joint quality is what separates a *good* five-block hand
            # from a block count that is only nominally five (M20)
            "taatsu_kinds": [str(x.get("kind"))
                             for x in (b.get("taatsu") or [])],
            "special": b.get("special")},
        "blocks_after": {
            "groups": int(a["n_groups"]),
            "taatsu": int(a["n_taatsu"]),
            "pairs": int(a["n_pairs"]),
            "isolated": int(a["n_isolated"]),
            "taatsu_kinds": [str(x.get("kind"))
                             for x in (a.get("taatsu") or [])],
            "special": a.get("special")},
        "key_after": a["key"],
        "special_before": b.get("special"),
        "special_after": a.get("special"),
        "source": "rule_projection",
    }


def five_block_confirmed(row: dict) -> bool:
    """True when the pre-discard hand already has >= 5 block units.

    Five-block theory counts **groups + taatsu + pairs** as blocks.  Uses
    ``blocks_before`` (the 14/15-tile pre-discard structure) and falls back to
    ``blocks_after`` for callers that only carry the post-discard analysis.
    """
    b = row.get("block") or {}
    for key in ("blocks_before", "blocks_after"):
        s = b.get(key) or {}
        n = sum(int(s.get(k) or 0) for k in ("groups", "taatsu", "pairs"))
        if n:
            return bool(n >= 5)
    return False


def five_block_quality_ok(row: dict) -> bool:
    """A *good* five-block hand, not merely five block units (M20).

    The RMS chapter-1 tile logic wants good joints: at least one ryanmen /
    ryankan, and either two joints or three complete groups.  A hand whose
    five blocks are penchan/kanchan-heavy with a dead pair (760060 E1: two
    groups, one penchan, two pairs, no ryanmen) is slow even though it has
    five blocks; there the early book order should still decide.  The count
    gate itself is :func:`five_block_confirmed`.
    """
    if not five_block_confirmed(row):
        return False
    b = row.get("block") or {}
    s = b.get("blocks_before") or b.get("blocks_after") or {}
    n_groups = int(s.get("groups") or 0)
    n_taatsu = int(s.get("taatsu") or 0)
    kinds = [str(k) for k in (s.get("taatsu_kinds") or [])]
    good = sum(1 for k in kinds if k in ("ryanmen", "ryankan"))
    return bool(good >= 1 and (n_taatsu >= 2 or n_groups >= 3))


def mechanical_key(row: dict) -> tuple:
    """Sort key for the mechanical tile-logic baseline (lower is better).

    Shanten, discard class (isolated before a broken joint), block
    preservation, future upgrade potential, exact ukeire, immediate danger,
    then EV.  Used only inside an EV tie; it is never a point bonus.
    """
    b = row.get("block") or {}
    sh = row.get("shanten")
    sh = 99 if sh is None else int(sh)
    return (
        int(sh),
        int(b.get("break_rank", BREAK_RANK.get(str(b.get("breaks")), 9))),
        (9 if b.get("isolated_rank") is None
         else int(b.get("isolated_rank"))),
        -_f(b.get("block_preservation")),
        -_f(b.get("upgrade_delta")),
        -int(row.get("ukeire") or 0),
        int(row.get("n_threats") or 0),
        -_f(row.get("ev")),
    )


def hiso_key(row: dict) -> tuple:
    """M13 tie key: book isolated-first, then exact unseen ukeire, then mech.

    The M13.0 one-player oracle comparison measured the mechanical key's
    isolated-rank / block-preservation heuristics against the exact
    ``E[tsumo score]`` of mahjong-cpp.  Once the discard class is fixed, the
    **exact unseen ukeire** is a better discriminator than those heuristics:
    ordering an EV tie band by this key cut the mean exact regret by ~19 %
    overall with the M12 early slice unchanged.  It is used only inside an EV
    tie and never changes an EV value; the early-mode order keeps the book's
    mechanical key (field-case 760060 E1 step 5 is exactly an isolated-vs-
    isolated choice where our measured EV and the oracle disagree by only a
    few points).
    """
    b = row.get("block") or {}
    sh = row.get("shanten")
    sh = 99 if sh is None else int(sh)
    iso = 0 if str(b.get("breaks")) == "isolated" else 1
    return (int(sh), iso, -int(row.get("ukeire") or 0), mechanical_key(row))


def _ncount(s: dict, nkey: str, lkey: str) -> int:
    """Count field that may be an integer or a list (both are accepted)."""
    if nkey in s and s.get(nkey) is not None:
        return int(s[nkey])
    v = s.get(lkey)
    return len(v) if isinstance(v, (list, tuple)) else 0


def block_bin(structure: dict | None) -> str:
    """Compact stable key for a structure (scan/table dimension)."""
    s = structure or {}
    special = s.get("special")
    if special == "chiitoi":
        return (f"chiitoi:p{_ncount(s, 'chiitoi_pairs', 'pairs')}"
                f"s{_ncount(s, 'chiitoi_singles', 'isolated')}")
    if special == "kokushi":
        # one pair + the remaining isolated terminals/honours = 13 distinct
        d = (_ncount(s, "n_isolated", "isolated")
             + (1 if s.get("has_head") else 0))
        return f"kokushi:d{d}p{1 if s.get('has_head') else 0}"
    g = _ncount(s, "n_groups", "groups")
    t = _ncount(s, "n_taatsu", "taatsu")
    p = _ncount(s, "n_pairs", "pairs")
    i = _ncount(s, "n_isolated", "isolated")
    h = 1 if s.get("has_head") else 0
    return f"g{g}t{t}p{p}i{min(i, 4)}h{h}"
