"""claim rules: chi / pon / daiminkan / ankan / kakan / ron.

Pure rules over a :class:`belief.tracker.RoundTracker` snapshot.  This module
does **not** price anything; it only enumerates the legal actions and builds
the post-claim snapshot that the EV layer consumes.

The central representation is a *claim* dict::

    {
      "kind": "chi" | "pon" | "daiminkan" | "ankan" | "kakan" | "ron",
      "actor": seat,
      "source": discarder seat (-1 for ankan/kakan),
      "tile": physical tile id claimed / added (-1 for ankan),
      "tile34": folded 0..33,
      "consumed": tuple of physical tile ids taken from the hand,
      "meld_tiles": tuple of physical tile ids in the resulting meld,
      "chi_pattern": "low" | "middle" | "high" | None,
      "red": bool,
      "legal": True,
      "reason": None,
    }

Red/black fives are distinct when they change the value of the remaining hand
or the meld: the consumers enumerate the physical copies available in
``concealed_counts37``.  A synthetic snapshot without that bookkeeping falls
back to the folded hand with no red identity.

Kuikae is configurable.  The default is conservative and documented in
:func:`kuikae_banned`; never use this module to declare a human's actual
discard illegal in review -- pass ``allow_kuikae=True`` there.
"""

from __future__ import annotations

from . import ownhand, ownvalue
from .concepts import effective_hand
from .events import (ANKAN, CHI, DAHAI, DAIMINKAN, HORA, KAKAN, PON, REACH,
                     REACH_ACCEPTED, RYUKYOKU, TSUMO)
from .prior import NUM_TYPES
from .waits import is_open_hand, legal_ron

__all__ = [
    "CLAIM_KINDS", "RED_IDS", "RED_SLOT", "fold_tile", "consume_variants",
    "chi_pattern_label", "kuikae_banned", "drawn_tile", "just_drew",
    "legal_claims", "apply_claim", "legal_kan_at_draw", "claim_key",
]

#: red five tile id -> folded five type, and the reverse slot in hands_red
RED_IDS = {4: 34, 13: 35, 22: 36}
RED_SLOT = {34: 0, 35: 1, 36: 2}
_FOLD = {34: 4, 35: 13, 36: 22}

CLAIM_KINDS = ("chi", "pon", "daiminkan", "ankan", "kakan", "ron")


def fold_tile(tile) -> int:
    """Tracker tile id 0-36 -> folded 34 type (reds become their base)."""
    t = int(tile)
    return _FOLD.get(t, t)


def _hand_count(snap: dict, seat: int, k: int) -> int:
    return int((snap.get("hands34") or [[0] * NUM_TYPES] * 4)[int(seat)][int(k)])


def _count37(snap: dict, seat: int, tile: int) -> int:
    c37 = (snap.get("concealed_counts37") or [{}] * 4)[int(seat)]
    try:
        return int(c37.get(int(tile), 0) or 0)
    except AttributeError:
        return 0


def _red_count(snap: dict, seat: int, k: int) -> int:
    rid = RED_IDS.get(int(k))
    return _count37(snap, int(seat), rid) if rid is not None else 0


def _black_count(snap: dict, seat: int, k: int) -> int:
    """Black copies of ``k``; derive from the folded hand when 37 data is absent."""
    k = int(k)
    c = _count37(snap, int(seat), k)
    if c <= 0 and _hand_count(snap, seat, k) > _red_count(snap, seat, k):
        c = _hand_count(snap, seat, k) - _red_count(snap, seat, k)
    return int(c)


def consume_variants(snap: dict, seat: int, k: int, n: int) -> list:
    """Physical tile-id tuples for consuming ``n`` copies of type ``k``.

    For a five this enumerates black/red combinations (the red identity can
    change the remaining hand's aka value and the meld's dora).  Other types
    have a single variant.  Tuples are sorted and deterministic.
    """
    k = int(k)
    n = int(n)
    if n <= 0:
        return []
    black = _black_count(snap, int(seat), k)
    red = _red_count(snap, int(seat), k)
    if black + red < n:
        return []
    rid = RED_IDS.get(k)
    if rid is None:
        return [(k,) * n] if black >= n else []
    out = []
    for nr in range(0, min(n, red) + 1):
        nb = n - nr
        if nb <= black:
            out.append(tuple(sorted([k] * nb + [rid] * nr)))
    return out


def chi_pattern_label(seq, tile) -> str:
    """Where the claimed tile sits in the sequence: low / middle / high."""
    s = sorted(int(x) for x in seq)
    k = int(tile)
    if len(s) != 3:
        return "unknown"
    if k == s[0]:
        return "low"
    if k == s[1]:
        return "middle"
    return "high"


def kuikae_banned(claim: dict) -> set:
    """Tile types banned by the conservative no-kuikae rule for ``claim``.

    * pon: the claimed type;
    * chi: the claimed type and the **one suji tile that would form a new
      sequence with the two consumed tiles**.  For chi 7-8-9 on 9 the banned
      set is {9, 6}, not {9, 7}; the old ``seq[0]/seq[2]`` set banned the
      wrong tile and allowed the exact swap-call the rule forbids.

    Some rulesets are narrower; because the raw Majsoul logs appear to contain
    swap-calling, callers doing review should pass ``allow_kuikae=True`` and
    avoid marking the human action illegal.
    """
    kind = str(claim.get("kind") or "")
    if kind not in ("chi", "pon"):
        return set()
    k = fold_tile(claim.get("tile", -1))
    banned = {k}
    if kind == "chi":
        seq = sorted({fold_tile(t) for t in (claim.get("meld_tiles") or [])})
        if len(seq) == 3 and seq[0] < 27 and seq[0] // 9 == seq[2] // 9:
            # the consumed pair is adjacent only when the claim is an end
            if k == seq[0] and seq[2] % 9 < 8:
                banned.add(seq[2] + 1)      # 4-5-6 called on 4 bans 7
            elif k == seq[2] and seq[0] % 9 > 0:
                banned.add(seq[0] - 1)      # 7-8-9 called on 9 bans 6
    return banned


def drawn_tile(snap: dict, seat: int):
    """The tile just drawn by ``seat`` when its last event is a tsumo.

    Uses the public event prefix; ``None`` when the last event by the seat is
    a discard/call/reach or when no prefix is available.  This is what makes
    ankan-after-riichi check the "4th tile drawn instantly" rule.
    """
    seat = int(seat)
    for ev in reversed(snap.get("events_prefix") or []):
        try:
            t, actor = int(ev[0]), int(ev[1])
        except (TypeError, IndexError, ValueError):
            continue
        if actor != seat:
            continue
        if t == TSUMO:
            return int(ev[3]) if len(ev) > 3 else None
        if t in (DAHAI, CHI, PON, DAIMINKAN, ANKAN, KAKAN, REACH,
                 REACH_ACCEPTED, HORA, RYUKYOKU):
            return None
    return None


def just_drew(snap: dict, seat: int) -> bool:
    """Whether ``seat`` is at a post-draw decision point.

    With an event prefix this is exact (the last seat event must be a tsumo).
    Synthetic snapshots without a prefix fall back to the pre-discard hand
    size 14; callers that need the riichi restriction should supply
    ``events_prefix``.
    """
    if drawn_tile(snap, seat) is not None:
        return True
    if snap.get("events_prefix"):
        return False
    sizes = snap.get("concealed_sizes") or [0] * 4
    return int(sizes[int(seat)]) == 14


def legal_claims(snap: dict, seat: int, claim_tile, *, source: int,
                 allow_kuikae: bool = False, rules: dict | None = None,
                 include_ron: bool = True,
                 strict_river: bool = True,
                 furiten_perm: bool | None = None,
                 furiten_temp: bool = False,
                 riichi_furiten: bool = False) -> list:
    """Every legal chi/pon/daiminkan/ron claim by ``seat`` on ``claim_tile``.

    ``claim_tile`` is the physical tile id (0-36) just discarded by
    ``source``.  The snapshot must already contain that discard in the
    source's river; ``strict_river=False`` is for synthetic unit tests that
    only care about the hand legality.

    Pass is not returned here; it is always legal and the decision layer adds
    it.  Ankan/kakan are not responses to a discard; see
    :func:`legal_kan_at_draw`.
    """
    seat, source = int(seat), int(source)
    if not (0 <= seat < 4 and 0 <= source < 4) or seat == source:
        return []
    try:
        tile = int(claim_tile)
    except (TypeError, ValueError):
        return []
    if tile < 0:
        return []
    k = fold_tile(tile)
    rules = dict(rules or {})
    if strict_river:
        river = (snap.get("rivers") or [[]] * 4)[source]
        if river:
            last = river[-1]
            try:
                if int(last[0]) != tile and fold_tile(last[0]) != k:
                    return []
                if bool(last[3]):
                    return []
            except (TypeError, IndexError, ValueError):
                return []
    riichi = bool((snap.get("riichi_declared") or [False] * 4)[seat]
                  or (snap.get("riichi_accepted") or [False] * 4)[seat])
    out = []
    if include_ron and bool(rules.get("allow_ron", True)):
        ok, _why = legal_ron(
            snap, seat, k, furiten_perm=furiten_perm,
            furiten_temp=bool(furiten_temp),
            riichi_furiten=bool(riichi_furiten))
        if ok:
            out.append({
                "kind": "ron", "actor": seat, "source": source,
                "tile": tile, "tile34": k, "consumed": (),
                "meld_tiles": (tile,), "chi_pattern": None,
                "red": tile >= 34, "legal": True, "reason": None,
                "allow_kuikae": bool(allow_kuikae),
            })
    if riichi:
        return sorted(out, key=lambda c: (c["kind"], c["tile"]))
    if seat == (source + 1) % 4 and k < 27:
        base = (k // 9) * 9
        for lo in (k - 2, k - 1, k):
            if lo < base or lo + 2 > base + 8:
                continue
            seq = [lo, lo + 1, lo + 2]
            if k not in seq:
                continue
            others = [x for x in seq if x != k]
            v1 = consume_variants(snap, seat, others[0], 1)
            v2 = consume_variants(snap, seat, others[1], 1)
            for c1 in v1:
                for c2 in v2:
                    consumed = tuple(sorted(c1 + c2))
                    meld = tuple(consumed) + (tile,)
                    out.append({
                        "kind": "chi", "actor": seat, "source": source,
                        "tile": tile, "tile34": k, "consumed": consumed,
                        "meld_tiles": meld,
                        "chi_pattern": chi_pattern_label(seq, k),
                        "red": bool(any(int(t) >= 34 for t in meld)),
                        "legal": True, "reason": None,
                        "allow_kuikae": bool(allow_kuikae),
                    })
    for kind, n_take in (("pon", 2), ("daiminkan", 3)):
        for consumed in consume_variants(snap, seat, k, n_take):
            meld = tuple(consumed) + (tile,)
            out.append({
                "kind": kind, "actor": seat, "source": source,
                "tile": tile, "tile34": k, "consumed": tuple(consumed),
                "meld_tiles": meld, "chi_pattern": None,
                "red": bool(any(int(t) >= 34 for t in meld)),
                "legal": True, "reason": None,
                "allow_kuikae": bool(allow_kuikae),
            })
    out.sort(key=lambda c: (c["kind"], c.get("chi_pattern") or "",
                            c.get("consumed") or ()))
    return out


def apply_claim(snap: dict, seat: int, claim: dict) -> dict:
    """Return the snapshot after ``claim`` (rules bookkeeping only).

    The claimed river tile is marked ``claimed``; consumed tiles leave the
    concealed hand; the meld is appended; ``calls`` (and ``n_kan`` for kans)
    increments.  The rinshan draw and the new dora indicator are **not**
    invented here; the EV/kan layer models them explicitly.
    """
    seat = int(seat)
    kind = str(claim.get("kind") or "")
    if kind not in CLAIM_KINDS:
        raise ValueError(f"unknown claim kind {kind!r}")
    out = dict(snap)
    hands = [[int(x) for x in row]
             for row in (snap.get("hands34") or [[0] * NUM_TYPES] * 4)]
    c37 = [dict(d) for d in (snap.get("concealed_counts37") or [{}] * 4)]
    sizes = [int(x) for x in (snap.get("concealed_sizes") or [0] * 4)]
    rivers = [[list(e) for e in r]
              for r in (snap.get("rivers") or [[]] * 4)]
    melds = [[(str(mk), tuple(int(t) for t in mt)) for mk, mt in row]
             for row in (snap.get("melds") or [[]] * 4)]
    n_kan = [int(x) for x in (snap.get("n_kan") or [0] * 4)]
    hands_red = [[int(x) for x in row]
                 for row in (snap.get("hands_red")
                             or [[0, 0, 0] for _ in range(4)])]
    calls = int(snap.get("calls", 0) or 0)

    def dec(t):
        t = int(t)
        if t < 0:
            return
        f = fold_tile(t)
        if 0 <= f < NUM_TYPES and hands[seat][f] > 0:
            hands[seat][f] -= 1
        if 0 <= t < 37 and c37[seat].get(t, 0) > 0:
            c37[seat][t] -= 1
        slot = RED_SLOT.get(t)
        if slot is not None and hands_red[seat][slot] > 0:
            hands_red[seat][slot] -= 1

    def claim_river(tile, source):
        source = int(source)
        if not (0 <= source < 4) or not rivers[source]:
            return
        last = rivers[source][-1]
        try:
            same = (int(last[0]) == int(tile)
                    or fold_tile(last[0]) == fold_tile(tile))
        except (TypeError, IndexError, ValueError):
            same = False
        if same and not bool(last[3]):
            last[3] = 1

    if kind == "ron":
        tile = int(claim.get("tile", -1))
        claim_river(tile, claim.get("source", -1))
        melds[seat].append(("ron", (tile,)))
    elif kind == "ankan":
        consumed = tuple(int(x) for x in (claim.get("consumed") or ()))
        for t in consumed:
            dec(t)
        sizes[seat] -= len(consumed)
        melds[seat].append(("kan_closed", consumed))
        calls += 1
        n_kan[seat] += 1
    elif kind == "kakan":
        added = int(claim.get("tile", -1))
        consumed = tuple(int(x) for x in (claim.get("consumed") or ()))
        dec(added)
        sizes[seat] -= 1
        want = tuple(sorted(fold_tile(t) for t in consumed))
        found = -1
        for i, (mk, mt) in enumerate(melds[seat]):
            if mk != "pon":
                continue
            if not want:
                if fold_tile(mt[0]) == fold_tile(added):
                    found, consumed = i, tuple(mt)
                    break
            elif tuple(sorted(fold_tile(t) for t in mt)) == want:
                found = i
                break
        if found < 0:
            raise ValueError("kakan has no matching pon meld")
        melds[seat][found] = ("kan_added", tuple(consumed) + (added,))
        calls += 1
        n_kan[seat] += 1
    else:                                  # chi / pon / daiminkan
        tile = int(claim.get("tile", -1))
        consumed = tuple(int(x) for x in (claim.get("consumed") or ()))
        for t in consumed:
            dec(t)
        sizes[seat] -= len(consumed)
        mk = {"chi": "chi", "pon": "pon", "daiminkan": "kan_open"}[kind]
        melds[seat].append((mk, tuple(consumed) + (tile,)))
        claim_river(tile, claim.get("source", -1))
        calls += 1
        if kind == "daiminkan":
            n_kan[seat] += 1

    out.update({
        "hands34": hands, "concealed_counts37": c37,
        "concealed_sizes": sizes, "rivers": rivers, "melds": melds,
        "n_kan": n_kan, "hands_red": hands_red, "calls": calls,
    })
    out["claim_applied"] = dict(claim)
    return out


def _ankan_wait_ok(snap: dict, seat: int, claim: dict, drawn) -> bool:
    """Riichi ankan: the wait set must be unchanged.

    ``drawn`` is the just-drawn tile; the 4th kan tile must be that tile.  The
    comparison is the structural wait set of the 13-tile hand after the kan
    versus the 13-tile hand after discarding the drawn tile.  This is the
    rule the scan can validate against the 12/64 real ankan-after-riichi
    cases; a synthetic snapshot without a full hand returns False.
    """
    seat = int(seat)
    try:
        after = apply_claim(snap, seat, claim)
        v_after = effective_hand(after, seat)
        w_after = set(ownhand.waits_of_hand(
            v_after, not is_open_hand(after, seat))["waits"])
        before = ownvalue.post_discard_snapshot(
            snap, seat, int(drawn), extend_river=False)
        v_before = effective_hand(before, seat)
        w_before = set(ownhand.waits_of_hand(
            v_before, not is_open_hand(before, seat))["waits"])
    except Exception:
        return False
    return bool(w_after == w_before)


def legal_kan_at_draw(snap: dict, seat: int, *, rules: dict | None = None,
                      allow_kakan_after_riichi: bool = False) -> list:
    """Ankan / kakan candidates at ``seat``'s own post-draw decision point.

    * ankan: four copies in the concealed hand.  After riichi it is legal only
      when the 4th copy is the tile just drawn and the wait set is unchanged.
    * kakan: a pon plus the 4th copy in hand.  After riichi it is disallowed by
      default (0/51 observed in the 1,500-round probe); ``rules`` or
      ``allow_kakan_after_riichi`` can override for a future ruleset.

    Returns the same claim dict shape as :func:`legal_claims`, with
    ``source=-1``; ``tile=-1`` for ankan and the added physical tile for kakan.
    """
    seat = int(seat)
    rules = dict(rules or {})
    if not just_drew(snap, seat):
        return []
    riichi = bool((snap.get("riichi_declared") or [False] * 4)[seat]
                  or (snap.get("riichi_accepted") or [False] * 4)[seat])
    allow_kakan = bool(rules.get("allow_kakan_after_riichi",
                                 allow_kakan_after_riichi))
    drawn = drawn_tile(snap, seat)
    out = []
    for k in range(NUM_TYPES):
        if _hand_count(snap, seat, k) < 4:
            continue
        for consumed in consume_variants(snap, seat, k, 4):
            claim = {
                "kind": "ankan", "actor": seat, "source": -1,
                "tile": -1, "tile34": int(k), "consumed": tuple(consumed),
                "meld_tiles": tuple(consumed), "chi_pattern": None,
                "red": bool(any(int(t) >= 34 for t in consumed)),
                "legal": True, "reason": None,
            }
            if riichi:
                if drawn is None or fold_tile(drawn) != int(k):
                    continue
                if not _ankan_wait_ok(snap, seat, claim, drawn):
                    continue
            out.append(claim)
    for mk, mt in (snap.get("melds") or [[]] * 4)[seat]:
        if str(mk) != "pon":
            continue
        tiles = tuple(int(t) for t in mt)
        if not tiles:
            continue
        k = fold_tile(tiles[0])
        if riichi and not allow_kakan:
            continue
        if _hand_count(snap, seat, k) <= 0:
            continue
        for added in consume_variants(snap, seat, k, 1):
            out.append({
                "kind": "kakan", "actor": seat, "source": -1,
                "tile": int(added[0]), "tile34": int(k),
                "consumed": tiles, "meld_tiles": tiles + (int(added[0]),),
                "chi_pattern": None,
                "red": bool(int(added[0]) >= 34
                            or any(int(t) >= 34 for t in tiles)),
                "legal": True, "reason": None,
            })
    out.sort(key=lambda c: (c["kind"], c.get("tile34", -1),
                            c.get("consumed") or ()))
    return out


def claim_key(claim: dict) -> str:
    """Compact, deterministic key for claim tables / support."""
    kind = str(claim.get("kind") or "?")
    cp = claim.get("chi_pattern") or "-"
    red = int(bool(claim.get("red")))
    src = int(claim.get("source", -1))
    return f"{kind}|{cp}|{red}|{src}"
