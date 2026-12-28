"""Compact uint8 codec for the 12 in-round MJAI event types.

The MJAI log's per-round event stream (``tsumo`` .. ``ryukyoku``, between
``start_kyoku`` and ``end_kyoku``) is the public event history of the round.
It is stored in shards as variable-length uint8 records so training-time
extraction can replay any prefix cheaply.  Excluded on purpose:

* ``start_kyoku`` -- its scalar fields live in the round meta arrays and its
  ``tehais`` are *privileged* (never public; they are already baked into the
  reconstructed wall's hand slots 84..135),
* ``end_kyoku`` / ``end_game`` -- round/game boundaries,
* ``hora``/``ryukyoku`` ``deltas`` -- stored in the separate ``deltas`` array,
* ``ura_markers`` -- derivable from wall slots 8, 6, 4, 2, 0.

Tile identity is the MahJax ``tile`` id 0-36 (reds 34/35/36 preserved), via
``analysis.tiles.string_to_tile``.
"""

from __future__ import annotations

from analysis.tiles import string_to_tile

__all__ = [
    "TSUMO", "DAHAI", "CHI", "PON", "DAIMINKAN", "ANKAN", "KAKAN",
    "DORA", "REACH", "REACH_ACCEPTED", "HORA", "RYUKYOKU",
    "TYPE_NAMES", "NAME_TO_TYPE", "encode_event", "encode_round",
    "decode_round",
]

TSUMO = 0
DAHAI = 1
CHI = 2
PON = 3
DAIMINKAN = 4
ANKAN = 5
KAKAN = 6
DORA = 7
REACH = 8
REACH_ACCEPTED = 9
HORA = 10
RYUKYOKU = 11

TYPE_NAMES = {
    TSUMO: "tsumo", DAHAI: "dahai", CHI: "chi", PON: "pon",
    DAIMINKAN: "daiminkan", ANKAN: "ankan", KAKAN: "kakan", DORA: "dora",
    REACH: "reach", REACH_ACCEPTED: "reach_accepted", HORA: "hora",
    RYUKYOKU: "ryukyoku",
}
NAME_TO_TYPE = {v: k for k, v in TYPE_NAMES.items()}

# Event tuple: (type, actor, target, tile, consumed, tsumogiri); -1 = absent.


def encode_event(ev: dict) -> bytes:
    """One MJAI event dict -> its uint8 record."""
    t = NAME_TO_TYPE[ev["type"]]
    if t == TSUMO:
        return bytes((t, ev["actor"], string_to_tile(ev["pai"])))
    if t == DAHAI:
        return bytes((t, ev["actor"], string_to_tile(ev["pai"]),
                      1 if ev["tsumogiri"] else 0))
    if t in (CHI, PON, DAIMINKAN):
        cons = [string_to_tile(s) for s in ev["consumed"]]
        return bytes((t, ev["actor"], ev["target"],
                      string_to_tile(ev["pai"]), len(cons), *cons))
    if t == ANKAN:
        cons = [string_to_tile(s) for s in ev["consumed"]]
        return bytes((t, ev["actor"], len(cons), *cons))
    if t == KAKAN:
        cons = [string_to_tile(s) for s in ev["consumed"]]
        return bytes((t, ev["actor"], string_to_tile(ev["pai"]),
                      len(cons), *cons))
    if t == DORA:
        return bytes((t, string_to_tile(ev["dora_marker"])))
    if t in (REACH, REACH_ACCEPTED):
        return bytes((t, ev["actor"]))
    if t == HORA:
        return bytes((t, ev["actor"], ev["target"]))
    if t == RYUKYOKU:
        return bytes((t,))
    raise ValueError(f"not an in-round event: {ev['type']!r}")


def encode_round(round_events: list) -> bytes:
    return b"".join(encode_event(ev) for ev in round_events)


def _decode_one(buf: bytes, pos: int):
    t = buf[pos]
    if t == TSUMO:
        return (t, buf[pos + 1], -1, buf[pos + 2], (), 0), pos + 3
    if t == DAHAI:
        return (t, buf[pos + 1], -1, buf[pos + 2], (), buf[pos + 3]), pos + 4
    if t in (CHI, PON, DAIMINKAN):
        n = buf[pos + 4]
        cons = tuple(buf[pos + 5:pos + 5 + n])
        return (t, buf[pos + 1], buf[pos + 2], buf[pos + 3], cons, 0), pos + 5 + n
    if t == ANKAN:
        n = buf[pos + 2]
        cons = tuple(buf[pos + 3:pos + 3 + n])
        return (t, buf[pos + 1], -1, -1, cons, 0), pos + 3 + n
    if t == KAKAN:
        n = buf[pos + 3]
        cons = tuple(buf[pos + 4:pos + 4 + n])
        return (t, buf[pos + 1], -1, buf[pos + 2], cons, 0), pos + 4 + n
    if t == DORA:
        return (t, -1, -1, buf[pos + 1], (), 0), pos + 2
    if t in (REACH, REACH_ACCEPTED):
        return (t, buf[pos + 1], -1, -1, (), 0), pos + 2
    if t == HORA:
        return (t, buf[pos + 1], buf[pos + 2], -1, (), 0), pos + 3
    if t == RYUKYOKU:
        return (t, -1, -1, -1, (), 0), pos + 1
    raise ValueError(f"bad event type byte {t} at offset {pos}")


def decode_round(data: bytes, num_events: int | None = None) -> list:
    """Decode a full round's byte stream into a list of event tuples."""
    out = []
    pos = 0
    n = len(data)
    while pos < n:
        evt, pos = _decode_one(data, pos)
        out.append(evt)
    if num_events is not None and len(out) != num_events:
        raise ValueError(f"expected {num_events} events, decoded {len(out)}")
    return out
