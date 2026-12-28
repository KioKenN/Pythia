#!/usr/bin/env python3
"""Tenhou.net XML (``mjloggm``) -> MJAI event log converter.

Pure-Python, 4-player Tenhou converter.  It downloads (or is handed) the raw
``<mjloggm>`` XML from ``https://tenhou.net/0/log/?<logid>`` and emits the MJAI
event schema the analyzer consumes:

    start_game, start_kyoku, tsumo, dahai, chi, pon, daiminkan, ankan,
    kakan, dora, reach, reach_accepted, hora, ryukyoku, end_kyoku, end_game

The raw XML already lists events in true game order, so no action-table
reconstruction is needed.  The only non-obvious part is the decimal ``m``
bitfield on ``<N .../>`` call tags; its layout follows the Apache-2.0
``tenhou-to-mjai`` / ``mjlog2json`` reference implementations (see
``docs/CREDITS.md``).

What this module does *not* do: validate the event stream.  That is
:func:`ingest.mjai.validate_game_events`, the single validator every input path
shares (``ingest.source`` calls it for XML, tenhou.net/6 and MJAI alike).

The ``tw`` query parameter only selects the Tenhou viewer's seat; the log
itself contains all four seats and is converted unchanged.

Limitations: four-player logs only (sanma is rejected); Tenhou XML only.
"""

from __future__ import annotations

import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from . import tiles

__all__ = [
    "TenhouError",
    "Meld",
    "RoundInit",
    "tile_from_tenhou",
    "decode_meld",
    "parse_log_id",
    "download_tenhou_log",
    "mjlog_to_mjai",
]

TENHOU_RAW_URL = "https://tenhou.net/0/log/?"
LOG_ID_PATTERN = r"\d{10}gm-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{8}"
LOG_ID_RE = re.compile(rf"^{LOG_ID_PATTERN}$")
LOG_ID_SEARCH_RE = re.compile(LOG_ID_PATTERN)
RED_TILES = {16: "5mr", 52: "5pr", 88: "5sr"}
DRAW_SEATS = {"T": 0, "U": 1, "V": 2, "W": 3}
DISCARD_SEATS = {"D": 0, "E": 1, "F": 2, "G": 3}
IGNORED_TAGS = frozenset({"SHUFFLE", "GO", "UN", "TAIKYOKU", "BYE", "SAY", "VOTE"})


class TenhouError(ValueError):
    """Raised when a Tenhou URL/XML log cannot be converted."""


@dataclass(frozen=True)
class Meld:
    """A decoded ``N m=...`` call.

    ``tiles`` holds physical Tenhou tile ids (0-135): the three tiles of a
    chi/pon, the three existing pon tiles of a kakan, or the single indicated
    tile of an ankan/daiminkan.  ``added`` is the fourth tile of a kakan.
    ``called_index`` indexes ``tiles`` for chi/pon (which tile came from the
    discard).
    """

    kind: str
    direction: int  # 0=self, 1=shimocha, 2=toimen, 3=kamicha
    tiles: tuple[int, ...]
    called_index: int | None = None
    added: int | None = None


@dataclass(frozen=True)
class RoundInit:
    """The parsed fields of one ``<INIT>`` tag."""

    bakaze: str
    kyoku: int
    honba: int
    kyotaku: int
    oya: int
    scores: tuple[int, int, int, int]
    dora_marker: str
    tehais: tuple[tuple[str, ...], ...]


def _attr(elem: ET.Element, name: str) -> str:
    value = elem.get(name)
    if value is None:
        raise TenhouError(f"<{elem.tag}> is missing attribute {name!r}")
    return value


def _int_attr(elem: ET.Element, name: str) -> int:
    try:
        return int(_attr(elem, name))
    except ValueError as e:
        raise TenhouError(f"<{elem.tag} {name}=...> is not an integer") from e


def tile_from_tenhou(hai: int, aka: bool = True) -> str:
    """Convert a physical Tenhou tile id (0-135) to an MJAI tile string.

    With ``aka=True`` the physical red-five ids 16/52/88 become ``5mr/5pr/5sr``;
    otherwise they are ordinary black fives.  Honors use the MJAI
    ``E/S/W/N/P/F/C`` names.
    """
    hai = int(hai)
    if not 0 <= hai < 136:
        raise TenhouError(f"Tenhou tile id out of range: {hai}")
    if aka and hai in RED_TILES:
        return RED_TILES[hai]
    return tiles.tile_type_to_string(hai // 4)


def _hand_sort_key(pai: str) -> tuple[int, str]:
    """Sort a starting hand by tile type (m/p/s/honors), red fives in place."""
    return tiles.string_to_tile_type(pai), pai


def _parse_go(elem: ET.Element | None) -> tuple[bool, int]:
    """Return ``(aka_flag, kyoku_first)`` from ``<GO type=...>``.

    Tenhou's ``type`` bits: 0x02 = no red fives, 0x08 = hanchan,
    0x10 = sanma.  ``kyoku_first`` is 0 for hanchan and 4 for tonpuu, matching
    the dataset convention.
    """
    if elem is None or elem.get("type") is None:
        return True, 0
    try:
        t = int(elem.get("type", "0"))
    except ValueError as e:
        raise TenhouError("<GO type=...> is not an integer") from e
    if t & 0x10:
        raise TenhouError("three-player (sanma) Tenhou logs are not supported")
    aka_flag = not bool(t & 0x02)
    kyoku_first = 0 if (t & 0x08) else 4
    return aka_flag, kyoku_first


def _parse_names(elem: ET.Element | None) -> list[str]:
    """Decode ``<UN n0=... n3=...>`` percent-encoded player names."""
    names: list[str] = []
    for i in range(4):
        raw = elem.get(f"n{i}") if elem is not None else None
        name = urllib.parse.unquote(raw or "", encoding="utf-8", errors="replace")
        names.append(name or chr(ord("A") + i))
    return names


def _parse_init(elem: ET.Element, aka: bool) -> RoundInit:
    seed_raw = _attr(elem, "seed")
    ten_raw = _attr(elem, "ten")
    try:
        seed = [int(x) for x in seed_raw.split(",")]
        ten = [int(x) for x in ten_raw.split(",")]
    except ValueError as e:
        raise TenhouError("malformed <INIT> numeric attribute") from e
    oya = _int_attr(elem, "oya")
    if len(seed) < 6:
        raise TenhouError(f"<INIT seed=...> needs at least 6 values, got {len(seed)}")
    if len(ten) != 4:
        raise TenhouError(f"<INIT ten=...> needs 4 scores, got {len(ten)}")
    kyoku_num = seed[0]
    if not 0 <= kyoku_num < 16:
        raise TenhouError(f"<INIT seed[0]={kyoku_num}> is not a valid round number")
    if not 0 <= oya <= 3:
        raise TenhouError(f"<INIT oya={oya}> is not a seat 0-3")
    if seed[1] < 0 or seed[2] < 0:
        raise TenhouError("<INIT> honba/kyotaku must be non-negative")

    hands: list[tuple[str, ...]] = []
    for seat in range(4):
        raw = elem.get(f"hai{seat}")
        if raw is None or raw == "":
            raise TenhouError(
                f"<INIT> is missing hai{seat}; three-player logs are not supported"
            )
        try:
            ids = [int(x) for x in raw.split(",")]
        except ValueError as e:
            raise TenhouError(f"<INIT hai{seat}=...> contains a non-integer") from e
        if len(ids) != 13:
            raise TenhouError(f"<INIT hai{seat}> has {len(ids)} tiles, expected 13")
        hand = sorted((tile_from_tenhou(x, aka) for x in ids), key=_hand_sort_key)
        hands.append(tuple(hand))

    bakaze = "ESWN"[kyoku_num // 4]
    return RoundInit(
        bakaze=bakaze,
        kyoku=kyoku_num % 4 + 1,
        honba=seed[1],
        kyotaku=seed[2],
        oya=oya,
        scores=tuple(x * 100 for x in ten),  # type: ignore[arg-type]
        dora_marker=tile_from_tenhou(seed[5], aka),
        tehais=tuple(hands),
    )


def decode_meld(m: int) -> Meld:
    """Decode Tenhou's decimal ``N m=`` call bitfield.

    Port of the Apache-2.0 ``tenhou-to-mjai`` / ``mjlog2json`` reference
    layout (``conv_meld_from_u16``):

    * chi: ``m & 0x04``; run (min/mid/max), called position 0/1/2
    * pon/kakan: ``m & 0x08`` / ``m & 0x10``; the four physical copies with
      the unused one swapped to index 3
    * ankan/daiminkan: fallback; ``m & 0xff00`` is the indicated physical tile,
      and the low two bits are the direction (0 = self -> ankan)
    * ``m & 0x20`` is sanma north extraction (nuki), which is unsupported
    """
    m = int(m)
    if not 0 <= m <= 0xFFFF:
        raise TenhouError(f"N m={m} is out of the 16-bit range")
    direction = m & 0x3

    if m & 0x04:  # chi
        pattern = (m & 0xFC00) >> 10
        called_position = pattern % 3
        min_number = (pattern // 3) % 7
        kind = (pattern // 3) // 7
        base = (kind * 9 + min_number) * 4
        h_min = base + ((m & 0x18) >> 3)
        h_mid = base + ((m & 0x60) >> 5) + 4
        h_max = base + ((m & 0x180) >> 7) + 8
        return Meld("chi", direction, (h_min, h_mid, h_max), called_position)

    if (m & 0x08) or (m & 0x10):  # pon / kakan
        pattern = (m & 0xFE00) >> 9
        unused_offset = (m & 0x60) >> 5
        called_index = pattern % 3
        base = (pattern // 3) * 4
        copies = [base, base + 1, base + 2, base + 3]
        copies[3], copies[unused_offset] = copies[unused_offset], copies[3]
        combination = tuple(copies[:3])
        if m & 0x10:
            return Meld("kakan", direction, combination, called_index, copies[3])
        return Meld("pon", direction, combination, called_index)

    if m & 0x20:
        raise TenhouError("nuki (sanma north extraction) is not supported")

    hai = (m & 0xFF00) >> 8
    if not 0 <= hai < 136:
        raise TenhouError(f"N m={m} indicates an invalid tile id {hai}")
    if direction == 0:  # ankan
        return Meld("ankan", direction, (hai,))
    return Meld("daiminkan", direction, (hai,))


def _all_four(hai: int) -> tuple[int, int, int, int]:
    """The four physical copies of ``hai``'s tile type (includes the red 5)."""
    base = (hai // 4) * 4
    return base, base + 1, base + 2, base + 3


def _target_seat(who: int, direction: int) -> int:
    if not 0 <= direction <= 3:
        raise TenhouError(f"invalid call direction {direction}")
    return (who + direction) % 4


def _meld_to_mjai(
    who: int,
    meld: Meld,
    aka: bool,
    last_discard: tuple[int, int] | None,
) -> dict:
    """Convert a decoded call to an MJAI event.

    ``last_discard`` is ``(seat, physical_tile_id)`` for chi/pon/daiminkan; the
    actual discarded tile is used as ``pai`` so red-five identity and the
    tracker's river check both stay correct.
    """
    if meld.kind in ("pon", "kakan", "daiminkan") and meld.direction == 0:
        raise TenhouError(f"{meld.kind} cannot have a self-direction")
    if meld.kind in ("chi", "pon", "daiminkan"):
        if last_discard is None:
            raise TenhouError(f"{meld.kind} without a preceding discard")
        last_seat, last_tile = last_discard
        target = (
            (who + 3) % 4 if meld.kind == "chi" else _target_seat(who, meld.direction)
        )
        if last_seat != target:
            raise TenhouError(
                f"{meld.kind} by seat {who} targets seat {target}, "
                f"but the previous discard was seat {last_seat}"
            )
        if meld.kind == "daiminkan":
            called_type = meld.tiles[0] // 4
        else:
            if meld.called_index is None:
                raise TenhouError(f"{meld.kind} has no called tile index")
            called_type = meld.tiles[meld.called_index] // 4
        if last_tile // 4 != called_type:
            raise TenhouError(
                f"{meld.kind} called tile type {called_type} does not match "
                f"the previous discard {last_tile}"
            )
        called = last_tile
        if meld.kind == "daiminkan":
            consumed = [x for x in _all_four(called) if x != called]
        else:
            assert meld.called_index is not None
            consumed = [
                x for i, x in enumerate(meld.tiles) if i != meld.called_index
            ]
        return {
            "type": meld.kind,
            "actor": who,
            "target": target,
            "pai": tile_from_tenhou(called, aka),
            "consumed": [tile_from_tenhou(x, aka) for x in consumed],
        }

    if meld.kind == "kakan":
        if meld.added is None:
            raise TenhouError("kakan without an added tile")
        if len(meld.tiles) != 3:
            raise TenhouError("kakan must carry three existing pon tiles")
        return {
            "type": "kakan",
            "actor": who,
            "pai": tile_from_tenhou(meld.added, aka),
            "consumed": [tile_from_tenhou(x, aka) for x in meld.tiles],
        }

    if meld.kind == "ankan":
        return {
            "type": "ankan",
            "actor": who,
            "consumed": [tile_from_tenhou(x, aka) for x in _all_four(meld.tiles[0])],
        }

    raise TenhouError(f"unknown meld kind {meld.kind!r}")


def _tile_from_tag(elem: ET.Element) -> int:
    suffix = elem.tag[1:]
    if not suffix.isdigit():
        raise TenhouError(f"invalid draw/discard tag <{elem.tag}>")
    tile = int(suffix)
    if not 0 <= tile < 136:
        raise TenhouError(f"tile id out of range in <{elem.tag}>")
    return tile


def _sc_deltas(elem: ET.Element, *, required: bool) -> list[int]:
    """Extract the per-player point deltas from an ``sc`` attribute.

    Tenhou stores scores in hundreds: ``sc="250,-80,240,100,..."`` means player
    0 had 25000 and loses 8000.  MJAI deltas are full points, so multiply by
    100.  The even entries are before-scores and are not used here.
    """
    raw = elem.get("sc")
    if raw is None or raw == "":
        if required:
            raise TenhouError(f"<{elem.tag}> is missing sc=...")
        return [0, 0, 0, 0]
    try:
        values = [int(x) for x in raw.split(",")]
    except ValueError as e:
        raise TenhouError(f"<{elem.tag} sc=...> contains a non-integer") from e
    if len(values) != 8:
        raise TenhouError(f"<{elem.tag} sc=...> has {len(values)} values, expected 8")
    return [values[i] * 100 for i in (1, 3, 5, 7)]


def _hora_event(elem: ET.Element, aka: bool) -> dict:
    who = _int_attr(elem, "who")
    target_raw = elem.get("fromWho")
    try:
        target = who if target_raw is None else int(target_raw)
    except ValueError as e:
        raise TenhouError("<AGARI fromWho=...> is not an integer") from e
    if not 0 <= who <= 3 or not 0 <= target <= 3:
        raise TenhouError(f"<AGARI> has an invalid who/fromWho: {who}/{target}")
    ura_raw = elem.get("doraHaiUra")
    ura: list[str] = []
    if ura_raw not in (None, ""):
        try:
            ura = [tile_from_tenhou(int(x), aka) for x in ura_raw.split(",")]
        except ValueError as e:
            raise TenhouError("<AGARI doraHaiUra=...> contains a non-integer") from e
    return {
        "type": "hora",
        "actor": who,
        "target": target,
        "deltas": _sc_deltas(elem, required=True),
        "ura_markers": ura,
    }


def _ryukyoku_event(elem: ET.Element) -> dict:
    return {"type": "ryukyoku", "deltas": _sc_deltas(elem, required=False)}


def _round_events(init_elem: ET.Element, elements: list[ET.Element], aka: bool) -> list[dict]:
    """Convert one ``INIT`` + following tags into ``start_kyoku`` ... ``end_kyoku``."""
    init = _parse_init(init_elem, aka)
    events: list[dict] = [
        {
            "type": "start_kyoku",
            "bakaze": init.bakaze,
            "kyoku": init.kyoku,
            "honba": init.honba,
            "kyotaku": init.kyotaku,
            "oya": init.oya,
            "scores": list(init.scores),
            "dora_marker": init.dora_marker,
            "tehais": [list(hand) for hand in init.tehais],
        }
    ]
    last_draw: list[int | None] = [None] * 4
    last_discard: tuple[int, int] | None = None
    terminal: str | None = None

    for elem in elements:
        tag = elem.tag
        if tag == "AGARI":
            if terminal == "ryukyoku":
                continue
            events.append(_hora_event(elem, aka))
            terminal = "hora"
            continue
        if tag == "RYUUKYOKU":
            if terminal is not None:
                # Tenhou may append an abortive-draw marker after a triple ron;
                # the hora events above are the settlement the log actually paid.
                continue
            events.append(_ryukyoku_event(elem))
            terminal = "ryukyoku"
            continue
        if terminal is not None:
            continue

        if tag[0] in DRAW_SEATS and tag[1:].isdigit():
            seat = DRAW_SEATS[tag[0]]
            tile = _tile_from_tag(elem)
            events.append(
                {"type": "tsumo", "actor": seat, "pai": tile_from_tenhou(tile, aka)}
            )
            last_draw[seat] = tile
            last_discard = None  # the previous discard is no longer claimable
        elif tag[0] in DISCARD_SEATS and tag[1:].isdigit():
            seat = DISCARD_SEATS[tag[0]]
            tile = _tile_from_tag(elem)
            tsumogiri = last_draw[seat] == tile
            events.append(
                {
                    "type": "dahai",
                    "actor": seat,
                    "pai": tile_from_tenhou(tile, aka),
                    "tsumogiri": tsumogiri,
                }
            )
            last_draw[seat] = None
            last_discard = (seat, tile)
        elif tag == "N":
            who = _int_attr(elem, "who")
            if not 0 <= who <= 3:
                raise TenhouError(f"<N who={who}> is not a seat 0-3")
            meld = decode_meld(_int_attr(elem, "m"))
            events.append(_meld_to_mjai(who, meld, aka, last_discard))
            last_draw[who] = None
            # After any call the previous discard can no longer be claimed.
            last_discard = None
        elif tag == "REACH":
            step = _int_attr(elem, "step")
            who = _int_attr(elem, "who")
            if step == 1:
                events.append({"type": "reach", "actor": who})
            elif step == 2:
                events.append({"type": "reach_accepted", "actor": who})
            else:
                raise TenhouError(f"<REACH step={step}> is not 1 or 2")
        elif tag == "DORA":
            events.append(
                {
                    "type": "dora",
                    "dora_marker": tile_from_tenhou(_int_attr(elem, "hai"), aka),
                }
            )
        elif tag in IGNORED_TAGS:
            continue
        else:
            raise TenhouError(f"unsupported Tenhou XML tag <{tag}>")

    events.append({"type": "end_kyoku"})
    return events


def _iter_rounds(root: ET.Element):
    """Yield ``(INIT element, following elements)`` for each round in a game."""
    children = list(root)
    starts = [i for i, elem in enumerate(children) if elem.tag == "INIT"]
    for pos, start in enumerate(starts):
        end = starts[pos + 1] if pos + 1 < len(starts) else len(children)
        yield children[start], children[start + 1:end]


def _parse_mjlog_roots(xml_text: str) -> list[ET.Element]:
    """Parse one or more top-level ``<mjloggm>`` elements."""
    text = xml_text.strip()
    if not text:
        raise TenhouError("empty Tenhou log")
    try:
        root = ET.fromstring(text)
        if root.tag == "mjloggm":
            return [root]
        found = [elem for elem in root if elem.tag == "mjloggm"]
        if found:
            return found
        raise TenhouError(f"unexpected XML root <{root.tag}> (expected <mjloggm>)")
    except ET.ParseError as first_error:
        # Some raw archives concatenate several <mjloggm> documents.
        stripped = re.sub(r"^\s*<\?xml[^>]*\?>", "", text, flags=re.MULTILINE)
        try:
            wrapper = ET.fromstring("<mjlogs>" + stripped + "</mjlogs>")
        except ET.ParseError as second_error:
            raise TenhouError(f"invalid Tenhou XML: {second_error}") from second_error
        found = [elem for elem in wrapper if elem.tag == "mjloggm"]
        if not found:
            raise TenhouError("no <mjloggm> element found") from first_error
        return found


def mjlog_to_mjai(xml_text: str) -> list[list[dict]]:
    """Convert Tenhou XML text into one or more MJAI event lists."""
    games: list[list[dict]] = []
    for root in _parse_mjlog_roots(xml_text):
        aka, kyoku_first = _parse_go(root.find("GO"))
        names = _parse_names(root.find("UN"))
        events: list[dict] = [
            {
                "type": "start_game",
                "names": names,
                "kyoku_first": kyoku_first,
                "aka_flag": aka,
            }
        ]
        found_round = False
        for init_elem, elements in _iter_rounds(root):
            found_round = True
            events.extend(_round_events(init_elem, elements, aka))
        if not found_round:
            raise TenhouError("Tenhou log contains no <INIT> rounds")
        events.append({"type": "end_game"})
        games.append(events)
    return games


def parse_log_id(value: str) -> str | None:
    """Return the Tenhou log id embedded in a URL/id string, or ``None``."""
    text = str(value).strip()
    if LOG_ID_RE.match(text):
        return text
    match = LOG_ID_SEARCH_RE.search(text)
    return match.group(0) if match else None


def download_tenhou_log(log_id: str, timeout: float = 20.0) -> str:
    """Fetch the raw Tenhou ``mjloggm`` XML for ``log_id``."""
    log_id = str(log_id).strip()
    if not LOG_ID_RE.match(log_id):
        raise TenhouError(f"not a Tenhou log id: {log_id!r}")
    url = TENHOU_RAW_URL + urllib.parse.quote(log_id, safe="-")
    request = urllib.request.Request(
        url,
        headers={
            "Referer": "https://tenhou.net/",
            "User-Agent": "Mozilla/5.0 (compatible; mahjong-analysis/1.0)",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read()
    except urllib.error.HTTPError as e:
        raise TenhouError(f"Tenhou returned HTTP {e.code} for {log_id}") from e
    except urllib.error.URLError as e:
        raise TenhouError(f"failed to download {log_id}: {e.reason}") from e
    if not data:
        raise TenhouError(f"Tenhou returned an empty log for {log_id}")
    text = data.decode("utf-8", errors="replace")
    if "<mjloggm" not in text:
        raise TenhouError(f"Tenhou response for {log_id} is not an mjloggm log")
    return text

