# Vendored third-party code

## Licence files

| file | covers |
|---|---|
| `LICENSE-mahjong.txt` | the vendored `mahjong/` package (MIT) |
| `LICENSE-apache-2.0.txt` | the copied MahJax tile art and the ported tenhou.net/6 converter (Apache-2.0) |

Apache-2.0 section 4 requires the licence text and the upstream notices to
travel with those copies; the attributions are in
[`../docs/CREDITS.md`](../docs/CREDITS.md) and
[`../interface/assets/tiles/NOTICE.md`](../interface/assets/tiles/NOTICE.md).

## `mahjong/` — MIT

- Source: <https://github.com/MahjongRepository/mahjong>
- Version: **2.0.0** snapshot
- Commit: **`5167518`**
  (`feat: Support the honba counters calculation for three-player` era; this is
  the exact code the shipped model and the EV/kan/placement tables were
  validated against)
- Licence: MIT — see `LICENSE-mahjong.txt`
- Usage: exact shanten, hand division, yaku/fu/score validation in
  `belief/ownhand.py`, `belief/waits.py`, `belief/ownvalue.py`,
  `belief/payments.py`, `belief/concepts.py`, and the own-hand EV stack.
