# Tile artwork

Three sets ship here, one directory each:

| directory | artwork | upstream | licence |
|---|---|---|---|
| `color/` (39 of 40 files) | the traditional tiles in colour — **the default** | **riichi-mahjong-tiles** (<https://github.com/FluffyStuff/riichi-mahjong-tiles>) | **CC BY 4.0** |
| `color/oya.svg` | the dealer marker | **MahJax 0.1.6** (<https://github.com/nissymori/mahjax>) | Apache-2.0 |
| `ja/` | the traditional tiles in monochrome ink | MahJax 0.1.6 | Apache-2.0 |
| `en/` | arabic numerals / latin honours | MahJax 0.1.6 | Apache-2.0 |

## `color/` — riichi-mahjong-tiles (CC BY 4.0)

The 37 tile faces (`1m` … `9s`, the red fives `5mr`/`5pr`/`5sr`, `east`,
`south`, `west`, `north`, `white`, `gd`, `rd`), the tile back (`back.svg`) and
the blank face (`b.svg`) are copied **unmodified** from the upstream `Regular/`
directory; only the file names were mapped onto Pythia’s tile stems (`Man1` →
`1m.svg`, `Pin5-Dora` → `5pr.svg`, `Ton` → `east.svg`, `Haku` → `white.svg`,
`Hatsu` → `gd.svg`, `Chun` → `rd.svg`, `Back` → `back.svg`, `Front` → `b.svg`;
the mapping table is in `interface/tiles.py` and `analysis/tiles.py`).

- Upstream licence: **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- Licence text: [`../../../vendor/LICENSE-cc-by-4.0.txt`](../../../vendor/LICENSE-cc-by-4.0.txt)
  (<https://creativecommons.org/licenses/by/4.0/>).
- Attribution: the tile glyphs are the work of the **riichi-mahjong-tiles**
  authors (<https://github.com/FluffyStuff/riichi-mahjong-tiles>).
- Changes: none to the artwork itself; file names only, as listed above.
  Pythia draws the ivory tile face and the drop shadow around the glyphs.

`color/oya.svg` (the 親 dealer marker) is MahJax’s file under the Apache-2.0
licence below.

## `ja/` and `en/` — MahJax 0.1.6 (Apache-2.0)

The 80 SVGs in `ja/` and `en/` are copied **unmodified** from **MahJax 0.1.6**
(<https://github.com/nissymori/mahjax>), from `docs/assets/tiles` and
`mahjax/_src/assets/tiles`.

- Upstream licence: **Apache License 2.0**.
- Licence text: [`../../../vendor/LICENSE-apache-2.0.txt`](../../../vendor/LICENSE-apache-2.0.txt).
- Changes: none to the files; Pythia ships the `ja` (monochrome traditional)
  and `en` (arabic numerals / latin honours) sets and none of MahJax’s code.

The tile id ↔ file mapping and the MahJax integer tile encoding are documented
in `interface/tiles.py` and `analysis/tiles.py`. Full credits:
[`docs/CREDITS.md`](../../../docs/CREDITS.md).

