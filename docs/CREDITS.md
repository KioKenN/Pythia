# Credits and licences

Pythia is a small program standing on a lot of other people’s work. This page
lists everything that is bundled or installed, with its licence, and points at
the full notice where one is required.

## Project licence

Pythia itself is **Copyright (C) 2026 KioKenN** and is distributed under the
**GNU Affero General Public License, version 3 or later** (AGPL-3.0-or-later).
The full text is the top-level [`LICENSE`](../LICENSE); the boilerplate notice
is the one printed in that file’s “How to Apply These Terms” appendix
(`version 3 of the License, or (at your option) any later version`).

Every third-party part below keeps its own licence. MIT, Apache-2.0 and
BSD-3-Clause are all compatible with AGPL-3.0, so the combined program can be
distributed under AGPL-3.0 while those notices stay in place. Running Pythia
locally adds no obligation; AGPL section 13 only bites if you operate a
*modified* Pythia as a network service for other people.

## Runtime dependencies

Installed from [`requirements.txt`](../requirements.txt); each package carries
its licence in its own distribution metadata.

| package | version | licence | role |
|---|---|---|---|
| `nicegui` | 4.0.0 | MIT | browser UI |
| `jax` / `jaxlib` | 0.11.2 | Apache-2.0 | model inference (CPU) |
| `flax` | 0.12.10 | Apache-2.0 | model definition / msgpack loading |
| `numpy` | `>=2.1,<3` | BSD-3-Clause (plus bundled 0BSD/MIT/Zlib/CC0 parts) | arrays, belief/EV arithmetic |
| `msgpack` | `>=1.0,<2` | Apache-2.0 | checkpoint deserialisation |

JAX, Flax and NiceGUI pull their own transitive dependencies (`ml_dtypes`,
`optax`, `orbax-checkpoint`, `scipy`, `starlette`, …); those are installed, not
vendored, and keep their upstream licences.

## Bundled code and assets

| what | where | licence | notice |
|---|---|---|---|
| `mahjong` hand calculator 2.0.0 (commit `5167518`) | `vendor/mahjong/` | MIT | [`vendor/LICENSE-mahjong.txt`](../vendor/LICENSE-mahjong.txt) |
| Tile artwork, colour set (39 SVGs, `color/`) | `interface/assets/tiles/color/` | CC BY 4.0 | [`interface/assets/tiles/NOTICE.md`](../interface/assets/tiles/NOTICE.md) |
| Tile artwork, monochrome sets (80 SVGs, `ja/` + `en/`, plus `color/oya.svg`) | `interface/assets/tiles/ja/`, `interface/assets/tiles/en/` | Apache-2.0 | [`interface/assets/tiles/NOTICE.md`](../interface/assets/tiles/NOTICE.md) |
| tenhou.net/6 + Tenhou XML converter | `analysis/tenhou.py`, `ingest/tenhou6.py` | Apache-2.0 | [`vendor/LICENSE-apache-2.0.txt`](../vendor/LICENSE-apache-2.0.txt) |
| Mahjong Soul capture userscript | `userscript/download_logs.js` | MIT (derived), distributed with Pythia | notice embedded at the top of the file |
| Model checkpoint, EV/kan/placement tables, config priors | `belief/results/`, `belief/config/` | AGPL-3.0-or-later, like the rest of Pythia | — |

The Apache-2.0 licence text shared by the monochrome artwork and the converter
is bundled once, as [`vendor/LICENSE-apache-2.0.txt`](../vendor/LICENSE-apache-2.0.txt);
the colour artwork's licence is [`vendor/LICENSE-cc-by-4.0.txt`](../vendor/LICENSE-cc-by-4.0.txt).

### Tile artwork

Three sets ship, switched in the view settings.  The default `color` set (37
tile faces + `back.svg` + `b.svg`) is copied **unmodified** from
**riichi-mahjong-tiles** (<https://github.com/FluffyStuff/riichi-mahjong-tiles>)
under **CC BY 4.0**; only the file names were mapped onto Pythia’s tile stems
(`Man1` → `1m.svg`, `Ton` → `east.svg`, …), the artwork itself is untouched.
The monochrome `ja` and the hint `en` sets — and `color/oya.svg`, the dealer
marker — are copied **unmodified** from **MahJax 0.1.6**
(<https://github.com/nissymori/mahjax>), `docs/assets/tiles` and
`mahjax/_src/assets/tiles`, Apache-2.0; no MahJax code is used, and the
project’s integer tile encoding follows MahJax’s, documented in
`analysis/tiles.py`.  The exact file mapping is in
[`interface/assets/tiles/NOTICE.md`](../interface/assets/tiles/NOTICE.md).

### tenhou.net/6 / Tenhou XML converter

`analysis/tenhou.py` and `ingest/tenhou6.py` are ports of the **Apache-2.0**
reference converter `tenhou-to-mjai` (`convlog`, `tenhou-json`; crate
`tenhou-scraper`), **Copyright 2025 Nikketryhard**, with the `mjlog2json` and
`mjai-reviewer` projects as its own upstream references. Changes from the
reference: rewritten
in Python against Pythia’s MJAI event schema, 4-player only, and event
validation split out into `ingest/mjai.py`; the backtracking call resolution and
the decimal `m` bitfield layout are kept as-is because the model was validated
on them.

The upstream `NOTICE` requires these attributions to travel with the code:

> Project code: Licensed under the Apache License 2.0
>
> - houou-logs (MIT License) — <https://github.com/Apricot-S/houou-logs>
> - mjlog2json (Apache License 2.0 / MIT License) — <https://github.com/tsubakisakura/mjlog2json>
> - mjai-reviewer (Apache License 2.0) — <https://github.com/Equim-chan/mjai-reviewer>
> - Mortal (AGPL-3.0 License) — <https://github.com/Equim-chan/Mortal>
>
> These tools were used for data conversion, log preprocessing, and AI model
> integration. Each retains its original license and attribution requirements.

No dataset from that project is included: Pythia ships neither the CC BY 4.0
converted-log dataset nor any Tenhou or Mahjong Soul game record.

### Userscript

`userscript/download_logs.js` adapts **AsaChiri/majsoul-naga** (MIT,
<https://github.com/AsaChiri/majsoul-naga>) — the NAGA auto-upload/analysis
part was removed and a local file download added — and follows the file shape
of **Equim**’s original `downloadlogs.js`. The MIT permission notice is
reproduced verbatim at the top of the script, and the script is distributed as
part of Pythia under the project’s AGPL-3.0 licence.

## Statistical priors and fitted tables

| table | source |
|---|---|
| `m8_priors.json` | Miinin, *Statistical Mahjong Strategy* — Tenhou Houou East/South statistics, translated by anon |
| `m10_placement.json` | Majsoul placement labels (project scan over Majsoul logs) |
| `m8_safety_calibration.json`, `m12_safety_calibration.json` | Majsoul log cells, weighted PAVA |
| `m15_yakuhai_cred.json` | project yakuhai-credibility calibration scan |
| `plan_base_rates.json` | Mahjong Soul Throne aggregate winning-hand yaku rates (user-provided) |
| `plan_prior.json`, `m12_special_rules.json` | project plan labels / 20k calibration scan |
| `other_win_split.json` | project fit over 40,000 calibration rounds |
| `m17_own_stats_calib_20k_v1_fine_safety.json`, `m11_kan_effects_calib_20k.json` | project scans over Majsoul logs |

The shipped JSON files contain **aggregate statistics** (rates, bins, cells) —
never a game record, a player name or an account id.

## Trademarks

Tenhou, Mahjong Soul and MahJax belong to their respective owners. Pythia is
not affiliated with or endorsed by any of them; a Tenhou link is fetched from
the official `tenhou.net/0/log/` endpoint only, and downloaded game records stay
the property of their owners.
