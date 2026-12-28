# Log formats

Pythia reads one game — or several — from any format below. The landing page
detects the kind from the **content**, not the file name, so an uploaded file, a
pasted blob and a pasted link all take the same validation path. Every input is
finally checked by one validator (`ingest.mjai`), so errors read the same
whichever way the log arrived.

## Tenhou link or log id

Accepted in the “Tenhou link” box (and in the paste box):

- `https://tenhou.net/0/?log=2312151234gm-0123-4567-89abcdef`
- the bare log id `2312151234gm-0123-4567-89abcdef`
  (10 digits, `gm-`, then hex groups of 4 / 4 / 8)
- `…&tw=0` or `…&tw=1` — `tw` is a viewer option and is ignored
- `https://tenhou.net/6/#json=…` — the URL-encoded tenhou.net/6 JSON in the
  fragment; it is decoded locally, never downloaded

A Tenhou log id is the **only** thing Pythia downloads
(`https://tenhou.net/0/log/?<id>`, 20 s timeout). No other URL is fetched:

| input | result |
|---|---|
| a Mahjong Soul replay link | `Mahjong Soul replays cannot be downloaded directly; export the game with the bundled userscript (press 's' on the replay page) and upload the JSON it saves` |
| any other URL | `not a Tenhou link: expected tenhou.net/0/?log=<id>, a bare log id, or a tenhou.net/6/#json=... link` |
| a failed download | `Tenhou returned HTTP <code> for <id>` / `failed to download <id>: <reason>` — upload the `.mjlog` file instead |

## Mahjong Soul via the userscript

1. Open **Show download userscript** on the landing page and install
   `userscript/download_logs.js` in FireMonkey, Tampermonkey or Violentmonkey
   (the script is shown in the field and can be downloaded there; the
   per-manager notes are in `userscript/README.md`).
2. Open a 4-player replay on Mahjong Soul.
3. Press **`s`**; the replay is saved as `<date>_<room>_<East|South>.json` in
   tenhou.net/6 format.
4. Upload that file, or paste its content.

## Upload, paste and limits

- Upload accepts `.json`, `.jsonl`, `.xml`, `.mjlog` and `.gz`, up to **50 MB**.
  gzip is detected by its magic bytes, so a compressed Tenhou log is fine.
- The file name becomes the game label; pasted text is labelled `pasted log`.
- The paste box accepts every format here, **including** a link or log id.
- A file with several games is imported whole: the labels get `#1`, `#2`, … and
  the review opens the first game (the game counter remains in the log label).
- Parsing runs off the UI thread; the first game is built before the review
  opens, so a log whose rounds are all corrupt fails on the landing page.

## MJAI

JSONL (one event per line), a JSON array of events, or an array of games. Each
game must run `start_game` … `end_game` and each round
`start_kyoku` … `end_kyoku`. Required fields:

| event | fields |
|---|---|
| `start_game` | `names` (exactly 4 strings), `kyoku_first` (0 = hanchan, 4 = tonpuu); `aka_flag` optional — missing means “assume red fives”, with a warning |
| `start_kyoku` | `bakaze`, `kyoku`, `honba`, `kyotaku`, `oya`, `scores`, `dora_marker`, `tehais` |
| `tsumo` | `actor`, `pai` |
| `dahai` | `actor`, `pai`, `tsumogiri` |
| `chi` / `pon` / `daiminkan` | `actor`, `target`, `pai`, `consumed` |
| `ankan` | `actor`, `consumed` |
| `kakan` | `actor`, `pai`, `consumed` |
| `dora` | `dora_marker` |
| `reach`, `reach_accepted` | `actor` |
| `hora` | `actor`, `target`, `deltas`, `ura_markers` |
| `ryukyoku` | `deltas` |
| `end_kyoku`, `end_game` | — |

Tiles are mpsz strings: `1m`…`9m`, `1p`…`9p`, `1s`…`9s`, honours `E S W N P F C`
(east, south, west, north, haku, hatsu, chun), red fives `5mr`, `5pr`, `5sr`.
Extra fields are tolerated; missing or malformed ones are not.

## Tenhou XML

Text starting with `<mjloggm` (or `<mjlogs`), raw or gzipped. A Tenhou log id
resolves to the same format. Several games in one file are all imported.

## tenhou.net/6 JSON

An object with a `log` array plus `name` / `rule` — exactly what the userscript
writes. A capture wrapper that nests the real log one level deeper is accepted.
The per-round `delta` fields are ignored: scores are rebuilt from the round
start scores and the final `sc` table.

## What is rejected

| message | cause |
|---|---|
| `…: start_game needs a 4-player 'names' array (three-player logs are not supported)` | sanma, or a truncated MJAI header |
| `three-player (sanma) logs are not supported (disp=…)` | tenhou.net/6 room rules that declare sanma |
| `unrecognised log: expected a Tenhou link or log id, tenhou.net/6 JSON, MJAI JSON/JSONL, or Tenhou XML` | none of the formats above |
| `the log is empty` | empty upload or paste |
| `<label>: the game does not end with 'end_game' (truncated log)` | a cut-off MJAI stream |
| `log has no rounds` | tenhou.net/6 JSON without a `log` array |
| `<label>: no round could be reconstructed (N tried); first failure: …` | every round in the game is corrupt |

## Skipped rounds

A single corrupt round does not abort the game: it is left out and noted as
`round 3 (E3) was skipped: <ErrorType>: <detail>`. The game label then shows
`2/6 rounds imported`, and those notes are the label’s tooltip; the remaining
rounds review normally.
