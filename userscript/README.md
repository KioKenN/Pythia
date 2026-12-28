# Mahjong Soul userscript

`download_logs.js` captures a 4-player Mahjong Soul replay and downloads it as
**tenhou.net/6 JSON**, ready to upload to Pythia.

## Install

Works in **FireMonkey**, **Tampermonkey**, or **Violentmonkey**.

1. Create a new userscript and paste `download_logs.js`.
2. Open a 4-player replay on Mahjong Soul.
3. Press **`s`**.
4. Upload the downloaded `<date>_<room>_<East|South>.json` in Pythia.

Manager notes:

| manager | what to know |
|---|---|
| **FireMonkey** | Requires `@inject-into page` (already in the header); otherwise Firefox isolates the script and the page’s WebSocket cannot be patched. Enforces `@connect`. |
| **Violentmonkey** | Keep injection on `auto`/`page`; `@connect` is ignored. For `document-start` before page scripts, use *Synchronous page mode* (Chrome) or *Alternative page mode* (Firefox). |
| **Tampermonkey** | `@grant` already runs in the page realm; `@inject-into` is ignored; `@connect` is enforced. |

## Old and new captures

Pythia accepts tenhou.net/6 files from **both** this script and the original
Equim `downloadlogs.js` (Cocos client).  The only difference is the per-round
`delta` fields:

- the original script uses the ron/tsumo/honba arithmetic;
- this script reconciles the deltas to the score progression.

Pythia **does not trust either delta field**.  It rebuilds the round timeline
from `haipai` / `takes` / `discards` and derives score movement from the round’s
`init` scores plus the final `sc` table.  Old and new captures of the same game
therefore produce the same analysis.  A genuinely corrupt old capture may have a
round that cannot be reconstructed; that round is skipped with a warning and the
rest of the game remains reviewable.

## Limitations

- 4-player games only.
- Output is tenhou.net/6 JSON; Pythia converts it internally to MJAI.
- Archived records served via `data_url` need either the CDN host in `@connect`
  (GM path) or CORS enabled for the page (fetch path).

## Attribution

The capture, protobuf decoder, and Mahjong Soul → tenhou.net/6 conversion are
derived from **AsaChiri/majsoul-naga** (MIT).  The file shape follows Equim’s
original `downloadlogs.js`.  The script ships as part of Pythia under the
project’s AGPL-3.0 licence and keeps the upstream MIT permission notice at the
top of the file.  See [`../docs/CREDITS.md`](../docs/CREDITS.md) for the full
credits list.
