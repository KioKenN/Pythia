# Pythia — riichi mahjong review tool

Pythia is a local, self-contained review tool for 4-player riichi mahjong. Give
it a game record and it replays it discard by discard: the board, the tool’s
pick, where the human’s discard ranks and how much EV it gave up, each
opponent’s threat read, and the own-hand / claim EV.

## Requirements

- You will need **Python 3.12 or newer**.
- A CPU.

## Install

Clone the repository with git, or grab the source code from the releases.
Then, create a virtual environemnt to install the requirements into.
```bash
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

The browser opens at <http://127.0.0.1:8799>. Stop the server with **Ctrl+C** in
the terminal, or press the **✕** button at the top of the page: it closes the
browser tab when the browser allows it and stops the local server process.

| flag | meaning |
|---|---|
| `--port 8800` | serve on another port |
| `--host 0.0.0.0` | listen beyond localhost (default `127.0.0.1`, local only) |
| `--no-browser` | do not open a browser window |

At the end to close the venv, simply type "deactivate".

## Getting a log in

The landing page accepts four kinds of input; details and exact examples are in
[`docs/INPUTS.md`](docs/INPUTS.md).

| input | how |
|---|---|
| Tenhou link or log id | paste `https://tenhou.net/0/?log=…`, a bare log id, or a `tenhou.net/6/#json=…` link |
| Mahjong Soul replay | open **Show download userscript**, install the script in FireMonkey, Tampermonkey or Violentmonkey (press `s` on the replay page) and upload the `.json` it saves |
| MJAI | upload or paste JSONL / a JSON array of events |
| Tenhou XML | upload the raw or gzipped `mjloggm` log |

Uploads are parsed locally and kept in memory; nothing is sent anywhere.

## Keyboard Shortcuts

Keyboard: `←`/`→` step, `↑`/`↓` (or `[`/`]`) round, `space` own discard
(`shift`+`space` goes backwards), `m` next blunder, `r` toggle reveal all hands.

**Next blunder** (`next blunder` button or `m`) jumps to the next decision the
model flags in one of three standalone lanes: the discard decision score
(material EV regret and either the `blunder` tier, score < 50, or the actual
discard in the bottom quartile of the suggested decisions), the declaration
action (dama / riichi / break-tenpai branch EV from the same EV block) or
call/kan action EV (priced on demand in the claim worker; losing more than 750
round points across distinct EV outcomes).  It searches the rest of the current
round, then later rounds of the game. The search status/result pops up above
the button; changing step, round, seat, game or a settings switch cancels a
running search and clears the message.

## Limits

- 4-player games only; 3-player (sanma) logs are rejected with a readable
  message.
- Hanchan and East-only (tonpuu, including its 南入) games are supported; the
  mode is read from the log.
- Logs with red fives and logs that declare no red fives both import. A no-aka
  log carries a calibration warning, because the model was fitted on aka games.

## Licence

Pythia is free software, Copyright (C) 2026 KioKenN, and is distributed under
the **GNU Affero General Public License, version 3 or later**
(AGPL-3.0-or-later); the full text is in [`LICENSE`](LICENSE). It comes with no
warranty.

The bundled third-party parts keep their own licences — the MIT `mahjong`
calculator (`vendor/LICENSE-mahjong.txt`) and the Apache-2.0 tile art and
converter reference; [`docs/CREDITS.md`](docs/CREDITS.md) has the complete
list.