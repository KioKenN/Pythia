# Troubleshooting

Start with the terminal. The server prints
`NiceGUI ready to go on http://127.0.0.1:8799` when it starts, and the small
status line under the analysis panel says what the UI is doing
(`analysing beliefs…`, `analysing decisions…`, `pricing claim…`). Exceptions in
the belief or claim stage appear there as `analysis failed: …` or
`claim pricing failed: …`; every traceback is also printed in the terminal.

## The server does not start

**Port already in use.** `NiceGUI ready to go …` is printed before the socket is
bound, so the line that matters is the one after it:

```text
ERROR:    [Errno 98] error while attempting to bind on address ('127.0.0.1', 8799): address already in use
```

The process then exits with code 3. Use another port (`python app.py --port
8800`), or find and stop the process holding 8799 (`lsof -i :8799`, or `netstat
-ano | findstr :8799` on Windows).

**Python is too old.** `jax`, `flax` and `numpy` declare `Requires-Python >=
3.12`, so `pip install -r requirements.txt` fails on an older interpreter.
Check `python --version` and create the venv with a 3.12 binary
(`python3.12 -m venv .venv`).

## The browser does not open

Open <http://127.0.0.1:8799> yourself, or start with `--no-browser` (useful on a
headless machine). The app is served whether or not a browser was launched.

## The first round takes a while

The model is loaded once per server process (about 5 s on the development
machine), then the current round is analysed — roughly 8 s for a 58-step round,
including the load — and every own decision in it is priced. Results are cached
per game/round/seat, and the next round is prefetched, so later navigation is
fast. A slower CPU simply takes proportionally longer; the status line shows
`belief … s · N steps` when the stage is done.

## The EV column is empty

Own-hand EV is computed for **your own decisions only**. On other players' steps
the panel still shows the facts, beliefs and threat strip, but there is no
own-hand EV to price. A claim window is priced when it is opened, showing
`pricing claim…` until it is ready; if there is nothing legal to call, the panel
says so instead (`no legal chi/pon/kan/ron`, `no claim tile`).

## The status line shows an unavailable reason

Reasons such as `step out of range`, `round has no observation points` or
`no pending action` are informational — that step simply has nothing to price.
`analysis failed: …` means an exception; the traceback is in the terminal, and
that text is what to report. If the line stays at `analysing decisions…` while
the terminal shows a traceback, the EV stage failed the same way.

## A Tenhou download fails

| message | meaning |
|---|---|
| `Tenhou returned HTTP <code> for <id>` | Tenhou refused the id (usually a stale or private log) |
| `failed to download <id>: <reason>` | no network, DNS or proxy problem |
| `Tenhou response for <id> is not an mjloggm log` | Tenhou answered with something that is not a log |
| `not a Tenhou link: expected …` | the id pattern is wrong (10 digits, `gm-`, 4-4-8 hex) |

Only a Tenhou log id is ever downloaded. When the download is blocked, open
`https://tenhou.net/0/?log=<id>` in a browser, save the `.mjlog` file and upload
it — the result is identical.

## “unrecognised log”, “the log is empty” or a truncated file

- An HTML page saved from the replay site is not a log; the userscript saves the
  JSON, and Tenhou serves the `mjloggm` XML.
- An MJAI stream must end with `end_game`; a cut-off export is rejected as
  `the game does not end with 'end_game' (truncated log)`.
- A `.zip`/`.rar` archive has to be unpacked first (`.gz` is handled directly).
- An upload over **50 MB** is refused by the browser before Pythia sees it;
  split it per game or paste one game.

## “This review session has expired”

Imported logs are kept in the server process only, so restarting the server (or
opening an old `/review/…` link) loses them. Import the log again from the
landing page.

## `2/6 rounds imported` and a skipped round

One or more rounds could not be replayed. The game-label tooltip lists them as
`round 3 (E3) was skipped: <ErrorType>: <detail>` and the remaining rounds work
normally. This is expected for some captures.

## “three-player (sanma) logs are not supported”

Pythia reviews 4-player games only. Nothing in the settings changes that.

## “Mahjong Soul replays cannot be downloaded directly”

Pythia never fetches arbitrary URLs. Install `userscript/download_logs.js`
(FireMonkey, Tampermonkey or Violentmonkey), open the replay, press `s` and
upload the JSON it saves — see [`INPUTS.md`](INPUTS.md).

## A warning about red fives

`this log plays without red fives; the model's value estimates are calibrated on
games that have them` is a note, not an error: the review works, with a
calibration caveat on hand values. Logs that do not mention aka at all are
assumed to use red fives.

## Windows: activating the venv fails

PowerShell refuses the activation script under its default policy. Either run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that window, or
activate from `cmd` with `.venv\Scripts\activate.bat`.

## CPU, memory and sharing

- JAX runs CPU-only; installing the CUDA extras does not help and `belief/paths`
  pins `JAX_PLATFORMS=cpu`, so do not override it.
- Code changes need a server restart — the app runs with NiceGUI's auto-reload
  off.
- `--host 0.0.0.0` exposes the review to your network. There is **no
  authentication**; keep the default `127.0.0.1` unless you trust the network.
