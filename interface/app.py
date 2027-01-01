"""The review page: layout, navigation, caching, prefetch and keyboard.

Two lanes keep the GUI snappy:

* **fast lane** (this process): one round's public snapshots and the board
  facts from ``ingest.browser.LogBrowser`` -- building a round's facts costs
  ~50 ms, a step change ~1 ms;
* **analysis lane** (one worker process via a process pool): the belief
  matrix, concepts, danger/payment stack and the per-candidate discard EV.

Results are cached per ``(log, game, round, observer)`` using the
``LogSource.game_key`` tuple, and the next round is prefetched in the
background, so clicking through turns never waits on a model and a round
change usually lands on a warm cache.  Claim/kan pricing is a third,
**debounced** lane with its own worker process: it never queues ahead of a
round load or prefetch.
"""

from __future__ import annotations

import asyncio
import atexit
import functools
import multiprocessing as mp
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from nicegui import app as ng_app
from nicegui import background_tasks, ui

from ingest.browser import LogBrowser
from ingest.source import SOURCES, LogSource

from . import bundle as B
from . import scoring as SC
from .panel import DecisionPanel
from .quit import quit_button
from .report import PerformanceReport
from .rounds import round_header, step_facts
from .tiles import DEFAULT_STYLE
from .views import Board, REL_NAMES

__all__ = ["ReviewSession", "browser_for", "register_assets", "review_page",
           "STORE", "executor", "claim_executor", "shutdown_pool"]

#: The analysis pool is **ours**, not NiceGUI's shared one: keeping it small
#: matters on this 8.6 GiB box (every worker loads JAX + a 4 M-parameter model,
#: ~0.6 GiB RSS).  One worker by default, shut down explicitly so no orphaned
#: spawn processes are left behind when the server stops.
_POOL: dict = {}
_CLAIM_POOL: dict = {}

#: absolute seat winds (dealer = East); used for the seat selector labels
_WINDS = ("East", "South", "West", "North")


def executor(workers: int = 1) -> ProcessPoolExecutor:
    """Lazily create (and cache) the analysis pool for ``workers`` workers."""
    n = max(1, int(workers))
    ex = _POOL.get(n)
    if ex is None:
        ex = ProcessPoolExecutor(max_workers=n,
                                 mp_context=mp.get_context("spawn"))
        _POOL[n] = ex
    return ex


def shutdown_pool() -> None:
    """Stop the analysis workers (registered as an app shutdown hook)."""
    for pool in (_POOL, _CLAIM_POOL):
        for ex in list(pool.values()):
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except Exception:          # pragma: no cover - best effort
                pass
        pool.clear()


def claim_executor(workers: int = 1) -> ProcessPoolExecutor | None:
    """Dedicated claim-pricing pool (``None`` means share the main pool).

    Keeping claim work off the belief/EV pool is what makes round changes and
    the next-round prefetch stay responsive while a claim DP is running.
    """
    n = int(workers)
    if n <= 0:
        return None
    ex = _CLAIM_POOL.get(n)
    if ex is None:
        ex = ProcessPoolExecutor(max_workers=n,
                                 mp_context=mp.get_context("spawn"))
        _CLAIM_POOL[n] = ex
    return ex


atexit.register(shutdown_pool)

ASSET_DIR = Path(__file__).resolve().parent / "assets"
_REGISTERED = {"done": False}

#: Scale the board to the window: down when it is too small for the board's
#: natural size (a 1600x900 laptop, for instance), up to ``MAX_UP`` when there
#: is room (a large monitor gets larger, easier to read tiles).  ``zoom`` is
#: used rather than a transform so the layout box scales with it -- no
#: compensating heights, no overlap -- and reading the natural size at
#: ``zoom: 1`` cannot feed back into itself.  The natural width travels as the
#: ``--board-w`` CSS variable (``Board.fit_style``); the height is measured.
#:
#: The script also publishes the *measured* header height as ``--header-h``:
#: the main row used to subtract a hard-coded 60px while the real header is
#: 88px (two control rows + a dense seat select), which pushed the step-history
#: row 28px below a 1600x900 viewport.  Measuring it keeps the board + timeline
#: inside the viewport at any window size / header wrap (the 88px CSS fallback
#: is the measured height at 1600x900 before the script runs).
FIT_SCRIPT = """
<script>
(function () {
  var MAX_UP = 1.30;
  var MIN_DOWN = 0.55;
  function setHeaderHeight() {
    var h = document.querySelector('header');
    if (!h) return;                 // keep the 88px CSS fallback pre-render
    var px = h.getBoundingClientRect().height;
    document.documentElement.style.setProperty('--header-h', px.toFixed(1) + 'px');
  }
  function fit() {
    setHeaderHeight();
    document.querySelectorAll('.board-fit').forEach(function (el) {
      var host = el.parentElement;
      if (!host) return;
      el.style.zoom = '';
      var availH = host.clientHeight - 2;
      var availW = host.clientWidth - 2;
      var cs = getComputedStyle(el);
      var natH = (el.getBoundingClientRect().height
                  || parseFloat(cs.getPropertyValue('--board-h')) || 0);
      var natW = parseFloat(cs.getPropertyValue('--board-w')) || 0;
      var scales = [];
      if (availH > 60 && natH > 0) scales.push(availH / natH);
      if (availW > 100 && natW > 0) scales.push(availW / natW);
      if (!scales.length) return;
      var s = Math.min.apply(null, scales);
      s = Math.min(MAX_UP, Math.max(MIN_DOWN, s));
      if (Math.abs(s - 1) > 0.005) el.style.zoom = s.toFixed(3);
    });
  }
  window.addEventListener('resize', fit);
  window.addEventListener('load', fit);
  document.addEventListener('DOMContentLoaded', fit);
  if (window.ResizeObserver) {
    new ResizeObserver(fit).observe(document.documentElement);
    var header = document.querySelector('header');
    if (header) new ResizeObserver(setHeaderHeight).observe(header);
  }
  setTimeout(fit, 60);
  setTimeout(fit, 250);
  setTimeout(fit, 1200);
})();
</script>
"""


def register_assets() -> None:
    """Serve the tile SVGs (idempotent; must run before the app starts)."""
    if _REGISTERED["done"]:
        return
    ng_app.add_static_files("/tiles", str(ASSET_DIR / "tiles"))
    _REGISTERED["done"] = True


class Store:
    """Process-wide analysis cache + in-flight bookkeeping."""

    def __init__(self, limit: int = 6, claim_limit: int = 24,
                 ev_limit: int = 12):
        self.limit = int(limit)
        self.claim_limit = max(int(claim_limit), int(limit))
        #: EV maps are compact decision payloads; a separate, larger cap keeps
        #: a full report pass from evicting the round the reviewer is on.
        self.ev_limit = max(int(ev_limit), int(limit))
        self.belief: OrderedDict = OrderedDict()
        self.ev: OrderedDict = OrderedDict()
        self.claims: OrderedDict = OrderedDict()
        self.inflight: dict = {}
        self.revision = 0
        self.stats = {"hits": 0, "misses": 0, "belief_builds": 0,
                      "ev_builds": 0, "claim_builds": 0}

    @staticmethod
    def key(source_key, round_index, observer) -> tuple:
        """Cache key: ``(log, game)`` + round + seat.

        ``source_key`` is :meth:`ingest.source.LogSource.game_key`
        (``(token, gid)``) in Pythia; it must stay hashable and picklable
        because it travels to the analysis workers.
        """
        return (source_key, int(round_index), int(observer) % 4)

    @staticmethod
    def belief_key(key, reveal: bool) -> tuple:
        """Cache key for a belief bundle (the reveal block is opt-in).

        EV does not depend on the reveal switch, so it keeps the 3-tuple key;
        only the belief bundle (which optionally carries the privileged true
        hands) is keyed by ``reveal``.  This is what keeps the truth switch
        working after a round change: a no-reveal prefetch can never satisfy a
        reveal-on request under the same key.
        """
        return tuple(key)[:3] + (bool(reveal),)

    @staticmethod
    def claim_key(key, step: int, force_final: bool = False,
                  last_round_in_game: bool = False) -> tuple:
        """Cache key for one priced claim/kan step (M11.5/M12.6)."""
        return tuple(key)[:3] + (int(step), bool(force_final),
                                 bool(last_round_in_game))

    def _trim(self, od: OrderedDict, limit: int | None = None,
              keep=None) -> None:
        cap = int(self.limit if limit is None else limit)
        if not keep:
            while len(od) > cap:
                od.popitem(last=False)
            return
        protected = set(keep)
        for key in list(od.keys()):
            if len(od) <= cap:
                break
            if key in protected:
                continue
            od.pop(key, None)

    def get_belief(self, key):
        b = self.belief.get(key)
        if b is not None:
            self.belief.move_to_end(key)
            self.stats["hits"] += 1
        else:
            self.stats["misses"] += 1
        return b

    def put_belief(self, key, bundle: dict) -> None:
        self.belief[key] = bundle
        self.revision += 1
        self._trim(self.belief)

    def get_ev(self, key):
        ev = self.ev.get(key)
        if ev is not None:
            self.ev.move_to_end(key)
        return ev

    def put_ev(self, key, ev: dict, *, keep=None) -> None:
        self.ev[key] = ev
        self.ev.move_to_end(key)
        self.revision += 1
        self._trim(self.ev, self.ev_limit, keep=keep)

    def get_claim(self, key):
        return self.claims.get(key)

    def put_claim(self, key, result: dict) -> None:
        self.claims[key] = result
        self.revision += 1
        self._trim(self.claims, self.claim_limit)

    def clear(self) -> None:
        self.belief.clear()
        self.ev.clear()
        self.claims.clear()
        self.revision += 1

    def report(self) -> dict:
        return dict(self.stats)


#: shared caches (one process, a handful of imported logs)
STORE = Store()
_BROWSERS: OrderedDict = OrderedDict()
_BROWSER_LIMIT = 4


def browser_for(source: LogSource) -> LogBrowser:
    """The (cached) navigation object of one imported log."""
    b = _BROWSERS.get(source.token)
    if b is not None:
        _BROWSERS.move_to_end(source.token)
        return b
    b = LogBrowser(source)
    _BROWSERS[source.token] = b
    while len(_BROWSERS) > _BROWSER_LIMIT:
        _BROWSERS.popitem(last=False)
    return b


class ReviewSession:
    """One reviewer's page: navigation state, caches and rendering."""

    def __init__(self, *, browser: LogBrowser, observer: int = 0,
                 reveal: bool = False, force_final: bool = False,
                 show_details: bool = False, show_names: bool = True,
                 analyse: bool = True, game_pos: int = 0, round_pos: int = 0,
                 step: int = 0, game_id: int | None = None,
                 tile_style: str = DEFAULT_STYLE):
        self.browser = browser
        # fixed settings of the review build: CPU, one analysis worker and one
        # claim worker (each is a JAX process, ~0.6 GiB RSS), claim pricing on
        self.device = "cpu"
        self.observer = int(observer) % 4
        self.show_actual = True
        self.reveal = bool(reveal)
        # M10.5: price a non-final round as if it were the final one (UI
        # setting; also part of the EV cache key)
        self.force_final = bool(force_final)
        # M36: opt-in technical detail lines in the selected-tile drill-down
        # and opponents strip (default OFF keeps the review readable)
        self.show_details = bool(show_details)
        #: show the log's player names before the seat wind (default ON)
        self.show_names = bool(show_names)
        self.tile_style = tile_style
        self._claim_inflight: tuple | None = None
        self._claim_sched: tuple | None = None
        # M40: shared EV computations per round/force key (analysis, prefetch,
        # report and next-blunder search join one worker call instead of
        # duplicating it or waiting for an EV entry nobody is producing).
        self._ev_inflight: dict = {}
        self._claim_wait = 0
        self._urgent = 0
        # M36: next-blunder generation guard + focused-seat report state
        self._blunder_gen = 0
        self._blunder_task = None
        self._blunder_msg_timer = None
        self._blunder_msg_seq = 0
        # M39: cached round end labels/deltas keyed by (game_id, round_index)
        self._round_summary_cache: dict = {}
        # M37: one payload per (source_key, seat, force_final) for the session
        # so switching seats (or the force-final switch) never discards report
        # findings that were already computed.
        self._report_states: dict = {}
        self._report_state: dict | None = None
        self._report_key: tuple | None = None
        self._report_gen = 0
        self._report_claim_gen = 0
        self._claim_cache: dict = {}
        self._round_menu_sig: tuple | None = None
        self.report: PerformanceReport | None = None
        self.game_pos = 0
        self.round_pos = 0
        self.step = 0
        self.selected = None
        self.token = 0
        self.steps: list = []
        self.facts: list = []
        self.rounds = []
        self.header: dict = {}
        self.meta: dict = {}
        self.tl_bars: list = []
        self.facts_ms = 0.0
        self.render_ms = 0.0
        self.analyse = bool(analyse)
        self.started = time.time()
        pos = int(game_pos)
        if game_id is not None:
            try:
                pos = self.browser.game_position(int(game_id))
            except KeyError:
                pos = 0
        self._set_game(pos)
        self.initial_step = max(0, int(step or 0))
        self.round_pos = max(0, min(int(round_pos), len(self.rounds) - 1))

    # ------------------------------------------------------------------ #
    # data
    # ------------------------------------------------------------------ #
    @property
    def round_index(self) -> int:
        return int(self.rounds[self.round_pos])

    @property
    def key(self) -> tuple:
        return Store.key(self.source_key, self.round_index, self.observer)

    @property
    def last_round_in_game(self) -> bool:
        """Review-only: the current round is the last stored round of the game.

        A hanchan can end before South-4 (a tobi in East/South-3), so the
        scheduled-final detector alone would never price those decisions with
        placement.  This flag is the review-side "actual last round"; it is
        labelled ``last_in_game`` and never used as a serving rule.
        """
        return bool(self.rounds) and self.round_pos >= len(self.rounds) - 1

    @property
    def ev_key(self) -> tuple:
        """EV cache key: the round key plus the forced-final setting.

        The belief/forward bundle does not depend on the placement what-if, so
        only the EV cache is split; toggling the switch recomputes the EV
        without rebuilding the round.
        """
        return tuple(self.key) + (bool(self.force_final),
                                  bool(self.last_round_in_game))

    @property
    def belief_key(self) -> tuple:
        """Belief-cache key for the current reveal setting."""
        return Store.belief_key(self.key, self.reveal)

    def claim_key(self, step: int | None = None) -> tuple:
        """Claim-cache key for one step (force_final / last round changes placement)."""
        return Store.claim_key(self.key, self.step if step is None else step,
                               bool(self.force_final),
                               bool(self.last_round_in_game))

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    def _set_game(self, pos: int) -> None:
        pos = int(pos) % self.browser.n_games
        self.game_pos = pos
        gid = self.browser.game_id(pos)
        self.game_id = gid
        # the cache key the analysis workers see: (log token, game index)
        self.source_key = self.browser.game_key(gid)
        self.rounds = list(self.browser.rounds_of_game(gid))
        if not self.rounds:
            raise RuntimeError(f"game {gid} has no rounds")
        self.round_pos = 0
        self.game_info = self.browser.game_info(gid)

    def _source(self, key=None) -> dict:
        """The in-memory round arrays of a cache key's game."""
        sk = key[0] if key is not None else self.source_key
        return self.browser.game_arrays(int(sk[1]))

    def _source_key(self, key=None) -> tuple:
        """The stable ``(token, gid)`` key of a cache key's game."""
        return key[0] if key is not None else self.source_key

    def _load_round(self) -> None:
        self._cancel_blunder_search()
        gid = self.game_id
        ri = self.round_index
        meta = self.browser.round_meta(gid, ri)
        self.header = round_header(meta, self.observer)
        self.meta = meta
        self.steps = self.browser.steps(gid, ri, self.observer)
        t0 = time.time()
        self.facts = [step_facts(s, self.observer) for s in self.steps]
        self.facts_ms = (time.time() - t0) * 1000.0
        self.has_steps = bool(self.steps)
        # steps where the focused seat could claim (chi / pon / daiminkan) the
        # pending discard -- computed once per round for the timeline stripes
        self.call_steps = self._call_available_steps()
        self.step = 0
        self.selected = None
        self.token += 1

    def _call_available_steps(self) -> set[int]:
        """Steps of the current round with a call (chi/pon/daiminkan) for us.

        Ron-only windows and own-turn kan/ankan are excluded: own turns are
        already highlighted on the timeline and ron is found in the hand.
        """
        if not self.steps:
            return set()
        try:
            wins = SC.claim_windows(self.steps, self.observer)
        except Exception:                       # pragma: no cover - defensive
            return set()
        out = set()
        for w in wins:
            if str(w.get("kind")) != "claim":
                continue
            legal = (w.get("window") or {}).get("legal") or []
            if any(str(x.get("kind")) in ("chi", "pon", "daiminkan")
                   for x in legal):
                out.add(int(w["step"]))
        return out

    # ------------------------------------------------------------------ #
    # navigation
    # ------------------------------------------------------------------ #
    def goto_step(self, i: int) -> None:
        if not self.steps:
            return
        self._cancel_blunder_search()
        self.step = max(0, min(int(i), len(self.steps) - 1))
        self._render()

    def step_delta(self, d: int) -> None:
        self.goto_step(self.step + int(d))

    def _reviewable_pos(self, start: int, direction: int = 1) -> int | None:
        """Nearest round position with observation points, at/after ``start``.

        Some rounds have none: an abortive draw that ends before the first
        discard (kyuushu kyuuhai) is a tsumo + ryukyoku and no ``dahai``.  The
        game's ``step_offsets`` answer this without a replay, so navigation can
        skip such rounds instead of rendering an empty step list.
        """
        n = len(self.rounds)
        step = 1 if int(direction) >= 0 else -1
        pos = int(start)
        while 0 <= pos < n:
            if self.browser.has_steps(self.game_id, int(self.rounds[pos])):
                return pos
            pos += step
        return None

    def _load_reviewable(self, start: int, direction: int = 1) -> bool:
        """Load the nearest reviewable round; ``False`` if the game has none."""
        pos = self._reviewable_pos(start, direction)
        if pos is None:
            return False
        self.round_pos = int(pos)
        self._load_round()
        return True

    def goto_round(self, d: int = 1) -> None:
        direction = 1 if int(d) >= 0 else -1
        if not self._load_reviewable(self.round_pos + int(d), direction):
            # stay inside the current game (the game arrows are gone): wrap to
            # the first/last reviewable round of this game
            start = 0 if direction > 0 else len(self.rounds) - 1
            if not self._load_reviewable(start, direction):
                self.round_pos = 0
                self._load_round()
        self._render()
        self._kick_analysis()

    def goto_round_pos(self, pos: int) -> None:
        """Load a specific stored round directly (round-dropdown selection)."""
        if not self.rounds:
            return
        pos = max(0, min(int(pos), len(self.rounds) - 1))
        ri = int(self.rounds[pos])
        if not self.browser.has_steps(self.game_id, ri):
            ui.notify("this round has no discard steps", type="info")
            return
        self.round_pos = int(pos)
        self._load_round()
        self._render()
        self._kick_analysis()


    # ------------------------------------------------------------------ #
    # focused-seat performance report (M36)
    # ------------------------------------------------------------------ #
    def _report_cache_key(self) -> tuple:
        return (self.source_key, int(self.observer), bool(self.force_final))

    def _report_payload(self) -> dict:
        key = self._report_cache_key()
        if self._report_state is None or self._report_key != key:
            payload = self._report_states.get(key)
            if payload is None:
                payload = {
                    "records": {}, "status": {}, "analysing": False,
                    "progress": {"done": 0, "total": 0, "current_label": None},
                    "windows": {}, "call_results": {},
                    "pricing_claims": False,
                    "claim_progress": {"done": 0, "total": 0},
                }
                self._report_states[key] = payload
            self._report_key = key
            self._report_state = payload
        return self._report_state

    def _report_ev_key(self, pos: int, ri: int) -> tuple:
        key3 = Store.key(self.source_key, int(ri), self.observer)
        return tuple(key3) + (bool(self.force_final),
                              pos >= len(self.rounds) - 1)

    def _report_score_round(self, payload: dict, pos: int, ri: int,
                            ev_map, snaps) -> None:
        """Derive every lane's round records from one EV map (free lanes)."""
        lane_recs = {
            "discard": SC.round_decision_records(ev_map, snaps,
                                                 round_index=ri),
            "declaration": SC.round_declaration_records(ev_map, snaps,
                                                        round_index=ri),
            "safety": SC.round_safety_records(ev_map, snaps, self.observer,
                                              round_index=ri),
        }
        payload["records"][pos] = lane_recs
        payload["windows"][pos] = SC.claim_windows(snaps, self.observer)
        payload["call_results"].setdefault(pos, {})
        payload["status"][pos] = (
            "ready" if (lane_recs["discard"] or lane_recs["declaration"]
                        or lane_recs["safety"]) else "empty")

    def _report_seed_cached(self, payload: dict) -> None:
        """Score every round whose EV is already cached in ``STORE``."""
        for pos, ri in enumerate(self.rounds):
            if pos in payload["status"]:
                continue
            if not self.browser.has_steps(self.game_id, ri):
                payload["status"][pos] = "skipped"
                continue
            ev_map = STORE.get_ev(self._report_ev_key(pos, ri))
            if ev_map is None:
                payload["status"][pos] = "pending"
                continue
            snaps = self.browser.steps(self.game_id, ri, self.observer)
            self._report_score_round(payload, pos, ri, ev_map, snaps)
        payload["progress"] = {
            "done": sum(1 for v in payload["status"].values()
                        if v in ("ready", "empty", "skipped", "unavailable")),
            "total": len(self.rounds),
            "current_label": None,
        }

    def _report_call_records(self, payload: dict, pos: int, ri: int) -> list:
        windows = payload["windows"].get(pos) or []
        results = payload["call_results"].get(pos) or {}
        if not windows or not results:
            return []
        return SC.round_call_records(windows, results, round_index=ri)

    def _report_state_dict(self) -> dict:
        payload = self._report_payload()
        rows = []
        all_lane = {"discard": [], "declaration": [], "safety": [],
                    "call": []}
        total_windows = 0
        priced_windows = 0
        for pos, ri in enumerate(self.rounds):
            h = round_header(
                self.browser.round_meta(self.game_id, int(ri)),
                self.observer)
            lane_recs = payload["records"].get(pos) or {}
            if not isinstance(lane_recs, dict):
                lane_recs = {"discard": lane_recs}
            discard_recs = lane_recs.get("discard") or []
            decl_recs = lane_recs.get("declaration") or []
            safety_recs = lane_recs.get("safety") or []
            call_recs = self._report_call_records(payload, pos, int(ri))
            windows = payload["windows"].get(pos) or []
            results = payload["call_results"].get(pos) or {}
            priced_this = sum(
                1 for w in windows
                if (w.get("step") in results
                    or str(w.get("step")) in results))
            total_windows += len(windows)
            priced_windows += priced_this
            summaries = {
                "discard": (SC.summarize_records(discard_recs)
                            if discard_recs else {}),
                "declaration": SC.summarize_declaration(decl_recs),
                "safety": SC.summarize_safety(safety_recs),
                "call": SC.summarize_call(call_recs),
            }
            for lane in all_lane:
                all_lane[lane].extend(lane_recs.get(lane) or [])
            all_lane["call"].extend(call_recs)
            objective = "points"
            for rec in list(discard_recs) + list(decl_recs) + list(call_recs):
                obj = (rec.get("objective") if isinstance(rec, dict) else None)
                if obj:
                    objective = str(obj)
                    if objective != "points":
                        break
            has_steps = self.browser.has_steps(self.game_id, int(ri))
            status = payload["status"].get(pos)
            if status is None:
                status = "pending" if has_steps else "skipped"
            if status in ("pending", "computing", "unavailable", "skipped"):
                decl_status = ("pending" if status in ("pending", "computing")
                               else status)
                safety_status = decl_status
                call_status = (status if status in ("skipped", "unavailable")
                               else ("off" if not self.analyse
                                     else ("pricing"
                                           if payload.get("pricing_claims")
                                           and windows else "pending")))
            else:
                decl_status = "ready" if decl_recs else "empty"
                safety_status = "ready" if safety_recs else "empty"
                if not windows:
                    call_status = "empty"
                elif results and priced_this >= len(windows):
                    call_status = "ready"
                elif results:
                    call_status = "partial"
                elif not self.analyse:
                    call_status = "off"
                elif payload.get("pricing_claims"):
                    call_status = "pricing"
                else:
                    call_status = "pending"
            rows.append({
                "round_pos": int(pos), "round_index": int(ri),
                "label": h["label"], "honba": h["honba"],
                "status": status, "summary": summaries["discard"],
                "objective": objective,
                "statuses": {"discard": status,
                             "declaration": decl_status,
                             "safety": safety_status,
                             "call": call_status},
                "summaries": summaries,
            })
        discard_summary = SC.summarize_records(all_lane["discard"])
        lanes = {
            "discard": {"summary": discard_summary},
            "declaration": {"summary": SC.summarize_declaration(
                all_lane["declaration"])},
            "safety": {"summary": SC.summarize_safety(all_lane["safety"])},
            "call": {"summary": SC.summarize_call(all_lane["call"]),
                     "total_windows": int(total_windows),
                     "priced_windows": int(priced_windows),
                     "pending_windows": int(max(0, total_windows
                                                - priced_windows))},
        }
        note = (
            "Flat decision: A decision is flat only when all EV set choices "
            "are within 25 points.")
        pending_discard = any(v in ("pending", "computing")
                              for v in payload["status"].values())
        if pending_discard and not self.analyse:
            note += ("  Analysis is off in this session: only cached rounds "
                     "were scored.")
        lane_notes = {
            "discard": ("Discard lane: 100 = tool-best, 50 = lower-median "
                        "candidate; flat decisions excluded.  Rounds priced "
                        "under the placement objective (last round / treat as "
                        "last round) are scored on E[uma] (1 unit = 1000 "
                        "points) and kept out of the round-point regret "
                        "total."),
            "declaration": ("Declaration lane: dama / riichi / break-tenpai "
                            "branch EV (round points; E[uma] under placement); "
                            "hit = actual action equals the recommended "
                            "decision, the points-optimal decision in points "
                            "rounds."),
            "call": ("Call lane: action EV over pass / chi / pon / daiminkan "
                     "/ ron (discard / ankan / kakan on own turns).  Claim "
                     "windows are priced on demand when this tab is opened; "
                     "analysis off only shows cached prices.  Blunder = "
                     "losing more than 750 round points across distinct EV "
                     "outcomes (0.75 E[uma] in a placement round)."),
            "safety": ("Safety: defence triggers when an opponent riichi; "
                       "p_deal_now = immediate all-opponent rate, safest = "
                       "candidate min; state safety score = 100 × P(no deal-in "
                       "for the rest of the round | opponent tenpai, fold)."),
        }
        return {
            "game_label": self._game_label(),
            "seat_label": self._seat_options().get(
                self.observer, str(self.observer)),
            "observer": int(self.observer),
            "force_final": bool(self.force_final),
            "rounds": rows,
            "overall": discard_summary,
            "lanes": lanes,
            "lane_notes": lane_notes,
            "progress": payload.get("progress") or {},
            "analysing": bool(payload.get("analysing")),
            "pricing_claims": bool(payload.get("pricing_claims")),
            "claim_progress": payload.get("claim_progress") or {},
            "note": note,
        }

    def set_observer(self, obs: int) -> None:
        """Switch the seat you review from, keeping the step you were on."""
        keep = int(self.step)
        self.observer = int(obs) % 4
        self._load_round()
        self.step = max(0, min(keep, max(0, len(self.steps) - 1)))
        self._render()
        self._kick_analysis()

    def next_own(self, d: int = 1) -> None:
        idx = [i for i, f in enumerate(self.facts) if f["is_own_action"]]
        if not idx:
            return
        if d > 0:
            nxt = next((i for i in idx if i > self.step), None)
        else:
            nxt = next((i for i in reversed(idx) if i < self.step), None)
        if nxt is None:
            self.goto_round(1 if d > 0 else -1)
            idx = [i for i, f in enumerate(self.facts) if f["is_own_action"]]
            if idx:
                self.goto_step(idx[0] if d > 0 else idx[-1])
        else:
            self.goto_step(nxt)

    def _emit_report(self) -> None:
        if self.report is not None:
            try:
                self.report.render_state(self._report_state_dict())
            except Exception:                       # pragma: no cover
                pass

    def open_report(self) -> None:
        """Open the focused-seat performance report screen."""
        self._cancel_blunder_search()
        payload = self._report_payload()
        key_sig = self._report_cache_key()
        self._report_seed_cached(payload)
        pending = any(v in ("pending", "computing")
                      for v in payload["status"].values())
        if pending and self.analyse and not payload.get("analysing"):
            self._report_gen += 1
            payload["analysing"] = True
            background_tasks.create(self._report_build_task(
                self._report_gen, key_sig, list(self.rounds)))
        if self.report is not None:
            self.report.render_state(self._report_state_dict())
            self.report.open()

    def _report_goto(self, pos: int) -> None:
        if self.report is not None:
            self.report.close()
        self.goto_round_pos(int(pos))

    async def _report_build_task(self, gen: int, key_sig: tuple,
                                 rounds: list) -> None:
        """Price missing rounds sequentially and update the report per round."""
        payload = self._report_state
        try:
            if payload is None:
                return
            for pos, ri in enumerate(rounds):
                if (gen != self._report_gen
                        or self._report_cache_key() != key_sig
                        or payload is not self._report_state):
                    return
                if payload["status"].get(pos) in (
                        "ready", "empty", "skipped", "unavailable"):
                    continue
                ri = int(ri)
                if not self.browser.has_steps(self.game_id, ri):
                    payload["status"][pos] = "skipped"
                    self._emit_report()
                    continue
                snaps = self.browser.steps(self.game_id, ri, self.observer)
                payload["status"][pos] = "computing"
                h = round_header(
                    self.browser.round_meta(self.game_id, ri), self.observer)
                payload["progress"] = {
                    "done": sum(1 for v in payload["status"].values()
                                if v in ("ready", "empty", "skipped",
                                         "unavailable")),
                    "total": len(rounds),
                    "current_label": h["label"],
                }
                self._emit_report()
                ev_key = self._report_ev_key(pos, ri)
                ev_map = STORE.get_ev(ev_key)
                if ev_map is None:
                    key3 = Store.key(self.source_key, ri, self.observer)
                    actors = B.actor_steps(snaps, self.observer)
                    try:
                        out = await self._ev_shared(
                            key3, actors, bool(self.force_final))
                    except Exception:
                        out = {}
                    if (gen != self._report_gen
                            or self._report_cache_key() != key_sig
                            or payload is not self._report_state):
                        return
                    if not (out and out.get("available")):
                        payload["status"][pos] = "unavailable"
                        self._emit_report()
                        continue
                    ev_map = out.get("ev") or {}
                self._report_score_round(payload, pos, ri, ev_map, snaps)
                payload["progress"]["done"] = sum(
                    1 for v in payload["status"].values()
                    if v in ("ready", "empty", "skipped", "unavailable"))
                self._emit_report()
        except Exception:                           # pragma: no cover
            pass
        finally:
            # clear transient flags on this task's own payload even when the
            # user switched seats mid-run, so a later return to that seat can
            # resume from the already-computed rounds instead of being stuck.
            if payload is not None:
                for k, v in list(payload["status"].items()):
                    if v == "computing":
                        payload["status"][k] = "pending"
                payload["analysing"] = False
                payload["progress"] = {
                    **(payload.get("progress") or {}),
                    "current_label": None,
                }
                if payload is self._report_state:
                    self._emit_report()

    # ------------------------------------------------------------------ #
    # M37 report: on-demand claim pricing for the call tab
    # ------------------------------------------------------------------ #
    def _report_tab(self, key: str) -> None:
        if key == "call":
            self._start_report_claims()

    def _start_report_claims(self) -> None:
        payload = self._report_payload()
        if payload.get("pricing_claims"):
            return
        if not self.analyse:
            self._emit_report()
            return
        self._report_claim_gen += 1
        payload["pricing_claims"] = True
        payload.setdefault("claim_progress", {"done": 0, "total": 0})
        self._emit_report()
        background_tasks.create(self._report_claim_task(
            self._report_claim_gen, self._report_cache_key(),
            list(self.rounds)))

    async def _report_claim_task(self, gen: int, key_sig: tuple,
                                 rounds: list) -> None:
        """Price every claim/kan window of the game (call tab, on demand)."""
        payload = self._report_state
        try:
            if payload is None:
                return
            force = bool(self.force_final)
            obs = int(self.observer)
            src = self.source_key

            def stale():
                return (gen != self._report_claim_gen
                        or self._report_cache_key() != key_sig
                        or payload is not self._report_state)

            total = 0
            for pos, ri in enumerate(rounds):
                if stale():
                    return
                ri = int(ri)
                if not self.browser.has_steps(self.game_id, ri):
                    payload["windows"].setdefault(pos, [])
                    continue
                if pos not in payload["windows"]:
                    try:
                        snaps = self.browser.steps(self.game_id, ri, obs)
                    except Exception:
                        snaps = []
                    payload["windows"][pos] = SC.claim_windows(snaps, obs)
                    payload["call_results"].setdefault(pos, {})
                total += len(payload["windows"].get(pos) or [])
            payload["claim_progress"] = {"done": 0, "total": total}
            self._emit_report()
            done = 0
            for pos, ri in enumerate(rounds):
                if stale():
                    return
                ri = int(ri)
                windows = payload["windows"].get(pos) or []
                if not windows:
                    continue
                key3 = Store.key(src, ri, obs)
                last = self._is_last_round_key(key3)
                results = payload["call_results"].setdefault(pos, {})
                for w in windows:
                    if stale():
                        return
                    step = int(w.get("step"))
                    if step in results:
                        done += 1
                        continue
                    ckey = Store.claim_key(key3, step, force, last)
                    out = (STORE.get_claim(ckey)
                           or self._claim_cache.get(ckey))
                    if out is None:
                        try:
                            out = await self._claim(key3, step, force)
                        except Exception:
                            out = {}
                        if stale():
                            return
                        if out and out.get("available"):
                            STORE.put_claim(ckey, out)
                            self._claim_cache[ckey] = out
                    if out:
                        results[step] = out
                    done += 1
                    payload["claim_progress"] = {"done": done, "total": total}
                    self._emit_report()
        except Exception:                           # pragma: no cover
            pass
        finally:
            if payload is not None:
                payload["pricing_claims"] = False
                if payload is self._report_state:
                    self._emit_report()

    def _blunder_label(self):
        return getattr(self, "blunder_msg", None)

    def _show_blunder_msg(self, text: str, *, auto_hide: float | None = None) -> None:
        """Show the next-blunder message above the button (sticky/searching)."""
        self._blunder_msg_seq += 1
        seq = self._blunder_msg_seq
        timer = self._blunder_msg_timer
        self._blunder_msg_timer = None
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass
        label = self._blunder_label()
        if label is not None:
            try:
                label.set_text(str(text or ""))
            except Exception:
                try:
                    label.text = str(text or "")
                except Exception:
                    pass
            try:
                label.set_visibility(bool(text))
            except Exception:
                try:
                    label.visible = bool(text)
                except Exception:
                    pass
        if text and auto_hide and label is not None:
            def _expire():
                if self._blunder_msg_seq != seq:
                    return
                self._hide_blunder_msg()

            try:
                self._blunder_msg_timer = ui.timer(
                    float(auto_hide), _expire, once=True)
            except Exception:
                self._blunder_msg_timer = None

    def _hide_blunder_msg(self) -> None:
        self._blunder_msg_seq += 1
        timer = self._blunder_msg_timer
        self._blunder_msg_timer = None
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass
        label = self._blunder_label()
        if label is not None:
            try:
                label.set_text("")
            except Exception:
                try:
                    label.text = ""
                except Exception:
                    pass
            try:
                label.set_visibility(False)
            except Exception:
                try:
                    label.visible = False
                except Exception:
                    pass

    def _cancel_blunder_search(self) -> None:
        """Cancel a running next-blunder search and clear its popup."""
        self._blunder_gen += 1
        task = self._blunder_task
        self._blunder_task = None
        active = task is not None and not task.done()
        if task is not None and not task.done():
            try:
                if task is not asyncio.current_task():
                    task.cancel()
            except RuntimeError:
                pass
        label = self._blunder_label()
        had_msg = False
        if label is not None:
            try:
                had_msg = bool(getattr(label, "visible", False)) or bool(
                    str(getattr(label, "text", "") or ""))
            except Exception:
                had_msg = False
        timer = getattr(self, "_blunder_msg_timer", None)
        if active or had_msg or timer is not None:
            self._hide_blunder_msg()
            if getattr(self, "status", None) is not None:
                try:
                    self._set_status(self._status_text(self.key))
                except Exception:
                    pass

    def next_blunder(self) -> None:
        """Jump to the next decision the model flags as a blunder.

        M37 navigation covers three standalone lanes, never summed: the
        M21.3 discard score, the declaration action (dama / riichi / break;
        same EV block, free) and call/kan action EV (priced on demand in the
        claim worker).  Synchronous path: cached EV + cached claim prices in
        the current round.  Otherwise a guarded background task scans the
        remaining steps/rounds, waiting for running EV analysis and pricing
        claim windows as needed.  Any scene change cancels the search.
        """
        if not self.steps:
            return
        self._cancel_blunder_search()
        gen = self._blunder_gen
        ev_map = STORE.get_ev(self.ev_key)
        if ev_map is not None:
            step = self._ev_blunder_step(ev_map, self.steps, self.step)
            if step is not None:
                self.goto_step(step)
                return
        step = self._cached_call_blunder_step(
            self.key, self.steps, self.step, bool(self.force_final))
        if step is not None:
            self.goto_step(step)
            return
        if not self.analyse:
            self._show_blunder_msg(
                "analysis is off or still loading; no EV to score"
                if ev_map is None else "no blunder ahead in this game")
            return
        self._show_blunder_msg("searching next blunder…")
        self._blunder_task = background_tasks.create(
            self._search_blunder_task(
                gen, self.token, self.round_pos, self.step, self.source_key,
                self.observer, bool(self.force_final), list(self.rounds)))

    @staticmethod
    def _ev_blunder_step(ev_map, snaps, after_step: int) -> int | None:
        """First own-step blunder (discard or declaration) after ``after_step``."""
        if not isinstance(ev_map, dict):
            return None
        keys = []
        for k in ev_map:
            try:
                keys.append(int(k))
            except (TypeError, ValueError):
                continue
        for i in sorted(set(keys)):
            if i <= int(after_step) or i < 0 or i >= len(snaps):
                continue
            block = ev_map.get(str(i))
            if not isinstance(block, dict):
                continue
            target = (snaps[i] or {}).get("target_tile")
            res = SC.score_ev_decision(block, target, snap=snaps[i])
            if res.get("available") and res.get("is_blunder"):
                return int(i)
            dres = SC.score_declaration_decision(block, target)
            if dres.get("available") and dres.get("is_blunder"):
                return int(i)
        return None

    def _claim_blunder_from_result(self, out, window) -> bool:
        if not out:
            return False
        rec = SC.score_call_decision(out, window)
        return bool(rec.get("available") and rec.get("is_blunder"))

    def _cached_call_blunder_step(self, key3, snaps, after_step: int,
                                  force: bool) -> int | None:
        """First cached call/kan blunder step after ``after_step`` (sync)."""
        obs = int(key3[2])
        last = self._is_last_round_key(key3)
        for w in SC.claim_windows(snaps, obs):
            try:
                i = int(w.get("step"))
            except (TypeError, ValueError):
                continue
            if i <= int(after_step):
                continue
            ckey = Store.claim_key(key3, i, bool(force), last)
            out = STORE.get_claim(ckey) or self._claim_cache.get(ckey)
            if self._claim_blunder_from_result(out, w.get("window")):
                return i
        return None


    async def _search_blunder_task(self, gen: int, token_start: int,
                                   start_pos: int, start_step: int,
                                   source_key, observer: int, force: bool,
                                   rounds: list) -> None:
        """Background search for the next blunder (discard/declaration/call)."""
        def stale():
            return (gen != self._blunder_gen or token_start != self.token
                    or self.source_key != source_key
                    or self.observer != int(observer)
                    or bool(self.force_final) != bool(force))

        try:
            for pos in range(int(start_pos), len(rounds)):
                if stale():
                    return
                ri = int(rounds[pos])
                if not self.browser.has_steps(self.game_id, ri):
                    continue
                snaps = (self.steps if pos == start_pos
                         else self.browser.steps(self.game_id, ri, observer))
                key3 = Store.key(source_key, ri, observer)
                ev_key = tuple(key3) + (bool(force),
                                        pos >= len(rounds) - 1)
                ev_map = STORE.get_ev(ev_key)
                if ev_map is None and self.analyse:
                    actors = B.actor_steps(snaps, observer)
                    if actors:
                        out = await self._ev_shared(
                            key3, actors, bool(force))
                        if stale():
                            return
                        if out and out.get("available"):
                            ev_map = out.get("ev") or {}
                        else:
                            ev_map = None
                    else:
                        ev_map = {}
                if stale():
                    return
                win_by_step = {
                    int(w["step"]): w
                    for w in SC.claim_windows(snaps, int(observer))
                }
                ev_steps = []
                if isinstance(ev_map, dict):
                    for k in ev_map:
                        try:
                            ev_steps.append(int(k))
                        except (TypeError, ValueError):
                            continue
                low = int(start_step) if pos == start_pos else -1
                last = pos >= len(rounds) - 1
                for i in sorted(set(ev_steps) | set(win_by_step)):
                    if i <= low or i < 0 or i >= len(snaps):
                        continue
                    if stale():
                        return
                    block = (ev_map.get(str(i))
                             if isinstance(ev_map, dict) else None)
                    if isinstance(block, dict):
                        target = (snaps[i] or {}).get("target_tile")
                        res = SC.score_ev_decision(block, target,
                                                   snap=snaps[i])
                        if res.get("available") and res.get("is_blunder"):
                            self._jump_to_blunder(pos, i)
                            return
                        dres = SC.score_declaration_decision(block, target)
                        if dres.get("available") and dres.get("is_blunder"):
                            self._jump_to_blunder(pos, i)
                            return
                    w = win_by_step.get(i)
                    if not w:
                        continue
                    ckey = Store.claim_key(key3, i, bool(force), last)
                    cout = (STORE.get_claim(ckey)
                            or self._claim_cache.get(ckey))
                    if cout is None and self.analyse:
                        try:
                            cout = await self._claim(key3, i, bool(force))
                        except Exception:
                            cout = {}
                        if stale():
                            return
                        if cout and cout.get("available"):
                            STORE.put_claim(ckey, cout)
                            self._claim_cache[ckey] = cout
                    if self._claim_blunder_from_result(cout, w.get("window")):
                        self._jump_to_blunder(pos, i)
                        return
            if not stale():
                self._show_blunder_msg("no blunder ahead in this game",
                                       auto_hide=4.0)
        except asyncio.CancelledError:
            return
        except Exception as exc:                     # pragma: no cover
            if not stale():
                self._show_blunder_msg(f"blunder search failed: {exc}")
        finally:
            try:
                cur = asyncio.current_task()
            except RuntimeError:                     # pragma: no cover
                cur = None
            if self._blunder_task is cur:
                self._blunder_task = None

    def _jump_to_blunder(self, round_pos: int, step_i: int) -> None:
        try:
            cur = asyncio.current_task()
        except RuntimeError:
            cur = None
        if self._blunder_task is cur:
            self._blunder_task = None
        self._hide_blunder_msg()
        if self.round_pos != int(round_pos):
            self.round_pos = int(round_pos)
            self._load_round()
            self.goto_step(int(step_i))
            self._kick_analysis()
        else:
            self.goto_step(int(step_i))

    # ------------------------------------------------------------------ #
    # analysis orchestration (worker processes)
    # ------------------------------------------------------------------ #
    async def _belief(self, key) -> dict:
        hit = STORE.get_belief(key)
        if hit is not None and (not self.reveal or hit.get("reveal")):
            return hit
        fn = functools.partial(B.build_round, self._source(key),
                              key[1], key[2], source_key=self._source_key(key),
                              device=self.device, ev=False,
                              reveal=bool(key[3]) if len(key) > 3
                              else self.reveal)
        fut = executor(1).submit(fn)
        bundle = await asyncio.wrap_future(fut)
        STORE.stats["belief_builds"] += 1
        STORE.put_belief(key, bundle)
        return bundle

    def _is_last_round_key(self, key) -> bool:
        """Whether a cache key's round is the game's last stored round."""
        try:
            return (bool(self.rounds)
                    and int(key[1]) == int(self.rounds[-1]))
        except (TypeError, ValueError, IndexError):
            return False

    async def _ev(self, key, steps, force_final: bool = False) -> dict:
        fn = functools.partial(B.build_ev, self._source(key), key[1],
                              key[2], source_key=self._source_key(key),
                              steps=list(steps), device=self.device,
                              safety=True,
                              force_final=bool(force_final),
                              last_round_in_game=self._is_last_round_key(key))
        fut = executor(1).submit(fn)
        out = await asyncio.wrap_future(fut)
        STORE.stats["ev_builds"] += 1
        return out or {}

    def _put_ev(self, key, ev_map: dict) -> None:
        """Store an EV map without letting background work evict the current round."""
        keep = set()
        try:
            keep.add(self.ev_key)
        except Exception:
            pass
        STORE.put_ev(key, ev_map, keep=keep)

    async def _ev_run(self, evk, key, steps, force_final: bool) -> dict:
        try:
            out = await self._ev(key, steps, force_final)
        except Exception as exc:                  # pragma: no cover - defensive
            return {"available": False, "reason": str(exc)}
        if out and out.get("available"):
            ev_map = out.get("ev") or {}
            self._put_ev(evk, ev_map)
            if self.ev_key == evk and getattr(self, "status", None) is not None:
                try:
                    self._render()
                except Exception:                 # pragma: no cover
                    pass
            return {"available": True, "ev": ev_map}
        return out or {"available": False}

    async def _ev_shared(self, key, steps, force_final: bool = False) -> dict:
        """Join an in-flight (or cached) EV computation for one round."""
        evk = tuple(key) + (bool(force_final), self._is_last_round_key(key))
        hit = STORE.get_ev(evk)
        if hit is not None:
            return {"available": True, "ev": hit}
        task = self._ev_inflight.get(evk)
        if task is None or task.done():
            task = asyncio.create_task(
                self._ev_run(evk, key, list(steps), bool(force_final)))
            self._ev_inflight[evk] = task

            def _clear(t, k=evk):
                if self._ev_inflight.get(k) is t:
                    self._ev_inflight.pop(k, None)

            task.add_done_callback(_clear)
        try:
            return await asyncio.shield(task)
        finally:
            if self._ev_inflight.get(evk) is task and task.done():
                self._ev_inflight.pop(evk, None)

    def _claim_pool_submit(self, fn):
        ex = claim_executor(1)
        # small-machine fallback: share the main analysis pool
        return ex.submit(fn) if ex is not None else executor(1).submit(fn)

    async def _claim(self, key, step: int, force_final: bool) -> dict:
        fn = functools.partial(
            B.build_claim, self._source(key), key[1], key[2],
            int(step), source_key=self._source_key(key), device=self.device,
            force_final=bool(force_final), allow_kuikae=True,
            last_round_in_game=self._is_last_round_key(key))
        fut = self._claim_pool_submit(fn)
        out = await asyncio.wrap_future(fut)
        STORE.stats["claim_builds"] += 1
        return out or {}

    async def _claim_task(self, key, step: int, force_final: bool,
                          token: int) -> None:
        ckey = Store.claim_key(key, step, force_final,
                               self._is_last_round_key(key))
        refresh = False
        try:
            out = await self._claim(key, step, force_final)
            if out.get("available"):
                STORE.put_claim(ckey, out)
            refresh = (token == self.token and int(step) == int(self.step))
        except Exception as exc:                  # pragma: no cover - defensive
            if token == self.token:
                self._set_status(f"claim pricing failed: {exc}")
        finally:
            if self._claim_inflight == ckey:
                self._claim_inflight = None
        if refresh:
            self._render()

    def request_claim(self) -> None:
        """Price the current claim/kan window now (button / auto debounce)."""
        if not self.steps:
            return
        key = self.key
        step = int(self.step)
        force = bool(self.force_final)
        ckey = Store.claim_key(key, step, force,
                               self._is_last_round_key(key))
        if STORE.get_claim(ckey) is not None:
            self._render()
            return
        if self._claim_inflight == ckey:
            return
        if not STORE.get_belief(Store.belief_key(key, self.reveal)):
            ui.notify("beliefs are still loading; try again in a moment",
                      type="info")
            return
        self._claim_inflight = ckey
        self._claim_sched = (tuple(key), step)
        background_tasks.create(self._claim_task(key, step, force, self.token))
        self._render()

    def _maybe_auto_claim(self, ev_state: str = "ready") -> None:
        """Schedule a debounced claim price for the current step."""
        if not self.steps:
            return
        key = self.key
        step = int(self.step)
        sched = (tuple(key), step)
        if self._claim_sched == sched:
            return
        if STORE.get_belief(Store.belief_key(key, self.reveal)) is None:
            return
        row = self._bundle_step(Store.belief_key(key, self.reveal)) or {}
        summary = row.get("claim") or row.get("kan") or {}
        if not summary.get("priceable"):
            return
        if ev_state != "ready" and row.get("kan"):
            # the own-step EV lane is still computing the discard baseline;
            # wait for it instead of duplicating the DP in the claim worker
            return
        ckey = Store.claim_key(key, step, bool(self.force_final),
                               self._is_last_round_key(key))
        if STORE.get_claim(ckey) is not None:
            return
        self._claim_sched = sched
        self._claim_wait += 1
        token_wait, token = self._claim_wait, self.token
        background_tasks.create(self._auto_claim(
            token_wait, token, key, step, bool(self.force_final)))

    async def _auto_claim(self, token_wait: int, token: int, key,
                          step: int, force_final: bool) -> None:
        await asyncio.sleep(0.45)
        if (token_wait != self._claim_wait or token != self.token
                or int(step) != int(self.step)
                or self._claim_sched != (tuple(key), int(step))):
            return
        self._claim_sched = None
        self.request_claim()

    async def _analysis(self, key, token: int) -> None:
        """Belief stage first (fast), then the EV stage for the actor steps."""
        bkey = Store.belief_key(key, self.reveal)
        # capture the what-if setting: a toggle while this task runs must not
        # store an EV computed under the old flag in the new cache slot
        evk = tuple(key) + (bool(self.force_final),
                            self._is_last_round_key(key))
        force = bool(self.force_final)
        try:
            bundle = await self._belief(bkey)
        except Exception as exc:                      # pragma: no cover
            self._set_status(f"analysis failed: {exc}")
            return
        if token != self.token:
            return
        if not (bundle and bundle.get("available")):
            self._set_status(bundle.get("reason", "analysis unavailable"))
            return
        # a reveal-on request must never be satisfied by a cached no-reveal
        # bundle (defensive: old caches / a race with the switch)
        if self.reveal and not bundle.get("reveal"):
            STORE.belief.pop(bkey, None)
            bundle = await self._belief(bkey)
            if token != self.token:
                return
        self._render()
        actors = [s["i"] for s in bundle["steps"]
                  if s["facts"]["is_own_action"]]
        if not actors or STORE.get_ev(evk):
            return
        out = await self._ev_shared(key, actors, force)
        if token != self.token:
            return
        if not (out and out.get("available")):
            if getattr(self, "status", None) is not None:
                self._set_status(out.get("reason") or
                                 "decision analysis unavailable")
            return
        self._render()
        background_tasks.create(self._prefetch())

    async def _prefetch(self) -> None:
        """Warm the next round so a round switch is usually instant.

        The prefetch uses the *current* truth setting and the dedicated belief
        key: a prefetched no-reveal bundle can never be served after the truth
        switch is turned on.  A short yield lets an urgent navigation win
        before the (potentially long) EV stage is submitted.
        """
        await asyncio.sleep(0.25)
        pos = self._reviewable_pos(self.round_pos + 1, 1)
        if pos is None:
            return
        key = Store.key(self.source_key, int(self.rounds[pos]), self.observer)
        force = bool(self.force_final)
        last_in = (pos >= len(self.rounds) - 1)
        evk = tuple(key) + (force, last_in)
        bkey = Store.belief_key(key, self.reveal)
        if bkey in STORE.belief and evk in STORE.ev:
            return
        urgent = self._urgent
        try:
            if urgent != self._urgent:
                return
            fn = functools.partial(B.build_round, self._source(key),
                                  key[1], key[2],
                                  source_key=self._source_key(key),
                                  device=self.device, ev=False,
                                  reveal=self.reveal,
                                  force_final=force)
            fut = executor(1).submit(fn)
            bundle = await asyncio.wrap_future(fut)
            if not (bundle and bundle.get("available")):
                return
            STORE.put_belief(bkey, bundle)
            if (bkey == self.belief_key
                    and getattr(self, "status", None) is not None):
                try:
                    self._render()
                except Exception:                     # pragma: no cover
                    pass
            actors = [s["i"] for s in bundle["steps"]
                      if s["facts"]["is_own_action"]]
            if actors and evk not in STORE.ev and urgent == self._urgent:
                await self._ev_shared(key, actors, force)
        except Exception:                             # pragma: no cover
            pass

    def _kick_analysis(self) -> None:
        self._urgent += 1
        if not self.analyse or not self.steps:
            return
        background_tasks.create(self._analysis(self.key, self.token))


    # ------------------------------------------------------------------ #
    # rendering
    # ------------------------------------------------------------------ #
    def _bundle_step(self, key) -> dict | None:
        bundle = STORE.get_belief(key)
        if not bundle or not bundle.get("available"):
            return None
        rows = bundle.get("steps") or []
        return rows[self.step] if 0 <= self.step < len(rows) else None

    def _ev_step(self, key) -> dict | None:
        ev = STORE.get_ev(self.ev_key) or {}
        return ev.get(str(self.step))

    def _set_status(self, text: str) -> None:
        self.status.set_text(text)
        self.status_ms.set_text(
            f"{self.facts_ms:.0f} ms facts  ·  {self.render_ms:.1f} ms render")
        show = bool(self.show_details)
        self.status.set_visibility(show)
        self.status_ms.set_visibility(show)

    def _status_text(self, key) -> str:
        bkey = Store.belief_key(key, self.reveal)
        bundle = STORE.get_belief(bkey)
        bits = []
        if bundle and bundle.get("available"):
            tim = (bundle.get("meta") or {}).get("timings") or {}
            bits.append(f"belief {tim.get('total_s', 0):.2f} s")
            bits.append(f"{bundle['meta'].get('n_steps')} steps")
        else:
            bits.append("analysing beliefs…")
        if STORE.get_ev(self.ev_key):
            bits.append(f"{len(STORE.get_ev(self.ev_key))} EV decisions")
        else:
            bits.append("analysing decisions…")
        res = STORE.get_claim(self.claim_key(self.step))
        if res:
            tim = res.get("timings") or {}
            bits.append(f"claim {tim.get('total_s', 0):.2f} s")
        elif self._claim_inflight is not None:
            bits.append("pricing claim…")
        bits.append(f"claim cache {len(STORE.claims)}/{STORE.claim_limit}")
        if self.force_final:
            bits.append("placement: forced final round")
        stats = STORE.report()
        bits.append(f"cache {len(STORE.belief)}/{STORE.limit}")
        bits.append(f"{self.device}")
        bits.append(Path(B.EV_MODEL).stem)
        return "  ·  ".join(bits)

    def _unseen34(self) -> list:
        from belief.prior import public_view

        cache = getattr(self, "_unseen_cache", None)
        if cache is None or getattr(self, "_unseen_token", None) != self.token:
            cache = self._unseen_cache = {}
            self._unseen_token = self.token
        i = self.step
        if not (0 <= i < len(self.steps)):
            return [0] * 34
        if i not in cache:
            cache[i] = [int(v) for v in
                        public_view(self.steps[i], self.observer)["r34"]]
        return cache[i]

    def _next_own_step(self) -> int | None:
        """Index of the first step at which ``observer`` discards, if any.

        Used by the panel to say "no decision yet -- first at step 7" instead
        of going blank right after a seat switch.
        """
        cur = self.facts[self.step] if 0 <= self.step < len(self.facts) else {}
        if cur.get("is_own_action"):
            return None
        for i, f in enumerate(self.facts):
            if f.get("is_own_action") and i > self.step:
                return int(i)
        return None

    def _render(self) -> None:
        t_render = time.time()
        if not self.facts:
            self._render_empty()
            self.render_ms = (time.time() - t_render) * 1000.0
            return
        key = self.key
        bkey = Store.belief_key(key, self.reveal)
        step_b = self._bundle_step(bkey)
        danger = (step_b or {}).get("danger") or {}
        bundle = STORE.get_belief(bkey)
        reveal_step = None
        if self.reveal and bundle and bundle.get("reveal"):
            rows = bundle["reveal"].get("steps") or []
            if 0 <= self.step < len(rows):
                reveal_step = rows[self.step]
        facts = self.facts[self.step]
        is_current = bool(facts.get("is_own_action"))

        def _fold(t):
            return int(t) if int(t) < 34 else {34: 4, 35: 13, 36: 22}[int(t)]

        actual = None
        actual_tile = None
        actual_tsumogiri = False
        if is_current:
            t = self.steps[self.step].get("target_tile")
            if t is not None and int(t) >= 0:
                actual, actual_tile = _fold(t), int(t)
                actual_tsumogiri = bool(
                    self.steps[self.step].get("target_tsumogiri"))

        # the hero panel is never empty: when it is not our discard it keeps
        # showing our most recent decision (clearly labelled as such)
        ev_all = STORE.get_ev(self.ev_key) or {}
        panel_step, panel_ev, panel_actual = self.step, self._ev_step(key), actual
        panel_actual_tile = actual_tile
        if not is_current:
            prev = [i for i, f in enumerate(self.facts)
                    if f["is_own_action"] and i <= self.step]
            if prev:
                j = prev[-1]
                cand = ev_all.get(str(j))
                if cand:
                    panel_step, panel_ev = j, cand
                    t = self.steps[j].get("target_tile")
                    if t is not None and int(t) >= 0:
                        panel_actual, panel_actual_tile = _fold(t), int(t)
        names = ((self.game_info or {}).get("names")
                 if self.show_names else None)
        tiers = (SC.ev_tile_tiers(self._ev_step(key)) if is_current else None)
        self.board.render(facts, self.header, reveal=reveal_step, names=names,
                          tiers=tiers,
                          actual_tile=(actual_tile if is_current else None),
                          actual_tsumogiri=actual_tsumogiri)
        belief = dict((step_b or {}).get("belief") or {})
        belief["unseen34"] = self._unseen34()
        ev_state = "ready" if panel_ev else "pending"
        ckey = self.claim_key(self.step)
        claim_result = STORE.get_claim(ckey)
        claim_state = ("ready" if claim_result is not None else
                       ("pending" if self._claim_inflight == ckey
                        else "idle"))
        claim_block = {
            "summary": (step_b or {}).get("claim"),
            "kan": (step_b or {}).get("kan"),
            "result": claim_result,
            "state": claim_state,
            "ev_state": ev_state,
            "auto": True,
        }
        self.panel.render({
            "facts": facts, "header": self.header, "ev": panel_ev,
            "danger": danger,
            "concepts": (step_b or {}).get("concepts") or {},
            "belief": belief,
            "actual": panel_actual if self.show_actual else None,
            "actual_tile": (panel_actual_tile if self.show_actual else None),
            "show_actual": self.show_actual,
            "show_details": self.show_details,
            "selected": self.selected,
            "is_current": is_current,
            "step": self.step,
            "panel_step": panel_step,
            "observer": self.observer,
            "next_own_step": self._next_own_step(),
            "store_rev": STORE.revision,
            "ev_state": ev_state,
            "claim": claim_block,
            "status": ("" if is_current else
                       "not your discard — showing the model's read"),
        })
        self._render_controls()
        self._render_timeline()
        self.render_ms = (time.time() - t_render) * 1000.0
        self._set_status(self._status_text(key))
        self._maybe_auto_claim(ev_state)

    def _render_empty(self) -> None:
        """Render a round with no observation points (defensive fallback).

        Normal navigation skips these rounds (``_reviewable_pos``); this path
        exists so a direct ``--round`` or an unusual log can never index an
        empty step list.  The board/panel keep their last state; the controls
        and timeline are reset for the round.
        """
        self._render_controls()
        if getattr(self, "_tl_token", None) != self.token:
            self.tl_box.clear()
            self.tl_bars = []
            self._tl_token = self.token
        self._tl_current = self.step
        self._set_status("this round has no discard steps (abortive draw)")


    # ------------------------------------------------------------------ #
    # page layout
    # ------------------------------------------------------------------ #
    #: the board wrapper's own style; ``Board.fit_style`` adds the natural size
    BOARD_FIT_STYLE = ("width:max-content;display:flex;"
                       "justify-content:center")

    def _on_select(self, key) -> None:
        # M19: rows are (physical tile, action) keys ("13:dama"), so two rows
        # for the same tile remain distinguishable.
        self.selected = key
        self._render()

    def _round_label(self) -> str:
        h = self.header
        return (f"{h['label']} · {h['honba']} honba   "
                f"({self.round_pos + 1}/{len(self.rounds)})")

    def _round_summary_info(self, round_index: int):
        """Cached (end_label, deltas) for one round; ``None`` if unavailable."""
        ri = int(round_index)
        key = (self.game_id, ri)
        if key in self._round_summary_cache:
            return self._round_summary_cache[key]
        info = None
        try:
            s = self.browser.round_summary(self.game_id, ri)
            label = str(s.get("end_label") or "")
            deltas = tuple(int(x) for x in (s.get("deltas") or ()))
            if label and label != "?":
                info = (label, deltas)
        except Exception:
            info = None
        self._round_summary_cache[key] = info
        return info

    def _round_ends_text(self, round_index: int) -> str:
        info = self._round_summary_info(round_index)
        if not info:
            return ""
        _label, deltas = info
        o = int(self.observer)
        if not 0 <= o < len(deltas):
            return ""
        return f"ends: you {deltas[o]:+,}"

    def _game_label(self) -> str:
        g = self.game_info or {}
        bits = [str(g.get("label") or "game")]
        if g.get("game_mode"):
            bits.append(str(g["game_mode"]))
        bits.append("aka" if g.get("aka") else "no aka")
        n_rounds = int(g.get("n_rounds") or 0)
        n_imported = int(g.get("n_rounds_imported") or n_rounds)
        if n_rounds != n_imported:
            bits.append(f"{n_rounds}/{n_imported} rounds imported")
        return (" · ".join(bits)
                + f"   ({self.game_pos + 1:,}/{self.browser.n_games:,})")

    def _game_warnings(self) -> list:
        """Per-round import notes of the current game (shown as a tooltip)."""
        g = self.game_info or {}
        return [str(w) for w in (g.get("warnings") or [])]

    def build(self) -> None:
        if not self._load_reviewable(self.round_pos, 1):
            self.round_pos = max(0, min(int(self.round_pos),
                                       len(self.rounds) - 1))
            self._load_round()
        if self.initial_step and self.steps:
            self.step = max(0, min(self.initial_step, len(self.steps) - 1))
        ui.add_head_html(FIT_SCRIPT)
        ui.query("body").classes("bg-grey-10")
        # view settings: created *outside* the header so its (hidden) dialog
        # element can never contribute to the header height / page offset
        self.settings_dialog = ui.dialog()
        with self.settings_dialog, ui.card().classes(
                "bg-grey-9 text-grey-1 w-[320px] gap-2"):
            ui.label("view settings").classes(
                "text-[11px] tracking-widest text-grey-4 font-semibold")
            self.reveal_switch = ui.switch(
                "reveal all hands", value=self.reveal,
                on_change=self._toggle_reveal).props("dense").tooltip(
                "show every player's true concealed hand")
            self.final_switch = ui.switch(
                "treat this round as the last round", value=self.force_final,
                on_change=self._toggle_force_final).props("dense").tooltip(
                "price every discard (and the riichi/dama decision) with the "
                "final-round placement tables: E[uma] / P(rank) orders the "
                "candidates instead of round EV")
            ui.label(
                "The scheduled final round (South-4 for a hanchan) always "
                "uses expected placement; the review also activates it on the "
                "actual last round of an early-ended game (labelled "
                "review-only).  Use the switch for any other round when a "
                "player is close to busting: E[uma] then orders every discard "
                "and the riichi/dama decision, while the EV column stays "
                "round points.").classes(
                "text-[10px] text-grey-6 leading-snug")
            self.details_switch = ui.switch(
                "show technical details", value=self.show_details,
                on_change=self._toggle_details).props("dense").tooltip(
                "show the selected-tile tile-logic / deal-now / value / "
                "support provenance lines, the thin-support markers (question "
                "marks and the thin tag), the claim/kan EV detail lines and "
                "the opponents safety formula footnote (default off keeps the "
                "review readable)").mark(
                    "details-switch")
            self.names_switch = ui.switch(
                "show player names", value=self.show_names,
                on_change=self._toggle_names).props("dense").tooltip(
                "show the log's player names before the seat wind on the "
                "board (e.g. Player 1 · East · toimen · 18,800)").mark(
                    "names-switch")
            self.tiles_select = ui.select(
                {"color": "traditional (colour)",
                 "ja": "traditional (monochrome)",
                 "en": "with number / letter hints"},
                value=self.tile_style, label="tile artwork",
                on_change=self._toggle_tiles).props(
                    "dense dark options-dense").classes("w-full").tooltip(
                "the traditional tiles in colour (the default), the same "
                "tiles in monochrome ink, or the set that adds arabic "
                "numerals and latin honour letters for players who do not "
                "read the tiles yet").mark("tiles-select")
        self.report = PerformanceReport(
            on_goto=self._report_goto, on_tab=self._report_tab)
        with ui.header().classes("items-center justify-between bg-grey-10 "
                                 "py-1 px-3 gap-2 flex-wrap shadow-none"):
            with ui.row().classes("items-center gap-2 grow flex-wrap"):
                ui.label("Pythia").classes(
                    "text-sm font-semibold tracking-wide text-grey-2")
                self.game_label = ui.label("").classes(
                    "text-[11px] text-grey-4")
                # per-round import notes ("round 3 skipped: ...") live here;
                # created explicitly so we keep a handle to update both
                self.game_tip = ui.tooltip("").props(
                    f"target=#{self.game_label.html_id}")
                # M36: the round field moved next to the log name and is a
                # clickable all-rounds dropdown; the game arrows are gone.
                with ui.button("").props(
                        "flat dense no-caps").classes(
                    "text-sm font-medium text-grey-2").mark(
                        "round-label") as self.round_label:
                    self.round_menu = ui.menu().props("dark")
                ui.button(icon="chevron_left",
                          on_click=lambda: self.goto_round(-1)).props(
                    "flat dense").tooltip("previous round").mark("prev-round")
                ui.button(icon="chevron_right",
                          on_click=lambda: self.goto_round(1)).props(
                    "flat dense").tooltip("next round").mark("next-round")
                self.seat_select = ui.select(
                    self._seat_options(), value=self.observer,
                    label="seat",
                    on_change=lambda e: self.set_observer(
                        int(e.value))).props(
                    "dense dark options-dense").classes("w-36").mark(
                        "seat-select")
            # top-right: report, home, settings
            with ui.row().classes("items-center gap-1 ml-auto"):
                ui.button(icon="assessment",
                          on_click=self.open_report).props(
                    "flat dense round").classes("text-grey-3").tooltip(
                    "performance report (seat in focus)").mark("report")
                ui.button(icon="home",
                          on_click=lambda: ui.navigate.to("/")).props(
                    "flat dense round").classes("text-grey-3").tooltip(
                    "back to the import page").mark("home")
                ui.button(icon="settings",
                          on_click=self.settings_dialog.open).props(
                    "flat dense round").classes("text-grey-3").tooltip(
                    "view settings").mark("settings")
                quit_button()


        with ui.row().classes("w-full items-start gap-3 px-2 pb-2 "
                              "flex-nowrap").style(
                "height:calc(100dvh - var(--header-h, 88px));"
                "max-height:calc(100dvh - var(--header-h, 88px))"):
            # the left column is a fixed-height stack: the board has a constant
            # size (fixed seat heights + pre-allocated rivers) and the
            # controls/timeline keep their own height, so the navigation never
            # moves.  The board is scaled to the space that is actually left
            # (see the fit script) so a 1600x900 window still shows everything.
            with ui.column().classes("gap-1 grow").style(
                    "min-width:0;height:100%;flex-wrap:nowrap;"
                    "justify-content:center;overflow:hidden"):
                with ui.column().classes("gap-0 grow").style(
                        "min-height:0;flex:1 1 auto;overflow:hidden;"
                        "align-items:center;justify-content:center;"
                        "width:100%"):
                    self.board_fit = ui.element("div").classes(
                        "board-fit").style(self.BOARD_FIT_STYLE)
                    with self.board_fit:
                        self.board = Board(style=self.tile_style)
                    self.board_fit.style(self.board.fit_style())
                with ui.row().classes("items-center gap-2 flex-nowrap w-full "
                                      "px-1").style(
                        "height:36px;flex:0 0 36px;min-height:36px"):
                    self.step_label = ui.label("").classes(
                        "text-[11px] text-grey-4 w-24").mark("step-label")
                    ui.button(icon="fast_rewind",
                              on_click=lambda: self.goto_step(0)).props(
                        "flat dense").tooltip("first step")
                    ui.button(icon="chevron_left",
                              on_click=lambda: self.step_delta(-1)).props(
                        "flat dense").tooltip("previous step (left arrow)")
                    ui.button(icon="chevron_right",
                              on_click=lambda: self.step_delta(1)).props(
                        "flat dense").tooltip("next step (right arrow)").mark(
                        "next-step")
                    ui.button(icon="fast_forward",
                              on_click=lambda: self.goto_step(
                                  len(self.steps) - 1)).props(
                        "flat dense").tooltip("last step")
                    ui.button("your discards", icon="pan_tool_alt",
                              on_click=lambda: self.next_own(1)).props(
                        "flat dense").tooltip("next own discard (space)")
                    with ui.element("div").classes(
                            "relative inline-flex items-center").style(
                            "height:36px"):
                        self.blunder_msg = ui.label("").classes(
                            "text-[11px] text-amber-200 px-2 py-0.5 "
                            "rounded-md").style(
                            "position:absolute; left:50%;"
                            " bottom:calc(100% + 4px);"
                            " transform:translateX(-50%);"
                            " white-space:nowrap;"
                            " max-width:min(80vw, 420px);"
                            " overflow:hidden; text-overflow:ellipsis;"
                            " background:rgba(24,24,27,0.96);"
                            " border:1px solid rgba(251,191,36,0.65);"
                            " z-index:60; pointer-events:none;")
                        self.blunder_msg.mark("blunder-msg")
                        self.blunder_msg.set_visibility(False)
                        ui.button("next blunder", icon="bolt",
                                  on_click=self.next_blunder).props(
                            "flat dense").tooltip(
                                "next blunder: discard / declaration / call (m)"
                            ).mark("next-blunder")
                self.tl_box = ui.row().classes(
                    "items-end gap-[2px] flex-nowrap w-full px-1"
                    ).style("height:52px;flex:0 0 52px;min-height:52px;"
                            "overflow-x:auto;overflow-y:hidden")
            with ui.column().classes("gap-1").style(
                    "flex:0 1 42%;min-width:380px;max-width:620px;"
                    "height:100%;overflow:auto"):
                self.panel = DecisionPanel(style=self.tile_style,
                                           on_select=self._on_select,
                                           on_goto_step=self.goto_step,
                                           on_claim=self.request_claim)
                ui.separator()
                self.status = ui.label("").classes("text-[10px] text-grey-6")
                self.status_ms = ui.label("").classes(
                    "text-[10px] text-grey-6")
        ui.keyboard(on_key=self._on_key)
        self._render()
        self._kick_analysis()

    # ------------------------------------------------------------------ #
    def _toggle_reveal(self, e) -> None:
        self._cancel_blunder_search()
        self.reveal = bool(e.value)
        # the belief cache is keyed by (round, observer, reveal), so switching
        # the hands only selects the other variant: no global cache clear, and
        # the hands stay open across round changes once the switch is on.
        self._render()
        self._kick_analysis()

    def _toggle_force_final(self, e) -> None:
        """M10.5 what-if: price this round as if it were the final one."""
        self._cancel_blunder_search()
        self.force_final = bool(e.value)
        # the EV cache is keyed by (round, observer, force_final); the belief
        # bundle is unaffected, so toggling only recomputes the decision EV
        self._claim_sched = None
        self._render()
        self._kick_analysis()

    def _toggle_details(self, e) -> None:
        """M36: show/hide the technical provenance lines in the panel."""
        self.show_details = bool(e.value)
        self._render()

    def _toggle_names(self, e) -> None:
        """Show/hide the log's player names in the board seat titles."""
        self.show_names = bool(e.value)
        self._render()

    def _toggle_tiles(self, e) -> None:
        """Switch the tile artwork set on the board and in the panel."""
        style = str(e.value or DEFAULT_STYLE)
        if style == self.tile_style:
            return
        self.tile_style = style
        self.board.set_style(style)
        self.panel.set_style(style)
        self.board_fit.style(replace=self.BOARD_FIT_STYLE + ";"
                             + self.board.fit_style())
        self._render()

    def _sync_round_menu(self) -> None:
        """Rebuild the round dropdown when the round/game/seat changes."""
        menu = getattr(self, "round_menu", None)
        if menu is None:
            return
        sig = (self.token, self.game_id, int(self.observer),
               tuple(self.rounds))
        if sig == self._round_menu_sig:
            return
        self._round_menu_sig = sig
        menu.clear()
        with menu:
            for pos, ri in enumerate(self.rounds):
                h = round_header(
                    self.browser.round_meta(self.game_id, int(ri)),
                    self.observer)
                text = f"{h['label']} · {h['honba']} honba"
                ends = self._round_ends_text(int(ri))
                if ends:
                    text += f" · {ends}"
                has_steps = self.browser.has_steps(self.game_id, int(ri))
                if not has_steps:
                    text += "  (no discard steps)"
                item = ui.menu_item(
                    text,
                    on_click=(None if not has_steps
                              else lambda p=pos: self.goto_round_pos(p)))
                item.mark(f"round-item-{int(pos)}")
                if pos == self.round_pos:
                    item.classes("text-amber-300 font-semibold")

    def _seat_options(self) -> dict:
        """Seat selector labels: the absolute seat and its wind this round.

        The old labels ("you = East") were a fixed wind guess that contradicted
        the board as soon as you switched seats.
        """
        oya = int((self.meta or {}).get("oya", 0))
        return {s: f"seat {s} · {_WINDS[(s - oya) % 4]}" for s in range(4)}

    def _render_controls(self) -> None:
        self.game_label.set_text(self._game_label())
        warn = self._game_warnings()
        self.game_tip.set_text("\n".join(warn))
        self.game_tip.set_visibility(bool(warn))
        label = self._round_label()
        ends = self._round_ends_text(self.round_index) if self.rounds else ""
        if ends:
            label += f"   ·   {ends}"
        self.round_label.set_text(label)
        self._sync_round_menu()
        n_steps = self.n_steps
        self.step_label.set_text(f"step {self.step + 1}/{n_steps}"
                                 if n_steps else "step 0/0")
        if getattr(self, "seat_select", None) is not None:
            opts = self._seat_options()
            if opts != getattr(self, "_seat_opts", None):
                self.seat_select.options = opts
                # NiceGUI caches the rendered options: without update() the
                # dropdown keeps the labels of the first round it saw
                self.seat_select.update()
                self._seat_opts = opts

    #: timeline geometry: big enough to hit with the mouse (the old 7x9 px
    #: bars were not), and it lives in its own fixed-height row
    TL_W = 12
    TL_H = 18
    TL_H_OWN = 30

    def _tl_style(self, i: int) -> str:
        """Inline style for timeline bar ``i`` (colour by actor, height by own)."""
        f = self.facts[i]
        own = bool(f.get("is_own_action"))
        riichi = bool(any(f.get("riichi_accepted") or [])
                      or any(f.get("riichi_declared") or []))
        colour = "#3b82f6" if own else ("#ef4444" if riichi else "#4b5563")
        current = i == self.step
        if current:
            colour = "#f59e0b"
        h = self.TL_H_OWN if own else self.TL_H
        ring = ";outline:2px solid #fde68a;outline-offset:1px" if current else ""
        stripes = ""
        if i in getattr(self, "call_steps", ()):
            # diagonal stripes: a chi / pon / daiminkan was available here
            stripes = (";background-image:repeating-linear-gradient(135deg,"
                       "rgba(255,255,255,0.55) 0px,"
                       "rgba(255,255,255,0.55) 3px,"
                       "rgba(255,255,255,0) 3px,"
                       "rgba(255,255,255,0) 6px)")
        return (f"width:{self.TL_W}px;height:{h}px;border-radius:2px;"
                f"cursor:pointer;background-color:{colour}{stripes}{ring}")

    def _tl_tip(self, i: int) -> str:
        """Public-only tooltip: who discards at this step, plus its flags."""
        f = self.facts[i]
        bits = [f"step {i + 1}"]
        actor = f.get("to_discard")
        if f.get("is_own_action"):
            bits.append("your discard")
        elif actor is not None:
            bits.append(f"{REL_NAMES[(int(actor) - self.observer) % 4]} "
                        "discard")
        if i in getattr(self, "call_steps", ()):
            bits.append("call available")
        # the flag lists are *absolute*; the label is relative
        declared = [z for z in range(3)
                    if (f.get("riichi_declared") or [])[(self.observer + z + 1) % 4]]
        accepted = [z for z in range(3)
                    if (f.get("riichi_accepted") or [])[(self.observer + z + 1) % 4]]
        if declared or accepted:
            who = ", ".join(REL_NAMES[z + 1]
                            for z in sorted(set(declared + accepted)))
            bits.append(f"riichi {who}")
        if f.get("calls"):
            bits.append(f"{f['calls']} call" + ("s" if f["calls"] > 1 else ""))
        return " · ".join(bits)

    def _render_timeline(self) -> None:
        if getattr(self, "_tl_token", None) != self.token:
            self.tl_box.clear()
            self.tl_bars = []
            with self.tl_box:
                for i, _f in enumerate(self.facts):
                    bar = ui.element("div").style(self._tl_style(i))
                    bar.on("click", lambda e, i=i: self.goto_step(i))
                    bar.tooltip(self._tl_tip(i))
                    self.tl_bars.append(bar)
            self._tl_token = self.token
            self._tl_current = self.step
            self._tl_sty = [self._tl_style(i) for i in range(len(self.tl_bars))]
            return
        # a step change only touches the two bars that changed role, so
        # clicking through a round stays at a few property updates
        for i in {self.step, getattr(self, "_tl_current", self.step)}:
            if not (0 <= i < len(self.tl_bars)):
                continue
            style = self._tl_style(i)
            if getattr(self, "_tl_sty", [None] * len(self.tl_bars))[i] != style:
                self.tl_bars[i].style(replace=style)
                self._tl_sty[i] = style
        self._tl_current = self.step


    def _on_key(self, e) -> None:
        try:
            if not e.action.keydown:
                return
        except Exception:                             # pragma: no cover
            pass
        name = str(getattr(e.key, "name", "") or "")
        shift = bool(getattr(getattr(e, "modifiers", None), "shift", False))
        if name in ("ArrowRight", "Right"):
            self.step_delta(1)
        elif name in ("ArrowLeft", "Left"):
            self.step_delta(-1)
        elif name in ("ArrowDown", "Down", "]"):
            self.goto_round(1)
        elif name in ("ArrowUp", "Up", "["):
            self.goto_round(-1)
        elif name in (" ", "Space", "Spacebar"):
            self.next_own(-1 if shift else 1)
        elif name in ("m", "M"):
            self.next_blunder()
        elif name in ("r", "R"):
            self._cancel_blunder_search()
            self.reveal = not self.reveal
            self.reveal_switch.value = self.reveal
            self._render()          # the belief key now selects the other variant
            self._kick_analysis()


def review_page(token: str, **kwargs) -> None:
    """``@ui.page('/review/{token}')`` body: build one reviewer session."""
    source = SOURCES.get(str(token))
    if source is None:
        _expired_page()
        return
    ReviewSession(browser=browser_for(source), **kwargs).build()


def _expired_page() -> None:
    """A friendly dead end when a token is not (or no longer) registered."""
    with ui.column().classes("w-full h-dvh items-center justify-center gap-3"):
        ui.label("This review session has expired").classes(
            "text-lg font-semibold text-grey-2")
        ui.label(
            "Imported logs are kept in memory for the lifetime of the server "
            "process.  Import the log again to start a new review.").classes(
            "text-sm text-grey-4 text-center max-w-md")
        ui.button("import a log", icon="upload_file",
                  on_click=lambda: ui.navigate.to("/")).props("unelevated")
