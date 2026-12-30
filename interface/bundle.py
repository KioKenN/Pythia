"""Per-round analysis bundle for the review interface (runs in a worker).

The interface needs, for every observation point of a round, the beliefs,
concepts, danger/payment stack and (when the observer is the player about to
discard) the per-candidate discard EV.  Doing that per position costs one
model forward each (~34 ms/step); this module therefore

* builds the transformer inputs for **all** steps of the round once,
* runs **one** ``predict_all`` batch (delta + concepts + wait/ron + grid),
* projects each row with the same IPF arithmetic as ``HistModel.project``,
* assembles the danger stack per step with ``HistModel.danger_from_outputs``
  (no extra forward), and
* calls the validated ``report_own.own_hand_block`` for actor steps only.

The result is a compact, picklable, JSON-safe dict (see ``build_round``).  The
module is import-safe for a spawned ``ProcessPoolExecutor`` worker: it never
imports NiceGUI and the models are created lazily and cached per process.
"""

from __future__ import annotations

import os
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

__all__ = [
    "MODEL_DIR", "EV_MODEL", "PLACEMENT_MODEL", "KAN_EFFECTS", "build_round",
    "build_ev", "build_claim",
]

#: Absolute package-relative defaults: Pythia ships exactly one model set, so
#: there are no environment overrides.
_HERE = Path(__file__).resolve().parent          # Pythia/interface
_PKG = _HERE.parent / "belief"
MODEL_DIR = str(_PKG / "results" / "m7_s1")
#: M35: the shipped EV scan is the 1M calib+train fine+safety fit (Phase 3
#: event-aware fade default 400); the 20k fit is kept in results as history.
EV_MODEL = str(
    _PKG / "results" / "m34_own_stats_calib_train_1m_v1_fine_safety.json")
PLACEMENT_MODEL = str(_PKG / "config" / "m10_placement.json")
KAN_EFFECTS = str(_PKG / "results" / "m11_kan_effects_calib_20k.json")


_STATE: dict = {}
_PLACEMENT: dict = {}
_KAN: dict = {}


def _placement_model(path: str | None = None):
    """Per-process placement model (``None`` when no file is fitted)."""
    key = str(path or PLACEMENT_MODEL)
    if key not in _PLACEMENT:
        try:
            from belief.placement import load_model

            _PLACEMENT[key] = load_model(path or PLACEMENT_MODEL)
        except Exception:                   # pragma: no cover - defensive
            _PLACEMENT[key] = None
    return _PLACEMENT[key]


def _kan_effects(path: str | None = None):
    """Per-process M11.4 measured kan-effect table (``None`` when absent)."""
    key = str(path or KAN_EFFECTS)
    if key not in _KAN:
        try:
            from pathlib import Path as _Path

            from belief.kan_effects import load_kan_effects

            _KAN[key] = (load_kan_effects(path or KAN_EFFECTS)
                         if _Path(path or KAN_EFFECTS).exists() else None)
        except Exception:                   # pragma: no cover - defensive
            _KAN[key] = None
    return _KAN[key]

#: Per-worker cache of the expensive round prefix.  ``build_round`` runs one
#: replay + one batched forward for the whole round; the EV stage then needs
#: the same snapshots, views, forward outputs, projected belief matrices and
#: danger blocks.  Keeping them in the worker process removes a second replay,
#: a second forward pass and a second danger assembly when the EV request lands
#: in the same worker (the default one-worker setup).  A miss falls back to the
#: original path, so multi-worker EV chunks still work.
_ROUND_CACHE: OrderedDict = OrderedDict()
_ROUND_CACHE_LIMIT = 3


def _die_with_parent() -> None:
    """Linux: SIGTERM this worker when its parent process dies.

    A hard-killed server (SIGKILL, an OOM kill, ``timeout``) never runs the
    shutdown hook, and a surviving JAX worker costs ~0.6 GiB.  ``PR_SET_PDEATHSIG``
    makes the kernel reap it for us.
    """
    try:
        import ctypes
        import signal

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        pr_set_pdeathsig = 1
        libc.prctl(pr_set_pdeathsig, int(signal.SIGTERM), 0, 0, 0)
    except Exception:          # pragma: no cover - non-Linux / restricted
        pass


def _models(device: str = "cpu", model_dir: str | None = None,
            ev_model: str | None = None) -> dict:
    """Lazily import ``belief`` and cache the models in this process."""
    key = ("models", device, model_dir or MODEL_DIR, ev_model or EV_MODEL)
    hit = _STATE.get(key)
    if hit is not None:
        return hit
    _die_with_parent()
    if device == "cuda":
        os.environ["JAX_PLATFORMS"] = "cuda"
    # keep the JAX CPU worker from spawning one thread per core
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from belief import paths  # noqa: F401  (sys.path + JAX env defaults)
    from belief import ev_own
    from belief.model_hist import HistModel

    t0 = time.time()
    model = HistModel(model_dir or MODEL_DIR, device=device)
    hazard = ev_own.load_hazard_model(ev_model or EV_MODEL)
    st = {
        "model": model,
        "hazard": hazard,
        "load_s": time.time() - t0,
        "device": device,
        "model_dir": model_dir or MODEL_DIR,
        "ev_model": ev_model or EV_MODEL,
    }
    _STATE[key] = st
    return st


def _cache_key(source, round_index: int, observer: int,
               model_dir: str, device: str, ev_model: str,
               *, source_key=None) -> tuple:
    """Stable cache key: a ``source_key`` when given, else the path.

    An in-memory round mapping has no stable identity of its own, so callers
    must pass ``source_key`` (``LogSource.game_key``); ``str(dict)``/``id()``
    would silently defeat the cache and would not survive pickling to a worker.
    """
    if source_key is not None:
        key = source_key
    elif isinstance(source, (str, Path)):
        key = str(source)
    else:
        raise ValueError(
            "in-memory round sources need source_key= for the analysis cache")
    return (key, int(round_index), int(observer) % 4,
            str(model_dir), str(device), str(ev_model))


def _cache_get(key):
    hit = _ROUND_CACHE.get(key)
    if hit is not None:
        _ROUND_CACHE.move_to_end(key)
    return hit


def _cache_put(key, data: dict) -> None:
    _ROUND_CACHE[key] = data
    _ROUND_CACHE.move_to_end(key)
    while len(_ROUND_CACHE) > _ROUND_CACHE_LIMIT:
        _ROUND_CACHE.popitem(last=False)


# ---------------------------------------------------------------------- #
# small numeric helpers
# ---------------------------------------------------------------------- #
def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def _softmax_last(x):
    a = np.asarray(x, dtype=np.float64)
    e = np.exp(a - a.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _fl(a, nd: int = 6) -> list:
    """numpy -> list of rounded floats (compact, JSON-safe, no NaN)."""
    arr = np.asarray(a, dtype=np.float64).reshape(-1)
    return [round(float(v), nd) if np.isfinite(v) else None for v in arr]


def _f(x, nd: int = 6):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


# ---------------------------------------------------------------------- #
# per-step blocks
# ---------------------------------------------------------------------- #
def _belief_block(M, M0, r34, unseen: int, caps=()) -> dict:
    """Allocation (wall + the three hands), the capacity baseline, count tails."""
    from belief.model_gbm import hyper_dist

    r = np.asarray(r34, dtype=np.int64)
    u = max(int(unseen), 1)
    Mb = np.asarray(M, dtype=np.float64)
    M0b = np.asarray(M0, dtype=np.float64)
    m_wall = Mb[:, 3]
    m0_wall = M0b[:, 3]
    p_ge1, p_ge2, p_zero = [], [], []
    for k in range(34):
        if int(r[k]) <= 0:
            p_ge1.append(0.0)
            p_ge2.append(0.0)
            p_zero.append(1.0)
            continue
        dist = hyper_dist(float(m_wall[k]), int(r[k]), u)
        p_ge1.append(float(1.0 - dist[0]))
        p_ge2.append(float(1.0 - dist[0] - dist[1]))
        p_zero.append(float(dist[0]))
    caps = [int(c) for c in (caps or [])][:4]
    # the three opponent hands (regions 0..2): the model's answer to "who
    # holds this tile", with the same hypergeometric count tail per region
    m_hands = [[round(float(Mb[k, z]), 3) for k in range(34)]
               for z in range(3)]
    m0_hands = [[round(float(M0b[k, z]), 3) for k in range(34)]
                for z in range(3)]
    p_hands = []
    for z in range(3):
        cap = int(caps[z]) if z < len(caps) else 13
        col = []
        for k in range(34):
            if int(r[k]) <= 0 or cap <= 0 or u <= 0:
                col.append(0.0)
            else:
                # M34: the hypergeometric population is the total unseen ``u``
                # (passing the region ``cap`` as ``u`` zeroed P(>=1) for small
                # capacities, e.g. a 4-concealed-tile open hand).
                col.append(float(1.0 - hyper_dist(float(Mb[k, z]),
                                                 int(r[k]), u)[0]))
        p_hands.append([round(v, 4) for v in col])
    return {
        "m_wall": _fl(m_wall), "m0_wall": _fl(m0_wall),
        "delta": _fl(m_wall - m0_wall),
        "p_ge1": [round(v, 6) for v in p_ge1],
        "p_ge2": [round(v, 6) for v in p_ge2],
        "p_zero": [round(v, 6) for v in p_zero],
        "m_hands": m_hands, "m0_hands": m0_hands, "p_ge1_hands": p_hands,
        "caps": caps,
        "unseen": u,
        "regions": ["shimocha", "toimen", "kamicha", "wall"],
    }


def _tenpai_vector(out: dict, i: int, snap: dict, view: dict) -> list:
    """Observer-relative tenpai probabilities from the concept head.

    This is the weight the immediate deal-in uses per opponent
    (``p_tenpai[z] x q(class)``).  Riichi hands are 1.0 by rule -- a legal
    reach is only possible in tenpai -- exactly as ``_concepts_block``
    reports them.  A four-meld tanki is also tenpai by shape; its deal-in
    weight uses the public **live** posterior (the concealed single can be a
    dead wait).
    """
    from belief.concepts import rule_tenpai

    p = _sig(out["cpt_tenpai"][int(i)])
    o = int(view["observer"])
    vals = []
    for z in range(3):
        seat = (o + z + 1) % 4
        if (snap.get("riichi_accepted", [False] * 4)[seat]
                or snap.get("riichi_declared", [False] * 4)[seat]):
            vals.append(1.0)
        else:
            rule = rule_tenpai(snap, view, seat)
            vals.append(float(rule["live"]) if rule is not None
                        else float(p[z]))
    return vals


def _concepts_block(out: dict, i: int, snap: dict, view: dict) -> dict:
    """Concept head (one row of the batch) + the riichi / honour rule facts."""
    from belief.concepts import functional_honour_availability, rule_tenpai

    o = int(view["observer"])
    i = int(i)
    tenpai_raw = _sig(out["cpt_tenpai"][i])
    tenpai = np.array(tenpai_raw, dtype=np.float64, copy=True)
    tenpai_shape = np.array(tenpai_raw, dtype=np.float64, copy=True)
    tenpai_live = np.array(tenpai_raw, dtype=np.float64, copy=True)
    dead_wait_risk = np.zeros(3, dtype=np.float64)
    source = ["model"] * 3
    for z in range(3):
        seat = (o + z + 1) % 4
        if snap.get("riichi_accepted", [False] * 4)[seat]:
            tenpai[z] = 1.0
            tenpai_shape[z] = 1.0
            tenpai_live[z] = 1.0
            source[z] = "rule: riichi accepted"
        elif snap.get("riichi_declared", [False] * 4)[seat]:
            tenpai[z] = 1.0
            tenpai_shape[z] = 1.0
            tenpai_live[z] = 1.0
            source[z] = "rule: riichi declared"
        else:
            rule = rule_tenpai(snap, view, seat)
            if rule is not None:
                tenpai[z] = float(rule["shape"])
                tenpai_shape[z] = float(rule["shape"])
                tenpai_live[z] = float(rule["live"])
                dead_wait_risk[z] = float(rule["dead_wait_risk"])
                source[z] = str(rule["source"])
    shanten = _softmax_last(out["cpt_shanten"][i])
    yak = _sig(out["cpt_yakuhai"][i])
    feas, unseen_h, pair_cap = [], [], []
    for z in range(3):
        seat = (o + z + 1) % 4
        hak = functional_honour_availability(snap, view, seat)
        feas.append(bool(hak["feasible"]))
        unseen_h.append(int(hak["unseen"]))
        pair_cap.append(int(hak["pair_capable"]))
    ydisp = [float(yak[z]) if feas[z] else 0.0 for z in range(3)]
    return {
        "tenpai": _fl(tenpai), "tenpai_raw": _fl(tenpai_raw),
        "tenpai_shape": _fl(tenpai_shape), "tenpai_live": _fl(tenpai_live),
        "dead_wait_risk": _fl(dead_wait_risk),
        "tenpai_source": source,
        "shanten": _fl(shanten),
        "shanten_mode": [int(np.argmax(shanten[z])) for z in range(3)],
        "chiitoi": _fl(out["cpt_chiitoi"][i]),
        "toitoi_cnt": _fl(out["cpt_toitoi"][i]),
        "toitoi_ok": _fl(_sig(out["cpt_toitoi_ok"][i])),
        "suit_frac": _fl(out["cpt_suit"][i]),
        "honitsu": _fl(_sig(out["cpt_honitsu"][i])),
        "chinitsu": _fl(_sig(out["cpt_chinitsu"][i])),
        "termhonor": _fl(out["cpt_termhonor"][i]),
        "yakuhai": _fl(yak), "yakuhai_display": [round(v, 6) for v in ydisp],
        "yakuhai_feasible": feas, "yakuhai_unseen": unseen_h,
        "yakuhai_pair_capable": pair_cap,
    }


def _pay_band(pmf, pays, qs=(0.1, 0.5, 0.9)):
    """Payment quantiles from a PMF (same convention as the M7.2 panel)."""
    p = np.asarray(pmf, dtype=np.float64).reshape(-1)
    v = np.asarray(pays, dtype=np.float64).reshape(-1)
    if not p.size or p.sum() <= 0:
        return [None] * len(qs)
    c = np.cumsum(p / p.sum())
    out = []
    for q in qs:
        i = int(np.searchsorted(c, q))
        out.append(float(v[min(i, v.size - 1)]))
    return out


def _hold_block(M, view) -> dict | None:
    """M19 per-opponent P(holds >= 1 copy) from the projected belief matrix."""
    try:
        from belief.prior import hold_prob
        return hold_prob(M, view)
    except Exception:                       # pragma: no cover - defensive
        return None


def _danger_block(d: dict, tiles=None) -> dict:
    """One ``danger_from_outputs`` row -> the compact panel block.

    ``tiles`` optionally lists tile types (the observer's own hand) whose
    per-opponent ``deal`` the panel shows next to the class-table number.  The
    two are *different estimators of the same question*: ``ev_own`` prices the
    tile from the measured per-class hazard table, while the model's own
    wait/ron heads estimate ``p_tenpai x p_wait | tenpai x p_ron`` for the
    actual opponent (the field report found them 3-25x apart, e.g. 6m 4.2 % vs
    14.1 % against a riichi).  Both are exposed so the reviewer can see the
    disagreement instead of one number pretending to be the truth.
    """
    if not d.get("available"):
        return {"available": False, "reason": d.get("reason")}
    wait = np.asarray(d["wait"], dtype=np.float64)
    deal = np.asarray(d["deal"], dtype=np.float64)
    ron = np.asarray(d["ron"], dtype=np.float64)
    opps = []
    for z in range(3):
        wt = [int(k) for k in np.argsort(-wait[z])[:3] if wait[z, k] > 1e-4]
        dt = [int(k) for k in np.argsort(-deal[z])[:3] if deal[z, k] > 1e-7]
        opps.append({
            "z": z,
            "wait_top": wt,
            "wait_p": [round(float(wait[z, k]), 6) for k in wt],
            "deal_top": dt,
            "deal_p": [round(float(deal[z, k]), 6) for k in dt],
            "p_deal_max": round(float(deal[z].max()), 6),
            "p_ron_max": round(float(ron[z].max()), 6),
        })
    out = {
        "available": True,
        "tenpai": _fl(d["tenpai"]), "tenpai_raw": _fl(d["tenpai_raw"]),
        "tenpai_shape": _fl(d.get("tenpai_shape", d["tenpai"])),
        "tenpai_live": _fl(d.get("tenpai_live", d["tenpai"])),
        "dead_wait_risk": (_fl(d["dead_wait_risk"])
                           if d.get("dead_wait_risk") is not None
                           else [0.0] * 3),
        "tenpai_source": list(d["tenpai_source"]),
        "regime": list(d["threat_class"]),
        "blocked": [bool(x) for x in np.asarray(d["wait_supported"])],
        "dead": [int(k) for k in np.nonzero(np.asarray(d["dead"]))[0]],
        "p_any": _fl(d["p_any"]),
        "opponents": opps,
        "ownership_gated": bool(d.get("ownership_gated")),
        "calibrated": bool((d.get("calibration") or {}).get("maps")),
    }
    if tiles:
        from belief.ownhand import fold_tile

        keep = sorted({int(fold_tile(k)) for k in tiles if 0 <= int(k) < 37})
        out["deal_now"] = {str(int(k)): [round(float(deal[z, k]), 6)
                                         for z in range(3)] for k in keep}
    if d.get("pay_available"):
        pmf = np.asarray(d["pay_pmf"], dtype=np.float64)      # (3, 34, K)
        pays = np.asarray(d["pays"], dtype=np.float64)
        deal = np.asarray(d["deal"], dtype=np.float64)
        e_pay = np.asarray(d["e_pay"], dtype=np.float64)
        e_eff = np.asarray(d["e_pay_eff"], dtype=np.float64)
        p_m = np.asarray(d["p_mangan_plus"], dtype=np.float64)
        rows = []
        for z in range(3):
            # quote the payment of the tile this opponent is most likely to
            # ron (the report's convention: a mean over 34 tiles would mix in
            # tiles they cannot win)
            k = int(np.argmax(deal[z]))
            has = bool(deal[z, k] > 1e-9)
            band = _pay_band(pmf[z, k], pays) if has else [None, None, None]
            rows.append({
                "k": k if has else None,
                "e_pay": round(float(e_pay[z, k]), 1) if has else None,
                "e_pay_eff": round(float(e_eff[z, k]), 1) if has else None,
                "band": [None if v is None else round(float(v), 1)
                         for v in band],
                "p_mangan_plus": round(float(p_m[z, k]), 6) if has else None,
                "p_any_tile": round(float(deal[z, k]), 6) if has else 0.0,
            })
        out["pay"] = {
            "opponents": rows,
            "honba": int(d.get("honba") or 0),
            "loss": _fl(d["loss"], 1),
            "loss_any": _fl(d["loss_any"], 1),
        }
    return out


_EV_KEYS = (
    "tile", "name", "is_red", "display_tile", "action", "mode", "policy",
    "riichi_action",
    "ev", "p_win", "p_win_ron", "p_win_tsumo", "p_deal_in",
    "p_other_tsumo", "p_other_ron", "p_draw", "p_sum",
    "tenpai", "shape", "ukeire", "n_threats", "fold_capacity",
    # M27 Phase 4: the shape summary's yakuhai-unit count (``shape`` itself is
    # the wait-shape label in this payload)
    "yakuhai_units", "second_yakuhai",
    "shared_genbutsu", "win_ron_payment", "win_tsumo_payment",
    "book_deal_in", "book_class", "p_ippatsu",
    # placement provenance: the EV-order pick the placement pick displaced
    "ev_order", "placement_ev_pick",
)


def _ev_row(r: dict, observer: int | None = None, danger: dict | None = None) -> dict:
    """One candidate row -> the fields the ranking panel shows.

    Two different quantities live here and the panel must not mix them:

    * ``p_deal_now`` -- the chance that one of the *current* threats rons this
      very discard (``ev_own.immediate_deal_rate``): 0 for a genbutsu tile,
      which is the number a player asks about;
    * ``p_deal_rest`` -- the EV DP's deal-in over the remaining round (first
      cycle = this tile, later cycles = the resulting state).  It is the basis
      of the safety score, not a property of the tile.

    ``seat`` in the ``safety`` rows is converted to an observer-relative index
    here (the panel used to print the absolute seat through ``REL_NAMES``,
    which named the wrong opponent whenever ``observer != 0``).

    ``safe_now`` is **rule-based only**: every current threat must be unable to
    ron the tile by the rules (genbutsu -- the opponent's river or a tile passed
    after their riichi -- or a 4-visible honour that nobody can hold).  A
    measured 0/n hazard cell or an isotonic block fitted at 0 is *not* safety;
    it is the same "0 means below resolution" trap the field reports kept
    hitting, so it must never raise the shield.
    """
    from belief.report_payload import _json_safe

    row = {k: _json_safe(r.get(k)) for k in _EV_KEYS}
    if row.get("display_tile") is None:
        row["display_tile"] = row.get("tile")
    if not row.get("action"):
        row["action"] = "riichi" if row.get("riichi_action") else "dama"
    imm = r.get("immediate") or {}
    row["p_deal_now"] = _f(imm.get("p_any"))
    row["p_deal_rest"] = row.get("p_deal_in")
    row["p_deal_now_source"] = (
        "immediate.p_any (world-weighted by p_tenpai)"
        if imm.get("weighted") else
        "immediate.p_any (riichi-only threats)")
    row["p_deal_now_weighted"] = bool(imm.get("weighted"))
    # M19: honour ownership gate (single unseen copy = exclusive allocation)
    row["deal_now_ownership_gated"] = bool(imm.get("ownership_gated"))
    row["deal_now_single_copy"] = bool(imm.get("single_copy"))
    row["p_deal_rest_source"] = "ev_own.p_deal_in (round horizon)"
    row["n_threats_now"] = int(imm.get("n_threats") or 0)
    # M18: the exact acceptance set under the unseen pool and the belief wall,
    # plus the live-copy bin the measured tenpai cell was selected with.
    row["acceptance"] = _json_safe(r.get("acceptance") or {})
    row["acceptance_kind"] = r.get("acceptance_kind")
    row["p_advance"] = _f(r.get("p_advance"))
    row["p_advance_live"] = _f(r.get("p_advance_live"))
    row["live_bin"] = r.get("live_bin")
    row["live_bin_unseen"] = r.get("live_bin_unseen")
    row["live_bin_source"] = r.get("live_bin_source")
    row["live_acceptance_applied"] = bool(r.get("live_acceptance_applied"))
    row["live_acceptance_ratio"] = _f(r.get("live_acceptance_ratio"))
    row["loss"] = _f(r.get("loss"))
    # M12.1/M12.2 tile logic + EV-tie bookkeeping.  The panel ranks by
    # ``rank`` when present, so the mechanical tie-break survives the
    # worker -> UI boundary.
    row["shanten"] = r.get("shanten")
    row["block"] = _json_safe(r.get("block") or {})
    row["block_key_after"] = r.get("block_key_after")
    row["block_score_after"] = _f(r.get("block_score_after"))
    row["rank"] = r.get("rank")
    row["tie_size"] = int(r.get("tie_size") or 1)
    row["tie_rank"] = r.get("tie_rank")
    row["mechanical_rank"] = r.get("mechanical_rank")
    row["selected_by"] = r.get("selected_by")
    row["develop_cell"] = _json_safe(r.get("develop_cell") or {})
    row["resolution"] = _json_safe(r.get("resolution") or {})
    # M27: the chiitoi final-wait profile of this candidate -- which single
    # would be the last tanki, its visibility and the book win rate -- and
    # whether the ``BELIEF_CHIITOI_TANKI`` arm priced it.  Empty for a hand
    # that is not a chiitoi 1-shanten.
    ct = r.get("chiitoi_tanki") or {}
    if ct:
        row["chiitoi_tanki"] = _json_safe(ct)
        row["chiitoi_tanki_singles"] = _json_safe(
            list(r.get("chiitoi_tanki_singles") or ())[:4])
    row["next_tenpai"] = _json_safe(r.get("next_tenpai") or {})
    row["tiebreak"] = _json_safe(r.get("tiebreak") or {})
    row["dora_value"] = bool(r.get("dora_value"))
    # M12.6: per-candidate placement EV + the objective the order uses.  ``ev``
    # stays round points; ``rank_score`` is E[uma] only when placement drives
    # the order (never a mix), and ``rank_objective`` says which one applies.
    row["placement"] = (_json_safe(r.get("placement"))
                        if r.get("placement") else None)
    row["rank_score"] = _f(r.get("rank_score"))
    row["rank_objective"] = r.get("rank_objective")
    row["ev_rank"] = r.get("ev_rank")
    # hand value potential (dora / aka / yaku archetype): what the hand is worth
    # if it completes, and the zero-mean delta this candidate carries into the
    # EV.  See belief/handvalue.py
    hv = r.get("hand_value") or {}
    if hv:
        plans = []
        for p in (hv.get("plans") or [])[:5]:
            plans.append({
                "name": p.get("name"), "family": p.get("family"),
                "han": int(p.get("han") or 0),
                "need": int(p.get("need") or 0),
                "credibility": _f(p.get("credibility")),
                "value_ron": _f(p.get("value_ron")),
                "value_ron_yaku": _f(p.get("value_ron_yaku")),
                "guaranteed": bool(p.get("guaranteed")),
                "yakuman": bool(p.get("yakuman")),
                "drives_value": (p.get("family") == hv.get("value_plan_family")),
            })
        row["hand_value"] = {
            "value_ron": _f(hv.get("value_ron")),
            "value_tsumo": _f(hv.get("value_tsumo")),
            "value_ron_yaku": _f(hv.get("value_ron_yaku")),
            "value_tsumo_yaku": _f(hv.get("value_tsumo_yaku")),
            "dora": int(hv.get("dora") or 0),
            "aka": int(hv.get("aka") or 0),
            "dora_used": int(hv.get("dora_used") or 0),
            "floating_dora": int(hv.get("floating_dora") or 0),
            "archetype": hv.get("archetype"),
            "best_plan": hv.get("best_plan"),
            "best_family": hv.get("best_family"),
            "best_han": int(hv.get("best_han") or 0),
            "value_plan": hv.get("value_plan"),
            "value_plan_family": hv.get("value_plan_family"),
            "value_plan_han": int(hv.get("value_plan_han") or 0),
            "value_plan_need": int(hv.get("value_plan_need") or 0),
            "cred_source": hv.get("cred_source"),
            "expected_yaku_han": _f(hv.get("expected_yaku_han")),
            "shanten_scale": _f(hv.get("shanten_scale")),
            "realistic_class": hv.get("realistic_class"),
            "realistic_family": hv.get("realistic_family"),
            "realistic_han": int(hv.get("realistic_han") or 0),
            "realistic_value_ron": _f(hv.get("realistic_value_ron")),
            "open_yaku": {k: _json_safe((hv.get("open_yaku") or {}).get(k))
                          for k in ("status", "best_plan", "family",
                                    "han_open", "need", "live", "rank",
                                    "yaku_need", "no_yaku", "confirmed",
                                    "closed_alternative", "closed_only_plan")},
            "dora_potential": _f(hv.get("dora_potential")),
            "dora_potential_points": _f(hv.get("dora_potential_points")),
            "dora_potential_han": _f(hv.get("dora_potential_han")),
            "plans": plans,
            "yaku_possible": bool(hv.get("yaku_possible")),
            "d_value": _f(hv.get("d_value")),
            "delta_points": _f(hv.get("delta_points")),
            "yaku_delta_points": _f(hv.get("yaku_delta_points")),
            "dora_delta_points": _f(hv.get("dora_delta_points")),
            "delta_applied": bool(hv.get("delta_applied")),
            "source": hv.get("source"),
        }
    tr = r.get("tenpai_reach") or {}
    if tr.get("scale") is not None:
        row["tenpai_reach"] = {"measured": _f(tr.get("measured")),
                               "implied": _f(tr.get("implied")),
                               "scale": _f(tr.get("scale")),
                               # M16 P3: which mapping the DP applied and the
                               # per-step ratios it actually used, so the panel
                               # can state it instead of only the legacy cap
                               "mode": tr.get("mode"),
                               "source": tr.get("source"),
                               "applied": {str(int(k)): _f(v)
                                           for k, v in
                                           (tr.get("applied") or {}).items()}}
    # M16 P3: the reported first-reach (the DP's no-call curve and the
    # call-assisted mixture), cumulative at k1..k3 -- computed by
    # ``report_own._first_reach_summary`` where the turn is known.
    if r.get("first_reach"):
        row["first_reach"] = r["first_reach"]
    # M18: tenpai-vs-tenpai race summary (win vs the round-long deal-in) and
    # the non-tenpai reach summary.  Additive; the panel states which arm is
    # active from ``live_bin_source`` / ``live_acceptance_applied``.
    if row.get("tenpai"):
        pwin = float(row.get("p_win") or 0.0)
        prest = float(row.get("p_deal_rest") or 0.0)
        pnow = float(row.get("p_deal_now") or 0.0)
        denom = pwin + prest
        row["race"] = {
            "p_win": _f(pwin), "p_deal_in": _f(prest),
            "p_deal_now": _f(pnow),
            "p_deal_in_source": "ev_own.p_deal_in (visible-threat hazard)",
            "p_deal_now_source": row.get("p_deal_now_source"),
            "p_deal_now_weighted": row.get("p_deal_now_weighted"),
            "win_share": (_f(pwin / denom) if denom > 1e-12 else None),
            "edge": _f(pwin - prest),
            "wait_live": (row.get("acceptance") or {}).get("wall"),
            "wait_unseen": (row.get("acceptance") or {}).get("unseen"),
            "live_bin": row.get("live_bin"),
            "live_bin_source": row.get("live_bin_source"),
        }
    else:
        row["reach"] = {
            "p_advance": row.get("p_advance"),
            "p_advance_live": row.get("p_advance_live"),
            "first_reach": row.get("first_reach"),
        }
    # the *model's own* estimate of the same question (wait/ron heads, already
    # rule-masked); ``p_deal_now`` above is the measured class-table basis the
    # EV uses.  Showing both keeps the disagreement visible instead of letting
    # one number pose as the truth.
    dz = (danger or {}).get("deal_now") or {}
    per = dz.get(str(int(row.get("tile", -1))))
    p_model = None
    if per:
        keep = 1.0
        for p in per:
            keep *= (1.0 - float(p))
        p_model = 1.0 - keep
    row["p_deal_now_model"] = _f(p_model)
    # M19: the table's "deal now" column is the **class table** the EV uses
    # (the same estimator as the DP's first cycle).  The model heads are a
    # different estimator and used to be folded in as ``max(...)``, which made
    # the column incomparable with ``p_deal_rest`` and could exceed "round".
    # ``p_deal_now_best`` is kept as the class-table value for compatibility;
    # the heads are flagged separately.
    row["p_deal_now_best"] = row.get("p_deal_now")
    row["p_deal_now_flag"] = bool(
        p_model is not None and row.get("p_deal_now") is not None
        and float(p_model) > 2.0 * max(float(row["p_deal_now"]), 1e-6))
    safety = []
    for s in (r.get("safety") or []):
        seat = s.get("seat")
        rel = (int(seat) - int(observer)) % 4 if (observer is not None
                                                 and seat is not None) else seat
        safety.append({**{k: _json_safe(s.get(k))
                          for k in ("kind", "class", "label", "route_note",
                                    "live_routes", "dead_routes", "p", "q",
                                    "q_raw", "weight", "riichi", "n", "source",
                                    "hard_safe", "rule_zero", "genbutsu_kind",
                                    "visible4_kind", "suji_state", "decl")},
                       "seat": seat, "rel": rel})
    row["safety"] = safety
    row["safe_now"] = bool(safety) and all(bool(s.get("rule_zero"))
                                          for s in safety)
    row["safe_now_kind"] = (None if not row["safe_now"] else
                            "passed" if all(s.get("genbutsu_kind") == "passed"
                                            for s in safety)
                            else "rule")
    row["support"] = _json_safe(r.get("support") or {})
    avail = r.get("availability") or None
    if avail:
        row["waits"] = {
            "names": list(avail.get("names") or []),
            "unseen": int(avail.get("unseen") or 0),
            "p_at_least_one": _f(avail.get("p_at_least_one")),
            "p_at_least_one_base": _f(avail.get("p_at_least_one_base")),
            "expected_wall_model": _f(avail.get("expected_wall_model")),
            "p_draw_next": _f(avail.get("p_draw_next")),
            "dead": list(avail.get("dead") or []),
        }
    vd = r.get("value_detail")
    if isinstance(vd, dict):
        keep = {k: v for k, v in vd.items()
                if k not in ("pays", "pmf", "waits", "per_completion")}
        row["value_detail"] = _json_safe(keep)
        waits = vd.get("waits") or []
        if waits:
            row["value_waits"] = [
                {"tile": int(w.get("tile")), "name": w.get("name"),
                 "dead": bool(w.get("dead")),
                 "copies": _f(w.get("copies"))} for w in waits][:12]
    return row


def _safety_block(b, limit: int = 3) -> dict | None:
    """Trim ``safety.safety_score`` to what the panel prints.

    The full block carries a 34-row ``per_tile`` list per opponent (~4.5 KB per
    actor step); the panel shows the opponent's score, the immediate danger and
    a few safest tiles, so the rest is dropped before it crosses the process
    boundary.
    """
    s = b.get("safety")
    if not s:
        return None
    if not s.get("available"):
        return {"available": False, "reason": s.get("reason")}
    opps = []
    for z in s.get("opponents") or []:
        lowest = [{"tile": int(r["tile"]), "class": r.get("class"),
                   "label": r.get("label"),
                   "route_note": r.get("route_note"),
                   "q": _f(r.get("q")), "copies": int(r.get("copies") or 0)}
                  for r in (z.get("per_tile") or [])[:limit]]
        opps.append({
            "seat": int(z.get("seat", 0)), "z": int(z.get("z", 0)),
            "name": z.get("name"), "regime": z.get("regime"),
            "kind": z.get("kind"),
            "score": _f(z.get("score")),
            "score_used": _f(z.get("score_used")),
            "raw_score": _f(z.get("raw_score")),
            "calibrated_score": _f(z.get("calibrated_score")),
            "score_source": z.get("score_source"),
            "safety_grade": z.get("safety_grade"),
            "no_safe_tiles": bool(z.get("no_safe_tiles")),
            "warning": z.get("warning"),
            "safe_copies": int(z.get("safe_copies") or 0),
            "rule_safe_copies": int(z.get("rule_safe_copies") or 0),
            "suji_copies": int(z.get("suji_copies") or 0),
            "n_riichi": int(z.get("n_riichi") or 0),
            "n_open": int(z.get("n_open") or 0),
            "rule_safe_tiles": list(z.get("rule_safe_tiles") or []),
            "lowest_danger_tiles": lowest,
            "p_deal_in": _f(z.get("p_deal_in")),
            "p_deal_in_raw": _f(z.get("p_deal_in_raw")),
            "p_deal_next": _f(z.get("p_deal_next")),
            "e_loss": _f(z.get("e_loss")),
            "low_support": bool((z.get("support") or {}).get("low_support")),
        })
    return {
        "available": True, "turn": s.get("turn"), "n_rem": s.get("n_rem"),
        "n_riichi": int(s.get("n_riichi") or 0),
        "n_open": int(s.get("n_open") or 0),
        "no_safe_tiles": bool(s.get("no_safe_tiles")),
        "opponents": opps, "summary": s.get("summary"),
        "support": {"variant": (s.get("support") or {}).get("variant"),
                    "n_min": (s.get("support") or {}).get("n_min"),
                    "calibrated": (s.get("support") or {}).get("calibrated"),
                    "inventory_calibration": (s.get("support") or {}).get(
                        "inventory_calibration")},
        "currency": s.get("currency"),
    }


def _plan_dict(model, out: dict, j: int) -> dict | None:
    """Plan probabilities of the observer's own hand for one batch row.

    The head rides the batch that already produced the beliefs/danger, so this
    costs no extra forward pass.  ``None`` when the checkpoint has no plan head
    (the value layer then keeps its distance proxy).
    """
    logits = out.get("plan_logits")
    if logits is None:
        return None
    # the interface only serves a *calibrated* head: ``plan_calibration.json``
    # exists only when belief.eval_plans passed its held-out gate, so a failed
    # head falls back to the Phase A distance proxy
    if not getattr(model, "plan_calibration", None):
        return None
    from belief.plan_labels import PLAN_FAMILIES

    p = model.calibrate_plans(np.asarray(logits)[j:j + 1])[0]
    return {name: float(p[i]) for i, name in enumerate(PLAN_FAMILIES)}


def _post_discard_belief(M, view_pre: dict, view_post: dict, tile34: int,
                         actor: int, observer: int):
    """Carry the belief matrix across a revealed discard.

    The discarded copy moves from the source's hidden region to its river.  We
    remove as much of that copy as the model attributed to the source, then IPF
    the matrix onto the post-discard ``r34`` / ``caps`` margins.  When the model
    already expected >= 1 copy there this is the exact one-copy move.
    """
    from belief.model_gbm import ipf_balance

    Mpre = np.maximum(np.asarray(M, dtype=np.float64), 0.0)
    M2 = Mpre.copy()
    z = (int(actor) - int(observer) - 1) % 4
    k = int(tile34)
    if 0 <= z < 3 and 0 <= k < M2.shape[0]:
        M2[k, z] = max(0.0, float(M2[k, z]) - 1.0)
    return ipf_balance(M2, np.asarray(view_post["r34"], dtype=np.float64),
                       np.asarray(view_post["caps"], dtype=np.float64))


def _single_state(model, snap: dict, observer: int):
    """Belief / tenpai / plan for one reconstructed state (one forward)."""
    from belief.prior import capacity_prior, public_view

    o = int(observer)
    view = public_view(snap, o)
    inp = model.danger_inputs([snap], [view])
    out = _forward_padded(model, inp, 1)
    M0 = np.asarray(capacity_prior(view), dtype=np.float64)
    M = M0.copy()
    r = np.asarray(view["r34"], dtype=np.int64)
    mask = r > 0
    if mask.any():
        M[mask] = model.project(M0[mask], out["delta"][0][mask], r[mask],
                                np.asarray(view["caps"], dtype=np.float64))
    return (view, M, _tenpai_vector(out, 0, snap, view),
            _plan_dict(model, out, 0))


def _score_row(row: dict | None, objective: str | None):
    if not row or row.get("ev") is None:
        return None
    p = row.get("placement") or {}
    if str(objective) in ("placement", "blend") and p.get("available"):
        s = float(p.get("e_uma") or 0.0)
        if str(objective) == "blend":
            s += float(row["ev"]) / 1000.0
        return s
    return float(row["ev"])


def _claim_actual(res: dict | None, actual: dict, post: dict,
                  post_view: dict, Mpost, observer: int, actor: int,
                  hazard, *, p_tenpai=None, plan_probs=None) -> dict:
    """Match/price the human's actual claim branch for the claim block."""
    from belief import claim_model

    from . import claims as C

    action = str(actual.get("action") or "pass")
    o = int(observer)
    row = None
    if action == "pass":
        row = (res or {}).get("pass")
    else:
        claim = C.claim_from_event(o, int(actor), action, actual.get("tile"),
                                   actual.get("consumed"))
        rows = (res or {}).get("claims") or []
        row = next((r for r in rows
                    if C.same_claim(r.get("claim"), claim)), None)
        if (row is not None and action in ("chi", "pon")
                and actual.get("post_discard") is not None
                and row.get("post_discard") is not None
                and int(row["post_discard"]) != int(actual["post_discard"])):
            priced = claim_model.price_claim_post_discard(
                post, post_view, Mpost, o, hazard, claim,
                int(actual["post_discard"]), p_tenpai=p_tenpai,
                plan_probs=plan_probs)
            if priced is not None:
                row = C.compact_result({"candidate": priced})["candidate"]
    objective = (res or {}).get("objective_used")
    candidates = [r for r in ((res or {}).get("candidates") or [])
                  if r.get("ev") is not None]

    def _key(r):
        s = _score_row(r, objective)
        return -1e18 if s is None else float(s)

    ranked = sorted(candidates, key=_key, reverse=True)
    rank = None
    if row is not None:
        for j, r in enumerate(ranked):
            if r is row:
                rank = j + 1
                break
        if rank is None:
            rank = next((j + 1 for j, r in enumerate(ranked)
                         if str(r.get("kind")) == str(row.get("kind"))
                         and C.same_claim(r.get("claim"), row.get("claim"))),
                        None)
    return {
        "action": action, "kind": actual.get("kind"),
        "tile": actual.get("tile"), "tile_name": actual.get("tile_name"),
        "tile34": actual.get("tile34"),
        "post_discard": actual.get("post_discard"),
        "post_discard_name": actual.get("post_discard_name"),
        "consumed": list(actual.get("consumed") or ()),
        "available": row is not None,
        "row": row, "rank": rank,
        "ev": (row or {}).get("ev"),
        "best_kind": (res or {}).get("action"),
        "margin": (res or {}).get("margin"),
        "objective_used": objective,
    }


def _ev_block(snap: dict, view: dict, M, observer: int, hazard, model, *,
              safety: bool = True, p_tenpai=None, danger: dict | None = None,
              plan_probs: dict | None = None,
              placement_model=None, force_final: bool = False,
              last_round_in_game: bool = False,
              flags=None) -> dict:
    """Per-candidate discard EV for one actor step (validated M8.2 path)."""
    from belief.report_own import own_hand_block

    wall_tiebreak, dora_value, fine_tables, kokushi_early = (
        tuple(flags)[:4] if flags else (False, False, False, False))
    # M16 P3 candidate switch (5th flag): "per_step" reach + the call-assisted
    # mixture.  ``None`` (off) keeps the process defaults, so a plain launch is
    # byte-identical to before; ``True`` is the measured candidate arm.
    reach_candidate = bool(tuple(flags)[4]) if flags and len(flags) > 4 else False
    # M18 opt-in (6th flag): price the first development step and the tenpai
    # wait bin with the belief live-wall composition (M[:, 3]).
    live_wall = bool(tuple(flags)[5]) if flags and len(flags) > 5 else False
    b = own_hand_block(snap, view, M, observer, hazard, details=False,
                       compare_modes=True, safety=safety, p_tenpai=p_tenpai,
                       plan_probs=plan_probs,
                       placement_model=placement_model,
                       force_final=bool(force_final),
                       last_round_in_game=bool(last_round_in_game),
                       wall_tiebreak=bool(wall_tiebreak),
                       dora_value=bool(dora_value),
                       fine_tables=bool(fine_tables),
                       kokushi_early=bool(kokushi_early),
                       reach_mode=("per_step" if reach_candidate else None),
                       call_mix=(True if reach_candidate else None),
                       live_acceptance=(True if live_wall else None),
                       live_wait_bin=(True if live_wall else None))
    if not b.get("available"):
        return {"available": False, "reason": b.get("reason"),
                "total": b.get("total")}
    rows = [_ev_row(r, observer, danger) for r in (b.get("candidates") or [])]
    fold = b.get("fold")
    fold_row = _ev_row(fold, observer, danger) if fold else None
    if plan_probs:
        shown = {k: float(v) for k, v in plan_probs.items() if v >= 0.005}
        for r in rows + ([fold_row] if fold_row else []):
            r["plan_probs"] = shown
    return {
        "available": True,
        "mode": b.get("mode"), "closed": b.get("closed"),
        "actual_mode": b.get("actual_mode"),
        "n_action_rows": b.get("n_action_rows"),
        "riichi_now": b.get("riichi_now"), "turn": b.get("turn"),
        "candidates": rows,
        "fold": fold_row,
        "advice": b.get("advice"),
        "call": b.get("call"),
        "placement": b.get("placement"),
        "placement_objective": b.get("placement_objective"),
        "ranking": b.get("ranking") or {},
        "support": b.get("support"),
        "safety": _safety_block(b) if safety else None,
    }


def _counts34(counts, *, fold_reds: bool = True) -> list:
    """Concealed/wall counts (dict or 37-list) -> folded 34-type counts."""
    get = counts.get if hasattr(counts, "get") else (
        lambda k, d=0, c=counts: int(c[k]) if k < len(c) else d)
    row = [int(get(k, 0)) for k in range(34)]
    if fold_reds:
        for red, base in ((34, 4), (35, 13), (36, 22)):
            row[base] += int(get(red, 0))
    return row


def _reveal_block(steps, observer: int) -> dict:
    """Opt-in privileged block: true hands and the true hidden wall per step."""
    o = int(observer) % 4
    rows = []
    for snap in steps:
        hands = [_counts34(snap["concealed_counts37"][p]) for p in range(4)]
        wall_counts = snap.get("wall_counts37")
        wall = _counts34(wall_counts) if wall_counts is not None else None
        rows.append({"hands": hands, "wall": wall})
    return {
        "steps": rows,
        "relative": ["self", "shimocha", "toimen", "kamicha"],
        "note": "privileged true concealed hands / hidden wall; never part of "
                "the belief blocks and only rendered behind the reveal switch",
    }


#: fixed batch shapes keep XLA from recompiling for every round length
PAD_BUCKETS = (32, 64, 128)


def _pad_bucket(n: int) -> int:
    n = int(n)
    for b in PAD_BUCKETS:
        if n <= b:
            return b
    return ((n + 31) // 32) * 32


def _forward_padded(model, inp: dict, n: int) -> dict:
    """One ``predict_all`` call on a padded, bucketed batch shape.

    A fresh batch length would trigger a new XLA compilation (~2 s); padding
    to a few fixed buckets keeps the steady-state cost at ~0.4 s per round and
    bounds the compile count.
    """
    pad = _pad_bucket(n)
    if pad == n:
        return model.predict_all(inp["events"], inp["ev_mask"], inp["X"],
                                 suji=inp["suji"], pay_ctx=inp["pay_ctx"])

    def _pad(a):
        if a is None:
            return None
        z = np.zeros((pad,) + a.shape[1:], dtype=a.dtype)
        z[:n] = a
        return z

    out = model.predict_all(_pad(inp["events"]), _pad(inp["ev_mask"]),
                            _pad(inp["X"]), suji=_pad(inp["suji"]),
                            pay_ctx=_pad(inp["pay_ctx"]))
    return {k: np.asarray(v)[:n] for k, v in out.items()}


def actor_steps(snaps, observer: int) -> list:
    """Step indices at which ``observer`` is the player about to discard."""
    o = int(observer) % 4
    out = []
    for i, s in enumerate(snaps):
        actor = s.get("target_actor")
        if actor is not None and int(actor) == o:
            out.append(i)
    return out


def build_ev(source, round_index: int, observer: int, *,
             source_key=None, steps=None, device: str = "cpu",
             safety: bool = True,
             model_dir: str | None = None, ev_model: str | None = None,
             force_final: bool = False, last_round_in_game: bool = False,
             flags=None) -> dict:
    """Per-candidate discard EV for the actor steps of one round.

    ``steps`` optionally restricts the work to a subset of step indices so the
    interface can split one round across several workers (the EV DP dominates
    the per-round cost).  Keys of ``ev`` are the step indices as strings.
    ``force_final`` is the M10.5 what-if: price the decision with the
    final-round placement tables even when the round is not the final one.
    ``last_round_in_game`` is the review-only actual last round (M12.6).
    """
    from belief.data import iter_round_steps
    from belief.prior import capacity_prior, public_view

    from . import rounds as R

    t0 = time.time()
    st = _models(device, model_dir, ev_model)
    model, hazard = st["model"], st["hazard"]
    o = int(observer) % 4
    ck = _cache_key(source, round_index, o, st["model_dir"],
                    st["device"], st["ev_model"], source_key=source_key)
    cached = _cache_get(ck)
    if cached is not None:
        snaps = cached["steps"]
        all_views = cached["views"]
        out = cached["out"]
        all_M = cached["M"]
        all_danger = cached["danger"]
        all_facts = cached["facts"]
    else:
        snaps = list(iter_round_steps(source, int(round_index), o))
        all_views = out = all_M = all_danger = all_facts = None
    idx = actor_steps(snaps, o)
    if steps is not None:
        wanted = {int(i) for i in steps}
        idx = [i for i in idx if i in wanted]
    if not idx:
        return {"available": True, "ev": {}, "steps": [],
                "meta": {"round": int(round_index), "observer": o,
                         "n_ev_steps": 0,
                         "timings": {"total_s": round(time.time() - t0, 3),
                                     "cache": bool(cached)}}}
    if cached is None:
        # the slow path only ever needs the actor rows; keep the original
        # behaviour and do not fabricate a full-round cache from a subset
        sub = [snaps[i] for i in idx]
        views = [public_view(s, o) for s in sub]
        inp = model.danger_inputs(sub, views)
        out = _forward_padded(model, inp, len(idx))
        t_fwd = time.time()
        Ms = []
        dangers = []
        facts_list = []
        for j, i in enumerate(idx):
            view = views[j]
            M0 = np.asarray(capacity_prior(view), dtype=np.float64)
            M = M0.copy()
            r = np.asarray(view["r34"], dtype=np.int64)
            mask = r > 0
            if mask.any():
                M[mask] = model.project(
                    M0[mask], out["delta"][j][mask], r[mask],
                    np.asarray(view["caps"], dtype=np.float64))
            facts = R.step_facts(sub[j], o)
            own = facts["own"]
            danger = _danger_block(
                model.danger_from_outputs(out, j, sub[j], view,
                                          hold_prob=_hold_block(M, view)),
                own)
            Ms.append(M)
            dangers.append(danger)
            facts_list.append(facts)
        rows = [(i, views[j], out, Ms[j], dangers[j], facts_list[j],
                 j) for j, i in enumerate(idx)]
    else:
        t_fwd = time.time()
        rows = [(i, all_views[i], out, all_M[i], all_danger[i],
                 all_facts[i], i) for i in idx]
    ev = {}
    for i, view, out_i, M, danger, facts, j in rows:
        if danger is None:
            danger = _danger_block(
                model.danger_from_outputs(out_i, j, snaps[i], view,
                                          hold_prob=_hold_block(M, view)),
                facts["own"])
        ev[str(int(i))] = _ev_block(snaps[i], view, M, o, hazard, model,
                                    safety=safety,
                                    p_tenpai=_tenpai_vector(out_i, j, snaps[i],
                                                            view),
                                    danger=danger,
                                    plan_probs=_plan_dict(model, out_i, j),
                                    placement_model=_placement_model(),
                                    force_final=bool(force_final),
                                    last_round_in_game=bool(
                                        last_round_in_game),
                                    flags=flags)
    return {
        "available": True, "ev": ev, "steps": [int(i) for i in idx],
        "meta": {"round": int(round_index), "observer": o,
                 "n_ev_steps": len(idx),
                 "model": {"dir": st["model_dir"], "device": st["device"]},
                 "timings": {"load_s": round(st["load_s"], 3),
                             "forward_s": round(t_fwd - t0, 3),
                             "ev_s": round(time.time() - t_fwd, 3),
                             "total_s": round(time.time() - t0, 3),
                             "cache": bool(cached)}},
    }

def build_claim(source, round_index: int, observer: int, step: int, *,
                source_key=None, device: str = "cpu",
                model_dir: str | None = None,
                ev_model: str | None = None,
                placement_model_path: str | None = None,
                kan_effects_path: str | None = None,
                force_final: bool = False, allow_kuikae: bool = True,
                last_round_in_game: bool = False) -> dict:
    """Price the claim/kan decision at one review step (M11.5).

    The cheap window block rides ``build_round``; this function is the
    on-demand pricing lane.  It reuses the per-worker round prefix cache (and
    builds it once if cold), so no second forward is paid on the common path.
    A human ankan/kakan is reconstructed at its pre-kan tsumo state from the
    step's public event prefix.
    """
    from belief import claim_model, calls
    from belief.data import load_round_full, round_source_flags
    from belief.events import decode_round
    from belief.prior import public_view

    from . import claims as C

    t0 = time.time()
    st = _models(device, model_dir, ev_model)
    model, hazard = st["model"], st["hazard"]
    o = int(observer) % 4
    i = int(step)
    ck = _cache_key(source, round_index, o, st["model_dir"],
                    st["device"], st["ev_model"], source_key=source_key)
    cached = _cache_get(ck)
    if cached is None:
        build_round(source, round_index, o, device=device, ev=False,
                    reveal=False, model_dir=model_dir, ev_model=ev_model,
                    source_key=source_key)
        cached = _cache_get(ck)
    if cached is None:
        return {"available": False, "reason": "round prefix unavailable",
                "step": i}
    steps = cached["steps"]
    if not (0 <= i < len(steps)):
        return {"available": False, "reason": "step out of range", "step": i}
    snap = steps[i]
    view = cached["views"][i]
    M = cached["M"][i]
    out = cached["out"]
    actor = snap.get("target_actor")
    if actor is None:
        return {"available": False, "reason": "no pending action", "step": i}
    actor = int(actor)
    placement = _placement_model(placement_model_path)
    ke = _kan_effects(kan_effects_path)
    p_tenpai = _tenpai_vector(out, i, snap, view)
    plan_probs = _plan_dict(model, out, i)
    wall, oya, ev_bytes, _meta, _deltas, _pub = load_round_full(
        source, int(round_index))
    aka, _game_mode = round_source_flags(source)
    events = decode_round(ev_bytes)
    basis = {"allow_kuikae": bool(allow_kuikae),
             "kan_effects": (kan_effects_path or KAN_EFFECTS),
             "placement_model": (placement_model_path or PLACEMENT_MODEL)}
    result = {"available": True, "step": i, "actor": actor,
              "tile": snap.get("target_tile"), "basis": basis}

    if actor != o:
        target = snap.get("target_tile")
        if target is None or int(target) < 0:
            return {"available": False, "reason": "no claim tile", "step": i}
        target = int(target)
        after = C.events_after_step(events, i)
        actual = C.action_from_events(after, o, source=actor,
                                      pending_tile=target)
        post = C.pre_claim_state(snap, actor, target)
        post_view = public_view(post, o)
        Mpost = _post_discard_belief(M, view, post_view,
                                     C._tile34(target), actor, o)
        try:
            legal = calls.legal_claims(post, o, target, source=actor,
                                       allow_kuikae=bool(allow_kuikae))
        except Exception:                  # pragma: no cover - defensive
            legal = []
        result.update({"kind": "claim", "target": target,
                       "tile_name": C._name(target, red=bool(target >= 34)),
                       "tile34": C._tile34(target),
                       "actual": None})
        if not legal:
            result["claim"] = {"available": False,
                               "reason": "no legal chi/pon/kan/ron"}
            result["actual"] = actual
            result["timings"] = {"total_s": round(time.time() - t0, 3),
                                 "cache": True}
            return result
        res = claim_model.decide_claim(
            post, post_view, Mpost, o, hazard, target, actor,
            p_tenpai=p_tenpai, plan_probs=plan_probs,
            placement_model=placement, force_final=bool(force_final),
            allow_kuikae=bool(allow_kuikae), kan_effects=ke,
            last_round_in_game=bool(last_round_in_game))
        res = C.compact_result(res)
        actual_info = _claim_actual(
            res, actual, post, post_view, Mpost, o, actor, hazard,
            p_tenpai=p_tenpai, plan_probs=plan_probs)
        result["claim"] = res
        result["actual"] = actual_info
        result["placement"] = res.get("placement")
        result["timings"] = {"total_s": round(time.time() - t0, 3),
                             "cache": True}
        return result

    # ---------------------------------------------------------------- kan
    since = list(snap.get("events_since_prev") or [])
    actual = C.action_from_events(since[1:] if since else [], o, source=None)
    pre_kan = actual.get("action") in ("ankan", "kakan")
    if not pre_kan:
        tile = snap.get("target_tile")
        ok = tile is not None and int(tile) >= 0
        actual = {"action": "discard", "kind": None,
                  "tile": int(tile) if ok else None,
                  "tile34": C._tile34(tile) if ok else -1,
                  "tile_name": C._name(tile, red=bool(int(tile) >= 34))
                  if ok else None,
                  "consumed": (), "post_discard": None,
                  "post_discard_name": None}
    use_snap, use_view, use_M = snap, view, M
    use_pt, use_plan = p_tenpai, plan_probs
    basis["belief_matrix"] = "current"
    if pre_kan:
        pre = C.pre_kan_snapshot(snap, wall, oya, o, aka=aka)
        if pre is not None:
            use_snap = pre
            use_view, use_M, use_pt, use_plan = _single_state(model, pre, o)
            basis["belief_matrix"] = "pre-kan"
    try:
        res = claim_model.decide_kan(
            use_snap, use_view, use_M, o, hazard,
            p_tenpai=use_pt, plan_probs=use_plan,
            placement_model=placement, force_final=bool(force_final),
            kan_effects=ke, last_round_in_game=bool(last_round_in_game))
    except Exception as exc:               # pragma: no cover - defensive
        return {"available": False, "reason": str(exc), "step": i,
                "kind": "kan"}
    if res.get("available") is False:
        result.update({"kind": "kan", "kan": res, "actual": actual,
                       "timings": {"total_s": round(time.time() - t0, 3),
                                   "cache": True}})
        return result
    res = C.compact_result(res)
    row = None
    if actual.get("action") in ("ankan", "kakan"):
        claim = C.claim_from_event(o, -1, actual["action"],
                                   actual.get("tile"), actual.get("consumed"))
        row = next((r for r in (res.get("kans") or [])
                    if C.same_claim(r.get("claim"), claim)), None)
    objective = res.get("objective_used")

    def _key(r):
        s = _score_row(r, objective)
        return -1e18 if s is None else float(s)

    ranked = sorted([r for r in (res.get("candidates") or [])
                     if r.get("ev") is not None], key=_key, reverse=True)
    rank = None
    if row is not None:
        rank = next((j + 1 for j, r in enumerate(ranked) if r is row), None)
    result.update({
        "kind": "kan",
        "kan": res,
        "actual": {
            "action": actual.get("action"), "kind": actual.get("kind"),
            "tile": actual.get("tile"), "tile_name": actual.get("tile_name"),
            "tile34": actual.get("tile34"),
            "post_discard": actual.get("post_discard"),
            "post_discard_name": actual.get("post_discard_name"),
            "available": row is not None, "row": row, "rank": rank,
            "ev": (row or {}).get("ev"), "best_kind": res.get("action"),
            "margin": res.get("margin"), "objective_used": objective,
            "pre_kan": bool(pre_kan),
        },
        "placement": res.get("placement"),
        "timings": {"total_s": round(time.time() - t0, 3), "cache": True},
    })
    return result


def build_round(source, round_index: int, observer: int, *,
                source_key=None, device: str = "cpu", ev: bool = False,
                safety: bool = True,
                reveal: bool = False, model_dir: str | None = None,
                ev_model: str | None = None,
                force_final: bool = False, last_round_in_game: bool = False,
                flags=None) -> dict:
    """Analyse one round for one observer -> the interface bundle.

    ``source`` is an ``.npz`` path or an in-memory round-array mapping (the
    latter needs ``source_key`` for the per-worker cache).
    Called in a worker process (``nicegui.run.cpu_bound``).  ``ev=False`` is
    the fast mode: beliefs and danger only, no per-candidate discard EV.
    """
    from belief.data import iter_round_steps
    from belief.prior import capacity_prior, public_view

    from . import rounds as R

    t0 = time.time()
    st = _models(device, model_dir, ev_model)
    model, hazard = st["model"], st["hazard"]
    o = int(observer) % 4
    ck = _cache_key(source, round_index, o, st["model_dir"],
                    st["device"], st["ev_model"], source_key=source_key)
    cached = _cache_get(ck)
    if cached is not None:
        steps = cached["steps"]
        views = cached["views"]
        out = cached["out"]
        Ms = cached["M"]
        dangers = cached["danger"]
        facts_all = cached["facts"]
        t_steps = time.time()
        t_forward = t_steps
    else:
        steps = list(iter_round_steps(source,
                                      int(round_index), o))
        if not steps:
            return {"available": False,
                    "reason": "round has no observation points"}
        t_steps = time.time()
        views = [public_view(s, o) for s in steps]
        inp = model.danger_inputs(steps, views)
        out = _forward_padded(model, inp, len(steps))
        t_forward = time.time()
        Ms, dangers, facts_all = [], [], []

    r_all = np.asarray([v["r34"] for v in views], dtype=np.int64)
    from . import claims as C
    rows = []
    n_ev = 0
    for i, (snap, view) in enumerate(zip(steps, views)):
        if cached is not None:
            M = Ms[i]
            facts = facts_all[i]
            danger = dangers[i]
        else:
            M0 = np.asarray(capacity_prior(view), dtype=np.float64)
            M = M0.copy()
            r = r_all[i]
            mask = r > 0
            if mask.any():
                M[mask] = model.project(M0[mask], out["delta"][i][mask],
                                        r[mask],
                                        np.asarray(view["caps"],
                                                   dtype=np.float64))
            facts = R.step_facts(snap, o)
            danger = _danger_block(
                model.danger_from_outputs(out, i, snap, view,
                                          hold_prob=_hold_block(M, view)),
                facts["own"])
            Ms.append(M)
            dangers.append(danger)
            facts_all.append(facts)
        M0 = np.asarray(capacity_prior(view), dtype=np.float64)
        r = r_all[i]
        row = {
            "i": i,
            "step": facts["step"],
            "facts": facts,
            "belief": _belief_block(M, M0, r, int(view["unseen_total"]),
                                    view["caps"]),
            "concepts": _concepts_block(out, i, snap, view),
            "danger": danger,
        }
        # M11.5: cheap rules-only claim/kan window.  Pricing is deliberately
        # lazy (build_claim); this keeps the belief lane free of an EV DP.
        nxt = steps[i + 1] if i + 1 < len(steps) else None
        try:
            if facts["is_own_action"]:
                kw = C.kan_window_summary(snap, o, nxt)
                if kw:
                    row["kan"] = kw
            else:
                cw = C.claim_window_summary(snap, o, nxt)
                if cw:
                    row["claim"] = cw
        except Exception:                      # pragma: no cover - defensive
            pass
        if ev and facts["is_own_action"]:
            row["ev"] = _ev_block(snap, view, M, o, hazard, model,
                                  safety=safety,
                                  p_tenpai=_tenpai_vector(out, i, snap, view),
                                  danger=danger,
                                  placement_model=_placement_model(),
                                  force_final=bool(force_final),
                                  last_round_in_game=bool(
                                      last_round_in_game),
                                  flags=flags)
            n_ev += 1
        rows.append(row)
    t_ev = time.time()
    if cached is None:
        _cache_put(ck, {"steps": steps, "views": views, "out": out,
                        "M": Ms, "danger": dangers, "facts": facts_all,
                        "model_dir": st["model_dir"],
                        "ev_model": st["ev_model"]})

    bundle = {
        "available": True,
        "meta": {
            "source": str(source_key if source_key is not None else source),
            "round": int(round_index),
            "observer": o,
            "n_steps": len(rows),
            "n_ev_steps": n_ev,
            "ev": bool(ev),
            "cache_hit": bool(cached),
            "model": {"dir": st["model_dir"], "device": st["device"],
                      "kind": "hist", "ev_model": st["ev_model"]},
            "timings": {
                "load_s": round(st["load_s"], 3),
                "steps_s": round(t_steps - t0, 3),
                "forward_s": round(t_forward - t_steps, 3),
                "ev_s": round(t_ev - t_forward, 3),
                "total_s": round(t_ev - t0, 3),
            },
        },
        "steps": rows,
    }
    if reveal:
        bundle["reveal"] = _reveal_block(steps, o)
    return bundle
