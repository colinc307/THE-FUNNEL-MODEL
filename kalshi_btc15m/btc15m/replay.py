"""`btc15m replay`: would the current system have made money in the past? And how is it doing live?

History (backtest)
  Replays today's rules on the walk-forward out-of-sample predictions (reports/oos_predictions.*):
  every probability was made by a model trained only on earlier windows, so nothing peeks ahead.
  Disagreement bands are also rebuilt week by week from earlier weeks only.
    * the trade signal in each mode (edge / model / confidence), with the fee gate and the
      disagreement-band gate, plus "no band gate" versions to show what the gate changes
    * the paper strategies (hold to settlement)
    * the taker scalps that only need price data
  Fills: the ask at 1-minute resolution plus 0.5c slippage, taker fee. Not replayable from
  1-minute history: order-flow checks, maker fills, perp / Polymarket inputs (never recorded
  back then). Graded setups and the scalp model have their own walk-forward reports
  (reports/grades_report.md, the "Scalp model" section of reports/scalp_report.md).

Live (since the upgrade)
  The same names, from the paper tables, since the first prediction made by the new system.

Writes reports/performance.md and reports/replay.json (shown on the dashboard).
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Settings
from .fees import fee_per_contract
from .gate import band_of
from .zones import price_action

SLIP = 0.005


def _ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(x) < 2:
        return (float("nan"), float("nan"))
    b = np.random.default_rng(seed).choice(x, size=(n_boot, len(x))).mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(pnl: list[float] | np.ndarray, weeks: pd.Series | None = None) -> dict:
    x = np.asarray(pnl, float)
    if not len(x):
        return {"n": 0}
    lo, hi = _ci(x)
    nn = lambda v: None if not np.isfinite(v) else float(v)   # JSON has no NaN
    out = {"n": int(len(x)), "win_rate": float((x > 0).mean()), "avg_c": 100 * float(x.mean()),
           "lo_c": nn(100 * lo), "hi_c": nn(100 * hi), "total_100": float(100 * x.sum())}
    if weeks is not None and len(weeks) == len(x):
        wk = pd.Series(x).groupby(weeks.to_numpy()).mean()
        out["weeks_up"], out["weeks"] = int((wk > 0).sum()), int(len(wk))
    return out


# ----------------------------------------------------------------- bands without lookahead

def rolling_bands(oos: pd.DataFrame, fee_coef: float) -> dict:
    """{week_start: {band: proven}} using only weeks before each week."""
    d = oos.dropna(subset=["p_lgbm_nomkt", "yes_ask", "yes_bid", "mid", "y"]).copy()
    d["band"] = [band_of(g, s) for g, s in zip(d["p_lgbm_nomkt"] - d["mid"], d["secs_left"])]
    d = d.dropna(subset=["band"]).sort_values(["ticker", "ts"])
    side_yes = d["p_lgbm_nomkt"] > d["mid"]
    d["ask"] = np.where(side_yes, d["yes_ask"], 1 - d["yes_bid"])
    d = d[(d["ask"] > 0.02) & (d["ask"] < 0.98)]
    first = d.groupby(["ticker", "band"], sort=False).head(1).copy()
    won = np.where(first["p_lgbm_nomkt"] > first["mid"], first["y"] == 1, first["y"] == 0)
    first["pnl"] = won.astype(float) - first["ask"] - [fee_per_contract(a, 100, fee_coef) for a in first["ask"]]
    first["week"] = (first["close_ts"] // (7 * 86400)).astype(int)
    out = {}
    for w in sorted(oos["close_ts"].floordiv(7 * 86400).astype(int).unique()):
        past = first[first["week"] < w]
        res = {}
        for b, g in past.groupby("band"):
            lo, _ = _ci(g["pnl"].to_numpy(), n_boot=500)
            res[b] = bool(len(g) >= 100 and lo > 0)
        out[w] = res
    return out


# ----------------------------------------------------------------- signal replay

def replay_signal(oos: pd.DataFrame, s: Settings, mode: str, use_bands: bool, bands: dict) -> pd.DataFrame:
    """First minute per window where today's signal rules (computable from history) all pass."""
    d = oos.sort_values(["ticker", "ts"]).copy()
    mf = d[["p_base", "p_baseline_cal", "p_lgbm_nomkt"]]
    d["p_model"] = mf.mean(axis=1, skipna=True)
    trades = []
    for tk, g in d.groupby("ticker", sort=False):
        prev = None
        for r in g.to_dict("records"):
            p = r["p_model"] if mode == "model" else r["p_market"]   # live champion is the market price
            cand = None
            if np.isfinite(p) and s.signal_min_secs_left <= r["secs_left"] <= s.signal_max_secs_left:
                side = "YES" if p >= 0.5 else "NO"
                p_side = p if side == "YES" else 1 - p
                ask = r["yes_ask"] if side == "YES" else 1 - r["yes_bid"]
                ok = np.isfinite(ask) and ask <= s.signal_max_price and p_side >= s.signal_min_confidence
                if ok and mode == "model":
                    ests = [v for v in (r["p_base"], r["p_baseline_cal"], r["p_lgbm_nomkt"]) if np.isfinite(v)]
                    ok = (len(ests) >= 2 and all((e >= 0.5) == (side == "YES") for e in ests)
                          and float(np.std(ests)) <= s.signal_max_disagreement)
                    ok = ok and price_action(side, r.get("spot"), r.get("strike"), r.get("res_level"),
                                             r.get("sup_level"), r.get("brk_up_ago"), r.get("brk_dn_ago"))[0]
                elif ok:
                    ests = [v for v in (r["p_market"], r["p_base"], r["p_lr"], r["p_lgbm_resid"]) if np.isfinite(v)]
                    ok = len(ests) >= 3 and all((e >= 0.5) == (side == "YES") for e in ests) and float(np.std(ests)) <= s.signal_max_disagreement
                fill = min(ask + SLIP, 0.99) if np.isfinite(ask) else np.nan
                edge = p_side - fill - fee_per_contract(fill, 100, s.taker_fee_coef) if np.isfinite(fill) else -1
                need = max(s.signal_min_edge if mode in ("edge", "model") else 0.0, s.min_edge_after_fees)
                ok = ok and edge >= need
                if ok and mode == "edge":
                    ok = False      # edge mode also needs a model that beats the price: none has
                if ok and use_bands and mode in ("edge", "model"):
                    band = band_of(r["p_lgbm_nomkt"] - r["mid"], r["secs_left"])
                    ok = bool(band) and bands.get(int(r["close_ts"] // (7 * 86400)), {}).get(band, False)
                cand = side if ok else None
            if cand and prev == cand:   # stable: the previous minute agreed
                won = (r["y"] == 1) == (cand == "YES")
                trades.append({"ticker": tk, "close_ts": r["close_ts"], "side": cand, "price": fill,
                               "pnl": float(won) - fill - fee_per_contract(fill, 100, s.taker_fee_coef)})
                break
            prev = cand
    return pd.DataFrame(trades)


def replay_paper(oos: pd.DataFrame, s: Settings) -> dict:
    from .paper import DEFAULT_STRATEGIES
    out = {}
    d = oos.sort_values(["ticker", "ts"])
    for st in DEFAULT_STRATEGIES:
        if st.model_col not in d or st.follow_signal:
            continue
        rows = []
        for tk, g in d.groupby("ticker", sort=False):
            for r in g.to_dict("records"):
                p = r[st.model_col]
                if not np.isfinite(p) or not (st.min_secs_left <= r["secs_left"] <= st.max_secs_left):
                    continue
                best = None
                for side, ps, ask in (("YES", p, r["yes_ask"]), ("NO", 1 - p, 1 - r["yes_bid"])):
                    if not np.isfinite(ask) or not (st.min_price <= ask <= st.max_price):
                        continue
                    fill = min(ask + SLIP, 0.99)
                    e = ps - fill - fee_per_contract(fill, 100, s.taker_fee_coef)
                    if e > max(st.threshold, s.min_edge_after_fees) and (best is None or e > best[2]):
                        best = (side, fill, e)
                if best:
                    won = (r["y"] == 1) == (best[0] == "YES")
                    rows.append({"close_ts": r["close_ts"],
                                 "pnl": float(won) - best[1] - fee_per_contract(best[1], 100, s.taker_fee_coef)})
                    break
        t = pd.DataFrame(rows)
        out[st.name] = summarize(t["pnl"], t["close_ts"] // (7 * 86400)) if len(t) else {"n": 0}
    return out


def replay_scalps(oos: pd.DataFrame) -> dict:
    from .scalp import LIVE_SCALPS, simulate
    d = oos.copy()
    d["p_model"] = d[["p_base", "p_baseline_cal", "p_lgbm_nomkt"]].mean(axis=1, skipna=True)
    out = {}
    for r in LIVE_SCALPS:
        if r.maker or r.direction in ("scalp_model", "grade"):
            continue
        t = simulate(d, r, slippage=SLIP)
        if t.empty:
            out[r.name] = {"n": 0}
            continue
        wk = t["ticker"].map(d.groupby("ticker")["close_ts"].first()) // (7 * 86400)
        out[r.name] = summarize(t["pnl_per_contract"], wk)
    return out


# ----------------------------------------------------------------- live since the upgrade

def live_since(conn) -> tuple[float | None, dict]:
    try:
        r = conn.execute("SELECT MIN(ts) FROM predictions WHERE disagree_band IS NOT NULL OR perp_basis IS NOT NULL "
                         "OR iv_ratio IS NOT NULL").fetchone()
    except Exception:  # noqa: BLE001 - database from before the upgrade
        return None, {}
    since = r[0]
    if since is None:
        return None, {}
    out = {}
    from .paper import PAPER_SCHEMA
    conn.executescript(PAPER_SCHEMA)
    for name, in conn.execute("SELECT DISTINCT strategy FROM paper_trades WHERE ts >= ?", (since,)).fetchall():
        x = [v[0] / v[1] for v in conn.execute("SELECT pnl, contracts FROM paper_trades WHERE strategy=? AND ts >= ? "
                                               "AND pnl IS NOT NULL AND contracts > 0", (name, since))]
        out[name] = summarize(x)
    try:
        for name, in conn.execute("SELECT DISTINCT strategy FROM paper_scalps WHERE entry_ts >= ?", (since,)).fetchall():
            x = [v[0] for v in conn.execute("SELECT pnl / qty FROM paper_scalps WHERE strategy=? AND entry_ts >= ? "
                                            "AND exit_ts IS NOT NULL AND qty > 0", (name, since))]
            out[name] = summarize(x)
    except Exception:  # noqa: BLE001 - no scalps table yet
        pass
    from .paper import DEFAULT_STRATEGIES
    from .scalp import LIVE_SCALPS
    active = {st.name for st in DEFAULT_STRATEGIES} | {r.name for r in LIVE_SCALPS}
    return since, {k: v for k, v in out.items() if k in active}   # retired strategies drop out


# ----------------------------------------------------------------- report

def run(conn, s: Settings, reports_dir: str) -> dict:
    from .scalp import load_oos
    oos = load_oos(reports_dir)
    bands = rolling_bands(oos, s.taker_fee_coef)
    sig = {}
    for mode, gate_ in (("model", True), ("model", False), ("confidence", False), ("edge", True)):
        t = replay_signal(oos, s, mode, gate_, bands)
        key = f"signal_{mode}" + ("" if gate_ or mode == "confidence" else "_no_band_gate")
        sig[key] = summarize(t["pnl"], t["close_ts"] // (7 * 86400)) if len(t) else {"n": 0}
    res = {"made_at": time.time(), "windows": int(oos["ticker"].nunique()), "mode": s.signal_mode,
           "from": float(oos["close_ts"].min()), "to": float(oos["close_ts"].max()),
           "signals": sig, "paper": replay_paper(oos, s), "scalps": replay_scalps(oos)}
    since, live = live_since(conn)
    res["live_since"], res["live"] = since, live
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    Path(reports_dir, "replay.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    write(res, Path(reports_dir, "performance.md"))
    return res


def _row(name: str, r: dict, live: dict | None) -> str:
    f = lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.2f}"
    h = (f"{r['n']} | {r['win_rate']:.0%} | {f(r['avg_c'])} [{f(r['lo_c'])}, {f(r['hi_c'])}] | "
         f"{r.get('weeks_up', '')}/{r.get('weeks', '')}" if r.get("n") else "0 | | | ")
    lv = (f"{live['n']} | {f(live['avg_c'])}" + (f" [{f(live['lo_c'])}, {f(live['hi_c'])}]" if live["n"] > 1 else "")
          if live and live.get("n") else "0 | ")
    return f"| {name} | {h} | {lv} |"


def write(res: dict, path: Path) -> None:
    day = lambda t: time.strftime("%Y-%m-%d", time.gmtime(t)) if t else "n/a"
    live = res.get("live") or {}
    L = ["# How would today's system have done? (and how is it doing live)", "",
         f"History: {res['windows']} windows, {day(res['from'])} to {day(res['to'])}, walk-forward out-of-sample "
         "(models trained only on earlier windows; disagreement bands rebuilt each week from earlier weeks). "
         "Entry at the ask + 0.5c slippage, taker fee, one trade per window, 100 contracts. "
         f"Live: since the upgrade ({day(res.get('live_since'))}).", "",
         "| strategy | backtest trades | win rate | ¢/contract [95% CI] | winning weeks | live trades | live ¢/contract [95% CI] |",
         "|---|---|---|---|---|---|---|"]
    L.append("| **Trade signal** | | | | | | |")
    names = {"signal_model": "signal, model mode (fee + band gates)",
             "signal_model_no_band_gate": "signal, model mode, no band gate",
             "signal_confidence": "signal, confidence mode", "signal_edge": "signal, edge mode (default)"}
    for k, r in res["signals"].items():
        L.append(_row(names.get(k, k), r, live.get("signal") if k == f"signal_{res.get('mode', 'edge')}" else None))
    L.append("| **Paper strategies (hold to settlement)** | | | | | | |")
    for k, r in res["paper"].items():
        L.append(_row(k, r, live.get(k)))
    L.append("| **Scalps (taker, price-only)** | | | | | | |")
    for k, r in res["scalps"].items():
        L.append(_row(k, r, live.get(k)))
    extra = sorted(set(live) - set(res["paper"]) - set(res["scalps"]) - {"signal"})
    if extra:
        L.append("| **Live only (no history to replay)** | | | | | | |")
        for k in extra:
            L.append(_row(k, {"n": 0}, live[k]))
    L += ["", "How to read it: a strategy has an edge only if its whole 95% interval is above 0, it wins in most "
          "weeks, and live results land inside the backtest interval. Edge mode never trades in the replay "
          "because no model has beaten the Kalshi price out-of-sample, which is also why it rarely says BUY live.",
          "", "Not in the replay: order-flow checks and grade-A confidence (not in 1-minute history), maker fills, "
          "perp and Polymarket inputs (not recorded back then). Graded setups: reports/grades_report.md. "
          "Scalp model: the walk-forward section of reports/scalp_report.md."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
