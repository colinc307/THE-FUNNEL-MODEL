"""`btc15m lag`: how fast does Kalshi reprice after BTC moves?

Fair value = the Brownian baseline P(YES) from spot (recomputed every snapshot). For every sharp
5-second change in fair value, measure how much of it the Kalshi mid has matched k seconds later:

    catch-up(k) = slope of [mid(t+k) - mid(t-5)] on [fair(t) - fair(t-5)]

1.0 = Kalshi fully repriced; a slow climb toward 1.0 means a lag a faster trader could use. If
catch-up is already near its final level at k = 0-2 s, Kalshi reprices within one snapshot and
prediction alone, not speed, would have to carry any edge. Uses the predictor's rows, so it
needs the 1-2 s snapshots recorded since the faster recorder (5 s data gives a coarse answer).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

LAGS = [0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60]


def measure(df: pd.DataFrame, min_move: float = 0.02) -> dict:
    """df: ts, ticker, secs_left, p_base, p_market (one row per snapshot)."""
    xs, ys = [], {k: [] for k in LAGS}
    gaps = []
    for _, g in df.dropna(subset=["p_base", "p_market"]).sort_values("ts").groupby("ticker"):
        if len(g) < 30:
            continue
        t = g["ts"].to_numpy(float)
        gaps.append(np.median(np.diff(t)))
        grid = np.arange(t[0] + 5, t[-1] - 60, 1.0)
        if len(grid) < 10:
            continue
        fair = lambda q: np.interp(q, t, g["p_base"].to_numpy(float))
        mid = lambda q: np.interp(q, t, g["p_market"].to_numpy(float))
        sl = np.interp(grid, t, g["secs_left"].to_numpy(float))
        x = fair(grid) - fair(grid - 5)
        keep = (np.abs(x) >= min_move) & (sl >= 120) & (sl <= 840)
        if not keep.any():
            continue
        gk = grid[keep]
        xs.append(x[keep])
        base = mid(gk - 5)
        for k in LAGS:
            ys[k].append(mid(gk + k) - base)
    if not xs:
        return {"events": 0}
    x = np.concatenate(xs)
    out = {"events": int(len(x)), "snapshot_s": float(np.median(gaps)) if gaps else None, "catch_up": {}}
    for k in LAGS:
        y = np.concatenate(ys[k])
        out["catch_up"][k] = float((x * y).sum() / (x * x).sum())
    final = out["catch_up"][LAGS[-1]]
    half = next((k for k in LAGS if out["catch_up"][k] >= 0.5 * final), None) if final > 0 else None
    out["half_s"] = half
    out["final"] = final
    return out


def report(conn, reports_dir: str, days: float = 3) -> dict:
    df = pd.read_sql("SELECT ts, ticker, secs_left, p_base, p_market FROM predictions WHERE ts > ?",
                     conn, params=(time.time() - days * 86400,))
    r = measure(df)
    r["measured_at"] = time.time()
    r["days"] = days
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    (Path(reports_dir) / "lag.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    L = ["# How fast does Kalshi reprice? (`btc15m lag`)", ""]
    if not r.get("events"):
        L.append("Not enough snapshots yet: run the recorder and predictor for a few hours.")
    else:
        L += [f"{r['events']} sharp fair-value moves (2+ pts in 5 s) over the last {days:.0f} days; snapshots "
              f"every ~{r['snapshot_s']:.1f} s.", "",
              "| seconds after the move | share of the move Kalshi has matched |", "|---|---|"]
        L += [f"| {k} | {v:.0%} |" for k, v in r["catch_up"].items()]
        L += ["", f"Half of the eventual repricing is done by **{r['half_s']} s**." if r["half_s"] is not None
              else "Kalshi did not follow the fair-value moves in this sample.", "",
              "Reading it: if most of the move is matched at 0-2 s, Kalshi reprices about as fast as we can "
              "see it, and only better prediction (not speed) could give an edge. A slow climb over 10-60 s "
              "is a lag that resting orders or faster entries could use. Values above 100% mean Kalshi "
              "overshoots; well below 100% at 60 s means it disagrees with the baseline's fair value."]
    Path(reports_dir, "lag_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return r
