"""Learn how to combine our exchange feeds so they best track CF Benchmarks' BRTI.

For every settled live window we know Kalshi's official 60 s BRTI average. We regress it
on each exchange's 60 s average mid (non-negative weights summing to ~1) for a few time
offsets, choose the offset with the lowest error, and save the result to
data/proxy_weights.json. Live features (spot and the final-minute observed average) then
use the weighted composite instead of the plain mean.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .config import ROOT

WEIGHTS_PATH = ROOT / "data" / "proxy_weights.json"
SHIFTS = (-3, -2, -1, 0, 1)
SOURCES = ("coinbase", "kraken", "bitstamp")


def window_table(conn, shift: int = 0) -> pd.DataFrame:
    mk = pd.read_sql("SELECT ticker, close_ts, expiration_value AS official FROM markets "
                     "WHERE expiration_value IS NOT NULL AND source='live'", conn)
    rows = []
    for r in mk.itertuples():
        c = int(r.close_ts) + shift
        q = pd.read_sql("SELECT source, AVG((bid+ask)/2) m, COUNT(*) n FROM spot_ticks WHERE ts >= ? AND ts < ? "
                        "GROUP BY source", conn, params=(c - 60, c))
        d = {s: v for s, v, n in q.itertuples(index=False) if n >= 55}
        if all(s in d for s in SOURCES):
            rows.append({"ticker": r.ticker, "official": r.official, **d})
    return pd.DataFrame(rows)


def fit(conn, min_windows: int = 30) -> dict | None:
    best = None
    for sh in SHIFTS:
        t = window_table(conn, sh)
        if len(t) < min_windows:
            return None
        X = t[list(SOURCES)].values
        y = t["official"].values
        # weights on deviations from the plain mean, so the fit is about relative pricing
        base = X.mean(axis=1)
        w, _ = nnls(X, y)
        w = w / w.sum()
        pred = X @ w
        bias = float(np.mean(y - pred))
        mae = float(np.mean(np.abs(y - pred - bias)))
        mae_mean = float(np.mean(np.abs(y - base)))
        if best is None or mae < best["mae"]:
            best = {"shift_s": sh, "weights": dict(zip(SOURCES, w.round(4).tolist())), "bias": round(bias, 3),
                    "mae": round(mae, 3), "mae_plain_mean": round(mae_mean, 3), "n_windows": len(t)}
    return best


def save(res: dict) -> None:
    WEIGHTS_PATH.write_text(json.dumps(res, indent=1), encoding="utf-8")


def load() -> dict | None:
    try:
        return json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
