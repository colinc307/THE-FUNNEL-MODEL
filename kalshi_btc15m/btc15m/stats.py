"""Daily scoreboard: how every model and every paper strategy did, day by day (UTC days).

model_daily   : per model and day, over live windows that settled that day
                - hit rate of its UP/DOWN call 10, 5 and 1 minute before close
                - Brier score over all its 5-second predictions, and the difference vs the
                  Kalshi price (negative = better than the market)
strategy_daily: per paper strategy (hold-to-settlement and scalps) and day
                - trades closed, wins, losses, take-profit hits, P&L

`refresh()` recomputes every day it can find (cheap, idempotent) and is run by
`btc15m daily` before retraining. `update_weights()` then turns the last 7 days of live
Brier scores of the market-free models into blend weights (models/weights.json), which the
predictor uses for the "model" probability: models that have been more accurate lately count
for more. With no live history the weights are equal.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("market", "market_cal", "base", "baseline_cal", "lr", "lgbm", "lgbm_resid", "lgbm_nomkt", "model")
BLEND = ("base", "baseline_cal", "lgbm_nomkt")       # market-free models blended into p_model

SCHEMA = """
CREATE TABLE IF NOT EXISTS model_daily (
    day TEXT NOT NULL, model TEXT NOT NULL, windows INTEGER, preds INTEGER,
    hit_10m REAL, hit_5m REAL, hit_1m REAL, brier REAL, brier_vs_mkt REAL,
    PRIMARY KEY (day, model)
);
CREATE TABLE IF NOT EXISTS strategy_daily (
    day TEXT NOT NULL, strategy TEXT NOT NULL, kind TEXT, trades INTEGER, wins INTEGER,
    losses INTEGER, tp_hits INTEGER, pnl REAL,
    PRIMARY KEY (day, strategy)
);
"""


def _day(ts) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(float(ts)))


def model_scores(conn) -> pd.DataFrame:
    """One row per (day, model) from live predictions joined to settled results."""
    cols = ", ".join(f"p.p_{m}" for m in MODELS)
    df = pd.read_sql(f"SELECT p.ticker, p.secs_left, {cols}, m.close_ts, m.result FROM predictions p "
                     "JOIN markets m USING(ticker) WHERE m.result IN ('yes','no')", conn)
    if df.empty:
        return pd.DataFrame()
    df["y"] = (df["result"] == "yes").astype(float)
    df["day"] = [_day(t) for t in df["close_ts"]]
    out = []
    for day, g in df.groupby("day"):
        mk = g["p_market"]
        for m in MODELS:
            p = g[f"p_{m}"]
            ok = p.notna()
            if not ok.any():
                continue
            row = {"day": day, "model": m, "windows": int(g.loc[ok, "ticker"].nunique()), "preds": int(ok.sum())}
            for label, lo, hi in (("hit_10m", 540, 660), ("hit_5m", 240, 360), ("hit_1m", 45, 90)):
                s = g[ok & g["secs_left"].between(lo, hi)]
                if s.empty:
                    row[label] = None
                    continue
                last = s.sort_values("secs_left").groupby("ticker").head(1)   # closest to the mark
                row[label] = float(((last[f"p_{m}"] >= 0.5) == (last["y"] == 1)).mean())
            both = ok & mk.notna()
            row["brier"] = float(((p[ok] - g.loc[ok, "y"]) ** 2).mean())
            row["brier_vs_mkt"] = (float(((p[both] - g.loc[both, "y"]) ** 2).mean() - ((mk[both] - g.loc[both, "y"]) ** 2).mean())
                                   if both.any() else None)
            out.append(row)
    return pd.DataFrame(out)


def strategy_scores(conn) -> pd.DataFrame:
    """One row per (day, strategy): closed trades, wins, losses, take-profit hits, P&L."""
    frames = []
    try:
        h = pd.read_sql("SELECT strategy, settled_ts AS t, pnl, NULL AS reason FROM paper_trades "
                        "WHERE pnl IS NOT NULL", conn)
        h["kind"] = "hold"
        frames.append(h)
    except Exception:  # noqa: BLE001 - table may not exist yet
        pass
    try:
        s = pd.read_sql("SELECT strategy, exit_ts AS t, pnl, exit_reason AS reason FROM paper_scalps "
                        "WHERE pnl IS NOT NULL", conn)
        s["kind"] = "scalp"
        frames.append(s)
    except Exception:  # noqa: BLE001
        pass
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty:
        return df
    df["day"] = [_day(t) for t in df["t"]]
    g = df.groupby(["day", "strategy", "kind"])
    return pd.DataFrame({
        "trades": g.size(), "wins": g["pnl"].apply(lambda x: int((x > 0).sum())),
        "losses": g["pnl"].apply(lambda x: int((x <= 0).sum())),
        "tp_hits": g["reason"].apply(lambda x: int((x == "take_profit").sum())), "pnl": g["pnl"].sum(),
    }).reset_index()


def refresh(conn) -> tuple[pd.DataFrame, pd.DataFrame]:
    conn.executescript(SCHEMA)
    ms, ss = model_scores(conn), strategy_scores(conn)
    for df, table in ((ms, "model_daily"), (ss, "strategy_daily")):
        if df.empty:
            continue
        cols = list(df.columns)
        conn.executemany(f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                         [tuple(None if (isinstance(v, float) and math.isnan(v)) else v for v in r)
                          for r in df.itertuples(index=False)])
    conn.commit()
    return ms, ss


def update_weights(conn, models_dir: str, days: int = 7, k: float = 400.0) -> dict:
    """Blend weights for the market-free models from their recent live Brier (lower = better).
    w_i ∝ exp(-k * (brier_i - best)); k=400 means 0.005 worse Brier ≈ 7x less weight."""
    conn.executescript(SCHEMA)
    cutoff = _day(time.time() - days * 86400)
    rows = conn.execute(
        f"SELECT model, SUM(brier * preds) / SUM(preds) b, SUM(preds) n FROM model_daily "
        f"WHERE day >= ? AND model IN ({','.join('?' * len(BLEND))}) GROUP BY model", (cutoff, *BLEND)).fetchall()
    scores = {r[0]: r[1] for r in rows if r[1] is not None and (r[2] or 0) >= 500}
    if not scores:
        w = {m: 1.0 / len(BLEND) for m in BLEND}
        basis = "equal (not enough live history yet)"
    else:
        best = min(scores.values())
        raw = {m: math.exp(-k * (scores[m] - best)) for m in scores}
        tot = sum(raw.values())
        w = {m: raw[m] / tot for m in raw}
        basis = f"live Brier, last {days} days: " + ", ".join(f"{m} {scores[m]:.4f}" for m in sorted(scores))
    out = {"weights": w, "basis": basis, "updated": time.time()}
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    (Path(models_dir) / "weights.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def blend(pred: dict, weights: dict | None) -> float | None:
    """Performance-weighted p_model from the market-free models that are available."""
    w = (weights or {}).get("weights") or {m: 1.0 for m in BLEND}
    num = den = 0.0
    for m, wi in w.items():
        p = pred.get(f"p_{m}")
        if p is not None and np.isfinite(p) and wi > 0:
            num, den = num + wi * p, den + wi
    return num / den if den > 0 else None


def history(conn, days: int = 14) -> dict:
    """For the dashboard: last `days` of the scoreboard plus all-time strategy totals."""
    conn.executescript(SCHEMA)
    cutoff = _day(time.time() - days * 86400)
    md = [dict(r) for r in conn.execute("SELECT * FROM model_daily WHERE day >= ? ORDER BY day", (cutoff,))]
    sd = [dict(r) for r in conn.execute("SELECT * FROM strategy_daily WHERE day >= ? ORDER BY day", (cutoff,))]
    return {"models": md, "strategies": sd}
