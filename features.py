"""Phase 2a: per-snapshot features + the Brownian-motion/lognormal baseline.

All features at time t use only data at or before t (no lookahead). The same function
is used offline (model.py/backtest.py) and live (paper.py, dashboard.py).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

import config

VOL_WINDOWS = {"vol_1m": "60s", "vol_5m": "300s", "vol_15m": "900s"}
MOMENTUM = {"mom_1m": 60, "mom_5m": 300}
FEATURE_COLS = ["dist_usd", "dist_pct", "secs_left", "vol_1m", "vol_5m", "vol_15m",
                "mom_1m", "mom_5m", "spread", "mid", "tod_sin", "tod_cos", "dow",
                "baseline_prob"]
SETTLE_AVG_SECONDS = 60.0  # Kalshi settles on the 60-second average of BRTI before close


def realized_vol(ts: pd.Series, spot: pd.Series, window: str) -> pd.Series:
    """Realized volatility per sqrt(second) over a trailing time window.
    sqrt(sum of squared log returns / elapsed seconds) - handles irregular polling."""
    s = pd.DataFrame({"r2": np.log(spot).diff() ** 2, "dt": ts.diff()})
    s.index = pd.to_datetime(ts, unit="s", utc=True)
    s = s.where(s["dt"] < 120)  # ignore returns across recorder outages
    roll = s.rolling(window, min_periods=3).sum()
    vol = np.sqrt(roll["r2"] / roll["dt"])
    return pd.Series(vol.to_numpy(), index=ts.index)


def lagged(ts: pd.Series, values: pd.Series, lag_seconds: float) -> pd.Series:
    """Value as of (ts - lag), using the most recent observation at or before that time."""
    left = pd.DataFrame({"t": ts - lag_seconds, "i": ts.index}).sort_values("t")
    right = pd.DataFrame({"t": ts, "v": values}).dropna().sort_values("t")
    out = pd.merge_asof(left, right, on="t", direction="backward", tolerance=30)
    return pd.Series(out["v"].to_numpy(), index=out["i"].to_numpy()).reindex(ts.index)


def effective_variance(sigma, secs_left):
    """Variance of log(settlement average / spot), treating the final value as the
    60s average: tau > 60s -> sigma^2 (tau - 40); tau <= 60s -> sigma^2 tau^3 / (3*60^2)."""
    tau = np.clip(np.asarray(secs_left, dtype=float), 0.0, None)
    a = SETTLE_AVG_SECONDS
    var_t = np.where(tau > a, tau - a + a / 3.0, tau ** 3 / (3.0 * a * a))
    return np.asarray(sigma, dtype=float) ** 2 * var_t


def baseline_prob(spot, strike, sigma, secs_left):
    """P(settlement >= strike) under driftless lognormal (Brownian motion in log price)."""
    spot, strike = np.asarray(spot, float), np.asarray(strike, float)
    var = effective_variance(sigma, secs_left)
    sd = np.sqrt(np.maximum(var, 1e-18))
    d = (np.log(spot / strike) - 0.5 * var) / sd
    p = norm.cdf(d)
    # When essentially no time/vol remains, the answer is just whether we're at/above target.
    p = np.where(var < 1e-14, (spot >= strike).astype(float), p)
    return np.clip(p, 0.001, 0.999)


def compute_features(snaps: pd.DataFrame) -> pd.DataFrame:
    """snaps: rows from the snapshots table. Returns a copy with feature columns added."""
    df = snaps.sort_values("ts").reset_index(drop=True).copy()
    df = df[df["spot_composite"].notna()].reset_index(drop=True)
    ts, spot = df["ts"], df["spot_composite"]

    for name, win in VOL_WINDOWS.items():
        df[name] = realized_vol(ts, spot, win)
    for name, lag in MOMENTUM.items():
        df[name] = np.log(spot / lagged(ts, spot, lag))

    df["dist_usd"] = spot - df["floor_strike"]
    df["dist_pct"] = df["dist_usd"] / df["floor_strike"]
    df["spread"] = df["yes_ask"] - df["yes_bid"]
    df["mid"] = (df["yes_ask"] + df["yes_bid"]) / 2.0

    local = pd.to_datetime(ts, unit="s", utc=True).dt.tz_convert(config.TIMEZONE)
    hours = local.dt.hour + local.dt.minute / 60.0
    df["hour_et"] = hours
    df["tod_sin"] = np.sin(2 * np.pi * hours / 24.0)
    df["tod_cos"] = np.cos(2 * np.pi * hours / 24.0)
    df["dow"] = local.dt.day_of_week

    # Volatility for the baseline: 5m, falling back to 15m, then 1m, then a typical value.
    sigma = df["vol_5m"].fillna(df["vol_15m"]).fillna(df["vol_1m"])
    sigma = sigma.fillna(sigma.median() if sigma.notna().any() else 1e-4)
    df["sigma"] = sigma.clip(lower=1e-6)
    df["baseline_prob"] = baseline_prob(spot, df["floor_strike"], df["sigma"], df["secs_left"])
    return df


def load_dataset(conn) -> pd.DataFrame:
    """Snapshots with features, joined to official results (label y=1 if settled YES/up)."""
    snaps = pd.read_sql("SELECT * FROM snapshots", conn)
    res = pd.read_sql("SELECT ticker, result FROM results", conn)
    df = compute_features(snaps)
    df = df.merge(res, on="ticker", how="inner")
    df = df[df["result"].isin(["yes", "no"])]
    df = df.dropna(subset=["floor_strike", "yes_bid", "yes_ask", "secs_left"])
    df = df[(df["secs_left"] > 0) & (df["yes_ask"] > 0) & (df["yes_ask"] < 1)]
    df["y"] = (df["result"] == "yes").astype(int)
    return df.sort_values("ts").reset_index(drop=True)
