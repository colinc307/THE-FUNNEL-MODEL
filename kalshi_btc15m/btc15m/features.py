"""Feature construction shared by training, backtest and live prediction.

Both data paths (1-min backfill candles and live recorder data) are reduced to the same
representation before features are computed:

  * a 1-minute spot series (close, high, low) indexed by minute END time
  * "decision rows": (ts, ticker, strike, close_ts, spot_at_ts, yes_bid, yes_ask, ...)

Every feature at time ts uses only spot data at or before ts, so there is no lookahead.
Volatilities are per-second log-vols (sigma_s): a 1-minute std r gives r / sqrt(60).
"""
from __future__ import annotations

import math
import sqlite3

import numpy as np
import pandas as pd

from . import confluence, inputs, zones

LN2 = math.log(2)
VOL_FLOOR = 2e-6  # per-second log-vol floor (~0.03%/min) to avoid divide-by-zero in dead tape


# ---------------------------------------------------------------- 1-minute spot series

def minute_features(spot: pd.DataFrame) -> pd.DataFrame:
    """Rolling features on a 1-min spot frame with columns close/high/low indexed by minute-end ts.

    Row at minute-end T uses bars ending at or before T only.
    """
    s = spot.sort_index().copy()
    s = s[~s.index.duplicated(keep="last")]
    full = pd.RangeIndex(int(s.index.min()), int(s.index.max()) + 60, 60)
    s = s.reindex(full)
    s["close"] = s["close"].ffill(limit=5)
    r = np.log(s["close"]).diff()
    pk = (np.log(s["high"] / s["low"]) ** 2) / (4 * LN2)  # Parkinson per-minute variance
    out = pd.DataFrame(index=s.index)
    out["close"] = s["close"]
    out["sig1"] = np.sqrt(pk / 60)                            # last bar's range
    # close-to-close vol needs enough bars to mean anything (3 returns is pure noise)
    for w, mp in ((5, 5), (15, 10), (60, 30)):
        out[f"sig{w}"] = r.rolling(w, min_periods=mp).std() / math.sqrt(60)
    # range (Parkinson) vol is far more stable with few bars
    out["sig_pk15"] = np.sqrt(pk.rolling(15, min_periods=3).mean() / 60)
    for c in ("sig1", "sig5", "sig15", "sig60", "sig_pk15"):
        out[c] = out[c].clip(lower=VOL_FLOOR)
    # buying-pressure proxy available in all history: where each bar closes inside its range
    # (+1 = closed at the high, -1 = at the low), averaged over the last 3 / 5 minutes
    rng = s["high"] - s["low"]
    clv = ((s["close"] - s["low"]) - (s["high"] - s["close"])) / rng.where(rng > 0)
    clv = clv.fillna(0.0).where(s["high"].notna())
    out["clv3"] = clv.rolling(3, min_periods=2).mean()
    out["clv5"] = clv.rolling(5, min_periods=3).mean()
    return out


def backfill_spot_minutes(conn: sqlite3.Connection, since: float | None = None) -> pd.DataFrame:
    """Composite 1-min bars from spot_candles; index = minute END (bar start + 60)."""
    q, params = "SELECT ts, source, high, low, close FROM spot_candles", ()
    if since is not None:
        q, params = q + " WHERE ts >= ?", (int(since) - 60,)
    df = pd.read_sql(q, conn, params=params)
    if df.empty:
        return pd.DataFrame(columns=["close", "high", "low"])
    g = df.groupby("ts").agg(close=("close", "mean"), high=("high", "mean"), low=("low", "mean"))
    g.index = g.index + 60
    return g


def live_spot_minutes(conn: sqlite3.Connection, since: float | None = None) -> pd.DataFrame:
    """Same shape as backfill_spot_minutes, built from the 1 s composite."""
    q = "SELECT ts, mean_mid FROM composite WHERE mean_mid IS NOT NULL"
    params: tuple = ()
    if since is not None:
        q += " AND ts >= ?"
        params = (int(since),)
    c = pd.read_sql(q, conn, params=params)
    if c.empty:
        return pd.DataFrame(columns=["close", "high", "low"])
    c["mend"] = (c["ts"] // 60 + 1) * 60  # second ts belongs to the minute ending at mend
    # a sample at exactly hh:mm:00 closes the previous minute
    c.loc[c["ts"] % 60 == 0, "mend"] = c["ts"]
    g = c.groupby("mend").agg(close=("mean_mid", "last"), high=("mean_mid", "max"), low=("mean_mid", "min"))
    # minutes before the recorder started (warm-up) come from 1-min exchange candles
    bf = backfill_spot_minutes(conn, since=since)
    if not bf.empty:
        first_live = g.index.min()
        g = pd.concat([bf[bf.index < first_live], g]).sort_index()
    return g


# ---------------------------------------------------------------- settlement baseline

def baseline_prob(spot, strike, secs_left, sigma_s, obs_avg=None, avg_window=60.0):
    """P(60 s average of the index >= strike) under driftless Brownian motion.

    Let X = spot now, tau = seconds to close, s = X * sigma_s (dollar vol per sqrt second).
      tau >= 60 : A - X ~ N(0, s^2 * (tau - 40))      [ (tau-60) of free path + 60/3 averaging ]
      tau <  60 : the first (60 - tau) seconds of the average are already observed (obs_avg);
                  A = ((60-tau)*obs + tau*M)/60 with Var(M) = s^2 tau / 3
                  => mean ((60-tau)*obs + tau*X)/60, var s^2 tau^3 / (3 * 60^2)
    Vectorised over numpy arrays.
    """
    X = np.asarray(spot, float)
    K = np.asarray(strike, float)
    tau = np.clip(np.asarray(secs_left, float), 0.0, None)
    s = X * np.asarray(sigma_s, float)
    W = avg_window
    var_far = s ** 2 * np.maximum(tau - W * 2 / 3, 1e-9)
    mean = X.copy()
    var = var_far
    if obs_avg is not None:
        O = np.asarray(obs_avg, float)
        near = (tau < W) & np.isfinite(O)
        mean = np.where(near, ((W - tau) * O + tau * X) / W, X)
        var = np.where(near, s ** 2 * tau ** 3 / (3 * W ** 2), var_far)
    sd = np.sqrt(np.maximum(var, 1e-12))
    z = (mean - K) / sd
    from scipy.special import ndtr  # scipy ships with scikit-learn
    return ndtr(z), z


# ---------------------------------------------------------------- decision rows

def _attach_minute_feats(rows: pd.DataFrame, mf: pd.DataFrame) -> pd.DataFrame:
    """Join features of the last COMPLETED minute at or before each row ts."""
    rows = rows.sort_values("ts").copy()
    rows["mkey"] = (rows["ts"] // 60 * 60).astype("int64")
    m = mf.copy()
    m.index = m.index.astype("int64")
    m = m.rename_axis("mkey").reset_index()
    m = m.rename(columns={"close": "close_m"})
    rows = pd.merge_asof(rows.sort_values("mkey"), m.sort_values("mkey"), on="mkey", direction="backward")
    # momentum vs spot k minutes ago (minute closes; minute series is indexed by end time)
    closes = mf["close"]
    for k in (1, 5, 15):  # 1 h / 4 h / 24 h trend tested 2026-12-04: no out-of-sample value
        ref = closes.reindex((rows["mkey"] - 60 * k).values).values  # close k min before mkey
        rows[f"mom{k}"] = np.log(rows["spot"].values / ref)
    return rows


def robust_sigma(d: pd.DataFrame) -> pd.Series:
    """Volatility used by the baseline: RMS of 15-min close-to-close and 15-min range vol,
    falling back to whichever exists, then to the last bar's range."""
    a, b = d["sig15"], d["sig_pk15"]
    both = np.sqrt((a ** 2 + b ** 2) / 2)
    return both.fillna(b).fillna(a).fillna(d["sig5"]).fillna(d["sig1"])


NUMERIC_COLS = ("ts", "close_ts", "open_ts", "strike", "spot", "yes_bid", "yes_ask", "yes_bid_size",
                "no_bid_size", "volume", "obs_avg")


def _numeric(d: pd.DataFrame) -> pd.DataFrame:
    """SQLite NULLs (e.g. an empty side of the Kalshi book near close) make pandas read a column
    as `object` when no row has a number, and numpy maths on object columns fails. Force floats."""
    for c in NUMERIC_COLS:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def finish_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived features common to every source. Expects: ts, close_ts, strike, spot, sig*, mom*,
    yes_bid, yes_ask (optional obs_avg)."""
    d = _numeric(df.copy())
    d["secs_left"] = d["close_ts"] - d["ts"]
    d["dist"] = d["spot"] - d["strike"]
    d["dist_pct"] = d["dist"] / d["strike"] * 100
    d["sigma"] = robust_sigma(d)
    obs = d["obs_avg"] if "obs_avg" in d else None
    d["p_base"], d["z_base"] = baseline_prob(d["spot"], d["strike"], d["secs_left"], d["sigma"], obs)
    # market
    yb, ya = d["yes_bid"], d["yes_ask"]
    d["mid"] = (yb + ya) / 2
    d["spread"] = ya - yb
    d["mkt_valid"] = yb.notna() & ya.notna() & (yb > 0) & (ya < 1) & (d["spread"] <= 0.10) & (d["spread"] >= 0)
    # normalised momentum: move in units of expected move over that horizon
    for k in (1, 5, 15):
        if f"mom{k}" in d:
            d[f"zmom{k}"] = d[f"mom{k}"] / (d["sigma"] * math.sqrt(60 * k))
    # live data can be shorter than the long lookbacks right after start-up
    d["sig15"] = d["sig15"].fillna(d["sig5"])
    d["sig60"] = d["sig60"].fillna(d["sig15"])
    d["vol_ratio"] = np.log(d["sig5"] / d["sig60"])
    # regime-proof vol shape: short-term vol relative to the 60-min level (levels themselves
    # change several-fold between calm and crash regimes and would not generalise)
    d["vr_sig1"] = np.log(d["sig1"] / d["sig60"])
    d["vr_sig15"] = np.log(d["sig15"] / d["sig60"])
    d["vr_pk15"] = np.log(d["sig_pk15"] / d["sig60"])
    d["dt"] = pd.to_datetime(d["ts"], unit="s", utc=True)
    hr = d["dt"].dt.hour + d["dt"].dt.minute / 60
    d["hour_sin"], d["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    d["dow"] = d["dt"].dt.dayofweek
    d["weekend"] = (d["dow"] >= 5).astype(int)
    eps = 1e-4
    d["logit_mid"] = np.log(d["mid"].clip(eps, 1 - eps) / (1 - d["mid"].clip(eps, 1 - eps)))
    d["logit_base"] = np.log(d["p_base"].clip(eps, 1 - eps) / (1 - d["p_base"].clip(eps, 1 - eps)))
    d = inputs.derive(d)   # perp / implied vol / events / Polymarket (btc15m/inputs.py)
    return zones.add_features(d)


def backfill_rows(conn: sqlite3.Connection) -> pd.DataFrame:
    """One row per (settled window, minute) from backfilled candles."""
    mk = pd.read_sql("SELECT ticker, open_ts, close_ts, floor_strike AS strike, result FROM markets "
                     "WHERE result IS NOT NULL AND floor_strike IS NOT NULL", conn)
    c = pd.read_sql("SELECT ticker, ts, yes_bid_close AS yes_bid, yes_ask_close AS yes_ask, "
                    "volume FROM market_candles", conn)
    if mk.empty or c.empty:
        return pd.DataFrame()
    rows = c.merge(mk, on="ticker")
    rows = rows[(rows["ts"] > rows["open_ts"]) & (rows["ts"] < rows["close_ts"])]
    spot = backfill_spot_minutes(conn)
    mf = minute_features(spot)
    rows["spot"] = mf["close"].reindex(rows["ts"].values).values  # minute close at ts
    rows = rows.dropna(subset=["spot"])
    rows = _attach_minute_feats(rows, mf)
    rows = zones.attach(rows, spot)
    rows = confluence.attach(rows, spot)
    rows["y"] = (rows["result"] == "yes").astype(int)
    rows["obs_avg"] = np.nan  # 1-min data never lands inside the final averaging minute
    rows["source"] = "backfill"
    rows = inputs.attach(conn, rows, live=False)
    return finish_features(rows)


def live_rows(conn: sqlite3.Connection, since: float | None = None, settled_only: bool = True) -> pd.DataFrame:
    """One row per live 5 s snapshot, with live-only order-flow / book features."""
    q = ("SELECT s.ts, s.ticker, s.yes_bid, s.yes_ask, s.yes_bid_size, s.no_bid_size, s.volume, "
         "s.spot_composite AS spot, m.floor_strike AS strike, m.open_ts, m.close_ts, m.result "
         "FROM market_snapshots s JOIN markets m USING(ticker) WHERE s.spot_composite IS NOT NULL "
         "AND m.floor_strike IS NOT NULL")
    if settled_only:
        q += " AND m.result IS NOT NULL"
    params: tuple = ()
    if since is not None:
        q += " AND s.ts >= ?"
        params = (since,)
    rows = pd.read_sql(q, conn, params=params)
    if rows.empty:
        return rows
    rows = _numeric(rows)
    t0 = rows["ts"].min() - 2 * 3600
    mf = minute_features(live_spot_minutes(conn, since=t0))
    rows = _attach_minute_feats(rows, mf)
    rows = add_live_extras(conn, rows, t0)
    spot4 = live_spot_minutes(conn, since=rows["ts"].min() - 4 * 3600)
    rows = zones.attach(rows, spot4)
    rows = confluence.attach(rows, spot4)
    rows["y"] = np.where(rows["result"].isna(), np.nan, (rows["result"] == "yes").astype(float))
    rows["source"] = "live"
    rows = inputs.attach(conn, rows, live=True)
    return finish_features(rows)


def add_live_extras(conn: sqlite3.Connection, rows: pd.DataFrame, t0: float) -> pd.DataFrame:
    """Order flow (taker buy vs sell), spot book imbalance, Kalshi book imbalance, and the
    already-observed part of the settlement average (final minute)."""
    st = pd.read_sql("SELECT ts, SUM(buy_vol) b, SUM(sell_vol) s, SUM(bid_depth) bd, SUM(ask_depth) ad "
                     "FROM spot_ticks WHERE ts >= ? GROUP BY ts", conn, params=(int(t0),))
    comp = pd.read_sql("SELECT ts, mean_mid FROM composite WHERE ts >= ?", conn, params=(int(t0),))
    rows = rows.copy()
    shift = 0
    from . import proxy
    pw = proxy.load()
    if pw:  # learned BRTI proxy: weighted exchange mids + bias (see proxy.py)
        tk = pd.read_sql("SELECT ts, source, (bid+ask)/2 AS mid FROM spot_ticks WHERE ts >= ?",
                         conn, params=(int(rows["ts"].min()) - 120,))
        wide = tk.pivot_table(index="ts", columns="source", values="mid")
        w = pd.Series(pw["weights"])
        cols = [c for c in w.index if c in wide]
        if cols:
            ww = w[cols] / w[cols].sum()
            wc = (wide[cols].mul(ww, axis=1).sum(axis=1, min_count=len(cols)) + pw["bias"]).dropna()
            if len(wc):
                sec = rows["ts"].astype(int)
                adj = wc.reindex(sec.values).values
                rows["spot"] = np.where(np.isfinite(adj), adj, rows["spot"])
                comp = wc.rename("mean_mid").reset_index().rename(columns={"index": "ts"})
                shift = int(pw.get("shift_s", 0))
    if not st.empty:
        st = st.set_index("ts")
        st["have"] = 1.0
        st = st.reindex(pd.RangeIndex(int(st.index.min()), int(st.index.max()) + 1)).fillna(0)
        cb, cs, ch = st["b"].cumsum(), st["s"].cumsum(), st["have"].cumsum()
        sec = rows["ts"].astype(int).clip(st.index.min(), st.index.max())
        for w in (60, 300):
            lo = (sec - w).clip(lower=st.index.min())
            b = cb.reindex(sec).values - cb.reindex(lo).values
            s = cs.reindex(sec).values - cs.reindex(lo).values
            # seconds actually recorded in the window (recorder restarts / outages leave holes)
            cover = (ch.reindex(sec).values - ch.reindex(lo).values) / w
            tot = b + s
            flow = np.where(tot > 0, (b - s) / np.where(tot > 0, tot, 1), 0.0)
            rows[f"flow{w}"] = np.where(cover >= 0.8, flow, np.nan)
            rows[f"vol{w}"] = np.where(cover >= 0.8, tot, np.nan)
        bd = st["bd"].reindex(sec).values
        ad = st["ad"].reindex(sec).values
        rows["book_imb"] = np.where((bd + ad) > 0, (bd - ad) / np.where((bd + ad) > 0, bd + ad, 1), np.nan)
    ys, ns = rows["yes_bid_size"], rows["no_bid_size"]
    rows["kalshi_imb"] = (ys - ns) / (ys + ns)
    # observed part of the settlement average (only meaningful in the final 60 s)
    if not comp.empty:
        cs_ = comp.set_index("ts")["mean_mid"]
        obs = []
        for ts, close in zip(rows["ts"].values, rows["close_ts"].values):
            if close - ts < 60:
                seg = cs_.loc[int(close) - 60 + shift: min(int(ts), int(close) - 1 + shift)]
                obs.append(seg.mean() if len(seg) else np.nan)
            else:
                obs.append(np.nan)
        rows["obs_avg"] = obs
    else:
        rows["obs_avg"] = np.nan
    return rows


# columns used by the ML models (all available in BOTH backfill and live data)
# Only scale-free features: no absolute vol levels or % distances (see docs: regime shift
# on 2026-12-04 pushed those far outside the training range and broke tree models).
ML_FEATURES = [
    "z_base", "logit_base", "logit_mid", "secs_left",
    "vol_ratio", "vr_sig1", "vr_sig15", "vr_pk15",
    "zmom1", "zmom5", "zmom15", "spread",
    "hour_sin", "hour_cos", "weekend",
    # supply/demand zones and breakouts (btc15m/zones.py); `btc15m train` measures their value
    "z_res", "z_sup", "brk_up", "brk_dn", "res_block", "sup_block",
]
# live-only signals, logged now and validated once enough live windows exist
LIVE_FEATURES = ["flow60", "flow300", "book_imb", "kalshi_imb"]
