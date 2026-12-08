"""Extra model inputs: perpetual futures, implied volatility, scheduled events, Polymarket.

Raw columns are attached to decision rows here; scale-free features are derived in
features.finish_features (they need the row's volatility). Groups of new features only reach the
live models after `btc15m train` shows, walk-forward, that they lower log loss (model.feature_gate).

  group    features                                   history
  iv       iv_ratio, z_iv                             DVOL backfilled -> whole dataset
  events   mins_to_event, mins_since_event,           computed from the calendar -> whole dataset
           event_in_window, us_session
  perp     perp_basis, perp_lead, perp_zmom1,         live recording only
           perp_flow60, perp_book_imb
  poly     poly_gap                                   live recording only
"""
from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ET = ZoneInfo("America/New_York")
SECS_YEAR = 365 * 86400

GROUPS = {
    "iv": ["iv_ratio", "z_iv"],
    "events": ["mins_to_event", "mins_since_event", "event_in_window", "us_session"],
    "perp": ["perp_basis", "perp_lead", "perp_zmom1", "perp_flow60", "perp_book_imb"],
    "poly": ["poly_gap"],
}
MARKET_FREE_GROUPS = ("iv", "events", "perp")   # poly_gap is measured against the Kalshi price
INPUT_COLS = [f for fs in GROUPS.values() for f in fs]


# ---------------------------------------------------------------- event calendar

def load_events(extra: str | Path | None = None) -> pd.DataFrame:
    """Scheduled events (UTC ts, name, importance) from the bundled calendar plus an optional
    user file with the same columns (time_et,name,importance)."""
    paths = [Path(__file__).parent / "data" / "events.csv"]
    if extra:
        paths.append(Path(extra))
    rows = []
    for p in paths:
        if not p.exists():
            continue
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        for r in csv.DictReader(lines):
            try:
                t = datetime.strptime(r["time_et"].strip(), "%Y-%m-%d %H:%M").replace(tzinfo=ET).timestamp()
                rows.append((t, r["name"].strip(), int(r.get("importance") or 2)))
            except (KeyError, ValueError):
                continue
    df = pd.DataFrame(rows, columns=["ts", "name", "importance"]).drop_duplicates("ts")
    return df.sort_values("ts").reset_index(drop=True)


def event_features(ts: np.ndarray, close_ts: np.ndarray, ev: pd.DataFrame) -> pd.DataFrame:
    """Minutes to the next / since the last high-importance event (capped at 240), whether the
    next one lands before this window closes, and whether US stocks are trading."""
    ts = np.asarray(ts, float)
    close_ts = np.asarray(close_ts, float)
    out = pd.DataFrame(index=range(len(ts)))
    hi = ev[ev["importance"] >= 3]["ts"].to_numpy(float) if len(ev) else np.array([])
    if len(hi):
        i = np.searchsorted(hi, ts, side="right")
        nxt = np.where(i < len(hi), hi[np.minimum(i, len(hi) - 1)], np.inf)
        prv = np.where(i > 0, hi[np.maximum(i - 1, 0)], -np.inf)
        out["mins_to_event"] = np.minimum((nxt - ts) / 60, 240)
        out["mins_since_event"] = np.minimum((ts - prv) / 60, 240)
        out["event_in_window"] = (nxt <= close_ts).astype(float)
        names = ev[ev["importance"] >= 3]["name"].to_numpy()
        out["event_name"] = np.where(i < len(hi), names[np.minimum(i, len(hi) - 1)], None)
    else:
        out["mins_to_event"], out["mins_since_event"], out["event_in_window"] = 240.0, 240.0, 0.0
        out["event_name"] = None
    # US cash session 9:30-16:00 ET on weekdays (the open and close move BTC too)
    dt = pd.to_datetime(ts, unit="s", utc=True).tz_convert(ET)
    mins = dt.hour * 60 + dt.minute
    out["us_session"] = ((dt.dayofweek < 5) & (mins >= 570) & (mins < 960)).astype(float)
    return out


# ---------------------------------------------------------------- attach raw inputs

def attach(conn, rows: pd.DataFrame, live: bool, events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add raw input columns to decision rows (ts, close_ts, open_ts?, spot). Never fails: a
    missing table or empty history leaves NaN, which LightGBM handles and the gate ignores."""
    rows = rows.copy()
    if rows.empty:
        return rows
    ts = rows["ts"].to_numpy(float)
    ev = events if events is not None else load_events(Path(_db_dir(conn)) / "events.csv")
    e = event_features(ts, rows["close_ts"].to_numpy(float), ev)
    for c in e:
        rows[c] = e[c].to_numpy()
    rows["iv_s"] = _dvol_at(conn, ts)
    for c in ("perp_ret_lead", "perp_ret60", "perp_basis", "perp_flow60", "perp_book_imb", "p_poly"):
        rows[c] = np.nan
    if live:
        _perp(conn, rows)
        _poly(conn, rows)
    return rows


def _db_dir(conn) -> str:
    try:
        return str(Path(conn.execute("PRAGMA database_list").fetchone()[2]).parent)
    except Exception:  # noqa: BLE001
        return "."


def _dvol_at(conn, ts: np.ndarray) -> np.ndarray:
    """Per-second implied vol (DVOL / 100 / sqrt(seconds per year)) at each ts, last value within 10 min."""
    try:
        d = pd.read_sql("SELECT ts, value FROM dvol WHERE ts >= ? AND ts <= ? ORDER BY ts", conn,
                        params=(int(ts.min()) - 900, int(ts.max()) + 60))
    except Exception:  # noqa: BLE001
        return np.full(len(ts), np.nan)
    if d.empty:
        return np.full(len(ts), np.nan)
    k = d["ts"].to_numpy(float)
    i = np.searchsorted(k, ts, side="right") - 1
    ok = (i >= 0) & (ts - k[np.maximum(i, 0)] <= 600)
    v = d["value"].to_numpy(float)[np.maximum(i, 0)] / 100 / math.sqrt(SECS_YEAR)
    return np.where(ok, v, np.nan)


def _perp(conn, rows: pd.DataFrame) -> None:
    t0, t1 = int(rows["ts"].min()) - 400, int(rows["ts"].max()) + 1
    try:
        p = pd.read_sql("SELECT ts, source, mid, buy_vol, sell_vol, bid_depth, ask_depth FROM perp_ticks "
                        "WHERE ts >= ? AND ts <= ? AND mid IS NOT NULL", conn, params=(t0, t1))
        c = pd.read_sql("SELECT ts, mean_mid FROM composite WHERE ts >= ? AND ts <= ?", conn, params=(t0, t1))
    except Exception:  # noqa: BLE001
        return
    if p.empty or c.empty:
        return
    # one venue per second: Hyperliquid (USD-ish collateral) first, OKX (USDT) as fallback
    p["rank"] = p["source"].map({"hyperliquid": 0, "okx": 1}).fillna(2)
    p = p.sort_values(["ts", "rank"]).drop_duplicates("ts").set_index("ts")
    idx = pd.RangeIndex(t0, t1 + 1)
    pm = p["mid"].reindex(idx).ffill(limit=5)
    sm = c.set_index("ts")["mean_mid"].reindex(idx).ffill(limit=5)
    bv = p["buy_vol"].reindex(idx).fillna(0).cumsum()
    sv = p["sell_vol"].reindex(idx).fillna(0).cumsum()
    bd, ad = p["bid_depth"].reindex(idx).ffill(limit=5), p["ask_depth"].reindex(idx).ffill(limit=5)
    sec = rows["ts"].astype(int).clip(t0 + 60, t1).to_numpy()
    at = lambda s, off: s.reindex(sec - off).to_numpy(float)
    rows["perp_basis"] = np.log(at(pm, 0) / at(sm, 0)) * 1e4                       # bps
    # perp move over the last 10 s minus spot's move: positive = perp ran ahead upward
    rows["perp_ret_lead"] = np.log(at(pm, 0) / at(pm, 10)) - np.log(at(sm, 0) / at(sm, 10))
    rows["perp_ret60"] = np.log(at(pm, 0) / at(pm, 60))
    b, s = at(bv, 0) - at(bv, 60), at(sv, 0) - at(sv, 60)
    tot = b + s
    rows["perp_flow60"] = np.where(tot > 0, (b - s) / np.where(tot > 0, tot, 1), np.nan)
    d1, d2 = at(bd, 0), at(ad, 0)
    rows["perp_book_imb"] = np.where((d1 + d2) > 0, (d1 - d2) / np.where((d1 + d2) > 0, d1 + d2, 1), np.nan)


def _poly(conn, rows: pd.DataFrame) -> None:
    if "open_ts" not in rows:
        return
    try:
        q = pd.read_sql("SELECT ts, window_start, p_up FROM poly_quotes WHERE ts >= ? AND ts <= ? ORDER BY ts",
                        conn, params=(float(rows["ts"].min()) - 60, float(rows["ts"].max()) + 1))
    except Exception:  # noqa: BLE001
        return
    if q.empty:
        return
    r = rows[["ts", "open_ts"]].copy()
    r["window_start"] = (r["open_ts"] // 900 * 900).astype("int64")
    r["_i"] = np.arange(len(r))
    q["window_start"] = q["window_start"].astype("int64")
    m = pd.merge_asof(r.sort_values("ts"), q.sort_values("ts"), on="ts", by="window_start",
                      direction="backward", tolerance=30)
    rows["p_poly"] = m.sort_values("_i")["p_up"].to_numpy(float)


# ---------------------------------------------------------------- derived (scale-free) features

def derive(d: pd.DataFrame) -> pd.DataFrame:
    """Called from finish_features once `sigma`, `mid`, `secs_left` exist."""
    from .features import baseline_prob
    if "iv_s" in d:
        iv = d["iv_s"]
        d["iv_ratio"] = np.log(d["sigma"] / iv)
        obs = d["obs_avg"] if "obs_avg" in d else None
        _, d["z_iv"] = baseline_prob(d["spot"], d["strike"], d["secs_left"], iv.fillna(d["sigma"]), obs)
        d.loc[iv.isna(), "z_iv"] = np.nan
    if "perp_ret_lead" in d:
        d["perp_lead"] = d["perp_ret_lead"] / (d["sigma"] * math.sqrt(10))
        d["perp_zmom1"] = d["perp_ret60"] / (d["sigma"] * math.sqrt(60))
    if "p_poly" in d:
        d["poly_gap"] = d["p_poly"] - d["mid"]
    for c in INPUT_COLS:
        if c not in d:
            d[c] = np.nan
    return d
