"""A / B / C graded LONG (buy YES) and SHORT (buy NO) setups from stacked confluences.

The confluences come from the setups intraday crypto traders use most (smart-money-concepts
structure, trend filters, momentum, order flow), each measured on 1-minute bars of the
3-exchange composite with no lookahead:

  structure   liquidity sweep (2)   a bar wicks beyond the prior 30-min low/high and closes back
                                    inside: liquidity taken -> reversal the other way
              break of structure (2) a 1-min close through a supply/demand zone (last 3 min)
              fair value gap (1)    3-bar imbalance (bar low above the high two bars back) formed
                                    in the last 10 min and not filled
              zone rejection (1)    a wick into a supply/demand zone that closes back out (3 min)
  trend       EMA trend (1)         EMA9 vs EMA21 on 1-min AND price vs the 45-min EMA agree
              RSI momentum (1)      RSI(14) above 55 and rising / below 45 and falling
  order flow  taker flow (1)        live buyers >= 58% / <= 42% of 1-min taker volume
                                    (history: candle buying pressure)
              CVD divergence (1)    price down over 5 min while 5-min taker flow is net buying
                                    (absorption -> long), or the mirror image (live data only)
  model       market-free lean (1)  the model's P(UP) >= 60% / <= 40%

Score = sum(weight x direction). Grades:
  A: |score| >= 6, a structure confluence (sweep or break) agrees, model not against
  B: |score| >= 4
  C: |score| >= 3
`btc15m train` measures every grade's real hit rate on history (reports/grades_report.md) and the
dashboard shows it next to each call, so a grade means what the data says, not what the theory
promises.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import zones

SIGNAL_COLS = ["sweep_bull", "sweep_bear", "fvg_bull", "fvg_bear", "rej_bull", "rej_bear",
               "ema_trend", "rsi14", "rsi_d3", "lt_dir", "st_dir", "z60", "z3"]
WEIGHTS = {"Liquidity sweep": 2, "Break of structure": 2, "Fair value gap": 1, "Zone rejection": 1,
           "EMA trend": 1, "RSI momentum": 1, "Taker flow": 1, "CVD divergence": 1, "Model lean": 1}


def minute_signals(spot: pd.DataFrame) -> pd.DataFrame:
    """Per-minute confluence flags as of each bar's close. spot: high/low/close, index = minute end."""
    s = spot.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    h, l, c = s["high"], s["low"], s["close"]
    out = pd.DataFrame(index=s.index)
    # liquidity sweep: wick beyond the prior 30-bar extreme, close back inside; recent = last 3 bars
    plo = l.shift(1).rolling(30, min_periods=20).min()
    phi = h.shift(1).rolling(30, min_periods=20).max()
    out["sweep_bull"] = ((l < plo) & (c > plo)).astype(float).rolling(3, min_periods=1).max()
    out["sweep_bear"] = ((h > phi) & (c < phi)).astype(float).rolling(3, min_periods=1).max()
    # fair value gaps: bullish when this bar's low is above the high two bars back
    bull = l > h.shift(2)
    bear = h < l.shift(2)
    bull_lvl = h.shift(2).where(bull).ffill(limit=10)
    bear_lvl = l.shift(2).where(bear).ffill(limit=10)
    out["fvg_bull"] = (bull_lvl.notna() & (c > bull_lvl)).astype(float)
    out["fvg_bear"] = (bear_lvl.notna() & (c < bear_lvl)).astype(float)
    # zone rejection: wick into the nearest zone (as known at the previous bar), close back out
    st, _, _ = zones.scan(s)
    res, sup = st["res_level"].shift(1), st["sup_level"].shift(1)
    out["rej_bear"] = ((h >= res) & (c < res)).astype(float).rolling(3, min_periods=1).max()
    out["rej_bull"] = ((l <= sup) & (c > sup)).astype(float).rolling(3, min_periods=1).max()
    # trend + momentum
    e9, e21, e45 = (c.ewm(span=n, adjust=False, min_periods=n).mean() for n in (9, 21, 45))
    up, dn = (e9 > e21) & (c > e45), (e9 < e21) & (c < e45)
    out["ema_trend"] = np.where(up, 1.0, np.where(dn, -1.0, 0.0))
    out.loc[e45.isna(), "ema_trend"] = np.nan
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    out["rsi14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    out["rsi_d3"] = out["rsi14"] - out["rsi14"].shift(3)
    # multi-timeframe trend: long term = last 60 min, short term = last 3 min, each as a move in
    # units of normal 1-min volatility (z), so "a trend" means the same in calm and wild markets
    r1 = np.log(c).diff()
    vol = r1.rolling(60, min_periods=30).std()
    out["z60"] = np.log(c / c.shift(60)) / (vol * np.sqrt(60))
    out["z3"] = np.log(c / c.shift(3)) / (vol * np.sqrt(3))
    e60 = c.ewm(span=60, adjust=False, min_periods=45).mean()
    lt = np.where((out["z60"] > 0.75) & (c > e60), 1.0, np.where((out["z60"] < -0.75) & (c < e60), -1.0, 0.0))
    st = np.where(out["z3"] > 0.75, 1.0, np.where(out["z3"] < -0.75, -1.0, 0.0))
    out["lt_dir"] = pd.Series(lt, index=out.index).where(out["z60"].notna())
    out["st_dir"] = pd.Series(st, index=out.index).where(out["z3"].notna())
    return out


REGIMES = {
    (1, 1): ("TREND LONG", "long-term up, short-term up",
             "with-trend: longs can be held longer (+20c / reversal exit); shorts are fades"),
    (1, -1): ("PULLBACK", "short-term SHORT inside a long-term LONG",
              "quick short scalp (+10c, tight exit) or wait for the dip to finish for a long"),
    (1, 0): ("UPTREND, PAUSING", "long-term up, short-term flat", "longs on the next push; no short edge"),
    (-1, -1): ("TREND SHORT", "long-term down, short-term down",
               "with-trend: shorts can be held longer (+20c / reversal exit); longs are fades"),
    (-1, 1): ("BOUNCE", "short-term LONG inside a long-term SHORT",
              "quick long scalp (+10c, tight exit) or wait for the bounce to fail for a short"),
    (-1, 0): ("DOWNTREND, PAUSING", "long-term down, short-term flat", "shorts on the next push; no long edge"),
    (0, 1): ("CHOP, PUSHING UP", "no long-term trend, short-term up", "range: fade toward the middle, small targets"),
    (0, -1): ("CHOP, PUSHING DOWN", "no long-term trend, short-term down", "range: fade toward the middle, small targets"),
    (0, 0): ("CHOP", "no clear trend on either timeframe", "small targets only, or stand aside"),
}


def regime(r: dict) -> dict:
    """Short-term vs long-term trend state, e.g. 'short-term LONG inside a long-term SHORT'."""
    lt, st = _f(r.get("lt_dir")), _f(r.get("st_dir"))
    if lt is None or st is None:
        return {"label": None, "lt": None, "st": None, "text": "not enough price history yet", "advice": ""}
    label, text, advice = REGIMES[(int(lt), int(st))]
    return {"label": label, "lt": int(lt), "st": int(st), "z60": _f(r.get("z60")), "z3": _f(r.get("z3")),
            "text": text, "advice": advice}


def attach(rows: pd.DataFrame, spot: pd.DataFrame) -> pd.DataFrame:
    """Join the last COMPLETED minute's confluence flags to each row (same rule as zones.attach)."""
    rows = rows.copy()
    if spot is None or spot.empty or not {"high", "low", "close"} <= set(spot.columns):
        for col in SIGNAL_COLS:
            rows[col] = np.nan
        return rows
    sig = minute_signals(spot)
    sig.index = sig.index.astype("int64")
    sig = sig.rename_axis("ckey").reset_index()
    rows["ckey"] = (rows["ts"] // 60 * 60).astype("int64")
    rows = pd.merge_asof(rows.sort_values("ckey"), sig.sort_values("ckey"), on="ckey", direction="backward")
    return rows.drop(columns="ckey")


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def grade(r: dict) -> dict:
    """Score the confluences in row `r` (backtest row or live prediction).
    Returns direction (LONG / SHORT / None), grade (A / B / C / None), score and the reasons."""
    items = []                                     # (name, direction +1/-1/0, text)

    def add(name, d, text):
        items.append((name, d, text))

    sb, sr = _f(r.get("sweep_bull")) or 0, _f(r.get("sweep_bear")) or 0
    add("Liquidity sweep", (sb > 0) - (sr > 0),
        "swept the 30-min low and closed back above" if sb > sr else
        "swept the 30-min high and closed back below" if sr > sb else "no sweep in the last 3 min")
    up_ago, dn_ago = _f(r.get("brk_up_ago")), _f(r.get("brk_dn_ago"))
    bu = up_ago is not None and up_ago <= 180
    bd = dn_ago is not None and dn_ago <= 180
    if bu and bd:
        bu, bd = up_ago < dn_ago, dn_ago < up_ago
    add("Break of structure", bu - bd, "closed above a supply zone" if bu else
        "closed below a demand zone" if bd else "no zone broken in the last 3 min")
    fb, fs = _f(r.get("fvg_bull")) or 0, _f(r.get("fvg_bear")) or 0
    add("Fair value gap", (fb > 0) - (fs > 0), "unfilled bullish gap below price" if fb > fs else
        "unfilled bearish gap above price" if fs > fb else "no open gap")
    rb, rr = _f(r.get("rej_bull")) or 0, _f(r.get("rej_bear")) or 0
    add("Zone rejection", (rb > 0) - (rr > 0), "wick into demand rejected" if rb > rr else
        "wick into supply rejected" if rr > rb else "no rejection")
    et = _f(r.get("ema_trend"))
    add("EMA trend", int(et or 0), "EMA9 > EMA21, above 45-min EMA" if et == 1 else
        "EMA9 < EMA21, below 45-min EMA" if et == -1 else "mixed trend")
    rsi, rd = _f(r.get("rsi14")), _f(r.get("rsi_d3"))
    rdir = 0 if rsi is None or rd is None else (1 if rsi > 55 and rd > 0 else -1 if rsi < 45 and rd < 0 else 0)
    add("RSI momentum", rdir, f"RSI {rsi:.0f} ({'rising' if (rd or 0) > 0 else 'falling'})" if rsi is not None else "n/a")
    b1 = _f(r.get("buyers_1m"))
    if b1 is not None:
        fdir = 1 if b1 >= 0.58 else -1 if b1 <= 0.42 else 0
        ftxt = f"buyers {b1:.0%} of 1-min taker volume"
    else:
        cl = _f(r.get("clv3"))
        fdir = 0 if cl is None else (1 if cl >= 0.3 else -1 if cl <= -0.3 else 0)
        ftxt = "candle buying pressure" if fdir > 0 else "candle selling pressure" if fdir < 0 else "flow balanced"
    add("Taker flow", fdir, ftxt)
    f5 = _f(r.get("flow300"))
    if f5 is None and _f(r.get("buyers_5m")) is not None:
        f5 = 2 * _f(r.get("buyers_5m")) - 1
    m5 = _f(r.get("zmom5"))
    cdir = 0 if f5 is None or m5 is None else (1 if m5 < -0.5 and f5 > 0.15 else -1 if m5 > 0.5 and f5 < -0.15 else 0)
    add("CVD divergence", cdir, "price falling but buyers absorbing" if cdir > 0 else
        "price rising but sellers absorbing" if cdir < 0 else "no divergence")
    p = _f(r.get("p_model"))
    if p is None:
        p = _f(r.get("p_base"))
    mdir = 0 if p is None else (1 if p >= 0.6 else -1 if p <= 0.4 else 0)
    add("Model lean", mdir, f"market-free P(UP) {p:.0%}" if p is not None else "n/a")

    score = sum(WEIGHTS[n] * d for n, d, _ in items)
    direction = "LONG" if score > 0 else "SHORT" if score < 0 else None
    sgn = 1 if score > 0 else -1
    structure = any(n in ("Liquidity sweep", "Break of structure") and d == sgn for n, d, _ in items)
    model_against = mdir == -sgn
    a = abs(score)
    g = ("A" if a >= 6 and structure and not model_against else "B" if a >= 4 else "C" if a >= 3 else None)
    return {"direction": direction if g else None, "grade": g, "score": score,
            "reasons": [{"name": n, "dir": d, "text": t, "weight": WEIGHTS[n]} for n, d, t in items]}


# ----------------------------- validation -----------------------------

def evaluate(df: pd.DataFrame, reports_dir: str, models_dir: str) -> dict:
    """For each window, the FIRST moment (4-14 min left) each grade fires, and what happened:
    settlement direction, +10c swing on the side bought (sold at the bid), and profit per contract
    after fees holding to settlement and with the +10c swing exit."""
    from .fees import fee_per_contract
    from .scalp_model import _outcome
    rows = []
    for tk, g in df.sort_values(["ticker", "ts"]).groupby("ticker", sort=False):
        recs = g.to_dict("records")
        seen = set()
        for i, r in enumerate(recs):
            if not (240 <= r["secs_left"] <= 840):
                continue
            res = grade(r)
            if not res["grade"] or (res["grade"], res["direction"]) in seen:
                continue
            seen.add((res["grade"], res["direction"]))
            side = "YES" if res["direction"] == "LONG" else "NO"
            ask = r["yes_ask"] if side == "YES" else (None if pd.isna(r["yes_bid"]) else 1 - r["yes_bid"])
            if ask is None or pd.isna(ask) or not 0.01 <= ask <= 0.99:
                continue
            won = (r["y"] == 1) == (side == "YES")
            hit, swing = _outcome(side, ask, min(ask + 0.10, 0.99), recs[i + 1:], r["y"])
            rows.append({"grade": res["grade"], "direction": res["direction"], "ask": ask, "won": won,
                         "hold": float(won) - ask - fee_per_contract(ask, 100), "swing_hit": hit, "swing": swing})
    t = pd.DataFrame(rows)
    summary = {}
    lines = ["# Graded setups (A / B / C) on history", "",
             "First time each grade fires in a window (4-14 min left). 'Right' = settled in the called "
             "direction. '+10c swing' = the side's bid rose 10c above the entry before 60 s left. Profit = "
             "cents per contract after fees, buying at the ask.", "",
             "| grade | call | setups | right at settlement | +10c swing hit | avg price paid | hold to settle ¢ | +10c swing exit ¢ |",
             "|---|---|---|---|---|---|---|---|"]
    for gr in ("A", "B", "C"):
        for d in ("LONG", "SHORT"):
            x = t[(t["grade"] == gr) & (t["direction"] == d)] if len(t) else t
            if x.empty:
                lines.append(f"| {gr} | {d} | 0 | | | | | |")
                continue
            s = {"n": len(x), "right": float(x["won"].mean()), "swing_hit": float(x["swing_hit"].mean()),
                 "ask": float(x["ask"].mean()), "hold_c": 100 * float(x["hold"].mean()),
                 "swing_c": 100 * float(x["swing"].mean())}
            summary[f"{gr}_{d}"] = s
            lines.append(f"| {gr} | {d} | {s['n']} | {s['right']:.0%} | {s['swing_hit']:.0%} | {s['ask'] * 100:.0f}c | "
                         f"{s['hold_c']:+.2f} | {s['swing_c']:+.2f} |")
    lines += ["", "A grade is only useful if it is right more often than the price you pay implies "
              "(right% above avg price) - that is what the profit columns measure. Confluences that "
              "agree with an obvious move are usually already in the Kalshi price.", ""]
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    (Path(reports_dir) / "grades_report.md").write_text("\n".join(lines), encoding="utf-8")
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    (Path(models_dir) / "grades.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
