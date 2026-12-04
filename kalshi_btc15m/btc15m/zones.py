"""Supply / demand zones and breakouts from 1-minute BTC bars (no lookahead).

Definitions (simple, explainable, testable):
  * A swing high is a bar whose high is the highest of the `k` bars on each side. It is only
    known `k` minutes later, so it becomes a zone at that point, never earlier.
    Swing high -> SUPPLY zone [high - w, high]. Swing low -> DEMAND zone [low, low + w],
    with w = max(30% of that bar's range, 0.01% of price).
  * Zones closer than `merge_frac` of price merge; each merge adds a "touch" (more touches =
    a level the market has reacted to more often).
  * A 1-minute CLOSE above a supply zone's top breaks it upward; a close below a demand zone's
    bottom breaks it downward. Broken zones are removed and the break is remembered.
  * Zones expire after `lookback_min` minutes.

Over 15 minutes, published evidence for zones is weak, so they enter the models as features:
`btc15m train` measures whether they improve out-of-sample accuracy, and the "Price action"
signal check uses them as a filter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ZONE_COLS = ["res_level", "res_touches", "sup_level", "sup_touches",
             "brk_up_level", "brk_up_ts", "brk_dn_level", "brk_dn_ts"]


def _merge_or_add(zones: list[dict], z: dict, tol: float) -> None:
    for o in zones:
        if z["lo"] <= o["hi"] + tol and z["hi"] >= o["lo"] - tol:
            o["lo"], o["hi"] = min(o["lo"], z["lo"]), max(o["hi"], z["hi"])
            o["touches"] += 1
            o["ts"] = max(o["ts"], z["ts"])
            return
    zones.append(z)


def scan(spot: pd.DataFrame, k: int = 3, lookback_min: int = 240, merge_frac: float = 3e-4):
    """spot: 1-min bars with high/low/close, indexed by minute END (unix s).

    Returns (state, supply, demand): `state` is a DataFrame indexed like `spot` with the zone
    picture as of each minute's close (ZONE_COLS); `supply`/`demand` are the zones still
    active after the last bar (for drawing on the chart).
    """
    s = spot.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    idx = s.index.to_numpy(dtype="int64")
    hi = s["high"].to_numpy(float)
    lo = s["low"].to_numpy(float)
    cl = s["close"].to_numpy(float)
    n = len(s)
    out = np.full((n, len(ZONE_COLS)), np.nan)
    supply: list[dict] = []
    demand: list[dict] = []
    brk_up = (np.nan, np.nan)
    brk_dn = (np.nan, np.nan)
    for i in range(n):
        j = i - k                                   # the bar whose swing status is now known
        if j >= k:
            wh, wl = hi[j - k:j + k + 1], lo[j - k:j + k + 1]
            if np.isfinite(wh).all() and hi[j] == wh.max():
                w = max(0.3 * (hi[j] - lo[j]), 1e-4 * hi[j])
                _merge_or_add(supply, {"lo": hi[j] - w, "hi": hi[j], "ts": idx[j], "touches": 1}, merge_frac * hi[j])
            if np.isfinite(wl).all() and lo[j] == wl.min():
                w = max(0.3 * (hi[j] - lo[j]), 1e-4 * lo[j])
                _merge_or_add(demand, {"lo": lo[j], "hi": lo[j] + w, "ts": idx[j], "touches": 1}, merge_frac * lo[j])
        c = cl[i]
        if np.isfinite(c):
            for z in [z for z in supply if c > z["hi"]]:
                brk_up = (z["hi"], idx[i])
                supply.remove(z)
            for z in [z for z in demand if c < z["lo"]]:
                brk_dn = (z["lo"], idx[i])
                demand.remove(z)
            cutoff = idx[i] - lookback_min * 60
            supply = [z for z in supply if z["ts"] >= cutoff]
            demand = [z for z in demand if z["ts"] >= cutoff]
            above = [z for z in supply if z["hi"] >= c]          # unbroken supply at/above price
            below = [z for z in demand if z["lo"] <= c]          # unbroken demand at/below price
            r = min(above, key=lambda z: z["lo"]) if above else None
            d = max(below, key=lambda z: z["hi"]) if below else None
            out[i] = [r["lo"] if r else np.nan, r["touches"] if r else np.nan,
                      d["hi"] if d else np.nan, d["touches"] if d else np.nan,
                      brk_up[0], brk_up[1], brk_dn[0], brk_dn[1]]
    state = pd.DataFrame(out, index=s.index, columns=ZONE_COLS)
    return state, supply, demand


def attach(rows: pd.DataFrame, spot: pd.DataFrame) -> pd.DataFrame:
    """Join the zone picture of the last COMPLETED minute at or before each row's ts."""
    rows = rows.copy()
    if spot is None or spot.empty or not {"high", "low", "close"} <= set(spot.columns):
        for c in ZONE_COLS:
            rows[c] = np.nan
        return rows
    state, _, _ = scan(spot)
    st = state.copy()
    st.index = st.index.astype("int64")
    st = st.rename_axis("zkey").reset_index()
    rows["zkey"] = (rows["ts"] // 60 * 60).astype("int64")
    rows = pd.merge_asof(rows.sort_values("zkey"), st.sort_values("zkey"), on="zkey", direction="backward")
    return rows.drop(columns="zkey")


def add_features(d: pd.DataFrame, recent_s: float = 600) -> pd.DataFrame:
    """Scale-free zone features. Distances are in units of the expected move until close."""
    for c in ZONE_COLS:
        if c not in d:
            d[c] = np.nan
    scale = d["spot"] * d["sigma"] * np.sqrt(np.maximum(d["secs_left"], 60))
    d["z_res"] = ((d["res_level"] - d["spot"]) / scale).clip(0, 5).fillna(5)
    d["z_sup"] = ((d["spot"] - d["sup_level"]) / scale).clip(0, 5).fillna(5)
    d["brk_up_ago"] = d["ts"] - d["brk_up_ts"]
    d["brk_dn_ago"] = d["ts"] - d["brk_dn_ts"]
    d["brk_up"] = (d["brk_up_ago"] <= recent_s).astype(int)
    d["brk_dn"] = (d["brk_dn_ago"] <= recent_s).astype(int)
    # a level sitting between price and the target: price has to break it to win
    d["res_block"] = ((d["spot"] < d["strike"]) & (d["res_level"] < d["strike"])).astype(int)
    d["sup_block"] = ((d["spot"] > d["strike"]) & (d["sup_level"] > d["strike"])).astype(int)
    return d


def price_action(side: str | None, spot, strike, res_level, sup_level, brk_up_ago, brk_dn_ago,
                 brk_up_level=None, brk_dn_level=None, recent_s: float = 600) -> tuple[bool, str]:
    """Does price action allow buying `side`? (ok, explanation)

    YES (UP):  price below target -> an unbroken SUPPLY zone between price and target blocks it,
               unless price just broke supply upward.
               price above target -> blocked if DEMAND just broke downward (support failed).
    NO (DOWN): the mirror image with demand / supply.
    """
    def f(v):
        return v is not None and np.isfinite(v)
    if side not in ("YES", "NO") or not f(spot) or not f(strike):
        return False, "no price data"
    up_recent = f(brk_up_ago) and brk_up_ago <= recent_s
    dn_recent = f(brk_dn_ago) and brk_dn_ago <= recent_s
    lvl = lambda v: f"{v:,.0f}" if f(v) else "?"
    if side == "YES":
        if up_recent and (not dn_recent or brk_up_ago <= brk_dn_ago):
            return True, f"broke supply {lvl(brk_up_level)} {brk_up_ago / 60:.0f} min ago"
        if spot < strike:
            if f(res_level) and res_level < strike:
                return False, f"supply {lvl(res_level)} sits between price and target, not broken"
            return True, "no supply zone between price and target"
        if dn_recent:
            return False, f"demand {lvl(brk_dn_level)} broke down {brk_dn_ago / 60:.0f} min ago"
        return True, "holding above target, no support broken"
    if dn_recent and (not up_recent or brk_dn_ago <= brk_up_ago):
        return True, f"broke demand {lvl(brk_dn_level)} {brk_dn_ago / 60:.0f} min ago"
    if spot > strike:
        if f(sup_level) and sup_level > strike:
            return False, f"demand {lvl(sup_level)} sits between price and target, not broken"
        return True, "no demand zone between price and target"
    if up_recent:
        return False, f"supply {lvl(brk_up_level)} broke up {brk_up_ago / 60:.0f} min ago"
    return True, "holding below target, no resistance broken"
