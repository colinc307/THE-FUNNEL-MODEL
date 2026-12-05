"""Phase 3a: backtest a threshold strategy on WALK-FORWARD (out-of-sample) predictions.

Rule: in each window, take the FIRST moment when
        p_model - ask - fee_per_contract(ask)  > threshold
on either side (YES at yes_ask, NO at no_ask = 1 - yes_bid), buy `contracts`, hold to
settlement. At most one trade per window. Optional filters: min/max time left, price band.

Fills assume the quoted ask had enough size. That is optimistic for 1-min backfill
candles (no size data), so results there are an upper bound. Live 5 s snapshots record
top-of-book size and are used by paper.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .fees import fee_per_contract


@dataclass
class Rule:
    model_col: str = "p_lgbm"
    threshold: float = 0.02
    min_secs_left: float = 60
    max_secs_left: float = 900
    min_price: float = 0.05        # avoid deep longshots (fee and tick effects dominate)
    max_price: float = 0.95
    contracts: float = 100
    fee_coef: float = 0.07
    fee_rounding: str = "cent"


def simulate(oos: pd.DataFrame, rule: Rule) -> pd.DataFrame:
    d = oos[(oos["secs_left"] >= rule.min_secs_left) & (oos["secs_left"] <= rule.max_secs_left)].copy()
    d = d.dropna(subset=[rule.model_col, "yes_bid", "yes_ask"])
    p = d[rule.model_col].values
    ya = d["yes_ask"].values
    na = 1 - d["yes_bid"].values
    fee = np.vectorize(lambda a: fee_per_contract(a, rule.contracts, rule.fee_coef, rule.fee_rounding))
    ok_y = (ya >= rule.min_price) & (ya <= rule.max_price)
    ok_n = (na >= rule.min_price) & (na <= rule.max_price)
    d["edge_yes"] = np.where(ok_y, p - ya - fee(np.clip(ya, 0.01, 0.99)), -np.inf)
    d["edge_no"] = np.where(ok_n, (1 - p) - na - fee(np.clip(na, 0.01, 0.99)), -np.inf)
    d["best_edge"] = np.maximum(d["edge_yes"], d["edge_no"])
    sig = d[d["best_edge"] > rule.threshold].sort_values("ts")
    first = sig.groupby("ticker").head(1).copy()
    if first.empty:
        return first
    yes = first["edge_yes"] >= first["edge_no"]
    first["side"] = np.where(yes, "YES", "NO")
    first["price"] = np.where(yes, first["yes_ask"], 1 - first["yes_bid"])
    first["p_side"] = np.where(yes, first[rule.model_col], 1 - first[rule.model_col])
    first["won"] = np.where(yes, first["y"] == 1, first["y"] == 0).astype(int)
    first["fee"] = [fee_per_contract(px, rule.contracts, rule.fee_coef, rule.fee_rounding) for px in first["price"]]
    first["pnl"] = (first["won"] - first["price"] - first["fee"]) * rule.contracts
    first["edge"] = first["best_edge"]
    return first[["ts", "ticker", "secs_left", "side", "price", "p_side", "edge", "won", "fee", "pnl", "source"]]


def summarize(trades: pd.DataFrame, contracts: float, n_boot: int = 2000, seed: int = 0) -> dict:
    if trades.empty:
        return {"trades": 0}
    pnl = trades["pnl"].values
    rng = np.random.default_rng(seed)
    boots = np.array([pnl[rng.integers(0, len(pnl), len(pnl))].mean() for _ in range(n_boot)])
    per_c = pnl / contracts
    days = (trades["ts"].max() - trades["ts"].min()) / 86400 or 1
    cum = np.cumsum(pnl)
    return {
        "trades": int(len(trades)),
        "trades_per_day": len(trades) / days,
        "win_rate": float(trades["won"].mean()),
        "avg_price": float(trades["price"].mean()),
        "avg_pred_edge": float(trades["edge"].mean()),          # what the model expected
        "avg_pnl_per_contract": float(per_c.mean()),            # what actually happened
        "pnl_ci_lo": float(np.percentile(boots, 2.5) / contracts),
        "pnl_ci_hi": float(np.percentile(boots, 97.5) / contracts),
        "total_pnl": float(pnl.sum()),
        "max_drawdown": float((np.maximum.accumulate(cum) - cum).max()),
        "fees_paid": float((trades["fee"] * contracts).sum()),
    }


def sweep(oos: pd.DataFrame, model_cols: list[str], thresholds=(0.0, 0.01, 0.02, 0.03, 0.05, 0.08),
          time_bands=((60, 900), (60, 300), (300, 600), (600, 900)), **kw) -> pd.DataFrame:
    rows = []
    for mc in model_cols:
        for th in thresholds:
            for lo, hi in time_bands:
                r = Rule(model_col=mc, threshold=th, min_secs_left=lo, max_secs_left=hi, **kw)
                s = summarize(simulate(oos, r), r.contracts)
                rows.append({"model": mc.replace("p_", ""), "threshold": th, "time_left": f"{lo // 60}-{hi // 60}m", **s})
    return pd.DataFrame(rows)


def report(oos: pd.DataFrame, path: str, model_cols: list[str]) -> pd.DataFrame:
    sw = sweep(oos, model_cols)
    f = lambda x, fmt: "" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, fmt)
    lines = ["# Phase 3a — threshold strategy backtest (walk-forward predictions, after fees)", "",
             "One trade per window at the first signal; 100 contracts; taker fee 0.07·P·(1−P) rounded up "
             "to the cent per order; buys at the ask. Backfill fills assume enough size at the ask, "
             "so treat results as an upper bound.", "",
             "**Warning: the sweep itself tests many rules.** The best row is biased upward, so pick a "
             "rule here, then judge it on later data (live paper trading).", "",
             "| model | edge > | time left | trades | /day | win rate | avg price | predicted edge | "
             "realised P&L/contract [95% CI] | total $ | max DD $ |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sw.to_dict("records"):
        if not r.get("trades"):
            lines.append(f"| {r['model']} | {r['threshold']:.2f} | {r['time_left']} | 0 | | | | | | | |")
            continue
        lines.append(
            f"| {r['model']} | {r['threshold']:.2f} | {r['time_left']} | {r['trades']} | {r['trades_per_day']:.1f} | "
            f"{r['win_rate']:.1%} | {r['avg_price']:.3f} | {r['avg_pred_edge']:+.4f} | "
            f"{r['avg_pnl_per_contract']:+.4f} [{r['pnl_ci_lo']:+.4f}, {r['pnl_ci_hi']:+.4f}] | "
            f"{r['total_pnl']:+,.0f} | {r['max_drawdown']:,.0f} |")
    from pathlib import Path
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sw
