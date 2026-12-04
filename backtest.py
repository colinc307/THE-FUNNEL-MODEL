"""Phase 3a: backtest the edge-threshold strategy on OUT-OF-SAMPLE predictions.

Run after model.py:  python backtest.py [--model baseline|lr|gbm] [--threshold 0.03]
At most one trade per window: the first snapshot where the edge clears the threshold.
Fills at the ask (never the mid), Kalshi taker fee, held to settlement.
"""
import argparse

import numpy as np
import pandas as pd

import config
from fees import taker_fee, trade_pnl
from strategy import decide

PROB_COL = {"baseline": "baseline_prob", "lr": "lr_prob", "gbm": "gbm_prob"}
THRESHOLDS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
TOD_BUCKETS = [0, 4, 8, 12, 16, 20, 24]


def run(oos, prob_col, threshold, contracts):
    trades = []
    for ticker, g in oos.sort_values("ts").groupby("ticker", sort=False):
        for r in g.itertuples(index=False):
            d = decide(getattr(r, prob_col), r.yes_ask, r.no_ask, r.secs_left,
                       threshold, contracts)
            if d:
                side, price, edge = d
                won = (r.y == 1) if side == "yes" else (r.y == 0)
                trades.append({"ts": r.ts, "ticker": ticker, "hour_et": r.hour_et, "side": side,
                               "price": price, "edge": edge, "won": won,
                               "fee": taker_fee(price, contracts),
                               "pnl": trade_pnl(price, contracts, won)})
                break
    return pd.DataFrame(trades)


def summarize(t):
    if t.empty:
        return {"trades": 0, "win_rate": np.nan, "ev_per_trade": np.nan, "total_pnl": 0.0,
                "max_drawdown": 0.0, "fees": 0.0}
    eq = t.sort_values("ts")["pnl"].cumsum()
    dd = (eq.cummax().clip(lower=0) - eq).max()
    return {"trades": len(t), "win_rate": t["won"].mean(), "ev_per_trade": t["pnl"].mean(),
            "total_pnl": t["pnl"].sum(), "max_drawdown": dd, "fees": t["fee"].sum()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="baseline", choices=PROB_COL)
    ap.add_argument("--threshold", type=float, default=config.EDGE_THRESHOLD)
    ap.add_argument("--contracts", type=int, default=config.CONTRACTS_PER_TRADE)
    args = ap.parse_args()

    path = config.REPORTS_DIR / "oos_predictions.csv"
    if not path.exists():
        raise SystemExit("Run `python model.py` first (it writes reports/oos_predictions.csv).")
    oos = pd.read_csv(path)
    col = PROB_COL[args.model]

    t = run(oos, col, args.threshold, args.contracts)
    s = summarize(t)
    out = [f"Model: {args.model}   threshold: {args.threshold:.3f}   contracts/trade: "
           f"{args.contracts}   windows tested: {oos['ticker'].nunique()}", ""]
    out += [f"  Trades:        {s['trades']}",
            f"  Win rate:      {s['win_rate']:.1%}" if s["trades"] else "  Win rate:      n/a",
            f"  EV per trade:  ${s['ev_per_trade']:.3f}" if s["trades"] else "  EV per trade:  n/a",
            f"  Total P&L:     ${s['total_pnl']:.2f}   (fees paid ${s['fees']:.2f})",
            f"  Max drawdown:  ${s['max_drawdown']:.2f}", ""]

    if not t.empty:
        t["tod"] = pd.cut(t["hour_et"], TOD_BUCKETS, right=False,
                          labels=[f"{a:02d}-{b:02d} ET" for a, b in zip(TOD_BUCKETS, TOD_BUCKETS[1:])])
        by = t.groupby("tod", observed=False).agg(trades=("pnl", "size"), win_rate=("won", "mean"),
                                                  pnl=("pnl", "sum"), ev=("pnl", "mean"))
        out += ["By time of day:", by.to_string(float_format=lambda x: f"{x:.3f}"), ""]

    rows = []
    for th in THRESHOLDS:
        rows.append({"threshold": th, **summarize(run(oos, col, th, args.contracts))})
    sens = pd.DataFrame(rows).set_index("threshold")
    out += ["Threshold sensitivity:", sens.to_string(float_format=lambda x: f"{x:.3f}"), "",
            "Reminder: these are out-of-sample walk-forward predictions; a few hundred",
            "windows is still noise. Treat positive P&L with suspicion until it persists."]
    report = "\n".join(out)
    print(report)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / f"backtest_{args.model}.txt").write_text(report + "\n")
    if not t.empty:
        t.to_csv(config.REPORTS_DIR / f"backtest_trades_{args.model}.csv", index=False)


if __name__ == "__main__":
    main()
