"""Phase 3b: live PAPER trading against the recorder's database. Places NO real orders.

Run (with recorder.py running in another terminal):  python paper.py [--model baseline]
Logs hypothetical fills at the ASK (never the mid) into paper_trades, one per window,
and settles them when the recorder records the official result.
"""
import argparse
import time
from datetime import datetime

import joblib
import pandas as pd

import config
import db
from fees import taker_fee, trade_pnl
from features import compute_features
from strategy import decide

LOOKBACK_SECONDS = 20 * 60  # enough history for the 15-minute volatility feature
_models = {}


def load_model(name):
    if name == "baseline":
        return None
    if name not in _models:
        path = config.MODELS_DIR / f"{name}.joblib"
        if not path.exists():
            raise SystemExit(f"{path} not found - run `python model.py` first or use baseline.")
        _models[name] = joblib.load(path)
    return _models[name]


def latest_prediction(conn, model_name="baseline"):
    """Feature row for the newest snapshot plus model probability, or None."""
    snaps = pd.read_sql("SELECT * FROM snapshots WHERE ts >= ?", conn,
                        params=(time.time() - LOOKBACK_SECONDS,))
    if snaps.empty:
        return None
    f = compute_features(snaps)
    if f.empty:
        return None
    row = f.iloc[-1].copy()
    m = load_model(model_name)
    if m is None:
        row["model_prob"] = row["baseline_prob"]
    else:
        X = pd.DataFrame([row[m["features"]]]).astype(float).fillna(0.0)
        row["model_prob"] = float(m["model"].predict_proba(X)[:, 1][0])
    return row


def settle_open_trades(conn):
    rows = conn.execute("SELECT p.id, p.side, p.price, p.contracts, r.result FROM paper_trades p "
                        "JOIN results r ON p.ticker = r.ticker WHERE p.result IS NULL").fetchall()
    for tid, side, price, contracts, result in rows:
        won = result == side
        pnl = trade_pnl(price, contracts, won)
        conn.execute("UPDATE paper_trades SET result=?, pnl=?, settled_ts=? WHERE id=?",
                     (result, pnl, time.time(), tid))
        print(f"  settled #{tid}: {side.upper()} @ {price:.2f} -> {'WIN' if won else 'LOSS'} "
              f"${pnl:+.2f}")
    conn.commit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.PAPER_MODEL, choices=["baseline", "lr", "gbm"])
    ap.add_argument("--threshold", type=float, default=config.EDGE_THRESHOLD)
    args = ap.parse_args()
    conn = db.connect()
    load_model(args.model)
    print(f"PAPER trading ({args.model}, threshold {args.threshold:.3f}, "
          f"{config.CONTRACTS_PER_TRADE} contracts). No real orders are ever sent.\n")

    while True:
        try:
            settle_open_trades(conn)
            row = latest_prediction(conn, args.model)
            if row is None or pd.isna(row.get("ticker")) or time.time() - row["ts"] > 30:
                print(f"{datetime.now():%H:%M:%S} waiting for fresh recorder data...")
            else:
                already = conn.execute("SELECT 1 FROM paper_trades WHERE ticker=?",
                                       (row["ticker"],)).fetchone()
                p = row["model_prob"]
                status = (f"{datetime.now():%H:%M:%S} {row['ticker']} model {p:.3f} | "
                          f"mkt {row['yes_bid']:.2f}/{row['yes_ask']:.2f} | "
                          f"{int(row['secs_left'])}s left")
                d = None if already else decide(p, row["yes_ask"], row["no_ask"],
                                                row["secs_left"], args.threshold)
                if d:
                    side, price, edge = d
                    c = config.CONTRACTS_PER_TRADE
                    conn.execute(
                        "INSERT INTO paper_trades (ts, ticker, side, price, contracts, fee, model, "
                        "model_prob, edge, secs_left) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (time.time(), row["ticker"], side, price, c, taker_fee(price, c),
                         args.model, p, edge, row["secs_left"]))
                    conn.commit()
                    status += f"  >> PAPER BUY {c} {side.upper()} @ {price:.2f} (edge {edge:+.3f})"
                elif already:
                    status += "  (position held)"
                print(status)
            total = conn.execute("SELECT COALESCE(SUM(pnl),0), COUNT(pnl) FROM paper_trades").fetchone()
            if total[1]:
                print(f"  paper P&L: ${total[0]:+.2f} over {total[1]} settled trades")
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"  ! error: {e}")
        time.sleep(config.POLL_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
