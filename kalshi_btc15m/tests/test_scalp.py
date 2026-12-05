import numpy as np
import pandas as pd
import pytest

from btc15m import db
from btc15m.fees import fee_per_contract
from btc15m.scalp import ScalpBook, ScalpRule, simulate, summarize


def window(tk, mids, y, p_model=0.7, spread=0.02):
    n = len(mids)
    return pd.DataFrame({"ticker": tk, "ts": np.arange(n) * 60.0, "secs_left": 840 - 60.0 * np.arange(n),
                         "yes_bid": np.array(mids) - spread / 2, "yes_ask": np.array(mids) + spread / 2,
                         "y": y, "p_model": p_model})


R = ScalpRule("t", entry_lo=0.40, entry_hi=0.60, take_profit=0.75, use_zones=False, min_secs_left=0)


def test_take_profit_exit_with_fees_on_both_legs():
    t = simulate(window("A", [0.50, 0.60, 0.76, 0.90], y=1), R)
    assert len(t) == 1 and t.reason[0] == "take_profit"
    assert t.entry[0] == pytest.approx(0.51) and t.exit[0] == pytest.approx(0.75)
    fees = fee_per_contract(0.51, 100) + fee_per_contract(0.75, 100)
    assert t.pnl_per_contract[0] == pytest.approx(0.75 - 0.51 - fees)


def test_miss_then_settles_or_time_exit():
    w = window("B", [0.50, 0.55, 0.40, 0.30, 0.20, 0.10, 0.05, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02], y=0)
    held = simulate(w, ScalpRule("h", use_zones=False, min_secs_left=0, exit_secs=0))
    assert held.reason[0] == "settle" and held.pnl_per_contract[0] == pytest.approx(-0.51 - fee_per_contract(0.51, 100))
    timed = simulate(w, ScalpRule("x", use_zones=False, min_secs_left=0, exit_secs=60))
    assert timed.reason[0] == "time" and timed.exit[0] == pytest.approx(0.01)


def test_stop_and_no_side():
    t = simulate(window("C", [0.50, 0.40, 0.33, 0.9], y=1), ScalpRule("s", use_zones=False, min_secs_left=0, stop_drop=0.15))
    assert t.reason[0] == "stop" and t.exit[0] == pytest.approx(0.32)
    # model says NO -> buys NO at 1 - yes_bid; NO bid = 1 - yes_ask
    t = simulate(window("D", [0.50, 0.30, 0.20], y=0, p_model=0.3), R)
    assert t.side[0] == "NO" and t.entry[0] == pytest.approx(0.51) and t.exit[0] == pytest.approx(0.79)
    # price outside the band -> no trade
    assert simulate(window("E", [0.70, 0.80], y=1), R).empty


def test_random_control_runs_and_summary():
    w = pd.concat([window(f"W{i}", [0.5, 0.6, 0.8], y=i % 2) for i in range(40)])
    s = summarize(simulate(w, ScalpRule("r", direction="random", use_zones=False, min_secs_left=0)))
    assert s["trades"] == 40 and "avg_c" in s and s["ci_lo_c"] <= s["avg_c"] <= s["ci_hi_c"]


def test_live_book_enters_exits_and_settles(tmp_path):
    conn = db.connect(str(tmp_path / "s.sqlite"))
    book = ScalpBook(conn, rules=[ScalpRule("live", use_zones=False)])
    snap = {"no_bid_size": 500.0, "yes_bid_size": 500.0}
    base = {"ticker": "T", "p_model": 0.7, "ood": None}
    book.on_prediction({**base, "secs_left": 600, "yes_ask": 0.52, "no_ask": 0.50}, snap)   # buy YES @ .52
    book.on_prediction({**base, "secs_left": 500, "yes_ask": 0.70, "no_ask": 0.32}, snap)   # bid .68 < .75
    book.on_prediction({**base, "secs_left": 400, "yes_ask": 0.78, "no_ask": 0.24}, snap)   # bid .76 -> sell
    r = conn.execute("SELECT * FROM paper_scalps").fetchone()
    assert r["exit_reason"] == "take_profit" and r["exit_price"] == pytest.approx(0.76)
    assert r["pnl"] == pytest.approx((0.76 - 0.52) * 100 - r["entry_fee"] - r["exit_fee"])
    # second window: never hits, settles at the result
    book.on_prediction({**base, "ticker": "U", "secs_left": 600, "yes_ask": 0.50, "no_ask": 0.52}, snap)
    db.upsert_market(conn, {"ticker": "U", "open_ts": 0, "close_ts": 900, "result": "no"})
    book.settle()
    u = conn.execute("SELECT * FROM paper_scalps WHERE ticker='U'").fetchone()
    assert u["exit_reason"] == "settle" and u["pnl"] == pytest.approx(-0.50 * 100 - u["entry_fee"])
