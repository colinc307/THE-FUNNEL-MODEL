import json
import time

import numpy as np
import pandas as pd
import pytest

from btc15m import db, fills, gate, inputs, lag
from btc15m.scalp import ScalpBook, ScalpRule, live_summary, strategy_status
from btc15m.sources import exchanges, extras
from btc15m.sources.kalshi_ws import LocalBook, sign_headers


# ---------------------------------------------------------------- feeds and parsers

def test_perp_feeds_parse_book_and_trades():
    h = exchanges.Hyperliquid()
    h.handle({"channel": "l2Book", "data": {"coin": "BTC", "levels": [
        [{"px": "100000", "sz": "2", "n": 1}, {"px": "99995", "sz": "3", "n": 1}],
        [{"px": "100001", "sz": "1", "n": 1}, {"px": "100500", "sz": "9", "n": 1}]]}}, time.time())
    h.handle({"channel": "trades", "data": [{"side": "B", "px": "100001", "sz": "0.5"},
                                           {"side": "A", "px": "100000", "sz": "0.2"}]}, time.time())
    row = h.take_sample(time.time())
    assert row["mid"] == pytest.approx(100000.5) and row["buy_vol"] == 0.5 and row["sell_vol"] == 0.2
    assert row["bid_depth"] == 5 and row["ask_depth"] == 1          # 100500 is outside 10 bps
    o = exchanges.OKXPerp()
    o.handle({"arg": {"channel": "books5"}, "data": [{"bids": [["100000", "200", "0", "1"]],
                                                       "asks": [["100002", "100", "0", "1"]]}]}, time.time())
    o.handle({"arg": {"channel": "trades"}, "data": [{"side": "sell", "px": "100000", "sz": "50"}]}, time.time())
    r = o.take_sample(time.time())
    assert r["bid_depth"] == 2.0 and r["sell_vol"] == 0.5             # contracts x 0.01 BTC


def test_extras_parsers():
    assert extras.poly_slug(1765000123) == "btc-updown-15m-1764999900"
    ev = {"markets": [{"outcomes": '["Up", "Down"]', "clobTokenIds": '["111", "222"]'}]}
    assert extras.up_token(ev) == "111"
    d = {"result": {"data": [[1765000020000, 50, 51, 49, 50.5]]}}
    assert extras.parse_dvol(d) == [(1764999960 + 60 * 0, 50.5)] or extras.parse_dvol(d)[0][1] == 50.5
    t = extras.parse_kalshi_trades({"trades": [{"trade_id": "a", "created_time": "2026-12-08T05:00:00Z",
                                                "ticker": "T", "yes_price_dollars": "0.4200", "count_fp": "15.00",
                                                "taker_side": "no"}]})
    assert t[0][3] == 0.42 and t[0][4] == 15.0 and t[0][5] == "no"


def test_kalshi_ws_local_book_and_signing():
    b = LocalBook()
    b.snapshot({"yes_dollars_fp": [["0.4100", "10.00"], ["0.4000", "5.00"]], "no_dollars_fp": [["0.5700", "8.00"]]}, 1.0)
    b.delta({"side": "yes", "price_dollars": "0.4100", "delta_fp": "-10.00"}, 2.0)
    b.delta({"side": "no", "price_dollars": "0.5800", "delta_fp": "3.00"}, 2.0)
    from btc15m.sources.kalshi import parse_orderbook
    ob = parse_orderbook(b.as_rest())
    assert ob["yes_bid"] == 0.40 and ob["no_bid"] == 0.58 and ob["yes_ask"] == pytest.approx(0.42)
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    h = sign_headers("key-1", pem, ts_ms=123)
    assert h["KALSHI-ACCESS-KEY"] == "key-1" and h["KALSHI-ACCESS-TIMESTAMP"] == "123" and len(h["KALSHI-ACCESS-SIGNATURE"]) > 100


# ---------------------------------------------------------------- inputs

def test_event_features_and_derive():
    ev = pd.DataFrame({"ts": [10_000.0, 50_000.0], "name": ["CPI", "FOMC decision"], "importance": [3, 3]})
    f = inputs.event_features(np.array([9_700.0, 10_600.0]), np.array([10_200.0, 11_000.0]), ev)
    assert f["mins_to_event"].tolist() == [5.0, 240.0] and f["event_in_window"].tolist() == [1.0, 0.0]
    assert f["mins_since_event"].tolist() == [240.0, 10.0] and f["event_name"].iloc[0] == "CPI"
    assert len(inputs.load_events()) >= 10                                # bundled calendar
    d = pd.DataFrame({"sigma": [1e-5], "iv_s": [2e-5], "spot": [100.0], "strike": [100.0], "secs_left": [300.0],
                      "mid": [0.5], "p_poly": [0.56], "perp_ret_lead": [1e-4], "perp_ret60": [2e-4]})
    d = inputs.derive(d)
    assert d["iv_ratio"].iloc[0] == pytest.approx(np.log(0.5)) and d["poly_gap"].iloc[0] == pytest.approx(0.06)
    assert d["perp_lead"].iloc[0] == pytest.approx(1e-4 / (1e-5 * np.sqrt(10)))


def test_attach_perp_and_poly(tmp_path):
    conn = db.connect(str(tmp_path / "i.sqlite"))
    t0 = 1_765_000_000
    for i in range(200):
        conn.execute("INSERT INTO composite (ts, mean_mid) VALUES (?, ?)", (t0 + i, 100000.0))
        conn.execute("INSERT INTO perp_ticks (ts, source, mid, buy_vol, sell_vol, bid_depth, ask_depth) "
                     "VALUES (?, 'hyperliquid', ?, 1, 0, 3, 1)", (t0 + i, 100010.0 + (5 if i >= 190 else 0)))
    conn.execute("INSERT INTO poly_quotes (ts, window_start, p_up) VALUES (?, ?, 0.61)", (t0 + 195, t0 // 900 * 900))
    conn.execute("INSERT INTO dvol (ts, value) VALUES (?, 50)", (t0 // 60 * 60,))
    rows = pd.DataFrame({"ts": [t0 + 199.0], "close_ts": [t0 + 600.0], "open_ts": [t0 // 900 * 900 * 1.0]})
    r = inputs.attach(conn, rows, live=True)
    assert r["perp_basis"].iloc[0] == pytest.approx(np.log(100015 / 100000) * 1e4)
    assert r["perp_ret_lead"].iloc[0] > 0 and r["perp_flow60"].iloc[0] == 1.0 and r["perp_book_imb"].iloc[0] == 0.5
    assert r["p_poly"].iloc[0] == 0.61 and r["iv_s"].iloc[0] == pytest.approx(0.5 / np.sqrt(365 * 86400))


# ---------------------------------------------------------------- fills

BOOK = json.dumps({"yes": [[0.40, 30], [0.39, 100]], "no": [[0.58, 50], [0.57, 80]]})


def test_taker_walk_and_maker_fill():
    px, q = fills.taker_buy(BOOK, "YES", 100, limit=0.45)        # NO bids .58/.57 -> YES offers .42/.43
    assert q == 100 and px == pytest.approx((50 * 0.42 + 50 * 0.43) / 100)
    px, q = fills.taker_buy(BOOK, "YES", 100, limit=0.42, slippage=0.005)   # capped at 42c: only 50
    assert q == 50 and px == pytest.approx(0.425)
    px, _ = fills.taker_sell(BOOK, "YES", 50)
    assert px == pytest.approx((30 * 0.40 + 20 * 0.39) / 50)
    assert fills.queue_at(BOOK, "YES", 0.40) == 30
    # resting YES bid at 40c behind 30 contracts: needs 30 + 100 sold into it, or a print through it
    assert not fills.maker_filled("YES", 0.40, 100, 30, [(0.40, 60, "no")], best_ask_now=0.42)
    assert fills.maker_filled("YES", 0.40, 100, 30, [(0.40, 60, "no"), (0.40, 80, "no")], best_ask_now=0.42)
    assert fills.maker_filled("YES", 0.40, 100, 30, [(0.38, 1, "no")], best_ask_now=0.42)
    assert not fills.maker_filled("YES", 0.40, 100, 30, [(0.38, 99, "yes")], best_ask_now=0.42)   # buyers, not sellers
    assert fills.maker_filled("NO", 0.58, 10, 0, [], best_ask_now=0.56)                           # book moved through


def test_scalp_book_fee_gate_book_fill_and_maker(tmp_path):
    conn = db.connect(str(tmp_path / "s.sqlite"))
    rules = [ScalpRule("taker", use_zones=False), ScalpRule("maker", use_zones=False, maker=True, entry_lo=0.35)]
    book = ScalpBook(conn, rules=rules, slippage=0.005, min_edge=0.01, maker_secs=60)
    snap = {"book_json": json.dumps({"yes": [[0.41, 500]], "no": [[0.55, 500]]})}
    base = {"ticker": "T", "ood": None, "secs_left": 600, "yes_ask": 0.45, "no_ask": 0.59}
    book.on_prediction({**base, "p_model": 0.455}, snap)       # edge 45.5 - 45.5 - fee < 1c -> no trade
    assert conn.execute("SELECT COUNT(*) FROM paper_scalps").fetchone()[0] == 0
    book.on_prediction({**base, "p_model": 0.60}, snap)
    t = conn.execute("SELECT * FROM paper_scalps WHERE strategy='taker'").fetchone()
    assert t["entry_price"] == pytest.approx(0.455) and t["qty"] == 100 and t["edge"] > 0.01
    m = conn.execute("SELECT * FROM paper_scalps WHERE strategy='maker'").fetchone()
    assert m["entry_ts"] is None and m["order_price"] == 0.41 and m["queue_ahead"] == 500
    # 600 contracts sold into 41c after the order -> filled at 41c with no fee
    conn.execute("INSERT INTO kalshi_trades VALUES ('x', ?, 'T', 0.41, 600, 'no')", (time.time() + 1,))
    time.sleep(0.01)
    conn.execute("UPDATE kalshi_trades SET ts=?", (time.time(),))
    book.on_prediction({**base, "p_model": 0.60, "secs_left": 590}, snap)
    m = conn.execute("SELECT * FROM paper_scalps WHERE strategy='maker'").fetchone()
    assert m["entry_price"] == 0.41 and m["entry_fee"] == 0
    # bid reaches the 75c take-profit: maker sells at its resting offer, fee-free
    snap2 = {"book_json": json.dumps({"yes": [[0.76, 500]], "no": [[0.22, 500]]})}
    book.on_prediction({**base, "p_model": 0.60, "secs_left": 500, "yes_ask": 0.78, "no_ask": 0.24}, snap2)
    m = conn.execute("SELECT * FROM paper_scalps WHERE strategy='maker'").fetchone()
    assert m["exit_reason"] == "take_profit" and m["exit_price"] == 0.75 and m["pnl"] == pytest.approx(34.0)
    s = {r["strategy"]: r for r in live_summary(conn, ["taker", "maker"])}
    assert s["maker"]["fill_rate"] == 1.0 and s["maker"]["avg_c"] == pytest.approx(34.0)


def test_strategy_status():
    assert strategy_status(150, 3, 1.5, 4.5) == "PROVEN"
    assert strategy_status(150, -3, -5, -0.5) == "LOSING"
    assert strategy_status(50, 9, 5, 12) == "TESTING"


# ---------------------------------------------------------------- gate and lag

def test_feature_gate_accepts_real_signal_and_rejects_noise():
    from btc15m.model import MarketResidualLGBM
    rng = np.random.default_rng(1)
    n_win, per = 600, 6
    tk = np.repeat([f"W{i:04d}" for i in range(n_win)], per)
    sig = rng.normal(size=n_win * per)
    logit = rng.normal(size=n_win * per) * 0.5
    y = (rng.random(n_win * per) < 1 / (1 + np.exp(-(logit + 1.5 * sig)))).astype(int)
    df = pd.DataFrame({"ticker": tk, "close_ts": np.repeat(np.arange(n_win), per) * 900.0, "y": y,
                       "logit_mid": logit, "noise": rng.normal(size=len(y)), "useful": sig})
    good = gate.test_group(df, ["logit_mid", "noise"], ["useful"], MarketResidualLGBM)
    bad = gate.test_group(df, ["logit_mid", "useful"], ["noise"], MarketResidualLGBM)
    assert good["status"] == "accepted" and bad["status"] == "rejected"
    few = gate.test_group(df.head(100), ["logit_mid"], ["useful"], MarketResidualLGBM)
    assert few["status"] == "collecting"


def test_disagreement_bands(tmp_path):
    rows = []
    for i in range(300):     # model says 70%, price 50%, and the model is right 70% of the time
        rows.append({"ticker": f"W{i}", "ts": 0, "secs_left": 400, "p_lgbm_nomkt": 0.70, "mid": 0.50,
                     "yes_ask": 0.51, "yes_bid": 0.49, "y": int(i % 10 < 7)})
    res = gate.disagreement_bands(pd.DataFrame(rows), str(tmp_path))
    b = res["bands"]["15-100pt 5-10m"]
    assert b["n"] == 300 and b["avg_c"] == pytest.approx(100 * (0.70 - 0.51 - 0.0175), abs=0.2) and b["proven"]
    assert gate.load_bands(str(tmp_path))["15-100pt 5-10m"]["proven"]
    assert gate.band_of(0.05, 700) == "3-6pt 10-15m" and gate.band_of(0.01, 700) is None


def test_lag_measure_detects_delay():
    t = np.arange(0, 900, 1.0)
    fair = 0.5 + 0.2 * (np.sin(t / 40) > 0)              # jumps
    mid = np.interp(t - 10, t, fair)                     # Kalshi follows 10 s later
    df = pd.DataFrame({"ts": t, "ticker": "T", "secs_left": 900 - t, "p_base": fair, "p_market": mid})
    r = lag.measure(df)
    assert r["events"] > 0 and r["catch_up"][0] < 0.2 and r["catch_up"][15] > 0.9 and 5 <= r["half_s"] <= 10


def test_replay_signal_and_paper(tmp_path):
    from btc15m import replay
    from btc15m.config import Settings
    rows = []
    for i in range(200):
        up = i % 4 != 0                      # the market-free models are right 75% of the time
        for m, left in enumerate((780, 720, 660)):
            rows.append({"ticker": f"W{i:03d}", "ts": i * 900 + m * 60, "close_ts": i * 900 + 900.0,
                         "secs_left": left, "y": int(up), "mid": 0.55, "yes_bid": 0.54, "yes_ask": 0.56,
                         "p_market": 0.55, "p_base": 0.85, "p_baseline_cal": 0.84, "p_lgbm_nomkt": 0.86,
                         "p_lr": 0.6, "p_lgbm_resid": 0.6, "p_market_cal": 0.55, "p_lgbm": 0.6,
                         "spot": 100.0, "strike": 99.0, "res_level": None, "sup_level": None,
                         "brk_up_ago": None, "brk_dn_ago": None})
    oos = pd.DataFrame(rows)
    s = Settings(signal_min_confidence=0.75)
    t = replay.replay_signal(oos, s, "model", use_bands=False, bands={})
    assert len(t) == 200 and t["price"].iloc[0] == pytest.approx(0.565)       # 2nd minute (stability), ask + 0.5c
    assert t["pnl"].mean() == pytest.approx(0.75 - 0.565 - 0.0174, abs=0.002)
    assert replay.replay_signal(oos, s, "edge", True, {}).empty                 # no proven model -> never trades
    r = replay.summarize(t["pnl"], t["close_ts"] // (7 * 86400))
    assert r["n"] == 200 and r["lo_c"] > 0 and r["weeks"] >= 1
    p = replay.replay_paper(oos, s)
    assert p["base_5c"]["n"] == 200 and p["base_5c"]["avg_c"] > 0
    conn = db.connect(str(tmp_path / "r.sqlite"))
    assert replay.live_since(conn) == (None, {})
