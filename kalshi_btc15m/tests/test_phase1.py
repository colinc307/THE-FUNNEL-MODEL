import json
import time

from btc15m import db
from btc15m.sources.exchanges import Bitstamp, Coinbase, Kraken, composite, depth_within
from btc15m.sources.kalshi import parse_market, parse_orderbook, pick_active

# Trimmed real responses captured 2026-12-04
MARKET = {
    "ticker": "KXBTC15M-26DEC040000-00", "event_ticker": "KXBTC15M-26DEC040000",
    "open_time": "2026-12-04T04:45:00Z", "close_time": "2026-12-04T05:00:00Z",
    "floor_strike": 51840.27, "strike_type": "greater_or_equal", "status": "finalized",
    "result": "no", "expiration_value": "51581.43", "settlement_ts": "2026-12-04T05:00:04.114093Z",
    "last_price_dollars": "0.0100", "volume_fp": "5650616.39", "open_interest_fp": "1.00",
    "yes_bid_dollars": "0.0000", "yes_ask_dollars": "0.0100",
}


def test_parse_market():
    m = parse_market(MARKET)
    assert m["close_ts"] - m["open_ts"] == 900
    assert m["floor_strike"] == 51840.27 and m["expiration_value"] == 51581.43
    assert m["result"] == "no" and m["strike_type"] == "greater_or_equal"
    assert parse_market({**MARKET, "result": "", "expiration_value": ""})["result"] is None


def test_parse_orderbook_bids_only_book():
    ob = {"yes_dollars": [["0.1900", "50.00"], ["0.2000", "10812.01"]],
          "no_dollars": [["0.0010", "2165730.32"], ["0.7900", "1300.07"], ["0.7800", "5"]]}
    r = parse_orderbook(ob, levels=2)
    assert r["yes_bid"] == 0.20 and r["yes_bid_size"] == 10812.01
    assert r["no_bid"] == 0.79 and r["no_bid_size"] == 1300.07
    assert r["yes_ask"] == 0.21 and r["no_ask"] == 0.80
    book = json.loads(r["book_json"])
    assert book["no"][0] == [0.79, 1300.07] and len(book["no"]) == 2


def test_parse_orderbook_empty_side():
    r = parse_orderbook({"yes_dollars": [["0.5", "1"]]})
    assert r["yes_ask"] is None and r["no_ask"] == 0.5


def test_pick_active():
    ms = [{"ticker": "A", "open_time": "2026-12-04T05:00:00Z", "close_time": "2026-12-04T05:15:00Z"},
          {"ticker": "B", "open_time": "2026-12-04T05:15:00Z", "close_time": "2026-12-04T05:30:00Z"}]
    t = parse_market({**MARKET, "open_time": "2026-12-04T05:10:00Z"})["open_ts"]
    assert pick_active(ms, t)["ticker"] == "A"
    assert pick_active(ms, t + 300)["ticker"] == "B"  # exactly 05:15 belongs to B
    assert pick_active(ms, t + 2000) is None


def test_exchange_handlers():
    now = time.time()
    c = Coinbase()
    c.handle({"type": "ticker", "best_bid": "100", "best_ask": "101", "best_bid_size": "1",
              "best_ask_size": "2"}, now)
    c.handle({"type": "match", "side": "sell", "size": "0.5", "price": "101"}, now)  # maker sell => taker buy
    c.handle({"type": "match", "side": "buy", "size": "0.2", "price": "100"}, now)
    assert c.q.mid == 100.5 and abs(c.q.buy_vol - 0.5) < 1e-12 and abs(c.q.sell_vol - 0.2) < 1e-12

    k = Kraken()
    k.handle({"channel": "ticker", "type": "update", "data": [{"bid": 99.0, "ask": 100.0,
                                                               "bid_qty": 1, "ask_qty": 1}]}, now)
    k.handle({"channel": "trade", "type": "update", "data": [{"side": "sell", "qty": 1.5, "price": 99}]}, now)
    assert k.q.mid == 99.5 and k.q.sell_vol == 1.5

    b = Bitstamp()
    b.handle({"event": "data", "channel": "order_book_btcusd",
              "data": {"bids": [["100", "1"], ["99.95", "2"], ["90", "5"]],
                       "asks": [["100.1", "3"], ["200", "1"]]}}, now)
    assert b.q.bid_depth == 3 and b.q.ask_depth == 3
    b.handle({"event": "trade", "channel": "live_trades_btcusd", "data": {"type": 0, "amount": 0.3, "price": 100}}, now)
    assert b.q.buy_vol == 0.3
    assert b.handle({"event": "bts:request_reconnect"}, now) == "reconnect"

    row = b.take_sample(now)
    assert row["buy_vol"] == 0.3 and b.q.buy_vol == 0  # accumulators reset per sample


def test_rest_parsers():
    assert Coinbase().parse_rest({"bid": "1", "ask": "2", "price": "1.5"}) == (1, 2, 1.5)
    assert Kraken().parse_rest({"result": {"XXBTZUSD": {"a": ["2"], "b": ["1"], "c": ["1.5"]}}}) == (1, 2, 1.5)


def test_composite_and_depth():
    c = composite({"a": 100.0, "b": 102.0, "c": 110.0})
    assert c["mean_mid"] == 104.0 and c["median_mid"] == 102.0 and c["n_feeds"] == 3
    assert composite({}) is None
    assert depth_within([["100", "1"], ["99", "1"]], 100.0, bps=10) == 1


def test_health_staleness():
    now = time.time()
    f = Coinbase(stale_after=10)
    f.handle({"type": "ticker", "best_bid": "1", "best_ask": "2"}, now)
    f.last_ws_msg = now
    assert f.healthy(now) and not f.healthy(now + 11)


def test_db_roundtrip_and_proxy(tmp_path):
    conn = db.connect(str(tmp_path / "t.sqlite"))
    m = parse_market({**MARKET, "result": "", "expiration_value": ""})
    db.upsert_market(conn, m)
    db.upsert_market(conn, {**m, "floor_strike": None, "result": "yes"})
    row = conn.execute("SELECT floor_strike, result FROM markets").fetchone()
    assert row["floor_strike"] == 51840.27 and row["result"] == "yes"  # NULL did not clobber

    close = int(m["close_ts"])
    for i in range(-70, 5):  # composite = close+i so the expected average is known
        db.insert_spot(conn, close + i, [{"source": "x", "bid": 1, "ask": 2}],
                       {"mean_mid": float(close + i), "median_mid": 0.0, "n_feeds": 1, "sources": "x"})
    v, n = db.proxy_settlement(conn, close, 60)
    assert n == 60 and v == close - 30.5  # seconds close-60 .. close-1


def test_crossed_book_ignored():
    now = time.time()
    b = Bitstamp()
    b.handle({"event": "data", "channel": "order_book_btcusd",
              "data": {"bids": [["100", "1"]], "asks": [["101", "1"]]}}, now)
    b.handle({"event": "data", "channel": "order_book_btcusd",
              "data": {"bids": [["101.5", "1"]], "asks": [["101", "1"]]}}, now)
    assert b.q.mid == 100.5


def test_candle_row_both_formats():
    from btc15m.backfill import candle_row
    live = {"end_period_ts": 1, "yes_bid": {"close_dollars": "0.42"}, "yes_ask": {"close_dollars": "0.43"},
            "price": {"close_dollars": "0.43"}, "volume_fp": "5", "open_interest_fp": "7"}
    hist = {"end_period_ts": 1, "yes_bid": {"close": "0.42"}, "yes_ask": {"close": "0.43"},
            "price": {"close": "0.43"}, "volume": "5", "open_interest": "7"}
    assert candle_row("T", live) == candle_row("T", hist) == ("T", 1, 0.42, 0.43, 0.43, 5.0, 7.0)


def test_single_instance_lock(tmp_path):
    import subprocess
    import sys
    from btc15m.cli import single_instance
    from btc15m.config import Settings
    s = Settings(db_path=str(tmp_path / "x.sqlite"))
    held = single_instance(s, "record")
    code = ("import sys; from btc15m.cli import single_instance; from btc15m.config import Settings; "
            f"single_instance(Settings(db_path={s.db_path!r}), 'record')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode != 0 and "already running" in r.stderr     # second copy refused
    held.close()
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0   # free again once released
