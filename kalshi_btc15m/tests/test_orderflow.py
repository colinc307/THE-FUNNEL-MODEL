import pytest

from btc15m import orderflow as of
from btc15m.strategy import decide


def T(i, ts, size, side, price=100.0):
    return {"id": i, "ts": ts, "price": price, "size": size, "side": side}


def test_aggressor_conversion():
    assert of.aggressor_side("sell") == "buy"     # maker sold -> taker bought
    assert of.aggressor_side("buy") == "sell"
    with pytest.raises(ValueError):
        of.aggressor_side("x")
    rows = [{"trade_id": 2, "side": "sell", "size": "0.5", "price": "100", "time": "2026-01-01T00:00:01Z"},
            {"trade_id": 1, "side": "buy", "size": "0.2", "price": "99", "time": "2026-01-01T00:00:00.500000Z"}]
    t = of.parse_coinbase_trades(rows)
    assert [x["id"] for x in t] == [1, 2]
    assert t[0]["side"] == "sell" and t[1]["side"] == "buy"
    assert t[1]["ts"] - t[0]["ts"] == pytest.approx(0.5)


def test_merge_dedups_and_prunes():
    store = of.merge({}, [T(1, 10, 1, "buy"), T(2, 20, 1, "sell")])
    of.merge(store, [T(2, 20, 1, "sell"), T(3, 30, 1, "buy")], keep_since=15)
    assert sorted(store) == [2, 3]


def test_pressure():
    tr = [T(1, 0, 1.0, "buy"), T(2, 100, 3.0, "buy"), T(3, 110, 1.0, "sell")]
    assert of.pressure(tr, now=120, window=120) == pytest.approx(100 * (4 - 1) / 5)
    assert of.pressure(tr, now=120, window=30) == pytest.approx(100 * (3 - 1) / 4)   # first trade outside
    assert of.pressure([T(1, 0, 1, "sell")], now=10, window=60) == -100
    assert of.pressure([], now=10) is None


def test_volumes_and_buckets():
    tr = [T(1, 0, 1.0, "buy"), T(2, 14.9, 2.0, "sell"), T(3, 15, 0.5, "buy"), T(4, 31, 4, "sell")]
    assert of.volumes(tr, 0, 15) == (1.0, 2.0)
    b = of.buckets(tr, 0, 40, 15)
    assert b == [(0, 1.0, 2.0), (15, 0.5, 0.0), (30, 0.0, 4.0)]


def test_cvd():
    tr = [T(3, 5, 1.0, "sell"), T(1, 1, 2.0, "buy"), T(2, 3, 0.5, "buy"), T(0, -5, 9, "buy")]
    assert of.cvd(tr, start=0) == [(1, 2.0), (3, 2.5), (5, 1.5)]   # sorted by time, ignores pre-open trade
    assert of.cvd([], 0) == []


def test_flow_context():
    assert of.flow_context("YES", 50) == "confirms"
    assert of.flow_context("NO", 50) == "disagrees"
    assert of.flow_context("NO", -40) == "confirms"
    assert of.flow_context("YES", 5) == "neutral"
    assert of.flow_context(None, 80) == "neutral"


def test_decide():
    d = decide(0.70, yes_ask=0.60, no_ask=0.41, threshold=0.03)
    assert d["side"] == "YES" and d["action"] == "UP · BUY YES"
    assert d["edge"] == pytest.approx(0.70 - 0.60 - 0.0168)       # ceil(0.07*100*0.6*0.4)=1.68 -> 1.68c
    assert d["grade"] == "A"                                         # 8.3c >= 2 x 3c
    assert decide(0.66, 0.60, 0.41, 0.03)["grade"] == "B"            # 4.3c: above 3c, below 6c
    assert decide(0.645, 0.60, 0.41, 0.03)["action"] == "NO EDGE"   # 2.8c: below threshold
    assert decide(0.50, 0.51, 0.50, 0.03)["action"] == "NO EDGE"
    assert decide(0.20, 0.25, 0.70, 0.03)["action"] == "DOWN · BUY NO"
    assert decide(None, 0.5, 0.5)["action"] == "NO EDGE"
