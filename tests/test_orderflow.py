import pytest

import orderflow as of
from strategy import signal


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
    assert of.buckets(tr, 0, 40, 15) == [(0, 1.0, 2.0), (15, 0.5, 0.0), (30, 0.0, 4.0)]


def test_cvd():
    tr = [T(3, 5, 1.0, "sell"), T(1, 1, 2.0, "buy"), T(2, 3, 0.5, "buy"), T(0, -5, 9, "buy")]
    assert of.cvd(tr, start=0) == [(1, 2.0), (3, 2.5), (5, 1.5)]   # time order, ignores pre-open trade
    assert of.cvd([], 0) == []


def test_flow_context():
    assert of.flow_context("yes", 50) == "confirms"
    assert of.flow_context("no", 50) == "disagrees"
    assert of.flow_context("NO", -40) == "confirms"
    assert of.flow_context("yes", 5) == "neutral"
    assert of.flow_context(None, 80) == "neutral"


def test_signal_grades():
    # 10 contracts at 0.60: fee ceil(0.07*10*.6*.4=0.168)=0.17 -> 1.7c per contract
    d = signal(0.70, 0.60, 0.41, 600, threshold=0.03, contracts=10)
    assert d["action"] == "UP · BUY YES" and d["side"] == "yes"
    assert d["edge"] == pytest.approx(0.70 - 0.60 - 0.017)
    assert d["grade"] == "A"                                              # 8.3c >= 6c
    assert signal(0.66, 0.60, 0.41, 600, 0.03, 10)["grade"] == "B"        # 4.3c
    assert signal(0.645, 0.60, 0.41, 600, 0.03, 10)["action"] == "NO EDGE"
    assert signal(0.20, 0.25, 0.70, 600, 0.03, 10)["action"] == "DOWN · BUY NO"
    assert signal(0.90, 0.60, 0.41, 30, 0.03, 10)["action"] == "NO EDGE"  # too close to close
    assert signal(None, 0.5, 0.5, 600)["action"] == "NO EDGE"
