import math

import numpy as np
import pandas as pd

from btc15m import evaluate as ev
from btc15m.features import baseline_prob, minute_features
from btc15m.fees import edge_after_fee, fee_per_contract, taker_fee
from btc15m.predict import buyers_share, confidence_grade


def test_baseline_symmetry_and_monotonicity():
    p, z = baseline_prob([100.0], [100.0], [600], [1e-3])
    assert abs(p[0] - 0.5) < 1e-12
    p_up, _ = baseline_prob([101.0], [100.0], [600], [1e-3])
    p_dn, _ = baseline_prob([99.0], [100.0], [600], [1e-3])
    assert p_up[0] > 0.5 > p_dn[0] and abs(p_up[0] + p_dn[0] - 1) < 0.01  # dollar vol scales with price
    # less time => more certain
    p_late, _ = baseline_prob([101.0], [100.0], [120], [1e-3])
    assert p_late[0] > p_up[0]


def test_baseline_averaging_variance():
    # tau >= 60: var = s^2 (tau - 40). With s = X*sigma = 1 $/sqrt(s), tau=100 -> sd = sqrt(60)
    _, z = baseline_prob([100.0], [100.0 - math.sqrt(60)], [100], [0.01])
    assert abs(z[0] - 1.0) < 1e-9
    # tau < 60 with observed average: tau=30 -> mean (30*obs + 30*X)/60, var = tau^3/(3*3600)
    _, z = baseline_prob([102.0], [100.0], [30], [0.01 / 1.02], obs_avg=[100.0])
    sd = math.sqrt(30 ** 3 / (3 * 3600))
    assert abs(z[0] - (101.0 - 100.0) / sd) < 1e-9


def test_minute_features_no_lookahead():
    idx = np.arange(60, 60 * 200, 60)
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, len(idx))))
    df = pd.DataFrame({"close": close, "high": close * 1.0005, "low": close * 0.9995}, index=idx)
    full = minute_features(df)
    cut = minute_features(df.iloc[:120])
    common = cut.index
    pd.testing.assert_frame_equal(full.loc[common], cut)  # future bars never change past rows


def test_fees():
    assert taker_fee(0.50, 100) == 1.75
    assert taker_fee(0.50, 1) == 0.02            # rounds up to the cent per order
    assert abs(taker_fee(0.50, 1, rounding="exact") - 0.0175) < 1e-12
    assert fee_per_contract(0.90, 100) == 0.0063 or abs(fee_per_contract(0.90, 100) - 0.0063) < 1e-9
    assert abs(edge_after_fee(0.60, 0.50) - (0.10 - 0.0175)) < 1e-9
    assert edge_after_fee(0.6, None) is None


def test_confidence_grade():
    rel = [{"bin": "0.8-0.9", "n": 1000, "mean_p": 0.85, "hit_rate": 0.85}]
    conf, g, score, dis = confidence_grade(0.85, [0.84, 0.86, 0.85, 0.85], rel, 3, 3, True)
    assert g in ("A", "B") and abs(conf - 0.85) < 1e-12
    _, g2, _, _ = confidence_grade(0.85, [0.50, 0.86, 0.85, 0.85], rel, 3, 3, True)
    assert g2 in ("C", "D")                       # big disagreement with market => low grade
    _, g3, _, _ = confidence_grade(0.52, [0.52, 0.52, 0.52, 0.52], rel, 3, 3, True)
    assert g3 == "D"                              # coin flip => lowest grade
    assert buyers_share(0.2) == 0.6 and buyers_share(None) is None


def test_clustered_ci_wider_than_naive():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(50), 15)
    shared = np.repeat(rng.normal(0, 1, 50), 15)
    a = shared + rng.normal(0, 0.1, len(g))
    mean, lo, hi = ev.clustered_diff_ci(a, np.zeros_like(a), g, n_boot=400)
    naive = 1.96 * a.std() / math.sqrt(len(a))
    assert (hi - lo) / 2 > 2 * naive


def test_paper_book(tmp_path):
    from btc15m import db
    from btc15m.paper import PaperBook, Strategy
    conn = db.connect(str(tmp_path / "p.sqlite"))
    book = PaperBook(conn, [Strategy("s", "p_x", threshold=0.02, contracts=100)])
    pred = {"ticker": "T1", "secs_left": 300, "p_x": 0.70, "yes_ask": 0.60, "no_ask": 0.41, "grade": "B"}
    fills = book.on_prediction(pred, {"no_bid_size": 40, "yes_bid_size": 500})
    assert fills and fills[0]["side"] == "YES" and fills[0]["qty"] == 40   # capped by size at the ask
    assert book.on_prediction(pred, {"no_bid_size": 40}) == []              # one trade per window
    conn.execute("INSERT INTO markets (ticker, open_ts, close_ts, result) VALUES ('T1', 0, 900, 'yes')")
    book.settle()
    pnl = conn.execute("SELECT pnl FROM paper_trades").fetchone()[0]
    fee = 0.0168  # ceil(0.07*40*0.6*0.4 = 0.672 -> $0.68)/40 per contract
    assert abs(pnl - (0.40 * 40 - 0.68)) < 1e-9


def test_out_of_distribution():
    from btc15m.predict import out_of_distribution
    r = {"a": [0.0, 1.0], "b": [-1.0, 1.0]}
    assert out_of_distribution({"a": 0.5, "b": 0.0}, r) == []
    assert out_of_distribution({"a": 1.2, "b": 0.0}, r) == []          # inside slack
    assert out_of_distribution({"a": 2.0, "b": -5.0}, r) == ["a", "b"]
    assert out_of_distribution({"a": 2.0}, None) == []


def test_flow_requires_coverage(tmp_path):
    """Order flow is NaN until 80% of the window has recorded data (e.g. after a restart)."""
    import pandas as pd
    from btc15m import db
    from btc15m.features import add_live_extras
    conn = db.connect(str(tmp_path / "f.sqlite"))
    t0 = 1_000_000
    for t in range(t0, t0 + 100):   # 100 s of data: enough for the 60 s window, not for 300 s
        db.insert_spot(conn, t, [{"source": "x", "bid": 1, "ask": 2, "buy_vol": 3.0, "sell_vol": 1.0}], None)
    rows = pd.DataFrame({"ts": [t0 + 99.5], "close_ts": [t0 + 900], "yes_bid_size": [1.0], "no_bid_size": [1.0]})
    out = add_live_extras(conn, rows, t0 - 10)
    assert abs(out["flow60"].iloc[0] - 0.5) < 1e-9      # (3-1)/(3+1)
    assert np.isnan(out["flow300"].iloc[0])


def test_live_rows_empty_book_side(tmp_path):
    """A snapshot with no YES bid (empty side near close) must not crash the predictor."""
    import time
    from btc15m import db
    from btc15m.features import live_rows
    conn = db.connect(str(tmp_path / "e.sqlite"))
    now = time.time()
    close = (int(now) // 900 + 1) * 900
    for t in range(int(now) - 1800, int(now) + 1):
        db.insert_spot(conn, t, [{"source": "x", "bid": 100.0, "ask": 100.2}],
                       {"mean_mid": 100.1 + (t % 7) * 0.01, "median_mid": 100.1, "n_feeds": 3, "sources": "x"})
    db.upsert_market(conn, {"ticker": "T", "open_ts": close - 900, "close_ts": close, "floor_strike": 100.0})
    db.insert_snapshot(conn, {"ts": now, "ticker": "T", "secs_left": close - now, "floor_strike": 100.0,
                              "yes_bid": None, "yes_ask": 0.001, "no_bid": 0.999, "no_ask": None,
                              "yes_bid_size": None, "no_bid_size": 5.0, "spot_composite": 100.1, "n_feeds": 3})
    df = live_rows(conn, since=now - 1, settled_only=False)
    assert len(df) == 1 and not bool(df["mkt_valid"].iloc[0]) and np.isfinite(df["p_base"].iloc[0])
