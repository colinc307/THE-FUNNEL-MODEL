import numpy as np
import pandas as pd
import pytest

from features import (baseline_prob, compute_features, effective_variance, lagged,
                      realized_vol)
from strategy import decide, edges


def make_snaps(n=400, step=5.0, start=1_765_000_000.0, spot0=60_000.0, seed=0):
    rng = np.random.default_rng(seed)
    ts = start + np.arange(n) * step
    spot = spot0 * np.exp(np.cumsum(rng.normal(0, 3e-4, n)))
    return pd.DataFrame({"ts": ts, "spot_composite": spot, "floor_strike": spot0,
                         "yes_bid": 0.48, "yes_ask": 0.50, "no_bid": 0.50, "no_ask": 0.52,
                         "secs_left": 600.0, "ticker": "T", "feeds_ok": 3})


def test_baseline_at_the_money_is_half():
    p = baseline_prob(60_000, 60_000, 1e-4, 600)
    assert p == pytest.approx(0.5, abs=0.01)


def test_baseline_monotonic_in_distance():
    p = baseline_prob(np.array([59_900, 60_000, 60_100]), 60_000, 1e-4, 600)
    assert p[0] < p[1] < p[2]


def test_baseline_converges_to_indicator_as_time_runs_out():
    assert baseline_prob(60_010, 60_000, 1e-4, 0) == pytest.approx(0.999)
    assert baseline_prob(59_990, 60_000, 1e-4, 0) == pytest.approx(0.001)


def test_more_time_pulls_toward_half():
    near = baseline_prob(60_050, 60_000, 1e-4, 120)
    far = baseline_prob(60_050, 60_000, 1e-4, 800)
    assert near > far > 0.5


def test_effective_variance_continuous_at_60s():
    assert effective_variance(1.0, 60.0) == pytest.approx(20.0)
    assert effective_variance(1.0, 60.0001) == pytest.approx(20.0, abs=1e-3)
    assert effective_variance(1.0, 900) == pytest.approx(860.0)


def test_realized_vol_recovers_known_sigma():
    rng = np.random.default_rng(1)
    n, step, sigma = 5000, 5.0, 2e-4
    ts = pd.Series(np.arange(n) * step)
    spot = pd.Series(50_000 * np.exp(np.cumsum(rng.normal(0, sigma * np.sqrt(step), n))))
    v = realized_vol(ts, spot, "900s")
    assert v.iloc[-1] == pytest.approx(sigma, rel=0.15)


def test_realized_vol_uses_only_past_data():
    s = make_snaps()
    v1 = realized_vol(s["ts"], s["spot_composite"], "300s")
    s2 = s.copy()
    s2.loc[300:, "spot_composite"] *= 1.05   # change the future
    v2 = realized_vol(s2["ts"], s2["spot_composite"], "300s")
    pd.testing.assert_series_equal(v1.iloc[:300], v2.iloc[:300])


def test_lagged_returns_value_at_or_before():
    ts = pd.Series([0.0, 5, 10, 15, 20, 70])
    vals = pd.Series([1.0, 2, 3, 4, 5, 6])
    out = lagged(ts, vals, 60)
    assert np.isnan(out.iloc[0])          # nothing 60s before t=0
    assert out.iloc[5] == 3.0             # t=70 -> value at t=10


def test_compute_features_columns_and_values():
    f = compute_features(make_snaps())
    for col in ["dist_usd", "dist_pct", "vol_1m", "vol_5m", "vol_15m", "mom_1m", "mom_5m",
                "spread", "mid", "tod_sin", "dow", "baseline_prob"]:
        assert col in f
    r = f.iloc[-1]
    assert r["spread"] == pytest.approx(0.02)
    assert r["mid"] == pytest.approx(0.49)
    assert r["dist_usd"] == pytest.approx(r["spot_composite"] - 60_000)
    assert r["dist_pct"] == pytest.approx(r["dist_usd"] / 60_000)
    assert 0 <= r["dow"] <= 6
    assert f["baseline_prob"].between(0, 1).all()


def test_edges_subtract_fee_and_ask():
    e = edges(0.60, 0.50, 0.52, contracts=10)
    assert e["yes"] == pytest.approx(0.60 - 0.50 - 0.018)
    assert e["no"] == pytest.approx(0.40 - 0.52 - 0.018)


def test_decide_respects_threshold_and_time():
    assert decide(0.60, 0.50, 0.52, 600, threshold=0.05, contracts=10)[0] == "yes"
    assert decide(0.60, 0.50, 0.52, 600, threshold=0.10, contracts=10) is None
    assert decide(0.60, 0.50, 0.52, 30, threshold=0.0, contracts=10) is None
