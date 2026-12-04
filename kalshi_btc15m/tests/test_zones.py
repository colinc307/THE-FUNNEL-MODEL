import numpy as np
import pandas as pd

from btc15m import zones


def bars(closes, start=60):
    c = np.asarray(closes, float)
    return pd.DataFrame({"close": c, "high": c + 1, "low": c - 1}, index=np.arange(start, start + 60 * len(c), 60))


def test_swing_high_becomes_supply_only_after_k_bars():
    s = bars([100, 101, 102, 110, 102, 101, 100, 99])     # swing high at bar 3 (high 111)
    st, supply, _ = zones.scan(s, k=3)
    assert np.isnan(st["res_level"].iloc[5])                # not yet confirmed (needs 3 bars after)
    assert st["res_level"].iloc[6] < 111 <= st["res_level"].iloc[6] + 5   # zone [111-w, 111]
    assert len(supply) == 1 and supply[0]["hi"] == 111


def test_breakout_up_removes_zone_and_records_break():
    s = bars([100, 101, 102, 110, 102, 101, 100, 99, 105, 112, 113])
    st, supply, _ = zones.scan(s, k=3)
    i = 9                                                   # close 112 > zone top 111
    assert st["brk_up_level"].iloc[i] == 111 and st["brk_up_ts"].iloc[i] == s.index[i]
    assert np.isnan(st["brk_up_level"].iloc[i - 1])
    assert not supply


def test_no_lookahead():
    rng = np.random.default_rng(3)
    c = 100 + np.cumsum(rng.normal(0, 1, 300))
    full, _, _ = zones.scan(bars(c))
    cut, _, _ = zones.scan(bars(c[:200]))
    pd.testing.assert_frame_equal(full.iloc[:200], cut)    # future bars never change past rows


def test_merge_counts_touches():
    s = bars([100, 105, 110, 105, 100, 95, 100, 105, 110.01, 105, 100, 95, 90])
    _, supply, _ = zones.scan(s, k=2)
    assert len(supply) == 1 and supply[0]["touches"] == 2


def test_price_action_rules():
    pa = zones.price_action
    assert pa("YES", 98, 100, 99, 97, None, None)[0] is False          # supply between price and target
    assert pa("YES", 98, 100, 101, 97, None, None)[0] is True          # supply beyond target: path clear
    assert pa("YES", 98, 100, 99, 97, 60, None, 97.5)[0] is True       # just broke supply up
    assert pa("YES", 101, 100, None, None, None, 30, None, 100.5)[0] is False   # support just failed
    assert pa("NO", 102, 100, 103, 101, None, None)[0] is False        # demand between price and target
    assert pa("NO", 102, 100, 103, 101, None, 60, None, 101.5)[0] is True       # just broke demand down
    assert pa(None, 1, 1, 1, 1, None, None)[0] is False
