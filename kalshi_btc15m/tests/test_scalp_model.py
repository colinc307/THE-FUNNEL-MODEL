import numpy as np
import pandas as pd
import pytest

from btc15m import scalp_model as sm
from btc15m.fees import fee_per_contract


def rows(tk, mids, y, spread=0.02, start_left=840):
    n = len(mids)
    m = np.array(mids)
    return pd.DataFrame({"ticker": tk, "ts": np.arange(n) * 60.0, "close_ts": 1000.0,
                         "secs_left": start_left - 60.0 * np.arange(n), "yes_bid": m - spread / 2,
                         "yes_ask": m + spread / 2, "y": y, "z_base": 0.5, "zmom1": 0.2, "flow60": 0.4,
                         "clv3": 0.3, "z_res": 1.0, "z_sup": 2.0, "brk_up": 1, "brk_dn": 0})


def test_outcomes_match_paper_scalp_rules():
    ds = sm.build_dataset(rows("A", [0.30, 0.40, 0.56, 0.80], y=1))
    low_yes = ds[(ds.band == "low") & (ds.side == "YES")].iloc[0]           # bought YES at .31
    assert low_yes.hit == 1
    fees = fee_per_contract(0.31, 100) + fee_per_contract(0.55, 100)        # sold at the .55 bid
    assert low_yes.pnl == pytest.approx(0.55 - 0.31 - fees)
    # NO was 1-.29=.71 at the start: outside both bands -> no NO setup at row 0
    assert not ((ds.side == "NO") & (ds.ts == 0)).any()


def test_features_are_mirrored_for_the_side_bought():
    r = rows("B", [0.5], y=1).iloc[0].to_dict()
    yes = sm.side_features(r, "YES", 0.51, sm.BANDS[1])
    no = sm.side_features(r, "NO", 0.51, sm.BANDS[1])
    assert yes["f_z"] == -no["f_z"] == 0.5 and yes["f_flow60"] == -no["f_flow60"] == 0.4
    assert yes["z_against"] == 1.0 and no["z_against"] == 2.0                # supply above vs demand below
    assert yes["brk_for"] == 1 and no["brk_against"] == 1


def test_scalp_signal_needs_profit_probability_and_flow():
    best = {"scalp_side": "YES", "scalp_exp": 0.03, "scalp_p_hit": 0.6}
    assert sm.scalp_signal(best, 0.55)[0] == "YES"
    assert sm.scalp_signal(best, 0.30)[0] is None                            # sellers dominating
    assert sm.scalp_signal({**best, "scalp_exp": 0.01}, 0.55)[0] is None
    assert sm.scalp_signal({**best, "scalp_p_hit": 0.5}, 0.55)[0] is None
    assert sm.scalp_signal({**best, "scalp_side": "NO"}, 0.30)[0] == "NO"    # sellers help a NO
    assert sm.scalp_signal(None, 0.5)[0] is None
