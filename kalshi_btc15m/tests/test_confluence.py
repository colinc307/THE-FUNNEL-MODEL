import numpy as np
import pandas as pd

from btc15m import confluence as cf


def bars(closes, wick=1.0):
    c = np.asarray(closes, float)
    return pd.DataFrame({"close": c, "high": c + wick, "low": c - wick}, index=np.arange(60, 60 + 60 * len(c), 60))


def test_liquidity_sweep_and_no_lookahead():
    c = [100 + (i % 5) for i in range(40)] + [101]
    b = bars(c)
    b.iloc[-1, b.columns.get_loc("low")] = 95          # wick below the 30-bar low (99), close back at 101
    sig = cf.minute_signals(b)
    assert sig["sweep_bull"].iloc[-1] == 1 and sig["sweep_bear"].iloc[-1] == 0
    full = cf.minute_signals(bars([100 + np.sin(i / 3) * 5 for i in range(200)]))
    cut = cf.minute_signals(bars([100 + np.sin(i / 3) * 5 for i in range(120)]))
    pd.testing.assert_frame_equal(full.iloc[:120], cut)


def test_fair_value_gap():
    sig = cf.minute_signals(bars([100] * 30 + [100, 103, 106, 107], wick=0.5))   # low 105.5 > high two back 100.5
    assert sig["fvg_bull"].iloc[-1] == 1 and sig["fvg_bear"].iloc[-1] == 0


def test_grades():
    strong_long = {"sweep_bull": 1, "brk_up_ago": 60, "fvg_bull": 1, "ema_trend": 1, "rsi14": 60, "rsi_d3": 3,
                   "buyers_1m": 0.65, "p_model": 0.7}
    g = cf.grade(strong_long)
    assert g["direction"] == "LONG" and g["grade"] == "A" and g["score"] == 2 + 2 + 1 + 1 + 1 + 1 + 1
    # same stack but the model disagrees -> not A
    assert cf.grade({**strong_long, "p_model": 0.3})["grade"] == "B"
    # no structure confluence -> at most B even with a high score
    no_struct = {"fvg_bull": 1, "rej_bull": 1, "ema_trend": 1, "rsi14": 60, "rsi_d3": 2, "buyers_1m": 0.7, "p_model": 0.8}
    assert cf.grade(no_struct)["grade"] == "B"
    c = cf.grade({"ema_trend": -1, "buyers_1m": 0.3, "p_model": 0.35})
    assert c["direction"] == "SHORT" and c["grade"] == "C"
    assert cf.grade({"ema_trend": 1})["grade"] is None
    # CVD divergence: price down 5 min, net buying -> long point
    d = cf.grade({"zmom5": -1.0, "flow300": 0.3})
    assert any(r["name"] == "CVD divergence" and r["dir"] == 1 for r in d["reasons"])
