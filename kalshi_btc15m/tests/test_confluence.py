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


def test_regime_short_term_vs_long_term():
    # long downtrend, then a sharp 3-minute bounce -> short-term LONG inside a long-term SHORT
    rng = np.random.default_rng(0)
    c = list(100 * np.exp(np.cumsum(rng.normal(-0.0004, 0.0003, 90)))) 
    c += [c[-1] * 1.001, c[-1] * 1.002, c[-1] * 1.003]
    sig = cf.minute_signals(bars(c, wick=0.01))
    last = sig.iloc[-1]
    assert last["lt_dir"] == -1 and last["st_dir"] == 1
    r = cf.regime(last.to_dict())
    assert r["label"] == "BOUNCE" and "short-term LONG inside a long-term SHORT" in r["text"]
    assert cf.regime({"lt_dir": 1, "st_dir": -1})["label"] == "PULLBACK"
    assert cf.regime({})["label"] is None


def test_scalp_setup_type_from_side():
    from btc15m.scalp_model import _regime_of, side_features, BANDS
    r = {"lt_dir": -1, "st_dir": 1, "z60": -2.0, "z3": 1.5}
    assert _regime_of(r, "YES") == "counter-trend scalp (bounce)"
    assert _regime_of(r, "NO") == "buy the dip (pullback)"          # short in a downtrend that is bouncing
    f = side_features(r, "YES", 0.4, BANDS[0])
    assert f["counter"] == 1 and f["with_lt"] == -1 and f["with_st"] == 1 and f["f_z60"] == -2.0
