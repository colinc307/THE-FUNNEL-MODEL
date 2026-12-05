import json
import time

import pytest

from btc15m import db, stats
from btc15m.scalp import SCALP_SCHEMA


def setup(tmp_path):
    conn = db.connect(str(tmp_path / "s.sqlite"))
    day0 = (int(time.time()) // 86400 - 1) * 86400            # yesterday 00:00 UTC
    for w in range(20):
        close = day0 + 3600 + w * 900
        res = "yes" if w % 2 == 0 else "no"
        db.upsert_market(conn, {"ticker": f"T{w}", "open_ts": close - 900, "close_ts": close, "result": res})
        for left in (600, 300, 60):
            # market always right; baseline right 3 windows out of 4; lgbm_nomkt always wrong
            truth = 1.0 if res == "yes" else 0.0
            pb = truth if w % 4 else 1 - truth
            conn.execute("INSERT INTO predictions (ts, ticker, secs_left, p_market, p_base, p_baseline_cal, p_lgbm_nomkt) "
                         "VALUES (?,?,?,?,?,?,?)", (close - left, f"T{w}", left, 0.8 * truth + 0.1,
                                                    0.7 * pb + 0.15, 0.7 * pb + 0.15, 0.85 - 0.7 * truth))
    conn.executescript(SCALP_SCHEMA)
    for i, pnl in enumerate((5.0, -3.0, 2.0)):
        conn.execute("INSERT INTO paper_scalps (strategy, ticker, side, exit_ts, exit_reason, pnl) VALUES (?,?,?,?,?,?)",
                     ("scalp_x", f"T{i}", "YES", day0 + 5000 + i, "take_profit" if pnl > 0 else "time", pnl))
    conn.commit()
    return conn, time.strftime("%Y-%m-%d", time.gmtime(day0))


def test_refresh_scores_models_and_strategies(tmp_path):
    conn, day = setup(tmp_path)
    ms, ss = stats.refresh(conn)
    m = ms.set_index("model")
    assert m.loc["market", "hit_5m"] == 1.0 and m.loc["base", "hit_5m"] == pytest.approx(0.75)
    assert m.loc["lgbm_nomkt", "hit_10m"] == 0.0 and m.loc["market", "windows"] == 20
    assert m.loc["lgbm_nomkt", "brier_vs_mkt"] > 0 > -1
    s = ss.set_index("strategy").loc["scalp_x"]
    assert (s.trades, s.wins, s.losses, s.tp_hits) == (3, 2, 1, 2) and s.pnl == pytest.approx(4.0)
    h = stats.history(conn)
    assert any(r["day"] == day and r["model"] == "base" for r in h["models"])


def test_weights_favour_recently_accurate_models_and_blend(tmp_path):
    conn, _ = setup(tmp_path)
    conn.execute("UPDATE predictions SET p_lgbm_nomkt = p_lgbm_nomkt")      # no-op; 60 preds < 500 -> equal
    stats.refresh(conn)
    w = stats.update_weights(conn, str(tmp_path))
    assert w["basis"].startswith("equal")
    conn.execute("UPDATE model_daily SET preds = 1000")                     # pretend enough history
    w = stats.update_weights(conn, str(tmp_path))["weights"]
    assert w["base"] > 0.4 and w["lgbm_nomkt"] < 0.05                         # the always-wrong model is muted
    saved = json.loads((tmp_path / "weights.json").read_text(encoding="utf-8"))
    p = stats.blend({"p_base": 0.7, "p_baseline_cal": 0.7, "p_lgbm_nomkt": 0.1}, saved)
    assert 0.68 < p <= 0.7 + 1e-9
    assert stats.blend({"p_base": 0.6}, None) == pytest.approx(0.6)          # equal weights, missing models skipped
