import json

import pytest
import threading
import urllib.request

from btc15m.config import Settings
from btc15m.signal import evaluate

GOOD = {"p_champion": 0.80, "p_market": 0.79, "p_base": 0.81, "p_lr": 0.80, "p_lgbm_resid": 0.80,
        "yes_ask": 0.70, "no_ask": 0.31, "edge_yes": 0.09, "edge_no": -0.12, "n_feeds": 3,
        "secs_left": 400, "ood": None, "grade": "A", "disagreement": 0.007, "buyers_1m": 0.6,
        "disagree_band": "6-10pt 5-10m", "disagree_ok": 1.0}
Y4 = ["YES"] * 4


def test_signal_fires_only_when_everything_passes():
    assert Settings().signal_mode == "edge"                                              # default
    e = Settings()
    sig = evaluate(GOOD, e, "lgbm_resid", 3, Y4)
    assert sig["action"] == "BUY YES" and all(c["ok"] for c in sig["checks"] if c["gate"])
    # default edge mode: a negative edge or no proven model blocks the BUY
    assert evaluate({**GOOD, "edge_yes": -0.02}, e, "lgbm_resid", 3, Y4)["action"] == "WAITING"
    # confidence mode: no proven model / unproven disagreement band are shown but do not block...
    s = Settings(signal_mode="confidence")
    assert evaluate({**GOOD, "disagree_ok": 0.0}, s, "market", 3, Y4)["action"] == "BUY YES"
    # ...but the fee gate applies in every mode: expected profit after fees must be >= 1c
    assert evaluate({**GOOD, "edge_yes": 0.005}, s, "market", 3, Y4)["action"] == "WAITING"
    # edge mode: the disagreement band must have made money out-of-sample
    assert evaluate({**GOOD, "disagree_ok": 0.0}, e, "lgbm_resid", 3, Y4)["action"] == "WAITING"
    assert evaluate(GOOD, e, "market", 3, Y4)["action"] == "WAITING"        # edge mode: no proven edge
    assert evaluate({**GOOD, "edge_yes": 0.01}, e, "lgbm_resid", 3, Y4)["action"] == "WAITING"
    # each single failure => WAITING
    assert evaluate(GOOD, s, "lgbm_resid", 3, ["YES"])["action"] == "WAITING"           # not stable yet
    for k, v in (("grade", "B"), ("n_feeds", 2), ("secs_left", 45), ("ood", "sig15"), ("yes_ask", 0.95),
                 ("p_champion", 0.70),
                 ("p_base", 0.40), ("buyers_1m", 0.2), ("disagreement", 0.2), ("yes_ask", None)):
        sig = evaluate({**GOOD, k: v}, s, "lgbm_resid", 3, Y4)
        assert sig["action"] == "WAITING", k
    assert evaluate({**GOOD, "p_champion": None}, s, "lgbm_resid", 3, [])["action"] == "WAITING"


def test_web_serves_state(tmp_path):
    from http.server import ThreadingHTTPServer
    from btc15m import db, web
    s = Settings(db_path=str(tmp_path / "w.sqlite"))
    db.connect(s.db_path)
    hub = web.Hub(s, str(tmp_path / "models"))
    hub.state_json = json.dumps(web.StateBuilder(s, str(tmp_path / "models")).build()).encode()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(hub))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    st = json.load(urllib.request.urlopen(base + "/api/state"))
    assert st["signal"]["action"] == "WAITING" and st["paper_only"] is True
    assert b"Funnel Model" in urllib.request.urlopen(base + "/").read()
    srv.shutdown()


MODEL_GOOD = {**GOOD, "p_model": 0.80, "p_base": 0.80, "p_baseline_cal": 0.79, "p_lgbm_nomkt": 0.81,
              "p_market": 0.40, "grade": "C", "spot": 100.0, "strike": 99.0,
              "res_level": 101.0, "sup_level": 99.5, "brk_up_ago": None, "brk_dn_ago": None}


def test_model_mode():
    m = Settings(signal_mode="model", signal_min_edge=0.02, signal_min_confidence=0.70)
    sig = evaluate(MODEL_GOOD, m, "market", 3, Y4)
    # judged on the market-free models even though the Kalshi price says 40% and grade is C
    assert sig["action"] == "BUY YES", sig["reason"]
    assert sig["edge"] == pytest.approx(0.80 - 0.70 - 0.0147)        # ceil(0.07*100*.7*.3)=1.47c
    # supply zone between price and target, not broken -> blocked
    blocked = {**MODEL_GOOD, "spot": 98.0, "res_level": 98.5}
    assert evaluate(blocked, m, "market", 3, Y4)["action"] == "WAITING"
    # ...unless price just broke supply upward
    broke = {**blocked, "brk_up_ago": 120, "brk_up_level": 97.9}
    assert evaluate(broke, m, "market", 3, Y4)["action"] == "BUY YES"
    # only one market-free estimate (no trained model) -> models-agree fails
    one = {**MODEL_GOOD, "p_baseline_cal": None, "p_lgbm_nomkt": None}
    assert evaluate(one, m, "market", 3, Y4)["action"] == "WAITING"
    # still needs edge vs the price you pay
    assert evaluate({**MODEL_GOOD, "yes_ask": 0.79}, m, "market", 3, Y4)["action"] == "WAITING"


def test_setup_marks_on_chart(tmp_path):
    from btc15m import db, web
    s = Settings(db_path=str(tmp_path / "m.sqlite"))
    conn = db.connect(s.db_path)
    conn.execute("INSERT INTO markets (ticker, open_ts, close_ts, result) VALUES ('T1', 0, 900, 'yes')")
    rows = [(100, "LONG", "C"), (105, "LONG", "C"), (110, "LONG", "A"), (115, "LONG", "B"),
            (120, "SHORT", "B"), (500, "LONG", "C")]
    for ts, d, g in rows:
        conn.execute("INSERT INTO predictions (ts, ticker, spot, setup_dir, setup_grade, setup_score) "
                     "VALUES (?, 'T1', 100.0, ?, ?, 4)", (ts, d, g))
    conn.commit()
    marks = web.StateBuilder(s, str(tmp_path / "models")).setup_marks(0)
    got = [(m["ts"], m["dir"], m["grade"], m["won"]) for m in marks]
    # first C, upgrade to A, first SHORT, and a LONG re-fire after a long silence
    assert got == [(100, "LONG", "C", True), (110, "LONG", "A", True), (120, "SHORT", "B", False),
                   (500, "LONG", "C", True)]


def test_round_call_initial_current_flips_and_history(tmp_path):
    import time as _t
    from btc15m import db, web
    s = Settings(db_path=str(tmp_path / "c.sqlite"))
    conn = db.connect(s.db_path)
    now = _t.time()
    conn.execute("INSERT INTO markets (ticker, open_ts, close_ts, result) VALUES ('OLD', ?, ?, 'yes')", (now - 1800, now - 900))
    conn.execute("INSERT INTO markets (ticker, open_ts, close_ts) VALUES ('NOW', ?, ?)", (now - 300, now + 600))
    ins = "INSERT INTO predictions (ts, ticker, secs_left, p_model, p_market) VALUES (?, ?, ?, ?, ?)"
    conn.execute(ins, (now - 1795, "OLD", 895, 0.66, 0.45))   # initial UP (MEDIUM) -> right; market said DOWN
    conn.execute(ins, (now - 1000, "OLD", 100, 0.40, 0.45))   # final call DOWN -> wrong
    for k, p in enumerate([0.72, 0.60, 0.45, 0.40, 0.58]):    # UP -> DOWN -> UP: 2 flips
        conn.execute(ins, (now - 295 + k * 10, "NOW", 895 - k * 10, p, 0.5))
    conn.commit()
    b = web.StateBuilder(s, str(tmp_path / "models"))
    c = b.call_now({"ticker": "NOW", "open_ts": now - 300, "close_ts": now + 600})
    assert c["initial"]["dir"] == "UP" and c["initial"]["rating"] == "HIGH" and not c["initial"]["late"]
    assert c["current"]["dir"] == "UP" and c["current"]["rating"] == "LOW" and c["flips"] == 2
    h = b.call_history(now)
    assert h["n"] == 1 and h["right"] == 1 and h["by_rating"] == {"MEDIUM": [1, 1]}
    assert h["final"] == [1, 0] and h["market"] == [1, 0]
