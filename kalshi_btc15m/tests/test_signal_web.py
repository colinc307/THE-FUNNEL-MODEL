import json
import threading
import urllib.request

from btc15m.config import Settings
from btc15m.signal import evaluate

GOOD = {"p_champion": 0.80, "p_market": 0.79, "p_base": 0.81, "p_lr": 0.80, "p_lgbm_resid": 0.80,
        "yes_ask": 0.70, "no_ask": 0.31, "edge_yes": 0.09, "edge_no": -0.12, "n_feeds": 3,
        "secs_left": 400, "ood": None, "grade": "A", "disagreement": 0.007, "buyers_1m": 0.6}


def test_signal_fires_only_when_everything_passes():
    assert Settings().signal_mode == "edge"                                              # default
    e = Settings()
    sig = evaluate(GOOD, e, "lgbm_resid", 3, ["YES", "YES"])
    assert sig["action"] == "BUY YES" and all(c["ok"] for c in sig["checks"])
    # default edge mode: a negative edge or no proven model blocks the BUY
    assert evaluate({**GOOD, "edge_yes": -0.02}, e, "lgbm_resid", 3, ["YES", "YES"])["action"] == "WAITING"
    # confidence mode: no proven edge / negative edge are shown but do not block
    s = Settings(signal_mode="confidence")
    assert evaluate({**GOOD, "edge_yes": -0.02}, s, "market", 3, ["YES", "YES"])["action"] == "BUY YES"
    assert evaluate(GOOD, e, "market", 3, ["YES", "YES"])["action"] == "WAITING"        # edge mode: no proven edge
    assert evaluate({**GOOD, "edge_yes": 0.01}, e, "lgbm_resid", 3, ["YES", "YES"])["action"] == "WAITING"
    # each single failure => WAITING
    assert evaluate(GOOD, s, "lgbm_resid", 3, ["YES"])["action"] == "WAITING"           # not stable yet
    for k, v in (("grade", "B"), ("n_feeds", 2), ("secs_left", 45), ("ood", "sig15"), ("yes_ask", 0.95),
                 ("p_champion", 0.70),
                 ("p_base", 0.40), ("buyers_1m", 0.2), ("disagreement", 0.2), ("yes_ask", None)):
        sig = evaluate({**GOOD, k: v}, s, "lgbm_resid", 3, ["YES", "YES"])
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
