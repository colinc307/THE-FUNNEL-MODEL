"""Live dashboard ("Funnel Model"): `btc15m web` serves http://localhost:8000.

Read-only view of the database written by `btc15m record` and `btc15m predict`.
Standard library only (http.server + Server-Sent Events); nothing here can trade.

Endpoints
  /                     dashboard page (btc15m/static/dashboard.html)
  /api/state            everything the page shows, as JSON (recomputed once a second)
  /api/stream           the same state pushed once a second (text/event-stream)
  /api/history          per-second price and order flow for the current window, Kalshi mid
                        and model probability (the page loads this once per window)
  /api/screenshot       POST an image: chart analysis by Claude (needs the `vision` extra
                        and Anthropic credentials, see README)
  /api/options          BTC options context from Deribit's public API (implied volatility)
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import db
from .config import Settings
from .scalp import live_summary as scalp_summary
from .signal import evaluate as eval_signal

log = logging.getLogger("btc15m.web")
STATIC = Path(__file__).parent / "static"
FLOW_WINDOWS = (30, 60, 300)


def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _row(r) -> dict | None:
    return None if r is None else {k: (_num(r[k]) if isinstance(r[k], float) else r[k]) for k in r.keys()}


def rating(p: float | None) -> str:
    """Confidence label for a P(UP): how far the model leans from 50/50."""
    if p is None:
        return "NO DATA"
    c = max(p, 1 - p)
    return "HIGH" if c >= 0.70 else "MEDIUM" if c >= 0.60 else "LOW" if c >= 0.55 else "COIN FLIP"


def _p_call(r) -> float | None:
    """The call uses the market-free model blend (p_model), falling back to the baseline."""
    for k in ("p_model", "p_base"):
        v = r[k] if k in r.keys() else None
        if v is not None and math.isfinite(v):
            return float(v)
    return None


def _lean(p: float | None) -> dict:
    if p is None:
        return {"dir": None, "label": "NO DATA", "p_up": None}
    d = "UP" if p >= 0.5 else "DOWN"
    c = max(p, 1 - p)
    label = ("Strong " if c >= 0.8 else "Lean ") + d if c >= 0.6 else "Mixed"
    return {"dir": d, "label": label, "p_up": p, "confidence": c}


class StateBuilder:
    """Builds the dashboard state from SQLite. One instance per thread (sqlite connections)."""

    def __init__(self, s: Settings, models_dir: str):
        self.s = s
        self.models_dir = models_dir
        import os
        from .config import ROOT
        self.reports_dir = os.environ.get("BTC15M_REPORTS_DIR") or str(ROOT / "reports")
        self.conn = db.connect(s.db_path)
        from .paper import PAPER_SCHEMA
        self.conn.executescript(PAPER_SCHEMA)
        self._slow: dict = {}
        self._slow_ts = 0.0
        self._meta: dict | None = None
        self._meta_mtime = 0.0

    # ----- model metadata (reloaded when the model file changes) -----
    def meta(self) -> dict | None:
        path = Path(self.models_dir) / "models.pkl"
        try:
            mt = path.stat().st_mtime
        except OSError:
            return None
        if mt != self._meta_mtime:
            import pickle
            with open(path, "rb") as f:
                m = pickle.load(f)["meta"]
            self._meta = {
                "champion": m.get("champion"), "trained_at": m.get("trained_at"),
                "train_windows": m.get("train_windows"),
                "oos": [{k: _num(r.get(k)) if k != "model" else r["model"]
                         for k in ("model", "n_windows", "brier", "logloss", "ll_diff", "ll_lo", "ll_hi")}
                        for r in m.get("oos_scores", [])],
                "feature_gate": {g: {k: (_num(v) if isinstance(v, float) else v) for k, v in r.items()}
                                 for g, r in (m.get("feature_gate") or {}).items()},
            }
            self._meta_mtime = mt
        return self._meta

    # ----- order flow -----
    def pressure(self, now: float, price: float | None = None) -> dict:
        out = {}
        for w in FLOW_WINDOWS:
            r = self.conn.execute(
                "SELECT SUM(buy_vol) b, SUM(sell_vol) s, COUNT(DISTINCT CAST(ts AS INTEGER)) n "
                "FROM spot_ticks WHERE ts > ?", (now - w,)).fetchone()
            b, s_, n = r["b"] or 0.0, r["s"] or 0.0, r["n"] or 0
            cov = n / w
            buyers = (b / (b + s_)) if (b + s_) > 0 and cov >= 0.8 else None
            out[f"{w}s"] = {
                "buy_btc": b, "sell_btc": s_, "coverage": cov, "buyers": buyers,
                "buy_usd": b * price if price else None, "sell_usd": s_ * price if price else None,
                "delta_usd": (b - s_) * price if price else None,
                "label": None if buyers is None else
                ("Buyers pressing" if buyers >= 0.55 else "Sellers pressing" if buyers <= 0.45 else "Balanced"),
            }
        per = self.conn.execute(
            "SELECT source, SUM(buy_vol) b, SUM(sell_vol) s FROM spot_ticks WHERE ts > ? GROUP BY source",
            (now - 60,)).fetchall()
        out["by_exchange"] = {r["source"]: {"buy_btc": r["b"] or 0.0, "sell_btc": r["s"] or 0.0} for r in per}
        return out

    def tape(self, now: float, window: float = 60, max_bubbles: int = 500,
             min_bubble_usd: float = 250, min_print_usd: float = 2500) -> dict:
        """Recent individual taker trades. Dust is dropped; the tape lists the larger prints."""
        rows = self.conn.execute(
            "SELECT ts, source, price, size, side, price * size usd FROM trades WHERE ts > ? ORDER BY ts",
            (now - window,)).fetchall()
        trades = [[r["ts"], r["source"], r["price"], r["usd"], r["side"]] for r in rows if r["usd"]]
        bubbles = [x for x in trades if x[3] >= min_bubble_usd]
        if len(bubbles) > max_bubbles:  # keep the biggest prints
            bubbles = sorted(sorted(bubbles, key=lambda x: -x[3])[:max_bubbles], key=lambda x: x[0])
        prints = [x for x in trades if x[3] >= min_print_usd][-14:][::-1]
        return {"window": window, "bubbles": bubbles, "recent": prints, "n": len(trades),
                "min_print_usd": min_print_usd}

    def feeds(self, now: float) -> list[dict]:
        rows = self.conn.execute(
            "SELECT t.source, t.ts, t.bid, t.ask, t.via FROM spot_ticks t JOIN "
            "(SELECT source, MAX(ts) ts FROM spot_ticks WHERE ts > ? GROUP BY source) m "
            "USING(source, ts)", (now - 120,)).fetchall()
        have = {r["source"]: r for r in rows}
        out = []
        for name in self.s.sources:
            r = have.get(name)
            age = None if r is None else now - r["ts"]
            mid = None if r is None or r["bid"] is None or r["ask"] is None else (r["bid"] + r["ask"]) / 2
            out.append({"name": name, "age": age, "mid": mid, "via": r["via"] if r else None,
                        "up": age is not None and age < self.s.feed_stale_after_s})
        return out

    # ----- slow parts (every 15 s) -----
    def slow(self, now: float) -> dict:
        if now - self._slow_ts < 15 and self._slow:
            return self._slow
        recent = []
        for m in self.conn.execute(
                "SELECT ticker, close_ts, floor_strike, expiration_value, result FROM markets "
                "WHERE result IS NOT NULL ORDER BY close_ts DESC LIMIT 12").fetchall():
            p = self.conn.execute(
                "SELECT p_champion, p_market, grade FROM predictions WHERE ticker=? AND secs_left > 60 "
                "ORDER BY ts DESC LIMIT 1", (m["ticker"],)).fetchone()
            sig = self.conn.execute(
                "SELECT signal FROM predictions WHERE ticker=? AND signal IN ('YES','NO') ORDER BY ts LIMIT 1",
                (m["ticker"],)).fetchone()
            call = None if p is None or p["p_champion"] is None else ("yes" if p["p_champion"] >= 0.5 else "no")
            recent.append({
                "ticker": m["ticker"], "close_ts": m["close_ts"], "strike": m["floor_strike"],
                "settle": m["expiration_value"], "result": m["result"],
                "call": call, "p_up": p["p_champion"] if p else None, "grade": p["grade"] if p else None,
                "correct": None if call is None else call == m["result"],
                "signal": sig["signal"] if sig else None,
                "signal_won": None if not sig else (sig["signal"].lower() == m["result"]),
            })
        since = now - 7 * 86400
        # the call made ~1 minute before close, per window, by grade
        grades = self.conn.execute(
            "SELECT p.grade, COUNT(*) n, AVG((p.p_champion >= 0.5) = (m.result = 'yes')) hit FROM predictions p "
            "JOIN (SELECT ticker, MAX(ts) ts FROM predictions WHERE secs_left > 60 AND ts > ? GROUP BY ticker) l "
            "USING(ticker, ts) JOIN markets m USING(ticker) WHERE m.result IS NOT NULL GROUP BY p.grade",
            (since,)).fetchall()
        sig = self.conn.execute(
            "SELECT COUNT(*) n, SUM(win) w FROM (SELECT p.ticker, MIN(p.ts), (p.signal = 'YES') = (m.result = 'yes') win "
            "FROM predictions p JOIN markets m USING(ticker) WHERE p.signal IN ('YES','NO') "
            "AND m.result IS NOT NULL GROUP BY p.ticker)").fetchone()
        paper = [dict(r) for r in self.conn.execute(
            "SELECT strategy, COUNT(*) trades, SUM(result IS NOT NULL) settled, "
            "AVG(CASE WHEN result IS NOT NULL THEN (side='YES') = (result='yes') END) win_rate, "
            "SUM(pnl) pnl FROM paper_trades GROUP BY strategy ORDER BY strategy").fetchall()]
        n_live = self.conn.execute(
            "SELECT COUNT(DISTINCT p.ticker) FROM predictions p JOIN markets m USING(ticker) "
            "WHERE m.result IS NOT NULL").fetchone()[0]
        if now - getattr(self, "_stats_ts", 0) > 300:   # today's partial scoreboard, every 5 min
            try:
                from . import stats
                stats.refresh(self.conn)
            except Exception:  # noqa: BLE001
                log.exception("scoreboard refresh failed")
            self._stats_ts = now
        from . import stats as _stats
        self._slow = {
            "zones": self.zones(now),
            "candles": self.candles(now),
            "scoreboard": _stats.history(self.conn),
            "recent": recent,
            "calls": self.call_history(now),
            "replay": self.replay_state(),
            "record": {
                "windows_scored": n_live,
                "by_grade": {r["grade"]: {"n": r["n"], "hit": r["hit"]} for r in grades},
                "signals": {"n": sig["n"] or 0, "wins": sig["w"] or 0},
                "paper": paper,
                "scalps": scalp_summary(self.conn),
            },
            "model": self.meta(),
        }
        self._slow_ts = now
        return self._slow

    def replay_state(self) -> dict | None:
        """reports/replay.json (written by train / daily) with live results refreshed now."""
        p = Path(self.reports_dir) / "replay.json"
        try:
            r = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        except (OSError, ValueError):
            return None
        if r is not None:
            from .replay import live_since
            r["live_since"], r["live"] = live_since(self.conn)
        return r

    # ----- extra inputs and edge checks (perp, implied vol, events, Polymarket, lag, gate) -----
    def edge_inputs(self, now: float, pred: dict | None, market: dict | None) -> dict:
        out: dict = {}
        q = lambda sql, *a: self.conn.execute(sql, a).fetchone()
        try:
            r = q("SELECT ts, source, mid, funding, open_interest FROM perp_ticks WHERE mid IS NOT NULL "
                  "ORDER BY ts DESC LIMIT 1")
            out["perp"] = None if r is None else {"source": r["source"], "age": now - r["ts"], "mid": r["mid"],
                                                  "funding": r["funding"], "oi": r["open_interest"]}
            r = q("SELECT ts, value FROM dvol ORDER BY ts DESC LIMIT 1")
            out["dvol"] = None if r is None else {"value": r["value"], "age": now - r["ts"]}
            r = q("SELECT ts, p_up FROM poly_quotes ORDER BY ts DESC LIMIT 1")
            out["poly"] = None if r is None else {"p_up": r["p_up"], "age": now - r["ts"]}
            r = q("SELECT COUNT(*) n, MAX(ts) - MIN(ts) span FROM market_snapshots WHERE ts > ?", now - 60)
            out["snap_every"] = (r["span"] / (r["n"] - 1)) if r and r["n"] and r["n"] > 1 else None
            r = q("SELECT COUNT(*) n FROM kalshi_trades WHERE ts > ?", now - 900)
            out["kalshi_trades_15m"] = r["n"] if r else 0
        except Exception:  # noqa: BLE001 - tables appear with the new recorder
            log.debug("edge inputs query failed", exc_info=True)
        try:
            from .inputs import event_features, load_events
            ev = load_events(Path(self.s.db_path).parent / "events.csv")
            nxt = ev[ev["ts"] > now].head(1)
            out["next_event"] = None if nxt.empty else {"name": nxt.iloc[0]["name"], "ts": float(nxt.iloc[0]["ts"]),
                                                        "importance": int(nxt.iloc[0]["importance"])}
            out["us_session"] = bool(event_features([now], [now], ev)["us_session"].iloc[0])
        except Exception:  # noqa: BLE001
            log.debug("events failed", exc_info=True)
        p = pred or {}
        out["now"] = {k: p.get(k) for k in ("perp_basis", "perp_lead", "perp_flow60", "perp_book_imb", "iv_ratio",
                                           "p_poly", "poly_gap", "disagree_band", "disagree_ok", "p_lgbm_nomkt",
                                           "p_market")}
        try:
            lp = Path(self.reports_dir) / "lag.json"
            out["lag"] = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else None
        except (OSError, ValueError):
            out["lag"] = None
        from .gate import load_bands
        out["bands"] = load_bands(self.models_dir)
        out["gate"] = (self.meta() or {}).get("feature_gate") or {}
        out["stream"] = bool(self.s.kalshi_key_id and self.s.kalshi_key_path)
        return out

    # ----- the round's initial UP/DOWN call and how confidence moves -----
    def call_now(self, market: dict | None) -> dict:
        if not market:
            return {}
        rows = self.conn.execute("SELECT * FROM predictions WHERE ticker=? ORDER BY ts", (market["ticker"],)).fetchall()
        path, dir_, flips, first = [], None, 0, None
        for r in rows:
            p = _p_call(r)
            if p is None:
                continue
            if first is None:
                first = (r, p)
            d = "UP" if p >= 0.52 else "DOWN" if p <= 0.48 else dir_   # 2-pt band so noise isn't a flip
            if dir_ and d != dir_:
                flips += 1
            dir_ = d or dir_
            path.append([r["ts"], round(p, 4)])
        if first is None:
            return {"ticker": market["ticker"]}
        if len(path) > 240:
            step = len(path) / 240
            path = [path[int(i * step)] for i in range(240)] + [path[-1]]
        r0, p0 = first
        p1 = path[-1][1]
        call = lambda p: {"dir": "UP" if p >= 0.5 else "DOWN", "p_up": p, "conf": max(p, 1 - p), "rating": rating(p)}
        return {"ticker": market["ticker"], "open_ts": market["open_ts"], "close_ts": market["close_ts"],
                "initial": {**call(p0), "ts": r0["ts"], "secs_left": r0["secs_left"],
                            "late": (r0["secs_left"] or 0) < 840},
                "current": {**call(p1), "ts": path[-1][0]}, "flips": flips, "path": path}

    def call_history(self, now: float, days: int = 7) -> dict:
        """How the round's FIRST call has done on settled windows: overall, by confidence rating,
        against the final call (~1 min before close) and against the Kalshi price's first call."""
        rows = self.conn.execute(
            "SELECT p.*, m.result FROM predictions p JOIN "
            "(SELECT ticker, MIN(ts) ts FROM predictions WHERE ts > ? AND secs_left >= 780 GROUP BY ticker) f "
            "USING(ticker, ts) JOIN markets m USING(ticker) WHERE m.result IN ('yes','no') ORDER BY p.ts",
            (now - days * 86400,)).fetchall()
        fin = {r["ticker"]: r for r in self.conn.execute(
            "SELECT p.* FROM predictions p JOIN (SELECT ticker, MAX(ts) ts FROM predictions "
            "WHERE ts > ? AND secs_left > 60 GROUP BY ticker) l USING(ticker, ts)", (now - days * 86400,))}
        out = {"n": 0, "right": 0, "by_rating": {}, "final": [0, 0], "market": [0, 0], "last": []}
        for r in rows:
            p = _p_call(r)
            if p is None:
                continue
            up = r["result"] == "yes"
            ok = (p >= 0.5) == up
            out["n"] += 1
            out["right"] += ok
            b = out["by_rating"].setdefault(rating(p), [0, 0])
            b[0] += 1
            b[1] += ok
            f = fin.get(r["ticker"])
            pf = _p_call(f) if f is not None else None
            if pf is not None:
                out["final"][0] += 1
                out["final"][1] += (pf >= 0.5) == up
            pm = r["p_market"]
            if pm is not None:
                out["market"][0] += 1
                out["market"][1] += (pm >= 0.5) == up
            out["last"].append({"ticker": r["ticker"], "dir": "UP" if p >= 0.5 else "DOWN", "rating": rating(p),
                                "right": ok})
        out["last"] = out["last"][-20:]
        return out

    # ----- 1-minute candles for the zoomable chart -----
    def candles(self, now: float, hours: float = 6) -> dict:
        """OHLC per minute (bar START time) of the 3-exchange composite, plus each window's target.
        Live seconds where recorded; Coinbase 1-min candles fill earlier minutes."""
        t0 = int(now - hours * 3600) // 60 * 60
        bars: dict[int, list] = {}
        for ts, px in self.conn.execute("SELECT ts, mean_mid FROM composite WHERE ts >= ? AND mean_mid IS NOT NULL "
                                        "ORDER BY ts", (t0,)):
            m = int(ts) // 60 * 60
            b = bars.get(m)
            if b is None:
                bars[m] = [px, px, px, px]
            else:
                b[1], b[2], b[3] = max(b[1], px), min(b[2], px), px
        try:
            for ts, o, h, l, c in self.conn.execute(
                    "SELECT ts, open, high, low, close FROM spot_candles WHERE source='coinbase' AND ts >= ?", (t0,)):
                if int(ts) not in bars and None not in (o, h, l, c):
                    bars[int(ts)] = [o, h, l, c]
        except Exception:  # noqa: BLE001 - no backfill table yet
            pass
        targets = [[r[0], r[1], r[2]] for r in self.conn.execute(
            "SELECT open_ts, close_ts, floor_strike FROM markets WHERE close_ts >= ? AND floor_strike IS NOT NULL "
            "ORDER BY open_ts", (t0,))]
        return {"bars": [[m, *(round(v, 2) for v in bars[m])] for m in sorted(bars)], "targets": targets,
                "setups": self.setup_marks(t0)}

    def setup_marks(self, since: float) -> list[dict]:
        """Each time a graded LONG/SHORT appears (or upgrades) in a window: when, where, grade, and
        whether that window then settled the setup's way (None while still open)."""
        try:
            rows = self.conn.execute(
                "SELECT p.ts, p.ticker, p.spot, p.setup_dir, p.setup_grade, p.setup_score, m.result "
                "FROM predictions p LEFT JOIN markets m ON m.ticker = p.ticker "
                "WHERE p.ts >= ? AND p.setup_grade IS NOT NULL AND p.setup_dir IS NOT NULL ORDER BY p.ts",
                (since,)).fetchall()
        except Exception:  # noqa: BLE001 - old DB without the setup columns
            return []
        rank = {"A": 3, "B": 2, "C": 1}
        best: dict[tuple, int] = {}   # (ticker, dir) -> best grade already marked
        last_ts: dict[tuple, float] = {}
        out = []
        for r in rows:
            key, g = (r["ticker"], r["setup_dir"]), rank.get(r["setup_grade"], 0)
            # mark the first appearance, an upgrade, or a re-fire after 3+ minutes of silence
            if g > best.get(key, 0) or r["ts"] - last_ts.get(key, 0) > 180:
                res = r["result"]
                won = None if res not in ("yes", "no") else (res == "yes") == (r["setup_dir"] == "LONG")
                out.append({"ts": r["ts"], "price": r["spot"], "dir": r["setup_dir"], "grade": r["setup_grade"],
                            "score": r["setup_score"], "won": won})
                best[key] = max(best.get(key, 0), g)
            last_ts[key] = r["ts"]
        return out[-400:]

    # ----- supply / demand zones for the chart -----
    def zones(self, now: float) -> dict:
        from . import zones
        from .features import live_spot_minutes
        try:
            bars = live_spot_minutes(self.conn, since=now - 4 * 3600)
            if bars.empty:
                return {}
            st, supply, demand = zones.scan(bars)
            last = st.iloc[-1]
            z = lambda zs: [{"lo": round(x["lo"], 2), "hi": round(x["hi"], 2), "touches": x["touches"]} for x in zs]
            brk = lambda lv, ts: None if not (math.isfinite(lv) and math.isfinite(ts)) else {"level": lv, "ts": ts}
            return {"supply": z(supply), "demand": z(demand),
                    "brk_up": brk(last["brk_up_level"], last["brk_up_ts"]),
                    "brk_dn": brk(last["brk_dn_level"], last["brk_dn_ts"])}
        except Exception:  # noqa: BLE001 - zones are decoration; never break the page
            log.exception("zones failed")
            return {}

    # ----- the whole state -----
    def build(self) -> dict:
        now = time.time()
        snap = self.conn.execute("SELECT * FROM market_snapshots ORDER BY ts DESC LIMIT 1").fetchone()
        comp = self.conn.execute("SELECT * FROM composite ORDER BY ts DESC LIMIT 1").fetchone()
        market = None
        if snap is not None:
            m = self.conn.execute("SELECT open_ts, close_ts FROM markets WHERE ticker=?", (snap["ticker"],)).fetchone()
            close_ts = m["close_ts"] if m else snap["ts"] + snap["secs_left"]
            yb, ya = snap["yes_bid"], snap["yes_ask"]
            market = {
                "ticker": snap["ticker"], "open_ts": m["open_ts"] if m else close_ts - 900, "close_ts": close_ts,
                "secs_left": max(0.0, close_ts - now), "strike": snap["floor_strike"],
                "yes_bid": yb, "yes_ask": ya, "no_bid": snap["no_bid"], "no_ask": snap["no_ask"],
                "mid": (yb + ya) / 2 if yb is not None and ya is not None and ya > 0 else None,
                "yes_bid_size": snap["yes_bid_size"], "no_bid_size": snap["no_bid_size"],
                "volume": snap["volume"], "open_interest": snap["open_interest"],
                "snapshot_age": now - snap["ts"], "book": json.loads(snap["book_json"] or "null"),
            }
        spot = None
        if comp is not None:
            spot = {"price": comp["mean_mid"], "median": comp["median_mid"], "n_feeds": comp["n_feeds"],
                    "age": now - comp["ts"]}
            if market and market["strike"]:
                spot["vs_target"] = comp["mean_mid"] - market["strike"]
                spot["vs_target_pct"] = spot["vs_target"] / market["strike"] * 100
        # settlement-minute running average (what Kalshi will settle on, approximated)
        if market and market["secs_left"] <= 60:
            r = self.conn.execute("SELECT AVG(mean_mid) a, COUNT(*) n FROM composite WHERE ts > ?",
                                  (market["close_ts"] - 60,)).fetchone()
            if spot is not None:
                spot["settle_avg_so_far"], spot["settle_avg_n"] = r["a"], r["n"]
        pred = _row(self.conn.execute("SELECT * FROM predictions ORDER BY rowid DESC LIMIT 1").fetchone())
        slow = self.slow(now)
        meta = slow.get("model") or {}
        signal, lean, models = None, _lean(None), None
        if pred and market and pred["ticker"] == market["ticker"]:
            pred["age"] = now - pred["ts"]
            prev = [_row(r) for r in self.conn.execute(
                "SELECT * FROM predictions WHERE ticker=? AND rowid < (SELECT MAX(rowid) FROM predictions) "
                "ORDER BY rowid DESC LIMIT ?", (pred["ticker"], max(0, self.s.signal_confirmations - 1))).fetchall()]
            champ = meta.get("champion")
            no_stab = Settings(**{**self.s.__dict__, "signal_confirmations": 1})
            prev_sides = [eval_signal(r, no_stab, champ, len(self.s.sources))["candidate"] for r in reversed(prev)]
            signal = eval_signal(pred, self.s, champ, len(self.s.sources), prev_sides)
            if pred["age"] > 15:   # predictor stopped: never show a stale BUY
                signal.update(action="WAITING", signal="WAIT",
                              reason=f"Data: last prediction is {pred['age']:.0f}s old (is `btc15m predict` running?)")
            lean = _lean(pred["p_champion"])
            models = {k: pred.get(f"p_{k}") for k in ("market", "base", "lr", "lgbm", "lgbm_resid", "market_cal")}
            exp = pred.get("p_lgbm_resid")
            lean["experimental"] = None if exp is None else {
                "model": "lgbm_resid", "p_up": exp,
                "vs_market": None if pred.get("p_market") is None else exp - pred["p_market"]}
        elif market:
            signal = {"action": "WAITING", "signal": "WAIT", "reason": "Data: no prediction for this window yet "
                      "(is `btc15m predict` running?)", "checks": []}
        else:
            signal = {"action": "WAITING", "signal": "WAIT", "reason": "No open Kalshi window "
                      "(maintenance, or the recorder is not running)", "checks": []}
        if market and market["snapshot_age"] > 20:
            signal.update(action="WAITING", signal="WAIT",
                          reason=f"Data: last Kalshi quote is {market['snapshot_age']:.0f}s old")
        scalp = {"trained": False, "best": None, "signal": None, "checks": []}
        try:
            from pathlib import Path
            from .scalp_model import scalp_signal
            scalp["trained"] = (Path(self.models_dir) / "scalp_models.pkl").exists()
            from .confluence import regime as _regime
            fresh = (pred and market and pred["ticker"] == market["ticker"] and pred.get("age", 99) <= 15
                     and market["snapshot_age"] <= 20)
            best = ({k: pred.get(k) for k in ("scalp_side", "scalp_band", "scalp_entry", "scalp_tp",
                                              "scalp_p_hit", "scalp_exp", "scalp_regime")}
                    if fresh and pred.get("scalp_side") else None)
            side, checks = scalp_signal(best, pred.get("buyers_1m") if pred else None)
            scalp.update(best=best, signal=side, checks=[{"name": n, "ok": ok, "detail": d} for n, ok, d in checks])
            # exit watch: if you are holding UP (YES) or DOWN (NO) right now, hold or sell?
            if fresh:
                from .scalp import bid_of, reversal_signal
                ya, na = pred.get("yes_ask"), pred.get("no_ask")
                watch = {}
                for sd in ("YES", "NO"):
                    bid = bid_of(sd, None if na is None else 1 - na, ya)
                    rev, why = reversal_signal(sd, pred)
                    late = (pred.get("secs_left") or 999) <= 90
                    watch[sd] = {"bid": bid, "action": "SELL" if rev or late else "HOLD",
                                 "why": "under 90 s left: the settlement average is forming" if late and not rev else why}
                scalp["watch"] = watch
                scalp["regime"] = _regime(pred)
                scalp["open"] = [dict(r) for r in self.conn.execute(
                    "SELECT strategy, side, entry_price, qty, peak, entry_ts, order_price, maker FROM paper_scalps "
                    "WHERE ticker=? AND exit_ts IS NULL", (pred["ticker"],))]
        except Exception:  # noqa: BLE001
            log.exception("scalp card failed")
        setup = {"grade": None, "direction": None, "score": None, "reasons": [], "history": {}}
        try:
            import json as _json
            from pathlib import Path
            gp = Path(self.models_dir) / "grades.json"
            setup["history"] = _json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else {}
            if fresh and pred.get("setup_why"):
                setup.update(grade=pred.get("setup_grade"), direction=pred.get("setup_dir"),
                             score=pred.get("setup_score"), reasons=_json.loads(pred["setup_why"]))
        except Exception:  # noqa: BLE001
            log.exception("setup card failed")
        tail = [{"ts": r["ts"], "price": r["mean_mid"]} for r in self.conn.execute(
            "SELECT ts, mean_mid FROM composite WHERE ts > ? ORDER BY ts", (now - 8,)).fetchall()]
        flow_tail = [{"ts": r["t"], "buy": r["b"] or 0.0, "sell": r["s"] or 0.0} for r in self.conn.execute(
            "SELECT CAST(ts AS INTEGER) t, SUM(buy_vol) b, SUM(sell_vol) s FROM spot_ticks WHERE ts > ? "
            "GROUP BY t ORDER BY t", (now - 8,)).fetchall()]
        return {
            "now": now, "paper_only": True, "market": market, "spot": spot, "feeds": self.feeds(now),
            "pressure": self.pressure(now, spot["price"] if spot else None), "tape": self.tape(now), "prediction": pred, "models": models, "lean": lean,
            "signal": signal, "scalp": scalp, "setup": setup, "call": self.call_now(market),
            "edge": self.edge_inputs(now, pred, market), "tail": tail, "flow_tail": flow_tail,
            "rules": {k: v for k, v in self.s.__dict__.items() if k.startswith("signal_")},
            **slow,
        }

    def history(self, ticker: str | None) -> dict:
        if not ticker:
            r = self.conn.execute("SELECT ticker FROM market_snapshots ORDER BY ts DESC LIMIT 1").fetchone()
            ticker = r["ticker"] if r else None
        if not ticker:
            return {}
        m = self.conn.execute("SELECT open_ts, close_ts, floor_strike FROM markets WHERE ticker=?", (ticker,)).fetchone()
        if m is None:
            return {}
        t0, t1 = m["open_ts"], m["close_ts"] + 5
        price = [[r[0], r[1]] for r in self.conn.execute(
            "SELECT ts, mean_mid FROM composite WHERE ts >= ? AND ts <= ? ORDER BY ts", (t0, t1))]
        flow = [[r[0], r[1] or 0.0, r[2] or 0.0] for r in self.conn.execute(
            "SELECT CAST(ts AS INTEGER) t, SUM(buy_vol), SUM(sell_vol) FROM spot_ticks WHERE ts >= ? AND ts <= ? "
            "GROUP BY t ORDER BY t", (t0, t1))]
        mid = [[r[0], (r[1] + r[2]) / 2] for r in self.conn.execute(
            "SELECT ts, yes_bid, yes_ask FROM market_snapshots WHERE ticker=? AND yes_bid IS NOT NULL "
            "AND yes_ask > 0 ORDER BY ts", (ticker,))]
        model = [[r[0], r[1], r[2]] for r in self.conn.execute(
            "SELECT snapshot_ts, p_champion, p_lgbm_resid FROM predictions WHERE ticker=? ORDER BY ts", (ticker,))]
        return {"ticker": ticker, "open_ts": t0, "close_ts": m["close_ts"], "strike": m["floor_strike"],
                "price": price, "flow": flow, "mid": mid, "model": model}


class Hub:
    """Recomputes state once a second in one thread; request handlers just read it."""

    def __init__(self, s: Settings, models_dir: str):
        self.s, self.models_dir = s, models_dir
        self.cond = threading.Condition()
        self.state_json = b"{}"
        self.version = 0
        self._local = threading.local()

    def builder(self) -> StateBuilder:
        b = getattr(self._local, "b", None)
        if b is None:
            b = self._local.b = StateBuilder(self.s, self.models_dir)
        return b

    def loop(self) -> None:
        while True:
            try:
                b = StateBuilder(self.s, self.models_dir)
                break
            except Exception:  # noqa: BLE001 - e.g. database busy at first start
                log.exception("dashboard: cannot open the database yet, retrying")
                time.sleep(2)
        while True:
            t = time.time()
            try:
                js = json.dumps(b.build(), default=str, allow_nan=False).encode()
            except Exception:  # noqa: BLE001 - keep serving the last good state
                log.exception("state build failed")
            else:
                with self.cond:
                    self.state_json, self.version = js, self.version + 1
                    self.cond.notify_all()
            time.sleep(max(0.05, 1.0 - (time.time() - t)))


def make_handler(hub: Hub, password: str | None = None, allow_screenshot: bool = True):
    import base64
    import hmac

    class Handler(BaseHTTPRequestHandler):
        server_version = "funnel-model"

        def _authorized(self) -> bool:
            if not password:
                return True
            h = self.headers.get("Authorization") or ""
            if h.startswith("Basic "):
                try:
                    _, _, pw = base64.b64decode(h[6:]).decode().partition(":")
                except Exception:  # noqa: BLE001
                    return False
                if hmac.compare_digest(pw.encode(), password.encode()):
                    return True
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="Funnel Model"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False

        def log_message(self, fmt, *args):  # quiet
            log.debug(fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if not self._authorized():
                return
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self._send(200, (STATIC / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self._send(200, hub.state_json)
            if u.path == "/api/history":
                t = parse_qs(u.query).get("ticker", [None])[0]
                return self._send(200, json.dumps(hub.builder().history(t), allow_nan=False).encode())
            if u.path == "/api/options":
                from . import options
                return self._send(200, json.dumps(options.snapshot(), allow_nan=False, default=str).encode())
            if u.path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seen = -1
                try:
                    while True:
                        with hub.cond:
                            hub.cond.wait_for(lambda: hub.version != seen, timeout=15)
                            js, seen = hub.state_json, hub.version
                        self.wfile.write(b"data: " + js + b"\n\n")
                        self.wfile.flush()
                except (ConnectionError, OSError):  # client went away (incl. WinError 10053 on Windows)
                    return
            return self._send(404, b'{"error":"not found"}')

        def do_POST(self):  # noqa: N802
            if not self._authorized():
                return
            if urlparse(self.path).path != "/api/screenshot":
                return self._send(404, b'{"error":"not found"}')
            if not allow_screenshot:
                return self._send(403, b'{"error":"Screenshot analysis is off on a public site without a password '
                                        b'(it spends your Anthropic credits). Set BTC15M_WEB_PASSWORD to enable it."}')
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 8 * 1024 * 1024:
                return self._send(400, b'{"error":"send one image, at most 8 MB"}')
            body = self.rfile.read(n)
            from . import screenshot
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip()
            result = screenshot.analyse(body, ctype, json.loads(hub.state_json or b"{}"))
            return self._send(200 if "error" not in result else 400, json.dumps(result).encode())

    return Handler


def run(s: Settings, models_dir: str, host: str = "127.0.0.1", port: int = 8000) -> None:
    import signal
    import sys
    from .recorder import setup_logging
    setup_logging()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: sys.exit(0))
    serve(s, models_dir, host, port)


def serve(s: Settings, models_dir: str, host: str, port: int) -> None:
    import os
    password = os.environ.get("BTC15M_WEB_PASSWORD") or None
    local = host in ("127.0.0.1", "localhost", "::1")
    if not password and not local:
        log.warning("dashboard is open to anyone who has the URL (set BTC15M_WEB_PASSWORD to lock it)")
    hub = Hub(s, models_dir)
    threading.Thread(target=hub.loop, daemon=True).start()
    srv = ThreadingHTTPServer((host, port), make_handler(hub, password, allow_screenshot=bool(password) or local))
    srv.daemon_threads = True
    log.info("Funnel Model dashboard on http://%s:%d  (read-only, PAPER ONLY%s)", host, port,
             ", password protected" if password else "")
    srv.serve_forever()
