"""Live predictor (paper only): reads the recorder's database, predicts P(YES) for the
active window every snapshot, grades confidence, measures buyer/seller strength, and logs
everything to `predictions` so it can be scored after settlement (`btc15m review`).

Runs as its own process so a model problem can never stop data recording.
"""
from __future__ import annotations

import asyncio
import logging
import math
import os
import time

import numpy as np

from . import db
from .config import Settings
from .fees import edge_after_fee
from .features import live_rows
from .model import load_models, predict_all
from .recorder import fmt_left, setup_logging

log = logging.getLogger("btc15m.predict")

def _f(v):
    """float or None (NaN / missing -> None) for storing in SQLite."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


GRADE_CUTS = [("A", 0.55), ("B", 0.30), ("C", 0.12)]


def buyers_share(flow: float | None) -> float | None:
    """flow = (buy - sell) / (buy + sell) in [-1, 1]  ->  share of taker volume that bought."""
    if flow is None or not np.isfinite(flow):
        return None
    return (1 + flow) / 2


def confidence_grade(p: float, others: list[float], reliability: list[dict] | None,
                     n_feeds: int, n_total: int, mkt_valid: bool) -> tuple[float, str, float, float]:
    """Return (confidence, grade, score, disagreement).

    confidence   = max(p, 1-p): how sure the model is about the direction.
    score in [0,1] combines:
      conviction   |p - 0.5| * 2
      agreement    penalised by the std of the independent estimates (market, baseline, ML)
      reliability  penalised by how mis-calibrated the champion was out-of-sample in this
                   probability bin during walk-forward testing (and by small bins)
      data quality fewer than all feeds, or no valid Kalshi quote, halves the score
    """
    conf = max(p, 1 - p)
    conviction = abs(p - 0.5) * 2
    vals = [v for v in others + [p] if v is not None and np.isfinite(v)]
    dis = float(np.std(vals)) if len(vals) > 1 else 0.0
    agree = max(0.0, 1 - dis * 10)
    rel = 1.0
    if reliability:
        for b in reliability:
            lo, hi = (float(x) for x in b["bin"].split("-"))
            if lo <= p <= hi:
                gap = abs(b["hit_rate"] - b["mean_p"])
                rel = max(0.0, 1 - gap * 6) * min(1.0, b["n"] / 500)
                break
    quality = 1.0 if (n_feeds >= n_total and mkt_valid) else 0.5
    score = conviction * agree * rel * quality
    grade = next((g for g, cut in GRADE_CUTS if score >= cut), "D")
    # strong disagreement with the market price is usually a model problem, not an edge
    if others and others[0] is not None and abs(p - others[0]) > 0.15 and grade in ("A", "B"):
        grade = "C"
    return conf, grade, score, dis


def out_of_distribution(x, ranges: dict | None, slack: float = 0.25) -> list[str]:
    """Features whose live value lies outside the training [0.2%, 99.8%] range (+25% slack)."""
    if not ranges:
        return []
    bad = []
    for f, (lo, hi) in ranges.items():
        v = x.get(f)
        if v is None or not np.isfinite(v):
            continue
        pad = (hi - lo) * slack
        if v < lo - pad or v > hi + pad:
            bad.append(f)
    return bad


class Predictor:
    def __init__(self, s: Settings, models_dir: str):
        self.s = s
        self.models_dir = models_dir
        self.conn = db.connect(s.db_path)
        self.bundle = None
        self.bundle_mtime = 0.0
        self.last_snapshot_ts = 0.0
        from .paper import PaperBook
        self.paper = PaperBook(self.conn, fee_coef=s.taker_fee_coef, slippage=s.paper_slippage,
                               min_edge=s.min_edge_after_fees)
        from .scalp import ScalpBook
        self.scalps = ScalpBook(self.conn, fee_coef=s.taker_fee_coef, slippage=s.paper_slippage,
                                min_edge=s.min_edge_after_fees, maker_secs=s.maker_order_secs,
                                auto_pause=s.scalp_auto_pause, models_dir=models_dir)
        from .scalp_model import LiveScalpModel
        self.scalp_model = LiveScalpModel(models_dir)
        self.recent_candidates: dict[str, list] = {}

    def _weights(self) -> dict | None:
        """models/weights.json (written daily from live accuracy), reloaded when it changes."""
        path = os.path.join(self.models_dir, "weights.json")
        try:
            mt = os.path.getmtime(path)
        except OSError:
            return None
        if getattr(self, "_w_mtime", None) != mt:
            import json
            with open(path, encoding="utf-8") as f:
                self._w = json.load(f)
            self._w_mtime = mt
        return self._w

    def _maybe_reload(self) -> None:
        path = os.path.join(self.models_dir, "models.pkl")
        try:
            mt = os.path.getmtime(path)
        except OSError:
            return
        if mt != self.bundle_mtime:
            self.bundle = load_models(self.models_dir)
            self.bundle_mtime = mt
            meta = self.bundle["meta"]
            log.info("== MODEL loaded (trained %s on %d windows), champion: %s",
                     time.strftime("%Y-%m-%d %H:%M", time.gmtime(meta["trained_at"])),
                     meta["train_windows"], meta["champion"])

    def step(self) -> dict | None:
        self._maybe_reload()
        row = self.conn.execute("SELECT ts FROM market_snapshots ORDER BY ts DESC LIMIT 1").fetchone()
        if not row or row["ts"] <= self.last_snapshot_ts or time.time() - row["ts"] > 15:
            return None
        self.last_snapshot_ts = row["ts"]
        df = live_rows(self.conn, since=row["ts"] - 0.001, settled_only=False)
        if df.empty:
            return None
        r = df.iloc[[-1]]
        x = r.iloc[0]
        preds = predict_all(self.bundle, r).iloc[0] if self.bundle else None
        p_market = float(x["mid"]) if x["mkt_valid"] else None
        p_base = float(x["p_base"]) if np.isfinite(x["p_base"]) else None
        champion = self.bundle["meta"]["champion"] if self.bundle else "baseline"
        col = {"market": "p_market", "baseline": "p_base"}.get(champion, f"p_{champion}")
        p = None
        if preds is not None and np.isfinite(preds.get(col, np.nan)):
            p = float(preds[col])
        if p is None:  # fall back gracefully: champion -> baseline -> market
            p = p_base if p_base is not None else p_market
        if p is None:
            return None
        get = lambda k: (float(preds[k]) if preds is not None and k in preds and np.isfinite(preds[k]) else None)
        others = [p_market, p_base, get("p_lr"), get("p_lgbm")]
        rel = self.bundle["meta"].get("reliability") if self.bundle else None
        n_feeds = int(self.conn.execute("SELECT n_feeds FROM market_snapshots ORDER BY ts DESC LIMIT 1").fetchone()[0] or 0)
        conf, grade, score, dis = confidence_grade(p, others, rel, n_feeds, len(self.s.sources), bool(x["mkt_valid"]))
        ood = out_of_distribution(x, self.bundle["meta"].get("feature_ranges") if self.bundle else None)
        if ood:  # features outside anything seen in training: models are extrapolating
            grade = "D"
        yes_ask = x["yes_ask"] if np.isfinite(x["yes_ask"]) else None
        no_ask = (1 - x["yes_bid"]) if np.isfinite(x["yes_bid"]) and x["yes_bid"] > 0 else None
        out = {
            "ts": time.time(), "snapshot_ts": float(x["ts"]), "ticker": x["ticker"],
            "secs_left": float(x["secs_left"]),
            "model_version": self.bundle["meta"]["trained_at"] if self.bundle else None,
            "champion": champion if (preds is not None and get(col) is not None) else "baseline",
            "p_champion": p, "p_market": p_market, "p_base": p_base,
            "p_baseline_cal": get("p_baseline_cal"), "p_lr": get("p_lr"), "p_lgbm": get("p_lgbm"),
            "p_lgbm_nomkt": get("p_lgbm_nomkt"), "p_market_cal": get("p_market_cal"),
            "p_lgbm_resid": get("p_lgbm_resid"),
            "yes_ask": yes_ask, "no_ask": no_ask,
            "edge_yes": edge_after_fee(p, yes_ask, coef=self.s.taker_fee_coef),
            "edge_no": edge_after_fee(1 - p, no_ask, coef=self.s.taker_fee_coef),
            "confidence": conf, "grade": grade, "grade_score": score, "disagreement": dis,
            "buyers_1m": buyers_share(x.get("flow60")), "buyers_5m": buyers_share(x.get("flow300")),
            "book_imb": float(x["book_imb"]) if np.isfinite(x.get("book_imb", np.nan)) else None,
            "kalshi_imb": float(x["kalshi_imb"]) if np.isfinite(x.get("kalshi_imb", np.nan)) else None,
            "n_feeds": n_feeds, "ood": ",".join(ood) or None,
            # market-free view: models that never see the Kalshi price, then the baseline
            # performance-weighted blend of the market-free models (weights from btc15m daily)
            "p_model": None,
            **{k: _f(x.get(k)) for k in ("zmom5", "flow300", "sweep_bull", "sweep_bear", "fvg_bull", "fvg_bear",
                                         "rej_bull", "rej_bear", "ema_trend", "rsi14", "rsi_d3",
                                         "lt_dir", "st_dir", "z60", "z3",
                                         "zmom1", "clv3", "spot", "strike", "res_level", "sup_level", "res_touches",
                                         "sup_touches", "z_res", "z_sup", "brk_up_level",
                                         "brk_dn_level", "brk_up_ago", "brk_dn_ago",
                                         "perp_basis", "perp_lead", "perp_zmom1", "perp_flow60", "perp_book_imb",
                                         "iv_ratio", "z_iv", "mins_to_event", "p_poly", "poly_gap")},
            "event_name": x.get("event_name") if isinstance(x.get("event_name"), str) else None,
        }
        try:   # which disagreement band are we in, and has that band made money? (btc15m/gate.py)
            from .gate import band_of, load_bands
            pn = out.get("p_lgbm_nomkt")
            band = band_of(None if pn is None or p_market is None else pn - p_market, out["secs_left"])
            if getattr(self, "_bands_ts", 0) < time.time() - 300:
                self._bands, self._bands_ts = load_bands(self.models_dir), time.time()
            out["disagree_band"] = band
            out["disagree_ok"] = (1.0 if (self._bands.get(band) or {}).get("proven") else 0.0) if band else None
        except Exception:  # noqa: BLE001
            log.exception("disagreement band failed")
        from .stats import blend
        out["p_model"] = blend(out, self._weights())
        if out["p_model"] is None:
            out["p_model"] = p_base
        try:   # A / B / C graded long/short from stacked confluences (btc15m/confluence.py)
            import json as _json
            from .confluence import grade as _grade
            gr = _grade(out)
            out.update(setup_dir=gr["direction"], setup_grade=gr["grade"], setup_score=gr["score"],
                       setup_why=_json.dumps(gr["reasons"]))
        except Exception:  # noqa: BLE001
            log.exception("setup grading failed")
        from .signal import evaluate as eval_signal
        hist = self.recent_candidates.setdefault(out["ticker"], [])
        sig = eval_signal(out, self.s, champion if (self.bundle and out["champion"] == champion) else None, len(self.s.sources), hist)
        hist.append(sig["candidate"])
        del hist[:-10]
        for k in list(self.recent_candidates):
            if k != out["ticker"]:
                del self.recent_candidates[k]
        out["signal"], out["signal_reason"] = sig["signal"], sig["reason"]
        try:   # scalp model: best band setup + its own BUY (expected profit, P(hit), order flow)
            from .scalp_model import scalp_signal
            best = self.scalp_model.best({k: (None if (isinstance(v, float) and not math.isfinite(v)) else v)
                                          for k, v in x.to_dict().items()})
            out.update(best or {})
            out["scalp_signal"], _ = scalp_signal(best, out.get("buyers_1m"))
        except Exception:  # noqa: BLE001 - never stop predictions
            log.exception("scalp model step failed")
        cols = list(out)
        self.conn.execute(f"INSERT INTO predictions ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                          [out[c] for c in cols])
        snap = dict(self.conn.execute("SELECT yes_bid_size, no_bid_size, book_json FROM market_snapshots "
                                      "WHERE ts = ?", (float(x["ts"]),)).fetchone() or {})
        try:
            self.paper.on_prediction(out, snap)
            self.paper.settle()
            self.scalps.on_prediction(out, snap)
            self.scalps.settle()
        except Exception:  # noqa: BLE001 - paper trading must never stop predictions
            log.exception("paper trading step failed")
        return out

    def print_line(self, o: dict) -> None:
        f = lambda v, fmt: "  -- " if v is None else format(v, fmt)
        side = "UP" if o["p_champion"] >= 0.5 else "DOWN"
        b1, b5 = o["buyers_1m"], o["buyers_5m"]
        flow = "flow n/a" if b1 is None else f"buyers {b1 * 100:3.0f}% / sellers {(1 - b1) * 100:3.0f}% (5m {f(b5 and b5 * 100, '3.0f')}%)"
        ey, en = o["edge_yes"], o["edge_no"]
        if o.get("ood"):
            log.info("  ? out-of-distribution features (%s): models extrapolating, trust the market", o["ood"])
        if o.get("signal") in ("YES", "NO"):
            log.info("  >> SIGNAL BUY %s (advisory, paper only)", o["signal"])
        log.info("%s | %s left | P(YES) %s [%s] mkt %s base %s | %s %3.0f%% grade %s | %s | edge Y %s N %s",
                 o["ticker"].split("-", 1)[1], fmt_left(o["secs_left"]), f(o["p_champion"], ".3f"),
                 o["champion"], f(o["p_market"], ".3f"), f(o["p_base"], ".3f"), side,
                 o["confidence"] * 100, o["grade"], flow, f(ey, "+.3f"), f(en, "+.3f"))

    async def run(self) -> None:
        log.info("btc15m predictor | db=%s | models=%s | PAPER ONLY", self.s.db_path, self.models_dir)
        while True:
            # predict on every new snapshot (every 1-2 s); step() returns None when nothing is new
            await asyncio.sleep(0.5)
            try:
                o = self.step()
                if o and time.time() - getattr(self, "_printed", 0) >= 5:   # console line every ~5 s
                    self.print_line(o)
                    self._printed = time.time()
            except Exception:  # noqa: BLE001
                log.exception("prediction step failed")


def run(s: Settings, models_dir: str) -> None:
    import signal
    import sys
    setup_logging()
    for sig in (signal.SIGINT, signal.SIGTERM):  # background jobs may ignore SIGINT by default
        signal.signal(sig, lambda *_: sys.exit(0))
    try:
        asyncio.run(Predictor(s, models_dir).run())
    except KeyboardInterrupt:
        pass
