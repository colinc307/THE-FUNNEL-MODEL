"""Scalp model: learn, from every past setup, which scalps actually reach the take-profit.

A "setup" is any moment (4-14 min left) when one side's ask is inside a scalp band:
    low  band: ask 25-40c, take-profit 55c
    mid  band: ask 40-60c, take-profit 75c
Its outcome is simulated exactly like a paper scalp (sell at the bid at the take-profit,
else sell at the bid with 60 s left, else settle; taker fee on both legs). With 90 days of
1-minute candles that is tens of thousands of real setups, instead of a handful of trades.

Features are written from the point of view of the side being bought (+ = good for it):
the Brownian baseline, the Kalshi price, momentum, volatility, time of day, supply/demand
zones (zone in the way / support behind / recent breakouts), the band, and ORDER FLOW:
  * candle buying pressure (clv3/clv5: where 1-min bars close inside their range), which
    exists for all history;
  * live taker order flow (net buy-sell share over 60 s / 5 min) and Kalshi / spot book
    imbalance, which exist only for live recording and gain weight as live data builds up
    (LightGBM treats them as missing in older data).

Two LightGBM models: P(hit take-profit) and expected profit per contract. Validation is
walk-forward by window (train on the past, test on the next week), and the selected scalps
are compared with taking every setup and with a coin-flip side.
"""
from __future__ import annotations

import logging
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from functools import lru_cache

from .fees import fee_per_contract as _fee_raw


@lru_cache(maxsize=4096)
def _fee_cached(px: float, n: float) -> float:
    return _fee_raw(px, n)


def fee_per_contract(px: float, n: float) -> float:
    return _fee_cached(round(float(px), 4), n)

log = logging.getLogger("btc15m.scalp_model")


@dataclass(frozen=True)
class Band:
    name: str
    lo: float
    hi: float
    tp: float | None          # fixed take-profit, or None for a swing target relative to the entry
    gap: float | None = None  # swing: take-profit = entry + gap

    def target(self, entry: float) -> float:
        return self.tp if self.tp is not None else min(round(entry + self.gap, 4), 0.99)

    def label(self) -> str:
        if self.tp is not None:
            return f"{self.name} {self.lo*100:.0f}-{self.hi*100:.0f}c -> {self.tp*100:.0f}c"
        return f"{self.name} any price {self.lo*100:.0f}-{self.hi*100:.0f}c -> +{self.gap*100:.0f}c"


BANDS = (Band("low", 0.25, 0.40, 0.55), Band("mid", 0.40, 0.60, 0.75),
         Band("mid65", 0.40, 0.50, 0.65),      # the usual "buy ~40, sell 60-70" trade
         # swings at ANY price: will this side's bid push +10c / +20c before time runs out?
         Band("swing10", 0.05, 0.89, None, 0.10), Band("swing20", 0.05, 0.79, None, 0.20))
MIN_LEFT, MAX_LEFT, EXIT_SECS, CONTRACTS = 240, 840, 60, 100

FEATURES = [
    "entry", "tp_gap", "band_low", "band_mid65", "swing_gap", "secs_left",
    "f_z", "f_logit_base", "f_logit_mid", "f_mom1", "f_mom5", "f_mom15",
    "vol_ratio", "vr_sig1", "vr_sig15", "vr_pk15", "spread",
    "z_against", "z_support", "brk_for", "brk_against", "block",
    "f_clv3", "f_clv5",
    "f_flow60", "f_flow300", "f_book", "f_kimb",
    # short-term vs long-term trend (btc15m/confluence.py), seen from the side bought:
    # with_lt/with_st = +1 trend in our favour, -1 against; counter = short-term with us, long-term against
    "f_z60", "f_z3", "with_lt", "with_st", "counter", "pullback_vs",
    "hour_sin", "hour_cos", "weekend",
]


def side_features(r: dict, side: str, entry: float, band: Band) -> dict:
    """Feature dict for buying `side` at `entry` in `band`, from row `r` (backfill or live)."""
    s = 1.0 if side == "YES" else -1.0
    g = lambda k: float(r[k]) if k in r and r[k] is not None and np.isfinite(r[k]) else np.nan
    up = side == "YES"
    return {
        "entry": entry, "tp_gap": band.target(entry) - entry, "band_low": float(band.name == "low"),
        "band_mid65": float(band.name == "mid65"), "swing_gap": band.gap or 0.0,
        "secs_left": g("secs_left"),
        "f_z": s * g("z_base"), "f_logit_base": s * g("logit_base"), "f_logit_mid": s * g("logit_mid"),
        "f_mom1": s * g("zmom1"), "f_mom5": s * g("zmom5"), "f_mom15": s * g("zmom15"),
        "vol_ratio": g("vol_ratio"), "vr_sig1": g("vr_sig1"), "vr_sig15": g("vr_sig15"), "vr_pk15": g("vr_pk15"),
        "spread": g("spread"),
        "z_against": g("z_res") if up else g("z_sup"), "z_support": g("z_sup") if up else g("z_res"),
        "brk_for": g("brk_up") if up else g("brk_dn"), "brk_against": g("brk_dn") if up else g("brk_up"),
        "block": g("res_block") if up else g("sup_block"),
        "f_clv3": s * g("clv3"), "f_clv5": s * g("clv5"),
        "f_flow60": s * g("flow60"), "f_flow300": s * g("flow300"),
        "f_book": s * g("book_imb"), "f_kimb": s * g("kalshi_imb"),
        "f_z60": s * g("z60"), "f_z3": s * g("z3"), "with_lt": s * g("lt_dir"), "with_st": s * g("st_dir"),
        "counter": float(s * g("st_dir") == 1 and s * g("lt_dir") == -1),    # e.g. long the bounce in a downtrend
        "pullback_vs": float(s * g("st_dir") == -1 and s * g("lt_dir") == 1),  # e.g. long while the uptrend dips
        "hour_sin": g("hour_sin"), "hour_cos": g("hour_cos"), "weekend": g("weekend"),
    }


def candidates(r: dict) -> list[tuple[str, Band, float]]:
    """(side, band, ask) for every side whose ask sits inside a band right now."""
    ya = r.get("yes_ask")
    yb = r.get("yes_bid")
    out = []
    for side, ask in (("YES", ya), ("NO", None if yb is None else 1 - yb)):
        if ask is None or not np.isfinite(ask):
            continue
        for b in BANDS:
            if b.lo <= ask <= b.hi:
                out.append((side, b, float(ask)))
    return out


def _outcome(side, entry, tp, future, y):
    """Simulate one scalp on the window's later rows. Returns (hit, pnl per contract)."""
    fee_in = fee_per_contract(entry, CONTRACTS)
    for f in future:
        yb, ya = f["yes_bid"], f["yes_ask"]
        bid = yb if side == "YES" else (None if ya is None else 1 - ya)
        if bid is None or not np.isfinite(bid):
            continue
        if bid >= tp:
            return 1, bid - entry - fee_in - fee_per_contract(min(bid, 0.99), CONTRACTS)
        if f["secs_left"] <= EXIT_SECS:
            return 0, bid - entry - fee_in - (fee_per_contract(bid, CONTRACTS) if bid >= 0.01 else 0)
    won = (y == 1) == (side == "YES")
    return 0, float(won) - entry - fee_in


def _regime_of(r: dict, side: str) -> str:
    """Setup type from the side's point of view."""
    s = 1 if side == "YES" else -1
    try:
        lt, st = int(r["lt_dir"]) * s, int(r["st_dir"]) * s
    except (KeyError, TypeError, ValueError):
        return "unknown"
    if lt == 1:
        return "with trend" if st >= 0 else "buy the dip (pullback)"
    if lt == -1:
        return "counter-trend scalp (bounce)" if st == 1 else "against trend"
    return "chop"


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Every setup in `df` (rows from features.load_dataset) with its simulated outcome."""
    rows = []
    cols = [c for c in df.columns]
    for tk, g in df.sort_values(["ticker", "ts"]).groupby("ticker", sort=False):
        recs = g[cols].to_dict("records")
        for i, r in enumerate(recs):
            if not (MIN_LEFT <= r["secs_left"] <= MAX_LEFT):
                continue
            for side, band, ask in candidates(r):
                hit, pnl = _outcome(side, ask, band.target(ask), recs[i + 1:], r["y"])
                rows.append({**side_features(r, side, ask, band), "ticker": tk, "ts": r["ts"],
                             "regime": _regime_of(r, side),
                             "close_ts": r["close_ts"], "side": side, "band": band.name,
                             "hit": hit, "pnl": pnl, "source": r.get("source")})
    return pd.DataFrame(rows)


def _make(kind):
    import lightgbm as lgb
    common = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=400,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
    return lgb.LGBMClassifier(**common) if kind == "hit" else lgb.LGBMRegressor(**common)


def walk_forward(ds: pd.DataFrame, min_train_days=21, test_days=7, embargo_s=3600) -> pd.DataFrame:
    t0, t1 = ds["close_ts"].min(), ds["close_ts"].max()
    cut, outs = t0 + min_train_days * 86400, []
    while cut < t1:
        tr = ds[ds["close_ts"] < cut - embargo_s]
        te = ds[(ds["close_ts"] >= cut) & (ds["close_ts"] < cut + test_days * 86400)].copy()
        if len(te) and tr["hit"].nunique() == 2:
            te["p_hit"] = _make("hit").fit(tr[FEATURES], tr["hit"]).predict_proba(te[FEATURES])[:, 1]
            te["exp_pnl"] = _make("pnl").fit(tr[FEATURES], tr["pnl"]).predict(te[FEATURES])
            outs.append(te)
        cut += test_days * 86400
    return pd.concat(outs, ignore_index=True) if outs else pd.DataFrame()


def first_per_window(o: pd.DataFrame, mask) -> pd.DataFrame:
    """Like live trading: one scalp per window and band, the first qualifying moment."""
    return o[mask].sort_values("ts").groupby(["ticker", "band"]).head(1)


def _stats(t: pd.DataFrame, seed=0) -> str:
    if t.empty:
        return "| 0 | | | |"
    x = t["pnl"].to_numpy()
    b = np.random.default_rng(seed).choice(x, (2000, len(x))).mean(1)
    return (f"| {len(t)} | {t['hit'].mean():.0%} | {(x > 0).mean():.0%} | "
            f"{100 * x.mean():+.2f} [{100 * np.percentile(b, 2.5):+.2f}, {100 * np.percentile(b, 97.5):+.2f}] |")


def report_lines(o: pd.DataFrame) -> list[str]:
    lines = ["## Scalp model (walk-forward, out-of-sample)", "",
             f"{len(o):,} setups in {o['ticker'].nunique():,} test windows. Each row: one scalp per window "
             "and band, the first moment that qualifies. avg = profit per contract in cents after both fees "
             "[95% bootstrap interval].", "",
             "| band | selection | scalps | hit TP | win rate | avg ¢ [95% CI] |", "|---|---|---|---|---|---|"]
    rng = np.random.default_rng(1)
    for b in BANDS:
        ob = o[o["band"] == b.name]
        if ob.empty:
            continue
        coin = ob.groupby(["ticker"]).sample(1, random_state=1) if len(ob) else ob
        lines.append(f"| {b.label()} | every setup (no model) "
                     + _stats(first_per_window(ob, np.ones(len(ob), bool))))
        lines.append(f"| | random setup per window " + _stats(coin))
        for thr in (0.0, 0.01, 0.02, 0.03, 0.05):
            lines.append(f"| | model: expected ≥ {thr*100:+.0f}c " + _stats(first_per_window(ob, ob["exp_pnl"] >= thr)))
        for ph in (0.55, 0.65):
            m = (ob["p_hit"] >= ph) & (ob["exp_pnl"] >= 0.02)
            lines.append(f"| | model: P(hit) ≥ {ph:.0%} and expected ≥ +2c " + _stats(first_per_window(ob, m)))
    if "regime" in o:
        lines += ["", "### By setup type (short-term vs long-term trend, from the side bought)", "",
                  "| setup type | selection | scalps | hit TP | win rate | avg ¢ [95% CI] |", "|---|---|---|---|---|---|"]
        for rg, orr in o.groupby("regime"):
            lines.append(f"| {rg} | every setup " + _stats(first_per_window(orr, np.ones(len(orr), bool))))
            lines.append(f"| | model: expected ≥ +2c " + _stats(first_per_window(orr, orr["exp_pnl"] >= 0.02)))
    lines += ["", "The model helps only if its rows beat 'every setup' and 'random', with intervals above zero. "
              "Live order-flow features exist only since live recording began, so their effect grows as the "
              "daily retrain adds live windows.", ""]
    return lines


def train(df: pd.DataFrame, models_dir: str, reports_dir: str) -> dict | None:
    """Build setups, walk-forward evaluate, fit final models, append to scalp_report.md."""
    t = time.time()
    ds = build_dataset(df)
    if ds.empty or ds["ticker"].nunique() < 300:
        log.info("scalp model: not enough setups yet (%d)", len(ds))
        return None
    log.info("scalp model: %d setups from %d windows (%.0fs)", len(ds), ds["ticker"].nunique(), time.time() - t)
    o = walk_forward(ds)
    lines = report_lines(o) if not o.empty else ["## Scalp model", "", "not enough history for walk-forward", ""]
    m_hit = _make("hit").fit(ds[FEATURES], ds["hit"])
    m_pnl = _make("pnl").fit(ds[FEATURES], ds["pnl"])
    imp = sorted(zip(FEATURES, m_pnl.feature_importances_), key=lambda x: -x[1])[:10]
    lines += ["Top features (expected-profit model): " + ", ".join(f"{f} {v}" for f, v in imp), ""]
    path = Path(reports_dir) / "scalp_report.md"
    old = path.read_text(encoding="utf-8") if path.exists() else "# Scalp backtest\n"
    old = old.split("## Scalp model")[0].rstrip() + "\n\n"
    path.write_text(old + "\n".join(lines), encoding="utf-8")
    meta = {"trained_at": time.time(), "setups": len(ds), "windows": int(ds["ticker"].nunique()),
            "features": FEATURES}
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(models_dir) / "scalp_models.pkl", "wb") as f:
        pickle.dump({"hit": m_hit, "pnl": m_pnl, "meta": meta}, f)
    return meta


# ----------------------------- live -----------------------------

class LiveScalpModel:
    """Scores the current snapshot's setups; reloads when `btc15m train`/`daily` refits."""

    def __init__(self, models_dir: str):
        self.path = Path(models_dir) / "scalp_models.pkl"
        self.mtime, self.bundle = 0.0, None

    def _load(self):
        try:
            mt = self.path.stat().st_mtime
        except OSError:
            return
        if mt != self.mtime:
            with open(self.path, "rb") as f:
                self.bundle = pickle.load(f)
            self.mtime = mt

    def best(self, r: dict) -> dict | None:
        """Best setup right now: side, band, entry, take-profit, P(hit), expected profit."""
        self._load()
        if self.bundle is None or not (MIN_LEFT <= (r.get("secs_left") or 0) <= MAX_LEFT):
            return None
        cands = candidates(r)
        if not cands:
            return None
        X = pd.DataFrame([side_features(r, s, a, b) for s, b, a in cands])[self.bundle["meta"]["features"]]
        ph = self.bundle["hit"].predict_proba(X)[:, 1]
        ep = self.bundle["pnl"].predict(X)
        i = int(np.argmax(ep))
        side, band, ask = cands[i]
        return {"scalp_side": side, "scalp_band": band.name, "scalp_entry": ask, "scalp_tp": band.target(ask),
                "scalp_p_hit": float(ph[i]), "scalp_exp": float(ep[i]), "scalp_regime": _regime_of(r, side)}


def scalp_signal(best: dict | None, buyers_1m, min_exp=0.02, min_p_hit=0.55) -> tuple[str | None, list]:
    """Scalp BUY only when the model expects a profit after both fees, the take-profit is
    likely, and taker order flow is not pushing the other way. Returns (side or None, checks)."""
    if not best:
        return None, [("Scalp setup", False, "no setup right now (needs 4-14 min left and a side priced 5-89c)")]
    side = best["scalp_side"]
    checks = [("Expected profit", best["scalp_exp"] >= min_exp,
               f"{best['scalp_exp'] * 100:+.1f}c per contract after both fees (need +{min_exp * 100:.0f}c)"),
              ("Chance of hitting take-profit", best["scalp_p_hit"] >= min_p_hit,
               f"{best['scalp_p_hit']:.0%} (need {min_p_hit:.0%})")]
    if buyers_1m is None:
        checks.append(("Order flow", False, "no live order flow yet"))
    else:
        share = buyers_1m if side == "YES" else 1 - buyers_1m
        checks.append(("Order flow", share >= 0.45,
                       f"{'buyers' if side == 'YES' else 'sellers'} {share:.0%} of taker volume (1 min, need 45%)"))
    ok = all(c[1] for c in checks)
    return (side if ok else None), checks
