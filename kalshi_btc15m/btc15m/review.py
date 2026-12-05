"""Score live predictions against official results and look for weaknesses ("holes").

`btc15m review` prints a report and writes reports/review.md. Every check is something
that, if it fails, makes the predictions less trustworthy; each finding says what to do.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate as ev

MODEL_COLS = ["p_champion", "p_market", "p_market_cal", "p_base", "p_baseline_cal", "p_lr", "p_lgbm",
              "p_lgbm_resid", "p_lgbm_nomkt"]


def load_scored(conn, since: float | None = None) -> pd.DataFrame:
    q = ("SELECT p.*, m.result, m.close_ts FROM predictions p JOIN markets m USING(ticker) "
         "WHERE m.result IS NOT NULL")
    params: tuple = ()
    if since:
        q += " AND p.ts >= ?"
        params = (since,)
    df = pd.read_sql(q, conn, params=params)
    if not df.empty:
        df["y"] = (df["result"] == "yes").astype(int)
        df["correct"] = ((df["p_champion"] >= 0.5).astype(int) == df["y"]).astype(int)
    return df


def window_corr_ci(x, r, groups, n_boot=500, seed=0) -> tuple[float, float, float]:
    """Correlation with a CI from resampling whole windows (rows within one are dependent)."""
    d = pd.DataFrame({"x": np.asarray(x, float), "r": np.asarray(r, float), "g": np.asarray(groups)})
    gs = d["g"].unique()
    by = {g: v for g, v in d.groupby("g")}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        b = pd.concat([by[g] for g in rng.choice(gs, len(gs))])
        if b["x"].std() > 0 and b["r"].std() > 0:
            boots.append(np.corrcoef(b["x"], b["r"])[0, 1])
    return float(np.corrcoef(d["x"], d["r"])[0, 1]), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def find_holes(conn, df: pd.DataFrame) -> list[str]:
    holes: list[str] = []
    now = time.time()
    # 1. data coverage
    r = conn.execute("SELECT COUNT(*) n, AVG(n_feeds) f, SUM(n_feeds < 3) lt FROM composite WHERE ts > ?",
                     (now - 86400,)).fetchone()
    if r["n"] and r["lt"] / r["n"] > 0.02:
        holes.append(f"Feeds: fewer than 3 feeds for {r['lt'] / r['n'] * 100:.1f}% of the last 24 h. "
                     "Check feed_events for the source that drops.")
    gaps = pd.read_sql("SELECT ts FROM market_snapshots WHERE ts > ? ORDER BY ts", conn, params=(now - 86400,))
    if len(gaps) > 2:
        d = gaps["ts"].diff().dropna()
        big = d[d > 30]
        for end_ts, gap in big.items():
            start = gaps["ts"].loc[end_ts - 1] if (end_ts - 1) in gaps.index else gaps["ts"].loc[end_ts] - gap
            spot_n = conn.execute("SELECT COUNT(*) FROM composite WHERE ts > ? AND ts < ?",
                                  (start + 5, start + gap - 5)).fetchone()[0]
            when = time.strftime("%a %H:%M", time.gmtime(start))
            if spot_n < 0.5 * (gap - 10):
                cause = "recorder was not running (process stopped / machine restarted)"
            else:
                cause = "spot feeds kept running, so Kalshi had no open window (maintenance) or the API failed"
            holes.append(f"Snapshots: {gap / 60:.0f} min gap from {when} UTC: {cause}.")
    # 2. settlement proxy
    r = conn.execute("SELECT COUNT(*) n, AVG(ABS(proxy_settle-expiration_value)) mae, "
                     "AVG(proxy_settle-expiration_value) bias FROM markets WHERE proxy_n >= 55 "
                     "AND expiration_value IS NOT NULL").fetchone()
    if r["n"] >= 10 and r["mae"] > 10:
        holes.append(f"Settlement proxy: our composite misses BRTI by ${r['mae']:.2f} on average "
                     f"(bias {r['bias']:+.2f}). Add more BRTI constituent exchanges or use the median.")
    if r["n"] >= 10:
        flips = conn.execute(
            "SELECT COUNT(*) FROM markets WHERE proxy_n >= 55 AND expiration_value IS NOT NULL AND "
            "((proxy_settle >= floor_strike) != (expiration_value >= floor_strike))").fetchone()[0]
        if flips:
            holes.append(f"Settlement proxy: {flips}/{r['n']} windows where our proxy and BRTI landed on "
                         "different sides of the target. Near-target final-minute predictions are unreliable.")
    if df.empty:
        holes.append("No scored live predictions yet: run `btc15m predict` alongside the recorder.")
        return holes
    # 3. model vs market on live data
    n_w = df["ticker"].nunique()
    if n_w >= 30:
        s = ev.score_models(df.dropna(subset=["p_market", "p_champion"]),
                            {"market": "p_market", "champion": "p_champion"}, reference="market")
        c = s[s.model == "champion"].iloc[0]
        if c["brier_lo"] > 0:
            holes.append(f"Champion is significantly WORSE than the market on live data "
                         f"(Brier {c['brier_diff']:+.4f}, CI [{c['brier_lo']:+.4f}, {c['brier_hi']:+.4f}]). "
                         "Live features may differ from training (train/serve skew): retrain including live rows.")
    else:
        holes.append(f"Only {n_w} settled windows with live predictions: too few to judge live accuracy (need 30+).")
    # 4. calibration of the champion on live data
    cal = ev.calibration_table(df["p_champion"], df["y"], bins=10)
    for r in cal.to_dict("records"):
        if r["n"] >= 150 and abs(r["hit_rate"] - r["mean_p"]) > 0.08:
            holes.append(f"Calibration: predictions in {r['bin']} hit {r['hit_rate']:.0%} vs {r['mean_p']:.0%} "
                         f"predicted (n={r['n']}). Re-fit, or add a calibration layer.")
    # 5. do confidence grades mean anything?
    g = df.groupby("grade")["correct"].agg(["mean", "count"])
    if {"A", "D"} <= set(g.index) and g.loc["A", "count"] >= 50 and g.loc["A", "mean"] <= g.loc["D", "mean"]:
        holes.append("Confidence grades are not separating right from wrong calls (grade A no better than D). "
                     "Re-tune the grade weights.")
    # 6. is order flow informative beyond the market price?
    for col in ("buyers_1m", "buyers_5m", "book_imb", "kalshi_imb"):
        if col not in df:
            continue
        sub = df[df[col].notna() & df["p_market"].notna()]
        n_w = sub["ticker"].nunique()
        if n_w < 50:
            continue
        mean, lo, hi = window_corr_ci(sub[col], sub["y"] - sub["p_market"], sub["ticker"])
        verdict = ("informative beyond the price: candidate for the live model" if lo > 0 or hi < 0
                   else "no evidence it adds to the price yet")
        holes.append(f"Signal check {col}: corr with (result - market price) {mean:+.3f} "
                     f"[{lo:+.3f}, {hi:+.3f}] over {n_w} windows: {verdict}.")
    return holes


def market_lag(conn, hours: float = 24) -> pd.DataFrame | None:
    """Does the Kalshi price react to spot with a delay?

    corr(change in fair value from spot [baseline] over (t-5s, t], change in Kalshi mid over
    (t+lag-5s, t+lag]) for lag = 0, 5, 10, 15, 20 s, within windows, using live 5 s snapshots.
    A clearly positive correlation at lag > 0 means the market catches up to spot
    late, which is a potential speed edge.
    """
    from .features import live_rows
    d = live_rows(conn, since=time.time() - hours * 3600, settled_only=False)
    if d.empty or len(d) < 300:
        return None
    d = d[d["mkt_valid"] & (d["secs_left"] > 60)].sort_values(["ticker", "ts"])
    d["d_base"] = d.groupby("ticker")["logit_base"].diff()
    d["d_mid"] = d.groupby("ticker")["logit_mid"].diff()
    rows = []
    for k in range(0, 5):
        fut = d.groupby("ticker")["d_mid"].shift(-k)
        ok = d["d_base"].notna() & fut.notna() & np.isfinite(d["d_base"]) & np.isfinite(fut)
        if ok.sum() > 100:
            rows.append({"lag_s": 5 * k, "corr": float(np.corrcoef(d.loc[ok, "d_base"], fut[ok])[0, 1]),
                         "n": int(ok.sum())})
    return pd.DataFrame(rows)


def review(conn, out_path: str | None = None) -> str:
    df = load_scored(conn)
    lines = ["# Live prediction review", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}", ""]
    if not df.empty:
        n_w = df["ticker"].nunique()
        lines += [f"Scored predictions: {len(df)} across {n_w} settled windows", ""]
        cols = {c.replace("p_", ""): c for c in MODEL_COLS if c in df and df[c].notna().any()}
        sub = df.dropna(subset=list(cols.values()))
        if len(sub) and sub["ticker"].nunique() >= 2:
            s = ev.score_models(sub, cols, reference="market")
            lines += ["| model | Brier | log loss | Brier vs market [95% CI] |", "|---|---|---|---|"]
            for r in s.to_dict("records"):
                d = "" if r["model"] == "market" else f"{r['brier_diff']:+.4f} [{r['brier_lo']:+.4f}, {r['brier_hi']:+.4f}]"
                lines.append(f"| {r['model']} | {r['brier']:.4f} | {r['logloss']:.4f} | {d} |")
            lines.append("")
        # direction hit rate, by grade (shown for information; edge, not hit rate, is what pays)
        g = df.groupby("grade").agg(n=("correct", "size"), hit=("correct", "mean"), conf=("confidence", "mean"))
        lines += ["| grade | n | direction correct | mean confidence |", "|---|---|---|---|"]
        for k, r in g.iterrows():
            lines.append(f"| {k} | {int(r.n)} | {r.hit:.1%} | {r.conf:.1%} |")
        lines.append("")
        # last-snapshot-per-window view: the call made with ~1 min left
        last = df.sort_values("ts").groupby("ticker").tail(1)
        lines.append(f"Final call per window: {last['correct'].mean():.1%} correct over {len(last)} windows.")
        lines.append("")
    from .paper import summary as paper_summary
    lines += ["## Paper trading (live, simulated fills)", "", paper_summary(conn), ""]
    from . import proxy
    fit = proxy.fit(conn)
    if fit:
        lines += ["## BRTI proxy calibration", "",
                  f"Over {fit['n_windows']} windows, best weights {fit['weights']}, time offset {fit['shift_s']:+d} s, "
                  f"bias {fit['bias']:+.2f}: mean abs error ${fit['mae']:.2f} vs ${fit['mae_plain_mean']:.2f} "
                  "for the plain mean.", ""]
        if fit["mae"] < 0.8 * fit["mae_plain_mean"]:
            proxy.save(fit)
            lines += ["Saved: live features now use the weighted proxy.", ""]
    lag = market_lag(conn)
    if lag is not None and not lag.empty:
        lines += ["## Does Kalshi lag spot?", "",
                  "corr(spot-implied fair value change now, Kalshi mid change `lag` seconds later):", "",
                  "| lag | corr | n |", "|---|---|---|"]
        lines += [f"| {r.lag_s}s | {r.corr:+.3f} | {r.n} |" for r in lag.itertuples()]
        lines += ["", "Positive values at 5 s and beyond mean Kalshi quotes catch up to spot late.", ""]
    lines += ["## Holes found", ""]
    holes = find_holes(conn, df)
    lines += [f"- {h}" for h in holes] if holes else ["- none detected"]
    text = "\n".join(lines) + "\n"
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(text, encoding="utf-8")
    return text
