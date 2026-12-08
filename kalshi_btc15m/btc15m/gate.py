"""Two honesty checks run by `btc15m train`:

1. Feature gate. Each new input group (perp, implied vol, events, Polymarket; btc15m/inputs.py)
   is tested walk-forward on the windows that have it: the residual model WITH the group vs
   WITHOUT it, scored by log loss, with a confidence interval that resamples whole windows.
   A group reaches the live models only if its whole 95% interval is below zero (it helped).
   Groups with fewer than MIN_WINDOWS windows of data stay "collecting".

2. Disagreement bands. When the market-free model (lgbm_nomkt) disagrees with the Kalshi price,
   who was right? For each band of disagreement and time left, the first moment of each window
   in that band: buy the model's side at the ask, hold to settlement, pay the taker fee. A band is
   "proven" only if its whole 95% interval of profit per contract is above zero.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate as ev
from .fees import fee_per_contract
from .inputs import GROUPS, MARKET_FREE_GROUPS

log = logging.getLogger("btc15m.gate")

MIN_WINDOWS = 300
N_BLOCKS = 6


def _blocks(df: pd.DataFrame, n: int) -> list[np.ndarray]:
    """Windows split into n consecutive blocks by close time (expanding-window walk-forward)."""
    w = df.groupby("ticker")["close_ts"].first().sort_values()
    return [set(x) for x in np.array_split(w.index.to_numpy(), n)]


def test_group(df: pd.DataFrame, base: list[str], extra: list[str], make) -> dict:
    sub = df.dropna(subset=extra)
    nwin = sub["ticker"].nunique()
    if nwin < MIN_WINDOWS:
        return {"status": "collecting", "windows": int(nwin), "need": MIN_WINDOWS}
    blocks = _blocks(sub, N_BLOCKS)
    preds = []
    for k in range(1, len(blocks)):
        tr = sub[sub["ticker"].isin(set().union(*blocks[:k]))]
        te = sub[sub["ticker"].isin(blocks[k])]
        if tr["ticker"].nunique() < 100 or te.empty:
            continue
        p = te[["ticker", "y"]].copy()
        for name, feats in (("without", base), ("with", base + extra)):
            m = make().fit(tr[feats].values, tr["y"].values)
            p[name] = m.predict_proba(te[feats].values)[:, 1]
        preds.append(p)
    if not preds:
        return {"status": "collecting", "windows": int(nwin), "need": MIN_WINDOWS}
    p = pd.concat(preds)
    s = ev.score_models(p, {"without": "without", "with": "with"}, reference="without")
    r = s[s.model == "with"].iloc[0]
    helped = r["ll_hi"] < 0
    return {"status": "accepted" if helped else "rejected", "windows": int(nwin),
            "test_windows": int(p["ticker"].nunique()), "ll_diff": float(r["ll_diff"]),
            "ll_lo": float(r["ll_lo"]), "ll_hi": float(r["ll_hi"]), "brier_diff": float(r["brier_diff"])}


def feature_gate(df: pd.DataFrame, resid_features: list[str], resid_factory) -> dict:
    out = {}
    for g, feats in GROUPS.items():
        try:
            out[g] = {"features": feats, **test_group(df, resid_features, feats, resid_factory)}
        except Exception as e:  # noqa: BLE001 - a broken group is simply not used
            log.exception("feature gate %s failed", g)
            out[g] = {"features": feats, "status": "error", "error": str(e)[:200]}
        log.info("  gate %-6s %s (%s windows)", g, out[g]["status"], out[g].get("windows"))
    return out


def accepted(gate: dict, market_free: bool = False) -> list[str]:
    feats = []
    for g, r in (gate or {}).items():
        if r.get("status") == "accepted" and (not market_free or g in MARKET_FREE_GROUPS):
            feats += r["features"]
    return feats


# ----------------------------------------------------------------- disagreement bands

GAP_BANDS = [(0.03, 0.06), (0.06, 0.10), (0.10, 0.15), (0.15, 1.0)]
TIME_BANDS = [(60, 300, "1-5m"), (300, 600, "5-10m"), (600, 900, "10-15m")]


def band_of(gap: float | None, secs_left: float | None) -> str | None:
    if gap is None or secs_left is None or not np.isfinite(gap):
        return None
    a = abs(gap)
    g = next((f"{lo * 100:.0f}-{hi * 100:.0f}" for lo, hi in GAP_BANDS if lo <= a < hi), None)
    t = next((lab for lo, hi, lab in TIME_BANDS if lo <= secs_left < hi), None)
    return None if g is None or t is None else f"{g}pt {t}"


def disagreement_bands(oos: pd.DataFrame, models_dir: str, fee_coef: float = 0.07, n_boot: int = 2000) -> dict:
    col = "p_lgbm_nomkt"
    if col not in oos:
        return {}
    d = oos.dropna(subset=[col, "yes_ask", "yes_bid", "mid", "y"]).sort_values(["ticker", "ts"]).copy()
    d["gap"] = d[col] - d["mid"]
    d["band"] = [band_of(g, s) for g, s in zip(d["gap"], d["secs_left"])]
    d = d.dropna(subset=["band"])
    d["side_yes"] = d["gap"] > 0
    d["ask"] = np.where(d["side_yes"], d["yes_ask"], 1 - d["yes_bid"])
    d = d[(d["ask"] > 0.02) & (d["ask"] < 0.98)]
    first = d.groupby(["ticker", "band"], sort=False).head(1)   # one trade per window per band
    won = np.where(first["side_yes"], first["y"] == 1, first["y"] == 0)
    first = first.assign(pnl=won.astype(float) - first["ask"] - [fee_per_contract(a, 100, fee_coef) for a in first["ask"]])
    rng = np.random.default_rng(0)
    out = {}
    for band, g in first.groupby("band"):
        x = g["pnl"].to_numpy()
        boots = rng.choice(x, size=(n_boot, len(x))).mean(axis=1) if len(x) > 1 else np.array([x.mean()] * 2)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[band] = {"n": int(len(x)), "avg_c": round(100 * x.mean(), 2), "lo_c": round(100 * lo, 2),
                     "hi_c": round(100 * hi, 2), "win_rate": round(float((x > 0).mean()), 3),
                     "avg_ask": round(float(g["ask"].mean()), 3),
                     "proven": bool(len(x) >= 100 and lo > 0)}
    res = {"trained_at": time.time(), "model": col, "bands": out}
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    (Path(models_dir) / "disagreement.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def write_report(path: str, gate: dict, bands: dict) -> None:
    L = ["# Feature gate and disagreement bands", "",
         "## New input groups (walk-forward, residual model with vs without the group)", "",
         f"A group is used live only when its whole 95% interval of log-loss change is below 0. "
         f"Groups need {MIN_WINDOWS}+ windows of data first.", "",
         "| group | status | windows | log loss change [95% CI] | features |", "|---|---|---|---|---|"]
    for g, r in (gate or {}).items():
        ci = (f"{r['ll_diff']:+.5f} [{r['ll_lo']:+.5f}, {r['ll_hi']:+.5f}]" if "ll_diff" in r
              else f"needs {r.get('need', MIN_WINDOWS)}" if r.get("status") == "collecting" else "")
        L.append(f"| {g} | {r.get('status')} | {r.get('windows', '')} | {ci} | {', '.join(r.get('features', []))} |")
    L += ["", "## Disagreement bands: market-free model vs the Kalshi price", "",
          "First moment per window in each band; buy the model's side at the ask, hold to settlement, "
          "taker fee paid. Proven = 100+ trades and the whole 95% interval above 0.", "",
          "| band (gap, time left) | trades | win rate | avg price | ¢/contract [95% CI] | proven |",
          "|---|---|---|---|---|---|"]
    for b, r in sorted((bands or {}).get("bands", {}).items()):
        L.append(f"| {b} | {r['n']} | {r['win_rate']:.0%} | {r['avg_ask'] * 100:.0f}¢ | {r['avg_c']:+.2f} "
                 f"[{r['lo_c']:+.2f}, {r['hi_c']:+.2f}] | {'YES' if r['proven'] else 'no'} |")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def load_bands(models_dir: str) -> dict:
    p = Path(models_dir) / "disagreement.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("bands", {}) if p.exists() else {}
    except (OSError, ValueError):
        return {}
