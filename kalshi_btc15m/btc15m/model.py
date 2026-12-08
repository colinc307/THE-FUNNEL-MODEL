"""Phase 2: baseline + ML models, walk-forward evaluation, champion selection.

Walk-forward: windows are ordered by close time; each test block (default 7 days) is
predicted by models trained only on windows that closed at least `embargo_s` before the
block starts. No shuffling. All rows of one window are always in the same block.
"""
from __future__ import annotations

import json
import logging
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import evaluate as ev
from .features import LIVE_FEATURES, ML_FEATURES, backfill_rows, live_rows

log = logging.getLogger("btc15m.model")

NO_MKT = [f for f in ML_FEATURES if f not in ("logit_mid", "spread")]


def make_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))


def make_lgbm(features):
    import lightgbm as lgb
    mono = [1 if f in ("z_base", "logit_base", "logit_mid") else 0 for f in features]
    return lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=300,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
        monotone_constraints=mono, verbose=-1,
    )


class MarketResidualLGBM:
    """Gradient boosting that starts FROM the market's log-odds (init_score) and learns only
    corrections. With no real signal it collapses to the market price instead of doing worse.
    The first column of X must be logit_mid."""

    def __init__(self, n_estimators=150, learning_rate=0.02):
        import lightgbm as lgb
        self.m = lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=learning_rate,
                                    num_leaves=7, min_child_samples=1000, subsample=0.7,
                                    subsample_freq=1, colsample_bytree=0.7, reg_lambda=20.0,
                                    verbose=-1)

    def fit(self, X, y):
        self.m.fit(X[:, 1:], y, init_score=X[:, 0])
        return self

    def predict_proba(self, X):
        raw = self.m.predict_proba(X[:, 1:], raw_score=True) + X[:, 0]
        p = 1 / (1 + np.exp(-raw))
        return np.column_stack([1 - p, p])


RESID_FEATURES = ["logit_mid"] + [f for f in ML_FEATURES if f not in ("logit_mid",)]

MODEL_SPECS = {
    "market_cal": (make_lr, ["logit_mid"]),            # favourite-longshot / calibration correction
    "lgbm_resid": (MarketResidualLGBM, RESID_FEATURES),
    # name: (factory, feature list)
    "baseline_cal": (make_lr, ["z_base"]),             # baseline with a fitted vol scale
    "lr": (make_lr, ML_FEATURES),
    "lgbm": (lambda: make_lgbm(ML_FEATURES), ML_FEATURES),
    "lgbm_nomkt": (lambda: make_lgbm(NO_MKT), NO_MKT),  # does the model know anything the price doesn't?
}


LIVE_MIN_WINDOWS = 500  # live-only model (order flow, book imbalance) switches on after ~5 days
LIVE_RESID_FEATURES = RESID_FEATURES + LIVE_FEATURES


def maybe_add_live_model(df: pd.DataFrame, gate: dict | None = None) -> dict:
    """Return the model specs to use; adds `lgbm_live` once there is enough live data.
    It is trained and evaluated on live rows only (backfill has no order-flow data).
    Input groups that passed the feature gate (btc15m/gate.py) join the LightGBM models."""
    from .gate import accepted
    specs = dict(MODEL_SPECS)
    extra, extra_mf = accepted(gate), accepted(gate, market_free=True)
    if extra:
        specs["lgbm_resid"] = (MarketResidualLGBM, RESID_FEATURES + extra)
    if extra_mf:
        nm = NO_MKT + extra_mf
        specs["lgbm_nomkt"] = (lambda: make_lgbm(nm), nm)
    if "source" in df and df.loc[df["source"] == "live", "ticker"].nunique() >= LIVE_MIN_WINDOWS:
        specs["lgbm_live"] = (MarketResidualLGBM, LIVE_RESID_FEATURES)
    return specs


def load_dataset(conn) -> pd.DataFrame:
    parts = [backfill_rows(conn), live_rows(conn, settled_only=True)]
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    if df.empty:
        return df
    df = df[df["mkt_valid"]].dropna(subset=ML_FEATURES + ["y"])
    return df.sort_values(["close_ts", "ts"]).reset_index(drop=True)


@dataclass
class WFResult:
    oos: pd.DataFrame
    folds: list = field(default_factory=list)


def walk_forward(df: pd.DataFrame, min_train_days=21, test_days=7, embargo_s=3600,
                 specs: dict | None = None) -> WFResult:
    specs = specs or MODEL_SPECS
    t_start = df["close_ts"].min()
    t_end = df["close_ts"].max()
    block = test_days * 86400
    cut = t_start + min_train_days * 86400
    outs, folds = [], []
    while cut < t_end:
        test = df[(df["close_ts"] >= cut) & (df["close_ts"] < cut + block)]
        train = df[df["close_ts"] < cut - embargo_s]
        if len(test) and train["ticker"].nunique() > 300:
            # price-action columns ride along so `btc15m scalp` can apply the zone filter out-of-sample
            extra = [c for c in ("spot", "strike", "res_level", "sup_level", "brk_up_ago", "brk_dn_ago",
                                 "zmom1", "clv3")
                     if c in test]
            pred = test[["ts", "ticker", "close_ts", "secs_left", "y", "mid", "yes_bid", "yes_ask",
                         "p_base", "source"] + extra].copy()
            pred["p_market"] = pred["mid"]
            for name, (factory, feats) in specs.items():
                tr, te = train, test
                if name == "lgbm_live":  # live-only rows with complete order-flow features
                    tr = train[(train["source"] == "live")].dropna(subset=feats)
                    te_mask = (test["source"] == "live") & test[feats].notna().all(axis=1)
                    pred[f"p_{name}"] = np.nan
                    if tr["ticker"].nunique() < 200 or not te_mask.any():
                        continue
                    m = factory().fit(tr[feats].values, tr["y"].values)
                    pred.loc[te_mask.values, f"p_{name}"] = m.predict_proba(test.loc[te_mask, feats].values)[:, 1]
                    continue
                m = factory()
                m.fit(tr[feats].values, tr["y"].values)
                pred[f"p_{name}"] = m.predict_proba(te[feats].values)[:, 1]
            outs.append(pred)
            folds.append({"train_windows": int(train["ticker"].nunique()),
                          "test_windows": int(test["ticker"].nunique()),
                          "test_start": time.strftime("%Y-%m-%d", time.gmtime(cut))})
            log.info("  fold %s: train %d windows, test %d", folds[-1]["test_start"],
                     folds[-1]["train_windows"], folds[-1]["test_windows"])
        cut += block
    return WFResult(pd.concat(outs, ignore_index=True) if outs else pd.DataFrame(), folds)


PRED_COLS = {"market": "p_market", "market_cal": "p_market_cal", "baseline": "p_base",
             "baseline_cal": "p_baseline_cal", "lr": "p_lr", "lgbm": "p_lgbm",
             "lgbm_resid": "p_lgbm_resid", "lgbm_nomkt": "p_lgbm_nomkt"}


def bucket_report(oos: pd.DataFrame) -> pd.DataFrame:
    """Brier by time-left bucket — where (if anywhere) does a model beat the market?"""
    b = pd.cut(oos["secs_left"], [0, 120, 300, 600, 900], labels=["<2m", "2-5m", "5-10m", "10-15m"])
    rows = []
    for lab, g in oos.groupby(b, observed=True):
        r = {"time_left": lab, "n": len(g)}
        for name, c in PRED_COLS.items():
            r[name] = ev.brier(g[c], g["y"])
        rows.append(r)
    return pd.DataFrame(rows)


def train_and_report(conn, reports_dir: str, models_dir: str, min_train_days=21, test_days=7) -> dict:
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    df = load_dataset(conn)
    if df.empty or df["ticker"].nunique() < 500:
        raise SystemExit(f"not enough settled data yet ({0 if df.empty else df['ticker'].nunique()} windows)")
    log.info("dataset: %d rows, %d windows (%s .. %s)", len(df), df["ticker"].nunique(),
             time.strftime("%Y-%m-%d", time.gmtime(df.close_ts.min())),
             time.strftime("%Y-%m-%d", time.gmtime(df.close_ts.max())))
    from . import gate as fgate
    log.info("feature gate: does each new input group help, walk-forward?")
    gate = fgate.feature_gate(df, RESID_FEATURES, MarketResidualLGBM)
    specs = maybe_add_live_model(df, gate)
    wf = walk_forward(df, min_train_days, test_days, specs=specs)
    oos = wf.oos
    cols = dict(PRED_COLS)
    if "p_lgbm_live" in oos and oos["p_lgbm_live"].notna().sum() > 1000:
        cols["lgbm_live"] = "p_lgbm_live"
    scores = ev.score_models(oos.dropna(subset=list(cols.values())), cols, reference="market")
    if "lgbm_live" in cols:  # also score the others on all rows, so the main table isn't live-only
        scores = pd.concat([ev.score_models(oos, PRED_COLS, reference="market"),
                            scores[scores.model == "lgbm_live"]], ignore_index=True)
    buckets = bucket_report(oos)
    ev.calibration_plot(oos, {k: PRED_COLS[k] for k in ("market", "baseline", "lr", "lgbm", "lgbm_resid")},
                        f"{reports_dir}/calibration.png", title="Out-of-sample calibration (walk-forward)")
    # market calibration in detail: favourite-longshot check
    mcal = ev.calibration_table(oos["p_market"], oos["y"], bins=20)

    # champion = lowest OOS log loss; market wins ties (no model is better than the price)
    champ = scores.sort_values("logloss").iloc[0]
    ll_hi = champ.get("ll_hi", np.nan)
    champion = champ["model"] if (champ["model"] == "market" or ll_hi < 0) else "market"

    # final fit on all data for live use
    fitted = {}
    for name, (factory, feats) in specs.items():
        tr = df[df["source"] == "live"].dropna(subset=feats) if name == "lgbm_live" else df
        if name == "lgbm_live" and tr["ticker"].nunique() < 200:
            continue
        m = factory()
        m.fit(tr[feats].values, tr["y"].values)
        fitted[name] = {"model": m, "features": feats}
    imp = {}
    try:
        lg = fitted["lgbm_resid"]["model"].m
        imp = dict(sorted(zip(fitted["lgbm_resid"]["features"][1:], lg.booster_.feature_importance("gain").round(1).tolist()),
                          key=lambda x: -x[1]))
    except Exception:  # noqa: BLE001
        pass
    feats_all = sorted({f for _, fl in specs.values() for f in fl})
    q = df[feats_all].quantile([0.002, 0.998])
    meta = {
        # live rows outside these ranges are flagged out-of-distribution (predict.py)
        "feature_ranges": {f: [float(q.loc[0.002, f]), float(q.loc[0.998, f])] for f in feats_all},
        "trained_at": time.time(), "train_rows": len(df), "train_windows": int(df["ticker"].nunique()),
        "data_end": float(df["close_ts"].max()), "folds": wf.folds,
        "oos_scores": scores.replace({np.nan: None}).to_dict("records"),
        "champion": champion, "lgbm_importance": imp, "feature_gate": gate,
        # calibration of OOS champion probabilities, used for live confidence grading
        "reliability": ev.calibration_table(oos[PRED_COLS[champion]], oos["y"], bins=10).to_dict("records"),
    }
    with open(f"{models_dir}/models.pkl", "wb") as f:
        pickle.dump({"models": fitted, "meta": meta}, f)
    try:   # scalp model: learns which band setups reach the take-profit (btc15m/scalp_model.py)
        from . import scalp_model
        smeta = scalp_model.train(df, models_dir, reports_dir)
        if smeta:
            meta["scalp_model"] = {k: smeta[k] for k in ("trained_at", "setups", "windows")}
    except Exception:  # noqa: BLE001 - never lose the main models because of the scalp model
        log.exception("scalp model training failed")
    try:   # how each A / B / C confluence grade actually did (btc15m/confluence.py)
        from . import confluence
        confluence.evaluate(df, reports_dir, models_dir)
    except Exception:  # noqa: BLE001
        log.exception("grade evaluation failed")
    try:   # who is right when the market-free model disagrees with the price? (btc15m/gate.py)
        bands = fgate.disagreement_bands(oos, models_dir)
        fgate.write_report(f"{reports_dir}/gate_report.md", gate, bands)
    except Exception:  # noqa: BLE001
        log.exception("disagreement bands failed")
    oos.to_parquet(f"{reports_dir}/oos_predictions.parquet") if _has_parquet() else \
        oos.to_csv(f"{reports_dir}/oos_predictions.csv.gz", index=False)
    write_report(f"{reports_dir}/phase2_report.md", df, scores, buckets, mcal, meta)
    from . import backtest
    backtest.report(oos, f"{reports_dir}/backtest_report.md",
                    ["p_base", "p_market_cal", "p_lr", "p_lgbm", "p_lgbm_resid"])
    return meta


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def write_report(path, df, scores, buckets, mcal, meta) -> None:
    f4 = lambda x: "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"
    lines = ["# Phase 2 — does any model beat the market price?", "",
             f"Data: {meta['train_windows']} settled windows, {meta['train_rows']} decision rows "
             f"(1-min backfill + live 5 s). Walk-forward, {len(meta['folds'])} weekly test blocks, "
             "1 h embargo, no shuffling.", "",
             "## Out-of-sample scores (lower is better)", "",
             "| model | Brier | log loss | Brier − market [95% CI] | log loss − market [95% CI] |",
             "|---|---|---|---|---|"]
    for r in scores.to_dict("records"):
        bd = "" if r["model"] == "market" else f"{r['brier_diff']:+.5f} [{r['brier_lo']:+.5f}, {r['brier_hi']:+.5f}]"
        ld = "" if r["model"] == "market" else f"{r['ll_diff']:+.5f} [{r['ll_lo']:+.5f}, {r['ll_hi']:+.5f}]"
        lines.append(f"| {r['model']} | {f4(r['brier'])} | {f4(r['logloss'])} | {bd} | {ld} |")
    lines += ["", "CIs resample whole windows. A model beats the market only if its whole CI is below 0.", "",
              f"**Champion for live use: `{meta['champion']}`**", "",
              "## Brier by time left", "", "| time left | n | " + " | ".join(PRED_COLS) + " |",
              "|---|---|" + "---|" * len(PRED_COLS)]
    for r in buckets.to_dict("records"):
        lines.append(f"| {r['time_left']} | {r['n']} | " + " | ".join(f4(r[k]) for k in PRED_COLS) + " |")
    lines += ["", "## Market calibration (favourite–longshot check)", "",
              "| price bin | n | mean price | YES rate | gap |", "|---|---|---|---|---|"]
    for r in mcal.to_dict("records"):
        lines.append(f"| {r['bin']} | {r['n']} | {r['mean_p']:.3f} | {r['hit_rate']:.3f} | {r['hit_rate'] - r['mean_p']:+.3f} |")
    lines += ["", "## Residual LightGBM feature importance (gain): what moves it away from the market", ""]
    lines += [f"- {k}: {v}" for k, v in list(meta["lgbm_importance"].items())[:12]]
    lines += ["", "![calibration](calibration.png)", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def load_models(models_dir: str) -> dict | None:
    p = Path(models_dir) / "models.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def predict_all(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["p_market"] = df["mid"]
    out["p_base"] = df["p_base"]
    from .inputs import INPUT_COLS
    for name, d in bundle["models"].items():
        X = df[[f for f in d["features"] if f in df]].reindex(columns=d["features"])
        # optional inputs (perp, Polymarket...) may be missing live: LightGBM handles NaN there
        ok = X[[f for f in d["features"] if f not in INPUT_COLS]].notna().all(axis=1)
        p = np.full(len(df), np.nan)
        if ok.any():
            p[ok.values] = d["model"].predict_proba(X[ok].values)[:, 1]
        out[f"p_{name}"] = p
    return out


def dump_json(meta: dict) -> str:
    return json.dumps(meta, indent=1, default=str)
