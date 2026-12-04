"""Phase 2b: walk-forward evaluation of market price vs baseline vs ML models.

Run:  python model.py [--folds 5]
Writes reports/model_report.txt, reports/calibration.png, reports/oos_predictions.csv,
and fits final models to models/ for paper trading.

Splits are by WINDOW in time order (expanding train set, next block = test). Every
snapshot of a window stays on the same side of a split, and nothing is shuffled.
"""
import argparse

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402
import db  # noqa: E402
from features import FEATURE_COLS, load_dataset  # noqa: E402

ML_FEATURES = [c for c in FEATURE_COLS if c != "mid"]  # models predict independently of price...
ML_FEATURES_WITH_MARKET = FEATURE_COLS                 # ...or may use it (set --use-market)


def make_gbm():
    try:
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                  min_child_samples=200, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, verbose=-1)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        print("lightgbm not installed; using sklearn HistGradientBoosting instead")
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03,
                                              min_samples_leaf=200)


def make_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def walk_forward(df, feats, folds):
    windows = df.groupby("ticker")["ts"].min().sort_values().index.to_numpy()
    if len(windows) < folds + 1:
        raise SystemExit(f"Need more settled windows (have {len(windows)}). Keep recording.")
    blocks = np.array_split(windows, folds + 1)  # block 0 = initial training only
    out = []
    for k in range(1, folds + 1):
        train_w = np.concatenate(blocks[:k])
        test_w = blocks[k]
        tr, te = df[df["ticker"].isin(train_w)], df[df["ticker"].isin(test_w)].copy()
        X_tr, y_tr = tr[feats].fillna(0.0), tr["y"]
        if y_tr.nunique() < 2:
            continue
        lr, gbm = make_lr().fit(X_tr, y_tr), make_gbm().fit(X_tr, y_tr)
        X_te = te[feats].fillna(0.0)
        te["lr_prob"] = lr.predict_proba(X_te)[:, 1]
        te["gbm_prob"] = gbm.predict_proba(X_te)[:, 1]
        te["fold"] = k
        out.append(te)
    return pd.concat(out, ignore_index=True)


def score(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return brier_score_loss(y, p), log_loss(y, p, labels=[0, 1])


def calibration_plot(oos, cols, path, bins=10):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for col, label in cols.items():
        b = pd.cut(oos[col], np.linspace(0, 1, bins + 1), include_lowest=True)
        g = oos.groupby(b, observed=True).agg(p=(col, "mean"), y=("y", "mean"))
        ax.plot(g["p"], g["y"], marker="o", label=label)
    ax.set_xlabel("Predicted P(YES)")
    ax.set_ylabel("Observed frequency of YES")
    ax.set_title("Calibration (out-of-sample, walk-forward)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--use-market", action="store_true",
                    help="let ML models see the market mid price as a feature")
    args = ap.parse_args()
    feats = ML_FEATURES_WITH_MARKET if args.use_market else ML_FEATURES

    conn = db.connect()
    df = load_dataset(conn)
    df = df.dropna(subset=["mid"])
    n_win = df["ticker"].nunique()
    print(f"{len(df):,} labelled snapshots across {n_win} settled windows")

    oos = walk_forward(df, feats, args.folds)
    cols = {"mid": "Market (mid)", "baseline_prob": "Baseline (lognormal)",
            "lr_prob": "Logistic regression", "gbm_prob": "Gradient boosting"}

    lines = [f"Out-of-sample rows: {len(oos):,}   windows: {oos['ticker'].nunique()}   "
             f"folds: {args.folds}   features use market price: {args.use_market}", "",
             f"{'model':<24}{'Brier':>10}{'LogLoss':>10}{'vs market Brier':>18}"]
    mkt_brier = score(oos["y"], oos["mid"])[0]
    for col, label in cols.items():
        b, ll = score(oos["y"], oos[col])
        lines.append(f"{label:<24}{b:>10.4f}{ll:>10.4f}{b - mkt_brier:>+18.4f}")
    lines += ["", "Lower is better. A model only 'beats the market' if its Brier/log loss is",
              "below the Market (mid) row, consistently across folds:", ""]
    for k, g in oos.groupby("fold"):
        parts = [f"fold {k}: n_windows={g['ticker'].nunique():>4}"]
        for col in cols:
            parts.append(f"{col}={score(g['y'], g[col])[0]:.4f}")
        lines.append("  ".join(parts))
    report = "\n".join(lines)
    print("\n" + report)

    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "model_report.txt").write_text(report + "\n")
    calibration_plot(oos, cols, config.REPORTS_DIR / "calibration.png")
    keep = ["ts", "ticker", "secs_left", "hour_et", "floor_strike", "spot_composite",
            "yes_bid", "yes_ask", "no_bid", "no_ask", "mid", "y", "fold", *cols.keys()]
    oos[[c for c in dict.fromkeys(keep)]].to_csv(config.REPORTS_DIR / "oos_predictions.csv",
                                                  index=False)

    # Final models on all data, for paper.py
    config.MODELS_DIR.mkdir(exist_ok=True)
    X, y = df[feats].fillna(0.0), df["y"]
    joblib.dump({"model": make_lr().fit(X, y), "features": feats}, config.MODELS_DIR / "lr.joblib")
    joblib.dump({"model": make_gbm().fit(X, y), "features": feats}, config.MODELS_DIR / "gbm.joblib")
    print("\nSaved reports/ (report, calibration.png, oos_predictions.csv) and models/")


if __name__ == "__main__":
    main()
