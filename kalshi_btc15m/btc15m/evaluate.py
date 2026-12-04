"""Scoring: Brier, log loss, calibration, and window-clustered bootstrap CIs."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def logloss(p, y) -> float:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_table(p, y, bins=10) -> pd.DataFrame:
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.sum():
            rows.append({"bin": f"{edges[b]:.2f}-{edges[b + 1]:.2f}", "n": int(m.sum()),
                         "mean_p": p[m].mean(), "hit_rate": y[m].mean()})
    return pd.DataFrame(rows)


def clustered_diff_ci(loss_a, loss_b, groups, n_boot=1000, seed=0) -> tuple[float, float, float]:
    """Mean(loss_a - loss_b) with a 95% CI, resampling whole windows (rows within a window
    are strongly correlated, so a row-level CI would be far too narrow)."""
    d = pd.DataFrame({"d": np.asarray(loss_a) - np.asarray(loss_b), "g": np.asarray(groups)})
    per = d.groupby("g")["d"].agg(["sum", "count"])
    s, c = per["sum"].values, per["count"].values
    rng = np.random.default_rng(seed)
    n = len(s)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        k = rng.integers(0, n, n)
        boots[i] = s[k].sum() / c[k].sum()
    return float(s.sum() / c.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def score_models(df: pd.DataFrame, cols: dict[str, str], y="y", group="ticker",
                 reference="market") -> pd.DataFrame:
    """Brier / log loss per model, plus the Brier difference vs `reference` with a 95% CI.
    Negative diff = better than the reference."""
    out = []
    yv = df[y].values
    ref = np.clip(df[cols[reference]].values, EPS, 1 - EPS)
    ref_b = (ref - yv) ** 2
    ref_l = -(yv * np.log(ref) + (1 - yv) * np.log(1 - ref))
    for name, c in cols.items():
        p = np.clip(df[c].values, EPS, 1 - EPS)
        b = (p - yv) ** 2
        l = -(yv * np.log(p) + (1 - yv) * np.log(1 - p))
        row = {"model": name, "n_rows": len(df), "n_windows": df[group].nunique(),
               "brier": b.mean(), "logloss": l.mean()}
        if name != reference:
            row["brier_diff"], row["brier_lo"], row["brier_hi"] = clustered_diff_ci(b, ref_b, df[group])
            row["ll_diff"], row["ll_lo"], row["ll_hi"] = clustered_diff_ci(l, ref_l, df[group])
        out.append(row)
    return pd.DataFrame(out)


def calibration_plot(df: pd.DataFrame, cols: dict[str, str], path: str, y="y", title="") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#2a6fdb", "#e0832b", "#2f9e5a", "#9b59b6", "#c0392b"]
    fig, ax = plt.subplots(figsize=(6.4, 6), dpi=130)
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--", label="perfect")
    for (name, c), col in zip(cols.items(), colors):
        t = calibration_table(df[c], df[y], bins=10)
        ax.plot(t["mean_p"], t["hit_rate"], marker="o", ms=4, lw=1.6, color=col,
                label=f"{name}  (Brier {brier(df[c], df[y]):.4f})")
    ax.set_xlabel("predicted P(YES)")
    ax.set_ylabel("observed YES frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title or "Calibration (out-of-sample)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
