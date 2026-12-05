"""Scalping: buy inside a price band, sell early when the bid reaches a take-profit level.

Example "mid" scalp:   buy YES or NO when its ask is 40-60c, sell when its bid reaches 75c.
Example "cheap" scalp: buy when the ask is 25-40c, sell when the bid reaches 55c.

Rules (identical in the backtest and in live paper trading):
  * Direction: the side the market-free model favours (`p_lgbm_nomkt`, else the Brownian
    baseline), optionally only when price action (supply/demand zones) does not block it.
    `direction="random"` picks a side at random: the no-skill benchmark.
  * Entry: the first moment the chosen side's ASK is inside the band, with enough time left
    for the move (default 4-14 min). One scalp per window per strategy.
  * Exit, whichever comes first: the side's BID reaches the take-profit (sell at the bid);
    optional stop when the bid falls `stop_drop` below the entry; at `exit_secs` left, sell
    at the bid (0 = hold to settlement instead). Anything still open settles at 0 or 1.
  * Fees: Kalshi taker fee on the buy AND on the sell (settlement is free).

Why the direction matters: Kalshi prices are close to fair, and in a fair market a scalp has
an expected value of about zero BEFORE costs, because the trades that miss the take-profit
often go to 0. Two fees plus the spread then make it negative. The `random` row of the
backtest shows that cost of trading; a scalp strategy only has an edge if it beats it.

Backtest resolution: 1-minute candle closes. A bid that touched the take-profit inside a
minute but closed below it counts as a miss, and exits assume the bid had enough size.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .fees import fee_per_contract
from .zones import price_action

log = logging.getLogger("btc15m.scalp")


@dataclass(frozen=True)
class ScalpRule:
    name: str
    entry_lo: float = 0.40
    entry_hi: float = 0.60
    take_profit: float = 0.75
    stop_drop: float | None = None     # e.g. 0.15: sell if the bid falls 15c below the entry
    exit_secs: float = 60              # sell at the bid at this time left; 0 = hold to settlement
    min_secs_left: float = 240         # leave time for the move
    max_secs_left: float = 840
    direction: str = "model"           # "model" | "random"
    use_zones: bool = True             # require price action not to block the side
    contracts: float = 100
    fee_coef: float = 0.07


LIVE_SCALPS = [
    ScalpRule("scalp_40-60_to_75"),
    ScalpRule("scalp_40-60_to_85", take_profit=0.85),
    ScalpRule("scalp_25-40_to_55", entry_lo=0.25, entry_hi=0.40, take_profit=0.55),
    ScalpRule("scalp_random_control", direction="random", use_zones=False),   # no-skill benchmark
    # the scalp model's own BUY signals (P(hit) + expected profit + order flow)
    ScalpRule("scalp_model_25-40_to_55", entry_lo=0.25, entry_hi=0.40, take_profit=0.55, direction="scalp_model"),
    ScalpRule("scalp_model_40-60_to_75", direction="scalp_model"),
]


def _fee(px: float, r: ScalpRule) -> float:
    return fee_per_contract(min(max(px, 0.01), 0.99), r.contracts, r.fee_coef)


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def choose_side(row: dict, r: ScalpRule, rng: np.random.Generator | None = None) -> str | None:
    """Which side to scalp at this moment, or None."""
    ya, yb = _f(row.get("yes_ask")), _f(row.get("yes_bid"))
    asks = {"YES": ya, "NO": None if yb is None else 1 - yb}
    if r.direction == "random":
        side = "YES" if (rng or np.random.default_rng()).random() < 0.5 else "NO"
    elif r.direction == "scalp_model":      # the live scalp model's BUY (btc15m/scalp_model.py)
        side = row.get("scalp_signal")
        if side not in ("YES", "NO"):
            return None
    else:
        p = _f(row.get("p_model"))
        if p is None:
            p = _f(row.get("p_lgbm_nomkt"))
        if p is None:
            p = _f(row.get("p_base"))
        if p is None:
            return None
        side = "YES" if p >= 0.5 else "NO"
    ask = asks[side]
    if ask is None or not (r.entry_lo <= ask <= r.entry_hi):
        return None
    if r.use_zones and r.direction != "scalp_model":
        ok, _ = price_action(side, _f(row.get("spot")), _f(row.get("strike")), _f(row.get("res_level")),
                             _f(row.get("sup_level")), _f(row.get("brk_up_ago")), _f(row.get("brk_dn_ago")))
        if not ok:
            return None
    return side


def bid_of(side: str, yes_bid, yes_ask):
    v = yes_bid if side == "YES" else (None if yes_ask is None else 1 - yes_ask)
    return _f(v)


# ----------------------------- backtest -----------------------------

def simulate(oos: pd.DataFrame, r: ScalpRule, seed: int = 0) -> pd.DataFrame:
    """One scalp per window on out-of-sample rows (1-min). Returns one row per trade."""
    need = ["ticker", "ts", "secs_left", "yes_bid", "yes_ask", "y"]
    d = oos.dropna(subset=["yes_bid", "yes_ask"])[[c for c in oos.columns]].sort_values(["ticker", "ts"])
    if "p_model" not in d:
        d = d.assign(p_model=d["p_lgbm_nomkt"] if "p_lgbm_nomkt" in d else d.get("p_base"))
    rng = np.random.default_rng(seed)
    out = []
    for tk, g in d.groupby("ticker", sort=False):
        recs = g[need + [c for c in ("p_model", "p_base", "spot", "strike", "res_level", "sup_level",
                                      "brk_up_ago", "brk_dn_ago") if c in g]].to_dict("records")
        entry = None
        for i, row in enumerate(recs):
            if r.min_secs_left <= row["secs_left"] <= r.max_secs_left:
                side = choose_side(row, r, rng)
                if side:
                    entry = (i, side, row["yes_ask"] if side == "YES" else 1 - row["yes_bid"])
                    break
        if entry is None:
            continue
        i, side, px = entry
        fee_in = _fee(px, r)
        exit_px, reason, fee_out, exit_left = None, "settle", 0.0, 0.0
        for row in recs[i + 1:]:
            bid = bid_of(side, row["yes_bid"], row["yes_ask"])
            if bid is None:
                continue
            if bid >= r.take_profit:
                exit_px, reason = bid, "take_profit"
            elif r.stop_drop is not None and bid <= px - r.stop_drop:
                exit_px, reason = bid, "stop"
            elif r.exit_secs and row["secs_left"] <= r.exit_secs:
                exit_px, reason = bid, "time"
            if exit_px is not None:
                fee_out, exit_left = _fee(exit_px, r), row["secs_left"]
                break
        if exit_px is None:
            won = (recs[0]["y"] == 1) == (side == "YES")
            pnl = float(won) - px - fee_in
        else:
            pnl = exit_px - px - fee_in - fee_out
        out.append({"ticker": tk, "ts": recs[i]["ts"], "side": side, "entry": px, "entry_left": recs[i]["secs_left"],
                    "exit": exit_px, "exit_left": exit_left, "reason": reason, "fees": fee_in + fee_out,
                    "pnl_per_contract": pnl, "pnl": pnl * r.contracts})
    return pd.DataFrame(out)


def summarize(t: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    if t.empty:
        return {"trades": 0}
    x = t["pnl_per_contract"].to_numpy()
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return {"trades": len(t), "tp_rate": float((t["reason"] == "take_profit").mean()),
            "win_rate": float((x > 0).mean()), "avg_c": 100 * float(x.mean()),
            "ci_lo_c": 100 * float(np.percentile(boots, 2.5)), "ci_hi_c": 100 * float(np.percentile(boots, 97.5)),
            "fees_c": 100 * float(t["fees"].mean()), "total": float(t["pnl"].sum()),
            "exits": t["reason"].value_counts().to_dict()}


def sweep_rules() -> list[ScalpRule]:
    rules = []
    for lo, hi, tps in ((0.40, 0.60, (0.70, 0.75, 0.80, 0.85)), (0.25, 0.40, (0.50, 0.55, 0.60))):
        for tp in tps:
            for stop in (None, 0.15):
                base = ScalpRule(f"{lo*100:.0f}-{hi*100:.0f}c -> {tp*100:.0f}c" + (" stop -15c" if stop else ""),
                                 entry_lo=lo, entry_hi=hi, take_profit=tp, stop_drop=stop)
                rules += [base, replace(base, name=base.name + " no zones", use_zones=False),
                          replace(base, name=base.name + " RANDOM", direction="random", use_zones=False)]
    return rules


def load_oos(reports_dir: str) -> pd.DataFrame:
    for name in ("oos_predictions.parquet", "oos_predictions.csv.gz"):
        p = Path(reports_dir) / name
        if p.exists():
            return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    raise SystemExit(f"no out-of-sample predictions in {reports_dir}: run `btc15m train` first")


def report(oos: pd.DataFrame, path: str, rules: list[ScalpRule] | None = None) -> pd.DataFrame:
    rows = []
    for r in rules or sweep_rules():
        s = summarize(simulate(oos, r))
        rows.append({"rule": r.name, **{k: v for k, v in s.items() if k != "exits"},
                     "exits": ", ".join(f"{k} {v}" for k, v in s.get("exits", {}).items())})
    tab = pd.DataFrame(rows)
    n_win = oos["ticker"].nunique()
    lines = ["# Scalp backtest (out-of-sample, 1-minute resolution)", "",
             f"{n_win} windows. Buy at the ask inside the band, sell at the bid at the take-profit; "
             "taker fee on both legs; one scalp per window; 4-14 min left at entry; anything not "
             "sold by 60 s left is sold at the bid. `avg_c` = average profit per contract in cents "
             "after fees, with a 95% bootstrap interval. RANDOM = same rule with a coin-flip "
             "direction (no skill): beating it is what counts.", "",
             "| rule | trades | hit TP | win rate | avg ¢/contract [95% CI] | fees ¢ | total $ (100/trade) | exits |",
             "|---|---|---|---|---|---|---|---|"]
    for _, x in tab.iterrows():
        if not x.get("trades"):
            lines.append(f"| {x['rule']} | 0 | | | | | | |")
            continue
        lines.append(f"| {x['rule']} | {x['trades']:.0f} | {x['tp_rate']:.0%} | {x['win_rate']:.0%} | "
                     f"{x['avg_c']:+.2f} [{x['ci_lo_c']:+.2f}, {x['ci_hi_c']:+.2f}] | {x['fees_c']:.2f} | "
                     f"{x['total']:+,.0f} | {x['exits']} |")
    lines += ["", "A rule has an edge only if its whole interval is above zero AND above its RANDOM row. "
              "1-minute closes miss some intraminute touches of the take-profit, so the hit rate is a "
              "slight underestimate; exits also assume the bid had size."]
    old = Path(path).read_text(encoding="utf-8") if Path(path).exists() else ""
    keep = ("\n## Scalp model" + old.split("## Scalp model", 1)[1]) if "## Scalp model" in old else ""
    Path(path).write_text("\n".join(lines) + "\n" + keep, encoding="utf-8")
    return tab


# ----------------------------- live paper -----------------------------

SCALP_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_scalps (
    id INTEGER PRIMARY KEY, strategy TEXT NOT NULL, ticker TEXT NOT NULL, side TEXT,
    entry_ts REAL, entry_secs_left REAL, entry_price REAL, qty REAL, entry_fee REAL,
    exit_ts REAL, exit_price REAL, exit_fee REAL, exit_reason TEXT, pnl REAL,
    UNIQUE(strategy, ticker)
);
"""


class ScalpBook:
    """Live paper scalps driven by the predictor's 5-second predictions. Never sends orders."""

    def __init__(self, conn, rules=LIVE_SCALPS, fee_coef: float = 0.07):
        self.conn, self.rules = conn, [replace(r, fee_coef=fee_coef) for r in rules]
        self.rng = np.random.default_rng()
        conn.executescript(SCALP_SCHEMA)

    def on_prediction(self, pred: dict, snap: dict) -> None:
        tk, left = pred["ticker"], pred.get("secs_left")
        ya, na = _f(pred.get("yes_ask")), _f(pred.get("no_ask"))
        row = {**pred, "yes_bid": None if na is None else 1 - na}
        for r in self.rules:
            pos = self.conn.execute("SELECT * FROM paper_scalps WHERE strategy=? AND ticker=?", (r.name, tk)).fetchone()
            if pos is None:
                if pred.get("ood") or left is None or not (r.min_secs_left <= left <= r.max_secs_left):
                    continue
                side = choose_side(row, r, self.rng)
                if not side:
                    continue
                px = ya if side == "YES" else na
                size = snap.get("no_bid_size") if side == "YES" else snap.get("yes_bid_size")
                qty = float(int(min(r.contracts, size))) if size else 0.0
                if qty < 1:
                    continue
                fee = fee_per_contract(px, qty, r.fee_coef) * qty
                self.conn.execute(
                    "INSERT INTO paper_scalps (strategy, ticker, side, entry_ts, entry_secs_left, entry_price, qty, "
                    "entry_fee) VALUES (?,?,?,?,?,?,?,?)", (r.name, tk, side, time.time(), left, px, qty, fee))
                log.info("  ~ SCALP %-22s BUY %3s %4.0f @ %.2f (sell at %.2f)", r.name, side, qty, px, r.take_profit)
                continue
            if pos["exit_ts"] is not None:
                continue
            bid = bid_of(pos["side"], row["yes_bid"], ya)
            if bid is None:
                continue
            reason = ("take_profit" if bid >= r.take_profit else
                      "stop" if r.stop_drop is not None and bid <= pos["entry_price"] - r.stop_drop else
                      "time" if r.exit_secs and left is not None and left <= r.exit_secs else None)
            if reason:
                fee_out = fee_per_contract(bid, pos["qty"], r.fee_coef) * pos["qty"]
                pnl = (bid - pos["entry_price"]) * pos["qty"] - pos["entry_fee"] - fee_out
                self.conn.execute("UPDATE paper_scalps SET exit_ts=?, exit_price=?, exit_fee=?, exit_reason=?, pnl=? "
                                  "WHERE id=?", (time.time(), bid, fee_out, reason, pnl, pos["id"]))
                log.info("  ~ SCALP %-22s SELL %s @ %.2f (%s)  P&L %+.2f", r.name, pos["side"], bid, reason, pnl)

    def settle(self) -> None:
        rows = self.conn.execute(
            "SELECT s.id, s.side, s.entry_price, s.qty, s.entry_fee, m.result FROM paper_scalps s "
            "JOIN markets m USING(ticker) WHERE s.exit_ts IS NULL AND m.result IS NOT NULL").fetchall()
        for x in rows:
            won = (x["side"] == "YES") == (x["result"] == "yes")
            pnl = (float(won) - x["entry_price"]) * x["qty"] - x["entry_fee"]
            self.conn.execute("UPDATE paper_scalps SET exit_ts=?, exit_price=?, exit_fee=0, exit_reason='settle', "
                              "pnl=? WHERE id=?", (time.time(), float(won), pnl, x["id"]))


def live_summary(conn) -> list[dict]:
    conn.executescript(SCALP_SCHEMA)
    return [dict(r) for r in conn.execute(
        "SELECT strategy, COUNT(*) trades, SUM(exit_ts IS NOT NULL) closed, "
        "AVG(CASE WHEN exit_ts IS NOT NULL THEN exit_reason='take_profit' END) tp_rate, "
        "AVG(CASE WHEN exit_ts IS NOT NULL THEN pnl > 0 END) win_rate, SUM(pnl) pnl, "
        "SUM(CASE WHEN exit_ts IS NOT NULL AND pnl > 0 THEN 1 ELSE 0 END) wins, "
        "SUM(CASE WHEN exit_ts IS NOT NULL AND pnl <= 0 THEN 1 ELSE 0 END) losses "
        "FROM paper_scalps GROUP BY strategy ORDER BY strategy").fetchall()]
