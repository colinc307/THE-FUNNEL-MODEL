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
    direction: str = "model"           # "model" | "random" | "scalp_model"
    # reversal-aware exits (instead of always waiting for the take-profit)
    reversal: bool = False             # sell once in profit when flow + momentum turn against, or a zone breaks against
    rev_min_profit: float = 0.05       # ...only after the bid is at least this far above the entry
    trail_arm: float | None = None     # trailing stop: arms once the bid is this far above the entry
    trail: float = 0.07                # ...then sells if the bid falls this far from its best level
    use_zones: bool = True             # require price action not to block the side
    model_band: str | None = None      # direction="scalp_model": only that scalp-model setup (its own target)
    grade_min: str | None = None       # direction="grade": take graded setups at least this good (A > B > C)
    tp_gap: float | None = None        # take-profit = entry + tp_gap (set when the trade opens)
    contracts: float = 100
    fee_coef: float = 0.07
    maker: bool = False                # rest a bid at the best bid instead of buying at the ask


LIVE_SCALPS = [
    # a short list on purpose: with a dozen strategies one of them looks good by luck
    # removed 2026-12-08 after the walk-forward replay (whole 95% interval below 0):
    #   scalp_40-60_reversal  -4.2c/contract over 5,042 trades, 0/11 weeks winning
    #   scalp_25-40_to_55     -8.7c/contract over 77 trades
    # let winners run, sell on a reversal (flow + momentum against, zone break) or a 7c pullback
    ScalpRule("scalp_25-40_reversal", entry_lo=0.25, entry_hi=0.40, take_profit=0.80, reversal=True, trail_arm=0.10),
    # the scalp model's own BUY signals (P(hit) + expected profit + order flow)
    ScalpRule("scalp_model_25-40_to_55", entry_lo=0.25, entry_hi=0.40, take_profit=0.55, direction="scalp_model",
              model_band="low"),
    ScalpRule("scalp_model_40-60_to_75", direction="scalp_model", model_band="mid"),
    ScalpRule("scalp_model_swing_+10", entry_lo=0.05, entry_hi=0.89, take_profit=0.99, direction="scalp_model",
              model_band="swing10"),
    # graded confluence calls, +10c target, else out at 60 s / settle
    ScalpRule("grade_A_+10c", entry_lo=0.05, entry_hi=0.89, take_profit=0.99, direction="grade", grade_min="A", tp_gap=0.10),
    ScalpRule("grade_B+_+10c", entry_lo=0.05, entry_hi=0.89, take_profit=0.99, direction="grade", grade_min="B", tp_gap=0.10),
    # MAKER versions: rest a bid instead of paying the ask (no fee), only filled when the market
    # trades through it; the take-profit also rests as an offer (no fee)
    ScalpRule("maker_25-40_to_55", entry_lo=0.25, entry_hi=0.40, take_profit=0.55, maker=True),
    ScalpRule("maker_scalp_model_swing_+10", entry_lo=0.05, entry_hi=0.89, take_profit=0.99, direction="scalp_model",
              model_band="swing10", maker=True),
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
    if r.maker:   # a resting bid: the band applies to the price we would rest at (the best bid)
        asks = {"YES": yb, "NO": None if ya is None else 1 - ya}
    if r.direction == "random":
        side = "YES" if (rng or np.random.default_rng()).random() < 0.5 else "NO"
    elif r.direction == "grade":            # A / B / C confluence calls (btc15m/confluence.py)
        g, d = row.get("setup_grade"), row.get("setup_dir")
        if g not in ("A", "B", "C") or d not in ("LONG", "SHORT") or "ABC".index(g) > "ABC".index(r.grade_min or "C"):
            return None
        side = "YES" if d == "LONG" else "NO"
    elif r.direction == "scalp_model":      # the live scalp model's BUY (btc15m/scalp_model.py)
        side = row.get("scalp_signal")
        if side not in ("YES", "NO") or (r.model_band and row.get("scalp_band") != r.model_band):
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
    if r.use_zones and r.direction not in ("scalp_model", "grade"):
        ok, _ = price_action(side, _f(row.get("spot")), _f(row.get("strike")), _f(row.get("res_level")),
                             _f(row.get("sup_level")), _f(row.get("brk_up_ago")), _f(row.get("brk_dn_ago")))
        if not ok:
            return None
    return side


def reversal_signal(side: str, row: dict) -> tuple[bool, str]:
    """Is the move turning against `side`? (signal, explanation)

    against = (taker flow against AND 1-min momentum against) OR a zone just broke against.
    Flow: live taker buy share over 1 min (sellers >= 60% hurts YES); without live flow (older
    data) the candle buying-pressure proxy clv3 <= -0.3 for the side.
    """
    sgn = 1.0 if side == "YES" else -1.0
    b = _f(row.get("buyers_1m"))
    if b is not None:
        share = b if side == "YES" else 1 - b
        flow_against = share < 0.40
        flow_txt = f"{'buyers' if side == 'YES' else 'sellers'} only {share:.0%} of 1-min taker volume"
    else:
        c = _f(row.get("clv3"))
        flow_against = c is not None and sgn * c <= -0.3
        flow_txt = "candles closing against the position" if flow_against else "candle pressure neutral"
    m = _f(row.get("zmom1"))
    mom_against = m is not None and sgn * m < -0.5
    ago = _f(row.get("brk_dn_ago" if side == "YES" else "brk_up_ago"))
    zone_against = ago is not None and ago <= 120
    if zone_against:
        return True, f"{'demand' if side == 'YES' else 'supply'} zone broke against the position {ago:.0f}s ago"
    if flow_against and mom_against:
        return True, f"{flow_txt} and 1-min momentum turned against"
    return False, (flow_txt if flow_against else "momentum against, flow not" if mom_against
                   else "flow and momentum still with the position")


def exit_decision(r: ScalpRule, side: str, entry: float, bid: float, peak: float, secs_left, row: dict) -> str | None:
    """Exit reason for an open scalp at this moment, or None to keep holding (backtest = live)."""
    if bid >= r.take_profit:
        return "take_profit"
    if r.stop_drop is not None and bid <= entry - r.stop_drop:
        return "stop"
    if r.reversal and bid >= entry + r.rev_min_profit - 1e-9 and reversal_signal(side, row)[0]:
        return "reversal"
    if r.trail_arm is not None and peak >= entry + r.trail_arm - 1e-9 and bid <= peak - r.trail + 1e-9:
        return "trailing"
    if r.exit_secs and secs_left is not None and secs_left <= r.exit_secs:
        return "time"
    return None


def bid_of(side: str, yes_bid, yes_ask):
    v = yes_bid if side == "YES" else (None if yes_ask is None else 1 - yes_ask)
    return _f(v)


# ----------------------------- backtest -----------------------------

def simulate(oos: pd.DataFrame, r: ScalpRule, seed: int = 0, slippage: float = 0.0) -> pd.DataFrame:
    """One scalp per window on out-of-sample rows (1-min). Returns one row per trade.
    `slippage` is paid per contract on each taker leg (entry above the ask, exit below the bid)."""
    need = ["ticker", "ts", "secs_left", "yes_bid", "yes_ask", "y"]
    d = oos.dropna(subset=["yes_bid", "yes_ask"])[[c for c in oos.columns]].sort_values(["ticker", "ts"])
    if "p_model" not in d:
        d = d.assign(p_model=d["p_lgbm_nomkt"] if "p_lgbm_nomkt" in d else d.get("p_base"))
    rng = np.random.default_rng(seed)
    out = []
    for tk, g in d.groupby("ticker", sort=False):
        recs = g[need + [c for c in ("p_model", "p_base", "spot", "strike", "res_level", "sup_level",
                                      "brk_up_ago", "brk_dn_ago", "zmom1", "clv3") if c in g]].to_dict("records")
        entry = None
        for i, row in enumerate(recs):
            if r.min_secs_left <= row["secs_left"] <= r.max_secs_left:
                side = choose_side(row, r, rng)
                if side:
                    entry = (i, side, min((row["yes_ask"] if side == "YES" else 1 - row["yes_bid"]) + slippage, 0.99))
                    break
        if entry is None:
            continue
        i, side, px = entry
        fee_in = _fee(px, r)
        exit_px, reason, fee_out, exit_left = None, "settle", 0.0, 0.0
        peak = px
        for row in recs[i + 1:]:
            bid = bid_of(side, row["yes_bid"], row["yes_ask"])
            if bid is None:
                continue
            peak = max(peak, bid)
            why = exit_decision(r, side, px, bid, peak, row["secs_left"], row)
            if why:
                exit_px, reason = max(bid - slippage, 0.0), why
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
    for lo, hi, tps in ((0.40, 0.60, (0.70, 0.75, 0.80, 0.85)), (0.25, 0.40, (0.50, 0.55, 0.60)),
                        (0.40, 0.50, (0.60, 0.65, 0.70))):
        for tp in tps:
            for stop in (None, 0.15):
                base = ScalpRule(f"{lo*100:.0f}-{hi*100:.0f}c -> {tp*100:.0f}c" + (" stop -15c" if stop else ""),
                                 entry_lo=lo, entry_hi=hi, take_profit=tp, stop_drop=stop)
                rules += [base, replace(base, name=base.name + " no zones", use_zones=False),
                          replace(base, name=base.name + " RANDOM", direction="random", use_zones=False)]
    for lo, hi, tp in ((0.40, 0.60, 0.90), (0.25, 0.40, 0.80), (0.40, 0.50, 0.90)):
        rev = ScalpRule(f"{lo*100:.0f}-{hi*100:.0f}c reversal exit (cap {tp*100:.0f}c)", entry_lo=lo, entry_hi=hi,
                        take_profit=tp, reversal=True, trail_arm=0.10)
        rules += [rev, replace(rev, name=rev.name + " RANDOM", direction="random", use_zones=False)]
    return rules


def load_oos(reports_dir: str) -> pd.DataFrame:
    for name in ("oos_predictions.parquet", "oos_predictions.csv.gz"):
        p = Path(reports_dir) / name
        if p.exists():
            return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    raise SystemExit(f"no out-of-sample predictions in {reports_dir}: run `btc15m train` first")


def report(oos: pd.DataFrame, path: str, rules: list[ScalpRule] | None = None, slippage: float = 0.005) -> pd.DataFrame:
    rows = []
    for r in rules or sweep_rules():
        s = summarize(simulate(oos, r, slippage=slippage))
        rows.append({"rule": r.name, **{k: v for k, v in s.items() if k != "exits"},
                     "exits": ", ".join(f"{k} {v}" for k, v in s.get("exits", {}).items())})
    tab = pd.DataFrame(rows)
    n_win = oos["ticker"].nunique()
    lines = ["# Scalp backtest (out-of-sample, 1-minute resolution)", "",
             f"{n_win} windows. Buy at the ask inside the band, sell at the bid at the take-profit; "
             f"taker fee on both legs plus {slippage * 100:.1f}c slippage per leg; one scalp per window; 4-14 min left at entry; anything not "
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
    exit_ts REAL, exit_price REAL, exit_fee REAL, exit_reason TEXT, pnl REAL, peak REAL, tp REAL,
    UNIQUE(strategy, ticker)
);
"""


def edge_estimate(r: ScalpRule, side: str, px: float, row: dict, grade_hist: dict | None = None) -> float | None:
    """Expected profit per contract after fees for opening this scalp now, or None if unknown.
      scalp model : its own expected profit (both fees included)
      grade       : that grade's measured +10c-swing result (models/grades.json), else as below
      otherwise   : model P(side) - price - entry fee (holding to settlement)"""
    if r.direction == "scalp_model":
        return _f(row.get("scalp_exp"))
    if r.direction == "grade" and grade_hist:
        h = grade_hist.get(f"{row.get('setup_grade')}_{row.get('setup_dir')}")
        if h and h.get("swing_c") is not None:
            return float(h["swing_c"]) / 100
    p = _f(row.get("p_model"))
    if p is None:
        p = _f(row.get("p_base"))
    if p is None:
        return None
    p_side = p if side == "YES" else 1 - p
    return p_side - px - (0.0 if r.maker else fee_per_contract(px, r.contracts, r.fee_coef))


def strategy_status(n: int, avg_c: float | None, lo_c: float | None, hi_c: float | None) -> str:
    """PROVEN: 100+ trades and the whole 95% interval above +1c. LOSING: 100+ trades, whole interval
    below 0. Otherwise TESTING."""
    if n >= 100 and lo_c is not None and lo_c > 1:
        return "PROVEN"
    if n >= 100 and hi_c is not None and hi_c < 0:
        return "LOSING"
    return "TESTING"


class ScalpBook:
    """Live paper scalps driven by the predictor. Never sends orders.

    Fills walk the recorded book (size + slippage); maker rules rest a bid and are only filled
    when public Kalshi trades or the book trade through it; every entry needs an expected profit
    after fees of at least `min_edge`; a strategy with 200+ closed trades whose whole 95% interval
    is below zero stops opening new trades (auto_pause)."""

    def __init__(self, conn, rules=LIVE_SCALPS, fee_coef: float = 0.07, slippage: float = 0.0,
                 min_edge: float | None = None, maker_secs: float = 60, auto_pause: bool = False,
                 models_dir: str | None = None):
        self.conn, self.rules = conn, [replace(r, fee_coef=fee_coef) for r in rules]
        self.slippage, self.min_edge, self.maker_secs, self.auto_pause = slippage, min_edge, maker_secs, auto_pause
        self.models_dir = models_dir
        self.rng = np.random.default_rng()
        conn.executescript(SCALP_SCHEMA)
        for col in ("peak", "tp", "edge", "maker", "order_ts", "order_price", "queue_ahead"):
            try:   # databases created before these features
                conn.execute(f"ALTER TABLE paper_scalps ADD COLUMN {col} REAL")
            except Exception:  # noqa: BLE001 - column already there
                pass
        self._paused: set[str] = set()
        self._paused_ts = 0.0
        self._gh, self._gh_ts = None, 0.0

    def _grade_hist(self) -> dict | None:
        if not self.models_dir or time.time() - self._gh_ts < 300:
            return self._gh
        import json
        p = Path(self.models_dir) / "grades.json"
        try:
            self._gh = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        except (OSError, ValueError):
            self._gh = None
        self._gh_ts = time.time()
        return self._gh

    def paused(self) -> set[str]:
        if not self.auto_pause:
            return set()
        if time.time() - self._paused_ts > 300:
            self._paused = {r["strategy"] for r in live_summary(self.conn, [x.name for x in self.rules])
                            if r["closed"] >= 200 and r.get("hi_c") is not None and r["hi_c"] < 0}
            self._paused_ts = time.time()
        return self._paused

    def on_prediction(self, pred: dict, snap: dict) -> None:
        from . import fills
        tk, left = pred["ticker"], pred.get("secs_left")
        ya, na = _f(pred.get("yes_ask")), _f(pred.get("no_ask"))
        row = {**pred, "yes_bid": None if na is None else round(1 - na, 4)}
        book = snap.get("book_json")
        now = time.time()
        paused = self.paused()
        for r in self.rules:
            pos = self.conn.execute("SELECT * FROM paper_scalps WHERE strategy=? AND ticker=?", (r.name, tk)).fetchone()
            if pos is None:
                if r.name in paused or pred.get("ood") or left is None or not (r.min_secs_left <= left <= r.max_secs_left):
                    continue
                side = choose_side(row, r, self.rng)
                if not side:
                    continue
                tp_of = lambda px: ((_f(pred.get("scalp_tp")) or r.take_profit) if r.direction == "scalp_model" and not r.tp_gap
                                    else min(px + r.tp_gap, 0.99) if r.tp_gap else r.take_profit)
                if r.maker:
                    px = row["yes_bid"] if side == "YES" else (None if ya is None else round(1 - ya, 4))
                    if px is None or px <= 0:
                        continue
                    if r.direction == "scalp_model" and r.model_band == "swing10":
                        tp = min(px + 0.10, 0.99)
                    else:
                        tp = tp_of(px)
                    edge = edge_estimate(r, side, px, row, self._grade_hist())
                    if self.min_edge is not None and (edge is None or edge < self.min_edge):
                        continue
                    q = fills.queue_at(book, side, px) if book else 0.0
                    self.conn.execute(
                        "INSERT INTO paper_scalps (strategy, ticker, side, qty, tp, edge, maker, order_ts, order_price, "
                        "queue_ahead) VALUES (?,?,?,?,?,?,1,?,?,?)", (r.name, tk, side, r.contracts, tp, edge, now, px, q))
                    log.info("  ~ SCALP %-22s REST BID %3s %4.0f @ %.2f (queue %.0f)", r.name, side, r.contracts, px, q)
                    continue
                if book:
                    px, qty = fills.taker_buy(book, side, r.contracts, limit=r.entry_hi, slippage=self.slippage)
                    qty = float(int(qty))
                else:   # no recorded book (older snapshots): best ask, capped at its size
                    px = ya if side == "YES" else na
                    size = snap.get("no_bid_size") if side == "YES" else snap.get("yes_bid_size")
                    qty = float(int(min(r.contracts, size))) if size else 0.0
                if px is None or qty < 1:
                    continue
                edge = edge_estimate(r, side, px, row, self._grade_hist())
                if self.min_edge is not None and (edge is None or edge < self.min_edge):
                    continue
                fee = fee_per_contract(px, qty, r.fee_coef) * qty
                tp = tp_of(px)
                self.conn.execute(
                    "INSERT INTO paper_scalps (strategy, ticker, side, entry_ts, entry_secs_left, entry_price, qty, "
                    "entry_fee, tp, edge, maker) VALUES (?,?,?,?,?,?,?,?,?,?,0)",
                    (r.name, tk, side, now, left, px, qty, fee, tp, edge))
                log.info("  ~ SCALP %-22s BUY %3s %4.0f @ %.3f (sell at %.2f, edge %+.3f)", r.name, side, qty, px, tp,
                         edge if edge is not None else float("nan"))
                continue
            if pos["exit_ts"] is not None:
                continue
            if pos["entry_ts"] is None:      # resting maker bid: filled, cancelled, or still waiting
                self._check_maker(pos, r, row, ya, na, left, now)
                continue
            bid = bid_of(pos["side"], row["yes_bid"], ya)
            if bid is None:
                continue
            peak = max(pos["peak"] or pos["entry_price"], bid)
            self.conn.execute("UPDATE paper_scalps SET peak=? WHERE id=?", (peak, pos["id"]))
            rr = replace(r, take_profit=pos["tp"]) if pos["tp"] else r
            reason = exit_decision(rr, pos["side"], pos["entry_price"], bid, peak, left, row)
            if not reason:
                continue
            if pos["maker"] and reason == "take_profit":   # our resting offer at the take-profit was lifted
                px_out, fee_out = rr.take_profit, 0.0
            else:
                px_out = fills.taker_sell(book, pos["side"], pos["qty"], self.slippage)[0] if book else bid
                fee_out = fee_per_contract(px_out, pos["qty"], r.fee_coef) * pos["qty"]
            pnl = (px_out - pos["entry_price"]) * pos["qty"] - (pos["entry_fee"] or 0) - fee_out
            self.conn.execute("UPDATE paper_scalps SET exit_ts=?, exit_price=?, exit_fee=?, exit_reason=?, pnl=? "
                              "WHERE id=?", (now, px_out, fee_out, reason, pnl, pos["id"]))
            log.info("  ~ SCALP %-22s SELL %s @ %.3f (%s)  P&L %+.2f", r.name, pos["side"], px_out, reason, pnl)

    def _check_maker(self, pos, r, row, ya, na, left, now) -> None:
        from . import fills
        side, price = pos["side"], pos["order_price"]
        trades = [(t["yes_price"], t["count"], t["taker_side"]) for t in self.conn.execute(
            "SELECT yes_price, count, taker_side FROM kalshi_trades WHERE ticker=? AND ts > ?",
            (pos["ticker"], pos["order_ts"]))]
        best_ask = ya if side == "YES" else na
        if fills.maker_filled(side, price, pos["qty"], pos["queue_ahead"] or 0.0, trades, best_ask):
            self.conn.execute("UPDATE paper_scalps SET entry_ts=?, entry_secs_left=?, entry_price=?, entry_fee=0 "
                              "WHERE id=?", (now, left, price, pos["id"]))
            log.info("  ~ SCALP %-22s FILLED resting bid %s @ %.2f", r.name, side, price)
        elif now - pos["order_ts"] > self.maker_secs or (left is not None and left < r.min_secs_left):
            self.conn.execute("UPDATE paper_scalps SET exit_ts=?, exit_reason='cancelled', qty=0, pnl=0 WHERE id=?",
                              (now, pos["id"]))

    def settle(self) -> None:
        self.conn.execute("UPDATE paper_scalps SET exit_ts=?, exit_reason='cancelled', qty=0, pnl=0 "
                          "WHERE exit_ts IS NULL AND entry_ts IS NULL AND ticker IN "
                          "(SELECT ticker FROM markets WHERE result IS NOT NULL)", (time.time(),))
        rows = self.conn.execute(
            "SELECT s.id, s.side, s.entry_price, s.qty, s.entry_fee, m.result FROM paper_scalps s "
            "JOIN markets m USING(ticker) WHERE s.exit_ts IS NULL AND s.entry_ts IS NOT NULL "
            "AND m.result IS NOT NULL").fetchall()
        for x in rows:
            won = (x["side"] == "YES") == (x["result"] == "yes")
            pnl = (float(won) - x["entry_price"]) * x["qty"] - (x["entry_fee"] or 0)
            self.conn.execute("UPDATE paper_scalps SET exit_ts=?, exit_price=?, exit_fee=0, exit_reason='settle', "
                              "pnl=? WHERE id=?", (time.time(), float(won), pnl, x["id"]))


def live_summary(conn, active: list[str] | None = None) -> list[dict]:
    """Per-strategy live record (filled trades only), with the profit per contract, a 95%
    interval and a status, for strategies still running (old trades stay in the DB)."""
    conn.executescript(SCALP_SCHEMA)
    names = set(active if active is not None else (r.name for r in LIVE_SCALPS))
    have = {r[1] for r in conn.execute("PRAGMA table_info(paper_scalps)")}
    filled = "entry_ts IS NOT NULL" + (" AND COALESCE(exit_reason,'') != 'cancelled'" if "exit_reason" in have else "")
    out = []
    for r in conn.execute(
            "SELECT strategy, COUNT(*) trades, SUM(exit_ts IS NOT NULL) closed, "
            "AVG(CASE WHEN exit_ts IS NOT NULL THEN exit_reason='take_profit' END) tp_rate, "
            "AVG(CASE WHEN exit_ts IS NOT NULL THEN pnl > 0 END) win_rate, SUM(pnl) pnl, "
            "SUM(CASE WHEN exit_ts IS NOT NULL AND pnl > 0 THEN 1 ELSE 0 END) wins, "
            "SUM(CASE WHEN exit_ts IS NOT NULL AND pnl <= 0 THEN 1 ELSE 0 END) losses "
            f"FROM paper_scalps WHERE {filled} GROUP BY strategy ORDER BY strategy").fetchall():
        if r["strategy"] not in names:
            continue
        d = dict(r)
        x = np.array([v[0] for v in conn.execute(
            f"SELECT pnl / qty FROM paper_scalps WHERE strategy=? AND exit_ts IS NOT NULL AND qty > 0 AND {filled}",
            (r["strategy"],))], float)
        n = len(x)
        d["avg_c"] = float(100 * x.mean()) if n else None
        se = float(100 * x.std(ddof=1) / np.sqrt(n)) if n > 1 else None
        d["lo_c"] = d["avg_c"] - 1.96 * se if se is not None else None
        d["hi_c"] = d["avg_c"] + 1.96 * se if se is not None else None
        d["status"] = strategy_status(n, d["avg_c"], d["lo_c"], d["hi_c"])
        if "maker" in have:
            o = conn.execute("SELECT COUNT(*) n, SUM(entry_ts IS NOT NULL) f FROM paper_scalps WHERE strategy=? "
                             "AND maker=1", (r["strategy"],)).fetchone()
            d["fill_rate"] = (o["f"] or 0) / o["n"] if o["n"] else None
        out.append(d)
    return out
