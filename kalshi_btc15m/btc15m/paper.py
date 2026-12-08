"""Phase 3b: live PAPER trading. Simulated fills only; nothing is ever sent to Kalshi.

Several strategies run side by side on the same live predictions so their live results
can be compared. A strategy buys when

    p_model(side) - ask - fee_per_contract(ask) > threshold

at most once per window, within a time-left band. A fill is capped at the size shown at
the ask in the latest snapshot (YES ask size = best NO bid size, and vice versa). Positions
settle at the official Kalshi result.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from .fees import fee_per_contract

log = logging.getLogger("btc15m.paper")

PAPER_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_trades (
    id            INTEGER PRIMARY KEY,
    strategy      TEXT NOT NULL,
    ts            REAL NOT NULL,
    ticker        TEXT NOT NULL,
    secs_left     REAL,
    side          TEXT,             -- YES / NO
    price         REAL,
    contracts     REAL,
    fee           REAL,             -- total dollars
    p_side        REAL,
    edge          REAL,             -- predicted edge per contract after fee
    grade         TEXT,
    result        TEXT,             -- yes / no once settled
    pnl           REAL,             -- dollars, after fee
    settled_ts    REAL,
    UNIQUE(strategy, ticker)
);
"""


@dataclass
class Strategy:
    name: str
    model_col: str
    threshold: float = 0.03
    contracts: float = 100
    min_secs_left: float = 60
    max_secs_left: float = 840
    min_price: float = 0.05
    max_price: float = 0.95
    min_grade: str = "D"           # D = any grade
    follow_signal: bool = False    # trade only when the live signal says BUY, on that side


DEFAULT_STRATEGIES = [
    Strategy("resid_3c", "p_lgbm_resid", 0.03),
    Strategy("resid_5c_late", "p_lgbm_resid", 0.05, max_secs_left=300),
    Strategy("lr_3c", "p_lr", 0.03),
    Strategy("base_5c", "p_base", 0.05),
    Strategy("mktcal_2c", "p_market_cal", 0.02),
    Strategy("signal", "p_champion", 0.0, follow_signal=True),   # the dashboard's BUY signal
]
GRADE_ORDER = {"A": 3, "B": 2, "C": 1, "D": 0}


class PaperBook:
    def __init__(self, conn, strategies=DEFAULT_STRATEGIES, fee_coef: float = 0.07, slippage: float = 0.0,
                 min_edge: float | None = None):
        self.conn = conn
        self.strategies = strategies
        self.fee_coef = fee_coef
        self.slippage = slippage
        self.min_edge = min_edge     # every trade needs at least this expected profit after fees
        conn.executescript(PAPER_SCHEMA)

    def on_prediction(self, pred: dict, snap: dict) -> list[dict]:
        """pred: row written to `predictions`; snap: latest market snapshot (sizes)."""
        fills = []
        if pred.get("ood"):
            return fills  # never trade when the models are extrapolating
        for st in self.strategies:
            p = pred.get(st.model_col)
            if st.follow_signal and pred.get("signal") not in ("YES", "NO"):
                continue
            if p is None or not (st.min_secs_left <= pred["secs_left"] <= st.max_secs_left):
                continue
            if GRADE_ORDER.get(pred.get("grade") or "D", 0) < GRADE_ORDER[st.min_grade]:
                continue
            if self.conn.execute("SELECT 1 FROM paper_trades WHERE strategy=? AND ticker=?",
                                 (st.name, pred["ticker"])).fetchone():
                continue
            best = None
            for side, p_side, ask, size in (("YES", p, pred.get("yes_ask"), snap.get("no_bid_size")),
                                            ("NO", 1 - p, pred.get("no_ask"), snap.get("yes_bid_size"))):
                if ask is None or not (st.min_price <= ask <= st.max_price):
                    continue
                if st.follow_signal and side != pred.get("signal"):
                    continue
                edge = p_side - ask - fee_per_contract(ask, st.contracts, self.fee_coef)
                if (st.follow_signal or edge > st.threshold) and (best is None or edge > best[3]):
                    best = (side, p_side, ask, edge, size)
            if best is None:
                continue
            side, p_side, ask, edge, size = best
            if snap.get("book_json"):   # walk the recorded book for size, plus slippage
                from .fills import taker_buy
                px, qty = taker_buy(snap["book_json"], side, st.contracts, limit=st.max_price, slippage=self.slippage)
                if px is None:
                    continue
                ask = px
                edge = p_side - ask - fee_per_contract(ask, st.contracts, self.fee_coef)
            else:
                qty = min(st.contracts, size) if size else 0
            if self.min_edge is not None and edge < self.min_edge:
                continue
            if qty < 1:
                continue
            qty = float(int(qty))
            fee = fee_per_contract(ask, qty, self.fee_coef) * qty
            self.conn.execute(
                "INSERT INTO paper_trades (strategy, ts, ticker, secs_left, side, price, contracts, fee, "
                "p_side, edge, grade) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (st.name, time.time(), pred["ticker"], pred["secs_left"], side, ask, qty, fee, p_side, edge,
                 pred.get("grade")))
            fills.append({"strategy": st.name, "side": side, "price": ask, "qty": qty, "edge": edge})
            log.info("  $ PAPER %-14s BUY %3s %4.0f @ %.3f  (model %.3f, edge %+.3f/contract after fee)",
                     st.name, side, qty, ask, p_side, edge)
        return fills

    def settle(self) -> None:
        rows = self.conn.execute(
            "SELECT t.id, t.strategy, t.ticker, t.side, t.price, t.contracts, t.fee, m.result "
            "FROM paper_trades t JOIN markets m USING(ticker) WHERE t.result IS NULL AND m.result IS NOT NULL"
        ).fetchall()
        for r in rows:
            won = (r["side"] == "YES") == (r["result"] == "yes")
            pnl = (float(won) - r["price"]) * r["contracts"] - r["fee"]
            self.conn.execute("UPDATE paper_trades SET result=?, pnl=?, settled_ts=? WHERE id=?",
                              (r["result"], pnl, time.time(), r["id"]))
            log.info("  $ SETTLED %-14s %s %s -> %s  P&L %+.2f", r["strategy"], r["ticker"].split("-", 1)[-1],
                     r["side"], "WIN" if won else "loss", pnl)


def summary(conn) -> str:
    conn.executescript(PAPER_SCHEMA)
    rows = conn.execute(
        "SELECT strategy, COUNT(*) n, SUM(result IS NOT NULL) settled, AVG(CASE WHEN result IS NOT NULL THEN "
        "(side='YES') = (result='yes') END) win, SUM(pnl) pnl, SUM(fee) fees, AVG(edge) pred_edge, "
        "SUM(pnl)/NULLIF(SUM(CASE WHEN result IS NOT NULL THEN contracts END),0) pnl_c "
        "FROM paper_trades GROUP BY strategy ORDER BY strategy").fetchall()
    if not rows:
        return "No paper trades yet."
    out = ["| strategy | trades | settled | win rate | P&L $ | fees $ | predicted edge/c | realised P&L/c |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda v, fmt: "" if v is None else format(v, fmt)
        out.append(f"| {r['strategy']} | {r['n']} | {r['settled']} | {f(r['win'], '.1%')} | {f(r['pnl'], '+.2f')} | "
                   f"{f(r['fees'], '.2f')} | {f(r['pred_edge'], '+.4f')} | {f(r['pnl_c'], '+.4f')} |")
    return "\n".join(out)
