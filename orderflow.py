"""Order-flow math for dashboard.py (pure functions, unit tested).

Coinbase's public trades endpoint reports the MAKER side of each trade:
  side == "sell"  -> the resting order was a sell, so the aggressor BOUGHT
  side == "buy"   -> the resting order was a buy,  so the aggressor SOLD
Everything below works on the aggressor (taker) side.
"""
from __future__ import annotations

from datetime import datetime


def aggressor_side(maker_side: str) -> str:
    """Coinbase maker side -> aggressor side."""
    if maker_side == "sell":
        return "buy"
    if maker_side == "buy":
        return "sell"
    raise ValueError(f"unknown side {maker_side!r}")


def _ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def parse_coinbase_trades(rows: list[dict]) -> list[dict]:
    """/products/BTC-USD/trades rows -> [{id, ts, price, size, side(aggressor)}], oldest first."""
    out = [{"id": int(r["trade_id"]), "ts": _ts(r["time"]), "price": float(r["price"]),
            "size": float(r["size"]), "side": aggressor_side(r["side"])} for r in rows]
    return sorted(out, key=lambda t: t["id"])


def merge(store: dict[int, dict], trades: list[dict], keep_since: float | None = None) -> dict[int, dict]:
    """Add trades to a {trade_id: trade} store (deduplicated) and drop ones older than keep_since."""
    for t in trades:
        store[t["id"]] = t
    if keep_since is not None:
        for k in [k for k, t in store.items() if t["ts"] < keep_since]:
            del store[k]
    return store


def volumes(trades, start: float, end: float | None = None) -> tuple[float, float]:
    """(aggressive buy, aggressive sell) volume in BTC for start <= ts < end."""
    b = s = 0.0
    for t in trades:
        if t["ts"] >= start and (end is None or t["ts"] < end):
            if t["side"] == "buy":
                b += t["size"]
            else:
                s += t["size"]
    return b, s


def pressure(trades, now: float, window: float = 120) -> float | None:
    """-100 (all aggressive selling) .. +100 (all aggressive buying) over the last `window` s."""
    b, s = volumes(trades, now - window, None)
    return None if b + s == 0 else 100 * (b - s) / (b + s)


def buckets(trades, start: float, end: float, width: float = 15) -> list[tuple[float, float, float]]:
    """[(bucket_start, buy, sell)] for consecutive `width`-second buckets covering [start, end)."""
    n = max(0, int((end - start) // width) + (1 if (end - start) % width else 0))
    out = [[start + i * width, 0.0, 0.0] for i in range(n)]
    for t in trades:
        if start <= t["ts"] < end:
            i = int((t["ts"] - start) // width)
            out[i][1 if t["side"] == "buy" else 2] += t["size"]
    return [tuple(x) for x in out]


def cvd(trades, start: float) -> list[tuple[float, float]]:
    """Cumulative volume delta (buy - sell, BTC) since `start`: [(ts, cvd)] in time order."""
    total, out = 0.0, []
    for t in sorted((t for t in trades if t["ts"] >= start), key=lambda t: (t["ts"], t["id"])):
        total += t["size"] if t["side"] == "buy" else -t["size"]
        out.append((t["ts"], total))
    return out


def flow_context(side: str | None, press: float | None, band: float = 20) -> str:
    """Does order flow agree with the signal side ('yes'/'no')? Context only, never changes a grade."""
    side = (side or "").lower()
    if side not in ("yes", "no") or press is None or abs(press) < band:
        return "neutral"
    return "confirms" if (press > 0) == (side == "yes") else "disagrees"
