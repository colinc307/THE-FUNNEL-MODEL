"""Extra public, read-only inputs polled by the recorder:

  * Deribit DVOL      BTC implied-volatility index (annualised %), one value per minute
  * Polymarket        15-minute BTC Up/Down price for the same window (a second crowd)
  * Kalshi trades     public trades on the active market (maker-fill simulation, lag study)

Each poller swallows its own errors: a missing extra must never stop data recording.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime

import httpx

log = logging.getLogger("btc15m.extras")

DERIBIT = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"


# ---------------------------------------------------------------- Deribit DVOL

def parse_dvol(d: dict) -> list[tuple[int, float]]:
    """[(minute_ts_seconds, close)] from a get_volatility_index_data response."""
    out = []
    for row in (d.get("result") or {}).get("data") or []:
        ts_ms, close = row[0], row[4]
        out.append((int(ts_ms // 1000) // 60 * 60, float(close)))
    return out


async def fetch_dvol(client: httpx.AsyncClient, start: float, end: float, resolution: str = "60") -> list:
    r = await client.get(DERIBIT, params={"currency": "BTC", "start_timestamp": int(start * 1000),
                                          "end_timestamp": int(end * 1000), "resolution": resolution},
                         timeout=15)
    r.raise_for_status()
    return parse_dvol(r.json())


async def backfill_dvol(conn, days: float, client: httpx.AsyncClient | None = None) -> int:
    """Minute DVOL history (pages of ~16 h; Deribit returns at most ~1000 points per call)."""
    own = client is None
    client = client or httpx.AsyncClient(headers={"User-Agent": "btc15m-research/0.1"})
    n, end = 0, time.time()
    start_all = end - days * 86400
    try:
        while end > start_all:
            start = max(start_all, end - 990 * 60)
            rows = await fetch_dvol(client, start, end)
            if rows:
                conn.executemany("INSERT OR REPLACE INTO dvol (ts, value) VALUES (?,?)", rows)
                n += len(rows)
            end = start - 60
    finally:
        if own:
            await client.aclose()
    return n


# ---------------------------------------------------------------- Polymarket

def poly_slug(window_start: int) -> str:
    """Polymarket names each 15-minute BTC window by its start time (unix seconds)."""
    return f"btc-updown-15m-{int(window_start) // 900 * 900}"


def up_token(event: dict) -> str | None:
    """CLOB token id of the 'Up' outcome from a Gamma event."""
    for m in event.get("markets") or []:
        outs = m.get("outcomes")
        toks = m.get("clobTokenIds")
        outs = json.loads(outs) if isinstance(outs, str) else outs
        toks = json.loads(toks) if isinstance(toks, str) else toks
        if outs and toks and len(outs) == len(toks):
            for o, t in zip(outs, toks):
                if str(o).lower() in ("up", "yes"):
                    return str(t)
    return None


class PolyPoller:
    def __init__(self):
        self.tokens: dict[int, str | None] = {}

    async def quote(self, client: httpx.AsyncClient, window_start: int) -> dict | None:
        ws = int(window_start) // 900 * 900
        if ws not in self.tokens:
            r = await client.get(f"{GAMMA}/events/slug/{poly_slug(ws)}", timeout=10)
            self.tokens = {k: v for k, v in self.tokens.items() if k >= ws - 3600}
            self.tokens[ws] = up_token(r.json()) if r.status_code == 200 else None
        tok = self.tokens.get(ws)
        if not tok:
            return None
        r = await client.get(f"{CLOB}/book", params={"token_id": tok}, timeout=10)
        r.raise_for_status()
        b = r.json()
        bid = max((float(x["price"]) for x in b.get("bids") or []), default=None)
        ask = min((float(x["price"]) for x in b.get("asks") or []), default=None)
        if bid is None or ask is None or ask < bid:
            return None
        return {"ts": time.time(), "slug": poly_slug(ws), "window_start": ws,
                "p_up": round((bid + ask) / 2, 4), "bid": bid, "ask": ask}


# ---------------------------------------------------------------- Kalshi public trades

def _iso(s: str | None) -> float | None:
    return None if not s else datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def parse_kalshi_trades(d: dict) -> list[tuple]:
    """(trade_id, ts, ticker, yes_price, count, taker_side) from GET /markets/trades."""
    out = []
    for t in d.get("trades") or []:
        yp = t.get("yes_price_dollars")
        yp = float(yp) if yp not in (None, "") else (float(t["yes_price"]) / 100 if t.get("yes_price") is not None else None)
        cnt = t.get("count_fp", t.get("count"))
        out.append((str(t.get("trade_id")), _iso(t.get("created_time")), t.get("ticker"), yp,
                    float(cnt) if cnt not in (None, "") else None, t.get("taker_side")))
    return out
