"""Read-only client for Kalshi's PUBLIC market-data endpoints.

Safety: this module has no authentication and exposes only HTTP GET. It cannot place,
amend or cancel orders. Do not add credentials or write endpoints here; paper trading
is simulated locally in paper.py.
"""
from __future__ import annotations

import asyncio
import json
import random
from datetime import datetime
from typing import Any

import httpx


class KalshiError(RuntimeError):
    pass


def parse_ts(s: str | None) -> float | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _f(x: Any) -> float | None:
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class KalshiPublic:
    def __init__(self, base_url: str, timeout: float = 10.0, max_retries: int = 4):
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self._client = httpx.AsyncClient(
            timeout=timeout,
            headers={"Accept": "application/json", "User-Agent": "btc15m-research/0.1"},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _get(self, path: str, params: dict | None = None) -> dict:
        url = f"{self.base_url}{path}"
        delay = 0.5
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                r = await self._client.get(url, params=params)
                if r.status_code == 429 or r.status_code >= 500:
                    raise KalshiError(f"HTTP {r.status_code} on {path}")
                if r.status_code >= 400:
                    # 4xx other than 429 will not get better by retrying
                    raise KalshiError(f"HTTP {r.status_code} on {path}: {r.text[:200]}")
                return r.json()
            except (httpx.TransportError, KalshiError, json.JSONDecodeError) as e:
                last_exc = e
                if isinstance(e, KalshiError) and "HTTP 4" in str(e) and "HTTP 429" not in str(e):
                    raise
                if attempt == self.max_retries:
                    break
                await asyncio.sleep(delay + random.random() * delay)
                delay = min(delay * 2, 8.0)
        raise KalshiError(f"GET {path} failed after retries: {last_exc!r}")

    # ---- endpoints -----------------------------------------------------------------
    async def series(self, series_ticker: str) -> dict:
        return (await self._get(f"/series/{series_ticker}"))["series"]

    async def markets(self, **params) -> tuple[list[dict], str]:
        d = await self._get("/markets", params={k: v for k, v in params.items() if v is not None})
        return d.get("markets", []), d.get("cursor", "")

    async def market(self, ticker: str) -> dict:
        return (await self._get(f"/markets/{ticker}"))["market"]

    async def orderbook(self, ticker: str, depth: int | None = None) -> dict:
        params = {"depth": depth} if depth else None
        return (await self._get(f"/markets/{ticker}/orderbook", params=params)).get("orderbook_fp", {})

    async def trades(self, ticker: str, min_ts: int | None = None, limit: int = 200) -> dict:
        """Public trade prints (price, size, taker side) on one market."""
        return await self._get("/markets/trades", params={k: v for k, v in
                                                          {"ticker": ticker, "min_ts": min_ts, "limit": limit}.items()
                                                          if v is not None})

    async def historical_markets(self, **params) -> tuple[list[dict], str]:
        """Markets settled before the historical cutoff (see /historical/cutoff)."""
        d = await self._get("/historical/markets", params={k: v for k, v in params.items() if v is not None})
        return d.get("markets", []), d.get("cursor", "")

    async def historical_cutoff(self) -> dict:
        return await self._get("/historical/cutoff")

    async def candlesticks(self, series: str, ticker: str, start_ts: int, end_ts: int,
                           period_minutes: int = 1, historical: bool = False) -> list[dict]:
        path = (f"/historical/markets/{ticker}/candlesticks" if historical
                else f"/series/{series}/markets/{ticker}/candlesticks")
        d = await self._get(path, params={"start_ts": start_ts, "end_ts": end_ts,
                                          "period_interval": period_minutes})
        return d.get("candlesticks", [])


# ---- parsing helpers (pure functions, unit tested) -------------------------------------

def parse_market(m: dict, source: str = "live") -> dict:
    """Normalise a Kalshi market object into our `markets` row shape."""
    result = m.get("result") or None
    return {
        "ticker": m["ticker"],
        "event_ticker": m.get("event_ticker"),
        "open_ts": parse_ts(m.get("open_time")),
        "close_ts": parse_ts(m.get("close_time")),
        "floor_strike": _f(m.get("floor_strike")),
        "strike_type": m.get("strike_type"),
        "status": m.get("status"),
        "result": result if result in ("yes", "no") else None,
        "expiration_value": _f(m.get("expiration_value")),
        "settlement_ts": parse_ts(m.get("settlement_ts")),
        "source": source,
        # convenience fields (not all stored in `markets`)
        "last_price": _f(m.get("last_price_dollars")),
        "volume": _f(m.get("volume_fp")),
        "open_interest": _f(m.get("open_interest_fp")),
        "yes_bid": _f(m.get("yes_bid_dollars")),
        "yes_ask": _f(m.get("yes_ask_dollars")),
    }


def parse_orderbook(ob: dict, levels: int = 10) -> dict:
    """Best bid/ask for both sides from a bids-only binary book.

    Kalshi returns YES bids and NO bids only. A NO bid at p is a YES offer at 1-p, so:
      yes_ask = 1 - best_no_bid,  no_ask = 1 - best_yes_bid.
    """
    def side(key: str) -> list[tuple[float, float]]:
        lv = [(float(p), float(s)) for p, s in (ob.get(key) or []) if float(s) > 0]
        lv.sort(key=lambda x: x[0], reverse=True)  # best (highest) bid first
        return lv

    yes, no = side("yes_dollars"), side("no_dollars")
    yb = yes[0] if yes else (None, None)
    nb = no[0] if no else (None, None)
    r4 = lambda x: None if x is None else round(x, 4)
    return {
        "yes_bid": yb[0],
        "yes_bid_size": yb[1],
        "no_bid": nb[0],
        "no_bid_size": nb[1],
        "yes_ask": r4(1 - nb[0]) if nb[0] is not None else None,
        "no_ask": r4(1 - yb[0]) if yb[0] is not None else None,
        "book_json": json.dumps({"yes": yes[:levels], "no": no[:levels]}, separators=(",", ":")),
    }


def pick_active(markets: list[dict], now: float) -> dict | None:
    """The market whose [open, close) window contains `now` (earliest close if several)."""
    live = [m for m in markets
            if (o := parse_ts(m.get("open_time"))) is not None
            and (c := parse_ts(m.get("close_time"))) is not None
            and o <= now < c]
    return min(live, key=lambda m: m["close_time"]) if live else None
