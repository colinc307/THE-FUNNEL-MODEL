"""Backfill historical data to bootstrap modelling before live data accumulates.

  * settled KXBTC15M markets (strike, result, official settlement value)
  * 1-minute Kalshi candles per market (yes bid/ask close, last price, volume, OI)
  * 1-minute BTC-USD candles from Coinbase and Bitstamp

Limitations vs live data: 1-minute (not 5 s) market resolution, candle closes rather
than true snapshots, no order-book depth and no order flow. Backfilled rows are tagged
source='backfill' so models can be evaluated on live data separately.
"""
from __future__ import annotations

import asyncio
import logging
import time

import httpx

from . import db
from .config import Settings
from .sources.kalshi import KalshiError, KalshiPublic, parse_market

log = logging.getLogger("btc15m.backfill")


def _f(x):
    try:
        return None if x in (None, "") else float(x)
    except (TypeError, ValueError):
        return None


def candle_row(ticker: str, c: dict) -> tuple:
    """Live candles use *_dollars / *_fp keys; /historical candles use close / volume."""
    def g(k):
        d = c.get(k) or {}
        return d.get("close_dollars", d.get("close"))
    first = lambda *ks: next((c[k] for k in ks if c.get(k) not in (None, "")), None)
    return (ticker, int(c["end_period_ts"]), _f(g("yes_bid")), _f(g("yes_ask")), _f(g("price")),
            _f(first("volume_fp", "volume")), _f(first("open_interest_fp", "open_interest")))


async def list_settled_markets(k: KalshiPublic, series: str, since: float) -> list[tuple[dict, bool]]:
    """(market, is_historical) for markets that closed after `since`."""
    out: list[tuple[dict, bool]] = []
    cutoff = (await k.historical_cutoff()).get("market_settled_ts")
    for historical in (False, True):
        cursor = None
        while True:
            fn = k.historical_markets if historical else k.markets
            params = dict(series_ticker=series, limit=1000, cursor=cursor or None)
            if not historical:
                params["status"] = "settled"
            ms, cursor = await fn(**params)
            done = False
            for m in ms:
                pm = parse_market(m, source="backfill")
                if pm["close_ts"] is None or pm["close_ts"] < since:
                    done = True  # results are newest first
                    continue
                out.append((m, historical))
            log.info("  listed %d markets%s", len(out), " (historical)" if historical else "")
            if done or not cursor or not ms:
                break
        if historical is False and cutoff and since >= parse_market(
                {"ticker": "x", "close_time": cutoff})["close_ts"]:
            break  # nothing older than the cutoff is needed
    seen: set[str] = set()  # live and historical listings can overlap
    uniq = []
    for m, h in out:
        if m["ticker"] not in seen:
            seen.add(m["ticker"])
            uniq.append((m, h))
    return uniq


async def backfill_kalshi(s: Settings, days: float, conn) -> None:
    k = KalshiPublic(s.kalshi_base_url)
    since = time.time() - days * 86400
    try:
        markets = await list_settled_markets(k, s.series_ticker, since)
        for m, _ in markets:
            pm = parse_market(m, source="backfill")
            pm["updated_ts"] = time.time()
            db.upsert_market(conn, pm)
        have = {r[0] for r in conn.execute("SELECT DISTINCT ticker FROM market_candles")}
        todo = [(m, h) for m, h in markets if m["ticker"] not in have]
        log.info("markets: %d in range, %d need candles", len(markets), len(todo))
        sem = asyncio.Semaphore(2)  # shares unauthenticated limits with the live recorder
        done = 0

        async def one(m: dict, hist: bool) -> None:
            nonlocal done
            pm = parse_market(m)
            async with sem:
                try:
                    cs = await k.candlesticks(s.series_ticker, m["ticker"], int(pm["open_ts"]),
                                              int(pm["close_ts"]), 1, historical=hist)
                except KalshiError as e:
                    log.warning("  candles failed for %s: %s", m["ticker"], e)
                    return
                await asyncio.sleep(0.6)  # ~3 req/s total: stay well inside unauthenticated limits
            conn.executemany("INSERT OR REPLACE INTO market_candles VALUES (?,?,?,?,?,?,?)",
                             [candle_row(m["ticker"], c) for c in cs])
            done += 1
            if done % 100 == 0 or done == len(todo):
                log.info("  candles %d/%d", done, len(todo))

        await asyncio.gather(*(one(m, h) for m, h in todo))
    finally:
        await k.aclose()


async def backfill_spot(days: float, conn) -> None:
    end = int(time.time()) // 60 * 60
    start = end - int(days * 86400)
    async with httpx.AsyncClient(timeout=20, headers={"User-Agent": "btc15m-research/0.1"}) as c:
        # Coinbase: max 300 candles per request, rows [time, low, high, open, close, volume]
        n = 0
        t = start
        while t < end:
            t2 = min(t + 300 * 60, end)
            for attempt in range(5):
                try:
                    r = await c.get("https://api.exchange.coinbase.com/products/BTC-USD/candles",
                                    params={"granularity": 60, "start": t, "end": t2})
                    r.raise_for_status()
                    break
                except httpx.HTTPError:
                    await asyncio.sleep(1 + attempt * 2)
            else:
                log.warning("  coinbase candles failed for %d-%d", t, t2)
                t = t2
                continue
            rows = [(int(x[0]), "coinbase", x[3], x[2], x[1], x[4], x[5]) for x in r.json()]
            conn.executemany("INSERT OR REPLACE INTO spot_candles VALUES (?,?,?,?,?,?,?)", rows)
            n += len(rows)
            t = t2
            await asyncio.sleep(0.15)
        log.info("  coinbase: %d one-minute bars", n)

        # Bitstamp: up to 1000 per request
        n = 0
        t = start
        while t < end:
            for attempt in range(5):
                try:
                    r = await c.get("https://www.bitstamp.net/api/v2/ohlc/btcusd/",
                                    params={"step": 60, "limit": 1000, "start": t})
                    r.raise_for_status()
                    break
                except httpx.HTTPError:
                    await asyncio.sleep(1 + attempt * 2)
            else:
                log.warning("  bitstamp candles failed from %d", t)
                t += 1000 * 60
                continue
            bars = r.json().get("data", {}).get("ohlc", [])
            if not bars:
                break
            rows = [(int(b["timestamp"]), "bitstamp", float(b["open"]), float(b["high"]),
                     float(b["low"]), float(b["close"]), float(b["volume"])) for b in bars]
            conn.executemany("INSERT OR REPLACE INTO spot_candles VALUES (?,?,?,?,?,?,?)", rows)
            n += len(rows)
            t = max(r_[0] for r_ in rows) + 60
            await asyncio.sleep(0.15)
        log.info("  bitstamp: %d one-minute bars", n)


async def run(s: Settings, days: float, what: str) -> None:
    conn = db.connect(s.db_path)
    log.info("backfill %.1f days -> %s", days, s.db_path)
    if what in ("all", "kalshi"):
        await backfill_kalshi(s, days, conn)
    if what in ("all", "spot"):
        await backfill_spot(days, conn)
    if what in ("all", "dvol"):
        try:   # implied-vol history, so the iv features can be tested on the whole dataset
            from .sources.extras import backfill_dvol
            n = await backfill_dvol(conn, days)
            log.info("  deribit DVOL: %d one-minute values", n)
        except Exception as e:  # noqa: BLE001 - optional input
            log.warning("  ! DVOL history unavailable (%s); iv features will use live data only", e)
    conn.close()
    log.info("backfill done")
