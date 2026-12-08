"""Public BTC-USD spot feeds: Coinbase, Kraken, Bitstamp.

Each feed keeps the latest top-of-book quote and accumulates taker buy/sell volume.
A websocket loop reconnects with exponential backoff; while the websocket is quiet a
REST poller keeps the quote fresh (no trade flow from REST). `FeedManager.sample()`
is called once per second to produce rows for `spot_ticks` and the composite.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import statistics
import time
from dataclasses import dataclass
from typing import Callable

import httpx
import websockets

log = logging.getLogger("btc15m.feeds")

EventCB = Callable[[str, str, str], None]  # (source, event, detail)


@dataclass
class QuoteState:
    bid: float | None = None
    ask: float | None = None
    last: float | None = None
    bid_size: float | None = None
    ask_size: float | None = None
    bid_depth: float | None = None
    ask_depth: float | None = None
    quote_ts: float = 0.0          # local time the quote was last updated
    via: str = "ws"
    buy_vol: float = 0.0
    sell_vol: float = 0.0
    n_trades: int = 0

    @property
    def mid(self) -> float | None:
        if self.bid is None or self.ask is None or self.ask < self.bid:
            return None
        return (self.bid + self.ask) / 2


def depth_within(levels: list, mid: float, bps: float = 10.0) -> float:
    """Sum of size for [price, size] levels within `bps` of mid."""
    lim = mid * bps / 1e4
    tot = 0.0
    for p, s in levels:
        p = float(p)
        if abs(p - mid) > lim:
            break
        tot += float(s)
    return tot


class Feed:
    name = "base"
    ws_url = ""
    rest_url = ""

    def __init__(self, stale_after: float = 10.0, rest_after: float = 3.0,
                 backoff_min: float = 1.0, backoff_max: float = 60.0,
                 on_event: EventCB | None = None):
        self.q = QuoteState()
        self.stale_after = stale_after
        self.rest_after = rest_after
        self.backoff_min = backoff_min
        self.backoff_max = backoff_max
        self.on_event = on_event or (lambda *a: None)
        self.last_ws_msg = 0.0
        self.last_rest_ok = 0.0
        self.ws_connected = False
        self._healthy_reported: bool | None = None
        self._in_fallback = False
        self.trades: list[tuple] = []     # (ts, price, size, side) since the last take_trades()

    # -- to override ---------------------------------------------------------------
    def subscribe_msgs(self) -> list[dict]:
        raise NotImplementedError

    def handle(self, msg: dict, now: float) -> None:
        raise NotImplementedError

    def parse_rest(self, d: dict) -> tuple[float, float, float | None]:
        raise NotImplementedError

    # -- health ----------------------------------------------------------------------
    def healthy(self, now: float) -> bool:
        fresh = max(self.last_ws_msg, self.last_rest_ok)
        return (now - fresh) <= self.stale_after and self.q.mid is not None

    def check_health_transition(self, now: float) -> None:
        h = self.healthy(now)
        if self._healthy_reported is None:  # stay silent until the feed is first healthy
            if h:
                self._healthy_reported = True
            return
        if h != self._healthy_reported:
            self.on_event(self.name, "up" if h else "down",
                          "" if h else f"no data for {now - max(self.last_ws_msg, self.last_rest_ok):.0f}s")
        self._healthy_reported = h

    # -- loops -----------------------------------------------------------------------
    async def run_ws(self) -> None:
        backoff = self.backoff_min
        while True:
            try:
                async with websockets.connect(self.ws_url, open_timeout=10, ping_interval=20,
                                              ping_timeout=20, max_size=2 ** 23) as ws:
                    for m in self.subscribe_msgs():
                        await ws.send(json.dumps(m))
                    self.ws_connected = True
                    self.on_event(self.name, "connected", self.ws_url)
                    backoff = self.backoff_min
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=self.stale_after * 3)
                        now = time.time()
                        self.last_ws_msg = now
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if self.handle(msg, now) == "reconnect":
                            raise ConnectionError("server requested reconnect")
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - any failure => reconnect
                if self.ws_connected:
                    self.on_event(self.name, "disconnected", f"{type(e).__name__}: {e}"[:200])
                else:
                    self.on_event(self.name, "error", f"connect failed: {type(e).__name__}: {e}"[:200])
                self.ws_connected = False
                await asyncio.sleep(backoff * (0.5 + random.random()))
                backoff = min(backoff * 2, self.backoff_max)

    async def run_rest_fallback(self, client: httpx.AsyncClient) -> None:
        while True:
            await asyncio.sleep(1.0)
            now = time.time()
            if now - self.last_ws_msg <= self.rest_after:
                if self._in_fallback:
                    self._in_fallback = False
                continue
            try:
                r = await client.get(self.rest_url, timeout=5)
                r.raise_for_status()
                bid, ask, last = self.parse_rest(r.json())
                t = time.time()
                self.q.bid, self.q.ask = bid, ask
                if last is not None:
                    self.q.last = last
                self.q.bid_size = self.q.ask_size = None
                self.q.bid_depth = self.q.ask_depth = None
                self.q.quote_ts = t
                self.q.via = "rest"
                self.last_rest_ok = t
                if not self._in_fallback:
                    self._in_fallback = True
                    self.on_event(self.name, "rest_fallback", "websocket quiet; polling REST")
            except Exception as e:  # noqa: BLE001
                log.debug("%s REST fallback failed: %r", self.name, e)

    def take_sample(self, now: float) -> dict:
        q = self.q
        row = {
            "source": self.name, "bid": q.bid, "ask": q.ask, "last": q.last,
            "bid_size": q.bid_size, "ask_size": q.ask_size,
            "bid_depth": q.bid_depth, "ask_depth": q.ask_depth,
            "buy_vol": round(q.buy_vol, 8), "sell_vol": round(q.sell_vol, 8), "n_trades": q.n_trades,
            "quote_age": round(now - q.quote_ts, 3) if q.quote_ts else None,
            "via": q.via,
        }
        q.buy_vol = q.sell_vol = 0.0
        q.n_trades = 0
        return row

    def _set_quote(self, now: float, bid=None, ask=None, bid_size=None, ask_size=None) -> None:
        q = self.q
        nb = float(bid) if bid is not None else q.bid
        na = float(ask) if ask is not None else q.ask
        if nb is not None and na is not None and nb >= na:
            return  # momentarily crossed/locked book during fast updates: keep the last valid quote
        if bid is not None:
            q.bid = float(bid)
        if ask is not None:
            q.ask = float(ask)
        if bid_size is not None:
            q.bid_size = float(bid_size)
        if ask_size is not None:
            q.ask_size = float(ask_size)
        q.quote_ts = now
        q.via = "ws"

    def _add_trade(self, taker_side: str, size: float, price: float) -> None:
        q = self.q
        if taker_side == "buy":
            q.buy_vol += size
        else:
            q.sell_vol += size
        q.n_trades += 1
        q.last = price
        if len(self.trades) < 5000:          # bounded even if nobody drains it
            self.trades.append((time.time(), price, size, taker_side))


class Coinbase(Feed):
    name = "coinbase"
    ws_url = "wss://ws-feed.exchange.coinbase.com"
    rest_url = "https://api.exchange.coinbase.com/products/BTC-USD/ticker"

    def subscribe_msgs(self):
        # ticker => best bid/ask; matches => every trade; heartbeat => liveness when quiet
        return [{"type": "subscribe", "product_ids": ["BTC-USD"],
                 "channels": ["ticker", "matches", "heartbeat"]}]

    def handle(self, msg, now):
        t = msg.get("type")
        if t == "ticker":
            self._set_quote(now, msg.get("best_bid"), msg.get("best_ask"),
                            msg.get("best_bid_size"), msg.get("best_ask_size"))
        elif t in ("match", "last_match"):
            if t == "match":
                # Coinbase `side` is the MAKER side; taker is the opposite.
                taker = "buy" if msg.get("side") == "sell" else "sell"
                self._add_trade(taker, float(msg["size"]), float(msg["price"]))
        elif t == "error":
            log.warning("coinbase error: %s", msg)

    def parse_rest(self, d):
        return float(d["bid"]), float(d["ask"]), float(d["price"])


class Kraken(Feed):
    name = "kraken"
    ws_url = "wss://ws.kraken.com/v2"
    rest_url = "https://api.kraken.com/0/public/Ticker?pair=XBTUSD"

    def subscribe_msgs(self):
        return [
            {"method": "subscribe", "params": {"channel": "ticker", "symbol": ["BTC/USD"],
                                               "event_trigger": "bbo"}},
            {"method": "subscribe", "params": {"channel": "trade", "symbol": ["BTC/USD"]}},
        ]

    def handle(self, msg, now):
        ch = msg.get("channel")
        if ch == "ticker":
            for d in msg.get("data", []):
                self._set_quote(now, d.get("bid"), d.get("ask"), d.get("bid_qty"), d.get("ask_qty"))
                if d.get("last") is not None and self.q.last is None:
                    self.q.last = float(d["last"])
        elif ch == "trade" and msg.get("type") == "update":
            for d in msg.get("data", []):  # `side` is the taker side
                self._add_trade(d["side"], float(d["qty"]), float(d["price"]))

    def parse_rest(self, d):
        t = next(iter(d["result"].values()))
        return float(t["b"][0]), float(t["a"][0]), float(t["c"][0])


class Bitstamp(Feed):
    name = "bitstamp"
    ws_url = "wss://ws.bitstamp.net"
    rest_url = "https://www.bitstamp.net/api/v2/ticker/btcusd/"

    def subscribe_msgs(self):
        return [{"event": "bts:subscribe", "data": {"channel": "order_book_btcusd"}},
                {"event": "bts:subscribe", "data": {"channel": "live_trades_btcusd"}},
                {"event": "bts:heartbeat"}]

    def handle(self, msg, now):
        ev = msg.get("event")
        if ev == "bts:request_reconnect":
            return "reconnect"
        ch = msg.get("channel", "")
        d = msg.get("data") or {}
        if ev == "data" and ch.startswith("order_book") and d.get("bids") and d.get("asks"):
            bids, asks = d["bids"], d["asks"]
            self._set_quote(now, bids[0][0], asks[0][0], bids[0][1], asks[0][1])
            mid = self.q.mid
            if mid:
                self.q.bid_depth = depth_within(bids, mid)
                self.q.ask_depth = depth_within(asks, mid)
        elif ev == "trade" and ch.startswith("live_trades"):
            # type 0 = buy (taker bought), 1 = sell
            self._add_trade("buy" if d.get("type") == 0 else "sell", float(d["amount"]), float(d["price"]))
        return None

    def parse_rest(self, d):
        return float(d["bid"]), float(d["ask"]), float(d["last"])


FEEDS = {"coinbase": Coinbase, "kraken": Kraken, "bitstamp": Bitstamp}


# ---------------------------------------------------------------- perpetual futures
# Perps trade several times spot volume and usually move first. They are recorded in their own
# table and used only as model inputs; they never enter the spot composite / settlement proxy.

class PerpFeed(Feed):
    funding_url = ""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.funding = self.open_interest = self.mark = self.oracle = None

    def _book(self, now, bids, asks):
        """bids/asks: [[price, size_btc], ...] best first."""
        if not bids or not asks:
            return
        self._set_quote(now, bids[0][0], asks[0][0], bids[0][1], asks[0][1])
        mid = self.q.mid
        if mid:
            self.q.bid_depth = depth_within(bids, mid)
            self.q.ask_depth = depth_within(asks, mid)

    async def poll_funding(self, client: httpx.AsyncClient) -> None:   # overridden where available
        return

    def take_sample(self, now: float) -> dict:
        row = super().take_sample(now)
        row.update(mid=self.q.mid, funding=self.funding, open_interest=self.open_interest,
                   mark=self.mark, oracle=self.oracle)
        return row


class Hyperliquid(PerpFeed):
    """Hyperliquid BTC perp (USDC-margined). Public API, reachable from the US."""
    name = "hyperliquid"
    ws_url = "wss://api.hyperliquid.xyz/ws"
    rest_url = "https://api.hyperliquid.xyz/info"

    def subscribe_msgs(self):
        return [{"method": "subscribe", "subscription": {"type": "l2Book", "coin": "BTC"}},
                {"method": "subscribe", "subscription": {"type": "trades", "coin": "BTC"}}]

    @staticmethod
    def _levels(lv):
        return [[float(x["px"]), float(x["sz"])] for x in lv]

    def handle(self, msg, now):
        ch, d = msg.get("channel"), msg.get("data")
        if ch == "l2Book" and isinstance(d, dict) and len(d.get("levels") or []) == 2:
            self._book(now, self._levels(d["levels"][0]), self._levels(d["levels"][1]))
        elif ch == "trades" and isinstance(d, list):
            for t in d:   # side "B" = the aggressor bought, "A" = sold
                self._add_trade("buy" if t.get("side") == "B" else "sell", float(t["sz"]), float(t["px"]))

    async def run_rest_fallback(self, client: httpx.AsyncClient) -> None:
        while True:
            await asyncio.sleep(1.0)
            now = time.time()
            if now - self.last_ws_msg <= self.rest_after:
                self._in_fallback = False
                continue
            try:
                r = await client.post(self.rest_url, json={"type": "l2Book", "coin": "BTC"}, timeout=5)
                r.raise_for_status()
                lv = r.json()["levels"]
                self._book(time.time(), self._levels(lv[0]), self._levels(lv[1]))
                self.q.via = "rest"
                self.last_rest_ok = time.time()
                if not self._in_fallback:
                    self._in_fallback = True
                    self.on_event(self.name, "rest_fallback", "websocket quiet; polling REST")
            except Exception as e:  # noqa: BLE001
                log.debug("%s REST fallback failed: %r", self.name, e)

    async def poll_funding(self, client: httpx.AsyncClient) -> None:
        while True:
            try:
                r = await client.post(self.rest_url, json={"type": "metaAndAssetCtxs"}, timeout=10)
                r.raise_for_status()
                meta, ctxs = r.json()
                i = next(i for i, u in enumerate(meta["universe"]) if u["name"] == "BTC")
                c = ctxs[i]
                self.funding = float(c["funding"])
                self.open_interest = float(c["openInterest"])
                self.mark = float(c["markPx"])
                self.oracle = float(c["oraclePx"])
            except Exception as e:  # noqa: BLE001
                log.debug("hyperliquid funding failed: %r", e)
            await asyncio.sleep(30)


class OKXPerp(PerpFeed):
    """OKX BTC-USDT perpetual swap (1 contract = 0.01 BTC). Optional second perp venue."""
    name = "okx"
    ws_url = "wss://ws.okx.com:8443/ws/v5/public"
    rest_url = "https://www.okx.com/api/v5/market/ticker?instId=BTC-USDT-SWAP"
    CT = 0.01

    def subscribe_msgs(self):
        return [{"op": "subscribe", "args": [{"channel": "books5", "instId": "BTC-USDT-SWAP"},
                                             {"channel": "trades", "instId": "BTC-USDT-SWAP"}]}]

    def handle(self, msg, now):
        ch = (msg.get("arg") or {}).get("channel")
        for d in msg.get("data") or []:
            if ch == "books5":
                lv = lambda side: [[float(x[0]), float(x[1]) * self.CT] for x in d.get(side) or []]
                self._book(now, lv("bids"), lv("asks"))
            elif ch == "trades":   # `side` is the taker side
                self._add_trade(d["side"], float(d["sz"]) * self.CT, float(d["px"]))

    def parse_rest(self, d):
        t = d["data"][0]
        return float(t["bidPx"]), float(t["askPx"]), float(t["last"])


PERP_FEEDS = {"hyperliquid": Hyperliquid, "okx": OKXPerp}


def composite(mids: dict[str, float]) -> dict | None:
    if not mids:
        return None
    vals = list(mids.values())
    return {
        "mean_mid": round(statistics.fmean(vals), 4),
        "median_mid": round(statistics.median(vals), 4),
        "n_feeds": len(vals),
        "sources": ",".join(sorted(mids)),
    }


class FeedManager:
    def __init__(self, names, stale_after=10.0, rest_after=3.0, backoff_min=1.0, backoff_max=60.0,
                 on_event: EventCB | None = None, registry: dict | None = None):
        reg = registry or FEEDS
        self.feeds: list[Feed] = [
            reg[n](stale_after, rest_after, backoff_min, backoff_max, on_event) for n in names if n in reg
        ]
        self._tasks: list[asyncio.Task] = []
        self._client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        self._client = httpx.AsyncClient(headers={"User-Agent": "btc15m-research/0.1"})
        for f in self.feeds:
            self._tasks.append(asyncio.create_task(f.run_ws(), name=f"{f.name}-ws"))
            self._tasks.append(asyncio.create_task(f.run_rest_fallback(self._client), name=f"{f.name}-rest"))
            if isinstance(f, PerpFeed):
                self._tasks.append(asyncio.create_task(f.poll_funding(self._client), name=f"{f.name}-funding"))

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._client:
            await self._client.aclose()

    def sample(self, now: float) -> tuple[list[dict], dict | None]:
        """Rows for every feed with a quote, plus composite over HEALTHY feeds only."""
        rows, mids = [], {}
        for f in self.feeds:
            f.check_health_transition(now)
            if f.q.mid is None:
                continue
            row = f.take_sample(now)
            rows.append(row)
            if f.healthy(now):
                mids[f.name] = f.q.mid
        return rows, composite(mids)

    def take_trades(self) -> list[tuple]:
        """Individual taker trades since the last call: (ts, source, price, size, side)."""
        out = []
        for f in self.feeds:
            out += [(ts, f.name, p, sz, side) for ts, p, sz, side in f.trades]
            f.trades = []
        return out

    @property
    def n_total(self) -> int:
        return len(self.feeds)
