"""Optional READ-ONLY Kalshi websocket: live order book for the active market.

Kalshi's websocket needs an API key even for public market data. With BTC15M_KALSHI_KEY_ID and
BTC15M_KALSHI_KEY_PATH set (in .env, never committed), the recorder keeps a local copy of the
active market's book from `orderbook_snapshot` + `orderbook_delta` messages and snapshots it
every second instead of polling REST every 2 s.

Safety: this module only ever sends `subscribe` / `update_subscription` commands for the
market-data channels listed in ALLOWED_CHANNELS. It has no code path that can place, amend or
cancel an order, and it refuses any other command.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import time
from pathlib import Path

log = logging.getLogger("btc15m.kalshi_ws")

ALLOWED_CHANNELS = {"orderbook_delta", "ticker", "trade"}
WS_PATH = "/trade-api/ws/v2"


def sign_headers(key_id: str, key_pem: bytes, ts_ms: int | None = None) -> dict:
    """KALSHI-ACCESS-* handshake headers: sign `timestamp + "GET" + path` with the account key
    (RSA-PSS SHA-256, or Ed25519 for Ed25519 keys)."""
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa
    ts = str(ts_ms if ts_ms is not None else int(time.time() * 1000))
    msg = (ts + "GET" + WS_PATH).encode()
    key = serialization.load_pem_private_key(key_pem, password=None)
    if isinstance(key, rsa.RSAPrivateKey):
        sig = key.sign(msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                                        salt_length=padding.PSS.DIGEST_LENGTH), hashes.SHA256())
    elif isinstance(key, ed25519.Ed25519PrivateKey):
        sig = key.sign(msg)
    else:
        raise ValueError("unsupported key type (need RSA or Ed25519)")
    return {"KALSHI-ACCESS-KEY": key_id, "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            "KALSHI-ACCESS-TIMESTAMP": ts}


class LocalBook:
    """YES bids and NO bids (price -> size), the same shape Kalshi's REST orderbook returns."""

    def __init__(self):
        self.yes: dict[float, float] = {}
        self.no: dict[float, float] = {}
        self.ts = 0.0

    def snapshot(self, msg: dict, now: float) -> None:
        conv = lambda lv: {round(float(p), 4): float(s) for p, s in (lv or []) if float(s) > 0}
        self.yes = conv(msg.get("yes_dollars_fp") or msg.get("yes_dollars"))
        self.no = conv(msg.get("no_dollars_fp") or msg.get("no_dollars"))
        self.ts = now

    def delta(self, msg: dict, now: float) -> None:
        side = self.yes if msg.get("side") == "yes" else self.no
        p = round(float(msg["price_dollars"]), 4)
        v = side.get(p, 0.0) + float(msg.get("delta_fp", msg.get("delta", 0)))
        if v > 1e-9:
            side[p] = v
        else:
            side.pop(p, None)
        self.ts = now

    def as_rest(self) -> dict:
        """{"yes_dollars": [[p, s], ...], "no_dollars": [...]}: input for parse_orderbook()."""
        f = lambda d: [[str(p), str(s)] for p, s in sorted(d.items())]
        return {"yes_dollars": f(self.yes), "no_dollars": f(self.no)}


class KalshiStream:
    def __init__(self, url: str, key_id: str, key_path: str):
        self.url, self.key_id = url, key_id
        self.key_pem = Path(key_path).expanduser().read_bytes()
        self.books: dict[str, LocalBook] = {}
        self.ticker: str | None = None
        self.connected = False
        self._ws = None
        self._id = 0
        self._sid: int | None = None
        self._want: asyncio.Queue = asyncio.Queue()

    def book(self, ticker: str, max_age: float = 3.0) -> dict | None:
        b = self.books.get(ticker)
        return b.as_rest() if b and self.connected and time.time() - b.ts <= max_age else None

    def follow(self, ticker: str) -> None:
        if ticker != self.ticker:
            self.ticker = ticker
            self._want.put_nowait(ticker)

    async def _send(self, cmd: str, params: dict) -> None:
        assert cmd in ("subscribe", "update_subscription"), "read-only stream"
        assert set(params.get("channels", [])) <= ALLOWED_CHANNELS, "market-data channels only"
        self._id += 1
        await self._ws.send(json.dumps({"id": self._id, "cmd": cmd, "params": params}))

    async def _subscribe(self, ticker: str) -> None:
        self.books = {ticker: LocalBook()}
        await self._send("subscribe", {"channels": ["orderbook_delta"], "market_tickers": [ticker]})

    async def run(self) -> None:
        import websockets
        backoff = 1.0
        while True:
            try:
                hk = "additional_headers" if int(websockets.__version__.split(".")[0]) >= 13 else "extra_headers"
                async with websockets.connect(self.url, **{hk: sign_headers(self.key_id, self.key_pem)},
                                              open_timeout=10, ping_interval=20, max_size=2 ** 22) as ws:
                    self._ws, self.connected, backoff = ws, True, 1.0
                    log.info("  + kalshi websocket connected (read-only book)")
                    if self.ticker:
                        await self._subscribe(self.ticker)
                    while True:
                        recv = asyncio.create_task(ws.recv())
                        want = asyncio.create_task(self._want.get())
                        done, pend = await asyncio.wait({recv, want}, timeout=30, return_when=asyncio.FIRST_COMPLETED)
                        for t in pend:
                            t.cancel()
                        if not done:
                            raise TimeoutError("websocket quiet for 30 s")
                        if want in done:   # a new window opened: resubscribe on the same connection
                            await self._subscribe(want.result())
                        if recv in done:
                            self._handle(json.loads(recv.result()), time.time())
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - reconnect on anything; REST keeps recording meanwhile
                if self.connected:
                    log.warning("  ! kalshi websocket dropped (%s); REST polling meanwhile", type(e).__name__)
                else:
                    log.warning("  ! kalshi websocket connect failed: %s", str(e)[:160])
                self.connected = False
                await asyncio.sleep(backoff * (0.5 + random.random()))
                backoff = min(backoff * 2, 60)

    def _handle(self, m: dict, now: float) -> None:
        t, msg = m.get("type"), m.get("msg") or {}
        b = self.books.get(msg.get("market_ticker"))
        if b is None:
            return
        if t == "orderbook_snapshot":
            b.snapshot(msg, now)
        elif t == "orderbook_delta":
            b.delta(msg, now)
        elif t == "error":
            log.warning("kalshi websocket error: %s", msg)
