"""Read-only Kalshi public market-data client. There is deliberately NO order code here."""
import time
from datetime import datetime

import requests

import config


def _ts(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class KalshiClient:
    def __init__(self, base_url=None, timeout=None):
        self.base = (base_url or config.KALSHI_BASE_URL).rstrip("/")
        self.timeout = timeout or config.HTTP_TIMEOUT
        self.session = requests.Session()
        self.backoff = 0.0

    def _get(self, path, params=None):
        if self.backoff:
            time.sleep(self.backoff)
        try:
            r = self.session.get(self.base + path, params=params, timeout=self.timeout)
        except requests.RequestException:
            self.session = requests.Session()  # reconnect
            raise
        if r.status_code == 429:
            self.backoff = min(max(self.backoff * 2, 1.0), 30.0)
            raise RuntimeError("Kalshi rate limited (429); backing off")
        r.raise_for_status()
        self.backoff = 0.0
        return r.json()

    @staticmethod
    def parse_market(m: dict) -> dict:
        return {
            "ticker": m.get("ticker"),
            "close_ts": _ts(m["close_time"]) if m.get("close_time") else None,
            "floor_strike": _f(m.get("floor_strike")),
            "yes_bid": _f(m.get("yes_bid_dollars")),
            "yes_ask": _f(m.get("yes_ask_dollars")),
            "no_bid": _f(m.get("no_bid_dollars")),
            "no_ask": _f(m.get("no_ask_dollars")),
            "volume": _f(m.get("volume_fp")),
            "open_interest": _f(m.get("open_interest_fp")),
            "status": m.get("status"),
            "result": (m.get("result") or "").lower(),
            "expiration_value": _f(m.get("expiration_value")),
        }

    def active_market(self, series=None):
        """The open window that closes soonest (the 'current' 15-min window)."""
        data = self._get("/markets", {"series_ticker": series or config.KALSHI_SERIES,
                                      "status": "open", "limit": 100})
        now = time.time()
        markets = [self.parse_market(m) for m in data.get("markets", [])]
        markets = [m for m in markets if m["close_ts"] and m["close_ts"] > now]
        return min(markets, key=lambda m: m["close_ts"]) if markets else None

    def market(self, ticker):
        return self.parse_market(self._get(f"/markets/{ticker}")["market"])
