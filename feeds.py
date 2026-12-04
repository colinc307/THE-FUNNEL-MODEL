"""Public BTC/USD spot feeds. The composite is a rough stand-in for CF Benchmarks' BRTI
(which Kalshi settles on but is not free). Coinbase, Kraken and Bitstamp are all BRTI
constituent exchanges, so their average tracks it closely but not exactly."""
from concurrent.futures import ThreadPoolExecutor

import requests

import config

FEEDS = {
    "coinbase": ("https://api.exchange.coinbase.com/products/BTC-USD/ticker",
                 lambda j: float(j["price"])),
    "kraken": ("https://api.kraken.com/0/public/Ticker?pair=XBTUSD",
               lambda j: float(next(iter(j["result"].values()))["c"][0])),
    "bitstamp": ("https://www.bitstamp.net/api/v2/ticker/btcusd/",
                 lambda j: float(j["last"])),
}


class SpotFeeds:
    def __init__(self, timeout=None):
        self.timeout = timeout or config.HTTP_TIMEOUT
        self.sessions = {name: requests.Session() for name in FEEDS}
        self.failures = {name: 0 for name in FEEDS}
        self.pool = ThreadPoolExecutor(max_workers=len(FEEDS))

    def _fetch(self, name):
        url, parse = FEEDS[name]
        try:
            r = self.sessions[name].get(url, timeout=self.timeout,
                                        headers={"User-Agent": "kalshi-btc15m-research"})
            r.raise_for_status()
            price = parse(r.json())
            self.failures[name] = 0
            return price
        except Exception:
            self.failures[name] += 1
            # Reconnect: drop the (possibly dead) keep-alive session and start fresh.
            self.sessions[name].close()
            self.sessions[name] = requests.Session()
            return None

    def snapshot(self) -> dict:
        prices = dict(zip(FEEDS, self.pool.map(self._fetch, FEEDS)))
        good = [p for p in prices.values() if p is not None]
        return {
            "spot_coinbase": prices["coinbase"],
            "spot_kraken": prices["kraken"],
            "spot_bitstamp": prices["bitstamp"],
            "spot_composite": sum(good) / len(good) if good else None,
            "feeds_ok": len(good),
        }
