"""Phase 1 recorder: Kalshi KXBTC15M snapshots + 3 exchange spot feeds into SQLite.

  * every 1 s : one spot row per exchange + composite (mean & median of healthy mids)
  * every 5 s : active market snapshot (orderbook quotes, strike, volume, time left)
  * after close: poll Kalshi for the official result and compare with our proxy of the
                 settlement average (60 s mean of the composite before close)

Read-only. Nothing here can place an order.
"""
from __future__ import annotations

import asyncio
import logging
import signal
import time
from datetime import datetime, timezone

from . import db
from .config import Settings
from .sources.exchanges import PERP_FEEDS, FeedManager
from .sources.kalshi import KalshiError, KalshiPublic, parse_market, parse_orderbook, pick_active

log = logging.getLogger("btc15m")


def hms(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%H:%M:%S")


def fmt_left(s: float) -> str:
    s = max(0, int(s))
    return f"{s // 60:02d}:{s % 60:02d}"


def money(x: float | None) -> str:
    return "     n/a" if x is None else f"{x:,.2f}"


def px(x: float | None) -> str:
    return " -- " if x is None else f"{x:.3f}".rstrip("0").rstrip(".") if x < 0.1 or x > 0.9 else f"{x:.2f}"


async def sleep_until_multiple(period: float, offset: float = 0.0) -> float:
    """Sleep until the next wall-clock multiple of `period` (+offset); return that time."""
    now = time.time()
    target = (int((now - offset) / period) + 1) * period + offset
    await asyncio.sleep(max(0.0, target - now))
    return target


class Recorder:
    def __init__(self, settings: Settings):
        self.s = settings
        self.conn = db.connect(settings.db_path)
        self.kalshi = KalshiPublic(settings.kalshi_base_url)
        self.feeds = FeedManager(settings.sources, settings.feed_stale_after_s,
                                 settings.rest_fallback_after_s, settings.reconnect_min_s,
                                 settings.reconnect_max_s, on_event=self._feed_event)
        self.perps = FeedManager(settings.perp_sources, settings.feed_stale_after_s,
                                 settings.rest_fallback_after_s, settings.reconnect_min_s,
                                 settings.reconnect_max_s, on_event=self._feed_event, registry=PERP_FEEDS)
        self.stream = None
        if settings.kalshi_key_id and settings.kalshi_key_path:
            try:
                from .sources.kalshi_ws import KalshiStream
                self.stream = KalshiStream(settings.kalshi_ws_url, settings.kalshi_key_id, settings.kalshi_key_path)
                self.s.snapshot_interval_s = min(self.s.snapshot_interval_s, 1.0)
            except Exception as e:  # noqa: BLE001
                log.warning("  ! kalshi websocket disabled: %s", e)
        self._market_ts = 0.0
        self.active: dict | None = None
        self.schedule: list[dict] = []
        self.schedule_ts = 0.0
        self._last_gap_log = 0.0
        self.comp: dict | None = None
        self.kalshi_ok = True
        self._stop = asyncio.Event()

    # ---- events ------------------------------------------------------------------
    def _feed_event(self, source: str, event: str, detail: str) -> None:
        now = time.time()
        db.log_feed_event(self.conn, now, source, event, detail)
        n_up = sum(f.healthy(now) for f in self.feeds.feeds) if hasattr(self, "feeds") else 0
        tot = len(self.s.sources)
        if source in PERP_FEEDS:   # perps are optional model inputs: keep their messages short
            if event in ("connected", "up"):
                log.info("  + perp %-11s %s", source, event)
            elif event in ("down", "error"):
                log.warning("  ! perp %-11s %s (optional; spot recording unaffected)", source, event)
            return
        if event == "connected":
            log.info("  + %-8s connected", source)
        elif event in ("disconnected", "error"):
            log.warning("  ! %-8s %s: %s", source, event, detail)
        elif event == "down":
            log.warning("  ! %-8s DOWN (%s)  -> feeds %d/%d", source, detail, n_up, tot)
        elif event == "up":
            log.info("  + %-8s back up  -> feeds %d/%d", source, n_up, tot)
        elif event == "rest_fallback":
            log.warning("  ~ %-8s websocket quiet, using REST fallback", source)

    # ---- loops -------------------------------------------------------------------
    async def spot_loop(self) -> None:
        while not self._stop.is_set():
            t = await sleep_until_multiple(self.s.spot_interval_s)
            try:
                prow, _ = self.perps.sample(time.time())
                db.insert_perp(self.conn, int(round(t)), prow)
                self.perps.take_trades()   # perp prints are summed per second in perp_ticks only
            except Exception:  # noqa: BLE001
                log.exception("perp sample failed")
            try:
                rows, comp = self.feeds.sample(time.time())
                self.comp = comp
                if rows:
                    db.insert_spot(self.conn, int(round(t)), rows, comp)
                db.insert_trades(self.conn, self.feeds.take_trades())
            except Exception:  # noqa: BLE001
                log.exception("spot sample failed")

    async def _refresh_schedule(self, now: float) -> None:
        """Known windows closing in the next 3 h, including not-yet-open ('initialized') ones.

        Kalshi lists upcoming windows hours ahead, so at each close we can switch to the next
        ticker immediately instead of waiting for the CDN-cached `status=open` listing.
        """
        markets, _ = await self.kalshi.markets(series_ticker=self.s.series_ticker,
                                               min_close_ts=int(now), max_close_ts=int(now) + 3 * 3600,
                                               limit=50)
        if markets:
            self.schedule = markets
            self.schedule_ts = now

    async def _refresh_active(self, now: float) -> None:
        if self.active and now < self.active["close_ts"]:
            return
        if now - self.schedule_ts > 60 or pick_active(self.schedule, now) is None:
            await self._refresh_schedule(now)
        m = pick_active(self.schedule, now)
        if m is None:
            if self.active is not None or now - self._last_gap_log > 300:
                log.warning("  ? no %s window open right now (maintenance?); retrying", self.s.series_ticker)
                self._last_gap_log = now
            self.active = None
            return
        pm = parse_market(m)
        if pm["floor_strike"] is None:  # schedule copy may predate the strike; fetch fresh
            pm = parse_market(await self.kalshi.market(pm["ticker"]))
        pm["updated_ts"] = now
        db.upsert_market(self.conn, pm)
        if not self.active or self.active["ticker"] != pm["ticker"]:
            log.info("== NEW WINDOW %s  %s-%s UTC  target %s",
                     pm["ticker"], hms(pm["open_ts"]), hms(pm["close_ts"]), money(pm["floor_strike"]))
        self.active = pm

    async def snapshot_loop(self) -> None:
        # offset 0.5 s so we never sample exactly on the window boundary
        while not self._stop.is_set():
            await sleep_until_multiple(self.s.snapshot_interval_s, offset=0.5)
            now = time.time()
            try:
                await self._refresh_active(now)
                if not self.active:
                    continue
                tk = self.active["ticker"]
                ob_raw = None
                if self.stream is not None:
                    self.stream.follow(tk)
                    ob_raw = self.stream.book(tk)
                need_market = ob_raw is None or now - self._market_ts >= 10 or self.active["floor_strike"] is None
                if ob_raw is None:
                    m_raw, ob_raw = await asyncio.gather(self.kalshi.market(tk), self.kalshi.orderbook(tk))
                elif need_market:
                    m_raw = await self.kalshi.market(tk)
                else:
                    m_raw = None
                ts = time.time()
                if m_raw is not None:
                    m = parse_market(m_raw)
                    m["updated_ts"] = ts
                    db.upsert_market(self.conn, m)
                    self._market_ts = ts
                    self._last_m = m
                else:
                    m = getattr(self, "_last_m", None) or {"floor_strike": None, "last_price": None,
                                                           "volume": None, "open_interest": None}
                if m["floor_strike"] is not None:
                    if self.active["floor_strike"] is None:
                        log.info("== TARGET SET %s  %s", tk, money(m["floor_strike"]))
                    self.active["floor_strike"] = m["floor_strike"]
                ob = parse_orderbook(ob_raw, self.s.book_levels_stored)
                comp = self.comp
                snap = {
                    "ts": ts, "ticker": tk, "secs_left": round(self.active["close_ts"] - ts, 3),
                    "floor_strike": self.active["floor_strike"],
                    **{k: ob[k] for k in ("yes_bid", "yes_ask", "no_bid", "no_ask",
                                          "yes_bid_size", "no_bid_size", "book_json")},
                    "last_price": m["last_price"], "volume": m["volume"],
                    "open_interest": m["open_interest"],
                    "spot_composite": comp["mean_mid"] if comp else None,
                    "n_feeds": comp["n_feeds"] if comp else 0,
                }
                db.insert_snapshot(self.conn, snap)
                if not self.kalshi_ok:
                    log.info("  + kalshi   API reachable again")
                    self.kalshi_ok = True
                if int(ts) % 5 < self.s.snapshot_interval_s:   # console line every ~5 s
                    self._print_status(snap)
            except KalshiError as e:
                if self.kalshi_ok:
                    log.warning("  ! kalshi   %s (will keep retrying)", e)
                self.kalshi_ok = False
            except Exception:  # noqa: BLE001
                log.exception("snapshot failed")

    def _print_status(self, s: dict) -> None:
        k, spot = s["floor_strike"], s["spot_composite"]
        if k and spot:
            d = spot - k
            dist = f"{d:+9,.2f} ({d / k * 100:+.3f}%)"
        else:
            dist = " " * 20
        mid = None
        if s["yes_bid"] is not None and s["yes_ask"] is not None:
            mid = (s["yes_bid"] + s["yes_ask"]) / 2
        log.info("%s | %s left | target %s | spot %s %s | YES %s/%s NO %s/%s | mid %s | vol %s | feeds %d/%d",
                 s["ticker"].split("-", 1)[1], fmt_left(s["secs_left"]), money(k), money(spot), dist,
                 px(s["yes_bid"]), px(s["yes_ask"]), px(s["no_bid"]), px(s["no_ask"]),
                 "--" if mid is None else f"{mid:.3f}",
                 "--" if s["volume"] is None else f"{s['volume'] / 1e6:.2f}M",
                 s["n_feeds"], self.feeds.n_total)

    # ---- extra inputs (each optional; failures are logged once and retried) ----------
    async def _quiet(self, name: str, coro) -> None:
        try:
            await coro
            if name in self._extra_bad:
                self._extra_bad.discard(name)
                log.info("  + %-8s back", name)
        except Exception as e:  # noqa: BLE001
            if name not in self._extra_bad:
                self._extra_bad.add(name)
                log.warning("  ! %-8s unavailable (%s); retrying quietly", name, str(e)[:120] or type(e).__name__)

    async def dvol_loop(self) -> None:
        from .sources.extras import fetch_dvol

        async def once():
            now = time.time()
            rows = await fetch_dvol(self.http, now - 1800, now)
            self.conn.executemany("INSERT OR REPLACE INTO dvol (ts, value) VALUES (?,?)", rows)
        while not self._stop.is_set():
            await self._quiet("dvol", once())
            await asyncio.sleep(self.s.dvol_poll_s)

    async def poly_loop(self) -> None:
        from .sources.extras import PolyPoller
        pp = PolyPoller()

        async def once():
            if not self.active:
                return
            q = await pp.quote(self.http, int(self.active["open_ts"]))
            if q:
                self.conn.execute("INSERT INTO poly_quotes (ts, slug, window_start, p_up, bid, ask) VALUES (?,?,?,?,?,?)",
                                  (q["ts"], q["slug"], q["window_start"], q["p_up"], q["bid"], q["ask"]))
        while not self._stop.is_set():
            await self._quiet("polymkt", once())
            await asyncio.sleep(self.s.poly_poll_s)

    async def ktrades_loop(self) -> None:
        from .sources.extras import parse_kalshi_trades

        async def once():
            if not self.active:
                return
            tk = self.active["ticker"]
            d = await self.kalshi.trades(tk, min_ts=int(time.time()) - 120)
            rows = [r for r in parse_kalshi_trades(d) if r[1] is not None]
            self.conn.executemany("INSERT OR IGNORE INTO kalshi_trades (trade_id, ts, ticker, yes_price, count, "
                                  "taker_side) VALUES (?,?,?,?,?,?)", rows)
        while not self._stop.is_set():
            await self._quiet("ktrades", once())
            await asyncio.sleep(self.s.kalshi_trades_poll_s)

    async def settle_loop(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(self.s.settle_poll_s)
            now = time.time()
            try:
                pending = self.conn.execute(
                    "SELECT ticker, close_ts, floor_strike, proxy_settle FROM markets "
                    "WHERE result IS NULL AND close_ts <= ? ORDER BY close_ts", (now,)).fetchall()
                for row in pending:
                    await self._try_settle(row, now)
            except Exception:  # noqa: BLE001
                log.exception("settle loop error")

    async def _try_settle(self, row, now: float) -> None:
        tk, close_ts = row["ticker"], row["close_ts"]
        if row["proxy_settle"] is None and now >= close_ts + 1:
            v, n = db.proxy_settlement(self.conn, close_ts, self.s.settle_avg_window_s)
            if v is not None:
                self.conn.execute("UPDATE markets SET proxy_settle=?, proxy_n=? WHERE ticker=?",
                                  (round(v, 4), n, tk))
        age = now - close_ts
        # back off for stragglers: every poll for 10 min, then once a minute
        if age > 600 and int(now) % 60 >= self.s.settle_poll_s:
            return
        try:
            m = parse_market(await self.kalshi.market(tk))
        except KalshiError:
            return
        m["updated_ts"] = now
        db.upsert_market(self.conn, m)
        if m["result"] is None:
            return
        r = self.conn.execute("SELECT proxy_settle, proxy_n, floor_strike FROM markets WHERE ticker=?",
                              (tk,)).fetchone()
        ev, k, pr = m["expiration_value"], r["floor_strike"], r["proxy_settle"]
        err = f"{pr - ev:+.2f}" if (pr is not None and ev is not None) else "n/a"
        log.info("== SETTLED %s -> %s | official %s vs target %s | our proxy %s (err %s, %ss)",
                 tk, m["result"].upper(), money(ev), money(k), money(pr), err, r["proxy_n"] or 0)

    # ---- lifecycle -----------------------------------------------------------------
    async def run(self) -> None:
        log.info("btc15m recorder | db=%s | series=%s | feeds=%s | paper/read-only",
                 self.s.db_path, self.s.series_ticker, ",".join(self.s.sources))
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._stop.set)
            except NotImplementedError:  # Windows
                pass
        await self.feeds.start()
        await self.perps.start()
        import httpx
        self.http = httpx.AsyncClient(headers={"User-Agent": "btc15m-research/0.1"})
        self._extra_bad: set[str] = set()
        try:  # warm start: 3 h of 1-min bars so volatility features are valid immediately
            from .backfill import backfill_spot
            await asyncio.wait_for(backfill_spot(3 / 24, self.conn), timeout=60)
        except Exception as e:  # noqa: BLE001
            log.warning("  ! warm-up candles failed (%s); volatility needs ~15 min to settle", e)
        loops = [self.spot_loop(), self.snapshot_loop(), self.settle_loop(), self.dvol_loop(), self.poly_loop(),
                 self.ktrades_loop()]
        if self.stream is not None:
            loops.append(self.stream.run())
        tasks = [asyncio.create_task(c) for c in loops]
        await self._stop.wait()
        log.info("stopping...")
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.feeds.stop()
        await self.perps.stop()
        await self.http.aclose()
        await self.kalshi.aclose()
        self.conn.close()
        log.info("stopped cleanly")


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.Formatter.converter = time.gmtime  # console times are UTC, like the data
    for noisy in ("httpx", "httpcore", "websockets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
