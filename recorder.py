"""Phase 1: record KXBTC15M quotes + BTC spot every ~5s into SQLite, plus official results.

Run:  python recorder.py
Stop: Ctrl+C
"""
import time
from datetime import datetime

import config
import db
from feeds import FEEDS, SpotFeeds
from kalshi_client import KalshiClient

RESULT_CHECK_EVERY = 10  # seconds between checks for settled windows


def fmt(x, nd=2):
    return "  --  " if x is None else f"{x:,.{nd}f}"


def main():
    conn = db.connect()
    kalshi, feeds = KalshiClient(), SpotFeeds()
    pending = {r[0] for r in conn.execute(
        "SELECT DISTINCT s.ticker FROM snapshots s LEFT JOIN results r ON s.ticker=r.ticker "
        "WHERE r.ticker IS NULL AND s.ticker IS NOT NULL")}
    last_result_check = 0.0
    n = 0
    print(f"Recording {config.KALSHI_SERIES} every {config.POLL_SECONDS:.0f}s -> {config.DB_PATH}")
    print("Ctrl+C to stop.\n")

    while True:
        loop_start = time.time()
        try:
            spot = feeds.snapshot()
            try:
                m = kalshi.active_market()
                kalshi_ok = True
            except Exception as e:
                m, kalshi_ok = None, False
                print(f"  ! Kalshi error: {e}")

            row = {"ts": loop_start, **spot}
            if m:
                row.update({k: m[k] for k in ("ticker", "close_ts", "floor_strike", "yes_bid",
                                              "yes_ask", "no_bid", "no_ask", "volume",
                                              "open_interest")})
                row["secs_left"] = m["close_ts"] - loop_start
                pending.add(m["ticker"])
            cols = ",".join(row)
            conn.execute(f"INSERT INTO snapshots ({cols}) VALUES ({','.join('?' * len(row))})",
                         list(row.values()))
            conn.commit()
            n += 1

            clock = datetime.now().strftime("%H:%M:%S")
            if m:
                mins, secs = divmod(max(int(row["secs_left"]), 0), 60)
                print(f"{clock} | {m['ticker']} | target {fmt(m['floor_strike'])} | "
                      f"BTC {fmt(spot['spot_composite'])} | YES {fmt(m['yes_bid'])}/"
                      f"{fmt(m['yes_ask'])} | {mins:02d}:{secs:02d} left | "
                      f"{spot['feeds_ok']}/{len(FEEDS)} feeds | Kalshi {'ok' if kalshi_ok else 'DOWN'}")
            else:
                print(f"{clock} | no active market | BTC {fmt(spot['spot_composite'])} | "
                      f"{spot['feeds_ok']}/{len(FEEDS)} feeds | Kalshi {'ok' if kalshi_ok else 'DOWN'}")

            # Record official results for windows that have closed.
            if loop_start - last_result_check >= RESULT_CHECK_EVERY:
                last_result_check = loop_start
                current = m["ticker"] if m else None
                for t in list(pending):
                    if t == current:
                        continue
                    try:
                        info = kalshi.market(t)
                    except Exception:
                        continue
                    if info["result"] in ("yes", "no"):
                        conn.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?)",
                                     (t, info["close_ts"], info["floor_strike"], info["result"],
                                      info["expiration_value"], time.time()))
                        conn.commit()
                        pending.discard(t)
                        word = "UP" if info["result"] == "yes" else "DOWN"
                        print(f"  >> {t} settled {word} (value {fmt(info['expiration_value'])} "
                              f"vs target {fmt(info['floor_strike'])})")
        except KeyboardInterrupt:
            raise
        except Exception as e:  # never let one bad loop kill the recorder
            print(f"  ! loop error: {e}")

        time.sleep(max(0.0, config.POLL_SECONDS - (time.time() - loop_start)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
