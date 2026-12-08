"""Command line entry point:  btc15m <command>   (or: python -m btc15m <command>)"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time

from .config import Settings


def _try_lock(f) -> bool:
    """Non-blocking exclusive lock on an open file, on Windows (msvcrt) and macOS/Linux (fcntl).
    The OS releases it automatically when the process exits, even after a crash."""
    if sys.platform == "win32":
        import msvcrt
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def single_instance(s: Settings, name: str):
    """Hold an exclusive lock so two recorders/predictors never write the same database."""
    from pathlib import Path
    path = Path(s.db_path).with_suffix(f".{name}.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = open(path, "a+")
    if not _try_lock(lock):
        lock.close()
        sys.exit(f"another `btc15m {name}` is already running on {s.db_path}")
    return lock  # keep a reference for the life of the process


def cmd_record(args, s: Settings) -> None:
    _lock = single_instance(s, "record")
    from .recorder import Recorder, setup_logging
    setup_logging(args.verbose)
    asyncio.run(Recorder(s).run())


def cmd_backfill(args, s: Settings) -> None:
    from . import backfill
    from .recorder import setup_logging
    setup_logging(False)
    asyncio.run(backfill.run(s, args.days, args.what))


def cmd_scalp(args, s: Settings) -> None:
    from . import scalp
    path = f"{args.reports}/scalp_report.md"
    scalp.report(scalp.load_oos(args.reports), path)
    print(open(path, encoding="utf-8").read())


def cmd_train(args, s: Settings) -> None:
    import logging
    from . import db, model
    from .recorder import setup_logging
    setup_logging(False)
    logging.getLogger("btc15m.model").setLevel(logging.INFO)
    meta = model.train_and_report(db.connect(s.db_path), args.reports, args.models)
    from . import scalp
    scalp.report(scalp.load_oos(args.reports), f"{args.reports}/scalp_report.md")
    print(open(f"{args.reports}/phase2_report.md", encoding="utf-8").read())
    try:   # would today's rules have made money on the history? (btc15m/replay.py)
        from . import replay
        replay.run(db.connect(s.db_path), s, args.reports)
        print(open(f"{args.reports}/performance.md", encoding="utf-8").read())
    except Exception as e:  # noqa: BLE001
        print(f"(replay skipped: {e})")
    print(f"champion: {meta['champion']}  (models saved to {args.models}/models.pkl)")


def cmd_replay(args, s: Settings) -> None:
    from . import db, replay
    replay.run(db.connect(s.db_path), s, args.reports)
    print(open(f"{args.reports}/performance.md", encoding="utf-8").read())


def cmd_predict(args, s: Settings) -> None:
    _lock = single_instance(s, "predict")
    from . import predict
    predict.run(s, args.models)


def cmd_web(args, s: Settings) -> None:
    _lock = single_instance(s, "web")
    from . import web
    web.run(s, args.models, args.host, args.port)


def cmd_serve(args, s: Settings) -> None:
    import os
    _lock = single_instance(s, "serve")
    from . import serve
    models, reports = serve.default_dirs(s)
    serve.run(s, args.models or models, args.reports or reports, args.host,
              args.port or int(os.environ.get("PORT", 8000)))


def cmd_review(args, s: Settings) -> None:
    from . import db, review
    print(review.review(db.connect(s.db_path), f"{args.reports}/review.md"))


def cmd_improve(args, s: Settings) -> None:
    """One improvement cycle: retrain on everything, re-score live predictions, list holes,
    and append what changed to reports/improvement_log.md."""
    import logging
    from pathlib import Path
    from . import db, model, review
    from .recorder import setup_logging
    setup_logging(False)
    logging.getLogger("btc15m.model").setLevel(logging.INFO)
    conn = db.connect(s.db_path)
    prev = model.load_models(args.models)
    meta = model.train_and_report(conn, args.reports, args.models)
    rev = review.review(conn, f"{args.reports}/review.md")

    def row(m, name):
        for r in (m or {}).get("oos_scores", []):
            if r["model"] == name:
                return r
        return None

    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    lines = [f"## {stamp}", "",
             f"- data: {meta['train_windows']} windows, {meta['train_rows']} rows; champion **{meta['champion']}**"]
    for name in ("lgbm_resid", "lr", "market_cal", "baseline"):
        r, pr = row(meta, name), row(prev["meta"] if prev else None, name)
        if r and r.get("ll_diff") is not None:
            was = f" (was {pr['ll_diff']:+.5f})" if pr and pr.get("ll_diff") is not None else ""
            sig = "BEATS market" if r["ll_hi"] < 0 else ("worse than market" if r["ll_lo"] > 0 else "tie with market")
            lines.append(f"- {name}: log loss vs market {r['ll_diff']:+.5f} "
                         f"[{r['ll_lo']:+.5f}, {r['ll_hi']:+.5f}]{was}: {sig}")
    holes = rev.split("## Holes found", 1)[-1].strip()
    lines += ["- holes:", *["  " + h for h in holes.splitlines() if h.strip()], ""]
    log_path = Path(args.reports) / "improvement_log.md"
    old = log_path.read_text(encoding="utf-8") if log_path.exists() else "# Improvement log\n\n"
    head, _, rest = old.partition("\n\n")
    log_path.write_text(head + "\n\n" + "\n".join(lines) + "\n" + rest, encoding="utf-8")
    print("\n".join(lines))


def cmd_lag(args, s: Settings) -> None:
    from . import db, lag
    r = lag.report(db.connect(s.db_path), args.reports)
    print(open(f"{args.reports}/lag_report.md", encoding="utf-8").read())


def daily_cycle(args, s: Settings) -> None:
    """Collect every candle since the last run, then retrain and re-score (one cycle)."""
    import logging
    from . import backfill, scalp
    log = logging.getLogger("btc15m.daily")
    log.info("daily: collecting %.0f days of 1-min candles (Kalshi windows + BTC)", args.days)
    try:
        asyncio.run(backfill.run(s, args.days, "all"))
    except Exception:  # noqa: BLE001 - offline / API hiccup: still retrain on what we have
        log.exception("daily: candle collection failed; retraining on the data already stored")
    from . import db, stats
    conn = db.connect(s.db_path)
    ms, ss = stats.refresh(conn)               # each model's / strategy's outcomes, stored by day
    write_scoreboard(conn, f"{args.reports}/scoreboard.md")
    log.info("daily: retraining on everything")
    cmd_improve(args, s)                       # retrain + review + improvement_log.md
    w = stats.update_weights(conn, args.models)
    log.info("daily: model-blend weights %s (%s)",
             ", ".join(f"{m} {v:.2f}" for m, v in w["weights"].items()), w["basis"])
    scalp.report(scalp.load_oos(args.reports), f"{args.reports}/scalp_report.md")
    try:   # backtest of today's rules + live results since the upgrade (reports/performance.md)
        from . import replay
        replay.run(conn, s, args.reports)
        log.info("daily: performance report written (reports/performance.md)")
    except Exception:  # noqa: BLE001
        log.exception("daily: replay failed")
    try:
        from . import lag
        r = lag.report(conn, args.reports)
        log.info("daily: Kalshi repricing lag: half of a move matched by %s s (%s events)",
                 r.get("half_s"), r.get("events"))
    except Exception:  # noqa: BLE001
        log.exception("daily: lag report failed")
    log.info("daily: done; the predictor picks up the new models automatically")


def write_scoreboard(conn, path: str, days: int = 7) -> None:
    """reports/scoreboard.md: the last `days` of per-model hit rates and per-strategy results."""
    from pathlib import Path
    from . import stats
    h = stats.history(conn, days)
    pct = lambda v: "" if v is None else f"{100 * v:.0f}%"
    lines = [f"# Daily scoreboard (last {days} days, UTC, live only)", "",
             "## Models: UP/DOWN call correct 10 / 5 / 1 min before close; Brier vs Kalshi price (negative = better)", "",
             "| day | model | windows | 10 min | 5 min | 1 min | Brier vs market |", "|---|---|---|---|---|---|---|"]
    for r in h["models"]:
        bv = "" if r["brier_vs_mkt"] is None else f"{r['brier_vs_mkt']:+.4f}"
        lines.append(f"| {r['day']} | {r['model']} | {r['windows']} | {pct(r['hit_10m'])} | {pct(r['hit_5m'])} | "
                     f"{pct(r['hit_1m'])} | {bv} |")
    lines += ["", "## Paper strategies", "", "| day | strategy | trades | wins | losses | win rate | hit TP | P&L |",
              "|---|---|---|---|---|---|---|---|"]
    for r in h["strategies"]:
        wr = r["wins"] / r["trades"] if r["trades"] else None
        lines.append(f"| {r['day']} | {r['strategy']} | {r['trades']} | {r['wins']} | {r['losses']} | {pct(wr)} | "
                     f"{r['tp_hits'] if r['kind'] == 'scalp' else ''} | {r['pnl']:+,.2f} |")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_daily(args, s: Settings) -> None:
    """`btc15m daily`: run one cycle now. `--loop`: keep running, one cycle a day at --hour UTC
    (and one at start-up if the models are more than 20 hours old)."""
    import logging
    import os
    from .recorder import setup_logging
    setup_logging(False)
    log = logging.getLogger("btc15m.daily")
    _lock = single_instance(s, "daily")       # noqa: F841 - held for the life of the process
    if not args.loop:
        daily_cycle(args, s)
        return
    pkl = os.path.join(args.models, "models.pkl")
    while True:
        age_h = (time.time() - os.path.getmtime(pkl)) / 3600 if os.path.exists(pkl) else 1e9
        if age_h > 20:
            try:
                daily_cycle(args, s)
            except Exception:  # noqa: BLE001 - a bad day must not stop tomorrow's run
                log.exception("daily cycle failed; will try again at the next scheduled time")
        now = time.time()
        day = now - now % 86400
        nxt = day + args.hour * 3600 + 7 * 60   # :07 past the hour, away from busy :00
        if nxt <= now:
            nxt += 86400
        log.info("daily: next run %s UTC", time.strftime("%Y-%m-%d %H:%M", time.gmtime(nxt)))
        while time.time() < nxt:
            time.sleep(min(600, max(1, nxt - time.time())))
        try:
            daily_cycle(args, s)
        except Exception:  # noqa: BLE001
            log.exception("daily cycle failed; will try again tomorrow")


def cmd_status(args, s: Settings) -> None:
    from . import db
    conn = db.connect(s.db_path)
    q = lambda sql, *p: conn.execute(sql, p).fetchone()
    now = time.time()
    print(f"database: {s.db_path}")
    r = q("SELECT COUNT(*) n, MIN(ts) a, MAX(ts) b FROM market_snapshots")
    if r["n"]:
        print(f"market snapshots : {r['n']:,}  ({(r['b'] - r['a']) / 3600:.1f} h span, last {now - r['b']:.0f}s ago)")
    else:
        print("market snapshots : 0")
    r = q("SELECT COUNT(*) n FROM spot_ticks")
    print(f"spot ticks       : {r['n']:,}")
    r = q("SELECT COUNT(*) n, AVG(n_feeds) f, SUM(n_feeds = ?) allup FROM composite", len(s.sources))
    if r["n"]:
        print(f"composite seconds: {r['n']:,}  avg feeds {r['f']:.2f}/{len(s.sources)}, "
              f"all feeds up {r["allup"] / r["n"] * 100:.1f}% of seconds")
    r = q("SELECT COUNT(*) n, SUM(result='yes') y, SUM(result IS NOT NULL) settled FROM markets WHERE source='live'")
    print(f"windows (live)   : {r['n']}  settled {r['settled'] or 0}  yes {r['y'] or 0}")
    r = q("SELECT COUNT(*) n, AVG(proxy_settle - expiration_value) bias, "
          "AVG(ABS(proxy_settle - expiration_value)) mae, MAX(ABS(proxy_settle - expiration_value)) mx "
          "FROM markets WHERE proxy_settle IS NOT NULL AND expiration_value IS NOT NULL AND proxy_n >= 55")
    if r["n"]:
        print(f"proxy vs official: n={r['n']}  bias {r['bias']:+.2f}  MAE ${r['mae']:.2f}  max ${r['mx']:.2f}")
    r = q("SELECT COUNT(*) n FROM feed_events WHERE event IN ('disconnected','down') AND ts > ?", now - 86400)
    print(f"feed drops (24h) : {r['n']}")
    r = q("SELECT COUNT(*) n, SUM(result IS NOT NULL) st FROM markets WHERE source='backfill'")
    c = q("SELECT COUNT(DISTINCT ticker) t, COUNT(*) n FROM market_candles")
    sc = q("SELECT COUNT(*) n, MIN(ts) a FROM spot_candles")
    print(f"backfill         : {r['n']} markets ({r['st'] or 0} settled), candles for {c['t']} "
          f"({c['n']:,} rows), {sc['n']:,} spot 1-min bars")


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):   # Windows cp1252 consoles/log files: replace, never crash
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(prog="btc15m", description="Kalshi KXBTC15M research (paper only)")
    p.add_argument("--db", help="SQLite path (default data/btc15m.sqlite)")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="run the live recorder")
    r.add_argument("-v", "--verbose", action="store_true")
    sub.add_parser("status", help="summarise what has been recorded")
    b = sub.add_parser("backfill", help="download settled markets + 1-min candles")
    b.add_argument("--days", type=float, default=60)
    b.add_argument("--what", choices=["all", "kalshi", "spot", "dvol"], default="all")
    from .config import ROOT
    for name, hlp in (("train", "walk-forward evaluation + fit models (Phase 2)"),
                      ("predict", "live predictions with confidence + order flow (paper only)"),
                      ("review", "score live predictions and list weaknesses"),
                      ("improve", "retrain + review + log what changed (run periodically)"),
                      ("scalp", "backtest buy-in-a-band / sell-at-take-profit scalps (after train)"),
                      ("lag", "how many seconds Kalshi takes to reprice after BTC moves"),
                      ("replay", "backtest today's signals/strategies on history + live results since the upgrade")):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("--models", default=str(ROOT / "data" / "models"))
        sp.add_argument("--reports", default=str(ROOT / "reports"))
    dl = sub.add_parser("daily", help="collect every new candle, retrain, re-score (--loop: once a day)")
    dl.add_argument("--days", type=float, default=3, help="how far back to collect (default 3 days; "
                    "windows already stored are skipped)")
    dl.add_argument("--loop", action="store_true", help="keep running and repeat every day")
    dl.add_argument("--hour", type=int, default=9, help="UTC hour for the daily run (default 9 = 4-5 am ET)")
    dl.add_argument("--models", default=str(ROOT / "data" / "models"))
    dl.add_argument("--reports", default=str(ROOT / "reports"))
    w = sub.add_parser("web", help="live dashboard at http://localhost:8000 (read-only, paper only)")
    w.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from other devices on your network")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--models", default=str(ROOT / "data" / "models"))
    v = sub.add_parser("serve", help="host it: recorder + predictor + dashboard + daily retraining in one process")
    v.add_argument("--host", default="0.0.0.0")
    v.add_argument("--port", type=int, default=None, help="default $PORT or 8000")
    v.add_argument("--models", default=None)
    v.add_argument("--reports", default=None)
    args = p.parse_args(argv)
    s = Settings.load()
    if args.db:
        s.db_path = args.db
    {"record": cmd_record, "status": cmd_status, "backfill": cmd_backfill,
     "train": cmd_train, "scalp": cmd_scalp, "lag": cmd_lag, "replay": cmd_replay, "daily": cmd_daily, "predict": cmd_predict, "review": cmd_review, "web": cmd_web, "serve": cmd_serve, "improve": cmd_improve}[args.cmd](args, s)


if __name__ == "__main__":
    sys.exit(main())
