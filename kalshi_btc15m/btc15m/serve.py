"""`btc15m serve`: everything in one process, for hosting the Funnel Model as a website.

Runs the recorder, the live predictor and the dashboard together, plus housekeeping:
  * first boot (no trained model yet): downloads 90 days of history and trains in the
    background (about an hour); until then predictions use the Brownian baseline
  * every start: fills any downtime gap from 1-minute candles
  * every 24 h: retrains, so the model keeps learning from new windows
Listens on $PORT (hosting platforms set it) or --port, on all interfaces.
Set BTC15M_WEB_PASSWORD to require a password (user name: anything).
"""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .config import Settings

log = logging.getLogger("btc15m.serve")


def _btc15m(*args: str, db: str) -> int:
    cmd = [sys.executable, "-m", "btc15m", "--db", db, *args]
    log.info("== housekeeping: %s", " ".join(cmd[2:]))
    return subprocess.call(cmd)


def housekeeping(s: Settings, models_dir: str, reports_dir: str, retrain_every_s: float = 86400) -> None:
    """Background thread: bootstrap history + model, then retrain daily."""
    if not (Path(models_dir) / "models.pkl").exists():
        log.info("== first boot: downloading 90 days of history, then training (about an hour). "
                 "Until then the dashboard uses the baseline model.")
        _btc15m("backfill", "--days", "90", db=s.db_path)
        _btc15m("train", "--models", models_dir, "--reports", reports_dir, db=s.db_path)
    else:
        _btc15m("backfill", "--days", "2", db=s.db_path)
    while True:
        time.sleep(retrain_every_s)
        # the same cycle as `btc15m daily`: new candles, scoreboard, retrain, blend weights, scalp report
        _btc15m("daily", "--days", "3", "--models", models_dir, "--reports", reports_dir, db=s.db_path)


def run(s: Settings, models_dir: str, reports_dir: str, host: str, port: int) -> None:
    from . import web
    from .predict import Predictor
    from .recorder import Recorder, setup_logging
    setup_logging()
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    from . import db
    db.connect(s.db_path).close()   # create schema + WAL once, before threads race for it
    threading.Thread(target=housekeeping, args=(s, models_dir, reports_dir), daemon=True).start()
    os.environ.setdefault("BTC15M_REPORTS_DIR", reports_dir)   # the dashboard reads lag.json from here
    threading.Thread(target=web.serve, args=(s, models_dir, host, port), daemon=True).start()

    async def main() -> None:
        rec = Recorder(s)
        pred = asyncio.create_task(Predictor(s, models_dir).run())
        try:
            await rec.run()          # returns on SIGTERM / SIGINT
        finally:
            pred.cancel()

    asyncio.run(main())


def default_dirs(s: Settings) -> tuple[str, str]:
    base = Path(s.db_path).parent
    return (os.environ.get("BTC15M_MODELS_DIR", str(base / "models")),
            os.environ.get("BTC15M_REPORTS_DIR", str(base / "reports")))
