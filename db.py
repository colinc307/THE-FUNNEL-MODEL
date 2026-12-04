"""SQLite schema and helpers."""
import sqlite3
from pathlib import Path

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,                 -- unix seconds (UTC) when snapshot taken
    ticker TEXT,
    close_ts REAL,                    -- unix seconds of market close
    floor_strike REAL,                -- target price
    yes_bid REAL, yes_ask REAL, no_bid REAL, no_ask REAL,
    volume REAL, open_interest REAL,
    secs_left REAL,
    spot_coinbase REAL, spot_kraken REAL, spot_bitstamp REAL,
    spot_composite REAL,
    feeds_ok INTEGER
);
CREATE INDEX IF NOT EXISTS ix_snap_ts ON snapshots(ts);
CREATE INDEX IF NOT EXISTS ix_snap_ticker ON snapshots(ticker);

CREATE TABLE IF NOT EXISTS results (
    ticker TEXT PRIMARY KEY,
    close_ts REAL,
    floor_strike REAL,
    result TEXT,                      -- 'yes' (up) / 'no' (down)
    expiration_value REAL,            -- official settlement value (60s BRTI avg)
    recorded_ts REAL
);

CREATE TABLE IF NOT EXISTS paper_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, ticker TEXT, side TEXT,  -- side: 'yes' or 'no'
    price REAL, contracts INTEGER, fee REAL,
    model TEXT, model_prob REAL, edge REAL, secs_left REAL,
    result TEXT, pnl REAL, settled_ts REAL
);
"""


def connect(path: str = None) -> sqlite3.Connection:
    path = path or config.DB_PATH
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")  # lets recorder, paper and dashboard share the DB
    conn.executescript(SCHEMA)
    return conn
