"""SQLite storage. Raw recorded tables are append-only; features are derived later.

All timestamps are UTC unix seconds (REAL for sub-second precision unless noted).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (
    ticker            TEXT PRIMARY KEY,
    event_ticker      TEXT,
    open_ts           REAL NOT NULL,
    close_ts          REAL NOT NULL,
    floor_strike      REAL,             -- target: previous window's settlement value
    strike_type       TEXT,             -- 'greater_or_equal' => tie resolves YES
    status            TEXT,
    result            TEXT,             -- 'yes' / 'no' once settled
    expiration_value  REAL,             -- official 60s BRTI average
    settlement_ts     REAL,
    proxy_settle      REAL,             -- our 60s composite average before close
    proxy_n           INTEGER,          -- seconds that went into proxy_settle
    source            TEXT DEFAULT 'live',  -- 'live' or 'backfill'
    updated_ts        REAL
);

CREATE TABLE IF NOT EXISTS market_snapshots (
    id                INTEGER PRIMARY KEY,
    ts                REAL NOT NULL,     -- local time the orderbook response arrived
    ticker            TEXT NOT NULL,
    secs_left         REAL,
    floor_strike      REAL,
    yes_bid           REAL,              -- dollars; best YES bid
    yes_ask           REAL,              -- dollars; 1 - best NO bid
    no_bid            REAL,
    no_ask            REAL,              -- 1 - best YES bid
    yes_bid_size      REAL,
    no_bid_size       REAL,              -- size at best NO bid == size at YES ask
    last_price        REAL,
    volume            REAL,
    open_interest     REAL,
    book_json         TEXT,              -- top-N levels per side: {"yes":[[p,s],...],"no":[...]}
    spot_composite    REAL,              -- composite at snapshot time (convenience copy)
    n_feeds           INTEGER
);
CREATE INDEX IF NOT EXISTS ix_snap_ticker_ts ON market_snapshots(ticker, ts);
CREATE INDEX IF NOT EXISTS ix_snap_ts ON market_snapshots(ts);

CREATE TABLE IF NOT EXISTS spot_ticks (
    ts                INTEGER NOT NULL,  -- whole unix second of the sample
    source            TEXT NOT NULL,     -- coinbase / kraken / bitstamp
    bid               REAL,
    ask               REAL,
    last              REAL,
    bid_size          REAL,
    ask_size          REAL,
    bid_depth         REAL,              -- BTC within 10 bps of mid (when the feed has depth)
    ask_depth         REAL,
    buy_vol           REAL,              -- taker-buy BTC volume during this second
    sell_vol          REAL,              -- taker-sell BTC volume during this second
    n_trades          INTEGER,
    quote_age         REAL,              -- seconds since the quote last changed/arrived
    via               TEXT,              -- 'ws' or 'rest'
    PRIMARY KEY (ts, source)
);

-- individual taker trades, kept for ~15 minutes only (time & sales on the dashboard)
CREATE TABLE IF NOT EXISTS trades (
    ts      REAL NOT NULL,
    source  TEXT NOT NULL,
    price   REAL,
    size    REAL,               -- BTC
    side    TEXT                -- taker side: buy / sell
);
CREATE INDEX IF NOT EXISTS ix_trades_ts ON trades(ts);

CREATE TABLE IF NOT EXISTS composite (
    ts                INTEGER PRIMARY KEY,
    mean_mid          REAL,
    median_mid        REAL,
    n_feeds           INTEGER,
    sources           TEXT
);

-- BTC perpetual futures (lead spot by seconds; NEVER part of the settlement composite)
CREATE TABLE IF NOT EXISTS perp_ticks (
    ts        INTEGER NOT NULL,
    source    TEXT NOT NULL,       -- hyperliquid / okx
    bid REAL, ask REAL, mid REAL,
    bid_depth REAL, ask_depth REAL,  -- BTC within 10 bps of mid
    buy_vol REAL, sell_vol REAL,     -- taker volume during this second
    funding REAL, open_interest REAL, mark REAL, oracle REAL,
    PRIMARY KEY (ts, source)
);

-- Deribit BTC implied-volatility index (DVOL, annualised %), one row per minute
CREATE TABLE IF NOT EXISTS dvol (ts INTEGER PRIMARY KEY, value REAL);

-- Polymarket 15-minute BTC Up/Down price for the same window
CREATE TABLE IF NOT EXISTS poly_quotes (
    ts REAL NOT NULL, slug TEXT, window_start INTEGER, p_up REAL, bid REAL, ask REAL
);
CREATE INDEX IF NOT EXISTS ix_poly_ts ON poly_quotes(ts);

-- Kalshi public trades on the active market (maker-fill simulation, lag study)
CREATE TABLE IF NOT EXISTS kalshi_trades (
    trade_id TEXT PRIMARY KEY, ts REAL, ticker TEXT, yes_price REAL, count REAL, taker_side TEXT
);
CREATE INDEX IF NOT EXISTS ix_ktrades ON kalshi_trades(ticker, ts);

CREATE TABLE IF NOT EXISTS feed_events (
    id                INTEGER PRIMARY KEY,
    ts                REAL NOT NULL,
    source            TEXT NOT NULL,
    event             TEXT NOT NULL,     -- connected / disconnected / stale / rest_fallback / error
    detail            TEXT
);

-- Live predictions (one per snapshot), scored after settlement by `btc15m review`
CREATE TABLE IF NOT EXISTS predictions (
    id                INTEGER PRIMARY KEY,
    ts                REAL NOT NULL,
    snapshot_ts       REAL,
    ticker            TEXT NOT NULL,
    secs_left         REAL,
    model_version     REAL,             -- trained_at of the model bundle
    champion          TEXT,
    p_champion        REAL,
    p_market          REAL,
    p_base            REAL,
    p_baseline_cal    REAL,
    p_lr              REAL,
    p_lgbm            REAL,
    p_lgbm_nomkt      REAL,
    p_market_cal      REAL,
    p_lgbm_resid      REAL,
    yes_ask           REAL,
    no_ask            REAL,
    edge_yes          REAL,             -- per contract after fees, using p_champion
    edge_no           REAL,
    confidence        REAL,             -- max(p, 1-p) of the champion
    grade             TEXT,             -- A/B/C/D confidence grade
    grade_score       REAL,
    disagreement      REAL,             -- std across market/baseline/lr/lgbm
    buyers_1m         REAL,             -- taker-buy share of spot volume, last 60 s (0..1)
    buyers_5m         REAL,
    book_imb          REAL,             -- spot depth imbalance within 10 bps (-1..1)
    kalshi_imb        REAL,             -- YES vs NO best-bid size imbalance (-1..1)
    n_feeds           INTEGER
);
CREATE INDEX IF NOT EXISTS ix_pred_ticker ON predictions(ticker, ts);

-- Backfilled 1-minute data (Phase 1b, used for model bootstrapping)
CREATE TABLE IF NOT EXISTS market_candles (
    ticker            TEXT NOT NULL,
    ts                INTEGER NOT NULL,  -- end of the 1-minute period
    yes_bid_close     REAL,
    yes_ask_close     REAL,
    price_close       REAL,
    volume            REAL,
    open_interest     REAL,
    PRIMARY KEY (ticker, ts)
);

CREATE TABLE IF NOT EXISTS spot_candles (
    ts                INTEGER NOT NULL,  -- start of the 1-minute bar
    source            TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (ts, source)
);
"""


# columns added after a table first shipped: (table, column, type)
MIGRATIONS = [
    ("predictions", "p_market_cal", "REAL"),
    ("predictions", "p_lgbm_resid", "REAL"),
    ("predictions", "ood", "TEXT"),
    ("predictions", "signal", "TEXT"),          # YES / NO / WAIT
    ("predictions", "signal_reason", "TEXT"),
    # price action (btc15m/zones.py) and the market-free model probability, for the "model" signal mode
    ("predictions", "spot", "REAL"),
    ("predictions", "strike", "REAL"),
    ("predictions", "p_model", "REAL"),
    ("predictions", "res_level", "REAL"),
    ("predictions", "sup_level", "REAL"),
    ("predictions", "res_touches", "REAL"),
    ("predictions", "sup_touches", "REAL"),
    ("predictions", "z_res", "REAL"),
    ("predictions", "z_sup", "REAL"),
    ("predictions", "brk_up_level", "REAL"),
    ("predictions", "brk_dn_level", "REAL"),
    ("predictions", "brk_up_ago", "REAL"),
    ("predictions", "brk_dn_ago", "REAL"),
    # scalp model (btc15m/scalp_model.py): best band setup right now and its BUY signal
    ("predictions", "scalp_side", "TEXT"),
    ("predictions", "scalp_band", "TEXT"),
    ("predictions", "scalp_entry", "REAL"),
    ("predictions", "scalp_tp", "REAL"),
    ("predictions", "scalp_p_hit", "REAL"),
    ("predictions", "scalp_exp", "REAL"),
    ("predictions", "scalp_signal", "TEXT"),
    # reversal-exit inputs: 1-min momentum (z) and candle buying pressure
    ("predictions", "zmom1", "REAL"),
    ("predictions", "clv3", "REAL"),
    # confluence grading (btc15m/confluence.py)
    ("predictions", "zmom5", "REAL"),
    ("predictions", "flow300", "REAL"),
    ("predictions", "sweep_bull", "REAL"),
    ("predictions", "sweep_bear", "REAL"),
    ("predictions", "fvg_bull", "REAL"),
    ("predictions", "fvg_bear", "REAL"),
    ("predictions", "rej_bull", "REAL"),
    ("predictions", "rej_bear", "REAL"),
    ("predictions", "ema_trend", "REAL"),
    ("predictions", "rsi14", "REAL"),
    ("predictions", "rsi_d3", "REAL"),
    ("predictions", "setup_dir", "TEXT"),
    ("predictions", "setup_grade", "TEXT"),
    ("predictions", "setup_score", "REAL"),
    ("predictions", "setup_why", "TEXT"),
    # short-term vs long-term trend
    ("predictions", "lt_dir", "REAL"),
    ("predictions", "st_dir", "REAL"),
    ("predictions", "z60", "REAL"),
    ("predictions", "z3", "REAL"),
    ("predictions", "scalp_regime", "TEXT"),
    # perp futures, implied vol, event calendar, Polymarket (btc15m/extras.py)
    ("predictions", "perp_basis", "REAL"),
    ("predictions", "perp_lead", "REAL"),
    ("predictions", "perp_zmom1", "REAL"),
    ("predictions", "perp_flow60", "REAL"),
    ("predictions", "perp_book_imb", "REAL"),
    ("predictions", "iv_ratio", "REAL"),
    ("predictions", "z_iv", "REAL"),
    ("predictions", "mins_to_event", "REAL"),
    ("predictions", "event_name", "TEXT"),
    ("predictions", "p_poly", "REAL"),
    ("predictions", "poly_gap", "REAL"),
    ("predictions", "disagree_band", "TEXT"),
    ("predictions", "disagree_ok", "REAL"),
    ("paper_scalps", "edge", "REAL"),
    ("paper_scalps", "maker", "REAL"),
    ("paper_scalps", "order_ts", "REAL"),
    ("paper_scalps", "order_price", "REAL"),
    ("paper_scalps", "queue_ahead", "REAL"),
]


def _migrate(conn: sqlite3.Connection) -> None:
    for table, col, typ in MIGRATIONS:
        have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        if not have:   # table created later by its own module (e.g. paper_scalps)
            continue
        if col not in have:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")


def connect(path: str) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, isolation_level=None)  # autocommit
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


def upsert_market(conn: sqlite3.Connection, m: dict) -> None:
    """Insert or update market metadata; never overwrite known values with NULL."""
    cols = ["ticker", "event_ticker", "open_ts", "close_ts", "floor_strike", "strike_type",
            "status", "result", "expiration_value", "settlement_ts", "source", "updated_ts"]
    vals = [m.get(c) for c in cols]
    # `source` records who first saw the market (live vs backfill) and is never overwritten
    updates = ", ".join(f"{c}=COALESCE(excluded.{c}, {c})" for c in cols[1:] if c != "source")
    conn.execute(
        f"INSERT INTO markets ({','.join(cols)}) VALUES ({','.join('?' * len(cols))}) "
        f"ON CONFLICT(ticker) DO UPDATE SET {updates}",
        vals,
    )


def insert_snapshot(conn: sqlite3.Connection, s: dict) -> None:
    cols = ["ts", "ticker", "secs_left", "floor_strike", "yes_bid", "yes_ask", "no_bid", "no_ask",
            "yes_bid_size", "no_bid_size", "last_price", "volume", "open_interest", "book_json",
            "spot_composite", "n_feeds"]
    conn.execute(
        f"INSERT INTO market_snapshots ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
        [s.get(c) for c in cols],
    )


def insert_spot(conn: sqlite3.Connection, ts: int, rows: list[dict], comp: dict | None) -> None:
    cols = ["ts", "source", "bid", "ask", "last", "bid_size", "ask_size", "bid_depth", "ask_depth",
            "buy_vol", "sell_vol", "n_trades", "quote_age", "via"]
    with conn:  # one transaction per second
        conn.execute("BEGIN")
        conn.executemany(
            f"INSERT OR REPLACE INTO spot_ticks ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [[ts] + [r.get(c) for c in cols[1:]] for r in rows],
        )
        if comp is not None:
            conn.execute(
                "INSERT OR REPLACE INTO composite (ts, mean_mid, median_mid, n_feeds, sources) "
                "VALUES (?,?,?,?,?)",
                (ts, comp["mean_mid"], comp["median_mid"], comp["n_feeds"], comp["sources"]),
            )


def insert_trades(conn: sqlite3.Connection, trades: list[tuple], keep_s: float = 900) -> None:
    if not trades:
        return
    with conn:
        conn.execute("BEGIN")
        conn.executemany("INSERT INTO trades (ts, source, price, size, side) VALUES (?,?,?,?,?)", trades)
        conn.execute("DELETE FROM trades WHERE ts < ?", (trades[-1][0] - keep_s,))  # indexed, tiny


def insert_perp(conn: sqlite3.Connection, ts: int, rows: list[dict]) -> None:
    cols = ["ts", "source", "bid", "ask", "mid", "bid_depth", "ask_depth", "buy_vol", "sell_vol",
            "funding", "open_interest", "mark", "oracle"]
    if rows:
        conn.executemany(f"INSERT OR REPLACE INTO perp_ticks ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                         [[ts] + [r.get(c) for c in cols[1:]] for r in rows])


def log_feed_event(conn: sqlite3.Connection, ts: float, source: str, event: str, detail: str = "") -> None:
    conn.execute("INSERT INTO feed_events (ts, source, event, detail) VALUES (?,?,?,?)",
                 (ts, source, event, detail))


def proxy_settlement(conn: sqlite3.Connection, close_ts: float, window_s: int = 60,
                     col: str = "mean_mid") -> tuple[float | None, int]:
    """Average of our composite over the `window_s` whole seconds before close.

    Kalshi uses the 60 one-second BRTI prints in the minute before close, i.e. seconds
    [close-60, close-1]. Returns (average, number_of_seconds_available).
    """
    assert col in ("mean_mid", "median_mid")
    c = int(close_ts)
    row = conn.execute(
        f"SELECT AVG({col}) AS v, COUNT(*) AS n FROM composite WHERE ts >= ? AND ts < ? AND {col} IS NOT NULL",
        (c - window_s, c),
    ).fetchone()
    return (row["v"], row["n"]) if row["n"] else (None, 0)
