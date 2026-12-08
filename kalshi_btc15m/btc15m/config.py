"""Central settings. Override any field with an env var BTC15M_<FIELD> (upper case)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from a .env file into os.environ (existing variables win)."""
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class Settings:
    # Storage
    db_path: str = str(ROOT / "data" / "btc15m.sqlite")

    # Kalshi (public, read-only)
    kalshi_base_url: str = "https://api.elections.kalshi.com/trade-api/v2"
    series_ticker: str = "KXBTC15M"
    book_levels_stored: int = 10          # top-N levels per side kept in each snapshot

    # Recorder timing
    snapshot_interval_s: float = 2.0      # Kalshi market snapshot cadence (REST; 1 s with the websocket)
    spot_interval_s: float = 1.0          # exchange spot sampling cadence
    settle_poll_s: float = 5.0            # how often to poll closed markets for results

    # Exchange feeds
    feed_stale_after_s: float = 10.0      # no message for this long => feed considered down
    rest_fallback_after_s: float = 3.0    # use REST polling when WS has been quiet this long
    reconnect_min_s: float = 1.0
    reconnect_max_s: float = 60.0

    # Extra live inputs (all public / read-only). Perps lead spot; NEVER used for the settlement proxy.
    perp_sources: tuple[str, ...] = ("hyperliquid", "okx")   # Binance/Bybit block US users
    dvol_poll_s: float = 60.0             # Deribit implied-vol index
    poly_poll_s: float = 5.0              # Polymarket 15-min BTC Up/Down price
    kalshi_trades_poll_s: float = 2.0     # public trades on the active market (maker-fill sim)
    # Optional read-only Kalshi websocket (faster book). Needs an API key from your Kalshi
    # account in .env; only market-data channels are ever subscribed. Leave blank to use REST.
    kalshi_key_id: str = ""
    kalshi_key_path: str = ""             # path to the private key .pem (never commit it)
    kalshi_ws_url: str = "wss://external-api-ws.kalshi.com/trade-api/ws/v2"

    # Paper fills: walk the recorded book for size, then pay this much extra per contract per
    # taker leg for quotes moving between our snapshot and the fill
    paper_slippage: float = 0.005
    # Every strategy needs expected profit of at least this much per contract AFTER fees
    min_edge_after_fees: float = 0.01
    maker_order_secs: float = 60          # unfilled simulated resting orders are cancelled after this
    scalp_auto_pause: bool = True         # stop a scalp strategy after 200+ trades if its whole 95% CI is < 0

    # Settlement approximation (Kalshi averages 60 one-second BRTI prints before close)
    settle_avg_window_s: int = 60

    # Fees (Phase 3). Coefficient from CFTC filing / series fee_type "quadratic", multiplier 1.
    taker_fee_coef: float = 0.07
    maker_fee_coef: float = 0.0

    # Live trade signal (advisory, paper only). WAITING unless every check passes.
    signal_mode: str = "edge"             # "edge": BUY only with a proven model edge AND a positive
                                          #   edge after fees, on top of every confidence check
                                          # "confidence": confidence checks only (BTC15M_SIGNAL_MODE=confidence)
                                          # "model": direction from the models that do NOT use the Kalshi
                                          #   price (baseline / lgbm_nomkt) + supply/demand price action,
                                          #   still requiring edge after fees vs the price you would pay
    signal_min_confidence: float = 0.75   # P(side) needed for a BUY in confidence mode
    signal_max_price: float = 0.92        # never pay more than this: at 95c a loss wipes 19 wins
    signal_min_edge: float = 0.04         # $/contract expected profit after fee (edge mode)
    signal_min_secs_left: float = 90      # final 90 s: our spot proxy vs BRTI error dominates
    signal_max_secs_left: float = 840
    signal_max_spread: float = 0.04
    signal_max_disagreement: float = 0.05
    signal_confirmations: int = 5         # consecutive snapshots agreeing (~10 s at 2 s snapshots)
    signal_require_proven_edge: bool = True   # model must beat the market out-of-sample

    # TradingView chart on the Streamlit dashboard (env BTC15M_TV_SYMBOL etc., or the .env file)
    tv_symbol: str = "COINBASE:BTCUSD"
    tv_interval: str = "1"                       # minutes, or D / W
    tv_timezone: str = "America/New_York"
    tv_studies: tuple[str, ...] = ("Volume", "VWAP", "RSI")

    sources: tuple[str, ...] = field(default=("coinbase", "kraken", "bitstamp"))

    @classmethod
    def load(cls) -> "Settings":
        load_dotenv(ROOT / ".env")
        s = cls()
        for f in fields(cls):
            raw = os.environ.get(f"BTC15M_{f.name.upper()}")
            if raw is None:
                continue
            cur = getattr(s, f.name)
            if isinstance(cur, bool):
                val = raw.lower() in ("1", "true", "yes")
            elif isinstance(cur, int):
                val = int(raw)
            elif isinstance(cur, float):
                val = float(raw)
            elif isinstance(cur, tuple):
                val = tuple(x.strip() for x in raw.split(",") if x.strip())
            else:
                val = raw
            setattr(s, f.name, val)
        return s
