"""Central config loaded from .env (falls back to defaults). No secrets are hardcoded."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _get(name, default, cast=str):
    val = os.getenv(name)
    if val is None or val == "":
        return default
    return cast(val)


KALSHI_BASE_URL = _get("KALSHI_BASE_URL", "https://external-api.kalshi.com/trade-api/v2")
KALSHI_SERIES = _get("KALSHI_SERIES", "KXBTC15M")
KALSHI_API_KEY_ID = _get("KALSHI_API_KEY_ID", "")  # unused: this project never trades

DB_PATH = str(ROOT / _get("DB_PATH", "data/kalshi_btc15m.sqlite"))
POLL_SECONDS = _get("POLL_SECONDS", 5.0, float)
HTTP_TIMEOUT = _get("HTTP_TIMEOUT", 4.0, float)

FEE_RATE = _get("FEE_RATE", 0.07, float)
FEE_MULTIPLIER = _get("FEE_MULTIPLIER", 1.0, float)
FEE_ROUNDING = _get("FEE_ROUNDING", 0.01, float)

EDGE_THRESHOLD = _get("EDGE_THRESHOLD", 0.03, float)
CONTRACTS_PER_TRADE = _get("CONTRACTS_PER_TRADE", 10, int)
PAPER_MODEL = _get("PAPER_MODEL", "baseline")
MIN_SECONDS_LEFT = _get("MIN_SECONDS_LEFT", 60.0, float)

REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"
TIMEZONE = "America/New_York"

# TradingView tab in dashboard.py (free Advanced Chart widget)
TV_SYMBOL = _get("TV_SYMBOL", "COINBASE:BTCUSD")
TV_INTERVAL = _get("TV_INTERVAL", "1")
TV_TIMEZONE = _get("TV_TIMEZONE", TIMEZONE)
TV_STUDIES = [x.strip() for x in _get("TV_STUDIES", "Volume,VWAP,RSI").split(",") if x.strip()]
