# THE-FUNNEL-MODEL
15-minute Bitcoin Prediction: a research system for Kalshi's KXBTC15M markets (paper trading only)

Records Kalshi's 15-minute Bitcoin up/down markets, models P(window settles YES), and tests
whether that model beats the market's own price **after fees and spread**.
**It never places real orders.** There is no order-placement code in this repo.

## What the contract actually settles on (checked Dec 2026)

- **Index:** CF Benchmarks Bitcoin Real-Time Index (BRTI), not any single exchange.
- **Settlement value:** average of the 60 BRTI prints (one per second) in the final minute
  before close, rounded to 2 decimals.
- **Target (`floor_strike`):** the 60-second BRTI average before the window opened. In practice
  it equals the previous window's settlement value.
- **YES** if the settlement value is **≥** the target (`strike_type = greater_or_equal`), so a tie is YES.
  If index data is missing, Kalshi's rules resolve to No (after a possible review).
- **Fees:** series `fee_type = quadratic`, multiplier 1 → taker fee
  `round_up(0.07 × C × P × (1−P))`. That peaks at 1.75¢/contract at 50¢. Settlement is free.
- **Ticks:** 1¢ between 10¢ and 90¢, and 0.1¢ outside that range.
- **API:** market data is public (no key): `https://external-api.kalshi.com/trade-api/v2`,
  `GET /markets?series_ticker=KXBTC15M&status=open`, `GET /markets/{ticker}`.

BRTI itself isn't free, so the recorder averages **Coinbase, Kraken and Bitstamp** (all BRTI
constituents) as an approximation. Expect small gaps versus the official value, which matter
most when price is near the target in the final minute. The `results` table stores Kalshi's
official `expiration_value`, so you can measure that gap.

Re-check the rules and fee schedule before trusting results:
<https://kalshi.com/fee-schedule>, and the series' `contract_terms_url` from `GET /series/KXBTC15M`.

## Setup

```bash
git clone https://github.com/colinc307/THE-FUNNEL-MODEL.git
cd THE-FUNNEL-MODEL
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # macOS: if lightgbm fails, run `brew install libomp`
cp .env.example .env               # edit thresholds etc. (no API key needed)
python -m pytest -q                # fee + feature tests should all pass
```

## Order to run things

| Step | Command | Notes |
|---|---|---|
| 1. Record | `python recorder.py` | Leave it running **1–2 weeks** (96 windows/day). Keep the computer awake. |
| 2. Model | `python model.py` | Walk-forward report, `reports/calibration.png`, saves `models/`. Add `--use-market` to let ML see the price. |
| 3. Backtest | `python backtest.py --model baseline` (or `lr`, `gbm`) | One trade per window, fills at the ask, real fee formula, threshold sensitivity table. |
| 4. Paper | `python paper.py --model baseline` | Second terminal, while the recorder runs. Logs hypothetical fills at the ask. |
| 5. Dashboard | `streamlit run dashboard.py` | Live BTC vs target, countdown, market vs model, results grid, paper P&L. |

Re-run `model.py` periodically as data accumulates. `paper.py` with `lr`/`gbm` uses the
latest saved models.

## Files

```
config.py          settings from .env
kalshi_client.py   read-only Kalshi market data (retries, 429 backoff)
feeds.py           Coinbase/Kraken/Bitstamp spot + composite, auto-reconnect
db.py              SQLite schema (snapshots, results, paper_trades), WAL mode
recorder.py        Phase 1
fees.py            Kalshi fee math
features.py        Phase 2 features + lognormal baseline
model.py           Phase 2 walk-forward eval: market vs baseline vs LR vs LightGBM
strategy.py        entry rule: model prob − ask − fee > threshold
backtest.py        Phase 3 backtest
paper.py           Phase 3 live paper trading
dashboard.py       Phase 4 Streamlit
tests/             pytest for fees, features, strategy
```

## Modelling notes

- **Baseline:** driftless lognormal, using realized volatility (5-minute, with 15/1-minute
  fallbacks). Because settlement is a 60-second average, the effective variance is
  `σ²(τ − 40s)` for τ > 60s and `σ²τ³/(3·60²)` inside the final minute.
- **No lookahead:** features at time *t* use only data at or before *t*. Splits are by window, in
  time order, with an expanding training set. Nothing is shuffled. There's a test that changes
  future prices and checks that past features don't move.
- Snapshots within a window are highly correlated. The real sample size is the number of
  **windows**, not rows.

## Honest expectations

- The market price is already a strong forecast. On markets this short and liquid, most models
  end up roughly tied with it, and fees plus the spread usually erase a small edge. The model
  report shows this directly. If no model's Brier/log loss is below the **Market (mid)** row in
  most folds, you don't have an edge.
- A few hundred windows is noise. In a synthetic test where the baseline was the *true* model,
  300 windows still produced a losing backtest, while 1,500 windows produced the expected small profit.
- Keep live trading out until paper results hold up for weeks. These contracts can lose 100% of
  the stake on every trade. This is a research tool, not financial advice.
