# btc15m — Kalshi KXBTC15M research system (paper trading only)

Records Kalshi's 15-minute BTC up/down markets and BTC spot from three exchanges,
models P(YES), and tests whether that beats the market price after fees.
**It cannot place real orders**: the Kalshi client has no authentication and only
issues HTTP GETs to public endpoints.

## Contract facts (verified against Kalshi's API, 2026-12-04)

* Settles on CF Benchmarks **BRTI**: simple average of the 60 one-second prints in the
  minute before close, rounded to 2 dp (`expiration_value`).
* **Strike (`floor_strike`) = previous window's settlement value** (verified on every
  backfilled window). `strike_type = greater_or_equal`, so a tie resolves YES.
* Windows are back-to-back 15-minute periods; settlement lands ~4 s after close.
  Kalshi's weekly maintenance (Thursday ~08:00–10:15 UTC) leaves a gap with no markets.
* Prices are `*_dollars` strings; sizes/volume are fractional `*_fp`. Tick size is
  $0.001 below 10¢ and above 90¢, otherwise $0.01.
* Fee type `quadratic`, multiplier 1, no maker fees: taker fee ≈ `0.07 × C × P × (1−P)`.
  The coefficient is in `config.py`; confirm it against Kalshi's fee schedule PDF.

## Install

```bash
pip install -e '.[dev]'          # Phase 1 (recorder, backfill)
pip install -e '.[model]'        # Phase 2/3 extras
```

## Commands

```bash
btc15m record                    # live recorder (Ctrl-C to stop cleanly)
btc15m backfill --days 90        # settled markets + 1-min Kalshi and spot candles
btc15m status                    # what's in the database, feed uptime, proxy accuracy
btc15m --db path/to.sqlite ...   # use another database
btc15m train                     # Phase 2: walk-forward eval of all models + fit; writes reports/
btc15m predict                   # live P(YES), confidence grade, buyers vs sellers, paper trades
btc15m review                    # score live predictions, paper P&L, market-lag test, list holes
```

Easiest (Windows PowerShell): `.\scripts\start.ps1` fills any downtime gap from candles and starts
the recorder, predictor and dashboard as background processes (safe to re-run: anything already
running is skipped). Logs go to `data\*.log`; stop everything with `.\scripts\start.ps1 -Stop`.
If PowerShell refuses to run scripts, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Live dashboard: the Funnel Model

```bash
btc15m web                       # http://localhost:8000  (needs `record` and `predict` running)
btc15m web --host 0.0.0.0        # also reachable from your phone on the same Wi-Fi: http://<computer-ip>:8000
```

Updates every second over Server-Sent Events. Panels:

* **BTC 15m Oracle**: P(UP) and lean (Toss-up / Lean / Strong), BTC vs target, Kalshi quote,
  plus the experimental model's lean, clearly labelled.
* **Trade signal**: `BUY YES`, `BUY NO`, or **`WAITING`** (the default). The default mode is
  **edge**: it says BUY only when a model has beaten the Kalshi price out-of-sample (95% CI) *and*
  the expected profit after fees is at least 4¢ per contract, on top of every confidence check: at
  least 75% confident of the direction,
  grade A, every model estimate on the same side, all 3 feeds up and a tight spread, 90 s to 14 min
  left, normal conditions, ask at most 92¢, order flow not against it, and the same answer on 3
  consecutive snapshots. No model has beaten the market so far, so expect WAITING nearly all the
  time. `BTC15M_SIGNAL_MODE=confidence` drops the two edge checks (shown for information only).
  **Backtest of the confidence-only rule on 90 days out-of-sample (6,581 windows):** it fires in most windows,
  wins 81% of the time at an average price of 81¢, and loses 1.6¢ per contract after fees
  (95% CI −2.5 to −0.6¢). At 85% confidence: wins 88%, still −1.0¢. Confident calls are right
  most of the time, but the price already charges for that.
* **Model mode** (`BTC15M_SIGNAL_MODE=model` in `.env`): the direction comes from the models that
  never see the Kalshi price (Brownian baseline, calibrated baseline, LightGBM without the market)
  plus **price action**: supply zones (swing highs) and demand zones (swing lows) from 1-minute bars,
  merged into levels with a touch count, and breakouts (a 1-minute close through a zone). A BUY YES is
  blocked while an unbroken supply zone sits between price and the target, unless price just broke
  supply upward (mirror image for NO). Edge after fees against the ask is still required: whatever
  the model says, you pay Kalshi's price. Needs `btc15m train` (2+ market-free estimates). The zones
  are drawn on the live chart, and they are also model features, so `btc15m train` reports whether
  they improve out-of-sample accuracy (there is little published evidence that they do at 15 minutes).
* **Scalps** (sell early instead of holding to settlement): buy the side the market-free model favours
  when its ask is inside a band, sell at the bid when it reaches a take-profit, taker fee on both legs.
  Live paper strategies: 25-40c -> 55c, reversal exits, scalp-model and graded setups.
  Backtest every band/take-profit/stop combination with `btc15m scalp` (also run by `btc15m train`;
  writes `reports/scalp_report.md`). In a fair market a scalp is worth about zero before costs, so a
  rule only has an edge if it beats its RANDOM row and its whole confidence interval is above zero.
* **Scalp model** (the "Scalp setup" card): learns from every past moment a side was priced in a band
  (25-40c -> sell 55c, 40-60c -> sell 75c) whether the bid actually reached the take-profit, and the
  profit per contract after both fees. Inputs are written from the side being bought: baseline,
  Kalshi price, momentum, volatility, zones, and order flow (candle buying pressure for all history;
  live taker buy/sell share and book imbalance as live data accumulates). It says SCALP only when
  expected profit >= +2c, P(hit) >= 55% and order flow is not pushing the other way. Trained by
  `btc15m train` and every day by `btc15m daily`; walk-forward results are in `reports/scalp_report.md`.
* **Swings and reversal exits**: besides the fixed bands (25-40c -> 55c, 40-60c -> 75c, 40-50c -> 65c)
  the scalp model scores a +10c and a +20c swing at ANY price (e.g. YES at 15c -> 25c) and says so when
  it expects that move before time runs out. Reversal exits: once a position is 5c+ in profit it is
  sold when taker flow and 1-min momentum both turn against it, or a support/resistance zone breaks
  against it; a trailing stop sells after a 7c pullback from the best bid. The "Exit watch" on the
  dashboard applies the same rules to a position you already hold: HOLD or SELL, with the reason.
  `btc15m scalp` backtests fixed targets against reversal exits (and coin-flip versions of each).
* **Graded setups (A / B / C longs and shorts)**: nine confluences from common intraday frameworks -
  liquidity sweep (2), break of structure (2), fair value gap, zone rejection, EMA trend, RSI momentum,
  taker flow, CVD divergence, market-free model lean - are scored for direction. A = score >= 6 with a
  sweep or break agreeing and the model not against; B >= 4; C >= 3. LONG = buy YES, SHORT = buy NO.
  `btc15m train` measures each grade on history (`reports/grades_report.md`: right %, +10c swing hit,
  profit after fees) and the dashboard shows that record next to the live call. Every grade is also
  paper-traded (`grade_A_+10c`, `grade_B+_+10c`, `grade_C+_+10c`).
* **Short-term vs long-term trend** (top of the Scalp card): the last 60 minutes and the last 3
  minutes, each measured in units of normal volatility, give one of: TREND LONG, PULLBACK (short-term
  short inside a long-term long), BOUNCE (short-term long inside a long-term short), TREND SHORT,
  pausing trends and CHOP, with a one-line playbook. The scalp model uses the same state as inputs
  (seen from the side bought: with-trend, counter-trend bounce, buy-the-dip, against-trend, chop),
  labels each suggestion with it, and `reports/scalp_report.md` breaks results down by setup type.
* **Daily scoreboard** (`btc15m daily`, every night): stores each model's live hit rate (UP/DOWN call
  10 / 5 / 1 min before close) and Brier vs the Kalshi price, and each paper strategy's trades, wins,
  losses, take-profit hits and P&L, by UTC day (`model_daily`, `strategy_daily` tables;
  `reports/scoreboard.md`; "Accuracy over time" on the dashboard). It then retrains on all data and
  re-weights the market-free models (baseline, calibrated baseline, LightGBM without the market) by
  their last 7 days of live accuracy (`models/weights.json`); the "model" probability is that blend.
* **Pressure meter**: taker buy vs sell share over 30 s / 60 s / 5 min, and the Kalshi book.
* **Live chart**: BTC vs target with the settlement minute shaded and 5 s order-flow bars;
  a second chart shows P(UP) from the Kalshi price and the experimental model through the window.
* **Indicator**: grade, confidence, model agreement, edge after fees, every model's estimate.
* **Track record / recent windows / paper trading**: live accuracy by grade, signals fired and
  their results, and paper P&L (the `signal` strategy paper-trades every BUY).
* **Screenshot analysis**: drop or paste a chart image and Claude reads it. Optional:
  `pip install -e '.[vision]'`, then `ant auth login` (or set `ANTHROPIC_API_KEY`).
* **Options desk**: Deribit public data: DVOL, implied 15-minute move, nearest-expiry ATM IV,
  put/call ratios.

The dashboard is read-only: it reads the SQLite database and never places orders.

## Streamlit dashboard (trading-style, paper signals only)

```bash
pip install -r requirements.txt
streamlit run dashboard.py            # http://localhost:8501
```

Works on its own (it reads Kalshi, Coinbase, Kraken and Bitstamp directly). Run `btc15m record`
and `btc15m predict` too for the lr / gbm models, recent results, recorder stats and paper P&L.

* **Live price** (every 1 s): 3-exchange composite from the same websocket feed code as the
  recorder, green above the target / red below, $ and % distance, countdown to close.
* **Live chart** (every 2 s), two tabs:
  * *Live chart (target line)*: Plotly candlesticks of Coinbase 1-minute candles (last hour), the
    target line, the current window shaded and the 1-second live price line. Zoom is kept between
    refreshes.
  * *TradingView*: TradingView's free Advanced Chart widget, dark theme. Symbol, interval,
    timezone and studies come from `BTC15M_TV_SYMBOL`, `BTC15M_TV_INTERVAL`,
    `BTC15M_TV_TIMEZONE` and `BTC15M_TV_STUDIES`. Copy `.env.example` to `.env` to change them.
    Defaults: COINBASE:BTCUSD, 1 minute, America/New_York, Volume + VWAP + RSI.
* **Probability gauge**: model P(UP) with a white marker at the Kalshi mid. Choose the model in
  the sidebar: *baseline* (recomputed live from spot and 1-minute volatility via
  `features.baseline_prob`), *lr* or *gbm* (from the running predictor).
* **Order-flow pressure**: Coinbase public trades, paged with the `cb-after` cursor and kept in
  `st.session_state`. Coinbase reports the *maker* side, so `side="sell"` is an aggressive buy;
  `btc15m/orderflow.py` converts it. The gauge runs from −100 (all aggressive selling) to +100
  over 2 minutes. Also shown: 1 m / 5 m / since-open volumes, buy vs sell bars per 15 s, and the
  cumulative volume delta since the window opened.
* **Signal card**: `strategy.decide`: model probability − ask − Kalshi taker fee > threshold
  gives "UP · BUY YES" or "DOWN · BUY NO", grade A if the edge is at least 2× the threshold,
  else B; otherwise "NO EDGE". Order flow is shown as context only ("flow confirms / disagrees /
  neutral") and never changes the grade. The threshold slider is in the sidebar.
* **Lower section** (expanders): recent results with our call, recorder stats, paper P&L curve.

Dark theme: `.streamlit/config.toml`. Run it from the project folder.

## Put it on the internet (your own website)

`btc15m serve` runs everything in one process: recorder, predictor, dashboard, a 90-day
download and training on first boot (about an hour; the baseline model is used meanwhile), and
retraining every 24 h. It listens on `$PORT`. A `Dockerfile` is included, so any host that runs
containers works. It must be **always on** (free tiers that sleep stop the recording) and have a
**persistent volume at `/data`** (the database lives there).

Railway, from this folder, no GitHub needed (about $5/month):

```bash
npm i -g @railway/cli          # or: brew install railway
railway login
railway init                   # create a project
railway up                     # builds the Dockerfile and deploys
```
Then in the Railway web console, open the service:
1. **Volumes**: add a volume mounted at `/data`.
2. **Variables**: add `BTC15M_WEB_PASSWORD` = a password of your choice. Without it, anyone
   with the link can see the page; screenshot analysis also stays off, because it spends your
   Anthropic credits. To use it, add `ANTHROPIC_API_KEY` too.
3. **Settings, Networking**: click **Generate Domain**. That's your website, e.g.
   `https://funnel-model-production.up.railway.app`. Log in with any user name and your password.
4. Pick a US region. Kalshi is a US exchange.

Render works too: push this folder to a GitHub repo, then **New, Blueprint** and choose the repo.
`render.yaml` sets up an always-on service with a 2 GB disk at `/data` and asks for the password.

Updating later: run `railway up` again (or push to GitHub for Render). The data on `/data` is kept.

Run `record` and `predict` side by side (each refuses to start twice on the same database).
Re-run `train` periodically: the predictor reloads the new model automatically.

### Models (all evaluated walk-forward against the market's own mid price)

| name | what it is |
|---|---|
| market | Kalshi mid price, the benchmark to beat |
| market_cal | logistic recalibration of the mid (tests favourite–longshot bias) |
| baseline | Brownian motion priced on the 60 s settlement AVERAGE, with partial-average handling in the final minute |
| baseline_cal | baseline with a fitted volatility scale |
| lr | logistic regression on all features |
| lgbm | LightGBM on all features |
| lgbm_resid | LightGBM that starts from the market's log-odds and learns only corrections |
| lgbm_nomkt | LightGBM without the market price (does the model know anything independently?) |

The **champion** used live is the model with the lowest out-of-sample log loss, but only
if its 95% CI beats the market. Otherwise the champion is the market itself.

### Live output

```
05:42:42 26DEC040045-45 | 02:19 left | P(YES) 0.856 [baseline] mkt 0.895 base 0.856 | UP  86% grade A | buyers  77% / sellers  23% (5m  50%) | edge Y -0.050 N +0.027
```

* **confidence** = max(p, 1−p). **grade A–D** combines conviction, agreement between
  models and market, out-of-sample calibration in that probability bin, and data quality.
  Large disagreement with the market caps the grade at C.
* **buyers/sellers** = share of taker volume that bought vs sold on the 3 spot exchanges
  over the last 60 s (and 5 min).
* **edge** = expected profit per contract buying YES / NO at the ask after fees.

Settings can be overridden with env vars, e.g. `BTC15M_SNAPSHOT_INTERVAL_S=5`.

### Console output (times UTC)

```
05:21:00 == NEW WINDOW KXBTC15M-26DEC040030-30  05:15:00-05:30:00 UTC  target 51,362.60
05:21:10 26DEC040030-30 | 08:49 left | target 51,362.60 | spot 51,672.40 +309.80 (+0.603%) | YES 0.926/0.927 NO 0.073/0.074 | mid 0.927 | vol 1.99M | feeds 3/3
05:30:05 == SETTLED KXBTC15M-26DEC040030-30 -> YES | official ... vs target ... | our proxy ... (err ..., 60s)
```

## Data (SQLite, `data/btc15m.sqlite`)

| table | cadence | contents |
|---|---|---|
| `market_snapshots` | 5 s | orderbook best bid/ask (YES & NO), sizes, top-10 book, strike, volume, OI, secs left, composite spot |
| `spot_ticks` | 1 s × exchange | bid/ask/last, top-of-book sizes, depth within 10 bps (Bitstamp), taker buy/sell volume, quote age, ws/rest |
| `composite` | 1 s | mean and median mid across healthy feeds, feed count |
| `markets` | per window | strike, result, official settlement value, **our 60 s proxy** of it |
| `feed_events` | on change | connects, drops, REST fallback, stale/recovered |
| `market_candles`, `spot_candles` | 1 min | backfill |

Market quotes come from the uncached orderbook endpoint (`GET /markets` is CDN-cached
for up to 15 s). `markets.proxy_settle − expiration_value` measures how well the
3-exchange composite tracks BRTI; `btc15m status` reports the bias and mean absolute error.

## Running long-term

Run the recorder on a machine that stays up (cloud containers are reclaimed), e.g.
`nohup btc15m record >> data/recorder.log 2>&1 &` or a systemd/launchd service.
A full day is roughly 17k snapshots and 260k spot rows (~40–60 MB).

## Layout

```
btc15m/
  config.py   db.py   cli.py
  sources/kalshi.py      # public read-only client + parsers
  sources/exchanges.py   # Coinbase / Kraken / Bitstamp websockets + REST fallback
  recorder.py  backfill.py
  features.py model.py evaluate.py fees.py   # Phase 2
  predict.py paper.py backtest.py review.py  # live predictions, paper trading, self-review
  signal.py web.py static/dashboard.html     # BUY/WAIT signal + live dashboard (Funnel Model)
  screenshot.py options.py                   # dashboard: Claude chart reading, Deribit options
  orderflow.py strategy.py                   # Streamlit dashboard: order-flow math, edge signal
dashboard.py requirements.txt .streamlit/    # Streamlit dashboard (streamlit run dashboard.py)
docs/RESEARCH.md                             # what might give an edge, and the evidence
tests/
```


### Graded setups on the candle chart
The Candles & zones chart marks every graded setup where it fired: green ▲ under the candle for a LONG, red ▼ over it for a SHORT, labelled A/B/C (bigger = stronger). A ✓ / ✗ shows whether that 15-minute window then settled the setup's way; a blue ring marks the live setup right now. A mark is placed when a grade first appears in a window, upgrades, or fires again after 3+ minutes. Use the Setups buttons (All / B+ / A / Off) to filter, and hover a marker for details. The Graded setup card is unchanged.


### Round call
The Round call card shows the window's INITIAL call (UP or DOWN, from the market-free model blend at the first prediction with 13+ min left; it never changes) with a confidence rating (HIGH ≥ 70%, MEDIUM ≥ 60%, LOW ≥ 55%, else COIN FLIP). Below it, "Now" updates every 5 s, saying whether the model got stronger, weaker or flipped, with a chart of P(UP) through the 15 minutes and a flip count. The track record shows how often the initial call was right over 7 days, by rating, against the final call and the Kalshi price's own first call.


## Edge upgrades (perp futures, faster data, realistic fills, fee gate, new inputs)

What changed, and how to read it on the dashboard's **Edge checks & inputs** card:

1. **Perpetual futures feed.** The recorder also records the Hyperliquid BTC perp (and OKX as a
   second venue; Binance and Bybit block US users) into `perp_ticks`: quotes, taker flow, book depth,
   funding. Perps usually move before spot. Features: basis to spot, the perp's 10 s lead over spot,
   1-min perp momentum, perp taker flow and book imbalance. Never used for the settlement proxy.
2. **Faster Kalshi data.** Snapshots every 2 s (was 5 s), plus Kalshi's public trades on the active
   market. With a Kalshi API key in `.env` (`BTC15M_KALSHI_KEY_ID`, `BTC15M_KALSHI_KEY_PATH`, see
   `.env.example`) the book streams over the read-only websocket and snapshots run every 1 s.
   `btc15m lag` measures how many seconds Kalshi takes to reprice after BTC moves
   (reports/lag_report.md; also run by the daily cycle).
3. **Realistic fills.** Paper trades and scalps walk the recorded book for size and pay 0.5c of
   slippage per taker leg. Two MAKER scalps rest a bid (no fee) and only fill when public Kalshi
   trades sell through it after the queue ahead, or the book moves through it; their take-profit
   rests as an offer. The Scalps table shows how often resting bids actually filled.
4. **Fee gate.** Every trade (signal, paper, scalps) needs expected profit of at least 1c per
   contract after fees (`BTC15M_MIN_EDGE_AFTER_FEES`).
5. **Implied volatility.** Deribit's DVOL index is recorded every minute and backfilled (90 days),
   giving `iv_ratio` (realised vs implied vol) and `z_iv` (fair value using implied vol).
6. **Event calendar.** FOMC decisions and CPI releases (btc15m/data/events.csv; add your own rows in
   `data/events.csv`) give minutes to / since the next big event, whether it lands inside the window,
   and whether US stocks are trading.
7. **Polymarket.** The matching Polymarket 15-minute BTC Up/Down price is recorded; `poly_gap` is
   how far it is from Kalshi.
8. **Fewer strategies, with statistics.** Ten scalp strategies (was 12), each with profit per
   contract and a 95% interval: PROVEN (whole interval above +1c), LOSING (whole interval below 0;
   it stops trading after 200 trades), otherwise TESTING.
9. **Disagreement bands.** `btc15m train` measures, out-of-sample, who was right when the
   market-free model disagreed with the Kalshi price, by size of disagreement and time left
   (reports/gate_report.md). In edge and model signal modes a BUY needs a band that has proven
   profitable.
10. **Feature gate.** New inputs are added in stages: each group is tested walk-forward with vs
    without it, and only reaches the live models if it lowers log loss with the whole 95% interval
    below zero. Perp and Polymarket need 300+ recorded windows first (about 3 days of recording).
11. **Always on.** `btc15m serve` (Docker / Railway, see above) now runs the full daily cycle every
    24 h. On Railway you can also deploy straight from GitHub: New Project, Deploy from GitHub repo,
    pick THE-FUNNEL-MODEL, set the root directory to `kalshi_btc15m`, add a volume at `/data`.

After pulling: `btc15m backfill --what dvol --days 90`, then `btc15m train`, and restart the
recorder, predictor and web tabs.

### Backtest vs live (`btc15m replay`)
Replays today's rules on the walk-forward out-of-sample history (models trained only on earlier
windows; disagreement bands rebuilt each week from earlier weeks only): the trade signal in each
mode, the paper strategies and the price-only taker scalps, with ask + 0.5c slippage and fees. Next
to each it shows the live result since the upgrade. Runs automatically after `btc15m train` and in
the daily cycle; written to reports/performance.md and the dashboard's **Backtest vs live** card.
Order-flow checks, maker fills and perp/Polymarket inputs cannot be replayed (no 1-minute history),
so those strategies appear under "live only".
