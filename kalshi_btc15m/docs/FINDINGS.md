# Findings (2026-12-04, 90 days of KXBTC15M)

Data: 8,537 settled windows (2026-09-05 → 2026-12-04), 116,558 decision rows from 1-min
Kalshi + exchange candles, plus live 5 s recording since 05:21 UTC. Walk-forward evaluation:
10 weekly test blocks, each predicted by models trained only on earlier data (1 h embargo).

## 1. Nothing beats the market price

Log loss vs the Kalshi mid (negative = better), 95% CI from resampling whole windows:

| model | Δ log loss | verdict |
|---|---|---|
| market_cal (recalibrated price) | −0.00013 [−0.00071, +0.00043] | tie |
| lr (all features) | +0.00029 [−0.00051, +0.00108] | tie |
| lgbm_resid (market + learned corrections) | +0.00043 [−0.00072, +0.00159] | tie |
| lgbm (from scratch) | worse, significant | overfits |
| baseline (Brownian motion with settlement averaging) | +0.021 | worse |

The CIs rule out any edge larger than ~0.1% log loss. Every threshold strategy built on the
baseline lost money after fees, even though it *expected* +3 to +9¢ per contract.
Expected edge without realised edge is the signature of overconfidence vs the market.

## 2. Ideas tested and rejected (out of sample)

| idea | result |
|---|---|
| Supply/demand zones & S/R | No published evidence for intraday BTC; not pursued beyond the research review |
| Favourite–longshot bias (strong on Kalshi overall) | Not present in KXBTC15M: calibration gaps ≤ 1 pt at the extremes |
| "YES overpriced at 35–75¢" | Real in-sample, but it tracks the BTC trend (+3 pts in an up month, −2 to −6 in down months) and flips sign, so it can't be used in advance |
| 1 h / 4 h / 24 h trend (time-series momentum) | Made models slightly worse |
| Time-of-day / weekend | Removing them changed nothing |
| Kalshi lagging spot | Kalshi moves within the same 5 s as spot (corr 0.69). Later catch-up is ≈0 (0.02–0.05, within noise) |

## 3. Still open (needs live data; checked automatically by `btc15m review`)

* **Order flow / book imbalance**: recorded per second since day 1; the review tests them with
  window-clustered CIs once 50+ windows exist. An `lgbm_live` model trains automatically at 500
  live windows (~5 days).
* **Final minute**: backfill has no data inside the last 60 s; live 5 s data does. The
  averaging maths is exact there, but the Kalshi book is usually empty by then.
* **Sub-5-second lag**: the recorder samples every 5 s. A speed edge, if any, would need faster
  data (and fast execution, which this project deliberately doesn't have).

## 4. Holes found and fixed

1. New window missed for ~35 s after each close (CDN-cached listing) → schedule of upcoming windows.
2. Volatility from 3 bars gave P=0.000 vs market 0.245 → minimum bars, range-vol blend, 3 h warm start.
3. Grade B despite huge disagreement with the market → disagreement penalty, grade capped at C.
4. Two predictor processes double-logged (SIGINT ignored in background) → signal handlers + lock.
5. 2,064 September windows stored without prices (historical candle format differs) → parser fixed, re-downloaded.
6. Bitstamp momentarily crossed book → feed falsely marked down → crossed updates ignored.
7. Regime shift: today's volatility was 3–4× the training range, so tree models extrapolated
   (lgbm_resid 8–18 pts below market) → scale-free vol features + out-of-distribution guard
   (grade D, no paper trades).
8. Proxy vs BRTI error +$2–4 (Kraken ~$9 high, Coinbase ~$5 low, ~2 s timing) → exchange weights and
   time offset learned from official settlements once 30 windows exist.
9. Misleading signal statistics from correlated rows → window-clustered CIs.

## Bottom line

On this data the market price is the best available probability. The live predictor uses it
as the champion, and grades confidence around it. A model replaces it only once one beats it
out of sample with a CI below zero. More accuracy can come from new *information*
(order flow, if it validates), not from re-fitting the same features.

## Confidence-based signal (dashboard default)

Rule: buy the predicted side when P(side) >= 75%, every estimate agrees, spread <= 4c, ask <= 92c,
90-840 s left; first signal per window. Out-of-sample, 6,581 windows:

| rule | signals | win rate | avg price | P&L per contract after fees [95% CI] |
|---|---|---|---|---|
| conf >= 75%, ask <= 92c | 6,049 | 80.8% | 81.4c | -1.58c [-2.49, -0.59] |
| conf >= 75%, ask <= 85c | 5,269 | 79.2% | 79.9c | -1.74c [-2.80, -0.62] |
| conf >= 85%, ask <= 92c | 4,525 | 88.3% | 88.6c | -1.02c [-2.00, -0.06] |

A high hit rate is not profit: the win rate matches the price paid, and the fee makes it negative.
