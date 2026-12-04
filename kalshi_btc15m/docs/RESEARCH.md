# What could give an edge on KXBTC15M (research notes, 2026-12-04)

## The target is edge vs price, not hit rate

A model that buys 95¢ favourites "hits" 95% of the time and can still lose money.
The only test that matters: **does P(model) − ask − fee > 0 on average, out of sample?**
Phase 2 reports Brier score and log loss against the market's own mid. Phase 3 reports P&L
after fees, with confidence intervals. Hit rate is shown but never optimised for.

## Ranked candidate signals

| # | Idea | Evidence | How we test it |
|---|------|----------|----------------|
| 1 | **Settlement mechanics** – strike is the *previous 60 s BRTI average*, and the payoff is a 60 s average, not the closing price. Inside the final minute part of the average is already fixed, so the remaining variance is much smaller than spot-based intuition suggests. | Contract rules (primary source). Exact maths, not empirical. | Baseline model prices the average directly: Brownian motion with an averaging window, plus the already-observed part of the window. Compare against a naive lognormal on spot. |
| 2 | **Volatility estimate quality** – the fair price is mostly distance / (σ·√time). A better short-horizon σ is a better price. | Standard option-pricing result; realized vol from high-frequency data beats close-to-close. | Realized vol from 1 s composite (1/5/15 min), Parkinson/Garman-Klass from bars, HAR-style blend, intraday seasonality (time of day, US open). |
| 3 | **Order-flow imbalance (OFI) and book imbalance** on spot exchanges | Mixed but real. OFI Granger-causes BTC returns more than the reverse. Imbalance features predictive across crypto assets; spreads reduce predictability. At 1–10 s horizons simple momentum sometimes beats OFI. | Taker buy−sell volume (recorded per second per exchange), top-of-book and 10 bp depth imbalance. Lags of 5–60 s. |
| 4 | **Favourite-longshot bias** on Kalshi | Strong: 300k+ Kalshi contracts. Cheap contracts lose far more than fair; expensive ones earn small positive returns. Bias appears to be shrinking. | Calibration plot of the market mid itself on settled windows: are 5¢ contracts winning less than 5% of the time? A calibration correction alone may beat the raw price. |
| 5 | **Lead-lag across venues** – perpetual futures and offshore venues tend to lead US spot | Futures lead on most days, but the lead is weaker than 4–5 years ago. Some studies find spot dominant. | Cross-exchange lead-lag among our 3 feeds now. A perp feed (needs a new allowed host) is a candidate later. |
| 6 | **Kalshi's own book** – YES/NO depth imbalance, spread, quote staleness vs spot | Plausible; the market may lag fast spot moves by seconds. | Features from `book_json`; "spot moved but Kalshi mid hasn't" lag feature. |
| 7 | **Supply/demand zones, support/resistance** | Weak. No peer-reviewed test of S/D zones; no intraday-BTC evidence. Strongest support (Osler, NY Fed) is for *published* FX levels, often explained by order clustering, not prediction. | Included only as a falsifiable feature (distance to recent swing highs/lows, round-number distance). Kept only if it improves out-of-sample log loss. |

## Realism

* 15-minute BTC direction is close to a coin flip at the open. Most information is in
  distance-to-strike vs volatility, which the market already prices. Expect any edge to be
  small and concentrated in specific situations (late in the window, after fast moves, at
  extreme prices).
* Fees are largest at 50¢ (1.75¢/contract) and the spread is ~0.1–1¢. An edge has to clear both.
* With ~90 windows/day, separating a 1–2% edge from noise takes weeks of data. Backtests
  will report confidence intervals, and use walk-forward splits only.

## Sources
* Bürgi, Deng & Whelan, "Makers and Takers: The Economics of the Kalshi Prediction Market" — https://www.ucd.ie/economics/t4media/WP2025_19.pdf ; https://www.ifo.de/DocDL/cesifo1_wp12122.pdf
* OFI and BTC price crashes — https://link.springer.com/article/10.1007/s11156-023-01148-1
* Explainable Patterns in Cryptocurrency Microstructure (2026) — https://arxiv.org/abs/2602.00776
* OFI vs momentum at 1–10 s — https://export.arxiv.org/pdf/2312.16190v1
* Osler, support/resistance in FX (NY Fed) — https://www.newyorkfed.org/medialibrary/media/research/epr/00v06n2/0007osle.html
* Price discovery in crypto markets (2025) — https://arxiv.org/abs/2506.08718
