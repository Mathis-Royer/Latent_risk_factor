# Risk models on every tradable stock: results

> Measured on the daily file as it was before 229 failed companies were added to it (26 December 2026, afternoon). Not run again.

26 December 2026, corrected the same day (missing companies, section 9). Question: which model best forecasts how thousands
of American stocks move together, does it make better portfolios, and what should be learned, deduced or fixed in advance?
Rules, data and all the development trials: [protocol.md](protocol.md). Explanations given in sections 3 to 6:
[checks.py](checks.py).

## Answer
1. **Best forecast: an attention network without a latent layer.** Over 2014-2026 its error is 0.1848 against 0.2096 for the
   linear model (t = -14) and 0.2264 for PCA. Same sign in the three periods and on companies it had never met.
2. **A latent layer does not help.** Run for run, it loses more than half of that gain. The textbook VAE is the worst model
   of all, behind PCA.
3. **The better forecast pays only when the portfolio sells short**: 9 to 16 % less volatility than with the linear model for
   the same expected gain on known signals, 5 % on random ones. Long only, near an index: nothing. For the project's own
   aim, a balanced long-only portfolio, the linear model holds as many independent bets (19.4 against 18.4); PCA holds a
   third fewer (12.8).
4. **No portfolio beats the index after costs.** The four public signals used here earned nothing, even before costs, and
   between 2014 and 2026 the market was the only source of risk that was well paid. A risk model lowers the risk taken for a
   given gain; it does not create the gain.
5. **Learned, deduced or fixed? All three.** Who moves with whom is learned, the weights of the portfolio are deduced, the
   rest is fixed. Learning everything was tested: never better, and it can fail badly.

## 1. What was trained
Thirty final models (linear and attention three times for each of the three periods, four other networks once), after 26
development settings judged on 2010-2013. They see every tradable stock of the files (758 in 1998, 3,267 in 2026; most of
the companies that died are missing, section 9), every year since 1997, and batches of 8 dates x 512 stocks.
Cloud cost: 9.30 dollars.

| Asked for | Done | What it changed (error on 2010-2013, where it was chosen) |
|---|---|---|
| More stocks | From 500 to all the tradable ones | **The main gain.** Learning from the 500 most traded only costs 0.023 on these same 500 |
| More years | From 1997 | Nothing: 0.1801 when learning from 2004-2009 only, 0.1799 from 1997 |
| Bigger batches | 2 x 256 to 8 x 512 | 0.1914 to 0.1799. Longer (10,000 steps) or wider: nothing more |
| Time scale | Monthly, weekly, daily, half-days | 0.2210, 0.2113, 0.2004, 0.1977 (linear model). Each step gains less |
| Stocks under 1 dollar | Kept | 14 of 2,757 per date, 0.0 to 0.3 % of the portfolios: no effect |

## 2. The backtest, repaired
| Defect | Now |
|---|---|
| Decision and trade at the same close | Trade at the next close |
| Stocks chosen on a list up to 20 days old: dead companies could be bought | List renewed every 5 days; nothing is bought that did not trade that day |
| A company that stops trading stayed frozen at its last price | Sold at its last price, minus 30 % when it was failing (Shumway, 1997) |
| Same cost for all, 0.1 %, and free short sales | 0.03 % to 1.5 % with the volume and the price of the stock; fee on short sales |
| Daily moves cut at 60 % in the account | Real moves; the errors of the vendor are recognised and count as zero |
| Funds, inverse notes, preferred shares and debts treated as companies | 174 instruments listed and left out, and a guard against anything that moves against the market |
| A few figures, not always the same | Every figure for every model, every portfolio, every period (section 5) |

Tests: `tests/unit/test_risknet_backtest.py` and `tests/unit/test_build_market.py`. Outside check: our index, weighted by
dollars traded, earned 14.9 % a year on average against 14.1 % for the official American market until October 2026,
correlation 0.98.

**Funds and false moves were found late, by reading the largest daily gains and losses of the first final accounts.** From 2022
on, the long-only portfolios held 4 to 14 % of funds and inverse notes: one of them, which rises when gold miners fall, passed
for a source of diversification and cost the balanced portfolio 13 points of return on its own. Everything after the
trainings was computed again. The forecasts did not move (0.0002 of error); the balanced portfolio of the linear model went from 3.6 % to
5.9 % a year. **A long-only portfolio that looks for low risk goes straight to the errors of the data.**

## 3. Which model forecasts best
Error per stock and day over the next 63 days, 161 decisions, 2,830 stocks on average; lower is better. "Never met": companies
kept out of every training.

| Model | Runs | Error | One run | Never met | Against linear (t) | 2014-17 | 2018-21 | 2022-26 |
|---|---|---|---|---|---|---|---|---|
| **attention, no latent layer** | 3 | 0.1848 | 0.1904 | 0.2391 | -0.0248 (-14.0) | -0.0194 | -0.0260 | -0.0284 |
| everything learned | 1 | 0.1991 | 0.1991 | 0.2512 | -0.0106 (-3.2) | -0.0054 | -0.0174 | -0.0092 |
| VAE with 64 daily risks | 1 | 0.2008 | 0.2008 | 0.2451 | -0.0089 (-5.4) | -0.0108 | -0.0041 | -0.0113 |
| attention with a latent layer | 1 | 0.2018 | 0.2018 | 0.2473 | -0.0078 (-4.3) | -0.0105 | -0.0096 | -0.0041 |
| linear | 3 | 0.2096 | 0.2097 | 0.2520 |  | | | |
| PCA | 1 | 0.2264 | 0.2264 | 0.2638 | +0.0168 (+10.5) | +0.0137 | +0.0132 | +0.0223 |
| shrinkage | 1 | 0.2286 | 0.2286 | 0.2638 | +0.0189 (+17.4) | +0.0160 | +0.0191 | +0.0213 |
| textbook VAE | 1 | 0.2972 | 0.2972 | 0.3108 | +0.0876 (+21.2) | +0.0769 | +0.0825 | +0.1009 |

- **Run for run**, the attention network keeps its lead: 0.0209 on the linear model (t = 9.9), 0.0127 on the network with a
  latent layer (t = 6.3), 0.0120 on the VAE with daily risks (t = 6.8), 0.0105 on the network that learns everything (t = 3.5).
- **A modern VAE beats the linear model and PCA**, but thanks to its attention layers: the same network without the latent
  layer does better.
- **Averaging runs matters.** One run of the attention network: 0.1904; three averaged: 0.1848. Ten should gain about 0.002
  more (extrapolated).
- **Why the latent layer loses: it erases the close links.** Take the ten stocks that each model finds most like a given
  stock, and measure how much they really moved together afterwards, market removed: 0.305 for the attention network, 0.295
  for the linear model, 0.292 with a latent layer, 0.287 for the VAE with daily risks, 0.286 for PCA, 0.104 for the textbook
  VAE. 64 shared risks cannot hold hundreds of small groups. In the textbook VAE only 2 of the 64 survive: each exposure of
  each stock has to be paid for, and one quarter of returns does not repay it.
- **Why learning everything loses: the general level of common risk.** It has one value per quarter, hence fewer than a
  hundred independent examples. The network that learns it misses it by 0.135 on average, against 0.095 for the linear model
  that simply prolongs the past. With the linear model's level imposed, its error falls from 0.2003 to 0.1963.

## 4. Where the advantage of the network comes from
Measured on 25 separate quarters (`checks.py why`).
- **Not from the level of risk.** With the linear model's level imposed on the network, the gain is the same: 0.0253 against
  0.0254. The two models differ only on who moves with whom.
- **From better neighbours** (figures in section 3). For JPMorgan the linear model still ends with an insurer, the network
  only finds banks and brokers.
- **It generalises.** On companies never met the gain is 0.0133, against 0.0145 on as many companies met.
- **Little is left to gain on the level.** Knowing the general level of the next quarter in advance would lower the error from
  0.1846 to 0.1819.

## 5. Portfolios: every figure
**Risk.** Volatility for the same expected gain against the linear model, and number of independent bets really held (t in
brackets).

| Model | Known signals | Random signals | Mixed signal | 200 stocks | Near the index | Bets, balanced | Bets, prudent | Bets, hedged |
|---|---|---|---|---|---|---|---|---|
| **attention, no latent layer** | -15.6 % (-13.8) | -4.6 % (-15.3) | -12.0 % (-12.9) | -9.0 % (-7.5) | -0.8 % (-0.8) | 18.4 (-1.8) | 11.0 (-5.1) | 26.0 (+4.4) |
| everything learned | -12.5 % (-12.2) | -3.3 % (-10.6) | -8.9 % (-10.1) | -4.7 % (-3.3) | +1.6 % (+1.6) | 16.8 (-2.3) | 9.9 (-7.5) | 26.3 (+4.0) |
| VAE with 64 daily risks | -11.9 % (-14.4) | -1.8 % (-5.8) | -6.6 % (-5.6) | -9.9 % (-7.2) | +3.0 % (+4.2) | 18.8 (-1.0) | 11.4 (-4.8) | 24.8 (+1.4) |
| attention with a latent layer | -11.4 % (-15.8) | -2.1 % (-6.8) | -7.9 % (-9.8) | -9.1 % (-6.6) | +1.8 % (+1.9) | 18.3 (-1.8) | 10.9 (-3.8) | 25.5 (+2.8) |
| linear |  |  |  |  |  | 19.4 | 12.9 | 24.0 |
| PCA | +14.4 % (+11.7) | +0.9 % (+3.6) | +7.2 % (+6.0) | -4.9 % (-2.9) | +5.0 % (+6.1) | 12.8 (-7.3) | 7.2 (-13.6) | 22.8 (-2.0) |
| shrinkage | +9.6 % (+11.8) | +4.2 % (+14.5) | +3.8 % (+3.9) | -4.2 % (-2.9) | +4.2 % (+6.6) | 14.7 (-5.5) | 8.5 (-10.4) | 22.8 (-2.3) |
| textbook VAE | +94.7 % (+32.2) | +9.0 % (+15.3) | +104.7 % (+22.4) | +39.3 % (+8.8) | +38.6 % (+19.1) | 17.8 (-3.4) | 14.2 (+2.5) | 12.1 (-12.7) |

- Directly against PCA, the attention network takes 18 % less risk on the mixed signal (t = -15.6), 4 % less with 200 stocks
  (t = -3.2) and 6 % less near the index (t = -5.5). Signs hold in the three periods.
- **Promises kept?** Volatility seen divided by volatility promised, hedged portfolio: linear 1.13, attention 1.17, PCA 1.65,
  textbook VAE 3.36. Balanced portfolio: 0.86, 0.79, 1.05, 1.22.
- **Long only, the network spreads the risk a little less well than the linear model**: more of it comes from the market (49 %
  against 42 % in the prudent portfolio, 22 % against 16 % in the balanced one).

**Accounts** from 5 March 2014 to 24 December 2026, after costs. Treasury bills paid 2.0 % a year.

| Portfolio | Model | Return % | Volatility % | Sharpe [95 %] | Largest fall % | Worst quarter % | Market beta | Stocks | Traded a year | Costs %/year | Lost on failures %/year |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | index | 13.3 | 20.5 | 0.61 [0.10, 1.15] | 36 | -12 | 1.00 | 1202 | 0.6 | 0.03 | 0.00 |
| reference | equal weight | 8.8 | 20.9 | 0.41 [-0.13, 0.96] | 42 | -12 | 0.94 | 2882 | 0.9 | 0.23 | 0.02 |
| hedged | PCA | -0.4 | 2.0 | -1.19 [-1.70, -0.66] | 16 | -3 | -0.00 | 2490 | 10.2 | 2.62 | 0.00 |
| hedged | shrinkage | -0.7 | 2.1 | -1.29 [-1.79, -0.78] | 18 | -3 | -0.00 | 2526 | 9.9 | 2.77 | 0.01 |
| hedged | linear | -0.7 | 2.0 | -1.38 [-1.96, -0.80] | 18 | -3 | 0.00 | 2548 | 9.5 | 2.77 | 0.01 |
| hedged | attention | -0.8 | 1.7 | -1.68 [-2.27, -1.10] | 18 | -3 | 0.00 | 2532 | 9.5 | 2.66 | 0.01 |
| hedged | attention + latent | -0.9 | 1.8 | -1.60 [-2.24, -1.01] | 18 | -3 | 0.01 | 2515 | 9.9 | 2.62 | 0.00 |
| hedged | VAE, daily risks | -0.6 | 1.9 | -1.41 [-2.02, -0.83] | 16 | -3 | 0.01 | 2506 | 10.1 | 2.64 | 0.00 |
| hedged | everything learned | -0.8 | 1.8 | -1.61 [-2.20, -1.03] | 17 | -3 | 0.00 | 2533 | 9.6 | 2.72 | 0.00 |
| hedged | textbook VAE | 1.3 | 5.0 | -0.12 [-0.58, 0.38] | 14 | -5 | 0.00 | 2520 | 9.7 | 2.74 | 0.00 |
| hedged, 200 stocks | PCA | -0.2 | 5.2 | -0.40 [-0.96, 0.18] | 22 | -8 | -0.02 | 481 | 14.9 | 2.12 | 0.01 |
| hedged, 200 stocks | shrinkage | -1.6 | 7.3 | -0.46 [-0.96, 0.07] | 35 | -10 | -0.04 | 471 | 14.9 | 2.56 | 0.01 |
| hedged, 200 stocks | linear | -1.7 | 7.5 | -0.47 [-1.00, 0.06] | 36 | -14 | -0.01 | 460 | 14.8 | 2.69 | 0.00 |
| hedged, 200 stocks | attention | 0.4 | 5.6 | -0.26 [-0.83, 0.30] | 21 | -7 | -0.00 | 462 | 14.6 | 2.28 | 0.00 |
| hedged, 200 stocks | attention + latent | -0.3 | 5.5 | -0.40 [-0.95, 0.12] | 23 | -9 | 0.01 | 468 | 14.7 | 2.15 | 0.00 |
| hedged, 200 stocks | VAE, daily risks | -0.7 | 5.6 | -0.45 [-1.02, 0.11] | 28 | -11 | 0.01 | 476 | 14.8 | 2.13 | 0.00 |
| hedged, 200 stocks | everything learned | 0.3 | 5.9 | -0.26 [-0.77, 0.28] | 19 | -7 | -0.00 | 460 | 14.6 | 2.40 | 0.00 |
| hedged, 200 stocks | textbook VAE | 2.6 | 11.9 | 0.11 [-0.40, 0.61] | 34 | -21 | -0.03 | 472 | 14.5 | 2.39 | 0.00 |
| near the index | PCA | 10.0 | 20.6 | 0.47 [-0.05, 1.02] | 40 | -12 | 0.98 | 384 | 7.0 | 0.59 | 0.00 |
| near the index | shrinkage | 10.0 | 20.4 | 0.47 [-0.05, 1.03] | 40 | -12 | 0.97 | 409 | 6.9 | 0.59 | 0.00 |
| near the index | linear | 10.0 | 20.5 | 0.47 [-0.04, 1.02] | 40 | -12 | 0.98 | 395 | 6.8 | 0.53 | 0.00 |
| near the index | attention | 10.3 | 20.4 | 0.49 [-0.03, 1.03] | 40 | -12 | 0.98 | 353 | 7.0 | 0.51 | 0.00 |
| near the index | attention + latent | 10.3 | 20.4 | 0.48 [-0.03, 1.04] | 40 | -13 | 0.97 | 340 | 7.1 | 0.51 | 0.00 |
| near the index | VAE, daily risks | 9.9 | 20.4 | 0.47 [-0.05, 1.02] | 41 | -12 | 0.97 | 347 | 7.1 | 0.54 | 0.00 |
| near the index | everything learned | 10.5 | 20.4 | 0.49 [-0.02, 1.04] | 39 | -13 | 0.97 | 336 | 7.0 | 0.50 | 0.00 |
| near the index | textbook VAE | 9.0 | 20.9 | 0.42 [-0.12, 0.99] | 44 | -12 | 0.96 | 431 | 7.0 | 0.78 | 0.00 |
| prudent | PCA | 5.7 | 10.6 | 0.38 [-0.21, 1.06] | 31 | -9 | 0.40 | 170 | 3.2 | 0.39 | 0.00 |
| prudent | shrinkage | 5.5 | 10.5 | 0.37 [-0.21, 1.04] | 32 | -11 | 0.38 | 161 | 3.2 | 0.36 | 0.00 |
| prudent | linear | 5.6 | 9.7 | 0.40 [-0.18, 1.11] | 33 | -15 | 0.31 | 120 | 3.6 | 0.34 | 0.00 |
| prudent | attention | 7.0 | 9.8 | 0.53 [-0.07, 1.27] | 33 | -15 | 0.33 | 118 | 3.8 | 0.33 | 0.00 |
| prudent | attention + latent | 7.5 | 10.0 | 0.58 [-0.03, 1.30] | 33 | -15 | 0.34 | 121 | 4.0 | 0.35 | 0.00 |
| prudent | VAE, daily risks | 6.7 | 9.8 | 0.50 [-0.10, 1.23] | 33 | -14 | 0.33 | 124 | 3.8 | 0.35 | 0.00 |
| prudent | everything learned | 7.8 | 10.3 | 0.59 [-0.02, 1.32] | 34 | -16 | 0.36 | 106 | 4.0 | 0.31 | 0.00 |
| prudent | textbook VAE | 6.9 | 10.8 | 0.48 [-0.11, 1.17] | 32 | -11 | 0.26 | 115 | 3.7 | 0.28 | 0.00 |
| balanced | PCA | 4.0 | 12.2 | 0.22 [-0.35, 0.85] | 31 | -12 | 0.38 | 80 | 3.1 | 0.37 | 0.00 |
| balanced | shrinkage | 3.1 | 12.2 | 0.15 [-0.40, 0.76] | 32 | -10 | 0.36 | 69 | 2.9 | 0.32 | 0.00 |
| balanced | linear | 5.9 | 11.1 | 0.40 [-0.09, 0.93] | 23 | -8 | 0.22 | 51 | 3.3 | 0.26 | 0.00 |
| balanced | attention | 4.8 | 11.3 | 0.30 [-0.20, 0.84] | 25 | -11 | 0.26 | 59 | 3.4 | 0.29 | 0.00 |
| balanced | attention + latent | 4.6 | 12.0 | 0.27 [-0.34, 0.97] | 39 | -27 | 0.29 | 62 | 4.2 | 0.33 | 0.00 |
| balanced | VAE, daily risks | 5.1 | 11.4 | 0.32 [-0.16, 0.90] | 28 | -9 | 0.28 | 67 | 4.0 | 0.35 | 0.00 |
| balanced | everything learned | 5.0 | 12.6 | 0.29 [-0.22, 0.91] | 35 | -19 | 0.30 | 57 | 3.8 | 0.25 | 0.00 |
| balanced | textbook VAE | 6.6 | 12.7 | 0.41 [-0.12, 1.03] | 30 | -7 | 0.19 | 49 | 4.1 | 0.28 | 0.00 |

- **Index and Treasury bills do better than the balanced portfolio.** 54 % of index and 46 % of bills had the same volatility
  as the balanced portfolio of the linear model (11.1 %), earned 8.5 % a year instead of 5.9 %, and fell 21 % at worst instead
  of 23 %. With hindsight, the best mix of the two reaches a Sharpe ratio of 0.63 against 0.61 for the index alone. The gap
  dates from 2023: 100 dollars placed in March 2014 had become 159 and 162 at the end of 2022, then 209 and 284.
- **The Sharpe ratio does not rank the models.** The textbook VAE has the best one in both hedged portfolios because its hedges
  fail: 5.0 % of volatility instead of 2.0 % for the same costs, and the common risks it lets through were slightly paid.
- **Differences of Sharpe ratio prove little.** Against the index, the interval leaves zero aside only for the portfolios kept
  near it, which do worse (-0.13 for the attention network, -0.23 to -0.02); elsewhere it is about 0.5 wide on each side.
  The prudent portfolio does better with the network than with the linear model (+0.14, 0.01 to 0.30), but its volatility,
  the only thing it seeks, is the same (9.8 % against 9.7 %).

Return / volatility / Sharpe ratio / largest fall by period:

| Portfolio | Model | 2014-2017 | 2018-2021 | 2022-2026 |
|---|---|---|---|---|
| reference | index | 10.4 / 13.5 / 0.80 / 21 | 18.8 / 23.1 / 0.80 / 36 | 11.2 / 22.7 / 0.40 / 32 |
| reference | equal weight | 7.6 / 14.6 / 0.57 / 25 | 13.4 / 25.2 / 0.57 / 42 | 6.0 / 21.2 / 0.19 / 25 |
| hedged | linear | -3.2 / 1.5 / -2.13 / 12 | -1.1 / 2.1 / -1.18 / 7 | 1.5 / 2.1 / -1.16 / 7 |
| hedged | attention | -3.3 / 1.3 / -2.51 / 12 | -1.6 / 1.8 / -1.65 / 8 | 1.7 / 1.8 / -1.28 / 3 |
| hedged | PCA | -2.1 / 1.5 / -1.39 / 9 | -1.4 / 2.2 / -1.25 / 10 | 1.8 / 2.1 / -1.05 / 4 |
| hedged, 200 stocks | linear | -1.6 / 5.7 / -0.24 / 13 | -0.3 / 6.6 / -0.22 / 14 | -3.1 / 9.1 / -0.74 / 36 |
| hedged, 200 stocks | attention | -0.0 / 3.8 / 0.01 / 7 | -1.3 / 5.2 / -0.51 / 12 | 2.2 / 6.9 / -0.23 / 18 |
| hedged, 200 stocks | PCA | -0.5 / 4.1 / -0.10 / 10 | -2.9 / 5.3 / -0.79 / 21 | 2.2 / 5.7 / -0.29 / 12 |
| near the index | linear | 5.9 / 13.8 / 0.48 / 24 | 14.7 / 23.3 / 0.65 / 40 | 9.6 / 22.4 / 0.34 / 28 |
| near the index | attention | 6.6 / 13.7 / 0.53 / 24 | 14.7 / 23.2 / 0.65 / 40 | 9.8 / 22.3 / 0.35 / 27 |
| near the index | PCA | 5.5 / 14.0 / 0.45 / 25 | 14.4 / 23.5 / 0.63 / 40 | 10.2 / 22.4 / 0.37 / 27 |
| prudent | linear | 7.3 / 7.0 / 1.04 / 14 | 4.4 / 13.1 / 0.29 / 33 | 5.1 / 8.2 / 0.16 / 15 |
| prudent | attention | 9.2 / 7.0 / 1.29 / 11 | 5.0 / 13.2 / 0.33 / 33 | 6.8 / 8.2 / 0.35 / 12 |
| prudent | PCA | 6.9 / 7.8 / 0.89 / 16 | 7.0 / 13.9 / 0.46 / 31 | 3.6 / 9.4 / -0.00 / 18 |
| balanced | linear | 4.5 / 8.9 / 0.54 / 18 | 8.3 / 13.8 / 0.54 / 23 | 5.2 / 10.0 / 0.15 / 17 |
| balanced | attention | 6.5 / 8.2 / 0.80 / 20 | 5.3 / 14.6 / 0.33 / 25 | 3.2 / 10.3 / -0.04 / 17 |
| balanced | PCA | 3.7 / 9.6 / 0.42 / 25 | 6.6 / 14.9 / 0.41 / 31 | 2.3 / 11.5 / -0.10 / 23 |

Sharpe ratio under other hypotheses:

| Portfolio | Model | Base | No cost | Double cost | Failures lose all | Trade at the close of the decision |
|---|---|---|---|---|---|---|
| reference | index | 0.61 | 0.61 | 0.61 | 0.61 | 0.61 |
| hedged | linear | -1.38 | 0.04 | -2.64 | -1.38 | -1.33 |
| hedged | attention | -1.68 | -0.11 | -3.04 | -1.69 | -1.62 |
| hedged, 200 stocks | linear | -0.47 | -0.11 | -0.82 | -0.47 | -0.43 |
| hedged, 200 stocks | attention | -0.26 | 0.15 | -0.66 | -0.26 | -0.29 |
| near the index | linear | 0.47 | 0.50 | 0.44 | 0.47 | 0.47 |
| near the index | attention | 0.49 | 0.51 | 0.46 | 0.49 | 0.49 |
| prudent | linear | 0.40 | 0.43 | 0.36 | 0.40 | 0.42 |
| prudent | attention | 0.53 | 0.57 | 0.50 | 0.53 | 0.55 |
| balanced | linear | 0.40 | 0.42 | 0.37 | 0.40 | 0.42 |
| balanced | attention | 0.30 | 0.32 | 0.27 | 0.30 | 0.31 |

## 6. Why a better forecast does not give a better return
- **The signals are empty.** Without any cost, the hedged portfolios have a Sharpe ratio between -0.14 and 0.13, except the
  VAE's. A better hedge of a signal that earns nothing earns nothing, and costs 2.7 % a year.
- **Balance was not paid.** Outside check with public data only (`checks.py balance`): the five classical sources of risk of
  the French library (market, size, value, profitability, investment) held at equal risk had a Sharpe ratio of 1.16 between
  1995 and 2013 and of 0.17 between 2014 and 2026, before costs. The market alone went from 0.44 to 0.69. The balanced
  portfolio met the one regime where only the market paid; nothing says that it will last, nor that it will end.

## 7. Learned, deduced or fixed
Rule that fits everything measured here: **learn what has millions of examples, deduce what has a formula, fix what has
fewer than a hundred examples or defines the goal.** One quarter gives 4 million pairs of stocks, but a single value of the
general level of risk.

| Quantity | Choice | Evidence |
|---|---|---|
| Who moves with whom | Learned | 0.025 of error; 82 to 87 % of the weight goes to the neighbours that the network found |
| Weight of each past window, for correlations (18) and volatilities (18) | Learned | Same weights in every run and every period. Volatility: error 16 % below the best usual average (252 days), but t = -1.9 only |
| General level of common risk | Two learned numbers applied to the past level | Read from the state of the market, the whole advantage is lost on 2010-2013 |
| Weight of each past day | Fixed | Learned: same error for 2.5 times the cost |
| Weights of the portfolio, number of stocks | Deduced by optimisation | Exact once the risk is known. A network that chooses the weights was not tried again: the earlier attempt proved nothing either way |
| Universe, holding period, limit per stock, size of the risk, costs | Fixed | They define the goal, or have one example per quarter. 60 days rather than 20 was chosen on 2010-2013: it halves the costs |
| Error, test periods, thresholds | Fixed before looking | Otherwise the test is learned too |

## 8. Ideas that do not hold
- **Every share, tradable or not.** Below 1 million dollars a day a trade costs more than 0.5 % and prices are stale. Every
  tradable share, penny stocks included: yes.
- **All periods, for judging.** Before 2009 the files have none of the companies that died: good enough to learn correlations,
  not to judge returns. Returns are now judged on a file that keeps the dead ([docs/signal](../signal/INDEX.md)).
- **Hourly prices.** Going from days to half-days gains 0.0027, eight times less than using all the stocks. They would only help
  a portfolio held for a few days, with higher costs.
- **Learning everything**, and **the textbook VAE**: section 3.
- **A hedged portfolio of 2,500 names on public signals.** It costs 2.7 % a year and earns nothing before costs.

## 9. Limits
- **Most companies that failed are missing after 2013 too**, which was found after this page was written: 29 % of them are in
  the daily file between 2014 and 2024 ([findings](../../data/findings.md)). Measured on a base that keeps them, this
  flatters the most volatile stocks by 7.6 % a year and the equal-weight reference by 2.3 %, but the index and the calmest
  stocks by 0.2 % only: the conclusions on the index, the prudent and the balanced portfolios hold. The hedged portfolios
  are slightly penalised instead: they could not sell short the companies that failed.
- The prices were repaired once more after the trainings (15,533 daily returns, checked month by month against a second
  source). The accounts of sections 5 and 6 are those of the repaired prices: over the whole period, no return moved by more
  than 0.1 % a year, no Sharpe ratio by more than 0.015. The portfolios themselves were not computed again.
- The years 2014-2026 had been looked at in earlier work with other models. Only data after 26 December 2026 can confirm.
- Four networks have a single run per period. The latent layer was tried with 64 risks only; with more, it should come closer
  to the network without it (expected, not tested).
- The models learned on the first version of the market file, where 0.2 % of the examples were not companies.
- The four signals are public and simple. Nothing here says what a good signal would earn.
- The cost model is a rule of thumb by volume and price, without the effect of large orders: valid for a few million dollars,
  not for hundreds.
- The recurrent network that rewrites eigenvalues was tested in a simplified version only.

## 10. Recommendation
1. **Balanced long-only portfolio, the project's own aim: keep the linear model.** 252 learned numbers against 22,714, a
   laptop, the same number of independent bets. Deep learning adds nothing measurable there.
2. **Portfolio that sells short: the attention network without a latent layer**, average of 5 to 10 runs.
3. **Stop working on the risk model.** Knowing the general level of risk in advance would only gain 0.003. What is missing is a
   signal that earns more than it costs to trade. It has to be judged alone, before costs, then after.
4. Follow both models on paper from 26 December 2026: these are the only years that nobody has seen.

## 11. Run it again
```
python scripts/build_monthly.py                                           # the reference that repairs the prices
python scripts/build_market.py                                            # from data/tiingo_v2, one minute
modal run scripts/modal_risknet.py ...                                    # trainings in the cloud, see its header
python scripts/evaluate_risknet.py measure --before 2014 --end 2018       # then 2018 2022 and 2022 2027, one hour in all
python scripts/evaluate_risknet.py report                                 # accounts.csv, daily.npz, tables.md
python docs/risknet/checks.py why                                         # then single, views, index, balance, volatility
```
The copy of the market file in the cloud is the first version: send the corrected one again before any new training.
Models are in `results/risknet/final/`, forecasts, portfolios and accounts in `results/risknet/eval/`, the accounts from before
the two corrections of the data in `results/risknet/eval_first/` and `eval_columns/` (all ignored by git).
