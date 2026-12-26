# Risk models on every tradable stock: protocol

Frozen on 26 December 2026, before the final trainings; one correction of the data came later (see Data). Results:
[INDEX.md](INDEX.md).

## Questions
1. Which model best forecasts how all the tradable stocks will move together over the next quarter?
2. Does a latent layer, or a VAE, help?
3. Does a better forecast give better portfolios, once everything has been paid?
4. What should be learned, deduced, or fixed in advance?

## Data
`data/panels/market.npz`, built by `scripts/build_market.py` from the raw Tiingo files: 8,049 days, 3 January 1995 to
24 December 2026, 6,354 stocks of which 2,223 stopped trading before the end. Every 5 trading days a stock is tradable
when, with past data only: it traded on 95 % of the last 504 days and on each of the last 5; its median volume over 63 days
is at least 1 million dollars a day; it is not a bond, a shell or the target of a pending takeover (its own volatility
tells); it does not move against the market, as an inverse fund does; no more traded stock moves like it (correlation
above 0.95). **No minimum price.** 758 stocks in 1998, 2,009 in 2010, 3,267 in 2026.

**Corrected after the trainings.** The first version of this file still held 166 funds, inverse notes, preferred shares and
listed debts that Tiingo files as stocks, and 370 false price moves (a split counted twice, another security under the same
symbol). They showed up in the first final accounts: the long-only portfolios of 2022-2026 put 4 to 14 % of their money
in funds and inverse notes, which no volatility filter had stopped. The instruments are now listed in `data/not_companies.txt`,
the moves are recognised by `misread` in `scripts/build_market.py`, and every final forecast, portfolio and account was
computed again. The models were not trained again: these instruments were 0.2 % at most of what they learned from (0.5 % of
the tradable list in 2010, 1.1 % in 2024). The development trials below were left on the first version.

**Corrected again on the same day, after the results.** Every month of every stock was compared with a second source that
keeps the dead companies ([docs/signal](../signal/protocol.md)): 15,533 daily returns changed and one more fund left the
file (6,353 stocks). The accounts were followed again on these prices; the models, forecasts and portfolios are the same.

One company in five, drawn from its identifier, is never shown to a model while it learns.

## What the models forecast
Correlations over the next 63 days, from the returns of the last 1,260 days cut into night and day, and 22 features
ranked across stocks. Error: Gaussian loss per stock and day on returns divided by the volatility seen over the quarter,
cut at 5. Every model receives the same volatility forecast (18 learned weights on past variances, highs and lows).

## Models
| Name | What it is |
|---|---|
| pca | 40 principal components over 1,260 days, the best of nine settings on 2010-2013 |
| shrinkage | Quadratic-inverse shrinkage (Ledoit and Wolf, 2022) over 1,260 days |
| linear | Constant weights on 18 past-correlation kernels and on resemblance between stocks |
| attention | The same, plus correlations averaged over neighbours that the network learns to recognise. No latent layer |
| bottleneck | attention with a latent layer: everything goes through 64 risks |
| vae | bottleneck whose exposures are drawn at random and cost information, prior N(0, 1): the textbook VAE |
| student | VAE whose hidden variables are the daily returns of 64 risks, with fat tails (NeuralFactors, Gopal, 2024) |
| everything | Nothing fixed: the weight of each past day, the noise cut and the level of common risk are learned too |

Recipe, the same for all networks: 4,000 steps of 8 dates x 512 stocks, AdamW, rates 5e-3 (read-outs) and 1e-3 (body),
weight decay 1e-3, warm-up of 100 steps then cosine to zero, averaged weights, last model kept, start from the linear
model.

## Two stages
- **Development.** Learn from 1997 to 2009, judge on 2010-2013. Every choice was made here (register below).
- **Final.** Learn before 2014, 2018 and 2022; judge on 2014-2017, 2018-2021 and 2022-2026. Nothing is chosen on these
  years. Repetitions: 3 for linear and attention (their forecasts are averaged), 1 for the others. The table also
  gives the error of a single run, the only fair comparison between models with different numbers of runs.

These years are not virgin: earlier work had already looked at them with other models, on 500 stocks. A real
confirmation can only come from data after 26 December 2026.

## Measures
Every 20 trading days, each model forecasts and builds five portfolios with the same volatilities and the same views
(the mean of four known signals: return 12-1, one-month reversal, low variance, second-year reversal):

| Portfolio | Rule |
|---|---|
| hedged | As much sold short as bought, 200 % gross, at most 2 % per stock |
| compact | The same with 200 stocks at most |
| indexed | Long only, 4 % a year of forecast gap with the dollar-weighted index, at most 3 % per stock |
| prudent | Long only, least forecast risk, at most 3 % per stock |
| balanced | Long only, low risk spread over as many independent sources as possible, at most 5 % per stock: the project's aim |

The limit per stock shrinks with what it trades: a tenth of it at 2 million dollars a day, full from 20 millions. (With the
same limit for all, on 2010-2011, the hedged portfolio paid 3.4 % a year in costs.)

Three thirds of the capital are renewed in turn, one every 20 trading days, each held 60 days; the accounts start with
the third decision, in March 2014, when everything is invested. Renewing everything every 20
days is the only alternative considered; the choice is made on 2010-2013, before any final account is computed.

Main measure for questions 1 and 2: error on all the tradable stocks, paired by date with the linear model, t corrected for
links over a year. Main measure for question 3: volatility really taken for the same expected gain (hedged portfolio). A
difference counts when |t| > 3 and the sign is the same in the three periods. Return and Sharpe ratio are reported with their
95 % interval and decide nothing: over 13 years that interval is about 0.55 wide on each side.

## The account
`src/risknet/backtest.py`. Decision with the closes up to day k - 1, trade at the close of day k. Cost of a trade: 0.03 %
for a stock trading 100 million dollars a day, 0.13 % at 10 millions, 0.53 % at 1 million, 1.5 % at most, never less than
half a cent per share. Short sales pay 0.4 %, 1.5 % or 5 % a year. Cash earns the Treasury-bill rate. A stock that stops
trading is paid at its last price, minus 30 % when it was failing (Shumway, 1997). Also run: no cost, double cost, failures
lose everything, trade at the close of the decision.

## Register of the development trials
Error on 15 separate quarters of 2010-2013: all the tradable stocks, companies never met, 500 most traded. One run unless
said otherwise.

| Trial | What it is | Runs | All | Never met | Top 500 | Against linear, all | t |
|---|---|---|---|---|---|---|---|
| pca | 40 principal components, 1,260 days | 1 | 0.2104 | 0.2437 | 0.1679 | +0.0128 | +5.5 |
| shrinkage | Quadratic-inverse shrinkage, 1,260 days | 1 | 0.2115 | 0.2390 | 0.1605 | +0.0139 | +5.2 |
| linear | Night and day returns | 2 | 0.1977 | 0.2323 | 0.1532 |  |  |
| monthly | linear on monthly returns | 1 | 0.2210 | 0.2480 | 0.1761 | +0.0233 | +10.6 |
| weekly | linear on weekly returns | 1 | 0.2113 | 0.2393 | 0.1657 | +0.0136 | +8.0 |
| daily | linear on daily returns | 1 | 0.2004 | 0.2332 | 0.1549 | +0.0027 | +5.6 |
| halves | linear on night and day returns, without the daily total | 1 | 0.1994 | 0.2330 | 0.1535 | +0.0017 | +3.6 |
| dayweek | linear on daily and weekly returns | 1 | 0.2005 | 0.2334 | 0.1555 | +0.0028 | +4.3 |
| linearstate | linear, level of common risk read from the state of the market | 1 | 0.1951 | 0.2291 | 0.1489 | -0.0025 | -2.4 |
| cleaner | Eigenvalues rewritten by a recurrent network (Bongiorno, Manolakis and Mantegna, 2025); 1,200 steps | 1 | 0.2422 | 0.2741 | 0.1952 | +0.0445 | +3.6 |
| attention | **The network, no latent layer** | 2 | 0.1799 | 0.2249 | 0.1387 | -0.0178 | -10.8 |
| attentionday | attention on daily returns only | 1 | 0.1867 | 0.2324 | 0.1465 | -0.0110 | -2.8 |
| attentionsmall | attention, batches of 2 dates x 256 stocks | 2 | 0.1914 | 0.2332 | 0.1497 | -0.0063 | -3.5 |
| attentionshort | attention, 1,000 steps | 2 | 0.1892 | 0.2286 | 0.1437 | -0.0085 | -7.5 |
| attentionlong | attention, 10,000 steps | 1 | 0.1802 | 0.2264 | 0.1401 | -0.0175 | -17.1 |
| wide | attention, three times wider | 1 | 0.1825 | 0.2276 | 0.1408 | -0.0151 | -7.7 |
| attentiontop | attention, learns from the 500 most traded stocks only | 1 | 0.2180 | 0.2629 | 0.1618 | +0.0203 | +1.9 |
| attentionrecent | attention, learns from 2004-2009 only | 1 | 0.1801 | 0.2256 | 0.1383 | -0.0175 | -12.3 |
| attentioneven | attention, agitated days weigh no more than quiet ones | 2 | 0.1787 | 0.2227 | 0.1368 | -0.0189 | -8.9 |
| attentionstate | attention, level of common risk learned from the state of the market | 1 | 0.2003 | 0.2450 | 0.1624 | +0.0026 | +0.3 |
| learned | attention, weight of each past day and noise cut learned | 1 | 0.1795 | 0.2246 | 0.1354 | -0.0182 | -12.5 |
| everything | attention, both of the above: nothing fixed | 1 | 0.2115 | 0.2547 | 0.1735 | +0.0138 | +1.1 |
| bottleneck | attention, everything through 64 risks | 1 | 0.1974 | 0.2381 | 0.1533 | -0.0002 | -0.0 |
| student | VAE on the daily returns of 64 risks, fat tails | 1 | 0.1936 | 0.2338 | 0.1532 | -0.0040 | -2.2 |
| vae | VAE on 64 random exposures per stock | 1 | 0.2559 | 0.2675 | 0.2255 | +0.0582 | +22.2 |
| latent | vae plus the links the 64 risks leave out: its risks all die | 1 | 0.2678 | 0.2746 | 0.2447 | +0.0701 | +24.2 |

What these trials settled:
- **Time scale.** Night and day returns beat daily returns, for the linear model (t = -5.6) and for the network (t = -2.1);
  weekly and monthly returns lose. The gain shrinks fast: 0.0109 from weeks to days, 0.0027 from days to half-days.
  Hourly prices, which Tiingo only has since about 2017, were therefore not fetched.
- **Quantity.** More stocks help most: learning from 500 stocks costs 0.023 on these same 500 stocks. Bigger batches and
  longer trainings help up to 4,000 steps of 8 x 512, then nothing (10,000 steps, wider network). Years before 2004
  neither help nor harm.
- **Loss.** Giving agitated days the same weight: -0.0012, t = -0.6. Not kept.
- **Learned or fixed.** The weight of past days: no gain for 2.5 times the cost. The level of common risk: the whole
  advantage of the network is lost. There are only about 50 separate quarters to learn it from.
- **Latent layer.** 64 risks lose the whole advantage of the network. The textbook VAE keeps 2 risks out of 64 in use: each
  exposure must be paid for, stock by stock, and a quarter of returns does not repay it.
- **Averages.** Two runs averaged gain 0.0022 on one. Averaging the network with another model never beats averaging two
  networks.
- **Eigenvalue cleaner.** Simplified: only the eigenvalues, learned on 512 stocks and applied to 2,000. It says little about
  the published method.
- **Holding period: 60 trading days, not 20.** Network, 2010-2013, after costs:

| | Costs, % a year: 20 days / 60 days | Sharpe: 20 days / 60 days |
|---|---|---|
| hedged | 5.09 / 3.02 | -1.87 / -1.10 |
| compact | 4.09 / 2.07 | 0.25 / 0.46 |
| indexed | 1.58 / 0.59 | 0.78 / 0.86 |
| prudent | 0.47 / 0.26 | 1.47 / 1.49 |
| balanced | 0.38 / 0.22 | 1.16 / 1.13 |

### First version of the network, abandoned
It read the state of the market and used daily and weekly returns. Same quarters, same measure.

| Trial | All | Never met |
|---|---|---|
| linear, daily and weekly | 0.2001 | 0.2316 |
| attention, 8 x 512 | 0.2088 | 0.2518 |
| attention, 2 x 256, two runs | 0.2026 | 0.2435 |
| attention, 16 x 512 | 0.2055 | 0.2491 |
| attention, trained on the risk of portfolios too | 0.2035 | 0.2484 |

The network overestimated the mean correlation after 2009 (0.52 forecast, 0.24 seen in August 2013): it had learned the
level of common risk of its own years. Since then it only learns differences between stocks; the level follows the past
through two numbers.
