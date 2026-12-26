# A signal that earns more than its costs, buying only: results

26 December 2026. Question: is there a forecast of returns that makes a portfolio that only buys earn more than the American
market, once every cost has been paid? Rules, data and development trials: [protocol.md](protocol.md), frozen in git before
the final test. Defects of the data: [findings](../../data/findings.md). Side questions: [checks.py](checks.py).

## Answer
- **The test written down beforehand fails.** After costs, the portfolio of the main model earned 13.6 % a year from 2014 to
  2025, the index 12.8 %. The mean gain, +1.2 % a year, is not distinguishable from chance (t = 0.5), and the falls were deeper
  (34 % against 25 %).
- **Yet the forecasts are worth something.** Small link with the returns of the next month (0.050, t = 5.2), positive in 11 years
  of 12. The portfolio beat companies of the same size by 3.8 % a year (t = 2.8). The rule of purchase wasted it: it bought
  companies smaller than those of the index, in years when the largest ones won.
- **Used another way, the same forecasts earn more than their costs.** Hold the whole index and lean it towards the good
  forecasts: +1.4 % a year after costs from 2014 to 2025 (t = 3.4), with the volatility and the falls of the index and a gain in
  each of the three periods. From 2004 to 2013: +2.0 % (t = 3.9). Costs take 0.2 % a year.
- **This second rule is to be confirmed.** Its settings come from the years before 2014, but the idea came after reading the
  failure of the first: the years 2014-2025 were looked at twice. Only the months to come are new.
- **Prices alone do not pay**: +0.3 % a year with the same rule (t = 0.7). The accounts of the companies are needed.
- **The networks probably add a little.** Neither is proven better, alone, than a weighted sum of the signals; the average of the
  three models has a better link (+0.010, t = 2.3) and gains 0.5 % a year more than the linear one (t = 1.6).
- **For whoever wants less risk rather than more return: calm stocks**, section 8.

Reading the tables: *link* = correlation between the ranks of the forecasts and those of the returns of the next month; *t* = mean
divided by its uncertainty, above 2 chance is unlikely when there was a single trial; *gap* = return of the portfolio minus that
of the index; *alpha* = what is left once the exposure to the market is taken into account; *traded* = purchases plus sales, in
number of times the capital. Everything is after costs unless said otherwise. The index is the list of tradable stocks weighted
by value, with the same costs. Decisions from December 2013 to October 2025, results until November 2025.

## 1. The main test: buy the best tenth
Rule frozen beforehand: buy the tenth of the list with the best forecasts, keep a stock while it stays in the best three tenths.

| Portfolio | Return % | Volatility % | Sharpe | Worst fall % | Minus index, % a year (t) | Gap volatility % | Minus same size (t) | Alpha (t) | Beta | Stocks | Traded a year | Costs % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| index | 12.8 | 15.1 | 0.76 | 25 |  |  |  |  | 1.00 | 2,856 | 0.1 | 0.04 |
| linear, prices and volumes only | 10.9 | 15.5 | 0.64 | 26 | -1.6 (-1.0) | 5.8 | +0.8 (0.6) | -1.1 (-0.7) | 0.95 | 439 | 7.1 | 0.69 |
| linear | 12.5 | 17.1 | 0.68 | 29 | +0.0 (0.0) | 6.8 | +2.5 (1.8) | -0.4 (-0.2) | 1.04 | 451 | 6.1 | 0.60 |
| network, one company at a time | 12.9 | 18.4 | 0.66 | 31 | +0.6 (0.3) | 7.4 | +3.4 (2.8) | -0.8 (-0.4) | 1.12 | 429 | 7.7 | 0.89 |
| attention, no latent layer | 13.5 | 18.5 | 0.69 | 34 | +1.2 (0.5) | 8.8 | +3.9 (2.3) | +0.3 (0.1) | 1.08 | 426 | 8.6 | 0.82 |
| **average of the last three (main)** | 13.6 | 18.2 | 0.70 | 34 | +1.2 (0.5) | 7.7 | +3.8 (2.8) | +0.1 (0.1) | 1.10 | 444 | 7.0 | 0.77 |

By period, main model:

| Years | Return % | Volatility % | Sharpe | Worst fall % | Minus index, % a year (t) | Gap volatility % | Minus same size (t) | Alpha (t) | Beta | Stocks | Traded a year | Costs % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| index, 2014-2017 | 10.8 | 9.8 | 1.07 | 10 |  |  |  |  | 1.00 | 2,651 | 0.1 | 0.05 |
| **portfolio, 2014-2017** | 13.6 | 12.1 | 1.10 | 12 | +2.7 (1.1) | 5.4 | +3.8 (2.2) | +1.5 (0.6) | 1.11 | 400 | 7.8 | 0.95 |
| index, 2018-2021 | 17.0 | 17.8 | 0.91 | 21 |  |  |  |  | 1.00 | 2,843 | 0.1 | 0.04 |
| **portfolio, 2018-2021** | 14.6 | 23.1 | 0.66 | 34 | -0.9 (-0.2) | 9.6 | +1.2 (0.4) | -4.1 (-0.9) | 1.20 | 440 | 7.3 | 0.80 |
| index, 2022-2025 | 10.6 | 16.4 | 0.47 | 25 |  |  |  |  | 1.00 | 3,078 | 0.1 | 0.03 |
| **portfolio, 2022-2025** | 12.5 | 17.6 | 0.54 | 17 | +1.8 (0.6) | 7.6 | +6.5 (3.1) | +2.1 (0.6) | 0.97 | 495 | 6.0 | 0.55 |

**Verdict: no.** It asked for t > 2 against the companies of the same size (2.8: yes) and against the index (0.5: no), with the
same sign in the three periods (yes, then no: -0.9 % against the index in 2018-2021).

Other rules, main model. None of them reaches t = 2 against the index:

| Rule | Return % | Volatility % | Sharpe | Worst fall % | Minus index, % a year (t) | Gap volatility % | Minus same size (t) | Alpha (t) | Beta | Stocks | Traded a year | Costs % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| costs doubled | 12.7 | 18.2 | 0.66 | 34 | +0.5 (0.2) | 7.7 | +3.1 (2.2) | -0.6 (-0.3) | 1.10 | 444 | 7.0 | 1.54 |
| equal purchases | 12.0 | 20.0 | 0.58 | 38 | +0.1 (0.1) | 9.9 | +3.4 (2.0) | -1.8 (-0.7) | 1.17 | 444 | 7.4 | 1.40 |
| purchases by value | 16.3 | 17.1 | 0.87 | 29 | +3.4 (1.4) | 8.2 | +5.3 (2.4) | +3.5 (1.4) | 0.99 | 444 | 6.5 | 0.35 |
| sold as soon as out of the best tenth | 13.4 | 18.4 | 0.69 | 33 | +1.2 (0.5) | 7.9 | +3.7 (2.4) | -0.1 (-0.0) | 1.11 | 286 | 15.9 | 1.72 |
| a fifth of the stocks | 14.2 | 19.9 | 0.68 | 38 | +2.1 (0.7) | 10.6 | +4.8 (2.2) | +0.7 (0.2) | 1.12 | 71 | 14.9 | 2.30 |

## 2. The second rule: lean the index
Hold every stock of the index. Each month, give more weight to the good forecasts and less to the bad ones, never under zero, and
keep the same mix of company sizes as the index. One setting, the strength of the lean, chosen on 1994-2013
([protocol](protocol.md)).

| Index leaning towards | Return % | Volatility % | Sharpe | Worst fall % | Minus index, % a year (t) | Gap volatility % | Minus same size (t) | Alpha (t) | Beta | Stocks | Traded a year | Costs % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| index itself | 12.8 | 15.1 | 0.76 | 25 |  |  |  |  | 1.00 | 2,856 | 0.1 | 0.04 |
| linear, prices and volumes only | 13.2 | 14.6 | 0.81 | 23 | +0.3 (0.7) | 1.6 | +0.3 (0.6) | +0.7 (1.7) | 0.97 | 1,697 | 4.6 | 0.25 |
| linear | 13.8 | 14.9 | 0.83 | 23 | +0.9 (2.0) | 1.5 | +0.8 (1.9) | +1.1 (2.5) | 0.98 | 1,713 | 4.5 | 0.24 |
| network, one company at a time | 14.2 | 15.1 | 0.84 | 24 | +1.3 (3.6) | 1.2 | +1.2 (3.5) | +1.3 (3.6) | 1.00 | 1,743 | 4.9 | 0.25 |
| attention, no latent layer | 14.1 | 15.7 | 0.81 | 23 | +1.3 (1.9) | 2.6 | +1.2 (1.8) | +0.9 (1.4) | 1.03 | 1,725 | 5.6 | 0.27 |
| **average of the last three (main)** | 14.3 | 15.2 | 0.84 | 23 | +1.4 (3.4) | 1.5 | +1.3 (3.3) | +1.3 (3.2) | 1.00 | 1,733 | 4.8 | 0.24 |
| average, costs doubled | 14.0 | 15.2 | 0.83 | 23 | +1.1 (2.8) | 1.5 | +1.1 (2.7) | +1.1 (2.6) | 1.00 | 1,733 | 4.8 | 0.49 |
| average, a third of the way each month | 14.0 | 15.2 | 0.83 | 23 | +1.1 (3.0) | 1.3 | +1.1 (2.9) | +1.0 (2.8) | 1.01 | 2,544 | 1.4 | 0.09 |

By period, main model:

| Years | Return % | Volatility % | Sharpe | Worst fall % | Minus index, % a year (t) | Gap volatility % | Minus same size (t) | Alpha (t) | Beta | Stocks | Traded a year | Costs % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| index, 2014-2017 | 10.8 | 9.8 | 1.07 | 10 |  |  |  |  | 1.00 | 2,651 | 0.1 | 0.05 |
| **portfolio, 2014-2017** | 12.1 | 10.0 | 1.17 | 9 | +1.2 (2.1) | 1.1 | +1.2 (2.0) | +1.0 (1.7) | 1.02 | 1,648 | 5.2 | 0.31 |
| index, 2018-2021 | 17.0 | 17.8 | 0.91 | 21 |  |  |  |  | 1.00 | 2,843 | 0.1 | 0.04 |
| **portfolio, 2018-2021** | 18.1 | 18.3 | 0.94 | 21 | +1.0 (1.4) | 1.8 | +1.0 (1.4) | +0.6 (1.0) | 1.03 | 1,730 | 5.0 | 0.25 |
| index, 2022-2025 | 10.6 | 16.4 | 0.47 | 25 |  |  |  |  | 1.00 | 3,078 | 0.1 | 0.03 |
| **portfolio, 2022-2025** | 12.7 | 16.1 | 0.59 | 23 | +1.8 (2.4) | 1.6 | +1.8 (2.4) | +2.0 (2.8) | 0.98 | 1,823 | 4.1 | 0.17 |

What could have broken it, main model, gain on the index of the same companies after costs (`checks.py lean`):

| Variant | 2004-2013 (t) | 2014-2025 (t) | Return % | Volatility % | Sharpe | Worst fall % | Gap volatility % | Stocks | Traded a year | Costs % |
|---|---|---|---|---|---|---|---|---|---|---|
| **as above: every company, strength 2** | +2.0 (3.9) | +1.4 (3.4) | 14.3 | 15.2 | 0.84 | 23 | 1.5 | 1,733 | 4.8 | 0.24 |
| strength 0.5 | +0.9 (4.1) | +0.6 (3.0) | 13.4 | 15.0 | 0.80 | 24 | 0.6 | 2,159 | 1.8 | 0.15 |
| strength 1.0 | +1.4 (4.0) | +0.9 (3.3) | 13.8 | 15.1 | 0.82 | 23 | 1.0 | 1,922 | 3.0 | 0.19 |
| strength 4.0 | +2.8 (4.0) | +1.8 (3.3) | 14.8 | 15.5 | 0.86 | 23 | 2.2 | 1,598 | 6.8 | 0.30 |
| a third of the way each month | +1.1 (2.7) | +1.1 (3.0) | 14.0 | 15.2 | 0.83 | 23 | 1.3 | 2,544 | 1.4 | 0.09 |
| without the seven giants | +2.0 (3.9) | +1.4 (3.2) | 11.8 | 15.0 | 0.70 | 24 | 1.5 | 1,760 | 4.9 | 0.27 |
| without the seven giants, a third of the way each month | +1.2 (2.7) | +1.1 (2.8) | 11.5 | 15.1 | 0.69 | 25 | 1.3 | 2,539 | 1.4 | 0.10 |
| 100 largest companies only | +3.0 (2.8) | +0.7 (0.9) | 15.6 | 15.1 | 0.93 | 27 | 2.8 | 71 | 8.2 | 0.18 |
| 100 largest companies only, a third of the way each month | +1.6 (2.0) | +0.8 (1.4) | 15.7 | 15.2 | 0.93 | 26 | 2.1 | 97 | 2.4 | 0.06 |
| 200 largest companies only | +3.0 (3.4) | +1.5 (2.2) | 15.7 | 15.1 | 0.94 | 26 | 2.5 | 140 | 7.7 | 0.18 |
| 200 largest companies only, a third of the way each month | +1.4 (2.3) | +1.1 (2.2) | 15.3 | 15.1 | 0.91 | 25 | 1.9 | 193 | 2.2 | 0.06 |
| 500 largest companies only | +2.6 (3.4) | +1.7 (3.0) | 15.4 | 15.2 | 0.91 | 24 | 2.2 | 340 | 6.9 | 0.18 |
| 500 largest companies only, a third of the way each month | +1.4 (2.4) | +1.2 (2.7) | 14.9 | 15.2 | 0.88 | 23 | 1.8 | 484 | 2.0 | 0.06 |
| 1,000 largest companies only | +2.4 (3.8) | +1.7 (3.4) | 15.0 | 15.3 | 0.89 | 23 | 2.0 | 661 | 6.4 | 0.21 |
| 1,000 largest companies only, a third of the way each month | +1.3 (2.5) | +1.3 (3.1) | 14.5 | 15.2 | 0.86 | 23 | 1.6 | 958 | 1.9 | 0.07 |
| all but the 1,000 largest | +3.3 (4.2) | +2.1 (1.8) | 9.9 | 20.1 | 0.49 | 37 | 3.6 | 1,303 | 6.7 | 1.19 |
| all but the 1,000 largest, a third of the way each month | +2.9 (3.6) | +2.4 (2.0) | 10.2 | 19.9 | 0.50 | 35 | 3.7 | 1,640 | 2.4 | 0.47 |

- **Not a few companies, not one setting, not one year.** The gain stays without the seven giants, among the 200, 500 or 1,000
  largest companies, for every strength of the lean. It is positive in 9 years of 12 since 2014, and in 10 of 10 before.
- **Among the 100 largest only, it is not proven since 2014.** The forecasts say less about giants.
- **Bought one day later, on the daily file**, among the companies that both files know: +1.3 % a year (t = 2.7).
- **Against the official American market**: +0.9 % a year (t = 1.9). Our index earns 0.5 % less than the official one; half
  of this comes from companies registered abroad, which the official market leaves out. Without 79 of them: +1.1 % (t = 2.5).
- **95 % interval of the gain: +0.6 to +2.1 % a year**; ahead of the index 61 % of the months.
- **Moving a third of the way each month** divides the trades by three and keeps four fifths of the gain: +1.1 % (t = 3.0).
- **Without hindsight**, the linear model with only the signals already published each year gains +1.1 % a year over 1994-2025
  (t = 3.0), and much the same in each period: +1.6, +0.9, +0.9 (`checks.py sources`).

## 3. Which forecasts?

| Model | Link (t) | 2014-17 / 2018-21 / 2022-25 | Months above zero | Error without forecast, points a month | Share explained |
|---|---|---|---|---|---|
| linear, prices and volumes only | 0.030 (3.2) | 0.022 / 0.020 / 0.047 | 62 % | 9.59 | 0.06 % |
| linear | 0.040 (4.2) | 0.036 / 0.024 / 0.059 | 63 % | 9.59 | 0.11 % |
| network, one company at a time | 0.041 (5.4) | 0.043 / 0.030 / 0.050 | 69 % | 9.59 | 0.21 % |
| attention, no latent layer | 0.050 (4.0) | 0.045 / 0.046 / 0.060 | 65 % | 9.59 | 0.31 % |
| **average of the last three (main)** | 0.050 (5.2) | 0.046 / 0.039 / 0.065 | 67 % | 9.59 | 0.25 % |

- **The error hardly moves.** From one stock to the next, the returns of a month differ by 9.6 points; the best forecast explains
  0.3 % of these differences. This is the usual size of such links, and the reason why a portfolio needs hundreds of stocks: the
  gain comes from being slightly right very often.
- **Against the linear model**, 2014-2025: link +0.010 for the average of the models (t = 2.3), +0.011 for attention (t = 0.9),
  +0.001 for the network (t = 0.4); second rule, % a year: +0.5 (t = 1.6), +0.4 (t = 0.5) and +0.4 (t = 1.4). The same signs in
  2004-2013: +0.6 (t = 2.0), +0.4 (t = 0.6) and +0.4 (t = 1.7). Averaging helps because the models are not wrong together.
- **Attention without a latent layer has the highest link and the least regular account**: its gap with the index moves twice as
  much as that of the network that looks at one company at a time.
- **Data needed**, linear model, second rule, gain on the index, % a year (t):

  | Signals | 1994-2003 | 2004-2013 | 2014-2025 | 1994-2025 | Traded a year | Costs % |
  |---|---|---|---|---|---|---|
  | all, 209 | +4.6 (4.9) | +1.4 (2.9) | +0.9 (2.0) | +2.2 (5.4) | 4.9 | 0.50 |
  | already published that year | +1.6 (1.8) | +0.8 (1.6) | +0.9 (1.9) | +1.1 (3.0) | 4.1 | 0.42 |
  | prices, volumes and accounts, 154 | +4.4 (5.4) | +1.5 (3.3) | +0.7 (1.6) | +2.1 (5.7) | 4.4 | 0.47 |
  | prices and volumes, 55 | +3.6 (4.1) | +0.7 (1.2) | +0.3 (0.7) | +1.5 (3.7) | 4.9 | 0.53 |
  | accounts, 99 | +2.6 (3.9) | +1.0 (2.7) | +0.5 (0.9) | +1.3 (4.0) | 2.4 | 0.28 |
  | cash profitability alone, 1 | +1.7 (3.6) | +0.4 (0.9) | +0.6 (1.9) | +0.8 (3.7) | 1.4 | 0.20 |

  Prices, volumes and accounts are enough: they can be had for free (Tiingo and the American regulator). Forecasts of analysts,
  holdings of funds and options add nothing sure.

What the main model looks at (`checks.py portrait`):
- **It mixes known recipes; it discovers no hidden factor.** In its linear part, 51 % of the forecast comes from prices, 35 % from
  accounts, 6 % from volumes, 5 % from options. It likes calm stocks (correlation of ranks +0.40), with high cash flows for their
  price (+0.36), near their yearly high (+0.36), that issue no shares (+0.35), profitable (+0.34), rising over the year (+0.33).
- **Since 2014 it knows the losers better than the winners.** By value, before costs, minus the index: worst tenth of the
  forecasts -12 % a year, second -13 %, third -5 %, the next six between -0.4 and +1.8 %, best +8.6 % (+4.9 % without the giants).
  Among the 500 largest companies, the second rule owes 1.2 % a year to what it holds less and 0.6 % to what it holds in excess.
  In 2004-2013 it was the reverse: 1.0 and 1.8 %.
- **The three models agree in part**: 0.85 between the linear one and the network, 0.6 between either and attention.
- **It is barely better than a coin, thousands of times.** Of two companies of the same month, the one with the better forecast
  earns more 52.7 times in 100; 51.2 among the 500 largest.

## 4. Why the first rule fails and the second does not
- **Size.** Companies of the same size as those that the first rule bought earned 2.6 % a year less than the index: seven giants
  made the market. The forecasts do not ask for small companies; the rule did, by giving weights proportional to the square
  root of the value. Without the seven giants, in the portfolio and in the index, it gains +2.9 % a year (t = 1.5).
- **Noise.** The first rule keeps 444 stocks of 2,856 and moves 7.7 % a year away from the index. With such a gap, twelve years
  prove a gain only above 4.5 % a year; a true gain of 2 % would pass one time in eight. The second rule moves 1.5 % away, and
  proves a gain from 0.9 %.
- **Bad forecasts are half of the information.** The first rule only uses the best ones. The second also holds less of the bad
  ones: it is the nearest thing to a short sale that a portfolio that only buys can do.
- **The development years were flattering.** Most of the 209 signals were discovered on them. Linear model, first rule, minus
  the index: +10.5 % a year in 1994-2003 and +5.7 % in 2004-2013 with all the signals, but +3.7 % and +4.4 % with those already
  published each year; minus companies of the same size, +9.4 and +3.1 % become +2.6 and +2.0 % (`checks.py hindsight`).

## 5. Can a model be judged on other companies, or on older years?
Same linear model, first rule, four ways of testing it (`evaluate_signal.py fairness`).

| Years judged | Learned on | Link (t) | Return % | Volatility % | Sharpe | Worst fall % | Minus index, % a year (t) | Gap volatility % | Minus same size (t) | Alpha (t) | Beta | Stocks | Traded a year | Costs % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2004-2013 | **the past only (what an investor lives)** | 0.044 (6.4) | 14.0 | 16.8 | 0.78 | 41 | +5.7 (3.6) | 5.4 | +3.1 (2.1) | +5.5 (3.4) | 1.03 | 416 | 7.6 | 1.03 |
| 2004-2013 | other companies, past and same years | 0.052 (7.8) | 15.3 | 17.3 | 0.82 | 40 | +6.9 (3.9) | 5.8 | +4.0 (2.7) | +6.5 (3.6) | 1.06 | 421 | 7.1 | 0.98 |
| 2004-2013 | other companies, same years only | 0.071 (10.5) | 18.2 | 18.3 | 0.93 | 42 | +9.6 (5.0) | 6.3 | +6.4 (5.4) | +8.7 (4.6) | 1.12 | 432 | 5.7 | 0.80 |
| 2004-2013 | the years after, 2014-2025 | 0.036 (5.9) | 10.5 | 16.8 | 0.59 | 48 | +2.5 (2.2) | 4.0 | +0.7 (0.7) | +2.1 (1.8) | 1.06 | 450 | 3.2 | 0.34 |
| 2014-2025 | **the past only (what an investor lives)** | 0.040 (4.2) | 12.5 | 17.1 | 0.68 | 29 | +0.0 (0.0) | 6.8 | +2.5 (1.8) | -0.4 (-0.2) | 1.04 | 451 | 6.1 | 0.60 |
| 2014-2025 | other companies, past and same years | 0.048 (5.0) | 13.3 | 17.2 | 0.72 | 29 | +0.8 (0.4) | 6.6 | +3.1 (2.2) | +0.2 (0.1) | 1.05 | 454 | 5.4 | 0.52 |
| 2014-2025 | other companies, same years only | 0.068 (8.4) | 15.6 | 16.8 | 0.85 | 24 | +2.8 (2.2) | 4.5 | +4.8 (4.4) | +1.9 (1.6) | 1.08 | 475 | 2.7 | 0.22 |

- **Learning on the recent years to judge the old ones is allowed**, provided that the old years keep their dead companies:
  the daily file does not, the monthly file does. It is not a proof for an investor, who can only learn from the past, but it
  shows whether what is learned lasts: it does, more weakly (link 0.036, t = 5.9).
- **Keeping companies aside is enough for risk, not for returns.** Companies of one month share the same news. A model that
  has learned the year 2008 on four companies in five already knows which kinds of companies fell in 2008, and "forecasts"
  it for the fifth: +9.6 % a year instead of +5.7 %.

## 6. Does it matter that 2014-2025 was already used?
Learning again does not cure it. The model has never seen those years, but whoever chooses the model has: among several
trials, the best one is partly the luckiest. Measured on published signals (`checks.py luck`): the best of 5 worthless
signals shows +1.8 % a year after 2014, the best of 20 +2.9 %, the best of 60 +3.5 %, for a portfolio that moves 6 % a year
away from the index. Hence one main test, written down before looking, and a count of all the others.

## 7. The published signals, one by one
Tenth of the companies that each signal says to buy, by value, minus the market, before costs (`checks.py published`, `luck`,
`abroad`, `simple`, `giants`).
- **The average signal is dead on the buying side.** 176 signals: +2.5 % a year before 2014, -1.3 % after; 41 % are still
  positive. The 58 that were solid before 2014 went from +5.1 to -0.1 %; the ten best that an investor could have chosen at
  the end of 2013, from +6.3 to +0.5 %.
- **The best survivors, taken alone, look like luck.** Four signals have t > 2 since 2014, which is what 169 worthless
  signals would give. The best one has t = 2.7; the best of 169 worthless ones does as well in 29 % of the cases.
- **One family has support elsewhere: cash profitability**, that is companies whose accounts show high cash profits for
  their size. Bought and sold short, 2014-2024: +4.6 % a year in America (t = 2.2), +2.6 % in 22 other developed countries
  (t = 2.3), +2.5 % in the others (t = 2.2). Momentum pays abroad (+5.4 %, t = 2.1; +8.1 %, t = 5.3) but is not proven in
  America (+3.3 %, t = 0.9).

The two families as plain portfolios, with the rule and the costs of the final test:

| Signal | Years | Return % | Volatility % | Sharpe | Worst fall % | Minus index, % a year (t) | Minus same size (t) | Stocks | Traded a year | Costs % |
|---|---|---|---|---|---|---|---|---|---|---|
| cash profitability | 1994-2003 | 15.4 | 21.5 | 0.59 | 53 | +5.5 (1.8) | +5.5 (1.7) | 468 | 0.4 | 0.20 |
| | 2004-2013 | 8.8 | 15.1 | 0.53 | 43 | +0.7 (0.5) | -0.6 (-0.4) | 406 | 0.4 | 0.08 |
| | 2014-2025 | 18.7 | 17.2 | 0.99 | 30 | +5.5 (3.2) | +7.3 (3.2) | 400 | 0.3 | 0.03 |
| momentum | 1994-2003 | 14.0 | 28.3 | 0.46 | 57 | +5.9 (0.9) | +5.4 (0.9) | 500 | 2.5 | 0.90 |
| | 2004-2013 | 6.6 | 22.1 | 0.34 | 59 | +0.1 (0.0) | -1.8 (-0.5) | 417 | 2.6 | 0.45 |
| | 2014-2025 | 12.7 | 20.2 | 0.61 | 25 | +0.8 (0.3) | +4.4 (1.6) | 428 | 2.3 | 0.25 |

- **Cash profitability costs almost nothing to follow, but its gain since 2014 comes from ten companies**, Nvidia, Apple and
  Microsoft first. Without the seven giants, removed from the portfolio and from the index, it falls to +3.0 % a year (t = 2.0),
  and to -2.0 % since 2022. It gave nothing from 2004 to 2013.
- **What to believe.** Picked among 169 signals, a gain of 5.0 % a year (by value, before costs) should be believed at 2.0 %, give
  or take 1.3: the true gains of all the signals together are centred on -0.8 % with a spread of 1.8 (`checks.py luck`).

## 8. Calm stocks: the same return, less risk
The oldest signal of all needs no accounts: the fifth of the stocks whose returns varied least over the last three months, in
proportion to their value (`checks.py calm`). Official portfolios of the French library, dead companies included, before costs:
return / volatility / Sharpe ratio / largest fall.

| Years | Market | Calmest fifth | Gain at equal risk, % a year (t) |
|---|---|---|---|
| 1963-1993 | 10.8 / 15.4 / 0.33 / 47 | 11.2 / 12.4 / 0.41 / 42 | +1.2 (1.5) |
| 1994-2003 | 10.7 / 16.2 / 0.46 / 45 | 11.2 / 11.9 / 0.61 / 21 | +3.6 (1.4) |
| 2004-2013 | 8.2 / 15.0 / 0.50 / 50 | 8.6 / 10.9 / 0.68 / 36 | +2.3 (2.1) |
| 2014-October 2026 | 13.2 / 15.0 / 0.78 / 25 | 13.5 / 12.6 / 0.92 / 18 | +3.1 (2.0) |
| **1963-October 2026** | **10.8 / 15.4 / 0.46 / 50** | **11.3 / 12.1 / 0.58 / 42** | **+2.1 (3.1)** |

The same rule in the daily account of [the risk models](../risknet/INDEX.md): same days (5 March 2014 to 24 December 2026),
thirds renewed every 20 days, trades at the next close, costs paid.

| Portfolio that only buys | Return % | Volatility % | Sharpe [95 %] | Largest fall % | Worst quarter % | Market beta | Stocks | Independent bets | Traded a year | Costs % |
|---|---|---|---|---|---|---|---|---|---|---|
| index | 13.3 | 20.5 | 0.61 [0.10, 1.15] | 36 | -12 | 1.00 | 1202 | 2.5 | 0.6 | 0.03 |
| **calmest fifth** | 11.8 | 14.4 | 0.71 [0.19, 1.30] | 33 | -8 | 0.58 | 539 | 6.6 | 3.0 | 0.09 |
| least forecast risk, attention | 7.0 | 9.8 | 0.53 [-0.07, 1.27] | 33 | -15 | 0.33 | 118 | 11.0 | 3.8 | 0.33 |
| least forecast risk, linear | 5.6 | 9.7 | 0.40 [-0.18, 1.11] | 33 | -15 | 0.31 | 120 | 12.9 | 3.6 | 0.34 |
| balanced, linear | 5.9 | 11.1 | 0.40 [-0.09, 0.93] | 23 | -8 | 0.22 | 51 | 19.4 | 3.3 | 0.26 |

- **It does not earn more than the market; it earns as much with a fifth less volatility**, in each of the four periods, and
  its costs are small. This is a gain for whoever judges on the volatility and the Sharpe ratio. In the daily account, 70 % of
  index and 30 % of Treasury bills had the same volatility and earned 10.3 % a year instead of 11.8 %; but they fell 27 % at
  worst instead of 33 %.
- **A sort on past volatility did better than our optimised portfolios** over these years, except for balance: 6.6 independent
  bets against 19.4. The optimised portfolios go to electricity and food companies, and put 19 to 32 % of their money in
  stocks that trade less than 20 million dollars a day (3 % for the calmest fifth, whose first names are Apple, Microsoft,
  Amazon, Johnson & Johnson and JPMorgan). Since 2014 the giants paid best. Twelve years do not separate them: the
  difference of Sharpe ratio with the attention network lies between -0.15 and +0.45.
- **It is not regular.** Since 2022 the calmest fifth has done no better than the market for its risk (Sharpe ratio 0.47
  against 0.50 in the official portfolios), and earned 2 % a year less.
- It was looked at after the final test was written down. It is no discovery of ours (Black, Jensen and Scholes, 1972; Ang,
  Hodrick, Xing and Zhang, 2006), and the evidence is the sixty years, not the account since 2014.

## 9. Faster signals, famous recipes
Prices only, linear model learned again every January, one week ahead, 2004-2013, daily file (`checks.py weekly`). Gain
against the list of the same stocks:

| Stocks | A stock is kept while in the best | Link (t) | Before costs, % a year (t) | Costs | After costs (t) |
|---|---|---|---|---|---|
| 1,000 most traded | 10 % | 0.017 (2.9) | +5.4 (1.8) | 5.7 | -0.3 (-0.1) |
| 1,000 most traded | 30 % | | +2.8 (1.2) | 3.5 | -0.7 (-0.3) |
| 1,000 most traded | 50 % | | +1.4 (0.7) | 2.1 | -0.7 (-0.4) |
| all | 10 % | 0.012 (2.6) | +5.8 (2.3) | 16.0 | -10.3 (-4.1) |
| all | 30 % | | +4.0 (1.9) | 9.3 | -5.3 (-2.6) |
| all | 50 % | | +2.0 (1.2) | 5.2 | -3.1 (-1.8) |

The signal exists and the trades eat all of it. Not taken further, not judged after 2013.

**The best-known recipe that only buys** is the "conservative formula" (van Vliet and Blitz, *Journal of Portfolio Management*,
2018): every quarter, of the 1,000 largest companies the 500 calmest over three years, of these the 100 best on momentum and
money paid to shareholders. Tested as printed, costs paid (`checks.py formula`), it beat the index by 3.1 % a year in 1973-1993
(t = 2.1), 0.8 % in 1994-2003, 1.3 % in 2004-2013 and 1.2 % in 2014-2017. Since its publication, 2018-2025: -4.0 % a year
(t = -1.8), Sharpe ratio 0.51 against 0.70 for the index.

## 10. Limits
- **The second rule is a second look** at 2014-2025, and the years 1994-2013 chose its settings. If the true gain is what was
  measured, five more years are needed to see it again with t = 2.
- Even the development years only know companies and signals as the databases describe them today: some accounts may have been
  corrected since.
- The signals come from a library that is published once a year, up to December 2025. To buy with them, they would have to be
  computed every month from prices and from the accounts that companies file with the American regulator (free, to be
  programmed).
- Costs are valid for a few million dollars, not for hundreds. Taxes are ignored; the slow version, which trades 1.4 times the
  capital a year, suffers less from them.
- Weights of less than one share, or a small account: 340 stocks (500 largest companies) or 140 (200 largest) are possible with
  brokers that sell fractions of shares. Under that, nothing is proven.
- The first rule leaves 5 % of its money waiting in Treasury bills on average, between a sale and the next purchases (26 % at
  most): a side effect of the frozen rule, which costs a few tenths of a percent a year when the market rises.
- One number of the training looks at the whole file: the spread of all the returns, used to scale the starting point of the
  networks. It says nothing of which stock rises.

## 11. Every portfolio that only buys, on the same days, and what to do
Daily account, 5 March 2014 to 28 November 2025, trades at the close of the next day, costs paid (`checks.py together`).
Volatilities and falls are measured day by day here, month by month above. The last five come from
[the risk models](../risknet/INDEX.md). Stocks: positions above 0.01 % of the capital.

| Portfolio that only buys | Return % | Volatility % | Sharpe [95 %] | Largest fall % | Worst quarter % | Market beta | Stocks | Independent bets | Traded a year | Costs % | Minus official market, % a year (t) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| index of every company | 13.1 | 17.9 | 0.67 [0.15, 1.25] | 35 | -10 | 0.99 | 978 | 3.3 | 0.3 | 0.02 | -0.3 (-1.4) |
| **the same, leaning (second rule)** | 14.4 | 18.2 | 0.73 [0.19, 1.30] | 35 | -9 | 1.00 | 812 | 3.4 | 5.3 | 0.23 | +0.9 (1.6) |
| index of the 500 largest | 13.6 | 17.6 | 0.71 [0.19, 1.28] | 34 | -10 | 0.98 | 476 | 1.7 | 0.3 | 0.01 | +0.1 (0.3) |
| **the same, leaning** | 15.4 | 18.3 | 0.78 [0.25, 1.33] | 34 | -9 | 1.01 | 314 | 1.8 | 7.0 | 0.18 | +1.8 (2.6) |
| best tenth of the forecasts (first rule) | 13.4 | 21.0 | 0.62 [0.04, 1.18] | 44 | -12 | 1.04 | 360 | 1.3 | 7.4 | 0.78 | +0.6 (0.2) |
| calmest fifth | 11.8 | 14.7 | 0.71 [0.15, 1.32] | 33 | -8 | 0.76 | 539 | 6.4 | 3.0 | 0.09 | -2.0 (-1.0) |
| near the index, attention | 10.2 | 20.4 | 0.49 [-0.07, 1.06] | 40 | -12 | 1.09 | 347 | 2.4 | 7.0 | 0.52 | -2.4 (-1.4) |
| least forecast risk, attention | 7.0 | 10.0 | 0.55 [-0.12, 1.34] | 33 | -15 | 0.44 | 119 | 10.8 | 3.7 | 0.34 | -6.9 (-2.3) |
| least forecast risk, linear | 5.4 | 9.9 | 0.39 [-0.24, 1.11] | 33 | -15 | 0.41 | 118 | 12.6 | 3.6 | 0.34 | -8.5 (-2.7) |
| balanced, attention | 4.7 | 11.4 | 0.30 [-0.20, 0.88] | 25 | -11 | 0.37 | 60 | 18.2 | 3.5 | 0.31 | -9.0 (-2.3) |
| balanced, linear | 5.2 | 11.2 | 0.35 [-0.15, 0.90] | 23 | -8 | 0.31 | 50 | 19.3 | 3.2 | 0.27 | -8.5 (-2.1) |

The version proposed below, by period, against the index of the same 500 companies, monthly account (return / volatility /
Sharpe ratio / worst fall):

| Years | Index | Leaning index | Gain after costs, % a year (t) | Stocks | Traded a year | Costs % |
|---|---|---|---|---|---|---|
| 2004-2008 (tuning) | -1.4 / 13.2 / -0.27 / 42 | 1.8 / 12.9 / -0.02 / 36 | +3.2 (2.6) | 341 | 7.7 | 0.32 |
| 2009-2013 (tuning) | 17.3 / 15.7 / 1.10 / 17 | 19.6 / 15.4 / 1.24 / 16 | +1.9 (2.6) | 343 | 7.3 | 0.24 |
| 2014-2017 | 11.3 / 9.5 / 1.16 / 9 | 12.6 / 10.2 / 1.20 / 9 | +1.3 (1.5) | 347 | 7.0 | 0.21 |
| 2018-2021 | 17.8 / 17.1 / 0.98 / 19 | 19.0 / 17.9 / 1.00 / 20 | +1.1 (1.2) | 340 | 7.0 | 0.19 |
| 2022-2025 | 11.6 / 16.2 / 0.53 / 25 | 14.6 / 16.2 / 0.69 / 24 | +2.6 (2.4) | 334 | 6.6 | 0.15 |
| **2014-2025** | 13.6 / 14.7 / 0.83 / 25 | 15.4 / 15.2 / 0.91 / 24 | +1.7 (3.0) | 340 | 6.9 | 0.18 |

1. **To earn more than the market: the index of the 500 largest companies, leaning towards the forecasts.** Main model: +1.7 % a
   year on their index since 2014 (t = 3.0), +2.6 % in 2004-2013 (t = 3.4), 340 stocks. This list is proposed because a person
   can hold it; the others give about the same. Moved a third of the way each month, it trades 2.0 times the capital a year
   instead of 6.9 and gains +1.2 % (t = 2.7) and +1.4 % (t = 2.4).
2. **For less risk: the calmest fifth**, which needs prices only. **For balance: the linear risk model**, which holds the most
   independent bets; nobody was paid for balance since 2014.
3. **Model**: the average of the three, the main model from the start. The linear one alone gains a third less, but it learns in
   seconds and every purchase can be explained: build the monthly chain with it, then add the networks (30 minutes of
   training on a laptop, once every four years).
4. **Before any money**: compute the 154 signals of prices, volumes and accounts every month, check them against the library on
   its last year, then follow the portfolio on paper without changing anything.
5. **No new search on 2014-2025.** Each new idea tested there is worth less than the one before (section 6).

## 12. How far this is from the initial thesis
| | Initial thesis ([DVT v4.1](../DVT_strategie_facteurs_risque_latents_v4_1.md)) | This model |
|---|---|---|
| Aim | Spread the risk; no forecast of returns | Forecast returns, to earn more than the index |
| Question | Who moves with whom? | Who will do better than the others next month? |
| Data | Daily prices only; accounts kept for interpretation | 209 monthly signals: prices, accounts, volumes, options |
| Factors | Discovered by the model, without a priori | Recipes already published by researchers |
| Model | VAE with up to 200 latent factors | Weighted sum, small network, attention; no latent layer |
| Portfolio | Every source of risk contributes as much | Index leaning towards the forecasts; no risk model |
| Test | Learned on the past, judged on what follows, against simple methods | The same |

The aim changed when the owner chose, on 26 December 2026, a portfolio that only buys and a signal that covers its costs. The data
changed because prices and volumes alone did not pay (section 3). The model changed because of the measurements below.

What became of each idea of the thesis:
- **Confirmed: a deep network fed with prices alone sees better than the classical methods which stocks move together.** Error
  0.185 against 0.210 for the linear model and 0.226 for PCA; it also wins on companies that it never met
  ([risk models](../risknet/INDEX.md)).
- **Refuted: going through hidden factors.** Forced through 64 shared risks, the same network loses more than half of its lead
  (0.202); as a textbook VAE it ends behind PCA (0.297). For returns, a latent layer of 8 did no better either (link 0.046 against
  0.050 on the development years, one run). The very VAE of the thesis was not trained again on the repaired data: it reads one
  stock at a time, and cannot see directly which stocks move together ([audit](../audit_forecast_vae/INDEX.md)).
- **Reached, but not paid: balancing the risks.** Since 2014 the balanced portfolio held 19 independent bets against 2 for the index
  of the 500 largest and fell 23 % at worst against 34 %, but it earned 5.2 % a year against 13.6 %. Until the end of 2022 it did as
  well as a mix of index and Treasury bills of the same volatility; the gap dates from 2023. One period proves little.

The thesis had planned for both failures: drop the VAE if it does not beat PCA (principle 10 of
[the philosophy](../strategy_philosophy.md)), and add forecasts of returns, as a removable layer above the risk model, if the
portfolio spreads the risk well but earns too little (DVT, section 6.4). This model is that layer alone, without the risk model
beneath it. The two have never been put together; 2014-2025 being spent, only new months could judge the result.

## 13. Run it again
```
python scripts/build_monthly.py             # 1 minute, needs data/external/osap (see data/findings.md)
python scripts/build_market.py              # 1 minute, needs data/tiingo_v2
python scripts/evaluate_signal.py forecast  # 30 minutes on a laptop, no cloud
python scripts/evaluate_signal.py report    # every table, every model; then daily, fairness
python docs/signal/checks.py lean           # then sources, portrait, together, published, luck, hindsight, abroad, calm, formula...
```
