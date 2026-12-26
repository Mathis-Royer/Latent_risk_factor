# A portfolio that balances its risks, in every kind of market: first results

26 December 2026. The owner's aim: find the risks that stocks are exposed to, known or hidden, by whatever model; balance them
so that the portfolio stands up to every situation, takes part in the rises and suffers as little as possible from the falls.
Return and Sharpe ratio come second. Until now the balanced portfolio had only been judged since 2014. Here: January 1973 to
November 2025, monthly file, dead companies included, 500 largest companies, costs paid. Settings written before the first
result, none searched ([study.py](study.py), [mix.py](mix.py)). Linear risk models only: no network was trained.

## Stocks only, 1973-2025
*Share of falls*: average return in the months when the index falls, the index being 100. *Gain at equal volatility*: against
index and Treasury bills mixed to the same volatility. *Bets*: over the 36 months that follow, in monthly returns; not comparable
with the daily figures of the other studies.

| Portfolio | Return % | Volatility % | Sharpe | Worst fall % | Share of rises | Share of falls | Gain at equal volatility (t) | Bets | Stocks | Traded a year | Costs % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| index | 10.7 | 15.5 | 0.46 | 51 | 100 | 100 | | 1.6 | 500 | 0.2 | 0.08 |
| equal parts | 11.2 | 16.4 | 0.47 | 53 | 104 | 104 | +0.2 (0.3) | 1.3 | 539 | 0.6 | 0.18 |
| calmest fifth | 9.6 | 12.0 | 0.46 | 43 | 73 | 63 | +0.0 (0.0) | 2.2 | 265 | 4.0 | 0.61 |
| least risk | 10.7 | 12.2 | 0.54 | 37 | 75 | 59 | +1.0 (1.1) | 2.0 | 131 | 3.9 | 1.14 |
| balanced, visible risks | 10.6 | 12.3 | 0.53 | 36 | 66 | 45 | +0.9 (0.7) | 2.2 | 82 | 4.4 | 1.26 |
| balanced, hidden risks | 10.1 | 12.4 | 0.49 | 40 | 72 | 57 | +0.4 (0.4) | 3.0 | 53 | 2.3 | 0.62 |
| balanced, both | 10.3 | 12.5 | 0.51 | 39 | 70 | 52 | +0.6 (0.5) | 2.0 | 101 | 4.8 | 1.37 |
| balanced, both, with forecasts | 10.2 | 12.9 | 0.48 | 39 | 69 | 53 | +0.3 (0.2) | 2.1 | 98 | 5.0 | 1.36 |
| half index, half balanced | 10.7 | 13.2 | 0.51 | 42 | 85 | 76 | +0.7 (1.2) | 2.3 | 505 | 2.5 | 0.71 |

By period, balanced on both kinds of risks against the index: gain at equal volatility +1.4 (0.8) in 1973-1993, +1.7 (0.8) in
1994-2013, -2.7 (-1.1) in 2014-2025.

- **Balancing did what it promises**: nearly the return of the index with a fifth less volatility, 70 % of its rises, 52 % of its
  falls.
- **It is not proven better than holding less of the index**: no gain at equal volatility reaches t = 2, and the sign turned
  in 2014-2025.
- **Known or hidden risks: no measurable difference** for this portfolio.
- **Forecasts of returns added nothing here** (linear model, signals already published only, from 1980).

## The large falls: stocks alone are not enough
| % | 1973-74 | 1981-82 | 1987 | 2000-02 | 2007-09 | 2020 | 2022 |
|---|---|---|---|---|---|---|---|
| index | -44 | -20 | -29 | -47 | -51 | -19 | -25 |
| balanced, both | -39 | +13 | -16 | -6 | -32 | -19 | -18 |
| half index, half balanced | -42 | -4 | -23 | -29 | -42 | -19 | -21 |
| the same: 60 % stocks, 30 % bonds, 10 % gold | -20 | -3 | -13 | -10 | -21 | -8 | -18 |

When one sector bursts (2000), balance protects. When every stock falls (1973, 2007, 2020), there is nowhere to hide among stocks.

| 1973-2025 | Return % | Volatility, quarters % | Sharpe, quarters | Worst fall % | Gain at equal market exposure (t) |
|---|---|---|---|---|---|
| index | 10.7 | 16.7 | 0.44 | 51 | |
| index 60, bonds 30, gold 10 | 9.6 | 10.6 | 0.51 | 29 | +1.0 (2.3) |
| balanced | 10.3 | 13.1 | 0.50 | 39 | +1.9 (1.7) |
| balanced 60, bonds 30, gold 10 | 9.2 | 9.2 | 0.55 | 23 | +2.2 (2.4) |
| half index, half balanced: 60, bonds 30, gold 10 | 9.5 | 9.4 | 0.56 | 22 | +1.6 (2.6) |

In 2014-2025 the last one earned 8.5 % a year against 13.6 % for the index (Sharpe 0.81 against 0.83, worst fall 18 against 25).

## Limits
- Bonds and gold are monthly averages turned into returns, not prices that could be traded; three mixes were tried, with usual
  shares. Bonds gained from forty years of falling rates; gold from the end of its fixed price, and Americans could not hold it
  before 1975.
- Monthly returns only; before 1973 no figure. The years since 2014 had already been looked at.
- Costs before 1990 are a guess: the scale is that of today's market.

## Next
1. The network that sees best which stocks move together (attention, prices only) in place of the linear model, judged on the
   falls and not only on the average error: daily data, since 2014 only.
2. A model of the state of the market: does it see, from prices alone, the months when all stocks begin to fall together?
3. Bonds and gold with prices that can really be traded.
