# Why a better risk forecast did not give a better portfolio, and what learning the portfolio directly brings (2026-12-25)

Run from the project root: `python docs/audit_portfolio/cache_matrices.py DIR` first (needs `DIR/diag/`), then
`python docs/audit_portfolio/dN.py DIR` with the scripts also present in DIR. d14-d16 need no DIR.

## 1. Why the VAE and the linear model gave the same portfolio (22 quarters, 2016-2021)
| Check | Result | Script |
|---|---|---|
| Was the balance score able to see a difference? | Poorly. It counted 10 directions and lumped the rest into one. VAE minus linear on odd days hardly predicts even days (0.11) | d3, d4 |
| New score: log variance - log bets over all directions | Perfect knowledge of the quarter is rewarded with t = 16.8 (2006-2015), and it is reproducible | d5 |
| Does the VAE win with the new score? | No: 11.8 bets against 11.7 (one solver, t = 0.4) | d6 |
| Large shared risks | Forecast top-10 space covers the realised directions equally (0.69 and 0.68 for the 2nd) | d4 |
| All pairs of stocks | Correlation of forecast with realised links: 0.564 VAE, 0.563 linear | (d7, inline) |
| Where the gain is | Each stock is better explained by the others: hedged variance -4 %, t = 3.6, spread over all stocks | d9, d10 |
| Does short selling unlock it? | No: 11.7 % volatility for both, with or without shorts | d10 |
| Weights | About 20 names at the 5 % cap; a single common correlation for all pairs already gives the same volatility | d1, d6 |
| Largest loss | One event, Feb-March 2020, set by holdings chosen on 2 January 2020 | d4 |
Refuted on the way: "the gain is in near-twin pairs" (d9) and "the gain needs short selling" (d10).

## 2. Ceiling (63 quarters, 2006-2021, d11)
Links and volatilities measured just before AND after the quarter: 10.2 bets against 9.7, volatility 11.3 % against
12.3 %. Most of the distance to perfect foresight is specific to the quarter.

## 3. Portfolio learned end to end (`src/forecast_vae/allocate.py`, `scripts/train_allocator.py`)
`lin`, `net` (gradients through the solver) and `free` (network builds the weights, no formula).
Development 2010-2015, 23 quarters, three settings; the best, `b` (portfolio score alone), was frozen.
The third setting (`c`: 700 steps, 6 dates per step, higher learning rate) was judged on 15 of the 23 quarters only, one
of its three runs giving no result: lin t = -0.4, net t = 1.3 worse, free t = 2.2 worse. Longer training does not help.
Confirmation 2016-2021, 22 quarters, 3 seeds, difference with the classical solver on the linear model:
lin -0.030 (t = -1.3), net -0.010 (t = -0.2), free +0.058 (t = 0.5). **No gain.** These years had already been seen for
the forecast models, not for the allocators.

## 4. Against named factors (`scripts/compare_styles.py`)
Same recipe, but risks = market, size, value, profitability, investment, momentum + specific.
2010-2015: volatility 13.2 % named, 11.0 % latent linear (t = -5.1). 2016-2021: 14.6 % against 12.9 % (t = -3.5), 12.4 %
for the VAE. Largest loss 2016-2021: 33.5 %, 32.9 %, 32.0 %: no difference. PCA does as well as the learned models.
Exposures come from one-year regressions, not accounting data: a better style model could narrow the gap.

## 5. Length of the history (fold 2016, same panel, one seed, judged 2018-2021, d15)
Network gain over linear: 0.0103 with 2010-2015, 0.0183 with 2004-2015, 0.0157 with 1997-2015. No effect on portfolios.

## 6. Trading rules
Monthly instead of quarterly: volatility 13.4 % against 13.9 %, largest loss 41.7 % against 38.7 % (d12).
Exposure cut to aim at 8 % volatility, rest in cash at 0 %, 0.1 % cost, 2016-2021: largest loss 33 % -> 11 %, against
26 % with the same average cash held constantly (d16). 2006-2021: 41 % -> 23 % (d13). Found by exploration on used
years. **Not confirmed on 2023+: it lowers losses but not the Sharpe ratio**, see `docs/cash_rule_protocol.md`. The
Sharpe ratios of d13 and d16 counted cash at 0 % and left no delay to trade.

## 7. Data limit found
Tiingo has no Lehman, Bear Stearns, Countrywide... Of the 500 most traded stocks, none disappears within two years
before 2010, against 3-5 % after 2016. Results before about 2013 are on survivors: crisis losses are understated.

Exchange test symbols (ZVZZT, ZXZZT, ZJZZT, ATEST) were in `top500` and `long500`, and ATEST in `partial500`; now removed at the source.
Section 5 was recomputed on the clean panel: same conclusions. The models themselves had been fitted with them.
