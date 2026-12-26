# Single test on 2023+: protocol fixed on 2026-12-25, before any performance after 2021 was computed

**Command.** `python scripts/backtest_cash.py --panel data/panels/top500.npz --start 2023-01-01 --end 2027-01-01`
Default settings, run once. Models: fold 2018 (fitted before 2018, choice 2018-2019), three seeds. No model is
refitted, since the owner agreed to a free test: they are five years old at the start, which may handicap the learned ones.

**Criterion, chosen by the owner:** Sharpe ratio above the Treasury-bill rate, costs paid. With cash available, the level
of risk is a separate setting. Differences are judged with a 95 % interval (blocks of 21 days, same days for both).
1. Cash rule: linear + cash against linear fully invested. Proven if the interval lies above 0.
2. VAE: VAE + cash against linear + cash. Proven if the interval lies above 0.
3. Purpose of the project: linear + cash against equal weight fully invested. Same rule.
Everything else is description. Volatility and largest loss are reported next to the Sharpe ratio.

**What to expect.** On 2016-03 to 2021 (used years) the same command gives +0.10 [-0.38, +0.51] for 1,
+0.01 [-0.30, +0.34] for 2, and equal weight has the best Sharpe fully invested (0.83 against 0.55 for linear).
Four years give even wider intervals: an inconclusive answer is the most likely one, and will be reported as such.
Known limit: named-factor returns stop in October 2026; the last known bill rate is carried forward.

**Amendment, 2026-12-25, before any performance after 2021 was computed.** A check of the data (no performance) found
exchange test symbols (ZVZZT, ZXZZT, ZJZZT, ATEST) among the 500 most traded stocks. They are now removed by
`scripts/build_panel.py`; `top500.npz` was rebuilt. The figures for the used years are the same to within 0.02.
No other setting changed.

## Results (run once, 2026-12-25): the cash rule failed, the VAE failed, nothing beats equal weight

2023-01-03 to 2026-12-24, 999 days, bill rate 4.7 %. Daily returns: `results/fvae/holdout_2023.json`.
| | Sharpe full | vol | loss | Sharpe + cash | vol | loss |
|---|---|---|---|---|---|---|
| Equal weight | 0.71 | 17.1 % | 20.1 % | 0.43 | 8.5 % | 10.1 % |
| Named factors | 0.57 | 10.9 % | 9.5 % | 0.44 | 8.2 % | 6.9 % |
| PCA | 0.80 | 10.1 % | 8.6 % | 0.68 | 8.2 % | 7.4 % |
| Linear | 0.51 | 10.4 % | 12.6 % | 0.37 | 8.2 % | 11.1 % |
| VAE | 0.45 | 10.4 % | 11.1 % | 0.25 | 8.2 % | 9.9 % |
| VAE trained on portfolio | 0.19 | 10.3 % | 14.0 % | -0.02 | 8.1 % | 12.3 % |
| Network alone | 0.39 | 11.3 % | 13.8 % | 0.21 | 8.2 % | 12.3 % |

1. Cash rule, linear: -0.14 [-0.32, +0.02]. Not proven; the sign is negative for all seven methods.
2. VAE + cash against linear + cash: -0.12 [-0.68, +0.41]. Not proven.
3. Linear + cash against equal weight: Sharpe 0.37 against 0.71. Not proven, and in the wrong direction.

**Why (`docs/audit_portfolio/d17.py`).** The rule leaves the market after agitated months, which were followed by high
returns (15 % a year in 2016-2021, 7 % in 2023-2026). Bad timing costs 0.8 and 1.0 % a year, trading 0.4 and 0.5 %.
In 2016-2021 the 2020 crash made the cut in volatility worth more than that; 2023-2026 had no such crash.
On the US market 1963-2026 (Kenneth French, no survivor bias): Sharpe 0.45 -> 0.40, difference -0.05 [-0.16, +0.07],
largest loss 55 % -> 27 % (39 % with the same average cash held constantly). The rule buys protection, not quality.

**Sharpe as the only yardstick.** Over both periods (9.8 years) VAE minus linear is known to +-0.23. Seeing a true
difference of 0.10 would take about 50 years. Models must still be compared on their risk forecasts.

2023+ is now used up. No untouched period is left in this file.
