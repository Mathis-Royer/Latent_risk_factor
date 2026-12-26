# Final test of the cross-stock VAE: protocol fixed on 2026-12-25, before the v2 data were opened

**Frozen model.** `vaelocal`: 20 latent risks per stock plus the small links they leave out; all settings at their
defaults in `scripts/train_cross_vae.py` (1500 steps, KL weight 0.01, learning rate 1e-3), `--latents 20`.
It was picked among about eight variants on 23 quarters of 2010-2015 of the old file (gain over the linear twin
0.0108, t = 5.8, 23 of 23), so that score is optimistic.

**Data.** v2 Tiingo panel, 500 most traded stocks at each date. Folds: fit before 2014 / 2016 / 2018, choice on the
next two years, judgement on 2016-17 / 2018-19 / 2020-21. Three seeds; predicted matrices are averaged over seeds.
Data from 2023 on stay closed.

**Decisions.** One observation per quarter.
1. Risk forecast: the VAE wins if its correlation error is below the linear twin's with t > 3.
2. Goal of the project: it wins if the entropy portfolio's balance on the holding quarter is higher than the twin's
   with t > 2, averaged over five random halves of the universe.
3. Largest loss, volatility and Sharpe are reported, not used to decide. `mix` (average with the twin) and `direct`
   (network without latent, one seed) are secondary.
4. Nothing is changed after seeing these results. A failure is reported as a failure.

**Amendment, 2026-12-25 16:20, before any result.** On the owner's request the test runs on the files received so far:
7,030 of 8,934 tickers, in alphabetical order (A to SB). The cut has no link with survival or risk. Panel
`data/panels/partial500.npz`: 1,658 stocks ever in the universe, 486 dead before the end. Everything else is unchanged.
The years 2016-2021 are used up by this run; a later run on the full file is a robustness check, not a new test.

## Results (2026-12-25): forecast criterion passed narrowly, portfolio criterion failed

22 separate quarters, 2016-2021, three seeds averaged.

| | Correlation error | vs twin | Entropy balance | vs twin |
|---|---|---|---|---|
| PCA 10 | 0.2366 | t = 8.5 worse | 5.333 | t = 0.5 |
| Linear twin | 0.1736 | | 5.246 | |
| **vaelocal** | **0.1588** | **t = -3.1, 20 of 22 quarters** | **5.247** | **t = 0.0** |
| mix (secondary) | 0.1578 | t = -9.1, 21 of 22 | 5.273 | t = 0.4 |

1. Risk forecast: **passed**, barely (threshold 3). Single seeds give t = 1.8, 0.7 and 4.9: averaging seeds matters.
2. Balance of the portfolio: **failed**. Plain PCA does as well as every learned model.
3. Volatility, largest loss and Sharpe do not separate the models either: entropy portfolios lose 33-36 % at worst
   and have a Sharpe of 0.64-0.72, against 41.5 % and 0.72 for equal weight.
The network without latent (one seed) gains 0.0129, t = 3.3, against 0.0102, t = 1.8 for vaelocal on the same seed:
no evidence that the latent improves the forecast.

**Follow-up, same day.** Criterion 2 used a score that could barely see a difference (see `docs/audit_portfolio/INDEX.md`).
With a better score, chosen afterwards on 2006-2015, the VAE still does not beat the linear model: the verdict stands.
