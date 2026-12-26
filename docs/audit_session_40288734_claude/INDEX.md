# Independent audit of session 40288734 (2026-12-25)

Question: was the work done correctly, do its conclusions hold, what should come next? Everything here was recomputed
from the saved models with independent code. Added: 24 small trainings (repetitions without latent layer, the control
missing from the pretraining test, a readable rival) and a panel of 500 stocks per date that no test had used. Another
agent audited the same session separately ([audit_session_40288734](../audit_session_40288734/INDEX.md)). The two agree
on the statistics, the "VAE" label and the backtest defects; that audit did not test section 2 below.

**Answer.** The figures are right and no future information leaks into the inputs. Three conclusions do not hold: that a
better risk forecast is useless for portfolios, that a simulated market is what improved the network, and that the model
is a VAE. The network was also poorly trained: an ordinary recipe on real stocks alone gives the best forecast so far.

"Error" = Gaussian loss per stock-day on the next 63 days (lower is better). 43 separate quarters, 2016-2026. t is
corrected for links between neighbouring quarters (Newey-West, 4 lags); intervals resample blocks of 4 quarters.

## 1. Verdict on each conclusion
| Conclusion of the session | Verdict | Evidence |
|---|---|---|
| The network forecasts links between stocks better than the linear model | **Holds** | 0.1518 against 0.1722, t = -4.1, 39 of 43 quarters. On 500 other stocks -0.0148, t = -4.0, and as much on stocks it never met (-0.0078) as on the others (-0.0091), at equal group size |
| ... and passed its frozen criterion (t > 3 on 2016-21) | **Only with a plain t** | Corrected: 2.4. The later years, 2022-26, confirm (4.2) |
| Nothing simpler was missed | **Holds** | Non-linear shrinkage 0.1792, linear Ledoit-Wolf 0.25 or more, a readable 225-parameter model that averages links over neighbours 0.1652 |
| It is a VAE | **Does not hold** | Same network without latent layer, three repetitions: 0.1523 against 0.1518, t = 0.3. The "latents" are the first 20 directions of the network's own matrix. What works is attention: each link is averaged over similar stocks. Switch that off and the error is 0.1775, worse than the linear model |
| The better forecast brings nothing to a portfolio, with or without short selling | **Does not hold** | True for the session's portfolio (long only, about 25 names). False for books that follow views and hedge the rest: section 2 |
| A simulated market improves the network, more than real portfolios | **Does not hold** | With as many steps in total, on real stocks alone, an ordinary recipe reaches 0.1417 against 0.1473 (t = -2.5), and -0.0054 on the 500 other stocks (t = -3.6). Simulated against real portfolios: t = -0.5 on the test stocks, reversed on the 500 others (1.6) and on stocks never met (3.4) |
| Learning the portfolio directly does not help | **Not conclusive** | In two variants of three the gradient ignores how the directions of risk move (`src/forecast_vae/allocate.py:96`). The third also failed. All were tried on the one kind of portfolio where no model helps |
| The cash rule lowers losses, not quality | **Holds, little power** | An honest negative. The test could only have seen a very large gap (section 4) |
| A longer history helps | **Not proven** | One repetition, one fold |
| 2016-2021 and 2023+ "never used" | **Inexact** | The first audit had used 2005-2022; 2023+ served for the cash rule, then again for pretraining |

## 2. Where a better risk forecast pays
Every model gets the same views and the same volatilities and builds the same books: as much sold as bought, 200 % gross,
at most 2 % per stock, held one quarter, before costs. Only the forecast links differ. Volatility reached for the same
expected gain, against the linear model:

| | 500 stocks of the tests | 500 other stocks | of which never met (226 per date) |
|---|---|---|---|
| PCA | +17.3 % | +12.4 % | +5.3 % |
| Non-linear shrinkage | +6.3 % | +6.2 % | +3.3 % |
| Readable model, 225 parameters | -1.5 % | -1.2 % | -0.9 % |
| **Audited network** | **-6.5 %**, t -10.7, 43/43 | **-4.9 %**, t -5.8, 37/43 | -3.3 %, t -3.7, 34/43 |
| After simulated pretraining | -6.9 % | -5.0 % | -3.0 % |
| **Trained with the ordinary recipe** | **-8.8 %**, t -13.4, 42/43 | **-7.2 %**, t -8.5, 39/43 | **-4.8 %**, t -6.1, 36/43 |

The ordinary recipe beats the audited network directly (-2.5 %, t -6.9; other stocks -2.4 %, t -6.4) and the pretrained one
(-2.0 %, t -4.9; -2.3 %, t -9.2). Independent bets really held: PCA 18.4, linear 19.5, audited network 22.6, ordinary recipe
23.1 (other stocks 18.7, 19.8, 22.7, 22.9).

- By signal, ordinary recipe: momentum -12.3 %, one-month reversal -11.0 %, low risk -6.3 %, second-year reversal -5.3 %,
  random views -4.5 %. The audited network gave nothing on low risk.
- Audited network by period: -4.2 % (2016-17), -5.5 % (2018-19), -8.3 % (2020-21), -7.1 % (2022-26, 19 of 19 quarters with
  the 2018 network).
- Same result with a limit of 1 % or 5 % per stock (-6.7 %, -6.4 %).
- The gain comes from attention: without learned neighbours +1.8 % instead of -6.4 %.

| Kind of portfolio | Audited network | Ordinary recipe |
|---|---|---|
| Buys and sells short, same expected gain | -6.5 % (other stocks -4.9 %) | -8.8 % (-7.2 %) |
| Buys only, judged against the equal-weight index, 3 % per stock, same expected gain | -0.9 %, t -1.3 (+0.1 %) | -3.4 %, t -4.6 (-2.9 %, t -3.3) |
| Buys only, balanced risks, 5 % per stock (the session's) | 10.8 % volatility against 10.9 %, nothing | 11.0 %, nothing |

Why the session missed it: its portfolio holds about 25 names, most of them at the 5 % limit, and nearly all its risk is
the market, which every model forecasts equally well. Its short-selling test (`docs/audit_portfolio/d10.py`) asked for the
least risky portfolio. The gain appears when a view must be followed and everything else hedged.

What this is not: a source of return. At equal risk, 6 to 9 % less volatility multiplies the Sharpe ratio of a signal by
1.07 to 1.10. If the signal earns nothing, neither does the book, and these four are not shown to earn money after costs.

## 3. Defects to repair before any new result
1. **Companies already gone are bought.** The universe is up to 20 days old (`src/forecast_vae/data.py:73`). On 22 of 43
   dates it holds stocks that no longer trade. They look calm, so the audited portfolio buys them on 11 dates, up to 10 %.
2. Signal and execution use the same close (`scripts/backtest_cash.py`).
3. `scripts/compare_styles.py:122` and d16 read one repetition only, without saying so.
4. The loss cuts returns at 5 standard deviations and divides by the volatility of the future quarter. At the real size of
   returns the advantage of the network is -0.0070, t = -1.6; without January-March 2020, -0.0108, t = -3.0.
5. No record of the trials (192 saved models, about 18 settings), nothing committed, one-line scripts, d2, d7, d8 lost.

## 4. Practices missing
- **Training.** 1,500 steps; the step kept is the best on two years of overlapping dates, a noisy guide (the error moves by
  0.015 between two checks). Five of 12 networks were still improving at the end, two were kept at step 225 and 300.
- **Repetitions.** One to three. Averaging nine (0.1461) gives as much as pretraining (0.1473).
- **Statistics.** Plain t on linked quarters (link 0.64 from one to the next). Two results compared through their separate
  t instead of directly (simulated against real).
- **Yardstick.** A risk model judged on the Sharpe ratio: on the four years kept aside the smallest gap found 8 times out
  of 10 is 0.72, and a true gap of 0.10 would need about 200 years. "Risk for the same gain" needs 1.5 to 2.5 years.
- **Scope.** One horizon (63 days), no search of settings, no refit after 2018 (harmless so far).

## 5. Checked, no problem found
Future replaced by noise leaves the inputs unchanged; validation separated from training and test; exchange test symbols
and index funds absent; delistings within a quarter have little effect after 2016 (118 cases, median last month +1 %).
Suspicions of this audit that were refuted: volatility as the forgotten lever, a small model doing as well, a network that
only knows the stocks it was trained on.

**Correction of 26 December 2026.** This list also said "weak baselines". That was wrong for PCA: the session used 10
factors over one year. With 40 factors over five years, on the same 43 quarters, its error is 0.1988 instead of 0.2363, and
its hedged books take 10.8 % more risk than the linear model instead of 17.3 %. The linear model still beats the best PCA
(t = -4.8), so the ranking of section 2 stands, but more than half of the gap was the setting.
"Index funds absent" was not quite true either: a few exchange-traded notes (GDXU, NRGD, NRGU, NVDQ, AIQ) were in the panels
on some dates since 2021, three of the 500 stocks at most. On every tradable stock they weigh far more:
[risknet](../risknet/INDEX.md), section 2.

## 6. Recommendations, in order
1. **Choose the portfolio first.** Hedged by short sales: the network pays most. Long only against an index: it pays less.
   Long only with 25 names: keep the linear model and stop there.
2. **Repair the backtest** (section 3, points 1 and 2) and commit the work.
3. **Keep the attention network with the ordinary recipe; drop the latent layer and the word VAE.** Average about ten
   repetitions.
4. **Judge on risk for the same expected gain and on independent bets**: separate quarters, corrected t, references =
   linear, shrinkage, 225-parameter model. Write down every trial.
5. **Next gains to try, not tested here:** 1,000 to 1,500 stocks per date instead of 500 (already on disk); training on the
   hedged books themselves, whose solution is a closed formula; several horizons; a loss that keeps the crashes;
   pretraining again, but on top of the right recipe.
6. **Confirm forward**: freeze the models and follow the books from January 2027.
7. **Expected returns only then**, on hedged books, after costs, on the years since 2009. The public momentum factor has a
   Sharpe of 0.50 since 1926 but 0.00 (+- 0.24) since 2009, before costs: a century-long test would say yes because of a
   world that is gone.

## 7. Limits of this audit
- Section 2 was found after trying about ten uses, on years already used. The 500 other stocks are a real check, but they
  went through the same years, and 55 % of them had been in the training file at some earlier date.
- Before costs. Turnover was the same for the linear model and the audited network.
- The ordinary recipe was fixed before its first run and never tuned, but it changes several things at once (4,000 steps,
  learning rate brought to zero, averaged weights, last model kept, no latent layer): it shows that pretraining is not
  needed, not which ingredient matters. On the choice years 2016-17 its error rose during training in two repetitions of
  three (0.21 to 0.25 and 0.31) without harm on the test years: to be watched.

## 8. Rerun
From the project root; `F` = an empty folder. About 3 minutes per panel on this Mac. The extra models are kept in
`results/fvae/audit/` and the other 500 stocks in `data/panels/next500.npz` (both ignored by git).
```
P=docs/audit_session_40288734_claude
AUDIT_RUNS=results/fvae/audit python $P/matrices.py data/panels/top500.npz $F
python $P/small_models.py 2014 data/panels/top500.npz $F       # then 2016 and 2018
python $P/errors.py $F; python $P/books.py $F; python $P/checks.py $F
python $P/index_fund.py $F 0 1 $F/index.npz; python $P/index_fund.py show $F/index.npz
python $P/ablation.py 0 1 $F/ablation.npz; python $P/ablation.py show $F/ablation.npz
```
Same commands with `data/panels/next500.npz` (built by `fresh_panel.py`) for the other stocks; add
`data/panels/next500.npz data/panels/partial500.npz` after `$F` to `errors.py`, `books.py` or `checks.py` to keep only the
stocks never met. New training: `control_training.py FOLD SEED results/fvae/audit/control` (8 minutes for three at a time).
