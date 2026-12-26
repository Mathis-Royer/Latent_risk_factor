# Pretraining the cross-stock VAE: rules fixed on 2026-12-25, before any result

**Question.** Does more data help, and which kind: 85 years of real portfolios (`real`), or invented stocks around the
real common moves (`sim`)? Built by `scripts/build_pretrain.py` from the daily files of Kenneth French.

**Recipe.** Pretrain 2,500 steps on dates before 2012, choice on 2012-13. Then the usual training on real stocks
(1,500 steps, folds 2014, 2016, 2018, same file as the models without pretraining), starting from the pretrained weights.
The linear twin goes through exactly the same steps. Nothing used in pretraining is later than 2013.

**Judgement.** Clean file `top500.npz`, quarters 2016-2026: fold 2014 on 2016-17, 2016 on 2018-19, 2018 on 2020-26.
These years have been looked at before: this measures the effect of pretraining, it is not a new untouched test.
Matrices averaged over the same seeds on both sides. Main measure: correlation error of `vaelocal` after pretraining
against `vaelocal` without. Helps if t > 3 for a kind (two kinds are tried). Then, as consequences: error against the
linear twin given the same pretraining, portfolio score, and Sharpe ratio with its interval.
Two seeds first; a third only if the total stays under 3 $.

**Expected.** A better or steadier risk forecast; probably no visible change of the Sharpe ratio.

## Results (2026-12-25, three seeds, 43 quarters 2016-2026)
| vaelocal | Correlation error | vs without | vs own linear twin | Portfolio score vs without | Sharpe |
|---|---|---|---|---|---|
| without pretraining | 0.1518 | | t = -6.4 | | 0.41 |
| after real portfolios | 0.1486 | -0.0033, t = -1.8 | t = -10.0 | t = -1.6 | 0.51 |
| after simulated stocks | **0.1473** | **-0.0045, t = -3.8**, better with each seed | t = -8.5 | t = -0.4 | 0.39 |
Linear twin 0.1722, PCA 0.2363. Sharpe: linear 0.47, PCA 0.58; every interval contains 0. Cost 2.44 $.

1. **Simulated market: helps** (rule t > 3 met). **Real portfolios: not proven.** The gain is about 3 % of the error.
2. **No effect on portfolios.** The ten main forecast risks hold 45 % of future variance for all learned models, linear
   included (PCA 44 %): what pretraining improves is not what a balanced portfolio uses.
3. **It replaces missing data.** Gain by fold, simulated: 0.0114 (10 years of real stocks), 0.0093 (12), 0.0011 (14).
   Real portfolios: all the gain comes from five quarters, mostly late 2016 where the plain VAE was over-confident.
4. **What the network learns is general.** Fitted on portfolios before 2012 and never on a stock, it beats the linear
   model fitted on stocks (-0.0089, t = -7.3). Simulation alone: -0.0065, t = -1.7 (`docs/audit_portfolio/d18.py`).
5. First look at the forecast after 2021: error 0.169 linear, 0.142 VAE on 2022-2026, with models fitted before 2018.

Limits: the pretrained models had 2,500 more steps, without a control arm for that alone (longer training had not helped
the allocators); the years had been used before; one draw of the simulated market.
