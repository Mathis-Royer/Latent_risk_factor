# Why every model looked alike: audit of the forecast VAE pilots (2026-12-25)

Data: old Tiingo panel (500 stocks per date, few dead stocks). Checks 1-2: eight separate quarters, 2014-2015, one
seed. Checks 3-4: trained on targets before 2012, judged on 15 separate quarters, 2012-2015. Nothing after 2015 was
read. These are development results: no claim holds before a test on the v2 data.
Run from the project root: `.venv/bin/python docs/audit_forecast_vae/check1_ladder.py` (the `.txt` files are outputs).

## Findings
1. **The hybrid pilots did not test the thesis.** With ten principal components as fixed inputs, the predicted
   correlations of the VAE, its linear twin and the untrained VAE all correlate at 0.998 with those of plain PCA.
   About 90 % of the gain over PCA comes from the volatility head. Giving each stock another stock's price path
   changes the VAE's error by 0.0005.
2. **The encoder cannot see co-movement.** It reads one stock at a time and pools over time, so "which stocks moved on
   the same days" is lost. Pair features built from per-stock information explain 4 % of future residual correlation
   at best; one-year PCA explains 14-15 %. `docs/REDESIGN.md` (L1, "Why three blocks") already said so. The synthetic
   gate missed it because its planted pattern was readable stock by stock.
3. **The balance score separates good from bad, not good from good.** Equal weight 1.15, PCA entropy 5.07, a
   portfolio that sees the referee 6.14. VAE + PCA is 0.30 below PCA entropy, t = -1.3. Judging on future days only
   keeps the same ranking, so overlap with PCA's estimation window does not explain it. The level depends on the
   number of components counted (about 2.9 with 3, 6.2 with 20), and the entropy portfolios hold the equivalent of
   23 equal positions.
4. **There is unused information in prices, across stocks.** Out-of-sample R2 on future residual pair correlation:
   PCA 0.142 linear; several windows up to five years 0.165; all price-derived pair features 0.171 linear, 0.185
   non-linear (non-linear gain +0.014, t = 11). Attainable maximum, from half-period reliability: about 0.31.
   Volume shocks and levels add 0.0003 or less.
5. **It reaches portfolios only weakly so far.** Minimum-variance volatility 8.74 % (classic PCA) to 8.46 %
   (non-linear), t = -2.0 among several comparisons. Balance 4.34 to 4.50, t = 1.4. The non-linear matrix has a worse
   joint likelihood than the linear one (0.279 against 0.242): pair-by-pair forecasts do not make a coherent matrix.

## Consequence
Next model: a learner that reads the whole cross-section (stocks attend to each other through their past
co-movements at several horizons) and outputs a coherent factor matrix, trained as a correction to a strong linear
baseline. Its twin is the linear model on the same pair features. Volatility is scored separately from correlation.
