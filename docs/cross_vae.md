# Cross-sectional VAE: design and first pilot (2026-12-25)

Why it exists: `docs/audit_forecast_vae/INDEX.md`. Code: `src/forecast_vae/cross.py`, `scripts/train_cross_vae.py`,
`scripts/evaluate_cross_vae.py`.

## Design
All stocks of a date are read together. Inputs: nine past correlation matrices with the market removed (63 days to
5 years, weekly, worst days, low-rank), 16 price ranks per stock, a market state. Stocks attend to each other and get
one Gaussian latent each. The decoder outputs a valid correlation matrix for the next 63 days. Past matrices also
reach the decoder directly, so the latent corrects a linear base. The linear twin uses the same inputs and loss and
gets as many steps as twin + VAE. Volatility is outside the comparison.

## Results
Synthetic gate (threshold 20 % fixed beforehand): VAE closes 41 % of the gap from twin to truth, untrained 3 %.

Real data, old panel, one seed. Three folds (fit before 2008 / 2010 / 2012, choice on the next two years, judgement on
the two after): 23 separate quarters, 2010-2015.

| | Correlation error | Difference with twin |
|---|---|---|
| PCA 10 | 0.2155 | +0.0427, t = 11.1 |
| Linear twin | 0.1728 | |
| Untrained VAE | 0.1708 | -0.0020, t = -1.4 |
| VAE | 0.1650 | -0.0078, t = -1.0; better in 19 of 23 quarters |

- One quarter (July-September 2012) costs 0.149, against a usual gain of 0.01-0.04. The VAE expected a mean
  correlation of 0.63, the twin 0.54; 0.28 happened. Near-duplicate stocks do not explain gain or loss.
- Portfolios: entropy balance VAE 4.38, twin 4.35, PCA 4.23; no difference is significant (VAE vs twin t = 0.2).
- Found after the fact on the judged quarters, hence leads and not results: averaging the VAE and twin matrices gives
  t = 4.2 and 21 of 23 quarters; removing the latent's effect on the market link gives t = 2.3.

- **The latent space nearly collapsed:** 1, 2 and 1 active latents out of 16 in the three folds, despite automatic cuts
  of the KL weight. Pair links that bypass the latent probably carry most of the gain. This is a deep cross-stock
  risk model more than a VAE; whether the latent adds anything needs an arm without it.

These 23 quarters have now been looked at. Any variant chosen from them must be judged on other data.

## Next, fixed before running
1. Candidate: average of VAE and twin matrices. Judge on the v2 panel, several seeds, years not yet opened.
2. Arm without latent, and an arm where links reach the decoder only through the latent.
3. The balance step uses ten eigen-directions and barely reacts to better correlations: study it separately.

## Second round, same development quarters (2026-12-25)
Correlation error against the linear twin (0.1728), 23 quarters. All pass through the latent except `direct`.

| Variant | Error | Gain | t | Quarters won |
|---|---|---|---|---|
| direct: network, no latent | 0.1636 | +0.0092 | 2.4 | 21 |
| linear, 32 latents | 0.1798 | -0.0070 | -3.4 | 5 |
| VAE, 20 latents | 0.1728 | 0.0000 | 0.0 | 7 |
| VAE, 32 latents | 0.1728 | 0.0000 | 0.0 | 9 |
| VAE, 96 latents | 0.1756 | -0.0028 | -1.2 | 6 |
| **VAE, 20 latents + small links** | **0.1620** | **+0.0108** | **5.8** | **23** |

- With a KL weight of 0.1 every latent but the market died on the synthetic market; 0.01 kept the hidden sectors.
- On synthetic markets with 6 to 28 sectors the number of strong latents follows the truth, as five-year PCA does; with
  no sector it still reports 26. The count of active latents is not a measure of how many risks exist.
- Real data: 11-13 components stand above the noise edge with one year of history, 22-28 with five.
- Room for better portfolios (future knowledge used on purpose): balance goes from 4.35 (twin) to 5.10 when half of the
  realized correlations are known; true volatilities do not change balance but cut portfolio volatility from 10.2 %
  to 7.9 %.

The final test is fixed in `docs/cross_vae_final_protocol.md`.
