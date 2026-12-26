# Forecast VAE: protocol

Status (2026-12-25): pilots run on the old Tiingo panel. They did not test the thesis, because this encoder reads one
stock at a time and cannot see co-movement: see `docs/audit_forecast_vae/INDEX.md`. Do not launch the full stage.

## Goal
From prices only, select stocks and weights so that the risk taken is spread over several sources. Success is judged
in this order: balance of the risk actually taken, largest loss, volatility, Sharpe ratio.

## What changed from the first VAE (`src/vae/`)
| First VAE | Forecast VAE (`src/forecast_vae/`) |
|---|---|
| Rebuilds each stock's past window | Forecasts the joint distribution of the next 63 days of returns |
| Never sees the market | Market return and market-adjusted return are inputs |
| Per-window z-score erases volatility level and trend | Erased levels are given back as 16 price-based ranks |
| Exposures averaged over a stock's life | Exposures recomputed at each date |
| KL weight fixed by theory | 0.1; at 1.0 the latent space collapses on the synthetic gate |

Prices are the only model input. Volume is used solely to choose the most traded stocks.

## Stages
1. **preflight** (synthetic): exposures readable only from the shape of the path, on stocks absent from training.
   The VAE must beat its linear twin by 0.05 per stock-day. Learning unlocks late (up to 900 steps) and, at a
   learning rate of 1e-3, one seed out of three stayed stuck; the default is therefore 3e-4 with 1200 steps.
   A run stuck on real data must be compared with this before blaming the thesis.
2. **pilot** (one seed, 2000 steps): learning curves, time per step, cost.
3. **full** (seeds 0, 1, 2; 6000 steps).

Arms: linear twin (same inputs, loss and decoder), VAE, VAE with a frozen random encoder, PCA with 10 components.
Train 2005-2013, validation 2014-2015, test 2016-2022. From 2023 on: final holdout, opened once.

## Automatic decisions during training (`monitor.py`)
| Sign | Action |
|---|---|
| Loss not finite, or volatility off by a factor of 2 three times | Stop |
| Nothing learned after 25 % of the budget | Stop |
| From 50 %: worse than the linear twin at equal effort | Stop |
| Fewer than 2 informative latents | Halve the KL weight, 3 times at most, then stop |
| 4 evaluations without progress | Halve the learning rate, twice at most, then stop |

`scripts/modal_job.py::control` allows a manual stop, learning-rate or KL change during the run.

Training runs on Modal (T4 GPU, billed by the second); commands are at the top of `scripts/modal_job.py`.

## Success and failure
- Success: the VAE beats the linear twin and the frozen encoder on the test period with the three seeds (t > 3),
  and its entropy portfolio is better balanced than PCA entropy and the random-direction placebo.
- Failure: otherwise. The price-only thesis is then seriously refuted for this architecture and universe.

## Known limits
- Tiingo holds almost no stock that died before 2009, so training years 2005-2008 contain survivors only.
- One training/validation split; a walk-forward is needed before any claim about performance.
