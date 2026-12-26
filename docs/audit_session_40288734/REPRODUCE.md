# Verification record

Review date 2026-12-25. Run from the checkout containing the session's **untracked** research code, local model weights and panels. The tracked base is `672544a`. The interpreter was Python 3.11.14, NumPy 2.4.2, PyTorch 2.10.0. No notebook overrides. No remote compute, training run, new Tiingo requests or API credentials are required for these checks.

[inputs.sha256](inputs.sha256) is a local snapshot of the key source, panel, manifest, history and checkpoint files at review time. It does not attest to the original training input, which was not fingerprinted by the trainer. The original cash evaluation's pre-performance fingerprints of the panel and backtest script match the current files. Nothing here authenticates the provider's raw history. No private prices, per-stock returns, provider credentials or checkpoints are bundled.

## Commands

From the repository root in zsh, with the original session artifacts in place, run commands one at a time. The audit programs generate tables and the forecast script refreshes `quarters.csv` in this directory. The supplied text files contain the captured outputs. All are diagnostics. None updates model state. Local thread counts and the numerical backend can shift the last digits.

```sh
A=docs/audit_session_40288734
L=~/Desktop/agent-kit/scripts/heavy_lock.py
shasum -a 256 -c "$A/inputs.sha256"

python3 "$L" -- .venv/bin/python -m pytest tests/unit/test_{allocate,backtest_cash,build_pretrain,compare_styles,cross_vae,download_tiingo,forecast_portfolio,forecast_vae,data_pipeline,data_quality,interface_contracts,conventions}.py -q --tb=short

python3 "$L" --wait 240 -- env VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/evaluate_cross_vae.py --panel data/panels/partial500.npz --runs results/fvae/final --seeds 0 1 2
.venv/bin/python scripts/evaluate_allocator.py --runs results/fvae/final --tag b --seeds 0 1 2
python3 "$L" --wait 550 -- env VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 timeout 420 .venv/bin/python scripts/evaluate_pretraining.py --seeds 0 1 2

for name in checks forecast execution orders
do
  python3 "$L" --wait 600 -- env VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=. timeout 420 .venv/bin/python -u "$A/$name.py"
done
.venv/bin/pyright "$A"/*.py
.venv/bin/flake8 "$A"/*.py --max-line-length=120
ruff check "$A"/*.py
```

The targeted tests passed 160/160 with seven warnings. These cover a PyTorch scalar conversion, missing/extreme return warnings and old solver gradient warnings. They do not validate the trading ledger or the scientific design. I did not run the full suite. The first attempt at the pretraining replay returned lock status 75. It was retried after serialization and succeeded. An initial finite-difference probe used a capped coordinate with zero sensitivity. The saved probe uses a smaller step away from that cap. The three derivative step sizes agree.

The original ladder replay reached the 150-second limit (exit 124). The retry below reproduced all 50 lines of [the prior output](../audit_forecast_vae/check1_ladder.txt) byte for byte.

```sh
python3 ~/Desktop/agent-kit/scripts/heavy_lock.py --wait 240 -- env VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4 timeout 360 .venv/bin/python -c 'import runpy,torch
with torch.inference_mode():
    runpy.run_path("docs/audit_forecast_vae/check1_ladder.py",run_name="__main__")'
```

## Independent checks

- [checks.py](checks.py) and [output](checks.txt) cover time boundaries, fixed-universe feature perturbation, saved pilot scores, overlap of the two panels, dated test symbols, an analytic covariance rotation and a basis-dependence example.
- [forecast.py](forecast.py) and [output](forecast.txt) load frozen networks, independently decompose the published NLL, compare different target transformations and project the matrices onto common portfolios. Dates and per-window scores are in [quarters.csv](quarters.csv). Rows use the fold selected at their starting date. No forecast after that window is used to set a weight. The last window starts 15 July 2026. The original summary prints the end of the price file instead of the last scored day.
- [execution.py](execution.py) and [output](execution.txt) reconstruct the sleeve ledger with a selectable signal lag using the original methods, fees and cash overlay. Test 1 is linear cash minus fully invested linear, 2 network cash minus linear cash, 3 linear cash minus fully invested equal weight, 4 fully invested network minus fully invested linear. Intervals use the original 4,000 paired circular resamples. Costs compare original sleeve turnover to daily net equity turnover after initialization, excluding cash overlay trades.
- [orders.py](orders.py) and [output](orders.txt) use the same final weights and schedule, comparing the target against drifted positions in the renewed sleeve. An ended line has no finite return at or after the assumed execution close. The report counts dates where positive buys across such lines exceed 0.001 of the renewed sleeve. It is a retrospective flag. The ATVI example was checked against the issuer filing.

### Reading the quarterly file

A bare model column is the published standardized score. `_det` is half log determinant per stock. `_ratio` is the whitened mean square. `_raw` retains the panel's own data treatment but uses only ex-ante scales. `_past_clip` clips this variant to ±5. `_future_uncapped` removes the final ±5 clip from the realized-scale target. `_filtered` removes incomplete or extreme name-windows only when scoring the frozen matrices. `_equal`, `_iv`, `_linear_w`, `_vae_w` measure projected QLIKE losses on a common portfolio. `weight_distance` is half the sum of absolute differences in the two fully invested weight vectors. The `direct` versus `vaelocal none s0` comparison pairs seed 0.

Each forecast contrast is first loss minus second loss. The ordinary statistic divides the mean by the sample standard error. The HAC statistic uses the Bartlett kernel and the sum of centered cross-products with weights 1 − lag/5 through lag four, with no small-sample adjustment. CI4 gives the 2.5% and 97.5% percentiles of 10,000 circular four-window block resamples of the paired difference, RNG seed 42. Neither interval includes model reselection or retraining. The controls in this audit were chosen after the original results.

## Replayed reference tables

| Partial universe, 22 windows | Correlation score | Effective bets | Full-series volatility | Max loss | Gross Sharpe |
|---|---:|---:|---:|---:|---:|
| PCA entropy | 0.2366 | 5.3331 | 16.09% | 36.3% | 0.64 |
| Twin entropy | 0.1736 | 5.2459 | 15.96% | 33.3% | 0.72 |
| Network entropy | 0.1588 | 5.2472 | 16.34% | 36.2% | 0.69 |
| 50/50 matrix mix | 0.1578 | 5.2729 | 16.21% | 34.8% | 0.71 |

The dates above skip end-of-fold periods. “Full-series” here means the concatenated evaluated days. The mix wins 21/22 against the twin but is secondary. Its advantage against the ordinary network does not carry into the longer sample on average.

| Full universe, three seeds | Standardized loss | Portfolio score | Net Sharpe from March 2016 | Δ Sharpe vs plain network, 95% |
|---|---:|---:|---:|---:|
| PCA | 0.2363 | −12.461 | 0.58 | +0.17 [−0.15, +0.51] |
| Twin | 0.1722 | −12.480 | 0.47 | +0.06 [−0.19, +0.31] |
| Network | 0.1518 | −12.443 | 0.41 | reference |
| Real | 0.1486 | −12.498 | 0.51 | +0.10 [−0.06, +0.27] |
| Simulated | 0.1473 | −12.453 | 0.39 | −0.03 [−0.14, +0.08] |

The portfolio score in the second table averages three random halves per window. The daily net Sharpe uses 500-name universes, overlapping sleeves and bill-rate excess returns with the original simulation defects. Differences use unrounded returns. The allocator replay pools saved JSON across seeds and halves. It does not retrain an allocator or evaluate a single investable portfolio across every session.

## Scope boundary

The initial legacy experiments, external claims about provider plans, old literature summaries, crisis-memory comparisons, every temporary variant and each auxiliary portfolio diagnostic were not rerun. I used the transcript, temporary source where present and saved tables to assess those claims. The old pilot and newer scripts differ in availability of arms and defaults. Current code cannot recreate every historical run from a single command. The primary numerical replications above start from the locally available weights. They are separate from an independent end-to-end retraining experiment.
