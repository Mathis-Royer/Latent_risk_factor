# Code layout

| Path | Content |
|---|---|
| `src/risknet/` | `data.py` (daily file), `model.py`, `train.py`, `volatility.py`, `classic.py` (PCA, shrinkage), `portfolio.py`, `backtest.py` (daily account), `reference.py` (repair of prices) |
| `src/returns/` | `monthly.py` (monthly file), `account.py` (monthly account), `daily.py`, `models.py` |
| `src/judge.py` | Sharpe ratio corrected for the number of trials |
| `src/data_pipeline/tiingo_keys.py` | Reads the keys |
| `scripts/download_tiingo.py`, `build_market.py`, `build_monthly.py` | From the vendors to the two data files |
| `scripts/build_pretrain.py`, `build_panel.py` | Invented markets with planted risks, and the older panel that it starts from |
| `scripts/train_risknet.py`, `evaluate_risknet.py`, `modal_risknet.py`, `watch_training.py` | Train, judge, rent a GPU, watch |
| `docs/trials.csv` | One line per series of trials |

Outside git: `data/panels/`, `data/tiingo_v2/`, `data/external/`, `results/`.
