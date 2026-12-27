# Code layout

| Path | Content |
|---|---|
| `src/risknet/` | `data.py` (daily file), `model.py`, `train.py`, `volatility.py`, `classic.py` (PCA, shrinkage), `portfolio.py`, `backtest.py` (daily account), `reference.py` (repair of prices) |
| `src/returns/` | `monthly.py` (monthly file), `account.py` (monthly account), `daily.py`, `models.py` |
| `src/judge.py` | Sharpe ratio corrected for the number of trials |
| `src/data_pipeline/tiingo_keys.py` | Reads the keys |
| `scripts/download_tiingo.py`, `build_market.py`, `build_monthly.py` | From the vendors to the two data files |
| `src/world.py`, `scripts/build_world.py`, `download_world.py` | The single file of every asset and market, and how to read it |
| `docs/latent/*.py`, `scripts/run_tests.py` | Quick tests, and the table of their answers (`docs/TESTS.md`, `docs/tests/`) |
| `scripts/build_pretrain.py`, `build_panel.py` | Invented markets with planted risks; rules shared by the builders |
| `scripts/train_risknet.py`, `evaluate_risknet.py`, `modal_risknet.py`, `watch_training.py` | Train, judge, rent a GPU, watch |
| `docs/pilot/*.py`, `docs/gap/*.py` | Studies of the first trainings and of the gap with the index; kept links and weights in `results/gap/` |
| `docs/trials.csv` | One line per series of trials |

Outside git: `data/world.duckdb`, `data/panels/`, `data/tiingo_world/`, `data/tiingo_v2/`, `data/external/`, `results/`.
