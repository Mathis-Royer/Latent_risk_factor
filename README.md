# Latent Risk Factor

A deep model that finds the common risks of stocks, known or latent, from prices only, and balances them in a portfolio of
stocks, government bonds and cash that only buys. Research in progress: nothing here is proven yet, and it is not advice.

- Rules agreed with the owner: [docs/CHARTER.md](docs/CHARTER.md)
- Method and open debates: [docs/DVT.md](docs/DVT.md)
- Everything tested, with its answer: [docs/TESTS.md](docs/TESTS.md)
- Results: [risk models](docs/risknet/INDEX.md), [balanced portfolios, 1973-2025](docs/balance/INDEX.md),
  [forecasts of returns, closed](docs/signal/INDEX.md)
- Defects of the data: [data/findings.md](data/findings.md)

## Setup
Python 3.11 and [uv](https://docs.astral.sh/uv/).
```bash
uv sync --all-extras
uv run pytest tests -q
uv run python scripts/build_world.py      # one file with every asset and market (needs the raw prices)
uv run python scripts/run_tests.py        # what was tested, what is out of date
```
Tiingo keys, only to download prices: `TIINGO_API_KEYS` or `keys.txt` (ignored by git), see
`src/data_pipeline/tiingo_keys.py`.

## Layout
```text
docs/       charter, method, table of tests, one folder per study
src/        world.py (reads the single data file), risknet (risk models, daily account), returns (monthly file and account), judge.py (luck of many trials)
scripts/    download and build the data, train, evaluate
data/       register of defects and corrections; the panels are built locally
tests/
```
The first pipeline (a VAE that read one stock at a time), its specification and its audits are in the git tag
`archive-2026-12-26`: `git show archive-2026-12-26:docs/ISD_vae_latent_risk_factors.md`.
