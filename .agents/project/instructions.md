# Project instructions — LatentRiskFactor

Deep-learning project that finds the common risks of stocks, known or latent, and balances them in a portfolio. The charter below
is the owner's word: read it before anything else, and discuss any change of aim, data or rule **before** acting.

@docs/CHARTER.md

Method and reasons: `docs/DVT.md` (v5). v4.1, the ISD and the older audits are history: they bind nobody.

## Role
Act as a senior quantitative ML engineer (financial econometrics, factor risk models, optimization, PyTorch). Fixed seeds; no
look-ahead: every quantity is known at its date; add a line to `docs/trials.csv` for each trial, before running it.

## Commands that work
- Environment: `uv sync --all-extras` (MOSEK licence expected at `~/mosek/mosek.lic`; ECOS fallback otherwise).
- Targeted tests: skill `run-targeted-tests` (`.agents/skills/run-targeted-tests/`); never the whole suite unless asked
  or before a merge.
- Full tests: `python3 <agent-kit>/scripts/heavy_lock.py -- .venv/bin/python -m pytest tests -q` (~13 min, 1158 tests).
- Lint/type check: the agent-kit hook reports pyright and flake8 findings after each edit; manual fallback
  `.venv/bin/pyright <file>` and `.venv/bin/flake8 <file> --max-line-length=120`.
- Data: `scripts/download_tiingo.py` (API, only on explicit request) then `--phase merge`; see
  [reference/data.md](reference/data.md).

## Machine limits
16 GB RAM laptop (Apple Silicon). One heavy job at a time (training, diagnostic run, full test suite, full-universe
data processing), wrapped in `heavy_lock.py`. Use the GPU (`--device mps` or `auto`), not `--device cpu`.
Smallest configurations that still answer "does it run":
- synthetic: `scripts/run_diagnostic.py --profile quick --synthetic --n-stocks 20 --n-years 6 --no-benchmarks`
  (the CLI has no config override: for fewer epochs, a smaller K or `n_starts=1`, build the config in Python);
- real data: `scripts/run_diagnostic.py --profile quick --n-stocks 50 --n-years 8` (~13 min, 4.7 GB peak).
Never run the full Tiingo universe (7716 stocks) locally: covariance matrices reach several GB.

## Where documents go
This refines the common rule on durable results. Research content about the strategy (specification, audits of the
strategy, redesigns, literature reviews, dated analyses) goes to `docs/`, next to the DVT and ISD: humans read it.
`.agents/project/history/` keeps records of agent and tooling work only (configuration migrations, kit campaigns).
A new strategy audit gets `docs/audit_<topic>/`; one consolidated `docs/REDESIGN.md` stays the proposal of record.

## Never edit
Secrets and licences (`keys.txt`, `data/tiingo_keys.txt`, `Colab_config.txt`, `mosek.lic`) and the raw data cache
(`data/tiingo_raw/`). Listed as regexes in `protected-paths.txt`.

## Current state (2026-12-26)
- **Owner's decisions**: shares under 1 dollar are kept; the old Colab results are no evidence.
- **Data**: every new study starts from `data/panels/market.npz` (daily) or `data/panels/monthly.npz` (monthly, dead
  companies included). Their defects are in `data/findings.md` and inside the files: see
  [reference/data.md](reference/data.md).
- **Risk** (`docs/risknet/INDEX.md`): an attention network without a latent layer forecasts best, a latent layer does
  not help, the textbook VAE is last. The better forecast pays only when selling short; for a portfolio that only
  buys, the linear model is enough.
- **Balance** (`docs/balance/INDEX.md`): 1973-2025, balanced stocks halve the bad months but not 1973 nor 2008; bonds help.
- **Returns** (`docs/signal/INDEX.md`): study closed, it needs accounts, which the charter leaves out.
- **2014-2026 has been looked at many times**: it describes, it proves nothing.
- **Next**: owner confirms the charter and the list of what goes to the archive; then stage 1 of the DVT.
- **First pipeline** (`src/vae`, `src/risk_model`, `src/portfolio`, `src/walk_forward`...): to be archived, do not extend.

Detailed history: [history/](history/README.md).
