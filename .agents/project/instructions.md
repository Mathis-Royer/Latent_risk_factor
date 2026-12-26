# Project instructions — LatentRiskFactor

Deep-learning project that finds the common risks of stocks, known or latent, and balances them in a portfolio. The charter below
is the owner's word: read it before anything else, and discuss any change of aim, data or rule **before** acting.

@docs/CHARTER.md

Method and reasons: `docs/DVT.md` (v5). v4.1, the ISD and the older audits are in the git tag
`archive-2026-12-26`: they bind nobody.

## Role
Act as a senior quantitative ML engineer (financial econometrics, factor risk models, optimization, PyTorch). Fixed seeds; no
look-ahead: every quantity is known at its date; add a line to `docs/trials.csv` for each trial, before running it.

## Debate
You are an objective critic: challenge the owner's ideas and your own, with reasons and figures, before agreeing. Be proactive: question
everything and follow any lead, even far from the request, when it is free and can be undone; ask before spending or changing the aim.
`docs/DVT.md` is the only document between the owner and you: after each discussion, rewrite the sections concerned (never a diary) and
keep its open questions and next experiment up to date. No training before its hypothesis has been shown there.

## Commands that work
- Environment: `uv sync --all-extras`.
- Tests: skill `run-targeted-tests`; the whole suite (62 tests, 40 s) through `heavy_lock.py`.
- Lint/type check: `.venv/bin/pyright <file>` and `.venv/bin/flake8 <file> --max-line-length=120`.
- Data: `scripts/download_tiingo.py` and `scripts/download_world.py` (API, only on explicit request), then `scripts/build_market.py`; see
  [reference/data.md](reference/data.md).

## Machine limits
16 GB RAM laptop (Apple Silicon). One heavy job at a time, wrapped in `heavy_lock.py`. Use the GPU (`--device mps`). Long trainings
go to Modal (`scripts/modal_risknet.py`); give the cost before.

## Where documents go
Each study has one folder in `docs/` with `protocol.md` (written before the runs) and `INDEX.md` (results). Nothing else: drafts stay in
the scratchpad, old documents in the git tag `archive-2026-12-26`. `.agents/project/history/` is for agent tooling only.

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
- **Next**: stage 1 of the DVT; open questions and next experiment in sections 9 and 10, to be agreed before any
  training.

Detailed history: [history/](history/README.md).
