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
everything and follow any lead, even far from the request, when it is free and can be undone. Quick tests: run them at once. Paid, or longer
than 30 minutes: ask first. Never stop at a result: find its cause. Never conclude without period, market, number of stocks and
limits. At each exchange: answer every remark, reread all of `docs/`, update what is touched, commit. **End each work with the list of
files changed and where in each.** A remark of the owner is a subject to discuss and criticise, not an order; treat all remarks together. At each
exchange, have part of the documents attacked by read-only sub-agents (Opus, low effort, in parallel; the owner allows it) and check their claims.
Write documents to the standard of a research paper.
**Since 27 December 2026 `docs/pipeline/pipeline.tex` (French, with its PDF) is the only interface with the owner on the pipeline**: each remark is
sorted (misunderstanding, change, weak choice, disagreement) and answered by changing the text. The reply in the chat gives
the link and answers, remark by remark, what the document does not explain by itself (sort of the remark, reason, what changed and where). It reads at any time as a
finished scientific report: impersonal, self-contained headings, no trace of the discussion, of its author's hesitations, of a register of remarks or of its own
versions. Only the marks V0, EXISTANT, RETIRÉ and OUVERT tell the state of a choice.
The code never departs from it without being written there first. V0 restarts from a VAE; attention is the fallback.
`docs/DVT.md` keeps the methods and results behind it (its V0 defers to the pipeline document): after each discussion, rewrite the sections concerned (never a diary) and
keep its open questions and next experiment up to date. No training before its hypothesis has been shown there.

## Commands that work
- Environment: `uv sync --all-extras`.
- Tests: skill `run-targeted-tests`; the whole suite (62 tests, 40 s) through `heavy_lock.py`.
- Lint/type check: `.venv/bin/pyright <file>` and `.venv/bin/flake8 <file> --max-line-length=120`.
- Quick tests of the DVT: `.venv/bin/python scripts/run_tests.py --run stale` through `heavy_lock.py` (4 min for all); it rewrites
  `docs/TESTS.md`. A new quick test is a script of `docs/latent/` ending with a `KEY` line, listed in `QUICK`; long ones go to `docs/tests/long.csv`,
  choices of method to `docs/tests/choices.csv` (after measuring one: `--measured "its name"`).
- Data: `scripts/download_tiingo.py` and `scripts/download_world.py` (API, only on explicit request), then `scripts/build_market.py` and `scripts/build_world.py`; see
  [reference/data.md](reference/data.md).

## Machine limits
16 GB RAM laptop (Apple Silicon). One heavy job at a time, wrapped in `heavy_lock.py`. Use the GPU (`--device mps`). Long trainings
go to Modal (`scripts/modal_campaign.py`, entry points `main` and `studies` (any script of `docs/`): 5 minutes and about 0.15 dollar per run of 3,000 steps, against 30 on the laptop); give the cost before.

## Where documents go
`docs/pipeline/` (interface document, figures, `facts.py` that recomputes its figures; build: `latexmk -pdf pipeline.tex` there),
`docs/DVT.md` (method and priorities), `docs/TESTS.md` (every test and its answer, written by a script). Each study has one folder in `docs/` with `protocol.md` (written before the runs) and `INDEX.md` (results). Nothing else: drafts stay in
the scratchpad, old documents in the git tag `archive-2026-12-26`. `.agents/project/history/` is for agent tooling only.

## Never edit
Secrets and licences (`keys.txt`, `data/tiingo_keys.txt`, `Colab_config.txt`, `mosek.lic`) and the raw data cache
(`data/tiingo_raw/`). Listed as regexes in `protected-paths.txt`.

## Current state (2026-12-27)
- **Owner's decisions**: shares under 1 dollar are kept; buying only; the old Colab results are no evidence.
- **Data**: every new study starts from `data/world.duckdb` (all markets, through `src/world.py`), `data/panels/market.npz` (America, daily) or
  `data/panels/monthly.npz` (monthly, dead companies included). Their defects are in `data/findings.md` and inside the files: see
  [reference/data.md](reference/data.md).
- **Map** (`docs/pilot/INDEX.md`): attention trained for 3,000 steps finds 53 real risks of 60 against 43 for a PCA given the same returns, and 28 against 21 in China, never seen. A layer of 64 risks with the weak links
  kept beside it gives the map without loss: it is the model kept. VAE last.
- **Use of the map**: latent risks are 4 % of the variance of the index (8 to 11 % since 2024), the market 95 %: evenness between latent risks only does not protect. With the market among the risks and a small total risk (the owner's complete aim, G19 of `docs/gap/INDEX.md`),
  the portfolio is steadier than the index, for 3 points of return a year less; the part of balance itself is not proven. A register of old risks brings nothing.
- **Near the S&P 500** (`docs/gap/INDEX.md`): the gap came from the size of companies. A network that starts from the weights of the index (it has no map) keeps the return less half a point with 14 % less volatility; the
  Sharpe ratio is not proven better. Bonds and gold cut falls by a third to a half, no better Sharpe ratio over 1954-2025.
- **Earlier studies**: `docs/risknet/INDEX.md`, `docs/balance/INDEX.md` (1973-2025), `docs/signal/INDEX.md` (closed: returns cannot be forecast from prices after costs).
- **2014-2026 has been looked at many times**: it describes, it proves nothing.
- **V0, choices of 27 December 2026**: volume out of the model; the portfolio maximises diversification (ratio of Choueifaty) and evenness, not least variance, which mostly bought the calmest
  stocks (81 % in the calmest fifth); new cleaning rules (`data/findings.md`), not yet applied to `market.npz`; first decision in 2002.
- **Next**: validation by the owner of V0 in `docs/pipeline/pipeline.pdf` (section 12 lists the open decisions); nothing coded before. Then, set aside meanwhile, question 1 of the DVT, section 9: limits on the latent risks of the network that starts from the index; one map for all classes of assets.
- **One network for risks and weights** (G27): no better than the map followed by a formula. Learning again more often than every four years: nothing (G17).
- **Campaign** (`docs/campaign/INDEX.md`): seven changes of training or form (China added, equal days, invented or narrow market first, strong awakenings, 768 stocks, a transformer that reads time), none confirmed. The recipe stays. **One single network** (draw 0, 3,000 steps), never an average, by decision of the owner; 9,000 steps are worse, teaching by others no better.
- **What limits the portfolio** (G28-G32): the volatility of each stock (weighted past, no network) more than the links; at an equal share of the market, more evenness between latent risks changes nothing measurable; bonds and gold lower that share more cheaply than the balanced formula, since 2014 only.

Detailed history: [history/](history/README.md).
