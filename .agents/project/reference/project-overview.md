# Project overview

Aim and rules: `docs/CHARTER.md`. Method: `docs/DVT.md`. Code layout: [structure.md](structure.md). Data: [data.md](data.md).

| Study | Question | Code | Results |
|---|---|---|---|
| Risk models | Which model forecasts best how stocks move together? | `src/risknet/`, `scripts/train_risknet.py`, `scripts/evaluate_risknet.py`, `scripts/modal_risknet.py` | `docs/risknet/INDEX.md` |
| Latent risks (running) | Which hidden risks can be found, and what are they worth? | `docs/latent/`, `scripts/run_tests.py` | `docs/TESTS.md` |
| First trainings | Which form of network draws the best map? | `scripts/train_risknet.py`, `docs/pilot/judge.py` | `docs/pilot/INDEX.md` |
| Gap with the S&P 500 | Where does it come from, how to come nearer? | `docs/gap/direct.py`, `tilt.py`, `look.py`, `whole.py`, `xray.py` | `docs/gap/INDEX.md` |
| Balance | Does a balanced portfolio stand up to every kind of market? | `docs/balance/study.py`, `mix.py` | `docs/balance/INDEX.md` |
| Returns (closed) | Is there a signal that pays its costs? | `src/returns/`, `scripts/evaluate_signal.py`, `docs/signal/checks.py` | `docs/signal/INDEX.md` |

Everything older (first VAE pipeline, ISD, audits, redesigns, notebooks) is in the git tag `archive-2026-12-26`. It is history.

Platforms: Python 3.11, PyTorch on the Mac (MPS) or on Modal (`scripts/modal_risknet.py`, billed by the second).
