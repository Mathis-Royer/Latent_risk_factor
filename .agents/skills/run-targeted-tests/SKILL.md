---
name: run-targeted-tests
description: Run only the tests that cover the Python files changed in LatentRiskFactor, report pass/fail counts and failure summaries. Use after editing src/, scripts/ or tests/, or when asked to test a change. Never runs the whole suite.
---

# Run targeted tests

The full suite is short since the clean-up; run it before a merge, under
`heavy_lock.py` (see `.agents/project/instructions.md`).

## 1. Find what changed
```bash
git diff --name-only HEAD -- '*.py'; git ls-files --others --exclude-standard -- '*.py'
```

## 2. Find the tests that import it (always current, unlike a fixed table)
```bash
# module path src/returns/account.py -> src.returns.account
grep -rlE "from src\.returns\.account import|import src\.returns\.account" tests/
```
## 3. Run
```bash
.venv/bin/python -m pytest tests/unit/test_returns.py -x -q --tb=short
# narrow further: file::Class, file::Class::test, or -k "expression"
```

## 4. Report
Number passed/failed; for each failure the test id and a one-line cause; the exact command used; what was not run.
