"""The corrected Sharpe ratio must not be fooled by the best of many worthless trials."""

import numpy as np

from src.judge import deflated_sharpe


def test_best_of_worthless_trials_rarely_passes() -> None:
    draw = np.random.default_rng(0)
    plain = corrected = 0
    for _ in range(300):
        x = draw.normal(0, 0.02, (50, 144))
        best = x[(x.mean(1) / x.std(1)).argmax()]
        plain += deflated_sharpe(best, 1) > 0.95
        corrected += deflated_sharpe(best, 50) > 0.95
    assert plain > 240
    assert corrected < 30


def test_strong_gain_passes_and_more_trials_lower_it() -> None:
    x = np.random.default_rng(1).normal(0.01, 0.02, 144)
    assert deflated_sharpe(x, 50) > 0.95
    assert deflated_sharpe(x, 1000) <= deflated_sharpe(x, 10)
