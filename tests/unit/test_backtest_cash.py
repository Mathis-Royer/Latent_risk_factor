"""Tests of the share of cash."""

import numpy as np

from scripts.backtest_cash import cash_rule, compare, sharpe


def test_share_uses_only_returns_two_days_old() -> None:
    g = np.random.default_rng(0)
    r, bill, before = g.normal(size=300) * 0.01, np.zeros(300), g.normal(size=63) * 0.01
    share = cash_rule(r, bill, 0.08, before)[1]
    crash = r.copy()
    crash[200] = -0.3
    other = cash_rule(crash, bill, 0.08, before)[1]
    assert np.allclose(share[:202], other[:202]) and other[202] < 0.6 * share[202]


def test_full_cash_earns_the_bill_and_calm_markets_are_fully_invested() -> None:
    r, bill = np.full(100, 0.001), np.full(100, 0.0002)
    x, share = cash_rule(r, bill, 0.08, np.full(63, 0.001))
    assert np.allclose(share, 1) and np.allclose(x, r)
    x, share = cash_rule(r, bill, 1e-9, np.full(63, 0.001))
    assert share.max() < 1e-6 and np.allclose(x, bill, atol=1e-6)


def test_constant_cash_does_not_change_the_sharpe() -> None:
    x = np.random.default_rng(0).normal(size=1000) * 0.01 + 0.0004
    assert np.isclose(sharpe(x), sharpe(0.4 * x))
    d, lo, hi = compare(x, 0.4 * x)
    assert abs(d) < 1e-9 and abs(lo) < 1e-9 and abs(hi) < 1e-9
