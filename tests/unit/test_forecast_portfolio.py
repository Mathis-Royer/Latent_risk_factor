"""Tests for the point-in-time universe, the balanced portfolio and its referee."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from build_panel import TEST_SYMBOL, build, select_universe  # noqa: E402

from src.forecast_vae.portfolio import optimize, realized_balance  # noqa: E402


def _arrays(T: int = 700, n: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = np.random.default_rng(0)
    return g.normal(size=(T, n)) * 0.02, np.full((T, n), 10.0), np.tile(np.arange(n, 0, -1) * 1e6, (T, 1))


def test_universe_uses_the_past_only() -> None:
    """Prices, volumes and deaths after the refresh change nothing."""
    r, p, v = _arrays()
    before = select_universe(r, p, v, 600, 5)
    r[600:], p[600:], v[600:, ::-1] = np.nan, 0.01, 1e12
    assert np.array_equal(before, select_universe(r, p, v, 600, 5))


def test_universe_drops_penny_dead_and_duplicate_lines() -> None:
    """Price of the day under $1, no recent trade, second share class."""
    r, p, v = _arrays()
    p[599, 0] = 0.5
    r[590:, 1] = np.nan
    r[:, 3] = r[:, 2] + 1e-5
    assert select_universe(r, p, v, 600, 3).tolist() == [2, 4, 5]


def test_build_keeps_a_stock_that_split_later() -> None:
    """A $20 stock whose adjusted price is 5 cents belongs to the universe."""
    dates = pd.bdate_range("2004-01-01", periods=700)
    g = np.random.default_rng(1)
    frames = [pd.DataFrame({"permno": i, "date": dates, "adj_price": 0.05 * np.cumprod(1 + g.normal(size=700) * 0.02),
                            "raw_close": 20.0, "volume": 1000 * (i + 1)}) for i in range(4)]
    out = build(pd.concat(frames), 4)
    assert (out["universe"][0] >= 0).all() and out["returns"].shape == (700, 4)


def test_entropy_spreads_risk_over_factors() -> None:
    """The balance term raises the number of independent bets actually taken."""
    g = np.random.default_rng(2)
    L = g.normal(size=(60, 4)) * 0.01
    L[:, 0] += 0.02
    F, D = np.diag([1.0, 0.8, 0.6, 0.4]), np.full(60, 0.015 ** 2)
    r = g.normal(size=(4000, 4)) * np.sqrt(np.diag(F)) @ L.T + g.normal(size=(4000, 60)) * 0.015
    flat = np.full(60, 1 / 60)
    w = optimize(L, F, D, 5.0)
    assert abs(w.sum() - 1) < 1e-9 and w.min() >= 0 and w.max() <= 0.05 + 1e-9
    assert realized_balance(w, r, 4)["effective_bets"] > realized_balance(flat, r, 4)["effective_bets"] + 0.5
    mv = optimize(L, F, D, 0.0)
    S = L @ F @ L.T + np.diag(D)
    assert mv @ S @ mv <= w @ S @ w + 1e-12 and mv @ S @ mv < flat @ S @ flat


def test_exchange_test_symbols_are_recognised_and_real_companies_kept() -> None:
    fake = ("ZVZZT", "ZXZZT", "ZJZZT", "CTEST-A", "NTEST", "ZTST", "ZXYZ-A", "CBO")
    real = ("NTST", "TST", "DTST", "STST", "CTST", "ZTS", "TSTC", "CBOE", "IBM")
    assert all(TEST_SYMBOL.match(t) for t in fake) and not any(TEST_SYMBOL.match(t) for t in real)
