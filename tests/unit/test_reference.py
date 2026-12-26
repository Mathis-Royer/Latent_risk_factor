"""Prices against the reference: who is behind each symbol, and which returns are wrong."""

import numpy as np

from src.risknet.reference import AGREES, DOUBTFUL, REPAIRED, UNKNOWN, link, reconcile

MONTHS, DAYS = 48, 21


def _prices(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Daily log returns, month of each day, monthly log returns."""
    move = np.random.default_rng(0).normal(0, 0.01, (MONTHS * DAYS, n))
    month = np.repeat(np.arange(MONTHS), DAYS)
    return move, month, move.reshape(MONTHS, DAYS, n).sum(1)


def test_a_symbol_that_changes_hands_has_two_companies() -> None:
    _, _, truth = _prices(200)
    own = np.column_stack([truth[:, 7], np.where(np.arange(MONTHS) < 24, truth[:, 3], truth[:, 5]),
                           np.random.default_rng(1).normal(0, 0.05, MONTHS)])
    who = link(own, truth)
    assert (who[:, 0] == 7).all()
    assert (who[:18, 1] == 3).all() and (who[-18:, 1] == 5).all()
    assert (who[:, 2] == -1).all()  # a fund: nobody in the reference moves like it


def test_a_false_split_is_repaired_on_its_day() -> None:
    raw, month, truth = _prices(3)
    right = raw.copy()
    raw[500, 0] += np.log(0.5)  # a distribution that the vendor forgot
    move = raw.copy()
    move[700, 1] = 0.0  # a true fall that our own rule took for an error
    raw[700, 1] = right[700, 1] = -1.0
    truth = right.reshape(MONTHS, DAYS, 3).sum(1)
    truth[:, 2] = np.nan
    state = reconcile(move, raw, month, truth)
    np.testing.assert_allclose(move, right, atol=1e-9)
    assert state[500 // DAYS, 0] == REPAIRED and state[700 // DAYS, 1] == AGREES
    assert (state[:, 2] == UNKNOWN).all()


def test_a_price_that_goes_away_and_comes_back_keeps_the_sum() -> None:
    raw, month, truth = _prices(1)
    raw[300, 0], raw[301, 0] = -2.1, 1.9  # someone else's price for one day; the month as a whole is right
    move = raw.copy()
    move[300:302, 0] = 0.0  # our rule had cancelled both days, and the true fall with them
    state = reconcile(move, raw, month, raw.reshape(MONTHS, DAYS, 1).sum(1))
    np.testing.assert_allclose(move[300:302, 0], [0.0, -0.2], atol=1e-9)
    assert state[300 // DAYS, 0] == AGREES


def test_what_no_day_explains_is_left_alone() -> None:
    raw, month, truth = _prices(2)
    truth[10, 0] += np.log(0.5)  # the reference forgot something: no day of the vendor moved
    truth[:, 1] += np.random.default_rng(2).normal(0, 0.05, MONTHS)  # dates shifted: wrong every month
    move = raw.copy()
    state = reconcile(move, raw, month, truth)
    np.testing.assert_array_equal(move, raw)
    assert state[10, 0] == DOUBTFUL and (state[:, 0] == AGREES).sum() == MONTHS - 1
    assert (state[:, 1] == DOUBTFUL).mean() > 0.8
