"""The market file: errors of the vendor are not returns, and only companies can be held."""

import numpy as np

from scripts.build_market import CORRECTIONS, HISTORY, by_hand, choose, misread, once


def test_large_moves_need_a_reason() -> None:
    price, shares = np.full(200, 10.0), np.full(200, 1e6)
    quote = np.ones(200)
    price[80:], quote[80], shares[80] = 30.0, 3.0, 2e7  # good news: everyone trades
    price[120:], quote[120], shares[120] = 1200.0, 40.0, 3e4  # shares merged without a word: nobody trades
    price[150:], quote[150], shares[150] = 240.0, 0.2, 5e6  # bad news
    assert np.flatnonzero(misread(price, quote, shares)).tolist() == [120]


def test_a_distribution_on_the_wrong_day_is_two_errors() -> None:
    price, quote, shares = np.full(200, 20.0), np.ones(200), np.full(200, 1e6)
    price[100:110], price[110:] = 40.0, 20.0  # added back on row 100, paid on row 110 only
    quote[110] = 0.5
    assert np.flatnonzero(misread(price, quote, shares)).tolist() == [100, 110]


def test_an_inverse_fund_and_a_twin_cannot_be_held() -> None:
    g, days = np.random.default_rng(0), HISTORY + 10
    market = g.normal(0, 0.01, days)
    ret = market[:, None] + g.normal(0, 0.015, (days, 30))
    ret = np.column_stack([ret, -3 * market + g.normal(0, 0.002, days), ret[:, 0] + g.normal(0, 1e-4, days)])
    dollars = np.full_like(ret, 1e7)
    dollars[:, 0] = 2e7  # of two lines of one company, the most traded stays
    assert sorted(choose(ret, dollars, days, 1e6)) == list(range(30))


def test_corrections_made_by_hand_have_the_last_word() -> None:
    days = np.arange("2013-05-28", "2013-06-02", dtype="datetime64[D]")
    wide = {"ret": np.full((5, 2), 0.01), "night": np.full((5, 2), 0.02)}
    wide["ret"][2, 1], wide["night"][2, 1] = 4.8, 4.8
    by_hand(wide, days, ["AAA", "NBG"], ["NBG | 2013-05-30 | -0.42 | ten shares merged into one"])
    assert wide["ret"][2].tolist() == [0.01, -0.42] and np.isclose(wide["night"][2, 1], -0.42)
    with open(CORRECTIONS) as f:
        lines = [x.split(" | ") for x in f if not x.startswith("#")]
    assert all(len(x) == 4 and np.datetime64(x[1]) and float(x[2]) > -1 for x in lines)


def test_a_company_with_two_symbols_is_held_once():
    kept = once(np.array([7, 3, 9, 4, 5]), np.array([10, 0, 10, 0, 20]))
    assert kept.tolist() == [7, 3, 4, 5]
