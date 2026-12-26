"""Accounts and models of the monthly study, on a small invented market."""

from pathlib import Path

import numpy as np
import pytest

from src.returns.account import GROUPS, Rule, follow, index, indicators, leaning, rank, size_groups, trading_cost
from src.returns.daily import leaning_orders, orders
from src.returns.models import Net, apply, level, linear, moments, predict, train
from src.returns.monthly import LEARN, LOSS, Base
from src.risknet.backtest import Frictions, simulate

MONTHS, STOCKS, SIGNALS = LEARN + 40, 200, 5


@pytest.fixture()
def base(tmp_path: Path) -> Base:
    """A market where the first signal says something of the coming return, and where stock 0 fails halfway."""
    rng = np.random.default_rng(0)
    row, stock = (x.ravel() for x in np.mgrid[LEARN:MONTHS, :STOCKS])
    signals = rng.integers(-127, 128, (len(row), SIGNALS)).astype(np.int8)
    ret = rng.normal(0.01, 0.05, (MONTHS, STOCKS)).astype(np.float32)
    ret[LEARN + 1:] += 0.03 * signals[:-STOCKS, 0].reshape(-1, STOCKS) / 127
    last, failed = np.full(STOCKS, MONTHS - 1), np.zeros(STOCKS, bool)
    last[0], failed[0] = LEARN + 20, True
    alive = row <= last[stock]
    np.savez(tmp_path / "monthly.npz", permno=np.arange(STOCKS) + 10, ret=ret, last=last, failed=failed,
             value=np.exp(rng.normal(20, 1, (MONTHS, STOCKS))).astype(np.float32),
             dollars=np.full((MONTHS, STOCKS), 1e7, np.float32), row=row[alive], stock=stock[alive],
             signals=signals[alive], names=np.array(list("abcde")), kind=np.array(["Price"] * SIGNALS),
             published=np.zeros(SIGNALS, int), bill=np.full(MONTHS, 0.002), market=ret.mean(1))
    return Base(str(tmp_path / "monthly.npz"))


def test_the_dead_cost_money(base: Base) -> None:
    assert base.next[LEARN + 20, 0] == LOSS
    assert (base.stock[base.rows(LEARN + 21)] > 0).all()


def test_a_perfect_forecast_beats_the_index_by_more_than_its_costs(base: Base) -> None:
    first, end = LEARN, MONTHS - 1
    score = np.concatenate([base.next[k, base.stock[base.rows(k)]] for k in range(LEARN, MONTHS)])
    out, market = follow(base, score, first, end), index(base, first, end)
    x = indicators(out, market["ret"], base.next_bill[first:end])
    assert x["minus index"] > 50 and x["minus same size"] > 50 and 20 <= x["stocks"] <= 60
    assert x["costs"] == pytest.approx(1200 * trading_cost(np.array([1e7]))[0] * x["traded"] / 12, rel=1e-6)
    brought = np.zeros(base.n_stocks)  # what each company adds makes up the whole gain, but for idle money
    free = follow(base, score, first, end, Rule(cost=0.0), brought)
    assert brought.sum() == pytest.approx((free["ret"] - index(base, first, end, 0.0)["ret"]).sum(), rel=0.01)


def test_money_is_neither_created_nor_lost(base: Base) -> None:
    base.next[:], base.next_bill[:] = 0, 0
    score = np.random.default_rng(1).normal(size=len(base.stock))
    out = follow(base, score, LEARN, MONTHS - 1)
    np.testing.assert_allclose(out["ret"], -out["cost"], atol=1e-12)
    free = follow(base, score, LEARN, MONTHS - 1, Rule(cost=0.0))
    np.testing.assert_allclose(free["ret"], 0, atol=1e-12)


def test_the_leaning_index_only_bets_on_forecasts(base: Base) -> None:
    size, place = base.weights(LEARN), rank(np.random.default_rng(3).normal(size=STOCKS))
    np.testing.assert_allclose(leaning(size, place, 0.0), size)
    w, group = leaning(size, place, 2.0), size_groups(size)
    assert w.min() >= 0
    np.testing.assert_allclose(np.bincount(group, w, GROUPS), np.bincount(group, size, GROUPS))  # same mix of sizes
    assert np.corrcoef(w / size, place)[0, 1] > 0.7
    first, end = LEARN, MONTHS - 1
    score = np.concatenate([base.next[k, base.stock[base.rows(k)]] for k in range(LEARN, MONTHS)])
    market, bill = index(base, first, end)["ret"], base.next_bill[first:end]
    fast, slow = (indicators(index(base, first, end, score=score, speed=v), market, bill) for v in (1.0, 0.3))
    assert fast["minus index"] > slow["minus index"] > 0 and fast["traded"] > slow["traded"]
    assert fast["gap volatility"] < indicators(follow(base, score, first, end), market, bill)["gap volatility"]


def test_models_find_the_signal_that_works(base: Base) -> None:
    target = base.target()
    m, use, end = moments(base, target), np.ones(SIGNALS, bool), MONTHS - 10
    w = linear(m, np.arange(LEARN, end), [0], use)
    assert np.abs(w).argmax() == 0 and w[0] > 0.01
    use[0] = False
    assert linear(m, np.arange(LEARN, end), [0], use)[0] == 0
    f = level(base, apply(base, w, end, MONTHS - 1), end, MONTHS - 1)
    assert abs(f[:len(f) // 9].mean()) < 0.1 and f.std() == pytest.approx(1, abs=0.01)
    for attention in (False, True):
        start = predict(base, Net(w, attention).eval(), end, MONTHS - 1)  # learning starts at the linear model
        np.testing.assert_allclose(start, apply(base, w, end, MONTHS - 1), atol=1e-6)
        net = train(base, target, w, LEARN, end, attention, seed=0, steps=3, device="cpu")
        assert np.isfinite(predict(base, net, end, MONTHS - 1)).all()


def test_the_daily_account_tells_the_same_story(base: Base) -> None:
    """Each monthly return happens on the tenth day: both accounts must then agree."""
    first, end = LEARN, MONTHS - 1
    score = np.random.default_rng(2).normal(size=len(base.stock))
    base.next[LEARN + 20, 0], base.next_bill[:] = 0, 0  # paid at its last price in both accounts
    days = 21 * (MONTHS - LEARN)
    calendar = np.datetime64("1970-01") + np.arange(MONTHS - LEARN)
    dates = (calendar.astype("datetime64[D]")[:, None] + np.arange(21)).ravel()
    ret = np.zeros((days, STOCKS))
    ret[21 + 9::21] = base.next[LEARN:MONTHS - 1]
    ret[21 * 21:, 0] = np.nan  # gone after the month LEARN + 20
    grid = np.arange(0, days, 5)
    lists = np.tile(np.arange(STOCKS), (len(grid), 1))
    lists[grid >= 21 * 21, 0] = -1
    market = {"dates": dates, "months": calendar, "company": np.tile(base.permno, (len(calendar), 1)), "reb": grid,
              "universe": lists, "ret": ret}
    o = orders(base, score, first, end, market)
    flat = np.full((days, STOCKS), 1e7)
    out = simulate(ret, flat, flat, np.zeros(days), o, o[0].row + 1, days, 1, Frictions(cost=0.0))
    path = np.append(np.zeros(1), out["return"][:, 0]).reshape(-1, 21)
    monthly = follow(base, score, first, end, Rule(cost=0.0))["ret"]
    np.testing.assert_allclose(np.prod(1 + path, 1) - 1, monthly, atol=1e-6)
    o = leaning_orders(base, score, first, end, market)
    out = simulate(ret, flat, flat, np.zeros(days), o, o[0].row + 1, days, 1, Frictions(cost=0.0))
    for p, monthly in enumerate((index(base, first, end, 0.0), index(base, first, end, 0.0, score))):
        path = np.append(np.zeros(1), out["return"][:, p]).reshape(-1, 21)
        np.testing.assert_allclose(np.prod(1 + path, 1) - 1, monthly["ret"], atol=1e-6)
