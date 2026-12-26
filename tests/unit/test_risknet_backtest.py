"""The account of src/risknet/backtest.py, on cases small enough to be checked by hand."""

import numpy as np
import pytest

from src.risknet.backtest import Frictions, Order, indicators, simulate, trading_cost

FREE = Frictions(cost=0, short_fee=0)
DAYS = 200


def account(ret: np.ndarray, weights: list[float], frictions: Frictions = FREE, row: int = 100, price: float = 20.0,
            bill: float = 0.0, orders: list[Order] | None = None, sleeves: int = 1) -> dict[str, np.ndarray]:
    prices = np.full_like(ret, price)
    known = [Order(row, np.arange(ret.shape[1]), np.array([weights]))]
    return simulate(ret, prices, np.full_like(ret, 1e8), np.full(len(ret), bill), orders or known, row, len(ret),
                    sleeves, frictions)


def test_the_day_of_the_trade_earns_nothing() -> None:
    ret = np.zeros((DAYS, 1))
    ret[100], ret[101] = 0.5, 0.1  # the order uses rows < 100 and is executed at the close of row 100
    r = account(ret, [1.0])["return"][:, 0]
    assert r[0] == 0 and r[1] == pytest.approx(0.1)


def test_positions_drift_between_two_trades() -> None:
    ret = np.zeros((DAYS, 2))
    ret[:, 0] = 0.01
    out = account(ret, [0.5, 0.5])
    assert np.prod(1 + out["return"][:, 0]) == pytest.approx(0.5 * 1.01 ** (DAYS - 101) + 0.5)


def test_idle_money_earns_the_bill_rate() -> None:
    assert account(np.zeros((DAYS, 1)), [0.0], bill=1e-4)["return"][:, 0] == pytest.approx(1e-4)


def test_failing_stock_costs_more_than_a_takeover() -> None:
    falling = np.zeros((DAYS, 1))
    falling[60:150] = -0.02
    falling[150:] = np.nan
    calm = np.where(np.isnan(falling), np.nan, 0.0)
    lost = account(falling, [1.0], price=1.0)
    path = np.prod(1 + lost["return"][:, 0])
    assert path == pytest.approx(0.98 ** 49 * 0.7) and lost["lost"].sum() > 0
    assert np.prod(1 + account(calm, [1.0], price=20.0)["return"][:, 0]) == pytest.approx(1)


def test_a_stock_gone_before_the_trade_is_not_bought() -> None:
    ret = np.zeros((DAYS, 1))
    ret[95:] = np.nan
    assert account(ret, [1.0])["stocks"].max() == 0


def test_short_positions_gain_when_prices_fall_and_pay_a_fee() -> None:
    ret = np.tile([0.0, -0.01], (DAYS, 1))
    assert account(ret, [1.0, -1.0])["return"][1, 0] == pytest.approx(0.01)
    paid = account(ret, [1.0, -1.0], Frictions(cost=0))
    assert paid["fee"][1, 0] == pytest.approx(0.004 / 252, rel=0.02)


def test_costs_are_charged_on_what_is_traded() -> None:
    rate = trading_cost(np.array([1e8]), np.array([20.0]))[0]
    out = account(np.zeros((DAYS, 1)), [1.0], Frictions(cost=1))
    assert out["cost"][:, 0].sum() == pytest.approx(rate) and out["return"][0, 0] == pytest.approx(-rate)
    cheap, liquid = trading_cost(np.array([1e6, 1e8]), np.array([1.0, 50.0]))
    assert cheap >= 0.005 > liquid


def test_sleeves_are_renewed_in_turn() -> None:
    ret = np.zeros((DAYS, 2))
    ret[:, 1] = 0.01
    orders = [Order(100, np.arange(2), np.array([[1.0, 0.0]])), Order(120, np.arange(2), np.array([[0.0, 1.0]]))]
    out = account(ret, [], orders=orders, sleeves=2)
    assert out["return"][21, 0] == pytest.approx(0.005)  # half of the capital holds the rising stock
    assert out["stocks"][-1, 0] == 2


def test_indicators_are_always_all_there() -> None:
    g = np.random.default_rng(0)
    ret = g.normal(5e-4, 0.01, (1000, 3))
    out = account(ret, [1 / 3] * 3)
    x = indicators(out, 0, np.zeros(900), ret.mean(1)[100:])
    assert {"return %", "volatility %", "Sharpe", "Sharpe low", "Sharpe high", "max drawdown %", "worst quarter %",
            "market beta", "stocks", "traded x/year", "costs %/year", "lost on failures %/year"} == set(x)
    assert x["stocks"] == 3 and x["market beta"] == pytest.approx(1, abs=0.05)
    assert x["Sharpe low"] < x["Sharpe"] < x["Sharpe high"]
