"""The same portfolios on the daily file, with the repaired daily account: orders pass at the close of the next day."""

import numpy as np

from src.returns.account import Rule, leaning, rank
from src.returns.monthly import START, Base
from src.risknet.backtest import Order


def tradable(base: Base, k: int, market: dict[str, np.ndarray]) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Companies of month k that both files know.

    :return row (int): First day of the next month
    :return j (np.ndarray): Their columns in the daily file
    :return line (np.ndarray): Their places among the lines of month k of the monthly file
    """
    calendar = (market["dates"].astype("datetime64[M]") - np.datetime64(f"{START}-01")).astype(int)
    row, number = int(np.searchsorted(calendar, k + 1)), base.permno[base.stock[base.rows(k)]]
    j = market["universe"][np.searchsorted(market["reb"], row, "right") - 1]
    j = np.sort(j[j >= 0])
    company = market["company"][k - calendar[0]][j]
    line = np.minimum(np.searchsorted(number, company), len(number) - 1)
    known = number[line] == company
    return row, j[known], line[known]


def orders(base: Base, score: np.ndarray, first: int, end: int, market: dict[str, np.ndarray],
           rule: Rule = Rule()) -> list[Order]:
    """
    One order a month: the forecasts of the end of the month, traded at the close of the first day of the next one.

    :param base (Base): Monthly file, where the forecasts come from
    :param score (np.ndarray): Forecast of every line of that file
    :param first, end (int): Decisions at the end of months first..end-1
    :param market (dict): Arrays of the daily file: dates, months, company, reb, universe, ret
    :param rule (Rule): Purchases and sales; costs are those of the daily account

    :return out (list[Order]): For src.risknet.backtest.simulate, with one sleeve and a delay of one day
    """
    n = market["ret"].shape[1]
    held, out, before = np.zeros(n), [], 0
    for k in range(first, end):
        row, j, line = tradable(base, k, market)
        place, target = np.zeros(n), np.zeros(n)
        place[j], target[j] = rank(score[base.rows(k)][line]), base.weights(k)[line] ** rule.power
        if out:  # what is kept has moved with the market since the last order; the rest is cash
            cash = 1 - held.sum()
            held *= np.prod(1 + np.nan_to_num(market["ret"][before + 1:row + 1]), 0)
            held /= held.sum() + cash
        held[place <= 1 - rule.keep] = 0
        new = (held == 0) & (place > 1 - rule.buy)
        if new.any():
            want = target[new] / target[new | (held > 0)].sum()
            held[new] = want * min(1 - held.sum(), want.sum()) / want.sum()
        stocks = np.flatnonzero(held)
        out.append(Order(row, stocks, held[stocks][None]))
        before = row
    return out


def leaning_orders(base: Base, score: np.ndarray, first: int, end: int, market: dict[str, np.ndarray],
                   strength: float = 2.0) -> list[Order]:
    """Two portfolios of the companies that both files know: their index, then this index leaning to good forecasts."""
    out = []
    for k in range(first, end):
        row, j, line = tradable(base, k, market)
        size = base.weights(k)[line] / base.weights(k)[line].sum()
        out.append(Order(row, j, np.stack([size, leaning(size, rank(score[base.rows(k)][line]), strength)])))
    return out
