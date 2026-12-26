"""The same portfolio on the daily file, with the repaired daily account: orders pass at the close of the next day."""

import numpy as np

from src.returns.account import Rule, rank
from src.returns.monthly import START, Base
from src.risknet.backtest import Order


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
    calendar = (market["dates"].astype("datetime64[M]") - np.datetime64(f"{START}-01")).astype(int)
    offset, n = calendar[0], market["ret"].shape[1]
    held, out, before = np.zeros(n), [], 0
    for k in range(first, end):
        row = int(np.searchsorted(calendar, k + 1))
        list_now = market["universe"][np.searchsorted(market["reb"], row, "right") - 1]
        can = np.zeros(n, bool)
        can[list_now[list_now >= 0]] = True
        s = base.rows(k)
        who = np.searchsorted(base.permno[base.stock[s]], market["company"][k - offset])
        who = np.minimum(who, s.stop - s.start - 1)
        known = can & (base.permno[base.stock[s]][who] == market["company"][k - offset])
        j = np.flatnonzero(known)
        place, target = np.zeros(n), np.zeros(n)
        place[j], target[j] = rank(score[s][who[j]]), base.weights(k)[who[j]] ** rule.power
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
