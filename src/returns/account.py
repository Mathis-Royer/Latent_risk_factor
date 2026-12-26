"""What a portfolio that only buys would have earned, month by month, after its costs, dead companies included."""

from dataclasses import dataclass

import numpy as np

from src.returns.monthly import Base

GROUPS = 20  # groups of companies of the same size, for the comparison with similar companies


@dataclass(frozen=True)
class Rule:
    """How a forecast becomes a portfolio."""

    buy: float = 0.1  # share of the list, best forecasts first, that is bought
    keep: float = 0.3  # a stock is kept as long as it stays in this share of the list
    power: float = 0.5  # a purchase is proportional to the company value to this power
    cost: float = 1.0  # multiplies the costs


def trading_cost(dollars: np.ndarray) -> np.ndarray:
    """Cost of one trade as a fraction of its amount: same scale as src/risknet/backtest.py."""
    return np.clip(0.0035 * (np.maximum(np.nan_to_num(dollars), 1e4) / 2e6) ** -0.6, 2e-4, 0.015)


def rank(x: np.ndarray) -> np.ndarray:
    """Place of each value, between 0 and 1."""
    return (x.argsort().argsort() + 0.5) / len(x)


def follow(base: Base, score: np.ndarray, first: int, end: int, rule: Rule = Rule(),
           brought: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """
    Buy the best forecasts of the month, keep what stays good, sell the rest; the money of the sales buys the newcomers.

    :param base (Base): Monthly file
    :param score (np.ndarray): Forecast of every line of the file
    :param first, end (int): Decisions at the end of months first..end-1, results of the following months
    :param rule (Rule): Purchases, sales and costs
    :param brought (np.ndarray): Filled, when given, with what each company adds to the gain on the list (n_stocks,)

    :return out (dict): Per month: `ret` after costs, `cost`, `traded` (fractions of capital), `n` stocks, `even` number
        of equal positions that would be as spread, `twin` what companies of the same sizes earned before costs
    """
    held, cash, wealth = np.zeros(base.n_stocks), 1.0, 1.0
    out: dict[str, list[float]] = {x: [] for x in ("ret", "cost", "traded", "n", "even", "twin")}
    for k in range(first, end):
        s = base.rows(k)
        j, size = base.stock[s], base.weights(k)
        fee = trading_cost(base.dollars[k]) * rule.cost
        place, target = np.zeros(base.n_stocks), np.zeros(base.n_stocks)
        place[j], target[j] = rank(score[s]), size ** rule.power
        out_of = (held > 0) & (place <= 1 - rule.keep)
        sold, paid = held[out_of].sum(), held[out_of] @ fee[out_of]
        held[out_of] = 0
        cash += sold
        new = (held == 0) & (place > 1 - rule.buy)
        want = target[new] / target[new | (held > 0)].sum() * (cash + held.sum())
        bought = want * min(cash - paid, want.sum()) / want.sum() if new.any() else want
        held[new] = bought
        paid += bought @ fee[new]
        cash -= bought.sum() + paid
        group = size_groups(size)
        mine = np.bincount(group, held[j], GROUPS) / held.sum()
        usual = np.bincount(group, base.next[k, j], GROUPS) / np.maximum(np.bincount(group, minlength=GROUPS), 1)
        share = held[held > 0] / held.sum()
        for x, v in zip(("cost", "traded", "n", "even", "twin"),
                        (paid / wealth, (sold + bought.sum()) / wealth, len(share), 1 / (share @ share), mine @ usual)):
            out[x].append(v)
        if brought is not None:
            brought += held / wealth * (base.next[k] - size @ base.next[k, j])
        held *= 1 + base.next[k]
        cash *= 1 + base.next_bill[k]
        gone = base.last == k
        cash += held[gone].sum()
        held[gone] = 0
        out["ret"].append((cash + held.sum()) / wealth - 1)
        wealth = cash + held.sum()
    return {x: np.array(v) for x, v in out.items()}


def size_groups(size: np.ndarray) -> np.ndarray:
    """Group of each company, from the smallest ones (0) to the largest ones."""
    return np.minimum((rank(size) * GROUPS).astype(int), GROUPS - 1)


def leaning(size: np.ndarray, place: np.ndarray, strength: float) -> np.ndarray:
    """
    Weights of the index, leaning towards the good forecasts.

    A company gains or loses weight with the place of its forecast, in proportion to the square root of its value; no
    weight goes under zero. Companies of the same size keep together the weight that they have in the index.

    :param size (np.ndarray): Shares of the index (companies,)
    :param place (np.ndarray): Places of the forecasts, from 0 (worst) to 1 (best)
    :param strength (float): 0 gives the index itself
    """
    root, group = size ** 0.5, size_groups(size)
    w = np.maximum(size + strength * root / root.sum() * (2 * place - 1), 0)
    return w * (np.bincount(group, size, GROUPS) / np.maximum(np.bincount(group, w, GROUPS), 1e-12))[group]


def index(base: Base, first: int, end: int, cost: float = 1.0, score: np.ndarray | None = None, strength: float = 2.0,
          speed: float = 1.0) -> dict[str, np.ndarray]:
    """
    The whole list in proportion to company values: what `follow` gives for the market itself.

    :param cost (float): Multiplies the costs
    :param score (np.ndarray | None): Forecast of every line of the file, to lean towards the good ones
    :param strength (float): See `leaning`
    :param speed (float): Part of the way made each month towards the weights wanted
    """
    held = np.zeros(base.n_stocks)
    out: dict[str, list[float]] = {x: [] for x in ("ret", "cost", "traded", "n", "even", "twin")}
    for k in range(first, end):
        s, share, w = base.rows(k), base.weights(k), np.zeros(base.n_stocks)
        j = base.stock[s]
        w[j] = share if score is None else leaning(share, rank(score[s]), strength)
        if speed < 1 and k > first:
            w[j] = held[j] + speed * (w[j] - held[j])
            w /= w.sum()
        moved = np.abs(w - held) if k > first else np.zeros_like(w)  # the index is there from the start
        paid, before = float(moved @ trading_cost(base.dollars[k])) * cost, float(w @ base.next[k])
        held = w * (1 + base.next[k]) / (1 + before)
        for x, v in zip(out, (before - paid, paid, moved.sum(), (w > 0).sum(), 1 / (w @ w), share @ base.next[k, j])):
            out[x].append(float(v))
    return {x: np.array(v) for x, v in out.items()}


def t_stat(x: np.ndarray, lags: int = 3) -> float:
    """Mean divided by its uncertainty, neighbouring months being allowed to resemble each other."""
    z = x - x.mean()
    v = z @ z + 2 * sum((1 - i / (lags + 1)) * (z[i:] @ z[:-i]) for i in range(1, lags + 1))
    return float(x.mean() * len(x) / max(v, 1e-30) ** 0.5)


def indicators(out: dict[str, np.ndarray], market: np.ndarray, bill: np.ndarray) -> dict[str, float]:
    """
    Every figure of one account, in percent a year unless said otherwise.

    :param out (dict): Result of `follow`
    :param market (np.ndarray): Monthly returns of the index, costs paid
    :param bill (np.ndarray): Monthly returns of Treasury bills
    """
    r = out["ret"]
    wealth = np.cumprod(1 + r)
    more, gap, own = r - bill, r - market, r - out["twin"]
    m = market - bill
    beta = np.cov(more, m)[0, 1] / m.var(ddof=1)
    alpha = more - beta * m
    return {"return": 100 * (wealth[-1] ** (12 / len(r)) - 1), "volatility": 100 * r.std() * 12 ** 0.5,
            "sharpe": more.mean() / more.std() * 12 ** 0.5,
            "worst fall": 100 * (1 - wealth / np.maximum.accumulate(np.append(1, wealth))[1:]).max(),
            "minus index": 1200 * gap.mean(), "t index": t_stat(gap), "gap volatility": 100 * gap.std() * 12 ** 0.5,
            "alpha": 1200 * alpha.mean(), "t alpha": t_stat(alpha), "beta": beta,
            "minus same size": 1200 * own.mean(), "t same size": t_stat(own),
            "stocks": out["n"].mean(), "equal stocks": out["even"].mean(),
            "traded": 12 * out["traded"].mean(), "costs": 1200 * out["cost"].mean()}
