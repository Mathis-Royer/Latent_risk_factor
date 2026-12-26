"""What a portfolio would really have earned, day by day, after everything it has to pay.

Repairs of the previous backtest: weights are decided with the closes up to day k - 1 and traded at the close of day k;
a stock that stops trading is paid at its last price, less a loss when it was failing; costs depend on how much the
stock trades and on its price; short positions pay a fee; idle money earns the Treasury-bill rate; positions drift
between two trades.
"""

import zipfile
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

YEAR = 252


@dataclass(frozen=True)
class Frictions:
    """Hypotheses of the account."""

    cost: float = 1.0  # multiplies the trading costs
    short_fee: float = 1.0  # multiplies the fee of short positions
    failure_loss: float = 0.3  # lost on the last price of a failing stock (Shumway, 1997)
    delay: int = 1  # closes between the last price known and the trade


@dataclass
class Order:
    """Weights wanted by every portfolio, decided with rows < row."""

    row: int
    stocks: np.ndarray  # columns of the market file (n,)
    weights: np.ndarray  # (portfolios, n), fractions of capital


def trading_cost(dollars: np.ndarray, price: np.ndarray) -> np.ndarray:
    """
    Cost of one trade, as a fraction of its amount: half the gap between bid and ask, plus slippage.

    0.53 % for a stock trading 1 million dollars a day, 0.13 % for 10 millions, 0.03 % for 100 millions, 1.5 % at
    most, and never less than half a cent per share: 0.5 % for a stock at 1 dollar.
    """
    size = np.maximum(np.nan_to_num(dollars), 1e4) / 2e6
    half_cent = 0.005 / np.maximum(np.nan_to_num(price, nan=1.0), 0.05)
    return np.clip(np.maximum(0.0035 * size ** -0.6, half_cent), 2e-4, 0.015)


def short_fee(dollars: np.ndarray, price: np.ndarray) -> np.ndarray:
    """Yearly fee paid to borrow a stock: 0.4 % when easy to find, 1.5 % then 5 % for small and cheap ones."""
    easy, hard = (dollars >= 1e7) & (price >= 5), (dollars < 3e6) | (price < 3)
    return np.where(easy, 0.004, np.where(hard, 0.05, 0.015))


def official(path: str, dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Daily returns of the American market and of Treasury bills, from the 5-factor file of Kenneth French.

    After its last day, the bill rate is carried forward and the market is unknown (NaN).
    """
    with zipfile.ZipFile(path) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    rows = [x.split(",") for x in text.splitlines()]
    known = {x[0].strip(): (float(x[1]) / 100, float(x[6]) / 100) for x in rows
             if len(x) == 7 and x[0].strip().isdigit()}
    market, bill, last = np.full(len(dates), np.nan), np.zeros(len(dates)), 0.0
    for i, d in enumerate(dates.astype("datetime64[D]")):
        extra, last = known.get(str(d).replace("-", ""), (np.nan, last))
        market[i], bill[i] = extra + last, last
    return market, bill


def bill_rate(path: str, dates: np.ndarray) -> np.ndarray:
    """Daily Treasury-bill return; the last known value is carried forward."""
    return official(path, dates)[1]


def failing(ret: np.ndarray, price: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Stocks that disappear under 5 dollars after losing half their value in six months: failures, not takeovers."""
    out = np.zeros(ret.shape[1], bool)
    for j in np.flatnonzero(last < len(ret) - 1):
        path = np.nan_to_num(ret[max(0, last[j] - 125):last[j] + 1, j])
        out[j] = price[last[j], j] < 5 and np.prod(1 + path) < 0.5
    return out


def simulate(ret: np.ndarray, price: np.ndarray, dollars: np.ndarray, bill: np.ndarray, orders: list[Order],
             first: int, end: int, sleeves: int = 1, frictions: Frictions = Frictions()) -> dict[str, np.ndarray]:
    """
    Follow every portfolio day by day.

    :param ret (np.ndarray): Daily returns (days, stocks), NaN when not traded
    :param price, dollars (np.ndarray): Closing price and dollars traded, same shape
    :param bill (np.ndarray): Daily return of cash (days,)
    :param orders (list[Order]): Oldest first. Order i renews the part i % sleeves of the capital, untouched otherwise
    :param first (int): First day reported; earlier orders have built the positions
    :param end (int): Day after the last one
    :param sleeves (int): Parts of the capital renewed in turn, so that no result hangs on one lucky date
    :param frictions (Frictions): Costs and losses

    :return out (dict[str, np.ndarray]): Arrays (days, portfolios): daily return, cost, fee, traded (fraction of
        capital), lost (on failing stocks), stocks (number held)
    """
    n_p, n = len(orders[0].weights), ret.shape[1]
    last = len(ret) - 1 - np.isfinite(ret[::-1]).argmax(0)
    failed = failing(ret, price, last)
    held = np.zeros((sleeves, n_p, n))
    cash = np.ones((sleeves, n_p))
    todo = {o.row + frictions.delay - 1: (i % sleeves, o) for i, o in enumerate(orders)}
    out = {k: np.zeros((end, n_p)) for k in ("return", "cost", "fee", "traded", "lost", "stocks")}
    wealth, fee_rate = np.full(n_p, float(sleeves)), np.zeros(n)
    for d in range(orders[0].row, end):
        # 1. The day's gains, on positions taken at an earlier close.
        gone = np.flatnonzero(last == d - 1)
        if len(gone):
            paid = held[:, :, gone]
            loss = np.maximum(paid, 0) * np.where(failed[gone], frictions.failure_loss, 0.0)  # no gain for short sales
            cash += (paid - loss).sum(2)
            out["lost"][d] = loss.sum((0, 2)) / wealth
            held[:, :, gone] = 0
        fee = frictions.short_fee * (np.maximum(-held, 0) @ fee_rate) / YEAR
        cash = cash * (1 + bill[d]) - fee
        held *= 1 + np.nan_to_num(ret[d])
        # 2. Trades at the close.
        cost = np.zeros((sleeves, n_p))
        if d in todo:
            s, order = todo[d]
            recent = slice(max(0, order.row - 63), order.row)
            volume, quote = np.nanmedian(np.nan_to_num(dollars[recent]), 0), np.nan_to_num(price[order.row - 1])
            fee_rate = short_fee(volume, quote)
            value = cash[s] + held[s].sum(1)
            wanted = np.zeros((n_p, n))
            alive = last[order.stocks] >= d  # known at the close: the stock traded today
            wanted[:, order.stocks[alive]] = order.weights[:, alive] * value[:, None]
            move = np.abs(wanted - held[s])
            cost[s] = frictions.cost * (move @ trading_cost(volume, quote))
            cash[s] = value - wanted.sum(1) - cost[s]
            held[s] = wanted
            out["traded"][d] = move.sum(1) / wealth
        new = (cash + held.sum(2)).sum(0)
        out["return"][d], out["cost"][d], out["fee"][d] = new / wealth - 1, cost.sum(0) / wealth, fee.sum(0) / wealth
        out["stocks"][d] = (np.abs(held.sum(0)) > 1e-4 * wealth[:, None]).sum(1)
        wealth = new
    return {k: v[first:end] for k, v in out.items()}


def indicators(out: dict[str, np.ndarray], p: int, bill: np.ndarray, market: np.ndarray) -> dict[str, float]:
    """
    Every figure, always the same ones, for portfolio p of a simulation.

    :param bill, market (np.ndarray): Daily returns of cash and of the market over the same days
    """
    r = out["return"][:, p]
    extra, m = r - bill, market - bill
    wealth = np.cumprod(1 + r)
    peak = np.maximum(np.maximum.accumulate(wealth), 1.0)
    blocks = extra[:len(r) // 63 * 63].reshape(-1, 63)
    low, high = sharpe_interval(extra)
    return {"return %": 100 * (wealth[-1] ** (YEAR / len(r)) - 1), "volatility %": 100 * r.std() * YEAR ** 0.5,
            "Sharpe": sharpe(extra), "Sharpe low": low, "Sharpe high": high,
            "max drawdown %": 100 * float((1 - wealth / peak).max()),
            "worst quarter %": 100 * float((np.prod(1 + blocks, 1) - 1).min()),
            "market beta": float(np.cov(extra, m)[0, 1] / m.var(ddof=1)), "stocks": float(out["stocks"][:, p].mean()),
            "traded x/year": float(out["traded"][:, p].mean() * YEAR), "costs %/year": 100 * float(
                (out["cost"] + out["fee"])[:, p].mean() * YEAR),
            "lost on failures %/year": 100 * float(out["lost"][:, p].mean() * YEAR)}


def sharpe(x: np.ndarray) -> float:
    """Yearly Sharpe ratio of daily returns above cash."""
    return float(x.mean() / x.std() * YEAR ** 0.5)


@lru_cache(2)
def _blocks(n: int, draws: int, block: int) -> np.ndarray:
    g = np.random.default_rng(0)
    return ((g.integers(0, n, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]) % n


def sharpe_interval(x: np.ndarray, y: np.ndarray | None = None, draws: int = 2000, block: int = 21) -> tuple:
    """95 % interval of the Sharpe ratio of x, or of its difference with that of y, by blocks of `block` days."""
    i = _blocks(len(x), draws, block)

    def ratio(z: np.ndarray) -> np.ndarray:
        return z[i].mean(1) / z[i].std(1) * YEAR ** 0.5
    low, high = np.quantile(ratio(x) - (0 if y is None else ratio(y)), [0.025, 0.975])
    return float(low), float(high)
