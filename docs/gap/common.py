"""Shared by the studies of the gap: weights by company value, the solver, the accounts and their table.
"""

import glob
import os

import duckdb
import numpy as np
import pandas as pd

from src.risknet.backtest import Order, bill_rate, indicators, sharpe_interval, simulate
from src.risknet.data import Market

BILLS = "data/external/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
LINKS, SLEEVES, LAST = "results/gap", 2, "2026-10-01"
PERIODS = {"1998-2009": ("1998-03-01", "2010-01-01"), "2010-2013": ("2010-01-01", "2014-01-01"),
           "1998-2013": ("1998-03-01", "2014-01-01"), "2014-2026": ("2014-01-01", LAST)}
FALLS = {"2000-02": ("2000-03-24", "2002-10-09"), "2007-09": ("2007-10-09", "2009-03-09"),
         "2020": ("2020-02-19", "2020-03-23"), "2022": ("2022-01-03", "2022-10-12")}


class World:
    """Prices, company values and the index, row by row of the market file."""

    def __init__(self) -> None:
        self.market = Market("data/panels/market.npz", describe=False)
        with np.load("data/panels/market.npz") as z:
            self.value, self.months = z["value"], z["months"]
        self.dates, self.ret = self.market.dates, self.market.ret
        self.bill = bill_rate(BILLS, self.dates)
        if not os.path.exists("data/world.duckdb"):  # rented machine: trainings need no fund
            return
        with duckdb.connect("data/world.duckdb", read_only=True) as db:
            t = db.execute("""select symbol, date, ret from price join asset using (id)
                           where kind = 'fund' and symbol in ('SPY','VFINX','VUSTX','GLD')""").df()
        t = t.pivot(index="date", columns="symbol", values="ret").reindex(pd.DatetimeIndex(self.dates)).fillna(0)
        self.funds = {c: t[c].to_numpy() for c in t}

    def rows(self, first: str = "1998-01-01", last: str = LAST) -> list[int]:
        """Rows of the dates of decision."""
        out = sorted(int(os.path.basename(p)[:-4]) for p in glob.glob(f"{LINKS}/linear/*.npy"))
        a, b = np.searchsorted(self.dates, np.array([first, last], "datetime64[D]"))
        return [k for k in out if a <= k < b]

    def stocks(self, k: int) -> np.ndarray:
        """Columns of the stocks that may be bought at row k, in the order of the links kept."""
        return self.market.members(int(np.searchsorted(self.market.reb, k)))[:1000]

    def worth(self, k: int, s: np.ndarray) -> np.ndarray:
        """Shares by company value at the end of the month before; after the last value known, prices move it on."""
        m = int(np.searchsorted(self.months, self.dates[k].astype("datetime64[M]"))) - 1
        known = np.flatnonzero(np.isfinite(self.value[:m + 1]).any(1) & (np.nan_to_num(self.value[:m + 1]).sum(1) > 0))
        v = np.nan_to_num(self.value[known[-1], s]).astype(np.float64)
        if known[-1] < m:
            a = np.searchsorted(self.dates, self.months[known[-1]].astype("datetime64[D]") + np.timedelta64(31, "D"))
            v = v * np.prod(1 + np.nan_to_num(self.ret[a:k, s]), 0)
        return v / v.sum()

    def move(self, k: int, s: np.ndarray) -> np.ndarray:
        """Volatility of each stock over the year before row k."""
        return np.clip(np.nan_to_num(self.ret[k - 252:k, s]), -0.6, 0.6).std(0).astype(np.float64) + 1e-3


def solve(A: np.ndarray, h: np.ndarray, most: float, x: np.ndarray, rounds: int = 300) -> np.ndarray:
    """Least x'Ax / 2 - h'x, x positive, of sum one, `most` at most in each."""
    v = np.random.default_rng(0).normal(size=len(x))
    for _ in range(30):
        v = A @ v
        v /= np.linalg.norm(v)
    pace = 0.9 / (v @ A @ v)
    y, t = x, 1.0
    for _ in range(rounds):
        z = y - pace * (A @ y - h)
        low, high = z.min() - 1, z.max()
        for _ in range(40):
            mid = (low + high) / 2
            low, high = (mid, high) if np.clip(z - mid, 0, most).sum() > 1 else (low, mid)
        new, t0 = np.clip(z - high, 0, most), t
        t = (1 + (1 + 4 * t * t) ** 0.5) / 2
        x, y = new, new + (t0 - 1) / t * (new - x)
    x = np.where(x < 5e-4, 0, x)
    return x / x.sum()


def capped(w: np.ndarray, most: float) -> np.ndarray:
    """The same shares, with what exceeds the limit given to the others."""
    for _ in range(50):
        w = np.minimum(w, most)
        w = w / w.sum()
    return w


def accounts(world: World, orders: list[Order], names: list[str], periods: dict = PERIODS) -> pd.DataFrame:
    """Every indicator of every portfolio, the index first and the interval of the gap of Sharpe ratio."""
    rows = []
    for text, (a, c) in periods.items():
        first, end = np.searchsorted(world.dates, np.array([a, c], "datetime64[D]"))
        used = [o for o in orders if o.row < end]
        if used[0].row > first:
            continue
        out = simulate(world.ret, world.market.price, world.market.dollars, world.bill, used, first, end, SLEEVES)
        table = {"S&P 500": world.funds["SPY"][first:end]} | {n: out["return"][:, i] for i, n in enumerate(names)}
        for i, (n, r) in enumerate(table.items()):
            book = {k: v[:, i - 1:i] for k, v in out.items()} if i else {k: np.zeros((end - first, 1)) for k in out}
            rows.append({"period": text} | describe(n, r, book, world, first, end))
    return pd.DataFrame(rows)


def describe(name: str, r: np.ndarray, book: dict, world: World, first: int, end: int) -> dict:
    """One line of the table."""
    bill, index = world.bill[first:end], world.funds["SPY"][first:end]
    one = indicators(book | {"return": r[:, None]}, 0, bill, index)
    low, high = sharpe_interval(r - bill, index - bill) if name != "S&P 500" else (0, 0)
    line = {"portfolio": name, "return": one["return %"], "vol": one["volatility %"], "Sharpe": one["Sharpe"],
            "less index, low": low, "high": high, "fall": one["max drawdown %"], "beta": one["market beta"],
            "distance": 100 * (r - index).std() * 252 ** 0.5, "stocks": one["stocks"], "costs": one["costs %/year"],
            "100 become": 100 * np.prod(1 + r)}
    days = world.dates[first:end]
    for label, (a, c) in FALLS.items():
        part = r[(days > np.datetime64(a)) & (days <= np.datetime64(c))]
        line[label] = 100 * (np.prod(1 + part) - 1) if len(part) > 15 else np.nan
    return line


def show(t: pd.DataFrame, path: str) -> None:
    """Write the table, and print it."""
    t.to_csv(path + ".csv", index=False, float_format="%.3f")
    text = "\n\n".join(f"{p}\n" + x.drop(columns="period").dropna(axis=1, how="all").to_string(index=False,
                                                                                               float_format="%.2f")
                       for p, x in t.groupby("period", sort=False))
    with open(path + ".txt", "w") as f:
        f.write(text + "\n")
    print(text)
