"""Can stocks alone face every situation? The accounts of study.py, alone and with government bonds and gold.

Fixed shares, brought back every month, 0.05 % per trade. Public series: ten-year rate (GS10, fred.stlouisfed.org)
turned into the return of a ten-year bond, and gold (github.com/datasets/gold-prices), both in data/external/macro.
They are monthly averages, not month-end prices: volatilities are measured on quarters to limit the smoothing.

    python docs/balance/mix.py             # a few seconds, after study.py
"""

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.returns.account import t_stat  # noqa: E402
from src.returns.monthly import START, month  # noqa: E402
from study import FALLS  # noqa: E402

MIXES = {"stocks only": (1.0, 0.0, 0.0), "60 stocks, 40 bonds": (0.6, 0.4, 0.0),
         "60 stocks, 30 bonds, 10 gold": (0.6, 0.3, 0.1)}


def series(path: str) -> dict[int, float]:
    """Month -> value of a two-column file."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    return {month(int(d[:4]), int(d[5:7])): float(v) for d, v in rows if v not in ("", ".")}


def bond(rate: float, before: float) -> float:
    """Return over a month of a ten-year bond bought at par when the rate was `before`."""
    y, left = rate / 200, 20 - 1 / 6
    price = before / 200 * (1 - (1 + y) ** -left) / y + (1 + y) ** -left
    return price - 1 + before / 1200  # the price without the interest due, plus the interest of the month


def main() -> None:
    """Print every mix over each period and each fall."""
    with np.load("results/balance/accounts.npz") as z:
        first, bill = int(z["first"]), z["bill"]
        stocks = {n: z[n] for n in ("index", "calmest fifth", "balanced, both", "half index, half balanced")}
    rate, metal = (series(f"data/external/macro/{x}.csv") for x in ("GS10", "gold"))
    k = list(range(first + 1, first + 1 + len(bill)))
    bonds = np.array([bond(rate[i], rate[i - 1]) for i in k])
    gold = np.array([metal[i] / metal[i - 1] - 1 for i in k])
    accounts = {}
    for name, r in stocks.items():
        for mix, share in MIXES.items():
            w, each = np.array(share), np.column_stack([r, bonds, gold])
            gain = each @ w
            moved = np.abs(w * (1 + each) / (1 + gain)[:, None] - w).sum(1)
            accounts[f"{name}: {mix}"] = gain - 5e-4 * moved
    m = stocks["index"]
    for y0, y1 in ((1973, 2026), (1973, 1994), (1994, 2014), (2014, 2026)):
        s = slice(month(y0) - 1 - first, min(month(y1) - 1 - first, len(bill)))
        print(f"\n{y0}-{y1 - 1} | return | volatility (quarters) | Sharpe (quarters) | worst fall | beta | "
              "gain at equal beta (t)")
        for name, r in accounts.items():
            r, b, x = r[s], bill[s], m[s]
            n = len(r) // 3 * 3
            q, qb = (np.prod(1 + v[:n].reshape(-1, 3), 1) - 1 for v in (r, b))
            wealth = np.cumprod(1 + r)
            beta = np.cov(r - b, x - b)[0, 1] / (x - b).var(ddof=1)
            alpha = r - b - beta * (x - b)
            print(f"{name} | {100 * (wealth[-1] ** (12 / len(r)) - 1):.1f} | {200 * q.std():.1f} | "
                  f"{2 * (q - qb).mean() / (q - qb).std():.2f} | "
                  f"{100 * (1 - wealth / np.maximum.accumulate(np.append(1, wealth))[1:]).max():.0f} | {beta:.2f} | "
                  f"{1200 * alpha.mean():+.1f} ({t_stat(alpha):.1f})")
    print("\nfalls of the market, % | " + " | ".join(FALLS))
    for name, r in {**accounts, "bonds": bonds, "gold": gold}.items():
        print(f"{name} | " + " | ".join(
            f"{100 * (np.prod(1 + r[month(*x) - 1 - first:month(*y) - first]) - 1):.0f}" for x, y in FALLS.values()))
    for name, r in (("bonds", bonds), ("gold", gold), ("bills", bill)):
        print(f"{name}: {100 * (np.prod(1 + r) ** (12 / len(r)) - 1):.1f} % a year")
    print(f"last month: {START + k[-1] // 12}-{k[-1] % 12 + 1}")


if __name__ == "__main__":
    main()
