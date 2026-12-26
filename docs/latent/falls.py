"""Did the map drawn before a great fall tell which stocks would fall together?

    python docs/latent/falls.py               # 1,000 most traded American stocks at the eve of eight falls

For each fall: the mean loss of the stocks, and how much they differ. Then the share of these differences held by
(a) link with the market and volatility of the year before; (b) the 60 main movements of the two years before,
as directions; luck is 60 / n; (c) the same for eleven random stretches of ordinary days of same length. Last,
what the calmest and the least linked fifths lost: what a portfolio that only buys could save by choosing.
Stocks that died before 2008 are mostly missing: losses are underestimated.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.latent.common import Stocks, without_market  # noqa: E402

FALLS = {"2000-02": ("2000-03-24", "2002-10-09"), "2007-09": ("2007-10-09", "2009-03-09"),
         "2011": ("2011-04-29", "2011-10-03"), "2015-16": ("2015-06-23", "2016-02-11"),
         "2018": ("2018-09-20", "2018-12-24"), "2020": ("2020-02-19", "2020-03-23"),
         "2022": ("2022-01-03", "2022-10-12"), "2025": ("2025-02-19", "2025-04-08")}


def held(f: np.ndarray, x: np.ndarray) -> float:
    """Share of the differences between stocks held by the columns of x."""
    f = f - f.mean()
    x = np.column_stack([np.ones(len(f)), x])
    return 100 * (1 - ((f - x @ np.linalg.lstsq(x, f, rcond=None)[0]) ** 2).sum() / (f ** 2).sum())


def look(m: Stocks, k: int, end: int) -> list[float]:
    """One stretch of days."""
    s = m.held(k, 1000)
    year = m.window(k - 252, k, s)
    vol, market = year.std(0), year.mean(1)
    beta = ((market - market.mean()) @ (year - year.mean(0))) / len(year) / market.var()
    # In units of the volatility of each stock, as the map; the money lost is given apart.
    days = m.window(k, end, s)
    f, money = days.sum(0) / (vol + 1e-4), np.expm1(np.log1p(days).sum(0))
    simple = np.column_stack([beta, vol, beta / vol])
    axes = np.linalg.svd(without_market(m.window(k - 504, k, s), 504), full_matrices=False)[2][:60].T
    a = held(f, simple)
    rest = 100 * 60 / len(s)
    calm, free = (np.argsort(v)[:len(s) // 5] for v in (vol, beta))
    return [100 * money.mean(), 100 * money.std(), a, held(f, np.column_stack([simple, axes])) - a, rest,
            held(f, np.column_stack([simple, axes[:, :5]])) - a, 100 * money[calm].mean(), 100 * money[free].mean()]


def main() -> None:
    """One line per fall, then ordinary stretches."""
    m, g = Stocks(), np.random.default_rng(0)
    print("fall | mean loss % | spread % | differences held by market link and volatility % | added by 60 risks % | "
          "luck % | by the first 5 | loss of the calmest fifth % | of the least linked fifth %")
    kept, usual = [], []
    for name, (a, b) in FALLS.items():
        k, end = m.row(a) + 1, m.row(b) + 1
        kept.append(look(m, k, end))
        print(f"{name} | " + " | ".join(f"{v:.0f}" for v in kept[-1]))
        starts = g.integers(m.row("1999-01-01"), len(m.dates) - 700, 11)
        usual += [look(m, int(q), int(q) + end - k) for q in starts]
    for name, t in (("mean of the falls", kept), ("ordinary stretches of same length", usual)):
        print(f"{name} | " + " | ".join(f"{v:.0f}" for v in np.mean(t, 0)))
    v, u = np.mean(kept, 0), np.mean(usual, 0)
    print(f"KEY In eight falls (2000-2025) stocks lost {-v[0]:.0f} % on average; the map of the eve held {v[3]:.0f} % of "
          f"their differences beyond market link and volatility (luck {v[4]:.0f} %, ordinary days {u[3]:.0f} %); the "
          f"calmest fifth still lost {-v[6]:.0f} %")


if __name__ == "__main__":
    main()
