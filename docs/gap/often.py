"""G17. How often should the network that starts from the index learn again? Accounts of direct.py often.

    python docs/gap/often.py             # writes docs/gap/often.txt

Weights: mean of three draws. Frozen: learned before 2005. Four years: learned again in full before 2010, 2014, 2018 and
2022 (walk of direct.py). Others: 13 more steps a month since 2005, given every year, half year, quarter or month.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.gap.common import LAST, LINKS, SLEEVES, World, capped  # noqa: E402
from docs.gap.stage2 import YEAR  # noqa: E402
from src.risknet.backtest import Order, sharpe_interval, simulate  # noqa: E402

FORMS = {"frozen": "index2005", "every four years": "walk2005", "every year": "often12", "every half year": "often6",
         "every quarter": "often3", "every month": "often1"}


def main() -> None:
    """Every rhythm in the same accounts."""
    world, orders, text = World(), [], []
    rows = [k for k in world.rows("2004-10-01") if all(os.path.exists(f"{LINKS}/direct_{f}_s{s}/{k}.npy")
                                                       for f in FORMS.values() for s in range(3))]
    for k in rows:
        w = [[np.load(f"{LINKS}/direct_{f}_s{s}/{k}.npy") for s in range(3)] for f in FORMS.values()]
        each = [x for three in w for x in three]
        orders.append(Order(k, world.stocks(k), np.stack([capped(x, 0.05) for x in
                                                          [np.mean(three, 0) for three in w] + each])))
    names = [*FORMS, *(f"{n}, draw {s}" for n in FORMS for s in range(3))]
    first, end = np.searchsorted(world.dates, np.array(["2005-01-01", LAST], "datetime64[D]"))
    first = max(first, rows[1])
    out = simulate(world.ret, world.market.price, world.market.dollars, world.bill, orders, first, end, SLEEVES)
    spy, bill, day = world.funds["SPY"][first:end], world.bill[first:end], world.dates[first:end]
    for a, z in (("2005", "2027"), ("2005", "2014"), ("2014", "2027")):
        ok = (day >= np.datetime64(a)) & (day < np.datetime64(z))
        base = (out["return"][:, 1] - bill)[ok]
        text.append(f"\n{a} to {z} | return | volatility | Sharpe | less that of every four years, 95 % | fall | "
                    "traded a year | Sharpe of the three draws")
        for i, n in enumerate(["S&P 500", *FORMS]):
            r = spy if not i else out["return"][:, i - 1]
            x, w = (r - bill)[ok], np.cumprod(np.append(1, 1 + r[ok]))
            low, high = sharpe_interval(x, base, draws=1000, block=63)
            more = ""
            if i:
                y = [(out["return"][:, names.index(f"{n}, draw {s}")] - bill)[ok] for s in range(3)]
                more = f"{out['traded'][ok, i - 1].mean() * YEAR:.1f} | " + " ".join(
                    f"{v.mean() / v.std() * YEAR ** .5:.2f}" for v in y)
            text.append(f"{n} | {100 * (w[-1] ** (YEAR / ok.sum()) - 1):.1f} | {100 * x.std() * YEAR ** .5:.1f} | "
                        f"{x.mean() / x.std() * YEAR ** .5:.2f} | {low:+.2f} {high:+.2f} | "
                        f"{100 * (1 - w / np.maximum.accumulate(w)).max():.0f} | {more}")
    print("\n".join(text))
    with open("docs/gap/often.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
