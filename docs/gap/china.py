"""Does a second market, the least linked to the S&P 500 in our file, make the whole calmer?

    python docs/gap/china.py                  # a few seconds; writes china.txt; 2008-2026, dollars

China: the 300 most traded stocks of Shanghai and Shenzhen, same money in each, renewed every 60 days, 0.1 % per
trade, turned into dollars. Few dead companies there (266 of 5,264 listings): its return is flattered, its risk is
not. China closes before America opens: links are measured by weeks.
"""

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.gap.common import LAST, World  # noqa: E402
from docs.gap.robust import line  # noqa: E402
from docs.gap.stage2 import YEAR, run  # noqa: E402
from docs.gap.whole import risk  # noqa: E402


def china(dates: np.ndarray) -> np.ndarray:
    """Daily return in dollars of the 300 most traded Chinese stocks, on the days given."""
    with np.load("data/panels/china.npz") as z:
        days, ret, universe, reb = (z[k] for k in ("dates", "ret", "universe", "reb"))
    out, held = np.zeros(len(days)), None
    for t in range(int(reb[0]) + 1, len(days)):
        if held is None or (t - int(reb[0]) - 1) % 60 == 0:
            s = universe[np.searchsorted(reb, t) - 1]
            new = np.zeros(ret.shape[1])
            new[s[s >= 0][:300]] = 1 / min(300, (s >= 0).sum())
            out[t] -= 0.001 * np.abs(new - (0 if held is None else held)).sum()
            held = new
        r = np.nan_to_num(ret[t])
        gain = held @ r
        out[t] += gain
        held = held * (1 + r) / (1 + gain)
    with open("data/external/macro/DEXCHUS.csv", encoding="utf-8") as f:
        rows = [r for r in list(csv.reader(f))[1:] if r[1] not in ("", ".")]
    when, rate = np.array([r[0] for r in rows], "datetime64[D]"), np.array([float(r[1]) for r in rows])
    # Wealth on the last Chinese day known, divided by yuans per dollar.
    wealth = np.cumprod(1 + out)[np.searchsorted(days, dates, side="right") - 1]
    wealth = wealth / rate[np.searchsorted(when, dates, side="right") - 1]
    return np.append(0, wealth[1:] / wealth[:-1] - 1)


def main() -> None:
    """Mixes with and without China."""
    w = World()
    a, b = np.searchsorted(w.dates, np.array(["2007-01-03", LAST], "datetime64[D]"))
    dates, bill = w.dates[a:b], w.bill[a:b]
    each = np.column_stack([w.funds["SPY"][a:b], china(dates), w.funds["VUSTX"][a:b], w.funds["GLD"][a:b]])
    vol = np.column_stack([risk(v, i < 2) + 1e-4 for i, v in enumerate(each.T)])
    plans = {"stocks": (1, 0, 0, 0), "China alone": (0, 1, 0, 0)}
    done = {n: (each @ np.array(p), np.tile(p, (len(each), 1))) for n, p in plans.items()}
    leans = {"America 3, China 1": (3, 1, 0, 0), "America 3, bonds, gold": (3, 0, 1, 1),
             "America 2, China 1, bonds, gold": (2, 1, 1, 1), "America 2.5, China 0.5, bonds, gold": (2.5, .5, 1, 1)}
    for n, p in leans.items():
        x = np.array(p) / vol
        done[n] = run(x / x.sum(1, keepdims=True), each)
    week = each[:len(each) // 5 * 5].reshape(-1, 5, 4).sum(1)
    text = ["links by weeks, S&P 500 with China, bonds, gold: "
            + " ".join(f"{v:.2f}" for v in np.corrcoef(week.T)[0, 1:])]
    for y0, y1 in (("2008", "2014"), ("2014", "2027"), ("2008", "2027")):
        s = (dates >= np.datetime64(y0)) & (dates < np.datetime64(y1))
        text.append(f"\n{dates[s][0]} to {dates[s][-1]} | America China bonds gold | return | volatility | Sharpe | "
                    "less that of the S&P 500, 95 % | worst fall")
        text += [line(n, r[s], bill[s], each[s, 0], h[s], YEAR) for n, (r, h) in done.items()]
    print("\n".join(text))
    with open("docs/gap/china.txt", "w") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
