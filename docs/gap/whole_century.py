"""The two stages together, 1976-2025, dead companies included: index or index less its risks, with bonds and gold.

    python docs/gap/whole_century.py          # a few seconds, after century.py

"3 to 1": each asset weighs in inverse proportion to its volatility of the past 36 months, stocks three times
more. 1976: first year when Americans could hold gold with a year of price behind. Bonds and gold are monthly
averages (see docs/balance/mix.py): their volatility is a little too low, so all the figures of risk are given
on quarters.
"""

import os
import sys

import numpy as np

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "docs/balance")]

from mix import bond, series  # noqa: E402
from src.returns.account import t_stat  # noqa: E402
from src.returns.monthly import month  # noqa: E402
from study import FALLS  # noqa: E402


def main() -> None:
    """One table per period, then the falls."""
    with np.load("results/gap/century.npz") as z:
        first, bill = int(z["first"]), z["bill"]
        stocks = {"index": z["index"], "less risks": z["whole, pull 2"], "least movement": z["whole, pull 0"]}
    rate, metal = (series(f"data/external/macro/{x}.csv") for x in ("GS10", "gold"))
    k = range(first + 1, first + 1 + len(bill))
    bonds = np.array([bond(rate[i], rate[i - 1]) for i in k])
    gold = np.array([metal[i] / metal[i - 1] - 1 for i in k])
    done = {}
    for name, r in stocks.items():
        each = np.column_stack([r, bonds, gold])
        vol = np.array([each[max(0, t - 36):t].std(0) if t >= 12 else [0.045, 0.02, 0.05] for t in range(len(r))])
        plans = {"alone": np.tile([1.0, 0, 0], (len(r), 1)), "fixed 60 25 15": np.tile([0.6, 0.25, 0.15], (len(r), 1))}
        for lean in (1, 3, 6):
            w = np.array([lean, 1, 1]) / vol
            plans[f"{lean} to 1"] = w / w.sum(1, keepdims=True)
        for plan, w in plans.items():
            gain = (w * each).sum(1)
            before = np.vstack([w[:1], w[:-1] * (1 + each[:-1]) / (1 + gain[:-1])[:, None]])
            done[f"{name}, {plan}"] = (gain - 5e-4 * np.abs(w - before).sum(1), w)
    m, text = stocks["index"], []
    for y0, y1 in ((1976, 2026), (1976, 1994), (1994, 2014), (2014, 2026)):
        s = slice(month(y0) - 1 - first, min(month(y1) - 1 - first, len(bill)))
        text.append(f"\n{y0}-{y1 - 1} | stocks bonds gold | return | volatility | Sharpe | worst fall | "
                    f"gain at equal volatility (t) | "
                    "ten years: worst, median, best of 100")
        for n, (r, w) in done.items():
            r, b, x = r[s], bill[s], m[s]
            q, qb, qm = (np.prod(1 + v[:len(v) // 3 * 3].reshape(-1, 3), 1) - 1 for v in (r, b, x))
            gap, wealth = (q - qb) - (qm - qb) * (q - qb).std() / (qm - qb).std(), np.cumprod(np.append(1, 1 + r))
            ten = 100 * wealth[120:] / wealth[:-120] if len(wealth) > 130 else np.array([np.nan])
            text.append(f"{n} | {' '.join(f'{100 * v:.0f}' for v in w[s].mean(0))} | "
                        f"{100 * (wealth[-1] ** (12 / len(r)) - 1):.1f} | "
                        f"{200 * q.std():.1f} | {2 * (q - qb).mean() / (q - qb).std():.2f} | "
                        f"{100 * (1 - wealth / np.maximum.accumulate(wealth)).max():.0f} | "
                        f"{400 * gap.mean():+.1f} ({t_stat(gap, 1):.1f}) | "
                        f"{ten.min():.0f} {np.median(ten):.0f} {ten.max():.0f}")
    text.append("\nfalls | " + " | ".join(list(FALLS)[1:]))
    text += [f"{n} | " + " | ".join(f"{100 * (np.prod(1 + r[month(*a) - 1 - first:month(*c) - first]) - 1):.0f}"
                                    for a, c in list(FALLS.values())[1:]) for n, (r, _) in done.items()]
    print("\n".join(text))
    with open("docs/gap/whole_century.txt", "w") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
