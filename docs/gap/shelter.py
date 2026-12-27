"""G32. Do stocks held for little market protect when bonds fall with stocks? By quarters, since 1963, no costs.

    python docs/gap/shelter.py            # a second; needs results/gap/century.npz; writes docs/gap/shelter.txt

"Beyond the link": return above bills, less the link with the market over the past 60 months times that of the market.
"""

import os
import sys
import zipfile

import numpy as np

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "docs/balance")]

from docs.gap.calm import groups  # noqa: E402
from mix import bond, series  # noqa: E402
from src.returns.monthly import month  # noqa: E402


def main() -> None:
    """Average quarter of each kind."""
    with zipfile.ZipFile("data/external/french/F-F_Research_Data_5_Factors_2x3.zip") as z:
        lines = [x.split(",") for x in z.read(z.namelist()[0]).decode("latin-1").splitlines()]
    known = {x[0].strip(): (float(x[1]) / 100, float(x[-1]) / 100) for x in lines
             if len(x) > 5 and x[0].strip().isdigit() and len(x[0].strip()) == 6}
    calm, rate = groups("Portfolios_Formed_on_VAR_CSV"), series("data/external/macro/GS10.csv")
    with np.load("results/gap/century.npz") as z:
        first, least = int(z["first"]), z["whole, pull 0"]
    names = [q for q in sorted(known) if q in calm]
    k = np.array([month(int(q[:4]), int(q[4:])) for q in names])
    market, bill = np.array([known[q] for q in names]).T
    bonds = np.array([bond(rate[i], rate[i - 1]) if i in rate and i - 1 in rate else np.nan for i in k])
    at = k - first - 1  # century.npz: its first return is that of the month after "first"
    held = {"calmest fifth": np.array([calm[q][0] for q in names]) - bill,
            "least movement": np.where((at >= 0) & (at < len(least)), least[at.clip(0, len(least) - 1)], np.nan) - bill}
    check = np.isfinite(held["least movement"])
    with np.load("results/gap/century.npz") as z:
        link = np.corrcoef(z["index"][at[check]], (market + bill)[check])[0, 1]
    text = [f"control: monthly link of the two indexes once aligned, {link:.3f}"]
    n = len(names) // 3
    quarter = np.arange(len(names)) // 3
    total = np.array([np.prod(1 + (market + bill)[quarter == q]) - 1 for q in range(n)])
    funds = np.array([np.prod(1 + bonds[quarter == q]) - 1 for q in range(n)])
    year = np.array([int(names[3 * q][:4]) for q in range(n)])
    kinds = {"stocks lose 5 %, bonds fall": (total < -.05) & (funds < 0),
             "stocks lose 5 %, bonds rise": (total < -.05) & (funds >= 0), "others": total >= -.05}
    for name, r in held.items():
        beta = np.full(len(r), np.nan)
        for t in range(60, len(r)):
            x, y = market[t - 60:t], r[t - 60:t]
            beta[t] = np.cov(x, y)[0, 1] / x.var(ddof=1) if np.isfinite(y).all() else np.nan
        own = r - beta * market
        a, b, c = (np.array([v[quarter == q].sum() for q in range(n)]) for v in (r, market, own))
        for kind, ok in kinds.items():
            for some, when in (("all", ok), ("without 2022", ok & (year != 2022))):
                s = when & np.isfinite(c)
                text.append(f"{name} | {kind}, {some} | {s.sum()} quarters | itself {100 * a[s].mean():+.1f} | market "
                            f"{100 * b[s].mean():+.1f} | bonds {100 * funds[s].mean():+.1f} | beyond the link "
                            f"{100 * c[s].mean():+.1f} (t {c[s].mean() / c[s].std(ddof=1) * s.sum() ** .5:+.1f}), "
                            f"positive in {(c[s] > 0).sum()}")
        s = kinds["stocks lose 5 %, bonds fall"] & np.isfinite(c)
        text.append(f"{name}, each: " + ", ".join(f"{names[3 * q]} {100 * c[q]:+.0f}" for q in np.flatnonzero(s)))
    print("\n".join(text))
    with open("docs/gap/shelter.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
