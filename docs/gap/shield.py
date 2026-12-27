"""G12: usual protections against the risk of the market, with real prices of options, against simply holding less.

    python docs/gap/shield.py            # a few seconds; writes docs/gap/shield.txt

Indices of the Cboe (daily, dividends included): PPUT, the S&P 500 and each month a put 5 % under the price; CLL, the
same paid by a call sold 10 % above (put of three months); BXM, a call sold each month; PUT, puts
sold each month on bills; VXTH, a small purchase of calls on fear. What counts is the gap with stocks and
Treasury bills in fixed shares, at equal volatility.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.gap.stage2 import YEAR, century, fading, run  # noqa: E402

FALLS = {"1987": ("1987-08-25", "1987-12-04"), "2000-02": ("2000-03-24", "2002-10-09"),
         "2007-09": ("2007-10-09", "2009-03-09"), "2020": ("2020-02-19", "2020-03-23"),
         "2022": ("2022-01-03", "2022-10-12")}
NAMES = {"PPUT": "put bought", "CLL": "put paid by a call", "BXM": "call sold", "PUT": "put sold",
         "VXTH": "calls on fear"}


def index(name: str, days: np.ndarray) -> np.ndarray:
    """Daily returns of an index of the Cboe, NaN outside its life."""
    rows = [x.split(",") for x in open(f"data/external/cboe/{name}.csv", encoding="utf-8").read().split()[1:]]
    d = np.array([f"{x[0][6:]}-{x[0][:2]}-{x[0][3:5]}" for x in rows], "datetime64[D]")
    level = np.array([float(x[1]) for x in rows])
    at = np.searchsorted(d, days, "right") - 1
    v = np.where((at >= 0) & (days <= d[-1]), level[at.clip(0)], np.nan)
    return np.append(np.nan, v[1:] / v[:-1] - 1)


def line(r: np.ndarray, bill: np.ndarray, market: np.ndarray, days: np.ndarray) -> str:
    """Return, volatility, Sharpe, largest fall, gap at equal volatility with stocks and bills (t), falls."""
    x, m, w = r - bill, market - bill, np.cumprod(np.append(1, 1 + r))
    gap = x - m * x.std() / m.std()
    parts = gap[:len(gap) // 63 * 63].reshape(-1, 63).sum(1)
    falls = [np.prod(1 + r[(days > np.datetime64(a)) & (days <= np.datetime64(b))]) - 1 if days[0] < np.datetime64(a)
             else np.nan for a, b in FALLS.values()]
    return (f"{100 * (w[-1] ** (YEAR / len(r)) - 1):.1f} | {100 * r.std() * YEAR ** .5:.1f} | "
            f"{x.mean() / x.std() * YEAR ** .5:.2f} | {100 * (1 - w / np.maximum.accumulate(w)).max():.0f} | "
            f"{100 * gap.mean() * YEAR:+.1f} ({parts.mean() / parts.std(ddof=1) * len(parts) ** .5:+.1f}) | "
            + " | ".join("" if np.isnan(f) else f"{100 * f:.0f}" for f in falls))


def main() -> None:
    """One table per start: an index is compared only over its own life."""
    days, stock, bill = century()
    risk = sum(p * fading(stock ** 2, h) ** 0.5 for h, p in ((10, .5), (42, .3), (252, .2))) * YEAR ** 0.5
    usual = np.array([np.median(risk[max(0, t - 7560):t + 1]) if t % 21 == 0 else np.nan for t in range(len(risk))])
    usual = usual[np.arange(len(risk)) // 21 * 21]
    two = np.column_stack([stock, bill])
    calm = np.minimum(1, usual / risk)
    level = np.cumsum(np.log1p(stock))
    mean = np.convolve(level, np.ones(200) / 200)[:len(level)]
    up = np.append(0, (level > mean)[:-1]).astype(float)
    ours = {"stocks": stock, "less stocks when risk is high": run(np.column_stack([calm, 1 - calm]), two)[0],
            "trend of 200 days (forbidden by the charter)": run(np.column_stack([up, 1 - up]), two)[0]}
    text = []
    for start, names in (("1986-07-01", ["PPUT"]), ("2002-03-25", ["PPUT", "BXM", "PUT"]),
                         ("2008-09-01", ["PPUT", "CLL", "BXM", "PUT", "VXTH"]),
                         ("2014-01-01", list(NAMES))):
        table = dict(ours) | {f"{NAMES[n]} ({n})": index(n, days) for n in names}
        ok = (days >= np.datetime64(start)) & np.isfinite(np.stack(list(table.values()))).all(0)
        table["fixed: 65 % stocks, 35 % bills"] = run(np.tile([.65, .35], (len(stock), 1)), two)[0]
        text.append(f"\n{days[ok][0]} to {days[ok][-1]} | return | volatility | Sharpe | largest fall | "
                    "points a year above stocks and bills at the same volatility (t) | " + " | ".join(FALLS))
        text += [f"{n} | " + line(r[ok], bill[ok], stock[ok], days[ok]) for n, r in table.items()]
    print("\n".join(text))
    with open("docs/gap/shield.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
