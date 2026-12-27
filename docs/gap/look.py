"""What do the networks that start from the index really do? Accounts, then where the gap with the index comes from.

    python docs/gap/look.py index              # draws of direct_index_s*, from 2010
    python docs/gap/look.py index2005          # those that learned before 2005: the fall of 2008 is a test

The three draws are given apart, then as one portfolio (mean of the weights). Beside them, the same aim reached
from the links of the linear model (tilt.py). "Explained": regression of the daily gain above bills on the market,
size, value, profits, investment and momentum of K. French: what is left would be the work of the network.
"""

import glob
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.gap.common import LAST, LINKS, SLEEVES, World, accounts, capped  # noqa: E402
from docs.gap.tilt import weigh  # noqa: E402
from docs.latent.beyond import groups  # noqa: E402
from docs.latent.common import Stocks  # noqa: E402
from src.risknet.backtest import Order, simulate  # noqa: E402

FACTORS = ("F-F_Research_Data_5_Factors_2x3_daily_CSV", "F-F_Momentum_Factor_daily_CSV")


def factors(dates: np.ndarray) -> np.ndarray:
    """Daily factors: market, size, value, profits, investment, momentum; missing after the end of the files."""
    out = []
    for name, n in zip(FACTORS, (5, 1)):
        with zipfile.ZipFile(f"data/external/{name}.zip") as z:
            rows = [x.split(",") for x in z.read(z.namelist()[0]).decode("latin-1").splitlines()]
        rows = [x for x in rows if len(x) > n and x[0].strip().isdigit() and len(x[0].strip()) == 8]
        day = np.array([f"{x[0].strip()[:4]}-{x[0].strip()[4:6]}-{x[0].strip()[6:]}" for x in rows], "datetime64[D]")
        v = np.array([[float(a) for a in x[1:n + 1]] for x in rows]) / 100
        at = np.searchsorted(day, dates).clip(max=len(day) - 1)
        out.append(np.where((day[at] == dates)[:, None], v[at], np.nan))
    return np.hstack(out)


def explain(r: np.ndarray, f: np.ndarray) -> str:
    """Exposures, and what is left a year with its t (errors corrected over 21 days)."""
    ok = np.isfinite(f).all(1)
    x, y = np.column_stack([np.ones(ok.sum()), f[ok]]), r[ok]
    inv = np.linalg.inv(x.T @ x)
    b = inv @ x.T @ y
    e = x * (y - x @ b)[:, None]
    mid = e.T @ e
    for lag in range(1, 22):
        c = e[lag:].T @ e[:-lag]
        mid += (1 - lag / 22) * (c + c.T)
    t = b[0] / (inv @ mid @ inv)[0, 0] ** 0.5
    return " | ".join(f"{v:+.2f}" for v in b[1:]) + f" | {25200 * b[0]:+.1f} ({t:+.1f})"


def main() -> None:
    """Accounts, exposures, sectors."""
    kind, world, stocks = sys.argv[1], World(), Stocks()
    sector, _ = groups(stocks)
    sector = np.where(sector == "", "unknown", sector)
    paths = sorted(glob.glob(f"{LINKS}/direct_{kind}_s?"))
    since = 2005 if kind.endswith("2005") else 2010
    rows = [k for k in world.rows(f"{since - 1}-08-01") if os.path.exists(f"{paths[0]}/{k}.npy")]
    places = [(k, world.stocks(k)) for k in rows]
    jobs = [(f"{LINKS}/linear/{k}.npy", world.move(k, s), world.worth(k, s), (2, 4), (0.05,)) for k, s in places]
    with ProcessPoolExecutor(3) as pool:
        same = list(pool.map(weigh, jobs, chunksize=2))
    orders, names, tilt, size = [], [], [], []
    for (k, s), w in zip(places, same):
        each = [np.load(f"{p}/{k}.npy") for p in paths]
        index = world.worth(k, s)
        table = {"by value, 5 %": capped(index, 0.05), "linear, pull 2": w["whole, pull 2, 5 %"],
                 "linear, pull 4": w["whole, pull 4, 5 %"]}
        table |= {f"draw {i}": x for i, x in enumerate(each)} | {"mean of the draws": np.mean(each, 0)}
        names = list(table)
        orders.append(Order(k, s, np.stack(list(table.values()))))
        rank = np.argsort(np.argsort(-index))
        for name in names[1:]:
            gap = table[name] - index
            tilt.append((name, {x: gap[sector[s] == x].sum() for x in np.unique(sector[s])}))
            size.append((name, [gap[(rank >= a) & (rank < b)].sum()
                                for a, b in ((0, 10), (10, 50), (50, 200), (200, 1000))]))
    spans = {f"{since}-2026": (f"{since}-01-01", LAST), f"{since}-2013": (f"{since}-01-01", "2014-01-01"),
             "2014-2026": ("2014-01-01", LAST)}
    t = accounts(world, orders, names, spans)
    keep = ["portfolio", "return", "vol", "Sharpe", "less index, low", "high", "fall", "beta", "distance", "stocks",
            "costs", "2007-09", "2020", "2022"]
    text = [f"{p}\n" + x[[c for c in keep if c in x]].dropna(axis=1, how="all").to_string(index=False,
                                                                                          float_format="%.2f") + "\n"
            for p, x in t.groupby("period", sort=False)]
    first, end = np.searchsorted(world.dates, np.array([f"{since}-01-01", LAST], "datetime64[D]"))
    out = simulate(world.ret, world.market.price, world.market.dollars, world.bill, orders, first, end, SLEEVES)
    f, bill = factors(world.dates[first:end]), world.bill[first:end]
    text.append("explained | market | size | value | profits | investment | momentum | left, % a year (t)")
    text += [f"{n} | " + explain(r - bill, f) for n, r in [("S&P 500", world.funds["SPY"][first:end]),
                                                           *((n, out["return"][:, i]) for i, n in enumerate(names))]]
    year = world.dates[first:end].astype("datetime64[Y]").astype(int) + 1970
    text.append("\nyear by year, % | " + " | ".join(str(y) for y in np.unique(year)))
    for n, r in (("S&P 500", world.funds["SPY"][first:end]), ("linear, pull 2", out["return"][:, 1]),
                 ("mean of the draws", out["return"][:, -1])):
        text.append(f"{n} | " + " | ".join(f"{100 * (np.prod(1 + r[year == y]) - 1):.0f}" for y in np.unique(year)))
    text.append("\nshare less that of the index, points | 10 largest | 11 to 50 | 51 to 200 | the others | sectors")
    for n in ("linear, pull 2", "mean of the draws"):
        z = np.mean([v for m, v in size if m == n], 0)
        by = {x: 100 * np.mean([v.get(x, 0) for m, v in tilt if m == n]) for x in np.unique(sector)}
        text.append(f"{n} | " + " | ".join(f"{100 * v:+.1f}" for v in z) + " | "
                    + ", ".join(f"{x} {v:+.1f}" for x, v in sorted(by.items(), key=lambda q: q[1]) if abs(v) > 0.5))
    print("\n".join(text))
    with open(f"docs/gap/look_{kind}.txt", "w") as g:
        g.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
