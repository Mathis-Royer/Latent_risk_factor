"""G11: does the network that starts from the index beat a plain purchase of calm stocks?

    python docs/gap/calm.py            # by months; writes docs/gap/calm.txt

Calm stocks: groups of K. French, all American stocks, weighted by value, no costs. Network: weights learned again every
four or five years (direct_walk2005), mean of three draws, after costs.
"""

import glob
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.gap.common import LAST, LINKS, SLEEVES, World, accounts, capped  # noqa: E402
from src.risknet.backtest import Order, simulate  # noqa: E402

FILES = {"variance": "Portfolios_Formed_on_VAR_CSV", "market link": "Portfolios_Formed_on_BETA"}


def groups(name: str) -> dict[str, np.ndarray]:
    """Monthly returns of the two calmest fifths, first table of the file (weights by value)."""
    with zipfile.ZipFile(f"data/external/french/{name}.zip") as z:
        text = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    first = next(i for i, x in enumerate(text) if x.startswith(",") and "Lo 20" in x)
    head, out = [x.strip() for x in text[first].split(",")], {}
    for x in text[first + 1:]:
        cells = x.split(",")
        if not cells[0].strip().isdigit():
            break
        out[cells[0].strip()] = np.array([float(cells[head.index(c)]) for c in ("Lo 20", "Qnt 2")]) / 100
    return out


def line(r: np.ndarray, bill: np.ndarray, index: np.ndarray) -> str:
    """Return, volatility, Sharpe ratio, interval of its difference with the index, fall, link, distance."""
    g, n = np.random.default_rng(0), len(r)
    a, b = r - bill, index - bill
    i = (g.integers(0, n, (4000, n // 6 + 1))[:, :, None] + np.arange(6)).reshape(4000, -1)[:, :n] % n

    def sharpe(x: np.ndarray) -> np.ndarray:
        return x.mean(-1) / x.std(-1) * 12 ** 0.5
    low, high = np.quantile(sharpe(a[i]) - sharpe(b[i]), [0.025, 0.975])
    wealth = np.cumprod(1 + r)
    fall = 1 - (wealth / np.maximum.accumulate(np.maximum(wealth, 1))).min()
    return (f"{100 * (wealth[-1] ** (12 / n) - 1):.1f} | {100 * r.std() * 12 ** 0.5:.1f} | {sharpe(a):.2f} | "
            f"{low:+.2f} {high:+.2f} | {100 * fall:.0f} | {np.cov(a, b)[0, 1] / b.var(ddof=1):.2f} | "
            f"{100 * (r - index).std() * 12 ** 0.5:.1f}")


def main() -> None:
    """All by months, on the same months."""
    world = World()
    paths = sorted(glob.glob(f"{LINKS}/direct_walk2005_s?"))
    rows = [k for k in world.rows("2004-08-01") if os.path.exists(f"{paths[0]}/{k}.npy")]
    orders = [Order(k, world.stocks(k), np.mean([np.load(f"{p}/{k}.npy") for p in paths], 0)[None]) for k in rows]
    first, end = np.searchsorted(world.dates, np.array(["2005-01-01", LAST], "datetime64[D]"))
    book = simulate(world.ret, world.market.price, world.market.dollars, world.bill, orders, first, end, SLEEVES)
    month = np.array([str(d)[:7].replace("-", "") for d in world.dates[first:end]])
    names = np.unique(month)

    def monthly(r: np.ndarray) -> np.ndarray:
        return np.array([np.prod(1 + r[month == q]) - 1 for q in names])
    index, bill = monthly(world.funds["SPY"][first:end]), monthly(world.bill[first:end])
    table = {"S&P 500": index, "network as if lived": monthly(book["return"][:, 0])}
    for kind, name in FILES.items():
        t = groups(name)
        two = np.array([t.get(q, [np.nan, np.nan]) for q in names])
        table |= {f"calmest fifth by {kind}": two[:, 0], f"two calmest fifths by {kind}": two.mean(1)}
    both = np.isfinite(np.stack(list(table.values()))).all(0)
    print(f"{both.sum()} months, {names[both][0]} to {names[both][-1]}")
    for text, ok in ((f"2005-{names[both][-1][:4]}", both), ("2005-2013", both & (names < "201401")),
                     ("since 2014", both & (names >= "201401"))):
        print(f"\n{text} | return | volatility | Sharpe | less that of the index, 95 % | fall by months | "
              "link with the index | distance")
        for n, r in table.items():
            print(f"{n} | " + line(r[ok], bill[ok], index[ok]))
    limits(world, rows)
    history()


def limits(world: World, rows: list[int]) -> None:
    """The calmest fifth in our own accounts, after costs, with and without the limit of 5 % per stock."""
    orders = []
    for k in rows:
        s = world.stocks(k)
        last, value = np.nan_to_num(world.ret[k - 60:k, s]).std(0), world.worth(k, s)
        w = np.where(last <= np.quantile(last, 0.2), value, 0)
        orders.append(Order(k, s, np.stack([capped(w / w.sum(), 0.05), w / w.sum()])))
    t = accounts(world, orders, ["calmest fifth, 5 % at most", "calmest fifth, no limit"],
                 {"2005-2026": ("2005-01-01", LAST), "2014-2026": ("2014-01-01", LAST)})
    keep = ["period", "portfolio", "return", "vol", "Sharpe", "fall", "stocks", "costs"]
    print("\nin our accounts, daily\n" + t[keep].to_string(index=False, float_format="%.2f"))


def history() -> None:
    """The calm stocks since 1963 against the whole American market, by months; no network."""
    with zipfile.ZipFile("data/external/french/F-F_Research_Data_5_Factors_2x3.zip") as z:
        lines = [x.split(",") for x in z.read(z.namelist()[0]).decode("latin-1").splitlines()]
    known = {x[0].strip(): (float(x[1]) / 100, float(x[-1]) / 100) for x in lines
             if len(x) > 5 and x[0].strip().isdigit() and len(x[0].strip()) == 6}
    calm = groups(FILES["variance"])
    names = np.array(sorted(set(known) & set(calm)))
    market, bill = np.array([known[q] for q in names]).T
    two = np.array([calm[q] for q in names])
    for a, b in (("196307", "202612"), ("196307", "198112"), ("198201", "199912"), ("200001", "201312"),
                 ("201401", "202612")):
        ok = (names >= a) & (names <= b)
        print(f"\n{names[ok][0]} to {names[ok][-1]} | return | volatility | Sharpe | less that of the market, 95 % | "
              "fall by months | link with the market | distance")
        for n, r in (("American market", market + bill), ("calmest fifth by variance", two[:, 0]),
                     ("two calmest fifths by variance", two.mean(1))):
            print(f"{n} | " + line(r[ok], bill[ok], (market + bill)[ok]))


if __name__ == "__main__":
    main()
