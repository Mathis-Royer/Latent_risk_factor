"""G23: the balanced portfolio of G19 forced to hold more stocks, by a lower limit per stock.

    python docs/gap/many.py            # writes docs/gap/many.txt

Same stocks (500 most traded of the day), links, accounts, costs and periods as balance_stocks.py.
"""

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from docs.gap.balance import RISKS, weights  # noqa: E402
from docs.gap.common import LAST, LINKS, SLEEVES, World  # noqa: E402
from docs.gap.stage2 import YEAR  # noqa: E402
from src.risknet.backtest import Order, sharpe_interval, simulate  # noqa: E402

SIZE, CAPS = 500, (0.05, 0.02, 0.01, 0.005)
PLANS = {f"{n}, at most {100 * c:g} %": (a, c) for n, a in (("balanced", 1.0), ("small total risk", 0.0)) for c in CAPS}
NET = "network that starts from the index"


def one(job: tuple) -> tuple[dict, dict]:
    """Portfolios of one date, and for each: number that count, risk of the companies themselves, largest weight."""
    torch.set_num_threads(1)
    model, k, vol, net = job
    C = np.load(f"{LINKS}/{model}/{k}.npy")[:SIZE, :SIZE].astype(np.float64)
    C = C + np.diag(1 - np.diag(C))
    beta = C.sum(1) / C.sum() ** 0.5
    size, axes = np.linalg.eigh(C - np.outer(beta, beta))
    common = beta ** 2 + (axes[:, -RISKS:] ** 2 * size[-RISKS:].clip(0)).sum(1)
    own = (1 - common).clip(0) * vol ** 2 * YEAR
    made = {n: weights(C, vol, a, True, cap=c)[0] for n, (a, c) in PLANS.items()}
    seen = made | {NET: net[:SIZE] / net[:SIZE].sum()}
    return made, {n: (1 / (w ** 2).sum(), (w ** 2 * own).sum() ** 0.5, w.max()) for n, w in seen.items()}


def main() -> None:
    """Accounts by limit, over the two maps and three periods."""
    world, text = World(), []
    for model, since in (("linear", 2005), ("risks64linkslong", 2010)):
        rows = [k for k in world.rows(f"{since - 1}-10-01") if os.path.exists(f"{LINKS}/{model}/{k}.npy")]
        nets = [np.mean([np.load(f"{p}/{k}.npy") for p in sorted(glob.glob(f"{LINKS}/direct_walk2005_s?"))], 0)
                for k in rows]
        jobs = [(model, k, world.move(k, world.stocks(k)[:SIZE]), n) for k, n in zip(rows, nets)]
        with ProcessPoolExecutor(4) as pool:
            made = list(pool.map(one, jobs, chunksize=4))
        names, orders = [*PLANS, NET], []
        for k, (w, _), net in zip(rows, made, nets):
            s = world.stocks(k)
            orders.append(Order(k, s, np.stack([*(np.pad(w[n], (0, len(s) - len(w[n]))) for n in PLANS), net])))
        first, end = np.searchsorted(world.dates, np.array([f"{since}-01-01", LAST], "datetime64[D]"))
        first = max(first, rows[1])
        out = simulate(world.ret, world.market.price, world.market.dollars, world.bill, orders, first, end, SLEEVES)
        spy, bill = world.funds["SPY"][first:end], world.bill[first:end]
        table = {"S&P 500": spy} | {n: out["return"][:, i] for i, n in enumerate(names)}
        year, quarter = world.dates[first:end].astype("datetime64[Y]").astype(int) + 1970, np.arange(len(spy)) // 63
        state = np.array([np.prod(1 + spy[quarter == q]) - 1 for q in np.unique(quarter)])
        for a, b in ((since, 2027), (since, 2014), (2014, 2027)):
            ok = (year >= a) & (year < b)
            some = np.array([ok[quarter == j].all() for j in np.unique(quarter)])
            text.append(f"\n{model}, {a}-{b - 1} | return | volatility | Sharpe | less that of the index, 95 % | "
                        "largest fall | worst year | at 10 % of volatility: "
                        f"{(some & (state < -.05)).sum()} quarters when stocks lose 5 % | "
                        f"{(some & (state > .05)).sum()} when they gain 5 % | between | "
                        "variance shared with the index | "
                        "stocks held | that count | volatility of the companies themselves, a year | largest weight | "
                        "traded a year")
            for n, r in table.items():
                x, w = (r - bill)[ok], np.cumprod(np.append(1, 1 + r[ok]))
                low, high = sharpe_interval(x, (spy - bill)[ok], draws=1000, block=63)
                q = np.array([((r - bill) * 0.1 / (x.std() * YEAR ** .5))[quarter == j].sum()
                              for j in np.unique(quarter)])
                kinds = [q[some & c].mean() for c in (state < -0.05, state > 0.05, np.abs(state) <= 0.05)]
                worst = min(np.prod(1 + r[year == y]) - 1 for y in np.unique(year[ok]))
                more = ""
                if n in names:
                    i, v = names.index(n), np.mean([m[1][n] for m in made], 0)
                    more = (f"{out['stocks'][ok, i].mean():.0f} | {v[0]:.0f} | {100 * v[1]:.1f} % | "
                            f"{100 * v[2]:.1f} % | "
                            f"{out['traded'][ok, i].mean() * YEAR:.1f}")
                text.append(f"{n} | {100 * (w[-1] ** (YEAR / ok.sum()) - 1):.1f} | {100 * x.std() * YEAR ** .5:.1f} | "
                            f"{x.mean() / x.std() * YEAR ** .5:.2f} | {low:+.2f} {high:+.2f} | "
                            f"{100 * (1 - w / np.maximum.accumulate(w)).max():.0f} | {100 * worst:.0f} | "
                            + " | ".join(f"{100 * z:+.1f}" for z in kinds)
                            + f" | {100 * np.corrcoef(r[ok], spy[ok])[0, 1] ** 2:.0f} % | {more}")
    print("\n".join(text))
    with open("docs/gap/many.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
