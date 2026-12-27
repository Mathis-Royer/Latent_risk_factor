"""G31. Which way of holding stocks goes best with bonds and gold?

    python docs/gap/sleeves.py            # writes docs/gap/sleeves.txt

Stocks: the S&P 500, the formula of breadth.py with the new volatility (budget.py), the network that starts from the
index, learned as if lived. Each is mixed with long government bonds (VUSTX) and gold (GLD), every asset in inverse
proportion to its volatility known the day before, stocks counting 1, 2, 3 or 6 parts. 0.05 % per trade.
"""

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.gap.budget import KIND, SIZE, one  # noqa: E402
from docs.gap.common import LAST, LINKS, SLEEVES, World  # noqa: E402
from docs.gap.stage2 import YEAR, run  # noqa: E402
from docs.gap.whole import risk  # noqa: E402
from src.risknet.backtest import Order, sharpe_interval, simulate  # noqa: E402

PARTS = (1, 2, 3, 6)


def main() -> None:
    """Accounts of the stocks, then the mixes."""
    world, text = World(), []
    with np.load(f"{LINKS}/volatility.npz") as z:
        at = list(z["names"]).index(KIND)
        new = {int(k): np.exp(z[k][at, :SIZE] / 2).astype(np.float64) for k in z.files if k != "names"}
    for model, since in (("linear", 2006), ("one_links_s0", 2010)):
        kept = {int(f.split(".")[0]) for f in os.listdir(f"{LINKS}/{model}")}
        rows = [k for k in world.rows(f"{since - 1}-10-01") if k in kept and k in new]
        jobs = [(model, k, world.move(k, s := world.stocks(k)[:SIZE]), new[k],
                 np.nan_to_num(world.ret[k:k + 63, s]).astype(np.float64)) for k in rows]
        with ProcessPoolExecutor(4) as pool:
            made = [m[0][1] for m in pool.map(one, jobs, chunksize=2)]
        orders = []
        for k, w in zip(rows, made):
            s = world.stocks(k)
            net = np.mean([np.load(f"{f}/{k}.npy") for f in sorted(glob.glob(f"{LINKS}/direct_walk2005_s?"))], 0)
            orders.append(Order(k, s, np.stack([np.pad(w, (0, len(s) - SIZE)), net])))
        first, end = np.searchsorted(world.dates, np.array([f"{since}-01-01", LAST], "datetime64[D]"))
        first = max(first, rows[1])
        out = simulate(world.ret, world.market.price, world.market.dollars, world.bill, orders, first, end, SLEEVES)
        spy, bill, back = world.funds["SPY"], world.bill[first:end], first - YEAR
        ways = {"S&P 500": spy[first:end], "formula": out["return"][:, 0],
                "network from the index": out["return"][:, 1]}
        table, share = dict(ways), {n: 1.0 for n in ways}
        for n, r in ways.items():
            each = np.column_stack([np.append(spy[back:first], r), world.funds["VUSTX"][back:end],
                                    world.funds["GLD"][back:end]])
            vol = np.column_stack([risk(v, not i) + 1e-4 for i, v in enumerate(each.T)])
            for p in PARTS:
                w = np.array([p, 1, 1]) / vol
                w = w / w.sum(1, keepdims=True)
                table[f"{n}, {p} to 1"] = run(w[YEAR:], each[YEAR:])[0]
                share[f"{n}, {p} to 1"] = w[YEAR:, 0].mean()
        days, quarter = world.dates[first:end], np.arange(end - first) // 63
        year = days.astype("datetime64[Y]").astype(int) + 1970
        state = np.array([np.prod(1 + spy[first:end][quarter == q]) - 1 for q in np.unique(quarter)])
        for a, z_ in ((since, 2027), (since, 2014), (2014, 2027)):
            ok = (year >= a) & (year < z_)
            some = np.array([ok[quarter == j].all() for j in np.unique(quarter)])
            text.append(f"\n{model}, {a}-{z_ - 1} | share of stocks | return | volatility | Sharpe | less that of the "
                        f"S&P 500 in the same mix, 95 % | fall | 2022 | {(some & (state < -.05)).sum()} quarters of "
                        "loss, at 10 % of volatility | gains | between | spread between the three")
            for n, r in table.items():
                x, w = (r - bill)[ok], np.cumprod(np.append(1, 1 + r[ok]))
                same = "S&P 500" + (n[n.index(","):] if "," in n else "")
                low, high = sharpe_interval(x, (table[same] - bill)[ok], draws=1000, block=63)
                q = np.array([((r - bill) * 0.1 / (x.std() * YEAR ** .5))[quarter == j].sum()
                              for j in np.unique(quarter)])
                kinds = [q[some & c].mean() for c in (state < -0.05, state > 0.05, np.abs(state) <= 0.05)]
                bad = 100 * (np.prod(1 + r[year == 2022]) - 1) if z_ > 2022 else np.nan
                text.append(f"{n} | {100 * share[n]:.0f} % | {100 * (w[-1] ** (YEAR / ok.sum()) - 1):.1f} | "
                            f"{100 * x.std() * YEAR ** .5:.1f} | {x.mean() / x.std() * YEAR ** .5:.2f} | "
                            f"{low:+.2f} {high:+.2f} | {100 * (1 - w / np.maximum.accumulate(w)).max():.0f} | {bad:.0f}"
                            + " | " + " | ".join(f"{100 * y:+.1f}" for y in (*kinds, max(kinds) - min(kinds))))
    print("\n".join(text))
    with open("docs/gap/sleeves.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
