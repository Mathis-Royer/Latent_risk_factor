"""The two stages together, day by day, after costs: the index or the index less its common risks, alone, then with
long government bonds and gold.

    python docs/gap/whole.py 2006 linear                       # the falls of 2008 included
    python docs/gap/whole.py 2010 linear direct_index          # mean of the draws of networks that give weights

"3 to 1": each asset weighs in inverse proportion to its volatility measured each day on the past, stocks three
times more; it trades when a share is 5 points away from the one wanted, at 0.05 %. Bonds: fund VUSTX. Gold: fund
GLD. "At the risk of the index": what the same mix would have given if it could be enlarged or reduced with
Treasury bills to the volatility of the index: a comparison, not a portfolio, since enlarging asks for a loan.
"""

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.gap.common import FALLS, LAST, LINKS, SLEEVES, World, capped  # noqa: E402
from docs.gap.stage2 import YEAR, fading, run  # noqa: E402
from docs.gap.tilt import weigh  # noqa: E402
from src.risknet.backtest import Order, sharpe_interval, simulate  # noqa: E402

PULLS = (0, 2, 8)
MIXES = {"alone": None, "fixed 60 25 15": (0.6, 0.25, 0.15), "1 to 1": 1, "3 to 1": 3, "6 to 1": 6}


def risk(r: np.ndarray, stocks: bool) -> np.ndarray:
    """Volatility of the past, known the day before."""
    parts = ((10, 0.5), (42, 0.3), (252, 0.2)) if stocks else ((21, 0.6), (126, 0.4))
    return sum(w * fading(r ** 2, h) ** 0.5 for h, w in parts) * YEAR ** 0.5  # type: ignore[return-value]


def main() -> None:
    """Accounts of the stock parts, then of the mixes."""
    since, models = sys.argv[1], [m for m in sys.argv[2:] if not m.startswith(("direct", "calm"))]
    direct = [m for m in sys.argv[2:] if m.startswith("direct")]
    world = World()
    rows = world.rows(f"{int(since) - 1}-08-01")
    places = [(k, world.stocks(k)) for k in rows]
    jobs = [(f"{LINKS}/{m}/{k}.npy", world.move(k, s), world.worth(k, s), PULLS, (0.05,)) for k, s in places
            for m in models]
    with ProcessPoolExecutor(3) as pool:
        made = list(pool.map(weigh, jobs, chunksize=2))
    orders, names = [], []
    for i, (k, s) in enumerate(places):
        table = {"by value": capped(world.worth(k, s), 0.05)}
        for j, m in enumerate(models):
            table |= {f"{m}, pull {p}": made[i * len(models) + j][f"whole, pull {p}, 5 %"] for p in PULLS}
        for m in direct:
            table[m] = np.mean([np.load(f"{p}/{k}.npy") for p in glob.glob(f"{LINKS}/{m}_s?")], 0)
        if "calm" in sys.argv:  # calmest stocks over 60 days, by value (G11)
            last = np.nan_to_num(world.ret[k - 60:k, s]).std(0)
            for n, part in (("calmest fifth", 0.2), ("two calmest fifths", 0.4)):
                table[n] = capped(np.where(last <= np.quantile(last, part), world.worth(k, s), 0), 0.05)
        names = list(table)
        orders.append(Order(k, s, np.stack(list(table.values()))))
    first, end = np.searchsorted(world.dates, np.array([f"{since}-01-01", LAST], "datetime64[D]"))
    out = simulate(world.ret, world.market.price, world.market.dollars, world.bill, orders, first, end, SLEEVES)
    index, days, bill = world.funds["SPY"], world.dates[first:end], world.bill[first:end]
    parts, done = {"S&P 500": index[first:end]} | {n: out["return"][:, i] for i, n in enumerate(names)}, {}
    back = slice(first - 3 * YEAR, end)  # the volatility of the first days is that of the index, and of the funds
    others = np.column_stack([world.funds["VUSTX"][back], world.funds["GLD"][back]])
    for name, r in parts.items():
        each = np.column_stack([np.append(index[first - 3 * YEAR:first], r), others])
        vol = np.column_stack([risk(v, not i) + 1e-4 for i, v in enumerate(each.T)])
        for mix, lean in MIXES.items():
            if lean is None:
                done[name, mix] = (r, np.tile([1.0, 0, 0], (len(r), 1)))
                continue
            w = np.array([lean, 1, 1]) / vol if isinstance(lean, int) else np.tile(lean, (len(each), 1))
            w = w / w.sum(1, keepdims=True)
            done[name, mix] = run(w[3 * YEAR:], each[3 * YEAR:])
    text = []
    for a, b in ((since, "2027"), (since, "2014"), ("2014", "2027")):
        s = (days >= np.datetime64(a)) & (days < np.datetime64(b))
        if (a, b) == ("2014", "2027") or s.sum() > YEAR:
            text.append(f"\n{days[s][0]} to {days[s][-1]} | stocks bonds gold | return | volatility | Sharpe | "
                        f"less that of the index, 95 % | worst fall | at the risk of the index | "
                        f"100 become | " + " | ".join(FALLS))
        for (name, mix), (r, kept) in done.items():
            x, y = r[s] - bill[s], parts["S&P 500"][s] - bill[s]
            wealth = np.cumprod(1 + r[s])
            sharpe = x.mean() / x.std() * YEAR ** 0.5
            low, high = (0, 0) if (name, mix) == ("S&P 500", "alone") else sharpe_interval(x, y, draws=1000, block=63)
            same = bill[s] + x * y.std() / x.std()
            falls = []
            for p, q in FALLS.values():
                some = r[s][(days[s] > np.datetime64(p)) & (days[s] <= np.datetime64(q))]
                falls.append(f"{100 * (np.prod(1 + some) - 1):.0f}" if len(some) > 15 else "")
            text.append(f"{name}, {mix} | {' '.join(f'{100 * v:.0f}' for v in kept[s].mean(0))} | "
                        f"{100 * (wealth[-1] ** (YEAR / s.sum()) - 1):.1f} | {100 * r[s].std() * YEAR ** 0.5:.1f} | "
                        f"{sharpe:.2f} | {low:+.2f} {high:+.2f} | "
                        f"{100 * (1 - wealth / np.maximum.accumulate(wealth)).max():.0f} | "
                        f"{100 * (np.prod(1 + same) ** (YEAR / s.sum()) - 1):.1f} | {100 * wealth[-1]:.0f} | "
                        + " | ".join(falls))
    print("\n".join(text))
    with open(f"docs/gap/whole_{since}.txt", "w") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
