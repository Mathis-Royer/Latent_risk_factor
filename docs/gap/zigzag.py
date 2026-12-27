"""G26, a curiosity: sell a stock each time it rises, buy it back each time it falls. Better than holding it?

    python docs/gap/zigzag.py            # writes docs/gap/zigzag.txt

Each year, the 500 most traded American stocks of the day, the same money in each at the start, one year. A decision
taken at the close of a day bears on the next one. Money out of a stock is in Treasury bills.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.gap.common import World  # noqa: E402

YEAR, SIZE = 252, 500


def steps(r: np.ndarray, size: float, against: bool) -> np.ndarray:
    """1 while the stock is held (days, stocks). It changes when the price has moved by `size` from its last turn."""
    held, ref, price = np.ones(r.shape[1], bool), np.ones(r.shape[1]), np.ones(r.shape[1])
    out = np.empty(r.shape)
    for t in range(len(r)):
        out[t] = held
        price = price * (1 + r[t])
        up, down = price >= ref * (1 + size), price <= ref * (1 - size)
        # The reference follows the best price for what one waits to do, as a patient seller or buyer would.
        sell, buy = (up, down) if against else (down, up)
        change = np.where(held, sell, buy)
        held = np.where(change, ~held, held)
        ref = np.where(change | up | down, price, ref)
    return out


def path(r: np.ndarray, bill: np.ndarray, share: np.ndarray, cost: float) -> np.ndarray:
    """Wealth at the end of each day, by stock, for a wanted share of it (days, stocks)."""
    money, held, out = np.ones(r.shape[1]), np.zeros(r.shape[1]), np.empty(r.shape)
    for t in range(len(r)):
        traded = np.abs(share[t] - held)
        gain = share[t] * r[t] + (1 - share[t]) * bill[t]
        money = money * (1 - cost * traded) * (1 + gain)
        held = share[t] * (1 + r[t]) / (1 + gain)
        out[t] = money
    return out


def main() -> None:
    """All the rules, three costs, two halves."""
    world, text = World(), []
    names = ["held", "sold after a day of rise, bought after a day of fall"]
    names += [f"sold after +{s} %, bought after -{s} %" for s in (5, 10, 20)]
    names += ["half stock, half bills, brought back each day", "the opposite: bought after a rise, sold after a fall"]
    daily: dict = {}
    beats: dict = {}
    top: dict = {}
    shares: dict = {n: [] for n in names}
    stamps = []
    for y in range(1998, 2027):
        k = int(np.searchsorted(world.dates, np.datetime64(f"{y}-01-01")))
        g = int(np.searchsorted(world.market.reb, k))
        k = int(world.market.reb[g])
        end = min(k + YEAR, len(world.dates))
        s = world.market.members(g)[:SIZE]
        r, bill = np.nan_to_num(world.ret[k:end, s]).astype(np.float64), world.bill[k:end]
        rise = np.vstack([np.zeros((1, SIZE), bool), r[:-1] > 0])
        flat = np.vstack([np.ones((1, SIZE), bool), r[:-1] == 0])
        last = np.ones(SIZE)
        zig = np.empty(r.shape)
        for t in range(len(r)):  # a day without any move changes nothing
            last = np.where(flat[t], last, ~rise[t])
            zig[t] = last
        plans = [np.ones(r.shape), zig, *(steps(r, s / 100, True) for s in (5, 10, 20)), np.full(r.shape, 0.5),
                 np.where(np.arange(len(r))[:, None] == 0, 1, 1 - zig)]
        stamps.append(world.dates[k:end])
        for n, p in zip(names, plans):
            shares[n].append(p.mean())
            hold = np.ones(SIZE)
            for c in (0.0, 5e-4, 1e-3):
                w = path(r, bill, p, 0 if n == "held" else c)
                m = np.append(1, w.mean(1))
                daily.setdefault((n, c), []).append(m[1:] / m[:-1] - 1)
                if n == "held":
                    hold = w[-1]
                beats.setdefault((n, c), []).append((w[-1] > hold).mean())
                best = np.argsort(-hold)[:SIZE // 20]
                worst = np.argsort(hold)[:SIZE // 20]
                top.setdefault((n, c), []).append((w[-1][best].mean() - 1, w[-1][worst].mean() - 1))
            m = np.append(1, path(r, bill, np.full(r.shape, p.mean()), 0).mean(1))
            daily.setdefault((n, "same share"), []).append(m[1:] / m[:-1] - 1)
    days = np.concatenate(stamps)
    bills = world.bill[np.searchsorted(world.dates, days)]
    for a, b in (("1998", "2027"), ("1998", "2013"), ("2013", "2027")):
        ok = (days >= np.datetime64(f"{a}-01-01")) & (days < np.datetime64(f"{b}-01-01"))
        text.append(f"\n{a} to {int(b) - 1} | cost per trade | time in stocks | return | volatility | Sharpe | fall | "
                    "100 dollars become | return of a fixed share of the same average, free | "
                    "over all the years: stocks where it beats holding, a year | "
                    "the 5 % of stocks that rose most: gain | the 5 % that fell most")
        for n in names:
            for c in (0.0, 5e-4, 1e-3) if n != "held" else (0.0,):
                r, t = np.concatenate(daily[n, c])[ok], np.concatenate(daily[n, "same share"])[ok]
                w, x = np.cumprod(np.append(1, 1 + r)), r - bills[ok]
                v = np.mean(top[n, c], 0)
                text.append(f"{n} | {100 * c:.2f} % | {100 * np.mean(shares[n]):.0f} % | "
                            f"{100 * (w[-1] ** (YEAR / ok.sum()) - 1):.1f} | {100 * r.std() * YEAR ** .5:.1f} | "
                            f"{x.mean() / x.std() * YEAR ** .5:.2f} | "
                            f"{100 * (1 - w / np.maximum.accumulate(w)).max():.0f} | {100 * w[-1]:.0f} | "
                            f"{100 * (np.prod(1 + t) ** (YEAR / ok.sum()) - 1):.1f} | "
                            f"{100 * np.mean(beats[n, c]):.0f} % | {100 * v[0]:+.0f} % | {100 * v[1]:+.0f} %")
    print("\n".join(text))
    with open("docs/gap/zigzag.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
