"""G19, stocks chosen without knowing the future: the complete aim of the owner in our usual accounts, 2005-2026.

    python docs/gap/balance_stocks.py          # writes docs/gap/balance_stocks.txt

Same accounts as the other tests of this folder (two halves renewed every 60 days, costs, failures, 5 % at most), choice
among the 500 most traded American stocks of the day. Links of the linear model (from 2005), then of the network with 64
risks and weak links (from 2010). Market among the risks, or apart. Then the best known mix, 3 to 1, around them.
"""

import glob
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from docs.gap.balance import weights  # noqa: E402
from docs.gap.common import LAST, LINKS, SLEEVES, World  # noqa: E402
from docs.gap.stage2 import YEAR, run  # noqa: E402
from docs.gap.whole import risk  # noqa: E402
from src.risknet.backtest import Order, sharpe_interval, simulate  # noqa: E402

MADE, SIZE = "results/gap/balance_stocks.pkl", 500
PLANS = {"least movement": (0.0, True, None), "balanced, market among the risks, a = 0.3": (0.3, True, None),
         "balanced, market among the risks, a = 1": (1.0, True, None),
         "balanced, market apart, a = 1": (1.0, False, None)}
PLANS |= {f"a = 1, axes turned at random, draw {i}": (1.0, True, i) for i in (1, 2, 3)}
PLANS |= {f"a = 1, latent risks of other stocks, draw {i}": (1.0, True, -i) for i in (1, 2, 3)}
FULL = "balanced, market among the risks, a = 1"


def one(job: tuple) -> tuple[dict, dict]:
    """Portfolios of one date."""
    torch.set_num_threads(1)
    model, k, vol = job
    C = np.load(f"{LINKS}/{model}/{k}.npy")[:SIZE, :SIZE].astype(np.float64)
    C = C + np.diag(1 - np.diag(C))
    made = {n: weights(C, vol, a, m, c) for n, (a, m, c) in PLANS.items()}
    return {n: v[0] for n, v in made.items()}, {n: v[1] for n, v in made.items()}


def main() -> None:
    """Accounts, steadiness by kind of quarter, then the mixes."""
    world, text = World(), []
    made = pickle.load(open(MADE, "rb")) if os.path.exists(MADE) and "again" not in sys.argv else {}
    for model, since in (("linear", 2005), ("risks64linkslong", 2010)):
        rows = [k for k in world.rows(f"{since - 1}-10-01") if os.path.exists(f"{LINKS}/{model}/{k}.npy")]
        if model not in made:
            with ProcessPoolExecutor(4) as pool:
                made[model] = list(pool.map(one, [(model, k, world.move(k, world.stocks(k)[:SIZE])) for k in rows],
                                            chunksize=4))
            with open(MADE, "wb") as f:
                pickle.dump(made, f)
        orders, names = [], [*PLANS, "network that starts from the index"]
        for k, (w, _) in zip(rows, made[model]):
            s = world.stocks(k)
            net = np.mean([np.load(f"{p}/{k}.npy") for p in sorted(glob.glob(f"{LINKS}/direct_walk2005_s?"))], 0)
            orders.append(Order(k, s, np.stack([*(np.pad(w[n], (0, len(s) - len(w[n]))) for n in PLANS), net])))
        first, end = np.searchsorted(world.dates, np.array([f"{since}-01-01", LAST], "datetime64[D]"))
        first = max(first, rows[1])
        out = simulate(world.ret, world.market.price, world.market.dollars, world.bill, orders, first, end, SLEEVES)
        spy, bill, days = world.funds["SPY"], world.bill[first:end], world.dates[first:end]
        table = {"S&P 500": spy[first:end]} | {n: out["return"][:, i] for i, n in enumerate(names)}
        back = slice(first - 3 * YEAR, end)
        for n in list(table):
            each = np.column_stack([np.append(spy[first - 3 * YEAR:first], table[n]), world.funds["VUSTX"][back],
                                    world.funds["GLD"][back]])
            vol = np.column_stack([risk(v, not i) + 1e-4 for i, v in enumerate(each.T)])
            w = np.array([3, 1, 1]) / vol
            w = w / w.sum(1, keepdims=True)
            table[f"{n}, with bonds and gold 3 to 1"] = run(w[3 * YEAR:], each[3 * YEAR:])[0]
        year, quarter = days.astype("datetime64[Y]").astype(int) + 1970, np.arange(len(days)) // 63
        state = np.array([np.prod(1 + spy[first:end][quarter == q]) - 1 for q in np.unique(quarter)])
        for a, b in ((since, 2027), (since, 2014), (2014, 2027)):
            ok = (year >= a) & (year < b)
            kept, falls = {}, {}
            text.append(f"\n{model}, {days[ok][0]} to {days[ok][-1]} | return | volatility | Sharpe | less that of the "
                        "index, 95 % | largest fall | worst year | at 10 % of volatility: "
                        f"{(state[np.unique(quarter[ok])] < -.05).sum()} quarters when stocks lose 5 % "
                        f"| {(state[np.unique(quarter[ok])] > .05).sum()} when they gain 5 % "
                        "| between | variance shared with the index | stocks held | traded a year | bets | "
                        "market among the 31 risks when built")
            for n, r in table.items():
                x, w = (r - bill)[ok], np.cumprod(np.append(1, 1 + r[ok]))
                low, high = sharpe_interval(x, (spy[first:end] - bill)[ok], draws=1000, block=63)
                level = (r - bill) * 0.1 / (x.std() * YEAR ** 0.5)
                q = np.array([level[quarter == j].sum() for j in np.unique(quarter)])
                some = np.array([ok[quarter == j].all() for j in np.unique(quarter)])
                kinds = [q[some & c].mean() for c in (state < -0.05, state > 0.05, np.abs(state) <= 0.05)]
                kept[n], falls[n] = x, q[some & (state < -0.05)]
                worst = min(np.prod(1 + r[year == y]) - 1 for y in np.unique(year[ok]))
                more = ""
                if n in names:
                    i = names.index(n)
                    more = f"{out['stocks'][ok, i].mean():.0f} | {out['traded'][ok, i].mean() * YEAR:.1f}"
                if n in PLANS:
                    share = np.array([m[1][n] for m in made[model]])
                    more += (f" | {np.exp(-(share * np.log(share + 1e-12)).sum(1)).mean():.0f} | "
                             f"{100 * share[:, 0].mean():.0f} %")
                text.append(f"{n} | {100 * (w[-1] ** (YEAR / ok.sum()) - 1):.1f} | {100 * x.std() * YEAR ** .5:.1f} | "
                            f"{x.mean() / x.std() * YEAR ** .5:.2f} | {low:+.2f} {high:+.2f} | "
                            f"{100 * (1 - w / np.maximum.accumulate(w)).max():.0f} | {100 * worst:.0f} | "
                            + " | ".join(f"{100 * z:+.1f}" for z in kinds)
                            + f" | {100 * np.corrcoef(r[ok], spy[first:end][ok])[0, 1] ** 2:.0f} % | {more}")
            text.append("the balance (a = 1) less... | Sharpe | 95 % | quarters when stocks lose 5 %, at 10 % of "
                        "volatility (t)")
            for tail in ("", ", with bonds and gold 3 to 1"):
                for title, against in (("the index", ["S&P 500"]), ("least movement", ["least movement"]),
                                       ("axes turned at random", [n for n in PLANS if "turned" in n]),
                                       ("latent risks of other stocks", [n for n in PLANS if "other stocks" in n]),
                                       ("network that starts from the index", [names[-1]])):
                    y = np.mean([kept[n + tail] / kept[n + tail].std() for n in against], 0)
                    x = kept[FULL + tail]
                    low, high = sharpe_interval(x, y, draws=1000, block=63)
                    d = falls[FULL + tail] - np.mean([falls[n + tail] for n in against], 0)
                    gap = x.mean() / x.std() - np.mean([kept[n + tail].mean() / kept[n + tail].std() for n in against])
                    text.append(f"{title}{tail} | {gap * YEAR ** .5:+.2f} | {low:+.2f} {high:+.2f} | "
                                f"{100 * d.mean():+.1f} ({d.mean() / d.std(ddof=1) * len(d) ** .5:+.1f})")
    print("\n".join(text))
    with open("docs/gap/balance_stocks.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
