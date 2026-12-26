"""G8. The index held with few stocks: whose links bring the portfolio nearest to it?

    python docs/gap/few.py linear attention        # models kept in results/gap; from 2010

Target: weights by company value among the 1,000 most traded American stocks. With N stocks at most (20, 50, 100),
buying only, 15 % at most each:
- largest: the N largest companies, by value;
- sectors: each sector at its weight in the index, its largest companies, by value;
- pca, linear, networks: the N stocks and the weights that leave the least variance of the distance to the index,
  according to these links. The N are found by solving with all the stocks, then keeping the largest weights by steps.
Measure: volatility of the distance to the target over the next 60 days, no cost; and what these portfolios earned.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.gap.common import LINKS, World, accounts, capped, solve  # noqa: E402
from docs.latent.beyond import groups  # noqa: E402
from docs.latent.common import Stocks  # noqa: E402
from src.risknet.backtest import Order  # noqa: E402

SIZES, MOST = (20, 50, 100), 0.15


def nearest(S: np.ndarray, index: np.ndarray, n: int) -> np.ndarray:
    """N stocks and their weights, by dropping the least useful ones in five rounds."""
    x, who = capped(index, MOST), np.arange(len(index))
    pull = S @ index
    for size in (400, 200, 2 * n, int(1.4 * n), n):
        if size >= len(who):
            continue
        # What is lost when a stock leaves grows with its weight and its own movement.
        x = solve(S[np.ix_(who, who)], pull[who], MOST, x / x.sum(), 200)
        keep = np.sort(np.argsort(-x * np.diag(S)[who] ** 0.5)[:size])
        who, x = who[keep], x[keep] + 1e-6
    out = np.zeros(len(index))
    out[who] = solve(S[np.ix_(who, who)], pull[who], MOST, x / x.sum(), 400)
    return out


def one(job: tuple) -> dict[str, np.ndarray]:
    """All the portfolios of one date."""
    models, k, vol, index, sector, past = job
    out = {}
    for n in SIZES:
        big = np.where(np.argsort(np.argsort(-index)) < n, index, 0)
        out[f"{n} largest"] = capped(big / big.sum(), MOST)
        w, kinds = np.zeros(len(index)), [x for x in np.unique(sector) if x]
        share = np.array([index[sector == x].sum() for x in kinds])
        for x, v in zip(kinds, share / share.sum()):
            who = np.flatnonzero(sector == x)
            who = who[np.argsort(-index[who])[:max(1, round(n * v))]]
            w[who] = v * index[who] / index[who].sum()
        out[f"{n} by sector"] = capped(w, MOST)
    for m in ("pca", *models):
        if m == "pca":  # 40 movements over five years, as in the pilot
            size, axes = np.linalg.eigh(np.corrcoef(past.T + 1e-6 * np.random.default_rng(k).normal(size=past.T.shape)))
            C = (axes[:, -40:] * size[-40:]) @ axes[:, -40:].T
        else:
            C = np.load(f"{LINKS}/{m}/{k}.npy").astype(np.float64)
        C = C + np.diag(1 - np.diag(C))
        for n in SIZES:
            out[f"{n}, {m}"] = nearest(C * np.outer(vol, vol) * 252, index, n)
    return out


def main() -> None:
    """Distance, date by date, then the accounts."""
    models, world, stocks = sys.argv[1:] or ["linear"], World(), Stocks()
    sector, _ = groups(stocks)
    places = [(k, world.stocks(k)) for k in world.rows("2009-10-01")]
    jobs = [(models, k, world.move(k, s), world.worth(k, s), sector[s], stocks.window(k - 1260, k, s))
            for k, s in places]
    with ProcessPoolExecutor(3) as pool:
        made = list(pool.map(one, jobs, chunksize=2))
    names, far = list(made[0]), []
    for (k, s), w in zip(places, made):
        r = np.nan_to_num(world.ret[k:k + 60, s])
        far.append([100 * (r @ (w[n] - world.worth(k, s))).std() * 252 ** 0.5 for n in names])
    v, when = np.array(far), world.dates[[k for k, _ in places]]
    text = []
    for a, b in (("2009", "2014"), ("2014", "2027")):
        d = (when >= np.datetime64(a)) & (when < np.datetime64(b))
        text.append(f"\n{when[d][0]} to {when[d][-1]}, {d.sum()} dates: volatility of the distance to the index, % "
                    "(t of the difference with the linear model)")
        text.append("stocks at most | " + " | ".join(str(n) for n in SIZES))
        for kind in ["largest", "by sector", "pca", *models]:
            cells = []
            for n in SIZES:
                i = names.index(f"{n} {kind}" if kind in ("largest", "by sector") else f"{n}, {kind}")
                gap = (v[:, i] - v[:, names.index(f"{n}, linear")])[d]
                cells.append(f"{v[d, i].mean():.2f}" + ("" if kind == "linear" else
                             f" ({gap.mean() / gap.std(ddof=1) * len(gap) ** 0.5:+.1f})"))
            text.append(f"{kind} | " + " | ".join(cells))
    orders = [Order(k, s, np.stack([w[n] for n in names])) for (k, s), w in zip(places, made)]
    t = accounts(world, orders, names, {"2010-2026": ("2010-01-01", "2026-10-01"), "2014-2026": ("2014-01-01",
                                                                                                 "2026-10-01")})
    keep = ["portfolio", "return", "vol", "Sharpe", "less index, low", "high", "fall", "distance", "stocks", "costs"]
    text += [f"\n{p}, after costs\n" + x[keep].to_string(index=False, float_format="%.2f")
             for p, x in t.groupby("period", sort=False)]
    print("\n".join(text))
    with open("docs/gap/few.txt", "w") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
