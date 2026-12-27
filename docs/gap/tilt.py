"""G1, G2, G3: weights by value, equal parts, equal risk; then the index less its common risks.

    python docs/gap/tilt.py linear            # from 1998, all settings
    python docs/gap/tilt.py linear attention  # several models: from 2010, the settings kept only
"""

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.gap.common import LINKS, World, accounts, capped, show, solve  # noqa: E402
from src.risknet.backtest import Order  # noqa: E402

PULLS = (0, 0.25, 0.5, 1, 2, 4, 8)


def weigh(job: tuple) -> dict[str, np.ndarray]:
    """All the portfolios of one date and one model."""
    path, vol, index, pulls, limits = job
    C = np.load(path).astype(np.float64)
    C = C + np.diag(1 - np.diag(C))
    beta, size, out = C.sum(1) / C.sum() ** 0.5 * vol, np.outer(vol, vol), {}
    S = C * size * 252
    rest = S - np.outer(beta, beta) * 252
    for kind, base in (("whole", S), ("common", rest)):
        for most in limits:
            for pull in pulls:
                x = solve(base + pull * S, pull * (S @ index), most, capped(index, most))
                out[f"{kind}, pull {pull}, {100 * most:.0f} %"] = x
    return out


def main() -> None:
    """Accounts of all the portfolios."""
    models = sys.argv[1:] or ["linear"]
    several = len(models) > 1
    world = World()
    rows = world.rows("2009-10-01" if several else "1998-01-01")
    pulls, limits = ((0.25, 0.5, 1, 2), (0.05,)) if several else (PULLS, (0.05, 0.10))
    places = [(k, world.stocks(k)) for k in rows]
    jobs = [(f"{LINKS}/{m}/{k}.npy", world.move(k, s), world.worth(k, s), pulls, limits) for k,
            s in places for m in models]
    with ProcessPoolExecutor(4) as pool:
        made = list(pool.map(weigh, jobs, chunksize=2))
    orders, names = [], []
    direct = [d for d in sorted(glob.glob(f"{LINKS}/direct_*/")) if several  # weights without links, at every date
              and all(os.path.exists(f"{d}{k}.npy") for k in rows)]
    for i, (k, s) in enumerate(places):
        vol, index = world.move(k, s), world.worth(k, s)
        big = np.where(np.argsort(np.argsort(-index)) < 500, index, 0)
        table = {"by value, no limit": index, "by value, 500 largest, 5 %": capped(big / big.sum(), 0.05),
                 "by root of value": index ** 0.5 / (index ** 0.5).sum(),
                 "equal, 500 largest": (big > 0) / (big > 0).sum(), "equal parts": np.full(len(s), 1 / len(s)),
                 "same risk": 1 / vol / (1 / vol).sum()}
        for j, m in enumerate(models):
            table |= {(f"{m}: " if several else "") + n: w for n, w in made[i * len(models) + j].items()}
        for d in direct:
            table[os.path.basename(d[:-1]).replace("_", " ")] = np.load(f"{d}{k}.npy")
        names = list(table)
        orders.append(Order(k, s, np.stack(list(table.values()))))
    show(accounts(world, orders, names), "docs/gap/tilt" + ("_models" if several else ""))


if __name__ == "__main__":
    main()
