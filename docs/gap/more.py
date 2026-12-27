"""G15: hold more of the index while lowering its risks, with and without the limit of 5 % per company.

    python docs/gap/more.py            # 2005-2026, writes docs/gap/more.txt

Computed from the links of the linear model, aim "variance + 2 x variance of the distance to the index", each of the
500 largest companies keeping at least 0, a quarter, a half or three quarters of its weight in the index. Then the
network as if lived (direct_walk2005, mean of three draws) mixed with the index in the same proportions. Last: the
weight that each held in the 20 companies that brought most to the index over each period.
"""

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.gap.common import LAST, LINKS, World, accounts, capped, solve  # noqa: E402
from src.risknet.backtest import Order  # noqa: E402

FLOORS, PULL = (0, 0.25, 0.5, 0.75), 2


def one(job: tuple) -> dict[str, np.ndarray]:
    """Weights of one date."""
    path, vol, index, net = job
    C = np.load(path).astype(np.float64)
    S = (C + np.diag(1 - np.diag(C))) * np.outer(vol, vol) * 252
    big = np.where(np.argsort(np.argsort(-index)) < 500, index, 0)
    big, out = big / big.sum(), {}
    out["500 largest by value, no limit"] = big
    out["500 largest by value, 5 %"] = capped(big, 0.05)
    for limit, most in (("5 %", 0.05), ("no limit", 1.0)):
        for f in FLOORS:
            base = f * (capped(big, 0.05) if most < 1 else big)
            aim = (1 - f) * (PULL * (S @ index) - (1 + PULL) * (S @ base))
            y = solve((1 - f) ** 2 * (1 + PULL) * S, aim, most, big)
            out[f"computed, at least {100 * f:.0f} % of its weight, {limit}"] = base + (1 - f) * y
    for f in FLOORS:
        out[f"network, {100 * f:.0f} % index"] = f * capped(big, 0.05) + (1 - f) * net
    return out


def main() -> None:
    """Accounts, then the great winners."""
    world = World()
    rows = world.rows("2004-08-01")
    places = [(k, world.stocks(k)) for k in rows]
    jobs = [(f"{LINKS}/linear/{k}.npy", world.move(k, s), world.worth(k, s),
             np.mean([np.load(f"{p}/{k}.npy") for p in sorted(glob.glob(f"{LINKS}/direct_walk2005_s?"))], 0))
            for k, s in places]
    with ProcessPoolExecutor(3) as pool:
        made = list(pool.map(one, jobs, chunksize=2))
    names = list(made[0])
    orders = [Order(k, s, np.stack([w[n] for n in names])) for (k, s), w in zip(places, made)]
    t = accounts(world, orders, names, {"2005-2026": ("2005-01-01", LAST), "2005-2013": ("2005-01-01", "2014-01-01"),
                                        "2014-2026": ("2014-01-01", LAST)})
    keep = ["portfolio", "return", "vol", "Sharpe", "less index, low", "high", "fall", "distance", "stocks", "costs"]
    text = [f"\n{p}, after costs\n" + x[keep].to_string(index=False, float_format="%.2f")
            for p, x in t.groupby("period", sort=False)]
    for a, b in (("2005-01-01", "2014-01-01"), ("2014-01-01", LAST)):
        gain, held = np.zeros(world.ret.shape[1]), {n: np.zeros(world.ret.shape[1]) for n in names}
        n_d = 0
        for (k, s), w in zip(places, made):
            if not np.datetime64(a) <= world.dates[k] < np.datetime64(b):
                continue
            n_d += 1
            r = np.prod(1 + np.nan_to_num(world.ret[k:k + 30, s]), 0) - 1
            gain[s] += w["500 largest by value, no limit"] * r
            for n in names:
                held[n][s] += w[n]
        best = np.argsort(-gain)[:20]
        text.append(f"\n{a[:4]}-{b[:4]}: the 20 companies that brought most to the index: "
                    + ", ".join(map(str, world.market.ticker[best])))
        text += [f"  mean weight in them, {n}: {100 * held[n][best].sum() / n_d:.1f} %" for n in names]
    print("\n".join(text))
    with open("docs/gap/more.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
