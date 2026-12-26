"""Should every risk weigh the same, or should its weight depend on its impact?

    python docs/latent/budgets.py

Same stocks, same map (30 risks of PCA, market apart), same dates as portfolio_map.py; only the aim changes. The weight
of a risk is (exposure of the portfolio)^2 x (strength of the risk).
exposure   same exposure to each risk, whatever its strength: strong risks weigh more
even       same weight for each: the exposure is smaller when the risk is stronger
bad days   same weight for each, strengths measured on the tenth of the past days when the market fell most
harm       weight inversely proportional to how much the risk grows on those days: risks of crises weigh less
strength   weight proportional to the strength: the balance that the market itself has
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.latent.common import Stocks, risks, without_market  # noqa: E402
from docs.latent.portfolio_map import FALLS, PAST, RISKS, STEP, even  # noqa: E402

RULES = ("same money risk", "exposure", "even", "bad days", "harm", "strength")


def follow(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Daily returns of each rule for one draw of stocks, their days, and what the found risks did on bad days."""
    m, g = Stocks(), np.random.default_rng(seed)
    first, last, path, ratio = m.row("2003-01-01"), len(m.dates) - STEP, {r: [] for r in RULES}, []
    for k in range(first, last, STEP):
        s = np.sort(g.choice(m.held(k, 1000), 500, False))
        r = m.window(k - PAST, k + STEP, s)
        vol, z = r[PAST - 252:PAST].std(0) + 1e-3, r / (r[:PAST].std(0) + 1e-4)
        f = z.mean(1)
        beta = z[:PAST].T @ (f[:PAST] - f[:PAST].mean()) / PAST / f[:PAST].std()
        rest = without_market(r, PAST)
        b = risks(rest[:PAST], RISKS) * (1 - beta ** 2).clip(0.05)[:, None] ** 0.5
        own = (1 - beta ** 2 - (b ** 2).sum(1)).clip(0.05)
        move = rest @ np.linalg.solve(b.T @ b, b.T).T
        bad = f[:PAST] <= np.quantile(f[:PAST], 0.1)
        grow = (move[:PAST][bad] ** 2).mean(0) / move[:PAST].var(0)  # how much stronger the risk is on bad days
        ahead = f[PAST:] <= np.quantile(f[PAST:], 0.1)
        ratio.append(np.corrcoef(np.log(grow), np.log((move[PAST:][ahead] ** 2).mean(0) / move[PAST:].var(0)))[0, 1])
        size, start = (b ** 2).sum(0), np.full(500, 1 / 500)
        x = {"same money risk": start, "exposure": even(b / size ** 0.5, own, start), "even": even(b, own, start),
             "bad days": even(b * grow ** 0.5, own, start), "harm": even(b, own, start, aim=1 / grow),
             "strength": even(b, own, start, aim=size)}
        for name, v in x.items():
            path[name].append(r[PAST:] @ (v / vol / (v / vol).sum()))
    p = np.array([np.concatenate(path[n]) for n in RULES])
    return p, m.dates[first:first + p.shape[1]], np.array(ratio)


def main() -> None:
    """Print the accounts of the five aims."""
    with ProcessPoolExecutor(3) as pool:
        runs = list(pool.map(follow, range(3)))
    print("aim | volatility % | return over volatility | fall 2008 | 2020 | 2022 | worst tenth of quarters % "
          "| against even: t")
    key = []
    for i, name in enumerate(RULES):
        rows, gap = [], []
        for p, days, _ in runs:
            level = np.cumprod(1 + p[i])
            part = [level[(days >= np.datetime64(a)) & (days <= np.datetime64(b))] for a, b in FALLS]
            quarter = np.sort(np.log1p(p[i])[:len(p[i]) // 63 * 63].reshape(-1, 63).sum(1))
            rows.append([100 * p[i].std() * 252 ** 0.5, p[i].mean() / p[i].std() * 252 ** 0.5,
                         *(100 * (1 - x / np.maximum.accumulate(x)).max() for x in part),
                         100 * quarter[:len(quarter) // 10].mean()])
            gap.append(p[i] / p[i].std() - p[2] / p[2].std())
        d = np.mean(gap, 0)
        d = d[:len(d) // 63 * 63].reshape(-1, 63).sum(1)
        row = np.mean(rows, 0)
        print(name, "|", " | ".join(f"{v:.2f}" if j == 1 else f"{v:.1f}" for j, v in enumerate(row)),
              "|", "" if name == "even" else f"{d.mean() / d.std() * len(d) ** 0.5:.1f}")
        key.append(f"{name} {row[0]:.1f} %, {row[1]:.2f}, {row[2]:.0f} %")
    again = np.mean([r.mean() for *_, r in runs])
    print(f"does a risk that grows on bad days do so again in the next three months? correlation {again:.2f}")
    print("KEY volatility, return over volatility, fall of 2008: " + "; ".join(key)
          + f"; harm of a risk repeats: {again:.2f}")


if __name__ == "__main__":
    main()
