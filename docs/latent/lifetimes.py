"""How many common risks exist in a year, in ten, in a century? Do they die, or do they sleep and come back?

    python docs/latent/lifetimes.py

Only assets that never change let us recognise a risk decades later: the groups of K. French (industries, size and
value,
size and momentum), daily since 1926, those that exist all along. Market removed, year by year. In each year a movement
counts when it is stronger than the strongest one left after shuffling the days of each group. It is new when the
movements
already known explain less than half of it; else it is an old one that came back or lasted.
Control: the same days dealt at random among the years. There nothing is born and nothing sleeps: what is counted there
is the error of the method, and only the gap with it means something. The count is a floor: 153 groups cannot show the
risks that
hide inside a group.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.latent.common import Stocks, baskets, without_market  # noqa: E402


def shuffled(z: np.ndarray, g: np.random.Generator) -> np.ndarray:
    """The same returns, days shuffled for each asset: no common movement left."""
    return np.take_along_axis(z, g.random(z.shape).argsort(0), 0)


def movements(z: np.ndarray, g: np.random.Generator, draws: int = 5) -> np.ndarray:
    """Directions of z stronger than chance (assets, how many), strongest first."""
    limit = max(np.linalg.eigvalsh(np.cov(shuffled(z, g).T))[-1] for _ in range(draws))
    size, axes = np.linalg.eigh(np.cov(z.T))
    return axes[:, size > limit][:, ::-1]


def grow(years: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    """Library of distinct movements after all the years, and its size after each."""
    lib, count = np.zeros((years[0].shape[0], 0)), []
    for v in years:
        for j in range(v.shape[1]):
            rest = v[:, j] - lib @ (lib.T @ v[:, j])
            if rest @ rest > 0.5:
                lib = np.hstack([lib, (rest / np.linalg.norm(rest))[:, None]])
        count.append(lib.shape[1])
    return lib, count


def lives(z: list[np.ndarray], found: list[np.ndarray], g: np.random.Generator) -> dict[str, float]:
    """Counts by length of history, then what became of the movements after their discovery."""
    n = len(z)
    ten = [grow(found[i:i + 10])[1] for i in range(0, n - 9, 10)]
    lib, count = grow(found)
    chance = [np.quantile([((shuffled(x, g) @ lib) ** 2).mean(0) for _ in range(20)], 0.95, 0) for x in z]
    force = np.array([((x @ lib) ** 2).mean(0) for x in z])
    awake = force > np.array(chance)
    born = np.searchsorted(count, np.arange(lib.shape[1]), side="right")
    life = [awake[b + 1:, j] for j, b in enumerate(born) if b < n - 11]
    share = np.array([x.mean() for x in life])
    sleeps = [len(p) for x in life for p in "".join("1" if v else "0" for v in x).strip("0").split("1") if len(p) >= 3]
    return {"1 year": np.mean([v.shape[1] for v in found]), "5 years": np.mean([t[4] for t in ten]),
            "10 years": np.mean([t[9] for t in ten]), "30 years": np.mean([grow(found[i:i + 30])[1][-1]
                                                                           for i in (0, n // 2 - 15, n - 30)]),
            "50 years": np.mean([grow(found[i:i + 50])[1][-1] for i in (0, n - 50)]), f"{n} years": count[-1],
            "awake 9 years in 10, %": 100 * (share >= 0.9).mean(),
            "awake half the years or more, %": 100 * ((share >= 0.5) & (share < 0.9)).mean(),
            "awake less than half, %": 100 * (share < 0.5).mean(),
            "sleeps of 3 years or more that ended, per risk": len(sleeps) / len(life)}


def main() -> None:
    """Print the counts of the real history next to those of the control."""
    g = np.random.default_rng(0)
    days, _, ret = baskets(("industry", "size and value", "size and momentum"), "1926-07-01")
    ret = np.clip(np.nan_to_num(ret[:, np.isfinite(ret).mean(0) > 0.97]), -0.3, 0.3)
    year = days.astype("datetime64[Y]").astype(int) + 1970
    span = [y for y in np.unique(year) if (year == y).sum() > 200]
    z = [without_market(ret[year == y], (year == y).sum()) for y in span]
    deal = g.permutation(np.concatenate([np.full(len(x), i) for i, x in enumerate(z)]))
    everything = np.concatenate(z)
    control = [everything[deal == i] for i in range(len(z))]
    real, fake = (lives(x, [movements(v, g) for v in x], g) for x in (z, control))
    print(f"{ret.shape[1]} groups, {span[0]}-{span[-1]}\n | real history | control: nothing ever changes")
    for key in real:
        print(f"{key} | {real[key]:.1f} | {fake[key]:.1f}")
    # Stocks of America: how many movements exceed chance, by length of the window.
    m = Stocks()
    print("\nstocks (800), movements beyond chance by length of the window, mean of the dates")
    text = []
    for length in (63, 126, 252, 504, 1260):
        n = [movements(without_market(m.window(k - length, k, m.held(k, 800)), length), g, 2).shape[1]
             for k in (m.row(f"{y}-01-01") for y in range(2002, 2027, 4))]
        text.append(f"{length} days {np.mean(n):.0f}")
    print(", ".join(text))
    print(f"KEY distinct risks among {ret.shape[1]} groups (control): " + ", ".join(
        f"{k} {real[k]:.0f} ({fake[k]:.0f})" for k in list(real)[:6]) + f"; awake less than half of the years "
        f"{real['awake less than half, %']:.0f} % ({fake['awake less than half, %']:.0f}); stocks: {', '.join(text)}")


if __name__ == "__main__":
    main()
