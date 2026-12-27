"""How much of what stocks will do does each map explain? Risks weighed by their size, not counted.

    python docs/latent/share.py          # 28 dates, 2010-2026, 1,000 most traded American stocks

identity.py counts the risks seen again and gives a tiny one the weight of a large one; it also fixes their number.
Here the companies are cut in two. The daily moves of the risks are read on one half, over the NEXT 126 days, and
multiplied by the exposures of the other half: which share of the moves of these other companies, market removed, is
told? The answer does not change when the axes are turned. One scale per map, fitted on the past. Read twice: on all
that the market leaves, then on what sector, fine industry and four styles leave as well (beyond.py).
Rivals: PCA as the networks read returns, five years; the same with a fading memory (half after a year); the same of
two years. Control: the map with the names of the stocks exchanged.
Last column: 300 lists of 30 stocks drawn at random; rank link between the variance announced by the map, market
removed, and the one seen over these 126 days, less the same link when the map is replaced by unrelated stocks.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.gap.common import LINKS  # noqa: E402
from docs.latent.beyond import groups, left  # noqa: E402
from docs.latent.common import Stocks, without_market  # noqa: E402
from docs.latent.identity import MODELS, NEXT, PAST, exposures, scaled  # noqa: E402

SIZES = (15, 30, 60, 120, 240)
RIVALS = ("pca", "pca fading", "pca two years")


def links(name: str, z: np.ndarray, k: int, noise: np.ndarray) -> np.ndarray:
    """Table of correlations of one model at row k."""
    if name not in RIVALS:
        return np.load(f"{LINKS}/{name}/{k}.npy").astype(np.float64)
    if name == "pca two years":
        z, noise = z[-504:], noise[-504:]
    if name == "pca fading":
        z = z * 0.5 ** (np.arange(len(z))[::-1, None] / 504)  # squared: half after 252 days
    return np.asarray(np.corrcoef((z + 1e-6 * noise).T))


def told(z: np.ndarray, b: np.ndarray, halves: tuple) -> float:
    """Share of the moves of one half told by the other, days that follow, in %."""
    error = total = 0.0
    n = b.shape[1]
    for h, other in (halves, halves[::-1]):
        f = z[:, h] @ np.linalg.solve(b[h].T @ b[h] + 0.025 * (b ** 2).sum() / n * np.eye(n), b[h].T).T
        guess, y = f @ b[other].T, z[:, other]
        size = (guess[:PAST] * y[:PAST]).sum() / (guess[:PAST] ** 2).sum()
        error += ((y[PAST:] - size * guess[PAST:]) ** 2).sum()
        total += (y[PAST:] ** 2).sum()
    return 100 * (1 - error / total)


def ranks(x: np.ndarray) -> np.ndarray:
    """Rank of each value."""
    return x.argsort().argsort().astype(float)


def one(k: int) -> dict:
    """Every map at one date."""
    m = one.data = getattr(one, "data", None) or (Stocks(),)  # type: ignore[attr-defined]
    if len(m) == 1:
        m = one.data = (*m, *groups(m[0]))  # type: ignore[attr-defined]
    stocks, sector, fine = m
    s, g, out = stocks.held(k, 1000), np.random.default_rng(k), {}
    raw = stocks.window(k - 1260, k + NEXT, s)
    e, noise, near = scaled(raw[:1260]), g.normal(size=(1260, len(s))), raw[-PAST - NEXT:]
    views = without_market(near, PAST), left(near, sector[s], fine[s])
    cut, mixed = g.permutation(len(s)), g.permutation(len(s))
    halves = cut[:len(s) // 2], cut[len(s) // 2:]
    lists = np.stack([g.choice(len(s), 30, False) for _ in range(300)])
    ahead = views[0][PAST:]
    seen = ahead[:, lists].mean(2).var(0)
    for name in (*RIVALS, *MODELS, "names exchanged"):
        C = links("attentionlong" if name == "names exchanged" else name, e, k, noise)
        C = C[np.ix_(mixed, mixed)] if name == "names exchanged" else C
        for n in SIZES:
            b = exposures(C, n, False)
            out[name, n] = [told(z, b, halves) for z in views]
            if n == 60:
                K = b @ b.T
                out[name, "lists"] = np.corrcoef(ranks(np.array([K[np.ix_(q, q)].sum() - np.trace(K[np.ix_(q, q)])
                                                                 for q in lists])), ranks(seen))[0, 1]
    return out


def main() -> None:
    """Average over the dates, and against the best rival."""
    stocks = Stocks()
    rows = sorted(int(f[:-4]) for f in os.listdir(f"{LINKS}/linear"))
    rows = [k for k in rows if stocks.dates[k] >= np.datetime64("2010-01-01") and k + NEXT < len(stocks.dates)][::5]
    with ProcessPoolExecutor(4) as pool:
        made = list(pool.map(one, rows))
    names = [*RIVALS, *MODELS, "names exchanged"]
    v = {(m, n): np.array([d[m, n] for d in made]) for m in names for n in (*SIZES, "lists")}
    print(f"{len(rows)} dates, {stocks.dates[rows[0]]} to {stocks.dates[rows[-1]]}; share told of the next {NEXT} "
          "days of other companies, %")
    print("map | market removed, risks: " + ", ".join(map(str, SIZES)) + " | industries and styles removed as well: "
          + ", ".join(map(str, SIZES)) + " | lists of 30 stocks, rank link")
    for m in names:
        print(f"{m} | " + " | ".join(" ".join(f"{v[m, n][:, i].mean():.1f}" for n in SIZES) for i in (0, 1))
              + f" | {v[m, 'lists'].mean():.3f}")
    best = [max(((r, n) for r in RIVALS for n in SIZES), key=lambda q, i=i: v[q][:, i].mean()) for i in (0, 1)]
    print("less the best rival, itself at its best size: " + ", ".join(f"{r} with {n}" for r, n in best))
    for m in MODELS:
        line = m
        for i in (0, 1):
            n = max(SIZES, key=lambda q, i=i: v[m, q][:, i].mean())
            d = v[m, n][:, i] - v[best[i]][:, i]
            line += f" | {n} risks: {d.mean():+.1f} (t {d.mean() / d.std(ddof=1) * len(d) ** .5:+.1f}, " \
                    f"better on {(d > 0).sum()} of {len(d)})"
        print(line)
    show = [best[0], ("linear", 60), ("attention", 60), ("attentionlong", 60), ("names exchanged", 60)]
    print("KEY Share told of the next 126 days of companies not used to read the risks, market removed, then "
          "industries and styles removed as well (2010-2026, 1,000 stocks): "
          + "; ".join(f"{m} {n} risks {v[m, n][:, 0].mean():.1f} and {v[m, n][:, 1].mean():.1f} %" for m, n in show))


if __name__ == "__main__":
    main()
