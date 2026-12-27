"""G16: once the market is taken out, does a map lower the risk that is left?

    python docs/gap/outside.py            # 2010-2026, writes docs/gap/outside.txt

At each date (every 240 days), 30, 100 or 300 stocks drawn at random among the 500 most traded American ones: a list
that somebody else has chosen, eight draws. The map is that of the 500. The market of each portfolio (mean of the 500)
is taken out with its link of the past two years. Buying only, 10 % at most (30 stocks), else 5 %:
- same risk in each stock (no map);
- least risk outside the market: latent and own risk, from the links of a map;
- even: the same weight for each of 30 latent risks, as the charter asks (docs/latent/portfolio_map.py).
Maps: PCA, linear model, mean of three long networks, 64 risks and weak links; and the latter with the names of the
stocks exchanged. Measure, 60 days after: volatility of what is left, worst 60 days.

With all the 500 stocks the question is empty: the same risk in each stock has no latent risk by construction, since
the market is their mean. A first version made this mistake; its result (no map better than names exchanged) says only
that holding everything needs no map.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.gap.common import LINKS, World, solve  # noqa: E402
from docs.latent.portfolio_map import even  # noqa: E402
from docs.pilot.judge import build_map  # noqa: E402

MAPS = ("pca", "linear", "attentionlong_mean", "risks64linkslong", "names exchanged")
AHEAD, SIZE, LISTS, DRAWS = 60, 500, (30, 100, 300), 8


def one(k: int) -> dict[tuple, list]:
    """What the market does not explain of each portfolio over the next 60 days."""
    world = one.world = getattr(one, "world", None) or World()  # type: ignore[attr-defined]
    s, g, out = world.stocks(k)[:SIZE], np.random.default_rng(k), {}
    r = np.clip(np.nan_to_num(world.ret[k - 1260:k + AHEAD, s]), -0.6, 0.6).astype(np.float64)
    vol, market = world.move(k, s), r.mean(1)
    kept = np.load(f"{LINKS}/risks64linkslong/{k}.npy")[:SIZE, :SIZE].astype(np.float64)
    base = market[-AHEAD - 504:-AHEAD]
    lists = [(n, np.sort(g.choice(len(s), n, False))) for n in LISTS for _ in range(DRAWS)]

    def follow(n: int, who: np.ndarray, x: np.ndarray, name: str) -> None:
        w = x / vol[who]
        path = r[:, who] @ (w / w.sum())
        link = np.cov(path[-AHEAD - 504:-AHEAD], base)[0, 1] / base.var(ddof=1)
        out.setdefault((n, name), []).append(path[-AHEAD:] - link * market[-AHEAD:])
    for n, who in lists:
        follow(n, who, np.full(n, 1 / n), "same risk in each stock")
    for m in MAPS:
        if m == "pca":
            size, axes = np.linalg.eigh(np.corrcoef(r[:-AHEAD].T + 1e-6 * g.normal(size=(len(s), 1260))))
            C = (axes[:, -40:] * size[-40:]) @ axes[:, -40:].T
        elif m == "names exchanged":
            p = g.permutation(len(s))
            C = kept[np.ix_(p, p)]
        else:
            C = np.load(f"{LINKS}/{m}/{k}.npy")[:SIZE, :SIZE].astype(np.float64)
        C = C + np.diag(1 - np.diag(C))
        beta = C.sum(1) / C.sum() ** 0.5
        rest = C - np.outer(beta, beta)
        _, b, own = build_map(C)
        for n, who in lists:
            most, flat = 0.1 if n == 30 else 0.05, np.full(n, 1 / n)
            follow(n, who, solve(rest[np.ix_(who, who)], np.zeros(n), most, flat),
                   f"least risk outside the market, {m}")
            if m in ("linear", "risks64linkslong", "names exchanged") and n == 100:
                start = g.uniform(0.5, 1.5, n)
                follow(n, who, even(b[who], own[who], start / start.sum(), 300), f"even on 30 risks, {m}")
    return out


def main() -> None:
    """Averages, with the t of the gap with the portfolio without map."""
    world = World()
    rows = [k for k in world.rows("2010-01-01") if os.path.exists(f"{LINKS}/risks64linkslong/{k}.npy")][::4]
    with ProcessPoolExecutor(3) as pool:
        found = list(pool.map(one, rows, chunksize=2))
    when, text = world.dates[rows], []
    for n in LISTS:
        text.append(f"\n{n} stocks out of 500, {when[0]} to {when[-1]}, {len(rows)} dates, {DRAWS} lists | "
                    "volatility left once the market is out, % | against the same risk in each stock (t) | "
                    "2010-2013 | since 2014 | "
                    "worst 60 days in twenty, %")
        first = np.array([[x.std() for x in f[n, "same risk in each stock"]] for f in found])
        for key in [q for q in found[0] if q[0] == n]:
            v = np.array([[x.std() for x in f[key]] for f in found])
            gap = np.log(v / first).mean(1)
            early = when < np.datetime64("2014-01-01")
            low = np.quantile([x.sum() for f in found for x in f[key]], 0.05)
            t = gap.mean() / (gap.std(ddof=1) + 1e-12) * len(gap) ** 0.5
            text.append(f"{key[1]} | {100 * v.mean() * 252 ** .5:.2f} | "
                        f"{100 * (np.exp(gap.mean()) - 1):+.1f} % ({t:+.1f}) | "
                        f"{100 * gap[early].mean():+.1f} | {100 * gap[~early].mean():+.1f} | {100 * low:.1f}")
    print("\n".join(text))
    with open("docs/gap/outside.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
