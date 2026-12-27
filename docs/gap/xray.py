"""X-ray of a portfolio: which latent risks does the S&P 500 carry, and which ones does the network remove?

    python docs/gap/xray.py            # index by value and mean network that starts from it, 2010-2026

Links and map: network with 64 risks and weak links (3,000 steps, learned before 2010), 60 risks, turned so that each
touches few stocks. Variance forecast of a portfolio = market + each risk + what is proper to the stocks. Then the check
on the next 60 days: the daily moves of the portfolio beyond the market, told by the five risks announced as the
heaviest, then by all of them; the same with the axes of the map turned at random, and with the names of the stocks
exchanged. The heaviest five always tell more than five at random, by construction: only these controls count.
"""

import os
import sys

import duckdb
import numpy as np

sys.path.insert(0, os.getcwd())

from docs.gap.common import LINKS, World  # noqa: E402
from docs.latent.common import Stocks, without_market  # noqa: E402
from docs.latent.identity import exposures  # noqa: E402

MODEL, RISKS, AFTER = "risks64linkslong", 60, 60


def main() -> None:
    """Shares of variance at each date, names at the last one."""
    world, m, g = World(), Stocks(), np.random.default_rng(0)
    rows = [k for k in world.rows("2010-01-01") if os.path.exists(f"{LINKS}/{MODEL}/{k}.npy")]
    kept: dict[str, list] = {"index": [], "network": []}
    check: dict[str, list] = {"index": [], "network": []}
    last = {}
    for k in rows:
        s = world.stocks(k)
        vol, index = world.move(k, s), world.worth(k, s)
        C = np.load(f"{LINKS}/{MODEL}/{k}.npy").astype(np.float64)
        C += np.diag(1 - np.diag(C))
        beta = C.sum(1) / C.sum() ** 0.5
        own = (1 - beta ** 2).clip(0.05) ** 0.5
        b = exposures(C, RISKS, True)
        b *= np.sign((b ** 3).sum(0))
        net = np.mean([np.load(f"{LINKS}/direct_index_s{d}/{k}.npy") for d in range(3)], 0)
        for name, w in (("index", index), ("network", net)):
            x = w * vol
            total, market = x @ C @ x, (beta @ x) ** 2
            each = ((b * own[:, None]).T @ x) ** 2
            five = np.sort(each)[-5:].sum() / each.sum()
            kept[name].append((100 * market / total, 100 * each.sum() / total, 100 * five,
                               each.sum() ** 2 / (each ** 2).sum(), 1e2 * (252 * total) ** 0.5))
            last[name] = (w, 100 * each / total, b, s)
            if k + AFTER < len(m.dates):
                z = without_market(m.window(k - 504, k + AFTER, s), 504)[-AFTER:]
                move, told = z @ (x * own), []
                turned = np.linalg.qr(g.normal(size=(RISKS, RISKS)))[0]
                for c in (b, b @ turned, b[g.permutation(len(b))]):
                    f = z @ np.linalg.solve(c.T @ c + 0.05 * (c ** 2).sum() / RISKS * np.eye(RISKS), c.T).T
                    heavy = (c * own[:, None]).T @ x
                    part = f * heavy
                    told += [1 - (move - q.sum(1)).var() / move.var()
                             for q in (part[:, np.argsort(-heavy ** 2)[:5]], part)]
                check[name].append(told)
    years = m.dates[rows].astype("datetime64[Y]").astype(int) + 1970
    print("year | portfolio | market, % of variance | latent risks, % | five heaviest, % of latent | risks that weigh "
          "| volatility forecast, %")
    for name, v in kept.items():
        v = np.array(v)
        for y in range(2010, 2027):
            print(f"{y} | {name} | " + " | ".join(f"{q:.1f}" for q in v[years == y].mean(0)))
        print(f"all | {name} | " + " | ".join(f"{q:.1f}" for q in v.mean(0)))
    print("\nmovements beyond the market over the next 60 days, share told by the map, five heaviest | all 60 | "
          "axes turned at random, five | 60 | "
          "names exchanged, five | 60")
    for name, v in check.items():
        print(f"{name} | " + " | ".join(f"{100 * q:.0f} %" for q in np.mean(v, 0)))
    with duckdb.connect("data/world.duckdb", read_only=True) as db:
        t = db.execute("select symbol, name from asset where kind = 'stock' "
                       "order by usable, last").df().drop_duplicates("symbol", keep="last").set_index("symbol")
    w, share, b, s = last["index"]
    other = last["network"][1]
    print(f"\n{m.dates[rows[-1]]}: heaviest latent risks of the index\nshare of variance, index, % | network, % | "
          "stocks that carry it most | weight in the index of its 20 stocks, % | in the network")
    for r in np.argsort(-share)[:12]:
        side = 1 if (w * b[:, r]).sum() > 0 else -1
        top = np.argsort(-side * b[:, r])[:20]
        names = [str(t.name[q]) if q in t.index else q for q in m.ticker[s[top[:6]]]]
        print(f"{share[r]:.1f} | {other[r]:.1f} | {', '.join(names)} | {100 * w[top].sum():.1f} | "
              f"{100 * last['network'][0][top].sum():.1f}")
    a, n = (np.mean([v[3] for v in kept[q]]) for q in ("index", "network"))
    print(f"KEY Latent risks hold {np.mean([v[1] for v in kept['index']]):.0f} % of the variance of the index and "
          f"{np.mean([v[1] for v in kept['network']]):.0f} % of the network; risks that weigh {a:.0f} and {n:.0f}")


if __name__ == "__main__":
    main()
