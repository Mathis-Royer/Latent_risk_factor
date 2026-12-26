"""Does a combination of known risks (small + bank + agitated) carry a movement of its own?

    python docs/latent/combinations.py

America, up to 2,000 stocks with a known industry, every year from 2005 to 2025. Groups: 11 sectors, 3 sizes (dollars
traded), 3
levels of volatility. Each stock is cleaned, on each day, of the market, its sector, its size and its volatility
(regression on
all of them at once). Then each crossing of two or three with ten stocks or more: do its members still move together?
Compared with
2,000 groups of as many stocks drawn at random: a crossing has its own movement when its mean link exceeds 99 % of
them, two years in a row.
Second part: how small a group can be seen at all, by theory: size x link must exceed sqrt(stocks / days).
"""

import os
import sys

import duckdb
import numpy as np

sys.path.insert(0, os.getcwd())

from docs.latent.common import Stocks  # noqa: E402


def links(m: Stocks, k: int, s: np.ndarray, parts: np.ndarray) -> np.ndarray:
    """Correlations of a year of returns, cleaned day by day of the membership of the parts."""
    r = m.window(k, k + 252, s)
    r = r / (r.std(0) + 1e-4)
    r = r - r @ parts @ np.linalg.pinv(parts.T @ parts) @ parts.T
    r = (r - r.mean(0)) / (r.std(0) + 1e-9)
    return r.T @ r / len(r)


def main() -> None:
    """Print how many crossings have a movement of their own."""
    m, g = Stocks(), np.random.default_rng(0)
    with duckdb.connect("data/world.duckdb", read_only=True) as db:
        sector = dict(db.sql("""select symbol, sector from asset
                                where family = 'america' and sector is not null""").fetchall())
    names = sorted(set(sector.values()))
    rows, force = [], {"two": [], "three": []}
    for y in range(2005, 2025):
        k = m.row(f"{y}-01-01")
        s = m.held(k, 2500)
        s = s[[str(t) in sector for t in m.ticker[s]] & (np.isfinite(m.ret[k:k + 504][:, s]).mean(0) > 0.95)][:2000]
        where = np.array([names.index(sector[str(t)]) for t in m.ticker[s]])
        size = np.arange(len(s)) * 3 // len(s)  # the list goes from the most to the least traded
        vol = m.window(k - 252, k, s).std(0).argsort().argsort() * 3 // len(s)
        parts = np.hstack([np.eye(len(names))[where], np.eye(3)[size], np.eye(3)[vol]])
        now, then = links(m, k, s, parts), links(m, k + 252, s, parts)
        cell = {"two": [where * 3 + size, 100 + where * 3 + vol, 200 + size * 3 + vol],
                "three": [where * 9 + size * 3 + vol]}
        for kind, codes in cell.items():
            real = total = 0
            for code in codes:
                for c in np.unique(code):
                    who = np.flatnonzero(code == c)
                    if len(who) < 10:
                        continue
                    up, total = np.triu_indices(len(who), 1), total + 1
                    luck = np.array([(q := g.choice(len(s), len(who), False), now[np.ix_(q, q)][up].mean(),
                                      then[np.ix_(q, q)][up].mean())[1:] for _ in range(100)])
                    a, b = now[np.ix_(who, who)][up].mean(), then[np.ix_(who, who)][up].mean()
                    limit = luck.mean(0) + 2.33 * luck.std(0)
                    if a > limit[0] and b > limit[1]:
                        real += 1
                        force[kind].append(b)
            rows.append((y, kind, real, total))
    print("crossing | groups a year | with a movement of their own, two years in a row | share | mean link inside them")
    key = []
    for kind in ("two", "three"):
        n, t = (np.mean([r[j] for r in rows if r[1] == kind]) for j in (2, 3))
        print(f"{kind} | {t:.0f} | {n:.0f} | {n / t:.0%} | {np.mean(force[kind]):.3f}")
        key.append(f"crossings of {kind}: {n:.0f} of {t:.0f} have their own movement, link {np.mean(force[kind]):.3f}")
    print("\nsmallest group visible by PCA, by theory (size), for a link of 0.02 | 0.05 | 0.1 | 0.2")
    for stocks, days in ((500, 504), (3000, 504), (3000, 1260), (3000, 7560), (10000, 7560)):
        print(f"{stocks} stocks, {days / 252:.0f} years | " + " | ".join(
            f"{(stocks / days) ** 0.5 / c:.0f}" for c in (0.02, 0.05, 0.1, 0.2)))
    print("KEY " + "; ".join(key))


if __name__ == "__main__":
    main()
