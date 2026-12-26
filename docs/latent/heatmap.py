"""The map of exposures: every stock, every risk, with an intensity. How many risks per stock, how many have a name?

    python docs/latent/heatmap.py

Two years of daily returns of 1,500 stocks, market removed, every year from 2005 to 2025. PCA finds 30 common movements;
they are turned (varimax) so that each concerns as few stocks as possible. No label is used to find them. Afterwards
each movement is compared, over the following year, with what is known: 49 industries, 25 groups by size and momentum,
100 by size and value. A risk has a known name when these explain more than half of its moves, and it is real when the
stocks exposed to it still move together the following year, 5 spreads above what chance gives.
"""

import os
import sys

import duckdb
import numpy as np

sys.path.insert(0, os.getcwd())

PAST, NEXT, RISKS = 504, 252, 30
SHOWN = ("JPM", "XOM", "AAPL", "PFE", "NEM", "DAL", "KO", "NVDA", "DHI", "NEE")


def turn(v: np.ndarray, rounds: int = 60) -> np.ndarray:
    """Varimax rotation: the same space, axes that touch few stocks."""
    q = np.eye(v.shape[1])
    for _ in range(rounds):
        x = v @ q
        a, _, b = np.linalg.svd(v.T @ (x ** 3 - x * (x ** 2).mean(0)))
        q = a @ b
    return q


def main() -> None:
    """Print the counts by year, then the map of ten known companies today."""
    with np.load("data/panels/market.npz") as z:
        dates, ret, universe, reb, ticker = (z[k] for k in ("dates", "ret", "universe", "reb", "ticker"))
    with duckdb.connect("data/world.duckdb", read_only=True) as db:
        known = db.sql("""pivot (select date, family || ' ' || name as what, ret from basket where family <> 'factor'
                          and date >= '2002-01-01') on what using first(ret) order by date""").df()
        names = dict(db.sql("select symbol, name from asset").fetchall())
    sector = [c for c in known if c.startswith("industry ")]
    known = known[["date", *sector, *(c for c in known if c != "date" and c not in sector)]]
    rows, out, share = [], None, []
    draw = np.random.default_rng(0)
    for y in range(2005, 2026):
        k = int(np.searchsorted(dates, np.datetime64(f"{y}-01-01")))
        s = universe[np.searchsorted(reb, k, side="right") - 1]
        s = s[s >= 0][:1500]
        r = np.clip(np.nan_to_num(ret[k - PAST:k + NEXT][:, s]), -0.3, 0.3)
        base = np.hstack([np.ones((len(r), 1)), r.mean(1, keepdims=True)])
        own = r - base @ np.linalg.lstsq(base[:PAST], r[:PAST], rcond=None)[0]
        z = own / (own[:PAST].std(0) + 1e-4)
        size, axes = np.linalg.eigh(z[:PAST].T @ z[:PAST] / PAST)
        v = axes[:, -RISKS:] * np.maximum(size[-RISKS:] - 1, 0) ** 0.5
        q = turn(v)
        exposure = v @ q  # links between each stock and each risk
        way = np.linalg.solve(exposure.T @ exposure, exposure.T)
        move = z @ way.T
        d = known.set_index("date").reindex(dates[k - PAST:k + NEXT]).ffill().fillna(0)
        # The 49 industries and the ten main movements of the other groups; the share explained is corrected for luck.
        x = d.to_numpy()
        x, other = x[:, :49], x[:, 49:] - x[:, :49].mean(1, keepdims=True)
        main_ = other @ np.linalg.svd(other[:PAST], full_matrices=False)[2][:10].T
        x = np.hstack([np.ones((len(x), 1)), x, main_])[PAST:]
        after = move[PAST:]
        left = after - x @ np.linalg.lstsq(x, after, rcond=None)[0]
        named = 1 - (left ** 2).sum(0) / ((after - after.mean(0)) ** 2).sum(0) * (NEXT - 1) / (NEXT - x.shape[1])
        share.append(named)
        links = np.corrcoef(z[PAST:].T)
        # Chance: the mean link inside 500 groups of 20 stocks drawn at random.
        luck = [links[np.ix_(p, p)][np.triu_indices(20, 1)].mean()
                for p in (draw.choice(len(links), 20, replace=False) for _ in range(500))]
        real = []
        for j in range(RISKS):
            top = np.argsort(-np.abs(exposure[:, j]))[:20]
            sign = np.sign(exposure[top, j])
            block = (links[np.ix_(top, top)] * np.outer(sign, sign))[np.triu_indices(20, 1)]
            real.append((block.mean() - np.mean(luck)) / np.std(luck) > 5)
        real = np.array(real)
        many = (np.abs(exposure) > 0.15).sum(1)
        rows.append((y, np.median(many), (many >= 2).mean() * 100, real.sum(), (real & (named > 0.5)).sum(),
                     (real & (named <= 0.5)).sum()))
        out = exposure, s, move, d[sector], named, real
    print("year | risks per stock (median) | stocks with two or more % | real risks | with a known name | without")
    for row in rows:
        print("%d | %.0f | %.0f | %d | %d | %d" % row)
    print("mean | %.1f | %.0f | %.0f | %.1f | %.1f" % tuple(np.mean(rows, 0)[1:]))
    x = np.concatenate(share)
    print("share of a risk explained by known groups:", " | ".join(
        f"above {t:.0%}: {(x > t).mean():.0%} of the risks" for t in (0.3, 0.5, 0.7)))
    m = np.mean(rows, 0)
    print(f"KEY {m[3]:.0f} real risks a year, {m[4]:.0f} near a known group, {m[5]:.0f} without a name; "
          f"{m[2]:.0f} % of the stocks carry two or more")
    exposure, s, move, d, named, real = out
    c = np.corrcoef(np.hstack([move, d.to_numpy() - d.to_numpy().mean(1, keepdims=True)]).T)[:RISKS, RISKS:]
    best = np.abs(c).argmax(1)
    who = [int(np.flatnonzero(ticker[s] == t)[0]) for t in SHOWN if t in ticker[s]]
    keep = np.argsort(-np.abs(exposure[who]).max(0))[:9]
    print("\n2025: exposure of ten companies to nine risks, and the industry nearest to each risk")
    print("company | " + " | ".join(f"{d.columns[best[j]][9:]} {abs(c[j, best[j]]):.0%}" for j in keep))
    for i in who:
        print(ticker[s][i], names.get(str(ticker[s][i]), ""), "|", " | ".join(
            f"{exposure[i, j] * np.sign(c[j, best[j]]):+.2f}" for j in keep))


if __name__ == "__main__":
    main()
