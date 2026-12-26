"""The risks themselves, to be read: which stocks each one holds, its strength, whether it is known, whether it is real.

    python docs/latent/atlas.py linear            # writes docs/latent/atlas.md

From the links kept in results/gap/<model> at the last date that leaves 126 days to check: 60 risks among the 1,000
most traded American stocks, market removed, turned so that each touches few stocks. For each one:
- strength: share of the movements without the market that it holds, over the past year;
- seen again: the stocks are cut in two at random, ten times; each half gives its own daily move of the risk. Mean
  correlation of the two over the NEXT 126 days. It must exceed 99 % of what two DIFFERENT risks give between the
  halves on the same days: one wide movement must not confirm everything;
- known: share of its past moves explained by 49 industries, market, size, value, momentum;
- beyond the known: the same correlation once these groups are removed.
"""

import os
import sys

import duckdb
import numpy as np

sys.path.insert(0, os.getcwd())

from docs.gap.common import LINKS  # noqa: E402
from docs.latent.common import Stocks, baskets, without_market  # noqa: E402
from docs.latent.identity import corr, exposures  # noqa: E402

PAST, NEXT, RISKS, SPLITS = 504, 126, 60, 10


def moves(z: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Daily move of each risk as told by these stocks, the other risks being held apart."""
    return z @ np.linalg.solve(b.T @ b + 0.05 * np.trace(b.T @ b) / b.shape[1] * np.eye(b.shape[1]), b.T).T


def main() -> None:
    """One model, one date."""
    name, m = sys.argv[1], Stocks()
    k = max(int(f[:-4]) for f in os.listdir(f"{LINKS}/{name}") if int(f[:-4]) + NEXT <= len(m.dates))
    s, g = m.held(k, 1000), np.random.default_rng(0)
    z = without_market(m.window(k - PAST, k + NEXT, s), PAST)
    b = exposures(np.load(f"{LINKS}/{name}/{k}.npy").astype(np.float64), RISKS, True)
    b *= np.sign((b ** 3).sum(0))
    days, _, group = baskets(("industry", "factor"), "2020-01-01")
    raw = m.window(k - PAST, k + NEXT, s)
    at = np.searchsorted(days, m.dates[k - PAST:k + NEXT])
    ok = at < len(days)
    x = np.column_stack([np.ones(len(z)), raw.mean(1), np.nan_to_num(group[at.clip(max=len(days) - 1)])])

    def clean(v: np.ndarray) -> np.ndarray:
        return v - x @ np.linalg.lstsq(x[:PAST], v[:PAST], rcond=None)[0]
    whole = moves(z, b)
    again, beyond = np.zeros((RISKS, RISKS)), np.zeros((RISKS, RISKS))
    for _ in range(SPLITS):
        cut = g.permutation(len(s))
        one, two = (moves(z[:, h], b[h]) for h in (cut[:len(s) // 2], cut[len(s) // 2:]))
        again += corr(one[PAST:], two[PAST:]) / SPLITS
        later = np.arange(PAST, len(z))[ok[PAST:]]
        beyond += corr(clean(one)[later], clean(two)[later]) / SPLITS
    apart = ~np.eye(RISKS, dtype=bool)
    chance, chance2 = (np.quantile(np.abs(v[apart]), 0.99) for v in (again, beyond))
    again, beyond = np.diag(again), np.diag(beyond)
    known = 1 - clean(whole)[:PAST].var(0) / whole[:PAST].var(0) * PAST / (PAST - x.shape[1])
    year = z[PAST - 252:PAST]
    strength = 100 * (whole[PAST - 252:PAST].var(0) * (b ** 2).sum(0)) / (year ** 2).sum(1).mean()
    with duckdb.connect("data/world.duckdb", read_only=True) as db:
        t = db.execute("select symbol, name, sector, industry from asset where kind = 'stock' "
                       "order by usable, last").df().drop_duplicates("symbol", keep="last").set_index("symbol")
    names = {q: (str(t.name[q]) if q in t.index else q, str(t.industry[q]) if q in t.index else "") for q in m.ticker[s]}
    text = [f"# Risks found in American stocks on {m.dates[k]}", "",
            f"Written by `docs/latent/atlas.py {name}`: {RISKS} risks among the {len(s)} most traded stocks, links "
            f"of the model `{name}`, market removed. Checked on the {NEXT} following days (to "
            f"{m.dates[k + NEXT - 1]}), which the map has not seen, by comparing two random halves of the companies "
            f"({SPLITS} times).", "",
            f"**Seen again** is a correlation: it must exceed {chance:.2f}, what two different risks may give (1 %). "
            "**Known**: share explained by 49 industries, market, size, value, investment, profits and momentum. "
            f"**Beyond the known**: the same correlation once these are removed; it must exceed {chance2:.2f}. A risk "
            "seen again beyond the known is what the project calls latent. The last lines are not confirmed: they are "
            "given so that the list is complete.",
            "", "| | Strength, % | Seen again | Known, % | Beyond the known | Stocks that move one way | "
            "The other way |", "|---|---|---|---|---|---|---|"]
    order = np.lexsort((-beyond, (again <= chance) + 2.0 * (beyond <= chance2)))
    for i, r in enumerate(order):
        up, down = np.argsort(-b[:, r])[:6], np.argsort(b[:, r])[:3]
        down = [q for q in down if -b[q, r] > 0.5 * b[up[0], r]]
        who = [", ".join(names[m.ticker[s[q]]][0].replace("|", "") for q in w) for w in (up, down)]
        text.append(f"| {i + 1} | {strength[r]:.1f} | {again[r]:.2f} | {100 * max(known[r], 0):.0f} | "
                    f"{beyond[r]:.2f} | {who[0]} | {who[1]} |")
    real, new = again > chance, (again > chance) & (beyond > chance2)
    text[4:4] = [f"**{real.sum()} of {RISKS} risks are seen again; {new.sum()} still hold something once the known "
                 f"groups are removed; {(new & (known < 0.5)).sum()} are less than half explained by them.**", ""]
    print("\n".join(text))
    with open("docs/latent/atlas.md", "w") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
