"""Are there risks beyond industries, even fine ones?

    python docs/latent/beyond.py            # 1,000 most traded American stocks, 28 dates, 2010-2026
    python docs/latent/beyond.py names      # those of the last date: beyond.md

From each stock we remove, with weights fitted on the past two years: the market, its sector (11), its own fine
industry (about 140; mean of the others, never itself), and the differences between large and small, agitated and
calm, rising and falling, strongly and weakly linked stocks. Then, on what is left:
- the map of PCA drawn on the past of what is left, 30 or 60 risks, turned;
- the maps drawn on whole returns by PCA, the linear model and the networks, 60 risks, followed through what is left.
A risk is seen again if two halves of the companies tell the same daily move over the next 126 days, more than 99 %
of the pairs of different risks and of shifted days. Control: the names of what is left are exchanged in the past.
Industries are those written today by the vendor: a company that changed is misplaced, and most dead ones have none.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import duckdb
import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.gap.common import LINKS  # noqa: E402
from docs.latent.common import Stocks, risks, without_market  # noqa: E402
from docs.latent.identity import beyond_luck, corr, exposures  # noqa: E402

PAST, NEXT = 504, 126
MODELS = [m for m in ("linear", "attention", "attentionlong", "attentionlong_mean") if os.path.exists(f"{LINKS}/{m}")]


def groups(m: Stocks) -> tuple[np.ndarray, np.ndarray]:
    """Sector and fine industry of each column of the market file, "" when unknown."""
    with duckdb.connect("data/world.duckdb", read_only=True) as db:
        t = db.execute("select symbol, sector, industry from asset where kind = 'stock' order by usable, last").df()
    t = t.drop_duplicates("symbol", keep="last").set_index("symbol").fillna("")
    look = {k: (a, b) for k, a, b in zip(t.index, t.sector, t.industry)}
    both = [look.get(x, ("", "")) for x in m.ticker]
    return np.array([a for a, _ in both]), np.array([b for _, b in both])


def left(raw: np.ndarray, sector: np.ndarray, fine: np.ndarray) -> np.ndarray:
    """What the market, the sector, the fine industry and four styles do not explain, in units of its volatility."""
    past = raw[:PAST]
    vol, market = past.std(0) + 1e-4, raw.mean(1)
    beta = (market[:PAST] - market[:PAST].mean()) @ past
    ranks = [-np.arange(raw.shape[1]), vol, past[-252:-21].sum(0), beta]
    styles = [raw[:, v >= np.quantile(v, 0.8)].mean(1) - raw[:, v <= np.quantile(v, 0.2)].mean(1) for v in ranks]
    out, every = np.empty(raw.shape), np.column_stack([np.ones(len(raw)), market, *styles])
    for i in range(raw.shape[1]):
        x = [every]
        for label in (sector, fine):
            who = np.flatnonzero((label == label[i]) & (label != ""))
            if len(who) > 2:
                x.append((raw[:, who].sum(1) - raw[:, i])[:, None] / (len(who) - 1))
        x = np.hstack(x)
        out[:, i] = raw[:, i] - x @ np.linalg.lstsq(x[:PAST], past[:, i], rcond=None)[0]
    return out / (out[:PAST].std(0) + 1e-4)


def one(k: int) -> list[tuple]:
    """Counts at one date."""
    m = one.data = getattr(one, "data", None) or (Stocks(),)  # type: ignore[attr-defined]
    if len(m) == 1:
        m = one.data = (*m, *groups(m[0]))  # type: ignore[attr-defined]
    stocks, sector, fine = m
    s, g, out = stocks.held(k, 1000), np.random.default_rng(k), []
    raw = stocks.window(k - PAST, k + NEXT, s)
    rest, whole = left(raw, sector[s], fine[s]), without_market(raw, PAST)
    mixed = np.column_stack([np.append(np.roll(rest[:PAST, i], g.integers(60, 440)), rest[PAST:, i])
                             for i in range(len(s))])
    maps = {("all the moves, market removed", n): (whole, risks(whole[:PAST], n)) for n in (30, 60)}
    maps |= {("industries and styles removed", n): (rest, risks(rest[:PAST], n)) for n in (30, 60)}
    maps |= {("control: days of the past shifted", n): (rest, risks(mixed[:PAST], n)) for n in (30, 60)}
    maps["map of pca on whole returns, then industries and styles removed", 60] = rest, maps[list(maps)[1]][1]
    for model in MODELS:
        C = np.load(f"{LINKS}/{model}/{k}.npy").astype(np.float64)
        maps[f"map of {model}, then industries and styles removed", 60] = rest, exposures(C, 60, True)
    cut = g.permutation(len(s))
    for (name, n), (z, b) in maps.items():
        a, c = (z[:, h] @ np.linalg.solve(b[h].T @ b[h] + 0.05 * (b ** 2).sum() / n / 2 * np.eye(n), b[h].T).T
                for h in (cut[:len(s) // 2], cut[len(s) // 2:]))
        link = np.diag(corr(a[PAST:], c[PAST:]))
        top = np.argsort(-np.abs(b), 0)[:15]
        spread = np.mean([len(set(fine[s[t]])) for t in top.T])
        real = link > beyond_luck(a[PAST:], c[PAST:], np.arange(n))
        size = ((z[PAST:] @ np.linalg.qr(b[:, real])[0]) ** 2).sum() / (z[PAST:] ** 2).sum() if real.any() else 0
        out.append((name, n, real.sum(), link.mean(), 100 * size, 100 * real.sum() / len(s), spread,
                    100 * (z[PAST:].var(0) / whole[PAST:].var(0)).mean()))
    return out


def names() -> None:
    """The risks of the last date that hold beyond industries, with their companies: docs/latent/beyond.md."""
    m = Stocks()
    sector, fine = groups(m)
    k = max(int(f[:-4]) for f in os.listdir(f"{LINKS}/attention") if int(f[:-4]) + NEXT <= len(m.dates))
    s, g = m.held(k, 1000), np.random.default_rng(0)
    z = left(m.window(k - PAST, k + NEXT, s), sector[s], fine[s])
    with duckdb.connect("data/world.duckdb", read_only=True) as db:
        t = db.execute("select symbol, name from asset where kind = 'stock' order by usable, last").df()
    called = t.drop_duplicates("symbol", keep="last").set_index("symbol").name.to_dict()
    text = [f"# Risks beyond industries, {m.dates[k]}", "",
            "Written by `docs/latent/beyond.py names`. From each stock, its market, sector, fine industry and four "
            f"styles are removed; 60 risks are drawn on what is left of the {len(s)} most traded American stocks. Only "
            f"those seen again between halves of the companies over the {NEXT} following days are listed (mean of ten "
            "cuts, more than 99 % of the pairs of different risks). Industries: those of the vendor today.", "",
            "| | Seen again | Stocks that move one way | The other way | Fine industries of the first ten |",
            "|---|---|---|---|---|"]
    b, link = risks(z[:PAST], 60), np.zeros((60, 60))
    b *= np.sign((b ** 3).sum(0))
    for _ in range(10):
        cut = g.permutation(len(s))
        a, c = (z[:, h] @ np.linalg.solve(b[h].T @ b[h] + 0.05 * (b ** 2).sum() / 120 * np.eye(60), b[h].T).T
                for h in (cut[:len(s) // 2], cut[len(s) // 2:]))
        link += corr(a[PAST:], c[PAST:]) / 10
    real, floor = np.diag(link), np.quantile(np.abs(link[~np.eye(60, dtype=bool)]), 0.99)
    for i, r in enumerate(np.argsort(-real)[:(real > floor).sum()]):
        up, down = np.argsort(-b[:, r])[:8], [q for q in np.argsort(b[:, r])[:4] if -b[q, r] > 0.4 * b[:, r].max()]
        kinds = list(dict.fromkeys(x for x in fine[s[np.argsort(-b[:, r])[:10]]] if x))
        text.append(f"| {i + 1} | {real[r]:.2f} | "
                    + " | ".join(", ".join(str(called.get(m.ticker[s[q]], m.ticker[s[q]])).replace("|", "") for q in w)
                                 for w in (up, down)) + f" | {', '.join(kinds)} |")
    print("\n".join(text))
    with open("docs/latent/beyond.md", "w") as f:
        f.write("\n".join(text) + "\n")


def main() -> None:
    """Average over the dates."""
    if sys.argv[1:] == ["names"]:
        return names()
    m = Stocks()
    rows = sorted(int(f[:-4]) for f in os.listdir(f"{LINKS}/attention"))
    rows = [k for k in rows if m.dates[k] >= np.datetime64("2010-01-01") and k + NEXT < len(m.dates)][::5]
    with ProcessPoolExecutor(4) as pool:
        found = [x for part in pool.map(one, rows) for x in part]
    print(f"{len(rows)} dates, {m.dates[rows[0]]} to {m.dates[rows[-1]]}")
    print("moves | risks drawn | seen again | mean link later | share of the next moves held by them, % | luck, % | "
          "fine industries among the 15 first stocks")
    table = {}
    for q in dict.fromkeys(x[:2] for x in found):
        v = table[q] = np.mean([x[2:] for x in found if x[:2] == q], 0)
        print(f"{q[0]} | {q[1]} | {v[0]:.1f} | {v[1]:.2f} | {v[2]:.1f} | {v[3]:.1f} | {v[4]:.1f}")
    a, b, c = (table[n, 60] for n in ("all the moves, market removed", "industries and styles removed",
                                      "control: days of the past shifted"))
    d = table[f"map of {MODELS[-1]}, then industries and styles removed", 60]
    print(f"KEY Once market, sector, fine industry and styles are removed, {b[0]:.0f} of 60 risks are still seen again "
          f"(control {c[0]:.0f}; {a[0]:.0f} before removal; {d[0]:.0f} for the map of {MODELS[-1]}) and hold "
          f"{b[2]:.1f} % of what is left (luck {b[3]:.1f} %); 2010-2026")


if __name__ == "__main__":
    main()
