"""Why did the forecast get worse when PCA kept more risks? Nothing is trained by gradient.

    python docs/latent/how_many.py

Past 504 days against the next 252 days, 900 stocks, market removed, every year from 2003 to 2025. A risk of PCA is a
direction and a size. Three ways to choose the size, for the same directions:
raw       the size measured in the past (what docs/latent/links.py does)
learned   that size times a factor for its rank, learned on the earlier years only (their next year was known by then)
known     the size it will really have next year: what the directions are worth, whatever the size
"""

import numpy as np

PAST, NEXT, STOCKS = 504, 252, 900
KEPT = (3, 5, 10, 20, 40, 64, 100, 150, 250, 400)


def main() -> None:
    """Print the share of next year's links explained, by number of risks, then the fate of the risks by rank."""
    with np.load("data/panels/market.npz") as z:
        dates, ret, universe, reb = (z[k] for k in ("dates", "ret", "universe", "reb"))
    rng, years = np.random.default_rng(0), []
    for y in range(2003, 2026):
        k = int(np.searchsorted(dates, np.datetime64(f"{y}-01-01")))
        s = universe[np.searchsorted(reb, k)]
        s = s[s >= 0][:1500]
        s = s[np.isfinite(ret[k:k + NEXT][:, s]).mean(0) > 0.95]
        s = rng.choice(s, min(STOCKS, len(s)), False)
        r = np.clip(np.nan_to_num(ret[k - PAST:k + NEXT][:, s]), -0.3, 0.3)
        base = np.hstack([np.ones((len(r), 1)), r.mean(1, keepdims=True)])
        own = r - base @ np.linalg.lstsq(base[:PAST], r[:PAST], rcond=None)[0]
        past, then = (x - x.mean(0) for x in (own[:PAST], own[PAST:]))
        past, then = (x / (x ** 2).sum(0) ** 0.5 for x in (past, then))
        size, axes = np.linalg.eigh(past.T @ past)
        size, axes = size[::-1][:max(KEPT)], axes[:, ::-1][:, :max(KEPT)]
        years.append((size, ((then @ axes) ** 2).sum(0), axes, then.T @ then))
    table = {way: {n: [] for n in KEPT} for way in ("raw", "learned", "known")}
    for i in range(5, len(years)):
        size, real, axes, truth = years[i]
        off = ~np.eye(len(axes), dtype=bool)
        earlier = [(b - 1) / (a - 1) for a, b, _, _ in years[:i]]  # beyond 1, what a stock alone would give
        factor = np.mean(earlier, 0)
        smooth = np.array([factor[max(0, j - j // 4 - 1):j + j // 4 + 2].mean() for j in range(len(factor))])
        for way, value in (("raw", size), ("learned", smooth.clip(0) * (size - 1)), ("known", real - 1)):
            for n in KEPT:
                guess = (axes[:, :n] * value[:n]) @ axes[:, :n].T
                table[way][n].append(100 * (1 - ((truth - guess)[off] ** 2).sum() / (truth[off] ** 2).sum()))
    print("risks kept | " + " | ".join(table) + "   (% of next year's links explained, 2008-2025)")
    for n in KEPT:
        print(n, "|", " | ".join(f"{np.mean(table[way][n]):.1f}" for way in table))
    noise = [(1 / NEXT) / np.mean(t[~np.eye(len(t), dtype=bool)] ** 2) for *_, t in years[5:]]
    print(f"at most, for a perfect model: {100 - 100 * np.mean(noise):.0f} (the rest is the luck of a year)")
    print("KEY links explained with 10 then 250 risks: " + "; ".join(
        f"{way} {np.mean(table[way][10]):.1f} then {np.mean(table[way][250]):.1f} %" for way in table))
    print("\nrank of the risk | size in the past | size next year | what is left of it")
    ratio = [(a - 1, b - 1) for a, b, _, _ in years]
    for a, b in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 64), (64, 100), (100, 150), (150, 250), (250, 400)):
        p, q = (np.mean([x[j][a:b].mean() for x in ratio]) for j in (0, 1))
        print(f"{a + 1}-{b} | {p:.2f} | {q:.2f} | {q / p:.0%}")


if __name__ == "__main__":
    main()
