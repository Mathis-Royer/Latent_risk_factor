"""Two measures on simple models, nothing trained. Past 504 days against the next 252 days, 900 stocks, 2003-2025.

A. Number of risks kept by PCA: are more industries found when the forecast of links is better?
B. Days per return: which time scale announces the links of the next year best?

    python docs/latent/links.py
"""

import zipfile

import numpy as np

PAST, NEXT = 504, 252


def industries(dates: np.ndarray) -> np.ndarray:
    """Daily returns of the 49 American industries of K. French, on the given days."""
    with zipfile.ZipFile("data/external/french/49_Industry_Portfolios_daily.zip") as z:
        lines = z.read(z.namelist()[0]).decode("latin1").splitlines()
    out, last = np.full((len(dates), 49), np.nan), "0"
    for cells in ([x.strip() for x in line.split(",")] for line in lines):
        if len(cells[0]) == 8 and cells[0].isdigit():
            if cells[0] < last:
                break  # a second table, with equal weights, follows
            last = cells[0]
            day = np.datetime64(f"{last[:4]}-{last[4:6]}-{last[6:]}")
            i = int(np.searchsorted(dates, day))
            if i < len(dates) and dates[i] == day:
                out[i] = np.array(cells[1:], float) / 100
    return out


def without_market(x: np.ndarray, market: np.ndarray) -> np.ndarray:
    """What remains of x once the market is removed, with the link of the past days only."""
    base = np.hstack([np.ones((len(x), 1)), market])
    return x - base @ np.linalg.lstsq(base[:PAST], x[:PAST], rcond=None)[0]


def summed(x: np.ndarray, days: int) -> np.ndarray:
    """Log returns over blocks of `days` days."""
    n = len(x) // days * days
    return np.log1p(x[-n:]).reshape(-1, days, x.shape[1]).sum(1)


def main() -> None:
    """Print both tables."""
    with np.load("data/panels/market.npz") as z:
        dates, ret, universe, reb = (z[k] for k in ("dates", "ret", "universe", "reb"))
    named, rng, a, b = industries(dates), np.random.default_rng(0), {}, {}
    for y in range(2003, 2026, 2):
        k = int(np.searchsorted(dates, np.datetime64(f"{y}-01-01")))
        s = universe[np.searchsorted(reb, k)]
        s = s[s >= 0][:1500]
        s = s[np.isfinite(ret[k:k + NEXT][:, s]).mean(0) > 0.95]
        s = rng.choice(s, min(900, len(s)), False)
        r = np.clip(np.nan_to_num(ret[k - PAST:k + NEXT][:, s]), -0.3, 0.3)
        market, off = r.mean(1, keepdims=True), ~np.eye(len(s), dtype=bool)
        x, own = (without_market(v, market) for v in (np.nan_to_num(named[k - PAST:k + NEXT]), r))
        own /= own[:PAST].std(0) * PAST ** 0.5
        truth = np.corrcoef(own[PAST:].T)[off]
        size, axes = np.linalg.eigh(own[:PAST].T @ own[:PAST])
        for n in (3, 5, 10, 20, 40, 64, 100, 150, 250):
            v = axes[:, -n:]
            f = own @ v
            left = x[PAST:] - f[PAST:] @ np.linalg.lstsq(f[:PAST], x[:PAST], rcond=None)[0]
            found = 1 - (left ** 2).sum(0) / (x[PAST:] ** 2).sum(0)
            guess = ((v * size[-n:]) @ v.T)[off]
            a.setdefault(n, []).append((100 * found.mean(), (found > 0.5).sum(),
                                        100 * (1 - ((truth - guess) ** 2).sum() / (truth ** 2).sum())))
        truth = np.corrcoef(summed(r[PAST:], 5).T)[off]
        for days in (1, 2, 3, 5, 10, 21):
            b.setdefault(days, []).append(np.corrcoef(np.corrcoef(summed(r[:PAST], days).T)[off], truth)[0, 1])
    print("risks kept | moves of industries found % | industries above half | links of next year explained %")
    for n, rows in a.items():
        print(n, "| %.0f | %.0f | %.1f" % tuple(np.mean(rows, 0)))
    print("days per return | past links against next links (weekly returns) | years better than daily, of 12")
    for days, rows in b.items():
        print(days, f"| {np.mean(rows):.3f} | {(np.array(rows) > np.array(b[1])).sum()}")
    print("KEY past links against next year's: " + ", ".join(f"{d} d {np.mean(v):.3f}" for d, v in b.items()))


if __name__ == "__main__":
    main()
