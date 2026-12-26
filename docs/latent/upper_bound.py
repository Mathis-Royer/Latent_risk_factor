"""How much would a portfolio of stocks gain if the links of the next year were known? The room left for a risk model.

    python docs/latent/upper_bound.py

Every 63 days, stocks are drawn among those that may be held, bought and kept for 63 days, without costs. Their links
(correlations) come from the past 504 days, or from the 252 days to come with the same formula: a perfect forecast of
lasting links, some luck of that year included. Volatilities always come from the past year. Rules:

equal        the same money in each stock: the reference, no model needed
same risk    every stock brings the same risk to the portfolio
diversified  the weights that make the portfolio move least for the volatility of its stocks: it looks for weak links
short        the same aim, selling short allowed (money in stocks minus money sold short = 1)

One thing changes at a time from the base case: America, 500 stocks, 5 % at most in a stock.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

STEP, PAST, NEXT = 63, 504, 252
PERIODS = (("2003", "2010"), ("2010", "2019"), ("2019", "2027"))
FALLS = (("2007-07-01", "2009-12-31"), ("2020-01-01", "2020-12-31"), ("2022-01-01", "2022-12-31"))
BASE = ("market", 500, 0.05)
CASES = {"base": BASE, "200 stocks": ("market", 200, 0.05), "1500 stocks": ("market", 1500, 0.05),
         "no limit per stock": ("market", 500, 1.0), "1 % at most": ("market", 500, 0.01),
         "0.4 % at most": ("market", 500, 0.004), "China, 150 stocks": ("china", 150, 0.05),
         "America, 150 stocks": ("market", 150, 0.05)}


def diversified(corr: np.ndarray, rounds: int = 300) -> np.ndarray:
    """min x'Cx, sum 1, x >= 0, by accelerated projected gradient."""
    n = len(corr)
    x = y = np.full(n, 1 / n, np.float32)
    t, v = 1.0, np.ones(n, np.float32)
    for _ in range(30):
        v = corr @ v
        v /= np.linalg.norm(v)
    pace = 1 / (1.05 * v @ corr @ v)
    for _ in range(rounds):
        g = y - pace * (corr @ y)
        u = np.sort(g)[::-1]
        c = (np.cumsum(u) - 1) / np.arange(1, n + 1)
        new = np.maximum(g - c[np.flatnonzero(u > c)[-1]], 0)
        t, old = (1 + (1 + 4 * t * t) ** 0.5) / 2, t
        x, y = new, new + (old - 1) / t * (new - x)
    return x


def same_risk(corr: np.ndarray) -> np.ndarray:
    """Every stock brings the same risk (coordinate by coordinate)."""
    n = len(corr)
    x = np.full(n, 1 / n)
    total = corr @ x
    for _ in range(8):
        for i in range(n):
            rest = total[i] - x[i]
            new = (-rest + (rest * rest + 4 / n) ** 0.5) / 2
            total += corr[:, i] * (new - x[i])
            x[i] = new
    return x / x.sum()


def capped(w: np.ndarray, most: float) -> np.ndarray:
    """Weights that sum to 1, none above `most`; what is cut goes to the others."""
    w = w / w.sum() + 1e-6
    for _ in range(100):
        w = np.minimum(w / w.sum(), most) if most * len(w) > 1.01 else np.full(len(w), 1 / len(w))
        free = w < most * 0.9999
        w[free] *= (1 - w[~free].sum()) / w[free].sum()
    return w


def links(r: np.ndarray) -> np.ndarray:
    """Correlations, drawn half way towards their mean."""
    c = np.corrcoef(r.T).astype(np.float32)
    mean = (c.sum() - len(c)) / len(c) / (len(c) - 1)
    c = 0.5 * c + 0.5 * mean
    np.fill_diagonal(c, 1)
    return c


def run(job: tuple[str, int]) -> tuple[str, dict]:
    """Daily returns of every rule for one case and one draw."""
    case, seed = job
    name, size, most = CASES[case]
    with np.load(f"data/panels/{name}.npz") as z:
        dates, ret, reb, universe = (z[k] for k in ("dates", "ret", "reb", "universe"))
    rng, gain, held, weight = np.random.default_rng(seed), {}, {}, {}
    first = "2015-01-05" if name == "china" or case == "America, 150 stocks" else "2003-01-02"
    start = int(np.searchsorted(dates, np.datetime64(first)))
    for k in range(start, len(dates) - NEXT, STEP):
        row = universe[np.searchsorted(reb, k, "right") - 1]
        s = row[row >= 0][:3 * size]
        s = rng.choice(s, min(size, len(s)), False)
        past, then = (np.nan_to_num(ret[a:b][:, s]) for a, b in ((k - PAST, k), (k, k + NEXT)))
        noise = 1e-6 * rng.normal(size=(PAST, len(s)))
        vol = np.clip(past, -0.3, 0.3)[-252:].std(0)
        vol = np.maximum(vol, 0.3 * np.median(vol))
        weights = {("equal", "-"): np.full(len(s), 1 / len(s))}
        for known, r in (("past", past), ("next year", then)):
            c = links(np.clip(r, -0.3, 0.3) + noise[:len(r)])
            weights["diversified", known] = capped(diversified(c) / vol, most)
            if case in ("base", "China, 150 stocks", "America, 150 stocks"):
                weights["same risk", known] = capped(same_risk(c.astype(float)) / vol, most)
                free = np.linalg.solve(c.astype(float), np.ones(len(s))) / vol
                weights["short", known] = free / free.sum()
        for key, w in weights.items():
            path = 1 + np.cumprod(1 + then[:STEP], 0) @ w - w.sum()
            gain.setdefault(key, []).append(path / np.append(1, path[:-1]) - 1)
            held.setdefault(key, []).append(1 / (w @ w))
            weight.setdefault(key, []).append(np.abs(w).sum())
    out = {}
    for key, parts in gain.items():
        g = np.concatenate(parts)
        day, value = dates[start:start + len(g)], np.cumprod(1 + g)
        fall = 100 * (1 - value / np.maximum.accumulate(value))

        def inside(a: str, b: str) -> np.ndarray:
            return (day >= np.datetime64(a)) & (day < np.datetime64(b))
        vols = [100 * g[inside(a, b)].std() * 252 ** 0.5 if inside(a, b).sum() > 400 else np.nan for a, b in PERIODS]
        falls = [fall[inside(a, b)].max() if inside(a, b).sum() > 100 else np.nan for a, b in FALLS]
        year = 100 * (value[-1] ** (252 / len(g)) - 1)
        out[key] = [year, 100 * g.std() * 252 ** 0.5, *vols, *falls, np.mean(held[key]), np.mean(weight[key])]
    return case, out


def main(draws: int) -> None:
    """Print one line per case, rule and source of links, averaged over the draws."""
    jobs = [(case, seed) for seed in range(draws) for case in CASES if not (case == "1500 stocks" and seed)]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(run, jobs))
    print("case | rule | links | return % | volatility % | 2003-09 | 2010-18 | 2019-26 | fall 2008 % | 2020 | 2022 | "
          "stocks that count | money in and short")
    vol = {}
    for case in CASES:
        tables = [out for name, out in results if name == case]
        for key in tables[0]:
            x = np.mean([t[key] for t in tables], 0)
            print(f"{case} | {key[0]} | {key[1]} | " + " | ".join(f"{v:.1f}" for v in x), flush=True)
            vol[case, *key] = x[1]
    print("KEY volatility, past links then true ones: " + "; ".join(
        f"{case} {vol[case, 'diversified', 'past']:.1f} then {vol[case, 'diversified', 'next year']:.1f} %"
        for case in CASES))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
