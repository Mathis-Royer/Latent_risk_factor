"""How much would portfolios of stocks gain if the future were known? The room left for a better risk model.

Every 63 days since 2003, 500 stocks drawn among the 1,500 most traded, bought and held for 63 days, 5 % at most in a
stock, no costs, buy only. The volatilities come from the past year or from the 63 days to come. The links between
stocks (correlations) come from the past 504 days; from the 252 days to come, with the same formula (what a perfect
forecast of lasting links would give); or from the 63 days to come, luck included, which no model can know.

    python docs/latent/upper_bound.py
"""

import sys

import numpy as np

STEP, PAST, STOCKS = 63, 504, 500


def spread(corr: np.ndarray) -> np.ndarray:
    """Shares of risk that make the portfolio as diversified as possible (long only): min x'Cx, sum 1, x >= 0."""
    n = len(corr)
    x = y = np.full(n, 1 / n)
    t, pace = 1.0, 1 / np.linalg.eigvalsh(corr)[-1]
    for _ in range(400):
        v = y - pace * (corr @ y)
        u = np.sort(v)[::-1]
        c = (np.cumsum(u) - 1) / np.arange(1, n + 1)
        new = np.maximum(v - c[np.flatnonzero(u > c)[-1]], 0)
        t, old = (1 + (1 + 4 * t * t) ** 0.5) / 2, t
        x, y = new, new + (old - 1) / t * (new - x)
    return x


def even(corr: np.ndarray) -> np.ndarray:
    """Shares of risk such that every stock brings the same risk to the portfolio (coordinate by coordinate)."""
    n = len(corr)
    x = np.full(n, 1 / n)
    total = corr @ x
    for _ in range(12):
        for i in range(n):
            rest = total[i] - x[i]
            new = (-rest + (rest * rest + 4 / n) ** 0.5) / 2
            total += corr[:, i] * (new - x[i])
            x[i] = new
    return x / x.sum()


def capped(w: np.ndarray, most: float = 0.05) -> np.ndarray:
    """Weights that sum to 1, none above `most`."""
    w = w / w.sum() + 1e-6  # when fewer than 20 stocks are chosen, the rest is spread over all the others
    for _ in range(50):
        w = np.minimum(w, most)
        w[w < most] *= (1 - (w >= most).sum() * most) / w[w < most].sum()
    return w


def links(r: np.ndarray, keep: float) -> np.ndarray:
    """Correlations drawn towards their mean: `keep` is the part kept from the sample."""
    c = np.corrcoef(r.T)
    mean = (c.sum() - len(c)) / len(c) / (len(c) - 1)
    c = keep * c + (1 - keep) * mean
    np.fill_diagonal(c, 1)
    return c


def main(seed: int) -> None:
    """Print one table: rule, what is known of the future, and what the portfolio became."""
    with np.load("data/panels/market.npz") as z:
        dates, ret, reb, universe = (z[k] for k in ("dates", "ret", "reb", "universe"))
    rng, gain, held = np.random.default_rng(seed), {}, {}
    start = int(np.searchsorted(dates, np.datetime64("2003-01-01")))
    for k in range(start, len(dates) - STEP, STEP):
        row = universe[np.searchsorted(reb, k, "right") - 1]
        s = rng.choice(row[row >= 0][:1500], STOCKS, replace=False)
        past, then = (np.nan_to_num(ret[a:b][:, s]) for a, b in ((k - PAST, k), (k, k + STEP)))
        cut = np.clip(past, -0.3, 0.3)
        later = np.nan_to_num(ret[k:k + 252][:, s])
        near, year = (np.clip(x, -0.3, 0.3) + 1e-6 * rng.normal(size=x.shape) for x in (then, later))
        vol = {"past": cut[-252:].std(0), "future": near.std(0)}
        vol = {a: np.maximum(v, 0.3 * np.median(v)) for a, v in vol.items()}  # a stock that stops trading is not safe
        corr = {"past": links(cut + 1e-6 * rng.normal(size=cut.shape), 0.5), "next year": links(year, 0.5),
                "next 63 days": links(near, 0.9)}
        for rule, f in (("equal weights", None), ("same risk from each stock", even), ("most diversified", spread)):
            for v in ("past", "future"):
                for c in corr:
                    if f is None and (v, c) != ("past", "past"):
                        continue
                    w = np.full(STOCKS, 1 / STOCKS) if f is None else capped(f(corr[c]) / vol[v])
                    held.setdefault((rule, v, c), []).append(1 / (w @ w))
                    path = np.cumprod(1 + then, 0) @ w  # bought once, then left alone
                    gain.setdefault((rule, v, c), []).append(path / np.append(1, path[:-1]) - 1)
    print("rule | volatilities | links | return % | volatility % | return/volatility | "
          "largest fall % | 2008 | 2020 | 2022 | stocks that count")
    day = dates[start:start + STEP * len(next(iter(gain.values())))]
    for key, parts in gain.items():
        g = np.concatenate(parts)
        value = np.cumprod(1 + g)
        fall = 1 - value / np.maximum.accumulate(value)
        falls = [100 * fall[(day >= np.datetime64(a)) & (day < np.datetime64(b))].max() for a, b in (
            ("2007-07-01", "2009-12-31"), ("2020-01-01", "2020-12-31"), ("2022-01-01", "2022-12-31"))]
        r, sd = 100 * (value[-1] ** (252 / len(g)) - 1), 100 * g.std() * 252 ** 0.5
        print(" | ".join(key), "| %.1f | %.1f | %.2f | %.0f |" % (r, sd, r / sd, 100 * fall.max()),
              " | ".join(f"{x:.0f}" for x in falls), f"| {np.mean(held[key]):.0f}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
