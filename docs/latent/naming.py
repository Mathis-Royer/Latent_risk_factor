"""Is a known group one of the risks found, or a combination of several? And does that change when more risks are found?

    python docs/latent/naming.py

America, 1,000 stocks, every year from 2005 to 2025, two years of past, market removed. PCA gives n risks, turned so
that
each touches few stocks. The moves of the 49 industries (their own market removed) are then explained by the nearest
risk
alone, by the five nearest, by all of them. Weights learned on the past, share explained measured on the next year. In
the other
direction: each risk explained by the nearest industry alone, then by all the industries.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.latent.common import Stocks, baskets, risks, without_market  # noqa: E402

PAST, NEXT, COUNTS = 504, 252, (10, 30, 64, 150)


def explained(y: np.ndarray, x: np.ndarray, most: int) -> np.ndarray:
    """Share of each column of y explained next year by the `most` columns of x nearest to it in the past."""
    near = np.argsort(-np.abs(np.corrcoef(y[:PAST].T, x[:PAST].T)[:y.shape[1], y.shape[1]:]), 1)[:, :most]
    out = []
    for j in range(y.shape[1]):
        a = x[:, near[j]]
        ridge = 1e-2 * PAST * a[:PAST].var() * np.eye(a.shape[1])
        guess = a[PAST:] @ np.linalg.solve(a[:PAST].T @ a[:PAST] + ridge, a[:PAST].T @ y[:PAST, j])
        out.append(1 - ((y[PAST:, j] - guess) ** 2).mean() / (y[PAST:, j] ** 2).mean())
    return np.array(out)


def main() -> None:
    """Print the two directions, by number of risks."""
    m = Stocks()
    days, _, group = baskets(("industry",), "2002-01-01")
    rows: dict[int, list] = {n: [] for n in COUNTS}
    for y in range(2005, 2026):
        k = m.row(f"{y}-01-01")
        z = without_market(m.window(k - PAST, k + NEXT, m.held(k, 1000)), PAST)
        at = np.searchsorted(days, m.dates[k - PAST:k + NEXT]).clip(max=len(days) - 1)
        g = without_market(np.nan_to_num(group[at]), PAST)
        for n in COUNTS:
            b = risks(z[:PAST], n)
            move = z @ np.linalg.solve(b.T @ b + 1e-6 * np.eye(n), b.T).T
            move /= move[:PAST].std(0)
            one, five, whole = (explained(g, move, k_) for k_ in (1, 5, n))
            back, back_all = explained(move, g, 1), explained(move, g, 49)
            rows[n].append([*(100 * np.median(v) for v in (one, five, whole)),
                            *(100 * (v > 0.5).mean() for v in (one, whole)),
                            100 * (back > 0.5).mean(), 100 * (back_all > 0.5).mean()])
    print("risks | an industry explained by the nearest risk % (median) | five | all | industries above half: nearest "
          "| all | risks above half: one industry | all industries")
    mean = {n: np.mean(v, 0) for n, v in rows.items()}
    for n, v in mean.items():
        print(n, "|", " | ".join(f"{x:.0f}" for x in v))
    print("KEY industries more than half explained by one risk, then by all together: " + "; ".join(
        f"{n} risks {v[3]:.0f} then {v[4]:.0f} %" for n, v in mean.items()) + "; risks near one industry: " + ", ".join(
        f"{v[5]:.0f}" for v in mean.values()) + " %")


if __name__ == "__main__":
    main()
