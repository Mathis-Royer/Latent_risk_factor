"""Is the map unique? Two draws of the same network, and the map of today against that of a year ago.

    python docs/latent/same.py            # 60 risks, 1,000 most traded American stocks, 2010-2026

Two maps show the same risk if their two columns tell the same daily move (correlation above 0.7, in absolute value) on
126 days that neither has seen, each risk being used once. The second map is drawn 240 days after the first one in the
question of time, on the companies present at both dates.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.gap.common import LINKS  # noqa: E402
from docs.latent.common import Stocks, without_market  # noqa: E402
from docs.latent.identity import corr, exposures  # noqa: E402

RISKS, NEXT, LATER, ALIKE = 60, 126, 8, 0.7
DRAWS = ("attentionlong", "attentionlong_s1", "attentionlong_s2")
KINDS = [m for m in ("linear", "attention", *DRAWS, "attentionlong_mean", "risks250long", "risks64linkslong")
         if os.path.exists(f"{LINKS}/{m}")]


def moves(name: str, k: int, end: int, s: np.ndarray, m: Stocks) -> np.ndarray:
    """Daily moves, over the 126 days before `end`, of the risks of the map drawn at row k, read on stocks s."""
    held = m.held(k, 1000)
    if name == "pca":
        C = np.corrcoef(m.window(max(0, k - 1260), k, held).T + 1e-6 * np.random.default_rng(k).normal(
            size=(len(held), k - max(0, k - 1260))))
    else:
        C = np.load(f"{LINKS}/{name}/{k}.npy").astype(np.float64)
    b = exposures(C, RISKS, True)[[list(held).index(i) for i in s]]
    z = without_market(m.window(end - NEXT - 504, end, s), 504)[-NEXT:]
    return z @ np.linalg.solve(b.T @ b + 0.05 * (b ** 2).sum() / RISKS * np.eye(RISKS), b.T).T


def shared(a: np.ndarray, b: np.ndarray) -> int:
    """Number of risks present in both, each used once."""
    near = np.abs(corr(a, b))
    return int((near[linear_sum_assignment(-near)] > ALIKE).sum())


def one(job: tuple[int, int]) -> dict[str, int]:
    """Shared risks at one date."""
    k, after = job
    m = one.data = getattr(one, "data", None) or Stocks()  # type: ignore[attr-defined]
    s, out = m.held(k, 1000), {}
    draw = {n: moves(n, k, k + NEXT, s, m) for n in DRAWS}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        out[f"draws {i} and {j}"] = shared(draw[DRAWS[i]], draw[DRAWS[j]])
    out["long network and pca"] = shared(draw[DRAWS[0]], moves("pca", k, k + NEXT, s, m))
    both = np.intersect1d(s, m.held(after, 1000))
    for n in ("pca", *KINDS):
        out[f"a year later, {n}"] = shared(*(moves(n, q, after + NEXT, both, m) for q in (k, after)))
    return out


def main() -> None:
    """Averages over the dates."""
    m = Stocks()
    rows = sorted(int(f[:-4]) for f in os.listdir(f"{LINKS}/attentionlong"))
    jobs = [(k, rows[i + LATER]) for i, k in enumerate(rows[:-LATER]) if rows[i + LATER] + NEXT < len(m.dates)][::5]
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(one, jobs))
    print(f"{len(jobs)} dates, {m.dates[jobs[0][0]]} to {m.dates[jobs[-1][0]]}; second map "
          f"{np.mean([b - a for a, b in jobs]):.0f} days later")
    mean = {q: np.mean([f[q] for f in found]) for q in found[0]}
    for q, v in mean.items():
        print(f"{q} | {v:.1f} of {RISKS}")
    two = np.mean([v for q, v in mean.items() if q.startswith("draws")])
    print(f"KEY Of 60 risks, {two:.0f} are the same in two draws of the long network, "
          f"{mean['long network and pca']:.0f} in it and in PCA; the same a year later: "
          + ", ".join(f"{q.split(', ')[1]} {v:.0f}" for q, v in mean.items() if q.startswith("a year")))


if __name__ == "__main__":
    main()
