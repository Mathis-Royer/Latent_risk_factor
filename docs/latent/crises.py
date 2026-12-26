"""Weak risks that are always there against strong ones that strike now and then: who sees them, and does memory help?

    python docs/latent/crises.py

1. Real falls. Links (market removed) between the stocks alive through both, during each great fall, against four things
   known the day before: the last two years; a fading memory; the previous falls; the last two years, or the fading
   memory, for 3/4 with the
   previous falls for 1/4. Agreement: correlation between the two lists of links. Control: calm quarters, same formula.
2. Invented markets, 500 stocks, five years. Three kinds of groups of 16 stocks with the SAME average link over the
   five years (0.06): always there; there one day in four; there during one single quarter, three years ago. In the
   last two the
   movement of the group is also three times as large as usual when it strikes. Who finds them?
   average   links of the whole past, main movements only
   fading    the same, a day of a year ago counts half
   library   each quarter apart: keep the movements beyond chance, add them up, never let them fade
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.latent.common import Stocks, without_market  # noqa: E402

FALLS = {"2000-2002": ("2000-09-01", "2002-10-09"), "2008": ("2007-10-09", "2009-03-09"),
         "2011": ("2011-04-29", "2011-10-03"), "2015-2016": ("2015-07-20", "2016-02-11"),
         "end of 2018": ("2018-09-20", "2018-12-24"), "2020": ("2020-02-19", "2020-03-23"),
         "2022": ("2022-01-03", "2022-10-12"), "2025": ("2025-02-19", "2025-04-08")}


def links(z: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """Correlations of the columns."""
    if weight is not None:
        z = z * weight[:, None] ** 0.5
    z = z / ((z ** 2).sum(0) ** 0.5 + 1e-9)
    return z.T @ z


def agree(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation between two lists of links."""
    up = np.triu_indices(len(a), 1)
    return float(np.corrcoef(a[up], b[up])[0, 1])


def compare(m: Stocks, a: int, b: int, before: list[tuple[int, int]]) -> list[float] | None:
    """Agreement with the links of rows a to b, for each kind of memory, on stocks alive since the first fall kept."""
    s = m.held(a, 1000)
    old = [w for w in before if w[1] < a - 60][-3:]
    seen = np.isfinite(m.ret[:, s])
    for c, d in old + [(a - 756, a), (a, b)]:
        s, seen = s[(ok := seen[c:d].mean(0) > 0.9)], seen[:, ok]
    if len(s) < 100 or not old:
        return None
    truth = links(without_market(m.window(a, b, s), b - a))
    recent = links(without_market(m.window(a - 504, a, s), 504))
    long = without_market(m.window(a - 1260, a, s), 1260)
    fading = links(long, 0.5 ** (np.arange(1260)[::-1] / 252))
    past = np.mean([links(without_market(m.window(c, d, s), d - c)) for c, d in old], 0)
    return [len(s), *(agree(x, truth) for x in (recent, fading, past)),
            *(agree(0.75 * x + 0.25 * past, truth) for x in (recent, fading))]


def invented(seed: int) -> dict[str, dict[str, float]]:
    """How far each kind of group stands out for each memory, in spreads of the links between unrelated stocks."""
    g, n, days = np.random.default_rng(seed), 500, 1260
    kinds = {"always there": np.ones(days, bool), "one day in four": g.random(days) < 0.25,
             "one quarter, three years ago": np.isin(np.arange(days), np.arange(days - 819, days - 756))}
    z, groups, order = g.standard_t(5, (days, n)) / (5 / 3) ** 0.5, {}, g.permutation(n)
    for i, (name, on) in enumerate(kinds.items()):
        for copy in range(3):
            who = order[(3 * i + copy) * 16:(3 * i + copy + 1) * 16]
            groups[name, copy] = who
            big = 1 if on.all() else 3  # size of the movement when it strikes
            load = (0.06 / (on.mean() * big ** 2) / (1 - 0.06)) ** 0.5  # same average covariance for the three kinds
            z[:, who] += load * big * (on * g.standard_t(5, days) / (5 / 3) ** 0.5)[:, None]

    def clean(x: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        """Movements beyond chance only (edge of pure noise for this length)."""
        c = links(x, weight)
        real = len(x) if weight is None else weight.sum() ** 2 / (weight ** 2).sum()
        size, axes = np.linalg.eigh(c)
        keep = size > (1 + (n / real) ** 0.5) ** 2 * 1.02
        return (axes[:, keep] * (size[keep] - 1)) @ axes[:, keep].T
    seen = {"average": clean(z), "fading": clean(z, 0.5 ** (np.arange(days)[::-1] / 252)),
            "library": sum(clean(z[i:i + 63]) for i in range(0, days, 63))}
    free = np.setdiff1d(np.arange(n), np.concatenate(list(groups.values())))
    out: dict[str, dict[str, float]] = {}
    for way, c in seen.items():
        rest = c[np.ix_(free, free)][np.triu_indices(len(free), 1)]
        for name in kinds:
            inside = [c[np.ix_(w, w)][np.triu_indices(16, 1)].mean() for (k, _), w in groups.items() if k == name]
            out.setdefault(name, {})[way] = float((np.mean(inside) - rest.mean()) / (rest.std() + 1e-9))
    return out


def main() -> None:
    """Print the real falls, then the invented markets."""
    m = Stocks()
    rows = {n: (m.row(a), m.row(b) + 1) for n, (a, b) in FALLS.items()}
    names = ("two years", "fading", "previous falls", "3/4 two years + 1/4 falls", "3/4 fading + 1/4 falls")
    print("1. agreement with the links of the fall\nfall | stocks | " + " | ".join(names))
    falls = {n: compare(m, a, b, list(rows.values())) for n, (a, b) in rows.items()}
    for n, x in falls.items():
        if x:
            print(f"{n} | {x[0]} | " + " | ".join(f"{v:.3f}" for v in x[1:]))
    calm = []
    for y in range(2004, 2026):
        for q in ("02-01", "08-01"):
            a = m.row(f"{y}-{q}")
            if all(a + 63 < c or a > d for c, d in rows.values()):
                calm.append(compare(m, a, a + 63, list(rows.values())))
    f, c = (np.mean([x[1:] for x in t if x], 0) for t in (falls.values(), calm))
    print("mean of the falls | | " + " | ".join(f"{v:.3f}" for v in f))
    print(f"mean of {len([x for x in calm if x])} calm quarters | | " + " | ".join(f"{v:.3f}" for v in c))
    runs = [invented(s) for s in range(12)]
    print("\n2. how far a group stands out, in spreads (found above 2)\nkind of risk | average | fading | library")
    mean = {k: {w: np.mean([r[k][w] for r in runs]) for w in runs[0][k]} for k in runs[0]}
    for k, x in mean.items():
        print(f"{k} | " + " | ".join(f"{v:.1f}" for v in x.values()))
    print(f"KEY links of a fall foreseen by: two years {f[0]:.3f}, fading {f[1]:.3f}, previous falls {f[2]:.3f}, "
          f"3/4 fading and 1/4 falls {f[4]:.3f} (calm: {c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}, "
          f"{c[4]:.3f}); seen by average, fading, "
          "library: " + "; ".join(f"{k} " + ", ".join(f"{v:.1f}" for v in x.values()) for k, x in mean.items()))


if __name__ == "__main__":
    main()
