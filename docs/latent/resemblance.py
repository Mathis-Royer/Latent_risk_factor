"""G18. A memory tied to resemblance, not to names: does it add to the map of the day?

    python docs/latent/resemblance.py            # America, 2003-2026, 1,000 most traded stocks

Every five days each stock is described by 22 figures (agitation, size, momentum, fall from its peak...; ranks among the
stocks of the day). Each day since 1997, a regression tells how much stocks moved with each of these descriptions:
22 daily series that survive the companies. A past episode is then the covariance of these series over its days, and it
speaks of any stock of today through its own description. Ten directions drawn from it are added to a map of 60 risks
of the day (PCA over two years). Which episode?
- recent: the past two years (what the description adds, without any memory);
- everything: all the days since 1997;
- falls: the tenth of past quarters when the market fell most;
- like today: the tenth of past days, more than a year old, when the state of the market looked most like today's.
Measure: share of the movements of the next 63 days held by the added directions, on all dates and in falls. Control:
the memory of falls with the descriptions exchanged between stocks.
"""

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")
warnings.simplefilter("ignore")

from docs.latent.common import Stocks, without_market  # noqa: E402
from docs.latent.register import FALLS, NEXT, YEAR, base  # noqa: E402

MORE, KEPT = 10, "results/gap/descriptions.npz"


def prepare() -> None:
    """Daily movement of each description, descriptions at each date judged, state of the market."""
    from src.risknet.data import FEATURES, LONG, Market
    m = Market("data/panels/market.npz")
    moves, n = np.zeros((m.T, len(FEATURES))), len(m.reb)
    for g in range(n):
        s, k = m.members(g)[:1500], int(m.reb[g])
        x = m.x[g, :len(s)].double().numpy()
        x = np.column_stack([np.ones(len(s)), x])
        end = int(m.reb[g + 1]) if g + 1 < n else m.T
        y = m.e[LONG + k:LONG + end, s].double().numpy()
        moves[k:end] = np.linalg.solve(x.T @ x + 1.0 * np.eye(x.shape[1]), x.T @ y.T).T[:, 1:]
    np.savez(KEPT, moves=moves, reb=m.reb, x=m.x[:, :1000].numpy(), state=m.state.numpy())


def one(k: int) -> dict[str, float]:
    """Shares held at one date."""
    if not hasattr(one, "data"):
        with np.load(KEPT) as z:
            one.data = Stocks(), {n: z[n] for n in z.files}  # type: ignore[attr-defined]
    m, d = one.data  # type: ignore[attr-defined]
    s, g = m.held(k, 1000), np.random.default_rng(k)
    at = int(np.searchsorted(d["reb"], k, "right")) - 1
    x = d["x"][at, :len(s)].astype(np.float64)
    x = x - x.mean(0)
    z = without_market(m.window(k - 2 * YEAR, k + NEXT, s), 2 * YEAR)
    past, after = z[:2 * YEAR], z[2 * YEAR:]
    axes = np.linalg.svd(past, full_matrices=False)[2].T
    now, first = axes[:, :60], int(d["reb"][0])
    f = d["moves"][:k]
    market = m.ret[first:k, :]
    level = np.array([np.nanmean(market[i:i + 63][:, s]) for i in range(0, k - first - 63, 21)])
    bad = np.zeros(k, bool)
    for i in np.flatnonzero(level <= np.quantile(level, 0.1)):
        bad[first + 21 * i:first + 21 * i + 63] = True
    states = d["state"][:at + 1]
    far = (((states - states[at]) / (states.std(0) + 1e-6)) ** 2).sum(1)
    old = d["reb"][:at + 1] < k - YEAR
    like = np.zeros(k, bool)
    for i in np.flatnonzero(old & (far <= np.quantile(far[old], 0.1))):
        like[d["reb"][i]:d["reb"][i] + 5] = True
    every = np.arange(k) >= first
    episodes = {"recent two years": np.arange(k) >= k - 2 * YEAR, "everything since 1997": every, "falls": bad,
                "days like today": like}

    def directions(x: np.ndarray, days: np.ndarray) -> np.ndarray:
        b = f[days] - f[days].mean(0)
        size, u = np.linalg.eigh(b.T @ b / days.sum())
        v = x @ (u * size.clip(0) ** 0.5)
        v = v - now @ (now.T @ v)
        return np.linalg.svd(v, full_matrices=False)[0][:, :MORE]
    adds = {"next 10 movements of two years": axes[:, 60:60 + MORE]}
    adds |= {f"by description, {n}": directions(x, days) for n, days in episodes.items()}
    adds["control: falls, descriptions exchanged"] = directions(x[g.permutation(len(s))], bad)
    total = (after ** 2).sum()
    return {"map of the day, 60": 100 * ((after @ now) ** 2).sum() / total} | {
        n: 100 * ((after @ base(v, now)) ** 2).sum() / total for n, v in adds.items()}


def main() -> None:
    """Averages over all the dates, then in the falls."""
    if not os.path.exists(KEPT):
        prepare()
    m = Stocks()
    rows = list(range(m.row("2003-01-01"), len(m.dates) - NEXT, NEXT))
    with ProcessPoolExecutor(3) as pool:
        found = list(pool.map(one, rows, chunksize=4))
    names, when = list(found[0]), m.dates[rows]
    v = np.array([[f[n] for n in names] for f in found])
    fall = np.zeros(len(when), bool)
    for a, b in FALLS:
        fall |= (when + 45 >= np.datetime64(a)) & (when <= np.datetime64(b))
    ref, line = names.index("by description, recent two years"), {}
    print(f"{len(rows)} dates, {when[0]} to {when[-1]}; {fall.sum()} touch a fall. Share of the movements of the next "
          "63 days, %; t: against the same descriptions read in the past two years")
    print("directions added | all dates | t | falls | t")
    for i, n in enumerate(names):
        cells = []
        for part in (np.ones(len(v), bool), fall):
            d = (v[:, i] - v[:, ref])[part]
            cells.append((v[part, i].mean(), d.mean() / (d.std(ddof=1) + 1e-12) * len(d) ** 0.5))
        line[n] = cells
        print(f"{n} | " + " | ".join(f"{a:.2f} | {t:+.1f}" for a, t in cells))
    print("KEY Ten directions added to a map of 60 risks, share of the next 63 days (in falls): " + ", ".join(
        f"{n} {line[n][0][0]:.2f} % ({line[n][1][0]:.2f} %)" for n in names[1:]))


if __name__ == "__main__":
    main()
