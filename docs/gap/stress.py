"""G21: strong past episodes replayed on a portfolio of today: do they announce its worst quarter?

    python docs/gap/stress.py            # needs results/gap/descriptions.npz (docs/latent/resemblance.py)

The owner: a sleeping risk that is strong must stay in memory. A forecast of links gives such a risk its small chance of
waking up; a memory should rather say how much it would hurt. At each date (every 63 days, 2003-2025), 200 lists of 40
stocks among the 1,000 most traded, half of them drawn among stocks alike by one description (agitated, fallen...).
Each past quarter since 1997 is replayed on the list through what its stocks look like today (22 descriptions).
- volatility forecast: of what the list does beyond the market, from the links of the linear model;
- worst replay of all the past / of the past two years / with the five strongest episodes left out.
Outcome: worst 63 days of the list beyond the market during the next year. Rank correlations inside each date, alone and
once the forecast volatility is known.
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

from docs.gap.common import LINKS  # noqa: E402
from docs.latent.common import Stocks  # noqa: E402

LISTS, SIZE, YEAR, NEXT = 200, 40, 252, 63


def ranks(x: np.ndarray) -> np.ndarray:
    """Centred ranks, of length one."""
    r = np.argsort(np.argsort(x)).astype(float)
    r -= r.mean()
    return r / np.linalg.norm(r)


def one(k: int) -> dict[str, tuple[float, float]]:
    """Correlations of one date."""
    if not hasattr(one, "data"):
        with np.load("results/gap/descriptions.npz") as z:
            one.data = Stocks(), {n: z[n] for n in z.files}  # type: ignore[attr-defined]
    m, d = one.data  # type: ignore[attr-defined]
    s, g, first = m.held(k, 1000), np.random.default_rng(k), int(d["reb"][0])
    x = d["x"][int(np.searchsorted(d["reb"], k, "right")) - 1, :len(s)].astype(np.float64)
    r = m.window(k - YEAR, k + YEAR, s).astype(np.float64)
    vol, market = r[:YEAR].std(0) + 1e-3, r.mean(1)
    C = np.load(f"{LINKS}/linear/{k}.npy").astype(np.float64)[:len(s), :len(s)]
    C = C + np.diag(1 - np.diag(C))
    beta = C.sum(1) / C.sum() ** 0.5
    rest = C - np.outer(beta, beta)
    ends = np.arange(k, first + NEXT, -21)
    past = np.array([d["moves"][e - NEXT:e].sum(0) for e in ends])  # quarters, one a month, the latest first
    out: dict[str, list] = {n: [] for n in ("forecast volatility", "worst replay, all the past", "worst replay, two "
                                            "years", "worst replay, strongest left out", "outcome")}
    for i in range(LISTS):
        pool = np.arange(len(s))
        if i % 2:
            j = int(g.integers(x.shape[1]))
            pool = np.argsort(x[:, j] * g.choice([-1, 1]))[:200]
        who = g.choice(pool, SIZE, False)
        w = 1 / vol[who] / (1 / vol[who]).sum()
        risk = w * vol[who]
        load = risk @ (x[who] - x.mean(0))
        replay = past @ load
        out["forecast volatility"].append((risk @ rest[np.ix_(who, who)] @ risk) ** 0.5)
        out["worst replay, all the past"].append(-replay.min())
        out["worst replay, two years"].append(-replay[ends > k - 2 * YEAR].min())
        # The five strongest quarters of the whole market, apart from one another by three months.
        kept = np.ones(len(ends), bool)
        size = (past ** 2).sum(1)
        for _ in range(5):
            top = int(np.argmax(np.where(kept, size, -1)))
            kept[max(0, top - 3):top + 4] = False
        out["worst replay, strongest left out"].append(-replay[kept].min())
        path = r[:, who] @ w
        link = np.cov(path[:YEAR], market[:YEAR])[0, 1] / market[:YEAR].var(ddof=1)
        level = np.append(0, np.cumsum(path[YEAR:] - link * market[YEAR:]))
        out["outcome"].append(-(level[NEXT:] - level[:-NEXT]).min())
    y, base = ranks(np.array(out.pop("outcome"))), ranks(np.array(out["forecast volatility"]))
    left, answer = y - base * (base @ y), {}
    for n, v in out.items():
        a = ranks(np.array(v))
        b = a - base * (base @ a)
        answer[n] = (a @ y, 0 if n == "forecast volatility" else
                     b @ left / (np.linalg.norm(b) * np.linalg.norm(left)))
    return answer


def main() -> None:
    """Averages; t over dates four quarters apart, since the outcomes overlap."""
    m = Stocks()
    rows = [k for k in sorted(int(f[:-4]) for f in os.listdir(f"{LINKS}/linear"))
            if m.dates[k] >= np.datetime64("2003-01-01") and k + YEAR < len(m.dates)][::2]
    with ProcessPoolExecutor(3) as pool:
        found = list(pool.map(one, rows, chunksize=4))
    text = [f"{len(rows)} dates, {m.dates[rows[0]]} to {m.dates[rows[-1]]}, {LISTS} lists of {SIZE} stocks | link with "
            "the worst 63 days of the next year (t) | once the forecast volatility is known (t)"]
    for n in found[0]:
        cells = []
        for j in (0, 1):
            v = np.array([f[n][j] for f in found])
            cells.append(f"{v.mean():+.3f} ({v.mean() / (v.std(ddof=1) + 1e-12) * (len(v) / 4) ** 0.5:+.1f})")
        text.append(f"{n} | " + " | ".join(cells))
    v = np.array([[f[n][1] for n in found[0]] for f in found])[:, 1:]
    for j, n in ((1, "two years"), (2, "the past without its five strongest episodes")):
        d = v[:, 0] - v[:, j]
        text.append(f"all the past less {n}, once the volatility is known: {d.mean():+.3f} "
                    f"({d.mean() / d.std(ddof=1) * (len(d) / 4) ** 0.5:+.1f})")
    print("\n".join(text))
    with open("docs/gap/stress.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
