"""Does a register of old risks see something that the map of the day misses?

    python docs/latent/register.py            # 1,000 most traded American stocks, 2003-2026, every 63 days

Each year, 30 risks are drawn (PCA of the year, turned) and written in the register with their stocks. At a date,
the map of the day holds the 60 main movements of the past two years. It may receive 20 more directions, all
cleaned of what it holds already:
- the next 20 movements of the same two years;
- the 20 main movements of the past 63 days only;
- 20 risks of the register, two to ten years old: those that moved most in the past 63 days, or in the past year,
  or drawn at random;
- control: the first 20 of the register with the names of their stocks exchanged.
Measure: share of the movements of the next 63 days, market removed, held by the added directions. By pure luck, 20
directions among n stocks hold 20 / n. It is then looked at in the falls, when sleeping risks are said to wake.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.latent.common import Stocks, risks, without_market  # noqa: E402

YEAR, NEXT, MORE = 252, 63, 20
FALLS = (("2007-10-01", "2009-04-01"), ("2011-06-01", "2011-11-01"), ("2015-07-01", "2016-02-15"),
         ("2018-09-15", "2019-01-01"), ("2020-01-15", "2020-05-01"), ("2022-01-01", "2022-10-15"),
         ("2025-02-01", "2025-05-01"))


def drawn(d: int) -> tuple[np.ndarray, np.ndarray]:
    """One page of the register: stocks and their exposures to 30 risks, from the year before row d."""
    m = drawn.stocks = getattr(drawn, "stocks", None) or Stocks()  # type: ignore[attr-defined]
    s = m.held(d, 1000)
    return s, risks(without_market(m.window(d - YEAR, d, s), YEAR), 30)


def base(v: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Orthonormal directions of the columns of v, those of `out` removed."""
    if out is not None:
        v = v - out @ (out.T @ v)
        v = v - out @ (out.T @ v)
    return np.linalg.qr(v)[0]


def one(job: tuple) -> tuple[int, dict[str, float]]:
    """Shares held at one date."""
    k, pages = job
    m = drawn.stocks = getattr(drawn, "stocks", None) or Stocks()  # type: ignore[attr-defined]
    s, g = m.held(k, 1000), np.random.default_rng(k)
    z = without_market(m.window(k - 2 * YEAR, k + NEXT, s), 2 * YEAR)
    past, after = z[:2 * YEAR], z[2 * YEAR:]
    axes = np.linalg.svd(past, full_matrices=False)[2].T
    now = axes[:, :60]
    old, place = [], {c: i for i, c in enumerate(s)}
    for who, b in pages:
        v = np.zeros((len(s), b.shape[1]))
        both = [(place[c], i) for i, c in enumerate(who) if c in place]
        to, frm = map(np.array, zip(*both))
        v[to] = b[frm]
        alive = (v ** 2).sum(0) > 0.5 * (b ** 2).sum(0)  # half of the risk must still be there
        old.append(v[:, alive])
    old = np.hstack(old)
    old = old - now @ (now.T @ old)
    old /= np.linalg.norm(old, axis=0) + 1e-9

    def main_of(v: np.ndarray, days: np.ndarray) -> np.ndarray:
        """The 20 columns that moved most over these days."""
        return v[:, np.argsort(-(days @ v).var(0))[:MORE]]
    recent = past[-NEXT:] - (past[-NEXT:] @ now) @ now.T
    adds = {"next 20 of two years": axes[:, 60:60 + MORE],
            "past 63 days": np.linalg.svd(recent, full_matrices=False)[2][:MORE].T,
            "register, moved most in 63 days": main_of(old, past[-NEXT:]),
            "register, moved most in a year": main_of(old, past[-YEAR:]),
            "register, at random": old[:, g.choice(old.shape[1], MORE, False)]}
    adds["control: names exchanged"] = adds["register, moved most in 63 days"][g.permutation(len(s))]
    total = (after ** 2).sum()
    out = {n: 100 * ((after @ base(v, now)) ** 2).sum() / total for n, v in adds.items()}
    return k, {"map of the day, 60": 100 * ((after @ now) ** 2).sum() / total} | out | {"luck": 100 * MORE / len(s)}


def main() -> None:
    """Averages over all the dates, then in the falls."""
    m = Stocks()
    rows = list(range(m.row("2003-01-01"), len(m.dates) - NEXT, NEXT))
    first = m.row("1997-01-01")
    draws = sorted({k - YEAR * j for k in rows for j in range(2, 11) if k - YEAR * j >= first})
    with ProcessPoolExecutor(3) as pool:
        book = dict(zip(draws, pool.map(drawn, draws, chunksize=4)))
        jobs = [(k, [book[k - YEAR * j] for j in range(2, 11) if k - YEAR * j in book]) for k in rows]
        found = list(pool.map(one, jobs, chunksize=2))
    names, when = list(found[0][1]), m.dates[[k for k, _ in found]]
    v = np.array([[f[n] for n in names] for _, f in found])
    fall = np.zeros(len(when), bool)
    for a, b in FALLS:
        fall |= (when + 45 >= np.datetime64(a)) & (when <= np.datetime64(b))
    ref = v[:, names.index("next 20 of two years")]
    print(f"{len(rows)} dates, {when[0]} to {when[-1]}; {fall.sum()} touch a fall. "
          "Share of the movements of the next 63 days, %; t: against the next 20 movements of two years")
    print("directions | all dates | t | falls | t")
    lines = {}
    for i, n in enumerate(names):
        cells = []
        for part in (np.ones(len(v), bool), fall):
            d = (v[:, i] - ref)[part]
            cells.append((v[part, i].mean(), d.mean() / (d.std(ddof=1) + 1e-12) * len(d) ** 0.5))
        lines[n] = cells
        print(f"{n} | " + " | ".join(f"{a:.2f} | {t:+.1f}" for a, t in cells))
    a, b, c = (lines[n] for n in ("register, moved most in 63 days", "next 20 of two years", "past 63 days"))
    print(f"KEY Added to a map of 60 risks, 20 risks of an old register hold {a[0][0]:.2f} % of the movements of the "
          f"next 63 days ({a[1][0]:.2f} % in falls), 20 more risks of the past two years {b[0][0]:.2f} % "
          f"({b[1][0]:.2f} %), 20 of the past 63 days {c[0][0]:.2f} % ({c[1][0]:.2f} %), luck {v[:, -1].mean():.2f} %")


if __name__ == "__main__":
    main()
