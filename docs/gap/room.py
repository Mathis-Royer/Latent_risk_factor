"""G28. What limits the portfolio: the links between stocks, or the volatility of each one?

    python docs/gap/room.py              # two minutes on the processor; writes docs/gap/room.txt

Every 60 days, 2010-2026, 500 most traded American stocks, held 63 days, no costs. Two rules: least movement, and
the formula kept (breadth.py, price 0.5 on the risk of the companies), 5 % at most. One thing changes at a time.
Links: PCA (30 directions of five years), linear model, network (64 risks and weak links, taught again on these
stocks, one_links_s0), or read in the future (252 days). Volatility: past year (today's choice), past 21 days fading,
weights of the logs of past variances fitted before 2010 (src/risknet/volatility.py), or read in the future (63 days).
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from docs.gap.breadth import solve as formula  # noqa: E402
from docs.gap.common import LAST, LINKS, World, solve  # noqa: E402
from docs.latent.identity import scaled  # noqa: E402
from src.risknet.data import Market  # noqa: E402
from src.risknet.volatility import fit_volatility, look  # noqa: E402

SIZE, NEXT = 500, 63
CASES = [("PCA", "past year"), ("linear", "past year"), ("network", "past year"), ("network", "fading"),
         ("network", "fitted"), ("network", "future"), ("future", "past year"), ("future", "future"),
         ("linear", "fitted")]
BASE = CASES.index(("network", "past year"))


def full(C: np.ndarray) -> np.ndarray:
    """A diagonal of one, in double precision."""
    C = C.astype(np.float64)
    return C + np.diag(1 - np.diag(C))


def one(job: tuple) -> np.ndarray:
    """Volatility a year of each portfolio over the days that follow, by rule and case."""
    torch.set_num_threads(1)
    k, past, ahead, vols = job
    z = scaled(past)
    z = z - z.mean(0)
    size, axes = np.linalg.eigh(np.corrcoef(z.T + 1e-6 * np.random.default_rng(0).normal(size=z.T.shape)))
    b = axes[:, -30:] * size[-30:] ** 0.5
    far = np.corrcoef(ahead.T + 1e-6 * np.random.default_rng(1).normal(size=ahead.T.shape))
    links = {"PCA": full(b @ b.T), "linear": full(np.load(f"{LINKS}/linear/{k}.npy")[:SIZE, :SIZE]), "future": far}
    with np.load(f"{LINKS}/one_links_s0/{k}.npz") as f:
        links["network"] = full(f["C"])
    out = np.empty((2, len(CASES), 2))
    for j, (c, v) in enumerate(CASES):
        C, vol = links[c], vols[v]
        start = np.full(len(vol), 1 / len(vol))
        A = C * np.outer(vol, vol) * 252
        for i, w in enumerate((solve(A, np.zeros(len(vol)), 0.05, start), formula(C, vol, (0.05, False, False, 0.5)))):
            r = ahead[:NEXT] @ w
            out[i, j] = r.std() * 252 ** 0.5, 1 / (w ** 2).sum()
    return out


def main() -> None:
    """Average over the dates, against today's choice."""
    world = World()
    market = world.market = Market("data/panels/market.npz")
    learned = fit_volatility(market, market.grid("1998-01-01", "2010-01-01")[::12])
    rows = [k for k in world.rows("2010-01-01", LAST) if os.path.exists(f"{LINKS}/one_links_s0/{k}.npz")
            and k + NEXT < len(world.dates)][::2]
    jobs, errors = [], []
    for k in rows:
        g, s = int(np.searchsorted(market.reb, k)), world.stocks(k)[:SIZE]
        r = np.clip(np.nan_to_num(world.ret[k - 1260:k + 252, s]), -0.6, 0.6).astype(np.float64)
        ahead = r[1260:]
        vols = {"past year": world.move(k, s), "fading": np.asarray(market.ewma[k, s], np.float64) ** 0.5 + 1e-3,
                "fitted": np.exp((look(market, g) @ learned)[:SIZE] / 2).astype(np.float64),
                "future": ahead[:NEXT].std(0) + 1e-3}
        errors.append([np.std(np.log(vols[n] / vols["future"])) for n in ("past year", "fading", "fitted")])
        jobs.append((k, r[:1260], ahead, vols))
    with ProcessPoolExecutor(4) as pool:
        made = np.stack(list(pool.map(one, jobs)))
    text = [f"{len(rows)} dates, {world.dates[rows[0]]} to {world.dates[rows[-1]]}; error of the volatility of a stock "
            "against the others (spread of the log): "
            + ", ".join(f"{n} {e:.3f}" for n, e in zip(("past year", "fading", "fitted"), np.mean(errors, 0))),
            "links | volatility | least movement: volatility a year | against today's choice (t) | stocks that count | "
            "formula kept: volatility | against (t) | stocks that count"]
    for j, (c, v) in enumerate(CASES):
        line = f"{c} | {v}"
        for i in range(2):
            x = made[:, i, j, 0]
            d = np.log(x / made[:, i, BASE, 0])
            t = d.mean() / (d.std(ddof=1) + 1e-12) * len(d) ** 0.5
            line += f" | {100 * x.mean():.1f} % | {100 * (np.exp(d.mean()) - 1):+.1f} % ({t:+.1f})"
            line += f" | {made[:, i, j, 1].mean():.0f}"
        text.append(line)
    print("\n".join(text))
    with open("docs/gap/room.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
