"""Can the map be read in the model itself? The risks of its own layer, against those drawn afterwards from its links.

    python docs/latent/layer.py            # 28 dates, 2010-2026, 1,000 most traded American stocks

Same test as "one map" of identity.py. The layer gives the exposures; its axes are turned so that each risk touches few
stocks, the 60 strongest are kept. Exposures are computed once and kept in results/gap/layer.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.gap.common import LINKS  # noqa: E402
from docs.latent.common import Stocks, turn, without_market  # noqa: E402
from docs.latent.identity import NEXT, PAST, beyond_luck, corr, exposures  # noqa: E402

RISKS, KEPT, MODELS = 60, "results/gap/layer", ("risks64linkslong", "risks250long")


def layers(rows: list[int]) -> None:
    """Exposures given by the layer of each model at each date."""
    import torch
    from src.risknet.data import Market
    from src.risknet.model import fixed_kernels
    from src.risknet.train import load
    market = Market("data/panels/market.npz", "cpu")
    for n in MODELS:
        os.makedirs(f"{KEPT}/{n}", exist_ok=True)
    if all(os.path.exists(f"{KEPT}/{n}/{k}.npy") for n in MODELS for k in rows):
        return
    models = {n: load(f"results/risknet/pilot/cross2010_{n}_s0/model.pt") for n in MODELS}
    for g in np.flatnonzero(np.isin(market.reb, rows)):
        with torch.no_grad():
            b = market.batch(np.array([g]), [np.arange(min(1000, len(market.members(g))))])
            seen = fixed_kernels(b, ("daily", "night", "intraday"))
            for n, model in models.items():
                np.save(f"{KEPT}/{n}/{market.reb[g]}.npy", model(b, seen=seen).exposures[0].numpy())


def one(k: int) -> dict[str, int]:
    """Risks seen again at one date: from the layer and from the links."""
    m = one.data = getattr(one, "data", None) or Stocks()  # type: ignore[attr-defined]
    s, out = m.held(k, 1000), {}
    raw, cut = m.window(k - PAST, k + NEXT, s), np.random.default_rng(k).permutation(len(s))
    z = without_market(raw, PAST)
    for n in MODELS:
        own = np.load(f"{KEPT}/{n}/{k}.npy")[:, 1:].astype(np.float64)
        size, axes = np.linalg.eigh(own.T @ own)  # strongest directions of the layer, then turned
        own = own @ axes[:, -RISKS:]
        C = np.load(f"{LINKS}/{n}/{k}.npy").astype(np.float64)
        for kind, b in (("layer", own @ turn(own, 40)), ("links", exposures(C, RISKS, True))):
            a, c = (z[:, h] @ np.linalg.solve(b[h].T @ b[h] + 0.05 * (b ** 2).sum() / RISKS * np.eye(RISKS), b[h].T).T
                    for h in (cut[:len(s) // 2], cut[len(s) // 2:]))
            again = np.diag(corr(a[PAST:], c[PAST:])) > beyond_luck(a[PAST:], c[PAST:], np.arange(RISKS))
            out[f"{n}, {kind}"] = int(again.sum())
    return out


def main() -> None:
    """Averages over the dates."""
    m = Stocks()
    rows = sorted(int(f[:-4]) for f in os.listdir(f"{LINKS}/linear"))
    rows = [k for k in rows if m.dates[k] >= np.datetime64("2010-01-01") and k + NEXT < len(m.dates)][::5]
    layers(rows)
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(one, rows))
    mean = {q: np.mean([f[q] for f in found]) for q in found[0]}
    print(f"{len(rows)} dates, {m.dates[rows[0]]} to {m.dates[rows[-1]]}")
    for q, v in mean.items():
        print(f"{q} | {v:.1f} of {RISKS}")
    print("KEY Real risks of 60, map read in the layer of the model or drawn from its links (2010-2026): "
          + "; ".join(f"{q} {v:.0f}" for q, v in mean.items()))


if __name__ == "__main__":
    main()
