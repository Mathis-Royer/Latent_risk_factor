"""Models trained on America only, judged on America and on China, by age. Nothing is trained.

    python docs/latent/transfer.py            # needs data/world.duckdb and results/risknet/{dev,final}

Error: how surprising the returns of the next 63 days are under the links forecast, per stock and day (gaussian_loss),
minus the same error without any link. More negative = links better foreseen. On each date the two markets show the same
number of stocks, 500 at most, drawn at random. One date in twelve: the periods judged do not overlap.
"""

import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from src.risknet.classic import pca, shrinkage  # noqa: E402
from src.risknet.data import Market  # noqa: E402
from src.risknet.model import fixed_kernels, gaussian_loss  # noqa: E402
from src.risknet.train import load  # noqa: E402
from src.world import panel  # noqa: E402

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
ARMS = ("linear", "attention", "bottleneck", "student", "vae", "everything")

MOST = 500


@torch.no_grad()
def errors(market: Market, sizes: dict[str, int], models: dict[str, list], seed: int = 0) -> dict[str, dict]:
    """Error of each model on each date (day of decision -> model -> gain on no link at all)."""
    rng, out = np.random.default_rng(seed), {}
    for g, day in zip(range(len(market.reb)), market.dates[market.reb]):
        if str(day) not in sizes or market.reb[g] + 63 > market.T:
            continue
        n = len(market.members(g))
        b = market.batch(np.array([g]), [np.sort(rng.choice(n, min(n, sizes[str(day)]), False))])
        none = torch.eye(b.y.shape[2], device=b.y.device)[None]
        C = {"none": none, "PCA": pca(b, 10, 1260), "shrinkage": shrinkage(b, 1260)}
        m = b.e[:, -1260:]
        f = m.mean(2, keepdim=True)
        beta = (f * m).sum(1) / (f.pow(2).sum(1) * m.pow(2).sum(1) + 1e-9).sqrt()
        C["market only"] = beta[:, :, None] * beta[:, None] * (1 - none) + none
        seen = {s: fixed_kernels(b, s) for s in {x.cfg.scales for v in models.values() for x in v}}
        for name, runs in models.items():
            C[name] = torch.stack([x(b, seen=seen[x.cfg.scales]).C for x in runs]).mean(0)
        e = {name: gaussian_loss(c, b.y).item() for name, c in C.items()}
        out[str(day)] = {name: v - e["none"] for name, v in e.items()}
    return out


def main() -> None:
    """Print the comparison of markets, then the ageing of the models."""
    small = Market(panel("family = 'china'", "data/panels/china.npz"), DEVICE)
    with np.load("data/panels/market.npz") as z:
        opened = z["dates"][z["reb"]]
    size = {}
    for g in range(0, len(small.reb), 12):
        day = small.dates[small.reb[g]]
        if day >= np.datetime64("2014-01-01") and len(small.members(g)) >= 60:
            near = opened[min(np.searchsorted(opened, day), len(opened) - 1)]
            size[str(day)], size[str(near)] = (min(len(small.members(g)), MOST),) * 2
    models = {}
    for folder, before in (("dev", 2010), ("final", 2014), ("final", 2018), ("final", 2022)):
        for arm in ARMS:
            f = sorted(glob.glob(f"results/risknet/{folder}/cross{before}_{arm}_s*/model.pt"))
            if f:
                models[f"{arm} {before}"] = [load(x, DEVICE) for x in f]
    china = errors(small, size, models)
    del small  # one market at a time in memory
    found = {"America": errors(Market("data/panels/market.npz", DEVICE), size, models), "China": china}
    print("stocks per date:", min(size.values()), "to", max(size.values()), "| dates:",
          {k: len(v) for k, v in found.items()})
    print("\n1. Each model on the years that follow its training | gain on no link | against PCA (t)")
    for name, rows in found.items():
        for arm in ("market only", "PCA", "shrinkage", *ARMS):
            gain, gap = [], []
            for day, e in rows.items():
                before = 2014 if day < "2018" else 2018 if day < "2022" else 2022
                value = e.get(arm, e.get(f"{arm} {before}"))
                if value is not None:
                    gain.append(value)
                    gap.append(value - e["PCA"])
            d = np.array(gap)
            t = d.mean() / (d.std(ddof=1) / len(d) ** 0.5 + 1e-12)
            print(f"{name} | {arm} | {np.mean(gain):+.4f} | {d.mean():+.4f} ({t:+.1f}) | better on "
                  f"{np.mean(d < 0):.0%}")
    pairs = {name: np.array([e[f"attention {b}"] - e[f"linear {b}"] for day, e in rows.items()
                             for b in [2014 if day < "2018" else 2018 if day < "2022" else 2022]])
             for name, rows in found.items()}
    print("KEY attention against linear: " + "; ".join(
        f"{name} {d.mean():+.4f} (t {d.mean() / d.std(ddof=1) * len(d) ** 0.5:.1f})" for name, d in pairs.items()))
    print("\n2. Same dates (2022-2026), trained before 2010, 2014, 2018, 2022 | gain on no link")
    for name, rows in found.items():
        for arm in ("linear", "attention"):
            line = [np.mean([e[f"{arm} {b}"] for day, e in rows.items() if day >= "2022"])
                    for b in (2010, 2014, 2018, 2022)]
            print(name, "|", arm, "|", " | ".join(f"{x:+.4f}" for x in line))


if __name__ == "__main__":
    main()
