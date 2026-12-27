"""Could the exam of quarters.py be passed? What remembering sleeping groups is worth on the invented market.

    python docs/campaign/ceiling.py           # one minute on the processor

Forecasts that know the true exposures of the stocks, and the strength of groups: over the next 63 days (nobody can),
over the last 63, over five years, or half and half. Against the networks of the exam, on the dates with most wakings.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from docs.campaign.quarters import ALWAYS, FORMS, OUT, wakings  # noqa: E402
from src.risknet.data import Market  # noqa: E402
from src.risknet.invented import waves  # noqa: E402
from src.risknet.model import gaussian_loss  # noqa: E402
from src.risknet.train import load  # noqa: E402

SEED, DAYS, FAMILIES, STOCKS = 12, 6000, 25, 1500  # draws of invent()


def main() -> None:
    """Surprise x 1,000 of each forecast."""
    path = f"{OUT}/invented{SEED}.npz"
    with np.load(path) as z:
        exposure, strength = z["load"], z["strength"]
    g = np.random.default_rng(SEED)  # the link of each stock with the market, drawn again as in invent()
    g.integers(0, FAMILIES, STOCKS)
    waves(g, DAYS, 1, 15, 1)
    waves(g, DAYS, 1, 250, 1)
    beta = np.clip(g.normal(1, 0.35, STOCKS), 0.1, 2.5)
    market, power = Market(path, "cpu"), strength ** 2
    models = [load(f"{OUT}/exam_{n}_s0/model.pt", "cpu") for n in FORMS]
    g, dates, kept, force = np.random.default_rng(0), market.grid(*ALWAYS)[252::4], [], []
    for one in dates:
        pool = market.members(one)
        kept.append(np.sort(g.choice(len(pool), min(500, len(pool)), False)))
        groups = wakings({"strength": strength}, int(market.reb[one]))
        force.append((exposure[pool[kept[-1]]][:, groups] ** 2).sum())
    out = []
    for i in np.flatnonzero(np.array(force) >= np.quantile(force, 0.9)):
        k, who = int(market.reb[dates[i]]), market.members(dates[i])[kept[i]]
        b, x, rows = market.batch(np.array([dates[i]]), [kept[i]]), exposure[who], []
        late, far = power[k - 63:k].mean(0), power[max(0, k - 1260):k].mean(0)
        for v in (power[k:k + 63].mean(0), late, far, (late + far) / 2):
            # Variances of invent(): market 0.55 squared and its waves, groups 0.8 squared, own part and its waves.
            K = 0.3025 * 1.34 * np.outer(beta[who], beta[who]) + 0.64 * (x * v) @ x.T + 0.64 * 1.38 * np.eye(len(x))
            d = np.diag(K) ** -0.5
            rows.append(gaussian_loss(torch.tensor(K * d[:, None] * d, dtype=torch.float32)[None], b.y).item())
        with torch.no_grad():
            out.append(rows + [gaussian_loss(m(b).C, b.y).item() for m in models])
    names = ["true groups, strength of the next 63 days", "true groups, last 63 days", "true groups, five years",
             "true groups, half and half", *(f"network, {n}" for n in FORMS)]
    text = [f"{len(out)} dates with most wakings | surprise x 1,000"]
    text += [f"{n} | {x:.1f}" for n, x in zip(names, 1000 * np.mean(out, 0))]
    print("\n".join(text))
    with open("docs/campaign/ceiling.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
