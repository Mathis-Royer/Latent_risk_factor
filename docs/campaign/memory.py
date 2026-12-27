"""Do the weights of a network remember a crisis? The same training with and without the days of 2007-2009.

    python docs/campaign/memory.py            # two trainings of 3,000 steps, then the judgement

Reference: attention, 3,000 steps, learned on 1997-2009 (three draws of docs/pilot). "Without the crisis": no date whose
following quarter touches July 2007 to December 2009. "Without calm years": the same number of dates taken out of July
2003 to December 2005, so that the length is not the cause. Judged on 2010-2026 and in its falls.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from src.risknet.data import Market  # noqa: E402
from src.risknet.model import Config, fixed_kernels, gaussian_loss  # noqa: E402
from src.risknet.train import Recipe, fit, load  # noqa: E402

PILOT, OUT = "results/risknet/pilot", "results/risknet/memory"
AWAY = {"without the crisis": ("2007-04-01", "2010-01-01"), "without calm years": ("2003-04-01", "2006-01-01")}
FALLS = (("2011-06", "2011-11"), ("2015-07", "2016-02"), ("2018-09", "2019-01"), ("2020-01", "2020-05"),
         ("2022-01", "2022-10"), ("2025-02", "2025-05"))


def main() -> None:
    """Train, judge every 63 days on 500 stocks."""
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    market = Market("data/panels/market.npz", device)
    grid = market.grid("1997-01-01", "2010-01-01")
    start = torch.load(f"{PILOT}/cross2010_linear_s0/model.pt", map_location=device, weights_only=True)["model"]
    models = {"linear": load(f"{PILOT}/cross2010_linear_s0/model.pt", device)}
    models |= {f"everything, draw {s}": load(f"{PILOT}/cross2010_attentionlong_s{s}/model.pt", device)
               for s in range(3)}
    for name, (a, b) in AWAY.items():
        folder, day = f"{OUT}/{name.replace(' ', '_')}", market.dates[market.reb[grid]]
        if not os.path.exists(f"{folder}/model.pt"):
            some = grid[(day < np.datetime64(a)) | (day >= np.datetime64(b))]
            fit(market, Config(), some, Recipe(steps=3000, dates=8, stocks=384), 0, start, folder)
        models[name] = load(f"{folder}/model.pt", device)
    g, rows, when = np.random.default_rng(0), [], []
    for one in market.grid("2010-01-01", "2027-01-01")[::7]:
        b = market.batch(np.array([one]), [np.sort(g.choice(len(market.members(one)), 500, False))])
        with torch.no_grad():
            seen = fixed_kernels(b, ("daily", "night", "intraday"))
            rows.append([1000 * gaussian_loss(m(b, seen=seen).C, b.y).item() for m in models.values()])
        when.append(str(market.dates[market.reb[one]])[:7])
    v, day = np.array(rows), np.array(when)
    v = v - v[:, :1]
    fall = np.any([(day >= a) & (day <= b) for a, b in FALLS], 0)
    text = [f"{len(v)} dates, {fall.sum()} in falls | surprise less that of the linear model, x 1,000 | in falls | "
            "outside falls | falls less others"]
    text += [f"{n} | {v[:, i].mean():+.1f} | {v[fall, i].mean():+.1f} | {v[~fall, i].mean():+.1f} | "
             f"{v[fall, i].mean() - v[~fall, i].mean():+.1f}" for i, n in enumerate(models) if i]
    print("\n".join(text))
    with open("docs/campaign/memory.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
