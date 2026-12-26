"""Keep the links given by some models at each date of decision, so that portfolios can be tried without the
graphics chip.

    python docs/gap/links.py 1998 linear            # results/gap/linear/<row>.npy
    python docs/gap/links.py 2010 attention risks250
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from src.risknet.data import Market  # noqa: E402
from src.risknet.model import fixed_kernels  # noqa: E402
from src.risknet.train import load  # noqa: E402

TOP, STEP, OUT = 1000, 6, "results/gap"


@torch.no_grad()
def main() -> None:
    """One file per model and date: links between the 1,000 most traded stocks, in their order in the market file."""
    first, names, device = sys.argv[1], sys.argv[2:], "mps" if torch.backends.mps.is_available() else "cpu"
    market = Market("data/panels/market.npz", device)
    models = {n: load(f"results/risknet/pilot/cross2010_{n if '_s' in n else n + '_s0'}/model.pt",
                      device) for n in names}
    if any(m.cfg.library for m in models.values()):
        market.remember()
    whole = market.grid("1998-01-01", "2027-01-01", horizon=0)[::STEP]
    for g in whole[market.dates[market.reb[whole]] >= np.datetime64(f"{first}-01-01") - 100]:
        todo = [n for n in names if not os.path.exists(f"{OUT}/{n}/{market.reb[g]}.npy")]
        if not todo:
            continue
        b = market.batch(np.array([g]), [np.arange(min(TOP, len(market.members(g))))])
        seen = fixed_kernels(b, ("daily", "night", "intraday"))
        for n in todo:
            os.makedirs(f"{OUT}/{n}", exist_ok=True)
            np.save(f"{OUT}/{n}/{market.reb[g]}.npy", models[n](b, seen=seen).C[0].half().cpu().numpy())
    print("done", flush=True)


if __name__ == "__main__":
    main()
