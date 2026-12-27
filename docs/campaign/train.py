"""Eight runs that measure four choices together, three more draws of the reference, then the assembled model.

    python docs/campaign/train.py              # the eight runs and the draws; what exists is not trained again
    python docs/campaign/train.py final A D    # the model with the choices kept, three draws

A run is named by the choices that leave the reference: A China added, C each day counts the same, D invented
markets first, E a narrow market first. E = A x C x D, so that no choice is mixed up with a pair of others.
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())

from src.risknet.data import HORIZON, Market  # noqa: E402
from src.risknet.invented import invent  # noqa: E402
from src.risknet.model import Config  # noqa: E402
from src.risknet.train import Lesson, Recipe, fit  # noqa: E402

OUT, BEFORE, STEPS, FIRST = "results/risknet/campaign", "2018-01-01", 3000, 600
MODEL = Config(latent=64, links=True)
RUNS = [("ref", 0), ("ACDE", 0), ("AE", 0), ("CD", 0), ("ref", 1), ("DE", 0), ("AC", 0), ("ref", 2), ("AD", 0),
        ("CE", 0), ("ref", 3)]


def main() -> None:
    """Train what is missing."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    runs = RUNS
    if len(sys.argv) > 1 and sys.argv[1] == "final":
        name = "".join(sorted(sys.argv[2:])) or "ref"
        runs = [(name, seed) for seed in range(3)]
    america = Market("data/panels/market.npz", device)
    dates = america.grid("1997-01-01", BEFORE)
    china = invented = None
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/linear/model.pt"
    if not os.path.exists(path):
        fit(america, Config(attention=False), dates, Recipe(steps=500, dates=8, stocks=384, rate_heads=1e-2), 0,
            folder=f"{OUT}/linear")
    start = torch.load(path, map_location=device, weights_only=True)["model"]
    for name, seed in runs:
        folder = f"{OUT}/{name}_s{seed}"
        if os.path.exists(f"{folder}/model.pt"):
            continue
        choices = "" if name == "ref" else name
        everything = [(america, dates, 1.0)]
        if "A" in choices:
            china = china or Market("data/panels/china.npz", device)
            everything = [(america, dates, 0.75), (china, china.grid("2009-01-01", BEFORE), 0.25)]
        lessons = []
        if "D" in choices:
            file = f"{OUT}/invented.npz"
            if not os.path.exists(file):
                invent(file)
            invented = invented or Market(file, device)
            lessons.append(Lesson(FIRST, [(invented, invented.grid("1900-01-01", "2100-01-01"), 1.0)]))
        if "E" in choices:
            lessons.append(Lesson(FIRST, [(america, dates, 1.0)], top=500))
        lessons.append(Lesson(STEPS, everything))
        t = time.time()
        fit(america, MODEL, dates, Recipe(steps=STEPS, dates=8, stocks=384, even="C" in choices), seed, start, folder,
            lessons=lessons)
        print(f"{name}_s{seed}: {(time.time() - t) / 60:.0f} minutes", flush=True)
        if device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    assert HORIZON == 63
    main()
