"""Check of the two choices adopted: A (China added) alone, then with C (each day counts the same); see protocol.md.

    python docs/campaign/check.py             # needs A_s0..2, AC_s0..3, ref_s0..3; writes docs/campaign/check.txt
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from docs.campaign.judge import DEVICE, RUNS, look  # noqa: E402
from src.risknet.data import Batch, Market  # noqa: E402
from src.risknet.train import load  # noqa: E402

DRAWS = {"ref": (0, 1, 2, 3), "A": (0, 1, 2), "AC": (1, 2, 3)}  # AC_s0 took part in the choice: left out
T = {4: 4.60, 5: 4.03}  # 1 %, two sides, by degrees of freedom
COLUMNS = [("America", "all", "2018", "2022"), ("China", "all", "2018", "2022"), ("America", "all", "2022", "2027"),
           ("China", "all", "2022", "2027"), ("America", "never met", "2018", "2027"),
           ("China", "never met", "2018", "2027"), ("America", "all", "2020-01", "2020-05"),
           ("America", "all", "2022-01", "2022-10")]


def nothing(b: Batch) -> torch.Tensor:
    """In place of the regression, already judged."""
    return torch.eye(b.y.shape[2], device=b.y.device)[None]


def main() -> None:
    """Surprise of each draw, then the two comparisons."""
    models = {"linear": load(f"{RUNS}/linear/model.pt", DEVICE)}
    models |= {f"{n}_s{s}": load(f"{RUNS}/{n}_s{s}/model.pt", DEVICE) for n, all_ in DRAWS.items() for s in all_}
    rows = {place: look(Market(f"data/panels/{file}.npz", DEVICE), models, nothing)  # type: ignore[arg-type]
            for place, file in (("America", "market"), ("China", "china"))}
    text = ["surprise less that of the linear model, x 1,000 | " + " | ".join(
        f"{p}{'' if k == 'all' else ', never met'} {a} to {b}" for p, k, a, b in COLUMNS)]
    v = {n: np.array([1000 * np.mean([r[k, n] - r[k, "linear"] for r in rows[p] if a <= r["date"] < b])
                      for p, k, a, b in COLUMNS]) for n in models if n != "linear"}
    text += [f"{n} | " + " | ".join(f"{x:+.1f}" for x in v[n]) for n in v]
    for new, old in (("A", "ref"), ("AC", "A")):
        x, y = (np.array([v[f"{n}_s{s}"] for s in DRAWS[n]]) for n in (new, old))
        a, b, free = x[:, :2].mean(1), y[:, :2].mean(1), len(x) + len(y) - 2
        spread = (((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / free
        error = (spread * (1 / len(a) + 1 / len(b))) ** 0.5
        gap, each = a.mean() - b.mean(), x.mean(0) - y.mean(0)
        kept = gap < -T[free] * error and (each[:2] <= 0).all()
        text += [f"{new} less {old} | " + " | ".join(f"{e:+.1f}" for e in each),
                 f"score {gap:+.2f}, what luck allows {T[free] * error:.2f}: "
                 f"{'CONFIRMED' if kept else 'not confirmed'}"]
    print("\n".join(text))
    with open("docs/campaign/check.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
