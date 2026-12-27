"""One model as good as the average of several: three short changes, then longer and taught trainings (see protocol.md).

    python docs/campaign/single.py            # writes docs/campaign/single.txt

Needs results/risknet/modal/out/{short,longer,real}_*, made by scripts/modal_campaign.py.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from docs.campaign.check import COLUMNS  # noqa: E402
from docs.campaign.judge import DEVICE, RUNS, SCALES, STOCKS  # noqa: E402
from src.risknet.classic import pca  # noqa: E402
from src.risknet.data import Market  # noqa: E402
from src.risknet.model import fixed_kernels, gaussian_loss  # noqa: E402
from src.risknet.train import load  # noqa: E402

MODAL = "results/risknet/modal/out"
GROUPS = {"3,000 steps": [f"{RUNS}/ref_s{s}" for s in range(4)]}
GROUPS |= {f"{name}, 1,000 steps": [f"{MODAL}/short_{f}_s{s}" for s in range(3)] for name, f in (
    ("reference", "reference"), ("taught by four networks", "taught"), ("16 dates a step", "wide16"),
    ("target of 126 days", "ahead126"))}
GROUPS["taught by three networks, 3,000 steps"] = [f"{MODAL}/real_taught_s{s}" for s in (4, 5, 6)]
GROUPS["9,000 steps"] = [f"{MODAL}/longer_reference_s{s}" for s in range(3)]
SHORT = "reference, 1,000 steps"
PAIRS = [(g, SHORT, 4.60) for g in list(GROUPS)[2:5]] + [
    (g, "3,000 steps", 4.03) for g in list(GROUPS)[5:]]  # 1 %, two sides


@torch.no_grad()
def look(market: Market, models: dict) -> list[dict]:
    """Surprise of every model, of PCA and of the average of each group; same dates and stocks as judge.py."""
    g, rows = np.random.default_rng(0), []
    for one in market.grid("2018-01-01", "2027-01-01")[::13]:
        pool = market.members(one)
        who = np.sort(g.choice(len(pool), min(STOCKS, len(pool)), False))
        b, never = market.batch(np.array([one]), [who]), np.flatnonzero(market.witness[pool[who]])
        seen = fixed_kernels(b, SCALES)
        row: dict = {}
        row["date"] = str(market.dates[market.reb[one]])
        links = {n: m(b, seen=seen).C for n, m in models.items()} | {"PCA": pca(b, 40, 1260)}
        for name in GROUPS:
            links[f"{name}, average"] = torch.stack([links[name, i] for i in range(len(GROUPS[name]))]).mean(0)
        for n, C in links.items():
            row["all", n] = gaussian_loss(C, b.y).item()
            row["never met", n] = gaussian_loss(C[:, never][:, :, never], b.y[:, :, never]).item()
        rows.append(row)
    return rows


def main() -> None:
    """Table, then the rule."""
    models = {"linear": load(f"{RUNS}/linear/model.pt", DEVICE)}
    models |= {(name, i): load(f"{f}/model.pt", DEVICE)  # type: ignore[misc]
               for name, folders in GROUPS.items() for i, f in enumerate(folders)}
    rows = {place: look(Market(f"data/panels/{file}.npz", DEVICE), models)
            for place, file in (("America", "market"), ("China", "china"))}

    def score(n: object) -> np.ndarray:
        return np.array([1000 * np.mean([r[k, n] - r[k, "linear"] for r in rows[p] if a <= r["date"] < b])
                         for p, k, a, b in COLUMNS])

    def line(name: str, x: np.ndarray) -> str:
        return f"{name} | " + " | ".join(f"{e:+.1f}" for e in x)
    text = ["surprise less that of the linear model, x 1,000 | " + " | ".join(
        f"{p}{'' if k == 'all' else ', never met'} {a} to {b}" for p, k, a, b in COLUMNS), line("PCA", score("PCA"))]
    v = {name: np.array([score((name, i)) for i in range(len(f))]) for name, f in GROUPS.items()}
    for name, each in v.items():
        text += [line(f"{name}, draw {i}", x) for i, x in enumerate(each)]
        text += [line(f"{name}, mean of the draws", each.mean(0)),
                 line(f"{name}, one table: average of the draws", score(f"{name}, average"))]
    for new, old, t in PAIRS:
        a, b, each = v[new][:, :2].mean(1), v[old][:, :2].mean(1), v[new].mean(0) - v[old].mean(0)
        if t < 4.5:  # unequal numbers of draws: common variance, five degrees of freedom
            error = ((((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / 5 * (1 / len(a) + 1 / len(b))) ** 0.5
        else:
            error = ((a.var(ddof=1) + b.var(ddof=1)) / 3) ** 0.5
        kept = a.mean() - b.mean() < -t * error and (each[:2] <= 0).all()
        text += [line(f"{new} less {old}", each), f"score {a.mean() - b.mean():+.2f}, what luck allows "
                 f"{t * error:.2f}: {'KEPT' if kept else 'not kept'}"]
    print("\n".join(text))
    with open("docs/campaign/single.txt", "w", encoding="utf-8") as out:
        out.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
