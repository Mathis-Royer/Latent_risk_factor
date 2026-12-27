"""A transformer that also reads time: exam on invented markets, then real ones if it passes (see protocol.md).

    python docs/campaign/quarters.py           # exam, then the three real draws if passed, then their judgement
    python docs/campaign/quarters.py try       # three steps on the processor, to check that everything runs
    python docs/campaign/quarters.py 768       # judgement of 768 stocks at each step (trained by modal_campaign.py)
"""

import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from docs.campaign.train import BEFORE, MODEL, STEPS  # noqa: E402
from docs.campaign.train import OUT as CAMPAIGN  # noqa: E402
from src.risknet.data import HORIZON, Market  # noqa: E402
from src.risknet.invented import invent  # noqa: E402
from src.risknet.model import fixed_kernels, gaussian_loss  # noqa: E402
from src.risknet.train import Lesson, Recipe, fit, load  # noqa: E402

OUT, TEXT, EXAM = "results/risknet/quarters", "docs/campaign/quarters.txt", 1500
FORMS = {"reference": MODEL, "quarters": replace(MODEL, quarters=True)}
ALWAYS = ("1900-01-01", "2100-01-01")


def note(line: str, file: str = TEXT) -> None:
    """Print, and add to the result."""
    print(line, flush=True)
    with open(file, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def wakings(truth: dict, k: int) -> np.ndarray:
    """Groups seen in the last five years, asleep for the last 63 days, awake most of the next 63."""
    s = truth["strength"]
    return np.flatnonzero((s[max(0, k - 1260):k - 63].max(0) > 0.3) & (s[k - 63:k].max(0) < 0.05)
                          & ((s[k:k + 63] > 0.3).mean(0) > 0.5))


@torch.no_grad()
def exam(market: Market, truth: dict, models: dict) -> bool:
    """Surprise on a market never seen, on all dates and when sleepers wake."""
    g, rows = np.random.default_rng(0), []
    for one in market.grid(*ALWAYS)[252::4]:
        k, pool = int(market.reb[one]), market.members(one)
        who = np.sort(g.choice(len(pool), min(500, len(pool)), False))
        b, groups = market.batch(np.array([one]), [who]), wakings(truth, k)
        seen, load_, force, links = fixed_kernels(b, MODEL.scales), truth["load"][pool[who]], 0.0, {}
        for n, m in models.items():
            C, given = m(b, seen=seen).C, []
            for j in groups:
                x = np.flatnonzero(np.abs(load_[:, j]) > 0.2)
                if len(x) > 2:
                    sign = np.sign(load_[x, j])
                    c = C[0][x][:, x].cpu().numpy() * np.outer(sign, sign)
                    given.append((c.sum() - len(x)) / (len(x) * (len(x) - 1)))
            links[n] = (gaussian_loss(C, b.y).item(), float(np.mean(given)) if given else np.nan)
        for j in groups:
            force += (load_[:, j] ** 2).sum()
        rows.append((force, [links[n] for n in models]))
    force, v = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    names, woke = list(models), force >= np.quantile(force, 0.9)
    note(f"exam: {len(rows)} dates of an invented market never seen, {woke.sum()} with most wakings")
    note("model | surprise, all dates | when sleepers wake | link given to pairs of a sleeping group that wakes")
    for i, n in enumerate(names):
        note(f"{n} | {v[:, i, 0].mean():.4f} | {v[woke, i, 0].mean():.4f} | {np.nanmean(v[:, i, 1]):.4f}")
    new, old = ([i for i, n in enumerate(names) if n.startswith(f)] for f in ("quarters", "reference"))
    gap = 1000 * (v[:, new, 0].mean(1) - v[:, old, 0].mean(1))
    # Targets overlap (dates 20 days apart, 63 days each): the number of dates is divided by three.
    t = gap[woke].mean() / gap[woke].std(ddof=1) * (woke.sum() / 3) ** 0.5
    passed = bool(t < -2 and gap[woke].mean() <= -1 and gap.mean() <= 0)  # one: a fifteenth of what attention brings
    note(f"quarters less reference, x 1,000: all dates {gap.mean():+.2f}, when sleepers wake {gap[woke].mean():+.2f} "
         f"(t {t:+.1f}): {'passed' if passed else 'FAILED, no real run'}")
    return passed


def real(device: str) -> None:
    """Three draws on America, judged like the campaign."""
    america = Market("data/panels/market.npz", device)
    start = torch.load(f"{CAMPAIGN}/linear/model.pt", map_location=device, weights_only=True)["model"]
    for seed in range(3):
        if not os.path.exists(f"{OUT}/real_s{seed}/model.pt"):
            t = time.time()
            fit(america, FORMS["quarters"], america.grid("1997-01-01", BEFORE),
                Recipe(steps=STEPS, dates=8, stocks=384), seed, start, f"{OUT}/real_s{seed}")
            print(f"real, draw {seed}: {(time.time() - t) / 60:.0f} minutes", flush=True)
    del america
    compare(device, "quarters", f"{OUT}/real_s", TEXT)


def compare(device: str, name: str, folder: str, file: str) -> None:
    """Three draws of a rival against the four of the reference: surprise, then the rule of the protocol."""
    from docs.campaign.judge import look
    america = Market("data/panels/market.npz", device)
    models = {"linear": load(f"{CAMPAIGN}/linear/model.pt", device)}
    models |= {f"ref_s{s}": load(f"{CAMPAIGN}/ref_s{s}/model.pt", device) for s in range(4)}
    models |= {f"{name}_s{s}": load(f"{folder}{s}/model.pt", device) for s in range(3)}
    rows = {"America": look(america, models, lambda b: torch.eye(b.y.shape[2], device=device)[None])}  # type: ignore
    del america
    rows["China"] = look(Market("data/panels/china.npz", device), models,
                         lambda b: torch.eye(b.y.shape[2], device=device)[None])  # type: ignore[arg-type]
    columns = [("America", "2018", "2022"), ("China", "2018", "2022"), ("America", "2022", "2027"),
               ("China", "2022", "2027"), ("America", "2020-01", "2020-05"), ("America", "2022-01", "2022-10")]
    note("\nreal markets: surprise less that of the linear model, x 1,000 | "
         + " | ".join(f"{p} {a} to {b}" for p, a, b in columns), file)
    v = {n: np.array([np.mean([1000 * (r["all", n] - r["all", "linear"]) for r in rows[p] if a <= r["date"] < b])
                      for p, a, b in columns]) for n in models if n != "linear"}
    for n, x in v.items():
        note(f"{n} | " + " | ".join(f"{y:+.1f}" for y in x), file)
    old, new = (np.array([x for n, x in v.items() if n.startswith(f)]) for f in ("ref", name))
    a, b = old[:, :2].mean(1), new[:, :2].mean(1)
    error = ((((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / 5 * (1 / 4 + 1 / 3)) ** 0.5
    each = new.mean(0) - old.mean(0)
    kept = b.mean() - a.mean() < -2.57 * error and (each[:2] <= 0).all()
    note(f"{name} less reference | " + " | ".join(f"{y:+.1f}" for y in each), file)
    note(f"score 2018-2021: {b.mean() - a.mean():+.2f}, what luck allows {2.57 * error:.2f}: "
         f"{'KEPT' if kept else 'the reference stays'}", file)


def main() -> None:
    """Exam, then the rest if it passes."""
    trial = sys.argv[-1] == "try"
    device = "mps" if torch.backends.mps.is_available() and not trial else "cpu"
    if sys.argv[-1] == "768":
        open("docs/campaign/stocks768.txt", "w", encoding="utf-8").close()
        return compare(device, "stocks768",
                       "results/risknet/modal/out/real_reference768_s", "docs/campaign/stocks768.txt")
    os.makedirs(OUT, exist_ok=True)
    files = [f"{OUT}/invented{s}.npz" for s in (10, 11, 12)]
    for s, f in zip((10, 11, 12), files):
        if not os.path.exists(f):
            invent(f, seed=s)
    learn = [Market(f, device) for f in (files[:1] if trial else files[:2])]
    start = torch.load(f"{CAMPAIGN}/linear/model.pt", map_location=device, weights_only=True)["model"]
    steps, folder = (3, os.environ["SCRATCH"]) if trial else (EXAM, OUT)
    models = {}
    for seed in range(1 if trial else 2):
        for name, cfg in FORMS.items():
            path, t = f"{folder}/exam_{name}_s{seed}", time.time()
            if trial or not os.path.exists(f"{path}/model.pt"):
                lesson = Lesson(steps, [(m, m.grid(*ALWAYS), 1 / len(learn)) for m in learn])
                recipe = Recipe(steps=steps, dates=2 if trial else 8, stocks=150 if trial else 384)
                fit(learn[0], cfg, learn[0].grid(*ALWAYS), recipe, seed, start, path, lessons=[lesson])
                print(f"exam, {name}, draw {seed}: {(time.time() - t) / 60:.1f} minutes", flush=True)
            models[f"{name}_s{seed}"] = load(f"{path}/model.pt", device)
    if not trial:
        open(TEXT, "w", encoding="utf-8").close()
    del learn
    with np.load(files[2]) as z:
        truth = {n: z[n] for n in ("load", "strength")}
    if exam(Market(files[2], device), truth, models) and not trial:
        real(device)


if __name__ == "__main__":
    assert HORIZON == 63
    main()
