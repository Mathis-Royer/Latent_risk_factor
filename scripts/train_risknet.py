"""Train the risk models on every tradable stock.

Usage:
    python scripts/train_risknet.py --before 2010 --arms linear attention --seeds 0 1 --out results/risknet/dev

Each model learns from the dates whose target ends before `--before`, never sees one company in five, and is kept as it
is at the last step. The linear model comes first: the others start from it. Finished models are not trained again.
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.risknet.data import HORIZON, Market  # noqa: E402
from src.risknet.model import Config  # noqa: E402
from src.risknet.train import Recipe, fit  # noqa: E402

FIRST = "1997-01-01"  # two years of history are needed before the first date
ARMS = {
    "linear": Config(attention=False),
    "attention": Config(),
    "latent": Config(latent=64, links=True, sample=True),
    "vae": Config(latent=64, sample=True),
    "student": Config(latent=64, student=True),
    "learned": Config(memory="learned"),
    "cleaner": Config(cleaner=True),
}
# Trials of the development period (learn before 2010, judged on 2010-2013), to settle one choice each.
TRIALS = {
    **{name: Config(attention=False, scales=scales) for name, scales in {
        "monthly": ("monthly",), "weekly": ("weekly",), "daily": ("daily",), "halves": ("night", "intraday"),
        "dayweek": ("daily", "weekly"), "allscales": ("daily", "weekly", "monthly", "night", "intraday")}.items()},
    "linearstate": Config(attention=False, state=True),
    "attentionstate": Config(state=True),
    "attentionday": Config(scales=("daily",)),
    "learnedlinear": Config(attention=False, memory="learned"),
    "everything": Config(memory="learned", state=True),
    "wide": Config(width=96, n_heads=8),
    "bottleneck": Config(latent=64),
    # Pilot (docs/pilot/protocol.md)
    "risks16": Config(latent=16),
    "risks250": Config(latent=250),
    "library": Config(library=True),
    "vaelight": Config(latent=64, sample=True, kl_weight=0.05),
    "vaelighter": Config(latent=64, sample=True, kl_weight=0.005),
    "risks64links": Config(latent=64, links=True),
}
LINEAR = Recipe(steps=500, rate_heads=1e-2)


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--market", default="data/panels/market.npz")
    p.add_argument("--before", type=int, required=True, help="First year the models may not learn from")
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=Recipe.steps)
    p.add_argument("--dates", type=int, default=Recipe.dates)
    p.add_argument("--stocks", type=int, default=Recipe.stocks)
    p.add_argument("--first", default=FIRST, help="First date to learn from")
    p.add_argument("--top", type=int, default=Recipe.top, help="Learn from the most traded stocks only")
    p.add_argument("--after", type=int, default=0, help="Learn from hidden days, this many being seen after them")
    p.add_argument("--few", type=int, default=1, help="Learn from one company in this many")
    p.add_argument("--even", action="store_true", help="Agitated days count no more than the others")
    p.add_argument("--tag", default="", help="Added to the names, to tell trials apart")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                   "mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    market = Market(a.market, a.device)
    grid = market.grid(a.first, f"{a.before}-01-01", horizon=HORIZON + a.after)
    arms = ARMS | TRIALS
    recipe = Recipe(steps=a.steps, dates=a.dates, stocks=a.stocks, top=a.top, even=a.even, after=a.after, few=a.few)
    if any(arms[x].library for x in a.arms):
        market.remember()
    for seed in a.seeds:
        for arm in a.arms:
            cfg = arms[arm]
            name = arm + (a.tag if cfg.attention else "")  # the options do not touch the linear models
            folder = os.path.join(a.out, f"cross{a.before}_{name}_s{seed}")
            if os.path.exists(os.path.join(folder, "model.pt")):
                continue
            plain = next((n for n, c in arms.items() if c == Config(attention=False, scales=cfg.scales)), "")
            first, begin = os.path.join(a.out, f"cross{a.before}_{plain}_s{seed}", "model.pt"), None
            if cfg.attention and cfg.memory == "fixed" and not cfg.cleaner and os.path.exists(first):
                begin = torch.load(first, map_location=a.device, weights_only=True)["model"]
            t = time.time()
            fit(market, cfg, grid, recipe if cfg.attention else LINEAR, seed, begin, folder)
            print(f"{os.path.basename(folder)}: {(time.time() - t) / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
