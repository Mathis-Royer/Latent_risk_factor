"""The control missing from the pretraining test: same network without latent layer, REAL stocks only, as many steps in
total as pretraining plus training (4000).

    python docs/audit_session_40288734_claude/control_training.py FOLD SEED OUT_FOLDER

Ordinary practice, fixed before the first run and never tuned: learning rate brought down to zero, averaged weights,
last model kept. Nothing is chosen on the two validation years. Same panel, years, starting point and loss as the
audited runs.
"""

import copy
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from src.forecast_vae.cross import N_KERNELS, CrossBatch, CrossConfig, CrossVAE, cross_batch, dense_nll  # noqa: E402
from src.forecast_vae.data import Panel  # noqa: E402

STEPS, DATES, STOCKS, RATES = 4000, 150, 256, (5e-3, 1e-3)


def main() -> None:
    """Command-line entry point."""
    fold, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g, cfg = np.random.default_rng(seed), CrossConfig(stock_latent=False)
    panel = Panel.load("data/panels/partial500.npz")
    end = panel.row(f"{fold}-01-01") - cfg.horizon  # no target reaches the validation years
    rows = np.linspace(max(504, panel.row("2004-01-01")), end - 1, DATES).astype(int) - g.integers(0, 15, DATES)
    data = []
    for k in np.unique(rows).clip(504):
        b = cross_batch(panel, int(k), cfg, "cpu")
        data.append((b.links.permute(2, 0, 1).half(), b.scalars, b.state, b.beta, b.vol, b.future))

    def draw(j: int) -> CrossBatch:
        links, scalars, state, beta, vol, future = data[j]
        u = torch.tensor(np.sort(g.choice(len(beta), STOCKS, replace=False)))
        x = links[:, u][:, :, u].float()
        return CrossBatch(x[:N_KERNELS] / 5, x.permute(1, 2, 0), scalars[u], state, beta[u], vol[u], future[:, u])

    model = CrossVAE(cfg)
    start = torch.load(f"results/fvae/final/pilot_cross{fold}_twin_s{seed}/best.pt", map_location="cpu",
                       weights_only=True)
    model.load_state_dict(start["model"], strict=False)
    heads = [p for n, p in model.named_parameters() if n.startswith(("mix", "skip", "load"))]
    body = [p for n, p in model.named_parameters() if not n.startswith(("mix", "skip", "load"))]
    opt = torch.optim.AdamW([{"params": heads}, {"params": body}], weight_decay=1e-3)
    mean = copy.deepcopy(model).eval()
    for i in range(STEPS):
        for group, rate in zip(opt.param_groups, RATES):
            group["lr"] = rate * min(1, i / 100) * 0.5 * (1 + math.cos(math.pi * i / STEPS))
        model.train()
        opt.zero_grad()
        for j in g.choice(len(data), 2, replace=False):
            b = draw(int(j))
            (dense_nll(model.correlation(b, True)[0], b.future) / 2).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        decay = min(0.998, (1 + i) / (10 + i))
        with torch.no_grad():
            for a, p in zip(mean.parameters(), model.parameters()):
                a.mul_(decay).add_(p, alpha=1 - decay)
    os.makedirs(out, exist_ok=True)
    torch.save({"model": mean.state_dict(), "cfg": cfg.__dict__}, f"{out}/cross{fold}_s{seed}.pt")


if __name__ == "__main__":
    main()
