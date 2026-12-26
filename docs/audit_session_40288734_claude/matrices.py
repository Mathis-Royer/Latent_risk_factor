"""Store, for every separate quarter from 2016 on, the correlation matrix forecast by each frozen model.

    python docs/audit_session_40288734_claude/matrices.py PANEL OUT_FOLDER [PART PARTS]

linear, network: audited final models, three repetitions averaged. network_simulated, network_portfolios: after
pretraining. no_latent: same network without its latent layer. control: see control_training.py (when it has been run).
"""

import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]

from shared import qis  # noqa: E402
from scripts.backtest_cash import load_padded  # noqa: E402
from src.forecast_vae.cross import CrossConfig, CrossVAE, cross_batch, pca_correlation  # noqa: E402

FOLDS, HOLD = (2014, 2016, 2018), 63
RUNS = "results/fvae/{}/pilot_cross{}_{}_s{}/best.pt"
EXTRA = os.environ.get("AUDIT_RUNS", "")  # folder written by control_training.py and by the extra no_latent runs


def path_of(name: str, fold: int, seed: int) -> str:
    """Checkpoint of one repetition of one model."""
    if name == "control":
        return f"{EXTRA}/control/cross{fold}_s{seed}.pt"
    if name == "no_latent" and seed:
        return f"{EXTRA}/no_latent/cross{fold}_s{seed}.pt"
    root, arm = {"linear": ("final", "twin"), "network": ("final", "vaelocal"), "no_latent": ("final", "direct"),
                 "network_simulated": ("after_sim", "vaelocal"), "network_portfolios": ("after_real", "vaelocal")}[name]
    return RUNS.format(root, fold, arm, seed)


def load(path: str) -> CrossVAE:
    """Frozen model."""
    c = torch.load(path, map_location="cpu", weights_only=True)
    m = CrossVAE(CrossConfig(**c["cfg"])).eval()
    m.load_state_dict(c["model"])
    return m


@torch.no_grad()
def main() -> None:
    """Command-line entry point."""
    panel_path, out = sys.argv[1:3]
    part, parts = (int(a) for a in sys.argv[3:5]) if len(sys.argv) > 3 else (0, 1)
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(2)
    panel, days = load_padded(panel_path)
    cfg, models = CrossConfig(), {}
    names = ["linear", "network", "network_simulated", "network_portfolios", "no_latent"]
    names += ["control"] if os.path.isdir(f"{EXTRA}/control") else []
    for i, k in enumerate(range(panel.row("2016-01-01"), days - HOLD + 1, HOLD)):
        if i % parts != part:
            continue
        year = int(str(panel.dates[k])[:4])
        fold = max(f for f in FOLDS if f + 2 <= year)
        b, u, C = cross_batch(panel, k, cfg, "cpu"), panel.members(k), {"pca": pca_correlation(panel, k, cfg).numpy()}
        for name in names:
            for seed in range(3):
                p = path_of(name, fold, seed)
                if os.path.exists(p):
                    models.setdefault(p, None)
                    models[p] = models[p] or load(p)
                    C[f"{name}.{seed}"] = models[p].correlation(b, False)[0].numpy()
            C[name] = np.mean([C[a] for a in C if a.startswith(name + ".")], 0)
        past = panel.e[max(0, k - 1260):k][:, u].astype(float)
        C["qis"] = (qis(past[-252:] / (past[-252:].std(0) + 1e-9)) + qis(past / (past.std(0) + 1e-9))) / 2
        np.savez(f"{out}/q_{k}.npz", date=str(panel.dates[k]), fold=fold, stocks=u, vol=b.vol.numpy(),
                 scalars=b.scalars.numpy(), target=b.future.numpy(), year_before=panel.r[k - 252:k][:, u],
                 returns=panel.r[k:k + HOLD][:, u],
                 **{"C_" + a: x.astype(np.float32) for a, x in C.items()})  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
