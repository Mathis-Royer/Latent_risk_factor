"""Compare trained models with simple portfolios on dates never used in training.

Usage:
    python scripts/evaluate_forecast_vae.py --panel data/panels/top500.npz --runs results/fvae/*/ --end 2023-01-01

First criterion: balance of the risk actually taken. Then drawdown, volatility, Sharpe.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.forecast_vae.data import Batch, Panel  # noqa: E402
from src.forecast_vae.model import ForecastVAE, ForecastVAEConfig, covariance, factor_model  # noqa: E402
from src.forecast_vae.portfolio import optimize, realized_balance  # noqa: E402

Factor = tuple[np.ndarray, np.ndarray, np.ndarray]


def pca_factors(b: Batch) -> Factor:
    """Market + 10 principal components, the classical risk model."""
    L, F, D = factor_model(torch.cat([b.beta, b.pca], 1).double(), b.past.double())
    s = b.vol.double()
    return (L * s[:, None]).numpy(), F.numpy(), (D * s ** 2).numpy()


def random_factors(f: Factor, seed: int) -> Factor:
    """Placebo: same covariance, but entropy is spread over random directions instead of the factors."""
    L, F, D = f
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(L.shape[0], L.shape[1])))
    var = np.einsum("ik,ij,jk->k", Q, L @ F @ L.T + np.diag(D), Q)
    return Q, np.diag(var), D


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", required=True)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--start", default="2016-01-01")
    p.add_argument("--end", default="2023-01-01", help="Later dates are the final holdout: open them once")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--hold", type=int, default=63)
    a = p.parse_args()
    panel = Panel.load(a.panel)
    models = {}
    for run in a.runs:
        s = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=True)
        m = ForecastVAE(ForecastVAEConfig(**s["cfg"]))
        m.load_state_dict(s["model"])
        models["/".join(os.path.normpath(run).split(os.sep)[-2:])] = m.eval()
    end = min(panel.row(a.end), panel.T)
    out: dict[str, dict[str, list]] = {}
    for k in range(max(panel.row(a.start), 504), end - a.hold + 1, a.hold):
        u = panel.members(k)
        future = panel.r[k:k + a.hold][:, u]
        referee = panel.r[k - 126:k + a.hold][:, u]
        base = panel.batch(k, 504, a.hold, 252, 10)
        pca = pca_factors(base)
        inv = (1 / base.vol).numpy()
        w = {"equal weight": np.full(len(u), 1 / len(u)), "inverse volatility": inv / inv.sum(),
             "PCA minimum variance": optimize(*pca, 0.0), "PCA entropy": optimize(*pca, a.alpha),
             "placebo entropy": optimize(*random_factors(pca, k), a.alpha)}
        for name, m in models.items():
            c = m.cfg
            f = tuple(x.numpy() for x in covariance(m, panel.batch(k, c.window, a.hold, c.est_window, c.n_pca)))
            w[f"{name} minimum variance"], w[f"{name} entropy"] = optimize(*f, 0.0), optimize(*f, a.alpha)
        for name, x in w.items():
            o = out.setdefault(name, {"r": [], "bets": [], "top": [], "n": []})
            bal = realized_balance(x, referee)
            o["r"].append(future @ x)
            o["bets"].append(bal["effective_bets"])
            o["top"].append(bal["top_share"])
            o["n"].append(int((x > 1e-4).sum()))
    print(f"{'portfolio':46s} {'bets':>6s} {'top risk':>9s} {'max loss':>9s} {'vol':>7s} {'Sharpe':>7s} {'stocks':>7s}")
    for name, o in out.items():
        r = np.concatenate(o["r"])
        nav = np.cumprod(1 + r)
        dd = (1 - nav / np.maximum.accumulate(nav)).max()
        print(f"{name:46s} {np.mean(o['bets']):6.2f} {np.mean(o['top']):9.1%} {dd:9.1%} {r.std() * 252 ** .5:7.1%} "
              f"{r.mean() / r.std() * 252 ** .5:7.2f} {np.mean(o['n']):7.0f}")


if __name__ == "__main__":
    main()
