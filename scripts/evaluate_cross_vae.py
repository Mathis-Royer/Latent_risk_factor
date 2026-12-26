"""Portfolios of the cross-sectional VAE on the judged quarters of every fold, against its twin and classic PCA.

Usage:
    python scripts/evaluate_cross_vae.py --panel data/panels/old500.npz --runs results/fvae/cross

All models share the same volatility forecast, so differences come from the correlations alone. Balance is measured
on the holding quarter only, which no model has seen.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.forecast_vae.cross import CrossConfig, CrossVAE, cross_batch, dense_nll, pca_correlation  # noqa: E402
from src.forecast_vae.data import Panel  # noqa: E402
from src.forecast_vae.portfolio import optimize, realized_balance  # noqa: E402

ARMS = ("twin", "vaelocal")


def weights(C: np.ndarray, vol: np.ndarray) -> dict[str, np.ndarray]:
    """Minimum variance on the full matrix, and entropy over its ten main directions of risk."""
    lam, V = np.linalg.eigh(C * np.outer(vol, vol))
    lam = np.maximum(lam, 1e-9)
    L, top = V[:, -10:], lam[-10:]
    rest = (V[:, :-10] ** 2 * lam[:-10]).sum(1)
    return {"minimum variance": optimize(V, np.diag(lam), np.full(len(vol), 1e-12), 0.0),
            "entropy": optimize(L, np.diag(top), rest, 1.0)}


def table(title: str, x: dict[str, np.ndarray], ref: str) -> None:
    """Mean of each column and t-statistic of the difference with `ref`, one observation per quarter."""
    print(title)
    for name, a in x.items():
        d = a - x[ref]
        t = d.mean(0) / (d.std(0, ddof=1) / len(d) ** 0.5 + 1e-12)
        print(f"  {name:28s}", "  ".join(f"{m:8.4f} ({u:+5.1f})" for m, u in zip(a.mean(0), t)))


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="Predicted matrices are averaged over seeds")
    p.add_argument("--groups", type=int, default=5, help="Random halves of the universe averaged in each quarter")
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    a = p.parse_args()
    panel = Panel.load(a.panel)
    errors: dict[str, list[float]] = {}
    out: dict[str, list[list[float]]] = {}
    daily: dict[str, list[np.ndarray]] = {}
    first = a.seeds[0]
    for path in sorted(glob.glob(os.path.join(a.runs, f"pilot_cross*_judge_s{first}.json"))):
        with open(path) as f:
            rows = json.load(f)["row"]
        models: dict[str, list[CrossVAE]] = {}
        for arm in a.arms:
            for seed in a.seeds:
                s = torch.load(re.sub(r"_judge_s\d+\.json", f"_{arm}_s{seed}/best.pt", path), map_location="cpu",
                               weights_only=True)
                m = CrossVAE(CrossConfig(**s["cfg"]))
                m.load_state_dict(s["model"])
                models.setdefault(arm, []).append(m.eval())
        for k in rows:
            cfg = models["twin"][0].cfg
            b, u = cross_batch(panel, k, cfg, "cpu"), panel.members(k)
            future, vol = panel.r[k:k + cfg.horizon][:, u], b.vol.double().numpy()
            C = {"pca": pca_correlation(panel, k, cfg).numpy()}
            with torch.no_grad():
                for arm, ms in models.items():
                    C[arm] = torch.stack([m.correlation(b, False)[0].double() for m in ms]).mean(0).numpy()
            C["mix"] = 0.5 * (C["twin"] + C["vaelocal"])
            for name, c in C.items():
                errors.setdefault(name, []).append(dense_nll(torch.tensor(c), b.future).item())
            g = np.random.default_rng(k)
            halves = [np.sort(g.permutation(len(u))[: len(u) // 2]) for _ in range(a.groups)]
            scores: dict[str, list[list[float]]] = {}
            returns: dict[str, list[np.ndarray]] = {}
            for i in halves:
                w = {"equal weight": np.full(len(i), 1 / len(i))}
                w.update({f"{name} {kind}": x for name, c in C.items()
                          for kind, x in weights(c[np.ix_(i, i)], vol[i]).items()})
                for name, x in w.items():
                    r, bal = future[:, i] @ x, realized_balance(x, future[:, i])
                    scores.setdefault(name, []).append([bal["effective_bets"], bal["top_share"], r.std() * 252 ** 0.5])
                    returns.setdefault(name, []).append(r)
            for name, v in scores.items():
                out.setdefault(name, []).append(list(np.mean(v, 0)))
                daily.setdefault(name, []).append(np.stack(returns[name]))
    err = {n: np.array(e)[:, None] for n, e in errors.items()}
    print(f"{len(err['twin'])} separate quarters; (t) = difference with the first line named in each title")
    table("Correlation error, vs twin", err, "twin")
    wins = {n: int((e < err["twin"]).sum()) for n, e in err.items() if n != "twin"}
    print("  quarters better than twin:", wins)
    res = {n: np.array(x) for n, x in out.items()}
    for kind in ("entropy", "minimum variance"):
        table(f"{kind}: balance, top share, volatility; vs twin",
              {n: x for n, x in res.items() if n.endswith(kind)}, f"twin {kind}")
    print("Whole period, mean over the random halves: volatility, largest loss, Sharpe")
    for name, x in daily.items():
        r = np.concatenate(x, 1)
        nav = np.cumprod(1 + r, 1)
        loss = (1 - nav / np.maximum.accumulate(nav, 1)).max(1).mean()
        print(f"  {name:28s} {r.std(1).mean() * 252 ** 0.5:7.2%} {loss:7.1%} "
              f"{(r.mean(1) / r.std(1)).mean() * 252 ** 0.5:6.2f}")


if __name__ == "__main__":
    main()
