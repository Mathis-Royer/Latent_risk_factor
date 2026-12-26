"""Effect of pretraining on the risk forecast, on the portfolios and on the Sharpe ratio (docs/pretraining.md).

Usage:
    python scripts/evaluate_pretraining.py --panel data/panels/top500.npz --seeds 0 1

`none`, `real` and `sim` are read in <root>/final, <root>/after_real and <root>/after_sim. One observation per quarter;
matrices are averaged over seeds. Errors and portfolio scores: lower is better.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.backtest_cash import bill_rate, compare, known_only, load_padded, sharpe, simulate  # noqa: E402
from src.forecast_vae.allocate import realised_directions, risk_split, solve  # noqa: E402
from src.forecast_vae.cross import CrossConfig, CrossVAE, cross_batch, dense_nll, pca_correlation  # noqa: E402
from src.forecast_vae.data import Panel  # noqa: E402

FOLDERS = {"none": "final", "real": "after_real", "sim": "after_sim"}
FOLDS = (2014, 2016, 2018)


class Forecasts:
    """Correlation forecasts of every variant at a date, from the models whose learning years are over."""

    def __init__(self, panel: Panel, root: str, seeds: list[int]) -> None:
        self.panel, self.seeds = panel, seeds
        self.models: dict[tuple[int, str], list[CrossVAE]] = {}
        for fold in FOLDS:
            for kind, folder in FOLDERS.items():
                for arm in ("twin", "vaelocal"):
                    for s in seeds:
                        c = torch.load(f"{root}/{folder}/pilot_cross{fold}_{arm}_s{s}/best.pt", map_location="cpu",
                                       weights_only=True)
                        m = CrossVAE(CrossConfig(**c["cfg"])).eval()
                        m.load_state_dict(c["model"])
                        self.models.setdefault((fold, f"{arm} {kind}"), []).append(m)
        self.cfg = self.models[FOLDS[0], "twin none"][0].cfg

    def matrices(self, k: int, single: bool = False) -> dict[str, torch.Tensor]:
        """Forecast of each variant; with `single`, one entry per seed as well."""
        fold = max(f for f in FOLDS if f + 2 <= int(str(self.panel.dates[k])[:4]))
        b = known_only(self.panel, k, self.cfg)
        out = {"PCA": pca_correlation(self.panel, k, self.cfg).float()}
        with torch.no_grad():
            for (f, name), models in self.models.items():
                if f == fold:
                    C = [m.correlation(b, False)[0] for m in models]
                    out[name] = torch.stack(C).mean(0)
                    if single:
                        out.update({f"{name} s{s}": c for s, c in zip(self.seeds, C)})
        return out

    def weights(self, k: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Balanced portfolio of each variant on the whole universe."""
        b = known_only(self.panel, k, self.cfg)
        rel = b.vol / b.vol.median()
        return self.panel.members(k), {n: solve(C * torch.outer(rel, rel), -rel.log()).numpy()
                                       for n, C in self.matrices(k).items()}


def t_stat(d: np.ndarray) -> float:
    """t-statistic of a mean, one observation per quarter."""
    return float(d.mean() / (d.std(ddof=1) / len(d) ** 0.5))


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", default="data/panels/top500.npz")
    p.add_argument("--root", default="results/fvae")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--no-backtest", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    panel, length = load_padded(a.panel)
    f = Forecasts(panel, a.root, a.seeds)
    err: dict[str, list[float]] = {}
    score: dict[str, list[float]] = {}
    rows = list(range(panel.row("2016-01-01"), length - 62, 63))
    for k in rows:
        b = cross_batch(panel, k, f.cfg, "cpu")
        rel, u = b.vol / b.vol.median(), panel.members(k)
        g = np.random.default_rng(k)
        halves = [np.sort(g.permutation(len(u))[: len(u) // 2]) for _ in range(3)]
        seen = [realised_directions(torch.tensor(panel.r[k:k + 63][:, u[i]])) for i in halves]
        for name, C in f.matrices(k, True).items():
            err.setdefault(name, []).append(dense_nll(C, b.future).item())
            if " s" in name[-3:]:
                continue
            x = [risk_split(solve(C[i][:, i] * torch.outer(rel[i], rel[i]), -rel[i].log()), *d)
                 for i, d in zip(halves, seen)]
            score.setdefault(name, []).append(float(np.mean([float(v - n) for v, n in x])))
    E, P = ({n: np.array(x) for n, x in d.items()} for d in (err, score))
    late = np.array([k >= panel.row("2022-01-01") for k in rows])
    print(f"{len(rows)} quarters {panel.dates[rows[0]]} to {panel.dates[length - 1]}, seeds {a.seeds}")
    print(f"{'':16s}{'error':>8s}{'vs vaelocal none':>18s}{'wins':>6s}{'vs own twin':>13s}{'2022 on':>9s}"
          f"{'portfolio score':>17s}{'vs vaelocal none':>18s}")
    for n in P:
        own = E[n] - E.get(n.replace("vaelocal", "twin"), E[n])
        d, q = E[n] - E["vaelocal none"], P[n] - P["vaelocal none"]
        tell = [f"{x.mean():+.4f} ({t_stat(x):+.1f})" if x.any() else "-" for x in (d, own, q)]
        print(f"{n:16s}{E[n].mean():8.4f}{tell[0]:>18s}{int((d < 0).sum()):6d}{tell[1]:>16s}{E[n][late].mean():8.4f}"
              f"{P[n].mean():15.3f}{tell[2]:>18s}")
    print("each seed alone, vaelocal pretrained minus vaelocal without:")
    for kind in ("real", "sim"):
        x = [E[f"vaelocal {kind} s{s}"] - E[f"vaelocal none s{s}"] for s in a.seeds]
        print(f"  {kind}: " + ", ".join(f"{d.mean():+.4f} ({t_stat(d):+.1f})" for d in x))
    if a.no_backtest:
        return
    s = panel.row("2016-03-15")
    raw = simulate(panel, f, s, length)[0]  # type: ignore[arg-type]
    rf = bill_rate("data/external", panel.dates)[s:length]
    print("\nFully invested, costs paid, 2016-03 to 2026-12")
    for n, r in raw.items():
        nav = np.cumprod(1 + r)
        d, lo, hi = compare(r - rf, raw["vaelocal none"] - rf)
        print(f"{n:16s} return {nav[-1] ** (252 / len(r)) - 1:6.1%} vol {r.std() * 252 ** 0.5:6.1%} loss "
              f"{(1 - nav / np.maximum.accumulate(nav)).max():6.1%} Sharpe {float(sharpe(r - rf)):5.2f} | "
              f"against vaelocal none {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
