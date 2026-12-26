"""Audit rebalance orders separately from weights already held. Dates match the cash protocol."""

import json
from pathlib import Path

import numpy as np
import torch

from scripts.backtest_cash import HOLD, SLEEVES, load_padded
from scripts.evaluate_pretraining import Forecasts
from src.forecast_vae.allocate import solve
from src.forecast_vae.cross import cross_batch


@torch.no_grad()
def main() -> None:
    """Identify stale orders and compare solver step counts on the original timeline."""
    torch.set_num_threads(3)
    path = "data/panels/top500.npz"
    p, length = load_padded(path)
    f = Forecasts(p, "results/fvae", [0, 1, 2])
    z = np.load(path)
    raw = z["returns"]
    last = np.where(np.isfinite(raw), np.arange(length)[:, None], -1).max(0)
    meta = Path("data/tiingo_v2/tiingo_meta/ticker_to_permno.json")
    mapping = {v: k for k, v in json.loads(meta.read_text()).items()}
    names = np.array([mapping[v] for v in z["permno"]])
    step = HOLD // SLEEVES
    start = p.row("2023-01-01")
    previous: dict[tuple[str, int], np.ndarray] = {}
    stats: dict[str, list[list[float]]] = {}
    for j, k in enumerate(range(start - 2*step, length, step)):
        u = p.members(k)
        b = cross_batch(p, k, f.cfg, "cpu")
        rel = b.vol / b.vol.median()
        # Last finite observation is a retrospective diagnostic, never used to set weights.
        ended = last[u] < k-1
        for arm in ("twin none", "vaelocal none"):
            c = torch.stack([model.correlation(b, False)[0] for model in f.models[2018, arm]]).mean(0)
            sigma = c * torch.outer(rel, rel)
            w = solve(sigma, -rel.log())
            alt = solve(sigma, -rel.log(), steps=240)
            full = np.zeros(len(last))
            full[u] = w.numpy()
            old = previous.get((arm, j % SLEEVES), np.zeros_like(full))
            if k >= start:
                buy = np.maximum(0, full[u] - old[u])
                stale = buy[ended].sum()
                if stale > .001:
                    print(p.dates[k], arm, "stale sleeve purchases",
                          [(str(n), round(float(q), 4)) for n, q in zip(names[u][ended], buy[ended]) if q > .0001])
                stats.setdefault(arm, []).append([ended.sum(), stale, float((w > .0499).sum()),
                                                  float((w-alt).abs().sum()/2), float(w.square().sum().reciprocal())])
            full *= (1 + p.r[k:min(k+HOLD, length)].astype(float)).prod(0)
            previous[arm, j % SLEEVES] = full / full.sum()
    for arm, x in stats.items():
        a = np.array(x)
        print(arm, "dates, dates with ended names, dates buying >10bp of ended names, maximum buy share of sleeve",
              len(a), sum(a[:, 0] > 0), sum(a[:, 1] > .001), a[:, 1].max())
        print("means: count near cap, half L1 vs 240 steps, effective names", a[:, 2:].mean(0))


if __name__ == "__main__":
    main()
