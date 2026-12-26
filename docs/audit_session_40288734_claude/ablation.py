"""Which part of the frozen network carries its advantage? One part is switched off at a time, nothing is retrained.

    python docs/audit_session_40288734_claude/ablation.py [PART PARTS OUT.npz]      (then: ablation.py show OUT*.npz)

Reads the audited final models (three repetitions averaged) on the 43 quarters of data/panels/top500.npz.
"""

import copy
import os
import sys
from dataclasses import replace

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]

from matrices import FOLDS, HOLD, load, path_of  # noqa: E402
from shared import compare, loss  # noqa: E402
from scripts.backtest_cash import load_padded  # noqa: E402
from src.forecast_vae.cross import CrossConfig, CrossVAE, cross_batch  # noqa: E402
from src.forecast_vae.data import Panel  # noqa: E402


class Fixed(torch.nn.Module):
    """Answers the same thing whatever the market state."""

    def __init__(self, value: torch.Tensor) -> None:
        super().__init__()
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (..., d) -> value repeated."""
        return self.value.expand(*x.shape[:-1], -1)


def versions(m: CrossVAE, states: torch.Tensor) -> dict[str, CrossVAE]:
    """The network, and copies with one part switched off; states are market states of the learning years."""
    names = ("full", "without learned neighbours", "without reaction to the market state",
             "without correction of the market link", "without any per-stock correction", "small links kept whole",
             "latent layer: 20 first directions passed unchanged", "without latent layer")
    v = {n: copy.deepcopy(m) for n in names}
    v[names[1]].load_mix.data.fill_(-30.0)
    v[names[2]].load_state = Fixed(m.load_state(states).mean(0))  # type: ignore[assignment]
    for n, parts in ((names[3], ("load_beta",)), (names[4], ("load_beta", "load_style", "load_strength"))):
        for part in parts:
            torch.nn.init.zeros_(getattr(v[n], part).weight)
    v[names[5]].load_local.data.fill_(20.0)
    v[names[6]].load_spectrum = Fixed(torch.tensor([20.0, -4.0, 0.0]))  # type: ignore[assignment]
    v[names[7]].cfg = replace(m.cfg, bottleneck=0)
    return v


@torch.no_grad()
def run(part: int, parts: int, out: str) -> None:
    """Loss of every version on one share of the quarters."""
    torch.set_num_threads(2)
    panel, days = load_padded("data/panels/top500.npz")
    cfg, cache, E, row = CrossConfig(), {}, {}, []

    def models(p: Panel, fold: int) -> list[dict[str, CrossVAE]]:
        k = np.linspace(p.row("2004-06-01"), p.row(f"{fold}-01-01") - HOLD, 24).astype(int)
        states = torch.stack([cross_batch(p, int(i), cfg, "cpu").state for i in k])
        return [versions(load(path_of("network", fold, s)), states) for s in range(3)]
    for i, k in enumerate(range(panel.row("2016-01-01"), days - HOLD + 1, HOLD)):
        if i % parts != part:
            continue
        fold = max(f for f in FOLDS if f + 2 <= int(str(panel.dates[k])[:4]))
        cache[fold] = cache.get(fold) or models(panel, fold)
        b = cross_batch(panel, k, cfg, "cpu")
        row.append(i)
        for n in cache[fold][0]:
            C = np.mean([v[n].correlation(b, False)[0].numpy() for v in cache[fold]], 0)
            E.setdefault(n, []).append(loss(C, b.future.numpy()))
    np.savez(out, row=row, **{n: np.array(e) for n, e in E.items()})  # type: ignore[arg-type]


def show(paths: list[str]) -> None:
    """Merge the shares and print each version against the full network."""
    z = [np.load(p) for p in paths]
    order = np.argsort(np.concatenate([a["row"] for a in z]))
    for n in z[0].files:
        if n != "row":
            e = np.concatenate([a[n] for a in z])[order]
            full = np.concatenate([a["full"] for a in z])[order]
            print(f"{n:52s}{e.mean():.4f}  {compare(e - full) if n != 'full' else ''}")


if __name__ == "__main__":
    if sys.argv[1] == "show":
        show(sys.argv[2:])
    else:
        run(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
