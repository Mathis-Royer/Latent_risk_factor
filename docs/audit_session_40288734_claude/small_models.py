"""Can a small readable model do what the network does? Same panel, years, choice dates and loss as the audited runs.

    python docs/audit_session_40288734_claude/small_models.py FOLD PANEL FOLDER_OF_MATRICES [PANEL FOLDER ...]

linear_refit   the audited linear model, fitted here (checks this trainer)
neighbours     linear model + past links averaged over neighbours, the neighbours being a linear function of past links
latent_layer   linear model + the "latent" layer and the damping of small links, without network
Their matrices are stored next to those of matrices.py: run errors.py and books.py on the folder afterwards.
"""

import os
import sys

import numpy as np
import torch
from torch import nn

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]

from shared import files  # noqa: E402
from scripts.backtest_cash import load_padded  # noqa: E402
from src.forecast_vae.cross import (N_KERNELS, N_LINKS, CrossBatch, CrossConfig, CrossVAE, cross_batch,  # noqa: E402
                                    dense_nll)
from src.forecast_vae.data import Panel  # noqa: E402

HOLD = 63
LINEAR = CrossConfig(use_encoder=False)


class Neighbours(CrossVAE):
    """Linear model that also averages the five-year links over readable neighbourhoods."""

    def __init__(self, heads: int = 4) -> None:
        super().__init__(LINEAR)
        start = torch.zeros(heads, N_LINKS)
        start[:, 3] = 3 + 0.5 * torch.arange(heads)
        self.who = nn.Parameter(start)
        self.size = nn.Parameter(torch.full((heads,), 2.0))
        self.share = nn.Parameter(torch.full((heads,), -1.0))

    def correlation(self, b: CrossBatch, sample: bool, code: None = None,  # type: ignore[override]
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same formula as the audited linear model, with the averaged links added to the mix."""
        near = torch.softmax(torch.einsum("nml,hl->hnm", b.links, self.who), -1)
        smooth = near @ b.kernels[3] @ near.transpose(1, 2)
        d = torch.diagonal(smooth, dim1=1, dim2=2).clamp(min=1e-6).rsqrt() * torch.sigmoid(self.size)[:, None]
        smooth = smooth * d[:, :, None] * d[:, None]
        w = torch.softmax(torch.cat([self.mix, self.share]), 0)
        style = nn.functional.normalize(self.skip_style(b.scalars), dim=1)
        past = torch.cat([w[:N_KERNELS], w[N_KERNELS + 2:]])
        R = torch.einsum("h,hij->ij", past, torch.cat([b.kernels, smooth])) + w[N_KERNELS] * style @ style.T
        c = torch.sigmoid(self.skip_strength(b.scalars)[:, 0])
        beta = torch.tanh(torch.atanh(b.beta) + self.skip_beta(b.scalars)[:, 0]).clamp(-0.98, 0.98)
        s = c * (1 - beta ** 2).sqrt()
        C = torch.outer(beta, beta) + R * torch.outer(s, s)
        return C - torch.diag(torch.diagonal(C)) + torch.eye(len(C)), torch.zeros(1), style


def fit(m: CrossVAE, steps: int, train: list[CrossBatch], choice: list[CrossBatch], g: np.random.Generator) -> CrossVAE:
    """Adam with a falling learning rate; the version kept is the best on the choice dates, as in the audited runs."""
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-2, weight_decay=1e-3)
    fall = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, kept = np.inf, m.state_dict()
    for i in range(steps + 1):
        if i % 50 == 0:
            with torch.no_grad():
                v = np.mean([dense_nll(m.correlation(b, False)[0], b.future).item() for b in choice])
            if v < best:
                best, kept = v, {n: x.clone() for n, x in m.state_dict().items()}
        opt.zero_grad()
        total = torch.zeros((), dtype=torch.float64)
        for j in g.choice(len(train), 2, replace=False):
            C, kl, _ = m.correlation(train[j], True)
            total = total + (dense_nll(C, train[j].future) + 0.01 * kl.sum() / (len(C) * HOLD)) / 2
        total.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        fall.step()
    m.load_state_dict(kept)
    return m.eval()


def main() -> None:
    """Fit the three models of one fold, then store their forecasts for the quarters of this fold."""
    fold = int(sys.argv[1])
    torch.set_num_threads(2)
    torch.manual_seed(0)
    g, panel = np.random.default_rng(0), Panel.load("data/panels/partial500.npz")
    first, end, stop = (panel.row(f"{y}-01-01") for y in (2004, fold, fold + 2))
    rows = np.linspace(max(504, first), end - HOLD - 1, 110).astype(int)
    train = [cross_batch(panel, int(k), LINEAR, "cpu", np.sort(g.choice(panel.members(int(k)), 256, replace=False)))
             for k in rows]
    choice = [cross_batch(panel, int(k), LINEAR, "cpu") for k in np.linspace(end, stop - HOLD, 16).astype(int)]
    models = {"linear_refit": fit(CrossVAE(LINEAR), 700, train, choice, g)}
    layered = CrossVAE(CrossConfig(use_encoder=False, bottleneck=20, local_links=True))
    for name, m in (("neighbours", Neighbours()), ("latent_layer", layered)):
        m.load_state_dict(models["linear_refit"].state_dict(), strict=False)
        models[name] = fit(m, 450, train, choice, g)
    print(fold, {n: sum(p.numel() for p in m.parameters()) for n, m in models.items()}, "parameters", flush=True)
    for path, folder in zip(sys.argv[2::2], sys.argv[3::2]):
        panel, _ = load_padded(path)
        for f in files(folder):
            if int(np.load(f)["fold"]) == fold:
                b = cross_batch(panel, int(f.split("_")[-1][:-4]), LINEAR, "cpu")
                with torch.no_grad():
                    C = {"C_" + n: m.correlation(b, False)[0].numpy() for n, m in models.items()}
                np.savez(f.replace("q_", "small_"), **C)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
