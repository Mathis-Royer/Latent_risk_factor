"""The estimators every model has to beat: nothing is learned, they read the past through one window."""

import torch

from src.risknet.data import Batch
from src.risknet.model import linalg_device, main_directions


def _past(b: Batch, days: int) -> torch.Tensor:
    z = b.e[:, -days:]
    z = z - z.mean(1, keepdim=True)
    return z / (z.pow(2).sum(1, keepdim=True).sqrt() + 1e-6)


def pca(b: Batch, rank: int, days: int) -> torch.Tensor:
    """Principal components: `rank` common risks, the rest is specific to each stock (B, n, n)."""
    z = _past(b, days)
    lam, v = main_directions(z.transpose(1, 2) @ z, rank)
    C = (v * lam[:, None]) @ v.transpose(1, 2)
    return C - torch.diag_embed(torch.diagonal(C, dim1=1, dim2=2)) + torch.eye(C.shape[1], device=C.device)


def shrinkage(b: Batch, days: int) -> torch.Tensor:
    """Quadratic-inverse shrinkage of the eigenvalues (Ledoit and Wolf, 2022), rescaled to a unit diagonal."""
    out = []
    for z in _past(b, days).to(linalg_device(b.e)):
        n, p = len(z) - 1, z.shape[1]
        c = p / n
        lam, vec = torch.linalg.eigh(z.T @ z)
        lam, vec = lam.clamp(min=0).double(), vec.double()
        h = min(c ** 2, 1 / c ** 2) ** 0.35 / p ** 0.35
        inv = 1 / lam[max(0, p - n):].clamp(min=1e-9)
        L = inv[:, None].expand(-1, len(inv))
        gap = L - L.T
        den = gap ** 2 + (h * L) ** 2
        theta, conj = (L * gap / den).mean(0), (h * L * L / den).mean(0)
        size = theta ** 2 + conj ** 2
        if p <= n:
            new = 1 / ((1 - c) ** 2 * inv + 2 * c * (1 - c) * inv * theta + c ** 2 * inv * size)
        else:
            new = torch.cat([(1 / ((c - 1) * inv.mean())).expand(p - n), 1 / (inv * size)])
        S = (vec * new) @ vec.T
        s = torch.diagonal(S).rsqrt()
        out.append((S * s[:, None] * s).float())
    return torch.stack(out).to(b.e.device)
