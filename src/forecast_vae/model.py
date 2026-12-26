"""Conditional VAE whose decoder is a factor risk model of FUTURE returns.

Encoder  q(z_i | past prices of stock i, market): one Gaussian latent per stock.
Decoder  p(R_future | z) = N(0, S C S), C = corr(B F B' + D), B = [market, linear(z)], S = volatility.
The integral over daily factor returns is exact, so nll + kl is a true negative ELBO per stock-day (beta = 1).
"""

from dataclasses import dataclass

import torch
from torch import nn

from src.forecast_vae.data import N_CHANNELS, N_SCALARS, Batch


@dataclass(frozen=True)
class ForecastVAEConfig:
    """Architecture and target of one model."""

    window: int = 504
    horizon: int = 63
    est_window: int = 252
    n_factors: int = 10
    n_latent: int = 16
    n_pca: int = 0
    width: int = 64
    n_blocks: int = 4
    dropout: float = 0.1
    use_encoder: bool = True  # False = linear twin: same inputs, loss and decoder, no network
    freeze_encoder: bool = False  # True = control arm: random encoder, trained read-out


class _Block(nn.Module):
    """Residual convolution that halves the time axis. GroupNorm: a batch is one correlated cross-section."""

    def __init__(self, c_in: int, c_out: int, dropout: float) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(c_in, c_out, 7, stride=2, padding=3), nn.GroupNorm(8, c_out), nn.GELU(),
                                  nn.Dropout(dropout), nn.Conv1d(c_out, c_out, 7, padding=3), nn.GroupNorm(8, c_out))
        self.skip = nn.Conv1d(c_in, c_out, 1, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(N, c_in, T) -> (N, c_out, T / 2)."""
        return nn.functional.gelu(self.body(x) + self.skip(x))


class ForecastVAE(nn.Module):
    """Price-only VAE with a linear skip from the scalar features to the exposures."""

    def __init__(self, cfg: ForecastVAEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.skip = nn.Linear(N_SCALARS, cfg.n_factors)
        self.vol_skip = nn.Linear(N_SCALARS, 1)
        nn.init.zeros_(self.vol_skip.weight)
        nn.init.zeros_(self.vol_skip.bias)
        if cfg.use_encoder:
            w = cfg.width
            self.stem = nn.ModuleList([nn.Conv1d(N_CHANNELS, w, k, padding=k // 2) for k in (5, 21, 63)])
            sizes = [3 * w] + [w * 2] * cfg.n_blocks
            self.blocks = nn.Sequential(*[_Block(a, b, cfg.dropout) for a, b in zip(sizes[:-1], sizes[1:])])
            self.fuse = nn.Sequential(nn.Linear(4 * w + N_SCALARS, 2 * w), nn.GELU(), nn.Dropout(cfg.dropout))
            self.mu, self.log_var = nn.Linear(2 * w, cfg.n_latent), nn.Linear(2 * w, cfg.n_latent)
            if cfg.freeze_encoder:
                for p in self.parameters():
                    p.requires_grad_(False)
                for p in [*self.skip.parameters(), *self.vol_skip.parameters()]:
                    p.requires_grad_(True)
            self.load = nn.Linear(cfg.n_latent, cfg.n_factors, bias=False)
            self.vol_load = nn.Linear(cfg.n_latent, 1, bias=False)
            nn.init.normal_(self.load.weight, std=1.0)  # 0.1 let the linear skip hide the network
            nn.init.zeros_(self.vol_load.weight)

    def encode(self, b: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and log-variance of the latent, both (N, n_latent)."""
        h = nn.functional.gelu(torch.cat([c(b.path) for c in self.stem], 1))
        h = self.blocks(h)
        h = self.fuse(torch.cat([h.mean(-1), h.amax(-1), b.scalars], 1))
        return self.mu(h), self.log_var(h).clamp(-8, 4)

    def exposures(self, b: Batch, sample: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Exposures, log volatility correction and KL per latent dimension.

        :param b (Batch): Inputs
        :param sample (bool): Draw z (training) instead of using its mean

        :return B (torch.Tensor): (N, 1 + n_pca + n_factors)
        :return log_mult (torch.Tensor): (N,) log multiplier of the past volatility
        :return kl (torch.Tensor): (n_latent,) KL summed over stocks
        """
        learned, log_mult = self.skip(b.scalars), self.vol_skip(b.scalars)[:, 0]
        kl = torch.zeros(1, device=learned.device)
        if self.cfg.use_encoder:
            mu, lv = self.encode(b)
            z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if sample else mu
            learned = learned + self.load(z)
            log_mult = log_mult + self.vol_load(z)[:, 0]
            kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(0)
        return torch.cat([b.beta, b.pca, learned], 1), log_mult.clamp(-1.5, 1.5), kl


def factor_model(B: torch.Tensor, past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Turn exposures into a unit-diagonal factor covariance using past returns only.

    :param B (torch.Tensor): Raw exposures (N, K)
    :param past (torch.Tensor): Devolatilized past returns (est_window, N)

    :return L (torch.Tensor): Exposures scaled to unit total variance (N, K)
    :return F (torch.Tensor): Factor covariance (K, K)
    :return D (torch.Tensor): Specific variances (N,)
    """
    n, k = B.shape
    eye = torch.eye(k, device=B.device, dtype=B.dtype)
    B = B / (B.pow(2).mean(0, keepdim=True).sqrt() + 1e-4)
    f = torch.linalg.solve(B.T @ B / n + 1e-3 * eye, (past @ B / n).T).T
    F = f.T @ f / len(f) + 1e-4 * eye
    D = (past - f @ B.T).pow(2).mean(0).clamp(min=0.05)
    q = ((B @ F) * B).sum(1).add(D).rsqrt()
    return B * q[:, None], F, D * q ** 2


def gaussian_nll(L: torch.Tensor, F: torch.Tensor, D: torch.Tensor, log_mult: torch.Tensor,
                 y: torch.Tensor) -> torch.Tensor:
    """Exact NLL per stock-day (constant dropped) of y ~ N(0, S (L F L' + D) S), S = exp(log_mult)."""
    x = y * torch.exp(-log_mult)
    LD = L / D[:, None]
    M = torch.linalg.inv(F) + L.T @ LD
    M = 0.5 * (M + M.T)
    logdet = torch.logdet(M) + torch.logdet(F) + D.log().sum() + 2 * log_mult.sum()
    p = x @ LD
    quad = (x ** 2 / D).sum(1) - (p * torch.linalg.solve(M, p.T).T).sum(1)
    return 0.5 * (logdet + quad.mean()) / len(D)


def loss_terms(model: ForecastVAE, b: Batch, sample: bool) -> dict[str, torch.Tensor]:
    """
    Loss parts for one date. nll + kl is the negative ELBO per stock-day.

    :param model (ForecastVAE): Model
    :param b (Batch): One cross-section
    :param sample (bool): Sample z

    :return terms (dict): nll, kl, kl_dim (per latent, per stock), vol_ratio (realized / predicted variance)
    """
    B, log_mult, kl = model.exposures(b, sample)
    # Small solves run on the CPU in double precision: exact, and unsupported on some GPUs.
    L, F, D = factor_model(B.cpu().double(), b.past.cpu().double())
    lm, y = log_mult.cpu().double(), b.future.cpu().double()
    n = y.shape[1]
    ratio = (y * torch.exp(-lm)).pow(2).mean().detach()
    return {"nll": gaussian_nll(L, F, D, lm, y), "kl": kl.sum().cpu().double() / (n * y.shape[0]),
            "kl_dim": kl.detach().cpu() / n, "vol_ratio": ratio}


def covariance(model: ForecastVAE, b: Batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Daily factor form (L, F, D) of the predicted covariance, in return units."""
    with torch.no_grad():
        B, log_mult, _ = model.exposures(b, False)
        L, F, D = factor_model(B.cpu().double(), b.past.cpu().double())
        s = (b.vol * torch.exp(log_mult)).cpu().double()
    return L * s[:, None], F, D * s ** 2
