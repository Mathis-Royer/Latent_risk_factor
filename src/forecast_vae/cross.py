"""Cross-sectional VAE: reads all the stocks of a date together and outputs one coherent correlation matrix.

Inputs: how stocks moved together in the past, at several horizons (kernels), plus per-stock ranks and a market state.
Encoder: stocks attend to each other, biased by their past links, and give one Gaussian latent per stock.
Decoder: C = b b' + s s' * R, where R mixes past kernels, a style kernel and kernels smoothed over learned neighbours.
Every term is positive semi-definite and the diagonal is one, so C is always a valid correlation matrix.
The linear twin uses the same kernels, features and loss with constant mixing weights and linear maps.

With `bottleneck` = K > 0 nothing reaches the decoder except K latent exposures per stock and one variance per latent:
z_ik ~ N(m_k u_ik, s_k^2), C = z F z' + specific risk, where u are the main directions of the encoder's matrix. The KL
term switches off the latents that do not pay for themselves; those left are the risks the model uses.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from src.forecast_vae.data import N_SCALARS, Panel
from src.forecast_vae.model import factor_model

N_KERNELS = 9
N_LINKS = N_KERNELS + 2
N_STATE = 6
LONG = 1260


@dataclass(frozen=True)
class CrossConfig:
    """Architecture and target of one model."""

    window: int = 504  # history every date must have
    horizon: int = 63
    est_window: int = 252
    n_style: int = 8
    n_latent: int = 16
    width: int = 32
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    use_encoder: bool = True  # False = linear twin
    freeze_encoder: bool = False  # True = control arm: random attention, trained read-out
    stock_latent: bool = True  # sample the per-stock latent that steers the attention; False = plain network
    bottleneck: int = 0  # K latent risks through which everything must pass; 0 = no bottleneck
    local_links: bool = False  # with a bottleneck: keep the remaining small links, apart from the K risks


@dataclass
class CrossBatch:
    """One date. Everything but `future` is known at the open of row k."""

    kernels: torch.Tensor  # (N_KERNELS, N, N) past correlations, market removed
    links: torch.Tensor  # (N, N, N_LINKS) the same plus volatility and lead-lag links, rescaled
    scalars: torch.Tensor  # (N, N_SCALARS)
    state: torch.Tensor  # (N_STATE,) market-wide situation
    beta: torch.Tensor  # (N,) past correlation with the market
    vol: torch.Tensor  # (N,) volatility forecast
    future: torch.Tensor  # (horizon, N) future returns, each stock scaled to unit variance


def _corr(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(0)
    x = x / (x.pow(2).sum(0).sqrt() + 1e-6)
    return x.T @ x


def _residual(e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove the equal-weight market from each column."""
    e = e / (e.pow(2).mean(0).sqrt() + 1e-6)
    f = e.mean(1)
    f = f / (f.pow(2).mean().sqrt() + 1e-6)
    return e - torch.outer(f, f @ e / len(f)), f


def _low_rank(c: torch.Tensor, k: int) -> torch.Tensor:
    lam, v = torch.linalg.eigh(c.double().cpu() if c.device.type == "mps" else c.double())
    v = v[:, -k:]
    return ((v * lam[-k:]) @ v.T).to(c.device, torch.float32)


def cross_batch(panel: Panel, k: int, cfg: CrossConfig, device: str, stocks: np.ndarray | None = None) -> CrossBatch:
    """
    Build one date.

    :param panel (Panel): Data
    :param k (int): Date row
    :param cfg (CrossConfig): Horizons
    :param device (str): Where to compute
    :param stocks (np.ndarray | None): Columns to use; default: the universe at k

    :return batch (CrossBatch): Inputs known before row k, target from row k on
    """
    assert cfg.window <= k <= panel.T - cfg.horizon, "date outside the usable range"
    u = panel.members(k) if stocks is None else stocks
    w, n = cfg.est_window, len(u)
    r = panel.r[k - 504:k][:, u]
    past = panel.e[k - w:k][:, u]
    past = past / np.sqrt((past ** 2).mean(0) + 1e-9)
    f = past.mean(1)
    f = f / np.sqrt((f ** 2).mean() + 1e-12)
    beta = past.T @ f / w
    m = panel.market[k - 504:k]
    scalars = panel._scalars(k, u, r, m, beta, past, f)
    vol = np.sqrt(0.5 * panel.ewma[k, u] + 0.5 * ((r[-252:] ** 2).mean(0) + 1e-8))

    e = torch.tensor(panel.e[max(0, k - LONG):k][:, u], device=device)
    q, mkt = _residual(e)
    q1 = _residual(e[-w:])[0]
    weeks = q[len(q) % 5:].reshape(-1, 5, n).sum(1)
    c1, cl = _corr(q1), _corr(q)
    kern = torch.stack([c1, _corr(q1[-63:]), _corr(q[-2 * w:-w]), cl, _corr(weeks),
                        _corr(q[mkt < torch.quantile(mkt, 0.1)]), _low_rank(c1, 10), _low_rank(cl, 10),
                        _low_rank(cl, 30)])
    lead = q1[1:].T @ q1[:-1] / (w - 1)
    links = torch.cat([kern, torch.stack([_corr(q1.abs()), 0.5 * (lead + lead.T)])]).permute(1, 2, 0)
    lv = [np.log(m[-a:].std() + 1e-6) for a in (21, 63, 252)]
    e63 = e[-63:] / (e[-63:].pow(2).mean(0).sqrt() + 1e-6)
    state = torch.tensor([lv[2] + 4.6, lv[0] - lv[2], lv[1] - lv[2], float(m[-63:].sum()) * 5,
                          float(e63.mean(1).pow(2).mean()) * 3 - 1, float(c1.pow(2).mean().sqrt()) * 10 - 1])

    y = torch.tensor(panel.r[k:k + cfg.horizon][:, u] / vol, device=device)
    y = (y / (y.pow(2).mean(0).sqrt() + 1e-3)).clamp(-5, 5)

    def t(a: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)

    return CrossBatch(kern, links * 5, t(scalars), state.float().to(device), t(beta).clamp(-0.95, 0.95), t(vol), y)


class _Attention(nn.Module):
    """Stocks exchange messages; who listens to whom depends on their past links."""

    def __init__(self, w: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.norm, self.norm2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.qkv, self.out = nn.Linear(w, 3 * w), nn.Linear(w, w)
        self.mlp = nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * w, w))

    def forward(self, h: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        """h (N, w), bias (heads, N, N) -> (N, w)."""
        n, w = h.shape
        q, k, v = self.qkv(self.norm(h)).reshape(n, 3, self.heads, -1).permute(1, 2, 0, 3)
        a = torch.softmax(q @ k.transpose(1, 2) / q.shape[-1] ** 0.5 + bias, -1)
        h = h + self.out((a @ v).transpose(0, 1).reshape(n, w))
        return h + self.mlp(self.norm2(h))


class CrossVAE(nn.Module):
    """The linear twin, plus (when use_encoder) corrections computed from the whole cross-section."""

    def __init__(self, cfg: CrossConfig) -> None:
        super().__init__()
        self.cfg = cfg
        # Mixing weights: past kernels, style kernel, "no link".
        self.mix = nn.Parameter(torch.zeros(N_KERNELS + 2))
        self.skip_style = nn.Linear(N_SCALARS, cfg.n_style, bias=False)
        self.skip_beta = nn.Linear(N_SCALARS, 1)
        self.skip_strength = nn.Linear(N_SCALARS, 1)
        for layer in (self.skip_beta, self.skip_strength):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.skip_strength.bias, 2.0)
        if cfg.bottleneck:
            last = nn.Linear(16, 3)
            nn.init.zeros_(last.weight)
            last.bias.data = torch.tensor([3.0, -1.2, 0.0])
            self.load_spectrum = nn.Sequential(nn.Linear(2 + N_STATE, 16), nn.Tanh(), last)
            if cfg.local_links:
                self.load_local = nn.Parameter(torch.tensor(1.0))
        if not cfg.use_encoder:
            return
        w, h = cfg.width, cfg.n_heads
        self.embed = nn.Sequential(nn.Linear(N_SCALARS, w), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(w, w))
        self.pair = nn.Sequential(nn.Linear(N_LINKS, w), nn.GELU(), nn.Linear(w, h * (cfg.n_layers + 1)))
        self.layers = nn.ModuleList([_Attention(w, h, cfg.dropout) for _ in range(cfg.n_layers)])
        self.mu, self.log_var = nn.Linear(w, cfg.n_latent), nn.Linear(w, cfg.n_latent)
        nn.init.constant_(self.log_var.bias, -2.0)
        self.sharp = nn.Linear(cfg.n_latent, 2 * h * 8, bias=False)
        if cfg.freeze_encoder:
            for name, p in self.named_parameters():
                p.requires_grad_(name.startswith(("mix", "skip")))
        self.load_amp = nn.Linear(cfg.n_latent, h)
        self.load_style = nn.Linear(cfg.n_latent, cfg.n_style, bias=False)
        self.load_beta = nn.Linear(cfg.n_latent, 1, bias=False)
        self.load_strength = nn.Linear(cfg.n_latent, 1, bias=False)
        state_out = nn.Linear(16, N_KERNELS + 2 + h)
        for layer in (self.load_amp, self.load_style, self.load_beta, self.load_strength, state_out):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(state_out.bias)
        self.load_state = nn.Sequential(nn.Linear(N_STATE, 16), nn.Tanh(), state_out)
        nn.init.zeros_(self.load_amp.bias)
        # Smoothed kernels start almost absent: the model begins as its linear twin.
        self.load_mix = nn.Parameter(torch.full((h,), -4.0))

    def read(self, b: CrossBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """What the encoder knows of each stock (N, width), and the link biases of every attention head (., N, N)."""
        heads = self.cfg.n_heads
        h, bias = self.embed(b.scalars), self.pair(b.links).permute(2, 0, 1)
        for i, layer in enumerate(self.layers):
            h = layer(h, bias[i * heads:(i + 1) * heads])
        return h, bias

    def correlation(self, b: CrossBatch, sample: bool, code: tuple[torch.Tensor, torch.Tensor] | None = None,
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predicted correlation matrix.

        :param b (CrossBatch): One date
        :param sample (bool): Draw the latent (training) instead of using its mean
        :param code (tuple | None): Output of read(b), when already computed

        :return C (torch.Tensor): (N, N), unit diagonal, positive definite
        :return kl (torch.Tensor): (n_latent,) KL summed over stocks
        :return z (torch.Tensor): (N, n_latent or bottleneck) latent representation; empty for the twin
        """
        cfg = self.cfg
        style, dbeta, strength = self.skip_style(b.scalars), self.skip_beta(b.scalars), self.skip_strength(b.scalars)
        logits, kernels = self.mix, [b.kernels]
        kl, z = torch.zeros(1, device=style.device), style[:, :0]
        if cfg.use_encoder:
            h, bias = code or self.read(b)
            mu, lv = self.mu(h), self.log_var(h).clamp(-8, 4)
            z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if sample and cfg.stock_latent else mu
            if cfg.stock_latent:
                kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(0)
            style = style + self.load_style(z)
            dbeta, strength = dbeta + self.load_beta(z), strength + self.load_strength(z)
            q, k = self.sharp(z).reshape(len(z), 2, cfg.n_heads, 8).permute(1, 2, 0, 3)
            near = torch.softmax(q @ k.transpose(1, 2) / 8 ** 0.5 + bias[-cfg.n_heads:], -1)
            smooth = near @ b.kernels[3] @ near.transpose(1, 2)
            d = torch.diagonal(smooth, dim1=1, dim2=2).clamp(min=1e-6).rsqrt()
            amp = torch.sigmoid(self.load_amp(z)).T * d
            kernels.append(smooth * amp[:, :, None] * amp[:, None, :])
            logits = torch.cat([logits, self.load_mix]) + self.load_state(b.state)
        style = nn.functional.normalize(style, dim=1)
        weights = torch.softmax(logits, 0)
        order = [*range(N_KERNELS), *range(N_KERNELS + 2, len(weights))]
        R = torch.einsum("h,hij->ij", weights[order], torch.cat(kernels)) + weights[N_KERNELS] * style @ style.T
        c = torch.sigmoid(strength[:, 0])
        R = R * torch.outer(c, c)
        beta = torch.tanh(torch.atanh(b.beta) + dbeta[:, 0]).clamp(-0.98, 0.98)
        s = (1 - beta ** 2).sqrt()
        C = torch.outer(beta, beta) + R * torch.outer(s, s)
        if cfg.bottleneck:
            z, var, kl, rest = self.latent_risks(C, b.state, sample)
            C = (z * var) @ z.T
            if cfg.local_links:
                C = C + torch.sigmoid(self.load_local) * rest
            size = torch.diagonal(C).clamp(min=1e-9)
            shrink = (0.97 / size).clamp(max=1).sqrt()
            C = C * torch.outer(shrink, shrink)
        # The diagonal is completed to one: the missing part is risk specific to each stock.
        return C - torch.diag(torch.diagonal(C)) + torch.eye(len(C), device=C.device), kl, z

    def latent_risks(self, C: torch.Tensor, state: torch.Tensor,
                     sample: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compress the encoder's matrix into K exposures per stock.

        :param C (torch.Tensor): Matrix built by the encoder (N, N)
        :param state (torch.Tensor): Market state (N_STATE,)
        :param sample (bool): Draw the exposures instead of using their mean

        :return z (torch.Tensor): Exposures (N, K), strongest risk first, prior N(0, 1)
        :return var (torch.Tensor): Variance of each latent risk (K,)
        :return kl (torch.Tensor): KL per latent, summed over stocks (K,)
        :return rest (torch.Tensor): What the K main directions leave out, positive semi-definite (N, N)
        """
        n, k = len(C), min(self.cfg.bottleneck, len(C))
        lam, v = torch.linalg.eigh((C.cpu() if C.device.type == "mps" else C).double())
        low = v[:, :-k] * lam[:-k].clamp(min=0).sqrt()
        rest = (low @ low.T).to(C.device, torch.float32)
        lam = lam[-k:].flip(0).clamp(min=1e-6).to(C.device, torch.float32) / n
        u = v[:, -k:].flip(1).to(C.device, torch.float32) * n ** 0.5
        rank = torch.arange(k, device=C.device)[:, None] / k
        h = self.load_spectrum(torch.cat([lam.log()[:, None] / 3 + 1, rank, state.expand(k, -1)], 1))
        mean, log_sd = u * torch.sigmoid(h[:, 0]), h[:, 1].clamp(-4, 1)
        z = mean + torch.randn_like(mean) * log_sd.exp() if sample else mean
        kl = 0.5 * (mean ** 2 + (2 * log_sd).exp() - 1 - 2 * log_sd).sum(0)
        return z, lam * h[:, 2].exp(), kl, rest


def dense_nll(C: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Gaussian NLL per stock-day (constant dropped) of the rows of x under correlation C."""
    if C.device.type == "mps":
        C, x = C.cpu(), x.cpu()
    C, x = C.double(), x.double()
    chol = torch.linalg.cholesky(C + 1e-6 * torch.eye(len(C), dtype=C.dtype, device=C.device))
    white = torch.linalg.solve_triangular(chol, x.T, upper=False)
    return (torch.diagonal(chol).log().sum() + 0.5 * white.pow(2).sum(0).mean()) / len(C)


def cross_loss(model: CrossVAE, b: CrossBatch, sample: bool) -> dict[str, torch.Tensor]:
    """Same keys as model.loss_terms. vol_ratio is the variance of whitened returns: 1 = well calibrated."""
    C, kl, _ = model.correlation(b, sample)
    n = len(C)
    with torch.no_grad():
        c, x = (C.cpu(), b.future.cpu()) if C.device.type == "mps" else (C, b.future)
        ratio = (x.double() @ torch.linalg.inv(c.double() + 1e-6 * torch.eye(n, device=c.device)) * x).mean()
    return {"nll": dense_nll(C, b.future), "kl": kl.sum().double() / (n * len(b.future)),
            "kl_dim": kl.detach().cpu() / n, "vol_ratio": ratio}


def pca_correlation(panel: Panel, k: int, cfg: CrossConfig, n_pca: int = 10,
                    stocks: np.ndarray | None = None) -> torch.Tensor:
    """Classical market + principal components model on one year, unit diagonal."""
    b = panel.batch(k, cfg.window, cfg.horizon, cfg.est_window, n_pca, stocks)
    L, F, D = factor_model(torch.cat([b.beta, b.pca], 1).double(), b.past.double())
    return L @ F @ L.T + torch.diag(D)
