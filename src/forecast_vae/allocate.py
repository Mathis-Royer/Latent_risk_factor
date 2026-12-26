"""Portfolios learned end to end: the weights come out of the network and are scored on the risk they really took.

Score = log variance - log(independent bets) of the next 63 days, lower is better. Halving the variance is worth as
much as doubling the number of bets. Bets are counted over all the principal directions of the realised returns.

lin / net  the model forecasts the covariance and one extra cost per stock; a fixed number of descent steps on the
           forecast score turn them into weights. Gradients flow through these steps.
free       no formula: a few rounds in which each stock sees its risk link with the current portfolio, then a network
           updates its weight.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from src.forecast_vae.cross import N_STATE, CrossBatch, CrossConfig, CrossVAE, cross_batch, dense_nll
from src.forecast_vae.data import N_SCALARS, Panel

CAP = 0.05


@dataclass
class AllocBatch:
    """One date: what is known, and the raw returns that follow."""

    known: CrossBatch
    returns: torch.Tensor  # (horizon, N) future returns, used by the loss only
    lam: torch.Tensor  # (K,) variances of the realised directions
    vec: torch.Tensor  # (N, K) realised directions


def realised_directions(returns: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-zero principal directions of the realised covariance."""
    x = (returns - returns.mean(0)).double().cpu() / (len(returns) - 1) ** 0.5
    _, s, vt = torch.linalg.svd(x, full_matrices=False)
    keep = min(len(returns) - 1, len(s))
    return (s[:keep] ** 2).to(returns.device, torch.float32), vt[:keep].T.to(returns.device, torch.float32)


def alloc_batch(panel: Panel, k: int, cfg: CrossConfig, device: str, stocks: np.ndarray | None = None) -> AllocBatch:
    """Build one date; the weights are chosen before row k and held over the next cfg.horizon rows."""
    u = panel.members(k) if stocks is None else stocks
    r = torch.tensor(panel.r[k:k + cfg.horizon][:, u], device=device)
    return AllocBatch(cross_batch(panel, k, cfg, device, u), r, *realised_directions(r))


def risk_split(w: torch.Tensor, lam: torch.Tensor, vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Risk taken by a portfolio.

    :param w (torch.Tensor): Weights (N,)
    :param lam (torch.Tensor): Variance of each direction (K,)
    :param vec (torch.Tensor): Directions (N, K)

    :return log_var (torch.Tensor): Log daily variance
    :return log_bets (torch.Tensor): Entropy of the shares of variance, log of the number of independent bets
    """
    c = lam * (vec.T @ w) ** 2
    total = c.sum() + 1e-20
    q = c / total
    return total.log(), -(q * (q + 1e-12).log()).sum()


def capped(logits: torch.Tensor, cap: float = CAP) -> torch.Tensor:
    """Softmax with a maximum weight; what exceeds the cap goes to the other stocks in proportion."""
    cap = max(cap, 1.01 / len(logits))
    w = torch.softmax(logits, 0)
    full = torch.zeros_like(w, dtype=torch.bool)
    for _ in range(len(w)):
        new = full | (w > cap * (1 + 1e-6))
        if bool((new == full).all()):
            break
        full = new
        free = torch.softmax(logits.masked_fill(full, -torch.inf), 0) * (1 - cap * full.sum())
        w = torch.where(full, torch.full_like(w, cap), free)
    return w


def solve(Sigma: torch.Tensor, start: torch.Tensor, alpha: torch.Tensor | float = 1.0,
          cost: torch.Tensor | None = None, steps: int = 60, rate: float = 0.5) -> torch.Tensor:
    """
    Descent on log variance - alpha * log bets under a forecast covariance.

    :param Sigma (torch.Tensor): Forecast covariance (N, N)
    :param start (torch.Tensor): First logits (N,)
    :param alpha (torch.Tensor | float): Weight of balance
    :param cost (torch.Tensor | None): Learned extra cost of holding each stock (N,)
    :param steps (int): Descent steps
    :param rate (float): Step size

    :return w (torch.Tensor): Long-only weights, sum one, at most CAP each
    """
    # Directions are held fixed in the backward pass: their derivative explodes when two variances are close.
    S = Sigma.detach()
    vec = torch.linalg.eigh((S.cpu() if S.device.type == "mps" else S).double())[1].to(S.device, torch.float32)
    lam = (vec * (Sigma @ vec)).sum(0).clamp(min=1e-12)
    logits = start
    for i in range(steps):
        w = capped(logits)
        b = vec.T @ w
        c = lam * b * b
        total = c.sum()
        q = (c / total).clamp(min=1e-10)
        g = 2 * (vec @ (lam * b * (1 + alpha * (q.log() - (q * q.log()).sum())))) / total
        if cost is not None:
            g = g + cost
        g = g - (w * g).sum()
        logits = logits - rate * (1 - 0.8 * i / steps) * g.clamp(-4, 4)
    return capped(logits)


class Allocator(nn.Module):
    """A cross-stock model followed by a differentiable construction of the weights."""

    def __init__(self, cfg: CrossConfig, free: bool = False, rounds: int = 6) -> None:
        super().__init__()
        self.cfg, self.free, self.rounds = cfg, free, rounds
        self.base = CrossVAE(cfg)
        self.log_alpha = nn.Parameter(torch.zeros(()))
        self.lin_vol, self.lin_cost = nn.Linear(N_SCALARS + N_STATE, 1), nn.Linear(N_SCALARS, 1, bias=False)
        zero = [self.lin_vol, self.lin_cost]
        if cfg.use_encoder:
            def head(n_in: int) -> nn.Sequential:
                out = nn.Linear(32, 1)
                zero.append(out)
                return nn.Sequential(nn.Linear(n_in, 32), nn.GELU(), nn.Dropout(cfg.dropout), out)
            self.net_vol, self.net_cost = head(cfg.width + N_STATE), head(cfg.width + N_STATE)
            if free:
                self.net_step = nn.ModuleList([head(cfg.width + N_STATE + 4) for _ in range(rounds)])
        for layer in zero:
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, b: CrossBatch) -> dict[str, torch.Tensor]:
        """Weights w (N,), forecast correlation C (N, N) and forecast volatility vol (N,)."""
        n = len(b.vol)
        state = b.state.expand(n, -1)
        code = self.base.read(b) if self.cfg.use_encoder else None
        C = self.base.correlation(b, False, code)[0]
        shift = self.lin_vol(torch.cat([b.scalars, state], 1))[:, 0]
        cost = self.lin_cost(b.scalars)[:, 0]
        x = b.scalars
        if code is not None:
            x = torch.cat([code[0], state], 1)
            shift, cost = shift + self.net_vol(x)[:, 0], cost + self.net_cost(x)[:, 0]
        vol = b.vol * shift.clamp(-1.5, 1.5).exp()
        rel = vol / vol.median()
        Sigma = C * torch.outer(rel, rel)
        if not self.free:
            w = solve(Sigma, -rel.log(), self.log_alpha.exp(), cost)
            return {"w": w, "C": C, "vol": vol}
        logits = -rel.log()
        for step in self.net_step:
            w = capped(logits)
            touch = Sigma @ w
            var = w @ touch
            seen = torch.stack([touch / var - 1, touch / (rel * var.sqrt()), logits - logits.mean(), rel.log()], 1)
            logits = logits + step(torch.cat([x, seen.clamp(-6, 6)], 1))[:, 0]
        return {"w": capped(logits), "C": C, "vol": vol}


def alloc_loss(model: Allocator, b: AllocBatch, help_weight: float = 1.0) -> dict[str, torch.Tensor]:
    """
    Realised score of the weights, plus the forecast errors that keep the covariance honest.

    :param model (Allocator): Model
    :param b (AllocBatch): One date
    :param help_weight (float): Weight of the forecast errors in `loss`; 0 = portfolio score alone

    :return terms (dict): loss, score, log_var, log_bets, nll (correlation error), vol_error
    """
    out = model(b.known)
    log_var, log_bets = risk_split(out["w"], b.lam, b.vec)
    nll = dense_nll(out["C"], b.known.future)
    ratio = b.returns.pow(2).mean(0) / out["vol"] ** 2
    vol_error = 0.5 * (ratio.clamp(max=25) + 2 * (out["vol"] / b.known.vol).log()).mean()
    score = log_var - log_bets
    return {"loss": score + help_weight * (nll + vol_error), "score": score, "log_var": log_var, "log_bets": log_bets,
            "nll": nll, "vol_error": vol_error}
