"""A network that gives the weights of a portfolio itself, without map nor links in between.

    python docs/pilot/direct.py           # two models of 1,000 steps, in results/risknet/pilot/direct_*.pt

Same inputs, same attention and same learning years as the pilot. Only the aim changes: the least volatility of the
portfolio over the next 63 days, or the best ratio of return to volatility. It only buys, 5 % at most per stock.
"""

import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.getcwd())

from src.risknet.data import FEATURES, HORIZON, LONG, Batch, Market  # noqa: E402
from src.risknet.model import N_EXTRA, Attention, extra_links, fixed_kernels, n_fixed, zero_linear  # noqa: E402

RUNS, SCALES, TOP, MOST = "results/risknet/pilot", ("daily", "night", "intraday"), 1000, 0.05


class Direct(nn.Module):
    """Attention between stocks, then one score each; starts from the inverse of volatility."""

    def __init__(self, w: int = 32, heads: int = 4, layers: int = 2) -> None:
        super().__init__()
        self.heads = heads
        self.embed = nn.Sequential(nn.Linear(len(FEATURES), w), nn.GELU(), nn.Dropout(0.1), nn.Linear(w, w))
        self.pair = nn.Sequential(nn.Linear(n_fixed(SCALES) + N_EXTRA, w), nn.GELU(), nn.Linear(w, heads * layers))
        self.layers = nn.ModuleList([Attention(w, heads, 0.1) for _ in range(layers)])
        self.score = zero_linear(w + 2, 1)
        self.power = nn.Parameter(torch.tensor(1.0))

    def forward(self, b: Batch, vol: torch.Tensor, seen: tuple | None = None,
                base: torch.Tensor | None = None) -> torch.Tensor:
        """Weights (B, n), positive, of sum one, 5 % at most. vol: past volatility; base: score to start from (B, n)."""
        with torch.no_grad():
            kernels, betas = seen or fixed_kernels(b, SCALES)
            links = torch.cat([kernels, extra_links(b)], 1).permute(0, 2, 3, 1) * 5
        h, bias = self.embed(b.x), self.pair(links).permute(0, 3, 1, 2)
        for i, layer in enumerate(self.layers):
            h = layer(h, bias[:, i * self.heads:(i + 1) * self.heads])
        last = torch.stack([betas[:, 0], betas[:, 1]], 2)  # links with the market, long and recent
        score = self.score(torch.cat([h, last], 2))[:, :, 0] - self.power * vol.log()
        score = score if base is None else score + base
        w = torch.softmax(score, 1)
        for _ in range(8):
            w = w.clamp(max=MOST)
            w = w / w.sum(1, keepdim=True)
        return w


def money(market: Market, rows: torch.Tensor, i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Past volatility (B, n) and returns of the next 63 days (B, 63, n), as they are."""
    days = torch.arange(-252, HORIZON, device=rows.device)
    r = market.r[(rows[:, None] + LONG + days).clamp(max=len(market.r) - 1)[:, :, None], i[:, None]]
    return r[:, :252].std(1) + 1e-3, r[:, 252:]


def main() -> None:
    """Train the two models."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    market = Market("data/panels/market.npz", device)
    grid = market.grid("1997-01-01", "2010-01-01")
    for aim in ("volatility", "ratio"):
        path = f"{RUNS}/direct_{aim}.pt"
        if os.path.exists(path):
            continue
        torch.manual_seed(0)
        rng, model, t, curve = np.random.default_rng(0), Direct().to(device), time.time(), []
        opt, steps = torch.optim.AdamW(model.parameters(), weight_decay=1e-3), 1000
        for step in range(steps):
            opt.param_groups[0]["lr"] = 2e-3 * min(1, step / 100) * 0.5 * (1 + math.cos(math.pi * step / steps))
            dates = rng.choice(grid, 8, False)
            ok = [np.flatnonzero(~market.witness[market.members(g)[:TOP]]) for g in dates]
            who = [rng.choice(x, min(384, *map(len, ok)), False) for x in ok]
            b = market.batch(dates, who)
            i = torch.tensor(np.take_along_axis(market.universe[dates], np.stack(who), 1), device=device)
            vol, ahead = money(market, torch.tensor(market.reb[dates], device=device), i)
            path_ = (ahead * model(b, vol)[:, None]).sum(2)
            loss = path_.std(1).log().mean() if aim == "volatility" else -(path_.mean(1) / path_.std(1)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            curve.append(loss.item())
            if step % 100 == 99:
                print(aim, step + 1, f"{np.mean(curve[-100:]):.4f}", f"{(time.time() - t) / 60:.1f} min", flush=True)
        torch.save(model.state_dict(), path)


if __name__ == "__main__":
    main()
