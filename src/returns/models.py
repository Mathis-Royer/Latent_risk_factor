"""Three ways to turn the 209 signals of a stock into a forecast of its return over the next month.

linear      a weighted sum
network     the same plus a small network that looks at one company at a time
attention   the same plus one attention layer: each company also looks at all the others of the month; no latent layer
"""

import numpy as np
import torch
from torch import nn

from src.returns.monthly import LEARN, Base

Signals = tuple[np.ndarray, np.ndarray]


def moments(base: Base, target: np.ndarray, groups: np.ndarray | None = None, n_groups: int = 1) -> Signals:
    """
    What the linear model needs to know of each month: links between signals, links between signals and return.

    :param base (Base): Monthly file
    :param target (np.ndarray): Return to forecast, one per line
    :param groups (np.ndarray | None): Group of companies of each line, to learn without some of them

    :return xx (np.ndarray): (groups, months, signals, signals)
    :return xy (np.ndarray): (groups, months, signals)
    """
    f = base.signals.shape[1]
    xx = np.zeros((n_groups, base.n_months, f, f), np.float32)
    xy = np.zeros((n_groups, base.n_months, f), np.float32)
    for k in range(LEARN, base.n_months - 1):
        s, w = base.rows(k), base.weights(k, 0.5).astype(np.float32)
        x, y = base.signals[s].astype(np.float32) / 127, target[s] - w @ target[s]
        for g in range(n_groups):
            i = slice(None) if groups is None else groups[s] == g
            weighted = x[i] * w[i, None]
            xx[g, k], xy[g, k] = x[i].T @ weighted, weighted.T @ y[i]
    return xx, xy


def linear(m: Signals, months: np.ndarray, groups: list[int], use: np.ndarray, penalty: float = 0.1) -> np.ndarray:
    """
    Weights of the signals, shrunk towards zero.

    :param m (tuple): Result of `moments`
    :param months (np.ndarray): Months to learn from
    :param groups (list[int]): Groups of companies to learn from
    :param use (np.ndarray): Signals allowed (signals,)
    """
    i = np.flatnonzero(use)
    xx = sum(m[0][g][months].mean(0) for g in groups)
    xy = sum(m[1][g][months].mean(0) for g in groups)
    out = np.zeros(len(use), np.float32)
    out[i] = np.linalg.solve(np.asarray(xx)[np.ix_(i, i)] + penalty * np.eye(len(i), dtype=np.float32),
                             np.asarray(xy)[i])
    return out


def apply(base: Base, w: np.ndarray, first: int, end: int) -> np.ndarray:
    """Forecasts of the linear model, one per line of these months."""
    return base.signals[base.start[first]:base.start[end]].astype(np.float32) / 127 @ w


class Net(nn.Module):
    """A linear forecast plus what a network adds to it."""

    def __init__(self, w: np.ndarray, attention: bool, width: int = 64, heads: int = 4, dropout: float = 0.1) -> None:
        """
        :param w (np.ndarray): Weights of the linear model, where learning starts
        :param attention (bool): True = companies look at each other
        """
        super().__init__()
        self.heads, self.attention = heads, attention
        self.linear = nn.Linear(len(w), 1)
        self.enter = nn.Sequential(nn.Linear(len(w), width), nn.GELU(), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(width)
        self.leave = nn.Linear(width, 1)
        with torch.no_grad():
            self.linear.weight.copy_(torch.as_tensor(w)[None])
            for p in (self.linear.bias, self.leave.weight, self.leave.bias):
                p.zero_()
        if attention:
            self.ask, self.answer = nn.Linear(width, width, bias=False), nn.Linear(width, 2 * width, bias=False)
            self.mix, self.second = nn.Linear(width, width), nn.LayerNorm(width)
            self.think = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout),
                                       nn.Linear(2 * width, width))
        else:
            self.think = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(months, stocks, signals) -> (months, stocks)."""
        z = self.enter(x)
        if self.attention:
            b, n, d = z.shape
            h = self.norm(z)
            q, k, v = (t.view(b, n, self.heads, -1).transpose(1, 2)
                       for t in (self.ask(h), *self.answer(h).chunk(2, -1)))
            seen = nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
            z = z + self.mix(seen)
            z = z + self.think(self.second(z))
        else:
            z = z + self.think(self.norm(z))
        return (self.linear(x) + self.leave(z))[..., 0]


def train(base: Base, target: np.ndarray, w: np.ndarray, first: int, end: int, attention: bool, seed: int,
          steps: int = 1500, rate: float = 1e-3, device: str = "mps") -> Net:
    """
    Learn from months first..end-1; the average of the last weights is returned.

    :param w (np.ndarray): Linear model of the same months
    :param attention (bool): Architecture; 8 months x 512 companies a step with attention, 8 x 1,024 without
    :param seed (int): Draws and first weights
    """
    torch.manual_seed(seed)
    draw = np.random.default_rng(seed)
    net = Net(w / target.std(), attention).to(device)
    slow = {k: v.clone() for k, v in net.state_dict().items()}
    body = [p for k, p in net.named_parameters() if not k.startswith("linear")]
    opt = torch.optim.AdamW([{"params": body, "weight_decay": 0.05},
                             {"params": net.linear.parameters(), "weight_decay": 0.0}], lr=rate)
    signals, y_all = torch.as_tensor(base.signals, device=device), torch.as_tensor(target, device=device)
    chance = {k: np.cumsum(base.weights(k, 0.5)) for k in range(first, end)}
    for step in range(steps):
        speed = rate * min(1, (step + 1) / 100) * 0.5 * (1 + np.cos(np.pi * step / steps))
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = speed, speed * 0.02
        lines = [base.start[k] + np.searchsorted(chance[k], draw.random(512 if attention else 1024) * chance[k][-1])
                 for k in draw.choice(np.arange(first, end), 8, replace=False)]
        i = torch.as_tensor(np.stack(lines), device=device)
        y = y_all[i] - y_all[i].mean(1, keepdim=True)
        f = net(signals[i].float() / 127)
        loss = ((f - f.mean(1, keepdim=True) - y / y.std(1, keepdim=True)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for k, v in net.state_dict().items():
                slow[k].lerp_(v, 0.005)
        if step % 100 == 0 and device == "mps":
            torch.mps.empty_cache()
    net.load_state_dict(slow)
    return net.eval().cpu()


@torch.no_grad()
def predict(base: Base, net: Net, first: int, end: int) -> np.ndarray:
    """Forecasts of a network, one per line of these months, on the processor: each month has its own size."""
    return np.concatenate([net(torch.as_tensor(base.signals[base.rows(k)][None]).float() / 127)[0].numpy()
                           for k in range(first, end)])


def level(base: Base, score: np.ndarray, first: int, end: int) -> np.ndarray:
    """Give every month a mean of zero and a spread of one, so that models can be averaged."""
    out = score.copy()
    for k in range(first, end):
        s = slice(base.start[k] - base.start[first], base.start[k + 1] - base.start[first])
        out[s] = (score[s] - score[s].mean()) / score[s].std()
    return out
