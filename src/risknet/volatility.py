"""Volatility expected for each stock over the coming weeks, shared by every correlation model."""

import numpy as np
import torch

from src.risknet.data import HORIZON, Market

SPANS = (5, 21, 63, 252)


def look(market: Market, g: int, ranges: bool = True) -> np.ndarray:
    """
    What is known at grid position g: logs of past variances, own and of the whole market.

    :param market (Market): Data
    :param g (int): Grid position
    :param ranges (bool): Also use the highs, lows and overnight moves, not only daily closes

    :return x (np.ndarray): (stocks, features)
    """
    k, u = int(market.reb[g]), market.members(g)
    r2 = np.clip(np.nan_to_num(market.ret[k - max(SPANS):k][:, u]), -0.6, 0.6) ** 2
    cols = [np.log(market.ewma[k, u])] + [np.log(r2[-a:].mean(0) + 1e-6) for a in SPANS]
    if ranges:
        s = np.minimum(np.nan_to_num(market.span[k - max(SPANS):k][:, u]), 0.36)
        cols += [np.log(s[-a:].mean(0) + 1e-6) for a in SPANS]
    x = np.stack(cols, 1)
    level = x.mean(0)
    # The stock's place in the market and the level of the market are two different questions.
    return np.concatenate([x - level, np.broadcast_to(level, x.shape), np.ones((len(x), 1))], 1).astype(np.float32)


def seen_variance(market: Market, g: int, horizon: int = HORIZON) -> np.ndarray:
    """Mean squared daily return over the next `horizon` days; NaN when the stock trades less than a third of them."""
    k = int(market.reb[g])
    r = market.ret[k:k + horizon][:, market.members(g)]
    n = np.isfinite(r).sum(0)
    v = (np.clip(np.nan_to_num(r), -0.6, 0.6) ** 2).sum(0) / np.maximum(n, 1)
    return np.where(n * 3 >= horizon, np.maximum(v, 1e-7), np.nan)


def surprise(log_var: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Loss of a variance forecast (0 = perfect), the only usual one that a noisy measure does not bias."""
    x = np.log(seen) - log_var
    return np.exp(x) - x - 1


def fit_volatility(market: Market, grid: np.ndarray, horizon: int = HORIZON, ranges: bool = True,
                   ridge: tuple[float, float] = (1e-3, 0.1)) -> np.ndarray:
    """
    Linear weights of the logs of past variances, companies held out excluded (Newton steps on the surprise).

    :param ridge (tuple): Pull towards equal trust in the four spans, for the stock's place and for the market's level
        (a few dozen independent quarters teach little on the second)

    :return w (np.ndarray): (features,), to be used as look(...) @ w = log of the expected variance
    """
    xs, ys = [], []
    for g in grid:
        y = seen_variance(market, int(g), horizon)
        ok = np.isfinite(y) & ~market.witness[market.members(int(g))]
        xs.append(look(market, int(g), ranges)[ok])
        ys.append(y[ok])
    x, y = torch.tensor(np.concatenate(xs)).double(), torch.tensor(np.concatenate(ys)).double()
    n_f = x.shape[1] // 2
    start = torch.zeros(x.shape[1]).double()
    start[1:5] = start[n_f + 1:n_f + 5] = 0.25  # equal trust in the four spans
    pull = torch.full((x.shape[1],), ridge[0]).double()
    pull[n_f:-1] = ridge[1]
    w, penalty = start.clone(), torch.diag(pull)
    for _ in range(30):
        ratio = (y.log() - x @ w).clamp(-6, 6).exp()
        slope = x.T @ (1 - ratio) / len(y) + penalty @ (w - start)
        bend = (x * ratio[:, None]).T @ x / len(y) + penalty
        step = torch.linalg.solve(bend, slope)
        w = w - step * min(1.0, 1.0 / float(step.abs().max()))
        if float(step.abs().max()) < 1e-6:
            break
    return w.numpy()
