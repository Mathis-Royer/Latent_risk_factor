"""Invented markets for first lessons: hidden risks as untidy as we believe the real ones are.

Unlike those of docs/latent/planted.py (neat blocks, constant links), here a stock belongs to several groups at once,
with exposures of any size and either sign; groups nest (families and their branches), have from 4 to 200 members, are
born, fall asleep, wake and die; the agitation of the market comes in waves and drives that of the groups; tails are
fat and shared; companies appear late and leave early.
"""

import numpy as np

REFRESH, HISTORY = 5, 504


def waves(g: np.random.Generator, days: int, n: int, half: float, size: float) -> np.ndarray:
    """Slow random movements (days, n) of mean zero: logarithm of a strength."""
    keep, out = 0.5 ** (1 / half), np.zeros((days, n), np.float32)
    x = g.normal(0, size, n)
    for t in range(days):
        x = keep * x + (1 - keep ** 2) ** 0.5 * size * g.normal(size=n)
        out[t] = x
    return out


def awake(g: np.random.Generator, days: int) -> np.ndarray:
    """Strength of one group over time, between 0 and 1: always there, by episodes, or born once."""
    kind = g.random()
    if kind < 0.4:
        return np.ones(days, np.float32)
    on = np.zeros(days, np.float32)
    if kind < 0.6:
        on[g.integers(days):] = 1
    else:
        t = 0
        while t < days:
            t += int(g.exponential(900))
            on[t:t + int(60 + g.exponential(400))] = 1
            t += 400
    width = int(g.integers(5, 90))  # it wakes in a week or in a season
    return np.convolve(np.pad(on, (width, 0), "edge"), np.ones(width) / width, "valid")[:days].astype(np.float32)


def invent(path: str, seed: int = 0, days: int = 6000, stocks: int = 1500, families: int = 25,
           groups: int = 250) -> None:
    """
    Write one market in the format of src/risknet/data.py.

    :param path (str): File to write; its `load` and `strength` are the truth: exposures and daily force of groups
    :param seed (int): Draws
    :param days (int): Length
    :param stocks (int): Companies
    :param families (int): Wide groups, which about share the companies out
    :param groups (int): Three styles that touch every stock, then smaller groups, half of them inside one family
    """
    g = np.random.default_rng(seed)
    family = g.integers(0, families, stocks)
    common = (0.6 * waves(g, days, 1, 15, 1) + 0.6 * waves(g, days, 1, 250, 1))[:, 0]  # agitation of the market
    beta = np.clip(g.normal(1, 0.35, stocks), 0.1, 2.5).astype(np.float32)
    calm = np.exp(g.normal(np.log(0.02), 0.45, stocks)).astype(np.float32)
    own = np.exp(0.4 * waves(g, days, stocks, 60, 1))

    def tail(shape: tuple, freedom: float) -> np.ndarray:
        return (g.standard_t(freedom, shape) / (freedom / (freedom - 2)) ** 0.5).astype(np.float32)
    # Exposures of the stocks (groups in columns), then the daily strength of each group.
    load = np.zeros((stocks, families + groups), np.float32)
    strength = np.zeros((days, families + groups), np.float32)
    for f in range(families):
        who = np.flatnonzero(family == f)
        load[who, f] = np.clip(g.normal(0.35, 0.15, len(who)), 0, 0.8)
        strength[:, f] = 1
    for j, size in enumerate((0.3, 0.25, 0.2), families):  # styles: every stock, either sign
        load[:, j] = g.normal(0, size, stocks)
        strength[:, j] = 1
    for j in range(families + 3, families + groups):
        pool = np.flatnonzero(family == g.integers(families)) if j % 2 else np.arange(stocks)
        size = int(min(len(pool), 4 * np.exp(g.exponential(1.2)), 200))
        who = g.choice(pool, max(4, min(size, len(pool))), False)
        sign = np.where(g.random(len(who)) < (0.15 if j % 3 == 0 else 0), -1, 1)
        load[who, j] = sign * np.clip(g.gamma(4, 0.1, len(who)), 0.05, 0.9)
        strength[:, j] = awake(g, days)
    strength *= np.exp(0.35 * waves(g, days, families + groups, 40, 1) + 0.25 * common[:, None])
    parts = []
    level = np.exp(0.45 * common)[:, None]
    for share in (0.3, 0.7):  # night, then day
        market = tail((days, 1), 5) * level
        moves = (tail((days, families + groups), 5) * strength) @ load.T
        parts.append(share ** 0.5 * calm * (0.55 * beta * market + 0.8 * moves + 0.8 * own * tail((days, stocks), 4)))
    night, ret = np.clip(parts[0], -0.6, 0.6), np.clip(parts[0] + parts[1], -0.6, 0.6)
    first = np.where(g.random(stocks) < 0.5, 0, g.integers(0, days - 800, stocks))
    last = np.where(g.random(stocks) < 0.6, days, np.minimum(days, first + 800 + g.integers(0, days, stocks)))
    row = np.arange(days)[:, None]
    ret = np.where((row >= first) & (row < last), ret, np.nan).astype(np.float32)
    night = np.where(np.isfinite(ret), night, np.nan).astype(np.float32)
    dollars = np.exp(g.normal(16, 1.5, stocks) + 0.4 * waves(g, days, stocks, 120, 1)).astype(np.float32)
    reb = np.arange(HISTORY + 1, days - 63, REFRESH)
    sets = [np.flatnonzero((first <= k - HISTORY) & (last > k)) for k in reb]
    universe = np.full((len(reb), max(map(len, sets))), -1, np.int32)
    for i, s in enumerate(sets):
        universe[i, :len(s)] = s[np.argsort(-dollars[reb[i] - 1, s])]
    price = 40 * np.exp(np.cumsum(np.nan_to_num(ret) - 0.5 * np.nan_to_num(ret) ** 2, 0)).clip(1e-2, 1e5)
    np.savez(path, load=load, strength=strength,
             dates=np.arange(days) + np.datetime64("1900-01-01"), reb=reb, universe=universe,
             permno=np.arange(1, stocks + 1), ticker=np.arange(stocks).astype(str), ret=ret, night=night,
             price=price.astype(np.float32), dollars=dollars,
             span=(np.nan_to_num(ret) ** 2 * g.gamma(2, 0.5, ret.shape)).astype(np.float32))
