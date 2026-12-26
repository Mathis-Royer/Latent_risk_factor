"""Point-in-time inputs of the risk models, built in batches on the device that trains.

Everything given for row k uses rows < k only. The target is the returns of rows k to k + HORIZON - 1.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

LONG, HORIZON = 1260, 63
MAX_MOVE = 0.6  # daily moves beyond 60 % teach nothing on co-movements; the backtest keeps them whole
FEATURES = ("market link", "link in bad days", "variance 5 d", "variance 21 d", "variance 63 d", "variance 252 d",
            "return 12-1", "return 1 m", "return 3 m", "return year 2", "largest move 21 d", "skewness", "drawdown",
            "tail shape", "variance 21/252", "variance 252/504", "dollars traded", "price", "overnight share",
            "range/close variance", "delayed reaction", "still days")
N_STATE = 8
N_DAY = 4


@dataclass
class Batch:
    """B dates with n stocks each."""

    e: torch.Tensor  # (B, LONG, n) past daily returns, each divided by the volatility expected the day before
    night: torch.Tensor  # (B, LONG, n) overnight part of e
    market: torch.Tensor  # (B, LONG) mean of e over the stocks tradable that day
    day: torch.Tensor  # (B, LONG, N_DAY) market-wide situation on each past day
    x: torch.Tensor  # (B, n, len(FEATURES)) cross-sectional ranks in [-1, 1]
    state: torch.Tensor  # (B, N_STATE) market-wide situation now
    y: torch.Tensor  # (B, HORIZON, n) future returns, each stock scaled to unit variance; for the loss only


class Market:
    """Every stock and every day of the file written by scripts/build_market.py."""

    def __init__(self, path: str, device: str = "cpu", held_out: int = 5, describe: bool = True) -> None:
        """
        :param path (str): Market file
        :param device (str): Where batches are built
        :param held_out (int): One company in `held_out` is never used for training (0 = all are used)
        :param describe (bool): False = prices only, for the backtest; no batch can be made
        """
        with np.load(path) as z:
            self.dates, self.reb, self.universe = z["dates"], z["reb"], z["universe"]
            self.permno, self.ticker = z["permno"], z["ticker"]
            self.ret, night = z["ret"], z["night"]
            self.price, self.dollars, self.span = z["price"], z["dollars"], z["span"]
        self.device, self.T = device, len(self.dates)
        # A fixed scramble of the company number: the same companies are held out in every run.
        self.witness = (self.permno * 2654435761 % 2 ** 32 % held_out == 0) if held_out else self.permno < 0
        self.last = self.T - 1 - np.isfinite(self.ret[::-1]).argmax(0)
        if not describe:
            return
        r = np.clip(np.nan_to_num(self.ret), -MAX_MOVE, MAX_MOVE)
        self.ewma = _expected_variance(r, np.isfinite(self.ret))
        sd = np.sqrt(self.ewma)
        e = np.clip(r / sd, -5, 5)
        night = np.clip(np.nan_to_num(night) / sd, -5, 5)
        day = np.zeros((self.T, N_DAY), np.float32)
        rows = np.searchsorted(self.reb, np.arange(self.T), "right") - 1
        for t in range(self.T):
            u = self.universe[max(rows[t], 0)]
            z = e[t, u[u >= 0]]
            if not len(z):  # a young market: nothing to hold yet
                continue
            day[t] = z.mean(), z.std(), np.abs(z).mean(), np.log(sd[t, u[u >= 0]]).mean()

        def pad(a: np.ndarray) -> torch.Tensor:  # empty days before the first one, so that every window exists
            return torch.tensor(np.concatenate([np.zeros((LONG, *a.shape[1:]), np.float32), a.astype(np.float32)]))
        self.e, self.night, self.r, self.day = pad(e), pad(night), pad(r), pad(day)
        self.x, self.state = self._describe()
        for name in ("e", "night", "r", "day", "x", "state"):
            setattr(self, name, getattr(self, name).to(device))

    def grid(self, first: str, last: str, step: int = 1, horizon: int = HORIZON) -> np.ndarray:
        """Grid positions whose decision day is >= first and whose whole target ends before `last`."""
        a, b = np.searchsorted(self.dates, np.array([first, last], "datetime64[D]"))
        return np.flatnonzero((self.reb >= a) & (self.reb + horizon <= b))[::step]

    def members(self, g: int) -> np.ndarray:
        """Columns of the stocks that may be held at grid position g."""
        u = self.universe[g]
        return u[u >= 0]

    def columns(self, permno: np.ndarray) -> np.ndarray:
        """Columns of these stocks in this version of the file, -1 for those that it no longer has."""
        place = np.minimum(np.searchsorted(self.permno, permno), len(self.permno) - 1)
        return np.where(self.permno[place] == permno, place, -1)

    def _describe(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Rank features (grid, stocks, features) and market state (grid, N_STATE) of every grid date."""
        x = torch.zeros(*self.universe.shape, len(FEATURES), dtype=torch.float16)
        state = torch.zeros(len(self.reb), N_STATE)

        def fill(g: int) -> None:
            u = self.members(g)
            raw, state[g] = self._raw_features(int(self.reb[g]), u)
            x[g, : len(u)] = (raw.argsort(0).argsort(0) / (len(u) - 1) * 2 - 1).half()
        threads = torch.get_num_threads()
        torch.set_num_threads(1)  # dates in parallel, each on one core: small arrays do not split well
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(fill, range(len(self.reb))))
        torch.set_num_threads(threads)
        return x, state

    def _raw_features(self, k: int, u: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Features of the stocks u at row k, before ranking, and the state of the market."""
        i, end = torch.tensor(u), k + LONG
        r, e, night = self.r[end - 504:end, i], self.e[end - 252:end, i], self.night[end - 252:end, i]
        f, y = self.day[end - 252:end, 0], r[-252:]
        sd, path, sq = y.std(0) + 1e-9, y.cumsum(0), r ** 2
        unit = e / (e.pow(2).mean(0).sqrt() + 1e-6)
        down = (f < 0).float()

        def var(a: int, b: int = 0) -> torch.Tensor:
            return sq[len(sq) - a:len(sq) - b].mean(0) + 1e-12

        def clean(a: np.ndarray) -> torch.Tensor:
            return torch.tensor(np.nan_to_num(a), dtype=torch.float32)
        on, intraday = night[-63:].pow(2).sum(0), (e - night)[-63:].pow(2).sum(0)
        cols = [f @ unit, (down * f) @ unit, var(5), var(21), var(63), var(252), y[:-21].sum(0), y[-21:].sum(0),
                y[-63:].sum(0), r[:252].sum(0), y[-21:].abs().max(0).values, ((y - y.mean(0)) ** 3).mean(0) / sd ** 3,
                path[-1] - path.max(0).values, y.abs().mean(0) / sd, var(21) / var(252), var(252) / var(504),
                clean(np.median(np.nan_to_num(self.dollars[k - 63:k][:, u]), 0)), clean(self.price[k - 1, u]),
                on / (on + intraday + 1e-9), clean(np.nanmean(self.span[k - 63:k][:, u], 0)) / var(63),
                f[:-1] @ unit[1:], (y == 0).float().mean(0)]
        m = r.mean(1)
        lv = [m[-a:].std().clamp(min=1e-6).log() for a in (21, 63, 252)]
        last = self.day[end - 63:end]
        state = torch.stack([lv[2] + 4.6, lv[0] - lv[2], lv[1] - lv[2], m[-63:].sum() * 5,
                             last[:, 0].pow(2).mean() * 3 - 1, self.day[end - 252:end, 0].pow(2).mean() * 3 - 1,
                             last[:, 1].mean() * 3 - 3, torch.tensor(len(u) / 1500 - 1.0)])
        return torch.stack(cols, 1), state

    def batch(self, grid: np.ndarray, stocks: list[np.ndarray]) -> Batch:
        """
        Inputs and targets of several dates.

        :param grid (np.ndarray): Grid positions (B,)
        :param stocks (list[np.ndarray]): For each date, positions in the universe of that date; same number everywhere

        :return batch (Batch): Tensors on the device
        """
        ks = torch.tensor(self.reb[grid], device=self.device)
        p = torch.tensor(np.stack(stocks), device=self.device)
        i = torch.tensor(np.take_along_axis(self.universe[grid], np.stack(stocks), 1), device=self.device)
        rows = ks[:, None] + torch.arange(LONG, device=self.device)
        ahead = (ks[:, None] + LONG + torch.arange(HORIZON, device=self.device)).clamp(max=len(self.r) - 1)
        y = self.r[ahead[:, :, None], i[:, None]]
        y = (y / (y.pow(2).sum(1, keepdim=True) / (y != 0).sum(1, keepdim=True).clamp(min=21)).sqrt()
             .clamp(min=1e-4)).clamp(-5, 5)
        g = torch.tensor(grid, device=self.device)
        return Batch(self.e[rows[:, :, None], i[:, None]], self.night[rows[:, :, None], i[:, None]],
                     self.day[rows, 0], self.day[rows], self.x[g[:, None], p].float(), self.state[g], y)

    def draw(self, grid: np.ndarray, n_dates: int, n_stocks: int, rng: np.random.Generator, top: int = 0) -> Batch:
        """Random dates among `grid`, random stocks at each date (`top` = only the most traded), never held-out ones."""
        dates = rng.choice(grid, n_dates, replace=len(grid) < n_dates)
        ok = [np.flatnonzero(~self.witness[self.members(g)[:top or None]]) for g in dates]
        n = min(n_stocks, *map(len, ok))
        return self.batch(dates, [rng.choice(x, n, replace=False) for x in ok])

    def whole(self, g: int) -> Batch:
        """Every stock that may be held at one grid position."""
        return self.batch(np.array([g]), [np.arange(len(self.members(g)))])


def _expected_variance(r: np.ndarray, traded: np.ndarray, half_life: float = 33) -> np.ndarray:
    """Variance expected for each day from the days before it (exponential average)."""
    decay, out = 0.5 ** (1 / half_life), np.empty_like(r)
    v = np.full(r.shape[1], 4e-4, np.float32)
    age = np.zeros(r.shape[1])
    for t in range(len(r)):
        out[t] = v
        age += traded[t]
        w = np.maximum(1 - decay, 1 / (age + 1))  # plain average at first
        v = np.where(traded[t], (1 - w) * v + w * r[t] ** 2, v)
    return np.maximum(out, 1e-6).astype(np.float32)
