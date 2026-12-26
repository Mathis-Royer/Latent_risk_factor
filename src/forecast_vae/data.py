"""Point-in-time, price-only inputs for the forecast VAE.

Everything returned for date index k uses rows < k; the target is rows k .. k + horizon - 1.
"""

from dataclasses import dataclass

import numpy as np
import torch

N_CHANNELS = 4
N_SCALARS = 16
MAX_RETURN = 0.6  # daily returns beyond +-60% are treated as bad ticks and capped


@dataclass
class Batch:
    """One cross-section of stocks at one date."""

    path: torch.Tensor  # (N, N_CHANNELS, window) price paths
    scalars: torch.Tensor  # (N, N_SCALARS) level, trend and market-link information
    past: torch.Tensor  # (est_window, N) devolatilized past returns
    beta: torch.Tensor  # (N, 1) past link to the market
    pca: torch.Tensor  # (N, n_pca) loadings of past principal components, market removed
    vol: torch.Tensor  # (N,) volatility forecast made at k - 1
    future: torch.Tensor  # (horizon, N) future returns divided by vol

    def to(self, device: str) -> "Batch":
        """Move every tensor to a device."""
        return Batch(**{k: v.to(device) for k, v in self.__dict__.items()})


class Panel:
    """Daily returns plus the universe known at each rebalancing date."""

    def __init__(self, returns: np.ndarray, dates: np.ndarray, reb: np.ndarray, universe: np.ndarray) -> None:
        """
        :param returns (np.ndarray): Simple returns (T, n), NaN when not traded
        :param dates (np.ndarray): datetime64 dates (T,)
        :param reb (np.ndarray): Row index of each universe refresh
        :param universe (np.ndarray): Stock columns per refresh (len(reb), N), -1 padded
        """
        self.dates, self.reb, self.universe = dates, reb, universe
        self.r = np.clip(np.nan_to_num(returns), -MAX_RETURN, MAX_RETURN).astype(np.float32)
        self.T = len(self.r)
        traded = np.isfinite(returns)
        decay = 0.5 ** (1 / 33)
        var = np.empty_like(self.r)
        v = (self.r[:63] ** 2).mean(0) + 1e-6
        for t in range(self.T):
            var[t] = v  # forecast for day t made with rows < t
            v = np.where(traded[t], decay * v + (1 - decay) * self.r[t] ** 2, v)
        self.ewma = np.maximum(var, 1e-6)
        self.e = np.clip(self.r / np.sqrt(self.ewma), -5, 5)
        self.cum2 = np.vstack([np.zeros(self.r.shape[1]), (self.r.astype(np.float64) ** 2).cumsum(0)])
        self.log_vol = np.log(np.sqrt(np.maximum(self._mean_sq_path(21), 1e-8)))
        self.market = np.zeros(self.T, np.float32)
        for t in range(self.T):
            self.market[t] = self.r[t, self.members(t)].mean()

    @classmethod
    def load(cls, path: str) -> "Panel":
        """Read a panel written by scripts/build_panel.py."""
        z = np.load(path)
        return cls(z["returns"].astype(np.float32), z["dates"], z["reb"], z["universe"])

    def _mean_sq_path(self, w: int) -> np.ndarray:
        out = np.empty_like(self.r)
        out[w - 1:] = (self.cum2[w:] - self.cum2[:-w]) / w
        out[: w - 1] = out[w - 1]
        return out

    def members(self, k: int) -> np.ndarray:
        """Universe in force at row k (last refresh at or before k)."""
        u = self.universe[max(0, int(np.searchsorted(self.reb, k, "right")) - 1)]
        return u[u >= 0]

    def row(self, date: str) -> int:
        """First row at or after a date."""
        return int(np.searchsorted(self.dates, np.datetime64(date)))

    def batch(self, k: int, window: int, horizon: int, est_window: int, n_pca: int,
              stocks: np.ndarray | None = None) -> Batch:
        """
        Build the inputs known at the open of row k and the target that starts at row k.

        :param k (int): Date row, window <= k <= T - horizon
        :param window (int): Path length fed to the encoder
        :param horizon (int): Number of future days in the target
        :param est_window (int): Past days used to estimate factor covariance
        :param n_pca (int): Principal components added next to the learned factors
        :param stocks (np.ndarray | None): Columns to use; default: the universe at k

        :return batch (Batch): CPU tensors
        """
        assert window <= k <= self.T - horizon, "date outside the usable range"
        u = self.members(k) if stocks is None else stocks
        x = self.r[k - window:k][:, u]
        m = self.market[k - window:k]
        var_long = (self.r[k - 252:k][:, u] ** 2).mean(0) + 1e-8
        vol = np.sqrt(0.5 * self.ewma[k, u] + 0.5 * var_long)
        sd = x.std(0) + 1e-6
        b_raw = (x * m[:, None]).mean(0) / ((m ** 2).mean() + 1e-12)
        lv = self.log_vol[k - window:k][:, u]
        # The market is an input and the level removed from each path is given back in `scalars`.
        path = np.stack([x / sd, np.repeat((m / (m.std() + 1e-8))[:, None], len(u), 1),
                         (x - m[:, None] * b_raw) / sd, lv - lv.mean(0)])
        path = np.clip(path, -8, 8).transpose(2, 0, 1)

        past = self.e[k - est_window:k][:, u]
        past = past / np.sqrt((past ** 2).mean(0) + 1e-9)
        f = past.mean(1)
        f = f / np.sqrt((f ** 2).mean() + 1e-12)
        beta = past.T @ f / est_window
        load = np.zeros((len(u), 0), np.float32)
        if n_pca:
            q = past - np.outer(f, beta)
            _, vec = np.linalg.eigh(q.T @ q / est_window)
            load = vec[:, -n_pca:] * np.sqrt(len(u))
        y = self.r[k:k + horizon][:, u] / vol

        def t(a: np.ndarray) -> torch.Tensor:
            return torch.tensor(np.ascontiguousarray(a), dtype=torch.float32)

        return Batch(t(path), t(self._scalars(k, u, x, m, beta, past, f)), t(past), t(beta[:, None]), t(load),
                     t(vol), t(np.clip(y, -8, 8)))

    def _scalars(self, k: int, u: np.ndarray, x: np.ndarray, m: np.ndarray, beta: np.ndarray, past: np.ndarray,
                 f: np.ndarray) -> np.ndarray:
        """Cross-sectional ranks in [-1, 1] of what per-window normalization would erase."""
        def ms(a: int, b: int = 0) -> np.ndarray:
            return (self.cum2[k - b, u] - self.cum2[k - a, u]) / (a - b)

        y = x[-252:]
        path = y.cumsum(0)
        down = f < 0
        cols = [beta, past[down].T @ f[down], ms(5), ms(21), ms(63), ms(252), y[:-21].sum(0), y[-21:].sum(0),
                y[-63:].sum(0), x[:-252].sum(0), np.abs(y[-21:]).max(0),
                ((y - y.mean(0)) ** 3).mean(0) / (y.std(0) ** 3 + 1e-12), path[-1] - path.max(0),
                np.abs(y).mean(0) / (y.std(0) + 1e-9), ms(21) / (ms(252) + 1e-12), ms(252) / (ms(504) + 1e-12)]
        n = max(len(u) - 1, 1)
        return np.stack([c.argsort(kind="stable").argsort(kind="stable") / n * 2 - 1 for c in cols], 1)
