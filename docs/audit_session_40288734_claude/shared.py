"""Statistics and classical estimator shared by the audit scripts (run them from the project root)."""

import glob
import os

import numpy as np
from scipy.linalg import cholesky, solve_triangular


def files(folder: str) -> list[str]:
    """Cached quarters, oldest first."""
    return sorted(glob.glob(os.path.join(folder, "q_*.npz")), key=lambda f: int(f.split("_")[-1][:-4]))


def read(path: str) -> dict[str, np.ndarray]:
    """One cached quarter, with the matrices small_models.py has added next to it."""
    out = dict(np.load(path))
    extra = path.replace("q_", "small_")
    if os.path.exists(extra):
        out |= dict(np.load(extra))
    return out


def unknown(z: dict[str, np.ndarray], panel: str, learning: str) -> np.ndarray:
    """Stocks of a cached quarter that the models never met: absent from the learning panel until their choice years."""
    a, b = np.load(panel), np.load(learning)
    end = np.datetime64(f"{int(z['fold']) + 2}-01-01")
    met = np.unique(b["universe"][b["dates"][b["reb"]].astype("datetime64[D]") <= end])
    return ~np.isin(a["permno"][z["stocks"]], b["permno"][met[met >= 0]])


def loss(C: np.ndarray, y: np.ndarray) -> float:
    """Gaussian loss per stock-day, written independently from the audited code."""
    n = len(C)
    low = cholesky(C.astype(float) + 1e-6 * np.eye(n), lower=True)
    white = solve_triangular(low, y.T.astype(float), lower=True)
    return float(np.log(np.diag(low)).mean() + 0.5 * (white ** 2).sum() / y.size)


def compare(d: np.ndarray, lag: int = 4) -> str:
    """
    Mean of a paired difference, one value per quarter.

    :param d (np.ndarray): Differences; negative = the first model is better
    :param lag (int): Quarters over which neighbouring differences may be linked

    :return text (str): Mean, plain t, Newey-West t, 95 % interval from blocks of `lag` quarters, quarters won
    """
    n, m = len(d), d.mean()
    z = d - m
    long_run = z @ z + 2 * sum((1 - j / (lag + 1)) * (z[j:] @ z[:-j]) for j in range(1, lag + 1))
    starts = np.random.default_rng(0).integers(n, size=(10000, -(-n // lag)))
    rows = (starts[:, :, None] + np.arange(lag)).reshape(10000, -1)[:, :n] % n
    low, high = np.quantile(d[rows].mean(1), [0.025, 0.975])
    return (f"{m:+.4f}  t {m / d.std(ddof=1) * n ** 0.5:+5.1f}  corrected t {m * n / long_run ** 0.5:+5.1f}  "
            f"[{low:+.4f}, {high:+.4f}]  better in {(d < 0).sum()}/{n}")


def qis(x: np.ndarray) -> np.ndarray:
    """Correlation matrix by quadratic-inverse shrinkage (Ledoit and Wolf, 2022); x is (days, stocks)."""
    x = x - x.mean(0)
    n, p = len(x) - 1, x.shape[1]
    c = p / n
    lam, vec = np.linalg.eigh(x.T @ x / n)
    lam = np.maximum(lam, 0)
    h = min(c ** 2, 1 / c ** 2) ** 0.35 / p ** 0.35
    inv = 1 / lam[max(0, p - n):]
    L = np.repeat(inv[:, None], len(inv), 1)
    gap = L - L.T
    den = gap ** 2 + (h * L) ** 2
    theta, conj = (L * gap / den).mean(0), (h * L * L / den).mean(0)
    size = theta ** 2 + conj ** 2
    if p <= n:
        new = 1 / ((1 - c) ** 2 * inv + 2 * c * (1 - c) * inv * theta + c ** 2 * inv * size)
    else:
        new = np.concatenate([np.full(p - n, 1 / ((c - 1) * inv.mean())), 1 / (inv * size)])
    S = (vec * new) @ vec.T
    s = np.sqrt(np.diag(S))
    return S / np.outer(s, s)
