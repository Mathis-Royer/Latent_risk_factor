"""Portfolios built from a covariance forecast, and how balanced their risk turned out to be."""

import numpy as np


def project_capped_simplex(v: np.ndarray, cap: float) -> np.ndarray:
    """Closest long-only weights summing to one with every weight <= cap."""
    lo, hi = v.min() - 1.0, v.max()
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.clip(v - mid, 0, cap).sum() > 1 else (lo, mid)
    w = np.clip(v - hi, 0, cap)
    return w / w.sum()


def entropy(share: np.ndarray) -> float:
    """Shannon entropy of non-negative shares summing to one."""
    p = share[share > 1e-12]
    return float(-(p * np.log(p)).sum())


def optimize(L: np.ndarray, F: np.ndarray, D: np.ndarray, alpha: float, cap: float = 0.05,
             iters: int = 400) -> np.ndarray:
    """
    Long-only weights minimizing variance / minimum variance - alpha * entropy of factor risk shares.

    :param L (np.ndarray): Exposures (N, K)
    :param F (np.ndarray): Factor covariance (K, K)
    :param D (np.ndarray): Specific variances (N,)
    :param alpha (float): Weight of the balance term; 0 gives minimum variance
    :param cap (float): Maximum weight per stock

    :return w (np.ndarray): Weights (N,)
    """
    n = len(D)
    Sigma = L @ F @ L.T + np.diag(D)
    scale = 1.0
    lam, V = np.linalg.eigh(L @ F @ L.T)
    k = min(L.shape[1], n)
    lam, V = np.maximum(lam[-k:], 0), V[:, -k:]

    def value(w: np.ndarray, a: float) -> tuple[float, np.ndarray]:
        g = Sigma @ w
        obj, grad = float(w @ g) / scale, 2 * g / scale
        if a > 0:
            b = V.T @ w
            c = lam * b * b
            total = c.sum() + 1e-300
            q = np.maximum(c / total, 1e-12)
            h = entropy(q)
            obj -= a * h
            grad = grad + a * V @ (2 * lam * b / total * (np.log(q) + h))
        return obj, grad

    def descend(w: np.ndarray, a: float) -> np.ndarray:
        obj, grad = value(w, a)
        step = 0.05 / (np.abs(grad).max() + 1e-300)
        for _ in range(iters):
            for _ in range(20):
                new = project_capped_simplex(w - step * grad, cap)
                obj_new, grad_new = value(new, a)
                if obj_new <= obj - 1e-4 * ((new - w) ** 2).sum() / step:
                    break
                step *= 0.5
            else:
                return w
            move = np.abs(new - w).sum()
            w, obj, grad, step = new, obj_new, grad_new, step * 1.8
            if move < 1e-7:
                break
        return w

    w = descend(np.full(n, 1 / n), 0.0)
    if alpha > 0:
        scale = float(w @ Sigma @ w)
        w = descend(w, alpha)
    return w


def realized_balance(w: np.ndarray, returns: np.ndarray, n_factors: int = 10) -> dict[str, float]:
    """
    How evenly the risk actually taken was spread, judged by the same referee for every method.

    The referee is the principal components of the stocks' own returns over the period given, so no model
    is judged with its own factors.

    :param w (np.ndarray): Weights (N,)
    :param returns (np.ndarray): Daily returns around and during the holding period (T, N)
    :param n_factors (int): Principal components counted one by one; the rest is specific risk

    :return balance (dict): effective_bets (1 = one source of risk) and top_share (largest source)
    """
    S = np.cov(returns.T)
    lam, V = np.linalg.eigh(S)
    c = np.maximum(lam[-n_factors:], 0) * (V[:, -n_factors:].T @ w) ** 2
    total = float(w @ S @ w)
    share = np.append(c, max(total - c.sum(), 0.0)) / total
    return {"effective_bets": float(np.exp(entropy(share))), "top_share": float(share.max())}
