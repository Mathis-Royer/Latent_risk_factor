"""Small checks behind the audit, each a few seconds to half a minute.

    python docs/audit_session_40288734_claude/checks.py FOLDER_OF_MATRICES                 (of data/panels/top500.npz)
    python docs/audit_session_40288734_claude/checks.py FOLDER_OF_MATRICES PANEL LEARNING_PANEL     (other stocks)
"""

import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd
import torch

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]

from books import log_bets, usable  # noqa: E402
from shared import compare, files, loss, read, unknown  # noqa: E402
from src.forecast_vae.allocate import solve  # noqa: E402


def session_portfolio(z: dict[str, np.ndarray], model: str, ok: np.ndarray) -> np.ndarray:
    """Weights of the audited portfolio: long only, balanced risks, at most 5 % per stock."""
    vol = torch.tensor(z["vol"][ok])
    rel = vol / vol.median()
    return solve(torch.tensor(z["C_" + model][np.ix_(ok, ok)]) * torch.outer(rel, rel), -rel.log()).numpy()


def gone_and_crash(folder: str) -> None:
    """Weight the audited portfolio puts on companies already gone; loss at the real size of returns."""
    raw = np.load("data/panels/top500.npz")
    dates = raw["dates"].astype(str)
    held, gap, day = [], [], []
    for f in files(folder):
        z = read(f)
        k, u = int(np.searchsorted(dates, str(z["date"])[:10])), z["stocks"]
        gone = ~np.isfinite(raw["returns"][k - 3:k][:, u]).any(0)
        held.append((gone.sum(), session_portfolio(z, "network", np.arange(len(u)))[gone].sum()))
        real = z["returns"].astype(float) / z["vol"]  # scaled by the forecast volatility only, nothing cut
        gap.append(loss(z["C_network"], real) - loss(z["C_linear"], real))
        day.append(str(z["date"])[:10])
    n, w = np.array(held).T
    d = np.array(gap)
    print(f"dates with companies already gone in the universe: {(n > 0).sum()} of {len(n)}; the audited portfolio "
          f"holds them on {(w > 0.01).sum()} dates, up to {w.max():.0%}")
    print("network minus linear, returns at their real size:", compare(d))
    print("  without the quarter of January 2020:", compare(np.delete(d, day.index("2020-01-06"))))


def long_only(folder: str) -> None:
    """The audited portfolio itself, companies already gone left out: volatility and independent bets by model."""
    vol: dict[str, list[float]] = {}
    bets: dict[str, list[float]] = {}
    for f in files(folder):
        z = read(f)
        ok = usable(z["year_before"])
        r = z["returns"][:, ok].astype(float)
        for m in ("linear", "pca", "network", "network_simulated", "control"):
            if "C_" + m in z:
                w = session_portfolio(z, m, ok).astype(float)
                vol.setdefault(m, []).append(float(np.log(((r @ w) ** 2).mean()) / 2))
                bets.setdefault(m, []).append(float(log_bets(w[:, None], r)[0]))
    print("audited long-only portfolio (volatility, independent bets, volatility against the linear model)")
    for m in vol:
        v = np.array(vol[m])
        print(f"  {m:20s}{100 * 252 ** 0.5 * np.exp(v.mean()):6.2f} %  {np.exp(np.mean(bets[m])):5.1f}  "
              f"{compare(v - np.array(vol['linear'])) if m != 'linear' else ''}")


def met_or_not(folder: str, panel: str, learning: str) -> None:
    """Gain of the network on stocks it met while learning and on the others, same number of stocks."""
    g = np.random.default_rng(0)
    gain: dict[str, list[float]] = {"never met": [], "met": []}
    for f in files(folder):
        z = read(f)
        new = unknown(z, panel, learning)
        size = min(new.sum(), (~new).sum())
        for name, pool in (("never met", np.flatnonzero(new)), ("met", np.flatnonzero(~new))):
            draws = [np.sort(g.choice(pool, size, replace=False)) for _ in range(2)]
            gain[name].append(float(np.mean([
                loss(z["C_network"][np.ix_(u, u)], z["target"][:, u])
                - loss(z["C_linear"][np.ix_(u, u)], z["target"][:, u]) for u in draws])))
    for name, x in gain.items():
        print(f"network minus linear, stocks {name}: {compare(np.array(x))}")
    print("  difference between the two groups:", compare(np.array(gain["never met"]) - np.array(gain["met"])))


def power(path: str = "results/fvae/holdout_2023.json") -> None:
    """Gap of Sharpe ratio that the 2023-2026 test finds 8 times out of 10 (21-day blocks)."""
    with open(path) as f:
        x = {a: np.array(v) for a, v in json.load(f)["excess"].items()}
    a, b = x["VAE"], x["linear"]
    g, n = np.random.default_rng(0), len(a)

    def sharpe(r: np.ndarray) -> np.ndarray:
        return r.mean(1) / r.std(1) * 252 ** 0.5
    rows = (g.integers(n, size=(3000, -(-n // 21), 1)) + np.arange(21)).reshape(3000, -1)[:, :n] % n
    error = float((sharpe(a[rows]) - sharpe(b[rows])).std())
    print(f"Sharpe, network minus linear: standard error {error:.2f} on {n / 252:.1f} years; smallest gap found 8 "
          f"times out of 10: {2.8 * error:.2f}; years needed for a true gap of 0.10: "
          f"{n / 252 * (2.8 * error / 0.1) ** 2:.0f}")


def momentum(path: str = "data/external/F-F_Momentum_Factor_daily_CSV.zip") -> None:
    """Sharpe ratio of the public momentum factor by period, before costs."""
    with zipfile.ZipFile(path) as z:
        rows = [a.split(",") for a in z.read(z.namelist()[0]).decode("latin-1").splitlines()]
    x = pd.Series({pd.Timestamp(a[0].strip()): float(a[1]) for a in rows if a[0].strip().isdigit()}) / 100
    x = x[x > -0.99]
    for start, end in (("1926", "2026"), ("1926", "2008"), ("2009", "2026"), ("2016", "2026")):
        y = x[start:end]
        print(f"momentum {start}-{end}: Sharpe {y.mean() / y.std() * 252 ** 0.5:+.2f} +- {(252 / len(y)) ** 0.5:.2f}")


if __name__ == "__main__":
    torch.set_num_threads(2)
    if len(sys.argv) > 3:
        met_or_not(*sys.argv[1:4])
        long_only(sys.argv[1])
    else:
        gone_and_crash(sys.argv[1])
        long_only(sys.argv[1])
        power()
        momentum()
