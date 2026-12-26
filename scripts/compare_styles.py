"""Latent-risk portfolios against portfolios balanced over the classical named factors.

Usage:
    python scripts/compare_styles.py --panel data/panels/partial500.npz --runs results/fvae/alloc_dev results/fvae/final

Named factors: market, size, value (vs growth), profitability, investment (Kenneth French daily series) and momentum.
No accounting data here: a stock's exposure is its regression on the factor returns over the past year, known before
the holding quarter. The factors are correlated, so they are first turned into the closest uncorrelated ones (minimum
torsion, Meucci et al. 2015); shares of risk are then positive and add up to one.

styles         log variance - log bets, bets being the named factors plus each stock's specific risk: same recipe as
               the latent portfolios, only the definition of the risks changes
styles strict  as even as possible over seven boxes: the six factors and all specific risk together
Every portfolio is judged by both definitions.
"""

import argparse
import glob
import os
import re
import sys
import zipfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_allocator import half, load_allocator, portfolios  # noqa: E402
from src.forecast_vae.allocate import alloc_batch, capped, risk_split  # noqa: E402
from src.forecast_vae.cross import CrossConfig, CrossVAE  # noqa: E402
from src.forecast_vae.data import Panel  # noqa: E402

FILES = ("F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", "F-F_Momentum_Factor_daily_CSV.zip")
NAMES = ("market", "size", "value", "profitability", "investment", "momentum")
KEEP = ("equal weight", "classic pca", "classic twin", "classic vaelocal", "lin", "net", "free")


def load_factors(folder: str, dates: np.ndarray) -> np.ndarray:
    """Daily factor returns aligned on `dates` (T, 6), NaN where the source has none."""
    out = np.full((len(dates), 6), np.nan)
    where = {str(d).replace("-", "")[:8]: i for i, d in enumerate(dates.astype("datetime64[D]"))}
    for name, cols in zip(FILES, (slice(0, 5), slice(5, 6))):
        with zipfile.ZipFile(os.path.join(folder, name)) as z:
            text = z.read(z.namelist()[0]).decode("latin-1")
        for line in text.splitlines():
            x = line.split(",")
            i = where.get(x[0].strip())
            if i is not None:
                y = np.array([float(v) for v in x[1:]]) / 100
                out[i, cols] = np.where(y < -0.9, np.nan, y)[: 5 if cols.start == 0 else 1]
    return out


def torsion(F: np.ndarray) -> np.ndarray:
    """Matrix t such that t @ factors are uncorrelated and as close as possible to the factors."""
    sd = np.sqrt(np.diag(F))
    lam, v = np.linalg.eigh(F / np.outer(sd, sd))
    root = (v / np.sqrt(np.maximum(lam, 1e-8))) @ v.T
    return np.diag(sd) @ root @ np.diag(1 / sd)


def named_risks(r: np.ndarray, f: np.ndarray, var: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Loadings of each stock on uncorrelated named factors of unit variance, and specific variances.

    :param r (np.ndarray): Stock returns (T, N)
    :param f (np.ndarray): Factor returns (T, 6)
    :param var (np.ndarray | None): Variance forecasts (N,) the total must match

    :return A (np.ndarray): (N, 6)
    :return D (np.ndarray): (N,)
    """
    g = f - f.mean(0)
    F = g.T @ g / len(g)
    t = torsion(F)
    h = g @ t.T
    sd = h.std(0)
    A = (r - r.mean(0)).T @ (h / sd) / len(g)
    D = np.maximum(r.var(0) - (A ** 2).sum(1), 1e-7)
    if var is not None:
        k = var / (D + (A ** 2).sum(1))
        A, D = A * np.sqrt(k)[:, None], D * k
    return A, D


def solve_styles(A: np.ndarray, D: np.ndarray, strict: bool, steps: int = 400) -> torch.Tensor:
    """Long-only capped weights balanced over the named risks (Adam on the logits)."""
    scale = np.sqrt(D.mean())
    a, d = torch.tensor(A / scale, dtype=torch.float32), torch.tensor(D / scale ** 2, dtype=torch.float32)
    logits = (-0.5 * torch.log(d + (a ** 2).sum(1))).requires_grad_()
    opt = torch.optim.Adam([logits], 0.05)
    for _ in range(steps):
        w = capped(logits)
        own = w ** 2 * d
        c = torch.cat([(a.T @ w) ** 2, own.sum()[None] if strict else own])
        q = c / c.sum()
        bets = -(q * (q + 1e-12).log()).sum()
        loss = -bets if strict else c.sum().log() - bets
        opt.zero_grad()
        loss.backward()
        opt.step()
    return capped(logits.detach())


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--factors", default="data/external")
    p.add_argument("--groups", type=int, default=2, help="Random halves of the universe per quarter")
    p.add_argument("--tag", default="b", help="Setting of the allocators; those not found are skipped")
    a = p.parse_args()
    panel = Panel.load(a.panel)
    factors = load_factors(a.factors, panel.dates)
    rows: dict[str, list[list[float]]] = {}
    split: dict[str, list[np.ndarray]] = {}
    daily: dict[str, list[np.ndarray]] = {}
    held: dict[str, list[int]] = {}
    for run in a.runs:
        for twin in sorted(glob.glob(os.path.join(run, "pilot_cross????_twin_s0/best.pt"))):
            fold = int(re.search(r"cross(\d{4})", twin)[1])  # type: ignore[index]
            models, learned = {}, {}
            for arm in ("twin", "vaelocal"):
                s = torch.load(twin.replace("_twin_", f"_{arm}_"), map_location="cpu", weights_only=True)
                models[arm] = CrossVAE(CrossConfig(**s["cfg"])).eval()
                models[arm].load_state_dict(s["model"])
            for arm in ("lin", "net", "free"):
                path = twin.replace("_twin_", f"_{arm}{a.tag}_")
                if os.path.exists(path):
                    learned[arm] = load_allocator(path, "cpu")
            cfg = models["twin"].cfg
            for k in range(panel.row(f"{fold + 2}-01-01"), panel.row(f"{fold + 4}-01-01") - 62, 63):
                scores: dict[str, list[list[float]]] = {}
                shares: dict[str, list[np.ndarray]] = {}
                path_r: dict[str, list[np.ndarray]] = {}
                for g in range(a.groups):
                    u = half(panel, k, 1 + g)
                    b = alloc_batch(panel, k, cfg, "cpu", u)
                    past, ahead = slice(k - 252, k), slice(k, k + 63)
                    A, D = named_risks(panel.r[past][:, u].astype(float), factors[past], b.known.vol.numpy() ** 2)
                    with torch.no_grad():
                        w = {n: x for n, x in portfolios(panel, k, u, b, models, learned).items() if n in KEEP}
                    w["styles"], w["styles strict"] = solve_styles(A, D, False), solve_styles(A, D, True)
                    f = factors[ahead] - factors[ahead].mean(0)
                    h = f @ torsion(f.T @ f / 63).T
                    for name, x in w.items():
                        lv, lb = risk_split(x, b.lam, b.vec)
                        r = (b.returns @ x).numpy().astype(float)
                        # Seven boxes: realised share of each named factor, then the rest.
                        c = np.array([np.corrcoef(r, y)[0, 1] ** 2 for y in h.T])
                        q = np.append(c, max(1 - c.sum(), 0.0))
                        q /= q.sum()
                        named = float(np.exp(-(q * np.log(q + 1e-12)).sum()))
                        scores.setdefault(name, []).append([float(lv - lb), float(lb.exp()), named,
                                                            r.std() * 252 ** 0.5 * 100])
                        shares.setdefault(name, []).append(q)
                        path_r.setdefault(name, []).append(r)
                        held.setdefault(name, []).append(int((x > 0.001).sum()))
                for name in scores:
                    rows.setdefault(name, []).append(np.mean(scores[name], 0).tolist())
                    split.setdefault(name, []).append(np.mean(shares[name], 0))
                    daily.setdefault(name, []).append(np.stack(path_r[name]))
    full = {n: np.array(x) for n, x in rows.items()}
    ref = full["styles"]
    n = len(ref)
    print(f"{n} quarters; (t) against styles")
    print(f"{'':18s}{'score':>16s}{'latent bets':>15s}{'named bets':>15s}{'vol %':>14s}{'loss':>8s}{'sharpe':>8s}"
          f"{'stocks: mean, min-max':>24s}")
    for name, x in full.items():
        d = x[-n:] - ref if len(x) == n else np.zeros_like(ref)
        t = d.mean(0) / (d.std(0, ddof=1) / n ** 0.5 + 1e-12)
        r = np.concatenate(daily[name], 1)
        nav = np.cumprod(1 + r, 1)
        loss = (1 - nav / np.maximum.accumulate(nav, 1)).max(1).mean()
        print(f"{name:18s}" + "".join(f"{m:9.2f} ({u:+4.1f})" for m, u in zip(x.mean(0), t))
              + f"{loss:8.1%}{(r.mean(1) / r.std(1)).mean() * 252 ** 0.5:8.2f}"
              + f"{np.mean(held[name]):10.0f}, {min(held[name])}-{max(held[name])}")
    print("\nRealised share of risk: " + ", ".join(NAMES) + ", rest")
    for name, x in split.items():
        print(f"{name:18s}" + "".join(f"{v:9.0%}" for v in np.mean(x, 0)))


if __name__ == "__main__":
    main()
