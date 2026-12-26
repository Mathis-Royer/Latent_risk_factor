"""Stocks plus a variable share of cash, judged on the Sharpe ratio above the Treasury-bill rate.

Usage:
    python scripts/backtest_cash.py --panel data/panels/top500.npz --start 2016-01-01 --end 2022-01-01

Every method picks its weights in the 500 most traded stocks for 63 days. Three sleeves start 21 days apart and are
averaged, so that no result hangs on one lucky date. With the cash rule, the share invested on day t is
min(1, target / volatility), the volatility being an exponential average (0.94) of the portfolio's own squared returns
up to day t - 2: one full day is left to trade. Cash earns the bill rate. Every trade costs 0.1 % of what is traded.
A date uses the models whose fitting and choice years are over: fold 2018 from 2020 on.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.compare_styles import FILES, load_factors, named_risks, solve_styles  # noqa: E402
from scripts.train_allocator import load_allocator  # noqa: E402
from src.forecast_vae.allocate import solve  # noqa: E402
from src.forecast_vae.cross import CrossConfig, CrossVAE, cross_batch, pca_correlation  # noqa: E402
from src.forecast_vae.data import Panel  # noqa: E402

HOLD, SLEEVES, COST, DECAY = 63, 3, 0.001, 0.94


def bill_rate(folder: str, dates: np.ndarray) -> np.ndarray:
    """Daily Treasury-bill return; the last known value is carried forward."""
    import zipfile
    with zipfile.ZipFile(os.path.join(folder, FILES[0])) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    known = {x[0].strip(): float(x[6]) / 100 for x in (line.split(",") for line in text.splitlines())
             if len(x) == 7 and x[0].strip().isdigit()}
    out, last = np.zeros(len(dates)), 0.0
    for i, d in enumerate(dates.astype("datetime64[D]")):
        last = known.get(str(d).replace("-", ""), last)
        out[i] = last
    return out


class Methods:
    """Weights of every method at one date, models averaged over seeds."""

    def __init__(self, panel: Panel, runs: str, factors: np.ndarray, seeds: tuple[int, ...] = (0, 1, 2)) -> None:
        self.panel, self.factors = panel, factors
        self.models: dict[tuple[int, str], list] = {}
        for fold in (2014, 2016, 2018):
            for arm in ("twin", "vaelocal"):
                for s in seeds:
                    c = torch.load(f"{runs}/pilot_cross{fold}_{arm}_s{s}/best.pt", map_location="cpu",
                                   weights_only=True)
                    m = CrossVAE(CrossConfig(**c["cfg"])).eval()
                    m.load_state_dict(c["model"])
                    self.models.setdefault((fold, arm), []).append(m)
            for arm in ("net", "free"):
                self.models[fold, arm] = [load_allocator(f"{runs}/pilot_cross{fold}_{arm}b_s{s}/best.pt", "cpu")
                                          for s in seeds]

    def weights(self, k: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Universe at row k and weights of each method, from rows < k only."""
        panel, u = self.panel, self.panel.members(k)
        year = int(str(panel.dates[k])[:4])
        fold = max(f for f in (2014, 2016, 2018) if f + 2 <= year)
        cfg = self.models[fold, "twin"][0].cfg
        b = known_only(panel, k, cfg)
        rel = b.vol / b.vol.median()

        def classic(C: torch.Tensor) -> np.ndarray:
            return solve(C * torch.outer(rel, rel), -rel.log()).numpy()
        past = slice(k - 252, k)
        f = self.factors[past]
        ok = np.isfinite(f).all(1)
        A, D = named_risks(panel.r[past][ok][:, u].astype(float), f[ok], b.vol.numpy() ** 2)
        w = {"equal weight": np.full(len(u), 1 / len(u)), "value/growth etc.": solve_styles(A, D, False).numpy()}
        with torch.no_grad():
            w["PCA"] = classic(pca_correlation(panel, k, cfg, stocks=u).float())
            for arm, name in (("twin", "linear"), ("vaelocal", "VAE")):
                w[name] = classic(torch.stack([m.correlation(b, False)[0] for m in self.models[fold, arm]]).mean(0))
            for arm, name in (("net", "VAE trained on portfolio"), ("free", "network alone")):
                w[name] = torch.stack([m(b)["w"] for m in self.models[fold, arm]]).mean(0).numpy()
        return u, w


def load_padded(path: str) -> tuple[Panel, int]:
    """Panel with HOLD empty days added at the end, so that the last weeks can be traded; and its true length."""
    z = np.load(path)
    r, dates = z["returns"].astype(np.float32), z["dates"]
    more = dates[-1] + np.arange(1, HOLD + 1)
    r = np.vstack([r, np.full((HOLD, r.shape[1]), np.nan, np.float32)])
    return Panel(r, np.concatenate([dates, more]), z["reb"], z["universe"]), len(dates)


def known_only(panel: Panel, k: int, cfg: CrossConfig):  # noqa: ANN201
    """Inputs at row k. The future returns the batch also carries are erased: nothing here may read them."""
    b = cross_batch(panel, k, cfg, "cpu")
    b.future = torch.full_like(b.future, torch.nan)
    return b


def simulate(panel: Panel, methods: Methods, start: int, end: int) -> tuple[dict[str, np.ndarray], dict[str, list]]:
    """Daily returns of each fully invested method on rows start..end-1, trading costs paid, and its turnover."""
    step = HOLD // SLEEVES
    # The first sleeves start before the period, so that all three are invested from its first day.
    first = start - (SLEEVES - 1) * step
    out: dict[str, np.ndarray] = {}
    traded: dict[str, list] = {}
    old: dict[tuple[str, int], np.ndarray] = {}
    for j, k in enumerate(range(first, end, step)):
        u, ws = methods.weights(k)
        for name, x in ws.items():
            w = np.zeros(panel.r.shape[1])
            w[u] = x
            key = (name, j % SLEEVES)
            turn = np.abs(w - old[key]).sum() if key in old else 1.0
            traded.setdefault(name, []).append(turn)
            r = out.setdefault(name, np.zeros((SLEEVES, end)))
            for d in range(k, min(k + HOLD, end)):
                day = float(w @ panel.r[d])
                r[j % SLEEVES, d] = day - (COST * turn if d == k and k >= start else 0)
                w = w * (1 + panel.r[d]) / (1 + day)
            old[key] = w
    return {n: r.mean(0)[start:end] for n, r in out.items()}, traded


def cash_rule(r: np.ndarray, bill: np.ndarray, target: float, before: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Invest less when recent risk is high.

    :param r (np.ndarray): Daily returns fully invested (T,)
    :param bill (np.ndarray): Daily return of cash (T,)
    :param target (float): Yearly volatility aimed at
    :param before (np.ndarray): Returns of the same kind before the period, to start the volatility estimate

    :return out (np.ndarray): Daily returns with cash, costs paid
    :return share (np.ndarray): Share invested each day
    """
    z = np.concatenate([before, r])
    n, var = len(before), float((before ** 2).mean())
    share = np.empty(len(r))
    for t in range(len(z)):
        if t >= 2:
            var = DECAY * var + (1 - DECAY) * z[t - 2] ** 2
        if t >= n:
            share[t - n] = min(1.0, target / (var * 252) ** 0.5)
    cost = COST * np.abs(np.diff(share, prepend=share[0]))
    return share * r + (1 - share) * bill - cost, share


def sharpe(x: np.ndarray) -> np.ndarray:
    """Yearly Sharpe ratio of excess returns, along the last axis."""
    return x.mean(-1) / x.std(-1) * 252 ** 0.5


def compare(x: np.ndarray, y: np.ndarray, draws: int = 4000, block: int = 21) -> tuple[float, float, float]:
    """Sharpe of x minus Sharpe of y with a 95 % interval, resampling the same blocks of days for both."""
    g = np.random.default_rng(0)
    n = len(x)
    i = (g.integers(0, n, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
    d = sharpe(x[i]) - sharpe(y[i])
    return float(sharpe(x) - sharpe(y)), *np.quantile(d, [0.025, 0.975]).tolist()


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--runs", default="results/fvae/final")
    p.add_argument("--factors", default="data/external")
    p.add_argument("--target", type=float, default=0.08)
    p.add_argument("--save", help="JSON file for the daily returns")
    a = p.parse_args()
    torch.set_num_threads(4)
    panel, length = load_padded(a.panel)
    s, e = panel.row(a.start), min(panel.row(a.end), length)
    bill = bill_rate(a.factors, panel.dates)
    methods = Methods(panel, a.runs, load_factors(a.factors, panel.dates))
    raw, traded = simulate(panel, methods, s, e)
    rf, market = bill[s:e], panel.market
    print(f"{panel.dates[s]} to {panel.dates[e - 1]}, {e - s} days, bill rate {rf.mean() * 252:.1%} a year")
    print(f"{'':26s}{'return':>8s}{'vol':>7s}{'loss':>7s}{'Sharpe':>8s}{'turnover':>9s} |{'invested':>9s}{'return':>8s}"
          f"{'vol':>7s}{'loss':>7s}{'Sharpe':>8s} | cash rule minus full, 95 % interval")
    ex: dict[str, np.ndarray] = {}
    for name, r in raw.items():
        # Start of the risk estimate: the universe's average stock, scaled down as every method is less volatile.
        x, share = cash_rule(r, rf, a.target, 0.7 * market[s - 63:s].astype(float))
        ex[name], ex[name + " + cash"] = r - rf, x - rf

        def line(y: np.ndarray) -> str:
            nav = np.cumprod(1 + y)
            return (f"{nav[-1] ** (252 / len(y)) - 1:8.1%}{y.std() * 252 ** 0.5:7.1%}"
                    f"{(1 - nav / np.maximum.accumulate(nav)).max():7.1%}{float(sharpe(y - rf)):8.2f}")
        d, lo, hi = compare(ex[name + " + cash"], ex[name])
        yearly = float(np.mean(traded[name][SLEEVES:])) * 4
        print(f"{name:26s}{line(r)}{yearly:8.1f}x |{share.mean():9.0%}{line(x)} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    print("\nSharpe against linear: fully invested | with the cash rule")
    for name in raw:
        if name != "linear":
            pairs = [compare(ex[name + c], ex["linear" + c]) for c in ("", " + cash")]
            print(f"{name:26s}" + " | ".join(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]" for d, lo, hi in pairs))
    if a.save:
        with open(a.save, "w") as f:
            json.dump({"dates": [str(d) for d in panel.dates[s:e]], "bill": rf.tolist(),
                       "excess": {n: x.tolist() for n, x in ex.items()}}, f)


if __name__ == "__main__":
    main()
