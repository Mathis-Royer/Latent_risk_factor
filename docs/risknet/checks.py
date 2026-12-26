"""Questions asked after the final accounts, to explain them. Run from the project root:

    python docs/risknet/checks.py why      # where the network's advantage comes from; whom each model thinks alike
    python docs/risknet/checks.py single   # one run of the network against the one run of each other network
    python docs/risknet/checks.py views    # what the public views earned before costs
    python docs/risknet/checks.py index    # our index against the official return of the American market
    python docs/risknet/checks.py balance  # was balance over the five classical sources of risk paid? public data only
    python docs/risknet/checks.py volatility  # the learned volatility forecast against the usual averages

`single` needs the portfolios of single runs: scripts/evaluate_risknet.py measure, with a folder that holds only the
runs of seed 0, written in results/risknet/eval_one.
"""

import argparse
import glob
import os
import sys
import zipfile
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.evaluate_risknet import BILLS, STEP, VIEWS, compare  # noqa: E402
from src.risknet.backtest import sharpe, sharpe_interval  # noqa: E402
from src.risknet.classic import pca  # noqa: E402
from src.risknet.data import FEATURES, Market  # noqa: E402
from src.risknet.model import fixed_kernels, gaussian_loss, kernel  # noqa: E402
from src.risknet.train import load  # noqa: E402
from src.risknet.volatility import fit_volatility, look, seen_variance, surprise  # noqa: E402

FOLDS = ((2014, 2018), (2018, 2022), (2022, 2027))
SCALES = ("daily", "night", "intraday")
LEVELS, LATENT = ("linear", "attention", "everything"), ("bottleneck", "student", "vae")
KNOWN = ("AAPL", "NVDA", "JPM", "XOM", "WMT", "PFE", "NEM", "DAL", "DHI", "MSTR")


def read(folder: str) -> dict[int, dict[str, np.ndarray]]:
    """Files of `evaluate_risknet.py measure`, by row of the decision."""
    paths = {int(f[:-4].rsplit("_", 1)[1]): f for f in glob.glob(f"{folder}/q_*.npz")}
    return {k: dict(np.load(paths[k])) for k in sorted(paths)}


def alike(C: torch.Tensor) -> torch.Tensor:
    """Correlations left by a forecast (n, n) once its own market is removed; own column emptied."""
    b = C.sum(1) / C.sum().sqrt()
    E = C - b[:, None] * b
    s = torch.diagonal(E).clamp(min=1e-6).rsqrt()
    return (E * s[:, None] * s).fill_diagonal_(-9)


@torch.no_grad()
def why(a: argparse.Namespace) -> None:
    """Error with three levels of common risk (own, the linear model's, the one really seen); error on the companies
    never met and on as many companies met; and quality of the ten stocks that each model finds most alike: how much
    they moved together afterwards, market removed."""
    market, rows, near = Market(a.market, a.device), defaultdict(list), defaultdict(list)
    for first, last in FOLDS:
        grid = market.grid(f"{first}-01-01", f"{last}-01-01")
        grid = grid[grid % (6 * STEP) == 0]  # one quarter in two, never overlapping
        nets = {name: [load(f, a.device) for f in sorted(glob.glob(f"{a.runs}/cross{first}_{name}_s*/model.pt"))]
                for name in LEVELS + LATENT}
        for g in map(int, grid):
            b, n = market.whole(g), len(market.members(g))
            y, seen = b.y[0], fixed_kernels(b, SCALES)
            pairs, never = n * (n - 1), market.witness[market.members(g)]
            sets = {"never met": np.flatnonzero(never), "met": np.random.default_rng(g).choice(
                np.flatnonzero(~never), never.sum(), replace=False)}
            real = ((y.sum(1) ** 2).mean() - (y ** 2).mean(0).sum()) / pairs
            linear = torch.stack([m(b, seen=seen).C for m in nets["linear"][:1]]).mean(0)
            level = {"own": None, "linear": (linear.sum((1, 2)) - n) / pairs, "seen": real[None]}
            truth, forecasts = kernel(b.y)[0][0], {"pca": pca(b, 40, 1260)}
            rows["seen"].append(real.item())
            for name, runs in nets.items():
                for kind, x in level.items() if name in LEVELS else [("own", None)]:
                    C = torch.stack([m(b, seen=seen, level=x).C for m in (runs[:1] if name == "linear" else runs)])
                    C = C.mean(0)
                    rows[name, kind].append(gaussian_loss(C, b.y).item())
                    if kind == "own":
                        forecasts[name] = C
                        rows[name].append(((C.sum() - n) / pairs).item())
                        for who, i in sets.items():
                            rows[name, who].append(gaussian_loss(C[:, i][:, :, i], b.y[:, :, i]).item())
            best = {name: alike(C[0].to(a.device)).topk(10, 1).indices for name, C in forecasts.items()}
            for name, i in (best | {"perfect": truth.clone().fill_diagonal_(-9).topk(10, 1).indices}).items():
                near[name].append(truth.gather(1, i).mean().item())
            tickers = market.ticker[market.members(g)]
            print(market.dates[market.reb[g]], n, flush=True)
            if a.device == "mps":
                torch.mps.empty_cache()
    base = np.array(rows["linear", "own"])
    print(f"\n{len(base)} quarters; mean correlation seen {np.mean(rows['seen']):.3f}")
    for name in LEVELS + LATENT:
        gap = np.abs(np.array(rows[name]) - rows["seen"]).mean()
        print(f"{name}: mean correlation forecast {np.mean(rows[name]):.3f}, usual gap with the one seen {gap:.3f}")
        for kind in ("own", "linear", "seen") if name in LEVELS else ():
            e = np.array(rows[name, kind])
            m, t = compare(e - base, 2)
            same, t2 = compare(e - np.array(rows["linear", kind]), 2)
            print(f"  level {kind:7s} error {e.mean():.4f}, against linear {m:+.4f} (t {t:+.1f}), "
                  f"against linear with the same level {same:+.4f} (t {t2:+.1f})")
    for who in ("never met", "met"):
        for name in ("attention", "everything"):
            m, t = compare(np.array(rows[name, who]) - rows["linear", who], 2)
            print(f"{name} against linear, on as many companies {who}: {m:+.4f} (t {t:+.1f})")
    print("\nCorrelation seen afterwards with the ten stocks found most alike, market removed")
    for name, x in near.items():
        m, t = compare(np.array(x) - near["linear"], 2)
        print(f"  {name:11s} {np.mean(x):.3f}  against linear {m:+.3f} (t {t:+.1f})")
    print("\nLast date: the most alike according to each model")
    for s in KNOWN:
        for name in ("linear", "attention") if s in tickers else ():
            i = int(np.flatnonzero(tickers == s)[0])
            print(f"  {s:5s} {name:10s}", " ".join(tickers[best[name][i].cpu().numpy()]))


def single(a: argparse.Namespace) -> None:
    """The network averages three runs in the main tables, most others have one: here everyone has one."""
    one, all_ = read(a.one), read(a.out)
    rows = [k for k in one if "error/attention" in one[k] and "error/attention" in all_.get(k, {})]
    print(f"{len(rows)} separate quarters")
    for text, key, i, half in (("error", "error", 0, 1), ("risk, mixed view", "risk_hedged", 8, 2),
                               ("risk, 200 stocks", "risk_compact", 0, 2), ("risk, near index", "risk_indexed", 0, 2)):
        for other in ("linear", "bottleneck", "student", "everything", "vae"):
            m, t = compare(np.array([one[k][f"{key}/attention"][i] - all_[k][f"{key}/{other}"][i] for k in rows])
                           / half, 4)
            size = f"{m:+.4f}" if half == 1 else f"{100 * (np.exp(m) - 1):+.1f} %"
            print(f"  {text:20s} against {other:11s} {size} (t {t:+.1f})")


def views(a: argparse.Namespace) -> None:
    """Did the portfolios lose because of the model or because the views were empty? Gains before any cost."""
    market, out, weights = Market(a.market), defaultdict(list), {}
    for k, z in read(a.out).items():
        if "risk_hedged/linear" not in z:
            continue
        year = int(str(market.dates[k])[:4])
        fold = max(first for first, _ in FOLDS if first <= year)
        if fold not in weights:
            weights[fold] = fit_volatility(market, market.grid("1998-01-01", f"{fold}-01-01", STEP))
        g, names = int(np.flatnonzero(market.reb == k)[0]), [str(x) for x in z["names"]]
        u, column = market.members(g), market.columns(z["permno"])
        held = np.zeros((len(names), len(market.permno)), np.float32)
        held[:, column[column >= 0]] = z["weights"][:, column >= 0]
        vol = np.exp(look(market, g) @ weights[fold] / 2)
        x = market.x[g, :len(u)].float().numpy()
        view = np.sum([sign * x[:, FEATURES.index(name)] for name, sign in VIEWS], 0)
        gain = (view - view.mean()) / 2 * vol
        after = np.nan_to_num(market.ret[k + 1:k + 1 + 3 * 5 * STEP][:, u])
        index = held[names.index("index/reference"), u]
        for w, name in zip(held[:, u], names):
            model, kind = name.split("/")
            if kind in ("hedged", "compact", "indexed"):
                w = w - index if kind == "indexed" else w
                path = after @ w
                out[kind, model].append((gain @ w, path.sum(), (path ** 2).mean() ** 0.5))
    for (kind, model), trades in out.items():
        promised, earned, risk = np.array(trades).T
        base = np.array(out[kind, "linear"]).T
        t = compare(earned / promised - base[1] / base[0])[1]
        print(f"{kind:8s} {model:11s} earned in 60 days {100 * earned.mean():+.2f} %, risk {100 * risk.mean():.2f} % a "
              f"day, earned/risk a year {earned.mean() / risk.mean() / 60 * 252 ** 0.5:+.2f}; for the same view, "
              f"against linear t {t:+.1f}")


def volatility(a: argparse.Namespace) -> None:
    """Error of the 18 learned weights on later years, against averages of past variances that anyone would use."""
    market, rows = Market(a.market), defaultdict(list)
    for first, last in FOLDS:
        w = fit_volatility(market, market.grid("1998-01-01", f"{first}-01-01", STEP))
        grid = market.grid(f"{first}-01-01", f"{last}-01-01")
        for g in map(int, grid[grid % (3 * STEP) == 0]):
            seen, x = seen_variance(market, g), look(market, g)
            half, ok = x.shape[1] // 2, np.isfinite(seen)
            past = x[:, :half] + x[:, half:-1]  # logs: exponential average, then means over 5, 21, 63 and 252 days
            for name, v in (("learned", x @ w), ("exponential average", past[:, 0]), ("63 days", past[:, 3]),
                            ("252 days", past[:, 4]), ("mean of 5, 21, 63, 252", past[:, 1:5].mean(1))):
                rows[name].append(surprise(v[ok], seen[ok]).mean())
    base = np.array(rows["learned"])
    for name, e in rows.items():
        change, t = 100 * (base.mean() / np.mean(e) - 1), compare(base - np.array(e), 4)[1]
        print(f"{name:23s} error {np.mean(e):.3f}, learned against it {change:+.0f} % (t {t:+.1f}), {len(e)} quarters")


def public() -> dict[str, np.ndarray]:
    """Daily returns of the market, size, value, profitability and investment factors, then bills (French library)."""
    with zipfile.ZipFile(BILLS) as f:
        lines = [x.split(",") for x in f.read(f.namelist()[0]).decode("latin-1").splitlines()]
    return {x[0].strip(): np.array(x[1:], float) / 100 for x in lines if len(x) == 7 and x[0].strip().isdigit()}


def balance(_: argparse.Namespace) -> None:
    """The five factors at equal risk (volatility of the last 252 days), before any cost, against the market alone."""
    rows = public()
    days, x = np.array([int(d) // 10000 for d in rows]), np.array(list(rows.values()))[:, :5]
    size = 1 / np.array([x[max(0, i - 252):max(i, 63)].std(0) for i in range(len(x))])
    mix = (x * size).sum(1) / size.sum(1)
    for first, last in ((1995, 2014), (2014, 2027), *FOLDS):
        d = (days >= first) & (days < last)
        for name, y in (("five sources at equal risk", mix[d]), ("market alone", x[d, 0])):
            low, high = sharpe_interval(y)
            print(f"{first}-{last - 1} {name:27s} Sharpe {sharpe(y):.2f} [{low:.2f}, {high:.2f}]")


def index(a: argparse.Namespace) -> None:
    """Our index holds stocks in proportion to the dollars they trade; the official market, to what they are worth."""
    z = np.load(f"{a.out}/daily.npz")
    known = {day: x[0] + x[5] for day, x in public().items()}
    days = [str(d).replace("-", "") for d in z["dates"].astype("datetime64[D]")]
    ok = np.array([d in known for d in days])
    ours = z["return"][ok, list(z["names"]).index("index/reference")]
    official = np.array([known[d] for d in days if d in known])
    a_year = 252 * 100
    print(f"{ok.sum()} days: ours {a_year * ours.mean():.1f} % a year, official {a_year * official.mean():.1f} %, "
          f"correlation {np.corrcoef(ours, official)[0, 1]:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", choices=("why", "single", "views", "index", "balance", "volatility"))
    p.add_argument("--market", default="data/panels/market.npz")
    p.add_argument("--runs", default="results/risknet/final")
    p.add_argument("--out", default="results/risknet/eval")
    p.add_argument("--one", default="results/risknet/eval_one")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = p.parse_args()
    globals()[args.question](args)
