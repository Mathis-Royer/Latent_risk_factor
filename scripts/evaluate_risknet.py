"""Judge the risk models on years they did not learn from. Every model gets every figure, every time.

Usage:
    python scripts/evaluate_risknet.py measure --before 2014 --end 2018     # models that learned before 2014
    python scripts/evaluate_risknet.py report

measure: every 20 trading days, each model forecasts the correlations of all the tradable stocks; its error is noted and
five portfolios are built from it (src/risknet/portfolio.py), with the same volatilities and the same views for all.
report: follows these portfolios day by day with costs (src/risknet/backtest.py); writes accounts.csv and tables.md.
"""

import argparse
import csv
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Any

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.risknet import portfolio  # noqa: E402
from src.risknet.backtest import Frictions, Order, bill_rate, indicators, sharpe_interval, simulate  # noqa: E402
from src.risknet.classic import pca, shrinkage  # noqa: E402
from src.risknet.data import FEATURES, HORIZON, Market  # noqa: E402
from src.risknet.model import fixed_kernels, gaussian_loss, linalg_device  # noqa: E402
from src.risknet.train import load  # noqa: E402
from src.risknet.volatility import fit_volatility, look, seen_variance, surprise  # noqa: E402

STEP, SLEEVES = 4, 3  # a decision every 4 grid dates (20 trading days); each third of the capital is held 60 days
VIEWS = (("return 12-1", 1), ("return 1 m", -1), ("variance 252 d", -1), ("return year 2", -1))
KINDS = ("hedged", "compact", "indexed", "prudent", "balanced")
CAPS = {"hedged": 0.02, "indexed": 0.03, "prudent": 0.03, "balanced": 0.05}
DEEP = 2e7  # dollars traded a day from which a stock may reach its limit
GAP = 0.04  # yearly volatility of the difference with the index
BILLS = "data/external/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"


def log_bets(w: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Log number of independent bets really held: entropy of the realised risk over its principal directions."""
    _, s, vt = torch.linalg.svd(r - r.mean(0), full_matrices=False)
    c = (s[:, None] * (vt @ w)) ** 2
    q = c / c.sum(0) + 1e-15
    return -(q * q.log()).sum(0)


def measure(a: argparse.Namespace) -> None:
    """Forecasts, errors and portfolios of every model at every date of a period."""
    market = Market(a.market, a.device)
    grid = market.grid(f"{a.before}-01-01", f"{a.end}-01-01", horizon=1)
    # The same rhythm from one period to the next, and no order before the first day: the models learned until its eve.
    grid = grid[grid % STEP == 0][a.part::a.parts]
    vol_w = fit_volatility(market, market.grid("1998-01-01", f"{a.before}-01-01", STEP))
    arms: dict[str, list] = {}
    for f in sorted(glob.glob(f"{a.runs}/cross{a.before}_*/model.pt")):
        name = os.path.basename(os.path.dirname(f)).split("_", 1)[1].rsplit("_s", 1)[0]
        if not a.arms or name in a.arms:
            arms.setdefault(name, []).append(load(f, a.device))
    os.makedirs(a.out, exist_ok=True)
    chip = Lock()  # one date at a time on the graphics chip, while the processor finishes the previous one

    def do(g: int) -> None:
        path = os.path.join(a.out, f"q_{market.reb[g]}.npz")
        if not os.path.exists(path):
            np.savez_compressed(path, **one_date(market, g, arms, vol_w, chip))  # type: ignore[arg-type]
            print(market.dates[market.reb[g]], flush=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(do, map(int, grid)))


@torch.no_grad()
def forecast(market: Market, g: int, arms: dict[str, list]) -> tuple[torch.Tensor, torch.Tensor, dict[str, list]]:
    """Features, coming returns, and the correlations each run of each model expects."""
    b = market.whole(g)
    d = linalg_device(b.e)  # the networks run on the graphics chip, the rest where decompositions exist
    out = {"pca": [pca(b, 40, 1260).to(d)], "shrinkage": [shrinkage(b, 1260).to(d)]}
    seen = {s: fixed_kernels(b, s) for s in {m.cfg.scales for ms in arms.values() for m in ms}}
    for name, models in arms.items():
        out[name] = [m(b, seen=seen[m.cfg.scales]).C.to(d) for m in models]
    return b.x[0].to(d), b.y.to(d), out


@torch.no_grad()
def one_date(market: Market, g: int, arms: dict[str, list], vol_w: np.ndarray, chip: Lock) -> dict[str, np.ndarray]:
    """Everything report needs about one decision date."""
    with chip:
        x, y, forecasts = forecast(market, g, arms)
        if market.device == "mps":
            torch.mps.empty_cache()
    k, u, d = int(market.reb[g]), market.members(g), x.device
    n, met = len(u), torch.tensor(np.flatnonzero(market.witness[u]), device=d)
    log_var = look(market, g) @ vol_w
    vol = torch.tensor(np.exp(log_var / 2), dtype=torch.float32, device=d)
    ahead = torch.tensor(np.clip(np.nan_to_num(market.ret[k:k + HORIZON][:, u]), -0.6, 0.6), device=d)
    full = len(ahead) == HORIZON
    # The same views for all: four known ones, four at random, and the mean of the known ones.
    known = torch.stack([sign * x[:, FEATURES.index(name)] for name, sign in VIEWS], 1)
    noise = torch.tensor(np.random.default_rng(k).normal(size=(n, 4)) * 0.58, dtype=torch.float32, device=d)
    gain = torch.cat([known, noise, known.mean(1, keepdim=True) * 2], 1)
    gain = (gain - gain.mean(0)) * vol[:, None]
    dollars = np.nanmedian(np.nan_to_num(market.dollars[k - 252:k][:, u]), 0)
    index = torch.tensor(dollars / dollars.sum(), dtype=torch.float32, device=d)
    # The less a stock trades, the less of it is held: a tenth of the limit at 2 million dollars a day.
    room = torch.tensor(dollars / DEEP, dtype=torch.float32, device=d).clamp(max=1)[:, None]
    caps = {t: c * room for t, c in CAPS.items()}
    out: dict[str, np.ndarray] = {}

    def note(name: str, value: Any) -> None:
        out[name] = np.asarray(value.cpu() if isinstance(value, torch.Tensor) else value, np.float32)

    def errors(C: torch.Tensor) -> list[float]:
        return [gaussian_loss(C, y).item(), gaussian_loss(C[:, met][:, :, met], y[:, :, met]).item()]
    mean = torch.cat([torch.stack(runs).mean(0) for runs in forecasts.values()])
    for i, (name, runs) in enumerate(forecasts.items()):
        if full:
            note(f"error_runs/{name}", [errors(C) for C in runs])
            note(f"error/{name}", errors(mean[i:i + 1]))
            note(f"error_real/{name}", gaussian_loss(mean[i:i + 1], (ahead / vol)[None]).item())
    S = mean * vol[:, None] * vol * 1e4  # variances of the order of one: easier on 32-bit numbers
    views = gain.expand(len(S), -1, -1)
    book = portfolio.hedged(S, views, caps["hedged"])
    mixed = [book[:, :, 8:], portfolio.compact(S, views[:, :, 8:], caps["hedged"], book[:, :, 8:]),
             portfolio.indexed(S, views[:, :, 8:], caps["indexed"], index, GAP / 252 ** 0.5 * 100),
             portfolio.prudent(S, caps["prudent"]), portfolio.balanced(S, caps["balanced"])]
    for i, name in enumerate(forecasts if full else []):
        active = mixed[2][i] - index[:, None]
        for kind, w, view in (("hedged", book[i], gain), ("compact", mixed[1][i], gain[:, 8:]),
                              ("indexed", active, gain[:, 8:])):
            note(f"risk_{kind}/{name}", ((ahead @ w) ** 2).mean(0).log() - 2 * (view * w).sum(0).log())
        both = torch.cat([mixed[0][i], mixed[1][i], active, mixed[3][i], mixed[4][i]], 1)
        note(f"bets/{name}", log_bets(both.cpu(), ahead.cpu()))
        note(f"promise/{name}", ((ahead @ both) ** 2).mean(0).log() - ((S[i] / 1e4 @ both) * both).sum(0).log())
    names = [f"{name}/{kind}" for kind in KINDS for name in forecasts] + ["index/reference", "equal weight/reference"]
    weights = torch.cat([*(w[:, :, 0] for w in mixed), index[None], torch.full((1, n), 1 / n, device=d)])
    seen_var = seen_variance(market, g) if full else np.full(n, np.nan)
    ok = np.isfinite(seen_var)
    note("vol_surprise", surprise(log_var[ok], seen_var[ok]).mean() if ok.any() else np.nan)
    return out | {"row": np.array(k), "permno": market.permno[u], "names": np.array(names),
                  "dollars": dollars.astype(np.float32), "weights": weights.cpu().numpy().astype(np.float32)}


def compare(d: np.ndarray, lag: int = 12) -> tuple[float, float]:
    """Mean of paired differences and its t, corrected for links over `lag` dates (12 dates = one year)."""
    n, z = len(d), d - d.mean()
    lag = min(lag, n // 3)
    spread = (z @ z + 2 * sum((1 - j / (lag + 1)) * (z[j:] @ z[:-j]) for j in range(1, lag + 1))) ** 0.5 / n
    return float(d.mean()), float(d.mean() / spread) if spread > 0 else 0.0


def table(head: list[str], rows: list[list[str]]) -> str:
    """Markdown table."""
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows]) + "\n"


def forecast_tables(data: list[dict[str, np.ndarray]], years: np.ndarray, periods: list[tuple[int, int]]) -> str:
    """Error of every model, then the risk its portfolios took; everything is paired with the linear model."""
    arms, ref = [k[6:] for k in data[0] if k.startswith("error/")], "linear"
    best = "attention" if "attention" in arms else ref

    def get(kind: str, arm: str) -> np.ndarray:
        return np.array([z[f"{kind}/{arm}"] for z in data])

    def change(x: np.ndarray, y: np.ndarray) -> str:
        m, t = compare((x - y) / 2)
        return f"{100 * (np.exp(m) - 1):+.1f} % (t {t:+.1f})"
    rows, uses = [], []
    for arm in arms:
        e, e0 = get("error", arm), get("error", ref)
        m, t = compare(e[:, 0] - e0[:, 0])
        single, usual = (get("error_runs", name)[:, :, 0].mean(1) for name in (arm, best))
        gap, sure = compare(single - usual)
        apart = np.std(get("error_runs", arm)[:, :, 0].mean(0))
        rows.append([arm, str(get("error_runs", arm).shape[1]), f"{e[:, 0].mean():.4f}",
                     f"{single.mean():.4f}", f"{gap:+.4f} (t {sure:+.1f})", f"{e[:, 1].mean():.4f}",
                     f"{get('error_real', arm).mean():.4f}", f"{m:+.4f} (t {t:+.1f})", f"{apart:.4f}",
                     *(f"{(e - e0)[(years >= p) & (years < q), 0].mean():+.4f}" for p, q in periods)])
        h, h0 = get("risk_hedged", arm), get("risk_hedged", ref)
        bets, promise = get("bets", arm), get("promise", arm)
        uses.append([arm, change(h[:, :4].mean(1), h0[:, :4].mean(1)), change(h[:, 4:8].mean(1), h0[:, 4:8].mean(1)),
                     change(h[:, 8], h0[:, 8]),
                     *(change(get(f"risk_{k}", arm)[:, 0], get(f"risk_{k}", ref)[:, 0]) for k in KINDS[1:3]),
                     *(f"{x:.1f}" for x in np.exp(bets.mean(0))),
                     *(f"{x:.2f}" for x in np.exp(promise.mean(0) / 2))])
    spans = [f"{p}-{q - 1}" for p, q in periods]
    return ("## Error of the forecast (lower is better)\n\n" + table(
        ["model", "runs", "error", "one run", f"one run against {best}", "companies never met", "at real size",
         "against linear", "runs apart", *(f"against linear {x}" for x in spans)], rows)
        + "\n## Risk taken by the portfolios\n\nVolatility for the same expected gain, against the linear model; "
          "independent bets held; volatility seen divided by volatility promised (1 = honest).\n\n" + table(
        ["model", "hedged, 4 known views", "hedged, random views", "hedged, mixed view", "200 stocks", "near an index",
         *(f"bets {k}" for k in KINDS), *(f"seen/promised {k}" for k in KINDS)], uses))


def report(a: argparse.Namespace) -> None:
    """Accounts and tables from the files of `measure`."""
    files = sorted(glob.glob(f"{a.out}/q_*.npz"), key=lambda f: int(f[:-4].rsplit("_", 1)[1]))
    data = [dict(np.load(f)) for f in files]
    market = Market(a.market, describe=False)
    names = [str(x) for x in data[0]["names"]]
    orders = []
    for z in data:  # stocks are saved by number: the file may have been built again since
        column = market.columns(z["permno"])
        orders.append(Order(int(z["row"]), column[column >= 0], z["weights"][:, column >= 0]))
    first = orders[SLEEVES - 1].row + 1
    end = min(orders[-1].row + STEP * 5 + 1, market.T)
    bill = bill_rate(BILLS, market.dates)[first:end]
    cuts = sorted({int(x) for x in a.periods})
    spans = list(zip(cuts[:-1], cuts[1:]))
    year = market.dates[first:end].astype("datetime64[Y]").astype(int) + 1970
    days = {"whole": year > 0} | {f"{p}-{q - 1}": (year >= p) & (year < q) for p, q in spans}
    rows, text = [], []
    for label, f in (("base", Frictions()), ("no cost", Frictions(cost=0, short_fee=0)),
                     ("double cost", Frictions(cost=2, short_fee=2)),
                     ("failures lose all", Frictions(failure_loss=1.0)),
                     ("same close", Frictions(delay=0))):
        out = simulate(market.ret, market.price, market.dollars, np.pad(bill, (first, market.T - end)), orders, first,
                       end, a.sleeves, f)
        for span, d in days.items():
            if d.sum() < 63 or (span != "whole" and label != "base"):
                continue
            part, cash = {k: v[d] for k, v in out.items()}, bill[d]
            index = part["return"][:, names.index("index/reference")]
            for p, name in enumerate(names):
                model, kind = name.split("/")
                ref = names.index(f"linear/{kind}") if kind in KINDS else p
                low, high = sharpe_interval(part["return"][:, p] - cash, part["return"][:, ref] - cash)
                rows.append({"account": label, "years": span, "portfolio": kind, "model": model,
                             **indicators(part, p, cash, index),
                             "Sharpe - linear, low": low, "Sharpe - linear, high": high})
        if label == "base":
            np.savez_compressed(f"{a.out}/daily.npz", names=np.array(names), dates=market.dates[first:end], bill=bill,
                                **out)  # type: ignore[arg-type]
    with open(f"{a.out}/accounts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    known = [z for z in data if "error/pca" in z]
    years = np.array([int(str(market.dates[int(z["row"])])[:4]) for z in known])
    text.append(f"{market.dates[first]} to {market.dates[end - 1]}, {len(orders)} decisions, "
                f"{np.mean([len(o.stocks) for o in orders]):.0f} tradable stocks on average, "
                f"positions held {a.sleeves * STEP * 5} trading days.\n")
    text.append(forecast_tables(known, years, spans))
    for kind in (*KINDS, "reference"):
        lines = [r for r in rows if r["portfolio"] == kind and r["account"] == "base" and r["years"] == "whole"]
        text.append(f"\n## Account: {kind}, after costs\n\n" + table(["model", *list(lines[0])[4:]], [
            [r["model"], *(f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}" for v in list(r.values())[4:])] for r in lines]))
    with open(f"{a.out}/tables.md", "w") as f:
        f.write("\n".join(text))
    print("\n".join(text))


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("measure", "report"))
    p.add_argument("--market", default="data/panels/market.npz")
    p.add_argument("--runs", default="results/risknet/final")
    p.add_argument("--before", type=int, help="Models that learned before this year")
    p.add_argument("--end", type=int, help="First year not judged with these models")
    p.add_argument("--arms", nargs="*", default=[])
    p.add_argument("--out", default="results/risknet/eval")
    p.add_argument("--periods", nargs="+", default=["2014", "2018", "2022", "2027"], help="Bounds of the sub-periods")
    p.add_argument("--sleeves", type=int, default=SLEEVES, help="Parts of the capital renewed in turn (report)")
    p.add_argument("--part", type=int, default=0, help="This process does dates part, part + parts...")
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                   "mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    measure(a) if a.action == "measure" else report(a)


if __name__ == "__main__":
    main()
