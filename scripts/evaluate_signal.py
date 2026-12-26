"""Does a forecast of returns make a portfolio that only buys earn more than its costs? Rules: docs/signal/protocol.md.

Usage:
    python scripts/evaluate_signal.py forecast --first 2014 --end 2026 --folds 2014 2018 2022 --runs 3
    python scripts/evaluate_signal.py report --first 2014 --end 2026
    python scripts/evaluate_signal.py daily --first 2014 --end 2026
    python scripts/evaluate_signal.py fairness --first 2004 --end 2014

forecast: every model learns, then forecasts the months of the period, which it has not seen.
report: accounts of every model with every figure, by period, with doubled costs and with other rules of purchase, then
those of the index leaning towards the good forecasts (second rule).
daily: the same portfolios followed day by day on the daily file, bought one day later: a check of the monthly accounts.
fairness: the same model judged on later years, on other companies of the same years, on years before those it learned.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.returns.account import Rule, follow, index, indicators, rank, t_stat  # noqa: E402
from src.returns.daily import leaning_orders, orders  # noqa: E402
from src.returns.models import apply, level, linear, moments, predict, train  # noqa: E402
from src.returns.monthly import LEARN, START, Base, month  # noqa: E402
from src.risknet import backtest  # noqa: E402

LINEAR = {"linear, prices only": ("Price", "Trading"), "linear": ()}
BILLS = "data/external/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
DAILY = ("return %", "volatility %", "Sharpe", "Sharpe low", "Sharpe high", "max drawdown %", "market beta", "stocks",
         "traded x/year", "costs %/year", "lost on failures %/year")
LAST = month(2025, 11)  # last month whose returns are exact: no decision after the month before
RULES = {"": Rule(), "costs doubled": Rule(cost=2.0), "equal purchases": Rule(power=0.0),
         "purchases by value": Rule(power=1.0), "sold as soon as out of the best tenth": Rule(keep=0.1),
         "a fifth of the stocks": Rule(buy=0.02, keep=0.06)}
LEANING = {"leaning index": {}, "leaning index, costs doubled": {"cost": 2.0},
           "leaning index, a third of the way each month": {"speed": 1 / 3}}


def skill(base: Base, score: np.ndarray, target: np.ndarray, first: int, end: int) -> np.ndarray:
    """Link between forecast and outcome over all the stocks of each month: weighted correlation of ranks."""
    out = np.zeros(end - first)
    for k in range(first, end):
        s, w = base.rows(k), base.weights(k, 0.5)
        x, y = rank(score[s]), rank(target[s])
        x, y = x - w @ x, y - w @ y
        out[k - first] = (w @ (x * y)) / ((w @ (x * x)) * (w @ (y * y))) ** 0.5
    return out


def explained(base: Base, score: np.ndarray, target: np.ndarray, first: int, end: int) -> tuple[float, float]:
    """Spread of the returns between stocks (points a month) and share of it that the best use of a forecast removes."""
    x, y = score.astype(np.float64), target.astype(np.float64)
    xx = xy = yy = 0.0
    for k in range(first, end):
        s, w = base.rows(k), base.weights(k, 0.5)
        f, r = x[s] - w @ x[s], y[s] - w @ y[s]
        xx, xy, yy = xx + float(w @ (f * f)), xy + float(w @ (f * r)), yy + float(w @ (r * r))
    return 100 * (yy / (end - first)) ** 0.5, 100 * xy ** 2 / (xx * yy)


def window(a: argparse.Namespace) -> tuple[int, int]:
    """First and last month of decision: the end of the year before, and the month before the last one."""
    return month(a.first) - 1, min(month(a.end) - 1, LAST)


def forecast(a: argparse.Namespace) -> None:
    """One file per period: a line of the monthly file = a line of every forecast."""
    base, t0 = Base(a.base), time.time()
    target, (first, end) = base.target(), window(a)
    m = moments(base, target)
    use = {q: np.isin(base.kind, k) if k else np.ones(len(base.names), bool) for q, k in LINEAR.items()}
    out = {q: np.zeros(len(target), np.float32) for q in (*use, *a.networks)}
    for year in range(a.first, a.end):
        k0, k1 = month(year) - 1, min(month(year + 1) - 1, end)
        for q, u in use.items():
            w = linear(m, np.arange(LEARN, k0), [0], u)
            out[q][base.start[k0]:base.start[k1]] = level(base, apply(base, w, k0, k1), k0, k1)
    for year, after in zip(a.folds, [*a.folds[1:], a.end]):
        k0, k1 = month(year) - 1, min(month(after) - 1, end)
        w = linear(m, np.arange(LEARN, k0), [0], use["linear"])
        for q, steps in zip(a.networks, a.steps):
            for seed in range(a.runs):
                net = train(base, target, w, LEARN, k0, q == "attention", seed, steps, device=a.device)
                f = level(base, predict(base, net, k0, k1), k0, k1)
                out[q][base.start[k0]:base.start[k1]] += f / a.runs
                print(f"{q}, learned before {year}, run {seed}: {time.time() - t0:.0f} s", flush=True)
    s = slice(base.start[first], base.start[end])
    scores = [x[s] for x in out.values()]
    scores.append(np.mean([level(base, x, first, end) for x in scores[1:]], 0))  # all but "prices only"
    os.makedirs(a.out, exist_ok=True)
    np.savez(f"{a.out}/forecast_{a.first}.npz", first=first, end=end, names=np.array([*out, "average"]),
             scores=np.stack(scores))


def line(name: str, x: dict[str, float]) -> str:
    """One row of the tables."""
    return (f"| {name} | {x['return']:.1f} | {x['volatility']:.1f} | {x['sharpe']:.2f} | {x['worst fall']:.0f} | "
            f"{x['minus index']:+.1f} ({x['t index']:+.1f}) | {x['gap volatility']:.1f} | "
            f"{x['minus same size']:+.1f} ({x['t same size']:+.1f}) | {x['alpha']:+.1f} ({x['t alpha']:+.1f}) | "
            f"{x['beta']:.2f} | {x['stocks']:.0f} | {x['traded']:.1f} | {x['costs']:.2f} |")


HEAD = ("| Portfolio | Return % | Volatility % | Sharpe | Worst fall % | Minus index, % a year (t) | Volatility of the "
        "gap % | Minus same size (t) | Alpha (t) | Beta | Stocks | Traded a year | Costs % |\n" + "|---" * 13 + "|")


def saved(a: argparse.Namespace, base: Base) -> tuple[int, int, dict[str, np.ndarray]]:
    """Period and forecasts written by `forecast`, one value per line of the monthly file."""
    with np.load(f"{a.out}/forecast_{a.first}.npz") as z:
        first, end = int(z["first"]), int(z["end"])
        score = {str(q): np.zeros(len(base.stock), np.float32) for q in z["names"]}
        for f, x in zip(score.values(), z["scores"]):
            f[base.start[first]:base.start[end]] = x
    return first, end, score


def daily(a: argparse.Namespace) -> None:
    """Accounts on the daily file: its prices, its list of tradable stocks, a purchase at the close of the next day."""
    base = Base(a.base)
    first, end, score = saved(a, base)
    with np.load(a.market) as z:
        market = {x: z[x] for x in ("dates", "months", "company", "reb", "universe", "ret", "price", "dollars")}
    index_day, bill = backtest.official(BILLS, market["dates"])
    print("| Model | " + " | ".join(DAILY) + " | Minus official market, % a year (t) | Minus the index of the same "
          "companies (t) |\n" + "|---" * (len(DAILY) + 3) + "|")
    stop = int(np.searchsorted(market["dates"], np.datetime64(f"{START}-01") + end + 1))  # end of the last month

    def show(name: str, o: list[backtest.Order], p: int) -> None:
        days = slice(o[0].row + 1, stop)
        out = backtest.simulate(market["ret"], market["price"], market["dollars"], bill, o, days.start, stop)
        x, r = backtest.indicators(out, p, bill[days], index_day[days]), out["return"]
        gaps = [r[:, p] - index_day[days], *([r[:, p] - r[:, 0]] if p else [])]
        print(f"| {name} | " + " | ".join(f"{x[v]:.2f}" for v in DAILY) + " | " + " | ".join(
            f"{25200 * gap.mean():+.1f} ({t_stat(gap, 21):+.1f})" for gap in gaps) + " |" * (3 - len(gaps)), flush=True)
    for q, f in score.items():
        show(q, orders(base, f, first, end, market), 0)
        show(f"{q}, leaning index", leaning_orders(base, f, first, end, market), 1)


def report(a: argparse.Namespace) -> None:
    """Tables of the results."""
    base = Base(a.base)
    target, (first, end, score) = base.target(), saved(a, base)
    bill, market = base.next_bill[first:end], index(base, first, end)
    kept: dict[str, dict] = {"index": indicators(market, market["ret"], bill)}
    print(HEAD)
    print(line("index", kept["index"]))
    accounts = {}
    for label, rule in RULES.items():
        for q, f in score.items():
            accounts[q, label] = follow(base, f, first, end, rule)
            kept[f"{q} {label}".strip()] = indicators(accounts[q, label], market["ret"], bill)
            print(line(f"{q} {label}".strip(), kept[f"{q} {label}".strip()]))
    for label, how in LEANING.items():
        for q, f in score.items():
            accounts[q, label] = index(base, first, end, score=f, **how)
            kept[f"{q} {label}"] = indicators(accounts[q, label], market["ret"], bill)
            print(line(f"{q} {label}", kept[f"{q} {label}"]))
    print("\n| Model | Link with the coming month (t) | By period | Months with a link above zero, % | Error without "
          "forecast, points a month | Share of it explained, % |\n|---|---|---|---|---|---|")
    cuts = [first, *[month(y) - 1 for y in a.cuts], end]
    for q, f in score.items():
        c = skill(base, f, target, first, end)
        kept[q]["link"], kept[q]["t link"] = c.mean(), t_stat(c)
        parts = " / ".join(f"{c[x - first:y - first].mean():.3f}" for x, y in zip(cuts, cuts[1:]))
        kept[q]["error"], kept[q]["explained"] = explained(base, f, target, first, end)
        print(f"| {q} | {c.mean():.3f} ({t_stat(c):+.1f}) | {parts} | {100 * (c > 0).mean():.0f} | "
              f"{kept[q]['error']:.2f} | {kept[q]['explained']:.2f} |")
    for x, y in zip(cuts, cuts[1:]):
        s = slice(x - first, y - first)
        print(f"\nDecisions from {1963 + x // 12}-{x % 12 + 1:02d} to {1963 + (y - 1) // 12}-{(y - 1) % 12 + 1:02d}")
        print(HEAD)
        print(line("index", indicators({k: v[s] for k, v in market.items()}, market["ret"][s], bill[s])))
        for label in ("", "leaning index"):
            for q in score:
                name = f"{q} {label}".strip()
                kept[f"{name} {x}"] = indicators({k: v[s] for k, v in accounts[q, label].items()}, market["ret"][s],
                                                 bill[s])
                print(line(name, kept[f"{name} {x}"]))
    with open(f"{a.out}/figures_{a.first}.json", "w", encoding="utf-8") as h:
        json.dump(kept, h, indent=1, default=float)


def fairness(a: argparse.Namespace) -> None:
    """How flattering are the tests that an investor could not have lived? Linear model, all signals."""
    base = Base(a.base)
    target, (first, end), five = base.target(), window(a), list(range(5))
    group = (base.permno[base.stock].astype(np.int64) * 2654435761 % 2 ** 32 % 5).astype(int)
    m, use = moments(base, target, group, 5), np.ones(len(base.names), bool)

    def others(months: np.ndarray) -> np.ndarray:
        """Learn on four companies in five, forecast the fifth, five times."""
        out = np.zeros(base.start[end] - base.start[first], np.float32)
        for g in five:
            f = apply(base, linear(m, months, [x for x in five if x != g], use), first, end)
            out += np.where(group[base.start[first]:base.start[end]] == g, f, 0)
        return out

    honest = [apply(base, linear(m, np.arange(LEARN, k), five, use), k, min(k + 12, end))
              for k in range(first, end, 12)]
    tests = {"learned on the past, judged on the following year": np.concatenate(honest),
             "other companies, past and same years": others(np.arange(LEARN, end)),
             "other companies, same years only": others(np.arange(first, end)),
             "learned on the years after the test": apply(base, linear(
                 m, np.arange(end, min(end + 240, LAST)), five, use), first, end) if end < LAST - 60 else None}
    market, bill = index(base, first, end), base.next_bill[first:end]
    print(HEAD.replace("Portfolio", "Test | Link (t)") + "---|")
    for name, f in tests.items():
        if f is not None:
            score = np.zeros(len(target), np.float32)
            score[base.start[first]:base.start[end]] = f
            c = skill(base, score, target, first, end)
            x = indicators(follow(base, score, first, end), market["ret"], bill)
            print(line(f"{name} | {c.mean():.3f} ({t_stat(c):+.1f})", x))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("forecast", "report", "daily", "fairness"))
    p.add_argument("--base", default="data/panels/monthly.npz")
    p.add_argument("--market", default="data/panels/market.npz")
    p.add_argument("--out", default="results/signal")
    p.add_argument("--first", type=int, default=2014, help="first year judged")
    p.add_argument("--end", type=int, default=2026, help="year after the last one judged")
    p.add_argument("--folds", type=int, nargs="+", default=[2014, 2018, 2022], help="networks learn before these years")
    p.add_argument("--cuts", type=int, nargs="*", default=[2018, 2022], help="years where the periods of report start")
    p.add_argument("--networks", nargs="+", default=["network", "attention"])
    p.add_argument("--steps", type=int, nargs="+", default=[1500, 10000], help="training steps of each network")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    {"forecast": forecast, "report": report, "daily": daily, "fairness": fairness}[a.action](a)


if __name__ == "__main__":
    main()
