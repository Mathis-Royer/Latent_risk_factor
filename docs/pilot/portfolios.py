"""Accounts of the portfolios built on each model of the pilot, after costs.

    python docs/pilot/portfolios.py       # writes docs/pilot/portfolios.csv and portfolios.txt

Choice among the 1,000 most traded American stocks, buying only, 5 % at most each. Two halves of the capital, each
renewed every 60 days. Decided with the prices of the day before, traded at the close; costs, failures and interest on
cash follow src/risknet/backtest.py. Two ways to go from the links to the weights: least movement, and even on 30 risks.
The two "direct" networks give the weights themselves.
"""

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import duckdb
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.getcwd())

from docs.latent.portfolio_map import even  # noqa: E402
from docs.pilot.direct import Direct, money  # noqa: E402
from docs.pilot.judge import DEVICE, ORDER, RUNS, Sized, build_map, forecasts, least  # noqa: E402
from src.risknet.backtest import Order, bill_rate, indicators, sharpe_interval, simulate  # noqa: E402
from src.risknet.data import Market  # noqa: E402
from src.risknet.model import fixed_kernels  # noqa: E402
from src.risknet.train import load  # noqa: E402

TOP, STEP, SLEEVES = 1000, 6, 2
BILLS = "data/external/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
PERIODS = {"2010-2013": ("2010-01-01", "2014-01-01"), "2014-2026": ("2014-01-01", "2026-10-01")}


def tidy(w: np.ndarray) -> np.ndarray:
    """Lines under 0.1 % of the capital are not bought."""
    w = np.where(w < 1e-3, 0, w)
    return w / w.sum()


def weigh(job: tuple) -> tuple[np.ndarray, np.ndarray]:
    """The two portfolios of one model at one date."""
    C, vol = job[0].astype(np.float64), job[1]
    _, b, own = build_map(C)
    start = np.random.default_rng(0).uniform(0.5, 1.5, len(vol))
    x = even(b, own, start / start.sum(), 600) / vol
    return tidy(least(C, vol)), tidy(x / x.sum())


@torch.no_grad()
def decide(market: Market) -> tuple[list[str], list[Order]]:
    """Weights of every portfolio at every date."""
    runs = {os.path.basename(os.path.dirname(p))[10:].removesuffix("_s0"): p
            for p in sorted(glob.glob(f"{RUNS}/cross2010_*/model.pt"))}
    models = {n: load(runs[n], DEVICE) for n in [*ORDER, *(x for x in runs if x not in ORDER)] if n in runs}
    direct = {}
    for aim in ("volatility", "ratio"):
        direct[aim] = Direct().to(DEVICE)
        direct[aim].load_state_dict(torch.load(f"{RUNS}/direct_{aim}.pt", map_location=DEVICE, weights_only=True))
        direct[aim].eval()
    sized = Sized(market, market.grid("1998-01-01", "2010-01-01")[::13])
    names, orders = [], []
    with ProcessPoolExecutor(4) as pool:
        for g in market.grid("2009-10-01", "2027-01-01", horizon=0)[::STEP]:
            u = market.members(g)[:TOP]
            b = market.batch(np.array([g]), [np.arange(len(u))])
            row = torch.tensor([int(market.reb[g])], device=DEVICE)
            v = money(market, row, torch.tensor(u[None], device=DEVICE))[0]
            vol = v[0].cpu().numpy().astype(np.float64)
            all_ = forecasts(b, models, sized)
            seen = fixed_kernels(b, ("daily", "night", "intraday"))
            own = {f"direct, {a}": tidy(m(b, v, seen)[0].cpu().numpy().astype(np.float64)) for a, m in direct.items()}
            made = list(pool.map(weigh, [(C[0].cpu().numpy().astype(np.float32), vol) for C in all_.values()]))
            table = {"same money": np.full(len(u), 1 / len(u)), "same risk": 1 / vol / (1 / vol).sum()} | own
            for n, (a, c) in zip(all_, made):
                table[f"{n}, least movement"], table[f"{n}, even"] = a, c
            names = list(table)
            orders.append(Order(int(market.reb[g]), u, np.stack(list(table.values()))))
            if len(orders) % 20 == 0:
                print(market.dates[market.reb[g]], len(orders), flush=True)
    return names, orders


def main() -> None:
    """Write the accounts."""
    market = Market("data/panels/market.npz", DEVICE)
    market.remember()
    names, orders = decide(market)
    dates = market.dates
    bill = bill_rate(BILLS, dates)
    with duckdb.connect("data/world.duckdb", read_only=True) as db:
        spy = db.execute("select date, ret from price join asset using (id) where symbol = 'SPY' order by date").df()
    index = spy.set_index("date")["ret"].reindex(pd.DatetimeIndex(dates)).fillna(0).to_numpy()
    rows = []
    for text, (a, c) in PERIODS.items():
        first, end = np.searchsorted(dates, np.array([a, c], "datetime64[D]"))
        used = [o for o in orders if o.row < end]
        out = simulate(market.ret, market.price, market.dollars, bill, used, first, end, SLEEVES)
        plain = {k: np.zeros((end - first, 1)) for k in out} | {"return": index[first:end, None]}
        days, kept = dates[first:end], bill[first:end]
        base = out["return"][:, names.index("linear, least movement")] - kept
        for n, o, p in [("S&P 500 (SPY)", plain, 0), *((n, out, i) for i, n in enumerate(names))]:
            r = o["return"][:, p]
            row = {"period": text, "portfolio": n, **indicators(o, p, kept, index[first:end])}
            row["Sharpe - linear, low"], row["Sharpe - linear, high"] = sharpe_interval(r - kept, base)
            row["100 become"] = 100 * np.prod(1 + r)
            if p or o is out:
                mine = [q.weights[p] for q in used if q.row >= first]
                row["effective stocks"] = np.mean([1 / (w ** 2).sum() for w in mine])
                row["largest %"] = 100 * np.mean([w.max() for w in mine])
            for y in ("2011", "2018", "2020", "2022"):
                part = np.cumprod(1 + r[np.char.startswith(days.astype(str), y)])
                if len(part):
                    row[f"fall {y} %"] = 100 * (1 - part / np.maximum(np.maximum.accumulate(part), 1)).max()
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv("docs/pilot/portfolios.csv", index=False, float_format="%.3f")
    show = ["portfolio", "return %", "volatility %", "Sharpe", "Sharpe low", "Sharpe high", "max drawdown %", "stocks",
            "effective stocks", "largest %", "traded x/year", "costs %/year", "market beta", "100 become"]
    text = "\n\n".join(f"{p}\n" + part[show].round(2).to_string(index=False) for p, part in t.groupby("period"))
    print(text)
    with open("docs/pilot/portfolios.txt", "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
