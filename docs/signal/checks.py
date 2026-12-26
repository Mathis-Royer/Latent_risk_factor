"""Questions asked around the final test, to understand it. Run from the project root:

    python docs/signal/checks.py published  # what the published signals earned, before and after 2014, before costs
    python docs/signal/checks.py luck       # how good the best of them would look if none was worth anything
    python docs/signal/checks.py hindsight  # how flattering the development years are: most signals were found on them
    python docs/signal/checks.py abroad     # do the families that still pay in America pay elsewhere?
    python docs/signal/checks.py simple     # the plainest portfolios of these families, with their costs
    python docs/signal/checks.py calm       # the calmest stocks: official portfolios since 1963, then the daily account
    python docs/signal/checks.py together   # every portfolio that only buys, same days, same account (after `forecast`)
    python docs/signal/checks.py formula    # the best-known recipe that only buys, before and after it was published
    python docs/signal/checks.py lean       # does the gain of the second rule hang on a setting, on a few companies?
    python docs/signal/checks.py sources    # which data does it need?
    python docs/signal/checks.py portrait   # what the main model is made of, looks at, last decided
    python docs/signal/checks.py giants     # does a gain come from a few companies or from many? (after `forecast`)
    python docs/signal/checks.py weekly     # do prices alone pay one week ahead, where trades are cheap? (2004-2013)
    python docs/signal/checks.py missing    # how much the companies missing from the daily file flatter a portfolio

`published` and `luck` need PredictorAltPorts_DecilesVW.parquet, from the same library as the monthly file. `abroad`
needs files of the library of Jensen, Kelly and Pedersen, saved as data/external/jkp/cop_at.zip and so on, for instance
https://jkpfactors.s3.amazonaws.com/public/[all_countries]_[cop_at]_[monthly]_[vw_cap].zip
"""

import argparse
import copy
import csv
import glob
import io
import os
import sys
import zipfile
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.stats import kendalltau

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.evaluate_risknet import BILLS, log_bets  # noqa: E402
from src.returns import account  # noqa: E402
from src.returns.account import Rule, follow, index, indicators, leaning, rank, t_stat  # noqa: E402
from src.returns.daily import leaning_orders, orders  # noqa: E402
from src.returns.models import Net, apply, linear, moments  # noqa: E402
from src.returns.monthly import LEARN, START, Base, month  # noqa: E402
from src.risknet import backtest  # noqa: E402
from src.risknet.backtest import Order, trading_cost  # noqa: E402
from src.risknet.data import Market  # noqa: E402

DEVELOPED = "aus aut bel can che deu dnk esp fin fra gbr hkg irl isr ita jpn nld nor nzl prt sgp swe".split()
FAMILIES = ("RealizedVol", "High52", "Mom12m", "CBOperProf")
# Apple, Microsoft, Alphabet (two shares), Amazon, Nvidia, Meta, Tesla
GIANTS = (14593, 10107, 90319, 14542, 84788, 86580, 13407, 93436)
# Large companies registered abroad (Canada, Ireland, Switzerland...), which the official market leaves out
ABROAD = (11762, 12076, 12084, 12345, 12431, 12994, 13103, 13142, 13586, 13760, 13786, 14277, 14297, 15113, 15358,
          17676, 17782, 18143, 18724, 19826, 20745, 23569, 24294, 29647, 33099, 45356, 60097, 61735, 67774, 69550,
          75844, 76736, 76932, 77182, 77649, 78045, 78223, 78405, 78916, 79057, 79145, 80070, 80307, 80329, 81284,
          81598, 82276, 82654, 82833, 83188, 83639, 83835, 84181, 85259, 85636, 86072, 86097, 86372, 87212, 87666,
          88360, 88391, 88837, 89017, 89071, 89125, 89138, 89428, 89444, 89641, 89692, 89789, 90516, 90796, 91321,
          92096, 92157, 92949, 93094)
END = month(2025, 11)


def gains(a: argparse.Namespace, base: Base) -> tuple[list[str], np.ndarray]:
    """Monthly gain on the market, in % (months, signals), of the tenth that each published signal says to buy."""
    t = pq.read_table(f"{a.library}/PredictorAltPorts_DecilesVW.parquet", columns=["signalname", "port", "date", "ret"],
                      filters=[("port", "==", "10")])
    names, column = np.unique(t["signalname"].to_numpy(zero_copy_only=False).astype(str), return_inverse=True)
    date = t["date"].to_numpy().astype("datetime64[M]")
    row, out = (date - np.datetime64(f"{START}-01")).astype(int), np.full((base.n_months, len(names)), np.nan)
    ok = (row >= 0) & (row < base.n_months)
    out[row[ok], column[ok]] = t["ret"].to_numpy()[ok]
    return [str(x) for x in names], out - 100 * base.market[:, None]


def published(a: argparse.Namespace) -> None:
    """Average signal, best signals, and what an investor of December 2013 would have chosen."""
    base = Base(a.base)
    names, g = gains(a, base)
    old, late, new = slice(month(1963, 7), month(2014)), slice(month(1995), month(2014)), slice(month(2014), None)
    ok = (np.isfinite(g[old]).sum(0) >= 100) & (np.isfinite(g[new]).sum(0) >= 100)
    names, g = [x for x, y in zip(names, ok) if y], g[:, ok]

    def look(s: slice) -> tuple[np.ndarray, np.ndarray]:
        x = [v[np.isfinite(v)] for v in g[s].T]
        return np.array([12 * v.mean() for v in x]), np.array([t_stat(v, 0) for v in x])
    (m_old, t_old), (m_new, t_new) = look(old), look(new)
    for label, m, t in (("1963-2013", m_old, t_old), ("2014-2025", m_new, t_new)):
        print(f"{label}: {len(m)} signals, {m.mean():+.1f} % a year on average, {100 * (m > 0).mean():.0f} % above "
              f"zero, {(t > 2).sum()} with t > 2, {(t < -2).sum()} with t < -2")
    good = t_old > 2
    print(f"the {good.sum()} with t > 2 before 2014: {m_old[good].mean():+.1f}, then {m_new[good].mean():+.1f}")
    about = {str(n): (str(k), int(y)) for n, k, y in zip(base.names, base.kind, base.published)}
    chosen = [i for i in np.argsort(-t_old) if about.get(names[i], ("", 9999))[1] <= 2013][:10]
    for label, s in (("1995-2013", late), ("2014-2025", new)):
        y = np.nanmean(g[s][:, chosen], 1)
        print(f"the ten best published by 2013, {label}: {12 * y.mean():+.1f} % a year (t {t_stat(y):+.1f})")
    kind = np.array([about.get(n, ("Unknown", 0))[0] for n in names])
    for k in np.unique(kind):
        i = kind == k
        print(f"  {k}: {i.sum()} signals, {m_old[i].mean():+.1f} then {m_new[i].mean():+.1f}")
    best = [f"{names[i]} {m_new[i]:+.1f} (t {t_new[i]:.1f})" for i in np.argsort(-t_new)[:5]]
    print("best after 2013:", ", ".join(best))


def luck(a: argparse.Namespace) -> None:
    """Blocks of six months drawn again after removing the mean of every signal: what the best one still shows."""
    names, g = gains(a, Base(a.base))
    ok = np.isfinite(g[month(2014):]).sum(0) >= 130
    names, x = [q for q, y in zip(names, ok) if y], np.nan_to_num(g[month(2014):, ok])
    rng, n = np.random.default_rng(0), len(x)

    def t(z: np.ndarray) -> np.ndarray:
        return z.mean(0) / z.std(0, ddof=1) * len(z) ** 0.5
    empty, real = x - x.mean(0), t(x)
    drawn = np.stack([t(empty[(rng.integers(0, n, n // 6 + 1)[:, None] + np.arange(6)).ravel()[:n] % n])
                      for _ in range(4000)])
    top = drawn.max(1)
    print(f"{x.shape[1]} signals: best t {real.max():.2f}, {(real > 2).sum()} above 2")
    print(f"if none was worth anything: best t {np.median(top):.2f} (median), {np.quantile(top, 0.95):.2f} (95 %), "
          f"{(drawn > 2).sum(1).mean():.1f} above 2; the real best or more: {100 * (top >= real.max()).mean():.0f} %")
    for k in (1, 5, 20, 60):
        best = np.median([z[rng.choice(x.shape[1], k, replace=False)].max() for z in drawn])
        print(f"best of {k} worthless signals: t {best:.2f}, or {best * 6 / (n / 12) ** 0.5:.1f} % a year when the "
              "portfolio moves 6 % a year away from the index")
    # What to believe of a gain that was picked among many: the true gains follow a bell curve, fitted on all of them.
    seen, error = 12 * x.mean(0), 12 * x.std(0, ddof=1) / n ** 0.5
    curves = [(m, s) for m in np.arange(-4, 4, 0.1) for s in np.arange(0.1, 6, 0.1)]
    mean, spread = max(curves, key=lambda c: -np.sum(np.log(c[1] ** 2 + error ** 2)
                                                     + (seen - c[0]) ** 2 / (c[1] ** 2 + error ** 2)))
    i = names.index("CBOperProf")
    trust = spread ** 2 / (spread ** 2 + error[i] ** 2)
    print(f"true gains: {mean:+.1f} % a year on average, spread {spread:.1f}. Cash profitability shows {seen[i]:+.1f}, "
          f"believe {mean + trust * (seen[i] - mean):+.1f}, give or take {trust ** 0.5 * error[i]:.1f}")


def hindsight(a: argparse.Namespace) -> None:
    """Linear model learned every January, development years: every signal, then those already published that year."""
    base = Base(a.base)
    m = moments(base, base.target())
    print("years | signals allowed | minus index, % a year (t) | minus same size (t) | Sharpe")
    for y0, y1 in ((1994, 2004), (2004, 2014)):
        k0, k1 = month(y0) - 1, month(y1) - 1
        for name in ("all 209", "already published"):
            score = np.zeros(len(base.stock), np.float32)
            for y in range(y0, y1):
                now, then = month(y) - 1, month(y + 1) - 1
                use = np.ones(len(base.names), bool) if name == "all 209" else base.published < y
                w = linear(m, np.arange(LEARN, now), [0], use)
                score[base.start[now]:base.start[then]] = apply(base, w, now, then)
            x = indicators(follow(base, score, k0, k1), index(base, k0, k1)["ret"], base.next_bill[k0:k1])
            print(f"{y0}-{y1 - 1} | {name} | {x['minus index']:+.1f} ({x['t index']:+.1f}) | "
                  f"{x['minus same size']:+.1f} ({x['t same size']:+.1f}) | {x['sharpe']:.2f}")


def abroad(a: argparse.Namespace) -> None:
    """Published families bought and sold short in every country, value weights, before costs, until December 2024."""
    print("factor: America 1995-2013, 2014-2024 | 22 developed countries | the others; % a year (t)")
    for path in sorted(glob.glob(f"{a.countries}/*.zip")):
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
            lines = [x for x in csv.DictReader(io.TextIOWrapper(f)) if float(x["n_stocks_min"]) >= 10]
        place = {"usa": 0, **dict.fromkeys(DEVELOPED, 1)}
        total, count = np.zeros((3, 40 * 12)), np.zeros((3, 40 * 12))
        for x in lines:
            k = (int(x["date"][:4]) - 1990) * 12 + int(x["date"][5:7]) - 1
            if k >= 0 and len(x["location"]) == 3:
                total[place.get(x["location"], 2), k] += float(x["ret"])
                count[place.get(x["location"], 2), k] += 1
        out = []
        for y, n in zip(total, count):
            for s in (slice(60, 288), slice(288, 420)):  # 1995-2013, 2014-2024
                v = y[s][n[s] > 0] / n[s][n[s] > 0]
                out.append(f"{1200 * v.mean():+.1f} ({t_stat(v):+.1f})")
        print(f"{os.path.basename(path)[:-4]}: {', '.join(out[:2])} | {', '.join(out[2:4])} | {', '.join(out[4:])}")


def simple(a: argparse.Namespace) -> None:
    """Cash profitability and momentum, the two families that also pay in other countries, bought only."""
    base = Base(a.base)
    names = [str(x) for x in base.names]

    def ranks(name: str) -> np.ndarray:
        return base.signals[:, names.index(name)].astype(np.float32)
    ties = 1e-3 * np.random.default_rng(0).random(len(base.stock))
    score = {"cash profitability": ranks("CBOperProf"), "momentum": ranks("Mom12m"),
             "both": ranks("CBOperProf") + ranks("Mom12m"), "calmest": ranks("RealizedVol")}
    for y0, y1 in ((1994, 2004), (2004, 2014), (2014, 2026)):
        k0, k1 = month(y0) - 1, min(month(y1) - 1, END)
        m, bill = index(base, k0, k1), base.next_bill[k0:k1]
        for q, f in score.items():
            for power, how in ((0.5, "root of value"), (1.0, "value")):
                x = indicators(follow(base, f + ties, k0, k1, Rule(power=power)), m["ret"], bill)
                print(f"{y0}-{y1 - 1} {q}, by {how}: " + ", ".join(f"{n} {v:.2f}" for n, v in x.items()))


def official_table(path: str) -> tuple[list[str], dict[int, list[float]]]:
    """Columns and months of the first table of a file of the library of Kenneth French."""
    with zipfile.ZipFile(path) as z:
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    head, out = next(i for i, x in enumerate(lines) if x.startswith(",")), {}
    for x in lines[head + 1:]:
        if not x.split(",")[0].strip().isdigit():
            break
        out[int(x.split(",")[0])] = [float(v) for v in x.split(",")[1:]]
    return [x.strip() for x in lines[head].split(",")[1:]], out


def risk_orders(a: argparse.Namespace, market: Market, names: list[str]) -> list[Order]:
    """Portfolios saved by scripts/evaluate_risknet.py; "calmest fifth" is computed here for the same days."""
    out = []
    for path in sorted(glob.glob(f"{a.portfolios}/q_*.npz"), key=lambda f: int(f[:-4].rsplit("_", 1)[1])):
        with np.load(path) as z:
            column, saved, k = market.columns(z["permno"]), [str(x) for x in z["names"]], int(z["row"])
            u, size, weights = column[column >= 0], z["dollars"][column >= 0], z["weights"][:, column >= 0]
        w = size * (rank(np.nan_to_num(market.ret[k - 63:k][:, u]).var(0)) < 0.2)
        out.append(Order(k, u, np.stack([w / w.sum() if name == "calmest fifth" else weights[saved.index(name)]
                                         for name in names])))
    return out


def independent(market: Market, orders: list[Order]) -> np.ndarray:
    """Number of independent bets really held by each portfolio over the 63 days that follow an order."""
    out = []
    for o in orders:
        if o.row + 63 <= market.T:
            after = np.clip(np.nan_to_num(market.ret[o.row:o.row + 63][:, o.stocks]), -0.6, 0.6)
            out.append(log_bets(torch.tensor(o.weights.T).float(), torch.tensor(after).float()).numpy())
    return np.exp(np.mean(out, 0))


def calm(a: argparse.Namespace) -> None:
    """The fifth of the stocks whose returns varied least over the last three months, bought in proportion to size."""
    columns, by_variance = official_table(f"{a.french}/Portfolios_Formed_on_VAR.zip")
    _, factors = official_table(f"{a.french}/F-F_Research_Data_5_Factors_2x3.zip")
    print("official portfolios, monthly, before costs: return % / volatility % / Sharpe / worst fall %; alpha (t)")
    for y0, y1 in ((1963, 1994), (1994, 2004), (2004, 2014), (2014, 2027), (1963, 2027)):
        days = [d for d in by_variance if y0 <= d // 100 < y1 and d in factors]
        bill = np.array([factors[d][-1] for d in days]) / 100
        market = np.array([factors[d][0] for d in days]) / 100 + bill
        quiet = np.array([by_variance[d][columns.index("Lo 20")] for d in days]) / 100
        for name, r in (("market", market), ("calmest fifth", quiet)):
            wealth, more, m = np.cumprod(1 + r), r - bill, market - bill
            beta = np.cov(more, m)[0, 1] / m.var(ddof=1)
            fall = (1 - wealth / np.maximum.accumulate(np.append(1, wealth))[1:]).max()
            print(f"{days[0]}-{days[-1]} {name}: {100 * (wealth[-1] ** (12 / len(r)) - 1):.1f} / "
                  f"{100 * r.std() * 12 ** 0.5:.1f} / {more.mean() / more.std() * 12 ** 0.5:.2f} / {100 * fall:.0f}; "
                  f"{1200 * (more - beta * m).mean():+.1f} ({t_stat(more - beta * m):+.1f})")
    # The same account as the portfolios of docs/risknet: same days, same rhythm, same costs, trade at the next close.
    market = Market(a.market, describe=False)
    names = ["index/reference", "calmest fifth", "linear/prudent", "attention/prudent", "linear/balanced"]
    orders = risk_orders(a, market, names)
    bets, first, end = independent(market, orders), orders[2].row + 1, min(orders[-1].row + 21, market.T)
    bill = backtest.bill_rate(BILLS, market.dates)
    out = backtest.simulate(market.ret, market.price, market.dollars, bill, orders, first, end, 3)
    cash, r = bill[first:end], out["return"]
    print(f"\ndaily account, {market.dates[first]} to {market.dates[end - 1]}, costs paid")
    for p, name in enumerate(names):
        x = backtest.indicators(out, p, cash, r[:, 0])
        low, high = backtest.sharpe_interval(r[:, 1] - cash, r[:, p] - cash)
        print(f"{name}: " + ", ".join(f"{q} {v:.2f}" for q, v in x.items())
              + f", independent bets {bets[p]:.1f}"
              + f"; Sharpe of the calmest fifth minus this one: {low:+.2f} to {high:+.2f}")


def together(a: argparse.Namespace) -> None:
    """Every portfolio that only buys, on the same days, in the same daily account, trades at the next close."""
    base, market = Base(a.base), Market(a.market, describe=False)
    first, end, score = judged(a, base)
    with np.load(a.market) as z:
        daily = {x: z[x] for x in ("dates", "months", "company", "reb", "universe", "ret")}
    place = np.concatenate([(-base.value[k, base.stock[base.rows(k)]]).argsort().argsort()
                            for k in range(base.n_months)])
    large, f = place < 500, score["average"]
    risk = {"index/reference": "index, weights by dollars traded", "attention/indexed": "near the index, attention",
            "attention/prudent": "least risk, attention", "linear/prudent": "least risk, linear",
            "attention/balanced": "balanced, attention", "linear/balanced": "balanced, linear",
            "calmest fifth": "calmest fifth"}
    sets = [(["index of the companies known in both files", "index leaning towards the forecasts"], 1,
             leaning_orders(base, f, first, end, daily)),
            (["index of the 500 largest companies", "the same, leaning towards the forecasts"], 1,
             leaning_orders(restrict(base, large), f[large], first, end, daily)),
            (["best tenth of the forecasts (first rule)"], 1, orders(base, f, first, end, daily)),
            (list(risk.values()), 3, risk_orders(a, market, list(risk)))]
    start = sets[-1][2][2].row + 1
    stop = int(np.searchsorted(market.dates, np.datetime64(f"{START}-01") + end + 1))
    index_day, bill = (x[start:stop] for x in backtest.official(BILLS, market.dates))
    print(f"{market.dates[start]} to {market.dates[stop - 1]}, costs paid")
    for names, sleeves, asked in sets:
        asked = [o for o in asked if o.row < stop]
        out = backtest.simulate(market.ret, market.price, market.dollars, backtest.bill_rate(BILLS, market.dates),
                                asked, start, stop, sleeves)
        bets = independent(market, asked)
        for p, name in enumerate(names):
            x, gap = backtest.indicators(out, p, bill, index_day), out["return"][:, p] - index_day
            print(f"{name}: " + ", ".join(f"{q} {v:.2f}" for q, v in x.items()) + f", independent bets {bets[p]:.1f}, "
                  f"minus official market {25200 * gap.mean():+.1f} ({t_stat(gap, 21):+.1f})", flush=True)


def formula(a: argparse.Namespace) -> None:
    """
    The "conservative formula" of van Vliet and Blitz (2018), as printed. Every quarter: the 1,000 largest companies, of
    which the 500 calmest over 36 months, of which the 100 best on momentum and money paid to shareholders, equal parts.
    """
    base = Base(a.base)
    with np.load(a.base) as z:
        ret = z["ret"]
    columns = [[str(x) for x in base.names].index(n) for n in ("Mom12m", "NetPayoutYield")]
    for y0, y1 in ((1973, 1994), (1994, 2004), (2004, 2014), (2014, 2018), (2018, 2026)):
        k0, k1 = month(y0) - 1, min(month(y1) - 1, END)
        held, cash, out = np.zeros(base.n_stocks), 1.0, defaultdict(list)
        for k in range(k0, k1):
            s, moved = base.rows(k), np.zeros(base.n_stocks)
            j = base.stock[s]
            if (k - k0) % 3 == 0:
                large = np.argsort(-base.value[k, j])[:1000]
                past = ret[k - 35:k + 1][:, j[large]]
                risk = np.where(np.isfinite(past).sum(0) >= 24, np.nanstd(past, 0), np.inf)
                quiet = large[np.argsort(risk, kind="stable")[:500]]
                score = np.sum([rank(base.signals[s][quiet, c].astype(float)) for c in columns], 0)
                wanted = np.zeros(base.n_stocks)
                wanted[j[quiet[np.argsort(-score, kind="stable")[:100]]]] = 0.01
                moved, held, cash = np.abs(wanted - held), wanted, 0.0
            cost = float(moved @ np.nan_to_num(account.trading_cost(base.dollars[k])))
            value = held * (1 + base.next[k])
            total = value.sum() + cash * (1 + base.next_bill[k])
            for x, v in (("ret", total - 1 - cost), ("cost", cost), ("traded", moved.sum()), ("n", (held > 0).sum()),
                         ("even", 1 / (held @ held)), ("twin", 0.0)):
                out[x].append(v)
            cash = 1 - np.where(base.last == k, 0, value).sum() / total
            held = np.where(base.last == k, 0, value) / total
        market = index(base, k0, k1)["ret"]
        x = indicators({q: np.array(v) for q, v in out.items()}, market, base.next_bill[k0:k1])
        print(f"{y0}-{y1 - 1}: " + ", ".join(f"{q} {v:.2f}" for q, v in x.items() if "same size" not in q))


def restrict(base: Base, keep: np.ndarray) -> Base:
    """The same file with some of its lines only."""
    few = copy.copy(base)
    few.stock, few.signals, few.start = base.stock[keep], base.signals[keep], np.append(0, keep.cumsum())[base.start]
    return few


def judged(a: argparse.Namespace, base: Base) -> tuple[int, int, dict[str, np.ndarray]]:
    """Forecasts saved by scripts/evaluate_signal.py: first and last month, one value per line of the monthly file."""
    with np.load(a.forecasts) as z:
        first, end, out = int(z["first"]), int(z["end"]), {}
        for name, x in zip(z["names"], z["scores"]):
            out[str(name)] = np.zeros(len(base.stock), np.float32)
            out[str(name)][base.start[first]:base.start[end]] = x
    return first, end, out


def leaned(name: str, base: Base, score: np.ndarray, first: int, end: int, **how: float) -> np.ndarray:
    """Print the main figures of the index that leans towards the good forecasts; give its gain on the index."""
    market, r = index(base, first, end)["ret"], index(base, first, end, score=score, **how)
    x = indicators(r, market, base.next_bill[first:end])
    print(f"{name}: return {x['return']:.1f}, volatility {x['volatility']:.1f}, Sharpe {x['sharpe']:.2f}, worst fall "
          f"{x['worst fall']:.0f}, minus index {x['minus index']:+.2f} ({x['t index']:+.1f}), gap volatility "
          f"{x['gap volatility']:.1f}, stocks {x['stocks']:.0f}, traded {x['traded']:.1f}, costs {x['costs']:.2f}",
          flush=True)
    return r["ret"] - market


def lean(a: argparse.Namespace) -> None:
    """The index leaning towards the good forecasts, main model: everything that could break the result."""
    base = Base(a.base)
    first, end, score = judged(a, base)
    f = score["average"]
    gap = leaned("as in the results", base, f, first, end)
    for strength in (0.5, 1.0, 4.0):
        leaned(f"strength {strength}", base, f, first, end, strength=strength)
    leaned("a third of the way each month", base, f, first, end, speed=1 / 3)
    place = np.concatenate([(-base.value[k, base.stock[base.rows(k)]]).argsort().argsort()
                            for k in range(base.n_months)])
    for name, keep in (("without the seven giants", ~np.isin(base.permno[base.stock], GIANTS)),
                       *((f"{n:,} largest companies only", place < n) for n in (100, 200, 500, 1000)),
                       ("all but the 1,000 largest", place >= 1000)):
        for how, speed in (("", 1.0), (", a third of the way each month", 1 / 3)):
            leaned(name + how, restrict(base, keep), f[keep], first, end, speed=speed)
    official, rng, n = base.market[first + 1:end + 1], np.random.default_rng(0), len(gap)
    draws = [gap[(rng.integers(0, n, n // 6 + 1)[:, None] + np.arange(6)).ravel()[:n] % n].mean()
             for _ in range(5000)]
    low, high = 1200 * np.quantile(draws, [0.025, 0.975])
    print(f"gain on the index, 95 %: {low:+.2f} to {high:+.2f}; months ahead {100 * (gap > 0).mean():.0f} %")
    print("by year: " + ", ".join(f"{START + (first + 1) // 12 + i // 12} {1200 * gap[i:i + 12].mean():+.1f}"
                                  for i in range(0, n, 12)))
    for name, out in (("", ()), (f" without {len(ABROAD)} large companies registered abroad", ABROAD)):
        keep = ~np.isin(base.permno[base.stock], out)
        few = restrict(base, keep)
        r, alone = (index(few, first, end, score=x)["ret"] - official for x in (f[keep], None))
        print(f"against the official market{name}: {1200 * r.mean():+.2f} ({t_stat(r):+.1f}); the index alone "
              f"{1200 * alone.mean():+.2f} ({t_stat(alone):+.1f})")
    print("against the linear model: " + ", ".join(
        f"{q} {1200 * d.mean():+.2f} ({t_stat(d):+.1f})" for q in ("network", "attention", "average") for d in [
            index(base, first, end, score=score[q])["ret"] - index(base, first, end, score=score["linear"])["ret"]]))


def sources(a: argparse.Namespace) -> None:
    """Which data does the second rule need? Linear model learned again every January, with some of the signals only."""
    base, every = Base(a.base), np.ones(209, bool)
    links, prices = moments(base, base.target()), np.isin(base.kind, ("Price", "Trading"))
    cash = base.signals[:, [str(x) for x in base.names].index("CBOperProf")]
    sets = {"all": every, "already published only": None, "prices and volumes": prices,
            "accounts": base.kind == "Accounting", "prices, volumes, accounts": prices | (base.kind == "Accounting")}
    scores = {"cash profitability alone": cash + 1e-3 * np.random.default_rng(0).random(len(cash))}
    for name, use in sets.items():
        f = scores[name] = np.zeros(len(base.stock), np.float32)
        for y in range(1994, 2026):
            now, then = month(y) - 1, min(month(y + 1) - 1, END)
            f[base.start[now]:base.start[then]] = apply(base, linear(
                links, np.arange(LEARN, now), [0], base.published < y if use is None else use), now, then)
    for name, f in scores.items():
        for y0, y1 in ((1994, 2004), (2004, 2014), (2014, 2026), (1994, 2026)):
            leaned(f"{name}, {y0}-{y1 - 1}", base, f, month(y0) - 1, min(month(y1) - 1, END))


def portrait(a: argparse.Namespace) -> None:
    """What the main model is made of, what it looks at, where its gain comes from, what it last decided."""
    base = Base(a.base)
    first, end, score = judged(a, base)
    f, names, every = score["average"], [str(x) for x in base.names], np.ones(len(base.names), bool)
    print("learned numbers: linear " + str(len(names)) + "".join(
        f", {q} {sum(x.numel() for x in Net(np.zeros(len(names)), q == 'attention').parameters()):,}"
        for q in ("network", "attention")) + f"; examples before the first year judged "
        f"{base.start[first] - base.start[LEARN]:,}, before the last one {base.start[end - 11] - base.start[LEARN]:,}")

    # The linear part, as learned before the last January, split by family of signals.
    w = linear(moments(base, base.target()), np.arange(LEARN, end - 11), [0], every)
    share, like = {str(q): 0.0 for q in np.unique(base.kind)}, np.zeros(len(names))
    tenths, small = np.zeros((2, 10, end - first)), np.isin(base.permno, GIANTS)
    for k in range(first, end):
        s, j, v = base.rows(k), base.stock[base.rows(k)], base.weights(k)
        x, place, r = base.signals[s].astype(np.float32) / 127, rank(f[s]), base.next[k, j]
        x, whole = x - x.mean(0), (x - x.mean(0)) @ w
        for q in share:
            share[q] += float(x[:, base.kind == q] @ w[base.kind == q] @ whole / (whole @ whole)) / (end - first)
        like += (place - place.mean()) @ x / (len(j) * place.std() * np.maximum(x.std(0), 1e-9)) / (end - first)
        for i, held in enumerate((v, np.where(small[j], 0, v))):
            group = np.minimum((place * 10).astype(int), 9)
            tenths[i, :, k - first] = np.bincount(group, held * r, 10) / np.bincount(group, held, 10)
            tenths[i, :, k - first] -= held @ r / held.sum()
    print("share of the linear forecast, %: " + ", ".join(f"{q} {100 * x:.0f}" for q, x in sorted(
        share.items(), key=lambda y: -y[1])))
    print("signals most like the main forecast: " + ", ".join(
        f"{names[i]} {like[i]:+.2f}" for i in np.argsort(-np.abs(like))[:16]))
    for name, x in zip(("", " without the giants"), tenths):
        print(f"by tenth of the forecast{name}, worst to best, by value, before costs, minus the index, % a year (t): "
              + ", ".join(f"{1200 * y.mean():+.1f} ({t_stat(y):+.1f})" for y in x))
    print("agreement of the ranks: " + ", ".join(f"{p} and {q} " + format(np.mean([np.corrcoef(
        rank(score[p][base.rows(k)]), rank(score[q][base.rows(k)]))[0, 1] for k in range(first, end)]), ".2f")
        for p, q in (("linear", "network"), ("linear", "attention"), ("network", "attention"))))

    # The version that a person can hold: 500 largest companies.
    keep = np.concatenate([(-base.value[k, base.stock[base.rows(k)]]).argsort().argsort() < 500
                           for k in range(base.n_months)])
    few, g, sides, empty = restrict(base, keep), f[keep], np.zeros(2), 0.0
    for name, b, h in (("all", base, f), ("500 largest", few, g)):
        pairs = np.array([kendalltau(h[b.rows(k)], b.next[k, b.stock[b.rows(k)]])[0] for k in range(first, end)])
        print(f"of two companies of the same month, {name}: the better forecast earns more "
              f"{50 + 50 * pairs.mean():.1f} times in 100")
    for k in range(first, end):
        j, size = few.stock[few.rows(k)], few.weights(k)
        w = leaning(size, rank(g[few.rows(k)]), 2.0)
        gap, r = w - size, few.next[k, j] - size @ few.next[k, j]
        sides += np.array([gap[gap > 0] @ r[gap > 0], gap[gap < 0] @ r[gap < 0]]) * 1200 / (end - first)
        empty += (w == 0).mean() / (end - first)
    print(f"500 largest: gain before costs from what is held in excess {sides[0]:+.1f}, from what is held less "
          f"{sides[1]:+.1f} % a year; companies left out {100 * empty:.0f} %")
    cuts = [first, *[month(y) - 1 for y in (2009, 2018, 2022) if first < month(y) - 1 < end], end]
    market, bent = index(few, first, end), index(few, first, end, score=g)
    for x, y in (*zip(cuts, cuts[1:]), (first, end)):
        part = slice(x - first, y - first)
        for name, whole in (("index", market), ("leaning", bent)):
            i = indicators({q: v[part] for q, v in whole.items()}, market["ret"][part], base.next_bill[x:y])
            print(f"500 largest, {START + (x + 1) // 12}-{START + y // 12}, {name}: {i['return']:.1f} / "
                  f"{i['volatility']:.1f} / {i['sharpe']:.2f} / {i['worst fall']:.0f}, gain {i['minus index']:+.1f} "
                  f"({i['t index']:.1f}), stocks {i['stocks']:.0f}, traded {i['traded']:.1f}, costs {i['costs']:.2f}")
    with np.load(a.market) as z:
        row = int(np.searchsorted(z["months"], np.datetime64(f"{START}-01") + end - 1))
        symbol = dict(zip(z["company"][row].tolist(), z["ticker"].tolist()))
    s = few.rows(end - 1)
    size, who = few.weights(end - 1), [symbol.get(int(n), str(n)) for n in few.permno[few.stock[s]]]
    w = leaning(size, rank(g[s]), 2.0)
    order = np.argsort(size - w)
    print("last decision, % of the index then of the portfolio: " + ", ".join(
        f"{who[i]} {100 * size[i]:.1f} {100 * w[i]:.1f}" for i in (*order[:8], *order[::-1][:8])))


def giants(a: argparse.Namespace) -> None:
    """The gain since 2014 with and without the seven largest companies, removed from the portfolio and the index."""
    base = Base(a.base)
    column = [str(x) for x in base.names].index("CBOperProf")
    scores = {"cash profitability": base.signals[:, column] + 1e-3 * np.random.default_rng(0).random(len(base.stock)),
              **judged(a, base)[2]}
    keep = ~np.isin(base.permno[base.stock], GIANTS)
    few = restrict(base, keep)
    for name, f in scores.items():
        for rule, how in ((Rule(), "root of value"), (Rule(power=1.0), "value")):
            brought = np.zeros(base.n_stocks)
            follow(base, f, month(2014) - 1, END, rule, brought)
            brought *= 1200 / (END - month(2014) + 1)
            best = np.argsort(-brought)[:10]
            print(f"{name}, by {how}: {brought.sum():+.1f} % a year before costs, of which {brought[best].sum():+.1f} "
                  f"from ten companies, numbers {', '.join(str(base.permno[i]) for i in best[:5])}...")
            for y0, y1 in ((2014, 2026), (2014, 2018), (2018, 2022), (2022, 2026)):
                k0, k1, out = month(y0) - 1, min(month(y1) - 1, END), []
                for b, g in ((base, f), (few, f[keep])):
                    x = indicators(follow(b, g, k0, k1, rule), index(b, k0, k1)["ret"], b.next_bill[k0:k1])
                    out.append(f"{x['minus index']:+.1f} ({x['t index']:+.1f}), Sharpe {x['sharpe']:.2f}")
                print(f"    {y0}-{y1 - 1}: {out[0]} | without the seven giants {out[1]}")


def weekly(a: argparse.Namespace) -> None:
    """Linear model on prices only, one week ahead, learned every January on all the weeks since 1997; 2004-2013."""
    market, since = Market(a.market, held_out=0), 1997
    days, ret, n = market.reb, np.nan_to_num(market.ret), market.ret.shape[1]
    year = market.dates[days].astype("datetime64[Y]").astype(int) + 1970
    path = np.vstack([np.zeros(n), np.cumsum(np.log1p(np.clip(ret, -0.95, 3)), 0)])
    weeks = np.flatnonzero((year >= since) & (year < 2014)).tolist()
    fee = {g: trading_cost(np.median(np.nan_to_num(market.dollars[days[g] - 63:days[g]]), 0),
                           market.price[days[g] - 1]) for g in weeks if year[g] >= 2004}
    print("stocks | kept while in the best | link (t) | minus the list before costs, % a year (t) | costs | after (t)")
    for top in (1000, market.universe.shape[1]):
        size = market.x.shape[2] + 2
        x, y = {}, {}
        xx, xy, count = np.zeros((17, size, size)), np.zeros((17, size)), np.zeros(17)
        for g in weeks:
            u, k, q = market.members(g)[:top], days[g], year[g] - since
            recent = [2 * rank(v) - 1 for v in (ret[k - 5:k][:, u].sum(0), ret[k - 1, u])]
            x[g] = np.column_stack([market.x[g, :len(u)].float().numpy(), *recent])
            y[g] = np.expm1(path[days[g + 1] + 1, u] - path[k + 1, u])  # bought at the close after the decision
            if year[g + 1] == year[g]:  # the last week of December is not known yet in January
                target = np.clip(y[g], -0.5, 0.5)
                xx[q] += x[g].T @ x[g] / len(u)
                xy[q] += x[g].T @ (target - target.mean()) / len(u)
                count[q] += 1
        for keep in (0.1, 0.3, 0.5):
            held, links, gain, cost = np.zeros(n), [], [], []
            for g in fee:
                q, u, place = year[g] - since, market.members(g)[:top], np.zeros(n)
                w = np.linalg.solve(xx[:q].sum(0) / count[:q].sum() + 0.01 * np.eye(size),
                                    xy[:q].sum(0) / count[:q].sum())
                place[u] = rank(x[g] @ w)
                links.append(np.corrcoef(place[u], rank(y[g]))[0, 1])
                before = held.copy()
                held[place <= 1 - keep] = 0
                new = (held == 0) & (place > 0.9)
                held[new] = min(1 - held.sum(), new.sum() / (new.sum() + (held > 0).sum())) / max(new.sum(), 1)
                cost.append(np.abs(held - before) @ fee[g])
                r = np.zeros(n)
                r[u] = y[g]
                gain.append(held @ r - held.sum() * y[g].mean())
                held *= 1 + r
                held /= max(held.sum(), 1)
            link, gross, paid = np.array(links), np.array(gain), np.array(cost)
            print(f"{top} | {keep:.0%} | {link.mean():.4f} ({t_stat(link):+.1f}) | {5040 * gross.mean():+.1f} "
                  f"({t_stat(gross):+.1f}) | {5040 * paid.mean():.1f} | {5040 * (gross - paid).mean():+.1f} "
                  f"({t_stat(gross - paid):+.1f})", flush=True)


def missing(a: argparse.Namespace) -> None:
    """The same portfolios with every company listed for two years, and with those of the daily file only."""
    base = Base(a.base)
    with np.load(a.market) as z:
        company, offset = z["company"], int((z["months"][0] - np.datetime64(f"{START}-01")).astype(int))
    seen = np.isfinite(base.dollars)
    born = np.where(seen.any(0), seen.argmax(0), base.n_months)
    col = [[str(x) for x in base.names].index(n) for n in FAMILIES]
    rows = []
    for k in range(month(1998), END):
        s = base.rows(k)
        ok = (base.dollars[k, base.stock[s]] > 1e6) & (born[base.stock[s]] <= k - 24)
        j, x = base.stock[s][ok], base.signals[s][ok].astype(float)[:, col]
        here, r, w = np.isin(base.permno[j], company[k - offset]), base.next[k, j], base.value[k, j].astype(float)
        out = [START + k // 12, r[here].mean() - r.mean(), w[here] @ r[here] / w[here].sum() - w @ r / w.sum()]
        for v in (-x[:, 0], -x[:, 1], x[:, 2], x[:, 0], x[:, 3]):  # the signals say calm, near its high, risen, rich
            q = v.argsort(kind="stable").argsort() * 5 // len(j) == 4
            out.append(r[q & here].mean() - r[q].mean())
        rows.append(out)
    d = np.array(rows)
    print("daily file minus every company, % a year (t): equal weights, by value, most volatile fifth, most fallen, "
          "best past year, calmest, most profitable")
    for y0, y1 in ((1998, 2007), (2008, 2013), (2014, 2025)):
        part = d[(d[:, 0] >= y0) & (d[:, 0] <= y1), 1:]
        print(y0, y1, "  ".join(f"{1200 * x.mean():+.1f} ({t_stat(x, 0):+.1f})" for x in part.T))


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    todo = {f.__name__: f for f in (published, luck, hindsight, abroad, simple, calm, together, formula, lean, sources,
                                    portrait, giants, weekly, missing)}
    p.add_argument("action", choices=todo)
    p.add_argument("--base", default="data/panels/monthly.npz")
    p.add_argument("--market", default="data/panels/market.npz")
    p.add_argument("--library", default="data/external/osap")
    p.add_argument("--countries", default="data/external/jkp")
    p.add_argument("--forecasts", default="results/signal/forecast_2014.npz")
    p.add_argument("--french", default="data/external/french")
    p.add_argument("--portfolios", default="results/risknet/eval")
    a = p.parse_args()
    todo[a.action](a)


if __name__ == "__main__":
    main()
