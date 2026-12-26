"""Does the mix with bonds and gold owe its result to falling rates, to gold, or to the number three?

    python docs/gap/robust.py                 # a few seconds; writes robust.txt

1. Months, 1954-2025: American market of K. French, ten-year bond rebuilt from its rate, gold from 1975 only (it
   could not be held before). 1954-1981 is the worst case for bonds: the rate went from 2.5 to 15 %.
2. Days, 2007-2026: S&P 500, long bonds, gold; without gold; with raw materials (DBC) and inflation bonds (VIPSX).
Each asset weighs in inverse proportion to its past volatility, stocks `lean` times more.
"""

import os
import sys
import zipfile

import numpy as np

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "docs/balance")]

import duckdb  # noqa: E402
from mix import bond, series  # noqa: E402
from docs.gap.common import BILLS, LAST  # noqa: E402
from docs.gap.stage2 import YEAR, run  # noqa: E402
from docs.gap.whole import risk  # noqa: E402
from src.returns.monthly import month  # noqa: E402
from src.risknet.backtest import bill_rate, sharpe_interval  # noqa: E402

LEANS = (1, 2, 3, 4, 6)


def line(name: str, r: np.ndarray, bill: np.ndarray, index: np.ndarray, share: np.ndarray, year: int) -> str:
    """Shares, return, volatility, Sharpe ratio, interval of its gap with the index, worst fall."""
    x, y, wealth = r - bill, index - bill, np.cumprod(1 + r)
    low, high = sharpe_interval(x, y, draws=1000, block=year // 4) if name != "stocks" else (0, 0)
    f = (year / YEAR) ** 0.5  # sharpe_interval counts in days
    return (f"{name} | {' '.join(f'{100 * v:.0f}' for v in share.mean(0))} | "
            f"{100 * (wealth[-1] ** (year / len(r)) - 1):.1f} | {100 * r.std() * year ** 0.5:.1f} | "
            f"{x.mean() / x.std() * year ** 0.5:.2f} | {f * low:+.2f} {f * high:+.2f} | "
            f"{100 * (1 - wealth / np.maximum.accumulate(np.append(1, wealth))[1:]).max():.0f}")


def months() -> list[str]:
    """1954-2025."""
    with zipfile.ZipFile("data/external/french/F-F_Research_Data_Factors_daily.zip") as z:
        rows = [x.split(",") for x in z.read(z.namelist()[0]).decode("latin-1").splitlines()]
    rows = [x for x in rows if len(x) == 5 and x[0].strip().isdigit()]
    when = np.array([month(int(x[0].strip()[:4]), int(x[0].strip()[4:6])) for x in rows])
    v = np.array([[float(a) for a in x[1:]] for x in rows]) / 100
    days, bills = np.log1p(v[:, 0] + v[:, 3]), np.log1p(v[:, 3])
    rate, metal = (series(f"data/external/macro/{x}.csv") for x in ("GS10", "gold"))
    k = np.arange(month(1953, 5), month(2026, 1))
    stock, bill = (np.array([np.expm1(x[when == i].sum()) for i in k]) for x in (days, bills))
    bonds = np.array([bond(rate[i], rate[i - 1]) for i in k])
    gold = np.array([metal[i] / metal[i - 1] - 1 if i >= month(1974, 1) else 0 for i in k])
    each, can = np.column_stack([stock, bonds, gold]), k >= month(1975, 1)
    vol = np.array([each[max(0, t - 36):t].std(0) if t >= 8 else [0.035, 0.01, 1] for t in range(len(k))])
    plans = {"stocks": np.tile([1.0, 0, 0], (len(k), 1)), "fixed 60 40": np.tile([0.6, 0.4, 0], (len(k), 1)),
             "fixed 60 25 15": np.where(can[:, None], [0.6, 0.25, 0.15], [0.6, 0.4, 0])}
    for lean in LEANS:
        for text, keep in (("", can), (" without gold", 0 * can)):
            w = np.array([lean, 1, 1]) / vol.clip(1e-3) * np.column_stack([can * 0 + 1, can * 0 + 1, keep])
            plans[f"{lean} to 1{text}"] = w / w.sum(1, keepdims=True)
    done, out = {n: run(w, each, 0) for n, w in plans.items()}, []
    for a, b, text in ((1954, 1982, "rates rise"), (1982, 2022, "rates fall"), (2022, 2026, "rates rise"),
                       (1954, 2026, "all")):
        s = (k >= month(a, 1)) & (k < month(b, 1))
        out.append(f"\nmonths, {a}-{b - 1}, {text} | stocks bonds gold | return | volatility | Sharpe | "
                   f"less that of stocks, 95 % | worst fall")
        out += [line(n, r[s], bill[s], stock[s], w[s], 12) for n, (r, w) in done.items()]
    return out


def daily() -> list[str]:
    """2007-2026."""
    names = ["SPY", "VUSTX", "GLD", "DBC", "VIPSX"]
    with duckdb.connect("data/world.duckdb", read_only=True) as db:
        t = db.execute("""select date, symbol, ret from price join asset using (id) where kind = 'fund'
                       and symbol in ('SPY','VUSTX','GLD','DBC','VIPSX') and date >= '2006-02-06'""").df()
    t = t.pivot(index="date", columns="symbol", values="ret").dropna(subset=["SPY"]).fillna(0)
    t = t[t.index < LAST][names]
    each, date = t.to_numpy(), t.index.to_numpy().astype("datetime64[D]")
    bill = bill_rate(BILLS, date)
    vol = np.column_stack([risk(v, not i) + 1e-4 for i, v in enumerate(each.T)])
    sets = {"bonds, gold": (0, 1, 2), "bonds": (0, 1), "gold": (0, 2), "bonds, gold, raw materials": (0, 1, 2, 3),
            "bonds, gold, raw materials, inflation bonds": (0, 1, 2, 3, 4)}
    plans = {"stocks": np.tile([1.0, 0, 0, 0, 0], (len(each), 1))}
    for text, who in sets.items():
        for lean in LEANS if text == "bonds, gold" else (3,):
            w = np.zeros(each.shape)
            w[:, who] = 1 / vol[:, who]
            w[:, 0] *= lean if len(who) == 3 else lean * (len(who) - 1) / 2  # stocks against all the others together
            plans[f"{lean} to 1 with {text}"] = w / w.sum(1, keepdims=True)
    done, out = {n: run(w, each) for n, w in plans.items()}, []
    for a, b in (("2007", "2014"), ("2014", "2027"), ("2007", "2027")):
        s = (date >= np.datetime64(a)) & (date < np.datetime64(b))
        out.append(f"\ndays, {date[s][0]} to {date[s][-1]} | {' '.join(names)} | return | volatility | Sharpe | "
                   f"less that of stocks, 95 % | worst fall")
        out += [line(n, r[s], bill[s], each[s, 0], w[s], YEAR) for n, (r, w) in done.items()]
    return out


if __name__ == "__main__":
    result = "\n".join(months() + daily())
    print(result)
    with open("docs/gap/robust.txt", "w") as f:
        f.write(result + "\n")
