"""G4. Share of stocks set each day by the risk measured the day before: rules, then a small network, 1927-2026.

    python docs/gap/stage2.py

Stocks: the American market of K. French, daily since 1926. Cash: Treasury bills. From 1995, long government
bonds (fund VUSTX) and, from 2004, gold (fund GLD). A trade costs 0.05 %, and shares move only when the gap
exceeds 5 points. No rule reads the direction of prices: only their agitation. Every rule is compared with a
FIXED mix of the same average shares.
"""

import os
import sys
import zipfile

import duckdb
import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.getcwd())

from src.risknet.backtest import sharpe_interval  # noqa: E402

YEAR, COST, GAP = 252, 5e-4, 0.05
PARTS = {"1937-1964": (1937, 1965), "1965-1994": (1965, 1995), "1995-2013": (1995, 2014), "2014-2026": (2014, 2027),
         "1937-2026": (1937, 2027)}


def century() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Days, returns of the market and of bills."""
    with zipfile.ZipFile("data/external/french/F-F_Research_Data_Factors_daily.zip") as z:
        rows = [x.split(",") for x in z.read(z.namelist()[0]).decode("latin-1").splitlines()]
    rows = [x for x in rows if len(x) == 5 and x[0].strip().isdigit()]
    days = np.array([f"{x[0].strip()[:4]}-{x[0].strip()[4:6]}-{x[0].strip()[6:]}" for x in rows], "datetime64[D]")
    v = np.array([[float(a) for a in x[1:]] for x in rows]) / 100
    return days, v[:, 0] + v[:, 3], v[:, 3]


def fading(x: np.ndarray, half: float) -> np.ndarray:
    """Average of the past with a half-life, known the day before."""
    out, a, m = np.empty(len(x)), 0.5 ** (1 / half), x[:60].mean()
    for t, one in enumerate(x):
        out[t] = m
        m = a * m + (1 - a) * one
    return out


def run(want: np.ndarray, gains: np.ndarray, gap: float = GAP) -> tuple[np.ndarray, np.ndarray]:
    """Daily return of a mix whose wanted shares are (days, assets), after costs; shares really held."""
    held, out, kept = want[0].copy(), np.empty(len(want)), np.empty(want.shape)
    for t in range(len(want)):
        cost = 0.0
        if np.abs(want[t] - held).max() > gap:
            cost, held = COST * np.abs(want[t] - held).sum(), want[t].copy()
        kept[t] = held
        r = held @ gains[t]
        out[t], held = r - cost, held * (1 + gains[t]) / (1 + r)
    return out, kept


def line(r: np.ndarray, bill: np.ndarray, other: np.ndarray) -> str:
    """Return, volatility, Sharpe, largest fall, difference of Sharpe ratio with the fixed mix."""
    x, w = r - bill, np.cumprod(1 + r)
    low, high = sharpe_interval(x, other - bill, draws=1000, block=63)
    return (f"{100 * (w[-1] ** (YEAR / len(r)) - 1):.1f} | {100 * r.std() * YEAR ** .5:.1f} | "
            f"{x.mean() / x.std() * YEAR ** .5:.2f} | "
            f"{100 * (1 - w / np.maximum.accumulate(np.append(1, w))[1:]).max():.0f} | {low:+.2f} {high:+.2f}")


def network(seen: np.ndarray, gains: np.ndarray, years: np.ndarray, first: int, aversion: float,
            start: np.ndarray) -> np.ndarray:
    """Shares given by eight small networks learned on the past only, learned again every ten years."""
    out = np.tile(start, (len(gains), 1))
    x, g = torch.tensor(seen, dtype=torch.float32), torch.tensor(gains, dtype=torch.float32)
    for y in range(first, 2027, 10):
        known, then = np.flatnonzero(years < y)[YEAR:], np.flatnonzero((years >= y) & (years < y + 10))
        if not len(then):
            continue
        mean, sd = x[known].mean(0), x[known].std(0) + 1e-6
        total = 0
        for seed in range(8):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(x.shape[1], 8), nn.Tanh(), nn.Linear(8, g.shape[1]))
            nn.init.zeros_(net[2].weight)
            net[2].bias.data = torch.tensor(np.log(start + 1e-3), dtype=torch.float32)
            opt = torch.optim.Adam(net.parameters(), 0.01, weight_decay=1e-3)
            for _ in range(300):
                w = torch.softmax(net((x[known] - mean) / sd), 1)
                r = (w * g[known]).sum(1)
                year = r[:len(r) // YEAR * YEAR].reshape(-1, YEAR)
                loss = -(r.mean() * YEAR - aversion / 2 * (year.var(1).mean() + year.mean(1).var() * YEAR) * YEAR
                         - COST * (w[1:] - w[:-1]).abs().sum() / len(r) * YEAR)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                total = total + torch.softmax(net((x[then] - mean) / sd), 1).numpy() / 8
        out[then] = total
    return out


def table(title: str, plans: dict, gains: np.ndarray, bill: np.ndarray, years: np.ndarray, parts: dict) -> list[str]:
    """All the plans over all the periods, each beside its fixed twin."""
    text, names = [f"\n== {title}"], list(plans)
    ran = {n: run(p, gains) for n, p in plans.items()}
    for label, (a, b) in parts.items():
        s = (years >= a) & (years < b)
        if s.sum() < YEAR:
            continue
        text.append(f"\n{label} | shares | return | volatility | Sharpe | largest fall | "
                    f"Sharpe less that of the fixed mix")
        for n in names:
            r, kept = ran[n][0][s], ran[n][1][s]
            twin = run(np.tile(kept.mean(0), (s.sum(), 1)), gains[s])[0]
            shares = " ".join(f"{100 * v:.0f}" for v in kept.mean(0))
            text += [f"{n} | {shares} | " + line(r, bill[s], twin)]
            if n != "stocks":
                text += [f"   fixed twin | {shares} | " + line(twin, bill[s], twin)]
    return text


def main() -> None:
    """Three sets of assets."""
    days, stock, bill = century()
    years = days.astype("datetime64[Y]").astype(int) + 1970
    fast, slow, year = (fading(stock ** 2, h) ** 0.5 * YEAR ** 0.5 for h in (10, 42, 252))
    risk = 0.5 * fast + 0.3 * slow + 0.2 * year
    usual = np.array([np.median(risk[max(0, t - 7560):t + 1]) if t % 21 == 0 else np.nan for t in range(len(risk))])
    usual = usual[np.arange(len(risk)) // 21 * 21]
    two, one = np.column_stack([stock, bill]), np.ones(len(stock))
    plans = {"stocks": np.column_stack([one, 0 * one])}
    for c in (0.75, 1.0, 1.5):
        w = np.minimum(1, c * usual / risk)
        plans[f"share = {c} x usual risk / risk"] = np.column_stack([w, 1 - w])
    w = np.where(risk > 1.75 * usual, 0.5, 1.0)
    plans["half when risk is 1.75 times the usual"] = np.column_stack([w, 1 - w])
    down = fading(np.minimum(stock, 0) ** 2, 21) ** 0.5
    seen = np.column_stack([np.log(fast), np.log(slow), np.log(year), np.log(fast / slow), np.log(slow / year),
                            np.log(down)])
    for a in (3, 6):
        plans[f"network, aversion {a}"] = network(seen, two, years, 1937, a, np.array([0.8, 0.2]))
    text = table("stocks and cash", plans, two, bill, years, PARTS)

    with duckdb.connect("data/world.duckdb", read_only=True) as db:
        f = db.execute("""select date, symbol, ret from price join asset using (id) where kind = 'fund'
                       and symbol in ('VUSTX','GLD')""").df().pivot(index="date", columns="symbol", values="ret")
    f = f.reindex(days.astype("datetime64[ns]"))
    for title, names, since in (("stocks, long government bonds, cash", ["VUSTX"], 1996),
                                ("stocks, long bonds, gold, cash", ["VUSTX", "GLD"], 2006)):
        k = years >= since - 1
        more = np.nan_to_num(f[names].to_numpy()[k])
        g = np.column_stack([stock[k], more, bill[k]])
        vol = np.column_stack([risk[k]] + [0.6 * fading(m ** 2, 21) ** 0.5 * YEAR ** 0.5 + 0.4 * fading(m ** 2,
                                                                                                        126) ** 0.5
                                           * YEAR ** 0.5 for m in more.T])
        n, one = len(names), np.ones(k.sum())
        w = np.minimum(1, usual[k] / risk[k])
        base = {"stocks": np.column_stack([one, *[0 * one] * (n + 1)])}
        mix = [0.6, 0.4, 0] if n == 1 else [0.6, 0.25, 0.15, 0]
        base["fixed " + " ".join(f"{100 * v:.0f}" for v in mix)] = np.tile(mix, (k.sum(), 1))
        even = 1 / vol / (1 / vol).sum(1, keepdims=True)
        base["same risk from each"] = np.column_stack([even, 0 * one])
        lean = np.column_stack([3 / vol[:, :1], 1 / vol[:, 1:]])
        base["same risk, stocks three times"] = np.column_stack([lean / lean.sum(1, keepdims=True), 0 * one])
        base["stocks by their risk, rest in the others"] = np.column_stack([w, *[(1 - w) / n] * n, 0 * one])
        text += table(title, base, g, bill[k], years[k], {f"{since}-2013": (since, 2014), "2014-2026": (2014, 2027),
                                                          f"{since}-2026": (since, 2027)})
    print("\n".join(text))
    with open("docs/gap/stage2.txt", "w") as out:
        out.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
