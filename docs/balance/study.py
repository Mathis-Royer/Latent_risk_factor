"""Does a portfolio that balances its risks stand up to every kind of market? 1973-2025, dead companies included.

Every setting below was written down before the first result, taken from habit or from the earlier studies, none
searched: 500 largest tradable companies, 60 months of past returns (36 at least), 10 hidden risks, 12 visible
ones and the market, 5 % at most in a stock, a third of the way towards the wanted weights each month, costs of the
other studies.

    python docs/balance/study.py            # 4 minutes on a laptop; writes results/balance/accounts.npz

visible   the risks that have a name: market, size, price, growth, debt, momentum... Exposure = rank of the company,
          return of each risk = regression of the month
hidden    the risks that prices alone show: principal directions of the past returns
both      the visible ones, then the hidden ones in what they leave
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.returns.account import rank, t_stat, trading_cost  # noqa: E402
from src.returns.models import apply, linear, moments  # noqa: E402
from src.returns.monthly import LEARN, START, Base, month  # noqa: E402
from src.risknet.portfolio import balanced, prudent  # noqa: E402

LARGE, PAST, LEAST, HIDDEN, CAP, SPEED = 500, 60, 36, 10, 0.05, 1 / 3
VISIBLE = ("DolVol", "Beta", "RealizedVol", "BM", "EP", "Mom12m", "MRreversal", "AssetGrowth", "CBOperProf", "Leverage",
           "DivYieldST", "IndMom")
FIRST = month(1973) - 1
FORECAST = 1980  # first year with forecasts: ten years to learn from
FALLS = {"1973-74": ((1973, 1), (1974, 9)), "1981-82": ((1980, 12), (1982, 7)), "1987": ((1987, 9), (1987, 11)),
         "2000-02": ((2000, 9), (2002, 9)), "2007-09": ((2007, 11), (2009, 2)), "2020": ((2020, 1), (2020, 3)),
         "2022": ((2022, 1), (2022, 9))}


def principal(r: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Exposures (stocks, n) to the main directions of returns (months, stocks), and what they leave."""
    vol = r.std(0) + 1e-6
    u, s, vt = np.linalg.svd(r / vol, full_matrices=False)
    seen = u[:, :n] * s[:n] @ vt[:n]
    return (vt[:n] * s[:n, None] / len(r) ** 0.5).T * vol[:, None], r - seen * vol


def covariances(r: np.ndarray, x: np.ndarray, f: np.ndarray) -> dict[str, np.ndarray]:
    """
    Covariance of the stocks according to each view of the risks.

    :param r (np.ndarray): Past returns, mean removed, zero when unknown (months, stocks)
    :param x (np.ndarray): Visible exposures today (stocks, risks)
    :param f (np.ndarray): Past returns of the visible risks, mean removed (months, risks)
    """
    b, rest = principal(r, HIDDEN)
    out = {"hidden": b @ b.T + np.diag(rest.var(0) + 1e-6)}
    named, left = x @ (f.T @ f / len(f)) @ x.T, r - f @ x.T
    out["visible"] = named + np.diag(left.var(0) + 1e-6)
    b, rest = principal(left, HIDDEN)
    out["both"] = named + b @ b.T + np.diag(rest.var(0) + 1e-6)
    return out


def visible_returns(base: Base, columns: list[int]) -> np.ndarray:
    """What each visible risk returned in the month after month k (months, risks), big companies weighing more."""
    out = np.zeros((base.n_months, len(columns) + 1))
    for k in range(LEARN, base.n_months - 1):
        s, w = base.rows(k), base.weights(k, 0.5)[:, None]
        x = np.column_stack([np.ones(len(w)), base.signals[s][:, columns] / 127])
        y = np.clip(base.next[k, base.stock[s]], -0.5, 0.5)
        out[k] = np.linalg.solve(x.T @ (x * w) + 1e-4 * np.eye(x.shape[1]), (x * w).T @ y)
    return out


def forecasts(base: Base, end: int) -> np.ndarray:
    """Linear forecast learned again every January with the signals already published only."""
    links, out = moments(base, base.target()), np.zeros(len(base.stock), np.float32)
    for y in range(FORECAST, START + (end + 1) // 12 + 1):
        now, then = month(y) - 1, min(month(y + 1) - 1, end)
        if then > now:
            out[base.start[now]:base.start[then]] = apply(
                base, linear(links, np.arange(LEARN, now), [0], base.published < y), now, then)
    return out


def wanted(base: Base, end: int) -> tuple[dict[str, list], list[np.ndarray]]:
    """Weights that each rule asks for at the end of each month, and the companies they are about."""
    column = {str(x): i for i, x in enumerate(base.names)}
    columns = [column[x] for x in VISIBLE]
    risks, score = visible_returns(base, columns), forecasts(base, end)
    ret = np.vstack([np.zeros((1, base.n_stocks), np.float32), base.next[:-1]])  # return of month k in row k
    traded = np.isfinite(base.value)
    out: dict[str, list] = {}
    who = []
    for k in range(FIRST, end):
        s = np.arange(base.start[k], base.start[k + 1])
        s = s[np.argsort(-base.value[k, base.stock[s]])[:LARGE]]
        j = base.stock[s]
        size = base.value[k, j].astype(float)
        months = np.arange(max(LEARN + 1, k + 1 - PAST), k + 1)
        known = traded[months - 1][:, j]
        r = np.where(known, np.clip(ret[months][:, j], -0.6, 0.6), np.nan)
        old = known.sum(0) >= LEAST if len(months) >= LEAST else known.sum(0) >= len(months) - 2
        r = np.nan_to_num(r[:, old] - np.nanmean(r[:, old], 0))
        r /= np.maximum(known[:, old].mean(0), 0.3) ** 0.5  # unknown months are zeros: give the volatility back
        x = np.column_stack([np.ones(old.sum()), base.signals[s[old]][:, columns] / 127])
        f = risks[months - 1]
        S = covariances(r, x, f - f.mean(0))
        cube = torch.tensor(np.stack(list(S.values())), dtype=torch.float64)
        cap = torch.full((old.sum(), 1), CAP, dtype=torch.float64)
        even, low = balanced(cube, cap).numpy()[:, :, 0], prudent(cube[2:], cap).numpy()[0, :, 0]

        def full(w: np.ndarray) -> np.ndarray:
            v = np.zeros(len(j))
            v[old] = w
            return v / v.sum()
        calm = base.signals[s, column["RealizedVol"]].astype(float)
        quiet = np.where(rank(calm) > 0.8, size, 0)
        good = full(even[2])
        if score[s].any():
            good = good * np.exp(1.5 * (2 * rank(score[s]) - 1))
        month_of = {"index": size / size.sum(), "equal parts": np.full(len(j), 1 / len(j)),
                    "calmest fifth": quiet / quiet.sum(), "least risk, both": full(low),
                    "balanced, visible": full(even[1]), "balanced, hidden": full(even[0]),
                    "balanced, both": full(even[2]), "balanced, both, forecasts": good / good.sum()}
        month_of["half index, half balanced"] = (month_of["index"] + month_of["balanced, both"]) / 2
        for name, w in month_of.items():
            out.setdefault(name, []).append(w)
        who.append(j)
        if (k - FIRST) % 60 == 0:
            print(START + (k + 1) // 12, flush=True)
    return out, who


def follow(base: Base, asked: list[np.ndarray], who: list[np.ndarray], speed: float) -> dict[str, np.ndarray]:
    """Account of one rule after costs: return, stocks, trades, costs of each month, and the weights really held."""
    held = np.zeros(base.n_stocks)
    out: dict[str, list] = {x: [] for x in ("ret", "n", "traded", "cost")}
    bets = []
    for i, (w, j) in enumerate(zip(asked, who)):
        k, goal = FIRST + i, np.zeros(base.n_stocks)
        goal[j] = w
        new = goal if i == 0 else held + speed * (goal - held)
        new[(base.last >= 0) & (base.last < k)] = 0  # already sold
        new[new < 1e-5] = 0
        new /= new.sum()
        moved = np.abs(new - held) if i else np.zeros_like(new)
        cost, gain = moved @ trading_cost(base.dollars[k]), new @ base.next[k]
        for x, v in zip(out, (gain - cost, (new > 1e-4).sum(), moved.sum(), cost)):
            out[x].append(v)
        if i % 6 == 0 and k + 36 < base.n_months:  # risk really held over the three years that follow
            at = np.flatnonzero(new)
            r = np.clip(base.next[k:k + 36][:, at], -0.6, 0.6)
            _, s, vt = np.linalg.svd(r - r.mean(0), full_matrices=False)
            c = (s * (vt @ new[at])) ** 2
            q = c / c.sum() + 1e-15
            bets.append((i, np.exp(-(q * np.log(q)).sum())))
        held = new * (1 + base.next[k]) / (1 + gain)
    return {**{x: np.array(v) for x, v in out.items()}, "bets": np.array(bets)}


def figures(o: dict[str, np.ndarray], m: np.ndarray, bill: np.ndarray, part: slice) -> str:
    """One line: every indicator over a period."""
    r, m, bill = o["ret"][part], m[part], bill[part]
    wealth, more, base = np.cumprod(1 + r), r - bill, m - bill
    x = more.std() / base.std()  # the index and bills in the parts that give the same volatility
    gap, up = more - x * base, m > 0
    fall = 1 - wealth / np.maximum.accumulate(np.append(1, wealth))[1:]
    mix = np.cumprod(1 + bill + x * base)
    under = 1 - mix / np.maximum.accumulate(np.append(1, mix))[1:]
    b = o["bets"][(o["bets"][:, 0] >= part.start) & (o["bets"][:, 0] < part.stop), 1]
    return (f"{100 * (wealth[-1] ** (12 / len(r)) - 1):.1f} | {100 * r.std() * 12 ** .5:.1f} | "
            f"{more.mean() / more.std() * 12 ** .5:.2f} | {100 * fall.max():.0f} | {100 * under.max():.0f} | "
            f"{100 * r[up].mean() / m[up].mean():.0f} | {100 * r[~up].mean() / m[~up].mean():.0f} | "
            f"{1200 * gap.mean():+.1f} ({t_stat(gap):.1f}) | {b.mean() if len(b) else np.nan:.1f} | "
            f"{o['n'][part].mean():.0f} | {12 * o['traded'][part].mean():.1f} | {1200 * o['cost'][part].mean():.2f}")


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="data/panels/monthly.npz")
    p.add_argument("--out", default="results/balance/accounts.npz")
    a = p.parse_args()
    base = Base(a.base)
    end = base.n_months - 2  # last month whose following return is known
    asked, who = wanted(base, end)
    done = {n: follow(base, w, who, 1.0 if n == "index" else SPEED) for n, w in asked.items()}
    bill, m = base.next_bill[FIRST:end], done["index"]["ret"]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, bill=bill, first=FIRST, **{n: o["ret"] for n, o in done.items()})  # type: ignore
    for y0, y1 in ((1973, 2026), (1973, 1994), (1994, 2014), (2014, 2026)):
        part = slice(month(y0) - 1 - FIRST, min(month(y1) - 1, end) - FIRST)
        print(f"\n{y0}-{y1 - 1} | return | volatility | Sharpe | worst fall | same for index and bills at equal "
              "volatility | share of rises | share of falls | gain at equal volatility (t) | bets | stocks | "
              "traded | costs")
        for n, o in done.items():
            print(f"{n} | {figures(o, m, bill, part)}")
    print("\nfalls of the market, % | " + " | ".join(FALLS))
    spans = [slice(month(*x) - 1 - FIRST, month(*y) - FIRST) for x, y in FALLS.values()]
    for n, o in done.items():
        print(f"{n} | " + " | ".join(f"{100 * (np.prod(1 + o['ret'][s]) - 1):.0f}" for s in spans))


if __name__ == "__main__":
    main()
